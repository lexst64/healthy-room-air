#!/usr/bin/env python3
"""
Coupled 5-zone well-mixed CO2 mass-balance model and parameter identification
for the BOPTEST `multizone_office_simple_air` test case.

Physical formulation (based on the BOPTEST testcase documentation):
  For each zone z in {Cor, Eas, Nor, Sou, Wes} with effective air volume
  V_z = gamma_V * A_z * H:

    V_z * dC_z/dt = V_sup,z(t) * (C_sup(t) - C_z(t))
                  + V_inf,z(t) * (C_OA - C_z(t))
                  + sum_{k != z} q_{z,k} * (C_k(t) - C_z(t))
                  + G_z(t)

  where:
    * V_sup,z(t) = w_z * V_sup(t), with w_z >= 0 and sum_z w_z = 1.
    * Return air is the flow-weighted zone mixture: C_ret(t) = sum_z w_z * C_z(t).
    * AHU supply air mixes outdoor air (C_OA = 400 ppm) and return air:
        C_sup(t) = alpha_OA(t) * C_OA + (1 - alpha_OA(t)) * C_ret(t),
      with outdoor-air fraction alpha_OA(t) inferred from the AHU mixing-box
      energy balance:
        alpha_OA(t) = clip((T_ret(t) - T_mix(t)) / (T_ret(t) - T_OA(t)), 0, 1).
    * Core exchanges air with each of the 4 perimeter zones across identical
      10 m x 2.1 m internal wall openings at rate q_door [m3/s].
    * Perimeter zones exchange outdoor air via envelope infiltration V_inf,z
      (plus wind-driven cross-ventilation k_off * V_sup_off when the fan is off
      and outdoor dampers remain open); Core has no exterior facade (V_inf,Cor = 0).
    * Occupant CO2 generation G_z(t) = gamma_G * (0.05 * A_z) * g_person * s(t),
      where g_person = 0.0048 L/s = 4.8 ppm*m3/s (Persily & De Jonge 2017)
      and s(t) is the documented internal-gains / occupancy schedule.

Usage:
    python fit_room_model.py
    python fit_room_model.py --data-dir logs/experiments --cv
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Building specifications from BOPTEST `multizone_office_simple_air` docs
# ---------------------------------------------------------------------------
ZONES: tuple[str, ...] = ("Cor", "Eas", "Nor", "Sou", "Wes")
ZONE_HEIGHT_M: float = 2.74
ZONE_AREAS_M2 = np.array([984.672, 131.416, 207.580, 207.580, 131.416], dtype=float)
ZONE_VOLUMES_M3 = ZONE_AREAS_M2 * ZONE_HEIGHT_M

# Table 1: Zone Terminal Unit Design Airflow [m3/s]
DESIGN_AIRFLOW_M3S = np.array(
    [4.4966688, 0.9001996, 0.947948667, 0.947948667, 0.700155244], dtype=float
)
DESIGN_SUPPLY_WEIGHTS = DESIGN_AIRFLOW_M3S / DESIGN_AIRFLOW_M3S.sum()

# Floorplan exterior facade lengths [m] (Core is interior -> 0 m)
EXTERIOR_WALL_M = np.array([0.0, 33.25, 50.0, 50.0, 33.25], dtype=float)
PERIMETER_WALL_SHARE = EXTERIOR_WALL_M / EXTERIOR_WALL_M.sum()

# CO2 generation & ambient specifications (Persily & De Jonge 2017, docs p. 1 & p. 6)
OUTDOOR_CO2_PPM: float = 400.0
DESIGN_OCC_DENSITY_PER_M2: float = 0.05
# 0.0048 L/s/person = 4.8e-6 m3_CO2/s/person = 4.8 ppm*m3/s per person
CO2_GEN_PPM_M3_PER_S_PERSON: float = 4.8
NOMINAL_GEN_PPM_M3_PER_S = (
    DESIGN_OCC_DENSITY_PER_M2 * ZONE_AREAS_M2 * CO2_GEN_PPM_M3_PER_S_PERSON
)

# Star-graph Laplacian for the 4 internal 10m x 2.1m openings (Core <-> Perimeter)
DOOR_LAPLACIAN_UNIT = np.array(
    [
        [4.0, -1.0, -1.0, -1.0, -1.0],
        [-1.0, 1.0, 0.0, 0.0, 0.0],
        [-1.0, 0.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)

FAN_ON_FLOW_THRESHOLD_M3S: float = 0.05


def occupancy_schedule(t_sec: np.ndarray | float) -> np.ndarray:
    """Documented daily occupancy / internal-gains fraction s(h) in [0, 1].

    Matches the Internal Gains Schedule figure in the BOPTEST documentation:
      * 00:00 - 08:00 : 0.05
      * 08:00 - 09:00 : linear ramp 0.05 -> 0.90
      * 09:00 - 12:00 : 0.90
      * 12:00 - 13:00 : 0.80 (lunch dip)
      * 13:00 - 17:00 : 1.00
      * 17:00 - 18:00 : linear ramp 1.00 -> 0.50
      * 18:00 - 19:00 : linear ramp 0.50 -> 0.10
      * 19:00 - 24:00 : linear ramp 0.10 -> 0.05
    """
    h = (np.asarray(t_sec, dtype=float) % 86400.0) / 3600.0
    eps = 1e-6
    xp = [0.0, 8.0, 9.0, 12.0 - eps, 12.0, 13.0 - eps, 13.0, 17.0, 18.0, 19.0, 24.0]
    fp = [0.05, 0.05, 0.90, 0.90, 0.80, 0.80, 1.00, 1.00, 0.50, 0.10, 0.05]
    return np.interp(h, xp, fp)


@dataclass
class RunData:
    """Pre-extracted arrays from a BOPTEST simulation log CSV."""

    name: str
    time: np.ndarray  # (N,) [s]
    co2: np.ndarray  # (N, 5) [ppm]
    t_zon: np.ndarray  # (N, 5) [K]
    t_oa: np.ndarray  # (N,) [K]
    t_mix: np.ndarray  # (N,) [K]
    v_sup: np.ndarray  # (N,) [m3/s]
    boosting: np.ndarray  # (N,) [0/1]
    occ_mid: np.ndarray  # (N-1,) interval-average occupancy fraction

    @classmethod
    def from_csv(cls, path: str | Path, name: str | None = None) -> RunData:
        p = Path(path)
        df = pd.read_csv(p)
        t = df["time"].to_numpy(dtype=float)
        co2 = df[[f"hvac_reaZon{z}_CO2Zon_y" for z in ZONES]].to_numpy(dtype=float)
        t_zon = df[[f"hvac_reaZon{z}_TZon_y" for z in ZONES]].to_numpy(dtype=float)
        t_oa = df["weaSta_reaWeaTDryBul_y"].to_numpy(dtype=float)
        t_mix = df["hvac_reaAhu_TMix_y"].to_numpy(dtype=float)
        v_sup = np.maximum(df["hvac_reaAhu_V_flow_sup_y"].to_numpy(dtype=float), 0.0)
        boosting = (
            df["boosting"].to_numpy(dtype=float)
            if "boosting" in df.columns
            else np.zeros_like(t)
        )
        # Simpson integration of occupancy schedule across each [t_k, t_{k+1}]
        dt = np.diff(t)
        s_a = occupancy_schedule(t[:-1] + 1e-2)
        s_m = occupancy_schedule(t[:-1] + 0.5 * dt)
        s_b = occupancy_schedule(t[1:] - 1e-2)
        occ_mid = (s_a + 4.0 * s_m + s_b) / 6.0
        return cls(
            name=name or p.stem,
            time=t,
            co2=co2,
            t_zon=t_zon,
            t_oa=t_oa,
            t_mix=t_mix,
            v_sup=v_sup,
            boosting=boosting,
            occ_mid=occ_mid,
        )


@dataclass
class WellMixedRoomModel:
    """Coupled 5-zone well-mixed CO2 mass-balance room model."""

    gamma_V: float = 1.0
    gamma_G: float = 1.0
    supply_weights: np.ndarray = None  # shape (5,), sums to 1
    infiltration_perim_m3s: np.ndarray = None  # shape (4,) for Eas, Nor, Sou, Wes
    door_exchange_m3s: float = 0.40
    passive_off_gain: float = 0.0
    damper_blend: float = 0.85  # end-of-step weight for finite damper stroke time
    oa_frac_idle: float = 0.081  # fallback OA fraction when yOA = 0.3 (command mode)
    oa_frac_boost: float = 1.000  # fallback OA fraction when yOA = 1.0 (command mode)

    def __post_init__(self) -> None:
        if self.supply_weights is None:
            self.supply_weights = DESIGN_SUPPLY_WEIGHTS.copy()
        else:
            w = np.asarray(self.supply_weights, dtype=float)
            self.supply_weights = w / w.sum()
        if self.infiltration_perim_m3s is None:
            # Nominal ~0.02 m3/s per perimeter facade (~0.07 ACH floor-wide)
            self.infiltration_perim_m3s = np.array([0.016, 0.024, 0.024, 0.016], dtype=float)
        else:
            self.infiltration_perim_m3s = np.asarray(self.infiltration_perim_m3s, dtype=float)

    @classmethod
    def nominal(cls) -> WellMixedRoomModel:
        """Unfitted first-principles baseline using nominal PDF constants."""
        return cls(
            gamma_V=1.0,
            gamma_G=1.0,
            supply_weights=DESIGN_SUPPLY_WEIGHTS.copy(),
            infiltration_perim_m3s=0.0005 * EXTERIOR_WALL_M[1:],
            door_exchange_m3s=0.50,
            passive_off_gain=0.0,
            damper_blend=1.0,
        )

    @property
    def zone_volumes_m3(self) -> np.ndarray:
        return self.gamma_V * ZONE_VOLUMES_M3

    @property
    def infiltration_m3s(self) -> np.ndarray:
        return np.concatenate(([0.0], self.infiltration_perim_m3s))

    def infer_oa_fraction(
        self,
        run: RunData,
        oa_source: Literal["tmix", "command"] = "tmix",
    ) -> np.ndarray:
        """Compute instantaneous outdoor-air fraction alpha_OA(t) in [0, 1]."""
        fan_on = run.v_sup > FAN_ON_FLOW_THRESHOLD_M3S
        if oa_source == "command":
            oa = np.where(run.boosting > 0.5, self.oa_frac_boost, self.oa_frac_idle)
            return np.where(fan_on, oa, 0.0)

        t_ret = run.t_zon @ self.supply_weights
        denom = t_ret - run.t_oa
        valid = fan_on & (np.abs(denom) > 0.5)
        raw = np.zeros_like(run.time)
        raw[valid] = np.clip((t_ret[valid] - run.t_mix[valid]) / denom[valid], 0.0, 1.0)
        return raw

    def step_operators(
        self,
        run: RunData,
        oa_source: Literal["tmix", "command"] = "tmix",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build exact Crank-Nicolson transition operators (A_step, d_step)
        in excess CO2 coordinates x(t) = C(t) - C_OA for all intervals [t_k, t_{k+1}].

        Returns:
            A_step: shape (N-1, 5, 5)
            d_step: shape (N-1, 5)
            such that x_{k+1} = A_step[k] @ x_k + d_step[k].
        """
        dt = np.diff(run.time)  # (K,)
        K = len(dt)
        w = self.supply_weights
        v_inv = 1.0 / self.zone_volumes_m3  # (5,)

        fan_on = run.v_sup > FAN_ON_FLOW_THRESHOLD_M3S
        oa_inst = self.infer_oa_fraction(run, oa_source=oa_source)

        # BOPTEST applies actuator overrides as zero-order hold over [t_k, t_{k+1}],
        # so end-of-step measurements at k+1 reflect the active regime during step k.
        step_fan_on = fan_on[1:]
        v_sup_k = np.where(step_fan_on, run.v_sup[1:], 0.0)  # (K,)
        both_on = fan_on[1:] & fan_on[:-1]
        oa_k = np.where(
            both_on,
            self.damper_blend * oa_inst[1:] + (1.0 - self.damper_blend) * oa_inst[:-1],
            oa_inst[1:],
        )

        # Envelope infiltration + passive cross-ventilation when fan is off
        v_inf_k = np.broadcast_to(self.infiltration_m3s, (K, 5)).copy()
        if self.passive_off_gain > 0.0:
            passive = np.where(~step_fan_on, self.passive_off_gain * run.v_sup[1:], 0.0)
            v_inf_k += passive[:, None] * PERIMETER_WALL_SHARE[None, :]

        # Continuous-time operator: dx/dt = M_k x + b_k
        # Recirculation term: V_sup * (1 - oa) * w w^T
        wwT = np.outer(w, w)  # (5, 5)
        M = (v_sup_k * (1.0 - oa_k))[:, None, None] * wwT[None, :, :]  # (K, 5, 5)

        # Diagonal loss: -(V_sup * w_z + V_inf,z)
        diag_loss = v_sup_k[:, None] * w[None, :] + v_inf_k  # (K, 5)
        idx = np.arange(5)
        M[:, idx, idx] -= diag_loss

        # Inter-zone open-doorway exchange Laplacian
        M -= self.door_exchange_m3s * DOOR_LAPLACIAN_UNIT[None, :, :]

        # Divide each row z by effective zone air volume V_z
        M *= v_inv[None, :, None]

        # Occupant CO2 source vector b_k = G_z(t_k) / V_z
        b = (self.gamma_G * run.occ_mid)[:, None] * (NOMINAL_GEN_PPM_M3_PER_S * v_inv)[None, :]

        # Crank-Nicolson discretization: (I - 0.5*dt*M) x_{k+1} = (I + 0.5*dt*M) x_k + dt*b
        eye = np.eye(5)[None, :, :]
        half_dt_M = (0.5 * dt)[:, None, None] * M
        lhs = eye - half_dt_M
        rhs_mat = eye + half_dt_M
        # Solve batched 5x5 system [A_step | d_step] simultaneously
        rhs_aug = np.concatenate([rhs_mat, (dt[:, None] * b)[:, :, None]], axis=2)  # (K, 5, 6)
        sol = np.linalg.solve(lhs, rhs_aug)
        return sol[:, :, :5], sol[:, :, 5]

    def simulate(
        self,
        run: RunData,
        mode: Literal["open_loop", "one_step"] = "open_loop",
        oa_source: Literal["tmix", "command"] = "tmix",
    ) -> np.ndarray:
        """Simulate 5-zone CO2 trajectories [ppm] of shape (N, 5)."""
        A_step, d_step = self.step_operators(run, oa_source=oa_source)
        x_meas = run.co2 - OUTDOOR_CO2_PPM

        if mode == "one_step":
            x_next = np.einsum("kij,kj->ki", A_step, x_meas[:-1]) + d_step
            out = np.empty_like(run.co2)
            out[0] = run.co2[0]
            out[1:] = x_next + OUTDOOR_CO2_PPM
            return out

        N = len(run.time)
        x_sim = np.empty((N, 5), dtype=float)
        x = x_meas[0].copy()
        x_sim[0] = x
        for k in range(N - 1):
            x = A_step[k] @ x + d_step[k]
            x_sim[k + 1] = x
        return x_sim + OUTDOOR_CO2_PPM

    def evaluate(
        self,
        run: RunData,
        oa_source: Literal["tmix", "command"] = "tmix",
    ) -> dict[str, object]:
        """Compute multi-step open-loop and 1-step-ahead accuracy metrics."""
        c_open = self.simulate(run, mode="open_loop", oa_source=oa_source)
        c_1step = self.simulate(run, mode="one_step", oa_source=oa_source)
        c_true = run.co2

        err_open = c_open - c_true
        err_1s = c_1step[1:] - c_true[1:]

        rmse_zones = np.sqrt(np.mean(err_open**2, axis=0))
        mae_zones = np.mean(np.abs(err_open), axis=0)
        ss_res = float(np.sum(err_open**2))
        ss_tot = float(np.sum((c_true - np.mean(c_true)) ** 2))
        r2_open = 1.0 - ss_res / max(ss_tot, 1e-12)

        worst_true = np.max(c_true, axis=1)
        worst_pred = np.max(c_open, axis=1)
        rmse_worst = float(np.sqrt(np.mean((worst_pred - worst_true) ** 2)))

        return {
            "run": run.name,
            "open_loop_rmse_ppm": float(np.sqrt(np.mean(err_open**2))),
            "open_loop_mae_ppm": float(np.mean(np.abs(err_open))),
            "open_loop_r2": r2_open,
            "worst_zone_rmse_ppm": rmse_worst,
            "one_step_rmse_ppm": float(np.sqrt(np.mean(err_1s**2))),
            "per_zone_rmse_ppm": {z: float(v) for z, v in zip(ZONES, rmse_zones)},
            "per_zone_mae_ppm": {z: float(v) for z, v in zip(ZONES, mae_zones)},
        }

    def to_dict(self) -> dict[str, object]:
        ach_per_zone = 3600.0 * self.infiltration_m3s / self.zone_volumes_m3
        return {
            "zones": list(ZONES),
            "gamma_V": float(self.gamma_V),
            "gamma_G": float(self.gamma_G),
            "effective_zone_volumes_m3": {
                z: float(v) for z, v in zip(ZONES, self.zone_volumes_m3)
            },
            "supply_weights": {
                z: float(w) for z, w in zip(ZONES, self.supply_weights)
            },
            "design_supply_weights": {
                z: float(w) for z, w in zip(ZONES, DESIGN_SUPPLY_WEIGHTS)
            },
            "infiltration_m3s": {
                z: float(v) for z, v in zip(ZONES, self.infiltration_m3s)
            },
            "infiltration_ach": {
                z: float(a) for z, a in zip(ZONES, ach_per_zone)
            },
            "door_exchange_m3s": float(self.door_exchange_m3s),
            "passive_off_gain": float(self.passive_off_gain),
            "damper_blend": float(self.damper_blend),
            "oa_frac_idle": float(self.oa_frac_idle),
            "oa_frac_boost": float(self.oa_frac_boost),
            "outdoor_co2_ppm": OUTDOOR_CO2_PPM,
        }

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> WellMixedRoomModel:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        zones = d["zones"]
        w = np.array([d["supply_weights"][z] for z in zones], dtype=float)
        v_inf = np.array([d["infiltration_m3s"][z] for z in zones[1:]], dtype=float)
        return cls(
            gamma_V=float(d["gamma_V"]),
            gamma_G=float(d["gamma_G"]),
            supply_weights=w,
            infiltration_perim_m3s=v_inf,
            door_exchange_m3s=float(d["door_exchange_m3s"]),
            passive_off_gain=float(d.get("passive_off_gain", 0.0)),
            damper_blend=float(d.get("damper_blend", 0.85)),
            oa_frac_idle=float(d.get("oa_frac_idle", 0.081)),
            oa_frac_boost=float(d.get("oa_frac_boost", 1.0)),
        )


# ---------------------------------------------------------------------------
# Unconstrained parameter mapping & Levenberg-Marquardt nonlinear least squares
# ---------------------------------------------------------------------------
def _sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _theta_to_model(
    theta: np.ndarray,
    use_passive_off: bool = True,
    oa_frac_idle: float = 0.081,
) -> WellMixedRoomModel:
    gamma_V = float(np.exp(np.clip(theta[0], -1.5, 1.5)))
    gamma_G = float(np.exp(np.clip(theta[1], -1.5, 1.5)))

    # Softmax centered at nominal Table-1 design airflow shares
    base_logits = np.log(DESIGN_SUPPLY_WEIGHTS / DESIGN_SUPPLY_WEIGHTS[0])
    logits = base_logits + np.concatenate(([0.0], np.clip(theta[2:6], -3.0, 3.0)))
    logits -= np.max(logits)
    w = np.exp(logits)
    w /= np.sum(w)

    v_inf_perim = np.exp(np.clip(theta[6:10], -9.0, 0.5))
    q_door = float(np.exp(np.clip(theta[10], -5.0, 2.5)))
    damper_blend = float(0.5 + 0.5 * _sigmoid(theta[11]))  # in (0.5, 1.0)
    k_off = float(np.exp(np.clip(theta[12], -5.0, 4.0))) if use_passive_off else 0.0

    return WellMixedRoomModel(
        gamma_V=gamma_V,
        gamma_G=gamma_G,
        supply_weights=w,
        infiltration_perim_m3s=v_inf_perim,
        door_exchange_m3s=q_door,
        passive_off_gain=k_off,
        damper_blend=damper_blend,
        oa_frac_idle=oa_frac_idle,
        oa_frac_boost=1.0,
    )


def _estimate_idle_oa_fraction(runs: list[RunData]) -> float:
    """Estimate median actual OA flow fraction during non-boosted override steps."""
    samples = []
    for r in runs:
        # Override runs (threshold/schedule) have small positive passive v_sup when fan is off
        is_override_run = np.median(r.v_sup[r.v_sup <= FAN_ON_FLOW_THRESHOLD_M3S]) > 1e-4
        if not is_override_run and np.all(r.boosting == 0):
            continue
        t_ret = r.t_zon @ DESIGN_SUPPLY_WEIGHTS
        mask = (r.v_sup > FAN_ON_FLOW_THRESHOLD_M3S) & (r.boosting < 0.5) & (np.abs(t_ret - r.t_oa) > 1.0)
        if np.any(mask):
            oa = np.clip((t_ret[mask] - r.t_mix[mask]) / (t_ret[mask] - r.t_oa[mask]), 0.0, 1.0)
            samples.append(oa)
    return float(np.median(np.concatenate(samples))) if samples else 0.081


def fit_room_model(
    train_runs: list[RunData],
    mode: Literal["open_loop", "one_step"] = "open_loop",
    use_passive_off: bool = True,
    reg_weight: float = 0.5,
    max_iter: int = 50,
    verbose: bool = True,
) -> WellMixedRoomModel:
    """Fit the coupled 5-zone well-mixed model via damped Gauss-Newton (Levenberg-Marquardt)."""
    oa_idle = _estimate_idle_oa_fraction(train_runs)
    nom_inf = 0.0004 * EXTERIOR_WALL_M[1:]  # ~0.013 - 0.020 m3/s per facade

    theta0 = np.zeros(13 if use_passive_off else 12, dtype=float)
    theta0[6:10] = np.log(nom_inf)
    theta0[10] = np.log(0.45)  # q_door prior [m3/s]
    theta0[11] = 1.0  # damper_blend ~ 0.86
    if use_passive_off:
        theta0[12] = np.log(10.0)

    prior_center = theta0.copy()
    prior_scale = np.array(
        [0.35, 0.35, 0.6, 0.6, 0.6, 0.6, 2.0, 2.0, 2.0, 2.0, 1.5, 2.0]
        + ([2.0] if use_passive_off else []),
        dtype=float,
    )

    def residuals(th: np.ndarray) -> np.ndarray:
        mdl = _theta_to_model(th, use_passive_off=use_passive_off, oa_frac_idle=oa_idle)
        chunks = []
        for r in train_runs:
            c_pred = mdl.simulate(r, mode=mode, oa_source="tmix")
            chunks.append((c_pred[1:] - r.co2[1:]).ravel())
        if reg_weight > 0.0:
            chunks.append(reg_weight * (th - prior_center) / prior_scale)
        return np.concatenate(chunks)

    theta = theta0.copy()
    res = residuals(theta)
    cost = 0.5 * float(res @ res)
    lam = 1e-2
    eps = 1e-5
    n_p = len(theta)
    n_data = sum((len(r.time) - 1) * 5 for r in train_runs)

    for it in range(1, max_iter + 1):
        J = np.empty((len(res), n_p), dtype=float)
        for j in range(n_p):
            th_step = theta.copy()
            th_step[j] += eps
            J[:, j] = (residuals(th_step) - res) / eps

        JTJ = J.T @ J
        grad = J.T @ res
        if np.max(np.abs(grad)) < 1e-3:
            break

        diag_damping = np.diag(np.maximum(np.diag(JTJ), 1e-4))
        accepted = False
        rel_improv = 0.0
        for _ in range(12):
            delta = -np.linalg.solve(JTJ + lam * diag_damping, grad)
            th_cand = theta + delta
            res_cand = residuals(th_cand)
            cost_cand = 0.5 * float(res_cand @ res_cand)
            if cost_cand < cost:
                rel_improv = (cost - cost_cand) / max(cost, 1.0)
                theta, res, cost = th_cand, res_cand, cost_cand
                lam = max(lam * 0.3, 1e-8)
                accepted = True
                break
            lam *= 5.0

        if verbose and (it == 1 or it % 5 == 0 or rel_improv < 1e-6):
            data_rmse = np.sqrt(2.0 * cost / n_data)
            print(f"  iter {it:2d}: approx RMSE = {data_rmse:6.2f} ppm | lambda = {lam:.2e}")
        if not accepted or rel_improv < 1e-6:
            break

    return _theta_to_model(theta, use_passive_off=use_passive_off, oa_frac_idle=oa_idle)


# ---------------------------------------------------------------------------
# Visualization & CLI Reporting
# ---------------------------------------------------------------------------
def plot_fit(
    model: WellMixedRoomModel,
    runs: list[RunData],
    out_path: str | Path,
) -> Path:
    """Plot measured vs simulated 5-zone CO2 trajectories across all simulation runs."""
    n_runs = len(runs)
    fig, axes = plt.subplots(
        n_runs,
        2,
        figsize=(15, 3.8 * n_runs),
        gridspec_kw={"width_ratios": [2.4, 1.0]},
    )
    if n_runs == 1:
        axes = np.array([axes])

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for row_idx, run in enumerate(runs):
        ax_ts, ax_sc = axes[row_idx, 0], axes[row_idx, 1]
        c_sim = model.simulate(run, mode="open_loop", oa_source="tmix")
        metrics = model.evaluate(run, oa_source="tmix")
        days = (run.time - run.time[0]) / 86400.0

        for z_idx, z in enumerate(ZONES):
            col = colors[z_idx % len(colors)]
            ax_ts.plot(
                days,
                run.co2[:, z_idx],
                color=col,
                lw=1.0,
                alpha=0.45,
            )
            ax_ts.plot(
                days,
                c_sim[:, z_idx],
                color=col,
                lw=1.5,
                ls="--",
                label=f"{z} (RMSE {metrics['per_zone_rmse_ppm'][z]:.1f})",
            )
            ax_sc.scatter(
                run.co2[:, z_idx],
                c_sim[:, z_idx],
                s=8,
                alpha=0.35,
                color=col,
                label=z,
            )

        if np.any(run.boosting > 0.5):
            ax_ts.fill_between(
                days,
                0,
                1,
                where=run.boosting > 0.5,
                color="tab:red",
                alpha=0.10,
                transform=ax_ts.get_xaxis_transform(),
                step="post",
            )

        ax_ts.set_title(
            f"{run.name}: 72h Open-Loop Rollout (solid = BOPTEST, dashed = well-mixed model) | "
            f"RMSE = {metrics['open_loop_rmse_ppm']:.1f} ppm, "
            f"R² = {metrics['open_loop_r2']:.3f}, "
            f"1-step RMSE = {metrics['one_step_rmse_ppm']:.1f} ppm",
            fontsize=10,
        )
        ax_ts.set_ylabel("Zone CO₂ [ppm]")
        ax_ts.set_xlabel("Days since start of test period")
        ax_ts.grid(True, alpha=0.25)
        ax_ts.legend(ncol=5, fontsize=8, loc="upper right")

        lo = min(float(run.co2.min()), float(c_sim.min())) - 15.0
        hi = max(float(run.co2.max()), float(c_sim.max())) + 15.0
        ax_sc.plot([lo, hi], [lo, hi], "k--", lw=1.0)
        ax_sc.set_xlim(lo, hi)
        ax_sc.set_ylim(lo, hi)
        ax_sc.set_xlabel("Measured CO₂ [ppm]")
        ax_sc.set_ylabel("Simulated CO₂ [ppm]")
        ax_sc.set_title(f"{run.name}: Parity Plot", fontsize=10)
        ax_sc.grid(True, alpha=0.25)

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _print_metrics_table(title: str, evals: list[dict[str, object]]) -> None:
    print(f"\n{title}")
    header = (
        f"  {'Run':<12}{'OpenRMSE':>10}{'OpenMAE':>10}{'R2':>8}"
        f"{'1StepRMSE':>11} | " + " ".join(f"{z:>7}" for z in ZONES)
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for m in evals:
        z_str = " ".join(f"{m['per_zone_rmse_ppm'][z]:7.2f}" for z in ZONES)
        print(
            f"  {m['run']:<12}"
            f"{m['open_loop_rmse_ppm']:10.2f}"
            f"{m['open_loop_mae_ppm']:10.2f}"
            f"{m['open_loop_r2']:8.4f}"
            f"{m['one_step_rmse_ppm']:11.2f} | {z_str}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("logs/experiments"),
        help="Directory containing simulated BOPTEST CSV logs",
    )
    parser.add_argument(
        "--runs",
        nargs="*",
        default=["baseline", "threshold", "schedule"],
        help="CSV stem names inside --data-dir to load",
    )
    parser.add_argument(
        "--mode",
        choices=["open_loop", "one_step"],
        default="open_loop",
        help="Training objective: full multi-step open-loop trajectory or 1-step-ahead error",
    )
    parser.add_argument(
        "--no-passive-off",
        action="store_true",
        help="Disable fan-off passive open-damper cross-ventilation term",
    )
    parser.add_argument(
        "--no-cv",
        action="store_true",
        help="Skip leave-one-experiment-out cross-validation",
    )
    parser.add_argument(
        "--out-model",
        type=Path,
        default=Path("fitted_room_model.json"),
        help="Output JSON path for fitted model parameters",
    )
    parser.add_argument(
        "--out-plot",
        type=Path,
        default=Path("plots/well_mixed_room_fit.png"),
        help="Output PNG path for diagnostic plots",
    )
    args = parser.parse_args()

    runs = [RunData.from_csv(args.data_dir / f"{name}.csv", name=name) for name in args.runs]
    print(f"Loaded {len(runs)} simulation logs from {args.data_dir}:")
    for r in runs:
        dt_s = float(np.median(np.diff(r.time)))
        dur_d = (r.time[-1] - r.time[0] + dt_s) / 86400.0
        print(f"  - {r.name}: {len(r.time)} steps, dt = {dt_s:.0f} s ({dur_d:.2f} days)")

    # 1) Unfitted first-principles nominal model comparison
    nom_model = WellMixedRoomModel.nominal()
    _print_metrics_table(
        "1. Unfitted First-Principles Nominal Model (PDF parameters only):",
        [nom_model.evaluate(r) for r in runs],
    )

    # 2) Leave-One-Experiment-Out Cross-Validation (out-of-sample test)
    use_passive = not args.no_passive_off
    if not args.no_cv and len(runs) >= 2:
        cv_evals = []
        for idx, held_out in enumerate(runs):
            train_subset = [r for j, r in enumerate(runs) if j != idx]
            cv_mdl = fit_room_model(
                train_subset,
                mode=args.mode,
                use_passive_off=use_passive,
                verbose=False,
            )
            cv_evals.append(cv_mdl.evaluate(held_out))
        _print_metrics_table(
            "2. Out-of-Sample Cross-Validation (Leave-One-Experiment-Out, 72h Open-Loop):",
            cv_evals,
        )

    # 3) Fit final model on all available runs
    print("\n3. Fitting Coupled 5-Zone Well-Mixed Model on All Runs:")
    fitted = fit_room_model(
        runs,
        mode=args.mode,
        use_passive_off=use_passive,
        verbose=True,
    )
    _print_metrics_table(
        "Fitted Model Performance Across All Experiments (ppm):",
        [fitted.evaluate(r) for r in runs],
    )

    #Also report command-only evaluation on override controllers (threshold, schedule)
    override_runs = [r for r in runs if r.name in ("threshold", "schedule")]
    if override_runs:
        _print_metrics_table(
            "Command-Only Mode (using only `boosting` damper state, without T_mix):",
            [fitted.evaluate(r, oa_source="command") for r in override_runs],
        )

    # Print physical parameter summary
    info = fitted.to_dict()
    print("\nFitted Physical Parameters:")
    print(f"  Effective air volume multiplier gamma_V : {fitted.gamma_V:.4f} (nominal = 1.0000)")
    print(f"  Occupant CO2 generation scale  gamma_G : {fitted.gamma_G:.4f} (nominal = 1.0000)")
    print(f"  Internal doorway exchange      q_door  : {fitted.door_exchange_m3s:.3f} m3/s per 10m x 2.1m opening")
    print(f"  Damper stroke step weight      blend   : {fitted.damper_blend:.3f}")
    if use_passive:
        print(f"  Fan-off open-damper wind gain  k_off   : {fitted.passive_off_gain:.2f}")
    print(f"  Inferred idle OA flow fraction (yOA=0.3): {fitted.oa_frac_idle:.4f}")
    print("\n  Zone parameters:")
    print(f"    {'Zone':<6}{'V_eff [m3]':>12}{'w_fit':>10}{'w_design':>10}{'V_inf [m3/s]':>14}{'Inf [ACH]':>11}")
    for z in ZONES:
        print(
            f"    {z:<6}"
            f"{info['effective_zone_volumes_m3'][z]:12.1f}"
            f"{info['supply_weights'][z]:10.4f}"
            f"{info['design_supply_weights'][z]:10.4f}"
            f"{info['infiltration_m3s'][z]:14.4f}"
            f"{info['infiltration_ach'][z]:11.3f}"
        )

    fitted.save_json(args.out_model)
    plot_path = plot_fit(fitted, runs, args.out_plot)
    print(f"\nSaved fitted parameters to {args.out_model}")
    print(f"Saved diagnostic plot to   {plot_path}")


if __name__ == "__main__":
    main()
