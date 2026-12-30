#!/usr/bin/env python3
"""
Stable-Baselines3 (SAC) training script for joint CO2 ventilation and supply
air temperature reset control on the BOPTEST `multizone_office_simple_air`
test case, with `SubprocVecEnv` support for parallel BOPTEST workers
(`docker compose up -d --scale worker=N`).

Environment design:
  - Action (2D continuous, normalized to [-1, 1]):
      1. Outdoor-air damper position `yOA` in [0, 1], with return damper
         coupled as `yRet = 1 - yOA` (matching `main.py`).
      2. AHU supply air temperature setpoint `TSupSet` in [12 C, 24 C]
         ([285.15 K, 297.15 K] by default), allowing the agent to reduce OA in
         winter without triggering the baseline 12 C chiller cooling loop.
      By default (`gate_unoccupied=True`), overrides are only active during
      HVAC occupied hours (06:00-19:00); outside occupied hours, all three
      overrides are explicitly deactivated and unoccupied steps are collapsed
      (fast-forwarded internally in `reset()`/`step()`) so baseline zero-OA
      setback and 35 C morning warm-up run untouched while SAC only trains on
      actionable occupied transitions.
  - Observations (23 features, all normalized to [-1, 1]):
      * Cyclic time of day: sin(2*pi*t/86400), cos(2*pi*t/86400)
      * 5 zone CO2 concentrations [ppm]
      * 5 zone air temperatures [K]
      * AHU supply airflow [m3/s], return air temp [K], mixed air temp [K],
        supply air temp [K]
      * Outdoor dry-bulb temperature [K]
      * BOPTEST forecasts: Core occupancy at t+0, t+1h, t+2h; TDryBul at t+1h
      * Previous effective OA damper command and previous TSupSet
  - Reward:
      Incremental negative weighted BOPTEST KPIs plus smooth CO2 margin and
      normalized 2D action-smoothness shaping:
        -(w_cost * d_cost_tot + w_tdis * d_tdis_tot + w_idis * d_idis_tot)
        - r_co2_margin - r_smooth

Usage examples:
    # Single worker smoke test (default)
    python train_agent.py

    # Parallel training across 8 BOPTEST workers (`docker compose up -d --scale worker=8`)
    python train_agent.py --n-envs 8 --timesteps 20000 --random-start --episode-hours 72 --warmup-hours 12
"""

import argparse
from collections import OrderedDict
import csv
import json
import math
from pathlib import Path
import random
import sys
import time

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "boptestGymService"))

from boptestGymEnv import BoptestGymEnv, NormalizedActionWrapper  # noqa: E402
from main import (  # noqa: E402
    Boptest,
    LOG_POINTS,
    OCC_END_H,
    OCC_START_H,
    TOTAL_FLOOR_AREA_M2,
    ZONES,
    save_kpi_sidecar,
    summarize,
)

URL = "http://127.0.0.1:8000"
TESTCASE = "multizone_office_simple_air"

START_TIME = 19 * 24 * 3600       # Day 19 (aligns with peak_heat_day in baseline.csv)
EXCLUDING_PERIODS = [(18 * 24 * 3600, 23 * 24 * 3600)]  # Hold out peak_heat_day when --random-start
EPISODE_LENGTH = 24 * 3600        # 1 day (96 steps at 900 s)
WARMUP_PERIOD = 24 * 3600         # 1 day warmup
STEP_PERIOD = 900                 # 15 min control step

# Action bounds for occupied AHU supply air temperature reset [K] (12 C - 24 C)
TSUP_MIN_C = 12.0
TSUP_MAX_C = 24.0
TSUP_MIN_K = TSUP_MIN_C + 273.15  # 285.15 K (baseline occupied TSupSet)
TSUP_MAX_K = TSUP_MAX_C + 273.15  # 297.15 K (upper occupied comfort limit)

# Reward weights (calibrated so 100 kWh ~= 2.83, 1 Kh/z ~= 1.0, 100 ppm*h/z ~= 2.0)
W_COST = 500.0
W_TDIS = 1.0
W_IDIS = 0.02
W_CO2_MARGIN = 0.05               # Soft early-warning shaping near UpperCO2
CO2_MARGIN_PPM = 50.0             # Margin width below UpperCO2 [ppm]
DEFAULT_UPPER_CO2_PPM = 894.0     # BOPTEST multizone_office_simple_air UpperCO2[*]
W_SMOOTH = 0.02                   # Normalized 2D action slew-rate penalty

# SAC defaults
TOTAL_TIMESTEPS = 500
LEARNING_STARTS = 100
BATCH_SIZE = 64
SEED = 42

MODEL_PATH = ROOT / "models" / "sac_smoke"
EVAL_CSV_PATH = ROOT / "logs" / "experiments" / "sac_smoke.csv"

ACTIONS = ["hvac_oveAhu_yOA_u", "hvac_oveAhu_TSupSet_u"]

# Base observations validated and fetched by BoptestGymEnv.
# Note: `time` MUST be the first key so BoptestGymEnv applies modulo upper_obs_bounds[0].
OBSERVATIONS = OrderedDict(
    [
        ("time", (0.0, 86400.0)),
        # 5 zone CO2 concentrations [ppm]
        ("hvac_reaZonCor_CO2Zon_y", (350.0, 1500.0)),
        ("hvac_reaZonEas_CO2Zon_y", (350.0, 1500.0)),
        ("hvac_reaZonNor_CO2Zon_y", (350.0, 1500.0)),
        ("hvac_reaZonSou_CO2Zon_y", (350.0, 1500.0)),
        ("hvac_reaZonWes_CO2Zon_y", (350.0, 1500.0)),
        # 5 zone air temperatures [K] (12 C - 30 C)
        ("hvac_reaZonCor_TZon_y", (285.15, 303.15)),
        ("hvac_reaZonEas_TZon_y", (285.15, 303.15)),
        ("hvac_reaZonNor_TZon_y", (285.15, 303.15)),
        ("hvac_reaZonSou_TZon_y", (285.15, 303.15)),
        ("hvac_reaZonWes_TZon_y", (285.15, 303.15)),
        # AHU airflow & temperatures (return, mixed, supply)
        ("hvac_reaAhu_V_flow_sup_y", (0.0, 6.0)),
        ("hvac_reaAhu_TRet_y", (285.15, 303.15)),
        ("hvac_reaAhu_TMix_y", (263.15, 308.15)),
        ("hvac_reaAhu_TSup_y", (283.15, 313.15)),
        # Outdoor dry-bulb temperature [K]
        ("weaSta_reaWeaTDryBul_y", (243.15, 323.15)),
    ]
)

# Extra step-period-independent features appended by OfficeCO2Env:
#   - Core occupancy forecast at t+0, t+1h, t+2h [people] (design peak ~49.2)
#   - Outdoor dry-bulb forecast at t+1h [K]
#   - Previous effective OA damper command [0, 1]
#   - Previous effective supply air temp setpoint [K]
def build_extra_obs_bounds(
    tsup_min_k: float = TSUP_MIN_K,
    tsup_max_k: float = TSUP_MAX_K,
) -> OrderedDict[str, tuple[float, float]]:
    return OrderedDict(
        [
            ("occ_cor_0h", (0.0, 55.0)),
            ("occ_cor_1h", (0.0, 55.0)),
            ("occ_cor_2h", (0.0, 55.0)),
            ("tdry_1h", (243.15, 323.15)),
            ("prev_oa", (0.0, 1.0)),
            ("prev_tsup_set", (float(tsup_min_k), float(tsup_max_k))),
        ]
    )


EXTRA_OBS_BOUNDS = build_extra_obs_bounds()

FORECAST_POINTS = ["Occupancy[cor]", "UpperCO2[cor]", "TDryBul"]
FORECAST_HORIZON_S = 2 * 3600
FORECAST_INTERVAL_S = 3600


def is_occupied_time(time_s: float) -> bool:
    """Return True when `time_s` falls inside the documented HVAC occupied period (06:00-19:00)."""
    hour = (float(time_s) % 86400.0) / 3600.0
    return OCC_START_H <= hour < OCC_END_H


def ahu_command(
    oa: float,
    tsup_set_k: float,
    active: bool,
    tsup_min_k: float = TSUP_MIN_K,
    tsup_max_k: float = TSUP_MAX_K,
) -> dict[str, float]:
    """Build BOPTEST OA/return damper + TSupSet inputs; explicitly deactivate when `active=False`."""
    if not active:
        return {
            "hvac_oveAhu_yOA_activate": 0.0,
            "hvac_oveAhu_yRet_activate": 0.0,
            "hvac_oveAhu_TSupSet_activate": 0.0,
        }
    oa = float(np.clip(oa, 0.0, 1.0))
    tsup_set_k = float(np.clip(tsup_set_k, tsup_min_k, tsup_max_k))
    return {
        "hvac_oveAhu_yOA_u": oa,
        "hvac_oveAhu_yOA_activate": 1.0,
        "hvac_oveAhu_yRet_u": 1.0 - oa,
        "hvac_oveAhu_yRet_activate": 1.0,
        "hvac_oveAhu_TSupSet_u": tsup_set_k,
        "hvac_oveAhu_TSupSet_activate": 1.0,
    }


def query_forecast_features(
    bop: Boptest,
    fallback_tdry: float = 283.15,
) -> tuple[float, float, float, float, float]:
    """Query BOPTEST for step-independent 0h/1h/2h occupancy, 1h TDryBul, and UpperCO2."""
    fc = bop.forecast(
        point_names=FORECAST_POINTS,
        horizon=FORECAST_HORIZON_S,
        interval=FORECAST_INTERVAL_S,
    )

    occ = fc.get("Occupancy[cor]") or [0.0, 0.0, 0.0]
    occ_0h = float(occ[0]) if len(occ) > 0 else 0.0
    occ_1h = float(occ[1]) if len(occ) > 1 else occ_0h
    occ_2h = float(occ[2]) if len(occ) > 2 else occ_1h

    tdry = fc.get("TDryBul") or [fallback_tdry, fallback_tdry]
    tdry_1h = float(tdry[1]) if len(tdry) > 1 else float(tdry[0])

    upper_co2_series = fc.get("UpperCO2[cor]") or [DEFAULT_UPPER_CO2_PPM]
    upper_co2 = float(upper_co2_series[0]) if len(upper_co2_series) > 0 else DEFAULT_UPPER_CO2_PPM
    return occ_0h, occ_1h, occ_2h, tdry_1h, upper_co2


def normalize_raw_observation(
    raw_obs: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
) -> np.ndarray:
    """Replace raw time (index 0) with cyclic [sin, cos] and scale remaining features to [-1, 1]."""
    raw = np.asarray(raw_obs, dtype=np.float32)
    angle = 2.0 * math.pi * float(raw[0]) / float(high[0])
    time_cyc = np.array([math.sin(angle), math.cos(angle)], dtype=np.float32)
    rest = 2.0 * (raw[1:] - low[1:]) / (high[1:] - low[1:]) - 1.0
    rest = np.clip(rest, -1.0, 1.0).astype(np.float32)
    return np.concatenate([time_cyc, rest])


class OfficeCO2Env(BoptestGymEnv):
    """BoptestGymEnv with joint [yOA, TSupSet] control, unoccupied gating, rich obs, and shaped KPI reward."""

    def __init__(
        self,
        *args,
        tsup_min_k: float = TSUP_MIN_K,
        tsup_max_k: float = TSUP_MAX_K,
        w_cost: float = W_COST,
        w_tdis: float = W_TDIS,
        w_idis: float = W_IDIS,
        w_co2_margin: float = W_CO2_MARGIN,
        co2_margin_ppm: float = CO2_MARGIN_PPM,
        w_smooth: float = W_SMOOTH,
        gate_unoccupied: bool = True,
        **kwargs,
    ):
        if tsup_min_k >= tsup_max_k:
            raise ValueError("tsup_min_k must be smaller than tsup_max_k")
        self.tsup_min_k = float(tsup_min_k)
        self.tsup_max_k = float(tsup_max_k)
        self.w_cost = float(w_cost)
        self.w_tdis = float(w_tdis)
        self.w_idis = float(w_idis)
        self.w_co2_margin = float(w_co2_margin)
        self.co2_margin_ppm = float(co2_margin_ppm)
        self.w_smooth = float(w_smooth)
        self.gate_unoccupied = bool(gate_unoccupied)

        self.last_res: dict = {}
        self.last_action_res: dict = {}
        self.last_skipped_res: list[dict] = []
        self._prev_oa: float = 0.0
        self._prev_tsup_set: float = self.tsup_min_k
        self._prev_override_active: bool = False
        self._upper_co2_ppm: float = DEFAULT_UPPER_CO2_PPM
        self._prev_kpis: dict[str, float] = {"cost_tot": 0.0, "tdis_tot": 0.0, "idis_tot": 0.0}
        self._last_reward_terms: dict[str, float] = {}
        self.episode_reward_terms: dict[str, float] = {}
        self._stopped = False

        super().__init__(*args, **kwargs)
        self._bop = Boptest(self.url, testid=self.testid)

        # Restrict occupied TSupSet action bounds to [tsup_min_k, tsup_max_k] (default 12-24 C)
        # so NormalizedActionWrapper maps [-1, 1] directly to the useful occupied range.
        self.lower_act_bounds = [0.0, self.tsup_min_k]
        self.upper_act_bounds = [1.0, self.tsup_max_k]
        self.action_space = spaces.Box(
            low=np.array(self.lower_act_bounds, dtype=np.float32),
            high=np.array(self.upper_act_bounds, dtype=np.float32),
            dtype=np.float32,
        )

        # Extend observation_space with the 6 extra features (forecasts + prev_oa + prev_tsup_set)
        extra_bounds = build_extra_obs_bounds(self.tsup_min_k, self.tsup_max_k)
        self.observations.extend(list(extra_bounds.keys()))
        self.lower_obs_bounds.extend([b[0] for b in extra_bounds.values()])
        self.upper_obs_bounds.extend([b[1] for b in extra_bounds.values()])
        self.observation_space = spaces.Box(
            low=np.array(self.lower_obs_bounds, dtype=np.float32),
            high=np.array(self.upper_obs_bounds, dtype=np.float32),
            dtype=np.float32,
        )

    def _sync_kpis(self) -> None:
        """Sync KPI baseline to current BOPTEST cumulative KPIs (excluding skipped unoccupied steps)."""
        kpis = self.get_kpis()
        cost = float(kpis.get("cost_tot") or 0.0)
        tdis = float(kpis.get("tdis_tot") or 0.0)
        idis = float(kpis.get("idis_tot") or 0.0)
        self._prev_kpis = {"cost_tot": cost, "tdis_tot": tdis, "idis_tot": idis}
        self.objective_integrand = (
            self.w_cost * cost + self.w_tdis * tdis + self.w_idis * idis
        )

    def _advance_unoccupied(self, res: dict) -> tuple[dict, list[dict]]:
        """Fast-forward BOPTEST under baseline control while outside occupied hours."""
        skipped: list[dict] = []
        if not self.gate_unoccupied:
            return res, skipped

        u_inactive = ahu_command(
            0.0,
            self.tsup_min_k,
            active=False,
            tsup_min_k=self.tsup_min_k,
            tsup_max_k=self.tsup_max_k,
        )
        while not is_occupied_time(res["time"]) and not self.compute_truncated(res, 0.0):
            res = self._bop.advance(u_inactive)
            skipped.append(res)

        if skipped:
            self.last_res = res
            self._prev_oa = 0.0
            self._prev_tsup_set = self.tsup_min_k
            self._prev_override_active = False
            self._sync_kpis()

        return res, skipped

    def reset(self, seed=None, options=None):
        self._prev_oa = 0.0
        self._prev_tsup_set = self.tsup_min_k
        self._prev_override_active = False
        self._upper_co2_ppm = DEFAULT_UPPER_CO2_PPM
        self._prev_kpis = {"cost_tot": 0.0, "tdis_tot": 0.0, "idis_tot": 0.0}
        self._last_reward_terms = {}
        self.last_action_res = {}
        self.last_skipped_res = []
        self.episode_reward_terms = {
            "cost": 0.0,
            "tdis": 0.0,
            "idis": 0.0,
            "co2_margin": 0.0,
            "smooth": 0.0,
            "total": 0.0,
        }
        obs, info = super().reset(seed=seed, options=options)
        if self.gate_unoccupied and self.last_res and not is_occupied_time(self.last_res["time"]):
            res, skipped = self._advance_unoccupied(self.last_res)
            self.last_skipped_res = skipped
            if skipped:
                obs = self.get_observations(res)
                info = dict(info)
                info["skipped_steps"] = len(skipped)
        return obs, info

    def get_observations(self, res):
        self.last_res = res
        base_obs = super().get_observations(res)
        fallback_tdry = float(res.get("weaSta_reaWeaTDryBul_y", 283.15))
        occ_0h, occ_1h, occ_2h, tdry_1h, upper_co2 = query_forecast_features(
            self._bop, fallback_tdry=fallback_tdry
        )
        self._upper_co2_ppm = upper_co2
        extra = np.array(
            [occ_0h, occ_1h, occ_2h, tdry_1h, self._prev_oa, self._prev_tsup_set],
            dtype=np.float32,
        )
        return np.concatenate([base_obs, extra]).astype(np.float32)

    def step(self, action):
        oa_cmd = float(np.clip(action[0], 0.0, 1.0))
        tsup_cmd = float(np.clip(action[1], self.tsup_min_k, self.tsup_max_k))
        step_time_s = float(self.last_res.get("time", self.start_time))
        occupied_start = is_occupied_time(step_time_s)
        override_active = (not self.gate_unoccupied) or occupied_start

        u = ahu_command(
            oa_cmd,
            tsup_cmd,
            active=override_active,
            tsup_min_k=self.tsup_min_k,
            tsup_max_k=self.tsup_max_k,
        )
        res = self._bop.advance(u)
        self.last_res = res
        self.last_action_res = res
        self.last_skipped_res = []

        effective_oa = oa_cmd if override_active else 0.0
        effective_tsup = tsup_cmd if override_active else self.tsup_min_k
        prev_oa = self._prev_oa
        prev_tsup = self._prev_tsup_set
        prev_active = self._prev_override_active

        reward = self._compute_step_reward(
            res=res,
            effective_oa=effective_oa,
            effective_tsup=effective_tsup,
            prev_oa=prev_oa,
            prev_tsup=prev_tsup,
            override_active=override_active,
            prev_override_active=prev_active,
        )
        self.episode_rewards.append(reward)

        self._prev_oa = effective_oa
        self._prev_tsup_set = effective_tsup
        self._prev_override_active = override_active

        terminated = self.compute_terminated(res, reward)
        truncated = self.compute_truncated(res, reward)

        if self.gate_unoccupied and not (terminated or truncated) and not is_occupied_time(res["time"]):
            res, skipped = self._advance_unoccupied(res)
            self.last_skipped_res = skipped
            terminated = self.compute_terminated(res, reward)
            truncated = self.compute_truncated(res, reward)

        observations = self.get_observations(res)
        info = {
            "oa_u": effective_oa,
            "oa_cmd": oa_cmd,
            "tsup_set_k": effective_tsup if override_active else float("nan"),
            "tsup_set_c": (effective_tsup - 273.15) if override_active else float("nan"),
            "tsup_cmd_c": tsup_cmd - 273.15,
            "override_active": override_active,
            "skipped_steps": len(self.last_skipped_res),
            "reward_terms": dict(self._last_reward_terms),
        }

        if (terminated or truncated) and self.render_episodes:
            self.render()

        return observations, reward, terminated, truncated, info

    def _compute_step_reward(
        self,
        res: dict,
        effective_oa: float,
        effective_tsup: float,
        prev_oa: float,
        prev_tsup: float,
        override_active: bool,
        prev_override_active: bool,
    ) -> float:
        kpis = self.get_kpis()
        cost = float(kpis.get("cost_tot") or 0.0)
        tdis = float(kpis.get("tdis_tot") or 0.0)
        idis = float(kpis.get("idis_tot") or 0.0)

        d_cost = cost - self._prev_kpis["cost_tot"]
        d_tdis = tdis - self._prev_kpis["tdis_tot"]
        d_idis = idis - self._prev_kpis["idis_tot"]
        self._prev_kpis = {"cost_tot": cost, "tdis_tot": tdis, "idis_tot": idis}

        r_cost = -self.w_cost * d_cost
        r_tdis = -self.w_tdis * d_tdis
        r_idis = -self.w_idis * d_idis

        # Keep BOPTEST-Gym's cumulative objective_integrand updated for compatibility
        self.objective_integrand = (
            self.w_cost * cost + self.w_tdis * tdis + self.w_idis * idis
        )

        # Soft early-warning CO2 margin penalty below UpperCO2 during occupied hours
        r_co2_margin = 0.0
        if self.w_co2_margin > 0.0 and self.co2_margin_ppm > 0.0 and is_occupied_time(res["time"]):
            co2_max = max(
                (float(res[f"hvac_reaZon{z}_CO2Zon_y"]) for z in ZONES if f"hvac_reaZon{z}_CO2Zon_y" in res),
                default=0.0,
            )
            margin_start = self._upper_co2_ppm - self.co2_margin_ppm
            if co2_max > margin_start:
                frac = min((co2_max - margin_start) / self.co2_margin_ppm, 1.0)
                dt_h = self.step_period / 3600.0
                r_co2_margin = -self.w_co2_margin * (frac ** 2) * dt_h

        # Normalized 2D action smoothness penalty (consecutive active occupied steps only)
        r_smooth = 0.0
        if self.w_smooth > 0.0 and override_active and prev_override_active:
            d_oa = effective_oa - prev_oa
            d_tsup_norm = (effective_tsup - prev_tsup) / (self.tsup_max_k - self.tsup_min_k)
            r_smooth = -self.w_smooth * (d_oa ** 2 + d_tsup_norm ** 2)

        total = float(r_cost + r_tdis + r_idis + r_co2_margin + r_smooth)
        self._last_reward_terms = {
            "cost": float(r_cost),
            "tdis": float(r_tdis),
            "idis": float(r_idis),
            "co2_margin": float(r_co2_margin),
            "smooth": float(r_smooth),
            "total": total,
        }
        for k, v in self._last_reward_terms.items():
            self.episode_reward_terms[k] = self.episode_reward_terms.get(k, 0.0) + v
        return total

    def get_kpis(self):
        return self._bop.kpi()

    def get_reward(self):
        # Kept for BoptestGymEnv.get_summary() introspection compatibility
        return float(self._last_reward_terms.get("total", 0.0))

    def stop(self):
        if self._stopped or not getattr(self, "_bop", None):
            return
        self._stopped = True
        self._bop.stop()

    def close(self):
        self.stop()
        super().close()


class NormalizedObsWrapper(gym.ObservationWrapper):
    """Encode raw time (index 0) as cyclic [sin, cos] and scale all other obs to [-1, 1]."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        assert isinstance(env.observation_space, spaces.Box)
        self._low = env.observation_space.low.astype(np.float32)
        self._high = env.observation_space.high.astype(np.float32)
        n_out = env.observation_space.shape[0] + 1  # time (1) -> sin, cos (2)
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(n_out,),
            dtype=np.float32,
        )

    def observation(self, observation):
        return normalize_raw_observation(observation, self._low, self._high)


def make_env(
    url: str = URL,
    start_time: int = START_TIME,
    random_start_time: bool = False,
    excluding_periods: list[tuple[int, int]] | None = None,
    max_episode_length: int = EPISODE_LENGTH,
    warmup_period: int = WARMUP_PERIOD,
    step_period: int = STEP_PERIOD,
    tsup_min_k: float = TSUP_MIN_K,
    tsup_max_k: float = TSUP_MAX_K,
    w_cost: float = W_COST,
    w_tdis: float = W_TDIS,
    w_idis: float = W_IDIS,
    w_co2_margin: float = W_CO2_MARGIN,
    co2_margin_ppm: float = CO2_MARGIN_PPM,
    w_smooth: float = W_SMOOTH,
    gate_unoccupied: bool = True,
) -> gym.Env:
    env = OfficeCO2Env(
        url=url,
        testcase=TESTCASE,
        actions=list(ACTIONS),
        observations=OBSERVATIONS,
        random_start_time=random_start_time,
        excluding_periods=excluding_periods,
        start_time=start_time,
        max_episode_length=max_episode_length,
        warmup_period=warmup_period,
        step_period=step_period,
        tsup_min_k=tsup_min_k,
        tsup_max_k=tsup_max_k,
        w_cost=w_cost,
        w_tdis=w_tdis,
        w_idis=w_idis,
        w_co2_margin=w_co2_margin,
        co2_margin_ppm=co2_margin_ppm,
        w_smooth=w_smooth,
        gate_unoccupied=gate_unoccupied,
    )
    env = NormalizedObsWrapper(env)
    env = NormalizedActionWrapper(env)
    return env


class _EnvFactory:
    """Picklable top-level factory for Windows SubprocVecEnv workers."""

    def __init__(self, rank: int, seed: int, stagger_s: float, env_kwargs: dict):
        self.rank = rank
        self.seed = seed
        self.stagger_s = stagger_s
        self.env_kwargs = env_kwargs

    def __call__(self) -> gym.Env:
        # Stagger simultaneous /select calls across parallel BOPTEST workers
        if self.rank > 0 and self.stagger_s > 0:
            time.sleep(self.rank * self.stagger_s)
        random.seed(self.seed + self.rank)
        np.random.seed(self.seed + self.rank)
        return make_env(**self.env_kwargs)


def make_vec_env(
    n_envs: int,
    seed: int = SEED,
    stagger_s: float = 0.5,
    **env_kwargs,
) -> VecMonitor:
    """Create a DummyVecEnv (n_envs=1) or SubprocVecEnv (n_envs>1) wrapped in VecMonitor."""
    fns = [_EnvFactory(rank, seed, stagger_s, env_kwargs) for rank in range(n_envs)]
    vec_env = SubprocVecEnv(fns) if n_envs > 1 else DummyVecEnv(fns)
    return VecMonitor(vec_env)


def _build_eval_row(
    meas: dict,
    oa_u: float,
    tsup_c: float,
    override_active: bool,
    step_kpi: dict | None = None,
) -> dict:
    row = {
        "time": meas["time"],
        "boosting": int(override_active and oa_u > 0.5),
        "oa_u": oa_u,
        "tsup_set_c": float(tsup_c) if override_active else "",
        "override_active": int(override_active),
        "co2_max": max(
            (meas[f"hvac_reaZon{z}_CO2Zon_y"] for z in ZONES),
            default=float("nan"),
        ),
    }
    if step_kpi is not None:
        ener_tot = step_kpi.get("ener_tot")
        row["kpi_ener_kWh"] = (
            float(ener_tot) * TOTAL_FLOOR_AREA_M2 if ener_tot is not None else ""
        )
        row["kpi_tdis"] = (
            float(step_kpi["tdis_tot"]) if step_kpi.get("tdis_tot") is not None else ""
        )
        row["kpi_idis"] = (
            float(step_kpi["idis_tot"]) if step_kpi.get("idis_tot") is not None else ""
        )
    for point in LOG_POINTS:
        row[point] = meas.get(point, "")
    return row


def evaluate_and_log(model: SAC, env: gym.Env, csv_path: Path) -> tuple[float, dict]:
    """Run one deterministic episode and save a CSV compatible with plot_results.py."""
    obs, _ = env.reset()
    terminated = False
    truncated = False
    total_reward = 0.0
    rl_steps = 0
    oa_actions: list[float] = []
    oa_active_actions: list[float] = []
    tsup_active_c: list[float] = []
    rows: list[dict] = []

    for skipped_meas in getattr(env.unwrapped, "last_skipped_res", []):
        oa_actions.append(0.0)
        rows.append(
            _build_eval_row(skipped_meas, oa_u=0.0, tsup_c=float("nan"), override_active=False)
        )

    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        rl_steps += 1
        total_reward += float(reward)
        oa_u = float(info["oa_u"])
        override_active = bool(info.get("override_active", True))
        tsup_c = info.get("tsup_set_c", float("nan"))
        oa_actions.append(oa_u)
        if override_active:
            oa_active_actions.append(oa_u)
            tsup_active_c.append(float(tsup_c))

        action_meas = getattr(env.unwrapped, "last_action_res", None) or env.unwrapped.last_res
        rows.append(
            _build_eval_row(
                action_meas, oa_u=oa_u, tsup_c=tsup_c, override_active=override_active
            )
        )
        for skipped_meas in getattr(env.unwrapped, "last_skipped_res", []):
            oa_actions.append(0.0)
            rows.append(
                _build_eval_row(skipped_meas, oa_u=0.0, tsup_c=float("nan"), override_active=False)
            )

    kpis = env.unwrapped.get_kpis()
    reward_terms = getattr(env.unwrapped, "episode_reward_terms", {})

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    kpi_path = save_kpi_sidecar(
        csv_path,
        kpis,
        meta={
            "controller": "sac_eval",
            "step": getattr(env.unwrapped, "step_period", STEP_PERIOD),
            "floor_area_m2": TOTAL_FLOOR_AREA_M2,
        },
    )

    print(f"\nEvaluation finished ({len(rows)} sim steps, {rl_steps} RL steps):")
    print(f"  Episode return : {total_reward:.3f}")
    if reward_terms:
        terms_str = " | ".join(f"{k}={v:.3f}" for k, v in reward_terms.items())
        print(f"  Reward terms   : {terms_str}")
    print(
        f"  Mean OA damper : {np.mean(oa_actions):.3f} overall "
        f"(min={np.min(oa_actions):.3f}, max={np.max(oa_actions):.3f})"
    )
    if oa_active_actions:
        print(
            f"  Occupied OA    : {np.mean(oa_active_actions):.3f} "
            f"(min={np.min(oa_active_actions):.3f}, max={np.max(oa_active_actions):.3f}, "
            f"active {len(oa_active_actions)}/{len(oa_actions)} steps)"
        )
    if tsup_active_c:
        print(
            f"  Occupied TSup  : {np.mean(tsup_active_c):.2f} C "
            f"(min={np.min(tsup_active_c):.2f} C, max={np.max(tsup_active_c):.2f} C)"
        )
    print(f"  BOPTEST KPIs   :\n{json.dumps(kpis, indent=2)}")
    print(f"  Eval CSV saved : {csv_path}")
    if kpi_path:
        print(f"  Eval KPIs saved: {kpi_path}")
    return total_reward, kpis


def run_sac_scenario(
    model_path: str | Path = MODEL_PATH,
    url: str = URL,
    period: str = "peak_heat_day",
    price: str = "constant",
    days: float = 3.0,
    step: int = STEP_PERIOD,
    tsup_min_k: float = TSUP_MIN_K,
    tsup_max_k: float = TSUP_MAX_K,
    gate_unoccupied: bool = True,
    out: str | Path | None = EVAL_CSV_PATH,
    record_step_kpis: bool = False,
    verbose: bool = True,
) -> tuple[list[dict], dict]:
    """Evaluate a trained 2D [yOA, TSupSet] SAC checkpoint on a BOPTEST named scenario.

    Uses the exact same observation features, cyclic time encoding, normalization,
    action scaling, and unoccupied gating as `OfficeCO2Env`.
    """
    model = SAC.load(model_path)
    base_keys = list(OBSERVATIONS.keys())
    extra_bounds = build_extra_obs_bounds(tsup_min_k, tsup_max_k)
    all_bounds = list(OBSERVATIONS.values()) + list(extra_bounds.values())
    obs_low = np.array([b[0] for b in all_bounds], dtype=np.float32)
    obs_high = np.array([b[1] for b in all_bounds], dtype=np.float32)

    bop = Boptest(url)
    bop.select()
    if verbose:
        print(f"Test id: {bop.testid}  ({bop.name()})")

    rows: list[dict] = []
    prev_oa = 0.0
    prev_tsup = float(tsup_min_k)
    t0_wall = time.time()
    try:
        init = bop.set_scenario(period, price)
        meas = init.get("time_period") if isinstance(init.get("time_period"), dict) else {}
        bop.set_step(step)

        horizon = days * 86400.0
        t0 = meas.get("time")
        while True:
            if meas and all((k == "time" or k in meas) for k in base_keys):
                step_time_s = float(meas["time"])
                override_active = (not gate_unoccupied) or is_occupied_time(step_time_s)
                if override_active:
                    fallback_tdry = float(meas.get("weaSta_reaWeaTDryBul_y", 283.15))
                    occ_0h, occ_1h, occ_2h, tdry_1h, _ = query_forecast_features(
                        bop, fallback_tdry=fallback_tdry
                    )
                    base_vals = [
                        step_time_s % float(obs_high[0]) if k == "time" else float(meas[k])
                        for k in base_keys
                    ]
                    raw = np.array(
                        base_vals + [occ_0h, occ_1h, occ_2h, tdry_1h, prev_oa, prev_tsup],
                        dtype=np.float32,
                    )
                    obs = normalize_raw_observation(raw, obs_low, obs_high)
                    action, _ = model.predict(obs, deterministic=True)
                    oa_u = float(np.clip(0.5 * (float(action[0]) + 1.0), 0.0, 1.0))
                    tsup_k = float(
                        np.clip(
                            tsup_min_k + 0.5 * (float(action[1]) + 1.0) * (tsup_max_k - tsup_min_k),
                            tsup_min_k,
                            tsup_max_k,
                        )
                    )
                else:
                    oa_u = 0.0
                    tsup_k = float(tsup_min_k)
                u = ahu_command(
                    oa_u,
                    tsup_k,
                    active=override_active,
                    tsup_min_k=tsup_min_k,
                    tsup_max_k=tsup_max_k,
                )
            else:
                override_active = False
                oa_u = 0.0
                tsup_k = float(tsup_min_k)
                u = {}

            meas = bop.advance(u)
            prev_oa = oa_u if override_active else 0.0
            prev_tsup = tsup_k if override_active else float(tsup_min_k)
            t = meas["time"]
            if t0 is None:
                t0 = t - step
            step_kpi = bop.kpi() if record_step_kpis else None
            row = _build_eval_row(
                meas,
                oa_u=prev_oa,
                tsup_c=(tsup_k - 273.15),
                override_active=override_active,
                step_kpi=step_kpi,
            )
            rows.append(row)
            if t - t0 >= horizon:
                break

        kpi = bop.kpi()
    finally:
        bop.stop()

    if out:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        kpi_path = save_kpi_sidecar(
            out_path,
            kpi,
            meta={
                "controller": "sac",
                "model_path": str(model_path),
                "period": period,
                "price": price,
                "step": step,
                "days": days,
                "gate_unoccupied": gate_unoccupied,
                "floor_area_m2": TOTAL_FLOOR_AREA_M2,
            },
        )
    else:
        kpi_path = None

    if verbose:
        summarize(rows, step=step, high=DEFAULT_UPPER_CO2_PPM)
        tsup_vals = [float(r["tsup_set_c"]) for r in rows if r["tsup_set_c"] != ""]
        if tsup_vals:
            print(
                f"Occupied TSupSet: mean {np.mean(tsup_vals):.2f} C "
                f"(min={np.min(tsup_vals):.2f} C, max={np.max(tsup_vals):.2f} C)"
            )
        print("\nBOPTEST KPIs:")
        print(json.dumps(kpi, indent=2))
        if out:
            print(f"\nLog written to {out} ({time.time() - t0_wall:.0f} s wall)")
            if kpi_path:
                print(f"KPIs written to {kpi_path}")

    return rows, kpi


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--url", default=URL, help="BOPTEST web service URL")
    p.add_argument(
        "--n-envs",
        type=int,
        default=1,
        help="Number of parallel BOPTEST envs (uses SubprocVecEnv when > 1; match --scale worker=N)",
    )
    p.add_argument(
        "--timesteps",
        type=int,
        default=TOTAL_TIMESTEPS,
        help="Total SAC training timesteps across all workers",
    )
    p.add_argument("--step", type=int, default=STEP_PERIOD, help="Control step in seconds")
    p.add_argument(
        "--episode-hours",
        type=int,
        default=EPISODE_LENGTH // 3600,
        help="Training episode length in hours",
    )
    p.add_argument(
        "--warmup-hours",
        type=int,
        default=WARMUP_PERIOD // 3600,
        help="Warmup duration per episode reset in hours",
    )
    p.add_argument(
        "--random-start",
        action="store_true",
        help="Randomize training start times (excluding peak_heat_day Days 18-23)",
    )
    p.add_argument(
        "--tsup-min-c",
        type=float,
        default=TSUP_MIN_C,
        help="Minimum occupied AHU supply air temp setpoint [C] (default: 12.0)",
    )
    p.add_argument(
        "--tsup-max-c",
        type=float,
        default=TSUP_MAX_C,
        help="Maximum occupied AHU supply air temp setpoint [C] (default: 24.0)",
    )
    p.add_argument(
        "--no-gate-unoccupied",
        action="store_true",
        help="Keep AHU overrides active 24/7 instead of gating to occupied hours (06:00-19:00)",
    )
    p.add_argument("--w-cost", type=float, default=W_COST, help="Reward weight on cost_tot")
    p.add_argument("--w-tdis", type=float, default=W_TDIS, help="Reward weight on tdis_tot")
    p.add_argument("--w-idis", type=float, default=W_IDIS, help="Reward weight on idis_tot")
    p.add_argument(
        "--w-co2-margin",
        type=float,
        default=W_CO2_MARGIN,
        help="Soft CO2 margin shaping weight below UpperCO2",
    )
    p.add_argument(
        "--co2-margin-ppm",
        type=float,
        default=CO2_MARGIN_PPM,
        help="CO2 margin width [ppm] below UpperCO2 where soft shaping begins",
    )
    p.add_argument(
        "--w-smooth",
        type=float,
        default=W_SMOOTH,
        help="Normalized 2D action smoothness penalty weight",
    )
    p.add_argument(
        "--learning-starts",
        type=int,
        default=LEARNING_STARTS,
        help="Timesteps of random exploration before SAC gradient updates start",
    )
    p.add_argument(
        "--gradient-steps",
        type=int,
        default=None,
        help="SAC gradient steps per rollout step (default: n_envs)",
    )
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="SAC minibatch size")
    p.add_argument("--seed", type=int, default=SEED, help="Random seed")
    p.add_argument(
        "--model-out",
        type=Path,
        default=MODEL_PATH,
        help="Path prefix for saving the trained SB3 model (.zip added automatically)",
    )
    p.add_argument(
        "--eval-csv",
        type=Path,
        default=EVAL_CSV_PATH,
        help="Path for saving the post-training deterministic eval rollout CSV",
    )
    p.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip the post-training deterministic evaluation rollout",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.n_envs < 1:
        raise ValueError("--n-envs must be >= 1")
    if args.tsup_min_c >= args.tsup_max_c:
        raise ValueError("--tsup-min-c must be smaller than --tsup-max-c")

    episode_length = args.episode_hours * 3600
    warmup_period = args.warmup_hours * 3600
    gradient_steps = args.gradient_steps if args.gradient_steps is not None else args.n_envs
    gate_unoccupied = not args.no_gate_unoccupied
    tsup_min_k = args.tsup_min_c + 273.15
    tsup_max_k = args.tsup_max_c + 273.15
    vec_kind = "SubprocVecEnv" if args.n_envs > 1 else "DummyVecEnv"

    env_common = dict(
        url=args.url,
        max_episode_length=episode_length,
        warmup_period=warmup_period,
        step_period=args.step,
        tsup_min_k=tsup_min_k,
        tsup_max_k=tsup_max_k,
        w_cost=args.w_cost,
        w_tdis=args.w_tdis,
        w_idis=args.w_idis,
        w_co2_margin=args.w_co2_margin,
        co2_margin_ppm=args.co2_margin_ppm,
        w_smooth=args.w_smooth,
        gate_unoccupied=gate_unoccupied,
    )

    train_env = make_vec_env(
        n_envs=args.n_envs,
        seed=args.seed,
        start_time=START_TIME,
        random_start_time=args.random_start,
        excluding_periods=EXCLUDING_PERIODS if args.random_start else None,
        **env_common,
    )
    try:
        model = SAC(
            "MlpPolicy",
            train_env,
            learning_starts=args.learning_starts,
            batch_size=args.batch_size,
            gradient_steps=gradient_steps,
            policy_kwargs={"net_arch": [64, 64]},
            seed=args.seed,
            verbose=1,
        )
        print(
            f"Training SAC (2D [yOA, TSupSet {args.tsup_min_c:.0f}-{args.tsup_max_c:.0f} C]) "
            f"on {TESTCASE} with {args.n_envs} env(s) ({vec_kind}) for {args.timesteps} timesteps "
            f"(step={args.step}s, ep={args.episode_hours}h, warmup={args.warmup_hours}h, "
            f"grad_steps={gradient_steps}, random_start={args.random_start}, "
            f"gate_unoccupied={gate_unoccupied})..."
        )
        t0 = time.time()
        model.learn(total_timesteps=args.timesteps)
        print(f"Training finished in {time.time() - t0:.1f} s wall time.")

        args.model_out.parent.mkdir(parents=True, exist_ok=True)
        model.save(args.model_out)
        print(f"Model saved to {args.model_out.with_suffix('.zip')}")
    finally:
        # Close all training workers before evaluation so worker slots are freed
        train_env.close()

    if not args.skip_eval:
        eval_env = make_env(
            start_time=START_TIME,
            random_start_time=False,
            **env_common,
        )
        try:
            evaluate_and_log(model, eval_env, args.eval_csv)
        finally:
            eval_env.close()


if __name__ == "__main__":
    main()
