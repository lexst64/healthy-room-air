#!/usr/bin/env python3
"""
Metrics computation and plotting utilities for BOPTEST
`multizone_office_simple_air` CSV logs written by `main.py` and `train_agent.py`.

CLI usage:
    python plot_results.py base.csv                       # -> base_plot.png
    python plot_results.py base.csv thr.csv               # -> comparison.png
    python plot_results.py base.csv thr.csv --labels baseline threshold --limit 894
    python plot_results.py base.csv thr.csv --save my_figure.png --show
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Building & comfort specifications (BOPTEST multizone_office_simple_air docs)
# ---------------------------------------------------------------------------
ZONES = ["Cor", "Eas", "Nor", "Sou", "Wes"]
ZONE_ORDER = ["Cor", "Nor", "Sou", "Eas", "Wes"]
ZONE_AREAS_M2 = {
    "Cor": 984.672,
    "Nor": 207.580,
    "Sou": 207.580,
    "Eas": 131.416,
    "Wes": 131.416,
}
TOTAL_FLOOR_AREA_M2 = sum(ZONE_AREAS_M2.values())  # 1662.664 m2
DESIGN_AIRFLOW_M3S = {
    "Cor": 4.4966688,
    "Eas": 0.9001996,
    "Nor": 0.947948667,
    "Sou": 0.947948667,
    "Wes": 0.700155244,
}
SYSTEM_MIN_OA_M3S = 0.8590431
SYSTEM_DESIGN_FLOW_M3S = 5.595044684

OCC_START_H, OCC_END_H = 6.0, 19.0
T_MIN_C, T_MAX_C = 20.0, 24.0
T_MIN_K, T_MAX_K = T_MIN_C + 273.15, T_MAX_C + 273.15  # 293.15-297.15 K
T_UNOCC_MIN_C, T_UNOCC_MAX_C = 12.0, 30.0
FREEZE_STAT_C = 3.0

DEFAULT_CO2_LIMIT = 894.0  # BOPTEST UpperCO2[*]
CO2_MARGIN_PPM = 50.0      # SAC soft margin starts at 844 ppm
ASHRAE_CO2_REF = 1000.0

# All 7 electric power points from BOPTEST docs (p. 4)
POWER_COLS = [
    "heaPum_reaPHeaPum_y",
    "heaPum_reaPPumDis_y",
    "chi_reaPChi_y",
    "chi_reaPPumDis_y",
    "hvac_reaAhu_PFanSup_y",
    "hvac_reaAhu_PPumHea_y",
    "hvac_reaAhu_PPumCoo_y",
]

POWER_GROUPS = {
    "Heat pump": ["heaPum_reaPHeaPum_y"],
    "Chiller": ["chi_reaPChi_y"],
    "Supply fan": ["hvac_reaAhu_PFanSup_y"],
    "Pumps": [
        "heaPum_reaPPumDis_y",
        "chi_reaPPumDis_y",
        "hvac_reaAhu_PPumHea_y",
        "hvac_reaAhu_PPumCoo_y",
    ],
}

SUBSYSTEM_COLORS = {
    "Heat pump": "#e07a5f",
    "Chiller": "#3d85c6",
    "Supply fan": "#81b29a",
    "Pumps": "#6d597a",
    "Unlogged / aliasing gap": "#cccccc",
}

DEFAULT_RUN_COLORS = {
    "baseline": "#1f77b4",
    "sac_smoke": "#ff7f0e",
    "threshold": "#d62728",
    "schedule": "#9467bd",
}

BOPTEST_PERIODS = [
    "peak_heat_day",
    "typical_heat_day",
    "mix_day",
    "typical_cool_day",
    "peak_cool_day",
]

PERIOD_SHORT_LABELS = {
    "peak_heat_day": "Peak Heat\n(Winter)",
    "typical_heat_day": "Typ. Heat\n(Winter)",
    "mix_day": "Mix Day\n(Shoulder)",
    "typical_cool_day": "Typ. Cool\n(Summer)",
    "peak_cool_day": "Peak Cool\n(Summer)",
}


# ---------------------------------------------------------------------------
# Integration, loading & KPI sidecar helpers
# ---------------------------------------------------------------------------
def _cum_trapezoid(values: np.ndarray, time_s: np.ndarray, dt_first_s: float) -> np.ndarray:
    """Cumulative trapezoidal integral (values * hours), compatible with NumPy 1.x & 2.x."""
    y = np.asarray(values, dtype=float)
    t = np.asarray(time_s, dtype=float)
    if len(y) == 0:
        return np.array([], dtype=float)
    out = np.zeros(len(y), dtype=float)
    out[0] = y[0] * (dt_first_s / 3600.0)
    if len(y) > 1:
        dt_h = np.diff(t) / 3600.0
        out[1:] = np.cumsum(0.5 * (y[:-1] + y[1:]) * dt_h) + out[0]
    return out


def _cum_trapezoid_occupied(
    values: np.ndarray, time_s: np.ndarray, dt_first_s: float
) -> np.ndarray:
    """Cumulative trapezoidal integral restricted to intervals inside occupied hours."""
    y = np.asarray(values, dtype=float)
    t = np.asarray(time_s, dtype=float)
    if len(y) == 0:
        return np.array([], dtype=float)
    out = np.zeros(len(y), dtype=float)
    h0 = ((t[0] - 0.5 * dt_first_s) % 86400.0) / 3600.0
    if OCC_START_H <= h0 < OCC_END_H:
        out[0] = y[0] * (dt_first_s / 3600.0)
    if len(y) > 1:
        dt_h = np.diff(t) / 3600.0
        mid_h = (0.5 * (t[:-1] + t[1:]) % 86400.0) / 3600.0
        occ_interval = (mid_h >= OCC_START_H) & (mid_h < OCC_END_H)
        seg = np.where(occ_interval, 0.5 * (y[:-1] + y[1:]) * dt_h, 0.0)
        out[1:] = np.cumsum(seg) + out[0]
    return out


def kpi_sidecar_path(csv_path: str | Path) -> Path:
    p = Path(csv_path)
    return p.with_name(f"{p.stem}_kpi.json")


def load_kpi(csv_path: str | Path) -> dict | None:
    """Load persisted official BOPTEST KPIs (<stem>_kpi.json) if present."""
    p = kpi_sidecar_path(csv_path)
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "ener_kWh" not in data and data.get("ener_tot") is not None:
        data["ener_kWh"] = float(data["ener_tot"]) * TOTAL_FLOOR_AREA_M2
    return data


def _occupancy_schedule_fraction(hour: np.ndarray) -> np.ndarray:
    """Documented internal-gains / occupancy schedule fraction from BOPTEST docs (p. 1)."""
    h = np.asarray(hour, dtype=float) % 24.0
    eps = 1e-6
    xp = [0.0, 8.0, 9.0, 12.0 - eps, 12.0, 13.0 - eps, 13.0, 17.0, 18.0, 19.0, 24.0]
    fp = [0.05, 0.05, 0.90, 0.90, 0.80, 0.80, 1.00, 1.00, 0.50, 0.10, 0.05]
    return np.interp(h, xp, fp)


def load(path: str | Path, limit: float = DEFAULT_CO2_LIMIT) -> tuple[pd.DataFrame, float]:
    """Load a simulation CSV and compute aligned time, power, energy, comfort, and air-side metrics."""
    df = pd.read_csv(path)
    time_s = df["time"].to_numpy(dtype=float)
    dt_s = float(df["time"].diff().median()) if len(df) > 1 else 300.0

    # Anchor `day` to midnight of the scenario start so 300 s and 900 s runs align exactly
    t_midnight = np.floor(time_s[0] / 86400.0) * 86400.0
    df["day"] = (time_s - t_midnight) / 86400.0
    df["hour"] = (time_s % 86400.0) / 3600.0
    df["occupied"] = (df["hour"] >= OCC_START_H) & (df["hour"] < OCC_END_H)

    # Electric power breakdown (kW) and subsystem energy (kWh)
    for group_name, cols in POWER_GROUPS.items():
        present = [c for c in cols if c in df.columns]
        slug = group_name.lower().replace(" ", "_")
        p_kw = df[present].fillna(0.0).sum(axis=1).to_numpy(dtype=float) / 1000.0 if present else np.zeros(len(df))
        df[f"P_{slug}_kW"] = p_kw
        df[f"E_{slug}_kWh"] = _cum_trapezoid(p_kw, time_s, dt_s)

    present_power = [c for c in POWER_COLS if c in df.columns]
    df["P_kW"] = df[present_power].fillna(0.0).sum(axis=1) / 1000.0 if present_power else 0.0
    df["E_kWh_csv"] = _cum_trapezoid(df["P_kW"].to_numpy(dtype=float), time_s, dt_s)
    df["has_coil_pumps"] = (
        "hvac_reaAhu_PPumHea_y" in df.columns and "hvac_reaAhu_PPumCoo_y" in df.columns
    )

    has_kpi_ener = (
        "kpi_ener_kWh" in df.columns
        and pd.to_numeric(df["kpi_ener_kWh"], errors="coerce").notna().any()
    )
    if has_kpi_ener:
        df["E_kWh"] = pd.to_numeric(df["kpi_ener_kWh"], errors="coerce").ffill().fillna(0.0)
        df["has_step_kpi"] = True
    else:
        df["E_kWh"] = df["E_kWh_csv"]
        df["has_step_kpi"] = False

    # CO2 & IAQ comfort
    # Note: BOPTEST multizone_office_simple_air has >=5% occupancy 24h/day (PDF p. 1),
    # so official BOPTEST `idis_tot` integrates CO2 > UpperCO2 across all 24 hours.
    co2_cols = [f"hvac_reaZon{z}_CO2Zon_y" for z in ZONES if f"hvac_reaZon{z}_CO2Zon_y" in df.columns]
    area_weights = np.array([ZONE_AREAS_M2[z] for z in ZONES if f"hvac_reaZon{z}_CO2Zon_y" in df.columns], dtype=float)
    if co2_cols:
        co2_vals = df[co2_cols].to_numpy(dtype=float)
        df["co2_worst"] = np.nanmax(co2_vals, axis=1)
        df["co2_headroom"] = limit - df["co2_worst"]
        co2_excess_zones = np.clip(co2_vals - limit, 0.0, None)
        df["iaq_viol_cum_csv"] = _cum_trapezoid(co2_excess_zones.mean(axis=1), time_s, dt_s)
        df["iaq_viol_occ_cum_csv"] = _cum_trapezoid_occupied(co2_excess_zones.mean(axis=1), time_s, dt_s)
        df["iaq_viol_area_cum"] = _cum_trapezoid(
            np.average(co2_excess_zones, axis=1, weights=area_weights), time_s, dt_s
        )
    else:
        df["co2_worst"] = np.nan
        df["co2_headroom"] = np.nan
        df["iaq_viol_cum_csv"] = 0.0
        df["iaq_viol_occ_cum_csv"] = 0.0
        df["iaq_viol_area_cum"] = 0.0

    if "kpi_idis" in df.columns and pd.to_numeric(df["kpi_idis"], errors="coerce").notna().any():
        df["iaq_viol_cum"] = pd.to_numeric(df["kpi_idis"], errors="coerce").ffill().fillna(0.0)
    else:
        df["iaq_viol_cum"] = df["iaq_viol_cum_csv"]

    # Zone temperatures [C] and thermal discomfort (Cold vs Hot, zone mean & area-weighted)
    t_zones_present = [z for z in ZONES if f"hvac_reaZon{z}_TZon_y" in df.columns]
    t_cols = [f"hvac_reaZon{z}_TZon_y" for z in t_zones_present]
    if t_cols:
        t_c = df[t_cols].to_numpy(dtype=float) - 273.15
        for idx, z in enumerate(t_zones_present):
            df[f"T_{z}_C"] = t_c[:, idx]
        df["T_min_C"] = np.nanmin(t_c, axis=1)
        df["T_max_C"] = np.nanmax(t_c, axis=1)
        df["T_mean_C"] = np.nanmean(t_c, axis=1)
        t_area_w = np.array([ZONE_AREAS_M2[z] for z in t_zones_present], dtype=float)
        df["T_area_mean_C"] = np.average(t_c, axis=1, weights=t_area_w)

        cold_exc = np.clip(T_MIN_C - t_c, 0.0, None)
        hot_exc = np.clip(t_c - T_MAX_C, 0.0, None)
        tot_exc = cold_exc + hot_exc

        df["t_dis_cold_cum"] = _cum_trapezoid_occupied(cold_exc.mean(axis=1), time_s, dt_s)
        df["t_dis_hot_cum"] = _cum_trapezoid_occupied(hot_exc.mean(axis=1), time_s, dt_s)
        df["t_dis_cum_csv"] = _cum_trapezoid_occupied(tot_exc.mean(axis=1), time_s, dt_s)
        df["t_dis_area_cum"] = _cum_trapezoid_occupied(
            np.average(tot_exc, axis=1, weights=t_area_w), time_s, dt_s
        )
        for idx, z in enumerate(t_zones_present):
            df[f"t_dis_{z}_cum"] = _cum_trapezoid_occupied(tot_exc[:, idx], time_s, dt_s)
    else:
        df["T_min_C"] = np.nan
        df["T_max_C"] = np.nan
        df["T_mean_C"] = np.nan
        df["T_area_mean_C"] = np.nan
        df["t_dis_cold_cum"] = 0.0
        df["t_dis_hot_cum"] = 0.0
        df["t_dis_cum_csv"] = 0.0
        df["t_dis_area_cum"] = 0.0

    if "kpi_tdis" in df.columns and pd.to_numeric(df["kpi_tdis"], errors="coerce").notna().any():
        df["t_dis_cum"] = pd.to_numeric(df["kpi_tdis"], errors="coerce").ffill().fillna(0.0)
    else:
        df["t_dis_cum"] = df["t_dis_cum_csv"]

    # Air-side temperatures [C] & mixing-box inferred outdoor-air fraction alpha_oa
    for raw_col, out_col in [
        ("weaSta_reaWeaTDryBul_y", "T_oa_C"),
        ("hvac_reaAhu_TMix_y", "T_mix_C"),
        ("hvac_reaAhu_TRet_y", "T_ret_C"),
        ("hvac_reaAhu_TSup_y", "T_sup_C"),
    ]:
        if raw_col in df.columns:
            df[out_col] = pd.to_numeric(df[raw_col], errors="coerce") - 273.15
        else:
            df[out_col] = np.nan

    # Estimate T_ret from design-airflow-weighted zone temps when legacy CSV lacks TRet
    if df["T_ret_C"].isna().all() and t_cols:
        flow_w = np.array([DESIGN_AIRFLOW_M3S[z] for z in t_zones_present], dtype=float)
        t_c = df[t_cols].to_numpy(dtype=float) - 273.15
        df["T_ret_C"] = np.average(t_c, axis=1, weights=flow_w)

    denom = df["T_ret_C"] - df["T_oa_C"]
    valid_mix = denom.abs() > 1.0
    if "hvac_reaAhu_V_flow_sup_y" in df.columns:
        valid_mix = valid_mix & (pd.to_numeric(df["hvac_reaAhu_V_flow_sup_y"], errors="coerce") > 0.05)
    alpha = ((df["T_ret_C"] - df["T_mix_C"]) / denom).clip(0.0, 1.0)
    df["alpha_oa"] = alpha.where(valid_mix, np.nan)

    return df, dt_s


def load_runs(
    run_files: Mapping[str, str | Path],
    limit: float = DEFAULT_CO2_LIMIT,
) -> tuple[dict[str, tuple[pd.DataFrame, float]], dict[str, dict]]:
    """Load all existing CSV runs and any persisted *_kpi.json sidecar files."""
    runs: dict[str, tuple[pd.DataFrame, float]] = {}
    kpis: dict[str, dict] = {}
    for label, path in run_files.items():
        p = Path(path)
        if not p.exists():
            continue
        runs[label] = load(p, limit=limit)
        kpi = load_kpi(p)
        if kpi is not None:
            kpis[label] = kpi
    return runs, kpis


# ---------------------------------------------------------------------------
# Color, shading & formatting helpers
# ---------------------------------------------------------------------------
def _color_map(labels: list[str]) -> dict[str, str]:
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    cmap: dict[str, str] = {}
    ci = 0
    for lab in labels:
        if lab in DEFAULT_RUN_COLORS:
            cmap[lab] = DEFAULT_RUN_COLORS[lab]
        else:
            while cycle[ci % len(cycle)] in DEFAULT_RUN_COLORS.values() and ci < len(cycle) * 2:
                ci += 1
            cmap[lab] = cycle[ci % len(cycle)]
            ci += 1
    return cmap


def shade_boost(ax, df: pd.DataFrame, color: str) -> None:
    """Legacy helper: shade binary boosting intervals (kept for backwards compatibility)."""
    if "boosting" not in df.columns or df["boosting"].sum() == 0:
        return
    on = df["boosting"].astype(bool)
    ax.fill_between(
        df["day"],
        0,
        1,
        where=on,
        color=color,
        alpha=0.12,
        transform=ax.get_xaxis_transform(),
        step="post",
    )


def shade_unoccupied(ax, max_day: float) -> None:
    """Lightly shade unoccupied hours (19:00-06:00) on a day-indexed x-axis."""
    n_days = int(np.ceil(max_day))
    for d in range(n_days):
        ax.axvspan(d + 0.0, d + OCC_START_H / 24.0, color="#9aa5b1", alpha=0.12, lw=0, zorder=0)
        ax.axvspan(d + OCC_END_H / 24.0, d + 1.0, color="#9aa5b1", alpha=0.12, lw=0, zorder=0)


def format_day_axis(ax, max_day: float) -> None:
    """Format a day-indexed x-axis with readable Day + HH:MM ticks."""
    step_h = 6 if max_day <= 4.0 else 12
    ticks = np.arange(0.0, max_day + 1e-6, step_h / 24.0)
    labels = []
    for t in ticks:
        day_idx = int(np.floor(t + 1e-9)) + 1
        hr = int(round((t - np.floor(t + 1e-9)) * 24))
        if hr == 24:
            day_idx += 1
            hr = 0
        if hr == 0:
            labels.append(f"D{day_idx}\n00:00")
        else:
            labels.append(f"{hr:02d}:00")
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_xlim(0.0, max_day)


# ---------------------------------------------------------------------------
# Summary metrics table
# ---------------------------------------------------------------------------
def _effective_totals(
    label: str,
    df: pd.DataFrame,
    kpi: dict | None,
) -> dict[str, float | str]:
    """Return preferred total E_kWh, T_dis, IAQ_viol, and Peak_kW (KPI sidecar > step KPI > CSV)."""
    if kpi is not None and kpi.get("ener_tot") is not None:
        e_kwh = float(kpi["ener_tot"]) * TOTAL_FLOOR_AREA_M2
        t_dis = float(kpi["tdis_tot"]) if kpi.get("tdis_tot") is not None else float(df["t_dis_cum"].iloc[-1])
        iaq = float(kpi["idis_tot"]) if kpi.get("idis_tot") is not None else float(df["iaq_viol_cum"].iloc[-1])
        p_peak = (
            float(kpi["pele_tot"]) * TOTAL_FLOOR_AREA_M2
            if kpi.get("pele_tot") is not None
            else float(df["P_kW"].max())
        )
        source = "BOPTEST KPI"
    elif bool(df["has_step_kpi"].iloc[0]):
        e_kwh = float(df["E_kWh"].iloc[-1])
        t_dis = float(df["t_dis_cum"].iloc[-1])
        iaq = float(df["iaq_viol_cum"].iloc[-1])
        p_peak = float(df["P_kW"].max())
        source = "Step KPI"
    else:
        e_kwh = float(df["E_kWh_csv"].iloc[-1])
        t_dis = float(df["t_dis_cum_csv"].iloc[-1])
        iaq = float(df["iaq_viol_cum_csv"].iloc[-1])
        p_peak = float(df["P_kW"].max())
        source = "CSV (trapz)"
    return {
        "E_kWh": e_kwh,
        "T_dis": t_dis,
        "IAQ_viol": iaq,
        "P_peak_kW": p_peak,
        "source": source,
    }


def summarize_runs(
    runs: Mapping[str, tuple[pd.DataFrame, float]],
    limit: float = DEFAULT_CO2_LIMIT,
    kpis: Mapping[str, dict] | None = None,
    baseline_label: str = "baseline",
) -> pd.DataFrame:
    """Build a comprehensive comparison DataFrame across runs with aliasing/pump diagnostics."""
    kpis = kpis or {}
    totals = {
        lab: _effective_totals(lab, df, kpis.get(lab))
        for lab, (df, _) in runs.items()
    }
    base_e = totals[baseline_label]["E_kWh"] if baseline_label in totals else None

    rows = []
    for label, (df, dt_s) in runs.items():
        occ = df[df["occupied"]]
        tot = totals[label]
        days_sim = (df["time"].iloc[-1] - df["time"].iloc[0] + dt_s) / 86400.0
        dE_pct = (
            100.0 * (float(tot["E_kWh"]) - float(base_e)) / float(base_e)
            if base_e and float(base_e) > 0
            else np.nan
        )

        # Control smoothness (occupied steps)
        oa_slew = np.nan
        tsup_slew = np.nan
        if "oa_u" in df.columns:
            oa_occ = pd.to_numeric(occ["oa_u"], errors="coerce").dropna()
            if len(oa_occ) > 1:
                oa_slew = float(oa_occ.diff().abs().dropna().mean())
        if "tsup_set_c" in df.columns:
            ts_occ = pd.to_numeric(occ["tsup_set_c"], errors="coerce").dropna()
            if len(ts_occ) > 1:
                tsup_slew = float(ts_occ.diff().abs().dropna().mean())

        rows.append(
            {
                "run": label,
                "dt_s": int(round(dt_s)),
                "days": round(days_sim, 2),
                "E_kWh": round(float(tot["E_kWh"]), 1),
                "dE_vs_base_%": round(dE_pct, 1) if np.isfinite(dE_pct) else np.nan,
                "P_peak_kW": round(float(tot["P_peak_kW"]), 1),
                "max_CO2_24h_ppm": round(float(df["co2_worst"].max()), 1),
                "occ_max_CO2_ppm": round(float(occ["co2_worst"].max()), 1),
                "pct_24h_>limit": round(100.0 * float((df["co2_worst"] > limit).mean()), 1),
                "IAQ_viol_ppm_h_z": round(float(tot["IAQ_viol"]), 2),
                "T_min_occ_C": round(float(occ["T_min_C"].min()), 2),
                "T_max_occ_C": round(float(occ["T_max_C"].max()), 2),
                "T_dis_Kh_z": round(float(tot["T_dis"]), 2),
                "T_cold_Kh_z": round(float(df["t_dis_cold_cum"].iloc[-1]), 2),
                "T_hot_Kh_z": round(float(df["t_dis_hot_cum"].iloc[-1]), 2),
                "T_dis_area_Kh_z": round(float(df["t_dis_area_cum"].iloc[-1]), 2),
                "oa_slew": round(oa_slew, 3) if np.isfinite(oa_slew) else np.nan,
                "tsup_slew_C": round(tsup_slew, 2) if np.isfinite(tsup_slew) else np.nan,
                "source": tot["source"],
            }
        )

    out = pd.DataFrame(rows)
    # Emit a helpful diagnostic warning if runs have mixed dt_s without exact KPIs
    csv_only = out[out["source"] == "CSV (trapz)"]
    if len(csv_only["dt_s"].unique()) > 1:
        print(
            "WARNING: Comparing CSV-integrated runs with mismatched step sizes "
            f"({sorted(csv_only['dt_s'].unique().tolist())} s) without BOPTEST KPI sidecars. "
            "Coarser steps (e.g. 900 s) can alias short morning warm-up spikes (~25 kWh). "
            "Re-run with updated main.py / train_agent.py to log exact step KPIs & *_kpi.json."
        )
    missing_pumps = [lab for lab, (df, _) in runs.items() if not bool(df["has_coil_pumps"].iloc[0])]
    if missing_pumps:
        print(
            f"NOTE: Legacy CSVs {missing_pumps} omit AHU coil pumps "
            "(hvac_reaAhu_PPumHea_y, hvac_reaAhu_PPumCoo_y)."
        )
    return out


# ---------------------------------------------------------------------------
# Figure 1: Executive Overview (Pareto + Subsystem Breakdown + Scorecard)
# ---------------------------------------------------------------------------
def plot_executive_overview(
    runs: Mapping[str, tuple[pd.DataFrame, float]],
    limit: float = DEFAULT_CO2_LIMIT,
    kpis: Mapping[str, dict] | None = None,
    baseline_label: str = "baseline",
):
    """Plot Energy-Comfort Pareto, Subsystem kWh Breakdown, and % vs Baseline Scorecard."""
    kpis = kpis or {}
    labels = list(runs.keys())
    cmap = _color_map(labels)
    totals = {lab: _effective_totals(lab, df, kpis.get(lab)) for lab, (df, _) in runs.items()}

    fig, axs = plt.subplots(1, 3, figsize=(17.5, 5.4))

    # --- Panel A: Energy vs Thermal Discomfort Pareto ---
    ax = axs[0]
    e_vals = [float(totals[l]["E_kWh"]) for l in labels]
    t_vals = [float(totals[l]["T_dis"]) for l in labels]
    x_pad = max(30.0, 0.12 * (max(e_vals) - min(e_vals) + 1e-6))
    y_pad = max(0.25, 0.18 * (max(t_vals) - min(t_vals) + 1e-6))
    x_min, x_max = max(0.0, min(e_vals) - x_pad), max(e_vals) + x_pad * 1.15
    y_min, y_max = max(0.0, min(t_vals) - y_pad), max(t_vals) + y_pad * 1.28

    if baseline_label in totals:
        be = float(totals[baseline_label]["E_kWh"])
        bt = float(totals[baseline_label]["T_dis"])
        ax.axvspan(x_min, be, ymin=0, ymax=(bt - y_min) / (y_max - y_min), color="#2ecc71", alpha=0.10, zorder=0)
        ax.axvline(be, color="#7f8c8d", ls="--", lw=1.0, zorder=1)
        ax.axhline(bt, color="#7f8c8d", ls="--", lw=1.0, zorder=1)
        ax.text(
            x_min + 0.02 * (x_max - x_min),
            y_min + 0.04 * (y_max - y_min),
            "Dominates baseline\n(lower kWh & lower discomfort)",
            fontsize=8,
            color="#1e8449",
            style="italic",
        )

    for lab in labels:
        df, _ = runs[lab]
        tot = totals[lab]
        iaq = float(tot["IAQ_viol"])
        max_co2 = float(df[df["occupied"]]["co2_worst"].max())
        marker = "D" if iaq > 0.1 else "o"
        ax.scatter(
            float(tot["E_kWh"]),
            float(tot["T_dis"]),
            s=115,
            color=cmap[lab],
            marker=marker,
            edgecolor="black",
            linewidth=0.9,
            zorder=4,
            label=lab,
        )
        tag = f"{lab}\nCO₂≤{max_co2:.0f}" + (f" | IAQ={iaq:.0f}" if iaq > 0.1 else "")
        near_right = float(tot["E_kWh"]) > x_min + 0.72 * (x_max - x_min)
        if lab == baseline_label:
            xytext, ha = (8, -22), "left"
        elif near_right:
            xytext, ha = (-8, 8), "right"
        else:
            xytext, ha = (8, 6), "left"
        ax.annotate(
            tag,
            (float(tot["E_kWh"]), float(tot["T_dis"])),
            xytext=xytext,
            textcoords="offset points",
            ha=ha,
            fontsize=8,
            fontweight="bold" if lab == baseline_label else "normal",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=cmap[lab], alpha=0.88, lw=0.8),
        )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Total Energy [kWh]")
    ax.set_ylabel("Thermal Discomfort [Kh/z]")
    ax.set_title(f"Energy vs. Comfort Trade-off\n(circle: IAQ=0 at {limit:.0f} ppm, diamond: IAQ>0)")
    ax.grid(True, alpha=0.25)

    # --- Panel B: Stacked Subsystem Energy Breakdown (scaled to official KPI E_kWh when available) ---
    ax = axs[1]
    x = np.arange(len(labels))
    kpis_e = np.array([float(totals[l]["E_kWh"]) for l in labels], dtype=float)
    raw_parts = {
        group_name: np.array([float(runs[l][0][f"E_{group_name.lower().replace(' ', '_')}_kWh"].iloc[-1]) for l in labels])
        for group_name in POWER_GROUPS
    }
    raw_sum = sum(raw_parts.values())
    scale = np.where(raw_sum > 0, kpis_e / raw_sum, 1.0)
    bottom = np.zeros(len(labels), dtype=float)
    for group_name in POWER_GROUPS:
        vals = raw_parts[group_name] * scale
        ax.bar(
            x,
            vals,
            bottom=bottom,
            width=0.58,
            color=SUBSYSTEM_COLORS[group_name],
            edgecolor="white",
            linewidth=0.6,
            label=group_name,
        )
        bottom += vals
    bar_tops = bottom

    base_e = float(totals[baseline_label]["E_kWh"]) if baseline_label in totals else None
    for i, lab in enumerate(labels):
        top = bar_tops[i]
        if base_e and lab != baseline_label:
            pct = 100.0 * (top - base_e) / base_e
            txt = f"{top:.0f} kWh\n({pct:+.1f}%)"
        else:
            txt = f"{top:.0f} kWh"
        ax.text(i, top + 0.02 * max(bar_tops), txt, ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylim(0, max(bar_tops) * 1.18)
    ax.set_ylabel("Total Energy [kWh]")
    ax.set_title("Energy Breakdown by HVAC Subsystem")
    ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.25)

    # --- Panel C: Relative KPI Scorecard (% change vs baseline) ---
    ax = axs[2]
    compare_labels = [l for l in labels if l != baseline_label]
    if baseline_label in totals and compare_labels:
        base_df, _ = runs[baseline_label]
        base_occ_co2 = float(base_df[base_df["occupied"]]["co2_worst"].max())
        metrics = [
            ("Total Energy", lambda l: float(totals[l]["E_kWh"]), float(totals[baseline_label]["E_kWh"])),
            ("Peak Power", lambda l: float(totals[l]["P_peak_kW"]), float(totals[baseline_label]["P_peak_kW"])),
            ("Thermal Discomfort", lambda l: float(totals[l]["T_dis"]), float(totals[baseline_label]["T_dis"])),
            ("Peak Occ. CO₂", lambda l: float(runs[l][0][runs[l][0]["occupied"]]["co2_worst"].max()), base_occ_co2),
        ]
        # Add official cost & emissions if all compared runs + baseline have KPI JSONs
        if all(l in kpis and kpis[l].get("cost_tot") for l in [baseline_label] + compare_labels):
            metrics.append(
                ("Energy Cost", lambda l: float(kpis[l]["cost_tot"]), float(kpis[baseline_label]["cost_tot"]))
            )

        y = np.arange(len(metrics))
        h = 0.72 / len(compare_labels)
        for j, lab in enumerate(compare_labels):
            pcts = []
            for _, fn, bval in metrics:
                pcts.append(100.0 * (fn(lab) - bval) / bval if bval > 0 else 0.0)
            offset = (j - 0.5 * (len(compare_labels) - 1)) * h
            bars = ax.barh(y + offset, pcts, height=h * 0.92, color=cmap[lab], alpha=0.9, label=lab)
            for bar, val in zip(bars, pcts):
                pad = 2.0 if val >= 0 else -2.0
                ha = "left" if val >= 0 else "right"
                ax.text(val + pad, bar.get_y() + bar.get_height() / 2.0, f"{val:+.0f}%", va="center", ha=ha, fontsize=7.5)

        ax.axvline(0.0, color="black", lw=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels([m[0] for m in metrics], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("% Change vs. Baseline (negative = better)")
        ax.set_title("Relative KPI Scorecard")
        ax.legend(fontsize=8, loc="center right", framealpha=0.92)
        ax.grid(True, axis="x", alpha=0.25)
        # Add breathing room for value labels
        lo, hi = ax.get_xlim()
        span = max(hi - lo, 20.0)
        ax.set_xlim(lo - 0.14 * span, hi + 0.18 * span)
    else:
        ax.text(0.5, 0.5, "Need baseline + ≥1 run\nfor relative scorecard", ha="center", va="center")
        ax.axis("off")

    fig.tight_layout()
    return fig, axs


# ---------------------------------------------------------------------------
# Figure 2: Comfort & Energy Time Series (Selected Runs Deep-Dive)
# ---------------------------------------------------------------------------
def plot_timeseries(
    runs: Mapping[str, tuple[pd.DataFrame, float]],
    limit: float = DEFAULT_CO2_LIMIT,
    kpis: Mapping[str, dict] | None = None,
    baseline_label: str = "baseline",
    smooth_window_min: int = 60,
):
    """5-panel aligned time series: CO2, Zone Temps + TOA, Power, Cumulative kWh, Discomfort."""
    kpis = kpis or {}
    labels = list(runs.keys())
    cmap = _color_map(labels)
    max_day = max(float(df["day"].iloc[-1]) for df, _ in runs.values())

    fig, axs = plt.subplots(5, 1, figsize=(15.5, 13.8), sharex=True)
    for ax in axs:
        shade_unoccupied(ax, max_day)
        ax.grid(True, alpha=0.25)

    # 1) Worst-zone CO2
    ax = axs[0]
    peak_co2_all = max(float(df["co2_worst"].max()) for df, _ in runs.values())
    for lab, (df, _) in runs.items():
        ax.plot(df["day"], df["co2_worst"], lw=1.4, color=cmap[lab], label=lab)
    ax.axhline(limit, color="#c0392b", ls="--", lw=1.2, label=f"BOPTEST UpperCO2 ({limit:.0f} ppm)")
    ax.axhline(limit - CO2_MARGIN_PPM, color="#e67e22", ls=":", lw=1.0, label=f"Soft margin ({limit - CO2_MARGIN_PPM:.0f} ppm)")
    if peak_co2_all > 930.0:
        ax.axhline(ASHRAE_CO2_REF, color="#555555", ls="-.", lw=0.9, label="1000 ppm ref")
    ax.set_ylabel("CO₂ [ppm]")
    ax.set_ylim(top=max(peak_co2_all, limit) + 95.0)
    ax.set_title("Worst-Zone CO₂ Concentration (gray = unoccupied 19:00–06:00)")
    ax.legend(fontsize=8, loc="upper right", ncol=4, framealpha=0.9)

    # 2) Zone Air Temperature Envelope + Outdoor Dry-Bulb
    ax = axs[1]
    # Shade 20-24 C comfort band during occupied hours
    for d in range(int(np.ceil(max_day))):
        ax.fill_between(
            [d + OCC_START_H / 24.0, d + OCC_END_H / 24.0],
            T_MIN_C,
            T_MAX_C,
            color="#2ecc71",
            alpha=0.14,
            lw=0,
            zorder=0,
        )
    ax.axhline(T_MIN_C, color="#1e8449", ls="--", lw=0.9, alpha=0.8)
    ax.axhline(T_MAX_C, color="#1e8449", ls="--", lw=0.9, alpha=0.8)

    for lab, (df, _) in runs.items():
        c = cmap[lab]
        ax.fill_between(df["day"], df["T_min_C"], df["T_max_C"], color=c, alpha=0.15, lw=0)
        ax.plot(df["day"], df["T_min_C"], lw=1.2, color=c, label=f"{lab} min/max zone T")
        ax.plot(df["day"], df["T_max_C"], lw=1.0, color=c, ls="--", alpha=0.85)

    # Subtle secondary axis for outdoor temperature (from first run)
    first_df = next(iter(runs.values()))[0]
    if first_df["T_oa_C"].notna().any():
        ax_oa = ax.twinx()
        ax_oa.plot(first_df["day"], first_df["T_oa_C"], color="#5d6d7e", ls=":", lw=1.1, alpha=0.75, label="Outdoor T (right)")
        ax_oa.set_ylabel("Outdoor T [°C]", color="#5d6d7e", fontsize=9)
        ax_oa.tick_params(axis="y", labelcolor="#5d6d7e", labelsize=8.5)
        ax_oa.grid(False)

    ax.set_ylabel("Zone Temp [°C]")
    t_lo = min(float(df["T_min_C"].min()) for df, _ in runs.values())
    t_hi = max(float(df["T_max_C"].max()) for df, _ in runs.values())
    ax.set_ylim(min(18.5, t_lo - 0.8), max(24.6, t_hi + 0.8))
    ax.set_title("Zone Air Temperature Envelope (solid = coldest zone, dashed = warmest zone; green = 20–24 °C occupied comfort)")
    ax.legend(fontsize=8, loc="upper left", ncol=2, framealpha=0.9)

    # 3) Total Electric Power (raw faded + rolling mean bold)
    ax = axs[2]
    max_smooth = 0.0
    for lab, (df, dt_s) in runs.items():
        c = cmap[lab]
        win = max(1, int(round((smooth_window_min * 60.0) / dt_s)))
        p_smooth = df["P_kW"].rolling(win, center=True, min_periods=1).mean()
        max_smooth = max(max_smooth, float(p_smooth.max()))
        ax.plot(df["day"], df["P_kW"], lw=0.7, color=c, alpha=0.22)
        ax.plot(
            df["day"],
            p_smooth,
            lw=1.7,
            color=c,
            label=f"{lab} ({smooth_window_min}-min mean; peak {df['P_kW'].max():.0f} kW)",
        )
    ax.set_ylabel("Power [kW]")
    ax.set_title(f"Total Logged Electric Power (bold = {smooth_window_min}-min rolling mean, faded = raw)")
    ax.legend(fontsize=8, loc="upper right", ncol=2, framealpha=0.88)

    # 4) Cumulative Energy [kWh] with end annotations (scaled to official KPI total if available & no step KPI)
    ax = axs[3]
    e_series = {}
    for lab, (df, _) in runs.items():
        s = df["E_kWh"].to_numpy(dtype=float)
        if not bool(df["has_step_kpi"].iloc[0]) and lab in kpis and kpis[lab].get("ener_tot") is not None and s[-1] > 0:
            s = s * (float(kpis[lab]["ener_tot"]) * TOTAL_FLOOR_AREA_M2 / s[-1])
        e_series[lab] = s
    base_e = float(e_series[baseline_label][-1]) if baseline_label in e_series else None
    y_max_e = max(float(s[-1]) for s in e_series.values())
    for lab, (df, _) in runs.items():
        c = cmap[lab]
        s = e_series[lab]
        ax.plot(df["day"], s, lw=1.8, color=c, label=lab)
        end_val = float(s[-1])
        suffix = f" ({100.0 * (end_val - base_e) / base_e:+.1f}%)" if (base_e and lab != baseline_label) else ""
        ax.annotate(
            f"{end_val:.1f} kWh{suffix}",
            (float(df["day"].iloc[-1]), end_val),
            xytext=(-6, 3),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=c,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
        )
    ax.set_ylim(0, y_max_e * 1.14)
    ax.set_ylabel("Energy [kWh]")
    ax.set_title("Cumulative Electric Energy Consumption")

    # 5) Cumulative Thermal Discomfort (+ IAQ Violation on right axis only when non-zero)
    ax = axs[4]
    t_series = {}
    i_series = {}
    for lab, (df, _) in runs.items():
        ts = df["t_dis_cum"].to_numpy(dtype=float)
        if not bool(df["has_step_kpi"].iloc[0]) and lab in kpis and kpis[lab].get("tdis_tot") is not None and ts[-1] > 0:
            ts = ts * (float(kpis[lab]["tdis_tot"]) / ts[-1])
        t_series[lab] = ts

        is_ = df["iaq_viol_cum"].to_numpy(dtype=float)
        if not bool(df["has_step_kpi"].iloc[0]) and lab in kpis and kpis[lab].get("idis_tot") is not None and is_[-1] > 0:
            is_ = is_ * (float(kpis[lab]["idis_tot"]) / is_[-1])
        i_series[lab] = is_

    max_iaq = max(float(s[-1]) for s in i_series.values())
    for lab, (df, _) in runs.items():
        c = cmap[lab]
        tot_t = float(t_series[lab][-1])
        cold_raw = float(df["t_dis_cold_cum"].iloc[-1])
        hot_raw = float(df["t_dis_hot_cum"].iloc[-1])
        ch_sum = cold_raw + hot_raw
        cold = tot_t * (cold_raw / ch_sum) if ch_sum > 0 else 0.0
        hot = tot_t * (hot_raw / ch_sum) if ch_sum > 0 else 0.0
        ax.plot(
            df["day"],
            t_series[lab],
            lw=1.7,
            color=c,
            label=f"{lab}: {tot_t:.2f} Kh/z (cold {cold:.2f}, hot {hot:.2f})",
        )
    ax.set_ylabel("Thermal Discomfort [Kh/z]")
    ax.set_xlabel("Simulation Time (Day & Hour)")

    if max_iaq > 0.05:
        ax_iaq = ax.twinx()
        for lab, (df, _) in runs.items():
            ax_iaq.plot(df["day"], i_series[lab], lw=1.3, ls="--", color=cmap[lab], alpha=0.85)
        ax_iaq.set_ylabel(f"IAQ Viol. >{limit:.0f} ppm (24h) [ppm·h/z] (dashed)", fontsize=9)
        ax_iaq.grid(False)
        ax.set_title(f"Cumulative Thermal Discomfort (solid) & 24h IAQ Violation > {limit:.0f} ppm (dashed)")
    else:
        ax.set_title("Cumulative Thermal Discomfort (occupied T outside 20–24 °C)")
        ax.text(
            0.99,
            0.08,
            f"Logged 24h IAQ violation (> {limit:.0f} ppm): 0.0 ppm·h/z for all shown runs",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            color="#1e8449",
            bbox=dict(boxstyle="round,pad=0.25", fc="#eafaf1", ec="#82e0aa", lw=0.8),
        )
    ax.legend(fontsize=8, loc="upper left", framealpha=0.88)

    format_day_axis(axs[-1], max_day)

    # Shared top figure legend for controller colors
    handles = [mpatches.Patch(color=cmap[l], label=l) for l in labels]
    handles.append(mpatches.Patch(color="#9aa5b1", alpha=0.25, label="Unoccupied (19:00–06:00)"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=9.5, frameon=True, bbox_to_anchor=(0.5, 0.998))
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.972])
    return fig, axs


# ---------------------------------------------------------------------------
# Figure 3: Air-Side & Control Action Diagnostics
# ---------------------------------------------------------------------------
def plot_control_diagnostics(
    runs: Mapping[str, tuple[pd.DataFrame, float]],
    baseline_label: str = "baseline",
):
    """3-panel air-side diagnostics: OA damper / alpha_OA, AHU air temps, supply airflow."""
    labels = list(runs.keys())
    cmap = _color_map(labels)
    max_day = max(float(df["day"].iloc[-1]) for df, _ in runs.values())

    fig, axs = plt.subplots(3, 1, figsize=(15.5, 9.6), sharex=True)
    for ax in axs:
        shade_unoccupied(ax, max_day)
        ax.grid(True, alpha=0.25)

    # 1) OA damper command vs mixing-box inferred outdoor air fraction
    ax = axs[0]
    for lab, (df, _) in runs.items():
        c = cmap[lab]
        if "oa_u" in df.columns:
            oa_occ = pd.to_numeric(df["oa_u"], errors="coerce").where(df["occupied"])
            slew = oa_occ.dropna().diff().abs().dropna().mean()
            ax.step(
                df["day"],
                oa_occ,
                where="post",
                lw=1.5,
                color=c,
                label=f"{lab} cmd yOA (mean |Δ|={slew:.2f})" if np.isfinite(slew) else f"{lab} cmd yOA",
            )
        if df["alpha_oa"].notna().any():
            ax.plot(
                df["day"],
                df["alpha_oa"].where(df["occupied"]),
                lw=1.1,
                ls="--",
                color=c,
                alpha=0.8,
                label=f"{lab} inferred α_OA",
            )
    ax.set_ylim(-0.04, 1.06)
    ax.set_ylabel("OA Fraction [0–1]")
    ax.set_title("Outdoor-Air Damper Command (solid) & Mixing-Box Inferred OA Fraction α_OA (dashed)")
    ax.legend(fontsize=8, loc="upper right", ncol=2, framealpha=0.88)

    # 2) AHU Temperatures (TSupSet, TSup, TMix, TRet, TOA)
    ax = axs[1]
    for lab, (df, _) in runs.items():
        c = cmap[lab]
        if "tsup_set_c" in df.columns:
            ts_set = pd.to_numeric(df["tsup_set_c"], errors="coerce").where(df["occupied"])
            if ts_set.notna().any():
                ax.step(df["day"], ts_set, where="post", lw=1.4, color=c, label=f"{lab} TSupSet")
        if df["T_sup_C"].notna().any():
            ax.plot(df["day"], df["T_sup_C"], lw=1.1, ls="-", color=c, alpha=0.85, label=f"{lab} TSup (meas)")
        if df["T_mix_C"].notna().any():
            ax.plot(df["day"], df["T_mix_C"], lw=1.0, ls=":", color=c, alpha=0.8, label=f"{lab} TMix")
    first_df = next(iter(runs.values()))[0]
    if first_df["T_oa_C"].notna().any():
        ax.plot(first_df["day"], first_df["T_oa_C"], lw=1.0, ls="-.", color="#5d6d7e", alpha=0.75, label="Outdoor T_OA")
    ax.axhline(FREEZE_STAT_C, color="#2980b9", ls="--", lw=0.9, alpha=0.7, label=f"Freeze-stat ({FREEZE_STAT_C:.0f} °C)")
    ax.axhline(12.0, color="#7f8c8d", ls=":", lw=0.8, alpha=0.6, label="Baseline occupied TSupSet (12 °C)")
    ax.set_ylabel("Temperature [°C]")
    y_lo, y_hi = ax.get_ylim()
    ax.set_ylim(y_lo, y_hi + 7.5)
    ax.set_title("AHU Air Temperatures (TSupSet, Measured TSup, Mixed Air TMix, Outdoor T_OA)")
    ax.legend(fontsize=7.8, loc="upper center", ncol=4, framealpha=0.9)

    # 3) AHU Supply Airflow
    ax = axs[2]
    for lab, (df, _) in runs.items():
        if "hvac_reaAhu_V_flow_sup_y" in df.columns:
            ax.plot(df["day"], df["hvac_reaAhu_V_flow_sup_y"], lw=1.3, color=cmap[lab], label=f"{lab} supply flow")
    ax.axhline(SYSTEM_MIN_OA_M3S, color="#2c3e50", ls="--", lw=1.0, label=f"System min OA ({SYSTEM_MIN_OA_M3S:.2f} m³/s)")
    ax.set_ylabel("Airflow [m³/s]")
    ax.set_xlabel("Simulation Time (Day & Hour)")
    ax.set_title(f"AHU Total Supply Airflow (design system flow = {SYSTEM_DESIGN_FLOW_M3S:.2f} m³/s)")
    ax.legend(fontsize=8, loc="upper right", ncol=3, framealpha=0.88)

    format_day_axis(axs[-1], max_day)
    fig.tight_layout()
    return fig, axs


# ---------------------------------------------------------------------------
# Figure 4: Spatial Zone Heatmap, Occupied Distributions & Diurnal Profile
# ---------------------------------------------------------------------------
def plot_spatial_and_distributions(
    runs: Mapping[str, tuple[pd.DataFrame, float]],
    limit: float = DEFAULT_CO2_LIMIT,
):
    """2x2 summary: Occupied CO2 & Temp distributions, 5-zone comfort heatmap, diurnal profile."""
    labels = list(runs.keys())
    cmap = _color_map(labels)

    fig, axs = plt.subplots(2, 2, figsize=(16.0, 10.6))

    # --- Top-Left: Occupied CO2 Distributions ---
    ax = axs[0, 0]
    co2_data = [runs[l][0].loc[runs[l][0]["occupied"], "co2_worst"].dropna().to_numpy() for l in labels]
    bp = ax.boxplot(
        co2_data,
        labels=labels,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        medianprops=dict(color="black", lw=1.6),
    )
    for patch, lab in zip(bp["boxes"], labels):
        patch.set_facecolor(cmap[lab])
        patch.set_alpha(0.65)
    # Overlay actual occupied peak marker
    for i, vals in enumerate(co2_data, start=1):
        if len(vals):
            ax.scatter(i, np.max(vals), marker="^", s=55, color="#c0392b", zorder=5, label="Occupied peak" if i == 1 else None)
    ax.axhline(limit, color="#c0392b", ls="--", lw=1.2, label=f"UpperCO2 ({limit:.0f} ppm)")
    ax.axhline(limit - CO2_MARGIN_PPM, color="#e67e22", ls=":", lw=1.0, label=f"Margin ({limit - CO2_MARGIN_PPM:.0f} ppm)")
    ax.set_ylabel("Worst-Zone CO₂ [ppm]")
    ax.set_title("Occupied Worst-Zone CO₂ Distribution (5–95% whiskers + peak ▲)")
    ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.25)

    # --- Top-Right: Occupied Zone Temperature Distributions (all 5 zones pooled) ---
    ax = axs[0, 1]
    t_data = []
    for lab in labels:
        df = runs[lab][0]
        occ = df[df["occupied"]]
        t_cols = [f"T_{z}_C" for z in ZONES if f"T_{z}_C" in occ.columns]
        t_data.append(occ[t_cols].to_numpy().ravel())
    ax.axhspan(T_MIN_C, T_MAX_C, color="#2ecc71", alpha=0.14, lw=0, label="Comfort band (20–24 °C)")
    ax.axhline(T_MIN_C, color="#1e8449", ls="--", lw=1.0)
    ax.axhline(T_MAX_C, color="#1e8449", ls="--", lw=1.0)
    bp = ax.boxplot(
        t_data,
        labels=labels,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        medianprops=dict(color="black", lw=1.6),
    )
    for patch, lab in zip(bp["boxes"], labels):
        patch.set_facecolor(cmap[lab])
        patch.set_alpha(0.65)
    for i, vals in enumerate(t_data, start=1):
        if len(vals):
            ax.scatter(i, np.min(vals), marker="v", s=45, color="#2980b9", zorder=5, label="Min occ. T" if i == 1 else None)
            ax.scatter(i, np.max(vals), marker="^", s=45, color="#c0392b", zorder=5, label="Max occ. T" if i == 1 else None)
    ax.set_ylabel("Zone Air Temperature [°C]")
    ax.set_title("Occupied Zone Temperature Distribution Across All 5 Zones (5–95% + min/max)")
    ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.25)

    # --- Bottom-Left: 5-Zone Spatial Comfort Heatmap ---
    ax = axs[1, 0]
    mat = np.zeros((len(labels), len(ZONE_ORDER)), dtype=float)
    cell_texts = []
    for i, lab in enumerate(labels):
        df = runs[lab][0]
        occ = df[df["occupied"]]
        row_txt = []
        for j, z in enumerate(ZONE_ORDER):
            kh = float(df[f"t_dis_{z}_cum"].iloc[-1]) if f"t_dis_{z}_cum" in df.columns else 0.0
            mat[i, j] = kh
            tmin = float(occ[f"T_{z}_C"].min()) if f"T_{z}_C" in occ.columns else np.nan
            tmax = float(occ[f"T_{z}_C"].max()) if f"T_{z}_C" in occ.columns else np.nan
            cmax = float(occ[f"hvac_reaZon{z}_CO2Zon_y"].max()) if f"hvac_reaZon{z}_CO2Zon_y" in occ.columns else np.nan
            row_txt.append(f"{kh:.2f} Kh\n{tmin:.1f}–{tmax:.1f}°C\n{cmax:.0f} ppm")
        cell_texts.append(row_txt)

    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=max(float(mat.max()) * 1.05, 0.5))
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Zone Thermal Discomfort [Kh]", fontsize=8.5)
    for i in range(len(labels)):
        for j in range(len(ZONE_ORDER)):
            dark_bg = mat[i, j] > 0.6 * max(float(mat.max()), 0.5)
            ax.text(
                j,
                i,
                cell_texts[i][j],
                ha="center",
                va="center",
                fontsize=7.6,
                color="white" if dark_bg else "#111111",
                fontweight="bold" if j == 0 else "normal",
            )
    ax.set_xticks(np.arange(len(ZONE_ORDER)))
    ax.set_xticklabels([f"{z}\n({ZONE_AREAS_M2[z]:.0f} m²)" for z in ZONE_ORDER], fontsize=8.5)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_title("Per-Zone Comfort Breakdown (Thermal Discomfort, Occ. T Range, Peak CO₂)")

    # --- Bottom-Right: Diurnal (Hour-of-Day) Average Profile ---
    ax = axs[1, 1]
    hours = np.arange(24)
    ax.axvspan(0, OCC_START_H, color="#9aa5b1", alpha=0.14, lw=0)
    ax.axvspan(OCC_END_H, 24, color="#9aa5b1", alpha=0.14, lw=0)

    # Occupancy schedule reference curve on subtle secondary scale
    ax_co2 = ax.twinx()
    for lab, (df, _) in runs.items():
        c = cmap[lab]
        hr_bin = np.floor(df["hour"]).astype(int).clip(0, 23)
        p_hourly = df.groupby(hr_bin)["P_kW"].mean().reindex(hours)
        co2_hourly = df.groupby(hr_bin)["co2_worst"].mean().reindex(hours)
        ax.plot(hours + 0.5, p_hourly, lw=1.7, color=c, label=f"{lab} Power")
        ax_co2.plot(hours + 0.5, co2_hourly, lw=1.2, ls="--", color=c, alpha=0.75)

    # Show documented occupancy ramp shape along bottom
    h_fine = np.linspace(0, 24, 241)
    occ_frac = _occupancy_schedule_fraction(h_fine)
    p_top = max(float(ax.get_ylim()[1]), 1.0)
    ax.fill_between(h_fine, 0, occ_frac * (0.22 * p_top), color="#f1c40f", alpha=0.16, lw=0, label="Occupancy profile (shape)")

    ax_co2.axhline(limit, color="#c0392b", ls=":", lw=1.0, alpha=0.8)
    p_hi = ax.get_ylim()[1]
    ax.set_ylim(0, p_hi * 1.24)
    c_lo, c_hi = ax_co2.get_ylim()
    ax_co2.set_ylim(c_lo, max(c_hi, limit + 30.0) * 1.12)
    ax.set_xlim(0, 24)
    ax.set_xticks(np.arange(0, 25, 3))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 3)], fontsize=8.5)
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Hourly Mean Power [kW] (solid)")
    ax_co2.set_ylabel("Hourly Mean Worst-Zone CO₂ [ppm] (dashed)", fontsize=9)
    ax.set_title("Diurnal Average Profile: Electric Power (solid) & Worst-Zone CO₂ (dashed)")
    ax.legend(fontsize=7.8, loc="upper right", ncol=2, framealpha=0.9)
    ax.grid(True, alpha=0.25)
    ax_co2.grid(False)

    fig.tight_layout()
    return fig, axs


# ---------------------------------------------------------------------------
# Multi-Scenario Generalization Check (across BOPTEST test periods)
# ---------------------------------------------------------------------------
def load_generalization_results(
    gen_dir: str | Path,
    periods: list[str] | tuple[str, ...] = tuple(BOPTEST_PERIODS),
    controllers: list[str] | tuple[str, ...] = ("baseline", "sac_smoke"),
    baseline_label: str = "baseline",
    candidate_label: str = "sac_smoke",
    limit: float = DEFAULT_CO2_LIMIT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load `<period>_<controller>.csv` (+ `*_kpi.json`) from `gen_dir` into tidy & delta tables."""
    gen_dir = Path(gen_dir)
    records = []
    for period in periods:
        for ctrl in controllers:
            csv_path = gen_dir / f"{period}_{ctrl}.csv"
            if not csv_path.exists():
                continue
            df, dt_s = load(csv_path, limit=limit)
            kpi = load_kpi(csv_path)
            tot = _effective_totals(ctrl, df, kpi)
            occ = df[df["occupied"]]
            days_sim = (df["time"].iloc[-1] - df["time"].iloc[0] + dt_s) / 86400.0

            oa_slew = np.nan
            tsup_slew = np.nan
            if "oa_u" in df.columns:
                oa_occ = pd.to_numeric(occ["oa_u"], errors="coerce").dropna()
                if len(oa_occ) > 1:
                    oa_slew = float(oa_occ.diff().abs().dropna().mean())
            if "tsup_set_c" in df.columns:
                ts_occ = pd.to_numeric(occ["tsup_set_c"], errors="coerce").dropna()
                if len(ts_occ) > 1:
                    tsup_slew = float(ts_occ.diff().abs().dropna().mean())

            rec = {
                "period": period,
                "controller": ctrl,
                "dt_s": int(round(dt_s)),
                "days": round(days_sim, 2),
                "E_kWh": float(tot["E_kWh"]),
                "P_peak_kW": float(tot["P_peak_kW"]),
                "cost_tot": float(kpi["cost_tot"]) if (kpi and kpi.get("cost_tot") is not None) else np.nan,
                "emis_tot": float(kpi["emis_tot"]) if (kpi and kpi.get("emis_tot") is not None) else np.nan,
                "T_dis_Kh_z": float(tot["T_dis"]),
                "T_cold_Kh_z": float(df["t_dis_cold_cum"].iloc[-1]),
                "T_hot_Kh_z": float(df["t_dis_hot_cum"].iloc[-1]),
                "T_dis_area_Kh_z": float(df["t_dis_area_cum"].iloc[-1]),
                "IAQ_viol_ppm_h_z": float(tot["IAQ_viol"]),
                "max_CO2_24h_ppm": float(df["co2_worst"].max()),
                "occ_max_CO2_ppm": float(occ["co2_worst"].max()),
                "pct_24h_>limit": 100.0 * float((df["co2_worst"] > limit).mean()),
                "T_min_occ_C": float(occ["T_min_C"].min()),
                "T_max_occ_C": float(occ["T_max_C"].max()),
                "E_heat_pump_kWh": float(df["E_heat_pump_kWh"].iloc[-1]),
                "E_chiller_kWh": float(df["E_chiller_kWh"].iloc[-1]),
                "E_supply_fan_kWh": float(df["E_supply_fan_kWh"].iloc[-1]),
                "E_pumps_kWh": float(df["E_pumps_kWh"].iloc[-1]),
                "oa_slew": oa_slew,
                "tsup_slew_C": tsup_slew,
                "source": str(tot["source"]),
            }
            records.append(rec)

    gen_df = pd.DataFrame(records)
    if gen_df.empty:
        return gen_df, pd.DataFrame()

    # Build per-period candidate vs baseline delta table
    delta_rows = []
    present_periods = [p for p in periods if p in gen_df["period"].values]
    for period in present_periods:
        sub = gen_df[gen_df["period"] == period].set_index("controller")
        if baseline_label not in sub.index or candidate_label not in sub.index:
            continue
        b = sub.loc[baseline_label]
        c = sub.loc[candidate_label]
        dE_pct = 100.0 * (c["E_kWh"] - b["E_kWh"]) / b["E_kWh"] if b["E_kWh"] > 0 else np.nan
        dP_pct = 100.0 * (c["P_peak_kW"] - b["P_peak_kW"]) / b["P_peak_kW"] if b["P_peak_kW"] > 0 else np.nan
        delta_rows.append(
            {
                "period": period,
                "days": c["days"],
                "base_kWh": round(b["E_kWh"], 1),
                "cand_kWh": round(c["E_kWh"], 1),
                "dE_%": round(dE_pct, 1),
                "base_peak_kW": round(b["P_peak_kW"], 1),
                "cand_peak_kW": round(c["P_peak_kW"], 1),
                "dPeak_%": round(dP_pct, 1),
                "base_Tdis": round(b["T_dis_Kh_z"], 2),
                "cand_Tdis": round(c["T_dis_Kh_z"], 2),
                "dTdis": round(c["T_dis_Kh_z"] - b["T_dis_Kh_z"], 2),
                "cand_cold": round(c["T_cold_Kh_z"], 2),
                "cand_hot": round(c["T_hot_Kh_z"], 2),
                "base_IAQ": round(b["IAQ_viol_ppm_h_z"], 2),
                "cand_IAQ": round(c["IAQ_viol_ppm_h_z"], 2),
                "cand_max_CO2_24h": round(c["max_CO2_24h_ppm"], 1),
                "cand_occ_CO2": round(c["occ_max_CO2_ppm"], 1),
            }
        )

    delta_df = pd.DataFrame(delta_rows)
    if len(delta_df) > 1:
        tot_b_e = delta_df["base_kWh"].sum()
        tot_c_e = delta_df["cand_kWh"].sum()
        summary_row = {
            "period": "ALL (sum/mean)",
            "days": round(delta_df["days"].sum(), 1),
            "base_kWh": round(tot_b_e, 1),
            "cand_kWh": round(tot_c_e, 1),
            "dE_%": round(100.0 * (tot_c_e - tot_b_e) / tot_b_e, 1) if tot_b_e > 0 else np.nan,
            "base_peak_kW": round(delta_df["base_peak_kW"].max(), 1),
            "cand_peak_kW": round(delta_df["cand_peak_kW"].max(), 1),
            "dPeak_%": round(
                100.0 * (delta_df["cand_peak_kW"].max() - delta_df["base_peak_kW"].max()) / delta_df["base_peak_kW"].max(),
                1,
            ),
            "base_Tdis": round(delta_df["base_Tdis"].mean(), 2),
            "cand_Tdis": round(delta_df["cand_Tdis"].mean(), 2),
            "dTdis": round(delta_df["dTdis"].mean(), 2),
            "cand_cold": round(delta_df["cand_cold"].mean(), 2),
            "cand_hot": round(delta_df["cand_hot"].mean(), 2),
            "base_IAQ": round(delta_df["base_IAQ"].mean(), 2),
            "cand_IAQ": round(delta_df["cand_IAQ"].mean(), 2),
            "cand_max_CO2_24h": round(delta_df["cand_max_CO2_24h"].max(), 1),
            "cand_occ_CO2": round(delta_df["cand_occ_CO2"].max(), 1),
        }
        delta_df = pd.concat([delta_df, pd.DataFrame([summary_row])], ignore_index=True)

    return gen_df, delta_df


def plot_generalization_summary(
    gen_df: pd.DataFrame,
    baseline_label: str = "baseline",
    candidate_label: str = "sac_smoke",
    limit: float = DEFAULT_CO2_LIMIT,
):
    """2x2 generalization dashboard comparing baseline vs candidate across BOPTEST scenarios."""
    periods = [p for p in BOPTEST_PERIODS if p in gen_df["period"].values]
    extra = [p for p in gen_df["period"].unique() if p not in periods]
    periods = periods + extra
    if not periods:
        raise ValueError("gen_df contains no scenarios to plot.")

    short_labels = [PERIOD_SHORT_LABELS.get(p, p) for p in periods]
    cmap = _color_map([baseline_label, candidate_label])
    x = np.arange(len(periods))
    w = 0.34

    def _get(period: str, ctrl: str, col: str, default: float = 0.0) -> float:
        sub = gen_df[(gen_df["period"] == period) & (gen_df["controller"] == ctrl)]
        if sub.empty or pd.isna(sub[col].iloc[0]):
            return default
        return float(sub[col].iloc[0])

    fig, axs = plt.subplots(2, 2, figsize=(16.5, 10.6))

    # --- Top-Left: Paired Subsystem Energy Breakdown (scaled to official KPI E_kWh) ---
    ax = axs[0, 0]
    bar_tops = []
    for offset, ctrl in [(-w / 2 - 0.02, baseline_label), (w / 2 + 0.02, candidate_label)]:
        kpis_e = np.array([_get(p, ctrl, "E_kWh") for p in periods])
        raw_parts = {
            group_name: np.array([_get(p, ctrl, f"E_{group_name.lower().replace(' ', '_')}_kWh") for p in periods])
            for group_name in POWER_GROUPS
        }
        raw_sum = sum(raw_parts.values())
        scale = np.where(raw_sum > 0, kpis_e / raw_sum, 1.0)
        bottom = np.zeros(len(periods), dtype=float)
        for group_name in POWER_GROUPS:
            vals = raw_parts[group_name] * scale
            ax.bar(
                x + offset,
                vals,
                bottom=bottom,
                width=w,
                color=SUBSYSTEM_COLORS[group_name],
                edgecolor="black" if ctrl == candidate_label else "white",
                linewidth=0.7 if ctrl == candidate_label else 0.5,
                hatch="///" if ctrl == candidate_label else None,
                alpha=0.92,
                label=group_name if ctrl == baseline_label else None,
            )
            bottom += vals
        bar_tops.append(bottom)

    max_top = max(float(np.max(bt)) for bt in bar_tops) if bar_tops else 1.0
    for i, p in enumerate(periods):
        be = _get(p, baseline_label, "E_kWh")
        ce = _get(p, candidate_label, "E_kWh")
        top = max(bar_tops[0][i], bar_tops[1][i])
        if be > 0 and ce > 0:
            pct = 100.0 * (ce - be) / be
            col = "#1e8449" if pct <= 0 else "#c0392b"
            ax.text(
                i,
                top + 0.03 * max_top,
                f"{pct:+.1f}%\n({ce:.0f} vs {be:.0f})",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color=col,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.5)
    ax.set_ylim(0, max_top * 1.24)
    ax.set_ylabel("Total Energy [kWh]")
    ax.set_title(f"Energy by Scenario & Subsystem (solid = {baseline_label}, hatched = {candidate_label})")
    ax.legend(fontsize=8, loc="upper right", ncol=2, framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.25)

    # --- Top-Right: Scenario x Metric Generalization Scorecard Heatmap ---
    ax = axs[0, 1]
    col_names = ["ΔEnergy\n[%]", "ΔPeak kW\n[%]", "ΔT_dis\n[Kh/z]", "IAQ Viol (24h)\n[ppm·h/z]", "Peak CO₂ (24h)\n[ppm]"]
    raw_mat = np.zeros((len(periods), len(col_names)), dtype=float)
    norm_mat = np.zeros_like(raw_mat)  # [-1 (good/green) .. +1 (bad/red)]
    txt_mat = []

    for i, p in enumerate(periods):
        be = _get(p, baseline_label, "E_kWh")
        ce = _get(p, candidate_label, "E_kWh")
        bp = _get(p, baseline_label, "P_peak_kW")
        cp = _get(p, candidate_label, "P_peak_kW")
        bt = _get(p, baseline_label, "T_dis_Kh_z")
        ct = _get(p, candidate_label, "T_dis_Kh_z")
        iaq = _get(p, candidate_label, "IAQ_viol_ppm_h_z")
        co2 = _get(p, candidate_label, "max_CO2_24h_ppm")

        dE = 100.0 * (ce - be) / be if be > 0 else 0.0
        dP = 100.0 * (cp - bp) / bp if bp > 0 else 0.0
        dT = ct - bt
        raw_mat[i] = [dE, dP, dT, iaq, co2]
        norm_mat[i] = [
            np.clip(dE / 25.0, -1.0, 1.0),
            np.clip(dP / 35.0, -1.0, 1.0),
            np.clip(dT / 1.5, -1.0, 1.0),
            np.clip((iaq - 1.0) / 20.0, -0.3, 1.0) if iaq > 0.5 else -0.4,
            np.clip((co2 - limit) / 60.0, -0.6, 1.0),
        ]
        txt_mat.append([f"{dE:+.1f}%", f"{dP:+.1f}%", f"{dT:+.2f}", f"{iaq:.2f}", f"{co2:.0f}"])

    im = ax.imshow(norm_mat, cmap="RdYlGn_r", aspect="auto", vmin=-1.0, vmax=1.0)
    for i in range(len(periods)):
        for j in range(len(col_names)):
            val_n = norm_mat[i, j]
            ax.text(
                j,
                i,
                txt_mat[i][j],
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="white" if abs(val_n) > 0.72 else "#111111",
            )
    ax.set_xticks(np.arange(len(col_names)))
    ax.set_xticklabels(col_names, fontsize=8.5)
    ax.set_yticks(np.arange(len(periods)))
    ax.set_yticklabels([PERIOD_SHORT_LABELS.get(p, p).replace("\n", " ") for p in periods], fontsize=8.5)
    ax.set_title(f"Generalization Scorecard: {candidate_label} vs. {baseline_label} (green = good, red = worse)")

    # --- Bottom-Left: Thermal Discomfort Split (Cold <20C vs Hot >24C, scaled to official tdis_tot) ---
    ax = axs[1, 0]
    for offset, ctrl in [(-w / 2 - 0.02, baseline_label), (w / 2 + 0.02, candidate_label)]:
        cold_raw = np.array([_get(p, ctrl, "T_cold_Kh_z") for p in periods])
        hot_raw = np.array([_get(p, ctrl, "T_hot_Kh_z") for p in periods])
        tot_t = np.array([_get(p, ctrl, "T_dis_Kh_z") for p in periods])
        ch_sum = cold_raw + hot_raw
        scale_t = np.where(ch_sum > 0, tot_t / ch_sum, 0.0)
        cold = cold_raw * scale_t
        hot = hot_raw * scale_t
        is_cand = ctrl == candidate_label
        ax.bar(
            x + offset,
            cold,
            width=w,
            color="#3498db",
            edgecolor="black" if is_cand else "white",
            hatch="///" if is_cand else None,
            alpha=0.88,
            label="Cold (<20 °C)" if not is_cand else None,
        )
        ax.bar(
            x + offset,
            hot,
            bottom=cold,
            width=w,
            color="#e74c3c",
            edgecolor="black" if is_cand else "white",
            hatch="///" if is_cand else None,
            alpha=0.88,
            label="Hot (>24 °C)" if not is_cand else None,
        )
        for i in range(len(periods)):
            ax.text(
                i + offset,
                tot_t[i] + 0.03 * max(1.0, float(gen_df["T_dis_Kh_z"].max())),
                f"{tot_t[i]:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold" if is_cand else "normal",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.5)
    ax.set_ylim(0, max(1.0, float(gen_df["T_dis_Kh_z"].max())) * 1.25)
    ax.set_ylabel("Thermal Discomfort [Kh/z]")
    ax.set_title(f"Thermal Discomfort Split: Cold vs. Hot (solid = {baseline_label}, hatched = {candidate_label})")
    handles = [
        mpatches.Patch(facecolor="#3498db", label="Cold (<20 °C)"),
        mpatches.Patch(facecolor="#e74c3c", label="Hot (>24 °C)"),
        mpatches.Patch(facecolor="#cccccc", edgecolor="white", label=baseline_label),
        mpatches.Patch(facecolor="#cccccc", edgecolor="black", hatch="///", label=candidate_label),
    ]
    ax.legend(handles=handles, fontsize=8, loc="upper left", ncol=2, framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.25)

    # --- Bottom-Right: IAQ Violation & 24h Peak CO2 Across Scenarios ---
    ax = axs[1, 1]
    ax_co2 = ax.twinx()
    max_iaq = max(1.0, float(gen_df["IAQ_viol_ppm_h_z"].max()))
    for offset, ctrl in [(-w / 2 - 0.02, baseline_label), (w / 2 + 0.02, candidate_label)]:
        iaqs = np.array([_get(p, ctrl, "IAQ_viol_ppm_h_z") for p in periods])
        co2s = np.array([_get(p, ctrl, "max_CO2_24h_ppm") for p in periods])
        ax.bar(
            x + offset,
            iaqs,
            width=w,
            color=cmap[ctrl],
            alpha=0.55,
            edgecolor=cmap[ctrl],
            label=f"{ctrl} IAQ viol (bars)",
        )
        ax_co2.scatter(
            x + offset,
            co2s,
            s=75,
            color=cmap[ctrl],
            edgecolor="black",
            marker="^" if ctrl == candidate_label else "o",
            zorder=5,
            label=f"{ctrl} 24h peak CO₂ (right)",
        )
        for i in range(len(periods)):
            ax_co2.annotate(
                f"{co2s[i]:.0f}",
                (i + offset, co2s[i]),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                fontsize=7.5,
                fontweight="bold" if ctrl == candidate_label else "normal",
                color=cmap[ctrl],
            )
    ax_co2.axhline(limit, color="#c0392b", ls="--", lw=1.1, label=f"UpperCO2 ({limit:.0f} ppm)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.5)
    ax.set_ylim(0, max_iaq * 1.42)
    co2_hi = max(limit + 60.0, float(gen_df["max_CO2_24h_ppm"].max()) + 125.0)
    co2_lo = min(500.0, float(gen_df["max_CO2_24h_ppm"].min()) - 40.0)
    ax_co2.set_ylim(co2_lo, co2_hi)
    ax.set_ylabel("IAQ Discomfort (24h) [ppm·h/z] (bars)")
    ax_co2.set_ylabel("24h Peak CO₂ [ppm] (markers)")
    ax.set_title("IAQ Comfort Across Scenarios (Bars = official idis_tot, Markers = 24h Peak CO₂)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_co2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="upper left", ncol=2, framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.25)
    ax_co2.grid(False)

    fig.tight_layout()
    return fig, axs


# ---------------------------------------------------------------------------
# CLI entrypoint (backwards compatible)
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="+")
    p.add_argument("--labels", nargs="*", help="legend labels (default: file names)")
    p.add_argument(
        "--limit",
        type=float,
        default=DEFAULT_CO2_LIMIT,
        help=f"CO2 limit line in ppm (default: {DEFAULT_CO2_LIMIT:.0f}, BOPTEST UpperCO2)",
    )
    p.add_argument("--save", help="output image file (default: <first csv name>_plot.png, or comparison.png)")
    p.add_argument("--show", action="store_true", help="also open the figure in a window")
    a = p.parse_args()

    labels = a.labels or [Path(f).stem for f in a.csv]
    if len(labels) != len(a.csv):
        p.error("--labels must have one entry per CSV file")

    run_files = dict(zip(labels, a.csv))
    runs, kpis = load_runs(run_files, limit=a.limit)
    summary = summarize_runs(runs, limit=a.limit, kpis=kpis)
    print(summary.to_string(index=False))

    fig, _ = plot_timeseries(runs, limit=a.limit)
    out = a.save or (f"{Path(a.csv[0]).stem}_plot.png" if len(a.csv) == 1 else "comparison.png")
    fig.savefig(out, dpi=150)
    print(f"Saved {Path(out).resolve()}")
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()
