#!/usr/bin/env python3
"""
Plot and compare CSV logs written by main.py.

    pip install pandas matplotlib

    python plot_results.py base.csv                       # -> base_plot.png
    python plot_results.py base.csv thr.csv               # -> comparison.png
    python plot_results.py base.csv thr.csv --labels baseline threshold --limit 1000
    python plot_results.py base.csv thr.csv --save my_figure.png --show
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ZONES = ["Cor", "Eas", "Nor", "Sou", "Wes"]
OCC_START_H, OCC_END_H = 6.0, 19.0
T_MIN_K, T_MAX_K = 293.15, 297.15  # occupied comfort range: 20-24 C
# Logged electric power points (W). AHU coil pumps are not in the log.
POWER_COLS = [
    "heaPum_reaPHeaPum_y",
    "heaPum_reaPPumDis_y",
    "chi_reaPChi_y",
    "chi_reaPPumDis_y",
    "hvac_reaAhu_PFanSup_y",
]


def load(path, limit=1000.0):
    df = pd.read_csv(path)
    df["day"] = (df["time"] - df["time"].iloc[0]) / 86400.0
    df["hour"] = (df["time"] % 86400) / 3600.0
    df["occupied"] = (df["hour"] >= OCC_START_H) & (df["hour"] < OCC_END_H)
    cols = [c for c in POWER_COLS if c in df.columns]
    df["P_kW"] = df[cols].fillna(0).sum(axis=1) / 1000.0
    dt_s = df["time"].diff().median()
    dt_h = dt_s / 3600.0
    df["E_kWh"] = (df["P_kW"] * dt_h).cumsum()

    co2_cols = [f"hvac_reaZon{z}_CO2Zon_y" for z in ZONES if f"hvac_reaZon{z}_CO2Zon_y" in df.columns]
    df["co2_worst"] = df[co2_cols].max(axis=1)
    if co2_cols:
        co2_excess = (df[co2_cols] - limit).clip(lower=0.0).mean(axis=1)
        df["iaq_viol_cum"] = (co2_excess.where(df["occupied"], 0.0) * dt_h).cumsum()
    else:
        df["iaq_viol_cum"] = 0.0

    t_cols = [f"hvac_reaZon{z}_TZon_y" for z in ZONES if f"hvac_reaZon{z}_TZon_y" in df.columns]
    if t_cols:
        t_excess = (
            (T_MIN_K - df[t_cols]).clip(lower=0.0) + (df[t_cols] - T_MAX_K).clip(lower=0.0)
        ).mean(axis=1)
        df["t_dis_cum"] = (t_excess.where(df["occupied"], 0.0) * dt_h).cumsum()
    else:
        df["t_dis_cum"] = 0.0

    return df, dt_s


def shade_boost(ax, df, color):
    if "boosting" not in df.columns or df["boosting"].sum() == 0:
        return
    on = df["boosting"].astype(bool)
    ax.fill_between(df["day"], 0, 1, where=on, color=color, alpha=0.12,
                    transform=ax.get_xaxis_transform(), step="post")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="+")
    p.add_argument("--labels", nargs="*", help="legend labels (default: file names)")
    p.add_argument("--limit", type=float, default=1000.0, help="CO2 limit line in ppm")
    p.add_argument("--save", help="output image file (default: <first csv name>_plot.png, or comparison.png for several runs)")
    p.add_argument("--show", action="store_true", help="also open the figure in a window")
    a = p.parse_args()

    labels = a.labels or [Path(f).stem for f in a.csv]
    if len(labels) != len(a.csv):
        p.error("--labels must have one entry per CSV file")
    runs = [load(f, limit=a.limit) for f in a.csv]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    fig, axs = plt.subplots(5, 1, figsize=(12, 12), sharex=True)

    # 1) CO2
    ax = axs[0]
    if len(runs) == 1:
        df, _ = runs[0]
        for z in ZONES:
            col = f"hvac_reaZon{z}_CO2Zon_y"
            if col in df.columns:
                ax.plot(df["day"], df[col], lw=0.9, label=z)
        shade_boost(ax, df, "tab:red")
        ax.set_title(f"Zone CO2 - {labels[0]}")
    else:
        for (df, _), lab, c in zip(runs, labels, colors):
            ax.plot(df["day"], df["co2_worst"], lw=0.9, color=c, label=lab)
            shade_boost(ax, df, c)
        ax.set_title("Worst-zone CO2")
    ax.axhline(a.limit, color="k", ls="--", lw=1, label=f"limit {a.limit:.0f} ppm")
    ax.set_ylabel("CO2 [ppm]")
    ax.legend(ncol=4, fontsize=8, loc="upper right")

    # 2) electric power
    ax = axs[1]
    for (df, _), lab, c in zip(runs, labels, colors):
        ax.plot(df["day"], df["P_kW"], lw=0.8, color=c, label=lab)
    ax.set_ylabel("Electric power [kW]")
    ax.set_title("Total logged electric power (heat pump, chiller, supply fan, distribution pumps)")
    if len(runs) > 1:
        ax.legend(fontsize=8, loc="upper right")

    # 3) cumulative energy
    ax = axs[2]
    for (df, _), lab, c in zip(runs, labels, colors):
        ax.plot(df["day"], df["E_kWh"], lw=1.4, color=c, label=lab)
    ax.set_ylabel("Cumulative energy [kWh]")
    if len(runs) > 1:
        ax.legend(fontsize=8, loc="upper left")

    # 4) IAQ violation index (cumulative occupied CO2 exceedance per zone)
    ax = axs[3]
    for (df, _), lab, c in zip(runs, labels, colors):
        ax.plot(df["day"], df["iaq_viol_cum"], lw=1.4, color=c, label=lab)
    ax.set_ylabel("IAQ viol. [ppm·h/z]")
    ax.set_title(f"Cumulative IAQ violation index (occupied CO2 > {a.limit:.0f} ppm, zone mean)")
    if len(runs) > 1:
        ax.legend(fontsize=8, loc="upper left")

    # 5) Thermal discomfort (cumulative occupied deviation outside 20-24 C per zone)
    ax = axs[4]
    for (df, _), lab, c in zip(runs, labels, colors):
        ax.plot(df["day"], df["t_dis_cum"], lw=1.4, color=c, label=lab)
    ax.set_ylabel("Discomfort [Kh/z]")
    ax.set_title("Cumulative thermal discomfort (occupied T outside 20-24 °C, zone mean)")
    ax.set_xlabel("Days since start of test period")
    if len(runs) > 1:
        ax.legend(fontsize=8, loc="upper left")

    fig.tight_layout()

    # Console summary
    print(
        f"{'run':<16}{'E [kWh]':>10}{'occ. max CO2':>14}{'% occ. > limit':>16}"
        f"{'IAQ [ppm*h/z]':>15}{'Tdis [Kh/z]':>13}{'boost [h]':>11}"
    )
    for (df, dt), lab in zip(runs, labels):
        occ = df[df["occupied"]]
        pct = 100.0 * (occ["co2_worst"] > a.limit).mean()
        iaq = df["iaq_viol_cum"].iloc[-1]
        tdis = df["t_dis_cum"].iloc[-1]
        boost_h = df["boosting"].sum() * dt / 3600.0 if "boosting" in df.columns else 0.0
        print(
            f"{lab:<16}{df['E_kWh'].iloc[-1]:>10.1f}{occ['co2_worst'].max():>14.0f}"
            f"{pct:>16.1f}{iaq:>15.1f}{tdis:>13.2f}{boost_h:>11.1f}"
        )

    out = a.save or (
        f"{Path(a.csv[0]).stem}_plot.png" if len(a.csv) == 1 else "comparison.png"
    )
    fig.savefig(out, dpi=150)
    print(f"Saved {Path(out).resolve()}")
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()