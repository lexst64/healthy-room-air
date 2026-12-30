#!/usr/bin/env python3
"""
Threshold-based CO2 ventilation control for the BOPTEST test case
`multizone_office_simple_air`, using a locally running BOPTEST (docker).

Rule (with hysteresis), evaluated every control step:
  * if the highest zone CO2 > HIGH ppm      -> boost ventilation
      (outdoor-air damper -> --oa-boost, return damper -> 1 - --oa-boost)
  * if the highest zone CO2 < LOW ppm       -> return to idle ventilation
      (outdoor-air damper -> --oa-idle, return damper -> 1 - --oa-idle)
  * in between                              -> keep the previous state

Run the baseline for comparison with `--controller baseline` (no overrides).

Start BOPTEST first, e.g. from the project1-boptest repo:
    docker compose up web worker provision
The script assumes the BOPTEST REST API of recent versions (>= 0.5), where
a test case is selected by name with POST /testcases/<name>/select and a
scenario with PUT /scenario/<testid> (this also initialises the test at the
scenario start and returns the first measurements).

Usage examples:
    python main.py --controller baseline  --out base.csv
    python main.py --controller threshold --out thr.csv
    python main.py --period typical_heat_day --high 1000 --low 800
"""

import argparse
import csv
import inspect
import json
import sys
import time
from pathlib import Path
from typing import cast

import requests

TESTCASE = "multizone_office_simple_air"
ZONES = ["Cor", "Eas", "Nor", "Sou", "Wes"]
OCC_START_H, OCC_END_H = 6.0, 19.0  # HVAC occupied period from the docs
# Middle floor zone areas from BOPTEST docs (p. 1): Cor + 2*(Nor/Sou) + 2*(Eas/Wes)
TOTAL_FLOOR_AREA_M2 = 984.672 + 2.0 * 207.58 + 2.0 * 131.416  # 1662.664 m2
DEFAULT_UPPER_CO2_PPM = 894.0  # BOPTEST multizone_office_simple_air UpperCO2[*]

LOG_POINTS = [
    "hvac_reaZonCor_CO2Zon_y",  # CO2 core zone [ppm]
    "hvac_reaZonEas_CO2Zon_y",  # CO2 east zone [ppm]
    "hvac_reaZonNor_CO2Zon_y",  # CO2 north zone [ppm]
    "hvac_reaZonSou_CO2Zon_y",  # CO2 south zone [ppm]
    "hvac_reaZonWes_CO2Zon_y",  # CO2 west zon [ppm]
    # occupied comfort range is 20-24 C (293.15-297.15 K).
    "hvac_reaZonCor_TZon_y",  # core zone temperature [K]
    "hvac_reaZonEas_TZon_y",  # east zone temperature [K]
    "hvac_reaZonNor_TZon_y",  # north zone temperature [K]
    "hvac_reaZonSou_TZon_y",  # south zone temperature [K]
    "hvac_reaZonWes_TZon_y",  # west zone temperature [K]
    "hvac_reaZonCor_V_flow_y",  # discharge airflow to core zone [m3/s]
    "hvac_reaZonEas_V_flow_y",  # discharge airflow to east zone [m3/s]
    "hvac_reaZonNor_V_flow_y",  # discharge airflow to north zone [m3/s]
    "hvac_reaZonSou_V_flow_y",  # discharge airflow to south zone [m3/s]
    "hvac_reaZonWes_V_flow_y",  # discharge airflow to west zone [m3/s]
    "hvac_reaAhu_V_flow_sup_y",  # total supply airflow [m3/s]; set by the baseline fan.
    "hvac_reaAhu_V_flow_ret_y",  # return airflow [m3/s]
    "hvac_reaAhu_TMix_y",  # mixed air temperature [K] (outside + return air)
    "hvac_reaAhu_TRet_y",  # return air temperature [K]
    "hvac_reaAhu_TSup_y",  # supply air temperature [K] after the coils
    "hvac_reaAhu_PFanSup_y",  # supply fan power [W]
    "hvac_reaAhu_PPumHea_y",  # AHU heating coil pump power [W]
    "hvac_reaAhu_PPumCoo_y",  # AHU cooling coil pump power [W]
    "heaPum_reaPHeaPum_y",  # heat pump power (makes hot water for heating) [W]
    "heaPum_reaPPumDis_y",  # hot water distribution pump power [W]
    "chi_reaPChi_y",  # chiller power (makes cold water for cooling) [W]
    "chi_reaPPumDis_y",  # chilled water distribution pump power [W]
    "weaSta_reaWeaTDryBul_y",  # outside air temperature [K]
    "weaSta_reaWeaWinSpe_y",  # outside wind speed [m/s]
]


def kpi_sidecar_path(csv_path: str | Path) -> Path:
    """Return the companion JSON path where official BOPTEST KPIs are persisted."""
    p = Path(csv_path)
    return p.with_name(f"{p.stem}_kpi.json")


def save_kpi_sidecar(
    csv_path: str | Path,
    kpi: dict | None,
    meta: dict | None = None,
) -> Path | None:
    """Persist official BOPTEST KPIs alongside a simulation CSV for offline analysis."""
    if not csv_path or kpi is None:
        return None
    out_path = kpi_sidecar_path(csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(kpi)
    if payload.get("ener_tot") is not None:
        payload["ener_kWh"] = float(payload["ener_tot"]) * TOTAL_FLOOR_AREA_M2
    if meta:
        payload["_meta"] = dict(meta)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_path


class Boptest:
    def __init__(self, url, testid=None):
        self.url = url.rstrip("/")
        self.testid = testid

    def _call(self, method, path, timeout=300, expect_json=True, **kw):
        r = requests.request(method, f"{self.url}{path}", timeout=timeout, **kw)
        try:
            body = r.json()
        except ValueError:
            r.raise_for_status()
            if not expect_json:
                return r.text
            raise
        if r.status_code >= 400:
            raise RuntimeError(f"{method} {path} failed: {body}")
        if not isinstance(body, dict):
            return body  # e.g. GET /status returns a bare string like "Running"
        if body.get("status", r.status_code) >= 400:
            raise RuntimeError(f"{method} {path} failed: {body}")
        return body

    def select(self, name=TESTCASE, wait_s=300):
        body = self._call("POST", f"/testcases/{name}/select")
        self.testid = body.get("testid") or (body.get("payload") or {}).get("testid")
        if not self.testid:
            raise RuntimeError(f"No testid in select response: {body}")
        # Newer versions start the test case asynchronously: wait until running.
        t0 = time.time()
        while time.time() - t0 < wait_s:
            try:
                st = self._call("GET", f"/status/{self.testid}")
                if isinstance(st, dict):
                    st = st.get("payload")
                if st == "Running":
                    break
            except RuntimeError:
                break  # older versions have no /status endpoint
            time.sleep(2)
        return self.testid

    def name(self):
        return self._call("GET", f"/name/{self.testid}")["payload"]

    def set_scenario(self, time_period, electricity_price="constant"):
        body = self._call(
            "PUT",
            f"/scenario/{self.testid}",
            timeout=600,
            json={"time_period": time_period, "electricity_price": electricity_price},
        )
        return body.get("payload") or {}

    def set_step(self, step):
        self._call("PUT", f"/step/{self.testid}", json={"step": step})

    def advance(self, u):
        return self._call("POST", f"/advance/{self.testid}", json=u)["payload"]

    def forecast(self, point_names, horizon, interval):
        return self._call(
            "PUT",
            f"/forecast/{self.testid}",
            json={
                "point_names": point_names,
                "horizon": horizon,
                "interval": interval,
            },
            timeout=60,
        )["payload"]

    def kpi(self):
        return self._call("GET", f"/kpi/{self.testid}")["payload"]

    def stop(self):
        if not self.testid:
            return
        try:
            self._call("PUT", f"/stop/{self.testid}", timeout=30, expect_json=False)
        except Exception as exc:
            print(f"(could not stop test case {self.testid}: {exc})", file=sys.stderr)


class BaselineController:
    """No overrides: the built-in BOPTEST controller stays in charge."""

    boosting = False

    def update(self, meas):
        return {}


def _damper_override(oa):
    """Build BOPTEST override inputs so OA and return dampers sum to 1.0."""
    return {
        "hvac_oveAhu_yOA_activate": 1,
        "hvac_oveAhu_yOA_u": oa,
        "hvac_oveAhu_yRet_activate": 1,
        "hvac_oveAhu_yRet_u": 1.0 - oa,
    }


class ScheduleController:
    """Fixed time-of-day schedule: hold the outdoor-air damper at `oa_boost`
    inside [start_h, end_h) and at `oa_idle` outside it (return damper = 1 - oa).
    Ignores CO2 completely (open-loop)."""

    def __init__(self, start_h, end_h, oa_boost, oa_idle):
        self.start_h, self.end_h, self.oa_boost, self.oa_idle = (
            start_h,
            end_h,
            oa_boost,
            oa_idle,
        )
        self.boosting = False

    def update(self, meas):
        if "time" not in meas:
            return {}
        hour = (meas["time"] % 86400) / 3600.0
        self.boosting = self.start_h <= hour < self.end_h
        return _damper_override(self.oa_boost if self.boosting else self.oa_idle)


class ThresholdController:
    """CO2 threshold rule with hysteresis acting on the AHU outdoor-air damper."""

    def __init__(self, high, low, oa_boost, oa_idle):
        if low >= high:
            raise ValueError("--low must be smaller than --high")
        self.high, self.low, self.oa_boost, self.oa_idle = high, low, oa_boost, oa_idle
        self.boosting = False

    def update(self, meas):
        co2 = [
            meas[f"hvac_reaZon{z}_CO2Zon_y"]
            for z in ZONES
            if f"hvac_reaZon{z}_CO2Zon_y" in meas
        ]
        if co2:
            worst = max(co2)
            if not self.boosting and worst > self.high:
                self.boosting = True
            elif self.boosting and worst < self.low:
                self.boosting = False

        return _damper_override(self.oa_boost if self.boosting else self.oa_idle)


def run(
    url: str = "http://127.0.0.1:8000",
    controller: str = "threshold",
    period: str = "peak_heat_day",
    price: str = "constant",
    step: int = 300,
    days: float = 14,
    high: float = 1000.0,
    low: float = 800.0,
    oa_boost: float = 1.0,
    oa_idle: float = 0.3,
    sched_start: float = 7.0,
    sched_end: float = 18.0,
    out: str | Path | None = "co2_threshold_log.csv",
    record_step_kpis: bool = False,
    verbose: bool = True,
):
    """Run a BOPTEST simulation and return ``(rows, kpi)``.

    Safe to call directly from a Jupyter notebook with keyword arguments
    (pass ``out=None`` to skip writing a CSV file).
    """
    if controller not in ("threshold", "baseline", "schedule"):
        raise ValueError(
            f"Unknown controller {controller!r}; expected 'threshold', 'baseline', or 'schedule'"
        )

    if controller == "baseline":
        ctrl = BaselineController()
    elif controller == "schedule":
        ctrl = ScheduleController(sched_start, sched_end, oa_boost, oa_idle)
    else:
        ctrl = ThresholdController(high, low, oa_boost, oa_idle)

    bop = Boptest(url)
    bop.select()
    if verbose:
        print(f"Test id: {bop.testid}  ({bop.name()})")
    try:
        init = bop.set_scenario(period, price)
        meas = cast(
            dict,
            (
                init.get("time_period")
                if isinstance(init.get("time_period"), dict)
                else {}
            ),
        )
        if "time" not in meas and verbose:
            print(
                "Warning: scenario response had no initial measurements; "
                "start time unknown, using the first advance as reference."
            )
        bop.set_step(step)

        horizon = days * 86400
        t0 = meas.get("time")
        rows = []
        n = 0
        t0_wall = time.time()
        while True:
            u = ctrl.update(meas) if meas else {}
            meas = bop.advance(u)
            t = meas["time"]
            if t0 is None:
                t0 = t - step
            row = {"time": t, "boosting": int(ctrl.boosting)}
            row["co2_max"] = max(
                (meas[f"hvac_reaZon{z}_CO2Zon_y"] for z in ZONES), default=float("nan")
            )
            if record_step_kpis:
                step_kpi = bop.kpi()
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
            for p in LOG_POINTS:
                row[p] = meas.get(p, "")
            rows.append(row)
            n += 1
            if verbose and n % 288 == 0:  # about once per simulated day at 300 s
                print(
                    f"  day {(t - t0) / 86400:5.1f}  "
                    f"CO2max={row['co2_max']:.0f} ppm  boost={row['boosting']}  "
                    f"({time.time() - t0_wall:.0f} s wall)"
                )
            if t - t0 >= horizon:
                break

        kpi = bop.kpi()
    finally:
        bop.stop()

    if out:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        kpi_path = save_kpi_sidecar(
            out_path,
            kpi,
            meta={
                "controller": controller,
                "period": period,
                "price": price,
                "step": step,
                "days": days,
                "floor_area_m2": TOTAL_FLOOR_AREA_M2,
            },
        )
    else:
        kpi_path = None

    if verbose:
        summarize(rows, step=step, high=high)
        print("\nBOPTEST KPIs:")
        print(json.dumps(kpi, indent=2))
        if out:
            print(f"\nLog written to {out}")
            if kpi_path:
                print(f"KPIs written to {kpi_path}")

    return rows, kpi


def summarize(rows, step: int = 300, high: float = 1000.0):
    dt_h = step / 3600.0
    occ = [r for r in rows if OCC_START_H <= (r["time"] % 86400) / 3600.0 < OCC_END_H]
    print(
        f"\nAir quality during occupied hours ({OCC_START_H:.0f}:00-{OCC_END_H:.0f}:00), "
        f"limit {high:.0f} ppm:"
    )
    for z in ZONES:
        key = f"hvac_reaZon{z}_CO2Zon_y"
        vals = [float(r[key]) for r in occ if r[key] != ""]
        if not vals:
            continue
        above = [v for v in vals if v > high]
        exceed = sum(v - high for v in above) * dt_h
        print(
            f"  {z}: max {max(vals):6.0f} ppm | above limit {100 * len(above) / len(vals):5.1f} % "
            f"of time | exceedance {exceed:7.1f} ppm*h"
        )
    boost_h = sum(r["boosting"] for r in rows) * dt_h
    print(f"Boost active for {boost_h:.1f} h of {len(rows) * dt_h:.1f} h simulated")


def main():
    defaults = {
        name: param.default
        for name, param in inspect.signature(run).parameters.items()
    }
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--url", default=defaults["url"], help="BOPTEST web service URL"
    )
    p.add_argument(
        "--controller",
        choices=["threshold", "baseline", "schedule"],
        default=defaults["controller"],
    )
    p.add_argument(
        "--period",
        default=defaults["period"],
        help="peak_heat_day, typical_heat_day, peak_cool_day, typical_cool_day, mix_day",
    )
    p.add_argument(
        "--price", default=defaults["price"], help="constant, dynamic or highly_dynamic"
    )
    p.add_argument("--step", type=int, default=defaults["step"], help="control step in seconds")
    p.add_argument("--days", type=float, default=defaults["days"], help="simulated days after warmup")
    p.add_argument(
        "--high",
        type=float,
        default=defaults["high"],
        help="CO2 ppm above which ventilation is boosted",
    )
    p.add_argument(
        "--low",
        type=float,
        default=defaults["low"],
        help="CO2 ppm below which ventilation returns to --oa-idle",
    )
    p.add_argument(
        "--oa-boost",
        type=float,
        default=defaults["oa_boost"],
        help="outdoor-air damper position while boosting (0-1)",
    )
    p.add_argument(
        "--oa-idle",
        type=float,
        default=defaults["oa_idle"],
        help="outdoor-air damper position while idle (0-1)",
    )
    p.add_argument(
        "--sched-start",
        type=float,
        default=defaults["sched_start"],
        help="schedule controller: hour of day when the OA damper override starts",
    )
    p.add_argument(
        "--sched-end",
        type=float,
        default=defaults["sched_end"],
        help="schedule controller: hour of day when the override ends",
    )
    p.add_argument("--out", default=defaults["out"])
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
