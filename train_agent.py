#!/usr/bin/env python3
"""
Simple Stable-Baselines3 (SAC) smoke test for CO2 ventilation control on the
BOPTEST `multizone_office_simple_air` test case.

Environment design:
  - Action (1D continuous, normalized to [-1, 1]):
      Outdoor-air damper position `yOA` in [0, 1], with return damper coupled
      as `yRet = 1 - yOA` (matching `main.py`).
  - Observations (7 features, normalized to [-1, 1]):
      Time of day, all 5 zone CO2 concentrations, and outdoor dry-bulb temp.
  - Reward:
      Incremental negative weighted BOPTEST KPIs:
        -(100 * cost_tot + 1.0 * tdis_tot + 0.01 * idis_tot)

After training, saves the model to `models/sac_smoke.zip`.
"""

from collections import OrderedDict
import csv
import json
from pathlib import Path
import sys

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import requests
from stable_baselines3 import SAC

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "boptestGymService"))

from boptestGymEnv import BoptestGymEnv, NormalizedActionWrapper  # noqa: E402
from main import LOG_POINTS, ZONES  # noqa: E402

# ---------------------------------------------------------------------------
# Smoke-test configuration
# ---------------------------------------------------------------------------
URL = "http://127.0.0.1:8000"
TESTCASE = "multizone_office_simple_air"

START_TIME = 19 * 24 * 3600       # Day 19 (aligns with peak_heat_day in baseline.csv)
EPISODE_LENGTH = 24 * 3600        # 1 day (96 steps at 900 s)
WARMUP_PERIOD = 24 * 3600         # 1 day warmup
STEP_PERIOD = 900                 # 15 min control step

# Reward weights (calibrated to 3-day KPI magnitudes: cost~0.02-0.07, tdis~2, idis~0-590)
W_COST = 100.0
W_TDIS = 1.0
W_IDIS = 0.01

# SAC smoke-test budget
TOTAL_TIMESTEPS = 500
LEARNING_STARTS = 100
BATCH_SIZE = 64
SEED = 42

MODEL_PATH = ROOT / "models" / "sac_smoke"
EVAL_CSV_PATH = ROOT / "logs" / "experiments" / "sac_smoke.csv"

# Note: `time` MUST be the first key so BoptestGymEnv applies modulo upper_obs_bounds[0]
OBSERVATIONS = OrderedDict(
    [
        ("time", (0.0, 86400.0)),
        ("hvac_reaZonCor_CO2Zon_y", (350.0, 2500.0)),
        ("hvac_reaZonEas_CO2Zon_y", (350.0, 2500.0)),
        ("hvac_reaZonNor_CO2Zon_y", (350.0, 2500.0)),
        ("hvac_reaZonSou_CO2Zon_y", (350.0, 2500.0)),
        ("hvac_reaZonWes_CO2Zon_y", (350.0, 2500.0)),
        ("weaSta_reaWeaTDryBul_y", (243.15, 323.15)),
    ]
)


class OfficeCO2Env(BoptestGymEnv):
    """BoptestGymEnv with coupled OA/return dampers and IAQ-aware KPI reward."""

    def __init__(
        self,
        *args,
        w_cost: float = W_COST,
        w_tdis: float = W_TDIS,
        w_idis: float = W_IDIS,
        **kwargs,
    ):
        self.w_cost = w_cost
        self.w_tdis = w_tdis
        self.w_idis = w_idis
        self.last_res: dict = {}
        super().__init__(*args, **kwargs)

    def step(self, action):
        oa = float(np.clip(action[0], 0.0, 1.0))
        u = {
            "hvac_oveAhu_yOA_u": oa,
            "hvac_oveAhu_yOA_activate": 1.0,
            "hvac_oveAhu_yRet_u": 1.0 - oa,
            "hvac_oveAhu_yRet_activate": 1.0,
        }
        res = requests.post(
            f"{self.url}/advance/{self.testid}", json=u, timeout=300
        ).json()["payload"]
        self.last_res = res

        reward = self.get_reward()
        self.episode_rewards.append(reward)

        terminated = self.compute_terminated(res, reward)
        truncated = self.compute_truncated(res, reward)
        observations = self.get_observations(res)
        info = {"oa_u": oa}

        if (terminated or truncated) and self.render_episodes:
            self.render()

        return observations, reward, terminated, truncated, info

    def get_reward(self):
        kpis = self.get_kpis()
        cost = float(kpis.get("cost_tot") or 0.0)
        tdis = float(kpis.get("tdis_tot") or 0.0)
        idis = float(kpis.get("idis_tot") or 0.0)

        objective_integrand = (
            self.w_cost * cost + self.w_tdis * tdis + self.w_idis * idis
        )
        reward = -(objective_integrand - self.objective_integrand)
        self.objective_integrand = objective_integrand
        return float(reward)


class NormalizedObsWrapper(gym.ObservationWrapper):
    """Rescale Box observations to [-1, 1] as float32 and update observation_space."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        assert isinstance(env.observation_space, spaces.Box)
        self._low = env.observation_space.low.astype(np.float32)
        self._high = env.observation_space.high.astype(np.float32)
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=env.observation_space.shape,
            dtype=np.float32,
        )

    def observation(self, observation):
        scaled = 2.0 * (observation - self._low) / (self._high - self._low) - 1.0
        return np.clip(scaled, -1.0, 1.0).astype(np.float32)


def make_env() -> gym.Env:
    env = OfficeCO2Env(
        url=URL,
        testcase=TESTCASE,
        actions=["hvac_oveAhu_yOA_u"],
        observations=OBSERVATIONS,
        random_start_time=False,
        start_time=START_TIME,
        max_episode_length=EPISODE_LENGTH,
        warmup_period=WARMUP_PERIOD,
        step_period=STEP_PERIOD,
    )
    env = NormalizedObsWrapper(env)
    env = NormalizedActionWrapper(env)
    return env


def main() -> None:
    env = make_env()
    try:
        model = SAC(
            "MlpPolicy",
            env,
            learning_starts=LEARNING_STARTS,
            batch_size=BATCH_SIZE,
            seed=SEED,
            verbose=1,
        )
        print(
            f"Training SAC on {TESTCASE} for {TOTAL_TIMESTEPS} timesteps "
            f"(step={STEP_PERIOD}s, episode={EPISODE_LENGTH // 3600}h)..."
        )
        model.learn(total_timesteps=TOTAL_TIMESTEPS)

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        model.save(MODEL_PATH)
        print(f"Model saved to {MODEL_PATH.with_suffix('.zip')}")
    finally:
        env.unwrapped.stop()


if __name__ == "__main__":
    main()
