"""Gym registrations for the palm-sized quadruped (``palm_quad``).

``WL-PalmQuad-<Phase>-v0`` (50 Hz policy) and ``WL-PalmQuad-<Phase>-100Hz-v0`` (100 Hz), each with a ``-Play``
variant. Phases: Phase1-Flat, Phase2-Flat3Axis, Phase3-DR, Biped1-StandUp, Biped2-Balance, Biped3-Walk.
"""

import gymnasium as gym

from .tasks import PHASES, RATES, class_name, runner_name, task_id

_ENV = "wheel_legged_rl.envs.legged_env:LeggedEnv"
_AGENTS = "wheel_legged_rl.agents.rsl_rl_ppo_cfg"


TASK_IDS = []
for _phase in PHASES:
    for _hz in RATES:
        for _play in (False, True):
            _id = task_id(_phase, _hz, _play)
            TASK_IDS.append(_id)
            gym.register(
                id=_id,
                entry_point=_ENV,
                disable_env_checker=True,
                kwargs={
                    "env_cfg_entry_point": f"{__name__}.env_cfg:{class_name(_phase, _hz, _play)}",
                    "rsl_rl_cfg_entry_point": f"{_AGENTS}:{runner_name(_phase, _hz)}",
                },
            )
