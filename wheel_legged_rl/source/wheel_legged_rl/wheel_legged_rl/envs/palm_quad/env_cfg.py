"""palm_quad task configurations: the wheel-less legged env + PALM_QUAD_SPEC + a phase YAML + a policy rate.

Quadruped phases (``configs/palm_quad/phase*.yaml``): 1 stand -> walk forward/backward, 2 three-axis commands,
3 full domain randomisation. Biped mode (stand on the rear legs, same 12 joints): ``biped1_standup``,
``biped2_balance``, ``biped3_walk``. Every phase is registered at 50 Hz (decimation 10) and 100 Hz (decimation 5).

Foot variant: ``WL_PALM_QUAD_FOOT=point`` selects the point-foot URDF (案 B) instead of the paw pads (案 A).
"""

from __future__ import annotations

import os
from pathlib import Path

from isaaclab.utils import configclass

from ...robots.palm_quad import ACTION_SCALE, make_palm_quad_spec
from ..legged_env_cfg import (
    LeggedEnvCfg,
    apply_legged_phase_config,
    configure_for_legged_robot,
    finalize_legged,
    set_policy_rate,
)
from .tasks import PHASES, RATES, class_name

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "palm_quad"


def foot_variant() -> str:
    foot = os.environ.get("WL_PALM_QUAD_FOOT", "pad")
    if foot not in ("pad", "point"):
        raise ValueError(f"WL_PALM_QUAD_FOOT must be 'pad' or 'point', got {foot!r}")
    return foot


def build(cfg: LeggedEnvCfg, yaml_name: str, policy_hz: float) -> None:
    configure_for_legged_robot(cfg, make_palm_quad_spec(foot=foot_variant()), ACTION_SCALE)
    apply_legged_phase_config(cfg, CONFIG_DIR / yaml_name)
    set_policy_rate(cfg, policy_hz)


def make_play(cfg: LeggedEnvCfg) -> None:
    """Small, noise-free, un-pushed variant with the full command range from the start."""
    cfg.scene.num_envs = 32
    cfg.observations.policy.enable_corruption = False
    cfg.events.push_robot = None
    cfg.events.reset_base.params["pose_range"] = {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "yaw": (0.0, 0.0)}
    cmd = cfg.commands.base_velocity
    cmd.ranges = cmd.limit_ranges.copy()
    for name in ("lin_vel_x_levels", "lin_vel_y_levels", "ang_vel_z_levels"):
        setattr(cfg.curriculum, name, None)
    finalize_legged(cfg)


def _make(yaml_name: str, hz: int, play: bool):
    def __post_init__(self):
        LeggedEnvCfg.__post_init__(self)
        build(self, yaml_name, hz)
        if play:
            make_play(self)

    return __post_init__


for _phase, _yaml in PHASES.items():
    for _hz in RATES:
        for _play in (False, True):
            _name = class_name(_phase, _hz, _play)
            globals()[_name] = configclass(
                type(_name, (LeggedEnvCfg,), {"__post_init__": _make(_yaml, _hz, _play), "__module__": __name__})
            )
