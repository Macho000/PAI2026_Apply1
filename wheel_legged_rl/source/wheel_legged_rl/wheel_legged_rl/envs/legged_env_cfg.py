"""Manager-based environment for legged robots *without* wheels (``palm_quad``: quadruped and rear-leg biped mode).

Same mechanics as ``base_env_cfg`` (phase YAML -> overrides, unlisted rewards disabled, ``finalize``), with the
wheel terms replaced by foot terms. ``LeggedEnvCfg`` subclasses ``WheelLeggedEnvCfg`` so that the scripts
(``train.py``, ``evaluate.py``, ``play.py``) and ``finalize`` work unchanged.

Interface (fixed across the phases of one task family so that weights transfer):

    policy obs (45) = imu_base_ang_vel 3 | imu_projected_gravity 3 | velocity_commands 3 | joint_pos_rel 12
                    | joint_vel_rel 12 | last_action 12
    critic obs      = policy terms without noise and *without the IMU error* | terrain_height_scan 117
                    | base_lin_vel 3 | joint_effort 12 | foot_contact 4
                    (+ privileged randomisation values from Phase 3: friction 8, base inertial 5, Kp 12, Kd 12,
                    strength 12, joint friction 24, delay 1, battery 1, backlash 12, armature 12, IMU error 6)
    action (12)     = JointPositionAction(legs), per joint-type scale (``RobotSpec``-side gain design)

The height map is *asymmetric*: the scanner stays in the scene (0.3 x 0.2 m, 0.025 m grid) and feeds the
``base_height`` reward and the critic only; the policy never sees it (``deploy.yaml`` then has no perception).

Physics 2 ms (``sim.dt = 0.002``); the policy rate is set by :func:`set_policy_rate` (50 Hz -> decimation 10,
100 Hz -> decimation 5). The command delay is given in milliseconds in the phase YAML (``command_delay_ms``).
"""

from __future__ import annotations

import re
from dataclasses import MISSING
from pathlib import Path

from isaaclab.envs import mdp as ilmdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from ..events import events as wl_ev
from ..observations import observations as wl_obs
from ..observations import privileged as wl_priv
from ..rewards import legged as lg_rew
from ..rewards import rewards as wl_rew
from ..robots.builder import build_articulation_cfg
from ..robots.robot_config import RobotSpec
from ..terrains.terrain_config import apply_terrain_section
from ..utils.config_loader import apply_overrides, apply_reward_section, load_yaml, resolve_config_path
from ..utils.rates import decimation_for_rate, delay_steps
from .base_env_cfg import (
    CurriculumCfg,
    EventCfg,
    TerminationsCfg,
    WheelLeggedEnvCfg,
    WheelLeggedInfoCfg,
    WheelLeggedSceneCfg,
    finalize,
)

LEGGED_HEIGHT_SCAN_SIZE = (0.3, 0.2)
LEGGED_HEIGHT_SCAN_RESOLUTION = 0.025  # 13 x 9 = 117 rays
PHYSICS_DT = 0.002

_LEGS = SceneEntityCfg("robot", joint_names=MISSING)
_FEET_SENSOR = SceneEntityCfg("contact_forces", body_names=MISSING)


@configclass
class LeggedSceneCfg(WheelLeggedSceneCfg):
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 2.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(
            resolution=LEGGED_HEIGHT_SCAN_RESOLUTION, size=list(LEGGED_HEIGHT_SCAN_SIZE)
        ),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )


@configclass
class LeggedActionsCfg:
    JointPositionAction = ilmdp.JointPositionActionCfg(
        asset_name="robot", joint_names=MISSING, scale=0.25, use_default_offset=True
    )


@configclass
class LeggedPolicyObsCfg(ObsGroup):
    """Signals available on the robot (IMU with mounting error and gyro bias). Order = deploy interface."""

    base_ang_vel = ObsTerm(func=wl_obs.imu_base_ang_vel, scale=0.25, noise=Unoise(n_min=-0.2, n_max=0.2))
    projected_gravity = ObsTerm(func=wl_obs.imu_projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
    velocity_commands = ObsTerm(func=ilmdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos_rel = ObsTerm(
        func=ilmdp.joint_pos_rel, params={"asset_cfg": _LEGS}, noise=Unoise(n_min=-0.01, n_max=0.01)
    )
    joint_vel_rel = ObsTerm(
        func=ilmdp.joint_vel_rel, params={"asset_cfg": _LEGS}, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5)
    )
    last_action = ObsTerm(func=ilmdp.last_action)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True
        self.history_length = 1


@configclass
class LeggedCriticObsCfg(LeggedPolicyObsCfg):
    """True (error-free) IMU signals + privileged state. The height map is critic-only (asymmetric)."""

    base_ang_vel = ObsTerm(func=ilmdp.base_ang_vel, scale=0.25)
    projected_gravity = ObsTerm(func=ilmdp.projected_gravity)
    terrain_height_scan = ObsTerm(
        func=wl_obs.terrain_height_scan,
        params={"sensor_cfg": SceneEntityCfg("height_scanner"), "offset": MISSING},
        scale=10.0,  # +-5 cm -> +-0.5
        clip=(-1.0, 1.0),
    )
    base_lin_vel = ObsTerm(func=ilmdp.base_lin_vel, scale=2.0)
    joint_effort = ObsTerm(func=ilmdp.joint_effort, params={"asset_cfg": _LEGS}, scale=5.0)  # peak ~0.1-0.3 N m
    foot_contact = ObsTerm(func=wl_obs.foot_contact, params={"sensor_cfg": _FEET_SENSOR, "threshold": 0.1})
    # privileged randomisation values (Phase 3 on; Phases 1-2 disable them with ``null``)
    foot_friction = ObsTerm(
        func=wl_priv.wheel_friction, params={"asset_cfg": SceneEntityCfg("robot", body_names=MISSING)}
    )
    base_inertial = ObsTerm(
        func=wl_priv.base_inertial_params,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "center": (0.02, 0.0, 0.0, 0.0, 1.1),
            "half_width": (0.03, 0.005, 0.005, 0.005, 0.4),
        },
    )
    kp_scale = ObsTerm(func=wl_priv.actuator_gain_scale, params={"asset_cfg": _LEGS, "gain": "stiffness"})
    kd_scale = ObsTerm(func=wl_priv.actuator_gain_scale, params={"asset_cfg": _LEGS, "gain": "damping"})
    motor_strength = ObsTerm(func=wl_priv.motor_strength, params={"asset_cfg": _LEGS})
    joint_friction = ObsTerm(
        func=wl_priv.joint_friction,
        params={
            "asset_cfg": _LEGS,
            "static_center": 0.0135,
            "static_half_width": 0.0085,
            "viscous_center": 1.0e-4,
            "viscous_half_width": 1.0e-4,
        },
    )
    command_delay = ObsTerm(func=wl_priv.command_delay, params={"asset_cfg": SceneEntityCfg("robot")})
    battery_voltage = ObsTerm(func=wl_priv.battery_voltage, params={"asset_cfg": SceneEntityCfg("robot")})
    backlash = ObsTerm(func=wl_priv.backlash, params={"asset_cfg": _LEGS})
    armature_scale = ObsTerm(func=wl_priv.armature_scale, params={"asset_cfg": _LEGS})
    imu_error = ObsTerm(func=wl_priv.imu_error)

    def __post_init__(self):
        super().__post_init__()
        self.enable_corruption = False


@configclass
class LeggedObservationsCfg:
    policy: LeggedPolicyObsCfg = LeggedPolicyObsCfg()
    critic: LeggedCriticObsCfg = LeggedCriticObsCfg()


@configclass
class LeggedRewardsCfg:
    """All available terms; weights only from the phase YAML (unlisted = disabled)."""

    track_lin_vel_xy = RewTerm(
        func=ilmdp.track_lin_vel_xy_exp, weight=0.0, params={"command_name": "base_velocity", "std": 0.1}
    )
    track_ang_vel_z = RewTerm(
        func=ilmdp.track_ang_vel_z_exp, weight=0.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    # biped mode: velocity in the heading frame (belly direction) and world yaw rate
    track_lin_vel_heading = RewTerm(
        func=lg_rew.track_lin_vel_heading_exp,
        weight=0.0,
        params={"command_name": "base_velocity", "std": 0.1, "forward_axis": (0.0, 0.0, -1.0)},
    )
    track_ang_vel_world_z = RewTerm(
        func=lg_rew.track_ang_vel_world_z_exp, weight=0.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    alive = RewTerm(func=ilmdp.is_alive, weight=0.0)
    flat_orientation = RewTerm(func=ilmdp.flat_orientation_l2, weight=0.0)
    gravity_alignment = RewTerm(func=lg_rew.gravity_alignment, weight=0.0, params={"target": (0.0, 0.0, -1.0)})
    lin_vel_z = RewTerm(func=ilmdp.lin_vel_z_l2, weight=0.0)
    ang_vel_xy = RewTerm(func=ilmdp.ang_vel_xy_l2, weight=0.0)
    termination = RewTerm(func=ilmdp.is_terminated, weight=0.0)
    stand_still = RewTerm(
        func=lg_rew.stand_still_legs,
        weight=0.0,
        params={"command_name": "base_velocity", "leg_cfg": _LEGS, "command_threshold": 0.02},
    )
    action_rate = RewTerm(func=ilmdp.action_rate_l2, weight=0.0)
    mech_power_legs = RewTerm(func=wl_rew.mechanical_power, weight=0.0, params={"asset_cfg": _LEGS})
    torque_utilization = RewTerm(
        func=lg_rew.torque_utilization_l2, weight=0.0, params={"asset_cfg": _LEGS, "peak": 0.1}
    )
    joint_pos_limits_legs = RewTerm(func=ilmdp.joint_pos_limits, weight=0.0, params={"asset_cfg": _LEGS})
    joint_deviation = RewTerm(func=ilmdp.joint_deviation_l1, weight=0.0, params={"asset_cfg": _LEGS})
    base_height = RewTerm(
        func=ilmdp.base_height_l2,
        weight=0.0,
        params={"target_height": MISSING, "sensor_cfg": SceneEntityCfg("height_scanner")},
    )
    undesired_contacts = RewTerm(
        func=ilmdp.undesired_contacts,
        weight=0.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING), "threshold": 0.1},
    )
    front_feet_contacts = RewTerm(  # biped mode: front feet on the ground
        func=ilmdp.undesired_contacts,
        weight=0.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING), "threshold": 0.1},
    )
    feet_air_time = RewTerm(
        func=lg_rew.feet_air_time,
        weight=0.0,
        params={"command_name": "base_velocity", "sensor_cfg": _FEET_SENSOR, "threshold": 0.1, "min_command": 0.02},
    )
    feet_slide = RewTerm(
        func=lg_rew.feet_slide,
        weight=0.0,
        params={
            "sensor_cfg": _FEET_SENSOR,
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "contact_threshold": 0.1,
        },
    )


@configclass
class LeggedTerminationsCfg(TerminationsCfg):
    base_contact = DoneTerm(
        func=ilmdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING), "threshold": 0.1},
    )


@configclass
class LeggedEventCfg(EventCfg):
    """Base randomisation scaled to a 0.3 kg robot + battery voltage, backlash, armature and IMU error.
    Phase YAMLs narrow or disable terms (``null``); Phase 3 enables all of them."""

    add_base_mass = EventTerm(
        func=ilmdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "mass_distribution_params": (-0.01, 0.05),
            "operation": "add",
            "recompute_inertia": True,
        },
    )
    base_com = EventTerm(
        func=ilmdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "com_range": {"x": (-0.005, 0.005), "y": (-0.005, 0.005), "z": (-0.005, 0.005)},
        },
    )
    armature = EventTerm(
        func=wl_ev.randomize_armature,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "scale_range": (0.5, 1.5)},
    )
    joint_friction = EventTerm(
        func=wl_ev.randomize_joint_friction,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"), "static_range": (0.005, 0.022), "viscous_range": (0.0, 2.0e-4)},
    )
    battery_voltage = EventTerm(
        func=wl_ev.randomize_battery_voltage,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"), "voltage_range": (3.6, 5.2), "nominal_voltage": MISSING},
    )
    backlash = EventTerm(
        func=wl_ev.randomize_backlash,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "play_range_deg": (0.0, 2.0)},
    )
    imu_error = EventTerm(
        func=wl_ev.randomize_imu_error,
        mode="reset",
        params={"rpy_range_deg": (-2.0, 2.0), "gyro_bias_range": (-0.05, 0.05)},
    )
    reset_base = EventTerm(
        func=ilmdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "yaw": (-3.14159, 3.14159)},
            "velocity_range": {
                "x": (-0.05, 0.05),
                "y": (-0.05, 0.05),
                "z": (-0.05, 0.05),
                "roll": (-0.2, 0.2),
                "pitch": (-0.2, 0.2),
                "yaw": (-0.2, 0.2),
            },
        },
    )
    push_robot = EventTerm(
        func=ilmdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1)}},
    )


@configclass
class LeggedInfoCfg(WheelLeggedInfoCfg):
    foot_ground_offset: float = 0.0
    """Height of a foot frame above flat ground when the foot stands [m] (foot clearance = z - this)."""
    nominal_base_height: float = 0.0
    nominal_bus_voltage: float = 4.0
    body_contact_names: list[str] = []
    """Bodies whose ground contact counts as a body contact in the evaluation (base / hips / thighs)."""


@configclass
class LeggedEnvCfg(WheelLeggedEnvCfg):
    scene: LeggedSceneCfg = LeggedSceneCfg(num_envs=4096, env_spacing=0.5)
    observations: LeggedObservationsCfg = LeggedObservationsCfg()
    actions: LeggedActionsCfg = LeggedActionsCfg()
    rewards: LeggedRewardsCfg = LeggedRewardsCfg()
    terminations: LeggedTerminationsCfg = LeggedTerminationsCfg()
    events: LeggedEventCfg = LeggedEventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    wl: LeggedInfoCfg = LeggedInfoCfg()

    def __post_init__(self):
        super().__post_init__()
        self.sim.dt = PHYSICS_DT
        self.decimation = 10  # 50 Hz; set_policy_rate() changes it
        self.episode_length_s = 20.0
        self.sim.render_interval = self.decimation
        # a 0.3 kg robot moves at < 0.5 m/s: the default 0.5 m/s bounce threshold would make every contact bounce
        self.sim.physx.bounce_threshold_velocity = 0.05


##
# Assembly helpers
##


def configure_for_legged_robot(cfg: LeggedEnvCfg, spec: RobotSpec, action_scale: dict[str, float] | float) -> None:
    """Fill every robot-dependent field of ``cfg`` from a wheel-less ``spec``."""
    if spec.has_wheels:
        raise ValueError(f"{spec.name} has wheels: use base_env_cfg.configure_for_robot")
    legs, feet = list(spec.leg_joint_names), list(spec.foot_body_names)
    cfg.scene.robot = build_articulation_cfg(spec, physics_dt=cfg.sim.dt)
    cfg.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/" + spec.base_body_name

    def leg_sel():
        return SceneEntityCfg("robot", joint_names=legs, preserve_order=False)

    def feet_sensor():
        return SceneEntityCfg("contact_forces", body_names=feet, preserve_order=True)

    cfg.actions.JointPositionAction.joint_names = legs
    cfg.actions.JointPositionAction.scale = (
        {f".*_{k}_joint": v for k, v in action_scale.items()} if isinstance(action_scale, dict) else action_scale
    )

    for group in (cfg.observations.policy, cfg.observations.critic):
        group.joint_pos_rel.params["asset_cfg"] = leg_sel()
        group.joint_vel_rel.params["asset_cfg"] = leg_sel()
    c = cfg.observations.critic
    c.terrain_height_scan.params["offset"] = spec.nominal_base_height
    c.joint_effort.params["asset_cfg"] = leg_sel()
    c.foot_contact.params["sensor_cfg"] = feet_sensor()
    c.foot_friction.params["asset_cfg"] = SceneEntityCfg("robot", body_names=feet, preserve_order=True)
    c.base_inertial.params["asset_cfg"] = SceneEntityCfg(
        "robot", body_names=spec.mass_randomization_body or spec.base_body_name
    )
    for term in (c.kp_scale, c.kd_scale, c.motor_strength, c.joint_friction, c.backlash, c.armature_scale):
        term.params["asset_cfg"] = leg_sel()

    r = cfg.rewards
    for term in (r.stand_still,):
        term.params["leg_cfg"] = leg_sel()
    for term in (r.mech_power_legs, r.torque_utilization, r.joint_pos_limits_legs, r.joint_deviation):
        term.params["asset_cfg"] = leg_sel()
    r.base_height.params["target_height"] = spec.nominal_base_height
    r.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg(
        "contact_forces", body_names=list(spec.undesired_contact_bodies)
    )
    r.front_feet_contacts.params["sensor_cfg"] = SceneEntityCfg(
        "contact_forces", body_names=[f for f in feet if f.startswith("F")]
    )
    r.feet_air_time.params["sensor_cfg"] = feet_sensor()
    r.feet_slide.params["sensor_cfg"] = feet_sensor()
    r.feet_slide.params["asset_cfg"] = SceneEntityCfg("robot", body_names=feet, preserve_order=True)

    cfg.terminations.base_contact.params["sensor_cfg"] = SceneEntityCfg(
        "contact_forces", body_names=list(spec.termination_contact_bodies)
    )
    mass_body = spec.mass_randomization_body or spec.base_body_name
    ev = cfg.events
    ev.add_base_mass.params["asset_cfg"] = SceneEntityCfg("robot", body_names=mass_body)
    ev.link_mass.params["asset_cfg"] = SceneEntityCfg("robot", body_names=f"(?!{re.escape(mass_body)}$).*")
    ev.base_inertia.params["asset_cfg"] = SceneEntityCfg("robot", body_names=mass_body)
    ev.base_com.params["asset_cfg"] = SceneEntityCfg("robot", body_names=mass_body)
    ev.battery_voltage.params["nominal_voltage"] = spec.nominal_bus_voltage or 1.0
    # friction 0.3-1.2 (base default) is kept; restitution 0

    cfg.wl.robot_name = spec.name
    cfg.wl.leg_joint_names = legs
    cfg.wl.wheel_joint_names = []
    cfg.wl.wheel_body_names = []
    cfg.wl.foot_body_names = feet
    cfg.wl.sdk_joint_order = list(spec.sdk_joint_order)
    cfg.wl.wheel_radius = 0.0
    cfg.wl.wheel_axis = (0.0, 1.0, 0.0)
    cfg.wl.base_body_name = spec.base_body_name
    cfg.wl.foot_ground_offset = spec.foot_ground_offset
    cfg.wl.nominal_base_height = spec.nominal_base_height
    cfg.wl.nominal_bus_voltage = spec.nominal_bus_voltage or 1.0
    cfg.wl.body_contact_names = list(spec.undesired_contact_bodies)


_SPECIAL_SECTIONS = ("rewards", "terrain", "actuators", "evaluation", "command_delay_ms", "policy_hz")


def set_command_delay(cfg: LeggedEnvCfg, delay_ms: tuple[float, float]) -> None:
    lo, hi = delay_steps(delay_ms, cfg.sim.dt)
    for actuator in cfg.scene.robot.actuators.values():
        actuator.min_delay, actuator.max_delay = lo, hi


def set_policy_rate(cfg: LeggedEnvCfg, hz: float) -> None:
    """Policy rate [Hz] -> decimation at the current physics step (must divide evenly)."""
    cfg.decimation = decimation_for_rate(hz, cfg.sim.dt)
    finalize_legged(cfg)


def apply_legged_phase_config(cfg: LeggedEnvCfg, path: str | Path) -> dict:
    """Like ``base_env_cfg.apply_phase_config`` plus ``command_delay_ms: [lo, hi]`` and ``policy_hz``."""
    path = resolve_config_path(path)
    data = load_yaml(path)
    cfg.wl.phase_config = str(Path(path).resolve())
    apply_reward_section(cfg.rewards, data.get("rewards"))
    apply_terrain_section(cfg.scene.terrain, data.get("terrain"))
    for group, overrides in (data.get("actuators") or {}).items():
        if group not in cfg.scene.robot.actuators:
            raise KeyError(f"unknown actuator group '{group}' (have {sorted(cfg.scene.robot.actuators)})")
        apply_overrides(cfg.scene.robot.actuators[group], overrides, f"actuators.{group}")
    apply_overrides(cfg, {k: v for k, v in data.items() if k not in _SPECIAL_SECTIONS})
    if data.get("command_delay_ms") is not None:
        set_command_delay(cfg, tuple(data["command_delay_ms"]))
    if data.get("policy_hz") is not None:
        set_policy_rate(cfg, float(data["policy_hz"]))
    finalize_legged(cfg)
    return data


def finalize_legged(cfg: LeggedEnvCfg) -> None:
    """Same as ``base_env_cfg.finalize`` (which also keeps the actuators' integration step = ``sim.dt``)."""
    finalize(cfg)
