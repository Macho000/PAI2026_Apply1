"""Palm-sized 12-joint quadruped with PCB-motor QDD actuators (``palm_quad``; the robot's name is not decided yet).

Every value is an ESTIMATE (status: 推定) from the handover prompt of 2026-12-03 unless marked otherwise:

* actuator: R-S-R PCB motor, kt 3.67e-3 N m/Apk at 1.5 Apk (S-R-S analytic estimate -- to be replaced by the R-S-R
  field analysis), 3D-printed 2-stage planetary 25:1 (efficiency 0.70), knee + linkage 1.5;
  motor knee / no-load speed 770 / 940 rad/s at 4.0 V; rotor inertia 1.25e-6 kg m^2 (R-S-R = 2-3x the S-R-S
  4.7e-7 -> mid of 1.0-1.5e-6); Coulomb friction 0.010 N m (range 0.005-0.022), viscous 1e-4 N m s/rad;
* PD gains from the inertia (armature + links): ``Kp = J (2 pi f_n)^2``, ``Kd = 2 zeta sqrt(Kp J)`` with
  f_n = :data:`NATURAL_FREQ_HZ`, zeta = :data:`DAMPING_RATIO` (handover: 4-6 Hz, 0.7-0.9), checked against
  ``Kp * action_scale <= 1.5 * peak torque`` and ``gravity deflection <= 0.03 rad`` (:func:`gain_report`);
* the URDF / MJCF are generated from :data:`PALM_QUAD_PARAMS` by ``scripts/gen_palm_quad.py`` into
  ``assets/palm_quad/`` (``WL_PALM_QUAD_URDF`` overrides the path; ``palm_quad_point.urdf`` is the point-foot 案 B).
"""

from __future__ import annotations

import math
import os
from pathlib import Path

from ..actuators.qdd_model import PDGainDesign, QDDParams
from .palm_quad_model import LEGS, PalmQuadParams
from .robot_config import LegActuatorSpec, RobotSpec

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
ASSET_DIR = _PROJECT_ROOT / "assets" / "palm_quad"

PALM_QUAD_PARAMS = PalmQuadParams()

NOMINAL_BUS_VOLTAGE = 4.0
"""Voltage of the T-N curve [V] (handover: speeds given "電源 4.0 V 時"). Battery 4 x NiMH: 3.6-5.2 V."""

PALM_QDD = QDDParams(
    kt=3.67e-3,  # ESTIMATE (S-R-S analytic, turns matched to 1.5 Apk)
    gear_ratio=25.0,  # 2-stage planetary 5 x 5, 3D printed
    i_max=1.5,
    motor_no_load_speed=940.0,
    motor_knee_speed=770.0,
    rotor_inertia=1.25e-6,  # ESTIMATE R-S-R (two rotors): 1.0-1.5e-6
    gear_efficiency=0.70,  # ESTIMATE, PLA gears
    coulomb_friction=0.010,  # ESTIMATE, range 0.005-0.022 (to be measured on the printed gearbox)
    viscous_friction=1.0e-4,  # ESTIMATE
)
KNEE_LINKAGE_RATIO = 1.5
PALM_QDD_KNEE = PALM_QDD.with_extra_reduction(KNEE_LINKAGE_RATIO)

NATURAL_FREQ_HZ = 4.0
DAMPING_RATIO = 0.8
ACTION_SCALE = {"hip": 0.25, "thigh": 0.25, "calf": 0.18}
"""Per joint type [rad per unit action]; bounded by ``1.5 * peak / Kp`` (see :func:`gain_report`)."""


def _qdd(joint: str) -> QDDParams:
    return PALM_QDD_KNEE if joint == "calf" else PALM_QDD


def gain_design(joint: str, params: PalmQuadParams = PALM_QUAD_PARAMS) -> PDGainDesign:
    inertia = _qdd(joint).armature + params.link_inertia_about(joint)
    return PDGainDesign(inertia=inertia, natural_freq_hz=NATURAL_FREQ_HZ, damping_ratio=DAMPING_RATIO)


def stance_gravity_torques(params: PalmQuadParams = PALM_QUAD_PARAMS, legs_on_ground: int = 4) -> dict[str, float]:
    """Static joint torques [N m] in the default stance with the weight shared by ``legs_on_ground`` legs (vertical
    foot force only; the hip torque from the lateral offset of the foot)."""
    force = params.total_mass * 9.81 / legs_on_ground
    t, c = params.default_angle("thigh"), params.default_angle("calf")
    x_foot, _ = params.foot_center(t, c)
    return {
        "hip": force * params.hip_offset,
        "thigh": force * abs(x_foot),
        "calf": force * abs(params.calf_length * math.sin(t + c)),
    }


def gain_report(params: PalmQuadParams = PALM_QUAD_PARAMS) -> dict[str, dict[str, float]]:
    """Gains and the two design checks per joint type (``ok`` must be true for all)."""
    grav = stance_gravity_torques(params)
    out = {}
    for joint in ("hip", "thigh", "calf"):
        g = gain_design(joint, params)
        peak = _qdd(joint).tn_curve().y1
        out[joint] = {
            "armature": _qdd(joint).armature,
            "link_inertia": params.link_inertia_about(joint),
            "kp": g.kp,
            "kd": g.kd,
            "peak_torque": peak,
            "action_scale": ACTION_SCALE[joint],
            "max_action_scale": g.max_action_scale(peak),
            "gravity_torque": grav[joint],
            "gravity_deflection": g.gravity_deflection(grav[joint]),
            "ok": ACTION_SCALE[joint] <= g.max_action_scale(peak) and g.gravity_deflection(grav[joint]) <= 0.03,
        }
    return out


def _actuator(joint: str, params: PalmQuadParams) -> LegActuatorSpec:
    g = gain_design(joint, params)
    qdd = _qdd(joint)
    return LegActuatorSpec(
        joint_names_expr=(f".*_{joint}_joint",),
        qdd=qdd,
        kp=g.kp,
        damping=g.kd,
        velocity_limit=qdd.tn_curve().x2 * 5.2 / NOMINAL_BUS_VOLTAGE,  # PhysX hard limit at the highest voltage
    )


def joint_limits_for_urdf() -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """(effort, velocity, armature) per joint type for the URDF / MJCF generator."""
    effort, velocity, armature = {}, {}, {}
    for joint in ("hip", "thigh", "calf"):
        curve = _qdd(joint).tn_curve()
        effort[joint] = curve.peak_torque
        velocity[joint] = curve.x2 * 5.2 / NOMINAL_BUS_VOLTAGE
        armature[joint] = _qdd(joint).armature
    return effort, velocity, armature


def make_palm_quad_spec(params: PalmQuadParams = PALM_QUAD_PARAMS, foot: str = "pad") -> RobotSpec:
    urdf_name = "palm_quad.urdf" if foot == "pad" else "palm_quad_point.urdf"
    urdf = os.environ.get("WL_PALM_QUAD_URDF") if foot == "pad" else None
    p = params.with_foot(foot)
    return RobotSpec(
        name="palm_quad" if foot == "pad" else "palm_quad_point",
        urdf_path=urdf or str(ASSET_DIR / urdf_name),
        cylinder_wheels=False,
        # the feet are separate bodies behind fixed joints (contact sensors, air time): keep them
        merge_fixed_joints=False,
        self_collisions=False,
        solver_position_iterations=8,
        solver_velocity_iterations=1,
        contact_offset=0.002,  # handover: ~2 mm for the small robot (PhysX default ~2 cm)
        rest_offset=0.0,
        base_body_name="base",
        leg_joint_names=tuple(f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "calf")),
        foot_body_names=tuple(f"{leg}_foot" for leg in LEGS),
        foot_ground_offset=p.foot_offset(),
        # CAN bus order (joint id 0..11 = FL hip, thigh, calf, FR ..., RL ..., RR ...). ESTIMATE (firmware not written)
        sdk_joint_order=tuple(f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "calf")),
        default_joint_pos=dict(p.default_joint_pos),
        nominal_base_height=p.nominal_base_height,
        init_base_height=p.nominal_base_height + 0.01,
        soft_joint_pos_limit_factor=0.9,
        nominal_bus_voltage=NOMINAL_BUS_VOLTAGE,
        actuators={j: _actuator(j, p) for j in ("hip", "thigh", "calf")},
        termination_contact_bodies=("base",),
        undesired_contact_bodies=("base", ".*_hip", ".*_thigh"),
        mass_randomization_body="base",
    )


PALM_QUAD_SPEC = make_palm_quad_spec()
PALM_QUAD_POINT_SPEC = make_palm_quad_spec(foot="point")
