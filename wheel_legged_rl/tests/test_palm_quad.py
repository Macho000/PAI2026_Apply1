"""palm_quad: parametric model / URDF / MJCF, RobotSpec, gain design, and the new pure actuator functions."""

import dataclasses
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from wheel_legged_rl.actuators.qdd_model import (
    PDGainDesign,
    TNCurve,
    backlash_step,
    tn_torque_limit,
    tn_torque_limit_scaled,
    voltage_speed_scale,
)
from wheel_legged_rl.robots.palm_quad import (
    ACTION_SCALE,
    ASSET_DIR,
    PALM_QDD,
    PALM_QDD_KNEE,
    PALM_QUAD_PARAMS,
    PALM_QUAD_POINT_SPEC,
    PALM_QUAD_SPEC,
    gain_report,
    stance_gravity_torques,
)
from wheel_legged_rl.robots.palm_quad_model import PalmQuadParams, ellipsoid_stl, generate_urdf
from wheel_legged_rl.robots.robot_config import LegActuatorSpec
from wheel_legged_rl.utils import urdf_tools
from wheel_legged_rl.utils.rates import decimation_for_rate, delay_steps

ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------------------------------------------ actuator model


def test_voltage_scales_only_the_speed_axis():
    c = TNCurve(0.1, 0.2, 30.0, 40.0)
    s = c.speed_scaled(voltage_speed_scale(3.6, 4.0))
    assert (s.y1, s.y2) == (0.1, 0.2)
    assert s.x1 == pytest.approx(27.0) and s.x2 == pytest.approx(36.0)
    with pytest.raises(ValueError):
        c.speed_scaled(0.0)


def test_scaled_limit_matches_scaled_curve():
    c = TNCurve(0.1, 0.2, 30.0, 40.0)
    vel = torch.tensor([[0.0, 28.0, 33.0, -35.0, 50.0]])
    eff = torch.full_like(vel, 1.0) * torch.sign(vel + 1e-3)
    t = lambda v: torch.full_like(vel, v)  # noqa: E731
    scale = torch.full_like(vel, 0.9)
    out = tn_torque_limit_scaled(eff, vel, t(c.y1), t(c.y2), t(c.x1), t(c.x2), scale)
    ref = tn_torque_limit(eff, vel, t(c.y1), t(c.y2), t(0.9 * c.x1), t(0.9 * c.x2))
    assert torch.allclose(out, ref)
    # at 4.0 V (scale 1) identical to the unscaled limit
    one = tn_torque_limit_scaled(eff, vel, t(c.y1), t(c.y2), t(c.x1), t(c.x2), torch.ones_like(vel))
    assert torch.equal(one, tn_torque_limit(eff, vel, t(c.y1), t(c.y2), t(c.x1), t(c.x2)))


def _bl(delta, mv, ov, tau, half, J=1e-3, dt=0.002):
    f = lambda v: torch.tensor([[float(v)]])  # noqa: E731
    d, v, t = backlash_step(f(delta), f(mv), f(ov), f(tau), f(half), f(J), dt)
    return float(d), float(v), float(t)


def test_backlash_without_play_is_transparent():
    d, v, t = _bl(0.0, 3.0, 1.5, 0.07, 0.0)
    assert (d, v, t) == (0.0, 1.5, pytest.approx(0.07))


def test_backlash_free_motion_transmits_nothing():
    half = math.radians(1.0)
    d, v, t = _bl(0.0, 0.0, 0.0, 0.1, half)
    assert t == 0.0
    assert v == pytest.approx(0.1 / 1e-3 * 0.002)  # motor accelerates on its own inertia
    assert 0 < d < half


def test_backlash_engaged_transmits_motor_torque():
    half = math.radians(1.0)
    d, v, t = _bl(half, 0.2, 0.5, 0.05, half)
    assert t == pytest.approx(0.05) and v == 0.5 and d == pytest.approx(half)
    # torque reversal opens the play again
    d, v, t = _bl(half, 0.5, 0.5, -0.05, half)
    assert t == 0.0 and d < half


def test_backlash_impact_passes_momentum():
    half = math.radians(1.0)
    J = 1e-3
    # motor about to reach the + side at 2 rad/s, output at rest
    d, v, t = _bl(half - 1e-5, 2.0, 0.0, 0.0, half, J=J)
    assert d == pytest.approx(half) and v == 0.0
    assert t == pytest.approx(J * 2.0 / 0.002)


def test_backlash_crossing_time_matches_free_acceleration():
    half = math.radians(1.0)
    J, tau, dt = 7.8e-4, 0.05, 0.002
    delta, mv, steps = torch.tensor([[-half]]), torch.zeros(1, 1), 0
    while True:
        delta, mv, out = backlash_step(
            delta, mv, torch.zeros(1, 1), torch.tensor([[tau]]), torch.tensor([[half]]), torch.tensor([[J]]), dt
        )
        steps += 1
        if float(delta) >= half - 1e-7 or steps > 1000:
            break
    expected = math.sqrt(2 * (2 * half) * J / tau) / dt  # s = a t^2 / 2
    assert abs(steps - expected) <= 2


def test_pd_gain_design():
    g = PDGainDesign(inertia=1e-3, natural_freq_hz=5.0, damping_ratio=0.8)
    assert g.kp == pytest.approx(1e-3 * (2 * math.pi * 5) ** 2)
    assert g.kd == pytest.approx(2 * 0.8 * math.sqrt(g.kp * 1e-3))
    assert g.max_action_scale(0.1) == pytest.approx(0.15 / g.kp)
    assert g.gravity_deflection(-0.01) == pytest.approx(0.01 / g.kp)


def test_rates():
    assert decimation_for_rate(50, 0.002) == 10 and decimation_for_rate(100, 0.002) == 5
    with pytest.raises(ValueError):
        decimation_for_rate(300, 0.002)
    assert delay_steps((0, 10), 0.002) == (0, 5)
    with pytest.raises(ValueError):
        delay_steps((5, 1), 0.002)


# ------------------------------------------------------------------------------------------------ model / spec


def test_palm_quad_actuator_numbers():
    c = PALM_QDD.tn_curve()
    assert c.y1 == pytest.approx(3.67e-3 * 1.5 * 25 * 0.70)
    assert c.x1 == pytest.approx(770 / 25) and c.x2 == pytest.approx(940 / 25)
    assert PALM_QDD.armature == pytest.approx(1.25e-6 * 625)
    k = PALM_QDD_KNEE.tn_curve()
    assert k.y1 == pytest.approx(1.5 * c.y1) and k.x2 == pytest.approx(c.x2 / 1.5)
    assert PALM_QDD_KNEE.armature == pytest.approx(PALM_QDD.armature * 2.25)
    # armature dominates the joint dynamics (handover: >= 10x the leg inertia)
    for joint in ("hip", "thigh", "calf"):
        qdd = PALM_QDD_KNEE if joint == "calf" else PALM_QDD
        assert qdd.armature >= 10 * PALM_QUAD_PARAMS.link_inertia_about(joint)


def test_mass_budget_and_stance():
    p = PALM_QUAD_PARAMS
    p.validate()
    assert 0.28 <= p.total_mass <= 0.32
    t, c = 0.8, -1.5
    expected = 0.03 * math.cos(t) + 0.03 * math.cos(t + c) + 0.003
    assert p.nominal_base_height == pytest.approx(expected)
    assert p.foot_clearance_height > 0.015  # nothing but the feet near the ground


def test_gain_design_meets_both_checks():
    report = gain_report()
    for joint, r in report.items():
        assert r["ok"], (joint, r)
        assert r["action_scale"] == ACTION_SCALE[joint]
    g = stance_gravity_torques()
    assert g["calf"] > g["thigh"]


def test_specs_valid():
    for spec in (PALM_QUAD_SPEC, PALM_QUAD_POINT_SPEC):
        spec.validate()
        assert not spec.has_wheels and spec.action_dim == 12
        assert spec.foot_body_names == ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
        assert isinstance(spec.actuator_for("RR_calf_joint"), LegActuatorSpec)
        assert spec.contact_offset == 0.002 and spec.merge_fixed_joints is False
    assert PALM_QUAD_SPEC.urdf_path.endswith("palm_quad.urdf")
    assert PALM_QUAD_POINT_SPEC.urdf_path.endswith("palm_quad_point.urdf")
    assert PALM_QUAD_POINT_SPEC.nominal_base_height == pytest.approx(PALM_QUAD_SPEC.nominal_base_height + 0.001)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"foot_body_names": ()}, "foot_body_names"),
        ({"wheel_body_names": ("FL_foot",)}, "without wheel_joint_names"),
        ({"contact_offset": 0.001, "rest_offset": 0.002}, "rest_offset"),
        ({"nominal_bus_voltage": 0.0}, "positive"),
    ],
)
def test_invalid_wheel_less_specs(change, message):
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(PALM_QUAD_SPEC, **change).validate()


def test_generated_assets_are_up_to_date():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_palm_quad.py"), "--check"], capture_output=True)
    assert r.returncode == 0, r.stdout.decode() + r.stderr.decode()


@pytest.mark.parametrize("name", ["palm_quad.urdf", "palm_quad_point.urdf"])
def test_urdf_matches_model(name):
    model = urdf_tools.load_urdf(ASSET_DIR / name)
    movable = [j.name for j in model.joints.values() if j.type != "fixed"] if isinstance(model.joints, dict) else None
    if movable is None:
        movable = [j.name for j in model.joints if j.type != "fixed"]
    assert sorted(movable) == sorted(PALM_QUAD_SPEC.leg_joint_names)
    mass = sum(link.mass for link in (model.links.values() if isinstance(model.links, dict) else model.links))
    assert mass == pytest.approx(PALM_QUAD_PARAMS.total_mass)


def test_urdf_stance_height_from_forward_kinematics():
    """Independent check with urdf_tools: lowest collision point in the default stance."""
    model = urdf_tools.load_urdf(ASSET_DIR / "palm_quad_point.urdf")
    stance = {n: PALM_QUAD_POINT_SPEC.default_position(n) for n in PALM_QUAD_POINT_SPEC.leg_joint_names}
    feet = [f"{leg}_foot_joint" for leg in ("FL", "FR", "RL", "RR")]
    h = urdf_tools.nominal_base_height(model, stance, feet, PALM_QUAD_PARAMS.point_radius)
    assert h == pytest.approx(PALM_QUAD_POINT_SPEC.nominal_base_height, abs=1e-4)


def test_stl_is_closed_ellipsoid():
    text = ellipsoid_stl(0.006, 0.004, 0.003, n_lon=8, n_lat=4)
    assert text.startswith("solid") and text.count("facet normal") == 8 * (2 * 4 - 2)
    zs = [float(line.split()[3]) for line in text.splitlines() if line.strip().startswith("vertex")]
    assert min(zs) == pytest.approx(-0.003) and max(zs) == pytest.approx(0.003)


def test_point_foot_urdf_has_sphere_and_pad_has_mesh():
    effort = {"hip": 0.2, "thigh": 0.2, "calf": 0.3}
    vel = {"hip": 40.0, "thigh": 40.0, "calf": 30.0}
    assert "<sphere" in generate_urdf(PalmQuadParams(foot="point"), effort, vel)
    assert "foot_pad.stl" in generate_urdf(PalmQuadParams(foot="pad"), effort, vel)
    with pytest.raises(ValueError):
        generate_urdf(PalmQuadParams(foot="claw"), effort, vel)


def test_mjcf_stands_in_mujoco():
    """The generated MJCF + the nominal PD gains hold the default stance (sim-to-sim sanity check)."""
    mujoco = pytest.importorskip("mujoco")
    import numpy as np

    m = mujoco.MjModel.from_xml_path(str(ASSET_DIR / "palm_quad.xml"))
    d = mujoco.MjData(m)
    assert m.body_subtreemass[1] == pytest.approx(PALM_QUAD_PARAMS.total_mass)
    names = [m.joint(i).name for i in range(1, m.njnt)]
    q0 = np.array([PALM_QUAD_SPEC.default_position(n) for n in names])
    rep = gain_report()
    kp = np.array([rep[n.split("_")[1]]["kp"] for n in names])
    kd = np.array([rep[n.split("_")[1]]["kd"] for n in names])
    lim = np.array([rep[n.split("_")[1]]["peak_torque"] for n in names])
    d.qpos[7:] = q0
    for _ in range(2000):
        d.ctrl[:] = np.clip(kp * (q0 - d.qpos[7:]) - kd * d.qvel[6:], -lim, lim)
        mujoco.mj_step(m, d)
    assert d.qpos[2] == pytest.approx(PALM_QUAD_SPEC.nominal_base_height, abs=0.003)
    assert np.abs(d.qpos[7:] - q0).max() < 0.03
