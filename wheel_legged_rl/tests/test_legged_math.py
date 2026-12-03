"""Wheel-less legged robots: reward / observation math, WP4 metrics, diagnostic images, deploy export, task table."""

import csv
import math

import numpy as np
import pytest
import torch

from wheel_legged_rl.deployment.export_deploy_cfg import policy_uses_height_scan, robot_section
from wheel_legged_rl.envs.palm_quad.tasks import PHASES, RATES, class_name, runner_name, task_id
from wheel_legged_rl.evaluation import metrics as M
from wheel_legged_rl.observations.observations import rotation_from_rpy, to_imu_frame
from wheel_legged_rl.rewards.legged import (
    feet_air_time_from_tensors,
    feet_slide_from_tensors,
    foot_clearance_from_heights,
    gravity_alignment_from_tensors,
    heading_frame_velocity,
)
from wheel_legged_rl.utils.config_loader import load_yaml

# ------------------------------------------------------------------------------------------------ rewards


def test_feet_air_time():
    first = torch.tensor([[True, False, True, False]])
    air = torch.tensor([[0.15, 0.3, 0.05, 0.0]])
    moving = torch.tensor([[0.2, 0.0, 0.0]])
    assert float(feet_air_time_from_tensors(first, air, moving, 0.1)) == pytest.approx(0.0, abs=1e-6)
    assert float(feet_air_time_from_tensors(first, air, torch.zeros(1, 3), 0.1)) == 0.0  # standing: no reward


def test_feet_slide_counts_only_contact_feet():
    vel = torch.tensor([[[0.3, 0.4, 0.0], [1.0, 0.0, 0.0]]])
    assert float(feet_slide_from_tensors(vel, torch.tensor([[True, False]]))) == pytest.approx(0.5)


def test_gravity_alignment_and_clearance():
    g = torch.tensor([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])
    t = torch.tensor([[-1.0, 0.0, 0.0]]).expand(2, 3)
    assert gravity_alignment_from_tensors(g, t).tolist() == pytest.approx([2.0, 0.0])
    h = foot_clearance_from_heights(torch.tensor([[0.01, -0.001]]), torch.zeros(1, 2), torch.tensor([[False, False]]))
    assert h[0].tolist() == pytest.approx([0.01, 0.0])


def _quat_pitch(theta):
    return torch.tensor([[math.cos(theta / 2), 0.0, math.sin(theta / 2), 0.0]])


def test_heading_frame_velocity():
    v_w = torch.tensor([[0.2, 0.05, 0.0]])
    # level robot, forward axis +x: heading frame == world frame
    v = heading_frame_velocity(torch.tensor([[1.0, 0.0, 0.0, 0.0]]), v_w, torch.tensor([1.0, 0.0, 0.0]))
    assert v[0].tolist() == pytest.approx([0.2, 0.05])
    # nose up (pitch -90 deg): the belly (-z body) faces world +x
    v = heading_frame_velocity(_quat_pitch(-math.pi / 2), v_w, torch.tensor([0.0, 0.0, -1.0]))
    assert v[0].tolist() == pytest.approx([0.2, 0.05], abs=1e-6)


# ------------------------------------------------------------------------------------------------ IMU error


def test_imu_rotation_is_orthonormal_and_applied():
    rpy = torch.tensor([[0.03, -0.02, 0.01], [0.0, 0.0, math.pi / 2]])
    R = rotation_from_rpy(rpy)
    assert torch.allclose(R @ R.transpose(1, 2), torch.eye(3).expand(2, 3, 3), atol=1e-6)
    v = torch.tensor([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    out = to_imu_frame(v, rpy, bias=torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.05]]))
    assert out[1].tolist() == pytest.approx([0.0, -1.0, 0.05], abs=1e-6)  # yaw +90: x_b appears as -y_imu
    assert float(out[0].norm()) == pytest.approx(1.0)
    assert torch.allclose(to_imu_frame(v, torch.zeros(2, 3)), v)


# ------------------------------------------------------------------------------------------------ WP4 metrics


def legged_log(T=200, dt=0.02, cmd=0.2, height=0.045, swing=0.008):
    command = np.zeros((T, 3))
    command[:, 0] = cmd
    contact = np.ones((T, 4), bool)
    fh = np.zeros((T, 4))
    for f in range(4):  # trot-like: 10 samples in the air every 20, feet out of phase
        for t in range(T):
            if (t + 10 * (f in (1, 2))) % 20 < 10:
                contact[t, f] = False
                fh[t, f] = swing * math.sin(math.pi * ((t + 10 * (f in (1, 2))) % 20) / 10)
    J = 12
    return M.EpisodeLog(
        dt=dt,
        command=command,
        lin_vel_b=np.tile([cmd, 0.0, 0.0], (T, 1)),
        ang_vel_b=np.zeros((T, 3)),
        roll_pitch=np.zeros((T, 2)),
        power=np.full(T, 0.3),
        fell=False,
        base_height=np.full(T, height),
        body_contact=np.zeros(T, bool),
        foot_contact=contact,
        foot_height=fh,
        joint_torque=np.full((T, J), 0.05),
        joint_vel=np.full((T, J), 10.0),
        torque_peak=np.full(J, 0.1),
        knee_speed=np.full(J, 30.0),
        projected_gravity=np.tile([0.0, 0.0, -1.0], (T, 1)),
    )


def test_swing_peaks():
    contact = np.array([1, 0, 0, 1, 0, 1, 0], bool)
    h = np.array([0, 0.004, 0.006, 0, 0.002, 0, 0.01])
    assert M.swing_peaks(contact, h) == pytest.approx([0.006, 0.002])  # the last swing is not complete
    assert M.swing_peaks(contact, h, mask=np.array([1, 1, 1, 1, 0, 1, 1], bool)) == pytest.approx([0.006])


def test_legged_metrics():
    log = legged_log()
    assert M.base_height_ok_ratio(log, nominal=0.047) == 1.0
    assert M.base_height_ok_ratio(legged_log(height=0.03), nominal=0.047) == 0.0  # prone walking
    assert math.isnan(M.base_height_ok_ratio(legged_log(cmd=0.0), nominal=0.047))  # never walked
    assert M.body_contact_count(log) == 0.0
    log2 = legged_log()
    log2.body_contact[[5, 6, 7, 50]] = True
    assert M.body_contact_count(log2) == 2.0
    assert M.foot_clearance(log) == pytest.approx(0.008, rel=0.05)
    assert M.foot_clearance(legged_log(swing=0.002)) < 0.005  # shuffling fails the 5 mm criterion
    assert M.torque_p95_ratio(log) == pytest.approx(0.5)
    assert M.over_knee_speed_ratio(log) == 0.0
    fast = legged_log()
    fast.joint_vel[:, :3] = 40.0
    assert M.over_knee_speed_ratio(fast) == pytest.approx(3 / 12)
    assert M.upright_ratio(log) == 0.0
    up = legged_log()
    up.projected_gravity[:] = [-0.95, 0.0, -0.31]
    assert M.upright_ratio(up) == 1.0


def test_summarize_with_legged_section_and_criteria():
    legged = {"nominal_height": 0.047, "height_ratio_threshold": 0.8, "moving_command_threshold": 0.02}
    s = M.summarize([legged_log(), legged_log()], mass=0.31, skip_s=0.0, legged=legged)
    for key in ("base_height_ok_ratio", "body_contact_count", "foot_clearance", "torque_p95_ratio"):
        assert key in s
    assert "upright_ratio" not in s
    criteria = load_yaml(_cfg("phase1_flat.yaml"))["evaluation"]["criteria"]
    result = M.check_criteria(s, criteria)
    assert set(result) == set(criteria)
    assert result["foot_clearance"] and result["body_contact_count"] and result["torque_p95_ratio"]
    # wheel-leg robots: no legged keys
    assert "foot_clearance" not in M.summarize([legged_log()], mass=0.31, skip_s=0.0)


def _cfg(name):
    from pathlib import Path

    return Path(__file__).resolve().parents[1] / "source/wheel_legged_rl/wheel_legged_rl/configs/palm_quad" / name


@pytest.mark.parametrize("name", sorted(set(PHASES.values())))
def test_palm_phase_yaml_loads_and_criteria_are_known(name):
    data = load_yaml(_cfg(name))
    ev = data["evaluation"]
    legged = dict(ev["legged"], nominal_height=0.047)
    known = set(M.summarize([legged_log()], mass=0.31, skip_s=0.0, legged=legged | {"biped": {}}))
    known |= {"upright_ratio"}
    assert set(ev["criteria"]) <= known, set(ev["criteria"]) - known
    assert ev["scenarios"]
    assert data["command_delay_ms"][0] <= data["command_delay_ms"][1]


def test_phase3_enables_every_randomisation():
    data = load_yaml(_cfg("phase3_dr.yaml"))
    for term in ("armature", "battery_voltage", "backlash", "imu_error", "joint_friction", "motor_strength"):
        assert data["events"][term] is not None, term
    assert data["events"]["backlash"]["params"]["play_range_deg"] == [0.0, 2.0]
    assert data["events"]["battery_voltage"]["params"]["voltage_range"] == [3.6, 5.2]
    assert data["command_delay_ms"] == [0, 10]
    assert all(v is not None for v in data["observations"]["critic"].values())
    p1 = load_yaml(_cfg("phase1_flat.yaml"))
    assert p1["rewards"]["feet_air_time"]["weight"] == 0.0  # prepared, off for the quadruped
    assert load_yaml(_cfg("biped1_standup.yaml"))["rewards"]["feet_air_time"]["weight"] > 0  # on for the biped


# ------------------------------------------------------------------------------------------------ images / CSV


def test_plots_and_csv(tmp_path):
    pytest.importorskip("matplotlib")
    from wheel_legged_rl.evaluation import plots as P

    T, dt = 100, 0.02
    names = ["base"] + [f"{leg}_{p}" for leg in ("FL", "FR", "RL", "RR") for p in ("hip", "thigh", "calf", "foot")]
    pos = np.zeros((T, len(names), 3))
    for i, n in enumerate(names[1:], start=1):
        leg, part = n.split("_")
        pos[:, i] = [0.03 if leg[0] == "F" else -0.03, 0.02 if leg[1] == "L" else -0.02, 0.047]
        pos[:, i, 2] -= {"hip": 0, "thigh": 0, "calf": 0.02, "foot": 0.044}[part]
    pos[:, 0, 2] = 0.047
    joints = [f"{leg}_{j}_joint" for leg in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf")]
    log = legged_log(T=T)
    outs = [
        P.plot_snapshots(pos, names, dt, [0.5, 1.0], tmp_path / "s.png"),
        P.plot_gait(log.foot_contact, dt, ["FL_foot", "FR_foot", "RL_foot", "RR_foot"], tmp_path / "g.png"),
        P.plot_tn(
            log.joint_torque,
            log.joint_vel,
            joints,
            {"hip": (0.096, 0.197, 30.8, 37.6), "calf": (0.144, 0.295, 20.5, 25.1)},
            tmp_path / "tn.png",
        ),  # fmt: skip
        P.plot_timeseries(dt, np.zeros((T, 12)), joints, log.base_height, log.roll_pitch, tmp_path / "ts.png", 0.047),
    ]
    for o in outs:
        assert o.stat().st_size > 1000
    path = P.write_timeseries_csv(
        tmp_path / "x.csv", dt, log.command, joints, np.zeros((T, 12)), log.joint_vel, log.joint_torque,
        base_height=log.base_height, battery_voltage=4.8,
    )  # fmt: skip
    rows = list(csv.reader(open(path)))
    assert rows[0][:6] == ["t", "cmd_vx", "cmd_vy", "cmd_wz", "base_height", "battery_voltage"]
    assert len(rows[0]) == 6 + 3 * 12 and len(rows) == T + 1
    assert float(rows[2][0]) == pytest.approx(dt)


def test_tn_envelope_shape():
    from wheel_legged_rl.evaluation.plots import tn_envelope

    w, mot, brk = tn_envelope(0.1, 0.2, 30.0, 40.0)
    assert mot[0] == 0.1 and brk[0] == 0.2
    assert mot[-1] == 0.0 and np.all(np.diff(mot) <= 1e-12)


# ------------------------------------------------------------------------------------------------ deploy / tasks


class _WL:
    robot_name = "palm_quad"
    leg_joint_names = ["FL_hip_joint"]
    wheel_joint_names: list = []
    wheel_radius = 0.0
    foot_body_names = ["FL_foot"]
    nominal_bus_voltage = 4.0


def test_deploy_robot_section_without_wheels():
    out = robot_section(_WL)
    assert "wheel_radius" not in out and "wheel_joint_names" not in out
    assert out["foot_body_names"] == ["FL_foot"] and out["nominal_bus_voltage"] == 4.0
    assert not policy_uses_height_scan(["base_ang_vel", "projected_gravity", "joint_pos_rel"])
    assert policy_uses_height_scan(["base_ang_vel", "terrain_height_scan"])


def test_palm_task_table():
    ids = [task_id(p, hz, play) for p in PHASES for hz in RATES for play in (False, True)]
    assert len(ids) == len(set(ids)) == len(PHASES) * 4
    assert task_id("Phase1-Flat", 50, False) == "WL-PalmQuad-Phase1-Flat-v0"
    assert task_id("Phase1-Flat", 100, True) == "WL-PalmQuad-Phase1-Flat-100Hz-Play-v0"
    assert class_name("Phase3-DR", 100, True) == "PalmQuadPhase3DR100HzEnvCfg_PLAY"
    assert runner_name("Biped1-StandUp", 50) == "PalmQuadBiped1StandUp50HzPPORunnerCfg"


def test_palm_tasks_registered():
    gym = pytest.importorskip("gymnasium")
    import wheel_legged_rl.envs  # noqa: F401

    spec = gym.spec("WL-PalmQuad-Phase1-Flat-v0")
    assert spec.entry_point == "wheel_legged_rl.envs.legged_env:LeggedEnv"
    assert spec.kwargs["rsl_rl_cfg_entry_point"].endswith(":PalmQuadPhase1Flat50HzPPORunnerCfg")
    gym.spec("WL-PalmQuad-Biped3-Walk-100Hz-Play-v0")
