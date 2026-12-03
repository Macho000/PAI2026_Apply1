"""[No Isaac] Run an exported palm_quad policy in MuJoCo (sim-to-sim check of WP4: "MuJoCo でも同じ方策が歩く").

    python scripts/sim2sim_mujoco.py --run_dir logs/rsl_rl/palm_quad/<run>                 # exported/policy.pt
    python scripts/sim2sim_mujoco.py --run_dir <run> --command 0.2 0 0 --duration 8 --foot point
    python scripts/sim2sim_mujoco.py --policy zero --deploy <run>/params/deploy.yaml       # hold the default pose

The policy sees exactly what the robot would send it (``deployment.PolicyInterface`` + ``params/deploy.yaml``):
gyro, gravity direction, command, joint angles / speeds. The joint controller is the one of the Isaac actuator
model without backlash (``actuators/leg_actuator.py``): ``tau = clip_TN(Kp (q* - q) + Kd (0 - dq)) - friction(dq)``
at the 2 ms physics step, with the T-N curve, Coulomb + viscous friction and armature of ``robots/palm_quad.py``.
The model is ``assets/palm_quad/palm_quad.xml`` (generated with the URDF from the same parameters).

Prints fall / tracking / height numbers; exit code 0 when the robot did not fall and the planar velocity error is
below ``--max_vel_error`` (default 0.05 m/s, the WP4 criterion), 1 otherwise. Needs ``pip install mujoco``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _paths  # noqa: F401
import numpy as np

from wheel_legged_rl.actuators.qdd_model import TNCurve
from wheel_legged_rl.deployment.export_deploy_cfg import load_deploy_cfg
from wheel_legged_rl.deployment.policy_interface import PolicyInterface, RobotState
from wheel_legged_rl.robots.palm_quad import ASSET_DIR, PALM_QDD, PALM_QDD_KNEE


def joint_type(name: str) -> str:
    return name.split("_")[1]


def tn_limit(tau: np.ndarray, vel: np.ndarray, curves: list[TNCurve]) -> np.ndarray:
    out = np.empty_like(tau)
    for i, (t, v, c) in enumerate(zip(tau, vel, curves, strict=True)):
        lim = c.limit(v, same_direction=(t * v) > 0)
        out[i] = np.clip(t, -lim, lim)
    return out


def quat_rotate_inverse(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = q_wxyz
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    return R.T @ v


def load_policy(args, deploy: dict):
    if args.policy == "zero":
        n = deploy["policy"]["action_dim"]
        return lambda obs: np.zeros(n)
    path = Path(args.policy) if args.policy else Path(args.run_dir) / "exported" / "policy.pt"
    if path.suffix == ".onnx":
        from wheel_legged_rl.deployment.policy_interface import OnnxPolicy

        return OnnxPolicy(path)
    import torch

    module = torch.jit.load(str(path), map_location="cpu")
    module.eval()

    def run(obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return module(torch.as_tensor(obs, dtype=torch.float32)[None])[0].numpy().astype(np.float64)

    return run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", type=str, default=None)
    parser.add_argument("--deploy", type=str, default=None, help="deploy.yaml (default <run_dir>/params/deploy.yaml)")
    parser.add_argument("--policy", type=str, default=None, help="policy.pt / policy.onnx, or 'zero'")
    parser.add_argument("--foot", choices=("pad", "point"), default="pad")
    parser.add_argument("--command", type=float, nargs=3, default=[0.2, 0.0, 0.0])
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--skip", type=float, default=2.0, help="seconds excluded from the tracking error")
    parser.add_argument("--max_vel_error", type=float, default=0.05)
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()

    import mujoco

    deploy_path = Path(args.deploy) if args.deploy else Path(args.run_dir) / "params" / "deploy.yaml"
    deploy = load_deploy_cfg(deploy_path)
    iface = PolicyInterface(deploy, load_policy(args, deploy))
    model = mujoco.MjModel.from_xml_path(
        str(ASSET_DIR / ("palm_quad.xml" if args.foot == "pad" else "palm_quad_point.xml"))
    )
    data = mujoco.MjData(model)
    dt = model.opt.timestep
    decimation = int(round(deploy["step_dt"] / dt))

    sdk_names = deploy["robot"]["sdk_joint_names"]
    mj_names = [model.joint(i).name for i in range(1, model.njnt)]  # joint 0 is the free joint
    to_mj = np.array([sdk_names.index(n) for n in mj_names])  # mj joint k <- sdk index to_mj[k]
    curves = [(PALM_QDD_KNEE if joint_type(n) == "calf" else PALM_QDD).tn_curve() for n in sdk_names]
    fric = np.array([(PALM_QDD_KNEE if joint_type(n) == "calf" else PALM_QDD).coulomb_friction for n in sdk_names])
    visc = np.array([(PALM_QDD_KNEE if joint_type(n) == "calf" else PALM_QDD).viscous_friction for n in sdk_names])

    default_sdk = np.zeros(len(sdk_names))
    default_sdk[np.asarray(deploy["joint_ids_map"])] = deploy["default_joint_pos"]
    data.qpos[7:] = default_sdk[to_mj]
    mujoco.mj_forward(model, data)

    command = np.asarray(args.command, dtype=np.float64)
    steps = int(round(args.duration / deploy["step_dt"]))
    viewer = mujoco.viewer.launch_passive(model, data) if args.viewer else None
    vel_err, heights, fell, cmd = [], [], False, None
    for k in range(steps):
        q_sdk = np.empty(len(sdk_names))
        dq_sdk = np.empty(len(sdk_names))
        q_sdk[to_mj] = data.qpos[7:]
        dq_sdk[to_mj] = data.qvel[6:]
        quat = data.qpos[3:7]
        state = RobotState(
            base_ang_vel=data.qvel[3:6].copy(),  # free-joint angular velocity is in the body frame
            projected_gravity=quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0])),
            command=command,
            joint_pos=q_sdk,
            joint_vel=dq_sdk,
        )
        cmd = iface.step(state)
        for _ in range(decimation):
            q_sdk[to_mj] = data.qpos[7:]
            dq_sdk[to_mj] = data.qvel[6:]
            tau = cmd.kp * (cmd.q_target - q_sdk) + cmd.kd * (cmd.dq_target - dq_sdk)
            tau = tn_limit(tau, dq_sdk, curves) - (fric * np.tanh(dq_sdk / 0.01) + visc * dq_sdk)
            data.ctrl[:] = tau[to_mj]
            mujoco.mj_step(model, data)
        if viewer is not None:
            viewer.sync()
        v_b = quat_rotate_inverse(data.qpos[3:7], data.qvel[0:3])
        if k * deploy["step_dt"] >= args.skip:
            vel_err.append(np.linalg.norm(v_b[:2] - command[:2]))
        heights.append(data.qpos[2])
        g = quat_rotate_inverse(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        if g[2] > -0.5 or data.qpos[2] < 0.015:
            fell = True
            break
    rmse = float(np.sqrt(np.mean(np.square(vel_err)))) if vel_err else float("nan")
    print(f"[sim2sim] fell={fell}  planar velocity RMSE={rmse:.4f} m/s  mean height={np.mean(heights) * 1000:.1f} mm")
    ok = (not fell) and (np.isfinite(rmse) and rmse <= args.max_vel_error)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
