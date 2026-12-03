"""Evaluation metrics (numpy only, no Isaac).

``evaluate.py`` records an :class:`EpisodeLog` per (scenario, env) and calls :func:`summarize`. Everything here is
deterministic and unit-tested so that metric changes are deliberate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GRAVITY = 9.81


@dataclass
class EpisodeLog:
    """Time series of one robot in one scenario. Arrays have shape (T, ...) with T = number of policy steps."""

    dt: float
    command: np.ndarray  # (T, 3) vx, vy, wz commanded (body frame)
    lin_vel_b: np.ndarray  # (T, 3) base linear velocity (body frame)
    ang_vel_b: np.ndarray  # (T, 3) base angular velocity (body frame)
    roll_pitch: np.ndarray  # (T, 2) [rad]
    power: np.ndarray  # (T,) total mechanical power |tau * omega| [W]
    fell: bool  # terminated by a failure condition (not a time-out)
    distance: float = 0.0  # planar distance travelled [m]
    wheel_slip: np.ndarray | None = None  # (T, W) longitudinal slip [m/s]
    wheel_rolling_speed: np.ndarray | None = None  # (T, W) omega * r [m/s]
    wheel_contact: np.ndarray | None = None  # (T, W) bool
    reached_goal: bool | None = None  # terrain tasks: crossed the course
    valid: np.ndarray | None = None  # (T,) bool; False during transients (e.g. right after a command change)
    # --- legged robots without wheels (palm_quad); None for the wheel-leg robots -------------------------------
    base_height: np.ndarray | None = None  # (T,) [m] above the ground
    body_contact: np.ndarray | None = None  # (T,) bool: base / hip / thigh touching anything
    foot_contact: np.ndarray | None = None  # (T, F) bool
    foot_height: np.ndarray | None = None  # (T, F) [m] above flat ground (0 when standing)
    joint_torque: np.ndarray | None = None  # (T, J) [N m]
    joint_vel: np.ndarray | None = None  # (T, J) [rad/s]
    torque_peak: np.ndarray | None = None  # (J,) peak motoring torque Y1 x strength [N m]
    knee_speed: np.ndarray | None = None  # (J,) T-N knee speed X1 x voltage scale [rad/s]
    projected_gravity: np.ndarray | None = None  # (T, 3) gravity in the body frame (biped: upright = (-1, 0, 0))
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.command)


def _mask(log: EpisodeLog, skip: int) -> np.ndarray:
    """Samples used by tracking metrics: after the first ``skip`` steps and where ``valid``."""
    m = np.arange(len(log)) >= skip
    if log.valid is not None:
        m &= log.valid.astype(bool)
    return m


def transient_mask(command: np.ndarray, settle_steps: int) -> np.ndarray:
    """False for ``settle_steps`` steps after every change of the command (and at the start)."""
    valid = np.ones(len(command), dtype=bool)
    changes = [0] + [t for t in range(1, len(command)) if not np.allclose(command[t], command[t - 1])]
    for t in changes:
        valid[t : t + settle_steps] = False
    return valid


def velocity_rmse(log: EpisodeLog, skip: int = 0) -> float:
    """RMSE of the planar velocity error ||v_xy - cmd_xy|| after the first ``skip`` steps."""
    m = _mask(log, skip)
    err = log.lin_vel_b[m, :2] - log.command[m, :2]
    return float(np.sqrt(np.mean(np.sum(err**2, axis=-1)))) if len(err) else float("nan")


def vx_rmse(log: EpisodeLog, skip: int = 0) -> float:
    m = _mask(log, skip)
    err = log.lin_vel_b[m, 0] - log.command[m, 0]
    return float(np.sqrt(np.mean(err**2))) if len(err) else float("nan")


def yaw_rate_rmse(log: EpisodeLog, skip: int = 0) -> float:
    m = _mask(log, skip)
    err = log.ang_vel_b[m, 2] - log.command[m, 2]
    return float(np.sqrt(np.mean(err**2))) if len(err) else float("nan")


def _signed_bias(actual: np.ndarray, command: np.ndarray, m: np.ndarray, command_threshold: float) -> float:
    """Mean of (actual - command) * sign(command) where |command| >= threshold: < 0 means slower than commanded."""
    m = m & (np.abs(command) >= command_threshold)
    if not m.any():
        return float("nan")
    return float(np.mean((actual[m] - command[m]) * np.sign(command[m])))


def vx_bias(log: EpisodeLog, skip: int = 0, command_threshold: float = 0.1) -> float:
    """Signed vx error along the commanded direction [m/s] (NaN if vx is never commanded)."""
    return _signed_bias(log.lin_vel_b[:, 0], log.command[:, 0], _mask(log, skip), command_threshold)


def yaw_rate_bias(log: EpisodeLog, skip: int = 0, command_threshold: float = 0.1) -> float:
    """Signed yaw-rate error along the commanded direction [rad/s] (NaN if wz is never commanded)."""
    return _signed_bias(log.ang_vel_b[:, 2], log.command[:, 2], _mask(log, skip), command_threshold)


def standstill_residual_speed(log: EpisodeLog, skip: int = 0, command_threshold: float = 1e-3) -> float:
    """Mean planar speed while the command is zero (NaN if the command never is)."""
    idle = _mask(log, skip) & (np.linalg.norm(log.command, axis=-1) < command_threshold)
    if not idle.any():
        return float("nan")
    return float(np.mean(np.linalg.norm(log.lin_vel_b[idle, :2], axis=-1)))


def roll_pitch_rms(log: EpisodeLog, skip: int = 0) -> float:
    rp = log.roll_pitch[_mask(log, skip)]
    return float(np.sqrt(np.mean(np.sum(rp**2, axis=-1)))) if len(rp) else float("nan")


def reached_goal(pos: np.ndarray, fell: bool, goal_distance: float) -> bool:
    """Traversal success: no fall and the last planar position ``pos[-1]`` at least ``goal_distance`` from
    ``pos[0]`` (``pos``: (T, 2) positions while alive)."""
    if fell or len(pos) == 0:
        return False
    return bool(np.linalg.norm(pos[-1] - pos[0]) >= goal_distance)


def energy_per_meter(log: EpisodeLog) -> float:
    """Total mechanical energy / planar distance [J/m] (NaN if the robot did not move 0.5 m)."""
    if log.distance < 0.5:
        return float("nan")
    return float(np.sum(log.power) * log.dt / log.distance)


def cost_of_transport(log: EpisodeLog, mass: float) -> float:
    epm = energy_per_meter(log)
    return epm / (mass * GRAVITY) if np.isfinite(epm) else float("nan")


def wheel_slip_ratio(log: EpisodeLog, min_speed: float = 0.1) -> float:
    """Mean |slip| / max(|omega r|, min_speed) over (step, wheel) samples in contact."""
    if log.wheel_slip is None or log.wheel_contact is None:
        return float("nan")
    contact = log.wheel_contact.astype(bool)
    if not contact.any():
        return float("nan")
    ratio = np.abs(log.wheel_slip) / np.maximum(np.abs(log.wheel_rolling_speed), min_speed)
    return float(np.mean(ratio[contact]))


# ---------------------------------------------------------------------------------------------------------------------
# Legged robots without wheels (WP4 pass criteria of palm_quad)
# ---------------------------------------------------------------------------------------------------------------------


def _moving(log: EpisodeLog, skip: int, command_threshold: float) -> np.ndarray:
    return _mask(log, skip) & (np.linalg.norm(log.command, axis=-1) >= command_threshold)


def base_height_ok_ratio(
    log: EpisodeLog, nominal: float, ratio: float = 0.8, skip: int = 0, command_threshold: float = 0.02
) -> float:
    """Fraction of the walking samples (``||cmd|| >= command_threshold``) with base height >= ``ratio * nominal``
    ("prone" walking check). NaN if the robot was never commanded to move or the height is not recorded."""
    if log.base_height is None:
        return float("nan")
    m = _moving(log, skip, command_threshold)
    if not m.any():
        return float("nan")
    return float(np.mean(log.base_height[m] >= ratio * nominal))


def body_contact_count(log: EpisodeLog) -> float:
    """Number of contact onsets of the body / hips / thighs during the episode (0 is required)."""
    if log.body_contact is None:
        return float("nan")
    c = np.asarray(log.body_contact, dtype=bool)
    if len(c) == 0:
        return 0.0
    return float(c[0]) + float(np.sum(c[1:] & ~c[:-1]))


def swing_peaks(contact: np.ndarray, height: np.ndarray, mask: np.ndarray | None = None) -> list[float]:
    """Peak height of every complete swing (a run of non-contact samples between two contacts) of one foot.
    A swing counts only if every sample of it is inside ``mask``."""
    contact = np.asarray(contact, dtype=bool)
    peaks = []
    t, n = 0, len(contact)
    while t < n:
        if contact[t]:
            t += 1
            continue
        start = t
        while t < n and not contact[t]:
            t += 1
        if start == 0 or t == n:  # not bounded by contacts on both sides
            continue
        if mask is not None and not mask[start:t].all():
            continue
        peaks.append(float(np.max(height[start:t])))
    return peaks


def foot_clearance(log: EpisodeLog, skip: int = 0, command_threshold: float = 0.02) -> float:
    """Mean peak swing height of the feet while walking [m] ("shuffling" check; NaN without complete swings)."""
    if log.foot_contact is None or log.foot_height is None:
        return float("nan")
    m = _moving(log, skip, command_threshold)
    peaks = []
    for f in range(log.foot_contact.shape[1]):
        peaks += swing_peaks(log.foot_contact[:, f], log.foot_height[:, f], m)
    return float(np.mean(peaks)) if peaks else float("nan")


def torque_p95_ratio(log: EpisodeLog, skip: int = 0) -> float:
    """95th percentile over samples and joints of |tau| / peak torque."""
    if log.joint_torque is None or log.torque_peak is None:
        return float("nan")
    tau = np.abs(log.joint_torque[_mask(log, skip)])
    if tau.size == 0:
        return float("nan")
    return float(np.percentile(tau / np.maximum(log.torque_peak, 1e-12), 95))


def over_knee_speed_ratio(log: EpisodeLog, skip: int = 0) -> float:
    """Fraction of (sample, joint) pairs faster than the T-N knee speed X1."""
    if log.joint_vel is None or log.knee_speed is None:
        return float("nan")
    w = np.abs(log.joint_vel[_mask(log, skip)])
    if w.size == 0:
        return float("nan")
    return float(np.mean(w > log.knee_speed))


def upright_ratio(log: EpisodeLog, skip: int = 0, cos_threshold: float = 0.866) -> float:
    """Biped mode: fraction of samples with the body x axis within ``acos(cos_threshold)`` of the vertical."""
    if log.projected_gravity is None:
        return float("nan")
    g = log.projected_gravity[_mask(log, skip)]
    if len(g) == 0:
        return 0.0
    return float(np.mean(-g[:, 0] >= cos_threshold))


def legged_summary(logs: list[EpisodeLog], skip: int, legged: dict) -> dict[str, float]:
    """WP4 metrics of the wheel-less robots. ``legged``: nominal_height, height_ratio_threshold,
    moving_command_threshold, optional ``biped: {upright_cos}``."""
    thr = legged.get("moving_command_threshold", 0.02)
    out = {
        "base_height_ok_ratio": _nanmean(
            base_height_ok_ratio(log, legged["nominal_height"], legged.get("height_ratio_threshold", 0.8), skip, thr)
            for log in logs
        ),
        "body_contact_count": _nanmean(body_contact_count(log) for log in logs),
        "foot_clearance": _nanmean(foot_clearance(log, skip, thr) for log in logs),
        "torque_p95_ratio": _nanmean(torque_p95_ratio(log, skip) for log in logs),
        "over_knee_speed_ratio": _nanmean(over_knee_speed_ratio(log, skip) for log in logs),
    }
    if legged.get("biped"):
        cos = legged["biped"].get("upright_cos", 0.866)
        out["upright_ratio"] = _nanmean(upright_ratio(log, skip, cos) for log in logs)
    return out


def _nanmean(values) -> float:
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if len(arr) else float("nan")


def summarize(logs: list[EpisodeLog], mass: float, skip_s: float = 1.0, legged: dict | None = None) -> dict[str, float]:
    """Aggregate metrics over episodes. The first ``skip_s`` seconds (and samples with ``valid == False``) are
    excluded from tracking / attitude metrics. ``legged`` (wheel-less robots) adds :func:`legged_summary`."""
    if not logs:
        return {}
    skip = int(round(skip_s / logs[0].dt))
    n = len(logs)
    falls = sum(log.fell for log in logs)
    goals = [log.reached_goal for log in logs if log.reached_goal is not None]
    return {
        "num_episodes": n,
        "fall_rate": falls / n,
        "success_rate": (sum(goals) / len(goals)) if goals else (n - falls) / n,
        "vel_rmse": _nanmean(velocity_rmse(log, skip) for log in logs),
        "vx_rmse": _nanmean(vx_rmse(log, skip) for log in logs),
        "yaw_rate_rmse": _nanmean(yaw_rate_rmse(log, skip) for log in logs),
        "vx_bias": _nanmean(vx_bias(log, skip) for log in logs),
        "yaw_rate_bias": _nanmean(yaw_rate_bias(log, skip) for log in logs),
        "standstill_speed": _nanmean(standstill_residual_speed(log, skip) for log in logs),
        "roll_pitch_rms": _nanmean(roll_pitch_rms(log, skip) for log in logs),
        "energy_per_meter": _nanmean(energy_per_meter(log) for log in logs),
        "cost_of_transport": _nanmean(cost_of_transport(log, mass) for log in logs),
        "wheel_slip_ratio": _nanmean(wheel_slip_ratio(log) for log in logs),
        **(legged_summary(logs, skip, legged) if legged else {}),
    }


def with_groups(summary: dict[str, float], groups: dict[str, dict[str, float]]) -> dict[str, float]:
    """``summary`` plus every group's metrics as ``<group>/<metric>`` (for criteria and selection weights)."""
    out = dict(summary)
    for group, metrics in groups.items():
        out.update({f"{group}/{k}": v for k, v in metrics.items()})
    return out


def check_criteria(summary: dict[str, float], criteria: dict[str, dict[str, float]]) -> dict[str, bool]:
    """``criteria = {metric: {"max": x} | {"min": y}}`` -> pass/fail per metric (NaN fails)."""
    result = {}
    for metric, bound in criteria.items():
        value = summary.get(metric, float("nan"))
        ok = np.isfinite(value)
        if "max" in bound:
            ok = ok and value <= bound["max"]
        if "min" in bound:
            ok = ok and value >= bound["min"]
        result[metric] = bool(ok)
    return result


def score(summary: dict[str, float], weights: dict[str, float]) -> float:
    """Scalar used to pick the best checkpoint: sum(weight * metric), lower is better. NaN metrics count as +inf."""
    total = 0.0
    for metric, w in weights.items():
        v = summary.get(metric, float("nan"))
        if not np.isfinite(v):
            return float("inf")
        total += w * v
    return total
