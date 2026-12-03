"""Diagnostic images written by ``scripts/evaluate.py`` for the visual check (numpy + matplotlib, no Isaac).

The checklist that goes with them is ``docs/palm_quad/IMAGE_CHECKLIST.md``. A policy passes only if the numbers
*and* the images pass. One robot (env 0) per scenario:

1. ``*_snapshots.png``  stick figures from the side (x-z) and the front (y-z) at fixed times: prone body, knees
   bent the wrong way, left/right symmetry, body tilt;
2. ``*_gait.png``       foot contact bands (the gait diagram);
3. ``*_tn.png``         measured (|speed|, |torque|) points over the T-N envelope, per joint type;
4. ``*_timeseries.png`` joint angles, base height and roll / pitch over time.

(5, temperatures / battery from the one-way coupled analysis, is drawn by the hardware repository.)
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


LEG_COLORS = {"FL": "#1f77b4", "FR": "#d62728", "RL": "#2ca02c", "RR": "#ff7f0e"}


def leg_chains(body_names: Sequence[str], legs: Sequence[str] = ("FL", "FR", "RL", "RR")) -> dict[str, list[int]]:
    """Body indices of each leg from hip to foot (``<leg>_hip``, ``_thigh``, ``_calf``, ``_foot``)."""
    idx = {n: i for i, n in enumerate(body_names)}
    chains = {}
    for leg in legs:
        chain = [idx[f"{leg}_{p}"] for p in ("hip", "thigh", "calf", "foot") if f"{leg}_{p}" in idx]
        if chain:
            chains[leg] = chain
    return chains


def plot_snapshots(
    body_pos: np.ndarray,
    body_names: Sequence[str],
    dt: float,
    times: Sequence[float],
    out: str | Path,
    title: str = "",
) -> Path:
    """``body_pos``: (T, B, 3) world positions of the link frames of one robot."""
    plt = _plt()
    chains = leg_chains(body_names)
    base = list(body_names).index("base") if "base" in body_names else 0
    times = [t for t in times if int(round(t / dt)) < len(body_pos)]
    fig, axes = plt.subplots(2, max(1, len(times)), figsize=(3.2 * max(1, len(times)), 6.0), squeeze=False)
    for k, t in enumerate(times):
        step = int(round(t / dt))
        p = body_pos[step]
        c = p[base]
        for row, (a, b, label) in enumerate(((0, 2, "side x-z"), (1, 2, "front y-z"))):
            ax = axes[row, k]
            hips = [p[ch[0]] for ch in chains.values()]
            if len(hips) == 4:  # body outline through the hip joints FL-FR-RR-RL
                loop = np.array([hips[0], hips[1], hips[3], hips[2], hips[0]])
                ax.plot(loop[:, a] - c[a], loop[:, b], color="0.3", lw=2)
            for leg, ch in chains.items():
                pts = np.vstack([p[base], p[ch]])
                ax.plot(pts[:, a] - c[a], pts[:, b], "-o", color=LEG_COLORS.get(leg, "k"), ms=3, lw=1.5, label=leg)
            ax.axhline(0.0, color="0.6", lw=1)
            ax.set_aspect("equal")
            ax.set_xlim(-0.08, 0.08)
            ax.set_ylim(-0.01, 0.12)
            ax.set_title(f"t={t:.1f}s {label}", fontsize=9)
            ax.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    out = Path(out)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def plot_gait(contact: np.ndarray, dt: float, names: Sequence[str], out: str | Path, title: str = "") -> Path:
    """``contact``: (T, F) bool. One band per foot; dark = in contact."""
    plt = _plt()
    contact = np.asarray(contact, dtype=bool)
    fig, ax = plt.subplots(figsize=(10, 0.5 + 0.45 * contact.shape[1]))
    t = np.arange(len(contact)) * dt
    for f in range(contact.shape[1]):
        on = contact[:, f]
        edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        spans = [(t[s], (e - s) * dt) for s, e in zip(edges[::2], edges[1::2], strict=True)]
        ax.broken_barh(spans, (f - 0.4, 0.8), facecolors=LEG_COLORS.get(names[f][:2], "k"))
    ax.set_yticks(range(contact.shape[1]))
    ax.set_yticklabels(names)
    ax.set_xlabel("time [s]")
    ax.set_xlim(0, max(t[-1], dt) if len(t) else 1)
    ax.set_title(title or "foot contact (gait diagram)", fontsize=10)
    fig.tight_layout()
    out = Path(out)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def tn_envelope(y1: float, y2: float, x1: float, x2: float, n: int = 50) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(speed, motoring limit, braking limit) of a T-N curve (``qdd_model.TNCurve`` semantics)."""
    w = np.linspace(0, x2 * 1.05, n)
    frac = np.clip(1.0 - (w - x1) / (x2 - x1), 0.0, 1.0)
    frac = np.where(w < x1, 1.0, frac)
    return w, y1 * frac, y2 * frac


def plot_tn(
    torque: np.ndarray,
    vel: np.ndarray,
    joint_names: Sequence[str],
    curves: dict[str, tuple[float, float, float, float]],
    out: str | Path,
    title: str = "",
) -> Path:
    """Operating points over the T-N envelope. ``curves``: joint type (hip / thigh / calf) -> (Y1, Y2, X1, X2) at
    the nominal voltage. Motoring (tau * w > 0) and braking points are drawn in different colours."""
    plt = _plt()
    types = list(curves)
    fig, axes = plt.subplots(1, len(types), figsize=(4.2 * len(types), 3.6), squeeze=False)
    for k, jt in enumerate(types):
        ax = axes[0, k]
        cols = [i for i, n in enumerate(joint_names) if f"_{jt}_" in n or n.endswith(f"_{jt}")]
        if cols:
            tau, w = torque[:, cols].ravel(), vel[:, cols].ravel()
            motoring = tau * w > 0
            ax.scatter(np.abs(w[~motoring]), np.abs(tau[~motoring]), s=2, alpha=0.3, c="#1f77b4", label="braking")
            ax.scatter(np.abs(w[motoring]), np.abs(tau[motoring]), s=2, alpha=0.3, c="#d62728", label="motoring")
        y1, y2, x1, x2 = curves[jt]
        ws, mot, brk = tn_envelope(y1, y2, x1, x2)
        ax.plot(ws, mot, "r-", lw=1.5, label="limit (motoring)")
        ax.plot(ws, brk, "b--", lw=1.0, label="limit (braking)")
        ax.axhline(0.7 * y1, color="0.5", ls=":", lw=1, label="70 % of Y1")
        ax.set_xlabel("|joint speed| [rad/s]")
        ax.set_ylabel("|torque| [N m]")
        ax.set_title(jt, fontsize=10)
        ax.tick_params(labelsize=8)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    out = Path(out)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def plot_timeseries(
    dt: float,
    joint_pos: np.ndarray,
    joint_names: Sequence[str],
    base_height: np.ndarray,
    roll_pitch: np.ndarray,
    out: str | Path,
    nominal_height: float | None = None,
    title: str = "",
) -> Path:
    plt = _plt()
    t = np.arange(len(joint_pos)) * dt
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    for j, name in enumerate(joint_names):
        style = "-" if name.startswith("F") else "--"
        axes[0].plot(t, joint_pos[:, j], style, lw=0.8, color=LEG_COLORS.get(name[:2], "k"), label=name)
    axes[0].set_ylabel("joint angle [rad]")
    axes[0].legend(fontsize=6, ncol=6)
    axes[1].plot(t, base_height * 1000, "k-", lw=1)
    if nominal_height:
        axes[1].axhline(nominal_height * 1000, color="g", ls=":", label="nominal")
        axes[1].axhline(0.8 * nominal_height * 1000, color="r", ls=":", label="80 %")
        axes[1].legend(fontsize=7)
    axes[1].set_ylabel("base height [mm]")
    axes[2].plot(t, np.degrees(roll_pitch[:, 0]), label="roll")
    axes[2].plot(t, np.degrees(roll_pitch[:, 1]), label="pitch")
    axes[2].set_ylabel("[deg]")
    axes[2].set_xlabel("time [s]")
    axes[2].legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    out = Path(out)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def write_timeseries_csv(
    path: str | Path,
    dt: float,
    command: np.ndarray,
    joint_names: Sequence[str],
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    joint_torque: np.ndarray,
    base_height: np.ndarray | None = None,
    battery_voltage: float | None = None,
) -> Path:
    """Per-joint torque / speed time series for the one-way coupled thermal / battery analysis (WP5).

    Columns: ``t, cmd_vx, cmd_vy, cmd_wz, base_height, battery_voltage, <joint>_pos, <joint>_vel, <joint>_torque``
    (SI units: s, m/s, rad/s, m, V, rad, rad/s, N m). Speed and torque are the *motor* speed and torque referred
    to the output shaft (``envs.legged_env.actuator_motor_state``; equal to the joint values without backlash).
    """
    import csv

    path = Path(path)
    header = ["t", "cmd_vx", "cmd_vy", "cmd_wz", "base_height", "battery_voltage"]
    for n in joint_names:
        header += [f"{n}_pos", f"{n}_vel", f"{n}_torque"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for k in range(len(joint_pos)):
            row = [f"{k * dt:.4f}", *(f"{v:.5g}" for v in command[k])]
            row.append(f"{base_height[k]:.5g}" if base_height is not None else "")
            row.append(f"{battery_voltage:.4g}" if battery_voltage is not None else "")
            for j in range(len(joint_names)):
                row += [f"{joint_pos[k, j]:.5g}", f"{joint_vel[k, j]:.5g}", f"{joint_torque[k, j]:.5g}"]
            w.writerow(row)
    return path
