"""Quasi-direct-drive (QDD) actuator model. Isaac-independent (torch only for the batched limit function).

Two ways to describe an actuator:

* :class:`TNCurve` -- the four numbers Unitree publishes for its motors (the "T-N curve")::

        |torque| ^
            Y2 --|                      (torque opposing velocity, i.e. braking)
            Y1 --|-----------.          (torque along velocity, i.e. motoring)
                 |           |\\
                 |           | \\
                 +-----------+--+---> |velocity|
                            X1  X2

* :class:`QDDParams` -- physical motor/gearbox parameters, from which a :class:`TNCurve`, the reflected rotor
  inertia (armature) and the joint friction are derived.

The limit is applied exactly as ``unitree_rl_lab``'s ``UnitreeActuator`` does, so a policy trained here sees the
same torque envelope as one trained there: below ``X1`` the limit is ``Y1`` (same direction) or ``Y2`` (opposite
direction); above ``X1`` it falls linearly to zero at ``X2``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch


@dataclass(frozen=True)
class TNCurve:
    """Output-shaft torque-speed envelope. Units: N*m and rad/s."""

    y1: float
    """Peak torque when torque and velocity have the same sign."""
    y2: float
    """Peak torque when torque and velocity have opposite signs (usually > y1: friction helps braking)."""
    x1: float
    """Speed up to which the peak torque is available (knee point)."""
    x2: float
    """No-load speed; the torque limit reaches zero here."""

    def __post_init__(self):
        if not (0 < self.y1 and 0 < self.y2 and 0 <= self.x1 < self.x2):
            raise ValueError(f"invalid T-N curve {self}")

    @property
    def peak_torque(self) -> float:
        return max(self.y1, self.y2)

    def geared(self, ratio: float) -> TNCurve:
        """The curve seen through an additional ideal reduction ``ratio`` (torque x ratio, speed / ratio)."""
        return TNCurve(self.y1 * ratio, self.y2 * ratio, self.x1 / ratio, self.x2 / ratio)

    def speed_scaled(self, factor: float) -> TNCurve:
        """The curve at another bus voltage: both speed axes (X1, X2) scale with ``V / V_nominal``."""
        if factor <= 0:
            raise ValueError(f"speed factor must be positive, got {factor}")
        return TNCurve(self.y1, self.y2, self.x1 * factor, self.x2 * factor)

    def limit(self, velocity: float, same_direction: bool = True) -> float:
        """Scalar torque limit (for reports and tests); see :func:`tn_torque_limit` for the batched version."""
        peak = self.y1 if same_direction else self.y2
        v = abs(velocity)
        if v < self.x1:
            return peak
        return max(0.0, peak * (1.0 - (v - self.x1) / (self.x2 - self.x1)))


@dataclass(frozen=True)
class QDDParams:
    """Physical parameters of a motor + single-stage (or lumped) reduction."""

    kt: float
    """Motor torque constant [N*m/A] (motor side)."""
    gear_ratio: float
    """Reduction ratio N (output speed = motor speed / N)."""
    i_max: float
    """Peak phase current [A]."""
    motor_no_load_speed: float
    """Motor no-load speed at the bus voltage [rad/s] (motor side)."""
    motor_knee_speed: float
    """Motor speed up to which the peak current can be driven [rad/s] (motor side)."""
    rotor_inertia: float = 0.0
    """Rotor inertia [kg*m^2] (motor side)."""
    gear_inertia: float = 0.0
    """Additional inertia of the gear train, already reflected to the output [kg*m^2]."""
    gear_efficiency: float = 1.0
    """Forward efficiency eta. Motoring torque = kt*i*N*eta; braking torque = kt*i*N/eta."""
    coulomb_friction: float = 0.0
    """Static (Coulomb) friction at the output [N*m]."""
    viscous_friction: float = 0.0
    """Viscous friction at the output [N*m*s/rad]."""

    def tn_curve(self) -> TNCurve:
        stall = self.kt * self.i_max * self.gear_ratio
        return TNCurve(
            y1=stall * self.gear_efficiency,
            y2=stall / self.gear_efficiency,
            x1=self.motor_knee_speed / self.gear_ratio,
            x2=self.motor_no_load_speed / self.gear_ratio,
        )

    @property
    def armature(self) -> float:
        """Reflected inertia at the output: J_rotor * N^2 + J_gear."""
        return self.rotor_inertia * self.gear_ratio**2 + self.gear_inertia

    def with_extra_reduction(self, ratio: float) -> QDDParams:
        """Same motor behind an additional ``ratio`` reduction (e.g. a linkage-driven knee)."""
        return replace(
            self,
            gear_ratio=self.gear_ratio * ratio,
            gear_inertia=self.gear_inertia * ratio**2,
            coulomb_friction=self.coulomb_friction * ratio,
            viscous_friction=self.viscous_friction * ratio**2,
        )


def tn_torque_limit(
    effort: torch.Tensor,
    joint_vel: torch.Tensor,
    y1: torch.Tensor,
    y2: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
) -> torch.Tensor:
    """Clip ``effort`` to the T-N envelope. All tensors broadcast to (num_envs, num_joints)."""
    same_direction = (joint_vel * effort) > 0
    peak = torch.where(same_direction, y1, y2)
    speed = joint_vel.abs()
    derated = (peak * (1.0 - (speed - x1) / (x2 - x1))).clamp(min=0.0)
    max_effort = torch.where(speed < x1, peak, derated)
    return torch.clamp(effort, -max_effort, max_effort)


def tn_torque_limit_scaled(
    effort: torch.Tensor,
    joint_vel: torch.Tensor,
    y1: torch.Tensor,
    y2: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    speed_scale: torch.Tensor,
) -> torch.Tensor:
    """:func:`tn_torque_limit` with both speed axes multiplied by ``speed_scale`` (battery voltage / nominal)."""
    return tn_torque_limit(effort, joint_vel, y1, y2, x1 * speed_scale, x2 * speed_scale)


def joint_friction(
    joint_vel: torch.Tensor, static: torch.Tensor, viscous: torch.Tensor, activation_vel: torch.Tensor
) -> torch.Tensor:
    """Friction torque opposing motion: Fs*tanh(v/va) + Fd*v (smooth Coulomb + viscous, as in unitree_rl_lab)."""
    return static * torch.tanh(joint_vel / activation_vel) + viscous * joint_vel


# Unitree Go2 hip/thigh motor ("Go2HV") as published in unitree_rl_lab/assets/robots/unitree_actuators.py.
GO2HV_CURVE = TNCurve(y1=20.2, y2=23.4, x1=13.5, x2=30.0)


# ---------------------------------------------------------------------------------------------------------------------
# Battery voltage, backlash and gain design (pure functions; used by the explicit actuator and the robot specs)
# ---------------------------------------------------------------------------------------------------------------------


def voltage_speed_scale(voltage: torch.Tensor | float, nominal_voltage: float) -> torch.Tensor | float:
    """Speed-axis factor of the T-N curve at bus ``voltage``: the back-EMF limit scales linearly with the voltage
    (``X1, X2 ~ V``); the current limit (torque axis) does not change."""
    if nominal_voltage <= 0:
        raise ValueError("nominal_voltage must be positive")
    return voltage / nominal_voltage


def backlash_step(
    delta: torch.Tensor,
    motor_vel: torch.Tensor,
    out_vel: torch.Tensor,
    motor_torque: torch.Tensor,
    half_play: torch.Tensor,
    motor_inertia: torch.Tensor,
    dt: float,
    eps: float = 1e-9,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One explicit step of a play (dead-zone) transmission between the motor and the output.

    State (output units): ``delta = q_motor - q_out`` in ``[-half_play, half_play]`` and the motor speed. While the
    play is closed on the side the motor pushes into (``sign(delta) == sign(motor_torque)``), motor and output move
    together and the whole ``motor_torque`` is transmitted (the motor inertia is then part of the joint armature).
    Otherwise nothing is transmitted and the motor accelerates on its own inertia
    (``motor_inertia``, output-referred). When it reaches the other side of the play the gap closes with a plastic
    impact: the motor takes the output speed and its momentum change is passed to the output as an impulse torque
    ``J_m (v_m - v_out) / dt`` for that step.

    ``motor_torque`` is the torque the motor produces after the T-N limit, minus the gear friction (evaluated at the
    motor speed). ``half_play <= 0`` means no play: the output torque equals ``motor_torque`` and the motor speed
    follows the output (bit-identical to the model without backlash).

    Returns ``(delta, motor_vel, output_torque)``.
    """
    no_play = half_play <= 0
    side = torch.sign(delta)
    in_contact = delta.abs() >= half_play - eps
    engaged = no_play | (in_contact & (side * motor_torque > 0))

    # free motion inside the play
    acc = motor_torque / motor_inertia.clamp(min=1e-12)
    v_free = motor_vel + dt * acc
    d_free = delta + dt * (v_free - out_vel)
    hit_pos = d_free >= half_play
    hit_neg = d_free <= -half_play
    hit = (hit_pos | hit_neg) & ~engaged
    d_free = torch.clamp(d_free, -half_play.abs(), half_play.abs())
    impulse = torch.where(hit, motor_inertia * (v_free - out_vel) / dt, torch.zeros_like(v_free))
    v_free = torch.where(hit, out_vel, v_free)

    delta_new = torch.where(engaged, torch.where(no_play, torch.zeros_like(delta), delta), d_free)
    motor_vel_new = torch.where(engaged, out_vel, v_free)
    torque_out = torch.where(engaged, motor_torque, impulse)
    return delta_new, motor_vel_new, torque_out


@dataclass(frozen=True)
class PDGainDesign:
    """Joint PD gains from the reflected inertia: ``Kp = J (2 pi f_n)^2``, ``Kd = 2 zeta sqrt(Kp J)``."""

    inertia: float
    """Armature + link inertia about the joint [kg m^2]."""
    natural_freq_hz: float
    damping_ratio: float

    @property
    def kp(self) -> float:
        return self.inertia * (2.0 * math.pi * self.natural_freq_hz) ** 2

    @property
    def kd(self) -> float:
        return 2.0 * self.damping_ratio * math.sqrt(self.kp * self.inertia)

    def max_action_scale(self, peak_torque: float, factor: float = 1.5) -> float:
        """Largest action scale with ``Kp * scale <= factor * peak_torque`` (a unit action stays near the T-N limit)."""
        return factor * peak_torque / self.kp

    def gravity_deflection(self, gravity_torque: float) -> float:
        """Static position error under a constant load torque [rad]."""
        return abs(gravity_torque) / self.kp
