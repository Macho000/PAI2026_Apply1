"""Explicit (Python-side) QDD actuator for Isaac Lab and its leg (position-PD) configuration.

The torque is computed here, not by the PhysX joint drive (whose gains are zero for explicit actuators), so the
control law can be swapped 1:1 with the one running on the motor driver:

    tau = s * clip_TN(Kp (q* - q) + Kd (dq* - dq_m) + tau_ff) - friction(dq_m)

with a per-episode random command delay (``min_delay``..``max_delay`` physics steps) inherited from
:class:`isaaclab.actuators.DelayedPDActuator`. ``s`` is the motor strength (per env and joint, 1 by default), set by
the ``randomize_motor_strength`` event: it scales the torque constant, i.e. the commanded torque and the torque axis
of the T-N curve together (``s * clip_TN(tau) == clip_{s TN}(s tau)``). The speed axis of the T-N curve is scaled by
:attr:`QDDActuator.speed_scale` (battery voltage / nominal, ``events.randomize_battery_voltage``; 1 by default).

Backlash (``events.randomize_backlash``, play 0 by default): ``q`` (the Kp term) is the output-side angle (the
absolute encoder on the output shaft) and ``dq_m`` (the Kd term, the T-N speed and the friction) is the motor-side
speed (the motor's hall sensors), as on the real joint controller. The play between them is the state of
:func:`~wheel_legged_rl.actuators.qdd_model.backlash_step`. With zero play ``dq_m == dq`` and the model is exactly
the one without backlash (the Go2-W tasks never enable it).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING

import torch
from isaaclab.actuators import DelayedPDActuator, DelayedPDActuatorCfg
from isaaclab.utils import configclass
from isaaclab.utils.types import ArticulationActions

from .qdd_model import backlash_step, joint_friction, tn_torque_limit_scaled


class QDDActuator(DelayedPDActuator):
    """Delayed PD actuator with a T-N torque envelope, joint friction, battery-voltage scaling and backlash."""

    cfg: QDDActuatorCfg

    def __init__(self, cfg: QDDActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self._joint_vel = torch.zeros_like(self.computed_effort)
        self._y1 = self._parse_joint_parameter(cfg.y1, None)
        self._y2 = self._parse_joint_parameter(cfg.y2, None)
        self._x1 = self._parse_joint_parameter(cfg.x1, None)
        self._x2 = self._parse_joint_parameter(cfg.x2, None)
        self.friction_static = self._parse_joint_parameter(cfg.model_friction_static, 0.0)
        """Coulomb friction [N*m] (num_envs, num_joints); ``events.randomize_joint_friction`` overwrites it."""
        self.friction_viscous = self._parse_joint_parameter(cfg.model_friction_viscous, 0.0)
        """Viscous friction [N*m*s/rad] (num_envs, num_joints)."""
        self._va = self._parse_joint_parameter(cfg.model_friction_activation_vel, 0.01)
        self.strength = torch.ones_like(self.computed_effort)
        """Motor strength (num_envs, num_joints); written by ``events.randomize_motor_strength``."""
        self.speed_scale = torch.ones_like(self.computed_effort)
        """Speed-axis factor of the T-N curve (battery voltage / nominal); ``events.randomize_battery_voltage``."""
        self.half_play = torch.zeros_like(self.computed_effort)
        """Half of the backlash [rad, output side]; ``events.randomize_backlash``. 0 = no backlash."""
        self.motor_inertia = self.armature.clone()
        """Output-referred rotor + gear inertia moving inside the play [kg m^2]; ``events.randomize_armature``."""
        self.motor_effort = torch.zeros_like(self.computed_effort)
        """Torque the motor produces (after the T-N limit and the strength, before friction and backlash), output-
        referred [N m]. This -- not the transmitted torque, which contains the backlash impacts -- sets the phase
        current: use it for the T-N checks and the thermal analysis."""
        self.backlash_delta = torch.zeros_like(self.computed_effort)
        """Motor angle minus output angle [rad, output side]."""
        self.motor_vel = torch.full_like(self.computed_effort, float("nan"))
        """Motor-side speed [rad/s, output side]; NaN = follow the output on the next step (after a reset)."""
        self._dt = float(cfg.physics_dt)
        self.backlash_enabled = False
        """Python flag (no GPU sync per step): set by ``events.randomize_backlash`` when the play range is non-zero."""

    def reset(self, env_ids: Sequence[int]):
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        self.backlash_delta[env_ids] = 0.0
        self.motor_vel[env_ids] = float("nan")

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        if not self.backlash_enabled:
            self._joint_vel[:] = joint_vel
            control_action = super().compute(control_action, joint_pos, joint_vel)  # delay + PD + _clip_effort
            self.motor_effort[:] = self.applied_effort
            self.applied_effort = self.applied_effort - joint_friction(
                joint_vel, self.friction_static, self.friction_viscous, self._va
            )
            self.motor_vel[:] = joint_vel
        else:
            motor_vel = torch.where(torch.isnan(self.motor_vel), joint_vel, self.motor_vel)
            self._joint_vel[:] = motor_vel
            # Kp on the output angle, Kd on the motor speed (the hall-sensor speed of the real controller)
            control_action = super().compute(control_action, joint_pos, motor_vel)
            self.motor_effort[:] = self.applied_effort
            motor_torque = self.applied_effort - joint_friction(
                motor_vel, self.friction_static, self.friction_viscous, self._va
            )
            self.backlash_delta, self.motor_vel, self.applied_effort = backlash_step(
                self.backlash_delta, motor_vel, joint_vel, motor_torque, self.half_play, self.motor_inertia, self._dt
            )
        control_action.joint_positions = None
        control_action.joint_velocities = None
        control_action.joint_efforts = self.applied_effort
        return control_action

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        return self.strength * tn_torque_limit_scaled(
            effort, self._joint_vel, self._y1, self._y2, self._x1, self._x2, self.speed_scale
        )


@configclass
class QDDActuatorCfg(DelayedPDActuatorCfg):
    """T-N curve parameters (see :class:`~wheel_legged_rl.actuators.qdd_model.TNCurve`) plus friction."""

    class_type: type = QDDActuator

    y1: float | dict[str, float] = MISSING
    y2: float | dict[str, float] = MISSING
    x1: float | dict[str, float] = MISSING
    x2: float | dict[str, float] = MISSING
    model_friction_static: float | dict[str, float] = 0.0
    """Coulomb friction [N*m] applied by the model (not the PhysX joint friction)."""
    model_friction_viscous: float | dict[str, float] = 0.0
    model_friction_activation_vel: float | dict[str, float] = 0.01
    physics_dt: float = 0.005
    """Physics step [s] used to integrate the motor inside the backlash (set from ``sim.dt`` by the env config)."""


class LegActuator(QDDActuator):
    """Position-PD leg joint."""


@configclass
class LegActuatorCfg(QDDActuatorCfg):
    class_type: type = LegActuator
