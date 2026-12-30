"""RP1 peak/constant-torque/roll-off envelope; G1 retains MJLab DC motors."""

from dataclasses import dataclass
import math
import torch
from mjlab.actuator.pd_actuator import IdealPdActuator, IdealPdActuatorCfg


def rp1_clip_effort(effort, velocity, peak, keep_velocity, velocity_limit):
    drive = peak * ((velocity_limit - velocity.abs()) / (velocity_limit - keep_velocity)).clamp(0, 1)
    upper = torch.where(velocity >= 0, drive, peak)
    lower = torch.where(velocity <= 0, -drive, -peak)
    return effort.clamp(min=lower, max=upper)


@dataclass(kw_only=True)
class RP1ActuatorCfg(IdealPdActuatorCfg):
    keep_velocity: float
    velocity_limit: float
    rfi_lim: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.keep_velocity < self.velocity_limit:
            raise ValueError("RP1 motor requires 0 <= keep_velocity < velocity_limit")
        if not math.isfinite(self.rfi_lim) or not 0 <= self.rfi_lim <= 1:
            raise ValueError("RP1 RFI must be a finite fraction in [0, 1]")

    def build(self, entity, target_ids, target_names):
        return RP1Actuator(self, entity, target_ids, target_names)


class RP1Actuator(IdealPdActuator):
    def compute(self, cmd):
        assert self.stiffness is not None and self.damping is not None and self.force_limit is not None
        self._joint_velocity = cmd.vel
        effort = (
            self.stiffness * (cmd.position_target - cmd.pos)
            + self.damping * (cmd.velocity_target - cmd.vel)
            + cmd.effort_target
        )
        return self._clip_effort(effort)

    def _clip_effort(self, effort):
        if self.cfg.rfi_lim:
            effort = effort + (2 * torch.rand_like(effort) - 1) * self.cfg.rfi_lim * self.force_limit
        # Beyond no-load speed, braking remains available but zero demand stays zero.
        return rp1_clip_effort(effort, self._joint_velocity, self.force_limit,
                               self.cfg.keep_velocity, self.cfg.velocity_limit)


def reset_motor_delay(env, env_ids, delay_range):
    """The source RP1 motor group shares one per-episode physics-step lag."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    lags = torch.randint(delay_range[0], delay_range[1] + 1, (len(env_ids),), device=env.device)
    for actuator in env.scene["robot"].actuators:
        actuator.set_lags(lags, env_ids)


def prefill_actuator_delay_buffers(
    robot,
    joint_pos: torch.Tensor,
    joint_ids: torch.Tensor,
    env_ids: torch.Tensor,
) -> None:
    """Install reset joint_pos as targets and prefill actuator delay history.

    Avoids the step-0 zero-target torque spike caused by ``write_data_to_sim``
    running during reset before the reset ``joint_pos`` targets are installed,
    while preserving sampled per-episode lags and leaving non-reset environments
    untouched.
    """
    if len(env_ids) == 0:
        return
    row_ids = env_ids.unsqueeze(-1)
    col_ids = joint_ids.unsqueeze(0)
    robot.data.joint_pos_target[row_ids, col_ids] = joint_pos
    robot.data.joint_vel_target[row_ids, col_ids] = 0.0
    robot.data.joint_effort_target[row_ids, col_ids] = 0.0
    for actuator in robot.actuators:
        delay_buffer = getattr(actuator, "_delay_buffer", None)
        if delay_buffer is None:
            continue
        cb = delay_buffer._buffer
        if cb._buffer is None:
            continue
        cmd = actuator.get_command(robot.data)
        targets = torch.stack(
            (
                cmd.position_target[env_ids],
                cmd.velocity_target[env_ids],
                cmd.effort_target[env_ids],
            ),
            dim=-1,
        )
        cb._buffer[:, env_ids] = targets.unsqueeze(0)
        cb._num_pushes[env_ids] = cb._max_len
