"""Unit tests for RP1 V9.3 updates and strict G1 non-interference."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from pbfm.agents.nn_models import EMA, RewardNormalizerConfig
from pbfm.envs.mjlab.actuators import RP1ActuatorCfg
from pbfm.envs.mjlab.config import _action_target_scale, make_mjlab_ufo_env_cfg
from pbfm.envs.mjlab.task_config import _compose_humanoidverse_config
from pbfm.perception.instinct_direct_depth import depth_config_for_profile, preprocess_depth
from pbfm.robots import load_robot_training_spec
from pbfm.terrains.presets import TRAINING_STAIR_STEP_HEIGHT_RANGE, make_ufo_v0_generator_cfg
from pbfm.train import build_ufo_mjlab_config


RP1_CONFIG = "configs/robots/rp1_24dof.yaml"


def test_rp1_actuator_compute_enforces_torque_speed_and_rfi():
    from mjlab.actuator.actuator import ActuatorCmd

    cfg = RP1ActuatorCfg(
        target_names_expr=("left_hip_pitch_joint",),
        stiffness=120.0,
        damping=7.5,
        effort_limit=140.0,
        keep_velocity=8.37758,
        velocity_limit=13.61357,
        rfi_lim=0.0,
    )
    act = cfg.build(None, [0], ["left_hip_pitch_joint"])
    act.stiffness = torch.tensor([[120.0]])
    act.damping = torch.tensor([[7.5]])
    act.force_limit = torch.tensor([[140.0]])

    cmd_overspeed = ActuatorCmd(
        position_target=torch.tensor([[10.0]]),
        velocity_target=torch.tensor([[0.0]]),
        effort_target=torch.tensor([[0.0]]),
        pos=torch.tensor([[0.0]]),
        vel=torch.tensor([[20.0]]),
    )
    assert float(act.compute(cmd_overspeed).item()) == pytest.approx(0.0, abs=1e-6)

    cmd_brake = ActuatorCmd(
        position_target=torch.tensor([[-10.0]]),
        velocity_target=torch.tensor([[0.0]]),
        effort_target=torch.tensor([[0.0]]),
        pos=torch.tensor([[0.0]]),
        vel=torch.tensor([[20.0]]),
    )
    assert float(act.compute(cmd_brake).item()) == pytest.approx(-140.0, abs=1e-6)

    mid_vel = 0.5 * (8.37758 + 13.61357)
    cmd_mid = ActuatorCmd(
        position_target=torch.tensor([[10.0]]),
        velocity_target=torch.tensor([[0.0]]),
        effort_target=torch.tensor([[0.0]]),
        pos=torch.tensor([[0.0]]),
        vel=torch.tensor([[mid_vel]]),
    )
    assert float(act.compute(cmd_mid).item()) == pytest.approx(70.0, abs=1e-3)

    cfg_rfi = RP1ActuatorCfg(
        target_names_expr=("left_hip_pitch_joint",),
        stiffness=120.0,
        damping=7.5,
        effort_limit=140.0,
        keep_velocity=8.37758,
        velocity_limit=13.61357,
        rfi_lim=0.1,
    )
    act_rfi = cfg_rfi.build(None, [0], ["left_hip_pitch_joint"])
    act_rfi.stiffness = torch.full((64, 1), 120.0)
    act_rfi.damping = torch.full((64, 1), 7.5)
    act_rfi.force_limit = torch.full((64, 1), 140.0)
    cmd_zero = ActuatorCmd(
        position_target=torch.zeros(64, 1),
        velocity_target=torch.zeros(64, 1),
        effort_target=torch.zeros(64, 1),
        pos=torch.zeros(64, 1),
        vel=torch.zeros(64, 1),
    )
    noisy = act_rfi.compute(cmd_zero)
    assert float(noisy.std().item()) > 3.0
    assert float(noisy.abs().max().item()) <= 14.0 + 1e-5


def test_rp1_v93_per_joint_action_scale_terrain_and_agent_overrides():
    from mjlab.envs import mdp as mjlab_mdp

    cfg = build_ufo_mjlab_config(
        device="cpu",
        num_envs=2,
        smoke=True,
        robot_config=RP1_CONFIG,
        data_path="rp1_motions.pkl",
    )
    assert float(cfg.agent.train.lr_discriminator) == pytest.approx(1e-6)
    assert float(cfg.agent.train.aux_critic_huber_delta) == pytest.approx(15.0)
    assert float(cfg.agent.model.norm_aux_reward.min_std) == pytest.approx(3.0)
    assert float(cfg.agent.model.norm_aux_reward.stat_clip) == pytest.approx(30.0)
    assert cfg.env.direct_depth_profile == "rp1_crop_opt_8f_noise"

    e = cfg.env
    task, _ = _compose_humanoidverse_config(
        num_envs=2,
        relative_config_path=e.relative_config_path,
        hydra_overrides=e.hydra_overrides,
        lafan_tail_path=e.lafan_tail_path,
        data_mix_weights=e.data_mix_weights,
        disable_obs_noise=False,
        disable_domain_randomization=False,
        max_episode_length_s=None,
        root_height_obs=e.root_height_obs,
        robot_training=e.robot_training,
        direct_depth_profile=e.direct_depth_profile,
    )
    scale_vec = _action_target_scale(task)
    dof_names = list(task.robot.dof_names)
    assert scale_vec.shape == (24,)
    assert float(scale_vec[dof_names.index("left_knee_joint")]) == pytest.approx(0.50)
    assert float(scale_vec[dof_names.index("left_ankle_pitch_joint")]) == pytest.approx(0.40)
    assert float(scale_vec[dof_names.index("left_ankle_roll_joint")]) == pytest.approx(0.10)
    assert float(scale_vec[dof_names.index("waist_roll_joint")]) == pytest.approx(0.15)
    assert float(scale_vec[dof_names.index("waist_yaw_joint")]) == pytest.approx(0.20)

    gen = make_ufo_v0_generator_cfg("training_mix", task.terrain)
    assert gen.sub_terrains["low_stairs_up"].step_height_range == (0.05, 0.20)
    assert gen.sub_terrains["low_stairs_down"].step_height_range == (0.05, 0.20)

    mj_cfg = make_mjlab_ufo_env_cfg(
        task,
        num_envs=2,
        seed=1,
        mjcf_path=e.mjcf_path,
        auto_reset=False,
        robot_training=e.robot_training,
    )
    motors = mj_cfg.scene.entities["robot"].articulation.actuators
    assert all(isinstance(m, RP1ActuatorCfg) for m in motors)
    assert all(m.rfi_lim == 0.0 for m in motors)
    assert mj_cfg.events["push_robots"].func is mjlab_mdp.push_by_setting_velocity
    mj_scale = mj_cfg.actions["actions"].scale
    for i, name in enumerate(dof_names):
        assert float(mj_scale[name]) == pytest.approx(float(scale_vec[i]))


def test_rp1_v93_d435i_depth_profile_and_noise():
    cfg = depth_config_for_profile("rp1_crop_opt_8f_noise")
    assert cfg.crop == (10, 8, 14, 14)
    assert (cfg.output_height, cfg.output_width) == (18, 36)
    assert cfg.delayed_frame_ranges == (0, 0)
    assert cfg.position_error == pytest.approx(0.01)
    np.testing.assert_allclose(np.rad2deg(cfg.angle_error_rpy_rad), [2.0, 3.0, 2.0])

    raw = torch.full((4, 36, 64), 1.3)
    clean = preprocess_depth(raw, cfg, enable_noise=False)
    torch.manual_seed(0)
    noisy = preprocess_depth(raw, cfg, enable_noise=True)
    assert clean.shape == noisy.shape == (4, 18, 36)
    assert clean.dtype == noisy.dtype == torch.uint8
    assert not torch.equal(clean, noisy)


def test_per_joint_action_scale_checkpoint_roundtrip():
    spec = load_robot_training_spec(RP1_CONFIG)
    saved = copy.deepcopy(spec.to_env_dict())
    reloaded = load_robot_training_spec(RP1_CONFIG, saved=saved)
    assert reloaded.action_scale == spec.action_scale
    assert reloaded.action_clip_value == 5.0
    assert reloaded.robot_options["agent_overrides"] == spec.robot_options["agent_overrides"]


def test_winsorized_ema_resists_outlier_and_huber_matches_mse_within_delta():
    norm = RewardNormalizerConfig(translate=False, scale=True, min_std=3.0, stat_clip=30.0).build()
    assert isinstance(norm, EMA)
    torch.manual_seed(0)
    for _ in range(100):
        _ = norm(torch.randn(1024, 1) * 2.0 - 3.0)
    std_before = float(norm.used_std.item())
    assert std_before == pytest.approx(3.0)

    corrupted = torch.randn(1024, 1) * 2.0 - 3.0
    corrupted[0, 0] = -10000.0
    out = norm(corrupted)
    std_after = float(norm.used_std.item())
    assert std_after < 4.0
    assert abs(float(out[0, 0].item()) - (-10000.0 / std_after)) < 1e-2

    q = torch.tensor([0.0, 0.0, 0.0])
    target_small = torch.tensor([1.0, -3.0, 5.0])
    assert torch.allclose(2.0 * F.huber_loss(q, target_small, delta=15.0), F.mse_loss(q, target_small))


def test_g1_defaults_strictly_unaffected_by_rp1_v93():
    assert TRAINING_STAIR_STEP_HEIGHT_RANGE == (0.10, 0.20)
    g1_cfg = build_ufo_mjlab_config(device="cpu", num_envs=2, smoke=True, data_path="g1_motions.pkl")
    g1_dump = g1_cfg.agent.model_dump(mode="json")
    assert "aux_critic_huber_delta" not in g1_dump["train"]
    assert "min_std" not in g1_dump["model"]["norm_aux_reward"]
    assert "stat_clip" not in g1_dump["model"]["norm_aux_reward"]
    assert g1_cfg.agent.train.lr_discriminator == pytest.approx(5e-6)
    e = g1_cfg.env
    task, _ = _compose_humanoidverse_config(
        num_envs=2,
        relative_config_path=e.relative_config_path,
        hydra_overrides=e.hydra_overrides,
        lafan_tail_path=e.lafan_tail_path,
        data_mix_weights=e.data_mix_weights,
        disable_obs_noise=False,
        disable_domain_randomization=False,
        max_episode_length_s=None,
        root_height_obs=e.root_height_obs,
        robot_training=e.robot_training,
        direct_depth_profile=e.direct_depth_profile,
    )
    assert list(task.terrain.stairs.step_height_range) == [0.10, 0.20]
    assert task.terrain.reset.adaptive_lift_footprint_radius == pytest.approx(0.65)
    assert task.terrain.terrain_priv.get("ray_start_z", 0.0) == 0.0
    gen = make_ufo_v0_generator_cfg("training_mix", task.terrain)
    assert gen.sub_terrains["low_stairs_up"].step_height_range == (0.10, 0.20)
