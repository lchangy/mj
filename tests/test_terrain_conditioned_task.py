"""Tests for the Go2 terrain-conditioned task configuration."""

from pathlib import Path
from typing import Any, cast

import torch
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.registry import (
  list_tasks,
  load_env_cfg,
  load_rl_cfg,
  load_runner_cls,
)
from mjlab.tasks.terrain_conditioned import mdp as terrain_mdp
from mjlab.tasks.terrain_conditioned.rl import (
  TerrainActorModel,
  TerrainConditionedOnPolicyRunner,
  TerrainCriticModel,
  TerrainPPO,
)
from mjlab.terrains.heightfield_terrains import HfPerlinNoiseTerrainCfg
from mjlab.terrains.primitive_terrains import BoxPyramidStairsTerrainCfg

TASK_ID = "Mjlab-Go2-Terrain-Conditioned"


def test_task_registered() -> None:
  assert TASK_ID in list_tasks()


def test_rl_config_uses_terrain_conditioned_groups() -> None:
  cfg = load_rl_cfg(TASK_ID)

  assert isinstance(cfg, RslRlOnPolicyRunnerCfg)
  assert cfg.obs_groups == {"actor": ("actor",), "critic": ("actor", "critic")}
  assert (
    cfg.actor.class_name
    == "mjlab.tasks.terrain_conditioned.rl.models:TerrainActorModel"
  )
  assert (
    cfg.critic.class_name
    == "mjlab.tasks.terrain_conditioned.rl.models:TerrainCriticModel"
  )
  assert (
    cfg.algorithm.class_name
    == "mjlab.tasks.terrain_conditioned.rl.algorithm:TerrainPPO"
  )
  assert cfg.actor.cnn_cfg is not None
  assert cfg.critic.cnn_cfg is not None
  policy_cfg = cfg.actor.cnn_cfg["terrain_policy"]
  assert policy_cfg["temporal_encoder"] == "lstm"
  assert policy_cfg["temporal_arch"] == "shared_lstm_heads"
  assert policy_cfg["learning_stage"] == "auto"
  assert policy_cfg["context_conditioning"] == "history_only"
  assert policy_cfg["beta_dropout_prob"] == 0.25
  assert policy_cfg["use_obs_dyn_encoder_in_policy"]
  assert policy_cfg["privileged_context_initial_ratio"] == 1.0
  assert policy_cfg["privileged_context_schedule"]["start_update"] == 500
  assert policy_cfg["privileged_context_schedule"]["duration_updates"] == 700
  assert policy_cfg["privileged_context_schedule"]["final"] == 0.0
  assert policy_cfg["privileged_beta_initial_ratio"] == 1.0
  assert policy_cfg["privileged_beta_schedule"]["start_update"] == 500
  assert policy_cfg["privileged_beta_schedule"]["duration_updates"] == 700
  assert policy_cfg["privileged_beta_schedule"]["final"] == 0.0
  assert policy_cfg["policy_obs_dim"] == 392
  assert policy_cfg["dims"]["one_step_obs_dim"] == 49
  assert policy_cfg["dims"]["history_len"] == 8
  assert policy_cfg["dims"]["u_dyn_dim"] == 8
  assert policy_cfg["dims"]["u_ssl_dim"] == 8
  assert policy_cfg["dims"]["u_dim"] == 16
  assert policy_cfg["context_u_routing"] == "separated"
  assert policy_cfg["slices"]["policy_state"] == policy_cfg["slices"]["obs_u"]
  assert policy_cfg["critic_mode"] == "full_privileged"
  assert policy_cfg["residual_moe"]["enabled"]
  assert policy_cfg["residual_moe"]["base_input"] == "policy_state_command"
  assert policy_cfg["gate_temperature_schedule"]["initial"] == 2.0
  assert policy_cfg["loss_schedule"]["final_scales"]["gate"] == 0.1
  assert policy_cfg["loss_schedule"]["final_scales"]["gate_balance"] == 0.2
  assert policy_cfg["loss_schedule"]["final_scales"]["beta_hat"] == 1.0
  assert policy_cfg["loss_schedule"]["final_scales"]["height_recon"] == 1.0
  assert policy_cfg["loss_schedule"]["final_scales"]["contact_recon"] == 1.0
  assert policy_cfg["loss_weights"]["context_u_decorr"] == 1.0e-3
  assert policy_cfg["loss_weights"]["beta_consistency"] == 1.0e-3
  assert policy_cfg["loss_weights"]["beta_hat"] == 0.1
  assert policy_cfg["loss_weights"]["height_recon"] == 0.05
  assert policy_cfg["loss_weights"]["contact_recon"] == 0.05
  assert policy_cfg["height_map"]["enabled"]
  assert policy_cfg["height_map"]["rows"] == 11
  assert policy_cfg["height_map"]["cols"] == 17
  assert policy_cfg["height_map"]["input_scale"] == 5.0
  assert policy_cfg["contact_latent"]["enabled"]
  assert policy_cfg["contact_latent"]["raw_dim"] == 24
  assert policy_cfg["byol_aug"]["num_views"] == 4
  assert policy_cfg["byol_aug"]["weak_views"] == 2
  assert policy_cfg["byol_aug"]["strong_views"] == 2
  assert policy_cfg["byol_aug"]["strong_aug_start_update"] == 100
  assert policy_cfg["byol_aug"]["strong_aug_ramp_updates"] == 200
  assert policy_cfg["byol_aug"]["temporal_truncation"]
  assert policy_cfg["byol_aug"]["temporal_downsample"]
  assert policy_cfg["byol_aug"]["geometry_scaling"]
  assert policy_cfg["byol_relation"]["enabled"]
  assert policy_cfg["byol_relation"]["weight"] == 0.2
  assert policy_cfg["byol_relation"]["variance_weight"] == 0.02
  assert policy_cfg["dims"]["z1_dim"] == 0
  assert policy_cfg["dims"]["z3_dim"] == 24
  assert policy_cfg["dims"]["height_scan_dim"] == 187
  assert policy_cfg["dims"]["contact_raw_dim"] == 24
  assert policy_cfg["slices"]["height_scan"] == {"start": 48, "dim": 187}
  assert policy_cfg["slices"]["z2_target"] == {"start": 235, "dim": 8}
  assert policy_cfg["slices"]["z3_contact_bits"] == {"start": 243, "dim": 24}
  assert policy_cfg["slices"]["b_target"] == {"start": 267, "dim": 3}


def test_runner_class_registered() -> None:
  assert load_runner_cls(TASK_ID) is TerrainConditionedOnPolicyRunner


def test_env_config_observation_contract() -> None:
  cfg = load_env_cfg(TASK_ID)

  actor_obs = cfg.observations["actor"]
  critic_obs = cfg.observations["critic"]
  assert isinstance(actor_obs, ObservationGroupCfg)
  assert isinstance(critic_obs, ObservationGroupCfg)
  assert tuple(actor_obs.terms) == ("policy",)
  assert set(critic_obs.terms) == {
    "critic_base",
    "height_scan",
    "z2_target",
    "z3_target",
    "base_velocity_target",
  }
  assert actor_obs.terms["policy"].history_length == 8
  assert actor_obs.terms["policy"].flatten_history_dim
  assert actor_obs.enable_corruption
  assert not critic_obs.enable_corruption


def test_env_config_curriculum_and_randomization_contract() -> None:
  cfg = load_env_cfg(TASK_ID)
  assert cfg.scene.terrain is not None
  assert cfg.scene.terrain.max_init_terrain_level == 1
  terrain_generator = cfg.scene.terrain.terrain_generator
  assert terrain_generator is not None
  stairs_up = terrain_generator.sub_terrains["stairs_up"]
  stairs_down = terrain_generator.sub_terrains["stairs_down"]
  assert isinstance(stairs_up, BoxPyramidStairsTerrainCfg)
  assert isinstance(stairs_down, BoxPyramidStairsTerrainCfg)
  assert stairs_up.platform_width == 3.0
  assert stairs_down.platform_width == 3.0
  rough_terrain = terrain_generator.sub_terrains["rough"]
  assert isinstance(rough_terrain, HfPerlinNoiseTerrainCfg)
  assert rough_terrain.height_range == (0.06, 0.40)
  assert rough_terrain.octaves == 5
  assert rough_terrain.persistence == 0.5
  assert rough_terrain.scale == 2.5

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, terrain_mdp.TerrainAwareVelocityCommandCfg)
  assert twist_cmd.flat_ranges.lin_vel_x[1] > twist_cmd.nonflat_ranges.lin_vel_x[1]
  assert twist_cmd.flat_ranges.lin_vel_y[1] > twist_cmd.nonflat_ranges.lin_vel_y[1]
  assert twist_cmd.flat_ranges.ang_vel_z[1] > twist_cmd.nonflat_ranges.ang_vel_z[1]

  assert cfg.curriculum["terrain_levels"].func is terrain_mdp.terrain_levels_conditioned
  assert cfg.curriculum["command_vel"].func is terrain_mdp.terrain_conditioned_commands
  assert (
    cfg.curriculum["flat_wrench_disturbance"].func
    is terrain_mdp.flat_wrench_disturbance
  )

  velocity_stages = cfg.curriculum["command_vel"].params["velocity_stages"]
  assert isinstance(velocity_stages[-1], terrain_mdp.VelocityRangeStage)
  assert [stage.step for stage in velocity_stages] == [0, 300 * 24, 900 * 24]
  assert velocity_stages[-1].flat_lin_vel_x[1] > 2.0
  assert velocity_stages[-1].nonflat_lin_vel_x[1] < 1.5

  wrench_stages = cfg.curriculum["flat_wrench_disturbance"].params["wrench_stages"]
  assert isinstance(wrench_stages[-1], terrain_mdp.WrenchStage)
  assert [stage.step for stage in wrench_stages] == [0, 300 * 24, 900 * 24]
  assert wrench_stages[0].force_range == (0.0, 0.0)
  assert wrench_stages[-1].force_range == (-16.0, 16.0)
  assert wrench_stages[-1].torque_range == (-1.6, 1.6)

  assert "push_robot" not in cfg.events
  flat_wrench = cfg.events["flat_wrench_disturbance"]
  assert flat_wrench.mode == "step"
  assert flat_wrench.func is terrain_mdp.flat_terrain_body_impulse
  assert flat_wrench.params["terrain_name"] == "flat"
  assert flat_wrench.params["force_range"] == (0.0, 0.0)
  assert flat_wrench.params["body_point_offset"] == (0.0, 0.0, 0.08)
  event_names = list(cfg.events)
  assert event_names.index("base_inertia") < event_names.index("base_com")

  for event_name in (
    "base_inertia",
    "joint_damping",
    "joint_armature",
    "joint_friction",
    "motor_pd_gains",
    "encoder_bias",
    "base_com",
    "foot_friction_slide",
    "foot_friction_spin",
    "foot_friction_roll",
  ):
    assert cfg.events[event_name].mode == "startup"

  play_cfg = load_env_cfg(TASK_ID, play=True)
  assert play_cfg.curriculum == {}
  assert "flat_wrench_disturbance" not in play_cfg.events
  assert "randomize_terrain" in play_cfg.events


def test_env_runtime_observation_shapes() -> None:
  cfg = load_env_cfg(TASK_ID)
  cfg.scene.num_envs = 1

  env = ManagerBasedRlEnv(cfg, device="cpu")
  try:
    assert env.observation_manager.group_obs_dim["actor"] == (392,)
    assert env.observation_manager.group_obs_dim["critic"] == (270,)
    obs, reward, terminated, time_outs, _ = env.step(
      torch.zeros(1, env.action_manager.total_action_dim)
    )
    actor_obs = obs["actor"]
    critic_obs = obs["critic"]
    assert isinstance(actor_obs, torch.Tensor)
    assert isinstance(critic_obs, torch.Tensor)
    assert actor_obs.shape == (1, 392)
    assert critic_obs.shape == (1, 270)
    assert reward.shape == (1,)
    assert terminated.shape == (1,)
    assert time_outs.shape == (1,)
  finally:
    env.close()


def test_terrain_conditioned_models_match_observation_contract() -> None:
  cfg = load_rl_cfg(TASK_ID)
  assert isinstance(cfg, RslRlOnPolicyRunnerCfg)
  assert cfg.actor.distribution_cfg is not None

  obs = TensorDict(
    {
      "actor": torch.zeros(2, 392),
      "critic": torch.zeros(2, 270),
    },
    batch_size=[2],
  )
  obs_groups = {group: list(names) for group, names in cfg.obs_groups.items()}
  actor = TerrainActorModel(
    obs=obs,
    obs_groups=obs_groups,
    obs_set="actor",
    output_dim=12,
    hidden_dims=cfg.actor.hidden_dims,
    activation=cfg.actor.activation,
    obs_normalization=cfg.actor.obs_normalization,
    distribution_cfg=dict(cfg.actor.distribution_cfg),
    cnn_cfg=cfg.actor.cnn_cfg,
  )
  critic = TerrainCriticModel(
    obs=obs,
    obs_groups=obs_groups,
    obs_set="critic",
    output_dim=1,
    hidden_dims=cfg.critic.hidden_dims,
    activation=cfg.critic.activation,
    obs_normalization=cfg.critic.obs_normalization,
    cnn_cfg=cfg.critic.cnn_cfg,
  )

  assert actor(obs).shape == (2, 12)
  assert critic(obs).shape == (2, 1)
  assert critic.input_dim == 662
  assert critic.critic_mode == "full_privileged"
  onnx_actor = actor.as_onnx(verbose=False)
  onnx_backbone = cast(torch.nn.Module, onnx_actor.backbone)
  assert not onnx_backbone.training
  assert onnx_actor(torch.zeros(1, 392)).shape == (1, 12)
  assert onnx_actor.forward_estimated_beta(torch.zeros(1, 392)).shape == (1, 12)
  assert onnx_actor.forward_observed_beta(torch.zeros(1, 392)).shape == (1, 12)
  assert onnx_actor.beta_hat_prob(torch.zeros(1, 392)).shape == (1, 4)

  assert actor.terrain_backbone.context_u_routing == "separated"
  assert actor.terrain_backbone.temporal_arch == "shared_lstm_heads"
  assert actor.terrain_backbone.context_conditioning == "history_only"
  assert actor.terrain_backbone.beta_dropout_prob == 0.25
  assert actor.terrain_backbone.privileged_context_ratio == 1.0
  assert actor.terrain_backbone.privileged_beta_ratio == 1.0
  assert actor.terrain_backbone.use_obs_dyn_encoder_in_policy
  assert actor.terrain_backbone.base_input_mode == "policy_state_command"
  assert actor.terrain_backbone.expert_input_dim == 128
  assert actor.terrain_backbone.film_condition_dim == 27
  assert isinstance(actor.terrain_backbone.shared_lstm, torch.nn.LSTM)
  assert actor.terrain_backbone.shared_lstm.input_size == 42
  assert actor.terrain_backbone.shared_lstm.hidden_size == 128
  assert actor.terrain_backbone.height_map_rows == 11
  assert actor.terrain_backbone.height_map_cols == 17
  assert actor.terrain_backbone.dims.height_scan_dim == 187
  assert actor.terrain_backbone.dims.z1_dim == 0
  assert actor.terrain_backbone.dims.z3_dim == 24
  assert actor.terrain_backbone.dims.contact_raw_dim == 24
  assert actor.terrain_backbone.byol_num_views == 4
  assert actor.terrain_backbone.byol_weak_views == 2
  assert actor.terrain_backbone.byol_strong_views == 2
  assert actor.terrain_backbone.byol_relation_enabled
  assert actor.terrain_backbone.byol_relation_weight == 0.2
  assert actor.terrain_backbone.byol_variance_weight == 0.02
  assert hasattr(actor.terrain_backbone, "height_map_encoder")
  assert hasattr(actor.terrain_backbone, "height_map_decoder")
  assert hasattr(actor.terrain_backbone, "z3_contact_encoder")
  assert hasattr(actor.terrain_backbone, "z3_contact_decoder")
  assert not hasattr(actor.terrain_backbone, "explicit_estimator_lstm")
  assert not hasattr(actor.terrain_backbone, "u_lstm")
  assert hasattr(actor.terrain_backbone, "target_shared_lstm")
  assert hasattr(actor.terrain_backbone, "u_dyn_adapter")
  assert hasattr(actor.terrain_backbone, "u_ssl_adapter")
  assert hasattr(actor.terrain_backbone, "target_u_ssl_adapter")
  assert hasattr(actor.terrain_backbone, "unknown_beta_embedding")
  assert hasattr(actor.terrain_backbone, "next_predictor")
  assert hasattr(actor.terrain_backbone, "beta_hat_head")
  assert actor.terrain_backbone.forward_estimated_beta(torch.zeros(2, 392)).shape == (
    2,
    12,
  )
  assert actor.terrain_backbone.forward_observed_beta(torch.zeros(2, 392)).shape == (
    2,
    12,
  )
  assert actor.terrain_backbone.beta_hat_prob(torch.zeros(2, 392)).shape == (2, 4)

  probe_obs = TensorDict(
    {
      "actor": torch.zeros(2, 392),
      "critic": torch.zeros(2, 270),
    },
    batch_size=[2],
  )
  current_offset = 7 * 49
  probe_actor = torch.as_tensor(probe_obs["actor"])
  probe_actor[0, current_offset + 6 : current_offset + 9] = torch.tensor(
    [1.0, 0.0, 0.0]
  )
  probe_actor[1, current_offset + 6 : current_offset + 9] = torch.tensor(
    [-1.0, 0.5, 0.0]
  )
  probe_actor[0, current_offset + 9] = 1.0
  probe_actor[1, current_offset + 11] = 1.0
  probe_aux = actor.auxiliary_outputs(probe_obs)
  for key in ("z2_hat", "z3_hat", "b_hat"):
    assert torch.allclose(probe_aux[key][0], probe_aux[key][1])

  aux_outputs = actor.auxiliary_outputs(obs)
  assert aux_outputs["estimator"].shape == (2, 32)
  assert aux_outputs["z1_hat"].shape == (2, 0)
  assert aux_outputs["z2_hat"].shape == (2, 8)
  assert aux_outputs["z3_hat"].shape == (2, 24)
  assert aux_outputs["b_hat"].shape == (2, 3)
  assert aux_outputs["u_dyn"].shape == (2, 8)
  assert aux_outputs["u_ssl"].shape == (2, 8)
  assert aux_outputs["u"].shape == (2, 16)
  assert aux_outputs["context_features"].shape == (2, 128)
  assert aux_outputs["u_dyn_features"].shape == (2, 64)
  assert aux_outputs["u_ssl_features"].shape == (2, 64)
  assert aux_outputs["obs_dyn"].shape == (2, 32)
  assert aux_outputs["context"].shape == (2, 35)
  assert aux_outputs["policy_context"].shape == (2, 35)
  assert aux_outputs["height_map_z2_target"].shape == (2, 8)
  assert aux_outputs["height_map_recon"].shape == (2, 187)
  assert aux_outputs["height_scan_target"].shape == (2, 187)
  assert aux_outputs["z3_contact_target"].shape == (2, 24)
  assert aux_outputs["z3_contact_logits"].shape == (2, 24)
  assert aux_outputs["z3_contact_bits"].shape == (2, 24)
  assert aux_outputs["privileged_context_ratio"].shape == ()
  assert aux_outputs["privileged_beta_ratio"].shape == ()
  assert aux_outputs["privileged_context_available"].shape == ()
  assert aux_outputs["teacher_context_error"].shape == ()
  assert aux_outputs["beta_hat_logits"].shape == (2, 4)
  assert aux_outputs["beta_hat_prob"].shape == (2, 4)
  assert aux_outputs["beta_hat_id"].shape == (2,)
  assert aux_outputs["beta_hat_confidence"].shape == (2,)
  assert aux_outputs["gate_logits"].shape == (2, 3)
  assert aux_outputs["gate"].shape == (2, 3)
  assert aux_outputs["base_mean"].shape == (2, 12)
  assert aux_outputs["residual_mean"].shape == (2, 12)

  teacher_obs = obs.clone()
  teacher_critic = torch.as_tensor(teacher_obs["critic"])
  teacher_critic[:, 48:235] = torch.linspace(-5.0, 5.0, 187).repeat(2, 1)
  teacher_critic[:, 243:267] = torch.tensor(
    [
      1.0,
      0.0,
      1.0,
      0.0,
      0.0,
      1.0,
      0.0,
      1.0,
      1.0,
      1.0,
      0.0,
      0.0,
      0.0,
      0.0,
      1.0,
      0.0,
      1.0,
      0.0,
      1.0,
      0.0,
      1.0,
      1.0,
      1.0,
      0.0,
    ]
  )
  teacher_critic[:, 267:270] = 1.0
  actor.set_privileged_context_ratio(1.0)
  teacher_aux = actor.auxiliary_outputs(teacher_obs)
  assert torch.allclose(
    teacher_aux["policy_context"][:, :8],
    teacher_aux["height_map_z2_target"],
  )
  assert torch.allclose(
    teacher_aux["policy_context"][:, 8:32],
    teacher_aux["z3_contact_target"],
  )
  assert torch.allclose(teacher_aux["policy_context"][:, 32:], torch.ones(2, 3))
  assert not torch.allclose(teacher_aux["policy_context"][:, :8], torch.ones(2, 8))
  teacher_action = actor(teacher_obs)
  actor.set_privileged_context_ratio(0.0)
  student_aux = actor.auxiliary_outputs(teacher_obs)
  assert torch.allclose(student_aux["policy_context"], student_aux["context"])
  student_action = actor(teacher_obs)
  assert not torch.allclose(teacher_action, student_action)
  actor.set_privileged_context_ratio(1.0)

  actor_tensor = torch.as_tensor(obs["actor"])
  critic_tensor = torch.as_tensor(obs["critic"])
  loss, metrics = actor.auxiliary_losses(
    obs_flat=actor_tensor,
    next_obs_flat=actor_tensor + 0.01,
    critic_obs_flat=critic_tensor,
    actions_flat=torch.zeros(2, 12),
  )
  assert loss.shape == ()
  assert torch.isfinite(loss)
  assert "aux/weighted" in metrics
  assert "aux/gate_beta_balance" in metrics
  assert "aux/context_u_decorr" in metrics
  assert "aux/beta_consistency" in metrics
  assert "aux/beta_hat" in metrics
  assert "aux/height_recon" in metrics
  assert "aux/contact_recon" in metrics
  assert "aux/byol_pair" in metrics
  assert "aux/byol_relation" in metrics
  assert "aux/byol_variance" in metrics
  assert "aux_scale/gate_balance" in metrics
  assert "aux_scale/beta_consistency" in metrics
  assert "aux_scale/beta_hat" in metrics
  assert "aux_scale/height_recon" in metrics
  assert "aux_scale/contact_recon" in metrics
  assert "aux_scale/gate" in metrics
  assert "terrain/gate_entropy" in metrics
  assert "terrain/gate_dead_expert_count" in metrics
  assert "terrain/gate_beta_mi" in metrics
  assert "terrain/gate_effective_experts" in metrics
  assert "terrain/gate_specialization_score" in metrics
  assert "terrain/context_u_corr_abs" in metrics
  assert "terrain/u_dyn_ssl_corr_abs" in metrics
  assert "terrain/beta_dropout_prob" in metrics
  assert "terrain/beta_hat_acc" in metrics
  assert "terrain/beta_hat_confidence" in metrics
  assert "terrain/beta_hat_entropy" in metrics
  assert "terrain/privileged_context_ratio" in metrics
  assert "terrain/privileged_beta_ratio" in metrics
  assert "terrain/privileged_context_available" in metrics
  assert "terrain/teacher_context_mse" in metrics
  assert "terrain/height_recon_mse" in metrics
  assert "terrain/height_map_z2_target_norm" in metrics
  assert "terrain/height_map_recon_abs" in metrics
  assert "terrain/height_scan_target_abs" in metrics
  assert "terrain/contact_recon_bce" in metrics
  assert "terrain/contact_z3_target_norm" in metrics
  assert "terrain/contact_bit_rate" in metrics
  assert "terrain/contact_recon_prob" in metrics
  assert "terrain/byol_num_views" in metrics
  assert "terrain/byol_strong_aug_ratio" in metrics
  assert "terrain/byol_relation_weight" in metrics
  assert "terrain/policy_context_norm" in metrics
  assert "terrain/base_action_norm" in metrics
  assert "terrain/residual_action_norm" in metrics
  assert "terrain/beta_0_expert_0_mean" in metrics
  assert metrics["terrain/byol_num_views"].item() == 4.0
  assert metrics["terrain/byol_strong_aug_ratio"].item() == 0.0
  actor.set_update_count(250)
  _, ramp_metrics = actor.auxiliary_losses(
    obs_flat=actor_tensor,
    next_obs_flat=actor_tensor + 0.01,
    critic_obs_flat=critic_tensor,
    actions_flat=torch.zeros(2, 12),
  )
  assert ramp_metrics["terrain/byol_strong_aug_ratio"].item() == 0.75


def test_terrain_ppo_caches_next_observations_and_updates_aux() -> None:
  cfg = load_rl_cfg(TASK_ID)
  assert isinstance(cfg, RslRlOnPolicyRunnerCfg)
  assert cfg.actor.distribution_cfg is not None

  obs = TensorDict(
    {
      "actor": torch.zeros(2, 392),
      "critic": torch.zeros(2, 270),
    },
    batch_size=[2],
  )
  obs_groups = {group: list(names) for group, names in cfg.obs_groups.items()}
  actor = TerrainActorModel(
    obs=obs,
    obs_groups=obs_groups,
    obs_set="actor",
    output_dim=12,
    hidden_dims=(32, 32),
    activation=cfg.actor.activation,
    obs_normalization=cfg.actor.obs_normalization,
    distribution_cfg=dict(cfg.actor.distribution_cfg),
    cnn_cfg=cfg.actor.cnn_cfg,
  )
  critic = TerrainCriticModel(
    obs=obs,
    obs_groups=obs_groups,
    obs_set="critic",
    output_dim=1,
    hidden_dims=(32, 32),
    activation=cfg.critic.activation,
    obs_normalization=cfg.critic.obs_normalization,
    cnn_cfg=cfg.critic.cnn_cfg,
  )

  from rsl_rl.storage import RolloutStorage

  storage = RolloutStorage("rl", 2, 2, obs, [12], "cpu")
  alg = TerrainPPO(
    actor,
    critic,
    storage,
    num_learning_epochs=1,
    num_mini_batches=1,
    schedule="fixed",
    desired_kl=None,
    learning_rate=1.0e-4,
    device="cpu",
  )

  current_obs = obs.clone()
  for step in range(2):
    alg.act(current_obs)
    next_obs = TensorDict(
      {
        "actor": torch.full((2, 392), float(step + 1)),
        "critic": torch.full((2, 270), float(step + 1)),
      },
      batch_size=[2],
    )
    alg.process_env_step(
      next_obs,
      rewards=torch.ones(2),
      dones=torch.zeros(2, dtype=torch.bool),
      extras={},
    )
    current_obs = next_obs

  assert alg.next_observations is not None
  cached_actor = torch.as_tensor(alg.next_observations["actor"])
  assert torch.equal(cached_actor[0], torch.ones(2, 392))

  alg.compute_returns(current_obs)
  before = next(actor.terrain_backbone.target_shared_lstm.parameters()).detach().clone()
  metrics = alg.update()
  after = next(actor.terrain_backbone.target_shared_lstm.parameters()).detach()

  assert "terrain/aux_loss" in metrics
  assert "aux/byol" in metrics
  assert "aux/context_u_decorr" in metrics
  assert "aux/beta_consistency" in metrics
  assert "aux/beta_hat" in metrics
  assert "aux/height_recon" in metrics
  assert "aux/contact_recon" in metrics
  assert "aux/byol_pair" in metrics
  assert "aux/byol_relation" in metrics
  assert "aux/byol_variance" in metrics
  assert metrics["schedule/gate_temperature"] == 2.0
  assert metrics["schedule/residual_scale"] == 0.1
  assert metrics["schedule/privileged_context_ratio"] == 1.0
  assert metrics["schedule/privileged_beta_ratio"] == 1.0
  assert metrics["schedule/learning_phase"] == 0.0
  assert "aux/gate_beta_balance" in metrics
  assert "terrain/est_z2_mse" in metrics
  assert "terrain/beta_0_frac" in metrics
  assert "terrain/gate_expert_0_mean" in metrics
  assert "learning_rate" in metrics
  assert "aux/weighted" not in metrics
  assert "aux_scale/gate" not in metrics
  assert "terrain/u_norm" not in metrics
  assert "terrain/height_map_recon_abs" not in metrics
  assert "terrain/beta_0_expert_0_mean" not in metrics
  saved = alg.save()
  assert saved["terrain_state"]["update_count"] == alg.update_count
  assert saved["terrain_state"]["learning_stage"] == "auto"
  assert actor.terrain_backbone.current_update_count == 0
  assert not torch.equal(before, after)
  assert alg.next_observations is None


def test_terrain_learning_stage_modes_and_checkpoint_categories(
  tmp_path: Path,
) -> None:
  cfg = load_rl_cfg(TASK_ID)
  assert isinstance(cfg, RslRlOnPolicyRunnerCfg)
  assert cfg.actor.distribution_cfg is not None

  obs = TensorDict(
    {
      "actor": torch.zeros(2, 392),
      "critic": torch.zeros(2, 270),
    },
    batch_size=[2],
  )
  obs_groups = {group: list(names) for group, names in cfg.obs_groups.items()}

  def make_alg(stage: str) -> TerrainPPO:
    assert cfg.actor.cnn_cfg is not None
    policy_cfg = dict(cfg.actor.cnn_cfg["terrain_policy"])
    policy_cfg["learning_stage"] = stage
    actor = TerrainActorModel(
      obs=obs,
      obs_groups=obs_groups,
      obs_set="actor",
      output_dim=12,
      hidden_dims=(32, 32),
      activation=cfg.actor.activation,
      obs_normalization=cfg.actor.obs_normalization,
      distribution_cfg=dict(cast(dict[str, Any], cfg.actor.distribution_cfg)),
      terrain_policy=policy_cfg,
    )
    critic = TerrainCriticModel(
      obs=obs,
      obs_groups=obs_groups,
      obs_set="critic",
      output_dim=1,
      hidden_dims=(32, 32),
      activation=cfg.critic.activation,
      obs_normalization=cfg.critic.obs_normalization,
      cnn_cfg=cfg.critic.cnn_cfg,
    )
    from rsl_rl.storage import RolloutStorage

    storage = RolloutStorage("rl", 2, 2, obs, [12], "cpu")
    return TerrainPPO(
      actor,
      critic,
      storage,
      terrain_policy=policy_cfg,
      num_learning_epochs=1,
      num_mini_batches=1,
      schedule="fixed",
      desired_kl=None,
      learning_rate=1.0e-4,
      device="cpu",
    )

  privileged_alg = make_alg("privileged")
  privileged_metrics = privileged_alg._apply_policy_schedules(
    cast(TerrainActorModel, privileged_alg.actor)
  )
  assert privileged_metrics["schedule/privileged_context_ratio"] == 1.0
  assert privileged_metrics["schedule/privileged_beta_ratio"] == 1.0
  assert privileged_alg.checkpoint_phase() == "privileged"

  student_alg = make_alg("student")
  student_metrics = student_alg._apply_policy_schedules(
    cast(TerrainActorModel, student_alg.actor)
  )
  assert student_metrics["schedule/privileged_context_ratio"] == 0.0
  assert student_metrics["schedule/privileged_beta_ratio"] == 0.0
  assert student_alg.checkpoint_phase() == "student"

  annealing_alg = make_alg("annealing")
  annealing_alg.update_count = 350
  annealing_metrics = annealing_alg._apply_policy_schedules(
    cast(TerrainActorModel, annealing_alg.actor)
  )
  assert annealing_metrics["schedule/learning_phase"] == 1.0
  assert annealing_alg.checkpoint_phase() == "annealing"
  assert 0.0 < annealing_metrics["schedule/privileged_context_ratio"] < 1.0
  assert 0.0 < annealing_metrics["schedule/privileged_beta_ratio"] < 1.0

  runner = TerrainConditionedOnPolicyRunner.__new__(TerrainConditionedOnPolicyRunner)
  runner_any = cast(Any, runner)
  runner_any.alg = student_alg
  runner_any.current_learning_iteration = 3
  dummy_unwrapped = type("DummyUnwrappedEnv", (), {"common_step_counter": 0})()
  runner_any.env = type("DummyEnvWrapper", (), {"unwrapped": dummy_unwrapped})()
  runner_any.cfg = {"upload_model": False}
  runner_any.logger = type(
    "DummyLogger",
    (),
    {"save_model": lambda self, path, iteration: None},
  )()

  checkpoint = tmp_path / "model_3.pt"
  runner.save(str(checkpoint))
  assert checkpoint.exists()
  assert (tmp_path / "student" / "model_3.pt").exists()
  transfer_checkpoint = tmp_path / "transfer_model_3.pt"
  phase_transfer_checkpoint = tmp_path / "student" / "transfer_model_3.pt"
  assert transfer_checkpoint.exists()
  assert phase_transfer_checkpoint.exists()
  transfer = torch.load(transfer_checkpoint, weights_only=False)
  assert transfer["format"] == "mjlab_terrain_transfer_v1"
  assert transfer["phase"] == "student"
  assert "backbone" in transfer
  assert "representation" in transfer
  assert "policy_head" in transfer
  assert "obs_norm" in transfer
  assert "height_map_encoder" in transfer["representation"]
  assert "height_map_decoder" in transfer["representation"]
  assert "z3_contact_encoder" in transfer["representation"]
  assert "z3_contact_decoder" in transfer["representation"]
  assert transfer["config"]["num_experts"] == 3
