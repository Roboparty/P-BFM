"""Validated training metadata for the two supported robots."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from pbfm.robots.mujoco_parser import load_robot_spec
from pbfm.robots.robot_spec import RobotSpec
from pbfm.utils.resource_paths import CONFIG_ROOT, resolve_resource_path


def _resolve_path(raw_path: str | Path, *, base_dir: Path) -> Path:
    return resolve_resource_path(raw_path, base_dir=base_dir)


def _required_mapping(config: dict[str, Any], key: str, *, context: str) -> dict[str, Any]:
    value = config.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{context} requires mapping field '{key}'")
    return dict(value)


def _required_float(config: dict[str, Any], key: str, *, context: str) -> float:
    if key not in config:
        raise ValueError(f"{context} requires field '{key}'")
    try:
        return float(config[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}.{key} must be numeric, got {config[key]!r}") from exc


def _required_float_list(config: dict[str, Any], key: str, *, length: int, context: str) -> list[float]:
    value = config.get(key)
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{context}.{key} must be a list with length {length}")
    return [float(item) for item in value]


def _required_name_list(config: dict[str, Any], key: str, *, context: str) -> list[str]:
    value = config.get(key)
    if not isinstance(value, list):
        raise ValueError(f"{context}.{key} must be a list")
    return [str(item) for item in value]


@dataclass(frozen=True)
class RobotTrainingSpec:
    config_path: Path
    robot: RobotSpec
    hydra_robot: str
    hydra_overrides: list[str]
    action_scale: float | dict[str, float]
    action_clip_value: float
    normalize_action_to: float
    init_state: dict[str, list[float]]
    default_joint_angles: dict[str, float]
    stiffness: dict[str, float]
    damping: dict[str, float]
    effort_limits: list[float]
    velocity_limits: list[float]
    effort_limit_scale: float
    actuator: dict[str, Any]
    contact_bodies: list[str]
    undesired_contact_bodies: list[str]
    torso_name: str
    left_ankle_dof_names: list[str]
    right_ankle_dof_names: list[str]
    robot_options: dict[str, Any] = field(default_factory=dict)

    def to_env_dict(self) -> dict[str, Any]:
        robot = self.robot
        return {
            "config_path": str(self.config_path),
            "robot": {
                "name": robot.name,
                "xml_path": robot.xml_path,
                "base_body": robot.base_body,
                "control_joint_names": list(robot.control_joint_names),
                "body_names": list(robot.body_names),
                "key_bodies": list(robot.key_bodies),
                "feet": list(robot.feet),
                "hands": list(robot.hands),
                "joint_ranges": dict(robot.joint_ranges),
            },
            "action_scale": dict(self.action_scale) if isinstance(self.action_scale, dict) else float(self.action_scale),
            "action_clip_value": self.action_clip_value,
            "normalize_action_to": self.normalize_action_to,
            "init_state": self.init_state,
            "default_joint_angles": dict(self.default_joint_angles),
            "stiffness": dict(self.stiffness),
            "damping": dict(self.damping),
            "effort_limits": list(self.effort_limits),
            "velocity_limits": list(self.velocity_limits),
            "effort_limit_scale": self.effort_limit_scale,
            "actuator": dict(self.actuator),
            "contact_bodies": list(self.contact_bodies),
            "undesired_contact_bodies": list(self.undesired_contact_bodies),
            "torso_name": self.torso_name,
            "left_ankle_dof_names": list(self.left_ankle_dof_names),
            "right_ankle_dof_names": list(self.right_ankle_dof_names),
            **self.robot_options,
        }


def validate_robot(name: str, control_joint_names: list[str] | None = None) -> None:
    if name not in {"g1_29dof", "rp1_24dof"}:
        raise ValueError(f"Supported robots are G1 (g1_29dof) and RP1 (rp1_24dof); got {name!r}")
    if control_joint_names is not None:
        curated = OmegaConf.load(CONFIG_ROOT / f"robots/{name}.yaml")
        expected = list(curated.training.init_state.default_joint_angles)
        if list(control_joint_names) != expected:
            raise ValueError(f"{name} control joint order must match configs/robots/{name}.yaml")


def resolve_robot_config_path(raw_path: str | Path, *, base_dir: str | Path | None = None) -> Path:
    base = Path(base_dir).expanduser().resolve() if base_dir is not None else Path.cwd()
    path = _resolve_path(raw_path, base_dir=base)
    if not path.exists():
        raise FileNotFoundError(f"Robot config does not exist: {path}")
    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(config, dict):
        raise ValueError(f"Robot config must be a mapping: {path}")
    validate_robot(config.get("name"))
    return path


def load_robot_training_spec(config_path: str | Path, *, saved: dict[str, Any] | None = None) -> RobotTrainingSpec:
    path = resolve_robot_config_path(config_path)
    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(config, dict):
        raise ValueError(f"Robot config must be a mapping: {path}")

    if saved:
        stored_robot = _required_mapping(saved, "robot", context="checkpoint.robot_training")
        validate_robot(stored_robot["name"], stored_robot["control_joint_names"])
        if config["name"] != stored_robot["name"]:
            raise ValueError("Robot config does not match checkpoint robot")
        xml_path = _resolve_path(stored_robot["xml_path"], base_dir=path.parent)
        # YAML can relocate assets, but must not replace checkpoint calibration.
        config = {**config, **stored_robot,
                  "xml_path": str(xml_path) if xml_path.exists() else config["xml_path"],
                  "control_joints": list(stored_robot["control_joint_names"]),
                  "default_dof_pos": saved.get("default_joint_angles", {})}
        try:
            config["training"] = {
                "hydra_robot": config["training"]["hydra_robot"],
                "control": {key: saved[key] for key in (
                    "action_scale", "action_clip_value", "normalize_action_to", "stiffness", "damping",
                    "effort_limit_scale")},
                "init_state": {**saved["init_state"], "default_joint_angles": saved["default_joint_angles"]},
                "actuator": saved["actuator"],
                "semantics": {key: saved[key] for key in (
                    "contact_bodies", "undesired_contact_bodies", "torso_name",
                    "left_ankle_dof_names", "right_ankle_dof_names")},
                **{key: saved[key] for key in ("camera", "foot_geometry", "aux_rewards_scaling", "depth_profile", "agent_overrides") if key in saved},
            }
            config["training"]["control"].update(
                effort_limit=saved["effort_limits"], velocity_limit=saved["velocity_limits"])
            if "action_rescale" in saved:
                config["training"]["control"]["action_rescale"] = saved["action_rescale"]
        except KeyError as exc:
            raise ValueError(f"Incomplete checkpoint robot calibration: missing {exc.args[0]}") from exc

    robot = load_robot_spec(path, config=config)
    validate_robot(robot.name, robot.control_joint_names)
    if saved:
        if robot.body_names != stored_robot["body_names"] or robot.joint_ranges != stored_robot["joint_ranges"]:
            raise ValueError("Robot XML body layout/joint limits do not match checkpoint calibration")
    training = config.get("training")
    if not isinstance(training, dict):
        raise ValueError(
            f"Robot config {path} is missing required 'training' section for UFO training. "
            "Use the curated configs/robots/g1_29dof.yaml training configuration."
        )
    training = dict(training)
    if "hydra_robot" not in training:
        raise ValueError("training requires field 'hydra_robot'")
    control = _required_mapping(training, "control", context="training")
    init_state = _required_mapping(training, "init_state", context="training")
    actuator = _required_mapping(training, "actuator", context="training")

    control_joints = list(robot.control_joint_names)
    joint_count = len(control_joints)
    default_joint_angles_raw = _required_mapping(init_state, "default_joint_angles", context="training.init_state")
    missing_default = [joint for joint in control_joints if joint not in default_joint_angles_raw]
    if missing_default:
        raise ValueError(f"training.init_state.default_joint_angles is missing joints: {missing_default}")

    stiffness = {str(k): float(v) for k, v in _required_mapping(control, "stiffness", context="training.control").items()}
    damping = {str(k): float(v) for k, v in _required_mapping(control, "damping", context="training.control").items()}

    effort_limits = _required_float_list(control, "effort_limit", length=joint_count, context="training.control")
    velocity_limits = _required_float_list(control, "velocity_limit", length=joint_count, context="training.control")

    actuator_source = str(actuator.get("source", ""))
    motor_model = str(actuator.get("model", "dc"))
    if motor_model not in {"dc", "rp1_torque_speed"}:
        raise ValueError(f"Unsupported actuator model: {motor_model}")
    if robot.name == "rp1_24dof" and (actuator_source != "yaml" or motor_model != "rp1_torque_speed"):
        raise ValueError("RP1 requires its YAML torque-speed motor calibration")
    if actuator_source not in {"g1_mode15", "g1-mode_15", "yaml"}:
        raise ValueError("training.actuator.source must be one of: g1_mode15, g1-mode_15, yaml")
    if actuator_source == "yaml":
        joints = actuator.get("joints")
        if not isinstance(joints, dict):
            raise ValueError("training.actuator.source=yaml requires training.actuator.joints")
        for joint in control_joints:
            params = joints.get(joint)
            if not isinstance(params, dict):
                raise ValueError(f"training.actuator.joints is missing parameters for joint {joint!r}")
            for key in ("effort_limit", "velocity_limit", "armature", "friction"):
                if key not in params:
                    raise ValueError(f"training.actuator.joints.{joint} is missing '{key}'")
                float(params[key])
            if motor_model == "rp1_torque_speed":
                speed = _required_float(params, "velocity_limit", context=joint)
                keep = _required_float(params, "keep_velocity", context=joint)
                if not (math.isfinite(speed) and 0 <= keep < speed):
                    raise ValueError(f"{joint}: require 0 <= keep_velocity < velocity_limit")
                for key in ("effort_limit", "armature", "friction", "viscous_friction"):
                    value = _required_float(params, key, context=joint)
                    if not math.isfinite(value) or value < 0 or (key == "effort_limit" and value == 0):
                        raise ValueError(f"Invalid {joint}.{key}: {value}")

    semantic = dict(training.get("semantics") or {})
    contact_bodies = _required_name_list(semantic, "contact_bodies", context="training.semantics")
    undesired_contact_bodies = [str(item) for item in semantic.get("undesired_contact_bodies", [])]
    torso_name = str(semantic.get("torso_name") or robot.base_body)
    left_ankle_dof_names = [str(item) for item in semantic.get("left_ankle_dof_names", [])]
    right_ankle_dof_names = [str(item) for item in semantic.get("right_ankle_dof_names", [])]
    if "aux_rewards_scaling" in training:
        weights = _required_mapping(training, "aux_rewards_scaling", context="training")
        if not weights or any(not math.isfinite(float(w)) or float(w) > 0 for w in weights.values()):
            raise ValueError("training.aux_rewards_scaling requires finite nonpositive penalty weights")

    raw_action_scale = control.get("action_scale")
    if isinstance(raw_action_scale, dict):
        action_scale_map = {str(k): float(v) for k, v in raw_action_scale.items()}
        missing_scale = [joint for joint in control_joints if joint not in action_scale_map]
        extra_scale = [joint for joint in action_scale_map if joint not in set(control_joints)]
        if missing_scale or extra_scale:
            raise ValueError(
                f"training.control.action_scale mapping must match control_joints exactly: "
                f"missing={missing_scale}, extra={extra_scale}"
            )
        for joint, val in action_scale_map.items():
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"training.control.action_scale[{joint!r}] must be finite and > 0, got {val}")
        parsed_action_scale: float | dict[str, float] = {joint: action_scale_map[joint] for joint in control_joints}
    else:
        scalar_scale = _required_float(control, "action_scale", context="training.control")
        if not math.isfinite(scalar_scale) or scalar_scale <= 0.0:
            raise ValueError(f"training.control.action_scale must be finite and > 0, got {scalar_scale}")
        parsed_action_scale = scalar_scale

    if "agent_overrides" in training:
        agent_overrides = _required_mapping(training, "agent_overrides", context="training")
        allowed_agent_override_keys = {
            "lr_discriminator",
            "aux_critic_huber_delta",
            "aux_reward_normalizer_freeze_global_steps",
            "norm_aux_reward",
        }
        unknown_agent_keys = set(agent_overrides) - allowed_agent_override_keys
        if unknown_agent_keys:
            raise ValueError(f"Unsupported training.agent_overrides keys: {sorted(unknown_agent_keys)}")

    return RobotTrainingSpec(
        config_path=path,
        robot=robot,
        hydra_robot=str(training["hydra_robot"]),
        hydra_overrides=[str(item) for item in training.get("hydra_overrides", [])],
        action_scale=parsed_action_scale,
        action_clip_value=_required_float(control, "action_clip_value", context="training.control"),
        normalize_action_to=_required_float(control, "normalize_action_to", context="training.control"),
        init_state={
            "pos": _required_float_list(init_state, "pos", length=3, context="training.init_state"),
            "rot": _required_float_list(init_state, "rot", length=4, context="training.init_state"),
            "lin_vel": _required_float_list(init_state, "lin_vel", length=3, context="training.init_state"),
            "ang_vel": _required_float_list(init_state, "ang_vel", length=3, context="training.init_state"),
        },
        default_joint_angles={joint: float(default_joint_angles_raw[joint]) for joint in control_joints},
        stiffness=stiffness,
        damping=damping,
        effort_limits=effort_limits,
        velocity_limits=velocity_limits,
        effort_limit_scale=float(control.get("effort_limit_scale", 1.0)),
        actuator=actuator,
        contact_bodies=contact_bodies,
        undesired_contact_bodies=undesired_contact_bodies,
        torso_name=torso_name,
        left_ankle_dof_names=left_ankle_dof_names,
        right_ankle_dof_names=right_ankle_dof_names,
        robot_options={
            **({"action_rescale": bool(control["action_rescale"])} if "action_rescale" in control else {}),
            **{key: training[key] for key in ("camera", "foot_geometry", "aux_rewards_scaling", "depth_profile", "agent_overrides") if key in training},
        },
    )


def assert_robot_configs_compatible(cli_config: str | Path, manifest_config: str | Path) -> Path:
    cli_path = resolve_robot_config_path(cli_config)
    manifest_path = resolve_robot_config_path(manifest_config)
    if cli_path == manifest_path:
        return cli_path
    cli_spec = load_robot_spec(cli_path)
    manifest_spec = load_robot_spec(manifest_path)
    if cli_spec.name == manifest_spec.name and Path(cli_spec.xml_path).resolve() == Path(manifest_spec.xml_path).resolve():
        return cli_path
    raise ValueError(
        "--robot-config does not match data manifest robot_config: "
        f"cli={cli_path} ({cli_spec.name}, {cli_spec.xml_path}), "
        f"manifest={manifest_path} ({manifest_spec.name}, {manifest_spec.xml_path})"
    )
