"""Shared direct-depth preprocessing and temporal stacking.

The default mount is G1; RobotTrainingSpec can supply the RP1 mount. Image
processing uses conventional optical image order (row zero is the top of the
image). Invalid-pixel semantics, quantization, delay, and history layout retain
the pinned RP1 contract below.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from pbfm.perception.depth_camera import DepthCameraConfig, optical_rays_from_intrinsics

REFERENCE_PROJECT = "UFO-rp1"
REFERENCE_COMMIT = "8c364e1001734097aac58e5033a1b5076925d3c5"
BASELINE_TYPE = "rp1_direct_depth"
DEPTH_CONVENTION = "optical_top_down_v1"
MAXCROP_PROFILE = "optical_z_maxcrop18_reset_v2"
RP1_PUFO_PROFILE = "rp1_pufo"
RP1_BLUR_MOUNT_PROFILE = "rp1_blur_mount"
RP1_CROP_OPT_8F_PROFILE = "rp1_crop_opt_8f"
RP1_CROP_OPT_8F_NOISE_PROFILE = "rp1_crop_opt_8f_noise"
RP1_CROP_OPT_PROFILES = (RP1_CROP_OPT_8F_PROFILE, RP1_CROP_OPT_8F_NOISE_PROFILE)
RP1_NORMALIZED_PROFILES = (
    RP1_PUFO_PROFILE,
    RP1_BLUR_MOUNT_PROFILE,
    RP1_CROP_OPT_8F_PROFILE,
    RP1_CROP_OPT_8F_NOISE_PROFILE,
)


@dataclass(frozen=True)
class DirectDepthConfig:
    processing_profile: str = "legacy_rp1"
    depth_convention: str = DEPTH_CONVENTION
    width: int = 64
    height: int = 36
    horizontal_fov_deg: float = 89.51
    vertical_fov_deg: float = 58.29
    min_distance: float = 0.0
    max_distance: float = 2.5
    crop: tuple[int, int, int, int] = (0, 0, 16, 16)
    history_length: int = 37
    history_skip_frames: int = 5
    num_output_frames: int = 8
    delayed_frame_ranges: tuple[int, int] = (0, 1)
    position_error: float = 0.05
    angle_error_rad: float = math.radians(5.0)
    angle_error_rpy_rad: tuple[float, float, float] | None = None
    installation_frame: str = "optical"
    installation_position_parent_frame: bool = False
    include_geom_groups: tuple[int, ...] = (0, 2, 5)
    exclude_parent_body: bool = False
    mount_body: str = "torso_link"
    mount_pos: tuple[float, float, float] = (0.0487988662332928, 0.01, 0.4378029937970051)
    optical_quat_torso_xyzw: tuple[float, float, float, float] = (
        -0.6579550475696607,
        0.6623183568544073,
        -0.25121840449386046,
        0.25558171377860706,
    )

    @property
    def output_height(self) -> int:
        return self.height - self.crop[0] - self.crop[1]

    @property
    def output_width(self) -> int:
        return self.width - self.crop[2] - self.crop[3]

    @property
    def sampled_ages(self) -> tuple[int, ...]:
        return tuple(
            reversed(tuple(range(0, self.num_output_frames * self.history_skip_frames, self.history_skip_frames)))
        )

    @property
    def max_delay_frames(self) -> int:
        return self.delayed_frame_ranges[1]

    def validate(self) -> None:
        if self.depth_convention != DEPTH_CONVENTION:
            raise ValueError(
                f"direct-depth convention must be {DEPTH_CONVENTION!r}, got {self.depth_convention!r}"
            )
        if (self.width, self.height) != (64, 36):
            raise ValueError("Direct depth requires a 64x36 source image")
        if self.processing_profile not in {
            "legacy_rp1",
            MAXCROP_PROFILE,
            RP1_PUFO_PROFILE,
            RP1_BLUR_MOUNT_PROFILE,
            RP1_CROP_OPT_8F_PROFILE,
            RP1_CROP_OPT_8F_NOISE_PROFILE,
        }:
            raise ValueError(f"Unknown depth processing profile: {self.processing_profile}")
        expected = {
            MAXCROP_PROFILE: (18, 32),
            RP1_PUFO_PROFILE: (18, 36),
            RP1_BLUR_MOUNT_PROFILE: (18, 36),
            RP1_CROP_OPT_8F_PROFILE: (18, 36),
            RP1_CROP_OPT_8F_NOISE_PROFILE: (18, 36),
            "legacy_rp1": (36, 32),
        }[self.processing_profile]
        if (self.output_height, self.output_width) != expected:
            raise ValueError(f"Depth profile requires output shape {expected}")
        if self.history_length != 37 or self.sampled_ages != (35, 30, 25, 20, 15, 10, 5, 0):
            raise ValueError("Direct depth requires the 37-frame, skip-5 history contract")
        expected_delay = (
            (0, 0)
            if self.processing_profile
            in {
                RP1_BLUR_MOUNT_PROFILE,
                RP1_CROP_OPT_8F_PROFILE,
                RP1_CROP_OPT_8F_NOISE_PROFILE,
            }
            else (0, 1)
        )
        if self.delayed_frame_ranges != expected_delay:
            raise ValueError(f"Depth profile requires delay range {expected_delay}")
        if self.position_error < 0.0 or self.angle_error_rad < 0.0:
            raise ValueError("camera installation error bounds must be non-negative")
        if not 0.0 <= self.min_distance < self.max_distance:
            raise ValueError("camera distance bounds must satisfy 0 <= min < max")
        if not self.include_geom_groups:
            raise ValueError("direct-depth camera requires at least one visible geometry group")

    def camera_config(self) -> DepthCameraConfig:
        self.validate()
        return DepthCameraConfig(
            name="g1_direct_depth",
            width=self.width,
            height=self.height,
            horizontal_fov_deg=self.horizontal_fov_deg,
            vertical_fov_deg=self.vertical_fov_deg,
            mount_body=self.mount_body,
            mount_pos_torso=self.mount_pos,
            optical_quat_torso_xyzw=self.optical_quat_torso_xyzw,
            min_range=self.min_distance,
            max_range=self.max_distance,
            include_geom_groups=self.include_geom_groups,
        )

    @property
    def raycast_max_distance(self) -> float:
        if self.processing_profile == "legacy_rp1":
            return self.max_distance
        # Do not discard oblique rays whose range > 2.5m but optical Z < 2.5m.
        rays = optical_rays_from_intrinsics(self.camera_config(), device="cpu", dtype=torch.float64)
        return self.max_distance / float(rays[..., 2].min()) + 1.0e-4


def depth_config_for_profile(profile: str, base: DirectDepthConfig | None = None) -> DirectDepthConfig:
    cfg = base or DirectDepthConfig()
    if profile == "legacy_rp1":
        return cfg
    if profile in {RP1_PUFO_PROFILE, RP1_BLUR_MOUNT_PROFILE}:
        return replace(cfg, processing_profile=profile, crop=(18, 0, 14, 14),
                       delayed_frame_ranges=(0, 0) if profile == RP1_BLUR_MOUNT_PROFILE else (0, 1),
                       position_error=.02, angle_error_rad=0.,
                       angle_error_rpy_rad=tuple(math.radians(x) for x in (3., 10., 3.)),
                       installation_frame="camera_link", installation_position_parent_frame=True)
    if profile in RP1_CROP_OPT_PROFILES:
        return replace(
            cfg,
            processing_profile=profile,
            crop=(10, 8, 14, 14),
            history_length=37,
            num_output_frames=8,
            delayed_frame_ranges=(0, 0),
            position_error=0.01,
            angle_error_rad=0.0,
            angle_error_rpy_rad=tuple(math.radians(x) for x in (2.0, 3.0, 2.0)),
            installation_frame="camera_link",
            installation_position_parent_frame=True,
        )
    if profile != MAXCROP_PROFILE:
        raise ValueError(f"Unknown depth profile: {profile}")
    return replace(cfg, processing_profile=profile, crop=(18, 0, 16, 16),
                   position_error=0.01, angle_error_rad=0.0,
                   angle_error_rpy_rad=tuple(math.radians(x) for x in (2., 10., 2.)),
                   installation_frame="camera_link")


def raycast_ranges_to_image_plane(
    ray_distances: torch.Tensor,
    camera: DepthCameraConfig,
    *, invalid_to_max: bool = False,
) -> torch.Tensor:
    """Convert Euclidean ray range to optical-Z meters with invalid pixels at zero."""
    distances = ray_distances.reshape(-1, camera.height, camera.width)
    optical_rays = optical_rays_from_intrinsics(camera, device=distances.device, dtype=distances.dtype)
    valid = (distances >= 0.0) & torch.isfinite(distances)
    depth = distances * optical_rays[..., 2]
    valid &= torch.isfinite(depth)
    if invalid_to_max:
        return torch.where(valid, depth, torch.full_like(depth, camera.max_range)).clamp(0, camera.max_range)
    return torch.where(valid, depth, torch.zeros_like(depth))


def _apply_mask(original: torch.Tensor, changed: torch.Tensor, probability: float) -> torch.Tensor:
    mask = torch.rand((original.shape[0], 1, 1), device=original.device) < probability
    return torch.where(mask, changed, original)


def _apply_domain_randomization(depth: torch.Tensor) -> torch.Tensor:
    """Apply the metric-space augmentation sequence used by UFO-rp1."""
    scales = torch.empty((depth.shape[0], 1, 1), device=depth.device).uniform_(0.95, 1.05)
    depth = _apply_mask(depth, depth * scales, 0.7)

    x = depth[:, None]
    gradient = torch.zeros_like(x)
    dx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs()
    dy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs()
    gradient[:, :, :, 1:] += dx
    gradient[:, :, :, :-1] += dx
    gradient[:, :, 1:, :] += dy
    gradient[:, :, :-1, :] += dy
    local_mean = F.avg_pool2d(x, 3, stride=1, padding=1)
    local_var = F.avg_pool2d((x - local_mean).square(), 3, stride=1, padding=1)
    holes = ((gradient > 0.09) | (local_var < 4.0e-4)) & (torch.rand_like(x) < 0.02)
    depth = _apply_mask(depth, depth.masked_fill(holes[:, 0], 0.0), 0.5)

    kernel = torch.randn((1, 1, 3, 3), device=depth.device) * 0.01
    kernel[:, :, 1, 1] += 1.0
    kernel = kernel / kernel.abs().sum().clamp_min(1.0e-6)
    depth = _apply_mask(depth, F.conv2d(depth[:, None], kernel, padding=1)[:, 0], 0.4)

    correlated = torch.zeros_like(depth[:, None])
    frequency, amplitude = 8.0, 1.0
    for _ in range(4):
        grid_height = max(2, int(round(depth.shape[-2] / frequency)))
        grid_width = max(2, int(round(depth.shape[-1] / frequency)))
        octave = torch.randn((depth.shape[0], 1, grid_height, grid_width), device=depth.device)
        correlated += amplitude * F.interpolate(
            octave,
            depth.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        frequency *= 2.0
        amplitude *= 0.5
    correlated /= correlated.std(dim=(-2, -1), keepdim=True).clamp_min(1.0e-6)
    depth = _apply_mask(depth, depth + 0.025 * correlated[:, 0], 0.6)

    failures = depth.clone()
    failures[torch.rand_like(failures) < 4.0e-3] = 0.0
    return _apply_mask(depth, failures, 0.7)


def _gaussian_blur(depth: torch.Tensor, *, sigma_one: bool = False) -> torch.Tensor:
    gaussian = (torch.exp(-torch.arange(-1, 2, device=depth.device, dtype=depth.dtype).square() / 2)
                if sigma_one else torch.tensor([1.0, 2.0, 1.0], device=depth.device, dtype=depth.dtype))
    gaussian = gaussian / gaussian.sum()
    kernel = (gaussian[:, None] * gaussian[None, :]).reshape(1, 1, 3, 3)
    return F.conv2d(F.pad(depth[:, None], (1, 1, 1, 1), mode="reflect"), kernel)[:, 0]


def _rp1_pufo_noise(depth: torch.Tensor) -> torch.Tensor:
    """Pinned PUFO pipeline: Gaussian, scale, random convolution, dead/saturated pixels."""
    depth = depth + torch.randn_like(depth) * .01 * ((depth >= .1) & (depth <= 2.5))
    # Source operations use one Bernoulli gate per batch, with per-image scales.
    if random.random() <= .5:
        depth = depth * torch.empty((depth.shape[0], 1, 1), device=depth.device).uniform_(.95, 1.05)
    if random.random() <= .5:
        kernel = torch.randn((1, 1, 3, 3), device=depth.device) * .01
        kernel[:, :, 1, 1] += 1
        kernel = kernel / kernel.abs().sum().clamp_min(1e-6)
        depth = F.conv2d(depth[:, None], kernel, padding=1)[:, 0]
    if random.random() <= .5:
        draw = torch.rand_like(depth)
        depth = depth.masked_fill(draw < .002, 0.).masked_fill((draw >= .002) & (draw < .004), 2.5)
    return depth


def _rp1_d435i_depth_noise(depth: torch.Tensor) -> torch.Tensor:
    """Real-robot D435i noise for rp1_crop_opt_8f_noise (training only, pre-blur).

    2.0cm pre-blur Gaussian noise maps to ~0.71cm post-(3x3 sigma=1.0) RMS,
    matching measured denoised D435i /depth_obs flicker, plus scale/bias jitter,
    mild random 3x3 kernel perturbation, sparse dead/saturated pixels and 2x2 holes.
    """
    valid = (depth >= 0.1) & (depth <= 2.5)
    depth = depth + torch.randn_like(depth) * 0.02 * valid
    if random.random() <= 0.5:
        scale = torch.empty((depth.shape[0], 1, 1), device=depth.device, dtype=depth.dtype).uniform_(0.95, 1.05)
        bias = torch.empty((depth.shape[0], 1, 1), device=depth.device, dtype=depth.dtype).uniform_(-0.02, 0.02)
        depth = depth * scale + bias
    if random.random() <= 0.5:
        kernel = torch.randn((1, 1, 3, 3), device=depth.device, dtype=depth.dtype) * 0.01
        kernel[:, :, 1, 1] += 1.0
        kernel = kernel / kernel.abs().sum().clamp_min(1e-6)
        depth = F.conv2d(depth[:, None], kernel, padding=1)[:, 0]
    if random.random() <= 0.5:
        draw = torch.rand_like(depth)
        depth = depth.masked_fill(draw < 0.005, 0.0).masked_fill((draw >= 0.005) & (draw < 0.010), 2.5)
    if random.random() <= 0.25 and depth.shape[-2] >= 2 and depth.shape[-1] >= 2:
        b, h, w = depth.shape
        hy = torch.randint(0, h - 1, (b,), device=depth.device)
        hx = torch.randint(0, w - 1, (b,), device=depth.device)
        b_idx = torch.arange(b, device=depth.device)
        fill = torch.where(
            torch.rand(b, device=depth.device) < 0.5,
            torch.zeros(b, device=depth.device, dtype=depth.dtype),
            torch.full((b,), 2.5, device=depth.device, dtype=depth.dtype),
        )
        depth = depth.clone()
        for dy in (0, 1):
            for dx in (0, 1):
                depth[b_idx, hy + dy, hx + dx] = fill
    return depth


def _sanitize_depth(depth: torch.Tensor, max_depth: float) -> torch.Tensor:
    """Replace non-finite values before crop and augmentations, as in UFO-rp1."""
    invalid_depth = 0.0
    return torch.nan_to_num(
        depth,
        nan=invalid_depth,
        posinf=max_depth,
        neginf=invalid_depth,
    )


def preprocess_depth(
    raw_depth: torch.Tensor,
    cfg: DirectDepthConfig,
    *,
    enable_noise: bool,
) -> torch.Tensor:
    """Crop, augment, blur, clamp, and quantize one top-down optical frame."""
    cfg.validate()
    if raw_depth.ndim != 3 or raw_depth.shape[-2:] != (cfg.height, cfg.width):
        raise ValueError(f"raw_depth must have shape [B, {cfg.height}, {cfg.width}], got {tuple(raw_depth.shape)}")
    rp1_depth = cfg.processing_profile in RP1_NORMALIZED_PROFILES
    maxcrop = cfg.processing_profile == MAXCROP_PROFILE or rp1_depth
    if maxcrop:
        depth = torch.where(torch.isfinite(raw_depth) & (raw_depth >= 0), raw_depth,
                            torch.full_like(raw_depth, cfg.max_distance)).clamp(0, cfg.max_distance)
    else:
        depth = _sanitize_depth(raw_depth, cfg.max_distance)
    up, down, left, right = cfg.crop
    depth = depth[:, up : cfg.height - down, left : cfg.width - right]
    if enable_noise and cfg.processing_profile == RP1_PUFO_PROFILE:
        depth = _rp1_pufo_noise(depth)
    elif enable_noise and cfg.processing_profile == RP1_CROP_OPT_8F_NOISE_PROFILE:
        depth = _rp1_d435i_depth_noise(depth)
    elif enable_noise and not maxcrop:
        depth = _apply_domain_randomization(depth)
    min_depth = .1 if rp1_depth else cfg.min_distance
    depth = _gaussian_blur(depth, sigma_one=maxcrop).clamp(min_depth, cfg.max_distance)
    normalized = (depth - min_depth) / (cfg.max_distance - min_depth)
    return normalized.mul(255.0).round().to(torch.uint8)


class DirectDepthRuntime:
    """Maintain delayed 8-frame input in a 37-frame uint8 ring."""

    output_dtype = torch.uint8
    bytes_per_value = torch.empty((), dtype=output_dtype).element_size()

    def __init__(
        self,
        num_envs: int,
        device: str | torch.device,
        cfg: DirectDepthConfig,
        *,
        enable_noise: bool,
        fixed_delay_frames: int | None = None,
    ) -> None:
        cfg.validate()
        if fixed_delay_frames is not None and not (
            cfg.delayed_frame_ranges[0] <= int(fixed_delay_frames) <= cfg.delayed_frame_ranges[1]
        ):
            raise ValueError(
                "fixed_delay_frames must lie inside the configured delay range "
                f"{cfg.delayed_frame_ranges}, got {fixed_delay_frames}"
            )
        self.cfg = cfg
        self.camera = cfg.camera_config()
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.enable_noise = bool(enable_noise)
        self.fixed_delay_frames = None if fixed_delay_frames is None else int(fixed_delay_frames)
        self._history = torch.zeros(
            (self.num_envs, cfg.history_length, cfg.output_height, cfg.output_width),
            dtype=self.output_dtype,
            device=self.device,
        )
        self._frame_offsets = torch.tensor(cfg.sampled_ages, dtype=torch.long, device=self.device)
        self._delay_frames = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._initialized = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._write_index = 0
        self._latest = torch.zeros(
            (self.num_envs, cfg.num_output_frames, cfg.output_height, cfg.output_width),
            dtype=self.output_dtype,
            device=self.device,
        )

    @property
    def delay_frames(self) -> torch.Tensor:
        return self._delay_frames

    def current_frame(self, sensor) -> torch.Tensor:
        metric_depth = raycast_ranges_to_image_plane(
            sensor.data.distances, self.camera, invalid_to_max=self.cfg.processing_profile != "legacy_rp1")
        return preprocess_depth(metric_depth, self.cfg, enable_noise=self.enable_noise)

    def _sample_history(self, current_index: int) -> torch.Tensor:
        frame_indices = torch.remainder(
            current_index - self._frame_offsets[None, :] - self._delay_frames[:, None],
            self.cfg.history_length,
        )
        batch_indices = torch.arange(self.num_envs, device=self.device)[:, None]
        return self._history[batch_indices, frame_indices]

    def append_from_sensor(self, sensor) -> None:
        frame = self.current_frame(sensor)
        uninitialized = ~self._initialized
        if torch.any(uninitialized):
            self._history[uninitialized] = frame[uninitialized, None]
            self._initialized[uninitialized] = True
        current_index = self._write_index
        self._history[:, current_index].copy_(frame)
        self._latest = self._sample_history(current_index)
        self._write_index = (current_index + 1) % self.cfg.history_length

    def reset_from_sensor(self, sensor, env_ids: torch.Tensor) -> None:
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(-1)
        if env_ids.numel() == 0:
            return
        frame = self.current_frame(sensor)
        if self.fixed_delay_frames is None:
            self._delay_frames[env_ids] = torch.randint(
                self.cfg.delayed_frame_ranges[0],
                self.cfg.delayed_frame_ranges[1] + 1,
                (env_ids.numel(),),
                device=self.device,
            )
        else:
            self._delay_frames[env_ids] = self.fixed_delay_frames
        self._history[env_ids] = frame[env_ids, None]
        self._latest[env_ids] = frame[env_ids, None]
        self._initialized[env_ids] = True

    def observation(self) -> torch.Tensor:
        if not torch.all(self._initialized):
            missing = torch.nonzero(~self._initialized, as_tuple=False).flatten().tolist()
            raise RuntimeError(f"direct-depth history is not initialized for envs {missing[:16]}")
        return self._latest


__all__ = [
    "BASELINE_TYPE",
    "DEPTH_CONVENTION",
    "REFERENCE_COMMIT",
    "REFERENCE_PROJECT",
    "DirectDepthConfig",
    "DirectDepthRuntime",
    "preprocess_depth",
    "raycast_ranges_to_image_plane",
]
