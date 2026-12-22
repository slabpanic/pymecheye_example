"""严格 YAML 配置加载与全字段校验（``config/pipeline.yaml`` 与 ``config/transforms.yaml``）。"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
import ipaddress
import math
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import yaml

from .camera import DepthSource2DExposureMode
from .contracts import BlackBgMaskMode
from .denoising import (
    PointCloudDenoisingError,
    PointCloudDenoisingMode,
    PointCloudDenoisingParameters,
    validate_point_cloud_denoising_parameters,
)
from .paths import ProjectLayoutError, project_path
from .preprocessing import (
    GuardrailCropParameters,
    PreprocessingError,
    SupportPlaneParameters,
    validate_transform,
)

SourceType = Literal["mecheye", "offline"]
DEFAULT_PIPELINE_CONFIG_PATH = Path("config/pipeline.yaml")


class ConfigError(Exception):
    """YAML 配置文件读取或参数约束校验失败时抛出。"""


@dataclass(frozen=True)
class SourceConfig:
    """图像与有组织点云来源配置。"""

    source_type: SourceType
    """``mecheye``（在线拍照）或 ``offline``（离线标准帧目录）"""
    camera_ip: str | None
    """Mech-Eye IPv4 地址（``mecheye`` 模式必填）"""
    depth_source_2d_exposure_mode: DepthSource2DExposureMode
    """深度源二维图曝光模式（``timed`` 或 ``flash``）"""
    capture_dir: Path | None
    """离线标准帧目录（``offline`` 模式必填）"""
    capture_id: str | None
    """在线采集可选自定义 ID；为空时自动生成时间戳"""


@dataclass(frozen=True)
class GeometryConfig:
    """相机到机器人基座外参及坐标系标识。"""

    transforms_path: Path
    """外参 YAML 绝对路径"""
    transform_name: str
    """外参条目名称"""
    camera_frame_id: str
    """相机坐标系标识"""
    robot_base_frame_id: str
    """机器人基座坐标系标识"""
    t_robot_base_camera: np.ndarray
    """已校验的 4×4 齐次刚体变换 ``T_robot_base_camera``（单位 mm）"""


@dataclass(frozen=True)
class PreprocessingConfig:
    """体素化、护栏裁剪、工作台平面拟合剔除与三维去噪配置。"""

    voxel_size_mm: float
    """一次全帧体素边长，单位 mm"""
    random_seed: int
    """用于派生确定性 RANSAC 种子的基础种子"""
    black_bg_mask_mode: BlackBgMaskMode
    """黑底图掩码模式：``pre_denoising`` 或 ``post_denoising``"""
    guardrail_crop: GuardrailCropParameters
    """左右护栏裁剪线参数"""
    support_plane: SupportPlaneParameters
    """工作台平面拟合、删除与相机近场过滤参数"""
    point_cloud_denoising: PointCloudDenoisingParameters
    """泛化三维点云浮空鬼影与孤立微尘去噪参数"""


@dataclass(frozen=True)
class OutputConfig:
    """输出目录与产物开关配置。"""

    processed_root: Path
    """处理结果（黑底图、干净点云、摘要）输出根目录"""
    raw_root: Path
    """在线拍照标准帧输出根目录"""
    save_local: bool
    """是否将处理结果保存到本地"""
    save_raw_frame: bool
    """在线拍照时是否同时落盘标准帧"""
    save_ply: bool
    """是否保存二进制 ``clean_cloud.ply``"""
    save_npz: bool
    """是否保存 ``clean_cloud.npz``"""


@dataclass(frozen=True)
class PipelineConfig:
    """完整运行配置快照。"""

    config_path: Path
    """实际加载的主配置绝对路径"""
    source: SourceConfig
    """数据来源配置"""
    geometry: GeometryConfig
    """外参与坐标系配置"""
    preprocessing: PreprocessingConfig
    """预处理算法与阈值配置"""
    output: OutputConfig
    """输出路径与落盘开关配置"""


def _label(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"配置文件读取失败: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"配置 YAML 格式错误: {path}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"配置根节点必须是映射: {path}")
    return raw


def _require_exact_keys(
    value: dict[str, Any],
    expected: set[str],
    *,
    path: str,
    optional: frozenset[str] = frozenset(),
) -> None:
    actual = set(value)
    missing = expected - actual
    unknown = actual - expected - optional
    details: list[str] = []
    if missing:
        details.append(f"缺少字段 {sorted(str(item) for item in missing)}")
    if unknown:
        details.append(f"包含未知字段 {sorted(str(item) for item in unknown)}")
    if details:
        raise ConfigError(f"{path} " + "，".join(details))


def _mapping(parent: dict[str, Any], key: str, *, path: str = "") -> dict[str, Any]:
    value = parent.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"{_label(path, key)} 必须是映射")
    return value


def _string(parent: dict[str, Any], key: str, *, path: str = "") -> str:
    value = parent.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{_label(path, key)} 必须是非空字符串")
    return value.strip()


def _optional_string(parent: dict[str, Any], key: str, *, path: str = "") -> str | None:
    value = parent.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{_label(path, key)} 必须是非空字符串或 null")
    return value.strip()


def _boolean(parent: dict[str, Any], key: str, *, path: str = "") -> bool:
    value = parent.get(key)
    if not isinstance(value, bool):
        raise ConfigError(f"{_label(path, key)} 必须是布尔值")
    return value


def _number(parent: dict[str, Any], key: str, *, path: str = "") -> float:
    value = parent.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{_label(path, key)} 必须是数值")
    result = float(value)
    if not np.isfinite(result):
        raise ConfigError(f"{_label(path, key)} 必须是有限值")
    return result


def _integer(parent: dict[str, Any], key: str, *, path: str = "") -> int:
    value = parent.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{_label(path, key)} 必须是整数")
    return value


def _choice(
    parent: dict[str, Any],
    key: str,
    allowed: Collection[str],
    *,
    path: str = "",
) -> str:
    value = _string(parent, key, path=path)
    if value not in allowed:
        options = "、".join(sorted(str(item) for item in allowed))
        raise ConfigError(f"{_label(path, key)} 必须是 {options}，当前为 {value!r}")
    return value


def _ipv4(value: str, *, label: str) -> str:
    try:
        address = ipaddress.ip_address(value)
    except ValueError as exc:
        raise ConfigError(f"{label} 不是有效 IP 地址: {value!r}") from exc
    if not isinstance(address, ipaddress.IPv4Address):
        raise ConfigError(f"{label} 必须是 IPv4 地址: {value!r}")
    return str(address)


def _configured_path(value: str) -> Path:
    try:
        return project_path(value)
    except ProjectLayoutError as exc:
        raise ConfigError(str(exc)) from exc


def load_named_transform(
    path: Path,
    name: str,
    *,
    expected_from_frame: str,
    expected_to_frame: str,
) -> np.ndarray:
    """从 ``transforms.yaml`` 读取并校验方向明确的 4×4 毫米制齐次变换矩阵。

    参数
    ----
    path : pathlib.Path
        ``transforms.yaml`` 文件路径。
    name : str
        外参条目名称（如 ``T_robot_base_mecheye_camera``）。
    expected_from_frame, expected_to_frame : str
        期望的源坐标系与目标坐标系名称。

    返回
    ----
    numpy.ndarray
        形状为 ``(4, 4)`` 的 ``float64`` 刚体变换矩阵。

    异常
    ----
    ConfigError
        文件结构、单位、坐标系或 ``SO(3)`` 约束不合法时抛出。
    """
    raw = _read_yaml(path)
    _require_exact_keys(
        raw,
        {"length_unit", "transforms"},
        path="transforms",
        optional=frozenset({"last_commit", "schema_version"}),
    )
    if raw.get("length_unit") != "mm":
        raise ConfigError("transforms.length_unit 必须为 mm")
    transforms = _mapping(raw, "transforms")
    item = transforms.get(name)
    if not isinstance(item, dict):
        raise ConfigError(f"transforms.transforms 中不存在 {name}")
    _require_exact_keys(
        item,
        {"from_frame_id", "to_frame_id", "matrix_mm"},
        path=f"transforms.{name}",
    )
    from_frame = _string(item, "from_frame_id", path=f"transforms.{name}")
    to_frame = _string(item, "to_frame_id", path=f"transforms.{name}")
    if from_frame != expected_from_frame:
        raise ConfigError(
            f"transforms.{name}.from_frame_id 应为 {expected_from_frame!r}，当前为 {from_frame!r}"
        )
    if to_frame != expected_to_frame:
        raise ConfigError(
            f"transforms.{name}.to_frame_id 应为 {expected_to_frame!r}，当前为 {to_frame!r}"
        )
    raw_matrix = item.get("matrix_mm")
    if not isinstance(raw_matrix, list) or len(raw_matrix) != 4:
        raise ConfigError(f"transforms.{name}.matrix_mm 必须是 4×4 数值矩阵")
    for row in raw_matrix:
        if not isinstance(row, list) or len(row) != 4:
            raise ConfigError(f"transforms.{name}.matrix_mm 必须是 4×4 数值矩阵")
        for cell in row:
            if isinstance(cell, bool) or not isinstance(cell, (int, float)):
                raise ConfigError(f"transforms.{name}.matrix_mm 必须只包含数值")
    try:
        return validate_transform(np.asarray(raw_matrix, dtype=np.float64), name=name)
    except PreprocessingError as exc:
        raise ConfigError(str(exc)) from exc


def load_pipeline_config(
    config_path: str | Path | None = None,
) -> PipelineConfig:
    """读取并严格校验 ``config/pipeline.yaml`` 及其引用的外参配置。

    参数
    ----
    config_path : str | pathlib.Path | None
        主配置文件路径；为 ``None`` 时加载项目根目录下的 ``config/pipeline.yaml``。

    返回
    ----
    PipelineConfig
        通过全部类型、范围与外参约束校验的完整运行配置。

    异常
    ----
    ConfigError
        任一配置项缺失、未知、类型错误或超出物理合法范围时抛出。
    """
    try:
        resolved_path = (
            project_path(DEFAULT_PIPELINE_CONFIG_PATH)
            if config_path is None
            else project_path(config_path)
        )
    except ProjectLayoutError as exc:
        raise ConfigError(str(exc)) from exc

    raw = _read_yaml(resolved_path)
    _require_exact_keys(
        raw,
        {"source", "geometry", "preprocessing", "output"},
        path="pipeline",
        optional=frozenset({"last_commit", "schema_version"}),
    )

    # 1. source
    source_raw = _mapping(raw, "source")
    _require_exact_keys(
        source_raw,
        {
            "type",
            "camera_ip",
            "depth_source_2d_exposure_mode",
            "capture_dir",
            "capture_id",
        },
        path="source",
    )
    source_type = cast(
        SourceType,
        _choice(source_raw, "type", ("mecheye", "offline"), path="source"),
    )
    raw_camera_ip = _optional_string(source_raw, "camera_ip", path="source")
    camera_ip = (
        _ipv4(raw_camera_ip, label="source.camera_ip")
        if raw_camera_ip is not None
        else None
    )
    exposure_mode = cast(
        DepthSource2DExposureMode,
        _choice(
            source_raw,
            "depth_source_2d_exposure_mode",
            ("timed", "flash"),
            path="source",
        ),
    )
    raw_capture_dir = _optional_string(source_raw, "capture_dir", path="source")
    capture_dir = _configured_path(raw_capture_dir) if raw_capture_dir else None
    capture_id = _optional_string(source_raw, "capture_id", path="source")
    if capture_id is not None and (
        capture_id in {".", ".."}
        or "/" in capture_id
        or "\\" in capture_id
        or Path(capture_id).name != capture_id
    ):
        raise ConfigError("source.capture_id 不能包含路径分隔符或相对目录名")
    if source_type == "mecheye" and camera_ip is None:
        raise ConfigError("source.type 为 mecheye 时 source.camera_ip 不能为空")
    if source_type == "offline" and capture_dir is None:
        raise ConfigError("source.type 为 offline 时 source.capture_dir 不能为空")

    source_cfg = SourceConfig(
        source_type=source_type,
        camera_ip=camera_ip,
        depth_source_2d_exposure_mode=exposure_mode,
        capture_dir=capture_dir,
        capture_id=capture_id,
    )

    # 2. geometry
    geom_raw = _mapping(raw, "geometry")
    _require_exact_keys(
        geom_raw,
        {
            "transforms_path",
            "transform_name",
            "camera_frame_id",
            "robot_base_frame_id",
        },
        path="geometry",
    )
    transforms_path = _configured_path(
        _string(geom_raw, "transforms_path", path="geometry")
    )
    transform_name = _string(geom_raw, "transform_name", path="geometry")
    camera_frame_id = _string(geom_raw, "camera_frame_id", path="geometry")
    robot_base_frame_id = _string(geom_raw, "robot_base_frame_id", path="geometry")
    if camera_frame_id == robot_base_frame_id:
        raise ConfigError("geometry.camera_frame_id 与 robot_base_frame_id 不能相同")
    t_robot_base_camera = load_named_transform(
        transforms_path,
        transform_name,
        expected_from_frame=camera_frame_id,
        expected_to_frame=robot_base_frame_id,
    )
    geom_cfg = GeometryConfig(
        transforms_path=transforms_path,
        transform_name=transform_name,
        camera_frame_id=camera_frame_id,
        robot_base_frame_id=robot_base_frame_id,
        t_robot_base_camera=t_robot_base_camera,
    )

    # 3. preprocessing
    prep_raw = _mapping(raw, "preprocessing")
    _require_exact_keys(
        prep_raw,
        {
            "voxel_size_mm",
            "random_seed",
            "black_bg_mask_mode",
            "guardrail_crop",
            "support_plane",
            "point_cloud_denoising",
        },
        path="preprocessing",
    )
    voxel_size_mm = _number(prep_raw, "voxel_size_mm", path="preprocessing")
    if voxel_size_mm <= 0.0:
        raise ConfigError("preprocessing.voxel_size_mm 必须为正数")
    random_seed = _integer(prep_raw, "random_seed", path="preprocessing")
    if not 0 <= random_seed < 2**32:
        raise ConfigError("preprocessing.random_seed 必须位于 [0, 2**32)")
    black_bg_mask_mode = cast(
        BlackBgMaskMode,
        _choice(
            prep_raw,
            "black_bg_mask_mode",
            ("pre_denoising", "post_denoising"),
            path="preprocessing",
        ),
    )

    crop_raw = _mapping(prep_raw, "guardrail_crop", path="preprocessing")
    _require_exact_keys(
        crop_raw,
        {
            "left_top_remove_distance_px",
            "left_bottom_remove_distance_px",
            "right_top_remove_distance_px",
            "right_bottom_remove_distance_px",
        },
        path="preprocessing.guardrail_crop",
    )
    guardrail_crop = GuardrailCropParameters(
        left_top_remove_distance_px=_number(
            crop_raw,
            "left_top_remove_distance_px",
            path="preprocessing.guardrail_crop",
        ),
        left_bottom_remove_distance_px=_number(
            crop_raw,
            "left_bottom_remove_distance_px",
            path="preprocessing.guardrail_crop",
        ),
        right_top_remove_distance_px=_number(
            crop_raw,
            "right_top_remove_distance_px",
            path="preprocessing.guardrail_crop",
        ),
        right_bottom_remove_distance_px=_number(
            crop_raw,
            "right_bottom_remove_distance_px",
            path="preprocessing.guardrail_crop",
        ),
    )
    for field_name, val in guardrail_crop.as_metadata().items():
        if val < 0.0:
            raise ConfigError(
                f"preprocessing.guardrail_crop.{field_name} 必须为非负有限数"
            )

    plane_raw = _mapping(prep_raw, "support_plane", path="preprocessing")
    _require_exact_keys(
        plane_raw,
        {
            "bottom_quantile",
            "distance_threshold_mm",
            "minimum_inlier_count",
            "max_tilt_deg",
            "object_minimum_height_above_plane_mm",
            "minimum_camera_z_mm",
        },
        path="preprocessing.support_plane",
    )
    bottom_quantile = _number(
        plane_raw, "bottom_quantile", path="preprocessing.support_plane"
    )
    if not 0.0 < bottom_quantile < 1.0:
        raise ConfigError("preprocessing.support_plane.bottom_quantile 必须位于 (0, 1)")
    distance_threshold_mm = _number(
        plane_raw, "distance_threshold_mm", path="preprocessing.support_plane"
    )
    minimum_inlier_count = _integer(
        plane_raw, "minimum_inlier_count", path="preprocessing.support_plane"
    )
    max_tilt_deg = _number(
        plane_raw, "max_tilt_deg", path="preprocessing.support_plane"
    )
    object_min_height = _number(
        plane_raw,
        "object_minimum_height_above_plane_mm",
        path="preprocessing.support_plane",
    )
    minimum_camera_z_mm = _number(
        plane_raw, "minimum_camera_z_mm", path="preprocessing.support_plane"
    )
    if distance_threshold_mm <= 0.0 or minimum_inlier_count <= 0:
        raise ConfigError(
            "preprocessing.support_plane.distance_threshold_mm 与 minimum_inlier_count 必须为正数"
        )
    if not 0.0 < max_tilt_deg < 90.0:
        raise ConfigError("preprocessing.support_plane.max_tilt_deg 必须位于 (0, 90)")
    if object_min_height <= 0.0 or minimum_camera_z_mm < 0.0:
        raise ConfigError(
            "object_minimum_height_above_plane_mm 必须为正数，minimum_camera_z_mm 不能为负数"
        )
    support_plane_params = SupportPlaneParameters(
        bottom_quantile=bottom_quantile,
        distance_threshold_mm=distance_threshold_mm,
        minimum_inlier_count=minimum_inlier_count,
        max_tilt_rad=math.radians(max_tilt_deg),
        object_minimum_height_above_plane_mm=object_min_height,
        minimum_camera_z_mm=minimum_camera_z_mm,
    )

    denoise_raw = _mapping(prep_raw, "point_cloud_denoising", path="preprocessing")
    _require_exact_keys(
        denoise_raw,
        {
            "mode",
            "voxel_size_mm",
            "body_min_voxel_count",
            "border_body_min_point_count",
            "floating_min_body_distance_mm",
            "floating_min_elevation_gap_mm",
            "surround_ring_radius_px",
            "isolated_dust_max_point_count",
            "isolated_dust_min_body_distance_mm",
        },
        path="preprocessing.point_cloud_denoising",
    )
    denoising_params = PointCloudDenoisingParameters(
        mode=cast(
            PointCloudDenoisingMode,
            _choice(
                denoise_raw,
                "mode",
                ("floating_cluster_filter", "none"),
                path="preprocessing.point_cloud_denoising",
            ),
        ),
        voxel_size_mm=_number(
            denoise_raw, "voxel_size_mm", path="preprocessing.point_cloud_denoising"
        ),
        body_min_voxel_count=_integer(
            denoise_raw,
            "body_min_voxel_count",
            path="preprocessing.point_cloud_denoising",
        ),
        border_body_min_point_count=_integer(
            denoise_raw,
            "border_body_min_point_count",
            path="preprocessing.point_cloud_denoising",
        ),
        floating_min_body_distance_mm=_number(
            denoise_raw,
            "floating_min_body_distance_mm",
            path="preprocessing.point_cloud_denoising",
        ),
        floating_min_elevation_gap_mm=_number(
            denoise_raw,
            "floating_min_elevation_gap_mm",
            path="preprocessing.point_cloud_denoising",
        ),
        surround_ring_radius_px=_integer(
            denoise_raw,
            "surround_ring_radius_px",
            path="preprocessing.point_cloud_denoising",
        ),
        isolated_dust_max_point_count=_integer(
            denoise_raw,
            "isolated_dust_max_point_count",
            path="preprocessing.point_cloud_denoising",
        ),
        isolated_dust_min_body_distance_mm=_number(
            denoise_raw,
            "isolated_dust_min_body_distance_mm",
            path="preprocessing.point_cloud_denoising",
        ),
    )
    try:
        validate_point_cloud_denoising_parameters(denoising_params)
    except PointCloudDenoisingError as exc:
        raise ConfigError(str(exc)) from exc

    prep_cfg = PreprocessingConfig(
        voxel_size_mm=voxel_size_mm,
        random_seed=random_seed,
        black_bg_mask_mode=black_bg_mask_mode,
        guardrail_crop=guardrail_crop,
        support_plane=support_plane_params,
        point_cloud_denoising=denoising_params,
    )

    # 4. output
    out_raw = _mapping(raw, "output")
    _require_exact_keys(
        out_raw,
        {
            "processed_root",
            "raw_root",
            "save_local",
            "save_raw_frame",
            "save_ply",
            "save_npz",
        },
        path="output",
    )
    processed_root = _configured_path(_string(out_raw, "processed_root", path="output"))
    raw_root = _configured_path(_string(out_raw, "raw_root", path="output"))
    for label_name, target in (
        ("output.processed_root", processed_root),
        ("output.raw_root", raw_root),
    ):
        if target.exists() and not target.is_dir():
            raise ConfigError(f"{label_name} 已存在但不是目录: {target}")

    output_cfg = OutputConfig(
        processed_root=processed_root,
        raw_root=raw_root,
        save_local=_boolean(out_raw, "save_local", path="output"),
        save_raw_frame=_boolean(out_raw, "save_raw_frame", path="output"),
        save_ply=_boolean(out_raw, "save_ply", path="output"),
        save_npz=_boolean(out_raw, "save_npz", path="output"),
    )

    return PipelineConfig(
        config_path=resolved_path,
        source=source_cfg,
        geometry=geom_cfg,
        preprocessing=prep_cfg,
        output=output_cfg,
    )


__all__ = [
    "ConfigError",
    "DEFAULT_PIPELINE_CONFIG_PATH",
    "GeometryConfig",
    "OutputConfig",
    "PipelineConfig",
    "PreprocessingConfig",
    "SourceConfig",
    "SourceType",
    "load_named_transform",
    "load_pipeline_config",
]
