"""相机同步帧、体素点云、工作台平面与干净场景输出的数据契约。"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from .denoising import PointCloudDenoisingResult

BlackBgMaskMode = Literal["pre_denoising", "post_denoising"]


class DataContractError(Exception):
    """共享数据数组、坐标系或元数据不满足契约时抛出。"""


def _validate_source_image(
    image: np.ndarray,
    profile: StreamProfile,
    *,
    label: str,
) -> None:
    """校验源图符合 uint8 灰度/BGR/BGRA 及 StreamProfile 分辨率契约。"""
    if image.ndim not in (2, 3):
        raise DataContractError(f"{label}形状不合法: {image.shape}")
    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise DataContractError(f"{label}通道数必须为 3 或 4: {image.shape}")
    if image.dtype != np.uint8:
        raise DataContractError(f"{label} dtype 必须为 uint8，当前为 {image.dtype}")
    expected_shape = (profile.height_px, profile.width_px)
    if image.shape[:2] != expected_shape:
        raise DataContractError(
            f"{label}形状 {image.shape[:2]} 与 profile {expected_shape} 不一致"
        )


def validate_point_cloud_with_colors(
    points_mm: object,
    colors_rgb: object,
    *,
    label: str,
    validate_values: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """规整并校验 ``(n, 3)`` 点云坐标（``float64``）与 ``[0, 1]`` RGB 颜色。

    参数
    ----
    points_mm : object
        点云坐标数组，转换为 ``float64``，单位 mm。
    colors_rgb : object
        颜色数组；保留 ``float32`` / ``float64``，其余转为 ``float32``。
    label : str
        异常消息标签。
    validate_values : bool
        是否执行全数组有限值与 ``[0, 1]`` 范围扫描。

    返回
    ----
    tuple[numpy.ndarray, numpy.ndarray]
        规整后的 ``(points_mm, colors_rgb)``。

    异常
    ----
    DataContractError
        形状、有限性或颜色范围不合法时抛出。
    """
    points = np.asarray(points_mm, dtype=np.float64)
    colors = np.asarray(colors_rgb)
    if colors.dtype not in (np.float32, np.float64):
        colors = np.asarray(colors, dtype=np.float32)
    if points.ndim != 2 or points.shape[1:] != (3,):
        raise DataContractError(
            f"{label} 点数组形状必须为 (n, 3)，当前为 {points.shape}"
        )
    if colors.shape != points.shape:
        raise DataContractError(
            f"{label} 颜色形状应为 {points.shape}，当前为 {colors.shape}"
        )
    if validate_values:
        if not (np.isfinite(points).all() and np.isfinite(colors).all()):
            raise DataContractError(f"{label} 点或颜色包含 NaN/Inf")
        if np.any(colors < 0.0) or np.any(colors > 1.0):
            raise DataContractError(f"{label} 颜色必须位于 [0, 1]")
    return points, colors


@dataclass(frozen=True)
class DeviceIdentity:
    """采集设备的稳定身份和软件版本。"""

    device_type: str
    """设备类型，例如 ``mecheye``"""
    model: str
    """设备型号；无法读取时显式写 ``unknown``"""
    serial_number: str
    """设备序列号；无法读取时为空字符串"""
    firmware_version: str
    """固件版本；无法读取时写 ``unknown``"""
    sdk_version: str
    """SDK 版本；无法读取时写 ``unknown``"""
    metadata: dict[str, object] = field(default_factory=dict)
    """其他可序列化设备信息"""

    def __post_init__(self) -> None:
        if not self.device_type.strip():
            raise DataContractError("设备类型 device_type 不能为空")


@dataclass(frozen=True)
class StreamProfile:
    """一路相机图像流的采集参数与网格标识。"""

    stream_name: str
    """流名称，例如 ``depth_source_2d``"""
    width_px: int
    """图像宽度，单位 px"""
    height_px: int
    """图像高度，单位 px"""
    fps: int | None
    """帧率；设备未提供时为 ``None``"""
    pixel_format: str
    """像素格式"""
    frame_id: str
    """成像坐标系标识"""
    pixel_grid_id: str
    """像素网格标识，用于校验图像与有组织点云直接对齐"""

    def __post_init__(self) -> None:
        if not self.stream_name.strip() or not self.pixel_format.strip():
            raise DataContractError("stream_name 和 pixel_format 不能为空")
        if self.width_px <= 0 or self.height_px <= 0:
            raise DataContractError(
                f"stream {self.stream_name!r} 分辨率必须为正数，"
                f"当前为 {self.width_px}×{self.height_px}"
            )
        if not self.frame_id.strip() or not self.pixel_grid_id.strip():
            raise DataContractError(
                f"stream {self.stream_name!r} 缺少 frame_id 或 pixel_grid_id"
            )
        if self.fps is not None and self.fps <= 0:
            raise DataContractError(f"stream {self.stream_name!r} fps 必须为正数")


@dataclass
class CameraFrame:
    """深度源二维图像与同像素网格有组织点云的一次同步采集。"""

    capture_id: str
    """本次采集的唯一标识"""
    device: DeviceIdentity
    """采集设备身份"""
    image: np.ndarray = field(repr=False)
    """深度源二维图像（uint8 灰度/BGR/BGRA）"""
    image_profile: StreamProfile
    """图像的 stream profile"""
    points_mm: np.ndarray | None = field(repr=False)
    """形状为 ``(h, w, 3)`` 的有组织点云，相机系，单位 mm，无效点为 ``NaN``"""
    points_frame_id: str | None
    """点云所属坐标系标识"""
    points_pixel_grid_id: str | None
    """有组织点云的像素网格标识"""
    depth_mm: np.ndarray | None = field(default=None, repr=False)
    """可选深度图，单位 mm，无效值为 ``NaN``"""
    depth_frame_id: str | None = None
    """深度图所属坐标系标识"""
    depth_pixel_grid_id: str | None = None
    """深度图的像素网格标识"""
    device_timestamp_us: int | None = None
    """设备时间戳，单位 μs"""
    host_monotonic_start_ns: int = 0
    """主机单调时钟下的采集开始时刻，单位 ns"""
    host_monotonic_end_ns: int = 0
    """主机单调时钟下的采集结束时刻，单位 ns"""
    frame_index: int | None = None
    """设备帧序号"""
    camera_parameters: dict[str, object] = field(default_factory=dict, repr=False)
    """相机内参、畸变等可序列化参数"""
    metadata: dict[str, object] = field(default_factory=dict)
    """额外采集元数据"""

    def __post_init__(self) -> None:
        self.image = np.asarray(self.image)
        if self.points_mm is not None:
            self.points_mm = np.asarray(self.points_mm)
        if self.depth_mm is not None:
            self.depth_mm = np.asarray(self.depth_mm)

        if not self.capture_id.strip():
            raise DataContractError("CameraFrame.capture_id 不能为空")
        _validate_source_image(
            self.image,
            self.image_profile,
            label="采集图像",
        )
        if self.host_monotonic_start_ns < 0:
            raise DataContractError("主机采集开始时刻不能为负数")
        if self.host_monotonic_end_ns < self.host_monotonic_start_ns:
            raise DataContractError("主机采集结束时刻早于开始时刻")
        if self.device_timestamp_us is not None and self.device_timestamp_us < 0:
            raise DataContractError("设备时间戳不能为负数")
        if self.frame_index is not None and self.frame_index < 0:
            raise DataContractError("设备帧序号不能为负数")
        self._validate_points()
        self._validate_depth()

    def _validate_points(self) -> None:
        """校验有组织点云的形状、有限值约定和坐标标识。"""
        if self.points_mm is None:
            if (
                self.points_frame_id is not None
                or self.points_pixel_grid_id is not None
            ):
                raise DataContractError("点云缺失时不能声明点云坐标系或像素网格")
            return
        if self.points_mm.ndim != 3 or self.points_mm.shape[2] != 3:
            raise DataContractError(
                f"有组织点云形状必须为 (h, w, 3)，当前为 {self.points_mm.shape}"
            )
        if not self.points_frame_id or not self.points_pixel_grid_id:
            raise DataContractError("存在点云时必须记录点云坐标系和像素网格")
        if np.isinf(self.points_mm).any():
            raise DataContractError("有组织点云包含 Inf；无效点应统一使用 NaN")

    def _validate_depth(self) -> None:
        """校验可选深度图及其坐标标识。"""
        if self.depth_mm is None:
            if self.depth_frame_id is not None or self.depth_pixel_grid_id is not None:
                raise DataContractError("深度图缺失时不能声明深度坐标系或像素网格")
            return
        if self.depth_mm.ndim != 2:
            raise DataContractError(
                f"深度图形状必须为 (h, w)，当前为 {self.depth_mm.shape}"
            )
        if np.isinf(self.depth_mm).any():
            raise DataContractError("深度图包含 Inf；无效深度应统一使用 NaN")
        if not self.depth_frame_id or not self.depth_pixel_grid_id:
            raise DataContractError("存在深度图时必须记录深度坐标系和像素网格")

    def require_direct_point_mapping(self) -> None:
        """确认二维图像与有组织点云可直接按像素一一映射。

        异常
        ----
        DataContractError
            点云缺失、像素网格不同或图像与点云高宽不一致时抛出。
        """
        if self.points_mm is None:
            raise DataContractError(f"采集 {self.capture_id} 没有有组织点云")
        if self.image_profile.pixel_grid_id != self.points_pixel_grid_id:
            raise DataContractError(
                f"采集 {self.capture_id} 的图像网格 "
                f"{self.image_profile.pixel_grid_id!r} 与点云网格 "
                f"{self.points_pixel_grid_id!r} 不一致"
            )
        if self.image.shape[:2] != self.points_mm.shape[:2]:
            raise DataContractError(
                f"采集 {self.capture_id} 的图像形状 {self.image.shape[:2]} "
                f"与点云形状 {self.points_mm.shape[:2]} 不一致"
            )


@dataclass
class DownsampledPointCloud:
    """一次全帧体素点云及其与原始有组织像素的双向映射。"""

    capture_id: str
    """来源采集 ID"""
    points_mm: np.ndarray = field(repr=False)
    """按体素键字典序排列的体素质心，形状 ``(n, 3)``，单位 mm"""
    colors_rgb: np.ndarray = field(repr=False)
    """体素平均 RGB 颜色，形状 ``(n, 3)``，取值位于 ``[0, 1]``"""
    original_flat_index_by_point: np.ndarray = field(repr=False)
    """每个体素点的确定性源像素代表扁平索引，形状 ``(n,)``"""
    point_index_by_original_flat_index: np.ndarray = field(repr=False)
    """源像素扁平索引到体素点的反向映射，无效像素为 ``-1``"""
    voxel_keys: np.ndarray = field(repr=False)
    """与 ``points_mm`` 同序的整型三维体素键，形状 ``(n, 3)``"""
    source_shape_hw: tuple[int, int]
    """原始有组织点云的 ``(height, width)``"""
    points_frame_id: str
    """体素点所属坐标系标识"""
    pixel_grid_id: str
    """反向映射所属原始像素网格标识"""
    voxel_size_mm: float
    """一次全帧体素降采样边长，单位 mm"""
    valid_source_point_count: int
    """体素化前原始有组织点云中的有限非零有效点数"""
    backend: str = "cloud_native_cpp"
    """体素化后端标识"""


@dataclass(frozen=True)
class SupportPlane:
    """机器人基座坐标系下拟合得到的工作台平面方程。"""

    frame_id: str
    """平面方程所属的机器人基座坐标系标识"""
    normal_robot_base: np.ndarray
    """朝向基座 ``+Z`` 的单位平面法向量"""
    offset_robot_base: float
    """平面方程 ``dot(normal_robot_base, point) + offset_robot_base = 0`` 的偏移，单位 mm"""
    inlier_count: int
    """最终 RANSAC + 迭代协方差精修后的平面内点数"""

    @property
    def tilt_deg(self) -> float:
        """工作台法向与基座 ``+Z`` 轴的夹角，单位 deg。"""
        normal_z = float(np.clip(self.normal_robot_base[2], -1.0, 1.0))
        return math.degrees(math.acos(normal_z))

    def as_metadata(self) -> dict[str, object]:
        """返回可序列化写入 JSON 摘要的平面参数。"""
        return {
            "frame_id": self.frame_id,
            "normal_robot_base": [float(v) for v in self.normal_robot_base],
            "offset_robot_base": float(self.offset_robot_base),
            "inlier_count": int(self.inlier_count),
            "tilt_deg": round(self.tilt_deg, 6),
        }


@dataclass
class CleanSceneResult:
    """单帧取图/读取后经体素化、裁剪、删平面与去噪得到的完整结果。"""

    capture_id: str
    """来源帧唯一采集 ID"""
    source_type: Literal["mecheye", "offline"]
    """数据来源类型"""
    source_image_bgr: np.ndarray = field(repr=False)
    """归一化为 3 通道 BGR 的原始深度源图"""
    black_bg_image_bgr: np.ndarray = field(repr=False)
    """去除背景（护栏、工作台平面、相机近场，及可选去噪簇）后的黑底图（BGR uint8）"""
    downsampled_cloud: DownsampledPointCloud = field(repr=False)
    """一次全帧体素化点云及像素双向映射"""
    clean_points_mm: np.ndarray = field(repr=False)
    """干净物体点云坐标（相机系），形状 ``(m, 3)``，单位 mm"""
    clean_colors_rgb: np.ndarray = field(repr=False)
    """与 ``clean_points_mm`` 同序的 RGB 颜色，形状 ``(m, 3)``，取值 ``[0, 1]``"""
    points_frame_id: str
    """干净点云所属坐标系标识（相机系）"""
    support_plane: SupportPlane
    """拟合得到的基座系工作台平面"""
    guardrail_keep_mask: np.ndarray = field(repr=False)
    """护栏裁剪线保留区域的 ``(h, w)`` 布尔掩码"""
    image_object_mask: np.ndarray = field(repr=False)
    """去噪前的 ``(h, w)`` 物体掩码（已去除护栏、工作台平面和相机近场）"""
    object_mask: np.ndarray = field(repr=False)
    """去噪后的 ``(h, w)`` 干净物体掩码"""
    black_bg_mask_mode: BlackBgMaskMode
    """生成黑底图时实际使用的掩码模式"""
    denoising_result: PointCloudDenoisingResult
    """三维点云浮空鬼影与孤立微尘去噪审计摘要"""
    source_fingerprint: str
    """输入帧 SHA-256 指纹"""
    base_seed: int
    """配置基础随机种子"""
    support_plane_seed: int
    """派生得到的工作台 RANSAC 随机种子"""
    elapsed_s: dict[str, float] = field(default_factory=dict)
    """各处理阶段耗时（秒）"""


__all__ = [
    "BlackBgMaskMode",
    "CameraFrame",
    "CleanSceneResult",
    "DataContractError",
    "DeviceIdentity",
    "DownsampledPointCloud",
    "StreamProfile",
    "SupportPlane",
    "validate_point_cloud_with_colors",
]
