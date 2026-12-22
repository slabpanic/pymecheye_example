"""护栏裁剪、工作台平面拟合剔除、三维去噪、干净点云与黑底图预处理。

算法与 ``ai_trim`` 感知前置预处理保持一致：
1. 左右护栏线性裁剪线屏蔽两侧区域；
2. 利用 ``T_robot_base_mecheye_camera`` 将 0.5 mm 体素点云变换至机器人基座系；
3. 按基座 ``Z`` 底部分位筛选候选点，执行确定性 RANSAC + 迭代协方差 EIGH 拟合工作台平面；
4. 剔除台面及以下、护栏外与相机近场杂点，生成去噪前二维掩码 ``image_object_mask``；
5. 调用三维悬空物理不变量去噪剔除浮空鬼影与孤立微尘，得到最终 ``object_mask``；
6. 分别提取去噪后的干净三维点云，以及将非物体像素置黑的黑底图。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from typing import Any

import numpy as np

from .cloud_native import voxel_3d_connected_components_f64
from .contracts import (
    CameraFrame,
    DownsampledPointCloud,
    SupportPlane,
)
from .denoising import (
    PointCloudDenoisingError,
    PointCloudDenoisingParameters,
    PointCloudDenoisingResult,
    VoxelConnectedComponentsFn,
    denoise_object_point_cloud,
)

_BOUNDARY_EPSILON_MM = 1e-6
_SUPPORT_PLANE_RANSAC_HYPOTHESES = 128


class PreprocessingError(Exception):
    """护栏裁剪、外参校验、工作台平面拟合或掩码生成失败时抛出。"""


def validate_transform(
    matrix: np.ndarray,
    *,
    name: str = "T_a_b",
    atol: float = 1e-6,
    homogeneous_atol: float = 1e-9,
) -> np.ndarray:
    """校验并返回 ``float64`` 4×4 刚体齐次变换矩阵副本。

    参数
    ----
    matrix : numpy.ndarray
        待校验齐次变换矩阵。
    name : str
        异常消息中的变换名称。
    atol : float
        旋转矩阵正交性与行列式 ``+1`` 容差。
    homogeneous_atol : float
        齐次末行 ``[0, 0, 0, 1]`` 容差。

    返回
    ----
    numpy.ndarray
        形状为 ``(4, 4)`` 的 ``float64`` 副本。

    异常
    ----
    PreprocessingError
        矩阵形状、有限值、末行或 ``SO(3)`` 约束不合法时抛出。
    """
    value = np.asarray(matrix, dtype=np.float64)
    if value.shape != (4, 4):
        raise PreprocessingError(f"{name} 形状必须为 (4, 4)，当前为 {value.shape}")
    if not np.isfinite(value).all():
        raise PreprocessingError(f"{name} 包含 NaN 或 Inf")
    if not np.allclose(
        value[3],
        [0.0, 0.0, 0.0, 1.0],
        atol=homogeneous_atol,
        rtol=0.0,
    ):
        raise PreprocessingError(f"{name} 齐次矩阵末行不合法")
    rot = value[:3, :3]
    if not np.allclose(rot.T @ rot, np.eye(3), rtol=0.0, atol=atol):
        raise PreprocessingError(f"{name} 旋转矩阵不正交")
    det = float(np.linalg.det(rot))
    if abs(det - 1.0) > atol:
        raise PreprocessingError(f"{name} 旋转矩阵行列式应为 1，当前为 {det}")
    return value.copy()


def _is_uint32(value: object) -> bool:
    """判断值是否为 ``[0, 2**32)`` 范围内的整数。"""
    return (
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, np.integer))
        and 0 <= int(value) < 2**32
    )


def _update_array_digest(digest: Any, name: str, value: np.ndarray) -> None:
    """将数组名称、dtype、形状与 C 连续原始字节加入 SHA-256 摘要。"""
    array = np.ascontiguousarray(value)
    digest.update(name.encode("ascii") + b"\0")
    digest.update(str(array.dtype).encode("ascii") + b"\0")
    digest.update(json.dumps(array.shape, separators=(",", ":")).encode("ascii"))
    digest.update(b"\0")
    digest.update(memoryview(array))


def camera_frame_fingerprint(frame: CameraFrame) -> str:
    """计算与 ``ai_trim`` 一致的输入帧 SHA-256 指纹，用于派生确定性随机种子。

    参数
    ----
    frame : CameraFrame
        包含同步图像和有组织点云的相机帧。

    返回
    ----
    str
        64 位小写十六进制 SHA-256 指纹。

    异常
    ----
    PreprocessingError
        帧缺少点云或 ``capture_id`` 时抛出。
    """
    if not frame.capture_id.strip() or frame.points_mm is None:
        raise PreprocessingError("可复现指纹要求帧包含 capture_id 和有组织点云")
    identity = {
        "capture_id": frame.capture_id,
        "device": asdict(frame.device),
        "image_profile": asdict(frame.image_profile),
        "points_frame_id": frame.points_frame_id,
        "points_pixel_grid_id": frame.points_pixel_grid_id,
    }
    identity_bytes = json.dumps(
        identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    digest = hashlib.sha256(b"ai_trim.camera_frame_fingerprint.v1\0")
    digest.update(identity_bytes)
    _update_array_digest(digest, "image", np.asarray(frame.image))
    _update_array_digest(digest, "organized_points_mm", np.asarray(frame.points_mm))
    return digest.hexdigest()


def derive_stage_seed(
    base_seed: int,
    source_fingerprint: str,
    stage_name: str,
) -> int:
    """按基础种子、来源指纹和阶段名派生确定性 uint32 种子（与 ``ai_trim`` 一致）。

    参数
    ----
    base_seed : int
        配置基础种子，位于 ``[0, 2**32)``。
    source_fingerprint : str
        64 位小写十六进制帧指纹。
    stage_name : str
        逻辑阶段名称。

    返回
    ----
    int
        派生得到的 uint32 整数种子。

    异常
    ----
    PreprocessingError
        参数不合法时抛出。
    """
    if not _is_uint32(base_seed):
        raise PreprocessingError("基础随机种子必须位于 [0, 2**32) 且为整数")
    if len(source_fingerprint) != 64 or any(
        ch not in "0123456789abcdef" for ch in source_fingerprint
    ):
        raise PreprocessingError("来源指纹必须是 64 位小写 SHA-256")
    if not stage_name.strip():
        raise PreprocessingError("阶段名不能为空")
    payload = f"ai_trim.stage_seed.v1:{int(base_seed)}:{source_fingerprint}:{stage_name}".encode(
        "ascii"
    )
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**32)


@dataclass(frozen=True)
class GuardrailCropParameters:
    """按图像左右边界定义两条纵向护栏裁剪线的参数。"""

    left_top_remove_distance_px: float = 0.0
    """左侧上端裁剪线距图像左边界的距离，单位 px"""
    left_bottom_remove_distance_px: float = 0.0
    """左侧下端裁剪线距图像左边界的距离，单位 px"""
    right_top_remove_distance_px: float = 0.0
    """右侧上端裁剪线距图像右边界的距离，单位 px"""
    right_bottom_remove_distance_px: float = 0.0
    """右侧下端裁剪线距图像右边界的距离，单位 px"""

    def as_metadata(self) -> dict[str, float]:
        """返回可序列化的护栏裁剪参数字典。"""
        return {
            "left_top_remove_distance_px": float(self.left_top_remove_distance_px),
            "left_bottom_remove_distance_px": float(
                self.left_bottom_remove_distance_px
            ),
            "right_top_remove_distance_px": float(self.right_top_remove_distance_px),
            "right_bottom_remove_distance_px": float(
                self.right_bottom_remove_distance_px
            ),
        }


@dataclass(frozen=True)
class SupportPlaneParameters:
    """工作台平面拟合、平面剔除及相机近场过滤参数。"""

    bottom_quantile: float = 0.35
    """按基座 Z 取最低候选点的分位数"""
    distance_threshold_mm: float = 3.0
    """工作台平面内点距离阈值，单位 mm"""
    minimum_inlier_count: int = 100
    """0.5 mm 平面拟合点云要求的最少内点数"""
    max_tilt_rad: float = math.radians(11.46)
    """工作台法向与基座 +Z 的最大允许夹角，单位 rad"""
    object_minimum_height_above_plane_mm: float = 10.0
    """剔除工作台后保留工件点的最小离台高度，单位 mm"""
    minimum_camera_z_mm: float = 1000.0
    """过滤相机光心到该相机 ``+Z`` 深度范围内的近场点，单位 mm"""


@dataclass(frozen=True)
class SupportPlaneEstimate:
    """工作台平面拟合、平面删除及三维去噪后的完整掩码结果。"""

    normal_robot_base: np.ndarray
    """工作台平面朝向机器人基座 ``+Z`` 的单位法向量"""
    offset_robot_base: float
    """平面方程 ``dot(normal_robot_base, point) + offset_robot_base = 0`` 的偏移，单位 mm"""
    inlier_count: int
    """确定性 RANSAC + 迭代协方差精修最终工作台内点数"""
    guardrail_keep_mask: np.ndarray = field(repr=False)
    """两条护栏裁剪线之间保留的有组织像素掩码"""
    image_object_mask: np.ndarray = field(repr=False)
    """去噪前的 ``(h, w)`` 物体掩码（已去除护栏、工作台和相机近场）"""
    object_mask: np.ndarray = field(repr=False)
    """去噪后的 ``(h, w)`` 干净物体掩码"""
    robot_base_frame_id: str = "robot_base"
    """平面方程所属的机器人基座坐标系标识"""
    denoising_result: PointCloudDenoisingResult | None = field(
        default=None, repr=False, compare=False
    )
    """三维浮空鬼影与孤立微尘去噪审计摘要"""

    def as_support_plane(self) -> SupportPlane:
        """转换为纯工作台平面契约。"""
        return SupportPlane(
            frame_id=self.robot_base_frame_id,
            normal_robot_base=self.normal_robot_base,
            offset_robot_base=self.offset_robot_base,
            inlier_count=self.inlier_count,
        )


def build_guardrail_middle_mask(
    source_shape_hw: tuple[int, int],
    parameters: GuardrailCropParameters,
) -> np.ndarray:
    """按上下端距离线性插值生成保留图像中间区域的掩码。

    参数
    ----
    source_shape_hw : tuple[int, int]
        原始图像或有组织点云的 ``(height, width)``。
    parameters : GuardrailCropParameters
        左右裁剪线在图像上下端距边界的像素距离。

    返回
    ----
    numpy.ndarray
        形状为 ``(height, width)`` 的布尔掩码；两条线之间（含边界）的像素为 ``True``。

    异常
    ----
    PreprocessingError
        图像尺寸、距离或两条裁剪线不满足几何约束时抛出。
    """
    if len(source_shape_hw) != 2 or any(
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or int(value) <= 0
        for value in source_shape_hw
    ):
        raise PreprocessingError("护栏裁剪图像尺寸必须是两个正整数")
    height, width = (int(value) for value in source_shape_hw)
    distances = np.asarray(
        [
            parameters.left_top_remove_distance_px,
            parameters.left_bottom_remove_distance_px,
            parameters.right_top_remove_distance_px,
            parameters.right_bottom_remove_distance_px,
        ],
        dtype=np.float64,
    )
    if not np.isfinite(distances).all() or np.any(distances < 0.0):
        raise PreprocessingError("护栏裁剪距离必须是非负有限数")
    if np.any(distances > width - 1):
        raise PreprocessingError(f"护栏裁剪距离不能超过图像宽度像素范围: width={width}")
    if (
        distances[0] + distances[2] > width - 1
        or distances[1] + distances[3] > width - 1
    ):
        raise PreprocessingError("左右护栏裁剪线必须保留至少一个中间像素")

    row_ratio = np.linspace(0.0, 1.0, height, dtype=np.float64)
    left_x = distances[0] + (distances[1] - distances[0]) * row_ratio
    right_x = (width - 1.0 - distances[2]) + (
        width - 1.0 - distances[3] - (width - 1.0 - distances[2])
    ) * row_ratio
    columns = np.arange(width, dtype=np.float64)[None, :]
    return (columns >= left_x[:, None]) & (columns <= right_x[:, None])


def _sample_support_plane_hypotheses(
    sampled_triples_f64: np.ndarray,
    minimum_normal_z: float,
) -> tuple[list[np.ndarray], list[float]]:
    """由随机三点组构造满足倾角门控的候选平面法向与偏移。"""
    valid_normals: list[np.ndarray] = []
    valid_offsets: list[float] = []
    for triple in sampled_triples_f64:
        first, second, third = triple[0], triple[1], triple[2]
        normal = np.cross(second - first, third - first)
        normal_norm = float(np.linalg.norm(normal))
        if normal_norm <= _BOUNDARY_EPSILON_MM:
            continue
        normal /= normal_norm
        if normal[2] < 0.0:
            normal *= -1.0
        if normal[2] < minimum_normal_z:
            continue
        valid_normals.append(normal)
        valid_offsets.append(-float(np.dot(normal, first)))
    return valid_normals, valid_offsets


def _plane_from_covariance(
    covariance: np.ndarray,
    center: np.ndarray,
    *,
    label: str,
) -> tuple[np.ndarray, float]:
    """由 ``3×3`` 对称协方差矩阵提取最小特征向量并定向至基座 ``+Z``。"""
    eigvals, eigvecs = np.linalg.eigh(covariance)
    second_singular = math.sqrt(max(float(eigvals[1]), 0.0))
    if second_singular <= _BOUNDARY_EPSILON_MM:
        raise PreprocessingError(label)
    fitted_normal = eigvecs[:, 0].copy()
    if fitted_normal[2] < 0.0:
        fitted_normal *= -1.0
    fitted_normal /= np.linalg.norm(fitted_normal)
    fitted_offset = -float(np.dot(fitted_normal, center))
    return fitted_normal, fitted_offset


def _refine_support_plane_iteratively(
    initial_normal: np.ndarray,
    initial_offset: float,
    *,
    fit_eigh_fn: Callable[[np.ndarray, str], tuple[np.ndarray, float]],
    inliers_fn: Callable[[np.ndarray, float], np.ndarray],
    parameters: SupportPlaneParameters,
) -> tuple[np.ndarray, float, int]:
    """执行最多 8 轮协方差迭代精修，并执行最终内点数与最大倾角硬门控。"""
    normal = initial_normal
    offset = initial_offset
    inliers = inliers_fn(normal, offset)
    converged = False
    for _iteration in range(8):
        if int(np.count_nonzero(inliers)) < parameters.minimum_inlier_count:
            break
        refined_normal, refined_offset = fit_eigh_fn(
            inliers, "工作台平面候选在二维范围内退化"
        )
        updated = inliers_fn(refined_normal, refined_offset)
        if int(np.count_nonzero(updated)) < parameters.minimum_inlier_count:
            break
        normal = refined_normal
        offset = refined_offset
        if np.array_equal(updated, inliers):
            inliers = updated
            converged = True
            break
        inliers = updated

    if not converged:
        normal, offset = fit_eigh_fn(inliers, "工作台平面最终内点在二维范围内退化")
        inliers = inliers_fn(normal, offset)
    inlier_count = int(np.count_nonzero(inliers))
    if inlier_count < parameters.minimum_inlier_count:
        raise PreprocessingError(
            f"工作台平面内点不足: {inlier_count} < {parameters.minimum_inlier_count}"
        )
    tilt = math.acos(float(np.clip(normal[2], -1.0, 1.0)))
    if tilt > parameters.max_tilt_rad:
        raise PreprocessingError(
            f"工作台平面倾角超过限制: {tilt:.6f} > {parameters.max_tilt_rad:.6f} rad"
        )
    return normal, offset, inlier_count


def _fit_support_plane(
    fit_points: np.ndarray,
    parameters: SupportPlaneParameters,
    *,
    random_seed: int = 0,
) -> tuple[np.ndarray, float, int]:
    """在 0.5 mm 点云底部分位候选中执行确定性 RANSAC + 迭代协方差 EIGH 平面拟合。"""
    if len(fit_points) < parameters.minimum_inlier_count:
        raise PreprocessingError("平面拟合点云点数少于工作台平面最少内点数")
    cutoff = float(np.quantile(fit_points[:, 2], parameters.bottom_quantile))
    candidates = fit_points[fit_points[:, 2] <= cutoff]
    if len(candidates) < parameters.minimum_inlier_count:
        raise PreprocessingError("基座 Z 底部分位候选不足以拟合工作台平面")
    if not _is_uint32(random_seed):
        raise PreprocessingError("工作台平面 RANSAC random_seed 必须位于 [0, 2**32)")

    rng = np.random.default_rng(int(random_seed))
    hypothesis_count = min(
        _SUPPORT_PLANE_RANSAC_HYPOTHESES,
        len(candidates) // 3,
    )
    sampled_indices = rng.choice(
        len(candidates),
        size=hypothesis_count * 3,
        replace=False,
        shuffle=False,
    ).reshape(hypothesis_count, 3)
    minimum_normal_z = math.cos(parameters.max_tilt_rad)
    valid_normals, valid_offsets = _sample_support_plane_hypotheses(
        candidates[sampled_indices], minimum_normal_z
    )

    best_count = 0
    best_normal: np.ndarray | None = None
    best_offset = 0.0
    threshold = float(parameters.distance_threshold_mm)
    if valid_normals:
        normals_mat = np.asarray(valid_normals, dtype=np.float64)
        offsets_vec = np.asarray(valid_offsets, dtype=np.float64)
        counts = np.zeros(len(valid_normals), dtype=np.int64)
        for chunk_start in range(0, len(candidates), 65536):
            chunk = candidates[chunk_start : chunk_start + 65536]
            distances = np.abs(chunk @ normals_mat.T + offsets_vec)
            counts += np.count_nonzero(distances <= threshold, axis=0)
        best_idx = int(np.argmax(counts))
        best_count = int(counts[best_idx])
        best_normal = normals_mat[best_idx].copy()
        best_offset = float(offsets_vec[best_idx])

    if best_normal is None or best_count < parameters.minimum_inlier_count:
        raise PreprocessingError(
            f"工作台平面 RANSAC 内点不足: {best_count} < {parameters.minimum_inlier_count}"
        )

    def _fit_plane_eigh_cpu(
        inlier_mask: np.ndarray,
        label: str,
    ) -> tuple[np.ndarray, float]:
        values = candidates[inlier_mask]
        center = values.mean(axis=0)
        centered = values - center
        return _plane_from_covariance(centered.T @ centered, center, label=label)

    def _inliers_cpu(n_vec: np.ndarray, off_val: float) -> np.ndarray:
        return np.abs(candidates @ n_vec + off_val) <= threshold

    return _refine_support_plane_iteratively(
        best_normal,
        best_offset,
        fit_eigh_fn=_fit_plane_eigh_cpu,
        inliers_fn=_inliers_cpu,
        parameters=parameters,
    )


def estimate_support_plane(
    cloud: DownsampledPointCloud,
    t_robot_base_camera: np.ndarray,
    support_plane_parameters: SupportPlaneParameters,
    guardrail_crop: GuardrailCropParameters | None = None,
    *,
    robot_base_frame_id: str = "robot_base",
    random_seed: int = 0,
    point_cloud_denoising: PointCloudDenoisingParameters | None = None,
    voxel_cc_fn: VoxelConnectedComponentsFn | None = voxel_3d_connected_components_f64,
) -> SupportPlaneEstimate:
    """在一次全帧体素点云上完成护栏裁剪、工作台平面拟合剔除与三维浮空去噪。

    参数
    ----
    cloud : DownsampledPointCloud
        一次全帧体素点云与源像素双向映射。
    t_robot_base_camera : numpy.ndarray
        相机系到机器人基座系的 4×4 齐次变换矩阵（单位 mm）。
    support_plane_parameters : SupportPlaneParameters
        工作台拟合、离台高度与相机近场过滤参数。
    guardrail_crop : GuardrailCropParameters | None
        左右护栏裁剪线参数；未提供时默认四边均不裁剪。
    robot_base_frame_id : str
        工作台平面输出所属的机器人基座坐标系标识。
    random_seed : int
        工作台平面 RANSAC 随机种子。
    point_cloud_denoising : PointCloudDenoisingParameters | None
        三维点云浮空鬼影与孤立微尘去噪参数；未提供时使用默认配置。
    voxel_cc_fn : VoxelConnectedComponentsFn | None
        可选的原生 C++ 三维体素连通分量函数；不可用时自动回退 Python。

    返回
    ----
    SupportPlaneEstimate
        工作台平面参数、护栏裁剪掩码、去噪前后物体掩码及去噪审计摘要。

    异常
    ----
    PreprocessingError
        点云为空、外参不合法、平面拟合失败或去噪失败时抛出。
    """
    points = np.asarray(cloud.points_mm, dtype=np.float64)
    if points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 3:
        raise PreprocessingError("工作台预处理要求至少三个 (n, 3) 体素点")
    height, width = cloud.source_shape_hw
    original_point_count = height * width
    representative_indices = np.asarray(
        cloud.original_flat_index_by_point, dtype=np.int64
    )
    reverse_mapping = np.asarray(
        cloud.point_index_by_original_flat_index, dtype=np.int64
    )
    if representative_indices.shape != (len(points),) or reverse_mapping.shape != (
        original_point_count,
    ):
        raise PreprocessingError("全帧体素点云与源像素双向映射形状不一致")

    transform = validate_transform(
        t_robot_base_camera,
        name="工作台预处理 T_robot_base_camera",
    )
    rotation = transform[:3, :3]

    crop_parameters = guardrail_crop or GuardrailCropParameters()
    guardrail_keep_mask = build_guardrail_middle_mask((height, width), crop_parameters)
    source_guardrail_mask = guardrail_keep_mask.reshape(-1)
    valid_source_mapping = reverse_mapping >= 0
    valid_and_guardrail = valid_source_mapping & source_guardrail_mask
    point_guardrail_mask = np.zeros(len(points), dtype=bool)
    point_guardrail_mask[reverse_mapping[valid_and_guardrail]] = True
    if not np.any(point_guardrail_mask):
        raise PreprocessingError("护栏裁剪后没有有效三维点")

    minimum_camera_z_mm = float(support_plane_parameters.minimum_camera_z_mm)
    if not np.isfinite(minimum_camera_z_mm) or minimum_camera_z_mm < 0.0:
        raise PreprocessingError("相机 Z 深度过滤下限必须是非负有限值")

    points_base = points @ rotation.T + transform[:3, 3]
    plane_normal, plane_offset, inlier_count = _fit_support_plane(
        points_base[point_guardrail_mask],
        support_plane_parameters,
        random_seed=random_seed,
    )
    point_heights = points_base @ plane_normal + plane_offset
    object_point_mask = (
        point_guardrail_mask
        & (points[:, 2] > minimum_camera_z_mm)
        & (
            point_heights
            > float(support_plane_parameters.object_minimum_height_above_plane_mm)
        )
    )

    raw_source_object_mask = np.zeros(original_point_count, dtype=bool)
    raw_source_object_mask[valid_and_guardrail] = object_point_mask[
        reverse_mapping[valid_and_guardrail]
    ]
    image_object_mask_hw = raw_source_object_mask.reshape((height, width))

    denoising_params = point_cloud_denoising or PointCloudDenoisingParameters()
    try:
        denoising_result = denoise_object_point_cloud(
            points_camera_mm=points,
            valid_guardrail_voxel_mask=point_guardrail_mask,
            object_point_mask=object_point_mask,
            object_points_base_mm=points_base[object_point_mask],
            object_heights_mm=point_heights[object_point_mask],
            original_flat_index_by_point=representative_indices,
            point_index_by_original_flat_index=reverse_mapping,
            source_shape_hw=(height, width),
            minimum_camera_z_mm=minimum_camera_z_mm,
            parameters=denoising_params,
            voxel_cc_fn=voxel_cc_fn,
        )
    except PointCloudDenoisingError as exc:
        raise PreprocessingError(f"工作台物体点云去噪失败: {exc}") from exc

    kept_point_mask = denoising_result.kept_object_point_mask
    if (
        denoising_result.kept_object_point_count
        != denoising_result.input_object_point_count
    ):
        source_object_mask = np.zeros(original_point_count, dtype=bool)
        source_object_mask[valid_and_guardrail] = kept_point_mask[
            reverse_mapping[valid_and_guardrail]
        ]
        object_mask_hw = source_object_mask.reshape((height, width))
    else:
        object_mask_hw = image_object_mask_hw

    return SupportPlaneEstimate(
        normal_robot_base=plane_normal,
        offset_robot_base=plane_offset,
        inlier_count=inlier_count,
        guardrail_keep_mask=guardrail_keep_mask,
        image_object_mask=image_object_mask_hw,
        object_mask=object_mask_hw,
        robot_base_frame_id=robot_base_frame_id,
        denoising_result=denoising_result,
    )


def build_clean_cloud(
    cloud: DownsampledPointCloud,
    object_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """按去除护栏、工作台、近场及三维噪点后的物体掩码提取干净点云与 RGB 颜色。

    参数
    ----
    cloud : DownsampledPointCloud
        一次全帧体素点云。
    object_mask : numpy.ndarray
        形状为 ``(h, w)`` 的物体像素布尔掩码。

    返回
    ----
    tuple[numpy.ndarray, numpy.ndarray]
        ``(clean_points_mm, clean_colors_rgb)``，坐标系为相机系，长度单位 mm。

    异常
    ----
    PreprocessingError
        掩码形状与源像素网格不一致时抛出。
    """
    mask = np.asarray(object_mask, dtype=bool)
    if mask.shape != cloud.source_shape_hw:
        raise PreprocessingError("干净点云掩码与源像素网格形状不一致")
    representative_indices = np.asarray(
        cloud.original_flat_index_by_point, dtype=np.int64
    )
    keep = mask.reshape(-1)[representative_indices]
    return cloud.points_mm[keep].copy(), cloud.colors_rgb[keep].copy()


def mask_non_object_pixels(
    image_bgr: np.ndarray,
    object_mask: np.ndarray,
) -> np.ndarray:
    """将非物体区域（护栏外、工作台平面、相机近场及可选去噪簇）置黑生成黑底图。

    参数
    ----
    image_bgr : numpy.ndarray
        3 通道 BGR uint8 原始深度源图，形状 ``(h, w, 3)``。
    object_mask : numpy.ndarray
        形状为 ``(h, w)`` 的物体像素布尔掩码；``False`` 位置像素置为 0。

    返回
    ----
    numpy.ndarray
        连续存储的 3 通道 BGR uint8 黑底图副本。

    异常
    ----
    PreprocessingError
        图像通道数或掩码尺寸不合法时抛出。
    """
    image = np.asarray(image_bgr)
    mask = np.asarray(object_mask, dtype=bool)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise PreprocessingError("黑底图输入必须是 uint8 BGR 三通道数组")
    if mask.shape != image.shape[:2]:
        raise PreprocessingError(
            f"物体掩码形状与源图不一致: {mask.shape} != {image.shape[:2]}"
        )
    masked = np.ascontiguousarray(image.copy())
    masked[~mask] = 0
    return masked


__all__ = [
    "GuardrailCropParameters",
    "PreprocessingError",
    "SupportPlaneEstimate",
    "SupportPlaneParameters",
    "build_clean_cloud",
    "build_guardrail_middle_mask",
    "camera_frame_fingerprint",
    "derive_stage_seed",
    "estimate_support_plane",
    "mask_non_object_pixels",
    "validate_transform",
]
