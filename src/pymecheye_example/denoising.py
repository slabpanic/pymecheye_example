"""基于单视角遮挡与悬空物理不变量的泛化三维点云去噪。

针对结构光相移解包裹/多路径反射产生的浮空鬼影条带以及台面边缘孤立微尘，
在不预设工件高度上限的前提下，联合以下物理不变量筛除空中伪障碍：

1. **三维体素 26-邻域连通分量**：将待过滤物体点云按 5.0 mm 粗体素聚类，识别宏观实体
   （主体大块与触及图像边界的截断实体）与候选小分量；
2. **孤立微尘滤除**：体素点数极少且三维脱离所有主体大块的零星散点直接剔除；
3. **纯净主体/台面二维邻域悬空高度差**：在原始有组织像素网格上屏蔽全部候选小分量
   （防止多层相移鬼影互相掩护），仅以「主体大块 + 工作台」作为纯净参考面，计算小分量
   最低点相对周围参考面最高点的垂直悬空净距，剔除满足小体积、三维脱离主体和显著正悬空
   净距的浮空鬼影。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

import numpy as np
from loguru import logger
from scipy.ndimage import binary_dilation, label as ndimage_label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components as sparse_connected_components
from scipy.spatial import cKDTree

PointCloudDenoisingMode = Literal["floating_cluster_filter", "none"]
RemovedClusterReason = Literal["floating_artifact", "isolated_dust"]

VoxelConnectedComponentsFn = Callable[
    [np.ndarray, float],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray] | None,
]

_DENSE_GRID_MAX_VOXELS = 8_000_000
_IMAGE_BORDER_MARGIN_PX = 2


class PointCloudDenoisingError(Exception):
    """点云去噪参数或输入数组契约不合法时抛出。"""


@dataclass(frozen=True)
class PointCloudDenoisingParameters:
    """泛化三维点云浮空噪点与孤立微尘滤波参数。"""

    mode: PointCloudDenoisingMode = "floating_cluster_filter"
    """点云去噪策略：``floating_cluster_filter`` 或 ``none``"""
    voxel_size_mm: float = 5.0
    """三维 26-邻域连通分量聚类使用的体素边长，单位 mm"""
    body_min_voxel_count: int = 60
    """判定为宏观主体大块的最少三维体素数，始终保留"""
    border_body_min_point_count: int = 500
    """触及图像边界的截断实体保护最少一次体素点数"""
    floating_min_body_distance_mm: float = 40.0
    """浮空噪点到最近主体大块的最小三维欧氏脱离距离，单位 mm"""
    floating_min_elevation_gap_mm: float = 35.0
    """浮空噪点最低点相对周围纯净主体/台面最高点的最小悬空净距，单位 mm"""
    surround_ring_radius_px: int = 14
    """计算二维邻域纯净参考面的形态学膨胀环半径，单位 px"""
    isolated_dust_max_point_count: int = 20
    """判定为孤立微尘的最大一次体素点数（严格小于该值）"""
    isolated_dust_min_body_distance_mm: float = 30.0
    """孤立微尘到最近主体大块的最小三维欧氏脱离距离，单位 mm"""

    def as_metadata(self) -> dict[str, object]:
        """返回可序列化写入摘要的配置元数据。"""
        return {
            "mode": self.mode,
            "voxel_size_mm": float(self.voxel_size_mm),
            "body_min_voxel_count": int(self.body_min_voxel_count),
            "border_body_min_point_count": int(self.border_body_min_point_count),
            "floating_min_body_distance_mm": float(self.floating_min_body_distance_mm),
            "floating_min_elevation_gap_mm": float(self.floating_min_elevation_gap_mm),
            "surround_ring_radius_px": int(self.surround_ring_radius_px),
            "isolated_dust_max_point_count": int(self.isolated_dust_max_point_count),
            "isolated_dust_min_body_distance_mm": float(
                self.isolated_dust_min_body_distance_mm
            ),
        }


@dataclass(frozen=True)
class RemovedNoiseCluster:
    """单个被去噪剔除连通分量的可审计摘要。"""

    reason: RemovedClusterReason
    """剔除原因：``floating_artifact`` 或 ``isolated_dust``"""
    voxel_count: int
    """该分量占据的粗体素数量"""
    point_count: int
    """该分量包含的 0.5 mm 一次体素点数"""
    source_pixel_count: int
    """该分量在原始有组织图像中对应的像素数"""
    height_min_mm: float
    """相对工作台平面的最低高度，单位 mm"""
    height_max_mm: float
    """相对工作台平面的最高高度，单位 mm"""
    distance_to_body_mm: float
    """到最近主体大块的三维最小距离，单位 mm"""
    elevation_gap_mm: float | None
    """相对周围纯净主体/台面最高点的垂直悬空净距，单位 mm；微尘跳过环检测时为 ``None``"""
    bbox_xyxy_px: tuple[int, int, int, int]
    """该分量代表像素在原图中的外接框 ``(x1, y1, x2, y2)``"""
    touches_image_border: bool
    """是否触及原图四条边界"""

    def as_metadata(self) -> dict[str, object]:
        """返回可写入 JSON 的单簇剔除审计记录。"""
        return {
            "reason": self.reason,
            "voxel_count": int(self.voxel_count),
            "point_count": int(self.point_count),
            "source_pixel_count": int(self.source_pixel_count),
            "height_min_mm": round(float(self.height_min_mm), 3),
            "height_max_mm": round(float(self.height_max_mm), 3),
            "distance_to_body_mm": round(float(self.distance_to_body_mm), 3),
            "elevation_gap_mm": (
                round(float(self.elevation_gap_mm), 3)
                if self.elevation_gap_mm is not None
                else None
            ),
            "bbox_xyxy_px": [int(v) for v in self.bbox_xyxy_px],
            "touches_image_border": bool(self.touches_image_border),
        }


@dataclass(frozen=True)
class PointCloudDenoisingResult:
    """点云去噪结果与全量可审计统计。"""

    mode: PointCloudDenoisingMode
    """实际执行的去噪策略"""
    kept_object_point_mask: np.ndarray = field(repr=False, compare=False)
    """全帧 0.5 mm 体素点云中去噪后保留的物体点布尔掩码"""
    input_object_point_count: int
    """去噪前的物体一次体素点数"""
    kept_object_point_count: int
    """去噪后保留的物体一次体素点数"""
    removed_floating_component_count: int
    """剔除的浮空鬼影连通分量数"""
    removed_floating_point_count: int
    """剔除的浮空鬼影一次体素点数"""
    removed_dust_component_count: int
    """剔除的孤立微尘连通分量数"""
    removed_dust_point_count: int
    """剔除的孤立微尘一次体素点数"""
    body_component_count: int
    """判定为主体大块（或边界截断实体）的连通分量数"""
    total_component_count: int
    """聚类得到的总三维连通分量数"""
    backend: str
    """连通分量计算后端标识"""
    removed_clusters: tuple[RemovedNoiseCluster, ...] = ()
    """全部被剔除连通分量的可追溯明细"""

    def as_metadata(self) -> dict[str, object]:
        """返回可序列化写入摘要 JSON 的去噪统计。"""
        return {
            "mode": self.mode,
            "backend": self.backend,
            "input_object_point_count": int(self.input_object_point_count),
            "kept_object_point_count": int(self.kept_object_point_count),
            "removed_total_point_count": int(
                self.input_object_point_count - self.kept_object_point_count
            ),
            "total_component_count": int(self.total_component_count),
            "body_component_count": int(self.body_component_count),
            "removed_floating_component_count": int(
                self.removed_floating_component_count
            ),
            "removed_floating_point_count": int(self.removed_floating_point_count),
            "removed_dust_component_count": int(self.removed_dust_component_count),
            "removed_dust_point_count": int(self.removed_dust_point_count),
            "removed_clusters": [
                cluster.as_metadata() for cluster in self.removed_clusters
            ],
        }


def validate_point_cloud_denoising_parameters(
    parameters: PointCloudDenoisingParameters,
) -> None:
    """校验点云去噪参数类型与取值范围。

    参数
    ----
    parameters : PointCloudDenoisingParameters
        待校验的点云去噪配置。

    异常
    ----
    PointCloudDenoisingError
        任一参数超出合法范围时抛出。
    """
    if parameters.mode not in {"floating_cluster_filter", "none"}:
        raise PointCloudDenoisingError(
            "point_cloud_denoising.mode 必须是 floating_cluster_filter 或 none"
        )
    for name, value in (
        ("voxel_size_mm", parameters.voxel_size_mm),
        ("floating_min_body_distance_mm", parameters.floating_min_body_distance_mm),
        ("floating_min_elevation_gap_mm", parameters.floating_min_elevation_gap_mm),
        (
            "isolated_dust_min_body_distance_mm",
            parameters.isolated_dust_min_body_distance_mm,
        ),
    ):
        if isinstance(value, bool) or not np.isfinite(value) or float(value) <= 0.0:
            raise PointCloudDenoisingError(
                f"point_cloud_denoising.{name} 必须为正有限数"
            )
    for name, value in (
        ("body_min_voxel_count", parameters.body_min_voxel_count),
        ("border_body_min_point_count", parameters.border_body_min_point_count),
        ("surround_ring_radius_px", parameters.surround_ring_radius_px),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise PointCloudDenoisingError(f"point_cloud_denoising.{name} 必须为正整数")
    if (
        isinstance(parameters.isolated_dust_max_point_count, bool)
        or not isinstance(parameters.isolated_dust_max_point_count, int)
        or parameters.isolated_dust_max_point_count < 0
    ):
        raise PointCloudDenoisingError(
            "point_cloud_denoising.isolated_dust_max_point_count 不能为负数"
        )


def _python_voxel_3d_connected_components(
    points_f64: np.ndarray,
    voxel_size_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray, str]:
    """纯 Python/SciPy 确定性 26-邻域三维体素连通分量回退实现。"""
    origin = points_f64.min(axis=0).astype(np.float64)
    rel_keys = np.floor((points_f64 - origin) / float(voxel_size_mm)).astype(np.int64)
    span = rel_keys.max(axis=0) + 1
    nx, ny, nz = (int(span[0]), int(span[1]), int(span[2]))

    if nx * ny * nz <= _DENSE_GRID_MAX_VOXELS:
        flat_keys = rel_keys[:, 0] * (ny * nz) + rel_keys[:, 1] * nz + rel_keys[:, 2]
        uniq_flat, pt_to_vox, vcounts = np.unique(
            flat_keys, return_inverse=True, return_counts=True
        )
        occ = np.zeros(nx * ny * nz, dtype=np.uint8)
        occ[uniq_flat] = 1
        labels_3d, comp_count = ndimage_label(
            occ.reshape((nx, ny, nz)),
            structure=np.ones((3, 3, 3), dtype=np.uint8),
        )
        raw_vcomp = labels_3d.reshape(-1)[uniq_flat] - 1
        uz = (uniq_flat % nz).astype(np.int32)
        rem = uniq_flat // nz
        uy = (rem % ny).astype(np.int32)
        ux = (rem // ny).astype(np.int32)
        vkeys = np.column_stack((ux, uy, uz))
        backend = "scipy_dense"
    else:
        max_key21 = (1 << 21) - 1
        if int(rel_keys.max()) <= max_key21:
            packed = (rel_keys[:, 0] << 42) | (rel_keys[:, 1] << 21) | rel_keys[:, 2]
            uniq_packed, pt_to_vox, vcounts = np.unique(
                packed, return_inverse=True, return_counts=True
            )
            mask21 = np.int64(max_key21)
            ux = (uniq_packed >> 42).astype(np.int32)
            uy = ((uniq_packed >> 21) & mask21).astype(np.int32)
            uz = (uniq_packed & mask21).astype(np.int32)
            vkeys = np.column_stack((ux, uy, uz))
            n_vox = len(uniq_packed)
            rows_list: list[np.ndarray] = []
            cols_list: list[np.ndarray] = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        if (dx, dy, dz) <= (0, 0, 0):
                            continue
                        nb_x = ux.astype(np.int64) + dx
                        nb_y = uy.astype(np.int64) + dy
                        nb_z = uz.astype(np.int64) + dz
                        ok = (nb_x >= 0) & (nb_y >= 0) & (nb_z >= 0)
                        idx = np.flatnonzero(ok)
                        if not len(idx):
                            continue
                        nb = (nb_x[idx] << 42) | (nb_y[idx] << 21) | nb_z[idx]
                        pos = np.searchsorted(uniq_packed, nb)
                        safe = np.minimum(pos, n_vox - 1)
                        hit = (pos < n_vox) & (uniq_packed[safe] == nb)
                        if np.any(hit):
                            rows_list.append(idx[hit])
                            cols_list.append(safe[hit])
            if rows_list:
                r = np.concatenate(rows_list)
                c = np.concatenate(cols_list)
                graph = csr_matrix(
                    (
                        np.ones(len(r) * 2, dtype=np.int8),
                        (np.concatenate([r, c]), np.concatenate([c, r])),
                    ),
                    shape=(n_vox, n_vox),
                )
            else:
                graph = csr_matrix((n_vox, n_vox), dtype=np.int8)
            comp_count, raw_vcomp = sparse_connected_components(graph, directed=False)
        else:
            vkeys_i64, pt_to_vox, vcounts = np.unique(
                rel_keys, axis=0, return_inverse=True, return_counts=True
            )
            vkeys = vkeys_i64.astype(np.int32)
            n_vox = len(vkeys)
            tree = cKDTree(vkeys.astype(np.float64))
            pairs = tree.query_pairs(r=1.74, output_type="ndarray")
            if len(pairs):
                row = np.concatenate([pairs[:, 0], pairs[:, 1]])
                col = np.concatenate([pairs[:, 1], pairs[:, 0]])
                graph = csr_matrix(
                    (np.ones(len(row), dtype=np.int8), (row, col)),
                    shape=(n_vox, n_vox),
                )
            else:
                graph = csr_matrix((n_vox, n_vox), dtype=np.int8)
            comp_count, raw_vcomp = sparse_connected_components(graph, directed=False)
        backend = "numpy_sparse"

    remap = np.full(int(comp_count), -1, dtype=np.int32)
    vcomp = np.empty(len(raw_vcomp), dtype=np.int32)
    next_id = 0
    for idx, label in enumerate(raw_vcomp):
        mapped = int(remap[label])
        if mapped < 0:
            mapped = next_id
            remap[label] = mapped
            next_id += 1
        vcomp[idx] = mapped
    return (
        vkeys,
        pt_to_vox.astype(np.int32),
        vcounts.astype(np.int32),
        vcomp,
        int(comp_count),
        origin,
        backend,
    )


@lru_cache(maxsize=16)
def _disk_structuring_element(radius_px: int) -> np.ndarray:
    """构造半径为 ``radius_px`` 的二维圆盘形态学结构元。"""
    grid = np.arange(-radius_px, radius_px + 1, dtype=np.int64)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    return (xx * xx + yy * yy) <= (radius_px * radius_px)


def _compute_clean_surround_elevation_gap_mm(
    *,
    comp_id: int,
    comp_bbox_xyxy: tuple[int, int, int, int],
    comp_max_cam_z_mm: float,
    comp_height_min_mm: float,
    reverse_mapping_hw: np.ndarray,
    vox05_comp: np.ndarray,
    valid_ref_vox: np.ndarray,
    points_camera_z_mm: np.ndarray,
    ring_radius_px: int,
) -> tuple[float, int]:
    """在纯净主体/台面二维邻域膨胀环内计算小分量的垂直悬空净距与源像素数。"""
    height, width = reverse_mapping_hw.shape
    x0, y0, x1, y1 = comp_bbox_xyxy

    def _query_ring(radius: int) -> tuple[float | None, int]:
        pad = radius + 4
        rx0 = max(0, x0 - pad)
        ry0 = max(0, y0 - pad)
        rx1 = min(width, x1 + pad + 1)
        ry1 = min(height, y1 + pad + 1)
        rev_sub = reverse_mapping_hw[ry0:ry1, rx0:rx1]
        valid_sub = rev_sub >= 0
        safe_rev = np.maximum(rev_sub, 0)
        comp_mask = valid_sub & (vox05_comp[safe_rev] == comp_id)
        pixel_count = int(np.count_nonzero(comp_mask))
        if pixel_count == 0:
            return None, 0
        kernel = _disk_structuring_element(radius)
        dilated = binary_dilation(comp_mask, structure=kernel)
        ring_ref = dilated & (~comp_mask) & valid_sub & valid_ref_vox[safe_rev]
        if not np.any(ring_ref):
            return None, pixel_count
        ref_z_min = float(points_camera_z_mm[rev_sub[ring_ref]].min())
        return ref_z_min - comp_max_cam_z_mm, pixel_count

    gap_mm, src_px_count = _query_ring(ring_radius_px)
    if gap_mm is not None:
        return gap_mm, src_px_count
    gap_mm_wide, src_px_wide = _query_ring(ring_radius_px * 2)
    if gap_mm_wide is not None:
        return gap_mm_wide, max(src_px_count, src_px_wide)
    return float(comp_height_min_mm), max(src_px_count, src_px_wide)


def denoise_object_point_cloud(
    *,
    points_camera_mm: np.ndarray,
    valid_guardrail_voxel_mask: np.ndarray,
    object_point_mask: np.ndarray,
    object_points_base_mm: np.ndarray,
    object_heights_mm: np.ndarray,
    original_flat_index_by_point: np.ndarray,
    point_index_by_original_flat_index: np.ndarray,
    source_shape_hw: tuple[int, int],
    minimum_camera_z_mm: float,
    parameters: PointCloudDenoisingParameters,
    voxel_cc_fn: VoxelConnectedComponentsFn | None = None,
) -> PointCloudDenoisingResult:
    """对工作台上方物体点云执行泛化浮空鬼影与孤立微尘剔除。

    参数
    ----
    points_camera_mm : numpy.ndarray
        全帧 0.5 mm 体素点云（相机系），形状 ``(N, 3)``，单位 mm。
    valid_guardrail_voxel_mask : numpy.ndarray
        全帧体素中通过左右护栏裁剪线的布尔掩码，形状 ``(N,)``。
    object_point_mask : numpy.ndarray
        全帧体素中已通过护栏、相机近场与离台最小高度过滤的物体点布尔掩码，形状 ``(N,)``。
    object_points_base_mm : numpy.ndarray
        ``object_point_mask`` 对应点的机器人基座系坐标，形状 ``(M, 3)``，单位 mm。
    object_heights_mm : numpy.ndarray
        ``object_point_mask`` 对应点相对工作台平面的有符号高度，形状 ``(M,)``，单位 mm。
    original_flat_index_by_point : numpy.ndarray
        每个一次体素点的确定性源像素扁平索引，形状 ``(N,)``。
    point_index_by_original_flat_index : numpy.ndarray
        源像素扁平索引到一次体素点的反向映射，无效像素为 ``-1``。
    source_shape_hw : tuple[int, int]
        源有组织点云的 ``(height, width)``。
    minimum_camera_z_mm : float
        与工作台预处理一致的相机 ``+Z`` 近场过滤下限，单位 mm。
    parameters : PointCloudDenoisingParameters
        点云去噪策略与物理门限。
    voxel_cc_fn : VoxelConnectedComponentsFn | None
        可选的原生 C++ 3D 连通分量加速函数；未提供或返回 ``None`` 时自动回退 Python。

    返回
    ----
    PointCloudDenoisingResult
        去噪后保留的体素物体掩码及全部被剔除分量的可审计摘要。

    异常
    ----
    PointCloudDenoisingError
        参数或数组形状不满足契约时抛出。
    """
    validate_point_cloud_denoising_parameters(parameters)
    obj_mask = np.asarray(object_point_mask, dtype=bool)
    obj_indices = np.flatnonzero(obj_mask)
    input_count = int(len(obj_indices))

    if parameters.mode == "none" or input_count == 0:
        return PointCloudDenoisingResult(
            mode=parameters.mode,
            kept_object_point_mask=obj_mask.copy(),
            input_object_point_count=input_count,
            kept_object_point_count=input_count,
            removed_floating_component_count=0,
            removed_floating_point_count=0,
            removed_dust_component_count=0,
            removed_dust_point_count=0,
            body_component_count=1 if input_count > 0 else 0,
            total_component_count=1 if input_count > 0 else 0,
            backend="bypassed",
            removed_clusters=(),
        )

    pts_cam = np.asarray(points_camera_mm, dtype=np.float64)
    obj_base = np.ascontiguousarray(object_points_base_mm, dtype=np.float64)
    obj_heights = np.asarray(object_heights_mm, dtype=np.float64).reshape(-1)
    rep_indices = np.asarray(original_flat_index_by_point, dtype=np.int64)
    rev_map = np.asarray(point_index_by_original_flat_index, dtype=np.int64)
    guard_vox = np.asarray(valid_guardrail_voxel_mask, dtype=bool)
    height, width = (int(source_shape_hw[0]), int(source_shape_hw[1]))

    if (
        pts_cam.ndim != 2
        or pts_cam.shape[1] != 3
        or len(obj_mask) != len(pts_cam)
        or len(guard_vox) != len(pts_cam)
        or len(rep_indices) != len(pts_cam)
        or obj_base.shape != (input_count, 3)
        or obj_heights.shape != (input_count,)
        or rev_map.shape != (height * width,)
    ):
        raise PointCloudDenoisingError("点云去噪输入数组形状与源像素网格契约不一致")

    cc_native = (
        voxel_cc_fn(obj_base, float(parameters.voxel_size_mm))
        if voxel_cc_fn is not None
        else None
    )
    if cc_native is not None:
        vkeys, pt_to_vox, vcounts, vcomp, comp_count, origin, backend = (
            *cc_native,
            "cloud_native_cpp",
        )
    else:
        vkeys, pt_to_vox, vcounts, vcomp, comp_count, origin, backend = (
            _python_voxel_3d_connected_components(
                obj_base,
                float(parameters.voxel_size_mm),
            )
        )

    if comp_count <= 1:
        return PointCloudDenoisingResult(
            mode=parameters.mode,
            kept_object_point_mask=obj_mask.copy(),
            input_object_point_count=input_count,
            kept_object_point_count=input_count,
            removed_floating_component_count=0,
            removed_floating_point_count=0,
            removed_dust_component_count=0,
            removed_dust_point_count=0,
            body_component_count=comp_count,
            total_component_count=comp_count,
            backend=backend,
            removed_clusters=(),
        )

    comp_vox_counts = np.bincount(vcomp, minlength=comp_count)
    comp_pt_counts = np.bincount(vcomp, weights=vcounts, minlength=comp_count).astype(
        np.int64
    )
    main_comp = int(np.argmax(comp_vox_counts))

    large_body_mask = comp_vox_counts >= parameters.body_min_voxel_count
    large_body_mask[main_comp] = True
    if bool(np.all(large_body_mask)):
        return PointCloudDenoisingResult(
            mode=parameters.mode,
            kept_object_point_mask=obj_mask.copy(),
            input_object_point_count=input_count,
            kept_object_point_count=input_count,
            removed_floating_component_count=0,
            removed_floating_point_count=0,
            removed_dust_component_count=0,
            removed_dust_point_count=0,
            body_component_count=comp_count,
            total_component_count=comp_count,
            backend=backend,
            removed_clusters=(),
        )

    pt_comp = vcomp[pt_to_vox]
    small_pt_local = np.flatnonzero(~large_body_mask[pt_comp])
    small_pt_comp = pt_comp[small_pt_local]
    small_obj_indices = obj_indices[small_pt_local]
    small_rep_flat = rep_indices[small_obj_indices]
    small_py = small_rep_flat // width
    small_px = small_rep_flat % width

    comp_min_x = np.full(comp_count, width, dtype=np.int64)
    comp_max_x = np.full(comp_count, -1, dtype=np.int64)
    comp_min_y = np.full(comp_count, height, dtype=np.int64)
    comp_max_y = np.full(comp_count, -1, dtype=np.int64)
    np.minimum.at(comp_min_x, small_pt_comp, small_px)
    np.maximum.at(comp_max_x, small_pt_comp, small_px)
    np.minimum.at(comp_min_y, small_pt_comp, small_py)
    np.maximum.at(comp_max_y, small_pt_comp, small_py)

    comp_touches_border = (~large_body_mask) & (
        (comp_min_x <= _IMAGE_BORDER_MARGIN_PX)
        | (comp_min_y <= _IMAGE_BORDER_MARGIN_PX)
        | (comp_max_x >= width - 1 - _IMAGE_BORDER_MARGIN_PX)
        | (comp_max_y >= height - 1 - _IMAGE_BORDER_MARGIN_PX)
    )

    body_comp_mask = large_body_mask | (
        comp_touches_border & (comp_pt_counts >= parameters.border_body_min_point_count)
    )
    body_comp_count = int(np.count_nonzero(body_comp_mask))

    if body_comp_count == comp_count:
        return PointCloudDenoisingResult(
            mode=parameters.mode,
            kept_object_point_mask=obj_mask.copy(),
            input_object_point_count=input_count,
            kept_object_point_count=input_count,
            removed_floating_component_count=0,
            removed_floating_point_count=0,
            removed_dust_component_count=0,
            removed_dust_point_count=0,
            body_component_count=body_comp_count,
            total_component_count=comp_count,
            backend=backend,
            removed_clusters=(),
        )

    voxel_size = float(parameters.voxel_size_mm)
    vox_centers = origin + (vkeys.astype(np.float64) + 0.5) * voxel_size
    body_vox_mask = body_comp_mask[vcomp]
    body_tree = cKDTree(vox_centers[body_vox_mask])

    comp_h_min = np.full(comp_count, np.inf, dtype=np.float64)
    comp_h_max = np.full(comp_count, -np.inf, dtype=np.float64)
    comp_z_max = np.full(comp_count, -np.inf, dtype=np.float64)
    np.minimum.at(comp_h_min, small_pt_comp, obj_heights[small_pt_local])
    np.maximum.at(comp_h_max, small_pt_comp, obj_heights[small_pt_local])
    np.maximum.at(comp_z_max, small_pt_comp, pts_cam[small_obj_indices, 2])

    non_body_small_mask = ~body_comp_mask[small_pt_comp]
    non_body_obj_indices = small_obj_indices[non_body_small_mask]
    vox05_comp = np.full(len(pts_cam), -1, dtype=np.int32)
    vox05_comp[non_body_obj_indices] = small_pt_comp[non_body_small_mask]
    is_small_object_vox = np.zeros(len(pts_cam), dtype=bool)
    is_small_object_vox[non_body_obj_indices] = True
    valid_ref_vox = (
        guard_vox
        & (pts_cam[:, 2] > float(minimum_camera_z_mm))
        & (~is_small_object_vox)
    )
    reverse_mapping_hw = rev_map.reshape((height, width))
    cam_z_all = pts_cam[:, 2]

    non_body_vox_indices = np.flatnonzero(~body_vox_mask)
    non_body_vox_comps = vcomp[non_body_vox_indices]
    order = np.argsort(non_body_vox_comps, kind="stable")
    sorted_vox_indices = non_body_vox_indices[order]
    sorted_vox_comps = non_body_vox_comps[order]
    split_starts = np.flatnonzero(
        np.concatenate(([True], sorted_vox_comps[1:] != sorted_vox_comps[:-1]))
    )
    split_ends = np.concatenate((split_starts[1:], [len(sorted_vox_comps)]))

    removed_comp_mask = np.zeros(comp_count, dtype=bool)
    removed_clusters: list[RemovedNoiseCluster] = []
    removed_floating_comps = 0
    removed_floating_pts = 0
    removed_dust_comps = 0
    removed_dust_pts = 0

    for seg_start, seg_end in zip(split_starts, split_ends):
        c_id = int(sorted_vox_comps[seg_start])
        c_vox_indices = sorted_vox_indices[seg_start:seg_end]
        c_vox_count = int(len(c_vox_indices))
        c_pt_count = int(comp_pt_counts[c_id])
        c_centers = vox_centers[c_vox_indices]
        dist_to_body = float(body_tree.query(c_centers, k=1)[0].min())

        bbox = (
            int(comp_min_x[c_id]),
            int(comp_min_y[c_id]),
            int(comp_max_x[c_id]),
            int(comp_max_y[c_id]),
        )
        touches_border = bool(comp_touches_border[c_id])

        if (
            c_pt_count < parameters.isolated_dust_max_point_count
            and dist_to_body >= parameters.isolated_dust_min_body_distance_mm
        ):
            rx0, ry0 = max(0, bbox[0] - 4), max(0, bbox[1] - 4)
            rx1, ry1 = min(width, bbox[2] + 5), min(height, bbox[3] + 5)
            rev_sub = reverse_mapping_hw[ry0:ry1, rx0:rx1]
            src_px_count = int(
                np.count_nonzero(
                    (rev_sub >= 0) & (vox05_comp[np.maximum(rev_sub, 0)] == c_id)
                )
            )
            removed_comp_mask[c_id] = True
            removed_dust_comps += 1
            removed_dust_pts += c_pt_count
            removed_clusters.append(
                RemovedNoiseCluster(
                    reason="isolated_dust",
                    voxel_count=c_vox_count,
                    point_count=c_pt_count,
                    source_pixel_count=src_px_count,
                    height_min_mm=float(comp_h_min[c_id]),
                    height_max_mm=float(comp_h_max[c_id]),
                    distance_to_body_mm=dist_to_body,
                    elevation_gap_mm=None,
                    bbox_xyxy_px=bbox,
                    touches_image_border=touches_border,
                )
            )
            continue

        if dist_to_body < parameters.floating_min_body_distance_mm:
            continue

        elevation_gap_mm, src_px_count = _compute_clean_surround_elevation_gap_mm(
            comp_id=c_id,
            comp_bbox_xyxy=bbox,
            comp_max_cam_z_mm=float(comp_z_max[c_id]),
            comp_height_min_mm=float(comp_h_min[c_id]),
            reverse_mapping_hw=reverse_mapping_hw,
            vox05_comp=vox05_comp,
            valid_ref_vox=valid_ref_vox,
            points_camera_z_mm=cam_z_all,
            ring_radius_px=int(parameters.surround_ring_radius_px),
        )
        if elevation_gap_mm >= parameters.floating_min_elevation_gap_mm:
            removed_comp_mask[c_id] = True
            removed_floating_comps += 1
            removed_floating_pts += c_pt_count
            removed_clusters.append(
                RemovedNoiseCluster(
                    reason="floating_artifact",
                    voxel_count=c_vox_count,
                    point_count=c_pt_count,
                    source_pixel_count=src_px_count,
                    height_min_mm=float(comp_h_min[c_id]),
                    height_max_mm=float(comp_h_max[c_id]),
                    distance_to_body_mm=dist_to_body,
                    elevation_gap_mm=elevation_gap_mm,
                    bbox_xyxy_px=bbox,
                    touches_image_border=touches_border,
                )
            )

    kept_mask = obj_mask.copy()
    if removed_clusters:
        removed_small = removed_comp_mask[small_pt_comp]
        kept_mask[small_obj_indices[removed_small]] = False
        removed_clusters.sort(
            key=lambda item: (
                0 if item.reason == "floating_artifact" else 1,
                -item.point_count,
                item.bbox_xyxy_px,
            )
        )
        logger.info(
            "点云去噪（{}）：剔除浮空鬼影 {} 簇（{} 点）、孤立微尘 {} 簇（{} 点），保留 {} / {} 点",
            backend,
            removed_floating_comps,
            removed_floating_pts,
            removed_dust_comps,
            removed_dust_pts,
            int(np.count_nonzero(kept_mask)),
            input_count,
        )

    return PointCloudDenoisingResult(
        mode=parameters.mode,
        kept_object_point_mask=kept_mask,
        input_object_point_count=input_count,
        kept_object_point_count=int(np.count_nonzero(kept_mask)),
        removed_floating_component_count=removed_floating_comps,
        removed_floating_point_count=removed_floating_pts,
        removed_dust_component_count=removed_dust_comps,
        removed_dust_point_count=removed_dust_pts,
        body_component_count=body_comp_count,
        total_component_count=comp_count,
        backend=backend,
        removed_clusters=tuple(removed_clusters),
    )


__all__ = [
    "PointCloudDenoisingError",
    "PointCloudDenoisingMode",
    "PointCloudDenoisingParameters",
    "PointCloudDenoisingResult",
    "RemovedClusterReason",
    "RemovedNoiseCluster",
    "VoxelConnectedComponentsFn",
    "denoise_object_point_cloud",
    "validate_point_cloud_denoising_parameters",
]
