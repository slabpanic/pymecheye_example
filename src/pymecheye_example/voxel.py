"""一次全帧精确 float64 体素化与源像素双向映射。

优先使用 C++17 ``cloud_native`` 12-bit LSD 基数排序后端；若编译器不可用或体素键
超出 21-bit 范围，则自动回退到等价的纯 NumPy 确定性实现，不依赖 PyTorch 或 Open3D。
"""

from __future__ import annotations

import numpy as np
from loguru import logger

from .cloud_native import voxelize_raw_cloud_exact_f64
from .contracts import CameraFrame, DataContractError, DownsampledPointCloud


class VoxelizationError(Exception):
    """有组织点云体素化输入或计算失败时抛出。"""


def valid_organized_point_mask(
    points_mm: np.ndarray,
    *,
    min_norm_sq: float = 1e-12,
) -> np.ndarray:
    """判定有组织 ``(h, w, 3)`` 或平铺 ``(n, 3)`` 点云中的有限非零有效点。

    参数
    ----
    points_mm : numpy.ndarray
        形状为 ``(..., 3)`` 的相机系点云数组，单位 mm。
    min_norm_sq : float
        过滤零原点噪声的最小模长平方阈值，默认 ``1e-12``。

    返回
    ----
    numpy.ndarray
        与输入前导维度一致的布尔有效点掩码。
    """
    pts = np.asarray(points_mm, dtype=np.float64)
    if pts.ndim < 2 or pts.shape[-1] != 3:
        raise VoxelizationError(f"点云最后一维必须为 3，当前形状为 {pts.shape}")
    finite = np.isfinite(pts).all(axis=-1)
    if min_norm_sq <= 0.0:
        return finite
    valid = np.zeros(pts.shape[:-1], dtype=np.bool_)
    if np.any(finite):
        finite_pts = pts[finite]
        norm_sq = np.einsum("ij,ij->i", finite_pts, finite_pts)
        valid[finite] = norm_sq > min_norm_sq
    return valid


def _voxelize_numpy_exact_f64(
    raw_points_f64: np.ndarray,
    image_u8: np.ndarray,
    voxel_size_mm: float,
    *,
    is_grayscale: bool,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """与 C++ 后端语义等价的纯 NumPy 精确 float64 体素化回退实现。"""
    n_total = len(raw_points_f64)
    valid_mask = valid_organized_point_mask(raw_points_f64, min_norm_sq=1e-12)
    valid_orig = np.flatnonzero(valid_mask).astype(np.int64)
    valid_count = int(len(valid_orig))
    rev_map = np.full(n_total, -1, dtype=np.int64)
    if valid_count == 0:
        return (
            0,
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.int32),
            np.empty((0,), dtype=np.int64),
            rev_map,
        )

    pts = raw_points_f64[valid_orig]
    origin = pts.min(axis=0)
    keys_i64 = np.floor((pts - origin) / float(voxel_size_mm)).astype(np.int64)

    max_key21 = (1 << 21) - 1
    if int(keys_i64.max()) <= max_key21:
        packed = (keys_i64[:, 0] << 42) | (keys_i64[:, 1] << 21) | keys_i64[:, 2]
        order = np.argsort(packed, kind="mergesort")
        sorted_packed = packed[order]
        unique_packed, run_starts, counts = np.unique(
            sorted_packed, return_index=True, return_counts=True
        )
        mask21 = np.int64(max_key21)
        voxel_keys = np.column_stack(
            (
                (unique_packed >> 42).astype(np.int32),
                ((unique_packed >> 21) & mask21).astype(np.int32),
                (unique_packed & mask21).astype(np.int32),
            )
        )
    else:
        order = np.lexsort((keys_i64[:, 2], keys_i64[:, 1], keys_i64[:, 0]))
        sorted_keys = keys_i64[order]
        diff = np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1)
        run_starts = np.concatenate(([0], np.flatnonzero(diff) + 1))
        run_ends = np.concatenate((run_starts[1:], [valid_count]))
        counts = run_ends - run_starts
        voxel_keys = sorted_keys[run_starts].astype(np.int32)

    voxel_count = len(run_starts)
    sorted_orig = valid_orig[order]
    sorted_pts = pts[order]
    voxel_ids = np.repeat(np.arange(voxel_count, dtype=np.int64), counts)
    rev_map[sorted_orig] = voxel_ids

    inv_counts = 1.0 / counts.astype(np.float64)
    vpts = np.add.reduceat(sorted_pts, run_starts, axis=0) * inv_counts[:, None]

    if is_grayscale:
        sorted_gray = image_u8.reshape(-1)[sorted_orig].astype(np.float64)
        mean_gray = np.clip(
            np.add.reduceat(sorted_gray, run_starts) * (inv_counts / 255.0),
            0.0,
            1.0,
        ).astype(np.float32)
        vcolors = np.repeat(mean_gray[:, None], 3, axis=1)
    else:
        sorted_rgb = image_u8.reshape(-1, 3)[sorted_orig, ::-1].astype(np.float64)
        vcolors = np.clip(
            np.add.reduceat(sorted_rgb, run_starts, axis=0)
            * (inv_counts[:, None] / 255.0),
            0.0,
            1.0,
        ).astype(np.float32)

    # 选距质心最近的源像素（等距取最小原始扁平索引；mergesort 已保证同体素内 orig 递增）。
    diff_pts = sorted_pts - vpts[voxel_ids]
    dsq = np.einsum("ij,ij->i", diff_pts, diff_pts)
    vrep = np.empty(voxel_count, dtype=np.int64)
    single_mask = counts == 1
    vrep[single_mask] = sorted_orig[run_starts[single_mask]]
    for v_idx in np.flatnonzero(~single_mask):
        s = int(run_starts[v_idx])
        e = s + int(counts[v_idx])
        best_local = int(np.argmin(dsq[s:e]))
        vrep[v_idx] = sorted_orig[s + best_local]

    return valid_count, vpts, vcolors, voxel_keys, vrep, rev_map


def voxelize_frame_cloud(
    frame: CameraFrame,
    image_bgr: np.ndarray,
    *,
    voxel_size_mm: float = 0.5,
) -> DownsampledPointCloud:
    """对同步相机帧执行一次全帧体素化，并建立源像素与体素点的双向映射。

    参数
    ----
    frame : CameraFrame
        已完成直接映射校验的同步相机帧。
    image_bgr : numpy.ndarray
        归一化后的 3 通道 BGR 源图，形状 ``(h, w, 3)``。
    voxel_size_mm : float
        体素降采样边长，单位 mm，默认 ``0.5``。

    返回
    ----
    DownsampledPointCloud
        按体素键字典序排列的全帧体素点云与双向像素映射。

    异常
    ----
    VoxelizationError
        点云缺失、参数非法或数据契约校验失败时抛出。
    """
    if (
        isinstance(voxel_size_mm, bool)
        or not np.isfinite(voxel_size_mm)
        or float(voxel_size_mm) <= 0.0
    ):
        raise VoxelizationError("voxel_size_mm 必须是正有限值")
    try:
        frame.require_direct_point_mapping()
    except DataContractError as exc:
        raise VoxelizationError(
            f"采集 {frame.capture_id} 不满足图像与点云直接映射契约"
        ) from exc
    if (
        frame.points_mm is None
        or frame.points_frame_id is None
        or frame.points_pixel_grid_id is None
    ):
        raise VoxelizationError(f"采集 {frame.capture_id} 缺少有组织点云或坐标系信息")

    source_shape_hw = (int(frame.points_mm.shape[0]), int(frame.points_mm.shape[1]))
    raw_points = np.ascontiguousarray(frame.points_mm.reshape(-1, 3), dtype=np.float64)
    src_img = np.asarray(frame.image)
    is_grayscale = src_img.ndim == 2 and src_img.dtype == np.uint8
    img_for_vox = src_img if is_grayscale else np.asarray(image_bgr, dtype=np.uint8)

    fast_vox = voxelize_raw_cloud_exact_f64(
        raw_points,
        img_for_vox,
        float(voxel_size_mm),
        is_grayscale=is_grayscale,
    )
    if fast_vox is not None:
        (
            valid_count,
            vpts_f64,
            _vpts_f32,
            vcolors_f32,
            vkeys_i32,
            vrep_i64,
            rev_map_i64,
        ) = fast_vox
        backend = "cloud_native_cpp"
    else:
        (
            valid_count,
            vpts_f64,
            vcolors_f32,
            vkeys_i32,
            vrep_i64,
            rev_map_i64,
        ) = _voxelize_numpy_exact_f64(
            raw_points,
            img_for_vox,
            float(voxel_size_mm),
            is_grayscale=is_grayscale,
        )
        backend = "numpy_exact_f64"

    logger.info(
        "采集 {} 全帧体素化完成（{}，{:.2f} mm）：原始有效点 {}，体素点 {}",
        frame.capture_id,
        backend,
        float(voxel_size_mm),
        valid_count,
        len(vpts_f64),
    )
    return DownsampledPointCloud(
        capture_id=frame.capture_id,
        points_mm=vpts_f64,
        colors_rgb=vcolors_f32,
        original_flat_index_by_point=vrep_i64,
        point_index_by_original_flat_index=rev_map_i64,
        voxel_keys=vkeys_i32,
        source_shape_hw=source_shape_hw,
        points_frame_id=frame.points_frame_id,
        pixel_grid_id=frame.points_pixel_grid_id,
        voxel_size_mm=float(voxel_size_mm),
        valid_source_point_count=valid_count,
        backend=backend,
    )


__all__ = [
    "VoxelizationError",
    "valid_organized_point_mask",
    "voxelize_frame_cloud",
]
