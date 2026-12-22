"""C++17 原生精确 float64 点云体素化与三维 26-邻域连通分量 ctypes 封装。"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from .native_lib import CppSharedLibraryLoader

_DIR = Path(__file__).resolve().parent
_CPP_PATH = _DIR / "cloud_native.cpp"


def _configure_library(lib: ctypes.CDLL) -> None:
    """绑定 cloud_native 共享库 C 接口签名。"""
    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    c_int_p = ctypes.POINTER(ctypes.c_int)

    lib.voxelize_cloud_exact_f64.argtypes = [
        c_dbl_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        c_int_p,
        c_dbl_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.voxelize_cloud_exact_f64.restype = ctypes.c_int

    lib.voxel_3d_connected_components_f64.argtypes = [
        c_dbl_p,
        ctypes.c_int,
        ctypes.c_double,
        c_int_p,
        c_dbl_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.voxel_3d_connected_components_f64.restype = ctypes.c_int


_LIB_LOADER = CppSharedLibraryLoader(
    _CPP_PATH,
    library_prefix="cloud_native",
    configure_symbols=_configure_library,
    fallback_label="Python/NumPy 路径",
)


def _load_library() -> ctypes.CDLL | None:
    """按源码内容摘要原子编译并加载点云原生共享库；失败时返回 ``None``。"""
    return _LIB_LOADER.load()


def voxelize_raw_cloud_exact_f64(
    raw_points_f64: np.ndarray,
    image_u8: np.ndarray,
    voxel_size_mm: float,
    *,
    is_grayscale: bool,
) -> (
    tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    | None
):
    """在 CPU 端用精确 float64 + 12-bit LSD 基数排序一次完成有效点过滤与全帧体素化。

    参数
    ----
    raw_points_f64 : numpy.ndarray
        原始相机系三维点数组，形状可展平为 ``(N, 3)``。
    image_u8 : numpy.ndarray
        源图 ``uint8`` 数组（灰度 ``(H, W)`` 或 BGR ``(H, W, 3)``）。
    voxel_size_mm : float
        体素边长，单位 mm。
    is_grayscale : bool
        输入是否为单通道灰度图。

    返回
    ----
    tuple[int, numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray] | None
        依次返回 ``(valid_count, points_f64, points_f32, colors_rgb_f32, voxel_keys_i32,
        representative_i64, reverse_mapping_i64)``；底层库不可用或越界时返回 ``None``。
    """
    lib = _load_library()
    if lib is None:
        return None
    if (
        isinstance(voxel_size_mm, bool)
        or not np.isfinite(voxel_size_mm)
        or float(voxel_size_mm) <= 0.0
    ):
        return None
    pts = np.ascontiguousarray(raw_points_f64, dtype=np.float64)
    if pts.ndim < 2 or pts.shape[-1] != 3:
        return None
    pts = pts.reshape(-1, 3)
    n = len(pts)
    if n <= 0 or n > np.iinfo(np.int32).max:
        return None
    img = np.ascontiguousarray(image_u8, dtype=np.uint8)
    if is_grayscale:
        img = img.reshape(-1)
        if len(img) != n:
            return None
    else:
        if img.ndim < 2 or img.shape[-1] != 3:
            return None
        img = img.reshape(-1, 3)
        if len(img) != n:
            return None

    out_valid_count = ctypes.c_int(0)
    out_vpts_f64 = np.empty((n, 3), dtype=np.float64)
    out_vpts_f32 = np.empty((n, 3), dtype=np.float32)
    out_vcolors_f32 = np.empty((n, 3), dtype=np.float32)
    out_vkeys_i32 = np.empty((n, 3), dtype=np.int32)
    out_vrep_i64 = np.empty(n, dtype=np.int64)
    out_rev_map_i64 = np.empty(n, dtype=np.int64)

    vc = int(
        lib.voxelize_cloud_exact_f64(
            pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            img.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n,
            1 if is_grayscale else 0,
            float(voxel_size_mm),
            ctypes.byref(out_valid_count),
            out_vpts_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_vpts_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_vcolors_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_vkeys_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_vrep_i64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_rev_map_i64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
    )
    if vc < 0:
        return None
    out_vpts_f64.resize((vc, 3), refcheck=False)
    out_vpts_f32.resize((vc, 3), refcheck=False)
    out_vcolors_f32.resize((vc, 3), refcheck=False)
    out_vkeys_i32.resize((vc, 3), refcheck=False)
    out_vrep_i64.resize((vc,), refcheck=False)
    return (
        int(out_valid_count.value),
        out_vpts_f64,
        out_vpts_f32,
        out_vcolors_f32,
        out_vkeys_i32,
        out_vrep_i64,
        out_rev_map_i64,
    )


def voxel_3d_connected_components_f64(
    points_mm_f64: np.ndarray,
    voxel_size_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray] | None:
    """用单趟 C++ 精确 float64 体素量化与 26-邻域并查集提取三维连通分量。

    参数
    ----
    points_mm_f64 : numpy.ndarray
        形状为 ``(N, 3)`` 的有限三维点坐标，单位 mm。
    voxel_size_mm : float
        三维体素边长，正有限值，单位 mm。

    返回
    ----
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray, int, numpy.ndarray] | None
        依次返回 ``(voxel_keys_i32, pt_to_vox_i32, voxel_counts_i32, voxel_comp_i32,
        comp_count, origin_f64)``；底层库不可用或越界时返回 ``None``。
    """
    lib = _load_library()
    if lib is None:
        return None
    if (
        isinstance(voxel_size_mm, bool)
        or not np.isfinite(voxel_size_mm)
        or float(voxel_size_mm) <= 0.0
    ):
        return None
    pts = np.ascontiguousarray(points_mm_f64, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        return None
    n = len(pts)
    if n > np.iinfo(np.int32).max:
        return None
    if n == 0:
        return (
            np.empty((0, 3), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            0,
            np.zeros(3, dtype=np.float64),
        )
    out_comp_count = ctypes.c_int(0)
    out_origin = np.empty(3, dtype=np.float64)
    out_pt_to_vox = np.empty(n, dtype=np.int32)
    out_vkeys = np.empty((n, 3), dtype=np.int32)
    out_vcounts = np.empty(n, dtype=np.int32)
    out_vcomp = np.empty(n, dtype=np.int32)
    v_cnt = int(
        lib.voxel_3d_connected_components_f64(
            pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n,
            float(voxel_size_mm),
            ctypes.byref(out_comp_count),
            out_origin.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_pt_to_vox.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_vkeys.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_vcounts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_vcomp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    )
    if v_cnt < 0:
        return None
    out_vkeys.resize((v_cnt, 3), refcheck=False)
    out_vcounts.resize((v_cnt,), refcheck=False)
    out_vcomp.resize((v_cnt,), refcheck=False)
    return (
        out_vkeys,
        out_pt_to_vox,
        out_vcounts,
        out_vcomp,
        int(out_comp_count.value),
        out_origin,
    )


__all__ = [
    "voxel_3d_connected_components_f64",
    "voxelize_raw_cloud_exact_f64",
]
