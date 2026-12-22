"""无损 PNG 读写、标准帧落盘与回放、二进制 PLY 及干净场景产物导出。

标准帧格式与 ``ai_trim`` 完全兼容，由 ``image.png``、``points_mm.npy`` 和
``metadata.json`` 三个文件组成，可直接互读回放。
"""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4

import numpy as np
from PIL import Image

from .contracts import (
    CameraFrame,
    CleanSceneResult,
    DataContractError,
    DeviceIdentity,
    StreamProfile,
)


class StorageIOError(Exception):
    """图像、标准帧、点云 PLY/NPZ 或摘要文件读写失败时抛出。"""


def _to_pillow_pixels(image: np.ndarray) -> np.ndarray:
    """将 uint8 灰度/BGR/BGRA 图像转为 Pillow 独占 RGB(A)/L 像素数组。"""
    value = np.asarray(image)
    if value.dtype != np.uint8:
        raise StorageIOError("PNG 输入必须为 uint8")
    if value.ndim == 2:
        return value.copy()
    if value.ndim == 3 and value.shape[2] == 3:
        return value[..., ::-1].copy()
    if value.ndim == 3 and value.shape[2] == 4:
        return value[..., [2, 1, 0, 3]].copy()
    raise StorageIOError("PNG 输入必须为灰度、BGR 或 BGRA")


def image_to_bgr(image: np.ndarray) -> np.ndarray:
    """将 uint8 灰度/BGR/BGRA 图像归一化为连续 3 通道 BGR 副本。

    参数
    ----
    image : numpy.ndarray
        形状为 ``(h, w)``、``(h, w, 3)`` 或 ``(h, w, 4)`` 的 uint8 图像。

    返回
    ----
    numpy.ndarray
        形状为 ``(h, w, 3)`` 的连续 uint8 BGR 图像副本。

    异常
    ----
    StorageIOError
        图像 dtype 或通道数不符合要求时抛出。
    """
    value = np.asarray(image)
    if value.dtype != np.uint8:
        raise StorageIOError(f"图像 dtype 必须为 uint8，当前为 {value.dtype}")
    if value.ndim == 2:
        return np.ascontiguousarray(np.repeat(value[:, :, None], 3, axis=2))
    if value.ndim == 3 and value.shape[2] == 3:
        return np.ascontiguousarray(value.copy())
    if value.ndim == 3 and value.shape[2] == 4:
        return np.ascontiguousarray(value[:, :, :3].copy())
    raise StorageIOError(f"不支持的图像形状: {value.shape}")


def save_png(image: np.ndarray, path: Path, *, compress_level: int = 1) -> None:
    """将 uint8 灰度/BGR/BGRA 图像无损保存为 PNG。

    参数
    ----
    image : numpy.ndarray
        待保存的 uint8 图像数组。
    path : pathlib.Path
        输出 PNG 文件路径。
    compress_level : int
        PNG 压缩级别（0~9），默认 ``1``。

    异常
    ----
    StorageIOError
        图像契约不合法或写入失败时抛出。
    """
    pixels = _to_pillow_pixels(image)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with Image.fromarray(pixels) as owned_image:
            owned_image.save(
                path,
                format="PNG",
                optimize=False,
                compress_level=compress_level,
            )
    except (OSError, ValueError) as exc:
        raise StorageIOError(f"PNG 保存失败: {path}") from exc


def load_png(path: Path) -> np.ndarray:
    """从 PNG 读取 uint8 灰度、BGR 或 BGRA 图像。

    参数
    ----
    path : pathlib.Path
        已存在的 PNG 文件路径。

    返回
    ----
    numpy.ndarray
        独占存储的 uint8 灰度、BGR 或 BGRA 数组。

    异常
    ----
    StorageIOError
        文件不存在、格式非 PNG 或像素类型不合法时抛出。
    """
    try:
        with Image.open(path) as image:
            if image.format != "PNG":
                raise StorageIOError("图像文件必须使用 PNG 编码")
            if image.mode == "P":
                image = image.convert("RGBA" if "transparency" in image.info else "RGB")
            elif image.mode == "1":
                image = image.convert("L")
            pixels = np.array(image)
    except (OSError, ValueError) as exc:
        raise StorageIOError(f"PNG 读取失败: {path}") from exc
    if pixels.dtype != np.uint8:
        raise StorageIOError("PNG 必须解码为 uint8")
    if pixels.ndim == 2:
        return pixels
    if pixels.shape[2] == 3:
        return pixels[..., ::-1].copy()
    if pixels.shape[2] == 4:
        return pixels[..., [2, 1, 0, 3]].copy()
    raise StorageIOError("PNG 通道数不合法")


def is_standard_capture_dir(path: Path) -> bool:
    """判断目录是否包含标准离线帧的三个必需文件。"""
    return (
        path.is_dir()
        and (path / "image.png").is_file()
        and (path / "points_mm.npy").is_file()
        and (path / "metadata.json").is_file()
    )


def camera_frame_metadata_to_dict(frame: CameraFrame) -> dict[str, object]:
    """将相机帧元数据序列化为与 ``ai_trim`` 兼容的字典。"""
    return {
        "capture_id": frame.capture_id,
        "device": asdict(frame.device),
        "image_profile": asdict(frame.image_profile),
        "points_frame_id": frame.points_frame_id,
        "points_pixel_grid_id": frame.points_pixel_grid_id,
        "points_shape": (
            list(frame.points_mm.shape) if frame.points_mm is not None else None
        ),
        "points_unit": "mm" if frame.points_mm is not None else None,
        "device_timestamp_us": frame.device_timestamp_us,
        "host_monotonic_start_ns": frame.host_monotonic_start_ns,
        "host_monotonic_end_ns": frame.host_monotonic_end_ns,
        "frame_index": frame.frame_index,
        "camera_parameters": frame.camera_parameters,
        "metadata": frame.metadata,
    }


def save_camera_frame(frame: CameraFrame, capture_dir: Path) -> None:
    """通过同级临时目录将相机帧原子保存为标准帧目录（禁止覆盖已存在目录）。

    参数
    ----
    frame : CameraFrame
        待保存的同步相机帧。
    capture_dir : pathlib.Path
        尚不存在的目标采集目录。

    异常
    ----
    StorageIOError
        目录已存在、数据契约不合法或写入失败时抛出。
    """
    try:
        frame.require_direct_point_mapping()
    except DataContractError as exc:
        raise StorageIOError(f"采集 {frame.capture_id} 不满足直接映射契约") from exc
    if frame.points_mm is None:
        raise StorageIOError(f"采集 {frame.capture_id} 缺少有组织点云")

    temporary_dir: Path | None = None
    try:
        capture_dir.parent.mkdir(parents=True, exist_ok=True)
        if capture_dir.exists():
            raise StorageIOError(f"采集目录已存在，禁止覆盖: {capture_dir}")
        temporary_dir = capture_dir.parent / (
            f".{capture_dir.name}.partial-{uuid4().hex}"
        )
        temporary_dir.mkdir(exist_ok=False)
        save_png(frame.image, temporary_dir / "image.png", compress_level=0)
        np.save(temporary_dir / "points_mm.npy", frame.points_mm, allow_pickle=False)
        metadata = camera_frame_metadata_to_dict(frame)
        (temporary_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if capture_dir.exists():
            raise StorageIOError(f"采集目录已存在，禁止覆盖: {capture_dir}")
        temporary_dir.rename(capture_dir)
        temporary_dir = None
    except FileExistsError as exc:
        raise StorageIOError(f"采集目录已存在，禁止覆盖: {capture_dir}") from exc
    except (OSError, TypeError, ValueError) as exc:
        raise StorageIOError(
            f"采集 {frame.capture_id} 保存失败: {capture_dir}"
        ) from exc
    finally:
        if temporary_dir is not None and temporary_dir.exists():
            shutil.rmtree(temporary_dir, ignore_errors=True)


def load_camera_frame(capture_dir: Path) -> CameraFrame:
    """从标准帧目录加载并校验 ``CameraFrame``。

    参数
    ----
    capture_dir : pathlib.Path
        包含 ``image.png``、``points_mm.npy`` 和 ``metadata.json`` 的目录。

    返回
    ----
    CameraFrame
        通过直接映射校验的同步相机帧。

    异常
    ----
    StorageIOError
        文件缺失、内容损坏或元数据不合法时抛出。
    """
    image_path = capture_dir / "image.png"
    points_path = capture_dir / "points_mm.npy"
    metadata_path = capture_dir / "metadata.json"
    try:
        image = load_png(image_path)
        points = np.load(points_path, allow_pickle=False)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (StorageIOError, OSError, ValueError, json.JSONDecodeError) as exc:
        raise StorageIOError(f"离线采集读取失败: {capture_dir}") from exc

    try:
        if not isinstance(metadata, dict):
            raise ValueError("metadata.json 根对象必须是映射")
        capture_id = metadata["capture_id"]
        raw_points_frame_id = metadata["points_frame_id"]
        raw_points_pixel_grid_id = metadata["points_pixel_grid_id"]
        if not all(
            isinstance(value, str) and value.strip()
            for value in (capture_id, raw_points_frame_id, raw_points_pixel_grid_id)
        ):
            raise ValueError(
                "capture_id / points_frame_id / points_pixel_grid_id 必须为非空字符串"
            )
        points_unit = metadata.get("points_unit")
        if points_unit is not None and points_unit != "mm":
            raise ValueError(f"离线点云单位必须为 mm，当前为 {points_unit!r}")
        points_shape = metadata.get("points_shape")
        if points_shape is not None and points_shape != list(points.shape):
            raise ValueError(
                f"离线点云形状与元数据不一致: {list(points.shape)} != {points_shape!r}"
            )
        device = DeviceIdentity(**metadata["device"])
        profile = StreamProfile(**metadata["image_profile"])
        frame = CameraFrame(
            capture_id=capture_id,
            device=device,
            image=image,
            image_profile=profile,
            points_mm=points,
            points_frame_id=raw_points_frame_id,
            points_pixel_grid_id=raw_points_pixel_grid_id,
            depth_mm=None,
            depth_frame_id=None,
            depth_pixel_grid_id=None,
            device_timestamp_us=metadata.get("device_timestamp_us"),
            host_monotonic_start_ns=int(metadata["host_monotonic_start_ns"]),
            host_monotonic_end_ns=int(metadata["host_monotonic_end_ns"]),
            frame_index=metadata.get("frame_index"),
            camera_parameters=dict(metadata.get("camera_parameters", {})),
            metadata=dict(metadata.get("metadata", {})),
        )
        frame.require_direct_point_mapping()
    except (DataContractError, KeyError, TypeError, ValueError) as exc:
        raise StorageIOError(f"离线采集元数据不合法: {capture_dir}") from exc
    return frame


def save_point_cloud_ply(
    points_mm: np.ndarray,
    colors_rgb: np.ndarray,
    path: Path,
) -> None:
    """将带 RGB 颜色的三维点云无损写入标准小端二进制 PLY 文件。

    参数
    ----
    points_mm : numpy.ndarray
        形状为 ``(n, 3)`` 的有限点云坐标，单位 mm。
    colors_rgb : numpy.ndarray
        形状为 ``(n, 3)`` 的 RGB 颜色，取值 ``[0, 1]``。
    path : pathlib.Path
        目标 ``.ply`` 文件路径。

    异常
    ----
    StorageIOError
        输入形状不合法或写入失败时抛出。
    """
    pts = np.asarray(points_mm, dtype=np.float64)
    cols = np.asarray(colors_rgb, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or cols.shape != pts.shape:
        raise StorageIOError(
            f"PLY 点云与颜色形状不合法: points={pts.shape}, colors={cols.shape}"
        )
    if len(pts) and not (np.isfinite(pts).all() and np.isfinite(cols).all()):
        raise StorageIOError("PLY 点云或颜色包含 NaN/Inf")

    vertex_count = len(pts)
    rgb_u8 = np.clip(np.rint(cols * 255.0), 0.0, 255.0).astype(np.uint8)
    vertex_dtype = np.dtype(
        [
            ("x", "<f8"),
            ("y", "<f8"),
            ("z", "<f8"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )
    structured = np.empty(vertex_count, dtype=vertex_dtype)
    if vertex_count:
        structured["x"] = pts[:, 0]
        structured["y"] = pts[:, 1]
        structured["z"] = pts[:, 2]
        structured["red"] = rgb_u8[:, 0]
        structured["green"] = rgb_u8[:, 1]
        structured["blue"] = rgb_u8[:, 2]

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment unit=mm\n"
        f"element vertex {vertex_count}\n"
        "property double x\n"
        "property double y\n"
        "property double z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")

    staged = path.parent / f".{path.name}.partial-{uuid4().hex}"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with staged.open("wb") as handle:
            handle.write(header)
            if vertex_count:
                handle.write(structured.tobytes())
        os.replace(staged, path)
    except OSError as exc:
        staged.unlink(missing_ok=True)
        raise StorageIOError(f"PLY 点云保存失败: {path}") from exc


def build_clean_scene_summary(result: CleanSceneResult) -> dict[str, object]:
    """构造可写入 ``summary.json`` 的处理统计与审计字典。"""
    guardrail_keep_px = int(np.count_nonzero(result.guardrail_keep_mask))
    total_px = int(result.guardrail_keep_mask.size)
    black_bg_mask = (
        result.object_mask
        if result.black_bg_mask_mode == "post_denoising"
        else result.image_object_mask
    )
    kept_bg_px = int(np.count_nonzero(black_bg_mask))
    return {
        "capture_id": result.capture_id,
        "source_type": result.source_type,
        "image_shape_hw": [
            int(result.source_image_bgr.shape[0]),
            int(result.source_image_bgr.shape[1]),
        ],
        "points_frame_id": result.points_frame_id,
        "points_unit": "mm",
        "voxelization": {
            "voxel_size_mm": float(result.downsampled_cloud.voxel_size_mm),
            "backend": result.downsampled_cloud.backend,
            "raw_valid_point_count": int(
                result.downsampled_cloud.valid_source_point_count
            ),
            "voxel_point_count": int(len(result.downsampled_cloud.points_mm)),
        },
        "guardrail_crop": {
            "keep_pixel_count": guardrail_keep_px,
            "removed_pixel_count": total_px - guardrail_keep_px,
        },
        "support_plane": result.support_plane.as_metadata(),
        "point_cloud_denoising": result.denoising_result.as_metadata(),
        "clean_point_cloud": {
            "point_count": int(len(result.clean_points_mm)),
            "kept_object_pixel_count": int(np.count_nonzero(result.object_mask)),
            "masked_object_pixel_count": total_px
            - int(np.count_nonzero(result.object_mask)),
        },
        "black_bg_image": {
            "mask_mode": result.black_bg_mask_mode,
            "kept_pixel_count": kept_bg_px,
            "masked_pixel_count": total_px - kept_bg_px,
        },
        "reproducibility": {
            "source_fingerprint": result.source_fingerprint,
            "base_seed": int(result.base_seed),
            "support_plane_seed": int(result.support_plane_seed),
        },
        "elapsed_s": {
            key: round(float(value), 6) for key, value in result.elapsed_s.items()
        },
    }


def save_clean_scene(
    result: CleanSceneResult,
    output_dir: Path,
    *,
    save_ply: bool = True,
    save_npz: bool = True,
) -> Path:
    """将黑底图、干净点云（PLY/NPZ）与处理摘要原子发布到输出目录。

    参数
    ----
    result : CleanSceneResult
        预处理完成后生成的干净点云与黑底图结果。
    output_dir : pathlib.Path
        本帧输出目录（不存在时创建；若已存在则禁止覆盖）。
    save_ply : bool
        是否导出 ``clean_cloud.ply``。
    save_npz : bool
        是否导出 ``clean_cloud.npz``。

    返回
    ----
    pathlib.Path
        已发布的输出目录路径。

    异常
    ----
    StorageIOError
        输出目录已存在或任一文件写入失败时抛出。
    """
    temporary_dir: Path | None = None
    try:
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        if output_dir.exists():
            raise StorageIOError(f"输出目录已存在，禁止覆盖: {output_dir}")
        temporary_dir = output_dir.parent / (
            f".{output_dir.name}.partial-{uuid4().hex}"
        )
        temporary_dir.mkdir(exist_ok=False)

        save_png(result.black_bg_image_bgr, temporary_dir / "black_bg_image.png")
        if save_ply:
            save_point_cloud_ply(
                result.clean_points_mm,
                result.clean_colors_rgb,
                temporary_dir / "clean_cloud.ply",
            )
        if save_npz:
            np.savez_compressed(
                temporary_dir / "clean_cloud.npz",
                points_mm=result.clean_points_mm,
                colors_rgb=result.clean_colors_rgb,
                object_mask=result.object_mask,
                image_object_mask=result.image_object_mask,
                guardrail_keep_mask=result.guardrail_keep_mask,
            )
        summary = build_clean_scene_summary(result)
        (temporary_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if output_dir.exists():
            raise StorageIOError(f"输出目录已存在，禁止覆盖: {output_dir}")
        temporary_dir.rename(output_dir)
        temporary_dir = None
    except FileExistsError as exc:
        raise StorageIOError(f"输出目录已存在，禁止覆盖: {output_dir}") from exc
    except (OSError, TypeError, ValueError) as exc:
        raise StorageIOError(f"干净场景产物保存失败: {output_dir}") from exc
    finally:
        if temporary_dir is not None and temporary_dir.exists():
            shutil.rmtree(temporary_dir, ignore_errors=True)
    return output_dir


__all__ = [
    "StorageIOError",
    "build_clean_scene_summary",
    "camera_frame_metadata_to_dict",
    "image_to_bgr",
    "is_standard_capture_dir",
    "load_camera_frame",
    "load_png",
    "save_camera_frame",
    "save_clean_scene",
    "save_png",
    "save_point_cloud_ply",
]
