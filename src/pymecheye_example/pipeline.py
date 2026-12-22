"""端到端编排：相机取图/读取标准帧 → 体素化 → 护栏裁剪 → 拟合删平面 → 去噪 → 干净点云与黑底图。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time
from typing import Literal

from loguru import logger

from .camera import MechEyeDeviceError, capture_mecheye_frame
from .config import PipelineConfig
from .contracts import CameraFrame, CleanSceneResult, DataContractError
from .io import (
    StorageIOError,
    image_to_bgr,
    load_camera_frame,
    save_camera_frame,
    save_clean_scene,
)
from .preprocessing import (
    PreprocessingError,
    build_clean_cloud,
    camera_frame_fingerprint,
    derive_stage_seed,
    estimate_support_plane,
    mask_non_object_pixels,
)
from .voxel import VoxelizationError, voxelize_frame_cloud


class PipelineError(Exception):
    """相机取图、预处理或产物落盘流程失败时抛出。"""


def process_frame(
    frame: CameraFrame,
    config: PipelineConfig,
    *,
    source_type: Literal["mecheye", "offline"] = "offline",
) -> CleanSceneResult:
    """对一帧已同步图像与有组织点云执行全套预处理，产出干净点云与黑底图。

    参数
    ----
    frame : CameraFrame
        图像与点云直接对齐的同步相机帧。
    config : PipelineConfig
        已校验的运行配置（外参、体素边长、护栏裁剪、平面拟合、去噪与黑底图模式）。
    source_type : Literal["mecheye", "offline"]
        标注该帧数据来源，用于摘要审计。

    返回
    ----
    CleanSceneResult
        包含干净点云、黑底图、工作台平面、掩码与去噪审计明细的完整结果。

    异常
    ----
    PipelineError
        数据契约不合法、体素化、平面拟合或去噪失败时抛出。
    """
    t_total_start = time.perf_counter()
    elapsed_s: dict[str, float] = {}
    prep = config.preprocessing
    geom = config.geometry

    try:
        frame.require_direct_point_mapping()
    except DataContractError as exc:
        raise PipelineError(
            f"采集 {frame.capture_id} 不满足图像与点云直接映射契约"
        ) from exc
    if frame.points_frame_id != geom.camera_frame_id:
        raise PipelineError(
            f"点云坐标系与配置不一致: {frame.points_frame_id!r} != {geom.camera_frame_id!r}"
        )

    try:
        t0 = time.perf_counter()
        source_fingerprint = camera_frame_fingerprint(frame)
        effective_seed = derive_stage_seed(
            prep.random_seed,
            source_fingerprint,
            "perception",
        )
        support_plane_seed = derive_stage_seed(
            effective_seed,
            source_fingerprint,
            "perception.support_plane",
        )
        source_image_bgr = image_to_bgr(frame.image)
        elapsed_s["fingerprint_and_image_prep"] = time.perf_counter() - t0

        t1 = time.perf_counter()
        downsampled_cloud = voxelize_frame_cloud(
            frame,
            source_image_bgr,
            voxel_size_mm=prep.voxel_size_mm,
        )
        elapsed_s["voxelization"] = time.perf_counter() - t1

        t2 = time.perf_counter()
        plane_estimate = estimate_support_plane(
            downsampled_cloud,
            geom.t_robot_base_camera,
            prep.support_plane,
            prep.guardrail_crop,
            robot_base_frame_id=geom.robot_base_frame_id,
            random_seed=support_plane_seed,
            point_cloud_denoising=prep.point_cloud_denoising,
        )
        elapsed_s["crop_plane_and_denoise"] = time.perf_counter() - t2

        t3 = time.perf_counter()
        clean_points_mm, clean_colors_rgb = build_clean_cloud(
            downsampled_cloud,
            plane_estimate.object_mask,
        )
        black_bg_mask = (
            plane_estimate.object_mask
            if prep.black_bg_mask_mode == "post_denoising"
            else plane_estimate.image_object_mask
        )
        black_bg_image_bgr = mask_non_object_pixels(source_image_bgr, black_bg_mask)
        elapsed_s["extract_clean_outputs"] = time.perf_counter() - t3
    except (PreprocessingError, StorageIOError, VoxelizationError) as exc:
        raise PipelineError(f"采集 {frame.capture_id} 预处理失败: {exc}") from exc

    if plane_estimate.denoising_result is None:
        raise PipelineError("点云去噪结果缺失")
    elapsed_s["total"] = time.perf_counter() - t_total_start

    support_plane = plane_estimate.as_support_plane()
    logger.info(
        "采集 {} 预处理完成：工作台内点 {}（倾角 {:.3f}°），干净点云 {} 点，耗时 {:.3f} s",
        frame.capture_id,
        support_plane.inlier_count,
        support_plane.tilt_deg,
        len(clean_points_mm),
        elapsed_s["total"],
    )
    return CleanSceneResult(
        capture_id=frame.capture_id,
        source_type=source_type,
        source_image_bgr=source_image_bgr,
        black_bg_image_bgr=black_bg_image_bgr,
        downsampled_cloud=downsampled_cloud,
        clean_points_mm=clean_points_mm,
        clean_colors_rgb=clean_colors_rgb,
        points_frame_id=downsampled_cloud.points_frame_id,
        support_plane=support_plane,
        guardrail_keep_mask=plane_estimate.guardrail_keep_mask,
        image_object_mask=plane_estimate.image_object_mask,
        object_mask=plane_estimate.object_mask,
        black_bg_mask_mode=prep.black_bg_mask_mode,
        denoising_result=plane_estimate.denoising_result,
        source_fingerprint=source_fingerprint,
        base_seed=prep.random_seed,
        support_plane_seed=support_plane_seed,
        elapsed_s=elapsed_s,
    )


def run_pipeline(
    config: PipelineConfig,
    *,
    output_dir_override: Path | None = None,
) -> tuple[CleanSceneResult, Path | None]:
    """按配置获取在线或离线帧、执行全套预处理并按配置保存本地产物。

    参数
    ----
    config : PipelineConfig
        完整运行配置。
    output_dir_override : pathlib.Path | None
        可选的显式输出目录；为 ``None`` 时写入 ``<processed_root>/<capture_id>``。

    返回
    ----
    tuple[CleanSceneResult, pathlib.Path | None]
        ``(result, saved_output_dir)``；未保存本地时第二个元素为 ``None``。

    异常
    ----
    PipelineError
        取图、读帧、预处理或保存产物失败时抛出。
    """
    source = config.source
    geom = config.geometry
    out = config.output

    if source.source_type == "mecheye":
        if source.camera_ip is None:
            raise PipelineError("在线模式缺少 camera_ip")
        capture_id = source.capture_id or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        logger.info(
            "连接 Mech-Eye 相机 {}（曝光模式={}），采集 ID={}",
            source.camera_ip,
            source.depth_source_2d_exposure_mode,
            capture_id,
        )
        try:
            frame = capture_mecheye_frame(
                source.camera_ip,
                capture_id,
                depth_source_2d_exposure_mode=source.depth_source_2d_exposure_mode,
                points_frame_id=geom.camera_frame_id,
            )
        except MechEyeDeviceError as exc:
            raise PipelineError(str(exc)) from exc
        if out.save_raw_frame:
            raw_dir = out.raw_root / frame.capture_id
            try:
                save_camera_frame(frame, raw_dir)
            except StorageIOError as exc:
                raise PipelineError(f"原始标准帧保存失败: {raw_dir}") from exc
            logger.info("原始标准帧已保存到 {}", raw_dir)
    else:
        if source.capture_dir is None:
            raise PipelineError("离线模式缺少 capture_dir")
        logger.info("读取离线标准帧: {}", source.capture_dir)
        try:
            frame = load_camera_frame(source.capture_dir)
        except StorageIOError as exc:
            raise PipelineError(str(exc)) from exc

    result = process_frame(frame, config, source_type=source.source_type)

    saved_dir: Path | None = None
    if out.save_local:
        target_dir = (
            output_dir_override
            if output_dir_override is not None
            else out.processed_root / result.capture_id
        )
        try:
            saved_dir = save_clean_scene(
                result,
                target_dir,
                save_ply=out.save_ply,
                save_npz=out.save_npz,
            )
        except StorageIOError as exc:
            raise PipelineError(str(exc)) from exc
        logger.info("干净点云与黑底图产物已保存到 {}", saved_dir)
    else:
        logger.info("按配置 output.save_local=false，结果仅保留在内存中")

    return result, saved_dir


__all__ = [
    "PipelineError",
    "process_frame",
    "run_pipeline",
]
