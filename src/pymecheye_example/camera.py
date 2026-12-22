"""Mech-Eye 3D 相机设备适配器。

通过 ``pymecheye`` 的 nanobind 绑定调用厂商 C++ SDK，同步采集灰度深度源二维图像
与同像素网格有组织点云；返回值仅持有独立 NumPy 数组，不保留任何厂商 SDK 对象。
"""

from __future__ import annotations

import time
from typing import Literal

import numpy as np

from .contracts import (
    CameraFrame,
    DataContractError,
    DeviceIdentity,
    StreamProfile,
)

DepthSource2DExposureMode = Literal["timed", "flash"]


class MechEyeDeviceError(Exception):
    """Mech-Eye SDK 加载、连接、采集或数据契约校验失败时抛出。"""


def capture_mecheye_frame(
    ip: str,
    capture_id: str,
    *,
    depth_source_2d_exposure_mode: DepthSource2DExposureMode = "timed",
    image_frame_id: str = "mecheye_depth_source_optical",
    points_frame_id: str = "mecheye_camera",
    pixel_grid_id: str = "mecheye_depth_source_grid",
) -> CameraFrame:
    """采集一帧同步深度源二维图与同网格有组织三维点云。

    参数
    ----
    ip : str
        Mech-Eye 相机 IPv4 地址。
    capture_id : str
        调用方分配的唯一采集 ID。
    depth_source_2d_exposure_mode : Literal["timed", "flash"]
        深度源二维图像曝光模式；采集前设置并回读确认。
    image_frame_id, points_frame_id, pixel_grid_id : str
        数据契约使用的坐标系与像素网格标识。

    返回
    ----
    CameraFrame
        不持有厂商 SDK 对象的同步采集帧（点云单位 mm，无效点为 ``NaN``）。

    异常
    ----
    MechEyeDeviceError
        SDK 不可用、连接/采集失败或帧不满足直接映射约束时抛出。
    """
    try:
        from mecheye.area_scan_3d_camera import Camera
        from mecheye.shared import MechEyeError
    except ImportError as exc:
        raise MechEyeDeviceError(f"Mech-Eye SDK (pymecheye) 加载失败: {exc}") from exc

    try:
        with Camera(ip) as camera:
            actual_exposure_mode = camera.configure_depth_source_2d_exposure(
                depth_source_2d_exposure_mode
            )
            started_ns = time.monotonic_ns()
            image, raw_points = camera.capture_points()
            ended_ns = time.monotonic_ns()
            device_info = camera.device_info
            camera_parameters = camera.camera_parameters
    except MechEyeError as exc:
        raise MechEyeDeviceError(f"Mech-Eye 采集 {capture_id} 失败: {exc}") from exc

    try:
        points = np.array(raw_points, dtype=np.float64, copy=True)
        points[~np.isfinite(points)] = np.nan
        points[np.all(points == 0.0, axis=2)] = np.nan
        image_array = np.asarray(image).copy()
        height, width = image_array.shape[:2]
        identity_keys = {
            "device_type",
            "model",
            "serial_number",
            "firmware_version",
            "sdk_version",
        }
        frame = CameraFrame(
            capture_id=capture_id,
            device=DeviceIdentity(
                device_type=str(device_info.get("device_type", "mecheye")),
                model=str(device_info.get("model", "unknown")),
                serial_number=str(device_info.get("serial_number", "")),
                firmware_version=str(device_info.get("firmware_version", "unknown")),
                sdk_version=str(device_info.get("sdk_version", "unknown")),
                metadata={
                    key: value
                    for key, value in device_info.items()
                    if key not in identity_keys
                },
            ),
            image=image_array,
            image_profile=StreamProfile(
                stream_name="depth_source_2d",
                width_px=width,
                height_px=height,
                fps=None,
                pixel_format=str(image_array.dtype),
                frame_id=image_frame_id,
                pixel_grid_id=pixel_grid_id,
            ),
            points_mm=points,
            points_frame_id=points_frame_id,
            points_pixel_grid_id=pixel_grid_id,
            depth_mm=None,
            depth_frame_id=None,
            depth_pixel_grid_id=None,
            device_timestamp_us=None,
            host_monotonic_start_ns=started_ns,
            host_monotonic_end_ns=ended_ns,
            frame_index=None,
            camera_parameters=camera_parameters,
            metadata={
                "source": "capture_depth_source_2d_and_3d",
                "device_timestamp_evidence": "not_available_from_current_wrapper",
                "device_identity_evidence": "sdk_camera_info",
                "depth_source_2d_exposure_parameter": "Scan2DPatternRoleExposureMode",
                "depth_source_2d_exposure_mode": actual_exposure_mode,
            },
        )
        frame.require_direct_point_mapping()
    except (DataContractError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise MechEyeDeviceError(
            f"Mech-Eye 采集 {capture_id} 数据契约不合法: {exc}"
        ) from exc
    return frame


__all__ = [
    "DepthSource2DExposureMode",
    "MechEyeDeviceError",
    "capture_mecheye_frame",
]
