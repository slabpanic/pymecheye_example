"""跨平台（Linux / Windows）原生编译加载、配置校验与端到端预处理测试。"""

from __future__ import annotations

import ctypes
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np

from pymecheye_example import (
    CameraFrame,
    ConfigError,
    DeviceIdentity,
    PointCloudDenoisingParameters,
    StreamProfile,
    denoise_object_point_cloud,
    load_camera_frame,
    load_pipeline_config,
    process_frame,
    save_camera_frame,
    save_clean_scene,
    voxelize_frame_cloud,
)
from pymecheye_example import cloud_native, native_lib
from pymecheye_example.denoising import _python_voxel_3d_connected_components
from pymecheye_example.io import image_to_bgr
from pymecheye_example.voxel import _voxelize_numpy_exact_f64


class NativeLibCrossPlatformTests(unittest.TestCase):
    """验证 native_lib.py 的 Windows/Linux 编译发现、缓存目录与容错逻辑。"""

    def test_shared_library_suffix_by_platform(self) -> None:
        with mock.patch.object(native_lib.sys, "platform", "win32"):
            self.assertEqual(native_lib._shared_library_suffix(), ".dll")
        with mock.patch.object(native_lib.sys, "platform", "darwin"):
            self.assertEqual(native_lib._shared_library_suffix(), ".dylib")
        with mock.patch.object(native_lib.sys, "platform", "linux"):
            self.assertEqual(native_lib._shared_library_suffix(), ".so")

    def test_windows_readonly_source_dir_uses_localappdata_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source_dir = tmp_path / "readonly_src"
            source_dir.mkdir()
            local_app_data = tmp_path / "LocalAppData"
            with (
                mock.patch.object(native_lib.sys, "platform", "win32"),
                mock.patch.object(native_lib, "_is_dir_writable", return_value=False),
                mock.patch.dict(
                    native_lib.os.environ,
                    {"LOCALAPPDATA": str(local_app_data)},
                    clear=False,
                ),
            ):
                cache_dir = native_lib.resolve_native_so_cache_dir(source_dir)
            self.assertEqual(cache_dir, local_app_data / "pymecheye_example" / "native")
            self.assertTrue(cache_dir.is_dir())

    def test_current_env_msvc_cl_checks_arch_and_sdk_vars(self) -> None:
        with (
            mock.patch.object(native_lib, "_is_64bit_python", return_value=True),
            mock.patch.object(
                native_lib.shutil,
                "which",
                return_value=r"C:\VS\VC\Tools\MSVC\14.40\bin\Hostx64\x64\cl.exe",
            ),
            mock.patch.dict(
                native_lib.os.environ,
                {
                    "INCLUDE": r"C:\VS\include",
                    "LIB": r"C:\VS\lib\x64",
                    "VSCMD_ARG_TGT_ARCH": "x64",
                },
                clear=True,
            ),
        ):
            found = native_lib._current_env_msvc_cl()
            self.assertIsNotNone(found)
            assert found is not None
            self.assertTrue(found[0].endswith("cl.exe"))

        # 32 位目标工具链在 64 位 Python 下必须被跳过，转而调用 vcvars64.bat。
        with (
            mock.patch.object(native_lib, "_is_64bit_python", return_value=True),
            mock.patch.object(
                native_lib.shutil,
                "which",
                return_value=r"C:\VS\VC\Tools\MSVC\14.40\bin\Hostx64\x86\cl.exe",
            ),
            mock.patch.dict(
                native_lib.os.environ,
                {
                    "INCLUDE": r"C:\VS\include",
                    "LIB": r"C:\VS\lib\x86",
                    "VSCMD_ARG_TGT_ARCH": "x86",
                },
                clear=True,
            ),
        ):
            self.assertIsNone(native_lib._current_env_msvc_cl())

    def test_find_msvc_vcvars_via_vswhere_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vs_root = Path(tmp) / "VS2022" / "BuildTools"
            vcvars64 = vs_root / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            vcvars64.parent.mkdir(parents=True)
            vcvars64.write_text("@echo off\n", encoding="utf-8")
            fake_vswhere = Path(tmp) / "vswhere.exe"
            fake_vswhere.write_text("", encoding="utf-8")

            fake_proc = subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout=f"{vs_root}\r\n",
                stderr="",
            )
            with (
                mock.patch.object(native_lib, "_is_64bit_python", return_value=True),
                mock.patch.object(
                    native_lib, "_find_vswhere", return_value=fake_vswhere
                ),
                mock.patch.object(native_lib.subprocess, "run", return_value=fake_proc),
            ):
                found = native_lib._find_msvc_vcvars(timeout_s=15.0)
            self.assertEqual(found, (vcvars64, ""))

    def test_capture_msvc_env_parses_utf16le_and_skips_drive_vars(self) -> None:
        raw_env_text = (
            "=C:=C:\\Users\\demo\r\n"
            "Path=C:\\VS\\bin\\Hostx64\\x64;C:\\Windows\\System32\r\n"
            "INCLUDE=C:\\VS\\include\r\n"
            "LIB=C:\\VS\\lib\\x64\r\n"
        )
        fake_proc = subprocess.CompletedProcess(
            args="",
            returncode=0,
            stdout=raw_env_text.encode("utf-16-le"),
            stderr=b"",
        )
        with mock.patch.object(native_lib.subprocess, "run", return_value=fake_proc):
            parsed = native_lib._capture_msvc_env(
                Path(r"C:\Program Files\VS\VC\Auxiliary\Build\vcvars64.bat"),
                "",
                timeout_s=10.0,
            )
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertNotIn("=C:", parsed)
        self.assertEqual(
            native_lib._env_get_ci(parsed, "PATH"),
            r"C:\VS\bin\Hostx64\x64;C:\Windows\System32",
        )
        self.assertEqual(native_lib._env_get_ci(parsed, "INCLUDE"), r"C:\VS\include")

    def test_windows_loader_compiles_with_msvc_and_cleans_intermediates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cpp_path = tmp_dir / "sample.cpp"
            cpp_path.write_text(
                'extern "C" int ping() { return 1; }\n', encoding="utf-8"
            )
            recorded_cmds: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                recorded_cmds.append(list(cmd))
                build_cwd = Path(kwargs["cwd"])
                # 模拟 cl.exe 产生 .dll、.obj、.lib、.exp 四个产物
                (build_cwd / "_sample.dll").write_bytes(b"MZ_FAKE_DLL")
                (build_cwd / "_sample.obj").write_bytes(b"OBJ")
                (build_cwd / "_sample.lib").write_bytes(b"LIB")
                (build_cwd / "_sample.exp").write_bytes(b"EXP")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            configured = []
            fake_cdll = mock.MagicMock(spec=ctypes.CDLL)
            loader = native_lib.CppSharedLibraryLoader(
                cpp_path,
                library_prefix="sample",
                configure_symbols=lambda lib: configured.append(lib),
                fallback_label="Python",
            )
            with (
                mock.patch.object(native_lib.sys, "platform", "win32"),
                mock.patch.object(
                    native_lib,
                    "_resolve_msvc_toolchain",
                    return_value=(r"C:\VS\cl.exe", {"PATH": r"C:\VS"}),
                ),
                mock.patch.object(native_lib.subprocess, "run", side_effect=fake_run),
                mock.patch.object(native_lib.ctypes, "CDLL", return_value=fake_cdll),
            ):
                loaded = loader.load()

            self.assertIs(loaded, fake_cdll)
            self.assertEqual(configured, [fake_cdll])
            self.assertEqual(len(recorded_cmds), 1)
            cmd = recorded_cmds[0]
            self.assertEqual(cmd[0], r"C:\VS\cl.exe")
            for required_flag in ("/O2", "/std:c++17", "/EHsc", "/MT", "/LD", "/utf-8"):
                self.assertIn(required_flag, cmd)

            # 缓存目录仅保留 .cpp 和 .dll，不残留 .obj / .lib / .exp 或临时目录
            remaining = sorted(item.name for item in tmp_dir.iterdir())
            self.assertEqual(len(remaining), 2)
            self.assertEqual(remaining[1], "sample.cpp")
            self.assertTrue(remaining[0].startswith("_sample_"))
            self.assertTrue(remaining[0].endswith(".dll"))

    def test_windows_loader_removes_broken_dll_on_load_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cpp_path = tmp_dir / "broken.cpp"
            cpp_path.write_text("int broken() { return 0; }\n", encoding="utf-8")

            def fake_run(cmd, **kwargs):
                build_cwd = Path(kwargs["cwd"])
                (build_cwd / "_broken.dll").write_bytes(b"BAD_PE")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            loader = native_lib.CppSharedLibraryLoader(
                cpp_path,
                library_prefix="broken",
                configure_symbols=lambda _lib: None,
                fallback_label="Python",
            )
            with (
                mock.patch.object(native_lib.sys, "platform", "win32"),
                mock.patch.object(
                    native_lib,
                    "_resolve_msvc_toolchain",
                    return_value=(r"C:\VS\cl.exe", {"PATH": r"C:\VS"}),
                ),
                mock.patch.object(native_lib.subprocess, "run", side_effect=fake_run),
                mock.patch.object(
                    native_lib.ctypes,
                    "CDLL",
                    side_effect=OSError("[WinError 193] invalid image"),
                ),
            ):
                loaded = loader.load()

            self.assertIsNone(loaded)
            self.assertEqual(list(tmp_dir.glob("*.dll")), [])

    def test_windows_loader_falls_back_to_mingw_gxx_and_handles_replace_race(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cpp_path = tmp_dir / "mingw.cpp"
            cpp_path.write_text('extern "C" int ok() { return 1; }\n', encoding="utf-8")
            recorded_cmds: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                recorded_cmds.append(list(cmd))
                out_idx = cmd.index("-o") + 1
                Path(cmd[out_idx]).write_bytes(b"MZ_MINGW")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            def fake_replace(src, dst):
                # 模拟并发进程已先写入并占用同名 DLL
                Path(dst).write_bytes(b"MZ_EXISTING")
                raise PermissionError("file in use")

            fake_cdll = mock.MagicMock(spec=ctypes.CDLL)
            loader = native_lib.CppSharedLibraryLoader(
                cpp_path,
                library_prefix="mingw",
                configure_symbols=lambda _lib: None,
                fallback_label="Python",
            )
            with (
                mock.patch.object(native_lib.sys, "platform", "win32"),
                mock.patch.object(native_lib, "_is_64bit_python", return_value=True),
                mock.patch.object(
                    native_lib, "_resolve_msvc_toolchain", return_value=None
                ),
                mock.patch.object(
                    native_lib.shutil,
                    "which",
                    side_effect=lambda name: (
                        r"C:\msys64\mingw64\bin\g++.exe" if name == "g++" else None
                    ),
                ),
                mock.patch.object(native_lib.subprocess, "run", side_effect=fake_run),
                mock.patch.object(native_lib.os, "replace", side_effect=fake_replace),
                mock.patch.object(native_lib.ctypes, "CDLL", return_value=fake_cdll),
            ):
                loaded = loader.load()

            self.assertIs(loaded, fake_cdll)
            self.assertEqual(len(recorded_cmds), 1)
            self.assertIn("-m64", recorded_cmds[0])
            self.assertIn("-static-libstdc++", recorded_cmds[0])

    def test_cloud_native_cpp_exports_symbols_on_windows(self) -> None:
        source = cloud_native._CPP_PATH.read_text(encoding="utf-8")
        self.assertIn("__declspec(dllexport)", source)
        self.assertIn("CLOUD_NATIVE_EXPORT int voxelize_cloud_exact_f64(", source)
        self.assertIn(
            "CLOUD_NATIVE_EXPORT int voxel_3d_connected_components_f64(", source
        )


class CloudNativeAndPipelineTests(unittest.TestCase):
    """验证 C++17 原生实现与纯 NumPy/SciPy 回退结果一致以及端到端流水线。"""

    def _build_synthetic_frame(self) -> CameraFrame:
        height, width = 120, 160
        yy, xx = np.meshgrid(
            np.arange(height, dtype=np.float64),
            np.arange(width, dtype=np.float64),
            indexing="ij",
        )
        # 相机坐标系构造：工作台在 z = 1364.5 mm 附近，中央有高 60 mm 的工件块，
        # 右上角放一小簇悬空鬼影点测试去噪。
        x_mm = (xx - width / 2.0) * 1.5
        y_mm = (yy - height / 2.0) * 1.5
        z_mm = np.full((height, width), 1364.5, dtype=np.float64)

        obj_region = (yy >= 45) & (yy < 75) & (xx >= 55) & (xx < 95)
        z_mm[obj_region] = 1304.5

        floating_region = (yy >= 18) & (yy < 22) & (xx >= 110) & (xx < 114)
        z_mm[floating_region] = 1150.0

        points_mm = np.stack((x_mm, y_mm, z_mm), axis=-1)
        points_mm[:4, :] = np.nan
        image = np.full((height, width), 120, dtype=np.uint8)
        image[obj_region] = 220
        image[floating_region] = 180

        return CameraFrame(
            capture_id="synthetic_cross_platform",
            device=DeviceIdentity(
                device_type="mecheye",
                model="Mech-Eye-Test",
                serial_number="SN0001",
                firmware_version="2.6.0",
                sdk_version="2.6.0",
            ),
            image=image,
            image_profile=StreamProfile(
                stream_name="depth_source_2d",
                width_px=width,
                height_px=height,
                fps=None,
                pixel_format="uint8",
                frame_id="mecheye_depth_source_optical",
                pixel_grid_id="mecheye_depth_source_grid",
            ),
            points_mm=points_mm,
            points_frame_id="mecheye_camera",
            points_pixel_grid_id="mecheye_depth_source_grid",
            host_monotonic_start_ns=100,
            host_monotonic_end_ns=200,
        )

    def test_cpp_and_numpy_backends_match_exactly(self) -> None:
        frame = self._build_synthetic_frame()
        bgr = image_to_bgr(frame.image)
        raw_pts = np.ascontiguousarray(frame.points_mm.reshape(-1, 3), dtype=np.float64)

        cpp_res = cloud_native.voxelize_raw_cloud_exact_f64(
            raw_pts, frame.image, 0.5, is_grayscale=True
        )
        self.assertIsNotNone(cpp_res)
        assert cpp_res is not None
        (
            cpp_valid,
            cpp_pts,
            _cpp_pts32,
            cpp_cols,
            cpp_keys,
            cpp_rep,
            cpp_rev,
        ) = cpp_res

        np_valid, np_pts, np_cols, np_keys, np_rep, np_rev = _voxelize_numpy_exact_f64(
            raw_pts, frame.image, 0.5, is_grayscale=True
        )
        self.assertEqual(cpp_valid, np_valid)
        np.testing.assert_allclose(cpp_pts, np_pts, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(cpp_cols, np_cols, rtol=0.0, atol=1e-6)
        np.testing.assert_array_equal(cpp_keys, np_keys)
        np.testing.assert_array_equal(cpp_rep, np_rep)
        np.testing.assert_array_equal(cpp_rev, np_rev)

        # 验证 3D 连通分量在 C++ 与 Python 回退路径结果一致
        cc_cpp = cloud_native.voxel_3d_connected_components_f64(cpp_pts, 5.0)
        self.assertIsNotNone(cc_cpp)
        assert cc_cpp is not None
        cc_py = _python_voxel_3d_connected_components(cpp_pts, 5.0)
        self.assertEqual(cc_cpp[4], cc_py[4])
        np.testing.assert_array_equal(cc_cpp[0], cc_py[0])
        np.testing.assert_array_equal(cc_cpp[1], cc_py[1])
        np.testing.assert_array_equal(cc_cpp[2], cc_py[2])
        np.testing.assert_array_equal(cc_cpp[3], cc_py[3])

        # 验证 voxelize_frame_cloud 能通过 C++ 与回退路径一致运行
        cloud_cpp = voxelize_frame_cloud(frame, bgr, voxel_size_mm=0.5)
        self.assertEqual(cloud_cpp.backend, "cloud_native_cpp")
        with mock.patch(
            "pymecheye_example.voxel.voxelize_raw_cloud_exact_f64", return_value=None
        ):
            cloud_np = voxelize_frame_cloud(frame, bgr, voxel_size_mm=0.5)
        self.assertEqual(cloud_np.backend, "numpy_exact_f64")
        np.testing.assert_allclose(
            cloud_cpp.points_mm, cloud_np.points_mm, rtol=0.0, atol=1e-12
        )

    def test_end_to_end_offline_roundtrip_and_config_validation(self) -> None:
        frame = self._build_synthetic_frame()
        base_config = load_pipeline_config()
        # 缩小护栏裁剪，确保 160px 宽的合成图可以正常通过
        from dataclasses import replace
        from pymecheye_example import GuardrailCropParameters

        test_config = replace(
            base_config,
            preprocessing=replace(
                base_config.preprocessing,
                guardrail_crop=GuardrailCropParameters(
                    left_top_remove_distance_px=5.0,
                    left_bottom_remove_distance_px=5.0,
                    right_top_remove_distance_px=5.0,
                    right_bottom_remove_distance_px=5.0,
                ),
                point_cloud_denoising=PointCloudDenoisingParameters(
                    mode="floating_cluster_filter",
                    voxel_size_mm=5.0,
                    body_min_voxel_count=20,
                    border_body_min_point_count=500,
                    floating_min_body_distance_mm=20.0,
                    floating_min_elevation_gap_mm=30.0,
                    surround_ring_radius_px=8,
                    isolated_dust_max_point_count=10,
                    isolated_dust_min_body_distance_mm=20.0,
                ),
            ),
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_dir = tmp_dir / "raw_frame"
            out_dir = tmp_dir / "processed_frame"
            save_camera_frame(frame, raw_dir)
            reloaded = load_camera_frame(raw_dir)
            result = process_frame(reloaded, test_config, source_type="offline")
            save_clean_scene(result, out_dir)

            self.assertGreater(len(result.clean_points_mm), 0)
            self.assertGreaterEqual(
                result.denoising_result.removed_floating_component_count
                + result.denoising_result.removed_dust_component_count,
                1,
            )
            for filename in (
                "black_bg_image.png",
                "clean_cloud.ply",
                "clean_cloud.npz",
                "summary.json",
            ):
                self.assertTrue((out_dir / filename).is_file(), filename)

        # 验证 capture_id 跨平台拒绝正反斜杠与相对目录名
        with tempfile.TemporaryDirectory() as tmp:
            bad_cfg_path = Path(tmp) / "bad_pipeline.yaml"
            raw_text = (
                Path(base_config.config_path).read_text(encoding="utf-8")
            ).replace("capture_id: null", 'capture_id: "foo\\\\bar"')
            bad_cfg_path.write_text(raw_text, encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_pipeline_config(bad_cfg_path)


if __name__ == "__main__":
    unittest.main()
