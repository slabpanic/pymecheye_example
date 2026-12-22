"""Mech-Eye 3D 取图与点云/黑底图预处理命令行入口。

使用示例::

    # 按 config/pipeline.yaml 默认配置运行（默认连接 Mech-Eye 相机）
    uv run pymecheye-example

    # 使用离线标准帧目录运行并输出到指定目录
    uv run pymecheye-example --capture-dir ../ai_trim/Output/raw/<capture_id>
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import ipaddress
from pathlib import Path
from typing import cast

from loguru import logger

from .config import ConfigError, load_pipeline_config
from .contracts import BlackBgMaskMode
from .paths import ProjectLayoutError, resolve_input_path
from .pipeline import PipelineError, run_pipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pymecheye-example",
        description=(
            "从 Mech-Eye 相机或离线标准帧执行全帧体素化、护栏裁剪、"
            "工作台平面拟合剔除与三维去噪，导出干净点云与黑底图。"
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="主配置文件路径（默认 config/pipeline.yaml）",
    )
    parser.add_argument(
        "--capture-dir",
        type=Path,
        default=None,
        help="离线标准帧目录（指定后临时切换为 offline 模式）",
    )
    parser.add_argument(
        "--camera-ip",
        type=str,
        default=None,
        help="临时覆盖在线相机 IPv4 地址（指定后切换为 mecheye 模式）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="显式指定本帧处理结果输出目录（默认 <processed_root>/<capture_id>）",
    )
    parser.add_argument(
        "--black-bg-mask-mode",
        choices=("pre_denoising", "post_denoising"),
        default=None,
        help="临时覆盖黑底图掩码模式",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="仅在内存中执行，不写入本地文件",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """命令行主入口并返回进程退出码。

    参数
    ----
    argv : list[str] | None
        命令行参数列表；为 ``None`` 时读取 ``sys.argv[1:]``。

    返回
    ----
    int
        成功返回 ``0``，失败返回 ``1``。
    """
    args = _build_parser().parse_args(argv)
    if args.capture_dir is not None and args.camera_ip is not None:
        logger.error("--capture-dir 与 --camera-ip 不能同时指定")
        return 1

    try:
        config_path = (
            resolve_input_path(args.config) if args.config is not None else None
        )
        config = load_pipeline_config(config_path)
        if args.capture_dir is not None:
            capture_dir = resolve_input_path(args.capture_dir)
            config = replace(
                config,
                source=replace(
                    config.source,
                    source_type="offline",
                    capture_dir=capture_dir,
                ),
            )
        elif args.camera_ip is not None:
            try:
                parsed_ip = ipaddress.ip_address(args.camera_ip.strip())
            except ValueError as exc:
                raise ConfigError(
                    f"--camera-ip 不是有效 IP 地址: {args.camera_ip!r}"
                ) from exc
            if not isinstance(parsed_ip, ipaddress.IPv4Address):
                raise ConfigError(f"--camera-ip 必须是 IPv4 地址: {args.camera_ip!r}")
            config = replace(
                config,
                source=replace(
                    config.source,
                    source_type="mecheye",
                    camera_ip=str(parsed_ip),
                ),
            )
        if args.black_bg_mask_mode is not None:
            config = replace(
                config,
                preprocessing=replace(
                    config.preprocessing,
                    black_bg_mask_mode=cast(BlackBgMaskMode, args.black_bg_mask_mode),
                ),
            )
        if args.no_save:
            config = replace(
                config,
                output=replace(
                    config.output,
                    save_local=False,
                    save_raw_frame=False,
                ),
            )
        output_dir_override = (
            args.output_dir.expanduser().resolve()
            if args.output_dir is not None
            else None
        )
        run_pipeline(config, output_dir_override=output_dir_override)
    except (ConfigError, PipelineError, ProjectLayoutError) as exc:
        logger.error("执行失败: {}", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
