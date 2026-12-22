"""定位项目根目录并解析相对配置与输出路径。"""

from __future__ import annotations

from pathlib import Path


class ProjectLayoutError(Exception):
    """项目根目录或资源路径无法确定时抛出。"""


def find_project_root() -> Path:
    """查找同时包含 ``pyproject.toml`` 和 ``config/`` 的项目根目录。

    返回
    ----
    pathlib.Path
        已解析的项目根目录。

    异常
    ----
    ProjectLayoutError
        源码目录和当前目录的祖先中均不存在项目根目录时抛出。
    """
    candidates: list[Path] = []
    module_path = Path(__file__).resolve()
    candidates.extend(module_path.parents)
    current_path = Path.cwd().resolve()
    candidates.extend((current_path, *current_path.parents))
    for candidate in dict.fromkeys(candidates):
        if (candidate / "pyproject.toml").is_file() and (candidate / "config").is_dir():
            return candidate
    raise ProjectLayoutError(
        "无法定位 pymecheye_example 项目根目录；需要同时包含 pyproject.toml 和 config/"
    )


def project_path(value: str | Path) -> Path:
    """将相对路径解析为项目根目录下的绝对路径。

    参数
    ----
    value : str | pathlib.Path
        绝对路径或相对于项目根目录的路径。

    返回
    ----
    pathlib.Path
        绝对且规范化的路径。
    """
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (find_project_root() / path).resolve()


def resolve_input_path(value: str | Path) -> Path:
    """解析输入路径：已存在或绝对路径直接规范化，否则相对于项目根目录解析。

    参数
    ----
    value : str | pathlib.Path
        命令行或配置提供的路径。

    返回
    ----
    pathlib.Path
        规范化后的绝对路径。
    """
    path = Path(value).expanduser()
    if path.is_absolute() or path.exists():
        return path.resolve()
    return project_path(path)


__all__ = [
    "ProjectLayoutError",
    "find_project_root",
    "project_path",
    "resolve_input_path",
]
