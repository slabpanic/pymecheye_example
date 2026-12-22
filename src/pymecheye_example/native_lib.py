"""按源码内容摘要原子编译并加载 C++17 原生共享库的通用加载器（支持 Linux 与 Windows）。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import ctypes
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading

from loguru import logger


def _shared_library_suffix() -> str:
    """返回当前平台的动态共享库后缀（Windows 为 ``.dll``，macOS 为 ``.dylib``，其余为 ``.so``）。"""
    if sys.platform == "win32":
        return ".dll"
    if sys.platform == "darwin":
        return ".dylib"
    return ".so"


def _is_64bit_python() -> bool:
    """判断当前 Python 解释器是否为 64 位进程。"""
    return sys.maxsize > 2**32


def _env_get_ci(env: Mapping[str, str], name: str) -> str:
    """大小写不敏感地读取环境变量值（兼容 Windows ``Path`` / ``PATH``）。"""
    target = name.lower()
    for key, value in env.items():
        if key.lower() == target:
            return value
    return ""


def _is_dir_writable(path: Path) -> bool:
    """通过临时文件实际探测目录写权限（避免 Windows 下 ``os.access`` 误报 ACL）。"""
    if not path.is_dir():
        return False
    try:
        with tempfile.TemporaryFile(dir=path):
            return True
    except OSError:
        return False


def _subprocess_creation_flags() -> int:
    """在 Windows 下禁止子进程弹出控制台窗口。"""
    if sys.platform == "win32":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return 0


def _format_subprocess_output(stdout: object, stderr: object) -> str:
    """合并编译命令的标准输出与标准错误（MSVC 将诊断写入 stdout）。"""
    parts: list[str] = []
    for text in (stderr, stdout):
        if isinstance(text, str):
            stripped = text.strip()
            if stripped:
                parts.append(stripped)
    return "\n".join(parts)


def resolve_native_so_cache_dir(source_dir: Path) -> Path:
    """选择可写的原生共享库缓存目录；源码目录只读时回退到当前用户的缓存目录。

    参数
    ----
    source_dir : pathlib.Path
        C++ 源码所在目录。

    返回
    ----
    pathlib.Path
        可用于写入缓存共享库（``.so`` / ``.dll`` / ``.dylib``）的目录。
    """
    if _is_dir_writable(source_dir):
        return source_dir
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
        if local_app_data:
            base = Path(local_app_data)
        elif xdg_cache:
            base = Path(xdg_cache)
        else:
            base = Path.home() / "AppData" / "Local"
    else:
        xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
        base = Path(xdg_cache) if xdg_cache else Path.home() / ".cache"
    cache_dir = base / "pymecheye_example" / "native"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _current_env_msvc_cl() -> tuple[str, dict[str, str]] | None:
    """若当前环境已配置与 Python 位宽匹配的 MSVC ``cl.exe``，返回路径与环境字典。"""
    cl_exe = shutil.which("cl.exe") or shutil.which("cl")
    if not cl_exe:
        return None
    if not (
        _env_get_ci(os.environ, "INCLUDE").strip()
        and _env_get_ci(os.environ, "LIB").strip()
    ):
        return None
    expected_arches = {"x64", "amd64"} if _is_64bit_python() else {"x86", "win32"}
    tgt_arch = _env_get_ci(os.environ, "VSCMD_ARG_TGT_ARCH").strip().lower()
    parent_arch = Path(cl_exe).parent.name.lower()
    if tgt_arch:
        if tgt_arch not in expected_arches:
            return None
    elif parent_arch not in expected_arches:
        return None
    return cl_exe, os.environ.copy()


def _find_vswhere() -> Path | None:
    """定位 Visual Studio Installer 自带的 ``vswhere.exe``。"""
    found = shutil.which("vswhere.exe") or shutil.which("vswhere")
    if found:
        return Path(found)
    for env_var, default_root in (
        ("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        ("ProgramFiles", r"C:\Program Files"),
    ):
        root = os.environ.get(env_var, "").strip() or default_root
        candidate = Path(root) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
        if candidate.is_file():
            return candidate
    return None


def _vcvars_from_install_dir(install_dir: Path) -> tuple[Path, str] | None:
    """从 Visual Studio 安装根目录查找匹配当前进程位宽的 ``vcvars`` 脚本。"""
    build_dir = install_dir / "VC" / "Auxiliary" / "Build"
    if _is_64bit_python():
        vcvars64 = build_dir / "vcvars64.bat"
        if vcvars64.is_file():
            return vcvars64, ""
        vcvarsall = build_dir / "vcvarsall.bat"
        if vcvarsall.is_file():
            return vcvarsall, "x64"
    else:
        vcvars32 = build_dir / "vcvars32.bat"
        if vcvars32.is_file():
            return vcvars32, ""
        vcvarsall = build_dir / "vcvarsall.bat"
        if vcvarsall.is_file():
            return vcvarsall, "x86"
    return None


def _find_msvc_vcvars(*, timeout_s: float) -> tuple[Path, str] | None:
    """优先通过 ``vswhere.exe``、其次按标准安装目录定位 Visual Studio ``vcvars``。"""
    vswhere = _find_vswhere()
    if vswhere is not None:
        base_args = [
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ]
        queries = (
            [str(vswhere), "-utf8", *base_args],
            [str(vswhere), "-utf8", *base_args, "-prerelease"],
            [str(vswhere), *base_args],
        )
        query_timeout = min(15.0, max(1.0, timeout_s))
        for query in queries:
            try:
                proc = subprocess.run(
                    query,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=query_timeout,
                    check=False,
                    creationflags=_subprocess_creation_flags(),
                )
            except OSError, subprocess.SubprocessError:
                continue
            if proc.returncode != 0:
                continue
            for line in proc.stdout.splitlines():
                raw = line.strip()
                if not raw:
                    continue
                found = _vcvars_from_install_dir(Path(raw))
                if found is not None:
                    return found

    seen_roots: set[Path] = set()
    preferred_editions = (
        "Enterprise",
        "Professional",
        "Community",
        "BuildTools",
        "Preview",
    )
    for env_var, default_root in (
        ("ProgramFiles", r"C:\Program Files"),
        ("ProgramFiles(x86)", r"C:\Program Files (x86)"),
    ):
        root_str = os.environ.get(env_var, "").strip() or default_root
        vs_base = Path(root_str) / "Microsoft Visual Studio"
        if vs_base in seen_roots or not vs_base.is_dir():
            continue
        seen_roots.add(vs_base)
        try:
            year_dirs = sorted(
                (item for item in vs_base.iterdir() if item.is_dir()),
                reverse=True,
            )
        except OSError:
            continue
        for year_dir in year_dirs:
            for edition in preferred_editions:
                found = _vcvars_from_install_dir(year_dir / edition)
                if found is not None:
                    return found
            try:
                other_editions = sorted(
                    item
                    for item in year_dir.iterdir()
                    if item.is_dir() and item.name not in preferred_editions
                )
            except OSError:
                continue
            for edition_dir in other_editions:
                found = _vcvars_from_install_dir(edition_dir)
                if found is not None:
                    return found
    return None


def _capture_msvc_env(
    vcvars_path: Path,
    vcvars_arg: str,
    *,
    timeout_s: float,
) -> dict[str, str] | None:
    """在子 ``cmd.exe`` 中初始化 ``vcvars`` 并导出完整的 MSVC 环境变量字典。"""
    comspec = os.environ.get("COMSPEC", "").strip() or "cmd.exe"
    call_expr = f'call "{vcvars_path}"'
    if vcvars_arg:
        call_expr = f"{call_expr} {vcvars_arg}"
    # 使用 /s 仅剥离最外层一对引号，/u 使 `set` 输出 UTF-16LE，避免中文用户名路径乱码。
    cmd_line = f'"{comspec}" /d /u /s /c "{call_expr} >nul 2>&1 && set"'
    env = os.environ.copy()
    env["VSCMD_SKIP_SENDTELEMETRY"] = "1"
    try:
        proc = subprocess.run(
            cmd_line,
            capture_output=True,
            env=env,
            timeout=timeout_s,
            check=False,
            creationflags=_subprocess_creation_flags(),
        )
    except OSError, subprocess.SubprocessError:
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    raw_out = proc.stdout
    if b"\x00" in raw_out:
        text = raw_out.decode("utf-16-le", errors="replace").lstrip("\ufeff")
    else:
        text = raw_out.decode("utf-8", errors="replace").lstrip("\ufeff")
    parsed: dict[str, str] = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key and not key.startswith("="):
            parsed[key] = value
    if not (
        _env_get_ci(parsed, "INCLUDE").strip() and _env_get_ci(parsed, "LIB").strip()
    ):
        return None
    return parsed


def _resolve_msvc_toolchain(*, timeout_s: float) -> tuple[str, dict[str, str]] | None:
    """获取可用的 Windows MSVC ``cl.exe`` 路径与编译环境。"""
    current = _current_env_msvc_cl()
    if current is not None:
        return current
    vcvars = _find_msvc_vcvars(timeout_s=timeout_s)
    if vcvars is None:
        return None
    vcvars_path, vcvars_arg = vcvars
    msvc_env = _capture_msvc_env(
        vcvars_path,
        vcvars_arg,
        timeout_s=min(30.0, max(5.0, timeout_s)),
    )
    if msvc_env is None:
        return None
    cl_exe = shutil.which("cl.exe", path=_env_get_ci(msvc_env, "PATH"))
    if not cl_exe:
        return None
    return cl_exe, msvc_env


class CppSharedLibraryLoader:
    """按内容哈希懒编译并缓存单个 C++17 共享库的线程安全加载器。"""

    def __init__(
        self,
        cpp_path: Path,
        *,
        library_prefix: str,
        configure_symbols: Callable[[ctypes.CDLL], None],
        fallback_label: str,
        extra_compile_args: Sequence[str] = (),
        compile_timeout_s: float = 60.0,
    ) -> None:
        self._cpp_path = Path(cpp_path)
        self._library_prefix = library_prefix
        self._configure_symbols = configure_symbols
        self._fallback_label = fallback_label
        self._extra_compile_args = tuple(extra_compile_args)
        self._compile_timeout_s = float(compile_timeout_s)
        self._lock = threading.Lock()
        self._lib: ctypes.CDLL | None = None
        self._load_failed = False

    def _compile_windows(self, tmp_dir: Path, tmp_lib: Path) -> None:
        """在 Windows 下依次尝试 MSVC（cl.exe）、MinGW g++ 与 clang++ 编译 DLL。"""
        errors: list[str] = []
        creation_flags = _subprocess_creation_flags()

        msvc = _resolve_msvc_toolchain(timeout_s=self._compile_timeout_s)
        if msvc is not None:
            cl_exe, msvc_env = msvc
            # 在 tmp_dir 下使用纯 ASCII 输出文件名，避免 /Fo /Fe /IMPLIB 受空格或非 ASCII 路径影响。
            stem = tmp_lib.stem
            cmd = [
                cl_exe,
                "/nologo",
                "/O2",
                "/std:c++17",
                "/EHsc",
                "/MT",
                "/LD",
                "/utf-8",
                "/DNOMINMAX",
                *self._extra_compile_args,
                str(self._cpp_path),
                f"/Fo{stem}.obj",
                f"/Fe{tmp_lib.name}",
                "/link",
                f"/IMPLIB:{stem}.lib",
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(tmp_dir),
                    env=msvc_env,
                    check=True,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=self._compile_timeout_s,
                    creationflags=creation_flags,
                )
                details = _format_subprocess_output(proc.stdout, proc.stderr)
                if details:
                    logger.debug("编译 {} 提示: {}", self._cpp_path.name, details)
                return
            except Exception as exc:
                details = _format_subprocess_output(
                    getattr(exc, "stdout", ""),
                    getattr(exc, "stderr", ""),
                )
                errors.append(f"MSVC cl.exe: {exc} {details}".strip())

        arch_flag = ["-m64"] if _is_64bit_python() else ["-m32"]
        gnu_attempts: list[tuple[str, list[str]]] = []
        gxx = shutil.which("g++")
        if gxx:
            gnu_attempts.append(
                (
                    "g++ (static)",
                    [
                        gxx,
                        *arch_flag,
                        "-O3",
                        "-std=c++17",
                        "-shared",
                        "-static-libgcc",
                        "-static-libstdc++",
                        *self._extra_compile_args,
                        str(self._cpp_path),
                        "-o",
                        str(tmp_lib),
                        "-Wl,-Bstatic",
                        "-lwinpthread",
                        "-Wl,-Bdynamic",
                    ],
                )
            )
            gnu_attempts.append(
                (
                    "g++",
                    [
                        gxx,
                        *arch_flag,
                        "-O3",
                        "-std=c++17",
                        "-shared",
                        "-static-libgcc",
                        "-static-libstdc++",
                        *self._extra_compile_args,
                        str(self._cpp_path),
                        "-o",
                        str(tmp_lib),
                    ],
                )
            )
        clangxx = shutil.which("clang++")
        if clangxx:
            gnu_attempts.append(
                (
                    "clang++",
                    [
                        clangxx,
                        *arch_flag,
                        "-O3",
                        "-std=c++17",
                        "-shared",
                        *self._extra_compile_args,
                        str(self._cpp_path),
                        "-o",
                        str(tmp_lib),
                    ],
                )
            )

        for label, cmd in gnu_attempts:
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(tmp_dir),
                    check=True,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=self._compile_timeout_s,
                    creationflags=creation_flags,
                )
                details = _format_subprocess_output(proc.stdout, proc.stderr)
                if details:
                    logger.debug("编译 {} 提示: {}", self._cpp_path.name, details)
                return
            except Exception as exc:
                tmp_lib.unlink(missing_ok=True)
                details = _format_subprocess_output(
                    getattr(exc, "stdout", ""),
                    getattr(exc, "stderr", ""),
                )
                errors.append(f"{label}: {exc} {details}".strip())

        if not errors:
            raise RuntimeError(
                "未找到可用的 Windows C++17 编译器（MSVC cl.exe / g++ / clang++）"
            )
        raise RuntimeError("; ".join(errors))

    def _compile_posix(self, tmp_dir: Path, tmp_lib: Path) -> None:
        """在 Linux/macOS 下优先使用 g++（缺失时回退 clang++）编译共享库。"""
        errors: list[str] = []
        compilers = [
            compiler
            for compiler in ("g++", "clang++")
            if shutil.which(compiler) is not None
        ]
        if not compilers:
            compilers = ["g++"]

        for compiler in compilers:
            cmd = [
                compiler,
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                *self._extra_compile_args,
                str(self._cpp_path),
                "-o",
                str(tmp_lib),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(tmp_dir),
                    check=True,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=self._compile_timeout_s,
                )
                details = _format_subprocess_output(proc.stdout, proc.stderr)
                if details:
                    logger.debug("编译 {} 提示: {}", self._cpp_path.name, details)
                return
            except Exception as exc:
                tmp_lib.unlink(missing_ok=True)
                details = _format_subprocess_output(
                    getattr(exc, "stdout", ""),
                    getattr(exc, "stderr", ""),
                )
                errors.append(f"{compiler}: {exc} {details}".strip())
        raise RuntimeError("; ".join(errors))

    def _compile_to_cache(self, cache_dir: Path, lib_path: Path) -> bool:
        """将 C++ 源码在临时目录中编译并原子发布到 ``lib_path``。"""
        with tempfile.TemporaryDirectory(
            prefix=f"._{self._library_prefix}_build_",
            dir=cache_dir,
        ) as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            tmp_lib = tmp_dir / f"_{self._library_prefix}{_shared_library_suffix()}"
            if sys.platform == "win32":
                self._compile_windows(tmp_dir, tmp_lib)
            else:
                self._compile_posix(tmp_dir, tmp_lib)
            if not tmp_lib.is_file():
                raise RuntimeError(f"编译完成但未生成共享库文件: {tmp_lib}")
            try:
                os.replace(tmp_lib, lib_path)
            except OSError:
                # Windows 下若并发进程已先发布并加载同名 DLL，os.replace 可能触发权限错误；
                # 若目标文件已存在则直接复用。
                if not lib_path.is_file():
                    raise
                return False
            return True

    def load(self) -> ctypes.CDLL | None:
        """按源码内容摘要原子编译并加载原生共享库；不可用时返回 ``None``。"""
        if self._lib is not None:
            return self._lib
        if self._load_failed:
            return None
        with self._lock:
            if self._lib is not None:
                return self._lib
            if self._load_failed:
                return None
            if not self._cpp_path.is_file():
                self._load_failed = True
                return None

            lib_suffix = _shared_library_suffix()
            try:
                source_hash = sha256(self._cpp_path.read_bytes()).hexdigest()[:12]
                lib_name = f"_{self._library_prefix}_{source_hash}{lib_suffix}"
                direct_path = self._cpp_path.parent / lib_name
                if direct_path.is_file():
                    lib_path = direct_path
                    cache_dir = direct_path.parent
                else:
                    cache_dir = resolve_native_so_cache_dir(self._cpp_path.parent)
                    lib_path = cache_dir / lib_name
            except OSError as exc:
                logger.warning(
                    "确定 {} 缓存路径失败，回退 {}: {}",
                    self._library_prefix,
                    self._fallback_label,
                    exc,
                )
                self._load_failed = True
                return None

            compiled_now = False
            if not lib_path.is_file():
                try:
                    compiled_now = self._compile_to_cache(cache_dir, lib_path)
                except Exception as exc:
                    logger.warning(
                        "编译 {} 失败，回退 {}: {}",
                        self._cpp_path.name,
                        self._fallback_label,
                        exc,
                    )
                    self._load_failed = True
                    return None

            try:
                lib = ctypes.CDLL(str(lib_path))
                self._configure_symbols(lib)
                self._lib = lib
                return self._lib
            except Exception as exc:
                if compiled_now:
                    try:
                        lib_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                logger.warning(
                    "加载 {} 共享库失败，回退 {}: {}",
                    self._library_prefix,
                    self._fallback_label,
                    exc,
                )
                self._load_failed = True
                return None


__all__ = ["CppSharedLibraryLoader", "resolve_native_so_cache_dir"]
