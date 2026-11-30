"""Just-in-time build and load of the native Floyd-Steinberg kernel.

The extension is compiled on first use and cached by torch, so the cost is paid
once per machine. Every entry point degrades to the numpy implementation if a
compiler is unavailable, which keeps the package importable on machines that
only ever run inference.
"""

from __future__ import annotations

import functools
import importlib.machinery
import importlib.util
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path
from types import ModuleType

from ._cache import cache_dir


_SOURCE = Path(__file__).parent / "csrc" / "floyd_steinberg.cpp"
_MODULE_NAME = "dither_floyd_steinberg"
_ENTRY_POINT = "floyd_steinberg_indices"


def _prebuilt_path() -> Path | None:
    """The compiled extension from an earlier run, if it is still current."""
    directory = _build_directory()
    if directory is None:
        return None
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        candidate = directory / f"{_MODULE_NAME}{suffix}"
        if not candidate.is_file():
            continue
        # Same staleness rule ninja would apply, so an edited kernel is not
        # silently ignored.
        if _SOURCE.is_file() and candidate.stat().st_mtime < _SOURCE.stat().st_mtime:
            return None
        return candidate
    return None


def _import_prebuilt() -> ModuleType | None:
    """Import an already-compiled extension without invoking the build system.

    `cpp_extension.load` shells out to ninja on every call, and ninja will
    re-link whenever it thinks the output is out of date. On Windows the
    running interpreter holds the .pyd open, so a concurrent process doing that
    re-link dies with LNK1104 and silently falls back to the numpy scan. Loading
    the existing binary directly avoids the builder, and therefore the lock,
    entirely.
    """
    existing = sys.modules.get(_MODULE_NAME)
    if existing is not None:
        return existing
    path = _prebuilt_path()
    if path is None:
        return None
    try:
        import torch  # noqa: F401 - the extension links against torch's DLLs

        spec = importlib.util.spec_from_file_location(_MODULE_NAME, path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception:  # noqa: BLE001 - a stale or ABI-mismatched binary is not fatal
        return None
    if not hasattr(module, _ENTRY_POINT):
        return None
    sys.modules[_MODULE_NAME] = module
    return module


def _build_directory() -> Path | None:
    """Where to keep the compiled extension between runs.

    torch caches builds and only recompiles when the source or flags change,
    but its default location is under the system temp directory, which is
    routinely cleared. Use the persistent per-user cache instead.
    """
    if os.environ.get("TORCH_EXTENSIONS_DIR"):
        return None  # honour an explicit choice and let torch place it
    directory = cache_dir() / "native"
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    return directory


def _visual_studio_environment(
    version: str | None = None, toolset: str | None = None
) -> dict[str, str] | None:
    """Return the environment `vcvars64.bat` sets, or None if VS is missing.

    torch's extension builder shells out to the compiler by name and does not
    set up the MSVC toolchain itself, so on Windows `cl.exe` has to already be
    on PATH. Developer shells are the usual way; this makes a plain `uv run`
    work too.
    """
    program_files = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vswhere = Path(program_files) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.is_file():
        return None
    try:
        install_root = subprocess.run(
            [
                str(vswhere),
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                *(["-version", version] if version is not None else []),
                "-property",
                "installationPath",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None
    if not install_root:
        return None

    vcvars = Path(install_root) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if not vcvars.is_file():
        return None
    try:
        # Passed as a string, not a list: list form makes subprocess escape the
        # quotes around the path, which cmd then fails to resolve. `set` after
        # the batch file is the only supported way to read back its exports.
        dump = subprocess.run(
            f'"{vcvars}" {"-vcvars_ver=" + toolset if toolset else ""} >nul 2>&1 && set',
            shell=True,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return None

    environment = {}
    for line in dump.splitlines():
        name, separator, value = line.partition("=")
        if separator:
            environment[name] = value
    return environment or None


def _ensure_compiler_on_path() -> bool:
    """Make `cl.exe` reachable, importing the MSVC environment if needed."""
    if shutil.which("cl") is not None:
        return True
    if sys.platform != "win32":
        return shutil.which("c++") is not None or shutil.which("gcc") is not None
    environment = _visual_studio_environment()
    if environment is None:
        return False
    os.environ.update(environment)
    return shutil.which("cl") is not None


@functools.cache
def load_extension() -> ModuleType | None:
    """Return the native module, building it only if no usable binary exists."""
    prebuilt = _import_prebuilt()
    if prebuilt is not None:
        return prebuilt
    if not _SOURCE.is_file():
        warnings.warn(f"native dither kernel source missing at {_SOURCE}", stacklevel=2)
        return None
    if not _ensure_compiler_on_path():
        warnings.warn(
            "no C++ compiler found; falling back to the numpy Floyd-Steinberg scan, "
            "which is roughly 200x slower",
            stacklevel=2,
        )
        return None
    try:
        from torch.utils.cpp_extension import load

        build_directory = _build_directory()
        module = load(
            name=_MODULE_NAME,
            sources=[str(_SOURCE)],
            extra_cflags=(
                ["/O2", "/fp:precise"] if sys.platform == "win32" else ["-O3", "-ffp-contract=off"]
            ),
            build_directory=str(build_directory) if build_directory else None,
            verbose=False,
        )
        sys.modules.setdefault(_MODULE_NAME, module)
        return module
    except Exception as error:  # noqa: BLE001 - a build failure must not be fatal
        # Another process may have finished the build while this one waited on
        # the link step, so try the binary again before giving up.
        recovered = _import_prebuilt()
        if recovered is not None:
            return recovered
        warnings.warn(
            f"native dither kernel failed to build ({error!r}); using the numpy scan",
            stacklevel=2,
        )
        return None
