"""Optional JIT-compiled CUDA backend for bilateral single-pixel phases."""

from __future__ import annotations

import functools
import hashlib
import importlib.machinery
import importlib.util
import os
import sys
import warnings
from pathlib import Path
from types import ModuleType

from ._cache import cache_dir

from .native import _ensure_compiler_on_path, _visual_studio_environment


@functools.cache
def load_extension() -> ModuleType | None:
    """Build once per source/toolchain version, or use the PyTorch fallback."""
    import torch
    from torch.utils.cpp_extension import CUDA_HOME, load

    sources = [Path(__file__).parent / "csrc" / name for name in (
        "anneal_bilateral.cpp", "anneal_bilateral.cu"
    )]
    identity = torch.__version__ + (sys.implementation.cache_tag or "")
    identity += os.environ.get("TORCH_CUDA_ARCH_LIST", repr([
        torch.cuda.get_device_capability(device) for device in range(torch.cuda.device_count())
    ]))
    digest = hashlib.sha256(identity.encode())
    for source in sources:
        digest.update(source.read_bytes())
    digest.update(sources[0].with_suffix(".h").read_bytes())
    digest.update(Path(__file__).read_bytes())
    name = "dither_anneal_" + digest.hexdigest()[:12]
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    directory = Path(os.environ.get(
        "TORCH_EXTENSIONS_DIR", cache_dir() / "native"
    )) / name
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        binary = directory / (name + suffix)
        if not binary.is_file():
            continue
        try:
            spec = importlib.util.spec_from_file_location(name, binary)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if hasattr(module, "bilateral_phase"):
                sys.modules[name] = module
                return module
        except (ImportError, OSError):
            continue
    if sys.platform == "win32":
        environment = _visual_studio_environment(version="[17.0,18.0)", toolset="14.29")
        if environment is not None:
            os.environ.update(environment)
    if CUDA_HOME is None or not _ensure_compiler_on_path():
        warnings.warn(
            "CUDA toolkit or C++ compiler unavailable; using PyTorch bilateral phases",
            stacklevel=2,
        )
        return None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        return load(
            name=name,
            sources=[str(source) for source in sources],
            build_directory=str(directory),
            extra_cflags=["/O2", "/std:c++latest"] if sys.platform == "win32" else ["-O3"],
            extra_cuda_cflags=["-O3", "--fmad=false", "-std=c++17"],
            verbose=False,
        )
    except Exception as error:
        warnings.warn(
            f"fused annealing CUDA kernel unavailable ({error}); using PyTorch phases",
            stacklevel=2,
        )
        return None