# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Sanitizer setup for the PyTorch wheel build.

build_prod_wheels.py calls these helpers when --build-variant names a
sanitizer. The table below is the sanitizer setup. AddressSanitizer is the
only row: TSan and LSan get a row when they have a real wheel build. The GPU
list and the installed ROCm version stay as the caller supplied them.
"""

import os
import platform
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

_COMPANION_BUILDS = (
    ("build_triton", "--build-triton"),
    ("build_pytorch_audio", "--build-pytorch-audio"),
    ("build_pytorch_vision", "--build-pytorch-vision"),
    ("build_apex", "--build-apex"),
)


@dataclass(frozen=True)
class SanitizerSpec:
    """One sanitizer's compiler, runtime, and import-check settings."""

    name: str
    pytorch_switch: str
    runtime_filenames: tuple[str, ...]
    link_flag: str
    options_var: str
    default_options: str
    runtime_env: str
    preload_hsa: bool
    # ``--build-*`` attribute names of the companion projects this sanitizer
    # has been brought up on. Any other explicit companion build is rejected.
    companions: frozenset[str]

    def runtime_candidates(self) -> tuple[str, ...]:
        machine = platform.machine().lower()
        return tuple(name.format(machine=machine) for name in self.runtime_filenames)


# USE_ASAN: PyTorch reads this from the environment. With the image's default
# GCC the build reports USE_ASAN OFF, because that compiler's libasan is not
# the ROCm runtime.
# -shared-libasan: ROCm is linked with the shared sanitizer runtime. A static
# libasan in the torch link aborts with "incompatible ASan runtimes".
# ASAN_OPTIONS: hipcc and the other build tools load the instrumented ROCm
# libraries. detect_leaks=0 keeps LeakSanitizer from aborting those tools.
# preload_hsa: the ASan runtime resolves its HSA hooks once, at startup.
# libhsa-runtime64 has to be preloaded ahead of a later dlopen or that call
# goes through a null pointer during HIP init.
SANITIZERS = {
    "asan": SanitizerSpec(
        name="asan",
        pytorch_switch="USE_ASAN",
        runtime_filenames=(
            "libclang_rt.asan-{machine}.so",
            "libclang_rt.asan.so",
        ),
        link_flag="-shared-libasan",
        options_var="ASAN_OPTIONS",
        default_options="detect_leaks=0:abort_on_error=1:print_stacktrace=1",
        runtime_env="ASAN_RUNTIME_PATH",
        preload_hsa=True,
        companions=frozenset(
            {
                "build_triton",
                "build_pytorch_audio",
                "build_pytorch_vision",
                "build_apex",
            }
        ),
    ),
}


def selected_sanitizer(args) -> SanitizerSpec | None:
    """Return the sanitizer row for ``--build-variant``.

    ``release`` and an empty value select none. A variant that contains
    ``asan`` selects the ``asan`` row, including ``asan-debug`` and
    ``host-asan``. A new CI label with that text needs no second list.
    Any other name is an error.
    """
    variant = (getattr(args, "build_variant", "") or "").strip()
    if not variant or variant == "release":
        return None
    if "asan" in variant:
        return SANITIZERS["asan"]
    raise ValueError(
        f"unknown build variant {variant!r}. "
        "Expected release, or a variant containing 'asan'."
    )


def apply_sanitizer_companion_policy(parser, args) -> None:
    """Build torch, plus the companions this sanitizer supports when requested.

    An explicit ``--build-*`` for a companion outside ``spec.companions`` is
    rejected. An unset flag is forced off before the checkout-directory
    default can turn it on, so a supported companion is built only when its
    ``--build-*`` flag is passed. ``--no-build-*`` is left as false.

    An argparse mutually exclusive group cannot express this. The group sees
    that an option was present, and ``BooleanOptionalAction`` registers both
    ``--build-triton`` and ``--no-build-triton`` in that group. An omitted
    flag stays ``None`` until the assignment below.
    """
    spec = selected_sanitizer(args)
    if spec is None:
        return
    requested = [
        flag
        for attr, flag in _COMPANION_BUILDS
        if getattr(args, attr) is True and attr not in spec.companions
    ]
    if requested:
        parser.error(
            f"--build-variant={spec.name} cannot be combined with "
            + ", ".join(requested)
        )
    for attr, _flag in _COMPANION_BUILDS:
        if getattr(args, attr) is None:
            setattr(args, attr, False)


def import_sanity_env(env: dict[str, str], spec: SanitizerSpec) -> dict[str, str]:
    """Environment for ``import torch`` so HIP init survives the shared runtime.

    The sanitizer runtime must be first in ``LD_PRELOAD``. For AddressSanitizer,
    ``libhsa-runtime64.so.1`` has to follow it: without that preload,
    ``torch.cuda.is_available()`` dies with a pc 0 SEGV inside
    ``libamdhip64.so`` while HIP is initializing. ``detect_leaks=0`` keeps
    LeakSanitizer from failing the check on shutdown leaks.
    """
    runtime = env.get(spec.runtime_env, "")
    preloads = [runtime]
    hsa_runtime = ""
    if spec.preload_hsa:
        hsa_runtime = env.get("HSA_RUNTIME_PATH", "")
        preloads.append(hsa_runtime)
    if not runtime or (spec.preload_hsa and not hsa_runtime):
        required = spec.runtime_env
        if spec.preload_hsa:
            required += " and HSA_RUNTIME_PATH"
        raise RuntimeError(
            f"--{spec.name} import check requires {required} "
            "from apply_sanitizer_build_env"
        )
    return {
        "LD_PRELOAD": os.pathsep.join(preloads),
        spec.options_var: env.get(spec.options_var, spec.default_options),
        "LD_LIBRARY_PATH": env.get("LD_LIBRARY_PATH", ""),
    }


def sanitizer_runtime_preload(
    env: dict[str, str], spec: SanitizerSpec, project: str
) -> str:
    """Return the runtime a companion's ``setup.py`` needs on ``LD_PRELOAD``.

    ``setup.py`` imports torch, and the instrumented torch needs the shared
    sanitizer runtime loaded first. The patched ``setup.py`` removes the
    preload again before it spawns ninja and hipcc.
    """
    runtime = env.get(spec.runtime_env, "")
    if not runtime:
        raise RuntimeError(
            f"--build-variant={spec.name} {project} build requires "
            f"{spec.runtime_env} from apply_sanitizer_build_env"
        )
    return runtime


_AUDIO_EXTENSION_MODULES = "    modules = [\n"
# Matches each extension call's compile-args line with its indentation, so the
# link-args line that follows gets the same indentation.
_AUDIO_EXTENSION_COMPILE_ARGS = re.compile(
    r"^( *)extra_compile_args=extra_compile_args,\n", re.MULTILINE
)
_AUDIO_ASAN_FLAGS = """\
    if os.environ.get("USE_ASAN") == "1":
        _asan_flags = [
            "-fsanitize=address",
            "-fno-omit-frame-pointer",
            "-shared-libasan",
        ]
        extra_compile_args["cxx"].extend(_asan_flags)
        extra_compile_args.setdefault("nvcc", []).extend(_asan_flags)
        extra_link_args = _asan_flags
    else:
        extra_link_args = []

"""

_AUDIO_SETUP_IMPORT = "import torch\n"
_AUDIO_SETUP_DROP_PRELOAD = """\
import torch
# LD_PRELOAD lets this import load libclang_rt.asan.so first. Drop it before
# setuptools spawns ninja and hipcc.
os.environ.pop("LD_PRELOAD", None)
"""


def enable_torchaudio_asan(pytorch_audio_dir: Path) -> None:
    """Instrument torchaudio's extensions with the shared ASan runtime.

    ``torch.utils.cpp_extension`` honors ``CXX`` but does not forward
    ``CFLAGS``, ``CXXFLAGS``, or ``LDFLAGS`` into its ninja build. Without
    these flags the extension is not instrumented and the link does not
    select ``libclang_rt.asan.so``. ``setup.py`` also imports torch, so the
    build process is started with ``LD_PRELOAD`` and then removes it before
    the compiler runs.
    """
    extension_path = pytorch_audio_dir / "tools" / "setup_helpers" / "extension.py"
    setup_path = pytorch_audio_dir / "setup.py"
    if not extension_path.is_file():
        raise RuntimeError(f"ASAN torchaudio build did not find {extension_path}")
    if not setup_path.is_file():
        raise RuntimeError(f"ASAN torchaudio build did not find {setup_path}")

    extension_text = extension_path.read_text()
    if "-shared-libasan" not in extension_text:
        if (
            _AUDIO_EXTENSION_MODULES not in extension_text
            or not _AUDIO_EXTENSION_COMPILE_ARGS.search(extension_text)
        ):
            raise RuntimeError(
                f"ASAN torchaudio build does not recognize {extension_path}; "
                "the extension helper has no modules list to instrument"
            )
        extension_text = extension_text.replace(
            _AUDIO_EXTENSION_MODULES,
            _AUDIO_ASAN_FLAGS + _AUDIO_EXTENSION_MODULES,
            1,
        )
        # Every extension call gets the link args, each at its own indentation.
        extension_text = _AUDIO_EXTENSION_COMPILE_ARGS.sub(
            lambda m: f"{m.group(0)}{m.group(1)}extra_link_args=extra_link_args,\n",
            extension_text,
        )
        extension_path.write_text(extension_text)
        print(f"  Patched {extension_path} to build torchaudio with ASAN")

    setup_text = setup_path.read_text()
    if 'os.environ.pop("LD_PRELOAD"' not in setup_text:
        if _AUDIO_SETUP_IMPORT not in setup_text:
            raise RuntimeError(f"ASAN torchaudio build does not recognize {setup_path}")
        setup_path.write_text(
            setup_text.replace(_AUDIO_SETUP_IMPORT, _AUDIO_SETUP_DROP_PRELOAD, 1)
        )
        print(f"  Patched {setup_path} to drop LD_PRELOAD after importing torch")


_VISION_CUDA_PROBE = (
    "BUILD_CUDA_SOURCES = (torch.cuda.is_available() and "
    "((CUDA_HOME is not None) or IS_ROCM)) or FORCE_CUDA"
)
_VISION_CUDA_PROBE_SKIP = (
    "BUILD_CUDA_SOURCES = FORCE_CUDA or (torch.cuda.is_available() and "
    "((CUDA_HOME is not None) or IS_ROCM))"
)
_VISION_MACROS_RETURN = "    return define_macros, extra_compile_args\n"
_VISION_COMPILE_ARGS = "        extra_compile_args=extra_compile_args,\n"
_VISION_ASAN_FLAGS = """\
    if os.environ.get("USE_ASAN") == "1":
        _asan_flags = [
            "-fsanitize=address",
            "-fno-omit-frame-pointer",
            "-shared-libasan",
        ]
        extra_compile_args["cxx"].extend(_asan_flags)
        extra_compile_args.setdefault("nvcc", []).extend(_asan_flags)

"""
_VISION_ASAN_LINK_HELPER = """
def _asan_link_args():
    if os.environ.get("USE_ASAN") == "1":
        return ["-fsanitize=address", "-fno-omit-frame-pointer", "-shared-libasan"]
    return []


"""


def enable_torchvision_asan(pytorch_vision_dir: Path) -> None:
    """Instrument torchvision's extensions with the shared ASan runtime.

    ``torch.utils.cpp_extension`` honors ``CXX`` but does not forward
    ``CFLAGS``, ``CXXFLAGS``, or ``LDFLAGS`` into its ninja build. ``setup.py``
    imports torch, so the build process is started with ``LD_PRELOAD`` and then
    removes it before the compiler runs.

    ``setup.py`` also calls ``torch.cuda.is_available()`` while deciding
    whether to build HIP sources. ``FORCE_CUDA`` is already set, so the probe is
    reordered to run only when it is not: on a GPU it initializes HIP and
    aborts under this runtime.
    """
    setup_path = pytorch_vision_dir / "setup.py"
    if not setup_path.is_file():
        raise RuntimeError(f"ASAN torchvision build did not find {setup_path}")
    text = setup_path.read_text()
    if "-shared-libasan" not in text:
        if (
            _VISION_MACROS_RETURN not in text
            or _VISION_COMPILE_ARGS not in text
            or "def get_macros_and_flags():\n" not in text
        ):
            raise RuntimeError(
                f"ASAN torchvision build does not recognize {setup_path}"
            )
        text = text.replace(
            _VISION_MACROS_RETURN, _VISION_ASAN_FLAGS + _VISION_MACROS_RETURN, 1
        )
        text = text.replace(
            _VISION_COMPILE_ARGS,
            _VISION_COMPILE_ARGS + "        extra_link_args=_asan_link_args(),\n",
        )
        text = text.replace(
            "def get_macros_and_flags():\n",
            _VISION_ASAN_LINK_HELPER + "def get_macros_and_flags():\n",
            1,
        )
        setup_path.write_text(text)
        print(f"  Patched {setup_path} to build torchvision with ASAN")

    setup_text = setup_path.read_text()
    if 'os.environ.pop("LD_PRELOAD"' not in setup_text:
        if _AUDIO_SETUP_IMPORT not in setup_text:
            raise RuntimeError(
                f"ASAN torchvision build does not recognize {setup_path}"
            )
        setup_path.write_text(
            setup_text.replace(_AUDIO_SETUP_IMPORT, _AUDIO_SETUP_DROP_PRELOAD, 1)
        )
        print(f"  Patched {setup_path} to drop LD_PRELOAD after importing torch")

    probe_text = setup_path.read_text()
    if _VISION_CUDA_PROBE in probe_text:
        setup_path.write_text(
            probe_text.replace(_VISION_CUDA_PROBE, _VISION_CUDA_PROBE_SKIP, 1)
        )
        print(f"  Patched {setup_path} to skip the CUDA availability probe")


_APEX_CUDA_PROBE = "if not torch.cuda.is_available() and not IS_ROCM_PYTORCH:"
_APEX_CUDA_PROBE_SKIP = (
    'if os.environ.get("USE_ASAN") != "1" and not torch.cuda.is_available() '
    "and not IS_ROCM_PYTORCH:"
)
_APEX_ROCM_PROBE = "elif not torch.cuda.is_available() and IS_ROCM_PYTORCH:"
_APEX_ROCM_PROBE_SKIP = (
    'elif os.environ.get("USE_ASAN") != "1" and not torch.cuda.is_available() '
    "and IS_ROCM_PYTORCH:"
)
_APEX_JIT_COMPILE_ARGS = """\
        nvcc_args = self.strip_empty_entries(self.nvcc_args())
        cxx_args = self.strip_empty_entries(self.cxx_args())
"""
_APEX_JIT_COMPILE_ARGS_ASAN = """\
        nvcc_args = self.strip_empty_entries(self.nvcc_args()) + _asan_flags()
        cxx_args = self.strip_empty_entries(self.cxx_args()) + _asan_flags()
"""
_APEX_JIT_LINK_ARGS = "                         extra_ldflags=self.strip_empty_entries(self.extra_ldflags()),\n"
_APEX_JIT_LINK_ARGS_ASAN = "                         extra_ldflags=self.strip_empty_entries(self.extra_ldflags()) + _asan_flags(),\n"
_APEX_CPP_EXTENSION_ARGS = """\
                            extra_compile_args={'cxx': self.strip_empty_entries(self.cxx_args())},
                            extra_link_args=self.strip_empty_entries(self.extra_ldflags()))
"""
_APEX_CPP_EXTENSION_ARGS_ASAN = """\
                            extra_compile_args={'cxx': self.strip_empty_entries(self.cxx_args()) + _asan_flags()},
                            extra_link_args=self.strip_empty_entries(self.extra_ldflags()) + _asan_flags())
"""
_APEX_CUDA_EXTENSION_CALL = """\
        cuda_ext = ExtensionBuilder(name=self.absolute_name(),
                                    sources=self.strip_empty_entries(self.sources()),
                                    include_dirs=include_dirs,
                                    libraries=self.strip_empty_entries(self.libraries_args()),
                                    extra_compile_args=compile_args,
                                    extra_link_args=self.strip_empty_entries(self.extra_ldflags()))
"""
_APEX_CUDA_EXTENSION_CALL_ASAN = """\
        if os.environ.get("USE_ASAN") == "1":
            for _asan_key in compile_args:
                compile_args[_asan_key].extend(_asan_flags())

        cuda_ext = ExtensionBuilder(name=self.absolute_name(),
                                    sources=self.strip_empty_entries(self.sources()),
                                    include_dirs=include_dirs,
                                    libraries=self.strip_empty_entries(self.libraries_args()),
                                    extra_compile_args=compile_args,
                                    extra_link_args=self.strip_empty_entries(self.extra_ldflags()) + _asan_flags())
"""
_APEX_ASAN_HELPER_ANCHOR = 'WARNING = f"{YELLOW} [WARNING] {END}"\n'
_APEX_ASAN_HELPER = """\
WARNING = f"{YELLOW} [WARNING] {END}"


def _asan_flags():
    if os.environ.get("USE_ASAN") == "1":
        return ["-fsanitize=address", "-fno-omit-frame-pointer", "-shared-libasan"]
    return []
"""


def enable_apex_asan(apex_dir: Path) -> None:
    """Instrument apex's JIT builders with the shared ASan runtime.

    The ROCm apex wheel ships JIT-loader shims. ``setup.py`` imports torch, so
    the build is started with ``LD_PRELOAD`` and then removes it. The CUDA
    availability probes run in that same process and initialize HIP on a GPU,
    which aborts under this runtime, so they are skipped when ``USE_ASAN`` is
    set. ``torch.utils.cpp_extension`` does not forward ``LDFLAGS``, so the
    builder appends the shared-runtime flags when an op is compiled.
    """
    setup_path = apex_dir / "setup.py"
    builder_path = apex_dir / "op_builder" / "builder.py"
    if not setup_path.is_file():
        raise RuntimeError(f"ASAN apex build did not find {setup_path}")
    if not builder_path.is_file():
        raise RuntimeError(f"ASAN apex build did not find {builder_path}")

    builder_text = builder_path.read_text()
    if "-shared-libasan" not in builder_text:
        required = (
            _APEX_ASAN_HELPER_ANCHOR,
            _APEX_JIT_COMPILE_ARGS,
            _APEX_JIT_LINK_ARGS,
            _APEX_CPP_EXTENSION_ARGS,
            _APEX_CUDA_EXTENSION_CALL,
        )
        if any(snippet not in builder_text for snippet in required):
            raise RuntimeError(f"ASAN apex build does not recognize {builder_path}")
        builder_text = builder_text.replace(
            _APEX_ASAN_HELPER_ANCHOR, _APEX_ASAN_HELPER, 1
        )
        builder_text = builder_text.replace(
            _APEX_JIT_COMPILE_ARGS, _APEX_JIT_COMPILE_ARGS_ASAN, 1
        )
        builder_text = builder_text.replace(
            _APEX_JIT_LINK_ARGS, _APEX_JIT_LINK_ARGS_ASAN, 1
        )
        builder_text = builder_text.replace(
            _APEX_CPP_EXTENSION_ARGS, _APEX_CPP_EXTENSION_ARGS_ASAN, 1
        )
        builder_text = builder_text.replace(
            _APEX_CUDA_EXTENSION_CALL, _APEX_CUDA_EXTENSION_CALL_ASAN, 1
        )
        builder_path.write_text(builder_text)
        print(f"  Patched {builder_path} to build apex with ASAN")

    setup_text = setup_path.read_text()
    if 'os.environ.pop("LD_PRELOAD"' not in setup_text:
        if _AUDIO_SETUP_IMPORT not in setup_text:
            raise RuntimeError(f"ASAN apex build does not recognize {setup_path}")
        setup_text = setup_text.replace(
            _AUDIO_SETUP_IMPORT, _AUDIO_SETUP_DROP_PRELOAD, 1
        )
        setup_path.write_text(setup_text)
        print(f"  Patched {setup_path} to drop LD_PRELOAD after importing torch")

    probe_text = setup_path.read_text()
    if _APEX_CUDA_PROBE in probe_text or _APEX_ROCM_PROBE in probe_text:
        if _APEX_CUDA_PROBE not in probe_text or _APEX_ROCM_PROBE not in probe_text:
            raise RuntimeError(f"ASAN apex build does not recognize {setup_path}")
        probe_text = probe_text.replace(_APEX_CUDA_PROBE, _APEX_CUDA_PROBE_SKIP, 1)
        probe_text = probe_text.replace(_APEX_ROCM_PROBE, _APEX_ROCM_PROBE_SKIP, 1)
        setup_path.write_text(probe_text)
        print(f"  Patched {setup_path} to skip the CUDA availability probe")


def append_env_text(env: dict[str, str], name: str, addition: str) -> None:
    """Append one compiler flag and keep the trailing space later appends expect.

    add_env_compiler_flags concatenates the next flag directly onto the current
    value, so a stripped value turns ``-fno-omit-frame-pointer`` plus ``-I...``
    into one unknown argument.
    """
    current = env.get(name, "")
    if addition in current.split():
        if current and not current.endswith((" ", "\t")):
            env[name] = current + " "
        return
    if current and not current.endswith((" ", "\t")):
        current += " "
    env[name] = f"{current}{addition} "


def configure_triton_asan(env: dict[str, str]) -> None:
    """Enable Triton's native ASan build with the shared Clang runtime.

    Triton's setup.py supplies the compile sanitizer flag but not the shared
    runtime or frame pointers. Append CMake overrides after its defaults so
    the extension and build tools consistently use the ROCm Clang runtime.
    The C++ unit tests are not part of the wheel, and CMake executes them
    during the build to discover GoogleTest cases. Triton's prebuilt LLVM
    poisons allocator memory, so that discovery aborts under ASan.
    """
    env["TRITON_BUILD_WITH_ASAN"] = "1"
    for cmake_arg in (
        "-DTRITON_BUILD_UT=OFF",
        '-DCMAKE_C_FLAGS="-fsanitize=address -fno-omit-frame-pointer"',
        '-DCMAKE_CXX_FLAGS="-fsanitize=address -fno-omit-frame-pointer"',
        "-DCMAKE_EXE_LINKER_FLAGS=-shared-libasan",
        "-DCMAKE_MODULE_LINKER_FLAGS=-shared-libasan",
        "-DCMAKE_SHARED_LINKER_FLAGS=-shared-libasan",
    ):
        if cmake_arg not in env.get("TRITON_APPEND_CMAKE_ARGS", ""):
            append_env_text(env, "TRITON_APPEND_CMAKE_ARGS", cmake_arg)


def _command_output(args: list[str], cwd: Path) -> str:
    """Run a command and return its output. A non-zero exit fails the build."""
    print(f"++ Capture [{cwd}]$ {' '.join(args)}")
    return subprocess.check_output(
        args, cwd=str(cwd), stderr=subprocess.STDOUT, text=True
    ).strip()


def _resolve_hsa_runtime(rocm_dir: Path, spec: SanitizerSpec) -> Path:
    """Return the ROCr runtime that the import check must preload."""
    candidate = rocm_dir / "lib" / "libhsa-runtime64.so.1"
    if not candidate.is_file():
        raise RuntimeError(
            f"--{spec.name} import check requires the ROCr runtime "
            f"{candidate}, next to libamdhip64"
        )
    return candidate.resolve()


def _resolve_shared_runtime(clangxx: Path, rocm_dir: Path, spec: SanitizerSpec) -> Path:
    """Ask ROCm clang for this sanitizer's shared runtime so the link can find it."""
    runtime_attempts: list[str] = []
    for runtime_name in spec.runtime_candidates():
        runtime_text = _command_output(
            [str(clangxx), f"-print-file-name={runtime_name}"], rocm_dir
        )
        runtime_attempts.append(f"{runtime_name} -> {runtime_text!r}")
        candidate = Path(runtime_text)
        if (
            runtime_text
            and runtime_text != runtime_name
            and candidate.is_absolute()
            and candidate.is_file()
        ):
            return candidate
    raise RuntimeError(
        f"ROCm clang++ did not resolve its shared {spec.name} runtime: "
        + "; ".join(runtime_attempts)
    )


def apply_sanitizer_build_env(
    env: dict[str, str], rocm_dir: Path, spec: SanitizerSpec
) -> None:
    """Point the torch build at the ROCm Clang shared sanitizer runtime.

    PYTORCH_ROCM_ARCH is whatever the caller already put in ``env``. This does
    not select a GPU target and does not rewrite the installed ROCm version.
    """
    if platform.system() == "Windows" or platform.machine().lower() not in (
        "x86_64",
        "amd64",
    ):
        raise RuntimeError(f"--{spec.name} is supported only on Linux x86_64")

    llvm_bin = rocm_dir / "lib" / "llvm" / "bin"
    clang = llvm_bin / "clang"
    clangxx = llvm_bin / "clang++"
    for compiler in (clang, clangxx):
        if not compiler.is_file() or not os.access(compiler, os.X_OK):
            raise RuntimeError(
                f"--{spec.name} requires the executable ROCm compiler {compiler}"
            )

    runtime_path = _resolve_shared_runtime(clangxx, rocm_dir, spec)
    env[spec.runtime_env] = str(runtime_path)
    if spec.preload_hsa:
        env["HSA_RUNTIME_PATH"] = str(_resolve_hsa_runtime(rocm_dir, spec))
    inherited_ld_library_path = env.get(
        "LD_LIBRARY_PATH", os.environ.get("LD_LIBRARY_PATH", "")
    )
    ld_library_parts = [str(runtime_path.parent), str(rocm_dir / "lib")]
    if inherited_ld_library_path:
        ld_library_parts.append(inherited_ld_library_path)

    # CC, CXX: gcc-toolset comes first on PATH in the manylinux image. Its
    # sanitizer runtime and ROCm's libclang_rt runtime abort with
    # "incompatible ASan runtimes".
    # CMAKE_C_COMPILER, CMAKE_CXX_COMPILER: CMake records these separately
    # from CC and CXX. Pin the same ROCm Clang so configure does not keep
    # gcc-toolset.
    # LD_LIBRARY_PATH: the shared-runtime link flag looks up libclang_rt while
    # linking, and that directory is not on the default linker path. The ROCm
    # lib directory is included so the instrumented libraries those tools load
    # can resolve. A caller-supplied options variable is left in place.
    env.update(
        {
            spec.pytorch_switch: "1",
            "CC": str(clang),
            "CXX": str(clangxx),
            "CMAKE_C_COMPILER": str(clang),
            "CMAKE_CXX_COMPILER": str(clangxx),
            spec.options_var: os.environ.get(spec.options_var, spec.default_options),
            "LD_LIBRARY_PATH": os.pathsep.join(ld_library_parts),
        }
    )
    # Sanitizer stack traces use frame pointers.
    append_env_text(env, "CFLAGS", "-fno-omit-frame-pointer")
    append_env_text(env, "CXXFLAGS", "-fno-omit-frame-pointer")
    append_env_text(env, "LDFLAGS", spec.link_flag)
    # CMake turns on C++ module scanning for Clang. This wheel does not build
    # modules, and the scan fails configure with this ROCm Clang.
    append_env_text(env, "CMAKE_ARGS", "-DCMAKE_CXX_SCAN_FOR_MODULES=OFF")
    print(f"  {spec.name} compiler: {clangxx}")
    print(f"  {spec.name} runtime: {runtime_path}")
    if spec.preload_hsa:
        print(f"  HSA runtime: {env['HSA_RUNTIME_PATH']}")
    print(f"  PYTORCH_ROCM_ARCH: {env.get('PYTORCH_ROCM_ARCH', '')}")
