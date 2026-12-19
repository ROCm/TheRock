# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import argparse
import ast
import os
import re
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent.parent))

from build_prod_wheels import validate_build_args
from setup_pytorch_sanitizer import (
    SANITIZERS,
    configure_triton_asan,
    enable_apex_asan,
    enable_torchaudio_asan,
    enable_torchvision_asan,
    import_sanity_env,
    sanitizer_runtime_preload,
    selected_sanitizer,
)


class SelectedSanitizerTest(unittest.TestCase):
    def test_release_and_empty_select_none(self):
        self.assertIsNone(
            selected_sanitizer(argparse.Namespace(build_variant="release"))
        )
        self.assertIsNone(selected_sanitizer(argparse.Namespace(build_variant="")))
        self.assertIsNone(selected_sanitizer(argparse.Namespace()))

    def test_asan_labels_share_one_row(self):
        for variant in (
            "asan",
            "asan-debug",
            "host-asan",
            "host-asan-debug",
            "future-asan",
        ):
            with self.subTest(variant=variant):
                spec = selected_sanitizer(argparse.Namespace(build_variant=variant))
                self.assertIs(spec, SANITIZERS["asan"])

    def test_unknown_variant_is_an_error(self):
        with self.assertRaises(ValueError):
            selected_sanitizer(argparse.Namespace(build_variant="tsan"))


class ImportSanityEnvTest(unittest.TestCase):
    """The import check preloads the ASan runtime, then ROCr.

    The directories below are test fixtures. They are not an install prefix.
    """

    def _fixture_env(self, root: Path, *, include_hsa: bool) -> dict[str, str]:
        env = {
            "ASAN_RUNTIME_PATH": os.fspath(root / "clang" / "libclang_rt.asan.so"),
            "LD_LIBRARY_PATH": os.fspath(root / "lib"),
        }
        if include_hsa:
            env["HSA_RUNTIME_PATH"] = os.fspath(root / "lib" / "libhsa-runtime64.so.1")
        return env

    def test_preloads_asan_runtime_then_hsa(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = self._fixture_env(Path(tmp), include_hsa=True)

            sanity = import_sanity_env(env, SANITIZERS["asan"])

        self.assertEqual(
            sanity["LD_PRELOAD"],
            os.pathsep.join((env["ASAN_RUNTIME_PATH"], env["HSA_RUNTIME_PATH"])),
        )
        self.assertIn("detect_leaks=0", sanity["ASAN_OPTIONS"])
        self.assertEqual(sanity["LD_LIBRARY_PATH"], env["LD_LIBRARY_PATH"])

    def test_missing_hsa_runtime_fails_the_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = self._fixture_env(Path(tmp), include_hsa=False)

            with self.assertRaises(RuntimeError):
                import_sanity_env(env, SANITIZERS["asan"])


class AsanBuildSelectionTest(unittest.TestCase):
    def _args(self, **overrides):
        source = Path(__file__).resolve().parent
        args = argparse.Namespace(
            build_variant="release",
            build_triton=None,
            build_pytorch_audio=None,
            build_pytorch_vision=None,
            build_apex=None,
            triton_dir=source,
            pytorch_dir=source,
            pytorch_audio_dir=source,
            pytorch_vision_dir=source,
            apex_dir=source,
            enable_pytorch_flash_attention=None,
        )
        for name, value in overrides.items():
            setattr(args, name, value)
        return args

    def test_without_asan_existing_sources_still_enable_companions(self):
        parser = argparse.ArgumentParser()
        args = self._args()

        validate_build_args(parser, args)

        self.assertTrue(args.build_triton)
        self.assertTrue(args.build_pytorch_audio)
        self.assertTrue(args.build_pytorch_vision)
        self.assertTrue(args.build_apex)

    def test_asan_leaves_companions_off_when_sources_exist(self):
        parser = argparse.ArgumentParser()
        args = self._args(build_variant="asan")

        validate_build_args(parser, args)

        self.assertFalse(args.build_triton)
        self.assertFalse(args.build_pytorch_audio)
        self.assertFalse(args.build_pytorch_vision)
        self.assertFalse(args.build_apex)

    def test_asan_allows_explicit_audio_vision_and_apex_builds(self):
        parser = argparse.ArgumentParser()
        args = self._args(
            build_variant="asan",
            build_pytorch_audio=True,
            build_pytorch_vision=True,
            build_apex=True,
        )

        validate_build_args(parser, args)

        self.assertTrue(args.build_pytorch_audio)
        self.assertTrue(args.build_pytorch_vision)
        self.assertTrue(args.build_apex)
        self.assertFalse(args.build_triton)

    def test_asan_leaves_apex_off_unless_requested(self):
        parser = argparse.ArgumentParser()
        args = self._args(build_variant="asan", build_pytorch_audio=True)

        validate_build_args(parser, args)

        self.assertFalse(args.build_apex)

    def test_asan_leaves_vision_off_unless_requested(self):
        parser = argparse.ArgumentParser()
        args = self._args(build_variant="asan", build_pytorch_audio=True)

        validate_build_args(parser, args)

        self.assertFalse(args.build_pytorch_vision)

    def test_asan_keeps_an_explicit_audio_opt_out(self):
        parser = argparse.ArgumentParser()
        args = self._args(build_variant="asan", build_pytorch_audio=False)

        validate_build_args(parser, args)

        self.assertFalse(args.build_pytorch_audio)

    def test_asan_allows_an_explicit_triton_build(self):
        parser = argparse.ArgumentParser()
        args = self._args(build_variant="asan", build_triton=True)

        validate_build_args(parser, args)

        self.assertTrue(args.build_triton)
        self.assertFalse(args.build_pytorch_audio)
        self.assertFalse(args.build_pytorch_vision)
        self.assertFalse(args.build_apex)

    def test_asan_supports_every_companion_build(self):
        self.assertEqual(
            SANITIZERS["asan"].companions,
            {
                "build_triton",
                "build_pytorch_audio",
                "build_pytorch_vision",
                "build_apex",
            },
        )

    def test_every_asan_variant_allows_the_supported_companions(self):
        for variant in ("asan", "asan-debug", "host-asan", "host-asan-debug"):
            with self.subTest(variant=variant):
                parser = argparse.ArgumentParser()
                args = self._args(
                    build_variant=variant,
                    build_triton=True,
                    build_pytorch_audio=True,
                    build_pytorch_vision=True,
                    build_apex=True,
                )

                validate_build_args(parser, args)

                self.assertTrue(args.build_triton)
                self.assertTrue(args.build_pytorch_audio)
                self.assertTrue(args.build_pytorch_vision)
                self.assertTrue(args.build_apex)


class TritonConfigTest(unittest.TestCase):
    def test_configures_the_shared_runtime_once(self):
        env = {
            "TRITON_APPEND_CMAKE_ARGS": "-DCMAKE_FIND_USE_CMAKE_ENVIRONMENT_PATH=FALSE"
        }

        configure_triton_asan(env)
        configured = dict(env)
        configure_triton_asan(env)

        self.assertEqual(configured, env)
        self.assertEqual(env["TRITON_BUILD_WITH_ASAN"], "1")
        cmake_args = shlex.split(env["TRITON_APPEND_CMAKE_ARGS"])
        self.assertIn("-DCMAKE_FIND_USE_CMAKE_ENVIRONMENT_PATH=FALSE", cmake_args)
        self.assertIn("-DTRITON_BUILD_UT=OFF", cmake_args)
        self.assertIn(
            "-DCMAKE_C_FLAGS=-fsanitize=address -fno-omit-frame-pointer", cmake_args
        )
        self.assertIn(
            "-DCMAKE_CXX_FLAGS=-fsanitize=address -fno-omit-frame-pointer", cmake_args
        )
        for linker in ("EXE", "MODULE", "SHARED"):
            self.assertIn(f"-DCMAKE_{linker}_LINKER_FLAGS=-shared-libasan", cmake_args)

    def test_starts_from_an_empty_environment(self):
        env: dict[str, str] = {}

        configure_triton_asan(env)

        self.assertEqual(env["TRITON_BUILD_WITH_ASAN"], "1")
        self.assertIn(
            "-DTRITON_BUILD_UT=OFF", shlex.split(env["TRITON_APPEND_CMAKE_ARGS"])
        )


class SanitizerRuntimePreloadTest(unittest.TestCase):
    def test_returns_the_runtime_for_a_companion_setup(self):
        env = {"ASAN_RUNTIME_PATH": "/rocm/lib/clang/libclang_rt.asan.so"}

        self.assertEqual(
            sanitizer_runtime_preload(env, SANITIZERS["asan"], "torchaudio"),
            "/rocm/lib/clang/libclang_rt.asan.so",
        )

    def test_missing_runtime_names_the_project(self):
        with self.assertRaisesRegex(RuntimeError, "torchaudio.*ASAN_RUNTIME_PATH"):
            sanitizer_runtime_preload({}, SANITIZERS["asan"], "torchaudio")


_VISION_SETUP = """\
import os
import torch
from torch.utils.cpp_extension import CUDA_HOME, ROCM_HOME

FORCE_CUDA = os.getenv("FORCE_CUDA", "0") == "1"
IS_ROCM = (torch.version.hip is not None) and (ROCM_HOME is not None)
BUILD_CUDA_SOURCES = (torch.cuda.is_available() and ((CUDA_HOME is not None) or IS_ROCM)) or FORCE_CUDA


def get_macros_and_flags():
    define_macros = []
    extra_compile_args = {"cxx": []}
    return define_macros, extra_compile_args


def make_C_extension():
    return extension(
        extra_compile_args=extra_compile_args,
    )
"""


class TorchvisionPatchTest(unittest.TestCase):
    def test_asan_patches_torchvision_setup_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            setup_path = root / "setup.py"
            setup_path.write_text(_VISION_SETUP)

            enable_torchvision_asan(root)
            patched = setup_path.read_text()
            enable_torchvision_asan(root)
            self.assertEqual(patched, setup_path.read_text())

        compile(patched, "setup.py", "exec")
        self.assertIn("-shared-libasan", patched)
        self.assertEqual(patched.count("extra_link_args=_asan_link_args()"), 1)
        self.assertIn('os.environ.pop("LD_PRELOAD", None)', patched)

    def test_the_hip_probe_no_longer_runs_when_force_cuda_is_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "setup.py").write_text(_VISION_SETUP)

            enable_torchvision_asan(root)
            patched = (root / "setup.py").read_text()

        self.assertIn(
            "BUILD_CUDA_SOURCES = FORCE_CUDA or (torch.cuda.is_available()", patched
        )

    def test_an_unrecognized_setup_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "setup.py").write_text("import torch\n")

            with self.assertRaisesRegex(RuntimeError, "does not recognize"):
                enable_torchvision_asan(root)

    def test_a_missing_source_tree_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "did not find"):
                enable_torchvision_asan(Path(tmp))


_APEX_SETUP = """\
import os
import torch
if not torch.cuda.is_available() and not IS_ROCM_PYTORCH:
    pass
elif not torch.cuda.is_available() and IS_ROCM_PYTORCH:
    pass
"""

_APEX_BUILDER = """\
WARNING = f"{YELLOW} [WARNING] {END}"

def jit_load(self):
        nvcc_args = self.strip_empty_entries(self.nvcc_args())
        cxx_args = self.strip_empty_entries(self.cxx_args())
        op_module = load(name=self.name,
                         extra_ldflags=self.strip_empty_entries(self.extra_ldflags()),
                         )

def builder(self):
        return CppExtension(name=self.absolute_name(),
                            extra_compile_args={'cxx': self.strip_empty_entries(self.cxx_args())},
                            extra_link_args=self.strip_empty_entries(self.extra_ldflags()))

        cuda_ext = ExtensionBuilder(name=self.absolute_name(),
                                    sources=self.strip_empty_entries(self.sources()),
                                    include_dirs=include_dirs,
                                    libraries=self.strip_empty_entries(self.libraries_args()),
                                    extra_compile_args=compile_args,
                                    extra_link_args=self.strip_empty_entries(self.extra_ldflags()))
"""


class ApexPatchTest(unittest.TestCase):
    def _tree(self, root: Path, setup: str, builder: str) -> tuple[Path, Path]:
        setup_path = root / "setup.py"
        setup_path.write_text(setup)
        builder_path = root / "op_builder" / "builder.py"
        builder_path.parent.mkdir(parents=True)
        builder_path.write_text(builder)
        return setup_path, builder_path

    def test_asan_patches_apex_extensions_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            setup_path, builder_path = self._tree(root, _APEX_SETUP, _APEX_BUILDER)

            enable_apex_asan(root)
            setup_patched = setup_path.read_text()
            builder_patched = builder_path.read_text()
            enable_apex_asan(root)
            self.assertEqual(setup_patched, setup_path.read_text())
            self.assertEqual(builder_patched, builder_path.read_text())

        compile(builder_patched, "builder.py", "exec")
        self.assertIn("-shared-libasan", builder_patched)
        self.assertIn(
            "cxx_args = self.strip_empty_entries(self.cxx_args()) + _asan_flags()",
            builder_patched,
        )
        self.assertIn(
            "extra_ldflags=self.strip_empty_entries(self.extra_ldflags()) + _asan_flags()",
            builder_patched,
        )
        self.assertEqual(builder_patched.count("def _asan_flags():"), 1)
        self.assertIn('os.environ.pop("LD_PRELOAD", None)', setup_patched)

    def test_the_cuda_probes_are_skipped_under_asan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            setup_path, _ = self._tree(root, _APEX_SETUP, _APEX_BUILDER)

            enable_apex_asan(root)
            setup_patched = setup_path.read_text()

        self.assertIn(
            'os.environ.get("USE_ASAN") != "1" and not torch.cuda.is_available()',
            setup_patched,
        )
        self.assertNotIn(
            "if not torch.cuda.is_available() and not IS_ROCM_PYTORCH:", setup_patched
        )
        self.assertNotIn(
            "elif not torch.cuda.is_available() and IS_ROCM_PYTORCH:", setup_patched
        )

    def test_an_unrecognized_builder_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._tree(root, _APEX_SETUP, "def builder():\n    pass\n")

            with self.assertRaisesRegex(RuntimeError, "does not recognize"):
                enable_apex_asan(root)

    def test_a_missing_source_tree_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "did not find"):
                enable_apex_asan(Path(tmp))


class TorchaudioPatchTest(unittest.TestCase):
    def test_asan_patches_torchaudio_extensions_once(self):
        # Same shape as upstream torchaudio: two extensions in the modules list,
        # and one more inside a deeper-indented block.
        helper = """\
import os

def get_ext_modules():
    extra_compile_args = {"cxx": []}
    modules = [
        extension(
            name="a",
            extra_compile_args=extra_compile_args,
            include_dirs=[],
        ),
        extension(
            name="b",
            extra_compile_args=extra_compile_args,
            include_dirs=[],
        ),
    ]
    if _BUILD_CUDA:
        modules.extend(
            [
                extension(
                    name="c",
                    extra_compile_args=extra_compile_args,
                    include_dirs=[],
                ),
            ]
        )
    return modules
"""
        setup = "import os\nimport torch\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "tools" / "setup_helpers" / "extension.py"
            path.parent.mkdir(parents=True)
            path.write_text(helper)
            setup_path = root / "setup.py"
            setup_path.write_text(setup)

            enable_torchaudio_asan(root)
            patched = path.read_text()
            setup_patched = setup_path.read_text()
            enable_torchaudio_asan(root)
            self.assertEqual(patched, path.read_text())
            self.assertEqual(setup_patched, setup_path.read_text())

        self.assertIn("-shared-libasan", patched)
        # The patched helper must still parse.
        ast.parse(patched)
        # Every extension call gets link args, and each one keeps the indentation
        # of its compile-args line: 12 for the two in the modules list, 20 for
        # the one in the deeper block.
        pairs = re.findall(
            r"^( *)extra_compile_args=extra_compile_args,\n"
            r"( *)extra_link_args=extra_link_args,\n",
            patched,
            re.MULTILINE,
        )
        self.assertEqual(len(pairs), 3)
        self.assertEqual(patched.count("extra_link_args=extra_link_args,"), 3)
        for compile_indent, link_indent in pairs:
            self.assertEqual(compile_indent, link_indent)
        self.assertEqual([len(indent) for indent, _ in pairs], [12, 12, 20])
        self.assertIn('os.environ.pop("LD_PRELOAD", None)', setup_patched)

    def test_an_unrecognized_extension_helper_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "tools" / "setup_helpers" / "extension.py"
            path.parent.mkdir(parents=True)
            path.write_text("def get_ext_modules():\n    return []\n")
            (root / "setup.py").write_text("import torch\n")

            with self.assertRaisesRegex(RuntimeError, "does not recognize"):
                enable_torchaudio_asan(root)

    def test_a_missing_source_tree_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "did not find"):
                enable_torchaudio_asan(Path(tmp))


if __name__ == "__main__":
    unittest.main()
