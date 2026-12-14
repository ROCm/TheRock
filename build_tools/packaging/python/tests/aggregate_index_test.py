# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for ROCm aggregate Python index ownership tooling."""

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

from aggregate_index import (
    IndexValidationError,
    MANIFEST_SCHEMA_VERSION,
    ManifestError,
    ROUTES_SCHEMA_VERSION,
    VALIDATION_SCHEMA_VERSION,
    generate_outputs,
    load_ownership_manifest,
    main,
    parse_ownership_manifest,
    validate_product_indexes,
)


def _valid_manifest() -> dict[str, object]:
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "streams": {
            "known": ["dev", "nightly", "rc", "stable", "stable-staging"],
            "groups": {"all": ["dev", "nightly", "rc", "stable", "stable-staging"]},
            "default": "all",
        },
        "python_indexes": [
            {
                "public_base": "/rocm/whl-next",
                "packages": {
                    "torch": {"owner_path": "pytorch/whl-next"},
                    "rocm-sdk-core": {"owner_path": "core/whl-next"},
                    "rocm-sdk-devel": {"owner_path": "core/whl-next"},
                    "apex": {"owner_path": "pytorch/whl-next"},
                },
            }
        ],
    }


def _single_stream_config() -> dict[str, object]:
    return {
        "known": ["nightly"],
        "groups": {"all": ["nightly"]},
        "default": "all",
    }


def _write_file(root: Path, relative_path: str, text: str) -> Path:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_product_root(root: Path, owner_path: str, package_names: list[str]) -> Path:
    links = "\n".join(
        f'    <a href="{package_name}/">{package_name}</a><br/>'
        for package_name in package_names
    )
    return _write_file(
        root,
        f"rocm/{owner_path}/index.html",
        f"""<!DOCTYPE html>
<html>
  <body>
{links}
  </body>
</html>
""",
    )


def _write_package_page(root: Path, owner_path: str, package_name: str) -> Path:
    return _write_file(
        root,
        f"rocm/{owner_path}/{package_name}/index.html",
        f"""<!DOCTYPE html>
<html>
  <body>
    <a href="{package_name}-1.0.0-py3-none-any.whl">
      {package_name}-1.0.0-py3-none-any.whl
    </a>
  </body>
</html>
""",
    )


def _write_valid_content_root(root: Path) -> None:
    _write_product_root(root, "core/whl-next", ["extra-core", "rocm-sdk-core"])
    _write_product_root(root, "pytorch/whl-next", ["apex", "torch"])
    _write_package_page(root, "core/whl-next", "rocm-sdk-core")
    _write_package_page(root, "pytorch/whl-next", "apex")
    _write_package_page(root, "pytorch/whl-next", "torch")


def _write_complete_content_root(root: Path) -> None:
    _write_valid_content_root(root)
    _write_product_root(
        root,
        "core/whl-next",
        ["extra-core", "rocm-sdk-core", "rocm-sdk-devel"],
    )
    _write_package_page(root, "core/whl-next", "rocm-sdk-devel")


def _generated_output_bytes(output_dir: Path) -> dict[str, bytes]:
    relative_paths = [
        "rocm/whl-next/index.html",
        "rocm-whl-next-routes.json",
        "validation.json",
    ]
    return {
        relative_path: (output_dir / relative_path).read_bytes()
        for relative_path in relative_paths
    }


def _assert_no_generated_outputs(output_dir: Path) -> None:
    assert not (output_dir / "rocm/whl-next/index.html").exists()
    assert not (output_dir / "rocm-whl-next-routes.json").exists()
    assert not (output_dir / "validation.json").exists()


def test_checked_in_manifest_loads() -> None:
    manifest_path = Path(__file__).parents[1] / "rocm_whl_next_ownership.yaml"
    manifest = load_ownership_manifest(manifest_path)
    index = manifest.python_indexes[0]

    assert manifest.schema_version == MANIFEST_SCHEMA_VERSION
    assert index.public_base == "/rocm/whl-next"
    assert manifest.streams.known == (
        "dev",
        "nightly",
        "rc",
        "bkc",
        "stable",
        "stable-staging",
    )
    assert "jax-rocm7-plugin" not in index.packages
    assert "jax-rocm7-pjrt" not in index.packages
    assert {"ml-dtypes", "opt-einsum", "tomli"}.isdisjoint(index.packages)
    assert index.packages["jax-rocm10-plugin"].owner_path == "jax/whl-next"
    assert index.packages["filelock"].owner_path == "third-party/whl-next"
    assert index.packages["rocm-profiler"].owner_path == "core/whl-next"
    assert index.packages["rocm-sdk-core"].owner_path == "core/whl-next"
    assert index.packages["torch"].owner_path == "pytorch/whl-next"


def test_rocpd_dependencies_generate_core_routes(tmp_path: Path) -> None:
    manifest = load_ownership_manifest(
        Path(__file__).parents[1] / "rocm_whl_next_ownership.yaml"
    )
    dependencies = {
        "pandas",
        "numpy",
        "python-dateutil",
        "pytz",
        "tzdata",
        "six",
        "jinja2",
        "markupsafe",
        "otf2",
        "reportlab",
        "pillow",
        "charset-normalizer",
    }
    for stream in manifest.streams.known:
        outputs = generate_outputs(manifest, tmp_path / stream, stream=stream)
        routes = {
            route["package"]: route["target"]
            for route in json.loads(outputs.route_table.read_text())["routes"]
        }
        assert {package: routes[package] for package in dependencies} == {
            package: f"/rocm/core/whl-next/{package}/" for package in dependencies
        }, stream


def test_checked_in_manifest_bkc_contains_only_gfx1250_targets() -> None:
    manifest_path = Path(__file__).parents[1] / "rocm_whl_next_ownership.yaml"
    manifest = load_ownership_manifest(manifest_path)
    index = manifest.python_indexes[0]
    target_package_marker = "-device-gfx"
    expected_bkc_target_packages = {
        "amd-torch-device-gfx1250",
        "amd-torchvision-device-gfx1250",
        "rocm-sdk-device-gfx1250",
    }
    # JAX has no bkc routes. Exclude it by owner path, not a "jax-" name
    # prefix, which jax and jaxlib do not have.
    expected_bkc_packages = {
        package_name
        for package_name, package in index.packages.items()
        if target_package_marker not in package_name
        and package.owner_path != "jax/whl-next"
    } | expected_bkc_target_packages

    assert set(index.active_packages("bkc")) == expected_bkc_packages
    assert index.owner_paths("bkc") == {
        "core/whl-next",
        "pytorch/whl-next",
        "third-party/whl-next",
    }


def test_checked_in_manifest_uses_known_owner_paths() -> None:
    manifest_path = Path(__file__).parents[1] / "rocm_whl_next_ownership.yaml"
    manifest = load_ownership_manifest(manifest_path)
    index = manifest.python_indexes[0]
    known_owner_paths = {
        "core/whl-next",
        "jax/whl-next",
        "pytorch/whl-next",
        "third-party/whl-next",
    }

    assert {
        *[package.owner_path for package in index.packages.values()],
    } == known_owner_paths


def test_checked_in_asan_manifest_loads() -> None:
    manifest_path = Path(__file__).parents[1] / "rocm_whl_next_asan_ownership.yaml"
    manifest = load_ownership_manifest(manifest_path)
    index = manifest.python_indexes[0]

    assert index.public_base == "/rocm/whl-next-asan"
    assert manifest.streams.known == ("dev", "nightly", "rc")
    assert {package.owner_path for package in index.packages.values()} == {
        "core/whl-next-asan",
        "pytorch/whl-next-asan",
        "third-party/whl-next",
    }
    assert index.packages["rocm-sdk-core"].owner_path == "core/whl-next-asan"
    assert index.packages["torch"].owner_path == "pytorch/whl-next-asan"
    assert index.packages["sympy"].owner_path == "third-party/whl-next"


def test_parse_sorts_packages_by_owner_path_then_name() -> None:
    data = _valid_manifest()
    manifest = parse_ownership_manifest(data)
    index = manifest.python_indexes[0]

    assert list(index.packages) == [
        "rocm-sdk-core",
        "rocm-sdk-devel",
        "apex",
        "torch",
    ]
    assert [package.name for package in index.ordered_packages()] == [
        "rocm-sdk-core",
        "rocm-sdk-devel",
        "apex",
        "torch",
    ]


def test_validate_product_indexes_success(tmp_path: Path) -> None:
    _write_valid_content_root(tmp_path)
    manifest = parse_ownership_manifest(_valid_manifest())

    validated = validate_product_indexes(
        manifest,
        tmp_path,
        stream="nightly",
        require_all_manifest_packages=False,
    )

    assert validated.public_base == "/rocm/whl-next"
    assert list(validated.packages) == ["rocm-sdk-core", "apex", "torch"]
    assert list(validated.unpublished_packages) == ["rocm-sdk-devel"]
    rocm_sdk_core = validated.packages["rocm-sdk-core"]
    assert rocm_sdk_core.owner_path == "core/whl-next"
    assert rocm_sdk_core.product_root_index == (
        tmp_path / "rocm/core/whl-next/index.html"
    )
    assert rocm_sdk_core.package_index == (
        tmp_path / "rocm/core/whl-next/rocm-sdk-core/index.html"
    )


def test_validate_product_indexes_allows_extra_package_by_default(
    tmp_path: Path,
) -> None:
    _write_valid_content_root(tmp_path)
    manifest = parse_ownership_manifest(_valid_manifest())

    validate_product_indexes(
        manifest,
        tmp_path,
        stream="nightly",
        require_all_manifest_packages=False,
    )


def test_validate_product_indexes_strict_completeness_rejects_extra_package(
    tmp_path: Path,
) -> None:
    _write_valid_content_root(tmp_path)
    manifest = parse_ownership_manifest(_valid_manifest())

    with pytest.raises(
        IndexValidationError, match="absent from the ownership manifest"
    ):
        validate_product_indexes(
            manifest,
            tmp_path,
            stream="nightly",
            strict_completeness=True,
            require_all_manifest_packages=False,
        )


def test_stream_package_generates_exact_route_and_validation_source(
    tmp_path: Path,
) -> None:
    data = _valid_manifest()
    index = data["python_indexes"][0]
    assert isinstance(index, dict)
    packages = index["packages"]
    assert isinstance(packages, dict)
    packages.clear()
    packages["rocm-sdk-device-gfx1201"] = {
        "owner_path": "core/whl-next",
        "streams": ["dev", "nightly"],
    }
    manifest = parse_ownership_manifest(data)
    content_root = tmp_path / "content"
    output_dir = tmp_path / "out"
    _write_product_root(content_root, "core/whl-next", ["rocm-sdk-device-gfx1201"])
    _write_package_page(content_root, "core/whl-next", "rocm-sdk-device-gfx1201")

    outputs = generate_outputs(
        manifest,
        output_dir,
        stream="nightly",
        content_root=content_root,
    )

    route_table = json.loads(outputs.route_table.read_text(encoding="utf-8"))
    validation_report = json.loads(
        outputs.validation_report.read_text(encoding="utf-8")
    )
    assert route_table["stream"] == "nightly"
    assert route_table["routes"] == [
        {
            "owner_path": "core/whl-next",
            "package": "rocm-sdk-device-gfx1201",
            "target": "/rocm/core/whl-next/rocm-sdk-device-gfx1201/",
        }
    ]
    assert validation_report["packages"] == [
        {
            "name": "rocm-sdk-device-gfx1201",
            "owner_path": "core/whl-next",
            "product_root_index": "/rocm/core/whl-next/index.html",
            "package_index": "/rocm/core/whl-next/rocm-sdk-device-gfx1201/index.html",
            "source": "exact",
        }
    ]


def test_stream_filtered_package_is_excluded_from_manifest_only_output(
    tmp_path: Path,
) -> None:
    data = _valid_manifest()
    index = data["python_indexes"][0]
    assert isinstance(index, dict)
    packages = index["packages"]
    assert isinstance(packages, dict)
    packages["rocm-sdk-device-gfx900"] = {
        "owner_path": "core/whl-next",
        "streams": ["dev", "nightly"],
    }
    manifest = parse_ownership_manifest(data)
    output_dir = tmp_path / "out"

    outputs = generate_outputs(manifest, output_dir, stream="stable")

    route_table = json.loads(outputs.route_table.read_text(encoding="utf-8"))
    validation_report = json.loads(
        outputs.validation_report.read_text(encoding="utf-8")
    )
    assert route_table["stream"] == "stable"
    assert "rocm-sdk-device-gfx900" not in {
        route["package"] for route in route_table["routes"]
    }
    assert validation_report["generation_mode"] == "manifest"
    assert validation_report["content_validated"] is False
    assert {package["source"] for package in validation_report["packages"]} == {
        "manifest"
    }


@pytest.mark.parametrize(
    "extra_arg",
    [
        "--allow-unpublished",
        "--strict-completeness",
    ],
)
def test_manifest_only_generate_rejects_content_validation_flags(
    tmp_path: Path,
    extra_arg: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "out"
    manifest_path = tmp_path / "ownership.yaml"
    manifest_path.write_text(json.dumps(_valid_manifest()), encoding="utf-8")

    exit_code = main(
        [
            "generate",
            "--manifest",
            os.fspath(manifest_path),
            "--stream",
            "nightly",
            "--output-dir",
            os.fspath(output_dir),
            extra_arg,
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "Content validation flags require --content-root" in captured.err
    _assert_no_generated_outputs(output_dir)


def test_strict_completeness_rejects_package_disabled_for_stream(
    tmp_path: Path,
) -> None:
    data = _valid_manifest()
    index = data["python_indexes"][0]
    assert isinstance(index, dict)
    packages = index["packages"]
    assert isinstance(packages, dict)
    packages.clear()
    packages["rocm-sdk-device-gfx900"] = {
        "owner_path": "core/whl-next",
        "streams": ["dev", "nightly"],
    }
    manifest = parse_ownership_manifest(data)
    _write_product_root(tmp_path, "core/whl-next", ["rocm-sdk-device-gfx900"])
    _write_package_page(tmp_path, "core/whl-next", "rocm-sdk-device-gfx900")

    with pytest.raises(
        IndexValidationError, match="absent from the ownership manifest"
    ):
        validate_product_indexes(
            manifest,
            tmp_path,
            stream="stable",
            strict_completeness=True,
        )


def test_generate_outputs_writes_routed_artifacts(tmp_path: Path) -> None:
    content_root = tmp_path / "content"
    output_dir = tmp_path / "out"
    _write_complete_content_root(content_root)
    data = _valid_manifest()
    index = data["python_indexes"][0]
    assert isinstance(index, dict)
    packages = index["packages"]
    assert isinstance(packages, dict)
    packages["filelock"] = {"owner_path": "third-party/whl-next"}
    packages["jax"] = {"owner_path": "jax/whl-next"}
    _write_product_root(content_root, "third-party/whl-next", ["filelock"])
    _write_package_page(content_root, "third-party/whl-next", "filelock")
    _write_product_root(content_root, "jax/whl-next", ["jax"])
    _write_package_page(content_root, "jax/whl-next", "jax")
    manifest = parse_ownership_manifest(data)

    outputs = generate_outputs(
        manifest,
        output_dir,
        stream="nightly",
        content_root=content_root,
    )

    assert outputs.aggregate_root == output_dir / "rocm/whl-next/index.html"
    assert outputs.route_table == output_dir / "rocm-whl-next-routes.json"
    assert outputs.validation_report == output_dir / "validation.json"

    aggregate_root = outputs.aggregate_root.read_text(encoding="utf-8")
    assert (
        aggregate_root
        == """<!DOCTYPE html>
<html>
  <body>
    <a href="apex/">apex</a><br/>
    <a href="filelock/">filelock</a><br/>
    <a href="jax/">jax</a><br/>
    <a href="rocm-sdk-core/">rocm-sdk-core</a><br/>
    <a href="rocm-sdk-devel/">rocm-sdk-devel</a><br/>
    <a href="torch/">torch</a><br/>
  </body>
</html>
"""
    )

    route_table = json.loads(outputs.route_table.read_text(encoding="utf-8"))
    assert route_table == {
        "schema_version": ROUTES_SCHEMA_VERSION,
        "public_base": "/rocm/whl-next",
        "stream": "nightly",
        "routes": [
            {
                "owner_path": "core/whl-next",
                "package": "rocm-sdk-core",
                "target": "/rocm/core/whl-next/rocm-sdk-core/",
            },
            {
                "owner_path": "core/whl-next",
                "package": "rocm-sdk-devel",
                "target": "/rocm/core/whl-next/rocm-sdk-devel/",
            },
            {
                "owner_path": "jax/whl-next",
                "package": "jax",
                "target": "/rocm/jax/whl-next/jax/",
            },
            {
                "owner_path": "pytorch/whl-next",
                "package": "apex",
                "target": "/rocm/pytorch/whl-next/apex/",
            },
            {
                "owner_path": "pytorch/whl-next",
                "package": "torch",
                "target": "/rocm/pytorch/whl-next/torch/",
            },
            {
                "owner_path": "third-party/whl-next",
                "package": "filelock",
                "target": "/rocm/third-party/whl-next/filelock/",
            },
        ],
    }

    validation_report = json.loads(
        outputs.validation_report.read_text(encoding="utf-8")
    )
    assert validation_report["schema_version"] == VALIDATION_SCHEMA_VERSION
    assert validation_report["public_base"] == "/rocm/whl-next"
    assert validation_report["stream"] == "nightly"
    assert validation_report["generation_mode"] == "content"
    assert validation_report["content_validated"] is True
    assert validation_report["package_count"] == 6
    assert validation_report["unpublished_package_count"] == 0
    assert validation_report["owners"] == {
        "core/whl-next": {"package_count": 2},
        "jax/whl-next": {"package_count": 1},
        "pytorch/whl-next": {"package_count": 2},
        "third-party/whl-next": {"package_count": 1},
    }
    assert [package["name"] for package in validation_report["packages"]] == [
        "rocm-sdk-core",
        "rocm-sdk-devel",
        "jax",
        "apex",
        "torch",
        "filelock",
    ]
    assert {package["source"] for package in validation_report["packages"]} == {"exact"}
    assert validation_report["unpublished_packages"] == []


def _valid_asan_manifest() -> dict[str, object]:
    data = _valid_manifest()
    data["python_indexes"] = [
        {
            "public_base": "/rocm/whl-next-asan",
            "packages": {
                "torch": {"owner_path": "pytorch/whl-next-asan"},
                "rocm-sdk-core": {"owner_path": "core/whl-next-asan"},
                "numpy": {"owner_path": "third-party/whl-next"},
            },
        }
    ]
    return data


def _write_asan_content_root(root: Path) -> None:
    for owner_path, package_name in [
        ("core/whl-next-asan", "rocm-sdk-core"),
        ("pytorch/whl-next-asan", "torch"),
        ("third-party/whl-next", "numpy"),
    ]:
        _write_product_root(root, owner_path, [package_name])
        _write_package_page(root, owner_path, package_name)


@pytest.mark.parametrize(
    "validate_content, generation_mode",
    [(True, "content"), (False, "manifest")],
)
def test_generate_outputs_writes_asan_artifacts_to_asan_paths(
    tmp_path: Path, validate_content: bool, generation_mode: str
) -> None:
    content_root = tmp_path / "content"
    output_dir = tmp_path / "out"
    _write_asan_content_root(content_root)
    manifest = parse_ownership_manifest(_valid_asan_manifest())

    outputs = generate_outputs(
        manifest,
        output_dir,
        stream="nightly",
        content_root=content_root if validate_content else None,
        strict_completeness=validate_content,
    )

    assert outputs.aggregate_root == output_dir / "rocm/whl-next-asan/index.html"
    assert outputs.route_table == output_dir / "rocm-whl-next-asan-routes.json"
    assert outputs.validation_report == output_dir / "validation.json"
    assert not (output_dir / "rocm/whl-next").exists()
    assert not (output_dir / "rocm-whl-next-routes.json").exists()

    route_table = json.loads(outputs.route_table.read_text(encoding="utf-8"))
    assert route_table["public_base"] == "/rocm/whl-next-asan"
    assert [route["target"] for route in route_table["routes"]] == [
        "/rocm/core/whl-next-asan/rocm-sdk-core/",
        "/rocm/pytorch/whl-next-asan/torch/",
        "/rocm/third-party/whl-next/numpy/",
    ]

    validation_report = json.loads(
        outputs.validation_report.read_text(encoding="utf-8")
    )
    assert validation_report["public_base"] == "/rocm/whl-next-asan"
    assert validation_report["generation_mode"] == generation_mode
    assert validation_report["content_validated"] is validate_content
    assert validation_report["owners"] == {
        "core/whl-next-asan": {"package_count": 1},
        "pytorch/whl-next-asan": {"package_count": 1},
        "third-party/whl-next": {"package_count": 1},
    }


def test_asan_strict_skips_standard_roots(
    tmp_path: Path,
) -> None:
    content_root = tmp_path / "content"
    _write_asan_content_root(content_root)
    _write_product_root(content_root, "core/whl-next", ["unlisted-core"])
    _write_product_root(content_root, "pytorch/whl-next", ["unlisted-torch"])
    manifest = parse_ownership_manifest(_valid_asan_manifest())

    validated = validate_product_indexes(
        manifest,
        content_root,
        stream="nightly",
        strict_completeness=True,
    )

    assert {package.owner_path for package in validated.packages.values()} == {
        "core/whl-next-asan",
        "pytorch/whl-next-asan",
        "third-party/whl-next",
    }


def test_asan_strict_allows_extra_package_in_shared_root(tmp_path: Path) -> None:
    content_root = tmp_path / "content"
    output_dir = tmp_path / "out"
    _write_asan_content_root(content_root)
    _write_product_root(content_root, "third-party/whl-next", ["numpy", "pillow"])
    _write_package_page(content_root, "third-party/whl-next", "pillow")
    manifest = parse_ownership_manifest(_valid_asan_manifest())

    outputs = generate_outputs(
        manifest,
        output_dir,
        stream="nightly",
        content_root=content_root,
        strict_completeness=True,
    )

    route_table = json.loads(outputs.route_table.read_text(encoding="utf-8"))
    assert [route["package"] for route in route_table["routes"]] == [
        "rocm-sdk-core",
        "torch",
        "numpy",
    ]


def test_asan_strict_rejects_missing_package_in_shared_root(tmp_path: Path) -> None:
    content_root = tmp_path / "content"
    _write_asan_content_root(content_root)
    _write_product_root(content_root, "third-party/whl-next", ["pillow"])
    _write_package_page(content_root, "third-party/whl-next", "pillow")
    manifest = parse_ownership_manifest(_valid_asan_manifest())

    with pytest.raises(IndexValidationError, match="missing canonical package link"):
        validate_product_indexes(
            manifest,
            content_root,
            stream="nightly",
            strict_completeness=True,
        )


def test_asan_strict_rejects_wrong_owner_package_in_shared_root(
    tmp_path: Path,
) -> None:
    content_root = tmp_path / "content"
    _write_asan_content_root(content_root)
    _write_product_root(content_root, "third-party/whl-next", ["numpy", "torch"])
    manifest = parse_ownership_manifest(_valid_asan_manifest())

    with pytest.raises(IndexValidationError, match="resolves to owner path"):
        validate_product_indexes(
            manifest,
            content_root,
            stream="nightly",
            strict_completeness=True,
        )


@pytest.mark.parametrize(
    "owner_path, owned_package",
    [
        ("core/whl-next-asan", "rocm-sdk-core"),
        ("pytorch/whl-next-asan", "torch"),
    ],
)
def test_asan_strict_rejects_extra_package_in_non_shared_root(
    tmp_path: Path, owner_path: str, owned_package: str
) -> None:
    content_root = tmp_path / "content"
    _write_asan_content_root(content_root)
    _write_product_root(content_root, owner_path, [owned_package, "unlisted"])
    manifest = parse_ownership_manifest(_valid_asan_manifest())

    with pytest.raises(
        IndexValidationError, match="absent from the ownership manifest"
    ):
        validate_product_indexes(
            manifest,
            content_root,
            stream="nightly",
            strict_completeness=True,
        )


@pytest.mark.parametrize(
    "manifest_factory, owner_path",
    [
        (_valid_manifest, "pytorch/whl-next"),
        (_valid_manifest, "jax/whl-next"),
        (_valid_manifest, "third-party/whl-next"),
        (_valid_asan_manifest, "pytorch/whl-next-asan"),
        (_valid_asan_manifest, "jax/whl-next-asan"),
        (_valid_asan_manifest, "third-party/whl-next"),
    ],
)
def test_accepts_owner_paths_matching_index_layout(
    manifest_factory: Callable[[], dict[str, object]], owner_path: str
) -> None:
    data = manifest_factory()
    data["python_indexes"][0]["packages"]["torch"] = {"owner_path": owner_path}

    manifest = parse_ownership_manifest(data)

    assert manifest.python_indexes[0].packages["torch"].owner_path == owner_path


@pytest.mark.parametrize(
    "manifest_factory, owner_path, public_base",
    [
        (_valid_manifest, "core/whl-next-asan", "/rocm/whl-next"),
        (_valid_manifest, "pytorch/whl-next-asan", "/rocm/whl-next"),
        (_valid_manifest, "pytorch/whl", "/rocm/whl-next"),
        (_valid_asan_manifest, "core/whl-next", "/rocm/whl-next-asan"),
        (_valid_asan_manifest, "pytorch/whl-next", "/rocm/whl-next-asan"),
    ],
)
def test_rejects_owner_paths_from_another_index_layout(
    manifest_factory: Callable[[], dict[str, object]],
    owner_path: str,
    public_base: str,
) -> None:
    data = manifest_factory()
    data["python_indexes"][0]["packages"]["torch"] = {"owner_path": owner_path}

    with pytest.raises(ManifestError, match=f"is not allowed for {public_base};"):
        parse_ownership_manifest(data)


def test_generate_outputs_requires_manifest_packages_by_default(
    tmp_path: Path,
) -> None:
    content_root = tmp_path / "content"
    output_dir = tmp_path / "out"
    _write_valid_content_root(content_root)
    manifest = parse_ownership_manifest(_valid_manifest())

    with pytest.raises(IndexValidationError, match="missing canonical package link"):
        generate_outputs(
            manifest,
            output_dir,
            stream="nightly",
            content_root=content_root,
        )
    _assert_no_generated_outputs(output_dir)


def test_generate_outputs_can_allow_unpublished_packages(tmp_path: Path) -> None:
    content_root = tmp_path / "content"
    output_dir = tmp_path / "out"
    _write_valid_content_root(content_root)
    manifest = parse_ownership_manifest(_valid_manifest())

    outputs = generate_outputs(
        manifest,
        output_dir,
        stream="nightly",
        content_root=content_root,
        require_all_manifest_packages=False,
    )

    validation_report = json.loads(
        outputs.validation_report.read_text(encoding="utf-8")
    )
    assert validation_report["package_count"] == 3
    assert validation_report["unpublished_package_count"] == 1
    assert [package["name"] for package in validation_report["packages"]] == [
        "rocm-sdk-core",
        "apex",
        "torch",
    ]
    assert validation_report["unpublished_packages"] == [
        {
            "name": "rocm-sdk-devel",
            "owner_path": "core/whl-next",
            "product_root_index": "/rocm/core/whl-next/index.html",
        }
    ]


def test_generate_outputs_strict_completeness_rejects_extra_package(
    tmp_path: Path,
) -> None:
    content_root = tmp_path / "content"
    output_dir = tmp_path / "out"
    _write_valid_content_root(content_root)
    manifest = parse_ownership_manifest(_valid_manifest())

    with pytest.raises(
        IndexValidationError, match="absent from the ownership manifest"
    ):
        generate_outputs(
            manifest,
            output_dir,
            stream="nightly",
            content_root=content_root,
            strict_completeness=True,
        )
    _assert_no_generated_outputs(output_dir)


def test_generate_outputs_is_byte_for_byte_deterministic(tmp_path: Path) -> None:
    content_root = tmp_path / "content"
    first_output_dir = tmp_path / "first"
    second_output_dir = tmp_path / "second"
    _write_complete_content_root(content_root)
    manifest = parse_ownership_manifest(_valid_manifest())

    generate_outputs(
        manifest,
        first_output_dir,
        stream="nightly",
        content_root=content_root,
    )
    generate_outputs(
        manifest,
        second_output_dir,
        stream="nightly",
        content_root=content_root,
    )

    assert _generated_output_bytes(first_output_dir) == _generated_output_bytes(
        second_output_dir
    )


def test_generate_outputs_is_deterministic_across_content_roots(
    tmp_path: Path,
) -> None:
    first_content_root = tmp_path / "first-content"
    second_content_root = tmp_path / "second-content"
    first_output_dir = tmp_path / "first-output"
    second_output_dir = tmp_path / "second-output"
    _write_complete_content_root(first_content_root)
    _write_complete_content_root(second_content_root)
    manifest = parse_ownership_manifest(_valid_manifest())

    generate_outputs(
        manifest,
        first_output_dir,
        stream="nightly",
        content_root=first_content_root,
    )
    generate_outputs(
        manifest,
        second_output_dir,
        stream="nightly",
        content_root=second_content_root,
    )

    assert _generated_output_bytes(first_output_dir) == _generated_output_bytes(
        second_output_dir
    )


def test_generate_outputs_overwrite_is_deterministic(tmp_path: Path) -> None:
    content_root = tmp_path / "content"
    output_dir = tmp_path / "out"
    _write_complete_content_root(content_root)
    manifest = parse_ownership_manifest(_valid_manifest())

    generate_outputs(
        manifest,
        output_dir,
        stream="nightly",
        content_root=content_root,
    )
    first_output = _generated_output_bytes(output_dir)
    generate_outputs(
        manifest,
        output_dir,
        stream="nightly",
        content_root=content_root,
    )

    assert _generated_output_bytes(output_dir) == first_output


def test_main_validate_manifest_prints_default_streams_deterministically(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_path = tmp_path / "ownership.yaml"
    manifest_path.write_text(json.dumps(_valid_manifest()), encoding="utf-8")

    exit_code = main(["validate-manifest", "--manifest", os.fspath(manifest_path)])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "default_streams: dev, nightly, rc, stable, stable-staging\n" in captured.out


def test_main_generate_default_writes_complete_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    content_root = tmp_path / "content"
    output_dir = tmp_path / "out"
    manifest_path = tmp_path / "ownership.yaml"
    _write_complete_content_root(content_root)
    manifest_path.write_text(json.dumps(_valid_manifest()), encoding="utf-8")

    exit_code = main(
        [
            "generate",
            "--manifest",
            os.fspath(manifest_path),
            "--stream",
            "nightly",
            "--output-dir",
            os.fspath(output_dir),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    assert (output_dir / "rocm/whl-next/index.html").is_file()
    assert (output_dir / "rocm-whl-next-routes.json").is_file()
    assert (output_dir / "validation.json").is_file()


def test_main_generate_requires_manifest_packages_by_default(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    content_root = tmp_path / "content"
    output_dir = tmp_path / "out"
    manifest_path = tmp_path / "ownership.yaml"
    _write_valid_content_root(content_root)
    manifest_path.write_text(json.dumps(_valid_manifest()), encoding="utf-8")

    exit_code = main(
        [
            "generate",
            "--manifest",
            os.fspath(manifest_path),
            "--stream",
            "nightly",
            "--content-root",
            os.fspath(content_root),
            "--output-dir",
            os.fspath(output_dir),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert "missing canonical package link" in captured.err
    assert "Traceback" not in captured.err
    _assert_no_generated_outputs(output_dir)


def test_main_generate_allow_unpublished_succeeds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    content_root = tmp_path / "content"
    output_dir = tmp_path / "out"
    manifest_path = tmp_path / "ownership.yaml"
    _write_valid_content_root(content_root)
    manifest_path.write_text(json.dumps(_valid_manifest()), encoding="utf-8")

    exit_code = main(
        [
            "generate",
            "--manifest",
            os.fspath(manifest_path),
            "--stream",
            "nightly",
            "--content-root",
            os.fspath(content_root),
            "--output-dir",
            os.fspath(output_dir),
            "--allow-unpublished",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "warning: 1 manifest package" in captured.err
    assert (output_dir / "rocm/whl-next/index.html").is_file()
    assert (output_dir / "rocm-whl-next-routes.json").is_file()
    assert (output_dir / "validation.json").is_file()


def test_main_generate_strict_completeness_allow_unpublished_fails_on_extra_package(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    content_root = tmp_path / "content"
    output_dir = tmp_path / "out"
    manifest_path = tmp_path / "ownership.yaml"
    _write_valid_content_root(content_root)
    manifest_path.write_text(json.dumps(_valid_manifest()), encoding="utf-8")

    exit_code = main(
        [
            "generate",
            "--manifest",
            os.fspath(manifest_path),
            "--stream",
            "nightly",
            "--content-root",
            os.fspath(content_root),
            "--output-dir",
            os.fspath(output_dir),
            "--allow-unpublished",
            "--strict-completeness",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert "absent from the ownership manifest" in captured.err
    assert "Traceback" not in captured.err
    _assert_no_generated_outputs(output_dir)


def test_main_validate_content_default_requires_manifest_packages(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    content_root = tmp_path / "content"
    manifest_path = tmp_path / "ownership.yaml"
    _write_valid_content_root(content_root)
    manifest_path.write_text(json.dumps(_valid_manifest()), encoding="utf-8")

    exit_code = main(
        [
            "validate-content",
            "--manifest",
            os.fspath(manifest_path),
            "--stream",
            "nightly",
            "--content-root",
            os.fspath(content_root),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert "missing canonical package link" in captured.err
    assert "Traceback" not in captured.err


def test_main_validate_content_allow_unpublished_succeeds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    content_root = tmp_path / "content"
    manifest_path = tmp_path / "ownership.yaml"
    _write_valid_content_root(content_root)
    manifest_path.write_text(json.dumps(_valid_manifest()), encoding="utf-8")

    exit_code = main(
        [
            "validate-content",
            "--manifest",
            os.fspath(manifest_path),
            "--stream",
            "nightly",
            "--content-root",
            os.fspath(content_root),
            "--allow-unpublished",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "warning: 1 manifest package" in captured.err
    assert "unpublished_packages: 1" in captured.out


def test_main_validate_content_strict_completeness_with_allow_unpublished_fails_on_extra_package(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    content_root = tmp_path / "content"
    manifest_path = tmp_path / "ownership.yaml"
    _write_valid_content_root(content_root)
    manifest_path.write_text(json.dumps(_valid_manifest()), encoding="utf-8")

    exit_code = main(
        [
            "validate-content",
            "--manifest",
            os.fspath(manifest_path),
            "--stream",
            "nightly",
            "--content-root",
            os.fspath(content_root),
            "--allow-unpublished",
            "--strict-completeness",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert "absent from the ownership manifest" in captured.err
    assert "Traceback" not in captured.err


def test_main_reports_manifest_errors_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_path = tmp_path / "ownership.yaml"
    manifest_path.write_text(
        """
schema_version: 1
streams:
  known: [nightly]
  default: [nightly]
python_indexes: []
""".lstrip(),
        encoding="utf-8",
    )

    exit_code = main(["validate-manifest", "--manifest", os.fspath(manifest_path)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert "schema_version must be 3" in captured.err
    assert "Traceback" not in captured.err


def test_main_reports_malformed_yaml_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_path = tmp_path / "ownership.yaml"
    manifest_path.write_text("schema_version: [", encoding="utf-8")

    exit_code = main(["validate-manifest", "--manifest", os.fspath(manifest_path)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert "while parsing" in captured.err
    assert "Traceback" not in captured.err


def test_main_reports_unhashable_yaml_key_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_path = tmp_path / "ownership.yaml"
    manifest_path.write_text("? [schema_version]\n: 1\n", encoding="utf-8")

    exit_code = main(["validate-manifest", "--manifest", os.fspath(manifest_path)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert "unhashable key" in captured.err
    assert "Traceback" not in captured.err


def test_main_reports_missing_manifest_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_path = tmp_path / "missing.yaml"

    exit_code = main(["validate-manifest", "--manifest", os.fspath(manifest_path)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("error: ")
    assert "cannot read ownership manifest" in captured.err
    assert "Traceback" not in captured.err


def test_main_reports_index_validation_errors_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    content_root = tmp_path / "content"
    manifest_path = tmp_path / "ownership.yaml"
    manifest_path.write_text(
        """
schema_version: 3
streams:
  known: [nightly]
  groups:
    all: [nightly]
  default: all
python_indexes:
  - public_base: /rocm/whl-next
    packages:
      torch:
        owner_path: pytorch/whl-next
""".lstrip(),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "validate-content",
            "--manifest",
            os.fspath(manifest_path),
            "--stream",
            "nightly",
            "--content-root",
            os.fspath(content_root),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("error: Missing product root index:")
    assert "Traceback" not in captured.err


def test_validate_product_indexes_rejects_missing_product_root(
    tmp_path: Path,
) -> None:
    _write_product_root(tmp_path, "pytorch/whl-next", ["apex", "torch"])
    _write_package_page(tmp_path, "core/whl-next", "rocm-sdk-core")
    _write_package_page(tmp_path, "pytorch/whl-next", "apex")
    _write_package_page(tmp_path, "pytorch/whl-next", "torch")
    manifest = parse_ownership_manifest(_valid_manifest())

    with pytest.raises(IndexValidationError, match="Missing product root index"):
        validate_product_indexes(manifest, tmp_path, stream="nightly")


def test_validate_product_indexes_records_unpublished_package_by_default(
    tmp_path: Path,
) -> None:
    _write_product_root(tmp_path, "core/whl-next", ["extra-core"])
    _write_product_root(tmp_path, "pytorch/whl-next", ["apex", "torch"])
    _write_package_page(tmp_path, "core/whl-next", "rocm-sdk-core")
    _write_package_page(tmp_path, "pytorch/whl-next", "apex")
    _write_package_page(tmp_path, "pytorch/whl-next", "torch")
    manifest = parse_ownership_manifest(_valid_manifest())

    validated = validate_product_indexes(
        manifest,
        tmp_path,
        stream="nightly",
        require_all_manifest_packages=False,
    )

    assert list(validated.packages) == ["apex", "torch"]
    assert list(validated.unpublished_packages) == [
        "rocm-sdk-core",
        "rocm-sdk-devel",
    ]


def test_validate_product_indexes_requires_manifest_packages_when_requested(
    tmp_path: Path,
) -> None:
    _write_product_root(tmp_path, "core/whl-next", ["extra-core"])
    _write_product_root(tmp_path, "pytorch/whl-next", ["apex", "torch"])
    _write_package_page(tmp_path, "core/whl-next", "rocm-sdk-core")
    _write_package_page(tmp_path, "pytorch/whl-next", "apex")
    _write_package_page(tmp_path, "pytorch/whl-next", "torch")
    manifest = parse_ownership_manifest(_valid_manifest())

    with pytest.raises(IndexValidationError, match="missing canonical package link"):
        validate_product_indexes(
            manifest,
            tmp_path,
            stream="nightly",
            require_all_manifest_packages=True,
        )


def test_validate_product_indexes_rejects_duplicate_package_link(
    tmp_path: Path,
) -> None:
    _write_product_root(tmp_path, "core/whl-next", ["rocm-sdk-core", "rocm-sdk-core"])
    _write_product_root(tmp_path, "pytorch/whl-next", ["apex", "torch"])
    _write_package_page(tmp_path, "core/whl-next", "rocm-sdk-core")
    _write_package_page(tmp_path, "pytorch/whl-next", "apex")
    _write_package_page(tmp_path, "pytorch/whl-next", "torch")
    manifest = parse_ownership_manifest(_valid_manifest())

    with pytest.raises(IndexValidationError, match="expected exactly one package link"):
        validate_product_indexes(manifest, tmp_path, stream="nightly")


@pytest.mark.parametrize(
    "href, text, match",
    [
        ("../rocm-sdk-core/", "rocm-sdk-core", "must name one package directory"),
        ("/rocm/core/whl-next/rocm-sdk-core/", "rocm-sdk-core", "must not be absolute"),
        ("https://example.com/rocm-sdk-core/", "rocm-sdk-core", "must be relative"),
        ("rocm-sdk-core/#sha256=abc", "rocm-sdk-core", "query or fragment"),
        ("rocm-sdk-core", "rocm-sdk-core", "must end with '/'"),
        ("Rocm_Sdk_Core/", "Rocm_Sdk_Core", "must use normalized package name"),
        ("foo<script>/", "foo<script>", "index.html: Package links"),
        ("foo bar/", "foo bar", "valid normalized Python project name"),
        ("ünïcode/", "ünïcode", "valid normalized Python project name"),
        ("rocm-sdk-core/", "wrong", "link text"),
    ],
)
def test_validate_product_indexes_rejects_bad_product_root_links(
    tmp_path: Path, href: str, text: str, match: str
) -> None:
    _write_file(
        tmp_path,
        "rocm/core/whl-next/index.html",
        f'<html><body><a href="{href}">{text}</a></body></html>',
    )
    _write_product_root(tmp_path, "pytorch/whl-next", ["apex", "torch"])
    _write_package_page(tmp_path, "core/whl-next", "rocm-sdk-core")
    _write_package_page(tmp_path, "pytorch/whl-next", "apex")
    _write_package_page(tmp_path, "pytorch/whl-next", "torch")
    manifest = parse_ownership_manifest(_valid_manifest())

    with pytest.raises(IndexValidationError, match=match):
        validate_product_indexes(manifest, tmp_path, stream="nightly")


def test_validate_product_indexes_rejects_missing_package_page(
    tmp_path: Path,
) -> None:
    _write_valid_content_root(tmp_path)
    (tmp_path / "rocm/pytorch/whl-next/torch/index.html").unlink()
    manifest = parse_ownership_manifest(_valid_manifest())

    with pytest.raises(IndexValidationError, match="Missing package index"):
        validate_product_indexes(
            manifest,
            tmp_path,
            stream="nightly",
            require_all_manifest_packages=False,
        )


def test_validate_product_indexes_rejects_empty_package_page(
    tmp_path: Path,
) -> None:
    _write_valid_content_root(tmp_path)
    (tmp_path / "rocm/pytorch/whl-next/torch/index.html").write_text(
        "", encoding="utf-8"
    )
    manifest = parse_ownership_manifest(_valid_manifest())

    with pytest.raises(IndexValidationError, match="Empty package index"):
        validate_product_indexes(
            manifest,
            tmp_path,
            stream="nightly",
            require_all_manifest_packages=False,
        )


@pytest.mark.parametrize(
    "data, match",
    [
        ({}, "missing required key"),
        (
            {
                "schema_version": 1,
                "streams": _single_stream_config(),
                "python_indexes": [],
            },
            "schema_version must be 3",
        ),
        (
            {
                "schema_version": True,
                "streams": _single_stream_config(),
                "python_indexes": [],
            },
            "schema_version must be an integer",
        ),
        (
            {
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "streams": _single_stream_config(),
                "python_indexes": [],
            },
            "exactly one index",
        ),
        (
            {
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "streams": _single_stream_config(),
                "python_indexes": [
                    {
                        "public_base": "/rocm/whl-next",
                        "packages": {},
                    }
                ],
            },
            "packages must not be empty",
        ),
    ],
)
def test_rejects_malformed_top_level_data(data: object, match: str) -> None:
    with pytest.raises(ManifestError, match=match):
        parse_ownership_manifest(data)


@pytest.mark.parametrize(
    "streams, match",
    [
        (
            {"known": [], "groups": {"all": ["nightly"]}, "default": "all"},
            "known must not be empty",
        ),
        (
            {"known": ["nightly"], "groups": {}, "default": "all"},
            "groups must not be empty",
        ),
        (
            {"known": ["nightly"], "groups": {"all": []}, "default": "all"},
            "groups.all must not be empty",
        ),
        (
            {
                "known": ["nightly", "nightly"],
                "groups": {"all": ["nightly"]},
                "default": "all",
            },
            "duplicate stream",
        ),
        (
            {
                "known": ["Nightly"],
                "groups": {"all": ["Nightly"]},
                "default": "all",
            },
            "lowercase alphanumeric",
        ),
        (
            {
                "known": ["nightly"],
                "groups": {"release.1": ["nightly"]},
                "default": "release.1",
            },
            "lowercase alphanumeric",
        ),
        (
            {
                "known": ["nightly"],
                "groups": {"all": ["nightly", "rc"]},
                "default": "all",
            },
            "unknown stream",
        ),
        (
            {
                "known": ["nightly"],
                "groups": {"all": ["nightly"]},
                "default": "missing",
            },
            "unknown stream group",
        ),
    ],
)
def test_rejects_invalid_stream_config(streams: dict[str, object], match: str) -> None:
    data = _valid_manifest()
    data["streams"] = streams

    with pytest.raises(ManifestError, match=match):
        parse_ownership_manifest(data)


def test_rejects_unknown_package_stream() -> None:
    data = _valid_manifest()
    index = data["python_indexes"][0]
    assert isinstance(index, dict)
    packages = index["packages"]
    assert isinstance(packages, dict)
    packages["torch"] = {
        "owner_path": "pytorch/whl-next",
        "streams": ["nightly", "unknown"],
    }

    with pytest.raises(ManifestError, match="unknown stream"):
        parse_ownership_manifest(data)


def test_package_stream_group_expands_to_group_streams() -> None:
    data = _valid_manifest()
    stream_config = data["streams"]
    assert isinstance(stream_config, dict)
    known_streams = stream_config["known"]
    assert isinstance(known_streams, list)
    known_streams.append("bkc")
    groups = stream_config["groups"]
    assert isinstance(groups, dict)
    groups["all-with-bkc"] = [
        "dev",
        "nightly",
        "rc",
        "bkc",
        "stable",
        "stable-staging",
    ]
    index = data["python_indexes"][0]
    assert isinstance(index, dict)
    packages = index["packages"]
    assert isinstance(packages, dict)
    packages["torch"] = {
        "owner_path": "pytorch/whl-next",
        "stream_group": "all-with-bkc",
    }

    manifest = parse_ownership_manifest(data)

    assert manifest.python_indexes[0].packages["torch"].streams == frozenset(
        {"dev", "nightly", "rc", "bkc", "stable", "stable-staging"}
    )


def test_rejects_unknown_package_stream_group() -> None:
    data = _valid_manifest()
    index = data["python_indexes"][0]
    assert isinstance(index, dict)
    packages = index["packages"]
    assert isinstance(packages, dict)
    packages["torch"] = {
        "owner_path": "pytorch/whl-next",
        "stream_group": "unknown",
    }

    with pytest.raises(ManifestError, match="unknown stream group"):
        parse_ownership_manifest(data)


def test_rejects_package_stream_group_with_exact_streams() -> None:
    data = _valid_manifest()
    index = data["python_indexes"][0]
    assert isinstance(index, dict)
    packages = index["packages"]
    assert isinstance(packages, dict)
    packages["torch"] = {
        "owner_path": "pytorch/whl-next",
        "stream_group": "all",
        "streams": ["nightly"],
    }

    with pytest.raises(ManifestError, match="must not contain both"):
        parse_ownership_manifest(data)


def test_rejects_patterns_key_in_schema_v3() -> None:
    data = _valid_manifest()
    index = data["python_indexes"][0]
    assert isinstance(index, dict)
    index["patterns"] = {"foo*": {"owner_path": "core/whl-next"}}

    with pytest.raises(ManifestError, match="unknown key"):
        parse_ownership_manifest(data)


@pytest.mark.parametrize(
    "public_base, match",
    [
        ("/rocm/whl-next/", "must not end"),
        ("/other/whl-next", "contained under /rocm"),
        ("/rocm/../whl-next", "path segment"),
        ("/rocm/whl", "must be one of '/rocm/whl-next', '/rocm/whl-next-asan'"),
    ],
)
def test_rejects_invalid_public_base(public_base: str, match: str) -> None:
    data = _valid_manifest()
    index = data["python_indexes"][0]
    assert isinstance(index, dict)
    index["public_base"] = public_base

    with pytest.raises(ManifestError, match=match):
        parse_ownership_manifest(data)


@pytest.mark.parametrize(
    "package_name, match",
    [
        ("Torch", "package name must be PEP 503 normalized"),
        ("torch_gpu", "package name must be PEP 503 normalized"),
        ("", "valid normalized Python project name"),
        ("a/b", "valid normalized Python project name"),
        ("foo bar", "valid normalized Python project name"),
        ("foo<script>", "valid normalized Python project name"),
        ('"onclick"', "valid normalized Python project name"),
        ("ünïcode", "valid normalized Python project name"),
    ],
)
def test_rejects_unnormalized_package_names(package_name: str, match: str) -> None:
    data = _valid_manifest()
    index = data["python_indexes"][0]
    assert isinstance(index, dict)
    packages = index["packages"]
    assert isinstance(packages, dict)
    packages.clear()
    packages[package_name] = {"owner_path": "pytorch/whl-next"}

    with pytest.raises(ManifestError, match=match):
        parse_ownership_manifest(data)


@pytest.mark.parametrize(
    "owner_path, match",
    [
        ("/rocm/core/whl-next", "must be relative"),
        ("core/../whl-next", "path segment"),
        ("https://example.com/rocm/core/whl-next", "URL scheme"),
        ("core//whl-next", "path segment"),
        ("core/whl next", "unsupported path segment"),
    ],
)
def test_rejects_invalid_owner_paths(owner_path: str, match: str) -> None:
    data = _valid_manifest()
    index = data["python_indexes"][0]
    assert isinstance(index, dict)
    packages = index["packages"]
    assert isinstance(packages, dict)
    packages["torch"] = {"owner_path": owner_path}

    with pytest.raises(ManifestError, match=match):
        parse_ownership_manifest(data)


def test_rejects_unknown_keys() -> None:
    data = _valid_manifest()
    data["extra"] = "unsupported"

    with pytest.raises(ManifestError, match="unknown key"):
        parse_ownership_manifest(data)


def test_rejects_duplicate_yaml_keys(tmp_path: Path) -> None:
    manifest_path = tmp_path / "ownership.yaml"
    manifest_path.write_text(
        """
schema_version: 1
python_indexes:
  - public_base: /rocm/whl-next
    packages:
      torch:
        owner_path: pytorch/whl-next
      torch:
        owner_path: core/whl-next
""".lstrip(),
        encoding="utf-8",
    )

    with pytest.raises(ManifestError, match="duplicate key 'torch'"):
        load_ownership_manifest(manifest_path)


def test_rejects_malformed_yaml(tmp_path: Path) -> None:
    manifest_path = tmp_path / "ownership.yaml"
    manifest_path.write_text("schema_version: [", encoding="utf-8")

    with pytest.raises(ManifestError, match="while parsing"):
        load_ownership_manifest(manifest_path)


def test_rejects_unhashable_yaml_key(tmp_path: Path) -> None:
    manifest_path = tmp_path / "ownership.yaml"
    manifest_path.write_text("? [schema_version]\n: 1\n", encoding="utf-8")

    with pytest.raises(ManifestError, match="unhashable key"):
        load_ownership_manifest(manifest_path)
