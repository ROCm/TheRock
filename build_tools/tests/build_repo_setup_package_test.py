# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for build_repo_setup_package.py.

build_repo_setup_package.py lives in build_tools/packaging/linux/, which is not on the
path that conftest.py sets up (it only adds build_tools/). Add it explicitly.
Importing the module is side-effect-free thanks to its ``__main__`` guard.
"""

import json
import locale
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from unittest import mock

import pytest

_LINUX_DIR = Path(__file__).resolve().parents[1] / "packaging" / "linux"
sys.path.insert(0, str(_LINUX_DIR))

import build_repo_setup_package as brp  # noqa: E402
import compute_rocm_package_version as crpv  # noqa: E402

STABLE_BASE = "https://stable.repo.amd.com/rocm/core/packages"
RC_BASE = "https://rc.repo.amd.com/rocm/core/packages"
NIGHTLY_BASE = "https://nightly.repo.amd.com/rocm/core/packages"
DEV_BASE = "https://dev.repo.amd.com/rocm/core/packages"
# The signing key, supplied whole. It is not under the packages base, and where
# it sits differs by stream, which is why it is a separate input.
STABLE_KEY_URL = "https://stable.repo.amd.com/rocm/gpg/packages.gpg"
NIGHTLY_KEY_URL = "https://nightly.repo.amd.com/rocm/core/gpg/nightly.gpg"
NIGHTLY_SUB = "20260716-12345"


def _args(*extra: str):
    """Parse args with sensible defaults, overridable by appending flags."""
    base = [
        "--os-profile",
        "ubuntu2404",
        "--stream",
        "stable",
        "--repo-base-url",
        STABLE_BASE,
        "--gpg-key-url",
        STABLE_KEY_URL,
        "--rocm-version",
        "10.0.0",
        "--dest-dir",
        "/tmp/out",
    ]
    return brp.parse_args(base + list(extra))


def _render(template: str, context: dict) -> str:
    return brp.get_jinja_env().get_template(template).render(context)


# --- URL construction ---------------------------------------------------------
#
# Every stream is served per distro. The two shapes differ only by a build-id
# segment:
#
#   flat      <base>/<distro>/[x86_64/]
#   build_id  <base>/<distro>/<YYYYMMDD-id>/[x86_64/]
#
# These are pinned rather than derived, and the values match the published
# install instructions for stable and the live repositories for every stream.
# A URL that does not serve a repository only fails at the user's first
# metadata refresh, so a derived expectation would reproduce a builder bug
# instead of catching it.

STABLE_EXPECTED = {
    "ubuntu2404": f"{STABLE_BASE}/ubuntu2404/",
    "rhel8": f"{STABLE_BASE}/rhel8/x86_64/",
    "rhel10": f"{STABLE_BASE}/rhel10/x86_64/",
    "sles16": f"{STABLE_BASE}/sles16/x86_64/",
}

NIGHTLY_EXPECTED = {
    "ubuntu2404": f"{NIGHTLY_BASE}/ubuntu2404/{NIGHTLY_SUB}/",
    "rhel8": f"{NIGHTLY_BASE}/rhel8/{NIGHTLY_SUB}/x86_64/",
    "rhel10": f"{NIGHTLY_BASE}/rhel10/{NIGHTLY_SUB}/x86_64/",
    "sles16": f"{NIGHTLY_BASE}/sles16/{NIGHTLY_SUB}/x86_64/",
}

# rc is flat and signed, exactly like stable, and served from its own subdomain.
# Its repo *file* is amdrocm-stablerc while its subdomain stays rc -- the two
# identifiers differ on purpose (see STREAM_IDS).
RC_EXPECTED = {
    "ubuntu2404": f"{RC_BASE}/ubuntu2404/",
    "rhel8": f"{RC_BASE}/rhel8/x86_64/",
    "rhel10": f"{RC_BASE}/rhel10/x86_64/",
    "sles16": f"{RC_BASE}/sles16/x86_64/",
}


def _baseurl(profile: str, stream: str, base: str, sub: str = "") -> str:
    return brp.repo_baseurl(
        base, brp.OS_PROFILES[profile]["pkg_type"], profile, stream, sub
    )


_STREAM_BASES = {
    "stable": STABLE_BASE,
    "rc": RC_BASE,
    "nightly": NIGHTLY_BASE,
    "dev": DEV_BASE,
}


def _base_for(stream: str) -> str:
    """The repository base a stream is served from."""
    return _STREAM_BASES[stream]


def _sub_for(stream: str) -> str:
    """The build sub-folder a stream needs -- empty for a flat one."""
    return NIGHTLY_SUB if brp.stream_shape(stream) == brp._BUILD_ID else ""


# Derived from STREAMS rather than listed, so enabling a stream cannot quietly
# leave these per-stream assertions covering only the old set. A new stream also
# needs a _STREAM_BASES entry (tests using _base_for raise KeyError without one)
# and an EXPECTED_REPO_FILE_STEMS entry.
ALL_STREAMS = [(s, _sub_for(s)) for s in brp.STREAMS]


@pytest.mark.parametrize("profile,expected", sorted(STABLE_EXPECTED.items()))
def test_stable_baseurl_is_per_distro(profile, expected):
    assert _baseurl(profile, "stable", STABLE_BASE) == expected


@pytest.mark.parametrize("profile,expected", sorted(NIGHTLY_EXPECTED.items()))
def test_nightly_baseurl_is_per_distro_and_carries_the_build_id(profile, expected):
    assert _baseurl(profile, "nightly", NIGHTLY_BASE, NIGHTLY_SUB) == expected


@pytest.mark.parametrize("profile,expected", sorted(RC_EXPECTED.items()))
def test_rc_baseurl_is_per_distro(profile, expected):
    # Same flat shape as stable -- no build-id segment.
    assert _baseurl(profile, "rc", RC_BASE) == expected


def test_gpg_key_url_is_outside_the_packages_base():
    # Packages live under core/packages/, and the key is not under it: the
    # stable key sits beside core/, the nightly key under core/gpg/. So it
    # cannot be reached by appending to the base. This is the whole reason the
    # key URL is its own argument, so pin the relationship rather than trusting
    # the comment that says so.
    assert not STABLE_KEY_URL.startswith(STABLE_BASE)
    assert not NIGHTLY_KEY_URL.startswith(NIGHTLY_BASE)
    # Nor by trimming the stable base: its key is not under the parent either.
    assert not STABLE_KEY_URL.startswith(STABLE_BASE.rsplit("/", 1)[0])


def test_key_url_is_used_verbatim(monkeypatch):
    # Taking the URL whole -- rather than appending a hardcoded gpg/packages.gpg
    # to a root -- is what keeps the key's location a publisher decision. A
    # builder that still derived the tail would fetch a different URL here.
    seen = []
    monkeypatch.setattr(brp, "_fetch_signing_key", lambda url: seen.append(url) or b"k")
    monkeypatch.setattr(brp, "_extract_pinned_key", lambda key, fingerprint: key)
    args = _args()
    args.gpg_key_url = "https://example.invalid/somewhere/else/custom-key.gpg"
    brp.load_signing_key(args)
    assert seen == ["https://example.invalid/somewhere/else/custom-key.gpg"]


def test_baseurl_tolerates_trailing_slash():
    assert (
        _baseurl("ubuntu2404", "stable", STABLE_BASE + "/")
        == STABLE_EXPECTED["ubuntu2404"]
    )


def test_every_stream_is_per_distro_never_per_format():
    # Both the per-distro and the per-format (<base>/deb/, <base>/rpm/) trees are
    # served on every populated stream, so a wrong choice cannot be caught by
    # fetching one URL. Pin the per-distro shape: it is what the published
    # install instructions configure, and a stream that ever drops the
    # per-format alias would break in the field rather than in CI.
    for stream, base, sub in (
        ("stable", STABLE_BASE, ""),
        ("nightly", NIGHTLY_BASE, NIGHTLY_SUB),
    ):
        for profile in brp.OS_PROFILES:
            url = _baseurl(profile, stream, base, sub)
            assert f"/{profile}/" in url, f"{stream} must be per-distro"
            assert not url.endswith("/deb/")
            assert "/rpm/x86_64/" not in url


def test_only_the_build_id_shape_carries_a_sub_folder():
    for profile in brp.OS_PROFILES:
        assert NIGHTLY_SUB in _baseurl(profile, "nightly", NIGHTLY_BASE, NIGHTLY_SUB)
        assert NIGHTLY_SUB not in _baseurl(profile, "stable", STABLE_BASE)


def test_signed_streams():
    # Not the shape: nightly is a build_id stream and is signed, dev is not.
    assert {s for s in brp.STREAMS if brp.is_signed(s)} == {"stable", "rc", "nightly"}
    assert brp.is_signed("dev") is False
    with pytest.raises(ValueError):
        brp.is_signed("bogus")


def test_unknown_stream_is_rejected_before_it_reaches_a_url():
    with pytest.raises(ValueError):
        brp.repo_baseurl(STABLE_BASE, "deb", "ubuntu2404", "bogus", "")
    with pytest.raises(ValueError):
        brp.repo_id("bogus")


def test_a_sub_folder_mismatched_to_the_shape_is_rejected():
    # Dropping a missing sub-folder instead of raising would emit
    # <base>/<distro>/ for nightly -- identical in shape to a correct stable URL
    # and serving nothing, so the package would install and fail on first
    # refresh. parse_args blocks this today; the guard belongs here too, because
    # the flat-looking URL is only wrong once it reaches a user.
    with pytest.raises(ValueError):
        brp.repo_baseurl(NIGHTLY_BASE, "deb", "ubuntu2404", "nightly", "")
    with pytest.raises(ValueError):
        brp.repo_baseurl(STABLE_BASE, "deb", "ubuntu2404", "stable", NIGHTLY_SUB)


# --- repository reachability check --------------------------------------------


def test_repo_metadata_url_targets_the_index():
    deb = brp.repo_metadata_url(STABLE_EXPECTED["ubuntu2404"], "deb")
    assert deb == f"{STABLE_EXPECTED['ubuntu2404']}dists/{brp.DEB_SUITE}/Release"
    rpm = brp.repo_metadata_url(STABLE_EXPECTED["rhel10"], "rpm")
    assert rpm == f"{STABLE_EXPECTED['rhel10']}repodata/repomd.xml"


def test_verify_repo_url_accepts_a_served_repo(monkeypatch):
    monkeypatch.setattr(
        brp.urllib.request,
        "urlopen",
        lambda *a, **k: _FakeResponse(b"", STABLE_EXPECTED["rhel10"], status=200),
    )
    brp.verify_repo_url(STABLE_EXPECTED["rhel10"], "rpm")  # must not raise


def test_verify_repo_url_rejects_an_unserved_repo(monkeypatch):
    # A base that serves no repository 404/403s; the guard must fail the build
    # rather than ship a package that cannot refresh.
    def not_found(*a, **k):
        raise brp.urllib.error.HTTPError(
            f"{STABLE_BASE}/rpm/x86_64/", 403, "Forbidden", {}, None
        )

    monkeypatch.setattr(brp.urllib.request, "urlopen", not_found)
    monkeypatch.setattr(brp.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError):
        brp.verify_repo_url(f"{STABLE_BASE}/rpm/x86_64/", "rpm")


def test_verify_repo_url_does_not_retry_a_missing_repo(monkeypatch):
    # A wrong URL will not become right, so it must fail on the first attempt
    # rather than spending the full retry budget.
    calls = {"n": 0}

    def forbidden(*a, **k):
        calls["n"] += 1
        raise brp.urllib.error.HTTPError(
            f"{STABLE_BASE}/rpm/x86_64/", 403, "Forbidden", {}, None
        )

    monkeypatch.setattr(brp.urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(brp.time, "sleep", lambda s: pytest.fail("must not back off"))
    with pytest.raises(RuntimeError):
        brp.verify_repo_url(f"{STABLE_BASE}/rpm/x86_64/", "rpm")
    assert calls["n"] == 1


def test_verify_repo_url_does_not_retry_a_non_200_response(monkeypatch):
    # urlopen raises for the error codes, so a status that arrives here is a URL
    # that answers but serves no repository index. Retrying cannot change that,
    # so it must fail on the first attempt without sleeping.
    calls = {"n": 0}

    def created(*a, **k):
        calls["n"] += 1
        return _FakeResponse(b"", STABLE_EXPECTED["rhel10"], status=201)

    monkeypatch.setattr(brp.urllib.request, "urlopen", created)
    monkeypatch.setattr(brp.time, "sleep", lambda s: pytest.fail("must not back off"))
    with pytest.raises(RuntimeError, match="201"):
        brp.verify_repo_url(STABLE_EXPECTED["rhel10"], "rpm")
    assert calls["n"] == 1


def test_verify_repo_url_retries_rate_limiting(monkeypatch):
    calls = {"n": 0}

    def throttled(*a, **k):
        calls["n"] += 1
        if calls["n"] < 2:
            raise brp.urllib.error.HTTPError(
                STABLE_EXPECTED["rhel10"], 429, "Too Many Requests", {}, None
            )
        return _FakeResponse(b"", STABLE_EXPECTED["rhel10"], status=200)

    monkeypatch.setattr(brp.urllib.request, "urlopen", throttled)
    monkeypatch.setattr(brp.time, "sleep", lambda s: None)
    brp.verify_repo_url(STABLE_EXPECTED["rhel10"], "rpm")
    assert calls["n"] == 2


def test_verify_repo_url_retries_then_succeeds(monkeypatch):
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] < 3:
            raise brp.urllib.error.URLError("transient")
        return _FakeResponse(b"", STABLE_EXPECTED["rhel10"], status=200)

    monkeypatch.setattr(brp.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(brp.time, "sleep", lambda s: None)
    brp.verify_repo_url(STABLE_EXPECTED["rhel10"], "rpm")
    assert calls["n"] == 3


# --- reachability check wiring -------------------------------------------------
#
# A guard that is never invoked is indistinguishable from no guard, so pin the
# call from main() rather than only testing the function in isolation.


def _main_argv(tmp_path, *extra: str) -> list[str]:
    return [
        "--os-profile",
        "rhel10",
        "--stream",
        "stable",
        "--repo-base-url",
        STABLE_BASE,
        "--gpg-key-url",
        STABLE_KEY_URL,
        "--rocm-version",
        "10.0.0",
        "--dest-dir",
        str(tmp_path),
        *extra,
    ]


def test_verify_repo_url_is_off_by_default():
    assert _args().verify_repo_url is False


def test_main_verifies_the_repository_when_asked(monkeypatch, tmp_path):
    checked = []
    monkeypatch.setattr(
        brp, "verify_repo_url", lambda url, pkg_type: checked.append((url, pkg_type))
    )
    monkeypatch.setattr(brp, "build_rpm_package", lambda *a, **k: None)
    brp.main(_main_argv(tmp_path, "--verify-repo-url"))
    # The URL actually built for this profile is what gets checked.
    assert checked == [(STABLE_EXPECTED["rhel10"], "rpm")]


def test_main_skips_verification_for_nightly(monkeypatch, tmp_path):
    # CI passes the flag unconditionally; the nightly repository is published by
    # the same run, so its dated sub-folder cannot be checked at build time.
    monkeypatch.setattr(
        brp,
        "verify_repo_url",
        lambda *a: pytest.fail("nightly has nothing to verify yet"),
    )
    monkeypatch.setattr(brp, "build_rpm_package", lambda *a, **k: None)
    brp.main(
        [
            "--os-profile",
            "rhel10",
            "--stream",
            "nightly",
            "--repo-base-url",
            NIGHTLY_BASE,
            "--repo-sub-folder",
            NIGHTLY_SUB,
            "--gpg-key-url",
            NIGHTLY_KEY_URL,
            "--rocm-version",
            "10.0.0",
            "--dest-dir",
            str(tmp_path),
            "--verify-repo-url",
        ]
    )


def test_main_does_not_verify_by_default(monkeypatch, tmp_path):
    monkeypatch.setattr(
        brp,
        "verify_repo_url",
        lambda *a: pytest.fail("must not reach the network unless asked"),
    )
    monkeypatch.setattr(brp, "build_rpm_package", lambda *a, **k: None)
    brp.main(_main_argv(tmp_path))


# The other main() tests all use an rpm profile, so without this one the deb
# half of the builder dispatch is never taken and could be deleted outright
# without failing the suite.
@pytest.mark.parametrize(
    "os_profile,expected",
    [("ubuntu2404", "deb"), ("rhel10", "rpm")],
)
def test_main_dispatches_on_the_profile_package_type(
    monkeypatch, tmp_path, os_profile, expected
):
    built = []
    monkeypatch.setattr(brp, "build_deb_package", lambda *a, **k: built.append("deb"))
    monkeypatch.setattr(brp, "build_rpm_package", lambda *a, **k: built.append("rpm"))
    brp.main(
        [
            "--os-profile",
            os_profile,
            "--stream",
            "stable",
            "--repo-base-url",
            STABLE_BASE,
            "--gpg-key-url",
            STABLE_KEY_URL,
            "--rocm-version",
            "10.0.0",
            "--dest-dir",
            str(tmp_path),
        ]
    )
    assert built == [expected]


# --- error reporting ----------------------------------------------------------


def _stable_argv(dest: Path) -> list[str]:
    return [
        "--os-profile",
        "rhel10",
        "--stream",
        "stable",
        "--repo-base-url",
        STABLE_BASE,
        "--gpg-key-url",
        STABLE_KEY_URL,
        "--rocm-version",
        "10.0.0",
        "--dest-dir",
        str(dest),
    ]


@pytest.mark.parametrize(
    "error",
    [
        ValueError("fetched signing key must be exactly the pinned key"),
        RuntimeError("failed to fetch signing key: HTTP 404"),
        PermissionError(13, "Permission denied"),
        subprocess.CalledProcessError(1, ["rpmbuild"]),
    ],
    ids=lambda e: type(e).__name__,
)
def test_a_user_facing_failure_is_one_error_line(monkeypatch, tmp_path, error):
    def fail(*a, **k):
        raise error

    monkeypatch.setattr(brp, "build_rpm_package", fail)
    with pytest.raises(SystemExit) as exc:
        brp.main(_stable_argv(tmp_path))

    # sys.exit(<str>) prints the message to stderr and exits 1.
    message = str(exc.value.code)
    assert message.startswith(
        f"build_repo_setup_package.py: error: {type(error).__name__}: "
    )
    assert "\n" not in message


def test_an_unexpected_error_keeps_its_traceback(monkeypatch, tmp_path):
    def bug(*a, **k):
        raise KeyError("bug")

    monkeypatch.setattr(brp, "build_context", bug)
    with pytest.raises(KeyError):
        brp.main(_stable_argv(tmp_path))


@pytest.mark.parametrize(
    "os_profile, tool, package",
    [
        ("ubuntu2404", "dpkg-buildpackage", "dpkg-dev"),
        ("rhel10", "rpmbuild", "rpm-build (rpm on Debian or Ubuntu)"),
    ],
)
def test_a_missing_build_tool_names_the_package_to_install(
    monkeypatch, tmp_path, os_profile, tool, package
):
    monkeypatch.setattr(brp.shutil, "which", lambda name: None)
    # Checked before the key is fetched.
    monkeypatch.setattr(brp, "load_signing_key", mock.Mock(side_effect=AssertionError))
    argv = _stable_argv(tmp_path)
    argv[argv.index("rhel10")] = os_profile

    with pytest.raises(SystemExit) as exc:
        brp.main(argv)

    assert f"{tool} is required to build this package; install {package}" in str(
        exc.value.code
    )


def test_a_missing_gpg_key_file_is_a_usage_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        _args("--gpg-key-file", str(tmp_path / "missing.gpg"))

    assert exc.value.code == 2
    assert "--gpg-key-file is not a file" in capsys.readouterr().err


# --- context wiring -----------------------------------------------------------


@pytest.mark.parametrize("profile", sorted(STABLE_EXPECTED))
def test_build_context_threads_profile_and_stream(profile):
    # The baseurl depends on both the target distro and the stream, so
    # build_context must pass both through rather than defaulting either.
    args = _args(
        "--os-profile",
        profile,
        "--stream",
        "stable",
        "--repo-base-url",
        STABLE_BASE,
    )
    ctx = brp.build_context(args, brp.OS_PROFILES[profile])
    assert ctx["baseurl"] == STABLE_EXPECTED[profile]


# --- signing ------------------------------------------------------------------


def test_each_signed_stream_pins_its_own_key():
    # Literal on purpose: these are the keys users end up trusting. stable and
    # rc share the AMD ROCm key; nightly is signed with a separate one.
    rocm = "D0F004A0025A1145C7807FCD0701EAC4D5E02107"
    assert brp.SIGNING_KEY_FINGERPRINTS == {
        "stable": rocm,
        "rc": rocm,
        "nightly": "D9F214268303204E0029B8AB7515E2D780D8952B",
    }


# --- signing-key fetch hardening ----------------------------------------------


class _FakeResponse:
    """Minimal stand-in for a urlopen() result (context manager + read)."""

    def __init__(self, body: bytes, url: str, status: int = 200):
        self._body = body
        self._url = url
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def geturl(self) -> str:
        return self._url

    def getcode(self) -> int:
        return self.status

    def read(self, n: int = -1) -> bytes:
        return self._body if n < 0 else self._body[:n]


def test_require_https_accepts_https():
    brp._require_https("https://example.com/gpg/rocm.gpg", "key URL")


def test_require_https_rejects_http():
    with pytest.raises(ValueError):
        brp._require_https("http://example.com/gpg/rocm.gpg", "key URL")


def test_load_signing_key_rejects_non_https_base(monkeypatch):
    # A non-https base must fail before any network fetch is attempted.
    monkeypatch.setattr(
        brp.urllib.request,
        "urlopen",
        lambda *a, **k: pytest.fail("must not fetch over a non-https URL"),
    )
    args = _args()
    args.gpg_key_url = "http://rocm.example.com/rocm/gpg/packages.gpg"
    with pytest.raises(ValueError):
        brp.load_signing_key(args)


def test_load_signing_key_rejects_post_redirect_downgrade(monkeypatch):
    # An https URL that redirects to http must be rejected after the fetch.
    monkeypatch.setattr(
        brp.urllib.request,
        "urlopen",
        lambda *a, **k: _FakeResponse(b"KEY", "http://evil.example/gpg/rocm.gpg"),
    )
    with pytest.raises(ValueError):
        brp.load_signing_key(_args())


def test_load_signing_key_rejects_oversize_key(monkeypatch):
    big = b"A" * (brp.MAX_GPG_KEY_BYTES + 1)
    monkeypatch.setattr(
        brp.urllib.request,
        "urlopen",
        lambda *a, **k: _FakeResponse(big, f"{STABLE_BASE}/gpg/rocm.gpg"),
    )
    with pytest.raises(ValueError):
        brp.load_signing_key(_args())


def test_load_signing_key_embeds_only_the_extracted_key(monkeypatch):
    monkeypatch.setattr(
        brp.urllib.request,
        "urlopen",
        lambda *a, **k: _FakeResponse(b"ARMORED KEY", f"{STABLE_BASE}/gpg/rocm.gpg"),
    )
    # The pinned-key extraction runs gpg; the real-gpg tests below cover it.
    seen = []
    monkeypatch.setattr(
        brp,
        "_extract_pinned_key",
        lambda key, fingerprint: seen.append((key, fingerprint)) or b"PINNED KEY",
    )
    assert brp.load_signing_key(_args()) == b"PINNED KEY"
    assert seen == [(b"ARMORED KEY", brp.SIGNING_KEY_FINGERPRINTS["stable"])]


def test_load_signing_key_pins_the_streams_own_key(monkeypatch):
    # A nightly build must check the fetched key against the nightly key, not
    # the ROCm key the other signed streams use.
    monkeypatch.setattr(
        brp.urllib.request,
        "urlopen",
        lambda *a, **k: _FakeResponse(b"ARMORED KEY", NIGHTLY_KEY_URL),
    )
    seen = []
    monkeypatch.setattr(
        brp,
        "_extract_pinned_key",
        lambda key, fingerprint: seen.append(fingerprint) or b"PINNED KEY",
    )
    args = _args(
        "--stream",
        "nightly",
        "--repo-base-url",
        NIGHTLY_BASE,
        "--repo-sub-folder",
        NIGHTLY_SUB,
        "--gpg-key-url",
        NIGHTLY_KEY_URL,
    )
    brp.load_signing_key(args)
    assert seen == ["D9F214268303204E0029B8AB7515E2D780D8952B"]


def test_load_signing_key_prefers_key_file(monkeypatch, tmp_path):
    key = tmp_path / "rocm.gpg"
    key.write_bytes(b"FILE KEY")
    monkeypatch.setattr(
        brp.urllib.request,
        "urlopen",
        lambda *a, **k: pytest.fail("must not fetch when --gpg-key-file is given"),
    )
    args = _args()
    args.gpg_key_file = key
    assert brp.load_signing_key(args) == b"FILE KEY"


def test_primary_fingerprints_ignores_subkeys():
    listing = "\n".join(
        [
            "pub:-:4096:1:AAAA:1:::-:::scESC::::::23::0:",
            "fpr:::::::::" + "A" * 40 + ":",
            "uid:-::::1::X::Pinned:::::::::0:",
            "sub:-:4096:1:BBBB:1::::::s::::::23:",
            "fpr:::::::::" + "B" * 40 + ":",
            "pub:-:2048:1:CCCC:1:::-:::scESC::::::23::0:",
            "fpr:::::::::" + "C" * 40 + ":",
        ]
    )
    assert brp._primary_fingerprints(listing) == ["A" * 40, "C" * 40]


# The pinned-key check runs real gpg on real keys: mocking gpg is what let a
# key file with a second key appended pass the check unnoticed. The builder
# only runs on Linux, so these are skipped on Windows and where gpg is absent.
_GPG = shutil.which("gpg")
_needs_gpg = pytest.mark.skipif(
    _GPG is None or sys.platform == "win32",
    reason="needs gpg on a Linux host",
)


def _gpg(home: Path, *argv: str) -> bytes:
    return subprocess.run(
        [_GPG, "--homedir", str(home), "--batch", *argv],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout


@pytest.fixture(scope="module")
def signing_keys(tmp_path_factory):
    """Two throwaway armored public keys, "pinned" and "extra", by fingerprint."""
    keys = {}
    for name in ("pinned", "extra"):
        home = tmp_path_factory.mktemp(f"gpg-{name}")
        home.chmod(0o700)
        _gpg(
            home,
            "--pinentry-mode",
            "loopback",
            "--passphrase",
            "",
            "--quick-generate-key",
            f"{name} <{name}@example.invalid>",
            "ed25519",
            "sign",
            "0",
        )
        listing = _gpg(home, "--with-colons", "--list-keys").decode()
        fingerprint = brp._primary_fingerprints(listing)[0]
        keys[name] = (fingerprint, _gpg(home, "--armor", "--export"))
        # Key generation starts a gpg-agent for this homedir; stop it.
        if shutil.which("gpgconf"):
            subprocess.run(
                ["gpgconf", "--homedir", str(home), "--kill", "all"], check=False
            )
    return keys


@_needs_gpg
def test_extract_pinned_key_accepts_the_pinned_key_alone(signing_keys):
    fingerprint, armored = signing_keys["pinned"]
    out = brp._extract_pinned_key(armored, fingerprint)
    listing = subprocess.run(
        [_GPG, "--with-colons", "--show-keys"],
        input=out,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout.decode()
    assert brp._primary_fingerprints(listing) == [fingerprint]


@_needs_gpg
@pytest.mark.parametrize(
    "order",
    [("pinned", "extra"), ("extra", "pinned"), ("extra",)],
    ids=["pinned+extra", "extra+pinned", "extra"],
)
def test_extract_pinned_key_rejects_any_other_key(signing_keys, order):
    armored = b"".join(signing_keys[name][1] for name in order)
    with pytest.raises(ValueError):
        brp._extract_pinned_key(armored, signing_keys["pinned"][0])


def test_fetch_signing_key_retries_then_succeeds(monkeypatch):
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] < 3:
            raise brp.urllib.error.URLError("transient")
        return _FakeResponse(b"KEY", f"{STABLE_BASE}/gpg/rocm.gpg")

    monkeypatch.setattr(brp.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(brp.time, "sleep", lambda s: None)  # no real backoff
    assert brp._fetch_signing_key(f"{STABLE_BASE}/gpg/rocm.gpg") == b"KEY"
    assert calls["n"] == 3


def test_fetch_signing_key_gives_up_after_attempts(monkeypatch):
    def always_fail(*a, **k):
        raise brp.urllib.error.URLError("down")

    monkeypatch.setattr(brp.urllib.request, "urlopen", always_fail)
    monkeypatch.setattr(brp.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError):
        brp._fetch_signing_key(f"{STABLE_BASE}/gpg/rocm.gpg")


@pytest.mark.parametrize("code,reason", [(403, "Forbidden"), (404, "Not Found")])
def test_fetch_signing_key_does_not_retry_a_missing_key(monkeypatch, code, reason):
    # A wrong --gpg-key-url will not become right, so it must fail on the first
    # attempt, as verify_repo_url does, rather than spending the retry budget.
    calls = {"n": 0}

    def missing(*a, **k):
        calls["n"] += 1
        raise brp.urllib.error.HTTPError(
            f"{STABLE_BASE}/gpg/rocm.gpg", code, reason, {}, None
        )

    monkeypatch.setattr(brp.urllib.request, "urlopen", missing)
    monkeypatch.setattr(brp.time, "sleep", lambda s: pytest.fail("must not back off"))
    with pytest.raises(RuntimeError, match=f"HTTP {code}"):
        brp._fetch_signing_key(f"{STABLE_BASE}/gpg/rocm.gpg")
    assert calls["n"] == 1


def test_fetch_signing_key_retries_rate_limiting(monkeypatch):
    calls = {"n": 0}

    def throttled(*a, **k):
        calls["n"] += 1
        if calls["n"] < 2:
            raise brp.urllib.error.HTTPError(
                f"{STABLE_BASE}/gpg/rocm.gpg", 429, "Too Many Requests", {}, None
            )
        return _FakeResponse(b"KEY", f"{STABLE_BASE}/gpg/rocm.gpg")

    monkeypatch.setattr(brp.urllib.request, "urlopen", throttled)
    monkeypatch.setattr(brp.time, "sleep", lambda s: None)
    assert brp._fetch_signing_key(f"{STABLE_BASE}/gpg/rocm.gpg") == b"KEY"
    assert calls["n"] == 2


def test_run_gpg_reports_gpg_error_output(monkeypatch):
    # The callers capture gpg's output and CalledProcessError leaves it out of
    # its message, so without this a failed build only reports an exit status.
    def failing(argv, **kwargs):
        raise subprocess.CalledProcessError(
            2, argv, output=b"", stderr=b"gpg: no valid OpenPGP data found.\n"
        )

    monkeypatch.setattr(brp.subprocess, "run", failing)
    with pytest.raises(
        RuntimeError, match="status 2: gpg: no valid OpenPGP data found"
    ):
        brp._run_gpg(
            ["gpg", "--dearmor"], stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )


@_needs_gpg
def test_extract_pinned_key_reports_gpg_error_for_a_non_key():
    # A key URL that serves something else (an HTML error page with a 200, say)
    # must fail with real gpg's own explanation.
    with pytest.raises(RuntimeError, match="no valid OpenPGP data found"):
        brp._extract_pinned_key(b"not a key\n", "A" * 40)


# --- versioning ---------------------------------------------------------------
#
# Every stream takes --rocm-version as given. CI passes the version that
# compute_rocm_package_version.py computes for the stream's release type, which
# is also the version of the ROCm packages in that stream's repository, so the
# stream-level tests below feed it exactly that rather than a hand-typed one.

CI_ROCM_VERSION = "10.1.0"
CI_DATE = "20261013"

# The release type whose packages each stream's repository serves, and so the
# one CI computes --rocm-version for. A new stream needs an entry here.
_RELEASE_TYPES = {
    "stable": "release",
    "rc": "prerelease",
    "nightly": "nightly",
    "dev": "dev",
}
# dev rpm versions carry the commit; pinned so they don't depend on the checkout.
CI_SHA = "1f23855f"


def _ci_version(stream, pkg_type, base=CI_ROCM_VERSION, date=CI_DATE, candidate="3"):
    """Return the --rocm-version CI passes when it builds ``stream``."""
    release_type = _RELEASE_TYPES[stream]
    with (
        mock.patch.object(crpv, "get_current_date", return_value=date),
        mock.patch.object(crpv, "get_git_sha", return_value=CI_SHA),
    ):
        return crpv.compute_version(
            package_type=pkg_type,
            release_type=release_type,
            prerelease_version=candidate if release_type == "prerelease" else None,
            version_data={"rocm-version": base},
        )


def _deb(rocm="10.0.0", suffix="1", profile="ubuntu2404"):
    return brp.deb_version(rocm, suffix, profile)


def _rpm(stream, rocm="10.0.0", suffix="1", dist=".el8"):
    return brp.rpm_version_release(stream, rocm, suffix, dist)


def _ci_deb(stream, **kwargs):
    """Return the deb version CI builds for ``stream``."""
    return _deb(_ci_version(stream, "deb", **kwargs))


def _ci_rpm(stream, **kwargs):
    """Return the rpm Version-Release CI builds for ``stream``."""
    return "-".join(_rpm(stream, _ci_version(stream, "rpm", **kwargs)))


def test_ci_passes_the_version_of_the_rocm_packages():
    # The inputs the rest of this section relies on, in the shapes
    # docs/packaging/versioning.md documents. If these change, the repo package
    # follows them, and the ordering tests below say whether it still sorts the
    # way the ROCm packages do.
    assert _ci_version("stable", "deb") == "10.1.0"
    assert _ci_version("rc", "deb") == "10.1.0~pre3"
    assert _ci_version("rc", "rpm") == "10.1.0~rc3"
    assert _ci_version("nightly", "deb") == "10.1.0~20261013"
    assert _ci_version("nightly", "rpm") == "10.1.0~20261013"
    assert _ci_version("dev", "deb") == "10.1.0~dev20261013"
    assert _ci_version("dev", "rpm") == f"10.1.0~20261013g{CI_SHA}"


@pytest.mark.parametrize(
    "stream,deb,rpm",
    [
        ("stable", "10.1.0-1~ubuntu2404", "10.1.0-1.stable.el8"),
        ("rc", "10.1.0~pre3-1~ubuntu2404", "10.1.0~rc3-1.rc.el8"),
        ("nightly", "10.1.0~20261013-1~ubuntu2404", "10.1.0~20261013-1.nightly.el8"),
        (
            "dev",
            "10.1.0~dev20261013-1~ubuntu2404",
            f"10.1.0~20261013g{CI_SHA}-1.dev.el8",
        ),
    ],
)
def test_every_stream_carries_the_version_it_is_given(stream, deb, rpm):
    # No marker of its own, and nightly's build folder reaches only the URL.
    assert _ci_deb(stream) == deb
    assert _ci_rpm(stream) == rpm


def test_streams_never_share_a_package_version():
    # Installing one stream's package over another's at the same version would
    # report success and leave the old repository configured. rpm rules that out
    # by carrying the stream in its Release; deb relies on the versions CI
    # passes, which differ per release type.
    assert len({_ci_deb(s) for s in brp.STREAMS}) == len(brp.STREAMS)
    assert len({_ci_rpm(s) for s in brp.STREAMS}) == len(brp.STREAMS)


def test_rpm_release_carries_the_stream_whatever_the_version():
    assert len({_rpm(s) for s in brp.STREAMS}) == len(brp.STREAMS)


# The profile has to reach the package version, because one package is built per
# profile and their contents differ -- each embeds its own repository URL.
#
# These two tests pass explicit profile names rather than iterating OS_PROFILES,
# so they test deb_version itself and don't depend on which profiles are listed.


@pytest.mark.parametrize(
    "profile", ["ubuntu2404", "ubuntu2604", "debian12", "debian13"]
)
def test_deb_version_carries_the_os_profile(profile):
    assert _deb(profile=profile).endswith(f"~{profile}")


def test_deb_profiles_never_share_a_package_version():
    profiles = ["ubuntu2404", "ubuntu2604", "debian12", "debian13"]
    assert len({_deb(profile=p) for p in profiles}) == len(profiles)


def test_every_rpm_profile_has_a_dist_tag():
    # Asserted as presence-per-profile, not just uniqueness across whatever
    # tags happen to exist: dropping a profile's dist_tag would shrink the set
    # and leave a uniqueness check passing while reintroducing the collision.
    #
    # SUSE is the case this protects. rpm's own %{?dist} is empty there, so a
    # SUSE profile without an explicit tag gets no distro component at all, and
    # sles15 and sles16 would build different packages under one name.
    for name, profile in brp.OS_PROFILES.items():
        if profile["pkg_type"] == "rpm":
            assert profile.get("dist_tag"), f"{name} has no dist_tag"
        else:
            # deb carries the profile in the version instead (see deb_version).
            assert "dist_tag" not in profile, name


def test_rpm_profiles_never_share_a_package_version():
    tags = [p["dist_tag"] for p in brp.OS_PROFILES.values() if p["pkg_type"] == "rpm"]
    assert len(tags) == len(set(tags))
    assert len({_rpm("stable", dist=t) for t in tags}) == len(tags)


def test_version_suffix_reaches_both_package_types():
    # The build number exists so the repository configuration can be re-shipped
    # at an unchanged ROCm version. A flag that silently no-opped on one format
    # would produce a duplicate package name there.
    assert _deb(suffix="2") == "10.0.0-2~ubuntu2404"
    for stream in brp.STREAMS:
        assert _rpm(stream, suffix="2")[1] == f"2.{stream}.el8"


def test_rc_version_uses_the_stream_not_the_file_id():
    # The repo file stem is amdrocm-stablerc (see STREAM_IDS); neither version
    # may carry it.
    assert "stablerc" not in _ci_deb("rc")
    assert "stablerc" not in _ci_rpm("rc")
    assert brp.repo_id("rc") == "amdrocm-stablerc"


def test_rc_alternate_names_are_only_the_file_id():
    # The version comes from CI, so rc needs no marker of its own.
    assert brp.STREAM_IDS["rc"] == {"file_id": "stablerc"}


def test_a_tilde_bearing_rocm_version_composes():
    # CI passes versions such as 10.1.0~pre3 and 7.14.0~dev20260811. The revision
    # is appended after them, so the result carries two "~" and must still
    # parse.
    assert _deb("7.14.0~dev20260811") == "7.14.0~dev20260811-1~ubuntu2404"


# Ordering is asserted against dpkg and rpm themselves rather than a hand-rolled
# comparison: the rules for "~" and for mixed alphanumeric segments are exactly
# what a reimplementation would get wrong, and getting them wrong is what turns
# an upgrade into a silent downgrade.
_DPKG = shutil.which("dpkg")
_RPM = shutil.which("rpm")


def _deb_cmp(a: str, b: str) -> int:
    """Compare two deb versions with dpkg: -1, 0 or 1."""
    # Three-argument form. "dpkg --compare-versions a b" is a usage error, not a
    # comparison, and reports failure for every pair.
    for op, result in (("lt", -1), ("eq", 0)):
        cmd = [_DPKG, "--compare-versions", a, op, b]
        if subprocess.run(cmd, capture_output=True).returncode == 0:
            return result
    return 1


def _rpm_cmp(a: str, b: str) -> int:
    """Compare two rpm Version-Release strings with rpm: -1, 0 or 1."""
    expr = f"%{{lua: print(rpm.vercmp('{a}', '{b}'))}}"
    out = subprocess.run(
        [_RPM, "--eval", expr], capture_output=True, text=True, check=True
    )
    return int(out.stdout)


def _rpm_has_vercmp() -> bool:
    try:
        return _RPM is not None and _rpm_cmp("1", "2") == -1
    except (subprocess.CalledProcessError, ValueError):
        return False


_needs_dpkg = pytest.mark.skipif(_DPKG is None, reason="dpkg is not available")
_needs_rpm = pytest.mark.skipif(
    not _rpm_has_vercmp(), reason="rpm with rpm.vercmp is not available"
)

# Pairs of builds, each (stream, overrides for _ci_version): every two streams at
# one ROCm version, and the steps a user upgrades through. None is a tie, so
# each pair has an order to compare.
_CI_PAIRS = [
    pytest.param(("stable", {}), ("rc", {}), id="stable-rc"),
    pytest.param(("stable", {}), ("nightly", {}), id="stable-nightly"),
    pytest.param(("rc", {}), ("nightly", {}), id="rc-nightly"),
    pytest.param(("rc", {}), ("rc", {"candidate": "4"}), id="next-candidate"),
    pytest.param(("nightly", {}), ("nightly", {"date": "20261014"}), id="next-nightly"),
    pytest.param(("stable", {}), ("nightly", {"base": "10.2.0"}), id="next-release"),
    pytest.param(("dev", {}), ("dev", {"date": "20261014"}), id="next-dev"),
]


@_needs_dpkg
@pytest.mark.parametrize("a,b", _CI_PAIRS)
def test_deb_repo_setup_packages_sort_like_their_rocm_packages(a, b):
    (stream_a, over_a), (stream_b, over_b) = a, b
    rocm = _deb_cmp(
        _ci_version(stream_a, "deb", **over_a), _ci_version(stream_b, "deb", **over_b)
    )
    assert rocm != 0
    assert _deb_cmp(_ci_deb(stream_a, **over_a), _ci_deb(stream_b, **over_b)) == rocm


@_needs_rpm
@pytest.mark.parametrize("a,b", _CI_PAIRS)
def test_rpm_repo_setup_packages_sort_like_their_rocm_packages(a, b):
    (stream_a, over_a), (stream_b, over_b) = a, b
    rocm = _rpm_cmp(
        _ci_version(stream_a, "rpm", **over_a), _ci_version(stream_b, "rpm", **over_b)
    )
    assert rocm != 0
    assert _rpm_cmp(_ci_rpm(stream_a, **over_a), _ci_rpm(stream_b, **over_b)) == rocm


@_needs_dpkg
@pytest.mark.parametrize("stream", ["rc", "nightly", "dev"])
def test_deb_stable_outranks_the_other_streams_at_its_rocm_version(stream):
    assert _deb_cmp(_ci_deb(stream), _ci_deb("stable")) == -1


@_needs_rpm
@pytest.mark.parametrize("stream", ["rc", "nightly", "dev"])
def test_rpm_stable_outranks_the_other_streams_at_its_rocm_version(stream):
    assert _rpm_cmp(_ci_rpm(stream), _ci_rpm("stable")) == -1


@_needs_dpkg
@pytest.mark.parametrize(
    "lower,higher,why",
    [
        ({"suffix": "1"}, {"suffix": "2"}, "respin bump"),
        ({"rocm": "10.0.0"}, {"rocm": "10.0.1"}, "ROCm version bump"),
        ({"profile": "ubuntu2204"}, {"profile": "ubuntu2404"}, "newer Ubuntu"),
        # The reason profile names are used instead of Debian codenames: as
        # codenames this pair inverts, because "bullseye" > "bookworm"
        # alphabetically while Debian 11 < Debian 12.
        ({"profile": "debian11"}, {"profile": "debian12"}, "newer Debian"),
    ],
)
def test_deb_versions_sort_in_release_order(lower, higher, why):
    assert _deb_cmp(_deb(**lower), _deb(**higher)) == -1, why


@_needs_dpkg
def test_deb_same_day_dev_builds_sort_by_run():
    # dev publishes several builds a day at one version; CI passes the run ID as
    # the suffix, so a later run is an upgrade.
    version = _ci_version("dev", "deb")
    earlier, later = _deb(version, "43000000001"), _deb(version, "43000000002")
    assert _deb_cmp(earlier, later) == -1


# The rpm %changelog date must stay English on any build machine. strftime and
# calendar.day_abbr both follow the process locale, so the names are pinned in
# module constants; these two tests are what keep anyone from reverting to
# either of those.


def test_rpm_changelog_date_reads_the_pinned_names(monkeypatch):
    # Runs everywhere, unlike the locale test below. Swapping the constants for
    # sentinels proves the value comes from them and not from the C library: a
    # strftime-based implementation would ignore the patch and still say "Thu".
    monkeypatch.setattr(brp, "_CHANGELOG_DAY_ABBR", ("D0",) * 7)
    monkeypatch.setattr(brp, "_CHANGELOG_MONTH_ABBR", ("M0",) * 12)
    assert (
        brp.rpm_changelog_date(datetime(2026, 7, 30, tzinfo=timezone.utc))
        == "D0 M0 30 2026"
    )


def test_rpm_changelog_date_is_english_under_a_foreign_locale():
    # The real end-to-end check, but it only runs where a German locale has been
    # generated. CI has not: a stock ubuntu image carries C, C.utf8 and POSIX
    # only. Under C the pinned and strftime implementations agree, which is why
    # the sentinel test above carries the actual regression guard.
    saved = locale.setlocale(locale.LC_ALL)
    try:
        try:
            locale.setlocale(locale.LC_ALL, "de_DE.UTF-8")
        except locale.Error:
            pytest.skip("de_DE.UTF-8 not generated on this machine")
        assert (
            brp.rpm_changelog_date(datetime(2026, 7, 30, tzinfo=timezone.utc))
            == "Thu Jul 30 2026"
        )
    finally:
        locale.setlocale(locale.LC_ALL, saved)


# --- CLI validation -----------------------------------------------------------


def test_stream_rejects_unknown():
    with pytest.raises(SystemExit):
        _args("--stream", "weekly")


def test_repo_base_url_required():
    with pytest.raises(SystemExit):
        brp.parse_args(
            [
                "--os-profile",
                "ubuntu2404",
                "--stream",
                "stable",
                "--rocm-version",
                "10.0.0",
                "--dest-dir",
                "/tmp/out",
            ]
        )


def test_nightly_requires_sub_folder():
    with pytest.raises(SystemExit):
        _args("--stream", "nightly", "--repo-base-url", NIGHTLY_BASE)


def test_nightly_with_sub_folder_ok():
    args = _args(
        "--stream",
        "nightly",
        "--repo-base-url",
        NIGHTLY_BASE,
        "--repo-sub-folder",
        NIGHTLY_SUB,
    )
    assert args.repo_sub_folder == NIGHTLY_SUB


def test_sub_folder_rejected_for_non_nightly():
    with pytest.raises(SystemExit):
        _args("--repo-sub-folder", NIGHTLY_SUB)  # default stream is stable (flat)


# --- input validation ---------------------------------------------------------


@pytest.mark.parametrize(
    "bad_version",
    [
        '10.0.0"; rm -rf /; echo "',  # shell-injection payload
        "10.0.0 evil",  # whitespace
        "10.0.0$(id)",  # command substitution
        "10.0.0\ngpgcheck=0",  # embedded newline
        "10.0.0\n",  # trailing newline (regex must use \\Z, not $)
        "",  # empty
        "-10.0.0",  # must start with a digit
        # An rpm Version cannot contain a hyphen: rpm reads it as the boundary
        # between version and release. rpm_version_release() passes this value
        # straight into the spec's Version: field, so accepting one here would
        # produce a spec rpmbuild rejects. "~rc1" is the form to use instead.
        "10.0.0-rc1",
    ],
)
def test_rocm_version_rejects_bad_format(bad_version):
    with pytest.raises(SystemExit):
        _args("--rocm-version", bad_version)


@pytest.mark.parametrize("good_version", ["10.0.0", "10.0.0~rc3", "8.0.1rc1", "7.0"])
def test_rocm_version_accepts_valid(good_version):
    assert _args("--rocm-version", good_version).rocm_version == good_version


def test_version_suffix_defaults_to_one():
    assert _args().version_suffix == "1"


@pytest.mark.parametrize(
    "bad_suffix",
    [
        # deb_version joins the suffix to the upstream version with the single
        # "-" that separates a debian revision, and rpm forbids one in Release.
        "1-2",
        # deb_version appends "~<os-profile>" after the suffix. A "~" inside it
        # sorts before everything and would reorder the two parts.
        "1~x",
        "",  # empty
        "x1",  # must start with a digit
        "1 2",  # whitespace
        "1\n",  # trailing newline (regex must use \\Z, not $)
    ],
)
def test_version_suffix_rejects_bad_format(bad_suffix):
    with pytest.raises(SystemExit):
        _args("--version-suffix", bad_suffix)


@pytest.mark.parametrize("good_suffix", ["1", "2", "1.1", "10", "1+deb"])
def test_version_suffix_accepts_valid(good_suffix):
    assert _args("--version-suffix", good_suffix).version_suffix == good_suffix


@pytest.mark.parametrize(
    "bad_url",
    [
        f"{STABLE_BASE}\ngpgcheck=0",  # newline directive injection
        f"{STABLE_BASE} extra",  # whitespace
        "not a url",  # no scheme/netloc
        "ftp://example.com/repo",  # unsupported scheme
    ],
)
def test_repo_base_url_rejects_bad(bad_url):
    with pytest.raises(SystemExit):
        _args("--repo-base-url", bad_url)


# Both URLs end up in the package: the base URL in a repo file every user can
# read, and the key behind the other is trusted.
_NOT_PLAIN_HTTPS = [
    "http://stable.repo.amd.com/rocm/core/packages",  # not https
    "https://user@stable.repo.amd.com/rocm/core/packages",  # credentials
    "https://user:pass@stable.repo.amd.com/rocm/core/packages",
    "https://@stable.repo.amd.com/rocm/core/packages",  # empty user
    "https://stable.repo.amd.com/rocm/core/packages?x=1",  # query
    "https://stable.repo.amd.com/rocm/core/packages#frag",  # fragment
    "https://[::1/rocm/core/packages",  # malformed host
]


@pytest.mark.parametrize("flag", ["--repo-base-url", "--gpg-key-url"])
@pytest.mark.parametrize("url", _NOT_PLAIN_HTTPS)
def test_urls_must_be_plain_https(capsys, flag, url):
    with pytest.raises(SystemExit) as exc:
        _args(flag, url)

    assert exc.value.code == 2
    assert f"{flag} must be an https URL with no credentials, query or fragment" in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize("flag", ["--repo-base-url", "--gpg-key-url"])
@pytest.mark.parametrize(
    "url",
    [
        "https://tok3n@stable.repo.amd.com/rocm",
        "https://us3r:s3cr3t@stable.repo.amd.com/rocm",
        "https://us3r:s3c@r3t@stable.repo.amd.com/rocm",  # "@" in the password
    ],
)
def test_rejected_urls_do_not_echo_credentials(capsys, flag, url):
    with pytest.raises(SystemExit):
        _args(flag, url)

    err = capsys.readouterr().err
    assert "//***@stable.repo.amd.com/rocm" in err
    for secret in ("tok3n", "us3r", "s3cr3t", "r3t"):
        assert secret not in err


def test_repo_base_url_accepts_https():
    assert _args("--repo-base-url", STABLE_BASE).repo_base_url == STABLE_BASE


def test_gpg_key_url_accepts_https():
    assert _args("--gpg-key-url", STABLE_KEY_URL).gpg_key_url == STABLE_KEY_URL


def test_repo_sub_folder_rejects_bad_format():
    with pytest.raises(SystemExit):
        _args(
            "--stream",
            "nightly",
            "--repo-base-url",
            NIGHTLY_BASE,
            "--repo-sub-folder",
            "20260722-99\nX",  # newline in the dated sub-folder
        )


@pytest.mark.parametrize("sub", ["20260722-99-1", "20260722-run-42"])
def test_repo_sub_folder_rejects_a_second_hyphen(sub):
    # Published build folders are <YYYYMMDD>-<run id>; anything else names a
    # folder that does not exist.
    with pytest.raises(SystemExit):
        _args(
            "--stream",
            "nightly",
            "--repo-base-url",
            NIGHTLY_BASE,
            "--repo-sub-folder",
            sub,
        )


def test_rpm_release_never_contains_a_hyphen():
    # rpmbuild rejects a "-" in Release ("Illegal char '-' (0x2d)"), and
    # --version-suffix is validated against one, so every stream must produce a
    # Release it accepts.
    for stream in brp.STREAMS:
        assert "-" not in _rpm(stream)[1]
    # The dist tags must not reintroduce one.
    for profile in brp.OS_PROFILES.values():
        assert "-" not in profile.get("dist_tag", "")


def test_postinst_does_not_interpolate_version():
    # The postinst runs as root at install time; the version must not be rendered
    # into it (defense-in-depth beyond input validation).
    ctx = brp.build_context(
        _args("--rocm-version", "9.9.9"), brp.OS_PROFILES["ubuntu2404"]
    )
    out = _render("template/repo/deb/postinst.j2", ctx)
    assert "9.9.9" not in out
    assert "AMD ROCm repository configured." in out


# --- rpm .repo rendering ------------------------------------------------------


def _rpm_repo(stream: str, base: str, sub: str = "", profile: str = "rhel10") -> str:
    extra = [
        "--os-profile",
        profile,
        "--stream",
        stream,
        "--repo-base-url",
        base,
    ]
    if sub:
        extra += ["--repo-sub-folder", sub]
    args = _args(*extra)
    return _render(
        "template/repo/rpm/amdrocm.repo.j2",
        brp.build_context(args, brp.OS_PROFILES[profile]),
    )


def test_rpm_repo_signed_has_gpgcheck_and_gpgkey():
    out = _rpm_repo("stable", STABLE_BASE)
    assert "[amdrocm-stable]" in out
    assert "enabled=1" in out
    assert "gpgcheck=1" in out
    assert "gpgkey=file:///etc/pki/rpm-gpg/RPM-GPG-KEY-amdrocm" in out
    assert f"baseurl={STABLE_EXPECTED['rhel10']}" in out


def test_rpm_repo_nightly_signed_has_gpgcheck_and_gpgkey():
    out = _rpm_repo("nightly", NIGHTLY_BASE, NIGHTLY_SUB)
    assert "gpgcheck=1" in out
    assert "gpgkey=file:///etc/pki/rpm-gpg/RPM-GPG-KEY-amdrocm" in out


def test_rpm_repo_dev_unsigned_no_gpgkey():
    out = _rpm_repo("dev", DEV_BASE, NIGHTLY_SUB)
    assert "gpgcheck=0" in out
    assert "gpgkey" not in out


def test_rpm_repo_ends_with_newline():
    assert _rpm_repo("stable", STABLE_BASE).endswith("\n")


# --- deb .sources rendering ---------------------------------------------------


def _deb_sources(stream: str, base: str, sub: str = "") -> str:
    extra = [
        "--os-profile",
        "ubuntu2404",
        "--stream",
        stream,
        "--repo-base-url",
        base,
    ]
    if sub:
        extra += ["--repo-sub-folder", sub]
    args = _args(*extra)
    return _render(
        "template/repo/deb/amdrocm.sources.j2",
        brp.build_context(args, brp.OS_PROFILES["ubuntu2404"]),
    )


def test_deb_sources_signed_fields():
    out = _deb_sources("stable", STABLE_BASE)
    assert "X-Repo-Id: amdrocm-stable" in out
    assert "Types: deb" in out
    assert f"URIs: {STABLE_EXPECTED['ubuntu2404']}" in out
    # Suites is literal in the template; it must equal DEB_SUITE, the suite
    # verify_repo_url fetches, or the checked index is not the one apt reads.
    assert f"Suites: {brp.DEB_SUITE}" in out
    assert "Suites: stable" in out
    assert "Components: main" in out
    assert "Architectures: amd64" in out
    assert f"Signed-By: {brp.DEB_KEYRING_PATH}" in out
    # Pinned literally as well, so the package-specific keyring name cannot
    # drift back to a generic one.
    assert "Signed-By: /usr/share/keyrings/amdrocm.gpg" in out
    assert "Trusted:" not in out


def test_deb_sources_nightly_signed():
    out = _deb_sources("nightly", NIGHTLY_BASE, NIGHTLY_SUB)
    assert "Signed-By: /usr/share/keyrings/amdrocm.gpg" in out
    assert "Trusted:" not in out


def test_deb_sources_dev_trusted_not_signed():
    out = _deb_sources("dev", DEV_BASE, NIGHTLY_SUB)
    assert "Trusted: yes" in out
    assert "Signed-By:" not in out


# --- rpm spec rendering -------------------------------------------------------


def _spec(stream: str, base: str, sub: str = "", os_profile: str = "rhel10") -> str:
    extra = [
        "--os-profile",
        os_profile,
        "--stream",
        stream,
        "--repo-base-url",
        base,
    ]
    if sub:
        extra += ["--repo-sub-folder", sub]
    args = _args(*extra)
    ctx = brp.build_context(args, brp.OS_PROFILES[os_profile])
    version, release = brp.rpm_version_release(
        stream, args.rocm_version, args.version_suffix, ctx["dist_tag"]
    )
    return _render(
        f"template/repo/rpm/{brp.PACKAGE_NAME}.spec.j2",
        {
            **ctx,
            "version": version,
            "release": release,
            "changelog_date": "Mon Jul 20 2026",
        },
    )


def test_spec_name_and_repo_install():
    out = _spec("stable", STABLE_BASE)
    assert "Name: amd-repo-setup" in out
    assert "Version: 10.0.0" in out
    assert "/etc/yum.repos.d/amdrocm-stable.repo" in out


@pytest.mark.parametrize(
    "stream,sub,expected",
    [
        ("stable", "", "Release: 1.stable.el10"),
        ("nightly", NIGHTLY_SUB, "Release: 1.nightly.el10"),
    ],
)
def test_spec_release_line_is_exact(stream, sub, expected):
    # Asserted as the whole rendered line, not a substring. rpm_version_release
    # already appends the dist tag, so a template that appended it again would
    # still contain ".el10" and pass a substring check while emitting
    # "1.stable.el10.el10" -- which is what a build actually produced before
    # this test existed.
    base = _base_for(stream)
    lines = _spec(stream, base, sub).splitlines()
    assert expected in lines, [line for line in lines if line.startswith("Release:")]


def test_spec_signed_installs_key_dev_does_not():
    for signed in (
        _spec("stable", STABLE_BASE),
        _spec("nightly", NIGHTLY_BASE, NIGHTLY_SUB),
    ):
        assert "/etc/pki/rpm-gpg/RPM-GPG-KEY-amdrocm" in signed
    unsigned = _spec("dev", DEV_BASE, NIGHTLY_SUB)
    assert "RPM-GPG-KEY-amdrocm" not in unsigned


@pytest.mark.parametrize(
    "stream,sub",
    ALL_STREAMS,
)
def test_spec_conflicts_with_the_legacy_installer_on_every_stream(stream, sub):
    # amdgpu-install ships its own enabled ROCm repository, so the two packages
    # must not be co-installed. Their repo files are named differently from
    # ours, so nothing stops rpm accepting both -- this declaration is the only
    # thing that makes the overlap visible. Asserted on every stream
    # because that package configures a ROCm repository whichever stream we
    # point at.
    base = _base_for(stream)
    assert f"Conflicts: {brp.LEGACY_INSTALLER_PACKAGE}" in _spec(stream, base, sub)


@pytest.mark.parametrize("os_profile", ["rhel10", "azl3"])
@pytest.mark.parametrize(
    "stream,sub",
    ALL_STREAMS,
)
def test_spec_install_scriptlet_only_prints(stream, sub, os_profile):
    # The package ships the key as a file and points gpgkey= at it; it must not
    # try to import it into the rpm keyring from a scriptlet.
    #
    # This looks like an easy improvement -- zypper otherwise stops to ask
    # before its first refresh, and --non-interactive answers "reject", so the
    # repository is skipped and nothing installs. It does not work: rpm holds
    # the database lock for the whole transaction, so "rpm --import" fails with
    # "can't create transaction lock" from %post and from %posttrans alike,
    # and the failure is only a scriptlet warning, so the package still
    # installs looking healthy.
    #
    # The supported answer is the package manager's own flag -- "dnf -y" or
    # "zypper --gpg-auto-import-keys" -- which is what the published ROCm
    # install instructions use. See docs/packaging/rocm_repo_setup.md.
    #
    # The scriptlet exists to print the same greeting the deb postinst does, so
    # this asserts on its contents rather than on its absence. An empty-scriptlet
    # check would have been the stronger guard while there was no scriptlet at
    # all; now that one exists, the trap is someone extending it.
    base = _base_for(stream)
    out = _spec(stream, base, sub, os_profile)

    def _statements(text: str) -> list[str]:
        """Non-comment, non-blank lines -- what the spec actually executes."""
        return [
            line.strip()
            for line in text.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]

    # Across the whole spec, so a scriptlet added later -- %pre, %posttrans --
    # is covered too, not just the %post below. Comments are excluded because
    # the spec documents this hazard by name, and so is a plain message telling
    # the user to run it (the azl3 hint), which executes nothing.
    message = re.compile(r'echo "[^"`$;&|]*"\Z')
    assert not [
        s for s in _statements(out) if "rpm --import" in s and not message.match(s)
    ]

    body = out.split("\n%post\n", 1)[1].split("\n%files", 1)[0]
    statements = _statements(body)
    assert statements, "expected the %post scriptlet to print something"
    # Messages only: nothing that could reach the rpm database or the network.
    assert all(s.startswith("echo ") for s in statements), statements


@pytest.mark.parametrize(
    "os_profile", ["rhel8", "rhel9", "rhel10", "sles15", "sles16", "azl3"]
)
@pytest.mark.parametrize("stream,sub", ALL_STREAMS)
def test_spec_tells_azl3_users_to_import_the_key_on_signed_streams(
    stream, sub, os_profile
):
    # tdnf checks a package's signature before importing the gpgkey= key, so
    # the first ROCm package install from a signed stream fails. dnf and zypper
    # import first.
    out = _spec(stream, _base_for(stream), sub, os_profile)
    hint = (
        'echo "Before installing ROCm packages, run '
        "'sudo rpm --import /etc/pki/rpm-gpg/RPM-GPG-KEY-amdrocm'.\""
    )
    expected = os_profile == "azl3" and brp.is_signed(stream)
    assert (hint in out.splitlines()) is expected


def test_spec_files_sets_root_ownership_before_listing_anything():
    # %defattr only governs the entries that follow it, so position is the point
    # and a bare "is it present" assertion would not catch a misplaced one.
    out = _spec("stable", STABLE_BASE)
    body = out.split("%files", 1)[1].split("%changelog", 1)[0]
    entries = [ln.strip() for ln in body.splitlines() if ln.strip()]
    assert entries[0] == "%defattr(-, root, root, -)"
    assert any(ln.startswith("%config(noreplace)") for ln in entries[1:])


# --- deb control / install rendering ------------------------------------------


def test_control_has_no_key_runtime_deps():
    args = _args()
    ctx = brp.build_context(args, brp.OS_PROFILES["ubuntu2404"])
    out = _render("template/repo/deb/control.j2", ctx)
    assert "Package: amd-repo-setup" in out
    assert "gnupg" not in out
    assert "wget" not in out


@pytest.mark.parametrize("stream", sorted(brp.STREAMS))
def test_control_conflicts_with_the_legacy_installer_on_every_stream(stream):
    # Conflicts only, not Conflicts + Breaks. Conflicts is the stronger field --
    # it blocks unpacking, where Breaks only blocks configuration -- and adding
    # Breaks alongside it changes nothing: dpkg and apt behave identically with
    # either field alone or both. Breaks would also imply some
    # version of amdgpu-install exists that is not affected, which is not the
    # case. Declared for every stream, since that package configures a
    # ROCm repository regardless of which stream this one points at.
    extra = ["--stream", stream]
    if brp.stream_shape(stream) == brp._BUILD_ID:
        base, sub = _base_for(stream), _sub_for(stream)
        extra += ["--repo-base-url", base, "--repo-sub-folder", sub]
    ctx = brp.build_context(_args(*extra), brp.OS_PROFILES["ubuntu2404"])
    out = _render("template/repo/deb/control.j2", ctx)
    assert f"Conflicts: {brp.LEGACY_INSTALLER_PACKAGE}" in out
    assert "Breaks:" not in out
    # The field belongs to the binary package, not the source stanza; a
    # Conflicts above the "Package:" line would silently do nothing.
    binary_stanza = out.split("Package: ", 1)[1]
    assert "Conflicts:" in binary_stanza


def test_postinst_warns_only_when_the_legacy_installer_is_unpurged():
    # apt resolves the Conflicts by removing amdgpu-install, whose repo file
    # and priority pin are conffiles and survive. The probe keys on that exact
    # dpkg state rather than scanning apt's configuration: a scan cannot tell
    # a leftover ROCm repository from the AMDGPU driver repository the same
    # vendor ships, and would tell the user to remove one they still need.
    out = _render(
        "template/repo/deb/postinst.j2",
        brp.build_context(_args(), brp.OS_PROFILES["ubuntu2404"]),
    )
    assert f"dpkg-query -W -f='${{Status}}' {brp.LEGACY_INSTALLER_PACKAGE}" in out
    assert "deinstall ok config-files" in out
    assert f"apt purge {brp.LEGACY_INSTALLER_PACKAGE}" in out
    # The probe must not name individual apt configuration files, which is
    # what made the previous wording point at the driver repository.
    assert "/etc/apt/sources.list.d" not in out
    assert "/etc/apt/preferences.d" not in out


def test_postinst_cannot_fail_the_install():
    # postinst runs under "set -e" and before #DEBHELPER#, so any command that
    # can report non-zero would abort the package install. dpkg-query exits
    # non-zero for an unknown package, which is the ordinary case on a system
    # that never had the legacy installer, so it must be guarded.
    out = _render(
        "template/repo/deb/postinst.j2",
        brp.build_context(_args(), brp.OS_PROFILES["ubuntu2404"]),
    )
    assert "set -e" in out
    assert "dpkg-query" in out, "expected the legacy-installer probe"
    # The guard may sit on a continuation line, so check the whole command.
    probe = out.split("legacy_state=$(", 1)[1].split(")", 1)[0]
    assert "|| true" in probe


def test_rules_forces_root_ownership_in_the_archive():
    # The archive is root:root either way (fakeroot without Rules-Requires-Root;
    # dh_builddeb adds the flag itself with "Rules-Requires-Root: no"). The
    # override states it explicitly to match template/debian_rules.j2.
    out = _render(
        "template/repo/deb/rules.j2",
        brp.build_context(_args(), brp.OS_PROFILES["ubuntu2404"]),
    )
    assert "override_dh_builddeb:" in out
    assert "--root-owner-group" in out
    # The flag has to reach dpkg-deb itself, past the "--" separator, or
    # dh_builddeb treats it as one of its own options and fails.
    assert "dh_builddeb -- -Zxz --root-owner-group" in out


def test_install_maps_keyring_only_when_signed():
    signed = brp.build_context(_args(), brp.OS_PROFILES["ubuntu2404"])
    out_signed = _render("template/repo/deb/install.j2", signed)
    assert "amdrocm-stable.sources /etc/apt/sources.list.d/" in out_signed
    assert "amdrocm.gpg /usr/share/keyrings/" in out_signed
    # The mapped destination must be exactly where Signed-By points, or apt
    # silently treats the repository as unsigned. PurePosixPath, not Path: on
    # Windows the local flavour would give both sides "\usr\share\keyrings" and
    # this would agree with a rendered value that apt could never use.
    keyring = PurePosixPath(brp.DEB_KEYRING_PATH)
    assert f"{keyring.name} {keyring.parent}/" in out_signed

    # nightly is a per-build stream and signed, so it maps the keyring too.
    args_n = _args(
        "--stream",
        "nightly",
        "--repo-base-url",
        NIGHTLY_BASE,
        "--repo-sub-folder",
        NIGHTLY_SUB,
    )
    out_nightly = _render(
        "template/repo/deb/install.j2",
        brp.build_context(args_n, brp.OS_PROFILES["ubuntu2404"]),
    )
    assert f"{keyring.name} {keyring.parent}/" in out_nightly

    args_d = _args(
        "--stream",
        "dev",
        "--repo-base-url",
        DEV_BASE,
        "--repo-sub-folder",
        NIGHTLY_SUB,
    )
    out_dev = _render(
        "template/repo/deb/install.j2",
        brp.build_context(args_d, brp.OS_PROFILES["ubuntu2404"]),
    )
    # No keyring file or directory is mapped for an unsigned stream.
    assert "amdrocm.gpg" not in out_dev
    assert "/usr/share/keyrings/" not in out_dev


# --- list-profiles --------------------------------------------------------


def test_list_profiles_rpm():
    assert brp.list_profiles("rpm") == [
        "rhel8",
        "rhel10",
        "sles16",
        "rhel9",
        "sles15",
        "azl3",
    ]


def test_list_profiles_deb():
    assert brp.list_profiles("deb") == [
        "ubuntu2404",
        "ubuntu2204",
        "ubuntu2604",
        "debian12",
        "debian13",
    ]


def test_list_profiles_cli_emits_json(capsys):
    brp.run_list_profiles(["--pkg-type", "rpm"])
    out = capsys.readouterr().out
    assert json.loads(out) == ["rhel8", "rhel10", "sles16", "rhel9", "sles15", "azl3"]


def test_list_profiles_cli_rejects_invalid_pkg_type(capsys):
    with pytest.raises(SystemExit):
        brp.run_list_profiles(["--pkg-type", "foo"])


def test_main_dispatches_list_profiles(capsys):
    brp.main(["list-profiles", "--pkg-type", "deb"])
    out = capsys.readouterr().out
    assert json.loads(out) == [
        "ubuntu2404",
        "ubuntu2204",
        "ubuntu2604",
        "debian12",
        "debian13",
    ]


# --- dest-dir normalization -----------------------------------------------


def test_relative_dest_dir_is_resolved_to_absolute():
    # Normalized at parse time, so the printed package paths are absolute.
    args = brp.parse_args(
        [
            "--os-profile",
            "rhel10",
            "--stream",
            "stable",
            "--repo-base-url",
            STABLE_BASE,
            "--gpg-key-url",
            STABLE_KEY_URL,
            "--rocm-version",
            "10.0.0",
            "--dest-dir",
            "relout",
        ]
    )
    assert args.dest_dir.is_absolute()
    assert args.dest_dir.name == "relout"


def test_absolute_dest_dir_stays_absolute():
    args = _args("--dest-dir", "/tmp/somewhere")
    assert args.dest_dir.is_absolute()
    assert args.dest_dir.name == "somewhere"


# --- build directory ----------------------------------------------------------
#
# The build runs in a private scratch directory; only the finished package is
# moved into --dest-dir. The package tools are faked: each writes a package
# where the real one would. The dev stream is unsigned, so no gpg is needed and
# these also run on Windows.


def _dev_argv(os_profile: str, dest: str) -> list[str]:
    return [
        "--os-profile",
        os_profile,
        "--stream",
        "dev",
        "--repo-base-url",
        DEV_BASE,
        "--repo-sub-folder",
        NIGHTLY_SUB,
        "--rocm-version",
        "10.0.0",
        "--dest-dir",
        dest,
    ]


def _fake_package_tools(monkeypatch, *, fail: bool = False) -> list[Path]:
    """Fake rpmbuild and dpkg-buildpackage; return the scratch dirs they used.

    The real tools are not on every test host (Windows CI has neither), so the
    fakes write a package where each tool would.
    """
    scratch_dirs = []

    def run(argv, cwd=None, **kwargs):
        if argv[0] == "rpmbuild":
            topdir = Path(argv[argv.index("--define") + 1].split(" ", 1)[1])
            scratch_dirs.append(topdir)
            out = topdir / "RPMS" / "noarch" / "amd-repo-setup-1.noarch.rpm"
        else:
            scratch_dirs.append(Path(cwd).parent)
            out = Path(cwd).parent / "amd-repo-setup_1_all.deb"
            (Path(cwd).parent / "amd-repo-setup_1_amd64.buildinfo").write_text("x")
        if fail:
            raise subprocess.CalledProcessError(2, argv)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"package")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(brp.subprocess, "run", run)
    monkeypatch.setattr(brp.shutil, "which", lambda name: f"/usr/bin/{name}")
    return scratch_dirs


def _tree(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file()
    }


@pytest.mark.parametrize(
    "os_profile, package",
    [
        ("ubuntu2404", "amd-repo-setup_1_all.deb"),
        ("rhel10", "amd-repo-setup-1.noarch.rpm"),
    ],
)
def test_only_the_package_lands_in_dest_dir(monkeypatch, tmp_path, os_profile, package):
    # Earlier versions built under <dest>/deb and <dest>/rpm, then deleted those
    # folders and moved any .deb found there into <dest>.
    dest = tmp_path / "out"
    for name in ("deb/other.deb", "deb/notes.txt", "rpm/other.rpm", "keep.txt"):
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        (dest / name).write_bytes(name.encode())
    before = _tree(dest)
    scratch_dirs = _fake_package_tools(monkeypatch)

    brp.main(_dev_argv(os_profile, str(dest)))

    assert _tree(dest) == {**before, package: b"package"}
    assert scratch_dirs and not any(d.exists() for d in scratch_dirs)
    assert not any(dest in d.parents for d in scratch_dirs)


@pytest.mark.parametrize("os_profile", ["ubuntu2404", "rhel10"])
def test_a_failed_build_leaves_nothing_behind(monkeypatch, tmp_path, os_profile):
    dest = tmp_path / "out"
    scratch_dirs = _fake_package_tools(monkeypatch, fail=True)

    with pytest.raises(SystemExit):
        brp.main(_dev_argv(os_profile, str(dest)))

    assert _tree(dest) == {}
    assert scratch_dirs and not any(d.exists() for d in scratch_dirs)


def test_a_relative_dest_dir_receives_the_package(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _fake_package_tools(monkeypatch)

    brp.main(_dev_argv("rhel10", "relout"))

    assert _tree(tmp_path / "relout") == {"amd-repo-setup-1.noarch.rpm": b"package"}


# --- installed-file naming ----------------------------------------------------
#
# The repo file's stem and its rpm section id both come from repo_id(), so the
# stream name reaches disk through a single value. Two streams' packages can be
# installed in turn, and if they wrote the same filename the second would
# silently replace the first's configuration.


# The expected repo-file stem for every stream this builds (see STREAM_IDS in
# the builder). Written out rather than derived, because deriving it from the
# stream name would reproduce a mapping bug instead of catching it -- and rc is
# exactly the case where the two differ: RFC0012 names its tier package
# amdrocm-repo-stablerc, so the stem is "stablerc" while the subdomain is "rc".
EXPECTED_REPO_FILE_STEMS = {
    "stable": "amdrocm-stable",
    "rc": "amdrocm-stablerc",
    "nightly": "amdrocm-nightly",
    "dev": "amdrocm-dev",
}


@pytest.mark.parametrize("stream", sorted(brp.STREAMS))
def test_installed_filename_matches_the_expected_stem(stream):
    # The eventual split into per-tier packages is only cheap if the installed
    # file stems are already right, so these are asserted literally, not derived.
    assert stream in EXPECTED_REPO_FILE_STEMS, f"no stem recorded for {stream!r}"
    assert brp.repo_id(stream) == EXPECTED_REPO_FILE_STEMS[stream]


def test_no_two_streams_share_an_installed_filename():
    ids = {brp.repo_id(s) for s in brp.STREAMS}
    assert len(ids) == len(brp.STREAMS)


@pytest.mark.parametrize("stream,sub", ALL_STREAMS)
def test_rpm_section_id_matches_the_repo_file_stem(stream, sub):
    # Assert the whole header, not a substring: "[amdrocm-stable]" contains
    # "amdrocm", so a containment check would pass on the unscoped id and prove
    # nothing. Same trap as the amdrocm.gpg / rocm.gpg keyring rename.
    base = _base_for(stream)
    out = _rpm_repo(stream, base, sub)
    assert f"[{brp.repo_id(stream)}]" in out
    assert "[amdrocm]\n" not in out


def test_deb_install_maps_the_stream_scoped_sources_file():
    # debian/install maps the staged file to /etc/apt/sources.list.d, so the
    # stem here is the name that lands on the user's disk.
    args = _args()
    ctx = brp.build_context(args, brp.OS_PROFILES["ubuntu2404"])
    out = _render("template/repo/deb/install.j2", ctx)
    assert out.startswith("amdrocm-stable.sources /etc/apt/sources.list.d/")


# --- parity with the published install instructions ---------------------------
#
# These stanzas are copied verbatim from the ROCm 10.0.0 installation
# instructions (ROCm/rocm-docs, docs/install/include/200-install.rst at
# 44d9ab17), which are what users are told to run. They are the closest thing
# to an external oracle available here: a golden file we wrote ourselves only
# proves the renderer is self-consistent, whereas these prove it agrees with the
# configuration AMD actually publishes for the same repositories.
#
# Vendored rather than read from that repository, which is not a dependency of
# TheRock. Refresh them by hand when the documented configuration changes -- a
# mismatch here is the signal that it did.

DOCUMENTED_DEB_UBUNTU2404 = """\
X-Repo-Id: amdrocm-stable
Types: deb
URIs: https://stable.repo.amd.com/rocm/core/packages/ubuntu2404/
Suites: stable
Components: main
Architectures: amd64
Signed-By: /etc/apt/keyrings/amdrocm.gpg
Enabled: yes
"""

# The documented rpm stanzas differ only by the distro slug, so one template
# covers all three rpm profiles we build.
DOCUMENTED_RPM = """\
[amdrocm-stable]
name=ROCm 10.0.0
baseurl=https://stable.repo.amd.com/rocm/core/packages/{slug}/x86_64
enabled=1
gpgcheck=1
gpgkey=https://stable.repo.amd.com/rocm/gpg/packages.gpg
"""

# Fields where a package must diverge from an inline setup script, each with the
# reason. Anything NOT listed here has to match, and a new entry is a decision
# that belongs in the PR description rather than a quiet edit to this table.
#
#   Signed-By   the documented steps download the key to /etc/apt/keyrings,
#               the location for locally managed keys; the package owns its
#               keyring, so it ships it under /usr/share/keyrings.
#   gpgkey      the package ships the key, so it references it locally with
#               file:// rather than refetching it over the network at install.
#   baseurl     trailing slash; both forms resolve, cosmetic only.
#   name        the documented stanza bakes in the version ("ROCm 10.0.0")
#               because it is written per release. This package configures a
#               rolling repo that serves every retained version, so a version
#               in the display name would be wrong once the next one ships.
DEVIATIONS = {"Signed-By", "gpgkey", "baseurl", "name"}


def _fields(text: str, sep: str) -> dict:
    out = {}
    for line in text.strip().splitlines():
        if sep in line and not line.startswith("["):
            k, _, v = line.partition(sep)
            out[k.strip()] = v.strip()
    return out


def test_deb_sources_match_the_published_install_instructions():
    ours = _fields(_deb_sources("stable", STABLE_BASE), ":")
    theirs = _fields(DOCUMENTED_DEB_UBUNTU2404, ":")
    assert set(ours) == set(theirs), "field set diverged from the published config"
    for key in theirs:
        if key in DEVIATIONS:
            continue
        assert ours[key] == theirs[key], f"{key} diverged from the published config"


def test_deb_deviations_are_the_expected_ones():
    # Assert the deviations too, so a silent change to one shows up here rather
    # than being waved through by the skip list above.
    ours = _fields(_deb_sources("stable", STABLE_BASE), ":")
    assert ours["Signed-By"] == "/usr/share/keyrings/amdrocm.gpg"


def test_rpm_name_is_not_version_pinned():
    # The repo serves every retained version, so its display name must not name
    # one. Guards the "name" deviation above against being quietly reverted to
    # match the documented stanza.
    ours = _fields(_rpm_repo("stable", STABLE_BASE), "=")
    assert ours["name"] == brp.REPO_NAME
    assert "10.0.0" not in ours["name"]


@pytest.mark.parametrize(
    "stream,base,sub,expected",
    [
        ("stable", STABLE_BASE, "", "AMD ROCm"),
        ("rc", RC_BASE, "", "AMD ROCm"),
        ("nightly", NIGHTLY_BASE, NIGHTLY_SUB, "AMD ROCm 10.3.0~20261127-45914248706"),
        ("dev", DEV_BASE, NIGHTLY_SUB, "AMD ROCm 10.3.0~20261127-45914248706"),
    ],
)
def test_rpm_name_names_the_build_only_for_one_build_streams(
    stream, base, sub, expected
):
    # A nightly or dev repo is one build, so its name says which one; stable and
    # rc serve every retained version and keep the plain name.
    extra = ["--os-profile", "rhel10", "--stream", stream, "--repo-base-url", base]
    extra += ["--rocm-version", "10.3.0~20261127", "--version-suffix", "45914248706"]
    if sub:
        extra += ["--repo-sub-folder", sub]
    args = _args(*extra)
    out = _render(
        "template/repo/rpm/amdrocm.repo.j2",
        brp.build_context(args, brp.OS_PROFILES["rhel10"]),
    )
    assert _fields(out, "=")["name"] == expected


@pytest.mark.parametrize("profile", ["rhel8", "rhel10", "sles16"])
def test_rpm_repo_matches_the_published_install_instructions(profile):
    ours = _fields(_rpm_repo("stable", STABLE_BASE, profile=profile), "=")
    theirs = _fields(DOCUMENTED_RPM.format(slug=profile), "=")
    assert set(ours) == set(theirs), "field set diverged from the published config"
    for key in theirs:
        if key in DEVIATIONS:
            continue
        assert ours[key] == theirs[key], f"{key} diverged from the published config"
    # baseurl differs only by the trailing slash.
    assert ours["baseurl"].rstrip("/") == theirs["baseurl"].rstrip("/")
    # gpgkey is local because the package ships the key.
    assert ours["gpgkey"] == f"file://{brp.RPM_GPG_KEY_PATH}"


@pytest.mark.parametrize(
    "profile,expected_dir",
    [
        ("rhel8", "/etc/yum.repos.d"),
        ("rhel10", "/etc/yum.repos.d"),
        ("sles16", "/etc/zypp/repos.d"),
    ],
)
def test_rpm_repo_dir_matches_the_published_install_instructions(profile, expected_dir):
    # The documented steps write SLES to /etc/zypp/repos.d and the RHEL family
    # to /etc/yum.repos.d. Easy to get wrong and invisible until install time.
    assert brp.OS_PROFILES[profile]["rpm_repo_dir"] == expected_dir
