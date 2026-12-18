# Fingerprint validation (issue #9525)

Validation harness for TheRock artifact-fingerprint **correctness and stability**
(issue [#9525](https://github.com/ROCm/TheRock/issues/9525)), plus the
build-directory-independence work (#9060 / #10574).

Two layers:

1. **`cmake/tests/therock_fingerprint_audit_9525_test.py`** — 31 configure-time
   unit tests. No GPU, no ROCm, no compiler: just `cmake`, `ninja`, `git`. These
   exercise how `THEROCK_FPRINT` is computed (it is a *configure-time* artifact)
   and try to break it along every axis in #9525.
2. **`run_fprint_check.sh` / `run_fprint_check.ps1`** — drive a real TheRock
   configure (and, with the full-build flag, a real build) to validate the
   properties that only show up with actual sources/artifacts on a build machine.

## Quick start

```bash
# Linux — fast, no GPU needed (configure-only)
python3 -m pytest cmake/tests/therock_fingerprint_audit_9525_test.py -v
./build_tools/fprint_validation/run_fprint_check.sh /path/to/TheRock

# Linux — full build (needs the ROCm build toolchain + CMake >= 3.31)
FULL_BUILD=1 THEROCK_FAMILIES=gfx94X-dcgpu \
  ./build_tools/fprint_validation/run_fprint_check.sh /path/to/TheRock
```

```powershell
# Windows (configure-only, then full build)
python -m pytest cmake\tests\therock_fingerprint_audit_9525_test.py -v
.\build_tools\fprint_validation\run_fprint_check.ps1 -Repo C:\path\to\TheRock
.\build_tools\fprint_validation\run_fprint_check.ps1 -FullBuild -BuildRoot C:\b
```

Output lands in `TheRock/_fprint_proof/<timestamp>/` (logs + `REPORT.md`).
`-BuildRoot C:\b` on Windows uses short build paths to dodge MAX_PATH during the
amd-llvm build.

## What each level checks

| Level | Checks | Needs |
|---|---|---|
| L1 | unit tests: upstream `therock_subproject_fingerprint_test.py` + the 31-test `#9525` audit | cmake+ninja+git |
| L2 | build-directory **independence**: same sources into two build dirs ⇒ identical fingerprints | configure |
| L2b | *which* strings normalize (no `BUILD:` leak into real generated files) | configure |
| L3a | negative control: a different config (Debug) ⇒ **different** fingerprints | configure |
| L3b | full build in both dirs ⇒ fingerprints still identical; scan packaged artifacts for an embedded absolute build path | **full build** |
| L4 | fprint coverage **census**: subproject build dirs vs artifact `.fprint`s produced | configure (fuller after full build) |

## #9525 case coverage

The 31 unit tests cover the configure-time cases (stability, source edits, git
dirty-state, flags, GPU targets, paths — see the audit spreadsheet). The cases
that need a real build/environment are what this harness adds on a build machine:

| Case | What it needs | Covered by |
|---|---|---|
| N-06 no-fprint subprojects | full build | **L4 census** (this harness) |
| N-07 artifact embeds abs build path | full build | **L3b path-leak scan** (this harness) |
| N-01 reproducibility across CI runners | 2 CI runners | run L2/L3b on two runners and diff `fprints_*.txt` |
| N-02/03 build environment (container/dev machine) | 2 containers | run the harness in each image and diff |
| N-04 compiler **version** change (same path) | 2 toolchains | configure with each toolchain and diff |
| N-05 build **consumes** an untracked file | full build **+ cache reuse wired** | configure half proven by test `GIT-03`; the false-*hit* only manifests once artifact reuse is wired (Erman's `reuse_artifacts`) — not provable by a build alone today |

## Notes

- Fingerprints are written during the **top-level configure** (`build/artifacts/*.fprint`),
  so L2/L2b/L3a/L4 are meaningful without a full build. L3b additionally proves the
  produced *artifacts* don't embed the build path.
- A failed parallel full build produces a *partial* fprint set and a false
  "fingerprints differ"; the script warns if `cmake < 3.31` (amd-llvm's floor).
