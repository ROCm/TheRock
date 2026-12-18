#!/usr/bin/env bash
# =============================================================================
# Fingerprint validation (#9525 correctness/stability + #9060/#10574 build-dir): Linux
# v2: CONFIGURE-ONLY by default (fingerprints are a configure-time artifact, so
#     no full build is needed - this matches erman's original validation).
#     Set FULL_BUILD=1 to also build and run the artifact reproducibility scan
#     (needs a working build env: CMake >= 3.31, etc.).
#
#   Usage:   ./run_fprint_check.sh [/path/to/TheRock]
#   Scope:   THEROCK_FAMILIES=gfx94X-dcgpu \
#            SCOPE_ARGS="-DTHEROCK_ENABLE_ALL=OFF -DTHEROCK_ENABLE_CORE=ON" \
#            ./run_fprint_check.sh
#   Full:    FULL_BUILD=1 ./run_fprint_check.sh
#
# Output under ./_fprint_proof/<timestamp>/ (logs + REPORT.md).
# =============================================================================
set -uo pipefail

REPO="${1:-$PWD}"; REPO="$(cd "$REPO" && pwd)"
FAMILIES="${THEROCK_FAMILIES:-gfx94X-dcgpu}"
SCOPE_ARGS="${SCOPE_ARGS:--DTHEROCK_ENABLE_ALL=OFF -DTHEROCK_ENABLE_CORE=ON}"
FULL_BUILD="${FULL_BUILD:-0}"
JOBS="${JOBS:-$(nproc)}"

TS="$(date +%Y%m%d-%H%M%S)"
OUT="$REPO/_fprint_proof/$TS"
BA="$OUT/build-a"; BB="$OUT/build-b"; BD="$OUT/build-debug"
REPORT="$OUT/REPORT.md"; mkdir -p "$OUT"

PASS=(); FAIL=(); WARN=()
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
ok(){ PASS+=("$1"); log "PASS: $1"; }
bad(){ FAIL+=("$1"); log "FAIL: $1"; }
warn(){ WARN+=("$1"); log "WARN: $1"; }

cd "$REPO"
log "repo=$REPO  families=$FAMILIES  scope=$SCOPE_ARGS  FULL_BUILD=$FULL_BUILD  jobs=$JOBS"
log "HEAD=$(git rev-parse --short HEAD)  branch=$(git rev-parse --abbrev-ref HEAD)"

# --- preflight: PR applied + cmake version ----------------------------------
if ! grep -q "THEROCK_FPRINT" cmake/therock_subproject.cmake; then
  bad "THEROCK_FPRINT machinery not found in cmake/therock_subproject.cmake; aborting"
  printf '# proof\n\nABORTED: THEROCK_FPRINT not found.\n' > "$REPORT"; exit 1
fi
if grep -q "_therock_subproject_fprint_paths" cmake/therock_subproject.cmake; then
  NORMALIZE=1; ok "build-dir normalization present (#10574-style helpers) - L2 independence is expected to hold"
else
  NORMALIZE=0; warn "build-dir normalization NOT present (#10574 not applied) - L2 fingerprints will differ across build dirs BY DESIGN; apply #10574 (or point this script at a checkout that has it) to validate independence"
fi
CMVER="$(cmake --version 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+')"
log "cmake on PATH: ${CMVER:-unknown} ($(command -v cmake))"
if [ "$FULL_BUILD" = "1" ]; then
  # 3.31 is amd-llvm's floor; warn (don't abort) so configure data is still produced.
  if printf '%s\n3.31.0\n' "$CMVER" | sort -V -C 2>/dev/null; then
    warn "cmake $CMVER < 3.31.0 — FULL_BUILD will fail at amd-llvm; run: pip install -U 'cmake>=3.31'"
  fi
fi

configure_only(){  # <dir> <extra args...>
  local dir="$1"; shift
  log "configure $dir"
  cmake -B "$dir" -S "$REPO" -GNinja \
    -DCMAKE_BUILD_TYPE=Release -DTHEROCK_AMDGPU_FAMILIES="$FAMILIES" \
    -DTHEROCK_VERBOSE=ON $SCOPE_ARGS "$@" > "$dir.configure.log" 2>&1
  return $?
}
fprints(){ ( cd "$1/artifacts" 2>/dev/null && for f in *.fprint; do [ -e "$f" ] && echo "$f $(cat "$f")"; done | sort ); }

# --- Level 1: portable unit tests -------------------------------------------
log "=== Level 1: unit tests ==="
L1FILES=""
for t in therock_fingerprint_audit_9525_test therock_subproject_fingerprint_test therock_source_identity_test therock_subproject_cmake_args_test therock_subproject_fprint_git_test therock_subproject_prebuilt_test therock_subproject_source_deps_test; do
  [ -f "cmake/tests/$t.py" ] && L1FILES="$L1FILES cmake/tests/$t.py"
done
log "L1 fingerprint test files:$L1FILES"
if python3 -m pytest $L1FILES -v > "$OUT/L1_unit_tests.log" 2>&1; then
  ok "Level 1 unit tests passed"
else
  bad "Level 1 unit tests failed - see L1_unit_tests.log"
fi

# --- fetch sources ----------------------------------------------------------
log "=== fetch_sources ==="
python3 ./build_tools/fetch_sources.py > "$OUT/fetch_sources.log" 2>&1 \
  && ok "fetch_sources completed" || warn "fetch_sources non-zero (may already be fetched)"

# --- Level 2: configure the same sources into two dirs; compare fprints ------
log "=== Level 2: two build directories (configure only) ==="
configure_only "$BA"; [ $? -eq 0 ] && ok "build-a configured" || bad "build-a configure failed - see build-a.configure.log"
configure_only "$BB"; [ $? -eq 0 ] && ok "build-b configured" || bad "build-b configure failed - see build-b.configure.log"
fprints "$BA" > "$OUT/fprints_a.txt"; fprints "$BB" > "$OUT/fprints_b.txt"
NA=$(wc -l < "$OUT/fprints_a.txt"); NB=$(wc -l < "$OUT/fprints_b.txt")
log "valid fprints: a=$NA b=$NB"
if [ "$NA" -gt 0 ] && diff -u "$OUT/fprints_a.txt" "$OUT/fprints_b.txt" > "$OUT/fprints_diff.txt" 2>&1; then
  ok "build-directory INDEPENDENCE: all $NA artifact fingerprints identical across build-a and build-b"
elif [ "$NORMALIZE" = "1" ]; then
  bad "fingerprints differ (or none produced) - see fprints_diff.txt (NA=$NA NB=$NB)"
else
  warn "fingerprints differ across build dirs (NA=$NA NB=$NB) - EXPECTED without #10574 (build dir in hash); see fprints_diff.txt"
fi

# --- Level 2b: which strings are build-dir-dependent ------------------------
log "=== Level 2b: which strings differ in a generated _init.cmake ==="
FA="$(cd "$BA" && find . -name _init.cmake 2>/dev/null | head -1)"
if [ -n "${FA:-}" ] && [ -f "$BB/$FA" ]; then
  diff "$BA/$FA" "$BB/$FA" > "$OUT/init_cmake_diff.txt" 2>&1
  LEAK=$(grep -c 'BUILD:' "$BA/$FA" 2>/dev/null); LEAK=${LEAK:-0}
  ND=$(grep -c '^[<>]' "$OUT/init_cmake_diff.txt" 2>/dev/null); ND=${ND:-0}
  log "file=$FA differing_lines=$ND BUILD:_tokens_in_real_file=$LEAK"
  if [ "$LEAK" = "0" ]; then
    ok "generated file keeps REAL paths (no 'BUILD:' leak); the $ND differing lines are build-dir paths (init_cmake_diff.txt)"
  else
    bad "'BUILD:' token leaked into a real generated file ($FA)"
  fi
else
  warn "no _init.cmake found to diff - skipping 2b"
fi

# --- Level 3a: negative control - a different config must change fprints -----
log "=== Level 3a: negative control (Debug) ==="
configure_only "$BD" -DCMAKE_BUILD_TYPE=Debug
fprints "$BD" > "$OUT/fprints_debug.txt"
if [ -s "$OUT/fprints_debug.txt" ] && ! diff -q "$OUT/fprints_a.txt" "$OUT/fprints_debug.txt" >/dev/null 2>&1; then
  ok "negative control: Debug produced DIFFERENT fingerprints (not over-normalized)"
else
  bad "negative control inconclusive - Debug fingerprints did not differ"
fi

# --- Level 3b (opt-in): full build + artifact reproducibility ----------------
if [ "$FULL_BUILD" = "1" ]; then
  log "=== Level 3b: full build + artifact path-leak scan (FULL_BUILD=1) ==="
  cmake --build "$BA" --target therock-artifacts -j "$JOBS" > "$BA.build.log" 2>&1; RBA=$?
  cmake --build "$BB" --target therock-artifacts -j "$JOBS" > "$BB.build.log" 2>&1; RBB=$?
  if [ $RBA -ne 0 ] || [ $RBB -ne 0 ]; then
    bad "full build failed (see build-*.build.log) - likely env (CMake>=3.31). Configure-only results above still stand."
  else
    ok "full build succeeded in both dirs"
    # re-compare the now-complete fprint sets
    fprints "$BA" > "$OUT/fprints_a_full.txt"; fprints "$BB" > "$OUT/fprints_b_full.txt"
    if diff -u "$OUT/fprints_a_full.txt" "$OUT/fprints_b_full.txt" > "$OUT/fprints_diff_full.txt" 2>&1; then
      ok "post-build: all $(wc -l < "$OUT/fprints_a_full.txt") fingerprints identical across build dirs"
    elif [ "$NORMALIZE" = "1" ]; then
      bad "post-build fingerprints differ - see fprints_diff_full.txt"
    else
      warn "post-build fingerprints differ - EXPECTED without #10574; see fprints_diff_full.txt"
    fi
    # scan only packaged dist/stage trees for the absolute build path; .pc/.cmake
    # are relocated (relativize_pc_files.py + RPATH) so list them separately.
    HITS="$OUT/buildpath_leak_hits.txt"; : > "$HITS"
    while IFS= read -r d; do grep -rIlF -- "$BA" "$d" 2>/dev/null; done \
      < <(find "$BA" -type d \( -name dist -o -name stage \) 2>/dev/null) \
      | grep -vE '\.(pc|cmake)$' | sort -u > "$HITS" || true
    NHIT=$(wc -l < "$HITS"); NHIT=${NHIT:-0}
    if [ "$NHIT" = "0" ]; then
      ok "no absolute build path embedded in packaged artifacts (.pc/.cmake relocated separately)"
    else
      warn "$NHIT packaged file(s) mention the absolute build path - review buildpath_leak_hits.txt (some may be debug info / expected)"
    fi
  fi
else
  log "Level 3b skipped (configure-only). Re-run with FULL_BUILD=1 for artifact reproducibility evidence."
fi

# --- Level 4: fprint coverage census (N-06: no-fprint subprojects) --------------
log "=== Level 4: fprint coverage census ==="
CEN="$OUT/fprint_census.txt"
{
  echo "# fprint coverage census (most complete after a FULL_BUILD)"
  echo
  echo "## subproject build dirs (contain _init.cmake):"
  find "$BA" -name _init.cmake -printf '%h\n' 2>/dev/null | sed "s#$BA/##" | sort -u
  echo
  echo "## artifact fingerprints produced (build/artifacts/*.fprint):"
  ( cd "$BA/artifacts" 2>/dev/null && ls -1 *.fprint 2>/dev/null | sort )
} > "$CEN"
NSUB=$(find "$BA" -name _init.cmake 2>/dev/null | wc -l)
NFP=$(ls -1 "$BA"/artifacts/*.fprint 2>/dev/null | wc -l)
log "subproject build dirs=$NSUB  artifact fingerprints=$NFP  (see fprint_census.txt)"
if [ "$NFP" -gt 0 ]; then
  ok "fprint census written ($NSUB subproject dirs, $NFP fingerprints) - review fprint_census.txt for subprojects emitting no fprint (N-06)"
else
  warn "no fingerprints found for census - run a configure (or FULL_BUILD) first"
fi

# --- report -----------------------------------------------------------------
{
  echo "# PR #9060 build-directory fingerprint proof (Linux)"; echo
  echo "- Date: $(date)"
  echo "- Repo: \`$REPO\` @ $(git rev-parse --short HEAD) (branch $(git rev-parse --abbrev-ref HEAD))"
  echo "- Mode: $([ "$FULL_BUILD" = 1 ] && echo 'configure + full build' || echo 'configure-only')"
  echo "- cmake: ${CMVER:-unknown}"
  echo "- Scope: families=\`$FAMILIES\` \`$SCOPE_ARGS\`"
  echo "- Valid fingerprints at configure: a=$NA b=$NB"; echo
  echo "## Result"; echo
  [ ${#FAIL[@]} -eq 0 ] && echo "**ALL CHECKS PASSED — ready to show Scott / merge.**" \
    || echo "**${#FAIL[@]} CHECK(S) FAILED — see below.**"
  echo; echo "### Passed"; for p in "${PASS[@]}"; do echo "- [x] $p"; done
  if [ ${#WARN[@]} -gt 0 ]; then echo; echo "### Warnings"; for w in "${WARN[@]}"; do echo "- $w"; done; fi
  if [ ${#FAIL[@]} -gt 0 ]; then echo; echo "### Failed"; for f in "${FAIL[@]}"; do echo "- [ ] $f"; done; fi
  echo; echo "## Logs to attach"
  echo "- fprints_a.txt / fprints_b.txt / fprints_diff.txt — two-build-dir comparison"
  echo "- init_cmake_diff.txt — the exact build-dir-dependent strings normalized"
  echo "- fprints_debug.txt — negative control"
  echo "- L1_unit_tests.log, *.configure.log, run.log"
  [ "$FULL_BUILD" = 1 ] && echo "- fprints_diff_full.txt, buildpath_leak_hits.txt, *.build.log (full build)"
} > "$REPORT"

log "=== DONE ==="; log "Report: $REPORT"
sed -n '1,50p' "$REPORT"
[ ${#FAIL[@]} -eq 0 ]
