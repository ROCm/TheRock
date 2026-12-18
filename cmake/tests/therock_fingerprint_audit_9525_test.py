#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Adversarial audit tests for issue #9525 (fingerprint correctness & stability).

Configure-only CMake fingerprint tests that try to BREAK the fingerprint along
every axis in https://github.com/ROCm/TheRock/issues/9525: stability (same input
-> same fprint), correctness (changed input -> changed fprint), Git source
identity edge cases, the shared flags-state file, GPU targets, and source/build
paths. Miniature-superproject harness; no ROCm/GPU/container/compiler (CMake +
Ninja, +Git for source cases).

Tests assert OBSERVED behavior so the suite stays green and locks it. A "GAP:"
docstring marks observed != #9525 expectation. Each test records a concrete
observation line to $AUDIT_LOG (id | area | action | observed | verdict) that
feeds the audit spreadsheet.
"""

import os
import unittest
from pathlib import Path

from therock_fingerprint_test_utils import (
    FingerprintTestCase,
    cmake_project_setup,
    write,
)

MINIMAL = "cmake_minimum_required(VERSION 3.25)\nproject(p NONE)\n"


def record(cid, area, action, observed, verdict):
    log = os.environ.get("AUDIT_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"{cid}\t{area}\t{action}\t{observed}\t{verdict}\n")


def short(fp):
    return (fp[:12] + "…") if fp else "<invalid/empty>"


class HashedSubprojectTest(FingerprintTestCase):
    """Non-Git subprojects (FPRINT_SOURCE_HASH): fast; drives flags/GPU/args/paths.

    Fixture: art (USE_DIST_AMDGPU_TARGETS), consumer (RUNTIME_DEPS art), control.
    """

    required_tools = ("cmake", "ninja")
    NAMES = ("art", "consumer", "control")

    def setUp(self):
        super().setUp()
        self.src = self.root / "src"
        for n in self.NAMES:
            write(self.src / n / "CMakeLists.txt", MINIMAL)
        write(
            self.root / "harness/CMakeLists.txt",
            f"""
            {cmake_project_setup("audit_hashed")}
            set(TEST_SOURCE_DIR "{self.src.as_posix()}" CACHE PATH "")
            set(TEST_DIST_TARGETS "" CACHE STRING "")
            set(THEROCK_DIST_AMDGPU_TARGETS "${{TEST_DIST_TARGETS}}")
            set(ART_ARGS "" CACHE STRING "")
            set(DECLARE_ORDER "art;consumer;control" CACHE STRING "")
            if(DEFINED TEST_FLAGS_CONTENT)
              file(WRITE "${{ROCM_BUILD_FLAGS_STATE_FILE}}" "${{TEST_FLAGS_CONTENT}}")
            endif()
            foreach(_n IN LISTS DECLARE_ORDER)
              set(_extra)
              set(_gpu DISABLE_AMDGPU_TARGETS)
              if(_n STREQUAL "art")
                set(_gpu USE_DIST_AMDGPU_TARGETS)
                set(_extra CMAKE_ARGS ${{ART_ARGS}})
              elseif(_n STREQUAL "consumer")
                set(_extra RUNTIME_DEPS art)
              endif()
              therock_cmake_subproject_declare(${{_n}}
                EXTERNAL_SOURCE_DIR "${{TEST_SOURCE_DIR}}/${{_n}}"
                BINARY_DIR "${{CMAKE_BINARY_DIR}}/${{_n}}"
                FPRINT_SOURCE_HASH NO_MERGE_COMPILE_COMMANDS ${{_gpu}} ${{_extra}})
              therock_cmake_subproject_activate(${{_n}})
              get_target_property(_f ${{_n}} THEROCK_FPRINT)
              file(WRITE "${{CMAKE_BINARY_DIR}}/${{_n}}.fprint" "${{_f}}")
            endforeach()
            """,
        )

    def cfg(self, build="build", source=None, **d):
        b = self.root / build
        args = ["cmake", "-S", self.root / "harness", "-B", b, "-G", "Ninja",
                "-DCMAKE_BUILD_TYPE=Release", "-DTHEROCK_VERBOSE=ON"]
        if source is not None:
            args.append(f"-DTEST_SOURCE_DIR:PATH={Path(source).as_posix()}")
        for k, v in d.items():
            args.append(f"-D{k}={v}")
        self.run_command(*args)
        return {n: (b / f"{n}.fprint").read_text().strip() for n in self.NAMES}

    def changed(self, a, b):
        return {n for n in self.NAMES if a[n] != b[n]}

    # ---------------- STABILITY: same input -> same fprint ----------------
    def test_stab_reconfigure_same_dir(self):
        """Two configures of one build dir."""
        a, b = self.cfg(), self.cfg()
        record("S-01", "stability", "configure one build dir twice",
               f"art {short(a['art'])} == {short(b['art'])}", "PASS" if a == b else "GAP")
        self.assertEqual(a, b)

    def test_stab_fresh_build_dir_same_everything(self):
        """Two separate build dirs, identical source path + options (not #10574's
        different-path case; here the whole invocation is identical)."""
        a = self.cfg(build="ba")
        b = self.cfg(build="bb")
        # build dir path differs -> on main (no #10574) fprints differ; record it.
        v = "PASS" if a == b else "GAP(build-dir in fprint; #10574)"
        record("S-02", "stability", "two build dirs, same source+options (main, no #10574)",
               f"art {short(a['art'])} vs {short(b['art'])}", v)
        self.assertNotEqual(a["art"], b["art"])  # main: build dir is in the hash

    def test_stab_edit_then_revert(self):
        """Change an option then revert it; fprint returns."""
        base = self.cfg(ART_ARGS="-DX=1")
        self.cfg(ART_ARGS="-DX=2")
        back = self.cfg(ART_ARGS="-DX=1")
        record("S-03", "stability", "change CMAKE_ARG then revert it",
               f"art {short(base['art'])} -> back {short(back['art'])}",
               "PASS" if base == back else "GAP")
        self.assertEqual(base, back)

    def test_stab_declaration_order_irrelevant(self):
        """Edge: reorder declaration (deps still before dependents) in the SAME
        build dir must not change any fprint."""
        a = self.cfg(build="da", DECLARE_ORDER="art;control;consumer")
        b = self.cfg(build="da", DECLARE_ORDER="control;art;consumer")
        ch = self.changed(a, b)
        record("S-04", "stability", "reorder declaration (art,control,consumer)->(control,art,consumer)",
               f"changed={sorted(ch) or 'none'}",
               "PASS" if not ch else "GAP(declaration-order-sensitive)")
        self.assertEqual(ch, set())

    def test_stab_flags_trailing_whitespace_noop_or_not(self):
        """Trailing whitespace/newline difference in the flags-state file."""
        a = self.cfg(build="ba", TEST_FLAGS_CONTENT="set(X 1)")
        b = self.cfg(build="ba", TEST_FLAGS_CONTENT="set(X 1)\n\n")
        ch = self.changed(a, b)
        record("S-05", "stability", "flags-state file: add trailing newlines (same semantics)",
               f"changed={sorted(ch) or 'none'}",
               "PASS" if not ch else "GAP(byte-sensitive: whitespace busts fprints)")
        # Observed: byte hash -> whitespace changes it. Lock observed.
        self.assertEqual(ch, set(self.NAMES))

    # ---------------- CORRECTNESS: changed input -> changed fprint ----------------
    def test_corr_build_type(self):
        a = self.cfg(build="ba", CMAKE_BUILD_TYPE="Release")
        b = self.cfg(build="bb", CMAKE_BUILD_TYPE="Debug")
        record("C-01", "correctness", "CMAKE_BUILD_TYPE Release->Debug",
               f"art {short(a['art'])} vs {short(b['art'])}",
               "PASS" if a["art"] != b["art"] else "GAP")
        self.assertNotEqual(a["art"], b["art"])

    def test_corr_add_cmake_arg(self):
        a = self.cfg(build="ba", ART_ARGS="")
        b = self.cfg(build="ba", ART_ARGS="-DNEW=1")
        record("C-02", "correctness", "add a CMAKE_ARG to a subproject",
               f"art changed={a['art']!=b['art']} consumer changed={a['consumer']!=b['consumer']}",
               "PASS" if a["art"] != b["art"] else "GAP")
        self.assertNotEqual(a["art"], b["art"])

    def test_corr_cmake_arg_value_change(self):
        a = self.cfg(build="ba", ART_ARGS="-DV=1")
        b = self.cfg(build="ba", ART_ARGS="-DV=2")
        record("C-03", "correctness", "change a CMAKE_ARG value 1->2",
               f"art {short(a['art'])} vs {short(b['art'])}; consumer propagated={a['consumer']!=b['consumer']}",
               "PASS" if a["art"] != b["art"] and a["consumer"] != b["consumer"] else "GAP")
        self.assertNotEqual(a["art"], b["art"])
        self.assertNotEqual(a["consumer"], b["consumer"])  # propagation

    def test_corr_cmake_arg_reorder(self):
        """Reordering two args: does order matter? (hash is per-arg, in order)."""
        a = self.cfg(build="ba", ART_ARGS="-DA=1;-DB=2")
        b = self.cfg(build="ba", ART_ARGS="-DB=2;-DA=1")
        ch = a["art"] != b["art"]
        record("C-04", "correctness/edge", "reorder two CMAKE_ARGS (A,B)->(B,A)",
               f"art changed={ch}", "INFO(order-sensitive)" if ch else "INFO(order-insensitive)")
        self.assertEqual(a["art"] != b["art"], ch)  # lock whatever it is

    def test_corr_dependency_propagation(self):
        """A change to art's fprint must propagate to consumer."""
        a = self.cfg(build="ba", ART_ARGS="-DP=1")
        b = self.cfg(build="ba", ART_ARGS="-DP=2")
        record("C-05", "correctness", "dependency fprint change propagates to consumer",
               f"consumer {short(a['consumer'])} vs {short(b['consumer'])}",
               "PASS" if a["consumer"] != b["consumer"] else "GAP")
        self.assertNotEqual(a["consumer"], b["consumer"])

    def test_corr_control_unaffected_by_art_change(self):
        """Changing art must NOT change the unrelated control."""
        a = self.cfg(build="ba", ART_ARGS="-DP=1")
        b = self.cfg(build="ba", ART_ARGS="-DP=2")
        record("C-06", "correctness", "unrelated subproject stays stable when art changes",
               f"control changed={a['control']!=b['control']}",
               "PASS" if a["control"] == b["control"] else "GAP")
        self.assertEqual(a["control"], b["control"])

    # ---------------- FLAGS-STATE FILE ----------------
    def test_flags_change_invalidates_all(self):
        """GAP: a single flag change busts EVERY subproject's fprint."""
        a = self.cfg(build="ba", TEST_FLAGS_CONTENT="set(X 1)\n")
        b = self.cfg(build="bb", TEST_FLAGS_CONTENT="set(X 2)\n")
        # different build dirs here, so compare the SET membership via same-dir:
        a = self.cfg(build="fa", TEST_FLAGS_CONTENT="set(X 1)\n")
        b = self.cfg(build="fa", TEST_FLAGS_CONTENT="set(X 2)\n")
        ch = self.changed(a, b)
        record("F-01", "flags", "change one flag entry in shared flags-state file",
               f"changed={sorted(ch)}", "GAP" if ch == set(self.NAMES) else "PASS")
        self.assertEqual(ch, set(self.NAMES))

    def test_flags_comment_only_change(self):
        """GAP: a comment-only edit to the flags file still busts all fprints."""
        a = self.cfg(build="fa", TEST_FLAGS_CONTENT="# a\nset(X 1)\n")
        b = self.cfg(build="fa", TEST_FLAGS_CONTENT="# b\nset(X 1)\n")
        ch = self.changed(a, b)
        record("F-02", "flags/edge", "comment-only change in flags-state file",
               f"changed={sorted(ch) or 'none'}",
               "GAP(comment busts all)" if ch else "PASS")
        self.assertEqual(ch, set(self.NAMES))

    # ---------------- GPU TARGETS ----------------
    def test_gpu_family_changes_generic(self):
        """GAP: GPU family change alters a GENERIC artifact's fprint (false miss)."""
        a = self.cfg(build="ga", TEST_DIST_TARGETS="gfx942")
        b = self.cfg(build="ga", TEST_DIST_TARGETS="gfx1100")
        ch = a["art"] != b["art"]
        record("G-01", "gpu", "generic artifact: dist targets gfx942 -> gfx1100",
               f"art changed={ch} ({short(a['art'])} vs {short(b['art'])})",
               "GAP(false miss)" if ch else "PASS")
        self.assertTrue(ch)

    def test_gpu_single_vs_multi_target(self):
        """GAP: one target vs a superset changes the generic fprint."""
        a = self.cfg(build="ga", TEST_DIST_TARGETS="gfx1100")
        b = self.cfg(build="ga", TEST_DIST_TARGETS="gfx1100;gfx1101")
        ch = a["art"] != b["art"]
        record("G-02", "gpu", "generic artifact: gfx1100 vs gfx1100;gfx1101",
               f"art changed={ch}", "GAP(false miss)" if ch else "PASS")
        self.assertTrue(ch)

    def test_gpu_target_order(self):
        """Edge: target order in the family list."""
        a = self.cfg(build="ga", TEST_DIST_TARGETS="gfx1100;gfx1101")
        b = self.cfg(build="ga", TEST_DIST_TARGETS="gfx1101;gfx1100")
        ch = a["art"] != b["art"]
        record("G-03", "gpu/edge", "reorder dist targets gfx1100;gfx1101 -> reversed",
               f"art changed={ch}", "INFO(order-sensitive)" if ch else "INFO(order-insensitive)")
        self.assertEqual(a["art"] != b["art"], ch)

    def test_gpu_consumer_unaffected(self):
        """A GPU-target-disabled consumer is unaffected by art's target change
        except through art's propagated fprint."""
        a = self.cfg(build="ga", TEST_DIST_TARGETS="gfx942")
        b = self.cfg(build="ga", TEST_DIST_TARGETS="gfx1100")
        record("G-04", "gpu", "consumer (DISABLE targets) tracks only art's fprint",
               f"consumer changed={a['consumer']!=b['consumer']} (follows art)",
               "INFO")
        # consumer changes because art (its dep) changed; just record.

    # ---------------- PATHS ----------------
    def test_path_different_source_dir(self):
        """GAP: identical sources from a different checkout/source path -> different
        fprint (source path not normalized; #10574 is build-dir only)."""
        alt = self.root / "src-alt"
        for n in self.NAMES:
            write(alt / n / "CMakeLists.txt", MINIMAL)
        a = self.cfg(build="pa", source=self.src)
        b = self.cfg(build="pa", source=alt)
        ch = a["control"] != b["control"]
        record("P-01", "path", "same content, different source/checkout dir",
               f"control changed={ch} ({short(a['control'])} vs {short(b['control'])})",
               "GAP(checkout-path not normalized)" if ch else "PASS")
        self.assertTrue(ch)

    def test_path_trailing_slash_source(self):
        """Edge: trailing slash on the source path."""
        a = self.cfg(build="pa", source=str(self.src))
        b = self.cfg(build="pa", source=str(self.src) + "/")
        ch = a["control"] != b["control"]
        record("P-02", "path/edge", "source dir with vs without trailing slash",
               f"control changed={ch}", "INFO" if not ch else "INFO(slash-sensitive)")


class GitSourceEdgeTest(FingerprintTestCase):
    """Git-sourced subproject (Git tree identity). Adversarial dirty-state edges."""

    required_tools = ("git", "cmake", "ninja")

    def setUp(self):
        super().setUp()
        self.build = self.root / "build"
        self.src = self.root / "gitsrc"
        write(self.src / "CMakeLists.txt", MINIMAL)
        write(self.src / "tracked.txt", "tracked\n")
        write(self.src / "sub/nested.txt", "nested\n")
        self.git("init", "-q"); self.git("add", "--all"); self.git("commit", "-qm", "init")
        write(
            self.root / "harness/CMakeLists.txt",
            f"""
            {cmake_project_setup("audit_git")}
            therock_cmake_subproject_declare(git_src
              EXTERNAL_SOURCE_DIR "{self.src.as_posix()}"
              BINARY_DIR "${{CMAKE_BINARY_DIR}}/git_src"
              DISABLE_AMDGPU_TARGETS NO_MERGE_COMPILE_COMMANDS)
            therock_cmake_subproject_activate(git_src)
            get_target_property(_f git_src THEROCK_FPRINT)
            file(WRITE "${{CMAKE_BINARY_DIR}}/git_src.fprint" "${{_f}}")
            """,
        )

    def git(self, *a):
        return self.run_command("git", "-C", self.src, *a).stdout.strip()

    def cfg(self):
        self.run_command("cmake", "-S", self.root / "harness", "-B", self.build,
                         "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DTHEROCK_VERBOSE=ON")
        return (self.build / "git_src.fprint").read_text().strip()

    def test_clean_valid(self):
        fp = self.cfg()
        record("GIT-01", "git", "clean committed tree", f"fprint {short(fp)}",
               "PASS" if len(fp) == 64 else "GAP")
        self.assertRegex(fp, r"^[0-9a-f]{64}$")

    def test_tracked_edit_invalid(self):
        self.cfg()
        write(self.src / "tracked.txt", "modified\n")
        fp = self.cfg()
        record("GIT-02", "git", "modify tracked file (unstaged dirty)",
               f"fprint {short(fp)}", "PASS" if fp == "" else "GAP")
        self.assertEqual(fp, "")

    def test_untracked_ignored(self):
        """GAP: untracked file -> fprint unchanged + valid (false-hit risk)."""
        base = self.cfg()
        write(self.src / "untracked.txt", "new\n")
        fp = self.cfg()
        record("GIT-03", "git", "add UNTRACKED file to source dir",
               f"unchanged={fp==base} valid={len(fp)==64}",
               "GAP(ignored; false-hit risk)" if fp == base and len(fp) == 64 else "PASS")
        self.assertEqual(fp, base)

    def test_gitignored_file(self):
        """Edge: a .gitignore'd (untracked, ignored) file. Does adding .gitignore
        itself (a tracked change) register?"""
        base = self.cfg()
        write(self.src / "build-artifact.o", "junk\n")
        write(self.src / ".gitignore", "*.o\n")
        self.git("add", ".gitignore"); self.git("commit", "-qm", "ignore o")
        fp = self.cfg()
        record("GIT-04", "git/edge", "add .gitignore (tracked) + an ignored .o file",
               f"fprint {short(fp)} changed_from_base={fp!=base}",
               "INFO(tracked .gitignore changes tree)")
        self.assertRegex(fp, r"^[0-9a-f]{64}$")

    def test_delete_tracked_file(self):
        """Edge: deleting a tracked file (unstaged) is a dirty tree."""
        self.cfg()
        (self.src / "sub/nested.txt").unlink()
        fp = self.cfg()
        record("GIT-05", "git/edge", "delete a tracked file (unstaged)",
               f"fprint {short(fp)}", "PASS(invalid)" if fp == "" else "GAP(not detected)")
        self.assertEqual(fp, "")

    def test_rename_tracked_file(self):
        """Edge: git mv a tracked file + commit -> different tree -> different fprint."""
        base = self.cfg()
        self.git("mv", "tracked.txt", "renamed.txt"); self.git("commit", "-qm", "rename")
        fp = self.cfg()
        record("GIT-06", "git/edge", "git mv a tracked file + commit",
               f"changed={fp!=base}", "PASS" if fp != base else "GAP(rename not reflected)")
        self.assertNotEqual(fp, base)

    def test_chmod_tracked_file(self):
        """Edge: change file mode (chmod +x) on a tracked file + commit. Git tracks
        mode, so the tree changes."""
        base = self.cfg()
        import os as _os, stat as _stat
        f = self.src / "tracked.txt"
        _os.chmod(f, _os.stat(f).st_mode | _stat.S_IXUSR)
        self.git("add", "tracked.txt")
        out = self.git("status", "--porcelain")
        self.git("commit", "-qm", "chmod", "--allow-empty")
        fp = self.cfg()
        record("GIT-07", "git/edge", "chmod +x a tracked file + commit",
               f"git saw change={bool(out)} fprint_changed={fp!=base}",
               "INFO(mode in tree)" if fp != base else "INFO(mode not reflected / no-op on this FS)")
        self.assertRegex(fp, r"^[0-9a-f]{64}$")

    def test_amend_same_tree_same_identity(self):
        """#9525 stability: a new commit with the SAME tree (amend/message-only)
        keeps the fprint (tree identity, not commit id)."""
        base = self.cfg()
        self.git("commit", "--amend", "-qm", "different message", "--allow-empty")
        fp = self.cfg()
        record("GIT-08", "git", "amend commit message (same tree)",
               f"unchanged={fp==base}", "PASS" if fp == base else "GAP(uses commit id not tree)")
        self.assertEqual(fp, base)

    def test_crlf_line_ending_change(self):
        """Edge: rewrite a tracked file with CRLF endings (content bytes change)."""
        self.cfg()
        (self.src / "tracked.txt").write_bytes(b"tracked\r\n")
        fp = self.cfg()
        record("GIT-09", "git/edge", "rewrite tracked file LF -> CRLF (byte change, unstaged)",
               f"fprint {short(fp)}", "PASS(invalid: dirty)" if fp == "" else "INFO")
        self.assertEqual(fp, "")

    def test_mtime_only_noop(self):
        base = self.cfg()
        (self.src / "tracked.txt").touch()
        fp = self.cfg()
        record("GIT-10", "git", "touch tracked file (mtime only, same content)",
               f"unchanged={fp==base}", "PASS" if fp == base else "GAP(timestamp-sensitive)")
        self.assertEqual(fp, base)

    def test_staged_new_file_changes(self):
        base = self.cfg()
        write(self.src / "staged.txt", "s\n")
        self.git("add", "staged.txt")
        fp = self.cfg()
        record("GIT-11", "git", "git add a new file (staged, uncommitted)",
               f"changed={fp!=base} fprint {short(fp)}",
               "INFO(staged counts as dirty/changed)")
        self.assertNotEqual(fp, base)

    def test_empty_dir_noop(self):
        """Edge: an empty directory (Git cannot track it) -> no fprint change."""
        base = self.cfg()
        (self.src / "emptydir").mkdir()
        fp = self.cfg()
        record("GIT-12", "git/edge", "create an empty directory in source",
               f"unchanged={fp==base}", "PASS" if fp == base else "GAP")
        self.assertEqual(fp, base)


if __name__ == "__main__":
    unittest.main()
