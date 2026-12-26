# Artifact cache

Tools for reusing prebuilt TheRock artifacts instead of rebuilding them, by
matching a build's artifact fingerprints (`THEROCK_FPRINT`) with fingerprints
from earlier CI runs. See [#8651](https://github.com/ROCm/TheRock/issues/8651)
and RFC0017, [Fingerprint-Based CI Artifact Cache](https://github.com/ROCm/TheRock/pull/9500).

This directory is expected to grow. Planned contents include populating a local
cache, using the cache in a build, testing the cache, and talking to a
server-side cache. Today it can find matching artifacts, write a reuse plan, and
copy the matching artifacts into the current run. It does not yet skip any
compilation.

| File                                  | Purpose                                        |
| ------------------------------------- | ---------------------------------------------- |
| `artifact_cache.py`                   | The `record`, `lookup` and `populate` commands |
| `prepare_cached_artifacts.py`         | CI: look up and copy hits before the stages    |
| `restore_cached_artifacts.py`         | CI: restore the copies in a stage build        |
| `prototype_artifact_cache_index.json` | Prototype index of known CI artifacts          |
| `artifact_cache_test.py`              | Unit tests (no network or AWS access required) |

## Diagnosing unexpected cache misses

Unexpected cache misses can come from path-dependent inputs, source identities,
or configuration differences. Dependency fingerprints propagate these differences
to downstream artifacts. Diagnose and fix unintended differences in build inputs
rather than rewriting fingerprints in the cache index or lookup logic.

See [Fingerprint stability](../../docs/development/build_system.md#fingerprint-stability)
for known sources of instability, fixes, and configure-time diagnostics.
Missing fingerprints are distinct from mismatches: target-specific kpack-split
artifacts currently do not emit `.fprint` files. A matching input fingerprint
is also not an archive checksum or proof of bit-identical, relocatable output.

## Experimental LLVM artifact cache

This prototype finds reusable artifacts by comparing a build's fingerprints with
fingerprints from previous CI runs. It writes a reuse plan; downloading
archives, restoring stages, and skipping compilation are separate steps.

[prototype_artifact_cache_index.json](prototype_artifact_cache_index.json) is a
prototype, manually maintained artifact cache index. It contains metadata
(artifact names, fingerprints, platforms, CI run information, archive
locations, and checksums), not artifact archives. JSON makes this data easy to
inspect, edit, and test. It is only meant to let us test locally and on CI, and
it is not expected to be maintained over time. A planned dynamic cache database
will replace this file and allow CI to register and query artifacts
automatically.

By default the subcommands use only the `amd-llvm` artifacts. The `amd-llvm`
bundle includes LLVM, COMGR, and HIPCC and has five components: `dbg`, `dev`,
`doc`, `lib`, and `run`. All components of an artifact share one fingerprint and
are reused together. Recording both Linux and Windows gives ten entries: five
per platform. Builds requesting a fingerprint that is not in the index get a
cache miss and must build normally. Other artifacts work the same way, see
[Select artifacts](#select-artifacts).

**Run commands from the TheRock repository root.** The default artifact cache
index is `build_tools/artifact_cache/prototype_artifact_cache_index.json`. Use
`--index` to select another file.

### Entry format

Each entry describes one artifact component on one platform:

```json
{
  "platform": "linux",
  "name": "amd-llvm",
  "component": "lib",
  "target": "generic",
  "fingerprint": "2d156bc1…",
  "fingerprint_uri": "https://therock-ci-artifacts.s3.amazonaws.com/43936062480-linux/amd-llvm_lib_generic.fprint",
  "provenance": { "repository": "ROCm/TheRock", "run_id": "43936062480" },
  "outputs": [
    {
      "key": "amd-llvm_lib_generic.tar.zst",
      "uri": "https://therock-ci-artifacts.s3.amazonaws.com/43936062480-linux/amd-llvm_lib_generic.tar.zst",
      "checksum_uri": "https://therock-ci-artifacts.s3.amazonaws.com/43936062480-linux/amd-llvm_lib_generic.tar.zst.sha256sum",
      "digest": "ad988f39…"
    }
  ]
}
```

`uri`, `checksum_uri`, and `fingerprint_uri` are the full locations of the
archive, its `.sha256sum` file, and the `.fprint` file. `record` writes them when
it reads a run; nothing else derives a location from the run ID, so entries keep
working if the layout of CI artifacts changes. The index has
`"schema_version": 2`; version 1 entries had no checksum or fingerprint
locations.

`digest` is the SHA-256 of the archive. An optional `epoch` records the
`THEROCK_FPRINT_EPOCH` the producer used. The epoch is already part of the
fingerprint; recording it makes a bump visible.

### Update the prototype artifact cache index with the `record` subcommand

Run the `record` subcommand manually with a CI run ID. It reads the run's
fingerprint and checksum files through the artifact backend in
`build_tools/_therock_utils` (the code `fetch_artifacts.py` uses), then saves
their values and artifact locations in the artifact cache index. It never
downloads the archives. Every subcommand needs `boto3`, which is in
`requirements.txt`.
As in `artifact_manager.py`, it asks GitHub for the workflow run to pick the
right bucket; set `GITHUB_TOKEN` or log in with the `gh` CLI to avoid API rate limits.

- A different fingerprint replaces the entry with the same platform, name,
  component, and target. Entries for other platforms and other artifacts remain
  unchanged.
- Matching entries keep their original run ID, artifact location, and checksum.
  The run you select determines the retained fingerprint; the script does not
  compare run dates.
- All components of one artifact must share a fingerprint, so record them
  together. `record` stops with an error otherwise.
- An artifact without a `.fprint` file is skipped and reported, because some
  artifacts have none. An artifact with a `.fprint` but no `.sha256sum` file is
  an error.
- Choose a run whose relevant artifact-producing jobs succeeded and uploaded the
  complete bundle; the script does not check job status.

Update both platforms directly in
`build_tools/artifact_cache/prototype_artifact_cache_index.json`:

```bash
cache_run_id="43936062480"

for cache_platform in linux windows; do
  python build_tools/artifact_cache/artifact_cache.py record \
    --index build_tools/artifact_cache/prototype_artifact_cache_index.json \
    --run-id "$cache_run_id" \
    --platform "$cache_platform" || break
done
```

For a future update, change `cache_run_id` and rerun the block. The loop stops
if a recording command fails. Each successful command updates one platform.

After both succeed, the artifact cache index contains ten entries. Different
fingerprints replace the previous entries; matching fingerprints are reported
as `already indexed` and retain their original run information. Use the
regeneration procedure below when every entry must reference the selected run
ID.

By default, metadata is read from:

```text
https://therock-ci-artifacts.s3.amazonaws.com/<run-id>-<platform>/
```

The files are `<name>_<component>_<target>.fprint` and
`<name>_<component>_<target>.tar.zst.sha256sum` (or `.tar.xz.sha256sum`) for
each selected artifact, for example `amd-llvm_lib_generic.fprint`.

| Option                    | Purpose                                                                                              |
| ------------------------- | ---------------------------------------------------------------------------------------------------- |
| `--run-id`                | CI workflow run to read (required).                                                                  |
| `--platform`              | `linux` or `windows` (default: `THEROCK_PLATFORM` or this platform).                                 |
| `--run-github-repo`       | Repository that ran `--run-id`, as `owner/repo` (default: `GITHUB_REPOSITORY`, else `ROCm/TheRock`). |
| `--epoch`                 | Record this `THEROCK_FPRINT_EPOCH` in each new entry.                                                |
| `INCLUDE...`, `--exclude` | Select artifacts, see [Select artifacts](#select-artifacts).                                         |
| `--index`                 | Index file to update (default: the prototype index). A missing file is created.                      |
| `--verbose`               | List every skipped artifact. By default only the number is printed.                                  |

Set `THEROCK_LOCAL_STAGING_DIR` to read a local directory laid out like the S3
run (`<staging>/<run-id>-<platform>/`) instead of S3. Review changes to the
index:

```bash
git diff -- build_tools/artifact_cache/prototype_artifact_cache_index.json
```

### Regenerate the prototype artifact cache index with the `record` subcommand

Start with an empty artifact cache index so every entry is recorded from the
selected run, including entries whose fingerprints already matched. This example
creates a temporary file containing Linux and Windows entries from run
`43936062480`. The commands use your same local checkout and Python environment;
only the output JSON is temporary:

```bash
artifact_cache_index="$(mktemp /tmp/artifact-cache-index-XXXXXX.json)"
printf 'Temporary artifact cache index: %s\n' "$artifact_cache_index"

(
  set -e
  printf '%s\n' '{"schema_version": 2, "entries": []}' > "$artifact_cache_index"

  for cache_platform in linux windows; do
    python build_tools/artifact_cache/artifact_cache.py record \
      --index "$artifact_cache_index" \
      --run-id 43936062480 \
      --platform "$cache_platform"
  done
)
```

Expected: `5 added` for each platform, ten entries in total. Inspect the
temporary artifact cache index at the printed `$artifact_cache_index` path and
compare it with `build_tools/artifact_cache/prototype_artifact_cache_index.json`:

```bash
python -m json.tool "$artifact_cache_index"
```

```bash
diff -u build_tools/artifact_cache/prototype_artifact_cache_index.json "$artifact_cache_index"
```

The comparison does not modify either file; exit code `1` means they differ.
After both recording commands succeed and you review the temporary artifact
cache index, copy it to the repository's file:

```bash
cp "$artifact_cache_index" build_tools/artifact_cache/prototype_artifact_cache_index.json
git diff -- build_tools/artifact_cache/prototype_artifact_cache_index.json
```

For routine updates that preserve already-matching entries, use the direct
update example above.

### Select artifacts

Both subcommands accept include and exclude regular expressions, as in
`fetch_artifacts.py`. They are searched in `<name>_<component>_<target>`, for
example `amd-llvm_lib_generic`. An artifact is used if any include pattern
matches and no exclude pattern does. With no include pattern, only `amd-llvm`
is used.

These examples write to a new temporary index, so they don't change the
checked-in one. Without `--index`, `record` updates the prototype index.

```bash
artifact_cache_index="$(mktemp -d /tmp/artifact-cache-select-XXXXXX)/index.json"

# Record base and amd-llvm without debug components.
python build_tools/artifact_cache/artifact_cache.py record \
  --index "$artifact_cache_index" \
  --run-id 43936062480 --platform linux amd-llvm base --exclude _dbg_

# Record every artifact in the run.
python build_tools/artifact_cache/artifact_cache.py record \
  --index "$artifact_cache_index" \
  --run-id 43936062480 --platform linux .
```

Artifacts that have no fingerprint, such as the split per-GPU-target artifacts,
are skipped. `record` prints how many were skipped; add `--verbose` to list
them.

### Find matching artifacts with the `lookup` subcommand

After configuring TheRock, use the `lookup` subcommand to compare the local
`build/artifacts/*.fprint` files with the artifact cache index. This subcommand
makes no network requests and leaves the artifact cache index unchanged.

```bash
python build_tools/artifact_cache/artifact_cache.py lookup \
  --fingerprints-dir build/artifacts \
  --platform linux \
  --output build/artifact-cache-plan.json
```

Matching uses the artifact name, component, target, fingerprint, and platform.
Build configuration differences must be represented by the configure-time
fingerprint. Only artifacts your build produces are checked: the selected local
`.fprint` files, plus the selected index entries for the same artifacts. An
indexed component with no local fingerprint is a miss, but an artifact with no
local `.fprint` file at all is not part of the plan, even with a broad pattern
such as `.`. Inspect `build/artifact-cache-plan.json`:

```bash
python -m json.tool build/artifact-cache-plan.json
```

- **HIT:** an artifact matches, and its `provenance` and `outputs` are in the plan.
  The plan's `action` is `populate` only when every artifact in the plan hits.
- **MISS:** a fingerprint is missing, invalid, inconsistent, or unmatched, and each
  artifact has a `reason`. The plan's `action` is `build`.
- All components of one artifact (same name and target) are reused together. If
  one component misses, every component of that artifact is a miss
  (`incomplete_group` or `inconsistent_group_fingerprints`), so nothing is reused
  partially. Different artifacts are judged independently.
- Artifacts that have no `.fprint` file, such as split per-target artifacts, never
  appear in the plan, so a plan alone does not say whether a build stage can be
  skipped. Combine it with the list of artifacts the stage produces.
- With no local fingerprints at all, the plan is a miss with the reason
  `no_local_fingerprints`; with fingerprints but no selected ones, the reason is
  `no_artifacts_selected`.
- `--epoch` requires a matching recorded epoch. It is skipped for entries that
  have none.

Both results return exit code `0`; input or I/O errors return `2`. A hit
identifies candidate artifacts. Copy them with
[`populate`](#copy-the-hits-into-the-current-run-with-the-populate-subcommand),
which checks that they are still available before reusing them.

### Copy the hits into the current run with the `populate` subcommand

`populate` copies the artifacts that hit in a plan into the current run's
artifact location. Each file is copied from the location recorded for it in the
index, so hits can come from any number of runs, buckets, or artifact layouts.

```bash
python build_tools/artifact_cache/artifact_cache.py populate \
  --plan build/artifact-cache-plan.json \
  --output build/artifact-cache-result.json
```

| Option     | Purpose                                                                                       |
| ---------- | --------------------------------------------------------------------------------------------- |
| `--plan`   | The plan written by `lookup` (required).                                                      |
| `--output` | Where to write the result (required).                                                         |
| `--run-id` | Run that receives the copies (default: `THEROCK_RUN_ID`, then `GITHUB_RUN_ID`, then `local`). |
| `--index`  | Index file to read locations from (default: the prototype index).                             |

The destination is chosen like in `artifact_manager.py`: S3 for the run, or a
local directory when `THEROCK_LOCAL_STAGING_DIR` is set. The platform comes from
the plan. The source must be the same kind of location as the destination, so set
`THEROCK_LOCAL_STAGING_DIR` for both or for neither, and the destination must not
be the same location as a source.

For each artifact group (all components with the same name and target) that hit
in the plan:

1. The source of each file is its `uri`, `checksum_uri`, or `fingerprint_uri`
   in the index, used as recorded. Locations in the plan are ignored. S3 sources
   are `s3://<bucket>/<key>` or `https://<bucket>.s3.amazonaws.com/<key>`; a
   group with any other location fails with `unsupported_location`. In the
   destination, files get the standard artifact names that `fetch` looks for.
1. Before copying anything, every archive must exist, the checksum file must
   equal the index digest, and the fingerprint file must equal the indexed
   fingerprint. Only the small checksum and fingerprint files are read, not the
   archives.
1. Archives and checksums are copied. In S3 this is a copy within S3; the
   archives are never downloaded.
1. Only then are the fingerprints copied. A fingerprint in the destination
   therefore means its archives were copied.

Each step runs over all groups at once, up to 16 files at a time, and every
transfer uses one S3 client. Nothing is created per source run, and no GitHub API
calls are made. Transient errors are retried up to 3 times; a missing file is not
retried.

Uploads come from TheRock's own CI, so populate trusts a successful copy: it does
not read the copied files back or download the archives to hash them.

A group is reused only if all of its components pass every step. A group that
missed in the plan is skipped and left for the build. Nothing is reused in part.

The result file says what happened. Use it, not the presence of files in the
destination, to decide whether to skip a build: a backend cannot delete files,
so a failed copy can leave some files behind.

```json
{
  "result_version": 1,
  "platform": "linux",
  "destination": "s3://.../<run-id>-linux",
  "status": "reused",
  "groups": [
    {
      "name": "amd-llvm",
      "target": "generic",
      "status": "reused",
      "reason": "all_files_copied",
      "artifacts": ["amd-llvm_dbg_generic", "..."]
    }
  ]
}
```

| Group `status` | `reason`                                                                                                               |
| -------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `reused`       | `all_files_copied`                                                                                                     |
| `skipped`      | `group_not_a_hit`, `incomplete_group`, `inconsistent_group_fingerprints`                                               |
| `failed`       | `unsupported_location`, `source_unavailable`, `source_checksum_mismatch`, `source_fingerprint_mismatch`, `copy_failed` |

The overall `status` is `reused` when every group was reused, `partial` when only
some were, and `none` otherwise.

A failed copy is a normal outcome, because the build can always produce the
artifacts, so `populate` exits with `0` and writes the result. It exits with `2`
for invalid input, for example a plan that does not match the index. A previous
result is deleted first, so a failed run cannot leave an old `reused` behind.

`populate` is for CI, where sources and destination are both in S3. A local build
cannot populate from S3 into a local directory; it downloads the hits directly
from the runs that produced them, for example with
`artifact_manager.py fetch --run-id <source run> --bootstrap`.

### Use in CI with the `ci:artifact-cache` label

Experimental. A pull request labeled `ci:artifact-cache` looks up amd-llvm in the
checked-in index and, on a hit, does not build it:

1. The `Setup Artifact Cache` job (`multi_arch_setup_artifact_cache.yml`) runs
   before the stage builds on Linux and Windows. It fetches the compiler-runtime
   sources, configures that stage like the stage build does, and runs
   `prepare_cached_artifacts.py`: `lookup`, then `populate` into this run. Its
   outputs are the copied artifacts (`reused_artifacts`) and their fingerprints
   (`reused_fingerprints`); the job summary lists every artifact with its result
   and source run.
1. The compiler-runtime stage build runs `restore_cached_artifacts.py` after
   Configure. It checks that its fingerprints are the ones the cache job looked
   up, unpacks the copies with
   `artifact_manager.py fetch --artifacts-file ... --bootstrap`, which writes
   `.prebuilt` markers, configures again, and requires every fingerprint to be
   unchanged. CMake then prints `DISABLING BUILD: Marked as pre-built` for the
   restored subprojects, and the build skips them.
1. If the fetch or the configure fails or a fingerprint differs, the markers it
   added and the files restored beside them are removed, and the stage builds
   from source, as without the label.

Every line printed by `artifact_cache.py` and both CI scripts starts with
`[artifact-cache]`, except for lines from shared helpers: `gha_set_output`
logging the setup job's outputs, and the `artifact_manager.py fetch` lines in
the restore step, which have tagged `Fetching` and `Fetched` lines before and
after them.

Only CI runs use it (`release_type` `ci`), and only when compiler-runtime is
built in the run. The index must contain an entry recorded from a run with the
same GPU families as the pull request, or every lookup misses.

### Local test procedure

Use Bash, Python, and `curl` in the **same terminal**, with your Python
environment activated and `boto3` installed. Stop if a command fails. Only steps
3, 4, 6, and 9 need network access. These tests use temporary files and do not
modify the checked-in artifact cache index or `build/artifacts/`. They read only
fingerprint and checksum files, never artifact archives.

#### 1. Run unit tests

Check the script's behavior using temporary local data and simulated CI runs.

```bash
python build_tools/artifact_cache/tests/artifact_cache_test.py -v
```

Expected: `OK`. These tests include replacement of older fingerprints,
preservation of other platforms and artifacts, artifact selection, and failure
handling. They use local fixtures and no network.

#### 2. Prepare temporary files

Create an isolated test workspace with an empty artifact cache index and empty
fingerprint directories.

```bash
cache_test_dir="$(mktemp -d /tmp/artifact-cache-test-XXXXXX)"
cache_run_id="43936062480"
cache_source_root="https://therock-ci-artifacts.s3.amazonaws.com/${cache_run_id}-linux"

mkdir "$cache_test_dir/empty-fingerprints" \
      "$cache_test_dir/matching-fingerprints" \
      "$cache_test_dir/changed-fingerprints" \
      "$cache_test_dir/incomplete-fingerprints" \
      "$cache_test_dir/base-fingerprints"

printf '%s\n' '{"schema_version": 2, "entries": []}' \
  > "$cache_test_dir/artifact_cache_index.json"
printf 'Test directory: %s\n' "$cache_test_dir"
```

Expected: `$cache_test_dir/artifact_cache_index.json` has no entries, and all five
fingerprint directories are empty. The printed path identifies the test files
used below.

#### 3. Add a CI run with the `record` subcommand

Verify that the `record` subcommand reads the CI run's metadata and adds the five
`amd-llvm` components to the artifact cache index.

```bash
python build_tools/artifact_cache/artifact_cache.py record \
  --index "$cache_test_dir/artifact_cache_index.json" \
  --run-id "$cache_run_id" \
  --platform linux

python -m json.tool "$cache_test_dir/artifact_cache_index.json"
```

Expected: `Run 43936062480 (linux): 5 added, 0 replaced, 0 already indexed`.

The `record` subcommand reads metadata from `$cache_source_root` and writes five
entries to `$cache_test_dir/artifact_cache_index.json`. It uses its own
temporary download directory, so the fingerprint directories remain empty.

#### 4. Repeat the `record` subcommand

Verify that running the `record` subcommand again leaves the artifact cache
index unchanged.

```bash
cp "$cache_test_dir/artifact_cache_index.json" \
   "$cache_test_dir/artifact_cache_index-before-repeat.json"

python build_tools/artifact_cache/artifact_cache.py record \
  --index "$cache_test_dir/artifact_cache_index.json" \
  --run-id "$cache_run_id" \
  --platform linux

cmp "$cache_test_dir/artifact_cache_index-before-repeat.json" \
    "$cache_test_dir/artifact_cache_index.json"
```

Expected: `0 added, 0 replaced, 5 already indexed; index unchanged`; `cmp`
produces no output and returns `0`. Metadata is read again, but
`$cache_test_dir/artifact_cache_index.json` is unchanged.

#### 5. Test an empty fingerprints directory with the `lookup` subcommand

Verify that the `lookup` subcommand returns a miss when there are no local
fingerprint files.

```bash
python build_tools/artifact_cache/artifact_cache.py lookup \
  --index "$cache_test_dir/artifact_cache_index.json" \
  --fingerprints-dir "$cache_test_dir/empty-fingerprints" \
  --platform linux \
  --output "$cache_test_dir/missing-plan.json"

python -m json.tool "$cache_test_dir/missing-plan.json"
```

Expected: `MISS (0/0 artifacts)` and a line naming the empty directory with the
reason `no_local_fingerprints`. The input directory
`$cache_test_dir/empty-fingerprints` is intentionally empty, and the build
produces nothing to check, so no artifacts are listed.

#### 6. Test matching fingerprints with the `lookup` subcommand

Verify that the `lookup` subcommand returns a hit when all five requested
fingerprints match the artifact cache index.

Download the same CI run's fingerprints into a separate input directory:

```bash
(
  set -e
  for component in dbg dev doc lib run; do
    filename="amd-llvm_${component}_generic.fprint"
    curl --fail --silent --show-error \
      "$cache_source_root/$filename" \
      --output "$cache_test_dir/matching-fingerprints/$filename"
  done
)

python build_tools/artifact_cache/artifact_cache.py lookup \
  --index "$cache_test_dir/artifact_cache_index.json" \
  --fingerprints-dir "$cache_test_dir/matching-fingerprints" \
  --platform linux \
  --output "$cache_test_dir/hit-plan.json"

python -m json.tool "$cache_test_dir/hit-plan.json"
```

Expected: `HIT (5/5 artifacts)` with `matching_index_entry` and `Action: populate`.

Only `curl` accesses the network; the `lookup` subcommand reads the downloaded
files locally. This controlled hit tests matching against saved metadata. It
does not prove that your local TheRock configuration produces the same
fingerprints; use the earlier example with `build/artifacts/` for that check.

#### 7. Test changed fingerprints with the `lookup` subcommand

Verify that the `lookup` subcommand returns a miss when the requested
fingerprints do not match any saved entries.

Create a valid fingerprint absent from the artifact cache index and use it for
all five components:

```bash
python - "$cache_test_dir" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
artifact_cache_index = json.loads((root / "artifact_cache_index.json").read_text())
known_fingerprints = {entry["fingerprint"] for entry in artifact_cache_index["entries"]}
fingerprint = hashlib.sha256(b"README deliberately unmatched fingerprint").hexdigest()
while fingerprint in known_fingerprints:
    fingerprint = hashlib.sha256(fingerprint.encode()).hexdigest()
for component in ("dbg", "dev", "doc", "lib", "run"):
    path = root / "changed-fingerprints" / f"amd-llvm_{component}_generic.fprint"
    path.write_text(fingerprint + "\n", encoding="utf-8")
PY

python build_tools/artifact_cache/artifact_cache.py lookup \
  --index "$cache_test_dir/artifact_cache_index.json" \
  --fingerprints-dir "$cache_test_dir/changed-fingerprints" \
  --platform linux \
  --output "$cache_test_dir/changed-plan.json"

python -m json.tool "$cache_test_dir/changed-plan.json"
```

Expected: `MISS (0/5 artifacts)` with `no_matching_index_entry`.

#### 8. Test an incomplete artifact with the `lookup` subcommand

```bash
cp "$cache_test_dir/matching-fingerprints/"*.fprint \
   "$cache_test_dir/incomplete-fingerprints/"
rm "$cache_test_dir/incomplete-fingerprints/amd-llvm_dbg_generic.fprint"

python build_tools/artifact_cache/artifact_cache.py lookup \
  --index "$cache_test_dir/artifact_cache_index.json" \
  --fingerprints-dir "$cache_test_dir/incomplete-fingerprints" \
  --platform linux \
  --output "$cache_test_dir/incomplete-plan.json"

python -m json.tool "$cache_test_dir/incomplete-plan.json"
```

Expected: `MISS (0/5 artifacts)`. The debug fingerprint is missing
(`missing_expected_fingerprint`). The other four fingerprints match, but they
are reported as misses with `incomplete_group`: partial reuse of one artifact is
not allowed.

#### 9. Test another artifact with include and exclude patterns

Verify that the subcommands work for artifacts other than `amd-llvm`. This
records the `base` artifact from the same run, excluding its debug component,
and looks it up with the same patterns.

```bash
python build_tools/artifact_cache/artifact_cache.py record \
  --index "$cache_test_dir/artifact_cache_index.json" \
  --run-id "$cache_run_id" \
  --platform linux \
  base --exclude _dbg_

(
  set -e
  for component in dev doc lib run test; do
    filename="base_${component}_generic.fprint"
    curl --fail --silent --show-error \
      "$cache_source_root/$filename" \
      --output "$cache_test_dir/base-fingerprints/$filename"
  done
)

python build_tools/artifact_cache/artifact_cache.py lookup \
  --index "$cache_test_dir/artifact_cache_index.json" \
  --fingerprints-dir "$cache_test_dir/base-fingerprints" \
  --platform linux \
  --output "$cache_test_dir/base-plan.json" \
  base --exclude _dbg_

python -m json.tool "$cache_test_dir/base-plan.json"
```

Expected: `5 added` for the `record` command, then `HIT (5/5 artifacts)` for
`base_dev`, `base_doc`, `base_lib`, `base_run`, and `base_test`. The `amd-llvm`
entries stay in the index.

The index now holds both `amd-llvm` and `base`. Look up the `amd-llvm`
fingerprints again with the pattern `.`, which selects every artifact:

```bash
python build_tools/artifact_cache/artifact_cache.py lookup \
  --index "$cache_test_dir/artifact_cache_index.json" \
  --fingerprints-dir "$cache_test_dir/matching-fingerprints" \
  --platform linux \
  --output "$cache_test_dir/broad-plan.json" \
  .
```

Expected: `HIT (5/5 artifacts)` and `Action: populate`, with only `amd-llvm`
artifacts listed. The index's `base` entries are ignored, because this build has
no `base` fingerprints.

#### 10. Verify the saved plans

Check each plan's status, action, and artifact count:

```bash
python - "$cache_test_dir" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
expected = {
    "missing-plan.json": ("miss", "build", 0),
    "hit-plan.json": ("hit", "populate", 5),
    "changed-plan.json": ("miss", "build", 5),
    "incomplete-plan.json": ("miss", "build", 5),
    "base-plan.json": ("hit", "populate", 5),
    "broad-plan.json": ("hit", "populate", 5),
}
for filename, wanted in expected.items():
    path = root / filename
    plan = json.loads(path.read_text())
    actual = (plan["status"], plan["action"], len(plan["artifacts"]))
    assert actual == wanted, f"{path}: expected {wanted}, got {actual}"
    print(f"PASS {path}: status={actual[0]}, action={actual[1]}, artifacts={actual[2]}")
PY
```

Expected: six `PASS` lines.

| Plan file                              | Status | Action     | Artifacts |
| -------------------------------------- | ------ | ---------- | --------- |
| `$cache_test_dir/missing-plan.json`    | `miss` | `build`    | 0         |
| `$cache_test_dir/hit-plan.json`        | `hit`  | `populate` | 5         |
| `$cache_test_dir/changed-plan.json`    | `miss` | `build`    | 5         |
| `$cache_test_dir/incomplete-plan.json` | `miss` | `build`    | 5         |
| `$cache_test_dir/base-plan.json`       | `hit`  | `populate` | 5         |
| `$cache_test_dir/broad-plan.json`      | `hit`  | `populate` | 5         |

Test files remain under `$cache_test_dir`. No compilation or artifact archive
downloads are performed.
