# Adding tests to TheRock

## Test Flow

After TheRock builds its artifacts, we test those artifacts through [`test_artifacts.yml`](/.github/workflows/test_artifacts.yml). The testing flow works as:

```mermaid
graph LR
    test_sanity_check --> configure_test_matrix --> test_components
```

where we:

1. Check that the artifacts pass sanity tests.
1. The `configure_test_matrix` step runs [`fetch_test_configurations.py`](/build_tools/github_actions/fetch_test_configurations.py), where we generate a test matrix for which tests to run.
1. After we generate the matrix, `test_components` executes those tests in parallel.

### How these tests are executed

These tests are retrieved from [`fetch_test_configurations.py`](/build_tools/github_actions/fetch_test_configurations.py), where we generate a matrix of tests to run for various AMD GPU families from [`amdgpu_family_matrix.py`](/build_tools/github_actions/amdgpu_family_matrix.py) on both Linux and Windows test machines.

These tests are run per pull request, main branch commit, `workflow_dispatch` and nightly runs.

### What kind of tests are suitable for TheRock

Since TheRock is the open source build system for HIP and ROCm, we are interested in tests for individual subprojects as well as tests that exercise multiple subprojects, especially for build and runtime dependencies. We also perform higher level testing of overall user-facing behavior and downstream frameworks like PyTorch.

## Adding tests

Adding a component test has two steps:

1. Teach
   [`install_rocm_from_artifacts.py`](/build_tools/install_rocm_from_artifacts.py)
   how to install the component's test artifacts and their dependencies.
1. Add a test executable script and an entry in
   [`fetch_test_configurations.py`](/build_tools/github_actions/fetch_test_configurations.py).

### 1. Configure artifact installation

When adding a new component to TheRock (typically a new `.toml` file), update
[`install_rocm_from_artifacts.py`](/build_tools/install_rocm_from_artifacts.py)
so CI workflows and users can selectively install its test artifacts and their
dependencies. Adding libraries to an existing component requires no script
changes. See [Adding Support for New Components](./installing_artifacts.md#adding-support-for-new-components)
for step-by-step instructions.

### 2. Add the test executable and configuration

Add your executable logic to
[`github_actions/test_executable_scripts/`](/build_tools/github_actions/test_executable_scripts/)
with a Python file (in order to be compatible with Linux and Windows). Below is
an example from [`test_hipblaslt.py`](/build_tools/github_actions/test_executable_scripts/test_hipblaslt.py):

```python
cmd = [f"{THEROCK_BIN_DIR}/hipblaslt-test", "--gtest_filter=*pre_checkin*"]
logging.info(f"++ Exec [{THEROCK_DIR}]$ {shlex.join(cmd)}")
subprocess.run(
    cmd,
    cwd=THEROCK_DIR,
    check=True,
)
```

After creating your script, please refer below to create your test entry in [`fetch_test_configurations.py`](/build_tools/github_actions/fetch_test_configurations.py)

#### 2a. Fields for the test matrix

Add an entry in [`test_matrix`](/build_tools/github_actions/fetch_test_configurations.py), then your test will be enabled in the test workflow

In [`fetch_test_configurations.py`](/build_tools/github_actions/fetch_test_configurations.py), a test option (in this example rocBLAS) in `test_matrix` is setup as:

```python
"rocblas": {
    "job_name": "rocblas",
    "fetch_artifact_args": "--blas --tests",
    "timeout_minutes": 5,
    "test_script": f"python {SCRIPT_DIR / 'test_rocblas.py'}",
    "platform": ["linux", "windows"],
}
```

| Field Name                    | Type   | Platform | Description                                                                                                                   |
| ----------------------------- | ------ | -------- | ----------------------------------------------------------------------------------------------------------------------------- |
| job_name                      | string | Any      | Name of the job                                                                                                               |
| fetch_artifact_args           | string | Any      | Arguments for which artifacts for [`install_rocm_from_artifacts.py`](/build_tools/install_rocm_from_artifacts.py) to retrieve |
| additional_requirements_files | array  | Any      | Repository-relative or absolute paths to Python requirements files; use `_get_artifact_path()` for fetched artifacts          |
| timeout_minutes               | int    | Any      | The timeout (in minutes) for the test step                                                                                    |
| test_script                   | string | Any      | The path to the test script                                                                                                   |
| platform                      | array  | Any      | An array of platforms that the test can execute on, options are `linux` and `windows`                                         |
| container_image               | string | Linux    | The name of a container image to use for this component                                                                       |
| container_options             | string | Linux    | Additional options to be passed when launching the container                                                                  |

#### 2b. Python requirements for component tests

Every component test job installs the root
[`requirements-test.txt`](/requirements-test.txt). This file is for common
requirements used by TheRock's test infrastructure or by all subproject tests.
Keep its package download size minimal: adding a dependency used by only one
subproject makes every component test environment download and install it.

Keep requirements used by an individual subproject with that subproject's
source, typically in a `requirements-test.txt` file. The requirements file must
be copied or installed into a source, build, or stage tree included by the
subproject's test artifact. Add an include pattern to the artifact TOML file if
the test artifact does not already capture the requirements file.

Register each artifact path in the test's `additional_requirements_files` entry
in
[`fetch_test_configurations.py`](/build_tools/github_actions/fetch_test_configurations.py):

```python
"example": {
    "job_name": "example",
    "fetch_artifact_args": "--example --tests",
    "additional_requirements_files": [
        _get_artifact_path("share/example/tests/requirements-test.txt"),
    ],
    "timeout_minutes": 10,
    "test_script": f"python {_get_script_path('test_example.py')}",
    "platform": ["linux"],
}
```

The argument to `_get_artifact_path()` is relative to the extracted artifact
directory. The helper prefixes it with `OUTPUT_ARTIFACTS_DIR`, read from the
environment with a default of `build`. The resulting matrix paths are relative
to the repository root, or absolute if `OUTPUT_ARTIFACTS_DIR` is absolute.
Requirements files in the repository can be registered directly using
repository-relative paths.

The installer passes these paths unchanged to `uv`, running from the repository
root. The test workflow installs these files into the common test virtual
environment after fetching the component's artifacts. A test can register more
than one requirements file when necessary.

#### 2c. Uploading structured test outputs to S3

[`test_component.yml`](/.github/workflows/test_component.yml) creates an empty
per-shard directory before running tests and exports its path as
`THEROCK_TEST_OUTPUT_DIR`. After the test step finishes (pass or fail), any
regular files written under `THEROCK_TEST_OUTPUT_DIR` are staged alongside a
`provenance.json` manifest and uploaded by
[`test_artifacts.yml`](/.github/workflows/test_artifacts.yml) to S3 under
`{run_id}-{platform}/logs/tests/...` (see
[`workflow_outputs.md`](./workflow_outputs.md) for the full S3 path layout). If
the directory stays empty, the upload steps are skipped.

Component binaries in subproject repositories (`rocm-libraries`,
`rocm-systems`, etc.) should **not** read `THEROCK_TEST_OUTPUT_DIR` directly.
Instead, translate `THEROCK_TEST_OUTPUT_DIR` inside TheRock's test runner layer:

- **CTest components using `test_runner.py`:** have the component read a
  project-owned environment variable (such as `<PROJECT>_TEST_OUTPUT_DIR`), and
  map it via `env_from_env` in `COMPONENT_OVERRIDES` in
  [`test_runner.py`](/build_tools/github_actions/test_executable_scripts/test_runner.py):

  ```python
  "mycomponent": {
      "env_from_env": {
          "MYCOMPONENT_TEST_OUTPUT_DIR": "THEROCK_TEST_OUTPUT_DIR",
      },
  },
  ```

- **Components with a dedicated `test_<component>.py` script in TheRock:** read
  `os.getenv("THEROCK_TEST_OUTPUT_DIR")` in that script and forward it to the
  component's own CLI flag (for example `--output-json`) or environment
  variable when set.

Guidelines for component producers:

- **Avoid filename collisions within a shard:** if CTest invokes the binary
  multiple times per shard (for example once per engine or suite) or retries on
  failure, reserve a unique filename per invocation rather than overwriting a
  fixed filename.
- **Reserve `provenance.json` at the output root** for the collector. Nested
  files with this name are ordinary component data. The collector reports
  invalid shards after uploading the other shards.
- **No symlinks:** `upload_test_outputs.py` rejects symbolic links inside the
  staged directory.
- **Non-fatal writes:** treat report-write I/O errors as warnings so a
  reporting issue never turns a passing test run red.
