# ROCm Windows MSI Installers — Usage Guide

ROCm for Windows is distributed as one or more MSI packages, each named
`amdrocm-<package>-<version>.msi`. All packages install and uninstall the same
way and accept the same options; they differ only in the files they carry. The
defined packages and their contents are listed in
[Available Packages](msi-generator-usage.md#available-packages). The examples in
this guide use the `runtime` package (`amdrocm-runtime-*.msi`); substitute the
file name of the package you are installing.

## System Requirements

|              |                                                                                            |
| ------------ | ------------------------------------------------------------------------------------------ |
| OS           | Windows 11 / Windows Server 2019 or later                                                  |
| Architecture | x86-64                                                                                     |
| Privileges   | Administrator                                                                              |
| Disk space   | Depends on the package; `runtime` needs ~150 MB (~420 MB with `LEGACY_SYSTEM32_INSTALL=1`) |

## Install

The MSIs have no graphical UI and are intended for scripted and enterprise
deployment. All `msiexec` commands must be run from an elevated prompt.

The filename carries the ROCm version: `amdrocm-runtime-10.3.0.msi` for a
release, `amdrocm-runtime-10.3.0rc1.msi` for a release candidate,
`amdrocm-runtime-10.3.0a20261202.msi` for a nightly, and
`amdrocm-runtime-10.3.0.dev-57fb8b55.msi` for a developer build, where the
`+<git-sha>` tag of the developer version is replaced by `-<short-sha>` because
`+` is unsafe in `msiexec` paths. The examples below use the release form.

Several packages of the same ROCm version can be installed side by side; install
each MSI in turn. They share one install directory, and a file carried by more
than one package stays installed until the last package that carries it is
removed.

**Silent install (default location):**

```bat
msiexec /i amdrocm-runtime-10.3.0.msi /qn
```

**Silent install with a log file:**

```bat
msiexec /i amdrocm-runtime-10.3.0.msi /qn /l*v "%TEMP%\rocm-install.log"
```

**Silent install to a custom directory:**

```bat
msiexec /i amdrocm-runtime-10.3.0.msi /qn INSTALLFOLDER="D:\ROCm\"
```

**Silent install with long-path support disabled:**

```bat
msiexec /i amdrocm-runtime-10.3.0.msi /qn ENABLE_LONG_PATHS=0
```

**Silent install with legacy System32 DLLs enabled:**

```bat
msiexec /i amdrocm-runtime-10.3.0.msi /qn LEGACY_SYSTEM32_INSTALL=1
```

## What Gets Installed

| Item                       | Default location                                                               |
| -------------------------- | ------------------------------------------------------------------------------ |
| Package files              | Under `C:\Program Files\AMD\ROCm\core-<X.Y>\` (`bin\`, `lib\`, `share\`, ...)  |
| System PATH entry          | `...\bin` appended to the machine-wide PATH (default install only — see below) |
| SDK-discovery registry key | `HKLM\Software\AMD\ROCm\<X.Y>` (`InstallDir`, `Version` = `X.Y.Z`)             |

The install directory is named after the ROCm `major.minor` (for example
`core-10.3`) and is shared by all ROCm packages of that version. Which files a
package installs is listed in
[Available Packages](msi-generator-usage.md#available-packages); for example, the
`runtime` package installs `amdhip64_7.dll`, `hiprtc<NNNN>.dll`,
`hiprtc-builtins<NNNN>.dll`, `amd_comgr.dll`, and `rocm_kpack.dll` under `bin\`,
plus the HIP version files `lib\.hipInfo` and `share\hip\version`.

In Apps / Installed apps the entry shows the installer's dated build number
(for example `10.3.3895.0`) as its version, because Windows always displays the
MSI `ProductVersion` there. The ROCm release version is in the entry's Comments
(`ROCm 10.3.0 (build 10.3.3895.0)`) and in the registry key above. See
[versioning.md](/docs/packaging/versioning.md#native-windows-package-versions).

The machine PATH entry is added **only when installing to the default location**
(`C:\Program Files\AMD\ROCm\...`), which is admin-write-only. Installing to a
custom location (via `--install-root` at generation time, or a different
`INSTALLFOLDER` at install time) **skips** the PATH entry, because
putting a potentially user-writable directory on the machine-wide PATH is a
binary-planting risk. In that case, locate ROCm via the SDK-discovery registry
key below instead of relying on PATH.

The SDK-discovery key is **shared** across all ROCm packages installed at the
same `<X.Y>` version (per the Windows packaging requirements RFC,
[#3973](https://github.com/ROCm/TheRock/pull/3973)): tools locate
ROCm via `InstallDir` / `Version` without needing to know which packages are
present. It is written in the native 64-bit registry view and removed when the
last package at that version is uninstalled. The package's `ProductCode` is not
stored here — each MSI registers its own under the standard Add/Remove Programs
(`HKLM\...\Uninstall\{ProductCode}`) hive.

A default install of a package that declares legacy DLLs also removes those DLL
names from `C:\Windows\System32\` so they cannot shadow the copies under
`bin\`; see [Legacy System32 DLLs](#legacy-system32-dlls).

### Long Path Support

Unless `ENABLE_LONG_PATHS=0` is passed, the installer also writes:

| Registry key                                       | Value              | Data        |
| -------------------------------------------------- | ------------------ | ----------- |
| `HKLM\SYSTEM\CurrentControlSet\Control\FileSystem` | `LongPathsEnabled` | `1` (DWORD) |

This lifts the 260-character `MAX_PATH` limit system-wide. Requires Windows 11
or Windows Server 2019 or later. A reboot is needed for the change to propagate to all running
processes; processes started after the installer exits pick it up immediately.

The installer checks whether `LongPathsEnabled` was already set to `1` before
installing. If it was already enabled (by the user or another installer), the
key is left untouched on uninstall. If the ROCm installer set it, it is removed
on uninstall.

### Legacy System32 DLLs

A package may declare a set of legacy DLL names (`legacy_system32_dlls` in its
package definition) for applications that load ROCm DLLs from `System32`. For a
package that declares none, this section does not apply and
`LEGACY_SYSTEM32_INSTALL` has no effect. Today only the `runtime` package
declares them: `amdhip64_6.dll`, `amdhip64_7.dll`, `amd_comgr.dll`,
`amd_comgr_2.dll`, and `rocm_kpack.dll`.

By default the installer places the ROCm DLLs only under the install dir's
`bin\` (reachable via the machine `PATH`), and **removes** the package's legacy
DLL names from `C:\Windows\System32\` — on both install and uninstall — so a
stale copy left by an AMD driver, an older ROCm installer, or a prior
`LEGACY_SYSTEM32_INSTALL=1` install cannot shadow the DLLs shipped under `bin\`.

To instead install those DLLs **into** `System32` (for applications that load
ROCm DLLs from `System32` rather than from `PATH`), pass `LEGACY_SYSTEM32_INSTALL=1`:

```bat
msiexec /i amdrocm-runtime-10.3.0.msi /qn LEGACY_SYSTEM32_INSTALL=1
```

This copies the package's legacy DLLs into `System32` and skips the cleanup. The two
behaviors are mutually exclusive — a given install either scrubs the System32
names (default) or populates them (`LEGACY_SYSTEM32_INSTALL=1`), never both. The System32
copies written by `LEGACY_SYSTEM32_INSTALL=1` are removed again when that install is
uninstalled (unless another installed ROCm package still references them) or
when it is replaced by a default install, which scrubs them.

One exception: a DLL that already existed in `System32` when the
`LEGACY_SYSTEM32_INSTALL=1` install ran is kept on uninstall. Windows Installer
treats a pre-existing file in the system folder as a shared DLL with another
owner, so it overwrites the file on install but declines to delete it on
uninstall. On a machine with an AMD driver that places `amdhip64_6.dll`,
`amdhip64_7.dll`, and `amd_comgr_2.dll` in `System32`, those three therefore
remain after uninstall, holding the MSI's copies rather than the driver's
originals. Reinstalling or repairing the driver does not restore the originals
when the MSI's copies are newer.

## Upgrade

Install the new MSI of the same package directly — no manual uninstall required:

```bat
msiexec /i amdrocm-<package>-<new-version>.msi /qn
```

Each package upgrades independently; upgrade every installed package to keep
them at the same version.

Installing an older version over a newer one is blocked. Uninstall the current
version first if a downgrade is needed.

## Uninstall

**Using the MSI file:**

```bat
msiexec /x amdrocm-runtime-10.3.0.msi /qn
```

**Using the product code (when the MSI file is unavailable):**

```powershell
# Find the product code (the PSChildName column)
Get-ItemProperty HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\* |
    Where-Object DisplayName -like '*ROCm*' |
    Select-Object DisplayName, DisplayVersion, PSChildName
```

```bat
:: Uninstall by product code
msiexec /x {XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX} /qn
```

**Using Settings:** Apps > Installed apps > find the package's entry, which is
named after its product name (e.g. "AMD ROCm Runtime") > Uninstall.

Each package is uninstalled separately. Uninstall removes the package's
installed files, its PATH entry, and the registry keys it wrote; files and the
SDK-discovery key shared with another installed ROCm package of the same version
stay until that package is removed too. Files created after installation are not
removed.

## Troubleshooting

### PATH not updated

PATH changes apply to newly opened terminals only. Open a new prompt and check:

```bat
echo %PATH%
```

`...\AMD\ROCm\core-<X.Y>\bin` should appear in the output. It is not added
when ROCm was installed to a custom location; see
[What Gets Installed](#what-gets-installed).

### Installation fails

Capture a verbose log and check the last error:

```bat
msiexec /i amdrocm-runtime-10.3.0.msi /qn /l*v "%TEMP%\rocm-install.log"
findstr /i "error" "%TEMP%\rocm-install.log"
```

### Long path errors

Long-path support is enabled by default. If it was explicitly disabled, re-enable it:

```bat
msiexec /i amdrocm-runtime-10.3.0.msi /qn ENABLE_LONG_PATHS=1
```

Or set the registry key manually and reboot:

```bat
reg add "HKLM\SYSTEM\CurrentControlSet\Control\FileSystem" /v LongPathsEnabled /t REG_DWORD /d 1 /f
```

### Legacy DLL conflicts

DLLs such as `amdhip64_6.dll` in `C:\Windows\System32\` take precedence over the
copies in Program Files and can shadow the installed ROCm DLLs. A default
install of a package that declares legacy DLLs removes those names from
`System32` automatically (see
[Legacy System32 DLLs](#legacy-system32-dlls)), so a plain reinstall or repair
clears a stale copy:

```bat
msiexec /fvomus amdrocm-runtime-10.3.0.msi /qn
```

A System32 copy written by the MSI persists while an install made with
`LEGACY_SYSTEM32_INSTALL=1` is present; uninstalling it removes the copies,
except for DLLs that were already in `System32` before that install (see
[Legacy System32 DLLs](#legacy-system32-dlls)). To confirm what is present:

```bat
dir C:\Windows\System32\amdhip64_*.dll
dir C:\Windows\System32\amd_comgr_*.dll
```

## See Also

- [MSI generator script usage](msi-generator-usage.md)
- [Windows MSI packaging overview](/docs/packaging/windows_msi_packaging.md) —
  design, CI/release pipeline, and published locations
- [Native Windows package versions](/docs/packaging/versioning.md#native-windows-package-versions)
