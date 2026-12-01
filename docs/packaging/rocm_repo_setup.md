# Configuring the ROCm package repository (`amd-repo-setup`)

`amd-repo-setup` is a configuration package that points a system package manager
(`apt`, `dnf`, or `zypper`) at a public AMD ROCm repository. Once it is
installed, you can install and update ROCm packages with the native package
manager.

It configures the repository only. The ROCm *content* packages and their upload
paths are documented in [native_packaging.md](native_packaging.md).

## What the package installs

`amd-repo-setup` is generated per OS profile and per stream. Every profile writes a
single repo definition and, for signed streams, the repository signing key:

| OS profile                               | Package manager | Repo definition                                    | Signing key                            |
| ---------------------------------------- | --------------- | -------------------------------------------------- | -------------------------------------- |
| `ubuntu2204`, `ubuntu2404`, `ubuntu2604` | `apt`           | `/etc/apt/sources.list.d/amdrocm-<stream>.sources` | `/usr/share/keyrings/amdrocm.gpg`      |
| `debian12`, `debian13`                   | `apt`           | `/etc/apt/sources.list.d/amdrocm-<stream>.sources` | `/usr/share/keyrings/amdrocm.gpg`      |
| `rhel8`, `rhel9`, `rhel10`               | `dnf` / `yum`   | `/etc/yum.repos.d/amdrocm-<stream>.repo`           | `/etc/pki/rpm-gpg/RPM-GPG-KEY-amdrocm` |
| `sles15`, `sles16`                       | `zypper`        | `/etc/zypp/repos.d/amdrocm-<stream>.repo`          | `/etc/pki/rpm-gpg/RPM-GPG-KEY-amdrocm` |
| `azl3`                                   | `tdnf`          | `/etc/yum.repos.d/amdrocm-<stream>.repo`           | `/etc/pki/rpm-gpg/RPM-GPG-KEY-amdrocm` |

On minimal Azure Linux container images, install `ca-certificates` before
refreshing (`sudo tdnf install ca-certificates`). Those images ship only
`ca-certificates-base`, which does not trust the repository's TLS certificate.
Full Azure Linux installs already have it.

On Azure Linux, installing the first ROCm package from a signed stream fails with `RPM is signed but failed to match with known keys`: `tdnf` checks the package before it
imports the key that `gpgkey=` names. Import the key once beforehand, or run
the install again:

```bash
sudo rpm --import /etc/pki/rpm-gpg/RPM-GPG-KEY-amdrocm
```

The filename and the rpm section id both identify the stream. The stem is
`amdrocm-<stream>` for every stream except `rc`, whose file is
`amdrocm-stablerc` — see [Streams](#streams). To change streams, see
[Switching streams](#switching-streams).

The deb repo definition uses the deb822 `.sources` format (`X-Repo-Id`,
`Suites: stable`, `Components: main`, `Architectures: amd64`, `Enabled: yes`)
and references the shipped keyring via `Signed-By`. The rpm repo definition
references the shipped key via `gpgkey=file://`. For `stable`, these configure
the same repository and signing key as the [ROCm installation
instructions](https://rocm.docs.amd.com/en/latest/install/rocm.html); the files
differ in where the key is stored, the repository's display name, and
formatting.

## Streams

Each stream is served from its own subdomain, `<stream>.repo.amd.com`, and every
repository serves x86_64 (`amd64`) packages only.

| Stream    | Repository base                                   | Signed | Installed repo file               |
| --------- | ------------------------------------------------- | ------ | --------------------------------- |
| `stable`  | `https://stable.repo.amd.com/rocm/core/packages`  | yes    | `amdrocm-stable.{sources,repo}`   |
| `rc`      | `https://rc.repo.amd.com/rocm/core/packages`      | yes    | `amdrocm-stablerc.{sources,repo}` |
| `nightly` | `https://nightly.repo.amd.com/rocm/core/packages` | yes    | `amdrocm-nightly.{sources,repo}`  |
| `dev`     | `https://dev.repo.amd.com/rocm/core/packages`     | no     | `amdrocm-dev.{sources,repo}`      |

`rc` is the release-candidate stream for the next GA release. Its package carries
the prerelease version of the ROCm packages it serves (`10.1.0~pre3` on deb,
`10.1.0~rc3` on rpm), so it sorts below the stable package at the same ROCm
version. It targets the *next* release, though, so moving from `rc` back to
`stable` is usually a downgrade — see [Switching streams](#switching-streams).

Note that `rc`'s installed file is `amdrocm-stablerc`, not `amdrocm-rc`. The
stream names the subdomain, while `stablerc` is the name RFC0012 gives that
stream's tier. Matching it now means a future split into per-tier packages
never has to move a file that is already on a user's disk.

The streams are published per distro and differ only in whether a build
identifier appears in the path:

| Stream    | deb `URIs`                       | rpm `baseurl`                           |
| --------- | -------------------------------- | --------------------------------------- |
| `stable`  | `<base>/<os-profile>/`           | `<base>/<os-profile>/x86_64/`           |
| `rc`      | `<base>/<os-profile>/`           | `<base>/<os-profile>/x86_64/`           |
| `nightly` | `<base>/<os-profile>/<date-id>/` | `<base>/<os-profile>/<date-id>/x86_64/` |
| `dev`     | `<base>/<os-profile>/<date-id>/` | `<base>/<os-profile>/<date-id>/x86_64/` |

The signing key is *not* under the repository base, and where it sits differs by
stream, so the two are supplied separately when building the package:

| Stream         | Signing key                                              |
| -------------- | -------------------------------------------------------- |
| `stable`, `rc` | `https://<stream>.repo.amd.com/rocm/gpg/packages.gpg`    |
| `nightly`      | `https://nightly.repo.amd.com/rocm/core/gpg/nightly.gpg` |

`stable` and `rc` share one key; `nightly` is signed with its own.

> **Dev packages don't check signatures, and nightly and dev packages expire.**
> Dev repositories are unsigned, so the dev package disables signature
> verification (`gpgcheck=0` / apt `Trusted: yes`) and ships no key.
>
> More importantly, a nightly or dev repo file names **one specific build**. On
> rpm distros the repository's name says which one, for example
> `AMD ROCm 10.3.0~20261127-45914248706` in `dnf repolist` or `zypper lr`.
> Retention prunes old builds, so the package stops resolving once the build it
> points at is removed — `apt update` or `dnf makecache` then fails against it —
> and the package must be rebuilt to follow the stream. Use `stable` for anything
> beyond short-lived testing. `dev` is intended for developer testing rather than
> end users.

## Relationship to `amdgpu-install`

`amd-repo-setup` declares a conflict with `amdgpu-install`, so the two packages
cannot be installed at the same time. `amdgpu-install` ships its own ROCm
repository definition (`/etc/apt/sources.list.d/rocm.list`, or the `[rocm]`
entry in `/etc/yum.repos.d/rocm.repo`) pointing at `repo.radeon.com`, and gives
that repository a higher priority than the default. Without the conflict, both
would install and the system would end up with two ROCm repositories
configured, the `repo.radeon.com` one taking precedence.

Use one or the other. To switch, remove `amdgpu-install` first:

```bash
sudo apt purge amdgpu-install       # Ubuntu: purge, not remove (see the note below)
sudo dnf remove amdgpu-install      # RHEL / Rocky / Oracle Linux
sudo zypper remove amdgpu-install   # SLES
```

`amdgpu-install` also configures the AMDGPU driver repository (`amdgpu.list` or
`amdgpu.repo`). Purging it (Debian/Ubuntu) or removing it (RHEL/SLES) removes
that repository configuration too.

> **On Debian and Ubuntu, use `purge` rather than `remove`.** `amdgpu-install`
> ships its repository file, its signing key and its priority pin
> (`/etc/apt/preferences.d/repo-radeon-pin-600`) as conffiles, which
> `apt remove` deliberately keeps. After a plain `remove` the package is gone
> but the repository stays configured, still has its key, and still outranks
> this one. The same applies if you let `apt` resolve the conflict for you:
> installing `amd-repo-setup` over `amdgpu-install` removes that package but
> leaves those files behind. `dnf` and `zypper` refuse the install outright
> instead, and erase their repository files when the package is removed, so no
> extra step is needed there.
>
> This is not cosmetic. That pin sets priority 600 against the default 500 this
> repository uses, and apt resolves by priority before version, so **ROCm keeps
> installing from `repo.radeon.com`** even when this repository offers a newer
> release. Both repositories publish the same `amdrocm*` package names, so the
> substitution is silent.
>
> On Debian and Ubuntu the package checks for exactly this state at install
> time and warns, so you do not have to remember.
>
> To check afterwards:
>
> ```bash
> apt-cache policy amdrocm
> ```
>
> The candidate should come from the repository this package configures, not
> from `repo.radeon.com`.

## Building the package locally

`build_repo_setup_package.py` builds `amd-repo-setup` for a single OS profile and
stream. Use Python 3.10 or newer with the `jinja2` Python package, plus the
native packaging tools for the target format:

- deb (`ubuntu2204`, `ubuntu2404`, `ubuntu2604`, `debian12`, `debian13`):
  `debhelper`, `dpkg-dev`, `build-essential`
- rpm (`rhel8`, `rhel9`, `rhel10`, `sles15`, `sles16`, `azl3`): `rpm-build`
  (the `rpm` package on Debian or Ubuntu)

The build host does not have to be the target distro: everything distro-specific
comes from the OS profile. Only the rpm payload compression follows the build
host; the gzip an Ubuntu host uses installs on every supported rpm distro. CI
builds every profile in one Ubuntu 24.04 image, the one the ROCm packages are
built in, with `build_tools/packaging/linux/stage_repo_setup_packages.py`.

Some rpm base images ship no system `python3` at all — UBI 8, for example — so
Python may need installing first. `setup_python_cmd.sh --install-runtime` does
that per profile and reports the interpreter to use.

For a signed stream the builder also invokes `gpg` to prepare the key, and
fetches it over the network (see below), so `gpg` and `ca-certificates` must be
present.

`setup_repo_build_deps.sh` installs that set for a given profile, picking `apt`,
`zypper`, or `dnf` (`tdnf` where dnf is missing) to match:

```bash
bash build_tools/packaging/linux/setup_repo_build_deps.sh --os-profile ubuntu2404
```

It does not install Python — use `setup_python_cmd.sh` for that, which knows the
per-distro package names (SLES, for instance, has no unversioned `python3` or
`python3-pip` to install).

```bash
python3 build_tools/packaging/linux/build_repo_setup_package.py \
    --os-profile ubuntu2404 \
    --stream stable \
    --repo-base-url https://stable.repo.amd.com/rocm/core/packages \
    --gpg-key-url https://stable.repo.amd.com/rocm/gpg/packages.gpg \
    --rocm-version 10.0.0 \
    --dest-dir ./repo-setup-package-out
```

Both URLs must be https, with no credentials, query or fragment: the base URL is
written into the installed repo file, and the key is trusted. The package is
built in a temporary directory, and only the finished `.deb` or `.rpm` is written
to `--dest-dir`; nothing else there is touched.

`--gpg-key-url` is the full URL of the key, used verbatim. It is a separate
option because the key is not under `--repo-base-url`, and its path differs by
stream, so one cannot be derived from the other. Taking it whole rather than
assembling it from a root also keeps where the key lives a property of the
repository rather than an assumption in this tool. The fetch is https-only, and
the fetched file must hold only the key pinned for the stream in
`build_repo_setup_package.py`, so a wrong, tampered or added key fails the build
regardless of the URL it came from.

For a signed stream the key is fetched over the network at build time. To build
offline, pass a key file you already trust instead. It is embedded as provided;
the pinned-key check applies only to a fetched key:

```bash
python3 build_tools/packaging/linux/build_repo_setup_package.py \
    --os-profile rhel10 \
    --stream stable \
    --repo-base-url https://stable.repo.amd.com/rocm/core/packages \
    --gpg-key-file ./packages.gpg \
    --rocm-version 10.0.0 \
    --dest-dir ./repo-setup-package-out
```

The nightly stream is pinned to a single build; pass its identifier, and the
nightly key:

```bash
python3 build_tools/packaging/linux/build_repo_setup_package.py \
    --os-profile ubuntu2404 \
    --stream nightly \
    --repo-base-url https://nightly.repo.amd.com/rocm/core/packages \
    --repo-sub-folder 20260722-123456789 \
    --gpg-key-url https://nightly.repo.amd.com/rocm/core/gpg/nightly.gpg \
    --rocm-version 10.0.0~20260722 \
    --dest-dir ./repo-setup-package-out
```

Pass `--verify-repo-url` to fail the build unless the repository the package
configures is reachable. This catches a package that would install cleanly but
fail on the user's first metadata refresh:

```bash
python3 build_tools/packaging/linux/build_repo_setup_package.py \
    --os-profile rhel10 \
    --stream stable \
    --repo-base-url https://stable.repo.amd.com/rocm/core/packages \
    --gpg-key-url https://stable.repo.amd.com/rocm/gpg/packages.gpg \
    --rocm-version 10.0.0 \
    --dest-dir ./repo-setup-package-out \
    --verify-repo-url
```

`--verify-repo-url` checks that the repository is reachable before building. It
applies to stable and rc, whose repository already exists. It is skipped for
nightly and dev: their package points at the build folder of the release run that
builds it, and that run publishes the folder only afterwards.

### Package naming

Every OS profile builds a *different* package, because each one embeds its own
repository URL. The profile is therefore part of the package name, so that two
of them can never be mistaken for each other. Each format does this its own way:
deb carries the profile in the version, rpm in the release field.

`--rocm-version` is used as given, for every stream. Pass the version of the
ROCm packages in the repository the package configures: the
`rocm_deb_package_version` or `rocm_rpm_package_version` that
`build_tools/compute_rocm_package_version.py` prints for the stream's release
type. CI passes exactly that, so the package sorts the way those ROCm packages
do — below stable at the same ROCm version. The rc versions differ between deb
and rpm.

| `--os-profile` | `--stream` | `--rocm-version`  | Resulting file                                            |
| -------------- | ---------- | ----------------- | --------------------------------------------------------- |
| `ubuntu2404`   | `stable`   | `10.0.0`          | `amd-repo-setup_10.0.0-1~ubuntu2404_all.deb`              |
| `ubuntu2404`   | `rc`       | `10.0.0~pre1`     | `amd-repo-setup_10.0.0~pre1-1~ubuntu2404_all.deb`         |
| `ubuntu2404`   | `nightly`  | `10.0.0~20260716` | `amd-repo-setup_10.0.0~20260716-1~ubuntu2404_all.deb`     |
| `rhel8`        | `stable`   | `10.0.0`          | `amd-repo-setup-10.0.0-1.stable.el8.noarch.rpm`           |
| `rhel8`        | `rc`       | `10.0.0~rc1`      | `amd-repo-setup-10.0.0~rc1-1.rc.el8.noarch.rpm`           |
| `rhel8`        | `nightly`  | `10.0.0~20260716` | `amd-repo-setup-10.0.0~20260716-1.nightly.el8.noarch.rpm` |
| `rhel10`       | `stable`   | `10.0.0`          | `amd-repo-setup-10.0.0-1.stable.el10.noarch.rpm`          |
| `sles16`       | `stable`   | `10.0.0`          | `amd-repo-setup-10.0.0-1.stable.sles16.noarch.rpm`        |

The nightly rows add `--repo-sub-folder 20260716-12345`.

The `-1` is `--version-suffix`, this package's own build number (default `1`).
Bump it to re-ship the repository configuration at an unchanged ROCm version —
without it there would be no higher version for the package manager to accept,
and installing the corrected package would silently do nothing.

The deb token is the `--os-profile` name rather than a Debian codename, because
codenames are not alphabetically ordered: `bullseye` sorts *above* `bookworm`,
so a Debian 11 → 12 upgrade would see the newer package as a downgrade. On RHEL
the token is rpm's conventional `.el8`/`.el10`. SUSE defines no equivalent
token — `%{?dist}` is empty there — so the profile name is used instead.

See `build_repo_setup_package.py --help` for the full option list.

## Installing and using the repository

Release runs (dev, nightly and prerelease) build and publish `amd-repo-setup`
by default. After publishing, the run installs each distro's package and
checks that the repository it configures resolves. There is no public
download URL for it yet, so build it for your distro first using the previous
section. Then install the resulting file, refresh the package manager's
metadata, and install ROCm packages.

The examples below assume `--dest-dir ./repo-setup-package-out`. The built filename
carries the package version, so the glob below is what selects it.

Ubuntu:

```bash
sudo apt install ./repo-setup-package-out/amd-repo-setup_*_all.deb
sudo apt-get update
sudo apt install amdrocm
```

RHEL / Rocky / Oracle Linux:

```bash
sudo dnf install ./repo-setup-package-out/amd-repo-setup-*.noarch.rpm
sudo dnf makecache
sudo dnf install amdrocm
```

SLES:

```bash
sudo zypper install --allow-unsigned-rpm ./repo-setup-package-out/amd-repo-setup-*.noarch.rpm
sudo zypper refresh
sudo zypper install amdrocm
```

`zypper` verifies the signature of the package file itself, and a locally built
`amd-repo-setup` is unsigned, so `--allow-unsigned-rpm` is required on SLES
whichever stream the package configures. `apt` and `dnf` install a local file
without it.

On a signed stream, `zypper` prompts you to trust the repository signing key the
first time it refreshes; accept it to continue. The package ships the key and
points `gpgkey=` at it, but trusting it is still the user's decision, so an
unattended run has to say so explicitly:

```bash
sudo zypper --non-interactive --gpg-auto-import-keys refresh
```

Without `--gpg-auto-import-keys`, `--non-interactive` answers the prompt with
"reject" and skips the repository, so a scripted install fails with no packages
found. `dnf` takes the same decision with `-y`, and `apt` needs no equivalent
because `Signed-By:` names the keyring directly.

### Switching streams

On Debian and Ubuntu, switching in place is not supported yet: purge the
installed package first, then install the other stream's package.

```bash
sudo apt purge amd-repo-setup
sudo apt install ./repo-setup-package-out/amd-repo-setup_*_all.deb
```

Installing over the current package keeps the old stream's `.sources` file,
because `dpkg` does not delete a configuration file that the version being
installed no longer ships. The old repository stays active: after moving from `rc` to
`stable`, `apt` keeps resolving `amdrocm` to the higher rc version. Between
`nightly` and `rc` or `stable`, which are signed with different keys, the old
file still names the shared keyring, which now holds the new stream's key, so
`apt-get update` warns `NO_PUBKEY` and can no longer refresh the old repository.
Moving to `dev`, which ships no key, does the same.

On RHEL, `dnf install` switches directly, reporting a move to a lower-versioned
stream as a downgrade. On SLES, pass `--oldpackage` (without it, `zypper` skips a
lower-versioned package with "Nothing to do" and exits 0) and `--no-gpg-checks`,
since the package file is unsigned.

```bash
sudo dnf install ./repo-setup-package-out/amd-repo-setup-*.noarch.rpm
sudo zypper --no-gpg-checks install --oldpackage ./repo-setup-package-out/amd-repo-setup-*.noarch.rpm
```

Same-day `dev` builds can sort in either order on rpm, since the version carries
the git hash after the date, so moving to a newer one may need the commands above.

Refresh the package manager metadata afterwards, exactly as after a first
install. Switching changes where packages are installed from; ROCm packages that
are already installed keep their version. Moving to a lower-versioned stream, such
as from `rc` back to `stable`, therefore means removing or downgrading those
packages as well.

### Removing the package

On Debian and Ubuntu, use `sudo apt purge amd-repo-setup`. `apt remove` keeps the
`.sources` file, so the repository stays configured. On a signed stream it also
deletes the key, so every later `apt-get update` warns `NO_PUBKEY`. On RHEL and
SLES, `dnf remove amd-repo-setup` or `zypper remove amd-repo-setup` deletes both the
repository file and the key.

### Verifying the repository

Confirm the repository is configured by resolving the `amdrocm` package:

```bash
apt-cache policy amdrocm    # Ubuntu
dnf info amdrocm            # RHEL / Rocky / Oracle Linux
zypper info amdrocm         # SLES
```

A candidate version means the repository is reachable and its metadata is
current. No candidate means the repository is not configured, or its metadata
has not been refreshed.

To browse everything the repository publishes, list by prefix instead — expect
several hundred entries, since each component ships separately:

```bash
apt list 'amdrocm*'      # Ubuntu
dnf list 'amdrocm*'      # RHEL / Rocky / Oracle Linux
zypper search amdrocm    # SLES
```

## Troubleshooting

- **`dnf` refuses with `conflicts with amdgpu-install ... conflicting requests`.**
  Remove `amdgpu-install` first — see
  [Relationship to `amdgpu-install`](#relationship-to-amdgpu-install). Do not
  reach for `--allowerasing`; removing it deliberately is the point.
- **`apt` says `The following packages will be REMOVED: amdgpu-install`.**
  That is the conflict being resolved, and it is not the whole story: the
  removal is not a purge, so that package's repository file and priority pin
  remain. See the note in
  [Relationship to `amdgpu-install`](#relationship-to-amdgpu-install).
- **`dpkg -i` refuses with `conflicting packages - not installing amd-repo-setup`.**
  `dpkg` will not resolve the conflict for you; purge `amdgpu-install` first.
- **`zypper` reports `Signature verification failed [6-File is unsigned]`.**
  The package file is unsigned; pass `--allow-unsigned-rpm`.
- **`apt` reports `Packages were downgraded and -y was used without --allow-downgrades`.** You are installing another stream's package over the
  current one. Purge `amd-repo-setup` first; see
  [Switching streams](#switching-streams).
- **`amdrocm*` packages are not listed.** Refresh the package manager metadata
  (`sudo apt-get update`, `sudo dnf makecache`, or `sudo zypper refresh`) after
  installing `amd-repo-setup`.
- **`amdrocm` resolves to an unexpected version.** Another ROCm repository is
  configured and is winning. Check with `apt-cache policy amdrocm`, `dnf info amdrocm`, or `zypper info amdrocm`, which name the repository each candidate
  comes from. If it is `repo.radeon.com` and `amdgpu-install` is still present
  in a removed-but-not-purged state, `sudo apt purge amdgpu-install` clears it
  along with its priority pin. If instead the repository was configured by hand
  following older setup instructions, no package owns those files and they must
  be removed by hand — look for entries referencing `repo.radeon.com` under
  `/etc/apt/sources.list.d/` or `/etc/yum.repos.d/`. Remove only the ROCm
  entries: the same host also serves the AMDGPU driver repository, which is
  unrelated to this package and is usually still wanted.
- **`zypper` reports an untrusted signing key.** Accept the key when prompted on
  the first refresh of a signed stream. Non-interactively, pass
  `--gpg-auto-import-keys`; see
  [Installing and using the repository](#installing-and-using-the-repository).
