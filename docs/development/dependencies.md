# Dependencies

TheRock manages two categories of third-party dependencies, distinguished by
their packaging behavior (see [`BUILD_TOPOLOGY.toml`](/BUILD_TOPOLOGY.toml) for
the build topology):

1. **Sysdeps** ([`third-party/sysdeps/`](/third-party/sysdeps/)) — libraries
   (elfutils, libdrm, numactl, zstd, etc.) built from source with SONAME
   rewriting and symbol versioning so that ROCm can ship private copies without
   conflicting with system-installed versions. A few (zlib on Linux) are instead
   linked statically with hidden symbols; see [Sysdeps](#sysdeps). This is the
   mechanism that enables portable distribution.
1. **Other third-party libraries** ([`third-party/`](/third-party/)) — libraries
   used as build dependencies that are not exposed externally and/or are not
   typically available as system packages (fmt, spdlog, flatbuffers,
   googletest, etc.). These are not given special packaging treatment. Most are
   `CORE` dependencies required by some subproject unconditionally while the
   `HOST_MATH` libraries (host-blas, SuiteSparse, fftw3) are optional.

The rest of this document covers the sysdeps in detail.

## Sysdeps

The ROCm projects have a number of dependencies. Typically those that escape
any specific library and are generally available as part of an OS distribution
are the concern of TheRock. In these cases, TheRock prefers to build them
all from source in such that:

- They are installed into the `lib/rocm_sysdeps` prefix.
- All ROCm libraries can find them by adding an appropriate relative RPATH.
- For symbol-versioned libraries, all symbols will be prefixed with
  `AMDROCM_SYSDEPS_1.0_`; whereas for non-versioned libraries, they will be
  built to version all symbols with `AMDROCM_SYSDEPS_1.0`.
- SONAMEs and semantic version symlink redirects are altered so that a single
  SONAME shared library with a prefix of `rocm_sysdeps_` is available to
  link against, using a `lib{originalname}.so` as a dev symlink.
- Any PackageConfig descriptors are altered to be location independent.
- PackageConfig and CMake `find_package` config files are advertised (being
  created as necessary) so that package resolution happens the same as if
  they were OS installed.

Exception: on Linux, zlib is not shipped as a shared library. The system zlib
leaves its base API (`gzgets`, `deflate`, ...) unversioned. The dynamic linker
binds such a reference to ROCm's default-version definition, so symbol
versioning cannot keep a shared ROCm zlib private
([#10488](https://github.com/ROCm/TheRock/issues/10488)). zlib is built as a
static archive with hidden symbols (`.a` only), and each library that uses it
links a private copy that it does not export (see [zlib](#zlib)).

In order for this setup to work, a number of conventions need to be followed
project wide:

- Sub-projects should declare their use of a sysdep by including one or more of
  the global variables in their `RUNTIME_DEPS` (these will be empty if
  bundling is not enabled or supported for the target OS):
  - `THEROCK_BUNDLED_BZIP2`
  - `THEROCK_BUNDLED_ELFUTILS`
  - `THEROCK_BUNDLED_HWLOC`
  - `THEROCK_BUNDLED_LIBCAP`
  - `THEROCK_BUNDLED_LIBDRM`
  - `THEROCK_BUNDLED_LIBICONV`
  - `THEROCK_BUNDLED_LIBLZMA`
  - `THEROCK_BUNDLED_LIBMNL`
  - `THEROCK_BUNDLED_LIBNL`
  - `THEROCK_BUNDLED_LIBXML2`
  - `THEROCK_BUNDLED_LTTNG_TOOLS`
  - `THEROCK_BUNDLED_LTTNG_UST`
  - `THEROCK_BUNDLED_NUMACTL`
  - `THEROCK_BUNDLED_POPT`
  - `THEROCK_BUNDLED_SQLITE3`
  - `THEROCK_BUNDLED_USERSPACE_RCU`
  - `THEROCK_BUNDLED_UTIL_LINUX`
  - `THEROCK_BUNDLED_ZLIB`
  - `THEROCK_BUNDLED_ZSTD`
- Sub-projects must arrange for any libraries that depend on these to add the
  RPATH `lib/rocm_sysdeps/lib`.
- All projects should use the same package resolution technique (see below).

## Canonical Way to Depend

Per usual with CMake and the proliferation of operating systems, there is no
one true way to depend on a library. In general, if common distributions make
a library available via `find_package(foo CONFIG)`, we prefer that mechanism
be used consistently.

Implementation notes for each library is below:

## BZip2

- Canonical method: `find_package(BZip2)`
- Import library: `BZip2::BZip2`
- Alternatives: None (some OS vendors will provide alternatives but the source
  distribution of bzip2 has no opinion)

## Expat

- Canonical method: `find_package(expat)`
- Import library: `expat::expat`

## GMP

- Canonical method: `find_package(gmp)`
- Import library: `gmp::gmp`

## hwloc

- Canonical method: `find_package(hwloc CONFIG)`
- Import library: `hwloc::hwloc`

## ELFUTILS

Supported sub-libraries: `libelf`, `libdw`.

### libelf

- Canonical method: `find_package(LibElf)`
- Import library: `elf::elf`
- Alternatives: `pkg_check_modules(ELF libelf)`

### libdw

- Canonical method: `find_package(libdw)`
- Import library: `libdw::libdw`
- Alternatives: `pkg_check_modules(DW libdw)`

## libcap

Provides Linux capabilities for privileged operations (used by RDC).

- Canonical method: `find_package(Libcap)`
- Import library: `Libcap::Libcap`
- Alternatives: `pkg_check_modules(LIBCAP libcap)` or direct linking (used by RDC)

## libdrm

Supported sub-libraries: `libdrm`, `libdrm_amdgpu`

### libdrm

- Canonical method: `pkg_check_modules(DRM REQUIRED IMPORTED_TARGET libdrm)`
- Import library: `PkgConfig::DRM`
- Vars: `DRM_INCLUDE_DIRS`

### libdrm_amdgpu

- Canonical method: `pkg_check_modules(DRM_AMDGPU REQUIRED IMPORTED_TARGET libdrm_amdgpu)`
- Import library: `PkgConfig::DRM_AMDGPU`
- Vars: `DRM_AMDGPU_INCLUDE_DIRS`

## libiconv

Windows only: Linux has iconv in its C library.

- Canonical method: `find_package(iconv)`
- Import library: `iconv::iconv`

## liblzma

- Canonical method: `find_package(LibLZMA)`
- Import library: `LibLZMA::LibLZMA`
- Alternatives: `pkg_check_modules(LZMA liblzma)`

## libmnl

Minimal netlink library for low-level netlink socket operations (used by amdsmi).

- Canonical method: `find_package(libmnl CONFIG)`
- Import library: `libmnl::libmnl`
- Alternatives: `pkg_check_modules(LIBMNL REQUIRED IMPORTED_TARGET libmnl)`
- Note: Provides minimalist netlink socket interface, typically used as a dependency for libnl

## libnl

Netlink protocol library suite providing high-level interfaces for Linux kernel netlink sockets (used by amdsmi).

Supported sub-libraries: `libnl` (core), `libnl-genl` (generic netlink)

### Core libnl

- Canonical method: `find_package(libnl CONFIG)`
- Import library: `libnl::libnl`
- Alternatives: `pkg_check_modules(LIBNL3 REQUIRED IMPORTED_TARGET libnl-3.0)`

### Generic netlink (libnl-genl)

- Canonical method: `find_package(libnl CONFIG)` (provides `libnl::genl`)
- Import library: `libnl::genl`
- Alternatives: `pkg_check_modules(LIBNL3_GENL REQUIRED IMPORTED_TARGET libnl-genl-3.0)`
- Dependencies: Automatically links `libnl::libnl`

## libxml2

XML parsing, a dependency of LTTng-tools (session save and load). Built with the LTTng
feature group (`-DTHEROCK_ENABLE_LTTNG=ON`), without Python bindings, ICU, compression or
readline; the `xmllint` and `xmlcatalog` tools are not shipped.

- Canonical method: `pkg_check_modules(LIBXML2 REQUIRED IMPORTED_TARGET libxml-2.0)`
- Import library: `PkgConfig::LIBXML2`

## LTTng-tools

The LTTng session daemon (`lttng-sessiond`), consumer daemon (`lttng-consumerd`), relay
daemon (`lttng-relayd`), the `lttng` command and `liblttng-ctl`, which controls sessions.
The out-of-process collector starts a private session daemon and records the runtimes'
trace events with it, so the daemon matches the bundled LTTng-UST. Built with the LTTng
feature group (`-DTHEROCK_ENABLE_LTTNG=ON`), with its dependencies (LTTng-UST,
userspace-rcu, popt, libxml2). User-space tracing only: kernel tracing (kmod) is not built.

- Canonical method: `pkg_check_modules(LTTNG_CTL REQUIRED IMPORTED_TARGET lttng-ctl)`
- Import library: `PkgConfig::LTTNG_CTL`
- Programs: `lib/rocm_sysdeps/bin/lttng`, `lttng-sessiond`, `lttng-relayd`;
  `lib/rocm_sysdeps/lib/lttng/libexec/lttng-consumerd`. They find the bundled libraries
  through their RPATH.
- Note: the session daemon has build-time paths compiled in, which do not exist once
  installed. Start it with
  `--consumerd64-path=<rocm>/lib/rocm_sysdeps/lib/lttng/libexec/lttng-consumerd` (or set
  `LTTNG_CONSUMERD64_BIN`) and with
  `LTTNG_SESSION_CONFIG_XSD_PATH=<rocm>/lib/rocm_sysdeps/share/xml/lttng`: without the
  session schema it exits at start ("XSD parsing failed").

## LTTng-UST

The LTTng userspace tracer, used by the HIP/HSA curated tracepoint providers.
Optional and **off by default** — enable with `-DTHEROCK_ENABLE_LTTNG=ON`
(which also builds its userspace-rcu dependency). Only the default C/C++
libraries are built; the Java (JNI) and Python agents are not. When toggling
this in an existing build tree, also pass `-DTHEROCK_RESET_FEATURES=ON` once so
the cached artifact-feature flags pick up the group change (see the development
guide).

- Canonical method: `pkg_check_modules(LTTNG_UST REQUIRED IMPORTED_TARGET lttng-ust)`
- Import library: `PkgConfig::LTTNG_UST`
- Vars: `LTTNG_UST_INCLUDE_DIRS`
- Alternatives: `pkg_check_modules(LTTNG_UST_CTL REQUIRED IMPORTED_TARGET lttng-ust-ctl)`
  for the control (`liblttng-ust-ctl`) library.
- Note: liblttng-ust links `-ldl`; consumers loading tracepoint providers at
  runtime should add the `lib/rocm_sysdeps/lib` RPATH.

## MPFR

- Canonical method: `find_package(mpfr)`
- Import library: `mpfr::mpfr`

## NCurses

- Canonical method: `find_package(ncurses)`
- Import library: `ncurses::ncurses`

### numactl

Provides the `libnuma` library. Tools are not included in bundled sysdeps.

- Canonical method: `find_package(NUMA)`
- Import library: `numa::numa`
- Vars: `NUMA_INCLUDE_DIRS`, `NUMA_INCLUDE_LIBRARIES` (can be used to avoid
  a hard-coded dep on `numa::numa`, which seems to vary across systems)
- Alternatives: `pkg_check_modules(NUMA numa)`

## popt

Command-line option parsing, a dependency of LTTng-tools (the `lttng` command). Built with
the LTTng feature group (`-DTHEROCK_ENABLE_LTTNG=ON`).

- Canonical method: `pkg_check_modules(POPT REQUIRED IMPORTED_TARGET popt)`
- Import library: `PkgConfig::POPT`

## simde

SIMDe (SIMD Everywhere) is a header-only portability library for SIMD intrinsics.

- Canonical method: `pkg_check_modules(simde REQUIRED IMPORTED_TARGET simde)`
- Import library: `PkgConfig::simde`
- Vars: `simde_INCLUDE_DIRS`
- Alternatives: none
- Note: Header-only library, provides portable SIMD intrinsics (SSE, AVX, NEON, etc.)

## sqlite3

- Canonical method: `find_package(SQLite3)`
- Import library: `SQLite::SQLite3`
- Alternatives: none

## TraceLogging

The LTTng flavour of [TraceLogging](https://github.com/microsoft/tracelogging)
(`TraceLoggingProvider.h` and the static `lttngh` library), with which the HIP
and HSA runtimes write their API trace events through liblttng-ust. Built with
the LTTng feature group (`-DTHEROCK_ENABLE_LTTNG=ON`), Linux only; on Windows
the same header comes from the Windows SDK.

- Canonical method: `find_package(tracelogging CONFIG)`
- Import library: `tracelogging::tracelogging`
- Dependencies: links liblttng-ust and liblttng-ust-tracepoint (see LTTng-UST
  above); the package config finds them itself.

## util-linux

Provides the `libmount` (mount table parsing/manipulation) and `libblkid`
(block device identification) shared libraries. The full util-linux project
ships many more utilities and libraries, but TheRock only builds these two.

Note: `libmount` links `libblkid` transitively, so consumers that only use
`libmount` typically do not need to depend on `libblkid` directly.

### libmount

- Canonical method: `pkg_check_modules(LIBMOUNT REQUIRED IMPORTED_TARGET mount)`
- Import library: `PkgConfig::LIBMOUNT`
- Alternatives: none

### libblkid

- Canonical method: `pkg_check_modules(LIBBLKID REQUIRED IMPORTED_TARGET blkid)`
- Import library: `PkgConfig::LIBBLKID`
- Alternatives: none

## userspace-rcu

Userspace RCU (liburcu), a dependency of LTTng-UST. Built as part of the same
optional `-DTHEROCK_ENABLE_LTTNG=ON` feature group. lttng-ust resolves it via
pkg-config (headers / static inlines only — there is no `DT_NEEDED` on liburcu),
so it is not usually depended on directly.

- Canonical method: `pkg_check_modules(URCU REQUIRED IMPORTED_TARGET liburcu)`
- Import library: `PkgConfig::URCU`
- Alternatives: the flavored variants ship their own `.pc` files
  (`liburcu-bp`, `liburcu-cds`, `liburcu-mb`, `liburcu-memb`, `liburcu-qsbr`,
  `liburcu-signal`).

## zlib

- Canonical method: `find_package(ZLIB)`
- Import library: `ZLIB::ZLIB`
- Alternatives: `pkg_check_modules(ZLIB zlib)`
- Note: on Linux the `ZLIB::ZLIB` target is static: `librocm_sysdeps_z.a`,
  built with hidden symbols, so each consumer links a private copy and never
  exports the zlib API to other libraries in the process (see
  [Sysdeps](#sysdeps)). No `librocm_sysdeps_z.so` is shipped. On Windows
  `ZLIB::ZLIB` is also the static library, and `rocm_sysdeps_z.dll` is still
  built for rocgdb.

## zstd

- Canonical method: `find_package(zstd)`
- Import library: `zstd::libzstd` (preferred - INTERFACE target that wraps the concrete library)
- Alternatives:
  - `zstd::libzstd_shared` - explicit shared library target
  - `pkg_check_modules(ZSTD libzstd)`
- Note: Upstream zstd's CMake install generates both `zstd::libzstd` (INTERFACE) and
  `zstd::libzstd_shared` (SHARED IMPORTED). The INTERFACE target forwards to the
  appropriate concrete target, abstracting static vs shared selection. Prefer
  `zstd::libzstd` for new code.
