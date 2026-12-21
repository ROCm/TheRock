# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# FLAGS.cmake
# Central registry of build flags for TheRock.
#
# Each flag creates a THEROCK_FLAG_${NAME} cache variable that can be
# controlled via -DTHEROCK_FLAG_<NAME>=ON|OFF on the cmake command line.
#
# See docs/development/flags.md for documentation on this system.

include(therock_flag_utils)

###############################################################################
# Flag declarations
###############################################################################

# Build flag infrastructure conformance canaries. These are consumed by the
# unconditional aux-overlay compile check. They deliberately exercise both
# BOOL values and INTEGER serialization. Do not remove or repurpose them.
therock_declare_flag(
  NAME ROCM_BUILD_FLAGS_CANARY_BOOL_FALSE
  TYPE BOOL
  DEFAULT_VALUE OFF
  DESCRIPTION "Build flag infrastructure false-value conformance canary"
)

therock_declare_flag(
  NAME ROCM_BUILD_FLAGS_CANARY_BOOL_TRUE
  TYPE BOOL
  DEFAULT_VALUE ON
  DESCRIPTION "Build flag infrastructure true-value conformance canary"
)

therock_declare_flag(
  NAME ROCM_BUILD_FLAGS_CANARY_INTEGER_NEGATIVE
  TYPE INTEGER
  DEFAULT_VALUE -17
  VALID_VALUES -17
  DESCRIPTION "Build flag infrastructure integer conformance canary"
)

therock_declare_flag(
  NAME KPACK_SPLIT_ARTIFACTS
  DEFAULT_VALUE ON
  DESCRIPTION "Split target-specific artifacts into generic and arch-specific components"
)

therock_declare_flag(
  NAME HIPDNN_ENABLE_SDPA
  DEFAULT_VALUE ON
  DESCRIPTION "Enable SDPA (Scaled Dot-Product Attention) support in hipDNN"
  CMAKE_VARS
    HIPDNN_ENABLE_SDPA=ON
  SUB_PROJECTS
    hipDNN
    hipkernelprovider
)

therock_declare_flag(
  NAME HIPBLASLTPROVIDER_ENABLE_MX_GEMM
  DEFAULT_VALUE ON
  DESCRIPTION "Enable MX (microscaling) data-type support for GEMM in the hipDNN hipBLASLt provider"
  CMAKE_VARS
    HIPBLASLTPROVIDER_ENABLE_MX_GEMM=ON
  SUB_PROJECTS
    hipblasltprovider
)

therock_declare_flag(
  NAME HIPKERNELPROVIDER_ENABLE_ROCKE
  DEFAULT_VALUE OFF
  DESCRIPTION "Build the rocKE engine and smoke tests in hip-kernel-provider"
  CMAKE_VARS
    HIPKERNELPROVIDER_ENABLE_ROCKE=ON
  SUB_PROJECTS
    hipkernelprovider
)

# FlyDSL's prebuilt kernels for the hip-kernel-provider's kernel ingestor
# (rocm-libraries dnn-providers/hip-kernel-provider/flydsl/). The option is OFF
# in rocm-libraries; this flag turns it on, and turning the flag off is how
# TheRock switches FlyDSL off. Takes effect only with
# HIPDNN_ENABLE_KERNEL_INGESTOR.
therock_declare_flag(
  NAME HIPKERNELPROVIDER_ENABLE_FLYDSL
  DEFAULT_VALUE ON
  DESCRIPTION "Pack the prebuilt FlyDSL kernels for the hip-kernel-provider's kernel ingestor"
  CMAKE_VARS
    HIPKERNELPROVIDER_ENABLE_FLYDSL=ON
  SUB_PROJECTS
    hipkernelprovider
)

# jitkc, hipDNN's JIT kernel compiler, and its engines in the hip-kernel-provider
# (rocm-libraries dnn-providers/hip-kernel-provider/jitkc/). The option is OFF in
# rocm-libraries and this flag turns it on. Takes effect only with
# HIPDNN_ENABLE_KERNEL_INGESTOR.
therock_declare_flag(
  NAME HIPKERNELPROVIDER_ENABLE_JITKC
  DEFAULT_VALUE OFF
  DESCRIPTION "Build jitkc and its engines, with their build-time AOT kernels, in the hip-kernel-provider"
  CMAKE_VARS
    HIPKERNELPROVIDER_ENABLE_JITKC=ON
  SUB_PROJECTS
    hipkernelprovider
)

# Gates the generic kernel ingestor platform described in RFC 0017:
# rocm-libraries/projects/hipdnn/docs/rfcs/0017_UniversalKernelDescriptor.md
therock_declare_flag(
  NAME HIPDNN_ENABLE_KERNEL_INGESTOR
  DEFAULT_VALUE ON
  DESCRIPTION "Enable the generic kernel ingestor build-time logic in hipDNN (dynamic engine loading, kpack bundling/packaging) and its providers"
  CMAKE_VARS
    HIPDNN_ENABLE_KERNEL_INGESTOR=ON
  SUB_PROJECTS
    hipDNN
    hipkernelprovider
)

therock_declare_flag(
  NAME MIOPEN_ENABLE_HIPDNN_WRAPPER
  DEFAULT_VALUE ON
  DESCRIPTION "Build MIOpen as a public wrapper (libMIOpen.so) over a private implementation library (libMIOpen_private.so), with optional runtime forwarding to hipDNN. See rocm-libraries MIOpen RFC 0001."
  CMAKE_VARS
    MIOPEN_ENABLE_HIPDNN_WRAPPER=ON
  SUB_PROJECTS
    MIOpen
)

therock_declare_flag(
  NAME HIPDNN_ENABLE_CUDNN_COMPATIBILITY
  DEFAULT_VALUE ON
  DESCRIPTION "Build hipDNN including the cuDNN compatibility wrapper.  Please see hipDNN RFC 0012."
  CMAKE_VARS
    HIPDNN_ENABLE_CUDNN_COMPATIBILITY=ON
  SUB_PROJECTS
    hipDNN
)

therock_declare_flag(
  NAME STAMP_LIBRARY_GIT_VERSIONS
  DEFAULT_VALUE OFF
  DESCRIPTION "Stamp library git revisions into generated version metadata"
  ISSUE https://github.com/ROCm/TheRock/issues/5009
  GLOBAL_PROPAGATE_FLAG
)

therock_declare_flag(
  NAME INCLUDE_HRX
  DEFAULT_VALUE OFF
  DESCRIPTION "Include experimental HRX runtime in core-runtime"
)

therock_declare_flag(
  NAME HSA_WINDOWS_SHARED_RUNTIME
  DEFAULT_VALUE OFF
  DESCRIPTION "Emit ROCR-Runtime and rocminfo from core-runtime on Windows"
)

therock_declare_flag(
  NAME ROCGDB_WINDOWS
  DEFAULT_VALUE OFF
  DESCRIPTION "Build rocgdb and the autotools sysdeps it links on Windows, which needs MSYS2"
)

therock_declare_flag(
  NAME LLVM_ENABLE_ASSERTIONS
  DEFAULT_VALUE OFF
  DESCRIPTION "Build amd-llvm with LLVM assertions enabled. In CI costs roughly 20% more build time overall and up to 35% on device-heavy stages."
  ISSUE "https://github.com/ROCm/TheRock/pull/6102"
  CMAKE_VARS
    LLVM_ENABLE_ASSERTIONS=ON
  SUB_PROJECTS
    amd-llvm
)

therock_declare_flag(
  NAME WINDOWS_DRIVER_BUILD
  DEFAULT_VALUE OFF
  DESCRIPTION "Windows: build for the AMD driver package"
  GLOBAL_PROPAGATE_FLAG
)

# RFC0018 flag metadata (recorded here as a comment until therock_declare_flag
# grows dedicated OWNER/CREATED/EXPIRES/STAGE keywords; see
# docs/rfcs/RFC0018-Feature-Flag-Lifecycle-and-Canary-Promotion.md):
#   OWNER    prim-team
#   CREATED  2026-10-21
#   EXPIRES  2027-04-21
#   STAGE    default-on
# Build-time flag: changes build topology, install layout and artifacts, so it
# cannot be a runtime flag. ON builds the unified hipCCL superbuild; OFF is the
# kill switch back to the legacy separate subprojects (no PR revert needed).
therock_declare_flag(
  NAME BUILD_HIPCCL
  TYPE BOOL
  DEFAULT_VALUE ON
  DESCRIPTION "Build rocPRIM/hipCUB/rocThrust together as the unified hipCCL superbuild (rocm-libraries projects/hipccl/hipccl3) instead of the legacy separate subprojects. OFF builds the legacy subprojects."
  ISSUE AIPRIMS-251
)

# RFC0018 flag metadata (recorded here as a comment until therock_declare_flag
# grows dedicated OWNER/CREATED/EXPIRES/STAGE keywords):
#   OWNER    rocm-fortran-maintainers
#   CREATED  2026-11-24
#   EXPIRES  2027-05-24
#   STAGE    default-off
# Builds and tests the Fortran bindings of rocm-systems and rocm-libraries
# (bindings/fortran/, see RFC0015). Once they have landed in TheRock and in the
# CI of both monorepos, this becomes a THEROCK_ENABLE_FORTRAN_BINDINGS option
# again.
therock_declare_flag(
  NAME FORTRAN_BINDINGS
  TYPE BOOL
  DEFAULT_VALUE OFF
  DESCRIPTION "Build and test the Fortran bindings from bindings/fortran in rocm-systems and rocm-libraries"
)

# RFC0018 flag metadata (recorded here as a comment until therock_declare_flag
# grows dedicated OWNER/CREATED/EXPIRES/STAGE keywords):
#   OWNER    skc7
#   CREATED  2026-12-21
#   EXPIRES  2027-06-21
#   STAGE    default-off
# The early AlwaysInliner pass in amd-llvm runs out of memory or hangs on CK
# when it is also built with -mllvm -amdgpu-early-inline-all=true and
# -mllvm -amdgpu-function-calls=false. Turn this on together with the
# compiler bump that brings in that pass; turning it off restores the flags.
therock_declare_flag(
  NAME AMDGPU_NO_EARLY_INLINE_ALL
  TYPE BOOL
  DEFAULT_VALUE OFF
  DESCRIPTION "Build composable_kernel without -mllvm -amdgpu-early-inline-all=true and -mllvm -amdgpu-function-calls=false"
  ISSUE LCOMPILER-2589
  CMAKE_VARS
    CK_USE_AMDGPU_EARLY_INLINE_ALL=OFF
  SUB_PROJECTS
    composable_kernel
)

###############################################################################
# Branch-specific flag overrides.
# BRANCH_FLAGS.cmake is .gitignored on main but can be committed on
# integration branches to change default flag values via
# therock_override_flag_default().
###############################################################################
include("${CMAKE_CURRENT_SOURCE_DIR}/BRANCH_FLAGS.cmake" OPTIONAL)
include("${CMAKE_CURRENT_BINARY_DIR}/cmake/therock_branch_config.cmake" OPTIONAL)
if(COMMAND therock_apply_branch_config_flags)
  therock_apply_branch_config_flags()
endif()

###############################################################################
# Finalize all flags and report.
###############################################################################
therock_finalize_flags()
therock_report_flags()
