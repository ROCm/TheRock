# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Not CMAKE_CXX_FLAGS: this runs before it is initialised and would drop the toolchain flags.
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:--offload-compress>)
