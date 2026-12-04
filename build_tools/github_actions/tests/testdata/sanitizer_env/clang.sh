#!/bin/sh
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Model clang's -print-file-name query using the installed fixture's runtime.
if [ "$1" = "-print-prog-name=llvm-symbolizer" ]; then
  printf '%s\n' "${0%/*}/llvm-symbolizer"
  exit 0
fi
IFS= read -r runtime < "${0%/*}/runtime-path"
name=${1#-print-file-name=}
if [ "$name" = "${runtime##*/}" ]; then
  printf '%s\n' "$runtime"
else
  printf '%s\n' "$name"
fi
