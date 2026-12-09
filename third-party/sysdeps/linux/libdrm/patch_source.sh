#!/usr/bin/bash
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

set -e

SOURCE_DIR="${1:?Source directory must be given}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRM_MESON_BUILD="$SOURCE_DIR/meson.build"
AMDGPU_MESON_BUILD="$SOURCE_DIR/amdgpu/meson.build"
VERSION_LDS="$SCRIPT_DIR/version.lds"
echo "Patching sources..."

# Replace 'drm' in library() block with 'rocm_sysdeps_drm'
sed -i -E "/libdrm[[:space:]]*=[[:space:]]*library\(/,/\)/ s/^([[:space:]]*)'drm'[[:space:]]*,/\1'rocm_sysdeps_drm',/" "$DRM_MESON_BUILD"
# Remove libdrm from pkg.generate block, otherwise it will add '-lrocm_sysdeps_drm to the pkgconfig file
sed -i "/pkg\.generate\s*(/,/)/ s/\blibdrm,\s*//" "$DRM_MESON_BUILD"
# Add libraries tag to pkg.generate block
sed -i "/pkg\.generate\s*(/a\  libraries : ['-L\${libdir}', '-ldrm']," $DRM_MESON_BUILD
# Replace 'drm_amdgpu' in library() block with 'rocm_sysdeps_drm_amdgpu'
sed -i -E "/libdrm_amdgpu[[:space:]]*=[[:space:]]*library\(/,/\)/ s/^([[:space:]]*)'drm_amdgpu'[[:space:]]*,/\1'rocm_sysdeps_drm_amdgpu',/" "$AMDGPU_MESON_BUILD"
# Remove libdrm_amdgpu from pkg.generate block, otherwise it will add '-lrocm_sysdeps_drm_amdgpu to the pkgconfig file
sed -i "/pkg\.generate\s*(/,/)/ s/\blibdrm_amdgpu,\s*//" "$AMDGPU_MESON_BUILD"
# Add libraries tag to pkg.generate block
sed -i "/pkg\.generate\s*(/a\  libraries : ['-L\${libdir}', '-ldrm_amdgpu']," $AMDGPU_MESON_BUILD

# Apply symbol versioning to the library targets instead of to the whole project.
# Passing -Wl,--version-script via LDFLAGS applies it to every link in the
# project, and meson duplicates such arguments in its compiler sanity check
# (1.12.0), which ld rejects with "duplicate version tag". Per-target link_args
# are not duplicated and are the correct scope for a version script anyway.
sed -i "/^libdrm = library($/,/^)$/ s|^\([[:space:]]*\)install : true,|\1link_args : ['-Wl,--version-script=$VERSION_LDS'],\n\1install : true,|" "$DRM_MESON_BUILD"
sed -i "/^libdrm_amdgpu = library($/,/^)$/ s|^\([[:space:]]*\)install : true,|\1link_args : ['-Wl,--version-script=$VERSION_LDS'],\n\1install : true,|" "$AMDGPU_MESON_BUILD"
for meson_build in "$DRM_MESON_BUILD" "$AMDGPU_MESON_BUILD"; do
  if ! grep -q -- "--version-script" "$meson_build"; then
    echo "ERROR: Failed to patch $meson_build with --version-script" >&2
    exit 1
  fi
done

# Add/update 2-ID and 4-ID (subsystem) device entries in amdgpu.ids. See
# patch_amdgpu_ids.py for why the parsing/mutation logic is Python rather
# than sed/awk: keeping a 2-ID entry's indented children attached when its
# name is replaced, and inserting/replacing 4-ID child lines in the right
# position, both need more state than a line-oriented text editor can track
# safely. The override data itself stays here so it's all in one place to
# review/edit.
#
# Upstream libdrm releases periodically add their own 2-ID entries for
# devices we've already listed below (sometimes with a stale or
# differently-cased name); each --two-id replaces the existing top-level
# line for that device/revision in place, or appends a new one.
#
# Test-only 4-ID overrides: each name is suffixed/prefixed with "4ID" so the
# override is unmistakable if it shows up in a marketing-name lookup.
# subsystem_vendor_id/subsystem_device_id are real hardware values where
# known; TODO placeholders must be filled in with real values read from the
# actual board (e.g. `lspci -nn` or
# /sys/bus/pci/devices/<BDF>/subsystem_{vendor,device}) -- never guessed.
AMDGPU_IDS="$SOURCE_DIR/data/amdgpu.ids"
"${Python3_EXECUTABLE:-python3}" "$SCRIPT_DIR/patch_amdgpu_ids.py" "$AMDGPU_IDS" \
  --two-id 7590 CF "AMD Radeon RX 9050" \
  --two-id 7590 DF "AMD Radeon RX 9050 4GB" \
  --two-id 75A8 00 "AMD Instinct MI350P" \
  --two-id 75B8 00 "AMD Instinct MI350P VF" \
  --two-id 7551 C1 "AMD Radeon AI PRO R9700S" \
  --two-id 7551 C8 "AMD Radeon AI PRO R9600 Series" \
  --four-id 740F 02 1002 0C34 "mi200-4ID" \
  --four-id 7551 C0 TODO TODO "4ID R9700" \
  --four-id 7551 C8 TODO TODO "4ID R9600" \
  --four-id 7449 00 TODO TODO "4ID W7800 48GB"
