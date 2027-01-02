#!/bin/bash
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Reads the data/amdgpu.ids file and replaces the amdgpu/amdgpu_asic_id.c file
# with a fully inlined table that does not need to consult a fixed place on
# the filesystem.
#
# A top-level (2-ID) device_id,revision_id entry may be followed by indented
# subsystem (4-ID) child lines: subsystem_vendor_id,subsystem_device_id,name.
# Those are inlined too and matched against the board's live
# subsystem_vendor_id/subsystem_device_id the same way upstream's file-based
# amdgpu_asic_id.c does (gated on has_subsys_id, first match wins) -- see
# patch_amdgpu_ids.py for why amdgpu.ids itself can carry these child lines.

set -euo pipefail

SOURCE_DIR="${1:?Expected source directory}"

# Strips a leading 0x/0X prefix, if any, so callers can always add exactly
# one when formatting a C hex literal -- upstream's own file-based parser
# accepts hex IDs written either way (strtoul with base 16), so a hand-
# edited amdgpu.ids could legitimately have one.
strip_0x_prefix() {
  local value="$1"
  if [[ "$value" =~ ^0[xX](.+)$ ]]; then
    printf '%s' "${BASH_REMATCH[1]}"
  else
    printf '%s' "$value"
  fi
}

generate() {
  echo '
#include <ctype.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "amdgpu_drm.h"
#include "amdgpu_internal.h"
struct inline_amdgpu_id {
  uint32_t did;
  uint32_t rid;
  const char *name;
  size_t child_start;
  size_t child_count;
};
struct inline_amdgpu_subsystem_id {
  uint32_t svid;
  uint32_t sdid;
  const char *name;
};
'

  local entry_did=() entry_rid=() entry_name=()
  local entry_child_start=() entry_child_count=()
  local child_svid=() child_sdid=() child_name=()
  local current=-1

  # Syntax: device_id,  revision_id,  product_name
  # A line indented with a space or tab is a subsystem child of the entry
  # that precedes it: subsystem_vendor_id,  subsystem_device_id,  product_name
  # Fields are separated by {comma} {tab}.
  while IFS= read -r line; do
    if [[ "$line" =~ ^# ]]; then
      # Skip comment lines.
      continue
    fi

    if [[ "$line" =~ ^[[:space:]] ]]; then
      # Subsystem child line of the most recently seen top-level entry.
      [[ "$line" =~ ^[[:space:]]*(.*)$ ]]
      content="${BASH_REMATCH[1]}"
      if [[ -z "$content" || "${content:0:1}" == "#" ]]; then
        # Blank or comment line between children -- ignore, same as upstream.
        continue
      fi
      if [[ "$current" -lt 0 ]]; then
        # Indented line before any 2-ID entry -- ignore, same as a comment.
        continue
      fi
      IFS=$',\t' read -ra parts <<< "$content"
      if [[ ${#parts[@]} != 3 ]]; then
        continue
      fi
      child_svid+=("$(strip_0x_prefix "${parts[0]// /}")")
      child_sdid+=("$(strip_0x_prefix "${parts[1]// /}")")
      child_name+=("${parts[2]}")
      entry_child_count[current]=$(( entry_child_count[current] + 1 ))
      continue
    fi

    IFS=$',\t' read -ra parts <<< "$line"
    if [[ ${#parts[@]} != 3 ]]; then
      # Skip any lines that are not three fields. This also skips blanks and
      # the file version leading line.
      continue
    fi
    entry_did+=("$(strip_0x_prefix "${parts[0]// /}")")
    entry_rid+=("$(strip_0x_prefix "${parts[1]// /}")")
    entry_name+=("${parts[2]}")
    # This entry's children (if any) will be appended next, starting at the
    # current end of the children list.
    entry_child_start+=("${#child_svid[@]}")
    entry_child_count+=(0)
    current=$(( ${#entry_did[@]} - 1 ))
  done < "${SOURCE_DIR}/data/amdgpu.ids"

  echo 'static struct inline_amdgpu_subsystem_id inline_amdgpu_subsystem_ids[] = {'
  for i in "${!child_svid[@]}"; do
    echo "  {0x${child_svid[i]}, 0x${child_sdid[i]}, \"${child_name[i]}\"},"
  done
  if [[ ${#child_svid[@]} -eq 0 ]]; then
    # An empty {} array initializer is a GNU/Clang extension, not standard
    # C11. Always emit a sentinel row -- with no subsystem overrides in
    # amdgpu.ids, SVID/SDID 0xFFFFFFFF can never match a real PCI device --
    # so this stays valid C regardless of how many overrides exist.
    echo '  {0xFFFFFFFF, 0xFFFFFFFF, ""},'
  fi
  echo '};'

  echo 'static struct inline_amdgpu_id inline_amdgpu_ids[] = {'
  for i in "${!entry_did[@]}"; do
    echo "  {0x${entry_did[i]}, 0x${entry_rid[i]}, \"${entry_name[i]}\", ${entry_child_start[i]}, ${entry_child_count[i]}},"
  done
  echo '};'

  # And export a lookup function.
  echo '
void amdgpu_parse_asic_ids(struct amdgpu_device *dev) {
  const size_t count = sizeof inline_amdgpu_ids / sizeof inline_amdgpu_ids[0];
  for (size_t i = 0; i < count; ++i) {
    if (inline_amdgpu_ids[i].did != dev->info.asic_id ||
        inline_amdgpu_ids[i].rid != dev->info.pci_rev_id)
      continue;

    {
      // Trim leading whitespace/tabs.
      const char *name = inline_amdgpu_ids[i].name;
      while (isblank(*name)) name++;
      if (strlen(name) > 0)
        dev->marketing_name = strdup(name);
    }

    // Refine to a board-specific name if the live subsystem IDs match one of
    // this entry'\''s indented child lines, same as upstream file-based lookup.
    if (dev->has_subsys_id) {
      size_t start = inline_amdgpu_ids[i].child_start;
      size_t end = start + inline_amdgpu_ids[i].child_count;
      for (size_t j = start; j < end; ++j) {
        if (inline_amdgpu_subsystem_ids[j].svid != dev->subsystem_vendor_id ||
            inline_amdgpu_subsystem_ids[j].sdid != dev->subsystem_device_id)
          continue;
        const char *name = inline_amdgpu_subsystem_ids[j].name;
        while (isblank(*name)) name++;
        if (strlen(name) > 0) {
          free(dev->marketing_name);
          dev->marketing_name = strdup(name);
        }
        break;
      }
    }
    break;
  }
}
'
}

generate > "${SOURCE_DIR}/amdgpu/amdgpu_asic_id.c"
