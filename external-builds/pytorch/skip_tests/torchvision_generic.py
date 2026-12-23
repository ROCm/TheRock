# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torchvision tests skipped on every torchvision version.

Read by ../run_torchvision_tests.py rather than create_skip_tests.py. Same
layout as generic.py: section -> torchvision test module -> test names, where
"common" applies to every GPU and any other section to the GPU archs it is a
substring of ("gfx94" covers gfx942).
"""

skip_tests = {}
