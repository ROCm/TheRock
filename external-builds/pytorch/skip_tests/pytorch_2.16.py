# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

skip_tests = {
    "common": {
        "cuda": [
            # New in 2.16. Hangs on gfx94X past the pytest timeout, so the test
            # step times out before the remaining files run. Passes upstream on
            # ROCm 10.2. Remove once
            # https://github.com/ROCm/TheRock/issues/10773 is fixed.
            "test_gds_async_stream_ordered",
        ],
    },
}
