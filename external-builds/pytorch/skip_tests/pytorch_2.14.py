# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# These skips are limited to failures reproduced with release/2.14 by the
# AIPYTORCH-1609 cross-architecture validation. Other refs are validated
# separately instead of inheriting version-specific exclusions.
skip_tests = {
    "windows": {
        "transformers": [
            # Fails fake-tensor execution on every validated Windows family.
            "test_transformer_encoder_layer_fwd_fake_cuda",
        ],
    },
    "linux-gfx1101": {
        "transformers": [
            # Produces non-finite fp16 output on gfx1101.
            "test_multiheadattention_fastpath_fp16_head_dim_alignment_cuda",
        ],
    },
    "linux-gfx1200": {
        "transformers": [
            # Produces non-finite fp16 output on gfx1200.
            "test_multiheadattention_fastpath_fp16_head_dim_alignment_cuda",
        ],
    },
}
