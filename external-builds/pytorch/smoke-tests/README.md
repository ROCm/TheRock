# PyTorch Smoke Tests

This repository contains a set of basic smoke tests for verifying fundamental PyTorch tensor operations. These tests ensure that basic matrix operations function correctly, but they are **not exhaustive PyTorch tests**.

## Disclaimer

⚠️ **These tests are not full PyTorch tests.** They are designed as quick checks for basic tensor operations and do not replace comprehensive testing of PyTorch functionalities.

## Test Overview

The following operations are covered in these smoke tests:

- **Matrix Multiplication (`torch.mm`)**
- **Batch Matrix Multiplication (`torch.bmm`)**
- **Matrix Multiplication using `@` operator**
- **Element-wise Multiplication (`*`)**
- **Matrix Transposition (`torch.t`)**
- **Dot Product (`torch.dot`)**
- **Matrix-Vector Multiplication (`torch.mv`)**
- **General Matrix Multiplication (`torch.matmul`)**
- **Convolution (`torch.conv2d` and `torch.nn.functional.conv_transpose2d`)**
- **Scaled Dot-Product Attention (`torch.nn.functional.scaled_dot_product_attention`)**

## Scaled Dot-Product Attention (SDPA)

`TestSDPA` is a representative smoketest for fused scaled dot-product attention,
a core operation for modern ML workloads. On ROCm, the fused FLASH_ATTENTION and
EFFICIENT_ATTENTION backends dispatch to AOTriton kernels whose usability depends
on how the wheel was built and packaged: a wheel that ships mismatched kernel
images can fail at kernel launch time with only a deferred error, or can even
return an incorrect finite output without raising at all
([#7315](https://github.com/ROCm/TheRock/issues/7315),
[#7992](https://github.com/ROCm/TheRock/issues/7992)).

Each test forces a single fused backend with `torch.nn.attention.sdpa_kernel`,
preventing a silent fallback to MATH. `test_fused_sdpa` skips itself entirely
for wheels built without Triton: `build_prod_wheels.py` then turns
`USE_FLASH_ATTENTION`/`USE_MEM_EFF_ATTENTION` off, and the resulting wheel has
no AOTriton kernels to validate. Otherwise the tests first apply the same
AOTriton architecture-family policy as `build_prod_wheels.py`: gfx1030 and
other unsupported families are skipped. On the known expected targets gfx942 and
gfx1151, both `flash_sdp_enabled()` and `mem_efficient_sdp_enabled()` (for
their corresponding cases), as well as input-level `can_use_*` eligibility,
must pass or the test **fails**. This catches accidental disablement. Other
AOTriton-family targets skip an individually disabled or ineligible backend,
but must pass the correctness check whenever it can run. A kernel whose launch fails because
of mismatched images can instead return an incorrect finite output without
raising; the check of the BF16 output against an independent CPU FP32 reference
computed from the same BF16-quantized inputs (`atol=rtol=0.03` covers BF16
rounding on the tested shapes) is what detects that failure. Covered
configurations, all BF16:

- FLASH_ATTENTION, Q/K/V `[1, 2, 16, 64]`, no mask
- EFFICIENT_ATTENTION, Q/K/V `[1, 2, 16, 64]`, additive bias
- EFFICIENT_ATTENTION, Q/K/V `[54, 12, 196, 64]`, additive bias (a larger
  vision-transformer-shaped input)

`test_large_head_dim` covers head dims above 256 (Q/K/V `[1, 1, 256, hd]`,
hd 288, 320, 384 and 512, FP16 and BF16), where AOTriton ships no kernels for
some targets (e.g. gfx11). Without a check in PyTorch, these returned
uninitialized output on gfx1151 instead of falling back to MATH
([#6561](https://github.com/ROCm/TheRock/issues/6561)). The default case runs
`scaled_dot_product_attention` without forcing a backend, so whichever backend
the dispatcher selects must be correct. The FLASH_ATTENTION and
EFFICIENT_ATTENTION cases force the backend only where `can_use_*` accepts the
inputs, and skip otherwise. Both are compared with the same CPU FP32 reference
and tolerance as above.

Not covered: forcing the MATH backend, other dtypes in the fixed-shape cases,
backward passes, performance, and comprehensive attention configurations.
Broader coverage is planned by running pytorch's own `test_transformers.py`
([#9641](https://github.com/ROCm/TheRock/issues/9641)).

Run against an installed ROCm torch wheel with the standard runner (see
`run_pytorch_smoke_tests.py` for options):

```bash
# Pass your GPU family, e.g. gfx1100 or gfx1151 (both validated on Windows):
python external-builds/pytorch/run_pytorch_smoke_tests.py --amdgpu-family gfx1100 -- -v -k fused_sdpa
```
