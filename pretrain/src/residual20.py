"""Hopper projection and residual addition with the original two bf16 roundings.

Quack 0.3.9 exposes the accumulator tile before the output store. Specialize
that visit to match the full-width torch.addmm used by the model's W_o.
All four matrices are contiguous. No transpose or bypass copy is needed.
"""

from functools import lru_cache
from typing import Optional

import cutlass.cute as cute
from cutlass import BFloat16, Float32
from quack import gemm_tvm_ffi_utils as kernels
from quack.cute_dsl_utils import get_max_active_clusters
from quack.gemm_default_epi import GemmDefaultSm90


class RoundedProjection(GemmDefaultSm90):
    @cute.jit
    def epi_visit_subtile(
        self, params, epi_loop_tensors, tRS_rD: cute.Tensor, tRS_rC: Optional[cute.Tensor] = None
    ):
        product = tRS_rD.load().to(BFloat16).to(Float32)
        tRS_rD.store(product + tRS_rC.load().to(Float32))
        return None


@lru_cache(None)
def _projection():
    a, b, d, c, _, _, _, batch = kernels.make_fake_gemm_tensors(
        BFloat16, BFloat16, BFloat16, BFloat16, "k", "k", "n", "n"
    )
    fn = kernels.compile_gemm_kernel(
        RoundedProjection,
        BFloat16,
        (128, 160),
        (1, 2, 1),
        pingpong=True,
        persistent=True,
        gather_A=False,
        is_dynamic_persistent=False,
        device_capacity=(9, 0),
        mA=a,
        mB=b,
        mC=c,
        mD=d,
        epi_args=RoundedProjection.EpilogueArguments(),
        scheduler_args=kernels.make_fake_scheduler_args(False, False, batch),
        varlen_args=None,
    )
    how = kernels.make_scheduler_args(get_max_active_clusters(2), 8, None)
    epi = RoundedProjection.EpilogueArguments(add_to_output=None, rounding_mode=None)
    return fn, epi, how


def project(x, weight, add, out):
    fn, epi, how = _projection()

    def as_batch(t):
        assert t.is_contiguous()
        return t.unsqueeze(0).permute(1, 2, 0)

    fn(as_batch(x), as_batch(weight), as_batch(out), as_batch(add), epi, how, None, None)
    return out
