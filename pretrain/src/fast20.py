"""Opt-in Hopper pretraining model. Inherit the 20-layer schedule, attention,
loss, evaluation, parameter layouts and all checkpoint handling from FastModel.
The trainer chooses this class only for fast20=1.
"""

import torch
from .fast_model import FastModel
from . import kda20, moe20, mtp20
from .cuda20 import call, library


class WeightGradients:
    """A second stream for independent matrix products.

    All operands come from the main stream. Keep them alive until a join
    permits the allocator to recycle them. Fence just after dW_d, the last
    expert product to read a residual gradient that the depth mix overwrites.
    """

    def __init__(self):
        self.stream = torch.cuda.Stream()
        self.live = []

    def submit(self, fn, *args):
        self.stream.wait_stream(torch.cuda.current_stream())
        self.live.append(args)
        with torch.cuda.stream(self.stream):
            fn(*args)

    def fence(self):
        self.last_read = self.stream.record_event()

    def wait_for_read(self):
        torch.cuda.current_stream().wait_event(self.last_read)

    def join(self):
        torch.cuda.current_stream().wait_stream(self.stream)
        self.live.clear()


class Fast20Model(FastModel):
    paired_gates = True
    prefetch_kda = True
    _kda_fwd = kda20.forward
    _kda_bwd = kda20.backward
    _moe_fwd = moe20.forward
    _moe_bwd = moe20.backward
    _mtp = mtp20.mtp
    main_ce = staticmethod(mtp20.main_ce)

    def refresh_derived(self, skip=()):
        super().refresh_derived(skip)
        if not hasattr(self, "dw"):
            self._setup()
        assert not self.pending and not self.dw.live
        if "kda_w" not in skip:
            # Only the bf16 working copies get alignment padding.
            aux = self.work["kda_w"][:, 3840:]
            self.kda_pad = torch.nn.functional.pad(aux, (0, 0, 0, 22))
            self.kda_back_pad = torch.nn.functional.pad(aux, (0, 0, 6, 0))

        if "w_vg" not in skip or "w_qg" not in skip:
            # Forward uses a single twelve-column product. For backward,
            # arrange each pair of k coordinates for the MMA operand.
            a, b = self.work["w_vg"], self.work["w_qg"]
            self.gate_matrix = torch.cat((a, b), dim=1)
            pair = [
                torch.nn.functional.pad(w.mT, (0, 16 - h)).view(-1, 1280, 2, 4, 2).transpose(2, 3)
                for w, h in ((a, 2), (b, 10))
            ]
            self.gate_tiles = torch.stack(pair, dim=3).contiguous()

    def _gates_fwd(self, u, i):
        gates = torch.sigmoid((u @ self.gate_matrix[i].t()).float())
        return gates[:, :2].contiguous(), gates[:, 2:].contiguous()

    def _gates_bwd(self, u, du, i, dl, dlq):
        grad = torch.cat((dl, dlq), dim=1).t() @ u
        self.acc["w_vg"][i].add_(grad[:2])
        self.acc["w_qg"][i].add_(grad[2:])
        call("attention", "add_gates", du, dl, dlq, self.gate_tiles[i], len(u))

    def _setup(self):
        c = self.cfg
        if not (
            torch.cuda.get_device_capability() == (9, 0)
            and self.kern == "cuda"
            and self.kda_backend == "cuda"
            and self.moe_backend == "quack"
        ):
            raise ValueError("fast20 needs the bf16/CUDA/Quack backends and a Hopper GPU")
        shape = (
            c.n_layer,
            c.n_virtual,
            c.d_model,
            c.d_expert,
            c.n_expert,
            c.top_k,
            c.always_on,
            c.n_head,
            c.n_kv_head,
            c.head_dim,
            c.n_kda_head,
            c.kda_head_dim,
            c.kda_conv,
            c.block_sublayers,
        )
        if shape != (20, 40, 1280, 320, 256, 8, 1, 10, 2, 128, 10, 128, 4, 8) or (
            c.ctx != 8192
            or c.vocab != 32768
            or tuple(c.loop_span) != (5, 15)
            or c.loops != 3
            or not (c.attn_gate and c.attn_qgate)
            or c.doc_mask
            or c.attnres_norm
            or not c.gate_norm
            or not c.recompute
            or c.kda_segments != -1
            or c.recompute_moe
            or c.recompute_qkv
            or not c.mtp
            or c.mtp_hidden not in (0, 2560)
        ):
            raise ValueError("fast20 is specialized for 20L 8k pretraining with MTP and kda_segments=-1")
        from quack.gemm_config import GemmConfig

        # The first replica check can be hundreds of steps into a run.
        # Compile its exact reductions at startup even on a cold build.
        library("replica")

        def tile(dw=False, cluster=1, dynamic=False):
            return GemmConfig(
                tile_m=256 if dw else 128,
                tile_n=160,
                pingpong=not dw,
                cluster_m=1,
                cluster_n=cluster,
                max_swizzle_size=8,
                is_dynamic_persistent=dynamic,
            )

        self.out_tile = tile(cluster=2)
        self.grad_tile = tile(dw=True, dynamic=True)
        self.aux_tile = tile(dw=True)
        self.dw = WeightGradients()
        self.reverse_stream = torch.cuda.Stream()
        self.pending = {}
        self.first_micro = False

    def reset_after_step(self):
        # Each matrix is overwritten in full on the next first backward,
        # including any experts with no rows. The other gradients and all
        # counters use the existing reset routine.
        self.zero_grad(skip=("w_gu", "w_d"))
        self.first_micro = True

    def forward_backward(self, tokens, targets, n_step_tokens=None, backward=True, mask=None, mtp_valid=None):
        result = super().forward_backward(tokens, targets, n_step_tokens, backward, mask, mtp_valid)
        if backward:
            assert not self.pending and not self.dw.live
            self.first_micro = False
        return result

    def _alloc(self, B, T):
        if T != 8192 or not 1 <= B <= 4 or self.docs is not None or self.expert_stream is not None:
            raise ValueError("fast20 takes 1 to 4 complete 8192-token rows per micro-batch and full gradients")
        super()._alloc(B, T)

    @staticmethod
    def _add_product(acc, a, b, alpha):
        acc.add_(a @ b, alpha=alpha)

    def _acc_mm(self, acc, a, b, alpha=1.0):
        if acc.ndim == 2 and acc.shape[0] in (3840, 1280, 1792):
            self.dw.submit(self._add_product, acc, a, b, alpha)
        else:
            self._add_product(acc, a, b, alpha)

    def _mm(self, a, b, out=None, add=None):
        # For these residual projections torch.addmm first rounds the
        # product. A dedicated epilogue can read the bypass directly.
        if out is not None and add is not None and a.shape == (32768, 1280) and b.shape == (1280, 1280):
            from .residual20 import project

            return project(a, b.T, add, out)
        # The two GQA gate products add to their local input gradient.
        if out is None and add is not None and b.shape[0] in (2, 10):
            out = add
        return super()._mm(a, b, out, add)

    def _mix_fwd(self, sub, out):
        call(
            "mix",
            "mixfront",
            self.trunk,
            self.src_c[sub],
            self.wg_tab[sub],
            self.gain_tab[sub],
            out,
            self.sv_alpha[sub],
            self.sv_rs[sub],
            self.sv_lg[sub],
            self.sv_rh[sub],
            out.shape[0],
            self.n_src[sub],
            16,
            float(self.cfg.norm_eps),
            self.sv_rs[(sub - 1) // 8 * 8] if sub else None,
        )
        self._toc("mix_fwd")

    def _mix_bwd(self, sub, du, scale, store):
        if store:
            return super()._mix_bwd(sub, du, scale, store)
        # Odd sublayers are experts. dW_gu only needs immutable inputs.
        # Join everything at the sequence layer, before layer_done can
        # start reducing this layer's gradients.
        if sub % 2:
            self.dw.wait_for_read()
        else:
            self.dw.join()
        n = du.shape[0]
        depth, j = divmod(sub, 8)
        depth += 1
        start = self.slot_g[0]
        args = (
            du,
            self.wg_tab[sub],
            self.gain_tab[sub],
            self.sv_alpha[sub],
            self.sv_rs[sub],
            self.sv_lg[sub],
            self.sv_rh[sub],
            self.pgw[0],
            self.pgw[1],
        )
        if depth >= 4:
            # Only this block's partial-sum gradient is read before all
            # eight queries are processed. Save terms for earlier blocks.
            if j == 7:
                self.deferred = (
                    torch.empty(8, n, 1280, device=du.device),
                    torch.empty(8, n, 60, device=du.device),
                )
            dh, coeff = self.deferred
            grad = self.trunk[start + depth] if j else None
            call("mix", "gm", self.trunk, self.src_c[sub], grad, *args, dh[j], coeff[j], n, self.n_src[sub], depth)
            if not j:
                call(
                    "mix",
                    "mixpush",
                    self.trunk,
                    self.trunk[start],
                    self.wg_tab[sub : sub + 8],
                    dh,
                    coeff,
                    n,
                    depth,
                    self.slot_b[0],
                )
                del self.deferred
        else:
            call(
                "mix",
                "gm",
                self.trunk,
                self.src_c[sub],
                self.trunk[start],
                *args,
                None,
                None,
                n,
                self.n_src[sub],
                depth,
            )
        torch.sum(self.pgw, 1, out=self.dgw[sub])
        self._toc("mix_bwd")


def checksum(x):
    """Return sum and sum of absolute values for the cross-rank comparison.

    The reduction tree differs from the two separate ATen reductions.
    Both statistics stay in fp64. No values feed back into optimization.
    """
    n = x.numel()
    if n < 4096 or not x.is_contiguous() or x.dtype not in (torch.float32, torch.bfloat16) or x.data_ptr() % 16:
        return torch.stack((x.sum(dtype=torch.float64), x.abs().sum(dtype=torch.float64)))
    blocks = (n * x.element_size() + 8191) // 8192
    out = torch.empty(blocks, 2, dtype=torch.float64, device=x.device)
    call("replica", "partials", x, out, x.element_size(), n % (1 << 30), n >> 30)
    return out.sum(0)
