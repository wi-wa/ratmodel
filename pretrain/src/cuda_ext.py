"""Builds src/cuda/moek.cu (which includes kda.cu) with nvcc, once per source hash and GPU architecture, and exposes
its kernels through ctypes."""
import ctypes
import hashlib
import os
import subprocess
import torch

_lib = None
_P, _I, _F, _L = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_longlong


def lib():
    global _lib
    if _lib is None:
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda")
        src = os.path.join(folder, "moek.cu")
        digest = hashlib.sha256(b"".join(open(os.path.join(folder, f), "rb").read() for f in sorted(os.listdir(folder)))).hexdigest()[:16]
        cache = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "moek")
        os.makedirs(cache, exist_ok=True)
        arch = "sm_%d%d" % torch.cuda.get_device_capability()      # sm_90 on Olivia's and Modal's GPUs, sm_80 on birget's A100
        so = os.path.join(cache, f"libmoek_{digest}_{arch}.so")
        if not os.path.exists(so):
            tmp = f"{so}.{os.getpid()}.tmp"
            cmd = ["nvcc", "-O3", "-std=c++17", f"-arch={arch}", "-shared", "-Xcompiler", "-fPIC", src, "-o", tmp]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("nvcc failed:\n" + r.stdout + r.stderr)
            os.replace(tmp, so)
        torch.cuda.init()
        _lib = ctypes.CDLL(so)
        _lib.moek_mix_fwd.argtypes = [_P, _P, _I, _P, _P, _P, _P, _P, _P, _P, _I, _I, _F, _I, _I]
        _lib.moek_mix_bwd.argtypes = [_P, _P, _P, _I, _P, _P, _P, _P, _P, _P, _P, _P, _P, _I, _I, _F, _I, _I, _I]
        _lib.moek_route.argtypes = [_P, _P, _P, _P, _P, _I, _I, _I, _I, _I]
        _lib.moek_swiglu.argtypes = [_P, _P, _L, _I, _I]
        _lib.moek_dswiglu.argtypes = [_P, _P, _P, _P, _P, _P, _L, _I, _I]
        _lib.moek_ce.argtypes = [_P, _P, _P, _I, _I]
        _lib.moek_hgate.argtypes = [_P] * 3 + [_I] * 4
        _lib.moek_hgate_bwd.argtypes = [_P] * 5 + [_I] * 4
        _lib.moek_kda_prep.argtypes = [_P] * 14 + [_I] * 6 + [_F, _F, _P]
        _lib.moek_kda_prep_bwd.argtypes = [_P] * 22 + [_I] * 4 + [_F, _P]
        _lib.moek_kda_conv_bwd.argtypes = [_P] * 3 + [_I] * 4 + [_P]
        _lib.moek_kda_fwd.argtypes = [_P] * 10 + [_I] * 4 + [_P]
        _lib.moek_kda_chunkmat.argtypes = [_P] * 5 + [_I] * 5
        _lib.moek_kda_bwd.argtypes = [_P] * 15 + [_I] * 4 + [_P]
        _lib.moek_kda_out.argtypes = [_P] * 6 + [_I] * 3 + [_F]
        _lib.moek_kda_out_bwd.argtypes = [_P] * 10 + [_I] * 3
        _lib.moek_set_wpb(WPB)
        _lib.moek_set_split.argtypes = [_I, _I]
        _lib.moek_kda_set_qw8.argtypes = [_I]
        _lib.moek_seg_fwd.argtypes = [_P] * 10 + [_I] * 4 + [_P]
        _lib.moek_seg_bwd.argtypes = [_P] * 16 + [_I] * 4 + [_P]
    return _lib


def _ok(rc, name):
    if rc != 0:
        raise RuntimeError(f"{name} failed with code {rc} (unsupported shape or CUDA error)")


MIX_MAX, MIX_S = 20, 17      # MIX_MAX in moek.cu (the saved alpha, rs, lg are [rows, MIX_MAX]); the kernels are compiled
                             # for 1 to MIX_S sources (ALL_S): 17 = the embedding, 16 blocks and a partial sum less one,
                             # the 32 layer passes of the looped 16-layer model at block_sublayers 4


def slot_array(slots):
    return (ctypes.c_longlong * MIX_MAX)(*(list(slots) + [0] * (MIX_MAX - len(slots))))


def mix_fwd(trunk, slots, n_src, wg, gain, out, alpha, rs, lg, rh, eps, vn=False):
    n, d, rpw = trunk.shape[1], trunk.shape[2], RPW
    _ok(lib().moek_mix_fwd(trunk.data_ptr(), slots, n_src, wg.data_ptr(), gain.data_ptr(), out.data_ptr(),
                           alpha.data_ptr(), rs.data_ptr(), lg.data_ptr(), rh.data_ptr(), n, d, eps, rpw, int(vn)), "mix_fwd")


def mix_bwd(trunk, slots, gslots, n_src, du, wg, gain, alpha, rs, lg, rh, pg, pw, scale, store, vn=False):
    n, d, rpw = trunk.shape[1], trunk.shape[2], RPW
    _ok(lib().moek_mix_bwd(trunk.data_ptr(), slots, gslots, n_src, du.data_ptr(), wg.data_ptr(), gain.data_ptr(),
                           alpha.data_ptr(), rs.data_ptr(), lg.data_ptr(), rh.data_ptr(), pg.data_ptr(),
                           pw.data_ptr(), n, d, scale, rpw, int(store), int(vn)), "mix_bwd")


RPW, WPB = 16, 4     # rows per warp and warps per block of the mix kernels (measured best on the GH200)


def n_warps(n):
    return -(-n // (RPW * WPB)) * WPB


def route(logits, bias, k, rpw=8):
    """logits fp32 [N, E], or [N, 3E] holding three pieces to be summed (see FastModel._route)."""
    n, e = logits.shape[0], bias.shape[0]
    pieces = logits.shape[1] // e
    idx = torch.empty(n, k, dtype=torch.int32, device=logits.device)
    s_sel = torch.empty(n, k, device=logits.device)
    ssum = torch.empty(n, 1, device=logits.device)
    _ok(lib().moek_route(logits.data_ptr(), bias.data_ptr(), idx.data_ptr(), s_sel.data_ptr(), ssum.data_ptr(),
                         n, e, k, rpw, pieces), "route")
    return idx, s_sel, ssum


def swiglu(H, A, rpw=8):
    """A [R, h] = silu(gate) * up from H [R, 2h] (gate even, up odd), bf16: the experts' activation where the grouped
    product does not do it."""
    R, h = A.shape
    _ok(lib().moek_swiglu(H.data_ptr(), A.data_ptr(), R, h, rpw), "swiglu")


def dswiglu(H, dA, gate_rows, dH, Ag, dgate, rpw=8):
    R, h = dA.shape
    _ok(lib().moek_dswiglu(H.data_ptr(), dA.data_ptr(), gate_rows.data_ptr(), dH.data_ptr(), Ag.data_ptr(),
                           dgate.data_ptr(), R, h, rpw), "dswiglu")


def cross_entropy_(logits, targets, loss):
    """In place: logits <- softmax(logits) - onehot(targets); loss[row] <- -log p[target] (fp32)."""
    n, v = logits.shape
    _ok(lib().moek_ce(logits.data_ptr(), targets.data_ptr(), loss.data_ptr(), n, v), "cross_entropy")


def hgate(o, qg, D, rpw=8):
    """Every head's attention output (o bf16 [N, d], heads of D) times its gate (qg fp32 [N, heads])."""
    out = torch.empty_like(o)
    _ok(lib().moek_hgate(o.data_ptr(), qg.data_ptr(), out.data_ptr(), o.shape[0], o.shape[1], D, rpw), "hgate")
    return out


def hgate_bwd(doh, o, qg, D, rpw=8):
    """The gradient of hgate from doh, the gradient of its output: of o (bf16 [N, d]) and of the gates' logits (fp32 [N, heads])."""
    do, dl = torch.empty_like(o), torch.empty_like(qg)
    _ok(lib().moek_hgate_bwd(doh.data_ptr(), o.data_ptr(), qg.data_ptr(), do.data_ptr(), dl.data_ptr(), o.shape[0], o.shape[1], D, rpw), "hgate_bwd")
    return do, dl


def _ptr(rs):
    """rs (uint8 [N / 16], optional): 1 at every 16-token chunk where a document of a packed row begins (the state,
    the filters' history and their gradients do not cross into it). Documents must begin at chunk boundaries."""
    if rs is None:
        return None
    assert rs.dtype == torch.uint8 and rs.is_contiguous()
    return rs.data_ptr()


# ---- Kimi Delta Attention (src/cuda/kda.cu): rows are tokens, N = rows * T, d = heads * D; T a multiple of 16. A warp
# of the kernels around the recurrence has 16 rows (a chunk); where it leaves its part of a sum, there are N / 16 parts.
def kda_prep(P, F, BL, boff, taps, ealog, dt, T, D, floor, eps, rs=None):
    """What the recurrence's kernels read, from a KDA layer's projections (src/ref_model.py kda_inputs, with the decays
    applied). P bf16 [N, 3d]: the projections for q, k, v; F bf16 [N, d]: the decay's logits; BL bf16 [N, any],
    columns boff ..: the write strengths' logits; taps fp32 [3d, 4]; ealog fp32 [heads] (exp of the sharpness); dt
    fp32 [d]. Returns qb = q exp(gam), kb = k exp(gam), kt = k exp(-gam), v (bf16 [N, d]; gam: the log decays summed
    over the tokens of the 16-token chunk so far), exp(gam) at every chunk's last token (fp32 [N / 16, d]), the write
    strengths and the factors that made q and k unit length (fp32 [N, heads])."""
    N, d = F.shape
    dev = P.device
    QB, KB, KT, V = (torch.empty(N, d, dtype=torch.bfloat16, device=dev) for _ in range(4))
    GAMC = torch.empty(N // 16, d, device=dev)
    BETA, RQ, RK = (torch.empty(N, d // D, device=dev) for _ in range(3))
    _ok(lib().moek_kda_prep(P.data_ptr(), F.data_ptr(), BL.data_ptr(), taps.data_ptr(), ealog.data_ptr(), dt.data_ptr(), QB.data_ptr(),
                            KB.data_ptr(), KT.data_ptr(), V.data_ptr(), GAMC.data_ptr(), BETA.data_ptr(), RQ.data_ptr(), RK.data_ptr(),
                            N, T, d, D, BL.shape[1], boff, floor, eps, _ptr(rs)), "kda_prep")
    return QB, KB, KT, V, GAMC, BETA, RQ, RK


def kda_prep_bwd(P, F, RQ, RK, BETA, GAMC, dQB, dKB, dKT, dV, HC, dBETA, taps, ealog, dt, T, D, floor, rs=None):
    """The gradient of kda_prep (dQB, dKB, dKT, dV, dBETA: of its outputs; HC: kda_bwd's): of P (bf16 [N, 3d]), of F
    (bf16 [N, d]), of the write strengths' logits (fp32 [N, heads]), of the taps ([3d, 4]), of dt ([d]) and of the
    sharpness, the log of ealog ([heads])."""
    N, d = F.shape
    dev, nw = P.device, N // 16
    DY, dP = torch.empty_like(P), torch.empty_like(P)
    DF, DBL, DGAM = torch.empty_like(F), torch.empty_like(BETA), torch.empty_like(F)
    ptaps, pdt, palog = torch.empty(nw, 3 * d, 4, device=dev), torch.empty(nw, d, device=dev), torch.empty(nw, d // D, device=dev)
    _ok(lib().moek_kda_prep_bwd(P.data_ptr(), F.data_ptr(), RQ.data_ptr(), RK.data_ptr(), BETA.data_ptr(), GAMC.data_ptr(), dQB.data_ptr(),
                                dKB.data_ptr(), dKT.data_ptr(), dV.data_ptr(), HC.data_ptr(), dBETA.data_ptr(), taps.data_ptr(),
                                ealog.data_ptr(), dt.data_ptr(), DY.data_ptr(), DF.data_ptr(), DBL.data_ptr(), DGAM.data_ptr(),
                                ptaps.data_ptr(), pdt.data_ptr(), palog.data_ptr(), N, T, d, D, floor, _ptr(rs)), "kda_prep_bwd")
    _ok(lib().moek_kda_conv_bwd(DY.data_ptr(), taps.data_ptr(), dP.data_ptr(), N, T, d, D, _ptr(rs)), "kda_conv_bwd")
    return dP, DF, DBL, ptaps.sum(0), pdt.sum(0), palog.sum(0)


def kda_segment_fwd(qb, kb, kt, v, gamc, beta, T, span, rs=None, restart=None):
    """First call saves a full precision restart every span chunks. Second call
    replays the segments in parallel, returning the usual backward cache."""
    N, H = beta.shape
    assert T % 16 == 0 and span > 0 and v.shape == (N, H * 128)
    shape = (N // T * H, (T // 16 - 1) // span, 128 * 128)
    o = torch.empty_like(v)
    if restart is None:
        seeds = torch.empty(shape, dtype=torch.float32, device=v.device)
        u = ck = None
    else:
        assert restart.shape == shape and restart.dtype == torch.float32 and restart.is_contiguous()
        seeds, u = restart, torch.empty_like(v)
        ck = torch.empty(N // T * H, T // 16, 128 * 128, dtype=v.dtype, device=v.device)
    mats = _chunkmat(qb, kb, kt, beta, T, 128, 0)
    _ok(lib().moek_seg_fwd(qb.data_ptr(), kb.data_ptr(), kt.data_ptr(), v.data_ptr(), gamc.data_ptr(), mats.data_ptr(),
                            o.data_ptr(), None if u is None else u.data_ptr(), None if ck is None else ck.data_ptr(),
                            seeds.data_ptr(), N // T, T, H, span, _ptr(rs)), "seg_fwd")
    return o, u, seeds if ck is None else ck


def kda_fwd(qb, kb, kt, v, gamc, beta, T, D, rs=None):
    """The KDA recurrence from kda_prep's outputs. Returns o, u (bf16 [N, H * D]) and the state at the start of every
    16 tokens (bf16 [rows * H, T / 16, D * D], in the order the kernels hold it; the first chunk's is not written):
    u and the states are what kda_bwd reads."""
    N, H = beta.shape
    o, u = torch.empty_like(v), torch.empty_like(v)
    ckpt = torch.empty(N // T * H, T // 16, D * D, dtype=torch.bfloat16, device=v.device)
    mats = _chunkmat(qb, kb, kt, beta, T, D, 0)
    _ok(lib().moek_kda_fwd(qb.data_ptr(), kb.data_ptr(), kt.data_ptr(), v.data_ptr(), gamc.data_ptr(), beta.data_ptr(), mats.data_ptr(),
                           o.data_ptr(), u.data_ptr(), ckpt.data_ptr(), N // T, T, H, D, _ptr(rs)), "kda_fwd")
    return o, u, ckpt


def _chunkmat(qb, kb, kt, beta, T, D, trans):
    """Heads of 128: Aq and M of every chunk (bf16 [chains * T / 16, 512]), computed apart from the recurrence (they do
    not depend on the state); trans: laid out for kda_bwd. Other widths: a placeholder (their kernels form them)."""
    N, H = beta.shape
    if D != 128:
        return beta
    mats = torch.empty(N // 16 * H, 512, dtype=torch.bfloat16, device=beta.device)
    _ok(lib().moek_kda_chunkmat(qb.data_ptr(), kb.data_ptr(), kt.data_ptr(), beta.data_ptr(), mats.data_ptr(), N // T, T, H, D, trans), "kda_chunkmat")
    return mats


def kda_bwd(qb, kb, kt, gamc, beta, u, ckpt, do, T, D, rs=None, span=0):
    """The gradient of kda_fwd from do, the gradient of o: of qb, kb, kt and v (bf16 [N, H * D]), of beta (fp32
    [N, H]), and hc (fp32 [N / 16, H * D]): what the summed log decays get at each chunk's last token from all the
    tokens after the chunk (kda_prep_bwd adds it to what they get inside the chunk)."""
    N, H = beta.shape
    dqb, dkb, dkt, dv = (torch.empty_like(u) for _ in range(4))
    dbeta, hc = torch.empty_like(beta), torch.empty_like(gamc)
    mats = _chunkmat(qb, kb, kt, beta, T, D, 1)
    args = [x.data_ptr() for x in (qb, kb, kt, gamc, beta, u, ckpt, do, mats, dqb, dkb, dkt, dv, dbeta, hc)]
    if span and T // 16 > span:
        assert D == 128 and span > 0
        seeds = torch.empty(N // T * H, (T // 16 - 1) // span, D * D, dtype=torch.float32, device=u.device)
        _ok(lib().moek_seg_bwd(*args, seeds.data_ptr(), N // T, T, H, span, _ptr(rs)), "seg_bwd")
    else:
        _ok(lib().moek_kda_bwd(*args, N // T, T, H, D, _ptr(rs)), "kda_bwd")
    return dqb, dkb, dkt, dv, dbeta, hc


def kda_out(O, GLG, gb, on, D, eps):
    """A KDA layer's output before W_o (src/ref_model.py kda_output): O bf16 [N, d] per head to unit rms, times the gain
    on [D] and the gate sigmoid(GLG + gb). Returns it (bf16 [N, d]) and the rms factors (fp32 [N, heads])."""
    N, d = O.shape
    Y, RO = torch.empty_like(O), torch.empty(N, d // D, device=O.device)
    _ok(lib().moek_kda_out(O.data_ptr(), GLG.data_ptr(), gb.data_ptr(), on.data_ptr(), Y.data_ptr(), RO.data_ptr(), N, d, D, eps), "kda_out")
    return Y, RO


def kda_out_bwd(dY, O, GLG, RO, gb, on, D):
    """The gradient of kda_out: of O and of GLG (bf16 [N, d]), of gb ([d]) and of on ([D])."""
    N, d = O.shape
    dO, dGL = torch.empty_like(O), torch.empty_like(O)
    pgb, pon = torch.empty(N // 16, d, device=O.device), torch.empty(N // 16, d, device=O.device)
    _ok(lib().moek_kda_out_bwd(dY.data_ptr(), O.data_ptr(), GLG.data_ptr(), RO.data_ptr(), gb.data_ptr(), on.data_ptr(), dO.data_ptr(),
                               dGL.data_ptr(), pgb.data_ptr(), pon.data_ptr(), N, d, D), "kda_out_bwd")
    return dO, dGL, pgb.sum(0), pon.sum(0).view(d // D, D).sum(0)
