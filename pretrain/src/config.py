"""Model and optimizer settings. Three kinds of values (the same split as the user's notes):

  free     set in configs/main.json. The file must hold exactly these: FREE below, and RUN_FREE in its "run" section.
  fixed    hardcoded here and refused in a config file. A command-line key=value can still change one for a one-off
           comparison (scripts/launch.py "256 experts" n_expert=256).
  derived  from n_layer: d_model = 64 * n_layer, d_expert = d_model / 4, n_head = d_model / head_dim (n_layer a multiple
           of 8: n_head = n_layer / 2, a multiple of kv_ratio 4).
"""
from dataclasses import dataclass, asdict, fields
import json, os

DATA = "r23_main_t8192"       # the default corpus since 24 Dec 2026: the December run's main phase (README, "The December run");
                              # until then mix_v2_tok32k. Its rows are 8,192 tokens: ctx below is still 4,096, so give ctx=8192
                              # (train.py stops with that message otherwise). vocab below is its vocabulary.


def data_dir(name=DATA):
    """The folder of a corpus on the machine this runs on: <root>/data/<name>, next to this code in <root>/claude."""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", name)


def data_tag(folder=DATA):
    """The tag a run carries for its data: the training file and the held-out file, named by their corpus folder."""
    name = os.path.basename(folder.rstrip("/"))
    return dict(train=f"{name}/train_tokens.bin", val=f"{name}/val_tokens.bin")


FREE = ("n_layer", "norm_eps", "init_std", "emb_std",
        "batch_seqs",
        "lr", "steps_horizon", "batch_horizon", "total_steps", "lr_mlp_knob", "lr_router_knob", "lr_emb_knob", "lr_attnres_knob",
        "lr_bias_knob", "lr_attn_gate_knob")
N_SAMPLES = 8                                  # visualization_sample1 .. visualization_sample8
RUN_FREE = ("eval_n", "ckpt_n", "sample_n") + tuple(f"visualization_sample{i}" for i in range(1, N_SAMPLES + 1))


@dataclass
class Config:
    # ---- free (the defaults here are only used without a config file: benchmarks and tests)
    n_layer: int = 16
    norm_eps: float = 1e-6
    init_std: float = 0.02        # init of everything that starts random, except the input embedding
    emb_std: float = 1.0          # init of the input embedding (unit size)
    batch_seqs: int = 256         # rows per optimizer step
    lr: float = 6e-4              # the main learning rate: multiplies every module's step and weight decay
    steps_horizon: float = 0.0    # lr is the rate of a run of steps_ref steps: a run of total_steps steps uses
                                  # lr * (total_steps / steps_ref) ** steps_horizon (0: the same lr at every length)
    batch_horizon: float = 0.0    # and of steps of batch_ref rows: a run with batch_seqs rows per step uses that times
                                  # (batch_seqs / batch_ref) ** batch_horizon (0: the same lr at every batch size)
    total_steps: int = 2540       # optimizer steps of a run: the length of its lr schedule
    lr_mlp_knob: float = 1.0      # per-module multipliers of lr: expert gate/up and down matrices
    lr_router_knob: float = 1.0   #   router matrices
    lr_emb_knob: float = 1.0      #   input embedding
    lr_attnres_knob: float = 1.0  #   depth queries, pre-norm gains
    lr_bias_knob: float = 1.0     # multiplies bias_rate (the selection-bias step does not follow lr)
    lr_attn_gate_knob: float = 1.0  # multiplier of the attention rate for the two value gate matrices (Adam)

    # ---- derived from n_layer (0 = derive; the tests pass their own widths)
    d_model: int = 0              # 64 * n_layer
    d_expert: int = 0             # hidden width of one expert: d_model / 4
    n_head: int = 0               # d_model / head_dim

    # ---- fixed: architecture
    head_dim: int = 128
    kv_ratio: int = 4             # grouped-query attention: query heads per key/value head (n_head / kv_ratio of those)
    n_expert: int = 256           # experts per layer
    top_k: int = 8                # experts a token uses, the always-on ones included
    always_on: int = 1            # experts per layer that every token uses (the first ones)
    vocab: int = 32768            # ids of the tokenizer: rows of the embedding and unembedding tables
    ctx: int = 4096               # tokens of a row: the corpus is cut for this length
    block_sublayers: int = 8      # block attention residuals: sublayers per block (4 layer passes), counted along the
                                  # unrolled model (the passes of a loop one after the other). 8 since 29 Nov 2026 (the user:
                                  # "make default"): with the loop equal to 4 (0.8867 vs 0.8868 bits per byte) and 6% faster
    loops: int = 3                # the middle half of the layers (n_layer / 4 .. 3 n_layer / 4) runs this many times in a
                                  # row with the same weights (29 Nov 2026, the user: "3x loops of the middle half"): at 16
                                  # layers 4 + 8 x 3 + 4 = 32 layer passes. Every pass has its own depth queries and pre-norm
                                  # gains (gains [n_virtual, 4, d]); the depth mixes see every earlier block, earlier passes'
                                  # too. loops=1: the model without a loop
    attnres_norm: bool = False    # the depth mixes' values are the sources at unit rms (as their keys already are), so
                                  # a block whose output grows cannot take over a mix by its size (29 Nov, 16 layers)
    rope_base: float = 10000.0
    mtp: int = 0                  # multi-token prediction (7 Dec 2026 test): 1 = one extra head that predicts the token after
                                  # next from the final hidden state and the next token's embedding (RMS-normed, concatenated,
                                  # projected to d, a dense SwiGLU block with a residual, RMS-normed, the shared unembedding);
                                  # its loss times mtp_weight is added to the training loss. 0: none
    mtp_weight: float = 0.3
    mtp_hidden: int = 0           # the MTP block's SwiGLU width (0: 2 d_model)
    zero_init_out: bool = True    # attention output and expert down projections start at zero
    qk_scale_init: float = 2.0    # start of the learned per-head attention scale Tq: logits = Tq * dot(q, k) / sqrt(head_dim)
                                  # with unit-rms q and k, so a logit lies within +-Tq * sqrt(head_dim) (22.6 at the start, heads of 128)
    norm_gain: bool = True        # False: the pre-norm gains stay at 1 (a one-off comparison: norm_gain=0)
    attn_gate: bool = True        # value gate on the key side: every token scales its value vector of key/value head h by
                                  # sigmoid(x @ Wg[:, h]), x the attention's normed input (attn_gate=0: one run without it)
    attn_qgate: bool = True       # value gate on the query side: every token scales what its query head h read, the
                                  # head's attention output, by sigmoid(x @ Wqg[:, h]), before the heads are put side by
                                  # side for W_o (attn_qgate=0: one run without it)
    kda_ratio: int = 3            # Kimi Delta Attention (arXiv 2510.26692; README, "KDA layers"), the model since 27 Nov 2026:
                                  # that many KDA layers before every grouped-query attention layer, so layer l (from 0) is
                                  # a GQA layer when (l + 1) % (kda_ratio + 1) == 0 and a KDA layer otherwise (kda_ratio=0:
                                  # one run with attention in every layer)
    kda_head_dim: int = 128       # width of a KDA head's keys and of its values: the head's state is a square of them
    kda_conv: int = 4             # taps of the causal convolution along the row that q, k and v of a KDA layer go through
    kda_floor: float = -5.0       # the log of a KDA key dimension's decay per token lies between this and 0
    gate_norm: bool = True        # expert gates s[e] / sum of the selected s (gate_norm=0: plain sigmoid gates s[e])

    # ---- fixed: optimizer
    lr_attn_knob: float = 1.0     # W_q, W_k, W_v, W_o and the per-head attention scale: the reference, lr itself is their rate
    lr_unemb_knob: float = 1.0    # output embedding
    lr_kda_knob: float = 1.0      # every parameter of a KDA layer's attention (its W_o too)
    steps_ref: int = 5200         # the run length lr is given for (40 minutes); see steps_horizon
    batch_ref: int = 64           # the rows per step lr is given for; see batch_horizon
    warmup_steps: int = 100
    decay_frac: float = 0.4       # lr falls linearly to zero over the last 40% of the steps
    decay_start: int = 0          # a cooldown that continues a run (8 Dec 2026): lr falls linearly from this step to
                                  # lr_floor times its peak at total_steps (0: decay_frac and to zero, as before)
    lr_floor: float = 0.0         # where that decay ends, as a fraction of the peak
    lr_start: float = 1.0         # where that decay starts, as a fraction of the peak (23 Dec 2026: SFT goes on from the
                                  # cooldown's end, 0.1 -> 0.01 of the peak)
    lr_steps: int = 0             # the run length lr is scaled for (steps_horizon); 0: total_steps. A cooldown that
                                  # lengthens a run keeps the peak lr of the run it continues (29,400 for the mix_v3 run)
    lr_rows: int = 0              # the rows per step lr is scaled for (batch_horizon); 0: batch_seqs. A cooldown with longer
                                  # rows (fewer of them per step, the same tokens) keeps the peak lr (64 for the mix_v3 run)
    doc_mask: bool = False        # documents packed into a row do not see each other (attention, KDA state and filter
                                  # history; FastModel.docs); every document starts at a multiple of 16 tokens of its row
    weight_decay: float = 0.1
    muon_momentum: float = 0.95
    ns_steps: int = 5
    adam_betas: tuple = (0.9, 0.95)
    adam_eps: float = 1e-8
    bias_rate: float = 1e-3       # router selection-bias step
    bias_off_frac: float = 0.05   # zero for the last 5% of steps

    # ---- fixed: how a step is split (memory only)
    micro_seqs: int = 0           # rows per micro-batch; 0: the largest power of two whose rows hold at most micro_tokens
                                  # tokens times n_layer / n_virtual (a loop's passes keep their activations too)
    recompute: bool = True        # KDA layers keep only their projections' outputs for the backward and compute the rest
                                  # again there (29 Nov 2026): about half the activations, room for twice the rows
    fast20: bool = False          # opt in to the fixed 20-layer pretraining path on Hopper
    kda_segments: int = 0         # desired number of temporal segments, 0 disables, -1 selects by chain count
    recompute_qkv: bool = False   # also replay the KDA input projections when recompute is on
    recompute_moe: int = 0        # replay the expert up/gate products for this many early layer passes
    micro_tokens: int = 65536     # what fits one GH200 with the main model (16 layers, 256 experts of 256, heads of 128):
                                  # 16 rows of 4,096 peak at 97.9 GB of its 102, 32 do not fit (29 Nov 2026); launch.py
                                  # gives birget's A100s (80 GB) 32,768

    def __post_init__(self):
        if not self.d_model:
            self.d_model = 64 * self.n_layer
        # recompute only where it doubles the rows: with the loop (8 -> 16 rows, 7.6% faster); without it 32 rows do not
        # fit even then (29 Nov), and at the same rows it costs 8%
        self.recompute = bool(self.recompute and self.loops > 1 and self.kda_ratio)
        if not self.micro_seqs:             # (activations grow with the layer passes: a loop gets fewer rows)
            self.micro_seqs = 1
            room = self.micro_tokens * self.n_layer * (2 if self.recompute else 1)
            while 2 * self.micro_seqs * self.ctx * self.n_virtual <= room:
                self.micro_seqs *= 2
        if not self.d_expert:
            self.d_expert = self.d_model // 4
        if not self.n_head:
            self.n_head = self.d_model // self.head_dim
        assert self.d_model == self.n_head * self.head_dim, "d_model must be n_head * head_dim"
        assert self.n_head % self.kv_ratio == 0, "n_head must be a multiple of kv_ratio"
        assert self.d_model % self.kda_head_dim == 0, "d_model must be a multiple of kda_head_dim"
        assert self.loops >= 1 and (self.loops == 1 or self.n_layer % 4 == 0), "a loop needs n_layer a multiple of 4"
        assert (2 * self.n_virtual) % self.block_sublayers == 0, "the layer passes must fill whole blocks"
        assert 0 <= self.always_on < self.top_k, "always_on must be below top_k"

    @property
    def n_kv_head(self):
        return self.n_head // self.kv_ratio

    @property
    def kv_dim(self):
        """Width of the keys and of the values of one token: n_kv_head heads of head_dim."""
        return self.n_kv_head * self.head_dim

    def is_kda(self, l):
        """Is layer l (from 0) a KDA layer? Otherwise it is a grouped-query attention layer."""
        return self.kda_ratio > 0 and (l + 1) % (self.kda_ratio + 1) != 0

    @property
    def kda_layers(self):
        return [l for l in range(self.n_layer) if self.is_kda(l)]

    @property
    def gqa_layers(self):
        return [l for l in range(self.n_layer) if not self.is_kda(l)]

    @property
    def n_kda_head(self):
        return self.d_model // self.kda_head_dim

    @property
    def loop_span(self):
        """The looped layers: range(a, b), the middle half (empty without a loop)."""
        return (self.n_layer // 4, 3 * self.n_layer // 4) if self.loops > 1 else (0, 0)

    @property
    def n_virtual(self):
        """Layer passes of the unrolled model: n_layer + (loops - 1) * the looped layers."""
        a, b = self.loop_span
        return self.n_layer + (self.loops - 1) * (b - a)

    @property
    def schedule(self):
        """The layer (its weights) of every layer pass, in order: [0..a) + [a..b) * loops + [b..n_layer)."""
        a, b = self.loop_span
        if self.loops == 1:
            return list(range(self.n_layer))
        return list(range(a)) + list(range(a, b)) * self.loops + list(range(b, self.n_layer))

    @property
    def n_blocks(self):
        return 2 * self.n_virtual // self.block_sublayers

    def lr_scale(self, total_steps=None):
        """What lr is multiplied with in a run of total_steps steps (this run's by default) of batch_seqs rows: 1 at
        steps_ref steps of batch_ref rows."""
        return (((total_steps or self.lr_steps or self.total_steps) / self.steps_ref) ** self.steps_horizon
                * ((self.lr_rows or self.batch_seqs) / self.batch_ref) ** self.batch_horizon)

    # parameter counts, as in the spec (embeddings excluded)
    def attn_params(self, l):
        """Parameters of layer l's attention: all of them are used by every token."""
        d, D = self.d_model, self.kda_head_dim
        if self.is_kda(l):          # W_q, W_k, W_v, W_o; decay and output gate (low rank, both ways); write strength;
            return (4 * d * d + 4 * D * d + self.n_kda_head * d             # convolution taps; per-head decay scale, decay
                    + 3 * d * self.kda_conv + self.n_kda_head + 2 * d + D)  # bias, gate bias, output norm gain
        return (2 * d * d + 2 * self.kv_dim * d + self.n_head               # W_q and W_o, W_k and W_v, the scales
                + self.attn_gate * self.n_kv_head * d + self.attn_qgate * self.n_head * d)

    def _params(self, experts, layers=None):
        d, h = self.d_model, self.d_expert
        mlp = experts * 3 * h * d + self.n_expert * d              # experts, router
        layers = range(self.n_layer) if layers is None else layers
        return sum(self.attn_params(l) + mlp for l in layers) + 4 * d * self.n_virtual + 2 * d   # + every pass's two mixes' gains

    def active_params(self):
        return self._params(self.top_k)

    def total_params(self):
        return self._params(self.n_expert)

    def flop_params(self):
        """Active parameters per token as the compute sees them: a looped layer counts once per pass (MFU uses this)."""
        return self._params(self.top_k, self.schedule)

    def to_json(self):
        return json.dumps(asdict(self), indent=1)


def parse_value(key, text):
    """A command-line value for the config key `key`."""
    cur = getattr(Config(), key)
    if isinstance(cur, bool):
        return text.lower() in ("1", "true")
    if isinstance(cur, tuple):
        return tuple(float(v) for v in text.split(","))
    return type(cur)(text)


def from_overrides(overrides, **kw):
    """Config from key=value strings on top of the defaults (any value, fixed ones included)."""
    names = {f.name for f in fields(Config)}
    for ov in overrides:
        key, eq, text = ov.partition("=")
        if not eq or key not in names:
            raise ValueError(f"{key} is not a config value (see src/config.py)")
        try:
            kw[key] = parse_value(key, text)
        except (TypeError, ValueError):
            raise ValueError(f"cannot read {ov}") from None
    try:
        return Config(**kw)
    except AssertionError as ex:
        raise ValueError(f"the settings are not consistent: {ex}") from None


def from_file(file_cfg, overrides=()):
    """(Config, run values) from a parsed config file plus key=value overrides.

    The file must hold exactly the free values. Raises ValueError with a message meant for the user."""
    names = {f.name for f in fields(Config)}
    given, run = {}, {}
    for section, values in file_cfg.items():
        if not isinstance(values, dict):
            raise ValueError(f"'{section}' is not a section of values")
        (run if section == "run" else given).update(values)
    fixed = [k for k in given if k not in FREE and k in names]
    if fixed:
        raise ValueError(f"{', '.join(fixed)}: fixed in src/config.py, so not allowed in the config file "
                         "(for a one-off comparison give it on the command line, e.g. n_expert=256)")
    unknown = [k for k in given if k not in names] + [k for k in run if k not in RUN_FREE]
    if unknown:
        raise ValueError(f"{', '.join(unknown)}: not a value the config file can set (free values: "
                         f"{', '.join(FREE)}; run: {', '.join(RUN_FREE)})")
    missing = [k for k in FREE if k not in given] + [k for k in RUN_FREE if k not in run]
    if missing:
        raise ValueError(f"the config file does not set {', '.join(missing)}")
    return from_overrides(overrides, **given), run


def tiny(**kw):
    """A small configuration for correctness tests."""
    base = dict(n_layer=4, d_model=64, head_dim=16, n_head=4, n_expert=16, top_k=4, d_expert=32, kda_head_dim=64,
                vocab=512, ctx=64, batch_seqs=8, micro_seqs=4, total_steps=50, warmup_steps=5)
    base.update(kw)
    return Config(**base)
