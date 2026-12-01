//! The data-driven model spec (`ModelSpec`) and the integer arithmetic the model
//! uses. The op graph is data, so the protocol stays model-agnostic.

pub fn requant(x: i64, k: u32) -> i64 {
    let half = 1i64 << (k - 1);
    if x >= 0 {
        (x + half) >> k
    } else {
        -(((-x) + half) >> k)
    }
}

/// Fixed-point bits for the quantized reciprocal (`1/scale`, `1/√(·+eps)`). Chosen
/// so every input `|x| < 2^RECIP_Q` (the norm `x·γ` stays well below this), making
/// the integer `requant(x·inv_q, RECIP_Q)` bit-consistent with the f64 `round(x/divisor)`.
pub const RECIP_Q: u32 = 14;

/// The silu table's domain, matching the engine's `SILU_LO`: this model's gate
/// projections reach ~53k, so a `±2^15` clamp disagrees with the trace above 32,767.
pub const SILU_LO: i64 = -(1 << 20);

pub fn silu(x: i64) -> i64 {
    let xc = x.clamp(SILU_LO, -SILU_LO - 1);
    let xf = xc as f64;
    (xf / (1.0 + (-xf).exp())).round() as i64
}

/// Units per nat in the softmax exponent. A one-nat grid clipped almost every real
/// score difference into the same value, which flattened attention.
pub const EXP_SHIFT: u32 = 12;
/// Bottom of the exponent domain: 20 nats below the row maximum.
pub const EXP_LO: i64 = -20 * (1 << EXP_SHIFT);

/// `exp(x)` in units of `1 << EXP_SHIFT`, for `x` in units of `2^-EXP_SHIFT` nats.
pub fn exp_q15(x: i64) -> i64 {
    let xc = x.clamp(EXP_LO, 0);
    ((xc as f64 / (1 << EXP_SHIFT) as f64).exp() * (1 << EXP_SHIFT) as f64).round() as i64
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Dims {
    pub hidden: usize,
    pub vocab: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub experts: usize,
    pub active: usize,
    pub intermediate: usize,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct WeightSpec {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Op {
    /// window -> embedding rows [L, hidden].
    Embed {
        weight: String,
        output: String,
        /// `log2(scale_embed * 2^Q_STREAM)`: the cell is the table row shifted left by
        /// this, so the residual stream starts at Q(Q_STREAM).
        #[serde(default)]
        q_shift: i32,
    },
    /// RMSNorm (per last-dim row).
    Norm {
        input: String,
        weight: String,
        output: String,
        eps: f64,
        /// `log2(scale_gamma * 2^ACT_Q)`: the norm's requant is `RECIP_Q - q_shift`, which
        /// puts the output back at the stream's fixed-point Q instead of leaving it in
        /// `int8` gamma units. Zero for a gamma whose scale is 2^-ACT_Q.
        #[serde(default)]
        q_shift: i32,
    },
    /// out = requant(W · input, shift), on the last dim.
    Matmul {
        input: String,
        weight: String,
        output: String,
        shift: u32,
    },
    /// RoPE rotation, position = sequence index.
    Rope {
        input: String,
        output: String,
        theta: f64,
    },
    /// reshape (a `-1` dim is inferred).
    Reshape {
        input: String,
        output: String,
        shape: Vec<i64>,
    },
    /// attention scores = requant(q·k^T · round(2^shift / scale), shift) (3-D).
    Scores {
        q: String,
        k: String,
        output: String,
        scale: f64,
        #[serde(default)]
        shift: Option<u32>,
        /// Public score scale: `score = requant((dot >> dot_pre) * dot_mul, dot_shift)`,
        /// in units of `2^-EXP_SHIFT` nats. Both sides need the same multiplier so the
        /// softmax exponent table has one unit; `dot_mul == 0` falls back to
        /// `2^shift / scale`.
        #[serde(default)]
        dot_mul: u64,
        #[serde(default)]
        dot_shift: u32,
        /// `dot` is divided by `2^dot_pre` first. A finer weight scale grows the dot by
        /// `2^14`-scale factors, and past ~2^24 it is both too large to commit and too
        /// coarse for the multiplier to land on `c`; the pre-shift keeps the committed dot
        /// at a fixed size and is the identity (`0`) at the current layout.
        #[serde(default)]
        dot_pre: u32,
    },
    /// causal softmax over the last dim (3-D).
    CausalSoftmax { input: String, output: String },
    /// output = weights · v (3-D).
    WeightedV {
        weights: String,
        v: String,
        output: String,
    },
    /// SiLU lookup, elementwise.
    Silu { input: String, output: String },
    /// elementwise multiply; `shift` (if present) rescales it:
    /// `out = requant(a·b, shift)`.
    Mul {
        a: String,
        b: String,
        output: String,
        #[serde(default)]
        shift: Option<u32>,
    },
    /// elementwise add; `shift` (if present) rescales the sum:
    /// `out = requant(Σ inputs, shift)`.
    Add {
        inputs: Vec<String>,
        output: String,
        #[serde(default)]
        shift: Option<u32>,
    },
    /// top-k on the last dim, choice is an indicator.
    TopK {
        input: String,
        output: String,
        choice: String,
        k: usize,
        /// The routing weights the router softmax produces (Q-RECIP_Q probabilities),
        /// when the combine scales the experts by their share.
        #[serde(default)]
        weights: Option<String>,
    },
    /// The rows of `input` where `choice[·][expert]` is one, in increasing order.
    Gather {
        input: String,
        choice: String,
        expert: usize,
        output: String,
    },
    /// The MoE combine: each expert's gathered rows added back at their positions.
    MoeCombine {
        choice: String,
        terms: Vec<String>,
        output: String,
        /// Per-token routing weights (Q14), when each expert's output is scaled by its
        /// share instead of being summed flat.
        #[serde(default)]
        weights: Option<String>,
    },
    /// MoE weighted sum: out[s] = Σ_e choice[s][e] · term_e[s].
    WeightedSum {
        choice: String,
        terms: Vec<String>,
        output: String,
    },
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ModelSpec {
    pub dims: Dims,
    pub weights: Vec<WeightSpec>,
    pub ops: Vec<Op>,
    pub cells: Vec<String>,
    /// The cells holding the final logits, in vocabulary order. The head proof runs one
    /// claim per entry, so the vocabulary can be committed and proved in row shards: the
    /// argmax is then "every shard is at most `head_max`, and the shard that owns
    /// `head_token` is at `head_max` there". Empty means the single cell `logits`.
    #[serde(default)]
    pub head: Vec<String>,
}
