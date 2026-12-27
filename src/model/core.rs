//! L3-Resident Looped Gated-Recurrent Core (v1: Batched AVX2 GEMM, RAM N-Gram Memory, Dynamic Loops).
//!
//! Architecture:
//!   Token Emb (256 x d) + RAM-Resident N-Gram Embedding Bank (optional, 4 scales)
//!   -> Prelude Block
//!   -> Loop Stack (n_loop_blocks executed `loop_iters` times; supports dynamic per-token early exit!)
//!   -> Coda Block
//!   -> Final RMSNorm -> LM Head (256 x d) + RAM-Resident TAGE Prior (optional)

use crate::kernels::fp32::{gemm_nt_f32, gemm_outer_add_f32, gemm_tt_add_f32, matvec_f32};
use crate::kernels::ternary::{
    PackedTernaryMatrix, quantize_activations_i8, quantize_weights_ste_f32,
};
use crate::model::ngram_mem::{NGRAM_LENS, NgramMemory, SparseNgramGrads};

pub const VOCAB_SIZE: usize = 256;
pub const CONV_K: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecisionMode {
    Dense,
    Ternary,
}

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub d_model: usize,
    pub d_ff: usize,
    pub n_loop_blocks: usize,
    pub loop_iters: usize,
    pub mode: PrecisionMode,
}

impl ModelConfig {
    pub fn num_unique_blocks(&self) -> usize {
        2 + self.n_loop_blocks
    }

    pub fn num_effective_layers(&self) -> usize {
        2 + self.n_loop_blocks * self.loop_iters
    }

    pub fn layer_map(&self, eff_layer: usize) -> (usize, Option<usize>) {
        if eff_layer == 0 {
            (0, None)
        } else if eff_layer == self.num_effective_layers() - 1 {
            (self.num_unique_blocks() - 1, None)
        } else {
            let rel = eff_layer - 1;
            let iter = rel / self.n_loop_blocks;
            let blk = 1 + (rel % self.n_loop_blocks);
            (blk, Some(iter))
        }
    }
}

#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }

    #[inline]
    pub fn next_normal(&mut self, std: f32) -> f32 {
        let u = (self.next_f32() + self.next_f32() + self.next_f32()) - 1.5;
        u * (2.0 * std)
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
fn silu_deriv(x: f32) -> f32 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

fn rmsnorm_fwd(x: &[f32], gamma: &[f32], out: &mut [f32]) -> f32 {
    let d = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv_rms = 1.0 / (ss / d as f32 + 1e-5).sqrt();
    for i in 0..d {
        out[i] = x[i] * inv_rms * gamma[i];
    }
    inv_rms
}

fn rmsnorm_bwd(
    x: &[f32],
    gamma: &[f32],
    inv_rms: f32,
    dy: &[f32],
    dx: &mut [f32],
    dgamma: &mut [f32],
) {
    let d = x.len();
    let mut dot = 0.0f32;
    for i in 0..d {
        let xn = x[i] * inv_rms;
        dgamma[i] += dy[i] * xn;
        dot += dy[i] * gamma[i] * xn;
    }
    let mean_dot = dot / d as f32;
    for i in 0..d {
        let xn = x[i] * inv_rms;
        dx[i] += inv_rms * (dy[i] * gamma[i] - xn * mean_dot);
    }
}

#[derive(Clone)]
pub struct LinearLayer {
    pub rows: usize,
    pub cols: usize,
    pub w: Vec<f32>,
    pub w_ste: Vec<f32>,
}

impl LinearLayer {
    pub fn new(rows: usize, cols: usize, rng: &mut Rng, scale_mult: f32) -> Self {
        let std = scale_mult / (cols as f32).sqrt();
        let w = (0..rows * cols).map(|_| rng.next_normal(std)).collect();
        let w_ste = vec![0.0; rows * cols];
        Self {
            rows,
            cols,
            w,
            w_ste,
        }
    }

    pub fn sync_ste(&mut self, mode: PrecisionMode) {
        if mode == PrecisionMode::Ternary {
            quantize_weights_ste_f32(&self.w, &mut self.w_ste, self.rows, self.cols);
        }
    }

    #[inline]
    pub fn active_w(&self, mode: PrecisionMode) -> &[f32] {
        match mode {
            PrecisionMode::Dense => &self.w,
            PrecisionMode::Ternary => &self.w_ste,
        }
    }

    pub fn pack_ternary(&self) -> PackedTernaryMatrix {
        PackedTernaryMatrix::pack_from_f32(&self.w, self.rows, self.cols)
    }
}

#[derive(Clone)]
pub struct BlockWeights {
    pub norm1: Vec<f32>,
    pub conv_w: Vec<f32>,
    pub w_z: LinearLayer,
    pub w_h: LinearLayer,
    pub w_g: LinearLayer,
    pub w_o: LinearLayer,
    pub norm2: Vec<f32>,
    pub w_fg: LinearLayer,
    pub w_fu: LinearLayer,
    pub w_fd: LinearLayer,
}

impl BlockWeights {
    pub fn new(d_model: usize, d_ff: usize, n_eff_layers: usize, rng: &mut Rng) -> Self {
        let res_scale = 1.0 / (2.0 * n_eff_layers as f32).sqrt();
        let mut conv_w = vec![0.0f32; d_model * CONV_K];
        for d in 0..d_model {
            conv_w[d * CONV_K] = 1.0;
            for k in 1..CONV_K {
                conv_w[d * CONV_K + k] = rng.next_normal(0.05);
            }
        }
        Self {
            norm1: vec![1.0; d_model],
            conv_w,
            w_z: LinearLayer::new(d_model, d_model, rng, 1.0),
            w_h: LinearLayer::new(d_model, d_model, rng, 1.0),
            w_g: LinearLayer::new(d_model, d_model, rng, 1.0),
            w_o: LinearLayer::new(d_model, d_model, rng, res_scale),
            norm2: vec![1.0; d_model],
            w_fg: LinearLayer::new(d_ff, d_model, rng, 1.0),
            w_fu: LinearLayer::new(d_ff, d_model, rng, 1.0),
            w_fd: LinearLayer::new(d_model, d_ff, rng, res_scale),
        }
    }

    pub fn sync_ste(&mut self, mode: PrecisionMode) {
        self.w_z.sync_ste(mode);
        self.w_h.sync_ste(mode);
        self.w_g.sync_ste(mode);
        self.w_o.sync_ste(mode);
        self.w_fg.sync_ste(mode);
        self.w_fu.sync_ste(mode);
        self.w_fd.sync_ste(mode);
    }

    pub fn param_count(&self) -> usize {
        self.norm1.len()
            + self.conv_w.len()
            + self.w_z.w.len()
            + self.w_h.w.len()
            + self.w_g.w.len()
            + self.w_o.w.len()
            + self.norm2.len()
            + self.w_fg.w.len()
            + self.w_fu.w.len()
            + self.w_fd.w.len()
    }
}

#[derive(Clone)]
pub struct BlockGrads {
    pub norm1: Vec<f32>,
    pub conv_w: Vec<f32>,
    pub w_z: Vec<f32>,
    pub w_h: Vec<f32>,
    pub w_g: Vec<f32>,
    pub w_o: Vec<f32>,
    pub norm2: Vec<f32>,
    pub w_fg: Vec<f32>,
    pub w_fu: Vec<f32>,
    pub w_fd: Vec<f32>,
}

impl BlockGrads {
    pub fn zeros(d_model: usize, d_ff: usize) -> Self {
        Self {
            norm1: vec![0.0; d_model],
            conv_w: vec![0.0; d_model * CONV_K],
            w_z: vec![0.0; d_model * d_model],
            w_h: vec![0.0; d_model * d_model],
            w_g: vec![0.0; d_model * d_model],
            w_o: vec![0.0; d_model * d_model],
            norm2: vec![0.0; d_model],
            w_fg: vec![0.0; d_ff * d_model],
            w_fu: vec![0.0; d_ff * d_model],
            w_fd: vec![0.0; d_model * d_ff],
        }
    }

    pub fn zero_out(&mut self) {
        self.norm1.fill(0.0);
        self.conv_w.fill(0.0);
        self.w_z.fill(0.0);
        self.w_h.fill(0.0);
        self.w_g.fill(0.0);
        self.w_o.fill(0.0);
        self.norm2.fill(0.0);
        self.w_fg.fill(0.0);
        self.w_fu.fill(0.0);
        self.w_fd.fill(0.0);
    }

    pub fn add_assign(&mut self, other: &Self) {
        fn acc(a: &mut [f32], b: &[f32]) {
            for (x, &y) in a.iter_mut().zip(b.iter()) {
                *x += y;
            }
        }
        acc(&mut self.norm1, &other.norm1);
        acc(&mut self.conv_w, &other.conv_w);
        acc(&mut self.w_z, &other.w_z);
        acc(&mut self.w_h, &other.w_h);
        acc(&mut self.w_g, &other.w_g);
        acc(&mut self.w_o, &other.w_o);
        acc(&mut self.norm2, &other.norm2);
        acc(&mut self.w_fg, &other.w_fg);
        acc(&mut self.w_fu, &other.w_fu);
        acc(&mut self.w_fd, &other.w_fd);
    }
}

#[derive(Clone)]
pub struct MidnightModel {
    pub cfg: ModelConfig,
    pub emb: Vec<f32>,
    pub loop_emb: Vec<f32>,
    pub blocks: Vec<BlockWeights>,
    pub final_norm: Vec<f32>,
    pub lm_head: Vec<f32>,
    pub tage_alpha: f32,
}

#[derive(Clone)]
pub struct ModelGrads {
    pub emb: Vec<f32>,
    pub loop_emb: Vec<f32>,
    pub blocks: Vec<BlockGrads>,
    pub final_norm: Vec<f32>,
    pub lm_head: Vec<f32>,
    pub tage_alpha: f32,
}

impl ModelGrads {
    pub fn zeros(cfg: &ModelConfig) -> Self {
        Self {
            emb: vec![0.0; VOCAB_SIZE * cfg.d_model],
            loop_emb: vec![0.0; cfg.loop_iters * cfg.d_model],
            blocks: (0..cfg.num_unique_blocks())
                .map(|_| BlockGrads::zeros(cfg.d_model, cfg.d_ff))
                .collect(),
            final_norm: vec![0.0; cfg.d_model],
            lm_head: vec![0.0; VOCAB_SIZE * cfg.d_model],
            tage_alpha: 0.0,
        }
    }

    pub fn zero_out(&mut self) {
        self.emb.fill(0.0);
        self.loop_emb.fill(0.0);
        for b in &mut self.blocks {
            b.zero_out();
        }
        self.final_norm.fill(0.0);
        self.lm_head.fill(0.0);
        self.tage_alpha = 0.0;
    }

    pub fn add_assign(&mut self, other: &Self) {
        for (a, &b) in self.emb.iter_mut().zip(other.emb.iter()) {
            *a += b;
        }
        for (a, &b) in self.loop_emb.iter_mut().zip(other.loop_emb.iter()) {
            *a += b;
        }
        for (ba, bb) in self.blocks.iter_mut().zip(other.blocks.iter()) {
            ba.add_assign(bb);
        }
        for (a, &b) in self.final_norm.iter_mut().zip(other.final_norm.iter()) {
            *a += b;
        }
        for (a, &b) in self.lm_head.iter_mut().zip(other.lm_head.iter()) {
            *a += b;
        }
        self.tage_alpha += other.tage_alpha;
    }
}

/// Pre-allocated flat contiguous per-layer cache for zero-allocation batched GEMM training!
struct FlatLayerCache {
    x_in: Vec<f32>,     // [T * d]
    inv_rms1: Vec<f32>, // [T]
    x_norm1: Vec<f32>,  // [T * d]
    conv_out: Vec<f32>, // [T * d]
    z: Vec<f32>,        // [T * d]
    c: Vec<f32>,        // [T * d]
    g_pre: Vec<f32>,    // [T * d]
    g: Vec<f32>,        // [T * d]
    h_curr: Vec<f32>,   // [T * d]
    mix_in: Vec<f32>,   // [T * d]
    x1: Vec<f32>,       // [T * d]
    inv_rms2: Vec<f32>, // [T]
    x1_norm: Vec<f32>,  // [T * d]
    fg_pre: Vec<f32>,   // [T * d_ff]
    fu: Vec<f32>,       // [T * d_ff]
    f_mid: Vec<f32>,    // [T * d_ff]
}

impl FlatLayerCache {
    fn new(t_len: usize, d: usize, d_ff: usize) -> Self {
        Self {
            x_in: vec![0.0; t_len * d],
            inv_rms1: vec![0.0; t_len],
            x_norm1: vec![0.0; t_len * d],
            conv_out: vec![0.0; t_len * d],
            z: vec![0.0; t_len * d],
            c: vec![0.0; t_len * d],
            g_pre: vec![0.0; t_len * d],
            g: vec![0.0; t_len * d],
            h_curr: vec![0.0; t_len * d],
            mix_in: vec![0.0; t_len * d],
            x1: vec![0.0; t_len * d],
            inv_rms2: vec![0.0; t_len],
            x1_norm: vec![0.0; t_len * d],
            fg_pre: vec![0.0; t_len * d_ff],
            fu: vec![0.0; t_len * d_ff],
            f_mid: vec![0.0; t_len * d_ff],
        }
    }
}

/// Reusable per-thread training workspace (ZERO heap allocations during training steps!).
pub struct TrainWorkspace {
    t_len: usize,
    layers: Vec<FlatLayerCache>,
    touched_ngrams: Vec<[usize; NGRAM_LENS.len()]>,
    x: Vec<f32>,
    z_pre: Vec<f32>,
    c_pre: Vec<f32>,
    mix_out: Vec<f32>,
    f_out: Vec<f32>,
    final_x_in: Vec<f32>,
    final_inv_rms: Vec<f32>,
    final_x_norm: Vec<f32>,
    logits: Vec<f32>,
    dlogits: Vec<f32>,
    dx: Vec<f32>,
    dx_next: Vec<f32>,
    dx1: Vec<f32>,
    dx1_norm: Vec<f32>,
    df_mid: Vec<f32>,
    dfg_pre: Vec<f32>,
    dfu: Vec<f32>,
    dmix_in: Vec<f32>,
    dz_pre: Vec<f32>,
    dc_pre: Vec<f32>,
    dg_pre: Vec<f32>,
    dconv_out: Vec<f32>,
    dx_norm1: Vec<f32>,
    dh_next: Vec<f32>,
}

impl TrainWorkspace {
    pub fn new(cfg: &ModelConfig, t_len: usize) -> Self {
        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let n_eff = cfg.num_effective_layers();
        Self {
            t_len,
            layers: (0..n_eff).map(|_| FlatLayerCache::new(t_len, d, d_ff)).collect(),
            touched_ngrams: vec![[usize::MAX; NGRAM_LENS.len()]; t_len],
            x: vec![0.0; t_len * d],
            z_pre: vec![0.0; t_len * d],
            c_pre: vec![0.0; t_len * d],
            mix_out: vec![0.0; t_len * d],
            f_out: vec![0.0; t_len * d],
            final_x_in: vec![0.0; t_len * d],
            final_inv_rms: vec![0.0; t_len],
            final_x_norm: vec![0.0; t_len * d],
            logits: vec![0.0; t_len * VOCAB_SIZE],
            dlogits: vec![0.0; t_len * VOCAB_SIZE],
            dx: vec![0.0; t_len * d],
            dx_next: vec![0.0; t_len * d],
            dx1: vec![0.0; t_len * d],
            dx1_norm: vec![0.0; t_len * d],
            df_mid: vec![0.0; t_len * d_ff],
            dfg_pre: vec![0.0; t_len * d_ff],
            dfu: vec![0.0; t_len * d_ff],
            dmix_in: vec![0.0; t_len * d],
            dz_pre: vec![0.0; t_len * d],
            dc_pre: vec![0.0; t_len * d],
            dg_pre: vec![0.0; t_len * d],
            dconv_out: vec![0.0; t_len * d],
            dx_norm1: vec![0.0; t_len * d],
            dh_next: vec![0.0; d],
        }
    }
}

impl MidnightModel {
    pub fn new(cfg: ModelConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let d = cfg.d_model;
        let n_eff = cfg.num_effective_layers();
        let emb = (0..VOCAB_SIZE * d).map(|_| rng.next_normal(0.02)).collect();
        let loop_emb = (0..cfg.loop_iters * d)
            .map(|_| rng.next_normal(0.02))
            .collect();
        let blocks = (0..cfg.num_unique_blocks())
            .map(|_| BlockWeights::new(d, cfg.d_ff, n_eff, &mut rng))
            .collect();
        let final_norm = vec![1.0; d];
        let head_std = 1.0 / (d as f32).sqrt();
        let lm_head = (0..VOCAB_SIZE * d)
            .map(|_| rng.next_normal(head_std))
            .collect();

        let mut model = Self {
            cfg,
            emb,
            loop_emb,
            blocks,
            final_norm,
            lm_head,
            tage_alpha: 0.75,
        };
        model.sync_ste();
        model
    }

    pub fn sync_ste(&mut self) {
        let mode = self.cfg.mode;
        for b in &mut self.blocks {
            b.sync_ste(mode);
        }
    }

    pub fn param_count(&self) -> usize {
        let block_params: usize = self.blocks.iter().map(|b| b.param_count()).sum();
        self.emb.len() + self.loop_emb.len() + block_params + self.final_norm.len() + self.lm_head.len()
    }

    pub fn fp32_weight_bytes(&self) -> usize {
        self.param_count() * 4
    }

    /// Zero-allocation batched GEMM forward + exact BPTT backward on a sequence of `T + 1` bytes.
    /// `full_corpus` and `start_pos` allow N-gram lookups to see real preceding bytes before `start_pos`.
    pub fn forward_backward_batched(
        &self,
        full_corpus: &[u8],
        start_pos: usize,
        ws: &mut TrainWorkspace,
        ngram_mem: Option<&NgramMemory>,
        tage_priors: Option<&[[f32; VOCAB_SIZE]]>,
        grads: &mut ModelGrads,
        mut ngram_grads: Option<&mut SparseNgramGrads>,
    ) -> f64 {
        let t_len = ws.t_len;
        let tokens = &full_corpus[start_pos..start_pos + t_len + 1];
        let d = self.cfg.d_model;
        let d_ff = self.cfg.d_ff;
        let n_eff = self.cfg.num_effective_layers();
        let mode = self.cfg.mode;
        let max_ng = NGRAM_LENS[NGRAM_LENS.len() - 1];

        // 1. Token embeddings + optional RAM N-gram embedding lookup
        for t in 0..t_len {
            let tok = tokens[t] as usize;
            let dst = &mut ws.x[t * d..(t + 1) * d];
            dst.copy_from_slice(&self.emb[tok * d..(tok + 1) * d]);
            if let Some(nm) = ngram_mem {
                let abs_end = start_pos + t + 1;
                let abs_start = abs_end.saturating_sub(max_ng);
                ws.touched_ngrams[t] = nm.lookup_add(&full_corpus[abs_start..abs_end], dst);
            }
        }

        // 2. Forward through all effective layers (batched GEMMs!)
        for l in 0..n_eff {
            let (blk_idx, loop_iter) = self.cfg.layer_map(l);
            let blk = &self.blocks[blk_idx];
            let lc = &mut ws.layers[l];

            if let Some(iter) = loop_iter {
                let le = &self.loop_emb[iter * d..(iter + 1) * d];
                for t in 0..t_len {
                    let xt = &mut ws.x[t * d..(t + 1) * d];
                    for i in 0..d {
                        xt[i] += le[i];
                    }
                }
            }

            lc.x_in.copy_from_slice(&ws.x);

            // RMSNorm1
            for t in 0..t_len {
                lc.inv_rms1[t] = rmsnorm_fwd(
                    &lc.x_in[t * d..(t + 1) * d],
                    &blk.norm1,
                    &mut lc.x_norm1[t * d..(t + 1) * d],
                );
            }

            // Causal depthwise conv (k=4)
            for t in 0..t_len {
                let dst = &mut lc.conv_out[t * d..(t + 1) * d];
                let xn0 = &lc.x_norm1[t * d..(t + 1) * d];
                for i in 0..d {
                    let mut acc = blk.conv_w[i * CONV_K] * xn0[i];
                    for k in 1..CONV_K {
                        if t >= k {
                            acc += blk.conv_w[i * CONV_K + k] * lc.x_norm1[(t - k) * d + i];
                        }
                    }
                    dst[i] = acc;
                }
            }

            // Batched GEMM for W_z, W_h, W_g across all T timesteps
            gemm_nt_f32(blk.w_z.active_w(mode), &lc.conv_out, &mut ws.z_pre, d, d, t_len);
            gemm_nt_f32(blk.w_h.active_w(mode), &lc.conv_out, &mut ws.c_pre, d, d, t_len);
            gemm_nt_f32(blk.w_g.active_w(mode), &lc.conv_out, &mut lc.g_pre, d, d, t_len);

            // Sequential gated recurrence (tiny elementwise scan in L1 cache)
            for t in 0..t_len {
                let off = t * d;
                for i in 0..d {
                    let h_prev = if t == 0 { 0.0 } else { lc.h_curr[(t - 1) * d + i] };
                    let zi = sigmoid(ws.z_pre[off + i]);
                    let ci = ws.c_pre[off + i].tanh();
                    let gi = silu(lc.g_pre[off + i]);
                    let hi = (1.0 - zi) * h_prev + zi * ci;
                    lc.z[off + i] = zi;
                    lc.c[off + i] = ci;
                    lc.g[off + i] = gi;
                    lc.h_curr[off + i] = hi;
                    lc.mix_in[off + i] = gi * hi;
                }
            }

            // Batched GEMM for W_o
            gemm_nt_f32(blk.w_o.active_w(mode), &lc.mix_in, &mut ws.mix_out, d, d, t_len);

            // Residual + RMSNorm2
            for i in 0..t_len * d {
                lc.x1[i] = lc.x_in[i] + ws.mix_out[i];
            }
            for t in 0..t_len {
                lc.inv_rms2[t] = rmsnorm_fwd(
                    &lc.x1[t * d..(t + 1) * d],
                    &blk.norm2,
                    &mut lc.x1_norm[t * d..(t + 1) * d],
                );
            }

            // Batched GEMM for SwiGLU FFN
            gemm_nt_f32(blk.w_fg.active_w(mode), &lc.x1_norm, &mut lc.fg_pre, d_ff, d, t_len);
            gemm_nt_f32(blk.w_fu.active_w(mode), &lc.x1_norm, &mut lc.fu, d_ff, d, t_len);
            for i in 0..t_len * d_ff {
                lc.f_mid[i] = silu(lc.fg_pre[i]) * lc.fu[i];
            }
            gemm_nt_f32(blk.w_fd.active_w(mode), &lc.f_mid, &mut ws.f_out, d, d_ff, t_len);

            for i in 0..t_len * d {
                ws.x[i] = lc.x1[i] + ws.f_out[i];
            }
        }

        // 3. Final RMSNorm + Batched LM Head
        ws.final_x_in.copy_from_slice(&ws.x);
        for t in 0..t_len {
            ws.final_inv_rms[t] = rmsnorm_fwd(
                &ws.final_x_in[t * d..(t + 1) * d],
                &self.final_norm,
                &mut ws.final_x_norm[t * d..(t + 1) * d],
            );
        }
        gemm_nt_f32(&self.lm_head, &ws.final_x_norm, &mut ws.logits, VOCAB_SIZE, d, t_len);

        // 4. Softmax + Cross-entropy + dlogits
        let inv_t = 1.0 / t_len as f32;
        let mut total_loss = 0.0f64;
        for t in 0..t_len {
            let l_slice = &mut ws.logits[t * VOCAB_SIZE..(t + 1) * VOCAB_SIZE];
            if let Some(priors) = tage_priors {
                let p = &priors[t];
                for v in 0..VOCAB_SIZE {
                    l_slice[v] += self.tage_alpha * p[v];
                }
            }
            let mut max_l = f32::NEG_INFINITY;
            for &v in l_slice.iter() {
                if v > max_l {
                    max_l = v;
                }
            }
            let mut sum_exp = 0.0f32;
            let dl_slice = &mut ws.dlogits[t * VOCAB_SIZE..(t + 1) * VOCAB_SIZE];
            for v in 0..VOCAB_SIZE {
                let e = (l_slice[v] - max_l).exp();
                dl_slice[v] = e;
                sum_exp += e;
            }
            let inv_sum = 1.0 / sum_exp;
            let target = tokens[t + 1] as usize;
            let p_target = (dl_slice[target] * inv_sum).max(1e-12);
            total_loss += -(p_target as f64).ln();

            for v in 0..VOCAB_SIZE {
                dl_slice[v] = (dl_slice[v] * inv_sum) * inv_t;
            }
            dl_slice[target] -= inv_t;

            if let Some(priors) = tage_priors {
                let p = &priors[t];
                let mut da = 0.0f32;
                for v in 0..VOCAB_SIZE {
                    da += dl_slice[v] * p[v];
                }
                grads.tage_alpha += da;
            }
        }

        // 5. Backward: LM head + Final RMSNorm (batched GEMM!)
        ws.dx_next.fill(0.0);
        gemm_tt_add_f32(&self.lm_head, &ws.dlogits, &mut ws.dx_next, VOCAB_SIZE, d, t_len);
        gemm_outer_add_f32(&mut grads.lm_head, &ws.dlogits, &ws.final_x_norm, VOCAB_SIZE, d, t_len);

        ws.dx.fill(0.0);
        for t in 0..t_len {
            rmsnorm_bwd(
                &ws.final_x_in[t * d..(t + 1) * d],
                &self.final_norm,
                ws.final_inv_rms[t],
                &ws.dx_next[t * d..(t + 1) * d],
                &mut ws.dx[t * d..(t + 1) * d],
                &mut grads.final_norm,
            );
        }

        // 6. Backward through effective layers in reverse
        for l in (0..n_eff).rev() {
            let (blk_idx, loop_iter) = self.cfg.layer_map(l);
            let blk = &self.blocks[blk_idx];
            let bg = &mut grads.blocks[blk_idx];
            let lc = &ws.layers[l];

            // Residual around FFN
            ws.dx1.copy_from_slice(&ws.dx);

            // W_fd backward (batched GEMM)
            ws.df_mid.fill(0.0);
            gemm_tt_add_f32(blk.w_fd.active_w(mode), &ws.dx, &mut ws.df_mid, d, d_ff, t_len);
            gemm_outer_add_f32(&mut bg.w_fd, &ws.dx, &lc.f_mid, d, d_ff, t_len);

            // SwiGLU backward
            for i in 0..t_len * d_ff {
                ws.dfg_pre[i] = ws.df_mid[i] * lc.fu[i] * silu_deriv(lc.fg_pre[i]);
                ws.dfu[i] = ws.df_mid[i] * silu(lc.fg_pre[i]);
            }

            // W_fg, W_fu backward (batched GEMM)
            ws.dx1_norm.fill(0.0);
            gemm_tt_add_f32(blk.w_fg.active_w(mode), &ws.dfg_pre, &mut ws.dx1_norm, d_ff, d, t_len);
            gemm_outer_add_f32(&mut bg.w_fg, &ws.dfg_pre, &lc.x1_norm, d_ff, d, t_len);
            gemm_tt_add_f32(blk.w_fu.active_w(mode), &ws.dfu, &mut ws.dx1_norm, d_ff, d, t_len);
            gemm_outer_add_f32(&mut bg.w_fu, &ws.dfu, &lc.x1_norm, d_ff, d, t_len);

            // RMSNorm2 backward into dx1
            for t in 0..t_len {
                rmsnorm_bwd(
                    &lc.x1[t * d..(t + 1) * d],
                    &blk.norm2,
                    lc.inv_rms2[t],
                    &ws.dx1_norm[t * d..(t + 1) * d],
                    &mut ws.dx1[t * d..(t + 1) * d],
                    &mut bg.norm2,
                );
            }

            // Residual around recurrence
            ws.dx.copy_from_slice(&ws.dx1);

            // W_o backward (batched GEMM)
            ws.dmix_in.fill(0.0);
            gemm_tt_add_f32(blk.w_o.active_w(mode), &ws.dx1, &mut ws.dmix_in, d, d, t_len);
            gemm_outer_add_f32(&mut bg.w_o, &ws.dx1, &lc.mix_in, d, d, t_len);

            // Sequential recurrence backward (reverse scan in L1 cache)
            ws.dh_next.fill(0.0);
            for t in (0..t_len).rev() {
                let off = t * d;
                for i in 0..d {
                    let h_prev = if t == 0 { 0.0 } else { lc.h_curr[(t - 1) * d + i] };
                    let dh = ws.dmix_in[off + i] * lc.g[off + i] + ws.dh_next[i];
                    ws.dg_pre[off + i] = ws.dmix_in[off + i] * lc.h_curr[off + i] * silu_deriv(lc.g_pre[off + i]);
                    let dz = dh * (lc.c[off + i] - h_prev);
                    ws.dz_pre[off + i] = dz * lc.z[off + i] * (1.0 - lc.z[off + i]);
                    let dc = dh * lc.z[off + i];
                    ws.dc_pre[off + i] = dc * (1.0 - lc.c[off + i] * lc.c[off + i]);
                    ws.dh_next[i] = dh * (1.0 - lc.z[off + i]);
                }
            }

            // W_z, W_h, W_g backward (batched GEMM)
            ws.dconv_out.fill(0.0);
            gemm_tt_add_f32(blk.w_z.active_w(mode), &ws.dz_pre, &mut ws.dconv_out, d, d, t_len);
            gemm_outer_add_f32(&mut bg.w_z, &ws.dz_pre, &lc.conv_out, d, d, t_len);
            gemm_tt_add_f32(blk.w_h.active_w(mode), &ws.dc_pre, &mut ws.dconv_out, d, d, t_len);
            gemm_outer_add_f32(&mut bg.w_h, &ws.dc_pre, &lc.conv_out, d, d, t_len);
            gemm_tt_add_f32(blk.w_g.active_w(mode), &ws.dg_pre, &mut ws.dconv_out, d, d, t_len);
            gemm_outer_add_f32(&mut bg.w_g, &ws.dg_pre, &lc.conv_out, d, d, t_len);

            // Causal depthwise conv backward
            ws.dx_norm1.fill(0.0);
            for t in 0..t_len {
                let dco_t = &ws.dconv_out[t * d..(t + 1) * d];
                for i in 0..d {
                    let dco = dco_t[i];
                    bg.conv_w[i * CONV_K] += dco * lc.x_norm1[t * d + i];
                    ws.dx_norm1[t * d + i] += dco * blk.conv_w[i * CONV_K];
                    for k in 1..CONV_K {
                        if t >= k {
                            bg.conv_w[i * CONV_K + k] += dco * lc.x_norm1[(t - k) * d + i];
                            ws.dx_norm1[(t - k) * d + i] += dco * blk.conv_w[i * CONV_K + k];
                        }
                    }
                }
            }

            // RMSNorm1 backward into dx
            for t in 0..t_len {
                rmsnorm_bwd(
                    &lc.x_in[t * d..(t + 1) * d],
                    &blk.norm1,
                    lc.inv_rms1[t],
                    &ws.dx_norm1[t * d..(t + 1) * d],
                    &mut ws.dx[t * d..(t + 1) * d],
                    &mut bg.norm1,
                );
            }

            // Loop embedding backward
            if let Some(iter) = loop_iter {
                let gle = &mut grads.loop_emb[iter * d..(iter + 1) * d];
                for t in 0..t_len {
                    let dxt = &ws.dx[t * d..(t + 1) * d];
                    for i in 0..d {
                        gle[i] += dxt[i];
                    }
                }
            }
        }

        // 7. Token embedding + sparse N-gram embedding backward
        for t in 0..t_len {
            let dxt = &ws.dx[t * d..(t + 1) * d];
            let tok = tokens[t] as usize;
            let gemb = &mut grads.emb[tok * d..(tok + 1) * d];
            for i in 0..d {
                gemb[i] += dxt[i];
            }
            if let Some(ref mut ng) = ngram_grads {
                for &b in &ws.touched_ngrams[t] {
                    if b != usize::MAX {
                        ng.add_row(b, dxt);
                    }
                }
            }
        }

        total_loss * inv_t as f64
    }
}

pub struct AdamW {
    pub step: u64,
    pub weight_decay: f32,
    m_emb: Vec<f32>,
    v_emb: Vec<f32>,
    m_loop: Vec<f32>,
    v_loop: Vec<f32>,
    m_blocks: Vec<BlockGrads>,
    v_blocks: Vec<BlockGrads>,
    m_fnorm: Vec<f32>,
    v_fnorm: Vec<f32>,
    m_head: Vec<f32>,
    v_head: Vec<f32>,
    m_alpha: f32,
    v_alpha: f32,
}

impl AdamW {
    pub fn new(cfg: &ModelConfig, weight_decay: f32) -> Self {
        Self {
            step: 0,
            weight_decay,
            m_emb: vec![0.0; VOCAB_SIZE * cfg.d_model],
            v_emb: vec![0.0; VOCAB_SIZE * cfg.d_model],
            m_loop: vec![0.0; cfg.loop_iters * cfg.d_model],
            v_loop: vec![0.0; cfg.loop_iters * cfg.d_model],
            m_blocks: (0..cfg.num_unique_blocks())
                .map(|_| BlockGrads::zeros(cfg.d_model, cfg.d_ff))
                .collect(),
            v_blocks: (0..cfg.num_unique_blocks())
                .map(|_| BlockGrads::zeros(cfg.d_model, cfg.d_ff))
                .collect(),
            m_fnorm: vec![0.0; cfg.d_model],
            v_fnorm: vec![0.0; cfg.d_model],
            m_head: vec![0.0; VOCAB_SIZE * cfg.d_model],
            v_head: vec![0.0; VOCAB_SIZE * cfg.d_model],
            m_alpha: 0.0,
            v_alpha: 0.0,
        }
    }

    pub fn update(&mut self, model: &mut MidnightModel, grads: &ModelGrads, lr: f32, grad_clip: f32) {
        self.step += 1;
        let t = self.step as f32;
        let b1 = 0.9f32;
        let b2 = 0.95f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - b1.powf(t);
        let bc2 = 1.0 - b2.powf(t);

        let mut norm_sq = 0.0f64;
        let add_norm = |s: &[f32], acc: &mut f64| {
            for &g in s {
                *acc += (g as f64) * (g as f64);
            }
        };
        add_norm(&grads.emb, &mut norm_sq);
        add_norm(&grads.loop_emb, &mut norm_sq);
        add_norm(&grads.final_norm, &mut norm_sq);
        add_norm(&grads.lm_head, &mut norm_sq);
        for b in &grads.blocks {
            add_norm(&b.norm1, &mut norm_sq);
            add_norm(&b.conv_w, &mut norm_sq);
            add_norm(&b.w_z, &mut norm_sq);
            add_norm(&b.w_h, &mut norm_sq);
            add_norm(&b.w_g, &mut norm_sq);
            add_norm(&b.w_o, &mut norm_sq);
            add_norm(&b.norm2, &mut norm_sq);
            add_norm(&b.w_fg, &mut norm_sq);
            add_norm(&b.w_fu, &mut norm_sq);
            add_norm(&b.w_fd, &mut norm_sq);
        }
        let gnorm = norm_sq.sqrt() as f32;
        let gscale = if gnorm > grad_clip { grad_clip / gnorm } else { 1.0 };

        let wd = self.weight_decay;
        let apply = |p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], decay: f32| {
            for i in 0..p.len() {
                let gi = g[i] * gscale;
                m[i] = b1 * m[i] + (1.0 - b1) * gi;
                v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                let mh = m[i] / bc1;
                let vh = v[i] / bc2;
                p[i] -= lr * (mh / (vh.sqrt() + eps) + decay * p[i]);
            }
        };

        apply(&mut model.emb, &grads.emb, &mut self.m_emb, &mut self.v_emb, 0.0);
        apply(&mut model.loop_emb, &grads.loop_emb, &mut self.m_loop, &mut self.v_loop, 0.0);
        apply(&mut model.final_norm, &grads.final_norm, &mut self.m_fnorm, &mut self.v_fnorm, 0.0);
        apply(&mut model.lm_head, &grads.lm_head, &mut self.m_head, &mut self.v_head, wd);

        for i in 0..model.blocks.len() {
            let b = &mut model.blocks[i];
            let g = &grads.blocks[i];
            let m = &mut self.m_blocks[i];
            let v = &mut self.v_blocks[i];
            apply(&mut b.norm1, &g.norm1, &mut m.norm1, &mut v.norm1, 0.0);
            apply(&mut b.conv_w, &g.conv_w, &mut m.conv_w, &mut v.conv_w, 0.0);
            apply(&mut b.w_z.w, &g.w_z, &mut m.w_z, &mut v.w_z, wd);
            apply(&mut b.w_h.w, &g.w_h, &mut m.w_h, &mut v.w_h, wd);
            apply(&mut b.w_g.w, &g.w_g, &mut m.w_g, &mut v.w_g, wd);
            apply(&mut b.w_o.w, &g.w_o, &mut m.w_o, &mut v.w_o, wd);
            apply(&mut b.norm2, &g.norm2, &mut m.norm2, &mut v.norm2, 0.0);
            apply(&mut b.w_fg.w, &g.w_fg, &mut m.w_fg, &mut v.w_fg, wd);
            apply(&mut b.w_fu.w, &g.w_fu, &mut m.w_fu, &mut v.w_fu, wd);
            apply(&mut b.w_fd.w, &g.w_fd, &mut m.w_fd, &mut v.w_fd, wd);
        }

        let ga = grads.tage_alpha * gscale;
        self.m_alpha = b1 * self.m_alpha + (1.0 - b1) * ga;
        self.v_alpha = b2 * self.v_alpha + (1.0 - b2) * ga * ga;
        let mh = self.m_alpha / bc1;
        let vh = self.v_alpha / bc2;
        model.tage_alpha = (model.tage_alpha - lr * mh / (vh.sqrt() + eps)).clamp(0.0, 2.0);

        model.sync_ste();
    }
}

pub enum InferenceLinear {
    Dense { rows: usize, cols: usize, w: Vec<f32> },
    Ternary(PackedTernaryMatrix),
}

impl InferenceLinear {
    fn from_layer(layer: &LinearLayer, mode: PrecisionMode) -> Self {
        match mode {
            PrecisionMode::Dense => InferenceLinear::Dense {
                rows: layer.rows,
                cols: layer.cols,
                w: layer.w.clone(),
            },
            PrecisionMode::Ternary => InferenceLinear::Ternary(layer.pack_ternary()),
        }
    }

    fn memory_bytes(&self) -> usize {
        match self {
            InferenceLinear::Dense { w, .. } => w.len() * 4,
            InferenceLinear::Ternary(m) => m.memory_bytes(),
        }
    }

    #[inline]
    fn matvec(&self, x: &[f32], x_i8_buf: &mut [i8], y: &mut [f32]) {
        match self {
            InferenceLinear::Dense { rows, cols, w } => matvec_f32(w, x, y, *rows, *cols),
            InferenceLinear::Ternary(m) => {
                let scale = quantize_activations_i8(x, &mut x_i8_buf[..m.cols]);
                m.matvec_i8(&x_i8_buf[..m.cols], scale, y);
            }
        }
    }

    #[inline]
    fn matvec_prequant(&self, x: &[f32], x_i8: &[i8], act_scale: f32, y: &mut [f32]) {
        match self {
            InferenceLinear::Dense { rows, cols, w } => matvec_f32(w, x, y, *rows, *cols),
            InferenceLinear::Ternary(m) => m.matvec_i8(x_i8, act_scale, y),
        }
    }
}

pub struct InferenceBlock {
    norm1: Vec<f32>,
    conv_w: Vec<f32>,
    w_z: InferenceLinear,
    w_h: InferenceLinear,
    w_g: InferenceLinear,
    w_o: InferenceLinear,
    norm2: Vec<f32>,
    w_fg: InferenceLinear,
    w_fu: InferenceLinear,
    w_fd: InferenceLinear,
}

impl InferenceBlock {
    fn memory_bytes(&self) -> usize {
        (self.norm1.len() + self.conv_w.len() + self.norm2.len()) * 4
            + self.w_z.memory_bytes()
            + self.w_h.memory_bytes()
            + self.w_g.memory_bytes()
            + self.w_o.memory_bytes()
            + self.w_fg.memory_bytes()
            + self.w_fu.memory_bytes()
            + self.w_fd.memory_bytes()
    }
}

pub struct InferenceEngine {
    pub cfg: ModelConfig,
    emb: Vec<f32>,
    loop_emb: Vec<f32>,
    blocks: Vec<InferenceBlock>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
    pub tage_alpha: f32,
}

pub struct InferenceState {
    h: Vec<Vec<f32>>,
    conv_hist: Vec<Vec<Vec<f32>>>,
    x: Vec<f32>,
    x_norm: Vec<f32>,
    conv_out: Vec<f32>,
    x_i8: Vec<i8>,
    z_pre: Vec<f32>,
    c_pre: Vec<f32>,
    g_pre: Vec<f32>,
    mix_in: Vec<f32>,
    mix_out: Vec<f32>,
    fg_pre: Vec<f32>,
    fu: Vec<f32>,
    f_mid: Vec<f32>,
    f_out: Vec<f32>,
}

impl InferenceState {
    pub fn new(cfg: &ModelConfig) -> Self {
        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let n_eff = cfg.num_effective_layers();
        let max_dim = d.max(d_ff);
        Self {
            h: (0..n_eff).map(|_| vec![0.0; d]).collect(),
            conv_hist: (0..n_eff)
                .map(|_| (0..CONV_K - 1).map(|_| vec![0.0; d]).collect())
                .collect(),
            x: vec![0.0; d],
            x_norm: vec![0.0; d],
            conv_out: vec![0.0; d],
            x_i8: vec![0; max_dim],
            z_pre: vec![0.0; d],
            c_pre: vec![0.0; d],
            g_pre: vec![0.0; d],
            mix_in: vec![0.0; d],
            mix_out: vec![0.0; d],
            fg_pre: vec![0.0; d_ff],
            fu: vec![0.0; d_ff],
            f_mid: vec![0.0; d_ff],
            f_out: vec![0.0; d],
        }
    }
}

impl InferenceEngine {
    pub fn from_model(model: &MidnightModel) -> Self {
        let mode = model.cfg.mode;
        let blocks = model
            .blocks
            .iter()
            .map(|b| InferenceBlock {
                norm1: b.norm1.clone(),
                conv_w: b.conv_w.clone(),
                w_z: InferenceLinear::from_layer(&b.w_z, mode),
                w_h: InferenceLinear::from_layer(&b.w_h, mode),
                w_g: InferenceLinear::from_layer(&b.w_g, mode),
                w_o: InferenceLinear::from_layer(&b.w_o, mode),
                norm2: b.norm2.clone(),
                w_fg: InferenceLinear::from_layer(&b.w_fg, mode),
                w_fu: InferenceLinear::from_layer(&b.w_fu, mode),
                w_fd: InferenceLinear::from_layer(&b.w_fd, mode),
            })
            .collect();
        Self {
            cfg: model.cfg.clone(),
            emb: model.emb.clone(),
            loop_emb: model.loop_emb.clone(),
            blocks,
            final_norm: model.final_norm.clone(),
            lm_head: model.lm_head.clone(),
            tage_alpha: model.tage_alpha,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        let b: usize = self.blocks.iter().map(|b| b.memory_bytes()).sum();
        b + (self.emb.len() + self.loop_emb.len() + self.final_norm.len() + self.lm_head.len()) * 4
    }

    /// Zero-allocation single-token forward pass.
    /// - `ngram_ctx`: optional trailing bytes ending with `tok` for RAM N-gram embedding lookup.
    /// - `active_loop_iters`: dynamic per-token loop count (`1..=cfg.loop_iters`)!
    pub fn step_ex(
        &self,
        tok: u8,
        ngram_mem: Option<&NgramMemory>,
        ngram_ctx: &[u8],
        active_loop_iters: usize,
        st: &mut InferenceState,
        out_logits: &mut [f32; VOCAB_SIZE],
    ) {
        let d = self.cfg.d_model;
        let d_ff = self.cfg.d_ff;
        let n_eff = self.cfg.num_effective_layers();
        let is_ternary = self.cfg.mode == PrecisionMode::Ternary;
        let max_iter = active_loop_iters.clamp(1, self.cfg.loop_iters);

        st.x.copy_from_slice(&self.emb[tok as usize * d..(tok as usize + 1) * d]);
        if let Some(nm) = ngram_mem {
            nm.lookup_add(ngram_ctx, &mut st.x);
        }

        for l in 0..n_eff {
            let (blk_idx, loop_iter) = self.cfg.layer_map(l);
            // Dynamic CPU early-exit: skip extra loop passes on easy tokens!
            if let Some(iter) = loop_iter {
                if iter >= max_iter {
                    continue;
                }
            }
            let blk = &self.blocks[blk_idx];

            if let Some(iter) = loop_iter {
                let le = &self.loop_emb[iter * d..(iter + 1) * d];
                for i in 0..d {
                    st.x[i] += le[i];
                }
            }

            rmsnorm_fwd(&st.x, &blk.norm1, &mut st.x_norm);

            let hist = &mut st.conv_hist[l];
            for i in 0..d {
                let base = i * CONV_K;
                st.conv_out[i] = blk.conv_w[base] * st.x_norm[i]
                    + blk.conv_w[base + 1] * hist[0][i]
                    + blk.conv_w[base + 2] * hist[1][i]
                    + blk.conv_w[base + 3] * hist[2][i];
            }
            hist.rotate_right(1);
            hist[0].copy_from_slice(&st.x_norm);

            let act_sc = if is_ternary {
                quantize_activations_i8(&st.conv_out, &mut st.x_i8[..d])
            } else {
                0.0
            };
            blk.w_z.matvec_prequant(&st.conv_out, &st.x_i8[..d], act_sc, &mut st.z_pre);
            blk.w_h.matvec_prequant(&st.conv_out, &st.x_i8[..d], act_sc, &mut st.c_pre);
            blk.w_g.matvec_prequant(&st.conv_out, &st.x_i8[..d], act_sc, &mut st.g_pre);

            let hl = &mut st.h[l];
            for i in 0..d {
                let z = sigmoid(st.z_pre[i]);
                let c = st.c_pre[i].tanh();
                let g = silu(st.g_pre[i]);
                let hi = (1.0 - z) * hl[i] + z * c;
                hl[i] = hi;
                st.mix_in[i] = g * hi;
            }

            blk.w_o.matvec(&st.mix_in, &mut st.x_i8, &mut st.mix_out);
            for i in 0..d {
                st.x[i] += st.mix_out[i];
            }

            rmsnorm_fwd(&st.x, &blk.norm2, &mut st.x_norm);
            let act_sc2 = if is_ternary {
                quantize_activations_i8(&st.x_norm, &mut st.x_i8[..d])
            } else {
                0.0
            };
            blk.w_fg.matvec_prequant(&st.x_norm, &st.x_i8[..d], act_sc2, &mut st.fg_pre);
            blk.w_fu.matvec_prequant(&st.x_norm, &st.x_i8[..d], act_sc2, &mut st.fu);
            for i in 0..d_ff {
                st.f_mid[i] = silu(st.fg_pre[i]) * st.fu[i];
            }
            blk.w_fd.matvec(&st.f_mid, &mut st.x_i8, &mut st.f_out);
            for i in 0..d {
                st.x[i] += st.f_out[i];
            }
        }

        rmsnorm_fwd(&st.x, &self.final_norm, &mut st.x_norm);
        matvec_f32(&self.lm_head, &st.x_norm, out_logits, VOCAB_SIZE, d);
    }

    pub fn step(&self, tok: u8, st: &mut InferenceState, out_logits: &mut [f32; VOCAB_SIZE]) {
        self.step_ex(tok, None, &[], self.cfg.loop_iters, st, out_logits);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_batched_backprop_and_ngram_matches_finite_diff() {
        let cfg = ModelConfig {
            d_model: 32,
            d_ff: 64,
            n_loop_blocks: 1,
            loop_iters: 2,
            mode: PrecisionMode::Dense,
        };
        let mut model = MidnightModel::new(cfg.clone(), 42);
        let mut nm = NgramMemory::new_mb(1, 32);
        // Seed a bit of signal into ngram memory
        for (i, v) in nm.table.iter_mut().enumerate().take(4096) {
            *v = ((i % 17) as f32 - 8.0) * 0.01;
        }
        let tokens = b"Once upon a time, a little cat ran.";
        let t_len = tokens.len() - 1;
        let mut ws = TrainWorkspace::new(&cfg, t_len);
        let mut grads = ModelGrads::zeros(&cfg);
        let mut ng_grads = SparseNgramGrads::new(32);

        let _loss = model.forward_backward_batched(
            tokens,
            0,
            &mut ws,
            Some(&nm),
            None,
            &mut grads,
            Some(&mut ng_grads),
        );

        let eps = 1e-3f32;
        let mut dummy_g = ModelGrads::zeros(&cfg);

        macro_rules! check {
            ($name:expr, $param:expr, $grad:expr) => {{
                let orig = $param;
                $param = orig + eps;
                let lp = model.forward_backward_batched(tokens, 0, &mut ws, Some(&nm), None, &mut dummy_g, None);
                $param = orig - eps;
                let lm = model.forward_backward_batched(tokens, 0, &mut ws, Some(&nm), None, &mut dummy_g, None);
                $param = orig;
                let num = ((lp - lm) / (2.0 * eps as f64)) as f32;
                let err = ($grad - num).abs();
                let denom = $grad.abs().max(num.abs()).max(1e-4);
                assert!(
                    err / denom < 2e-2 || err < 1e-4,
                    "{}: analytic={} numeric={} rel_err={}",
                    $name,
                    $grad,
                    num,
                    err / denom
                );
            }};
        }

        check!("emb", model.emb[b'O' as usize * 32 + 3], grads.emb[b'O' as usize * 32 + 3]);
        check!("loop_emb[1]", model.loop_emb[32 + 5], grads.loop_emb[32 + 5]);
        check!("blk1.conv_w", model.blocks[1].conv_w[4 * CONV_K + 2], grads.blocks[1].conv_w[4 * CONV_K + 2]);
        check!("blk1.w_z", model.blocks[1].w_z.w[7 * 32 + 11], grads.blocks[1].w_z[7 * 32 + 11]);
        check!("blk1.w_fg", model.blocks[1].w_fg.w[10 * 32 + 4], grads.blocks[1].w_fg[10 * 32 + 4]);
        check!("lm_head", model.lm_head[b'e' as usize * 32 + 2], grads.lm_head[b'e' as usize * 32 + 2]);

        // Also check one touched N-gram embedding bucket!
        let (&bucket, gvec) = ng_grads.rows.iter().next().unwrap();
        let analytic_ng = gvec[5];
        let orig = nm.table[bucket * 32 + 5];
        nm.table[bucket * 32 + 5] = orig + eps;
        let lp = model.forward_backward_batched(tokens, 0, &mut ws, Some(&nm), None, &mut dummy_g, None);
        nm.table[bucket * 32 + 5] = orig - eps;
        let lm = model.forward_backward_batched(tokens, 0, &mut ws, Some(&nm), None, &mut dummy_g, None);
        nm.table[bucket * 32 + 5] = orig;
        let num_ng = ((lp - lm) / (2.0 * eps as f64)) as f32;
        let err = (analytic_ng - num_ng).abs();
        let denom = analytic_ng.abs().max(num_ng.abs()).max(1e-4);
        assert!(
            err / denom < 2e-2 || err < 1e-4,
            "ngram_mem: analytic={analytic_ng} numeric={num_ng} rel_err={}",
            err / denom
        );
    }
}
