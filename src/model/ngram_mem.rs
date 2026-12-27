//! RAM-Resident Learned Multi-Scale N-Gram Embedding Bank (Engram / Memory-Layer style).
//!
//! Gives a tiny 1–4 MB L3-resident ternary core tens of millions of extra learned semantic
//! parameters sitting in system RAM, with:
//! - Only 4 cache-line lookups per token (scales [2, 3, 4, 6] bytes) -> ~40 ns latency.
//! - Sparse row-wise AdaGrad updates during training: only touched buckets are updated!

use std::collections::HashMap;

pub const NGRAM_LENS: [usize; 4] = [2, 3, 4, 6];
pub const NGRAM_SCALE: f32 = 0.25; // 1 / NGRAM_LENS.len()

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
pub fn hash_ngram(ctx: &[u8], len: usize, scale_idx: usize, mask: usize) -> usize {
    let start = ctx.len() - len;
    let mut h: u64 = 0xCBF2_9CE4_8422_2325 ^ ((scale_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    for &b in &ctx[start..] {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    (splitmix64(h) as usize) & mask
}

#[derive(Clone)]
pub struct NgramMemory {
    pub d_model: usize,
    pub num_buckets: usize,
    pub mask: usize,
    /// Flat RAM table: [num_buckets * d_model] floats (initialized to 0 for clean residual start).
    pub table: Vec<f32>,
    /// Row-wise AdaGrad squared-gradient accumulator: 1 f32 per bucket (<0.5% overhead!).
    pub row_acc: Vec<f32>,
}

impl NgramMemory {
    /// Allocate a RAM-resident N-gram embedding bank targeting `target_mb` megabytes.
    pub fn new_mb(target_mb: usize, d_model: usize) -> Self {
        let row_bytes = d_model * std::mem::size_of::<f32>();
        let raw_buckets = ((target_mb.max(1) * 1024 * 1024) / row_bytes).max(1024);
        let num_buckets = raw_buckets.next_power_of_two() >> 1;
        let num_buckets = num_buckets.max(1024);
        Self {
            d_model,
            num_buckets,
            mask: num_buckets - 1,
            table: vec![0.0f32; num_buckets * d_model],
            row_acc: vec![1e-4f32; num_buckets],
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.table.len() * 4
    }

    pub fn param_count(&self) -> usize {
        self.table.len()
    }

    /// Look up the 4 multi-scale n-gram vectors for `ctx` (ending at current token) and add
    /// `NGRAM_SCALE * vec` into `out_x`. Returns the 4 touched bucket indices (`usize::MAX` if too short).
    #[inline]
    pub fn lookup_add(&self, ctx: &[u8], out_x: &mut [f32]) -> [usize; NGRAM_LENS.len()] {
        let d = self.d_model;
        let mut buckets = [usize::MAX; NGRAM_LENS.len()];
        for (si, &len) in NGRAM_LENS.iter().enumerate() {
            if ctx.len() < len {
                break;
            }
            let b = hash_ngram(ctx, len, si, self.mask);
            buckets[si] = b;
            let row = &self.table[b * d..(b + 1) * d];
            for i in 0..d {
                out_x[i] += NGRAM_SCALE * row[i];
            }
        }
        buckets
    }

    /// Apply sparse row-wise AdaGrad update ONLY to buckets touched in this batch!
    pub fn sparse_update(&mut self, grads: &SparseNgramGrads, lr: f32, inv_batch: f32, weight_decay: f32) {
        let d = self.d_model;
        for (&bucket, gvec) in &grads.rows {
            let mut sq = 0.0f32;
            for &g in gvec {
                let gs = g * inv_batch;
                sq += gs * gs;
            }
            let mean_sq = sq / d as f32;
            self.row_acc[bucket] += mean_sq;
            let eff_lr = lr / (self.row_acc[bucket].sqrt() + 1e-6);
            let row = &mut self.table[bucket * d..(bucket + 1) * d];
            for i in 0..d {
                let gi = gvec[i] * inv_batch;
                row[i] -= eff_lr * gi + lr * weight_decay * row[i];
            }
        }
    }
}

/// Sparse gradient map for touched N-gram buckets.
#[derive(Default)]
pub struct SparseNgramGrads {
    pub d_model: usize,
    pub rows: HashMap<usize, Vec<f32>>,
}

impl SparseNgramGrads {
    pub fn new(d_model: usize) -> Self {
        Self {
            d_model,
            rows: HashMap::with_capacity(512),
        }
    }

    pub fn clear(&mut self) {
        self.rows.clear();
    }

    #[inline]
    pub fn add_row(&mut self, bucket: usize, dx: &[f32]) {
        let d = self.d_model;
        let entry = self.rows.entry(bucket).or_insert_with(|| vec![0.0; d]);
        for i in 0..d {
            entry[i] += NGRAM_SCALE * dx[i];
        }
    }

    pub fn merge_from(&mut self, other: &Self) {
        let d = self.d_model;
        for (&bucket, gvec) in &other.rows {
            let entry = self.rows.entry(bucket).or_insert_with(|| vec![0.0; d]);
            for i in 0..d {
                entry[i] += gvec[i];
            }
        }
    }
}
