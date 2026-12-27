//! RAM-Resident Multi-Scale TAGE-Inspired Context Hash Table.
//!
//! Inspired by Zen 5's geometric-history TAGE branch predictor and PPM/PAQ context mixers:
//! - Maintains `N_TABLES` tagged hash tables at geometric byte context lengths:
//!   [1, 2, 3, 4, 6, 8, 12, 16] bytes.
//! - Each slot is exactly 16 bytes (4 slots per 64B cache line):
//!   `tag: u32`, `syms: [u8; 4]`, `counts: [u16; 4]`.
//! - Zero backpropagation: updates online in O(N_TABLES) nanoseconds per byte.
//! - Lives in system RAM (e.g., 64 MB – 2 GB+), offloading exact phrase/word/name
//!   memorization so the tiny L3-resident ternary core focuses on fuzzy semantics.

use crate::model::core::VOCAB_SIZE;

pub const CONTEXT_LENS: [usize; 8] = [1, 2, 3, 4, 6, 8, 12, 16];
const SLOTS_PER_ENTRY: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TageEntry {
    tag: u32,
    syms: [u8; SLOTS_PER_ENTRY],
    counts: [u16; SLOTS_PER_ENTRY],
}

pub struct TageTable {
    /// One power-of-two table per geometric context length.
    tables: Vec<Vec<TageEntry>>,
    mask: usize,
    /// Unigram byte counts for smooth fallback.
    unigram: [u64; VOCAB_SIZE],
    unigram_total: u64,
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn hash_context(ctx: &[u8], len: usize, table_idx: usize) -> (usize, u32) {
    let start = ctx.len() - len;
    let slice = &ctx[start..];
    // FNV-1a + splitmix64 avalanche
    let mut h: u64 = 0xCBF2_9CE4_8422_2325 ^ ((table_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    for &b in slice {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    let mixed = splitmix64(h);
    let idx = mixed as usize;
    let tag = ((mixed >> 32) as u32) | 1; // never 0 so 0 means empty
    (idx, tag)
}

impl TageTable {
    /// Allocate a TAGE table targeting approximately `target_mb` megabytes of RAM.
    pub fn new_mb(target_mb: usize) -> Self {
        let entry_size = std::mem::size_of::<TageEntry>();
        debug_assert_eq!(entry_size, 16);
        let total_bytes = (target_mb.max(1)) * 1024 * 1024;
        let entries_per_table_raw = (total_bytes / entry_size / CONTEXT_LENS.len()).max(1024);
        // Round down to power of 2
        let pow2 = entries_per_table_raw.next_power_of_two() >> 1;
        let slots = pow2.max(1024);

        let tables = (0..CONTEXT_LENS.len())
            .map(|_| vec![TageEntry::default(); slots])
            .collect();

        Self {
            tables,
            mask: slots - 1,
            unigram: [1; VOCAB_SIZE],
            unigram_total: VOCAB_SIZE as u64,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.tables.len() * self.tables[0].len() * std::mem::size_of::<TageEntry>()
    }

    /// Populate table in one fast linear pass over a training corpus.
    pub fn fit_corpus(&mut self, data: &[u8]) {
        for i in 0..data.len() {
            let next_byte = data[i];
            let ctx_start = i.saturating_sub(CONTEXT_LENS[CONTEXT_LENS.len() - 1]);
            self.update(&data[ctx_start..i], next_byte);
        }
    }

    /// Online update for observing `next_byte` after `ctx` (zero backprop!).
    #[inline]
    pub fn update(&mut self, ctx: &[u8], next_byte: u8) {
        self.unigram[next_byte as usize] += 1;
        self.unigram_total += 1;

        for (ti, &len) in CONTEXT_LENS.iter().enumerate() {
            if ctx.len() < len {
                break;
            }
            let (raw_idx, tag) = hash_context(ctx, len, ti);
            let slot = &mut self.tables[ti][raw_idx & self.mask];

            if slot.tag == 0 {
                // Empty slot: allocate
                slot.tag = tag;
                slot.syms[0] = next_byte;
                slot.counts[0] = 1;
            } else if slot.tag == tag {
                // Tag hit: increment matching symbol or replace lowest-count slot
                let mut found = false;
                let mut min_i = 0usize;
                let mut min_c = u16::MAX;
                for k in 0..SLOTS_PER_ENTRY {
                    if slot.counts[k] > 0 && slot.syms[k] == next_byte {
                        if slot.counts[k] == u16::MAX {
                            // Halve all counts on saturation to keep online adaptability
                            for c in &mut slot.counts {
                                *c = (*c >> 1).max(1);
                            }
                        } else {
                            slot.counts[k] += 1;
                        }
                        found = true;
                        break;
                    }
                    if slot.counts[k] < min_c {
                        min_c = slot.counts[k];
                        min_i = k;
                    }
                }
                if !found {
                    if min_c == 0 {
                        slot.syms[min_i] = next_byte;
                        slot.counts[min_i] = 1;
                    } else if slot.counts[min_i] <= 2 {
                        slot.syms[min_i] = next_byte;
                        slot.counts[min_i] = 1;
                    } else {
                        // Gentle decay of weakest competitor
                        slot.counts[min_i] -= 1;
                    }
                }
            } else {
                // Tag collision: replace only if existing entry is weak (total count <= 3)
                let total: u32 = slot.counts.iter().map(|&c| c as u32).sum();
                if total <= 3 {
                    slot.tag = tag;
                    slot.syms = [next_byte, 0, 0, 0];
                    slot.counts = [1, 0, 0, 0];
                }
            }
        }
    }

    /// Predict a smooth log-probability distribution over the next byte given `ctx`.
    /// Uses TAGE-style geometric length weighting (longer exact matches dominate).
    #[inline]
    pub fn predict_log_probs(&self, ctx: &[u8], out_log_probs: &mut [f32; VOCAB_SIZE]) {
        let mut probs = [0.0f32; VOCAB_SIZE];
        let inv_uni = 1.0 / self.unigram_total as f32;
        for v in 0..VOCAB_SIZE {
            probs[v] = (self.unigram[v] as f32) * inv_uni;
        }

        // Geometric blend from shortest to longest matching context (like TAGE provider chain)
        for (ti, &len) in CONTEXT_LENS.iter().enumerate() {
            if ctx.len() < len {
                break;
            }
            let (raw_idx, tag) = hash_context(ctx, len, ti);
            let slot = &self.tables[ti][raw_idx & self.mask];
            if slot.tag != tag {
                continue;
            }
            let mut total = 0u32;
            for &c in &slot.counts {
                total += c as u32;
            }
            if total == 0 {
                continue;
            }

            // Confidence grows with match count and context length
            let len_boost = (len as f32).sqrt();
            let conf = (total as f32 * len_boost) / (total as f32 * len_boost + 4.0);
            let keep = 1.0 - conf;
            for p in &mut probs {
                *p *= keep;
            }
            let scale = conf / (total as f32);
            for k in 0..SLOTS_PER_ENTRY {
                let c = slot.counts[k];
                if c > 0 {
                    probs[slot.syms[k] as usize] += (c as f32) * scale;
                }
            }
        }

        for v in 0..VOCAB_SIZE {
            out_log_probs[v] = probs[v].max(1e-7).ln();
        }
    }

    /// Shannon entropy in bits of a log-probability distribution (used for dynamic loop gating).
    #[inline]
    pub fn entropy_bits(log_probs: &[f32; VOCAB_SIZE]) -> f32 {
        let mut h = 0.0f32;
        for &lp in log_probs {
            let p = lp.exp();
            if p > 1e-7 {
                h -= p * lp;
            }
        }
        h * std::f32::consts::LOG2_E
    }

    /// Evaluate pure TAGE bits-per-byte on a validation slice (optionally with online updates).
    pub fn eval_bpb(&mut self, data: &[u8], online_adapt: bool) -> f64 {
        let mut log_probs = [0.0f32; VOCAB_SIZE];
        let mut total_nll = 0.0f64;
        for i in 1..data.len() {
            let ctx_start = i.saturating_sub(CONTEXT_LENS[CONTEXT_LENS.len() - 1]);
            let ctx = &data[ctx_start..i];
            self.predict_log_probs(ctx, &mut log_probs);
            total_nll += -(log_probs[data[i] as usize] as f64);
            if online_adapt {
                self.update(ctx, data[i]);
            }
        }
        (total_nll / (data.len() - 1) as f64) / std::f64::consts::LN_2
    }

    pub fn write_to<W: std::io::Write>(&self, w: &mut W) -> std::io::Result<()> {
        let slots = self.tables[0].len() as u64;
        w.write_all(&slots.to_le_bytes())?;
        w.write_all(&self.unigram_total.to_le_bytes())?;
        for &u in &self.unigram {
            w.write_all(&u.to_le_bytes())?;
        }
        for tbl in &self.tables {
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    tbl.as_ptr() as *const u8,
                    tbl.len() * std::mem::size_of::<TageEntry>(),
                )
            };
            w.write_all(bytes)?;
        }
        Ok(())
    }

    pub fn read_from<R: std::io::Read>(r: &mut R) -> std::io::Result<Self> {
        let mut buf8 = [0u8; 8];
        r.read_exact(&mut buf8)?;
        let slots = u64::from_le_bytes(buf8) as usize;
        r.read_exact(&mut buf8)?;
        let unigram_total = u64::from_le_bytes(buf8);
        let mut unigram = [0u64; VOCAB_SIZE];
        for u in &mut unigram {
            r.read_exact(&mut buf8)?;
            *u = u64::from_le_bytes(buf8);
        }
        let mut tables = Vec::with_capacity(CONTEXT_LENS.len());
        for _ in 0..CONTEXT_LENS.len() {
            let mut tbl = vec![TageEntry::default(); slots];
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    tbl.as_mut_ptr() as *mut u8,
                    tbl.len() * std::mem::size_of::<TageEntry>(),
                )
            };
            r.read_exact(bytes)?;
            tables.push(tbl);
        }
        Ok(Self {
            tables,
            mask: slots - 1,
            unigram,
            unigram_total,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tage_learns_repeated_prose() {
        let text = b"Once upon a time, there was a little cat named Whiskers. ".repeat(50);
        let mut tage = TageTable::new_mb(4);
        tage.fit_corpus(&text[..text.len() - 200]);
        let bpb = tage.eval_bpb(&text[text.len() - 200..], false);
        assert!(bpb < 0.5, "expected very low bpb on repeated text, got {bpb}");
    }
}
