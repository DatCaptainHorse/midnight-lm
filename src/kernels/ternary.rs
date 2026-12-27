//! 1.58-bit Ternary ({-1, 0, +1}) packed matrix representation and AVX2 VPSIGNB kernel.
//!
//! Packing layout (32 ternary weights per `u64`, i.e., 2 bits per weight):
//! Each trit q in {-1, 0, +1} is biased to u = (q + 1) in {0, 1, 2}.
//! For a 32-weight block w[0..32], byte i (0..8) of the little-endian `u64` stores:
//!   bits 0..2: w[i]      + 1
//!   bits 2..4: w[i + 8]  + 1
//!   bits 4..6: w[i + 16] + 1
//!   bits 6..8: w[i + 24] + 1
//!
//! Unpacking in AVX2 takes 4 instructions:
//!   vpbroadcastq -> vpsrlvq([0, 2, 4, 6]) -> vpand(0x03) -> vpsubb(1)
//! giving 32 signed i8 weights in exact linear order w[0..32] inside one __m256i!
//! Then `vpsignb(act_i8, w_i8)` computes 32 ternary multiplies in ONE cycle.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[derive(Clone, Debug)]
pub struct PackedTernaryMatrix {
    pub rows: usize,
    pub cols: usize, // Must be a multiple of 32
    /// Packed weights: `rows * (cols / 32)` u64 words (2 bits/weight).
    pub data: Vec<u64>,
    /// Per-row AbsMean scale factor `gamma_r`.
    pub row_scales: Vec<f32>,
}

impl PackedTernaryMatrix {
    /// Quantize an fp32 row-major matrix [rows, cols] into 2-bit packed ternary weights
    /// using BitNet b1.58 per-row AbsMean scaling.
    pub fn pack_from_f32(w: &[f32], rows: usize, cols: usize) -> Self {
        assert!(cols % 32 == 0, "cols ({cols}) must be a multiple of 32");
        assert_eq!(w.len(), rows * cols);

        let blocks_per_row = cols / 32;
        let mut data = vec![0u64; rows * blocks_per_row];
        let mut row_scales = vec![0.0f32; rows];

        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            let mut abs_sum = 0.0f32;
            for &v in row {
                abs_sum += v.abs();
            }
            let scale = (abs_sum / cols as f32).max(1e-6);
            let inv_scale = 1.0 / scale;
            row_scales[r] = scale;

            let out_row = &mut data[r * blocks_per_row..(r + 1) * blocks_per_row];
            for b in 0..blocks_per_row {
                let base = b * 32;
                let mut bytes = [0u8; 8];
                for i in 0..8 {
                    let q0 = (row[base + i] * inv_scale).round().clamp(-1.0, 1.0) as i8;
                    let q1 = (row[base + i + 8] * inv_scale).round().clamp(-1.0, 1.0) as i8;
                    let q2 = (row[base + i + 16] * inv_scale).round().clamp(-1.0, 1.0) as i8;
                    let q3 = (row[base + i + 24] * inv_scale).round().clamp(-1.0, 1.0) as i8;

                    let u0 = (q0 + 1) as u8;
                    let u1 = (q1 + 1) as u8;
                    let u2 = (q2 + 1) as u8;
                    let u3 = (q3 + 1) as u8;
                    bytes[i] = u0 | (u1 << 2) | (u2 << 4) | (u3 << 6);
                }
                out_row[b] = u64::from_le_bytes(bytes);
            }
        }

        Self {
            rows,
            cols,
            data,
            row_scales,
        }
    }

    /// Total weight bytes in memory (packed trits + per-row f32 scales).
    pub fn memory_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<u64>()
            + self.row_scales.len() * std::mem::size_of::<f32>()
    }

    /// Unpack a single weight at (r, c) into {-1, 0, +1} (for debugging/testing).
    #[inline]
    pub fn get_trit(&self, r: usize, c: usize) -> i8 {
        let blocks_per_row = self.cols / 32;
        let b = c / 32;
        let off = c % 32;
        let lane = off / 8;
        let byte_idx = off % 8;
        let word = self.data[r * blocks_per_row + b];
        let byte = ((word >> (byte_idx * 8)) & 0xFF) as u8;
        let u = (byte >> (lane * 2)) & 0x03;
        (u as i8) - 1
    }

    /// Compute y = (W_ternary * x_i8) * (row_scales * act_scale).
    #[inline]
    pub fn matvec_i8(&self, x_i8: &[i8], act_scale: f32, y: &mut [f32]) {
        debug_assert_eq!(x_i8.len(), self.cols);
        debug_assert_eq!(y.len(), self.rows);

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                unsafe {
                    self.matvec_i8_avx2(x_i8, act_scale, y);
                }
                return;
            }
        }
        self.matvec_i8_scalar(x_i8, act_scale, y);
    }

    pub fn matvec_i8_scalar(&self, x_i8: &[i8], act_scale: f32, y: &mut [f32]) {
        for r in 0..self.rows {
            let mut acc = 0i32;
            for c in 0..self.cols {
                let q = self.get_trit(r, c) as i32;
                acc += q * (x_i8[c] as i32);
            }
            y[r] = (acc as f32) * (self.row_scales[r] * act_scale);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum256_epi32(v: __m256i) -> i32 {
        let hi = _mm256_extracti128_si256::<1>(v);
        let lo = _mm256_castsi256_si128(v);
        let sum128 = _mm_add_epi32(lo, hi);
        let shuf = _mm_shuffle_epi32::<0b01_00_11_10>(sum128);
        let sum64 = _mm_add_epi32(sum128, shuf);
        let shuf2 = _mm_shuffle_epi32::<0b00_00_00_01>(sum64);
        let sum32 = _mm_add_epi32(sum64, shuf2);
        _mm_cvtsi128_si32(sum32)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn matvec_i8_avx2(&self, x_i8: &[i8], act_scale: f32, y: &mut [f32]) {
        unsafe {
            let blocks_per_row = self.cols / 32;
            let data_ptr = self.data.as_ptr();
            let x_ptr = x_i8.as_ptr();
            let scales_ptr = self.row_scales.as_ptr();
            let y_ptr = y.as_mut_ptr();

            let shifts = _mm256_set_epi64x(6, 4, 2, 0);
            let mask3 = _mm256_set1_epi8(0x03);
            let ones8 = _mm256_set1_epi8(1);
            let ones16 = _mm256_set1_epi16(1);

            let mut r = 0usize;
            // 4-row unrolled so each 32-byte activation vector is loaded once for 4 rows
            while r + 4 <= self.rows {
                let mut acc0 = _mm256_setzero_si256();
                let mut acc1 = _mm256_setzero_si256();
                let mut acc2 = _mm256_setzero_si256();
                let mut acc3 = _mm256_setzero_si256();

                let p0 = data_ptr.add(r * blocks_per_row);
                let p1 = data_ptr.add((r + 1) * blocks_per_row);
                let p2 = data_ptr.add((r + 2) * blocks_per_row);
                let p3 = data_ptr.add((r + 3) * blocks_per_row);

                for b in 0..blocks_per_row {
                    let xv = _mm256_loadu_si256(x_ptr.add(b * 32) as *const __m256i);

                    // Row 0
                    let raw0 = _mm256_set1_epi64x(*p0.add(b) as i64);
                    let w0 = _mm256_sub_epi8(
                        _mm256_and_si256(_mm256_srlv_epi64(raw0, shifts), mask3),
                        ones8,
                    );
                    let prod0 = _mm256_sign_epi8(xv, w0);
                    let s16_0 = _mm256_maddubs_epi16(ones8, prod0);
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(s16_0, ones16));

                    // Row 1
                    let raw1 = _mm256_set1_epi64x(*p1.add(b) as i64);
                    let w1 = _mm256_sub_epi8(
                        _mm256_and_si256(_mm256_srlv_epi64(raw1, shifts), mask3),
                        ones8,
                    );
                    let prod1 = _mm256_sign_epi8(xv, w1);
                    let s16_1 = _mm256_maddubs_epi16(ones8, prod1);
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(s16_1, ones16));

                    // Row 2
                    let raw2 = _mm256_set1_epi64x(*p2.add(b) as i64);
                    let w2 = _mm256_sub_epi8(
                        _mm256_and_si256(_mm256_srlv_epi64(raw2, shifts), mask3),
                        ones8,
                    );
                    let prod2 = _mm256_sign_epi8(xv, w2);
                    let s16_2 = _mm256_maddubs_epi16(ones8, prod2);
                    acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(s16_2, ones16));

                    // Row 3
                    let raw3 = _mm256_set1_epi64x(*p3.add(b) as i64);
                    let w3 = _mm256_sub_epi8(
                        _mm256_and_si256(_mm256_srlv_epi64(raw3, shifts), mask3),
                        ones8,
                    );
                    let prod3 = _mm256_sign_epi8(xv, w3);
                    let s16_3 = _mm256_maddubs_epi16(ones8, prod3);
                    acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(s16_3, ones16));
                }

                *y_ptr.add(r) =
                    (Self::hsum256_epi32(acc0) as f32) * (*scales_ptr.add(r) * act_scale);
                *y_ptr.add(r + 1) =
                    (Self::hsum256_epi32(acc1) as f32) * (*scales_ptr.add(r + 1) * act_scale);
                *y_ptr.add(r + 2) =
                    (Self::hsum256_epi32(acc2) as f32) * (*scales_ptr.add(r + 2) * act_scale);
                *y_ptr.add(r + 3) =
                    (Self::hsum256_epi32(acc3) as f32) * (*scales_ptr.add(r + 3) * act_scale);
                r += 4;
            }

            while r < self.rows {
                let mut acc0 = _mm256_setzero_si256();
                let p0 = data_ptr.add(r * blocks_per_row);
                for b in 0..blocks_per_row {
                    let xv = _mm256_loadu_si256(x_ptr.add(b * 32) as *const __m256i);
                    let raw0 = _mm256_set1_epi64x(*p0.add(b) as i64);
                    let w0 = _mm256_sub_epi8(
                        _mm256_and_si256(_mm256_srlv_epi64(raw0, shifts), mask3),
                        ones8,
                    );
                    let prod0 = _mm256_sign_epi8(xv, w0);
                    let s16_0 = _mm256_maddubs_epi16(ones8, prod0);
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(s16_0, ones16));
                }
                *y_ptr.add(r) =
                    (Self::hsum256_epi32(acc0) as f32) * (*scales_ptr.add(r) * act_scale);
                r += 1;
            }
        }
    }
}

/// Quantize fp32 activations into [-127, 127] (never -128, so VPSIGNB negation never overflows).
/// Returns the dequantization scale `max_abs / 127.0`.
#[inline]
pub fn quantize_activations_i8(x: &[f32], out: &mut [i8]) -> f32 {
    debug_assert_eq!(x.len(), out.len());
    let mut max_abs = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs < 1e-8 {
        out.fill(0);
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

/// Quantize fp32 shadow weights in-place into ternary fp32 values `q * gamma_r` for STE forward/backward.
/// Writes the quantized fp32 weights into `wq_out` (same shape as `w`).
pub fn quantize_weights_ste_f32(w: &[f32], wq_out: &mut [f32], rows: usize, cols: usize) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(wq_out.len(), rows * cols);
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let out_row = &mut wq_out[r * cols..(r + 1) * cols];
        let mut abs_sum = 0.0f32;
        for &v in row {
            abs_sum += v.abs();
        }
        let scale = (abs_sum / cols as f32).max(1e-6);
        let inv_scale = 1.0 / scale;
        for (o, &v) in out_row.iter_mut().zip(row.iter()) {
            *o = (v * inv_scale).round().clamp(-1.0, 1.0) * scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::fp32::{matvec_f32, matvec_f32_scalar};

    #[test]
    fn test_ternary_avx2_matches_scalar_exact() {
        let rows = 131; // non-multiple of 4 to test tail
        let cols = 256; // multiple of 32
        let mut w = vec![0.0f32; rows * cols];
        let mut x = vec![0.0f32; cols];
        // Deterministic pseudo-random values
        let mut s: u64 = 0xDEADBEEF_CAFEBABE;
        let mut next_f32 = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        for v in &mut w {
            *v = next_f32();
        }
        for v in &mut x {
            *v = next_f32();
        }

        let packed = PackedTernaryMatrix::pack_from_f32(&w, rows, cols);
        let mut x_i8 = vec![0i8; cols];
        let act_scale = quantize_activations_i8(&x, &mut x_i8);

        let mut y_avx = vec![0.0f32; rows];
        let mut y_ref = vec![0.0f32; rows];
        packed.matvec_i8(&x_i8, act_scale, &mut y_avx);
        packed.matvec_i8_scalar(&x_i8, act_scale, &mut y_ref);

        for r in 0..rows {
            let diff = (y_avx[r] - y_ref[r]).abs();
            assert!(
                diff < 1e-5,
                "row {r}: avx={} ref={} diff={}",
                y_avx[r],
                y_ref[r],
                diff
            );
        }
    }

    #[test]
    fn test_fp32_avx2_matches_scalar() {
        let rows = 67;
        let cols = 133;
        let w: Vec<f32> = (0..rows * cols).map(|i| ((i % 97) as f32 - 48.0) * 0.03).collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i % 31) as f32 - 15.0) * 0.05).collect();
        let mut y_avx = vec![0.0f32; rows];
        let mut y_ref = vec![0.0f32; rows];
        matvec_f32(&w, &x, &mut y_avx, rows, cols);
        matvec_f32_scalar(&w, &x, &mut y_ref, rows, cols);
        for r in 0..rows {
            assert!((y_avx[r] - y_ref[r]).abs() < 1e-4);
        }
    }
}
