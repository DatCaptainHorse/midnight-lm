//! AVX2 + FMA fp32 matrix/vector kernels for the dense baseline and training backward pass.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// y = W * x where W is [rows, cols] row-major, x is [cols], y is [rows].
#[inline]
pub fn matvec_f32(w: &[f32], x: &[f32], y: &mut [f32], rows: usize, cols: usize) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(y.len(), rows);

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                matvec_f32_avx2(w, x, y, rows, cols);
            }
            return;
        }
    }
    matvec_f32_scalar(w, x, y, rows, cols);
}

pub fn matvec_f32_scalar(w: &[f32], x: &[f32], y: &mut [f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        y[r] = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let sums2 = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(sums2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_f32_avx2(w: &[f32], x: &[f32], y: &mut [f32], rows: usize, cols: usize) {
    unsafe {
        let w_ptr = w.as_ptr();
        let x_ptr = x.as_ptr();
        let y_ptr = y.as_mut_ptr();

        let mut r = 0usize;
        let chunks8 = cols / 8;
        let rem_start = chunks8 * 8;

        // 4-row unrolled to reuse x loads in registers
        while r + 4 <= rows {
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();

            let p0 = w_ptr.add(r * cols);
            let p1 = w_ptr.add((r + 1) * cols);
            let p2 = w_ptr.add((r + 2) * cols);
            let p3 = w_ptr.add((r + 3) * cols);

            let mut c = 0usize;
            while c < rem_start {
                let xv = _mm256_loadu_ps(x_ptr.add(c));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(c)), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(c)), xv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(c)), xv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(c)), xv, a3);
                c += 8;
            }

            let mut s0 = hsum256_ps(a0);
            let mut s1 = hsum256_ps(a1);
            let mut s2 = hsum256_ps(a2);
            let mut s3 = hsum256_ps(a3);

            while c < cols {
                let xc = *x_ptr.add(c);
                s0 += *p0.add(c) * xc;
                s1 += *p1.add(c) * xc;
                s2 += *p2.add(c) * xc;
                s3 += *p3.add(c) * xc;
                c += 1;
            }

            *y_ptr.add(r) = s0;
            *y_ptr.add(r + 1) = s1;
            *y_ptr.add(r + 2) = s2;
            *y_ptr.add(r + 3) = s3;
            r += 4;
        }

        while r < rows {
            let mut a0 = _mm256_setzero_ps();
            let p0 = w_ptr.add(r * cols);
            let mut c = 0usize;
            while c < rem_start {
                let xv = _mm256_loadu_ps(x_ptr.add(c));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(c)), xv, a0);
                c += 8;
            }
            let mut s0 = hsum256_ps(a0);
            while c < cols {
                s0 += *p0.add(c) * *x_ptr.add(c);
                c += 1;
            }
            *y_ptr.add(r) = s0;
            r += 1;
        }
    }
}

/// dx += W^T * dy, where W is [rows, cols], dy is [rows], dx is [cols].
#[inline]
pub fn matvec_t_add_f32(w: &[f32], dy: &[f32], dx: &mut [f32], rows: usize, cols: usize) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(dy.len(), rows);
    debug_assert_eq!(dx.len(), cols);

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                matvec_t_add_f32_avx2(w, dy, dx, rows, cols);
            }
            return;
        }
    }
    for r in 0..rows {
        let dyr = dy[r];
        let row = &w[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dx[c] += dyr * row[c];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_t_add_f32_avx2(w: &[f32], dy: &[f32], dx: &mut [f32], rows: usize, cols: usize) {
    unsafe {
        let w_ptr = w.as_ptr();
        let dx_ptr = dx.as_mut_ptr();
        let rem_start = (cols / 8) * 8;

        for r in 0..rows {
            let dyr = *dy.get_unchecked(r);
            if dyr == 0.0 {
                continue;
            }
            let vdy = _mm256_set1_ps(dyr);
            let row_ptr = w_ptr.add(r * cols);
            let mut c = 0usize;
            while c < rem_start {
                let vdx = _mm256_loadu_ps(dx_ptr.add(c));
                let vw = _mm256_loadu_ps(row_ptr.add(c));
                _mm256_storeu_ps(dx_ptr.add(c), _mm256_fmadd_ps(vdy, vw, vdx));
                c += 8;
            }
            while c < cols {
                *dx_ptr.add(c) += dyr * *row_ptr.add(c);
                c += 1;
            }
        }
    }
}

/// dW += dy * x^T, where dW is [rows, cols], dy is [rows], x is [cols].
#[inline]
pub fn outer_add_f32(dw: &mut [f32], dy: &[f32], x: &[f32], rows: usize, cols: usize) {
    debug_assert_eq!(dw.len(), rows * cols);
    debug_assert_eq!(dy.len(), rows);
    debug_assert_eq!(x.len(), cols);

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                outer_add_f32_avx2(dw, dy, x, rows, cols);
            }
            return;
        }
    }
    for r in 0..rows {
        let dyr = dy[r];
        let row = &mut dw[r * cols..(r + 1) * cols];
        for c in 0..cols {
            row[c] += dyr * x[c];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn outer_add_f32_avx2(dw: &mut [f32], dy: &[f32], x: &[f32], rows: usize, cols: usize) {
    unsafe {
        let dw_ptr = dw.as_mut_ptr();
        let x_ptr = x.as_ptr();
        let rem_start = (cols / 8) * 8;

        for r in 0..rows {
            let dyr = *dy.get_unchecked(r);
            if dyr == 0.0 {
                continue;
            }
            let vdy = _mm256_set1_ps(dyr);
            let row_ptr = dw_ptr.add(r * cols);
            let mut c = 0usize;
            while c < rem_start {
                let vdw = _mm256_loadu_ps(row_ptr.add(c));
                let vx = _mm256_loadu_ps(x_ptr.add(c));
                _mm256_storeu_ps(row_ptr.add(c), _mm256_fmadd_ps(vdy, vx, vdw));
                c += 8;
            }
            while c < cols {
                *row_ptr.add(c) += dyr * *x_ptr.add(c);
                c += 1;
            }
        }
    }
}

/// Batched GEMM (NT): Y[t, r] = sum_c W[r, c] * X[t, c]
/// W is [rows, cols], X is [t_len, cols], Y is [t_len, rows].
/// Uses a 3-row x 4-token AVX2 FMA micro-kernel to cut weight memory traffic by 4x!
#[inline]
pub fn gemm_nt_f32(w: &[f32], x: &[f32], y: &mut [f32], rows: usize, cols: usize, t_len: usize) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(x.len(), t_len * cols);
    debug_assert_eq!(y.len(), t_len * rows);

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                gemm_nt_f32_avx2(w, x, y, rows, cols, t_len);
            }
            return;
        }
    }
    for t in 0..t_len {
        matvec_f32_scalar(
            w,
            &x[t * cols..(t + 1) * cols],
            &mut y[t * rows..(t + 1) * rows],
            rows,
            cols,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_nt_f32_avx2(
    w: &[f32],
    x: &[f32],
    y: &mut [f32],
    rows: usize,
    cols: usize,
    t_len: usize,
) {
    unsafe {
        let w_ptr = w.as_ptr();
        let x_ptr = x.as_ptr();
        let y_ptr = y.as_mut_ptr();
        let rem_c = (cols / 8) * 8;

        let mut t = 0usize;
        while t + 4 <= t_len {
            let xt0 = x_ptr.add(t * cols);
            let xt1 = x_ptr.add((t + 1) * cols);
            let xt2 = x_ptr.add((t + 2) * cols);
            let xt3 = x_ptr.add((t + 3) * cols);

            let yt0 = y_ptr.add(t * rows);
            let yt1 = y_ptr.add((t + 1) * rows);
            let yt2 = y_ptr.add((t + 2) * rows);
            let yt3 = y_ptr.add((t + 3) * rows);

            let mut r = 0usize;
            while r + 3 <= rows {
                let wr0 = w_ptr.add(r * cols);
                let wr1 = w_ptr.add((r + 1) * cols);
                let wr2 = w_ptr.add((r + 2) * cols);

                let mut c00 = _mm256_setzero_ps();
                let mut c01 = _mm256_setzero_ps();
                let mut c02 = _mm256_setzero_ps();
                let mut c03 = _mm256_setzero_ps();

                let mut c10 = _mm256_setzero_ps();
                let mut c11 = _mm256_setzero_ps();
                let mut c12 = _mm256_setzero_ps();
                let mut c13 = _mm256_setzero_ps();

                let mut c20 = _mm256_setzero_ps();
                let mut c21 = _mm256_setzero_ps();
                let mut c22 = _mm256_setzero_ps();
                let mut c23 = _mm256_setzero_ps();

                let mut c = 0usize;
                while c < rem_c {
                    let vx0 = _mm256_loadu_ps(xt0.add(c));
                    let vx1 = _mm256_loadu_ps(xt1.add(c));
                    let vx2 = _mm256_loadu_ps(xt2.add(c));
                    let vx3 = _mm256_loadu_ps(xt3.add(c));

                    let vw0 = _mm256_loadu_ps(wr0.add(c));
                    c00 = _mm256_fmadd_ps(vw0, vx0, c00);
                    c01 = _mm256_fmadd_ps(vw0, vx1, c01);
                    c02 = _mm256_fmadd_ps(vw0, vx2, c02);
                    c03 = _mm256_fmadd_ps(vw0, vx3, c03);

                    let vw1 = _mm256_loadu_ps(wr1.add(c));
                    c10 = _mm256_fmadd_ps(vw1, vx0, c10);
                    c11 = _mm256_fmadd_ps(vw1, vx1, c11);
                    c12 = _mm256_fmadd_ps(vw1, vx2, c12);
                    c13 = _mm256_fmadd_ps(vw1, vx3, c13);

                    let vw2 = _mm256_loadu_ps(wr2.add(c));
                    c20 = _mm256_fmadd_ps(vw2, vx0, c20);
                    c21 = _mm256_fmadd_ps(vw2, vx1, c21);
                    c22 = _mm256_fmadd_ps(vw2, vx2, c22);
                    c23 = _mm256_fmadd_ps(vw2, vx3, c23);

                    c += 8;
                }

                let mut s00 = hsum256_ps(c00);
                let mut s01 = hsum256_ps(c01);
                let mut s02 = hsum256_ps(c02);
                let mut s03 = hsum256_ps(c03);

                let mut s10 = hsum256_ps(c10);
                let mut s11 = hsum256_ps(c11);
                let mut s12 = hsum256_ps(c12);
                let mut s13 = hsum256_ps(c13);

                let mut s20 = hsum256_ps(c20);
                let mut s21 = hsum256_ps(c21);
                let mut s22 = hsum256_ps(c22);
                let mut s23 = hsum256_ps(c23);

                while c < cols {
                    let x0 = *xt0.add(c);
                    let x1 = *xt1.add(c);
                    let x2 = *xt2.add(c);
                    let x3 = *xt3.add(c);
                    let w0 = *wr0.add(c);
                    let w1 = *wr1.add(c);
                    let w2 = *wr2.add(c);
                    s00 += w0 * x0; s01 += w0 * x1; s02 += w0 * x2; s03 += w0 * x3;
                    s10 += w1 * x0; s11 += w1 * x1; s12 += w1 * x2; s13 += w1 * x3;
                    s20 += w2 * x0; s21 += w2 * x1; s22 += w2 * x2; s23 += w2 * x3;
                    c += 1;
                }

                *yt0.add(r) = s00; *yt1.add(r) = s01; *yt2.add(r) = s02; *yt3.add(r) = s03;
                *yt0.add(r + 1) = s10; *yt1.add(r + 1) = s11; *yt2.add(r + 1) = s12; *yt3.add(r + 1) = s13;
                *yt0.add(r + 2) = s20; *yt1.add(r + 2) = s21; *yt2.add(r + 2) = s22; *yt3.add(r + 2) = s23;
                r += 3;
            }

            while r < rows {
                let wr0 = w_ptr.add(r * cols);
                let mut c00 = _mm256_setzero_ps();
                let mut c01 = _mm256_setzero_ps();
                let mut c02 = _mm256_setzero_ps();
                let mut c03 = _mm256_setzero_ps();
                let mut c = 0usize;
                while c < rem_c {
                    let vw0 = _mm256_loadu_ps(wr0.add(c));
                    c00 = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(xt0.add(c)), c00);
                    c01 = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(xt1.add(c)), c01);
                    c02 = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(xt2.add(c)), c02);
                    c03 = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(xt3.add(c)), c03);
                    c += 8;
                }
                let mut s00 = hsum256_ps(c00);
                let mut s01 = hsum256_ps(c01);
                let mut s02 = hsum256_ps(c02);
                let mut s03 = hsum256_ps(c03);
                while c < cols {
                    let w0 = *wr0.add(c);
                    s00 += w0 * *xt0.add(c);
                    s01 += w0 * *xt1.add(c);
                    s02 += w0 * *xt2.add(c);
                    s03 += w0 * *xt3.add(c);
                    c += 1;
                }
                *yt0.add(r) = s00; *yt1.add(r) = s01; *yt2.add(r) = s02; *yt3.add(r) = s03;
                r += 1;
            }
            t += 4;
        }

        while t < t_len {
            matvec_f32_avx2(
                w,
                &x[t * cols..(t + 1) * cols],
                &mut y[t * rows..(t + 1) * rows],
                rows,
                cols,
            );
            t += 1;
        }
    }
}

/// Batched backward dX: dX[t, c] += sum_r W[r, c] * dY[t, r]
#[inline]
pub fn gemm_tt_add_f32(
    w: &[f32],
    dy: &[f32],
    dx: &mut [f32],
    rows: usize,
    cols: usize,
    t_len: usize,
) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(dy.len(), t_len * rows);
    debug_assert_eq!(dx.len(), t_len * cols);

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                gemm_tt_add_f32_avx2(w, dy, dx, rows, cols, t_len);
            }
            return;
        }
    }
    for t in 0..t_len {
        matvec_t_add_f32(
            w,
            &dy[t * rows..(t + 1) * rows],
            &mut dx[t * cols..(t + 1) * cols],
            rows,
            cols,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_tt_add_f32_avx2(
    w: &[f32],
    dy: &[f32],
    dx: &mut [f32],
    rows: usize,
    cols: usize,
    t_len: usize,
) {
    unsafe {
        let w_ptr = w.as_ptr();
        let dy_ptr = dy.as_ptr();
        let dx_ptr = dx.as_mut_ptr();
        let rem_c = (cols / 8) * 8;

        let mut t = 0usize;
        while t + 4 <= t_len {
            let dyt0 = dy_ptr.add(t * rows);
            let dyt1 = dy_ptr.add((t + 1) * rows);
            let dyt2 = dy_ptr.add((t + 2) * rows);
            let dyt3 = dy_ptr.add((t + 3) * rows);

            let dxt0 = dx_ptr.add(t * cols);
            let dxt1 = dx_ptr.add((t + 1) * cols);
            let dxt2 = dx_ptr.add((t + 2) * cols);
            let dxt3 = dx_ptr.add((t + 3) * cols);

            for r in 0..rows {
                let v0 = _mm256_set1_ps(*dyt0.add(r));
                let v1 = _mm256_set1_ps(*dyt1.add(r));
                let v2 = _mm256_set1_ps(*dyt2.add(r));
                let v3 = _mm256_set1_ps(*dyt3.add(r));
                let wr = w_ptr.add(r * cols);

                let mut c = 0usize;
                while c < rem_c {
                    let vw = _mm256_loadu_ps(wr.add(c));
                    _mm256_storeu_ps(dxt0.add(c), _mm256_fmadd_ps(v0, vw, _mm256_loadu_ps(dxt0.add(c))));
                    _mm256_storeu_ps(dxt1.add(c), _mm256_fmadd_ps(v1, vw, _mm256_loadu_ps(dxt1.add(c))));
                    _mm256_storeu_ps(dxt2.add(c), _mm256_fmadd_ps(v2, vw, _mm256_loadu_ps(dxt2.add(c))));
                    _mm256_storeu_ps(dxt3.add(c), _mm256_fmadd_ps(v3, vw, _mm256_loadu_ps(dxt3.add(c))));
                    c += 8;
                }
                while c < cols {
                    let wc = *wr.add(c);
                    *dxt0.add(c) += *dyt0.add(r) * wc;
                    *dxt1.add(c) += *dyt1.add(r) * wc;
                    *dxt2.add(c) += *dyt2.add(r) * wc;
                    *dxt3.add(c) += *dyt3.add(r) * wc;
                    c += 1;
                }
            }
            t += 4;
        }

        while t < t_len {
            matvec_t_add_f32_avx2(
                w,
                &dy[t * rows..(t + 1) * rows],
                &mut dx[t * cols..(t + 1) * cols],
                rows,
                cols,
            );
            t += 1;
        }
    }
}

/// Batched backward dW: dW[r, c] += sum_t dY[t, r] * X[t, c]
#[inline]
pub fn gemm_outer_add_f32(
    dw: &mut [f32],
    dy: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
    t_len: usize,
) {
    debug_assert_eq!(dw.len(), rows * cols);
    debug_assert_eq!(dy.len(), t_len * rows);
    debug_assert_eq!(x.len(), t_len * cols);

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                gemm_outer_add_f32_avx2(dw, dy, x, rows, cols, t_len);
            }
            return;
        }
    }
    for t in 0..t_len {
        outer_add_f32(
            dw,
            &dy[t * rows..(t + 1) * rows],
            &x[t * cols..(t + 1) * cols],
            rows,
            cols,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_outer_add_f32_avx2(
    dw: &mut [f32],
    dy: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
    t_len: usize,
) {
    unsafe {
        let dw_ptr = dw.as_mut_ptr();
        let dy_ptr = dy.as_ptr();
        let x_ptr = x.as_ptr();
        let rem_c = (cols / 8) * 8;

        for r in 0..rows {
            let dwr = dw_ptr.add(r * cols);
            let mut t = 0usize;
            while t + 4 <= t_len {
                let d0 = _mm256_set1_ps(*dy_ptr.add(t * rows + r));
                let d1 = _mm256_set1_ps(*dy_ptr.add((t + 1) * rows + r));
                let d2 = _mm256_set1_ps(*dy_ptr.add((t + 2) * rows + r));
                let d3 = _mm256_set1_ps(*dy_ptr.add((t + 3) * rows + r));

                let x0 = x_ptr.add(t * cols);
                let x1 = x_ptr.add((t + 1) * cols);
                let x2 = x_ptr.add((t + 2) * cols);
                let x3 = x_ptr.add((t + 3) * cols);

                let mut c = 0usize;
                while c < rem_c {
                    let mut acc = _mm256_loadu_ps(dwr.add(c));
                    acc = _mm256_fmadd_ps(d0, _mm256_loadu_ps(x0.add(c)), acc);
                    acc = _mm256_fmadd_ps(d1, _mm256_loadu_ps(x1.add(c)), acc);
                    acc = _mm256_fmadd_ps(d2, _mm256_loadu_ps(x2.add(c)), acc);
                    acc = _mm256_fmadd_ps(d3, _mm256_loadu_ps(x3.add(c)), acc);
                    _mm256_storeu_ps(dwr.add(c), acc);
                    c += 8;
                }
                while c < cols {
                    *dwr.add(c) += *dy_ptr.add(t * rows + r) * *x0.add(c)
                        + *dy_ptr.add((t + 1) * rows + r) * *x1.add(c)
                        + *dy_ptr.add((t + 2) * rows + r) * *x2.add(c)
                        + *dy_ptr.add((t + 3) * rows + r) * *x3.add(c);
                    c += 1;
                }
                t += 4;
            }
            while t < t_len {
                let dyr = *dy_ptr.add(t * rows + r);
                let vdy = _mm256_set1_ps(dyr);
                let xt = x_ptr.add(t * cols);
                let mut c = 0usize;
                while c < rem_c {
                    let vdw = _mm256_loadu_ps(dwr.add(c));
                    _mm256_storeu_ps(dwr.add(c), _mm256_fmadd_ps(vdy, _mm256_loadu_ps(xt.add(c)), vdw));
                    c += 8;
                }
                while c < cols {
                    *dwr.add(c) += dyr * *xt.add(c);
                    c += 1;
                }
                t += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_batched_gemm_kernels_exact() {
        let rows = 37;
        let cols = 43;
        let t_len = 11;
        let w: Vec<f32> = (0..rows * cols).map(|i| ((i % 73) as f32 - 36.0) * 0.02).collect();
        let x: Vec<f32> = (0..t_len * cols).map(|i| ((i % 29) as f32 - 14.0) * 0.03).collect();
        let dy: Vec<f32> = (0..t_len * rows).map(|i| ((i % 19) as f32 - 9.0) * 0.04).collect();

        let mut y_gemm = vec![0.0; t_len * rows];
        let mut y_ref = vec![0.0; t_len * rows];
        gemm_nt_f32(&w, &x, &mut y_gemm, rows, cols, t_len);
        for t in 0..t_len {
            matvec_f32_scalar(&w, &x[t * cols..(t + 1) * cols], &mut y_ref[t * rows..(t + 1) * rows], rows, cols);
        }
        for i in 0..y_gemm.len() {
            assert!((y_gemm[i] - y_ref[i]).abs() < 1e-4, "gemm_nt mismatch at {i}");
        }

        let mut dx_gemm = vec![0.0; t_len * cols];
        let mut dx_ref = vec![0.0; t_len * cols];
        gemm_tt_add_f32(&w, &dy, &mut dx_gemm, rows, cols, t_len);
        for t in 0..t_len {
            matvec_t_add_f32(&w, &dy[t * rows..(t + 1) * rows], &mut dx_ref[t * cols..(t + 1) * cols], rows, cols);
        }
        for i in 0..dx_gemm.len() {
            assert!((dx_gemm[i] - dx_ref[i]).abs() < 1e-4, "gemm_tt mismatch at {i}");
        }

        let mut dw_gemm = vec![0.0; rows * cols];
        let mut dw_ref = vec![0.0; rows * cols];
        gemm_outer_add_f32(&mut dw_gemm, &dy, &x, rows, cols, t_len);
        for t in 0..t_len {
            outer_add_f32(&mut dw_ref, &dy[t * rows..(t + 1) * rows], &x[t * cols..(t + 1) * cols], rows, cols);
        }
        for i in 0..dw_gemm.len() {
            assert!((dw_gemm[i] - dw_ref[i]).abs() < 1e-4, "gemm_outer mismatch at {i}");
        }
    }
}

