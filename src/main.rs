mod kernels;
mod model;

use kernels::fp32::matvec_f32;
use kernels::ternary::{PackedTernaryMatrix, quantize_activations_i8};
use model::ckpt::{load_checkpoint, save_checkpoint};
use model::core::{
    AdamW, InferenceEngine, InferenceState, MidnightModel, ModelConfig, ModelGrads, PrecisionMode,
    Rng, TrainWorkspace, VOCAB_SIZE,
};
use model::ngram_mem::{NGRAM_LENS, NgramMemory, SparseNgramGrads};
use model::tage::{CONTEXT_LENS, TageTable};
use std::fs;
use std::io::{self, Write};
use std::thread;
use std::time::Instant;

fn bench_kernels() {
    println!("=== Kernel Microbenchmark (Ryzen 9 5950X, single-thread) ===");
    for &(rows, cols, iters) in &[
        (512usize, 512usize, 20_000usize),
        (1024, 1024, 5_000),
        (2048, 2048, 1_500),
        (4096, 4096, 400),
    ] {
        let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);
        let w: Vec<f32> = (0..rows * cols).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let packed = PackedTernaryMatrix::pack_from_f32(&w, rows, cols);
        let mut x_i8 = vec![0i8; cols];
        let act_scale = quantize_activations_i8(&x, &mut x_i8);
        let mut y_fp32 = vec![0.0f32; rows];
        let mut y_tern = vec![0.0f32; rows];

        matvec_f32(&w, &x, &mut y_fp32, rows, cols);
        packed.matvec_i8(&x_i8, act_scale, &mut y_tern);

        let t0 = Instant::now();
        for _ in 0..iters {
            matvec_f32(&w, &x, &mut y_fp32, rows, cols);
            std::hint::black_box(&y_fp32);
        }
        let dt_fp32 = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        for _ in 0..iters {
            let sc = quantize_activations_i8(&x, &mut x_i8);
            packed.matvec_i8(&x_i8, sc, &mut y_tern);
            std::hint::black_box(&y_tern);
        }
        let dt_tern = t1.elapsed().as_secs_f64();

        let fp32_mb = (w.len() * 4) as f64 / (1024.0 * 1024.0);
        let tern_mb = packed.memory_bytes() as f64 / (1024.0 * 1024.0);
        let fp32_gops = (2.0 * rows as f64 * cols as f64 * iters as f64) / dt_fp32 / 1e9;
        let tern_gops = (2.0 * rows as f64 * cols as f64 * iters as f64) / dt_tern / 1e9;
        let speedup = dt_fp32 / dt_tern;

        println!(
            "{rows}x{cols}: fp32={fp32_mb:5.2}MB ({fp32_gops:6.1} GOPS) | ternary={tern_mb:5.2}MB ({tern_gops:6.1} GOPS) | speedup={speedup:.2}x"
        );
    }
}

fn bench_infer(
    mode: PrecisionMode,
    d_model: usize,
    d_ff: usize,
    loop_blocks: usize,
    loop_iters: usize,
    steps: usize,
) {
    let cfg = ModelConfig {
        d_model,
        d_ff,
        n_loop_blocks: loop_blocks,
        loop_iters,
        mode,
    };
    let model = MidnightModel::new(cfg.clone(), 42);
    let engine = InferenceEngine::from_model(&model);
    let mut st = InferenceState::new(&cfg);
    let mut logits = [0.0f32; VOCAB_SIZE];

    for i in 0..32 {
        engine.step((i % 256) as u8, &mut st, &mut logits);
    }

    let t0 = Instant::now();
    for i in 0..steps {
        engine.step(((i * 31) % 256) as u8, &mut st, &mut logits);
        std::hint::black_box(&logits);
    }
    let dt = t0.elapsed().as_secs_f64();
    let tok_s = steps as f64 / dt;
    let ms_tok = (dt / steps as f64) * 1000.0;
    let mem_mb = engine.memory_bytes() as f64 / (1024.0 * 1024.0);

    println!(
        "bench-infer [{:?}] d={} ff={} unique_blks={} eff_layers={} params={:.2}M | weights={:.2} MB | {:.1} bytes/s ({:.3} ms/byte)",
        mode,
        d_model,
        d_ff,
        cfg.num_unique_blocks(),
        cfg.num_effective_layers(),
        model.param_count() as f64 / 1e6,
        mem_mb,
        tok_s,
        ms_tok
    );
}

struct EvalResult {
    bpb: f64,
    bytes_per_sec: f64,
    avg_loop_iters: f64,
}

fn eval_engine(
    engine: &InferenceEngine,
    val_data: &[u8],
    ngram_mem: Option<&NgramMemory>,
    tage: Option<&mut TageTable>,
    online_tage: bool,
    dynamic_loop_thresh: Option<f32>,
) -> EvalResult {
    let mut st = InferenceState::new(&engine.cfg);
    let mut logits = [0.0f32; VOCAB_SIZE];
    let mut tage_lp = [0.0f32; VOCAB_SIZE];
    let max_ctx = CONTEXT_LENS[CONTEXT_LENS.len() - 1];
    let max_ng = NGRAM_LENS[NGRAM_LENS.len() - 1];

    let mut total_nll = 0.0f64;
    let mut total_loops = 0usize;
    let t0 = Instant::now();
    let mut tage_opt = tage;

    for i in 0..(val_data.len() - 1) {
        let tok = val_data[i];
        let target = val_data[i + 1] as usize;

        // If TAGE is enabled, query it first so its entropy can dynamically gate loop depth!
        let mut active_loops = engine.cfg.loop_iters;
        let has_tage = tage_opt.is_some();
        if let Some(ref t) = tage_opt {
            let ctx_start = (i + 1).saturating_sub(max_ctx);
            let ctx = &val_data[ctx_start..=i];
            t.predict_log_probs(ctx, &mut tage_lp);
            if let Some(thresh) = dynamic_loop_thresh {
                let ent = TageTable::entropy_bits(&tage_lp);
                if ent < thresh {
                    active_loops = 1;
                }
            }
        }
        total_loops += active_loops;

        let ng_start = (i + 1).saturating_sub(max_ng);
        let ng_ctx = &val_data[ng_start..=i];
        engine.step_ex(tok, ngram_mem, ng_ctx, active_loops, &mut st, &mut logits);

        if has_tage {
            for v in 0..VOCAB_SIZE {
                logits[v] += engine.tage_alpha * tage_lp[v];
            }
            if online_tage {
                let ctx_start = (i + 1).saturating_sub(max_ctx);
                let ctx = &val_data[ctx_start..=i];
                tage_opt.as_mut().unwrap().update(ctx, target as u8);
            }
        }

        let mut max_l = f32::NEG_INFINITY;
        for &v in &logits {
            if v > max_l {
                max_l = v;
            }
        }
        let mut sum_exp = 0.0f64;
        for &v in &logits {
            sum_exp += ((v - max_l) as f64).exp();
        }
        let log_prob = (logits[target] - max_l) as f64 - sum_exp.ln();
        total_nll += -log_prob;
    }

    let dt = t0.elapsed().as_secs_f64();
    let n = (val_data.len() - 1) as f64;
    EvalResult {
        bpb: (total_nll / n) / std::f64::consts::LN_2,
        bytes_per_sec: n / dt,
        avg_loop_iters: total_loops as f64 / n,
    }
}

fn generate_prose(
    engine: &InferenceEngine,
    ngram_mem: Option<&NgramMemory>,
    mut tage: Option<&mut TageTable>,
    online_tage: bool,
    dynamic_loop_thresh: Option<f32>,
    prompt: &str,
    gen_len: usize,
    temperature: f32,
    top_p: f32,
    stop_at_eot: bool,
    seed: u64,
) -> String {
    let mut rng = Rng::new(seed);
    let mut st = InferenceState::new(&engine.cfg);
    let mut logits = [0.0f32; VOCAB_SIZE];
    let mut tage_lp = [0.0f32; VOCAB_SIZE];
    let max_ctx = CONTEXT_LENS[CONTEXT_LENS.len() - 1];
    let max_ng = NGRAM_LENS[NGRAM_LENS.len() - 1];
    let eot = b"<|endoftext|>";

    let mut history: Vec<u8> = prompt.as_bytes().to_vec();
    for idx in 0..history.len() {
        let b = history[idx];
        let ng_start = (idx + 1).saturating_sub(max_ng);
        engine.step_ex(b, ngram_mem, &history[ng_start..=idx], engine.cfg.loop_iters, &mut st, &mut logits);
        if online_tage && idx > 0 {
            if let Some(ref mut t) = tage {
                let ctx_start = idx.saturating_sub(max_ctx);
                t.update(&history[ctx_start..idx], b);
            }
        }
    }

    for _ in 0..gen_len {
        let mut active_loops = engine.cfg.loop_iters;
        if let Some(ref t) = tage {
            let ctx_start = history.len().saturating_sub(max_ctx);
            t.predict_log_probs(&history[ctx_start..], &mut tage_lp);
            if let Some(thresh) = dynamic_loop_thresh {
                if TageTable::entropy_bits(&tage_lp) < thresh {
                    active_loops = 1;
                }
            }
            for v in 0..VOCAB_SIZE {
                logits[v] += engine.tage_alpha * tage_lp[v];
            }
        }

        let inv_temp = 1.0 / temperature.max(1e-3);
        let mut max_l = f32::NEG_INFINITY;
        for &v in &logits {
            if v > max_l {
                max_l = v;
            }
        }
        let mut probs: Vec<(usize, f32)> = (0..VOCAB_SIZE)
            .map(|v| (v, ((logits[v] - max_l) * inv_temp).exp()))
            .collect();
        let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
        for (_, p) in &mut probs {
            *p /= sum;
        }
        probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        let mut cum = 0.0f32;
        let mut cutoff = probs.len();
        for (i, (_, p)) in probs.iter().enumerate() {
            cum += *p;
            if cum >= top_p {
                cutoff = i + 1;
                break;
            }
        }
        let trunc_sum: f32 = probs[..cutoff].iter().map(|(_, p)| *p).sum();
        let mut r = rng.next_f32() * trunc_sum;
        let mut chosen = probs[0].0 as u8;
        for &(v, p) in &probs[..cutoff] {
            r -= p;
            if r <= 0.0 {
                chosen = v as u8;
                break;
            }
        }

        if online_tage {
            if let Some(ref mut t) = tage {
                let ctx_start = history.len().saturating_sub(max_ctx);
                t.update(&history[ctx_start..], chosen);
            }
        }
        history.push(chosen);
        if stop_at_eot && history.ends_with(eot) {
            history.truncate(history.len() - eot.len());
            break;
        }
        let ng_start = history.len().saturating_sub(max_ng);
        engine.step_ex(chosen, ngram_mem, &history[ng_start..], active_loops, &mut st, &mut logits);
    }

    String::from_utf8_lossy(&history).trim_end().to_string()
}

fn train_model_v1(
    label: &str,
    cfg: ModelConfig,
    train_data: &[u8],
    ngram_mb: Option<usize>,
    tage: Option<&TageTable>,
    steps: usize,
    batch_size: usize,
    seq_len: usize,
    base_lr: f32,
    num_threads: usize,
) -> (MidnightModel, Option<NgramMemory>) {
    let mut model = MidnightModel::new(cfg.clone(), 1337);
    let mut opt = AdamW::new(&cfg, 0.01);
    let mut ngram_mem = ngram_mb.map(|mb| NgramMemory::new_mb(mb, cfg.d_model));
    let mut rng = Rng::new(9999);
    let max_ctx = CONTEXT_LENS[CONTEXT_LENS.len() - 1];

    let ng_desc = match &ngram_mem {
        Some(nm) => format!(
            "{:.1}MB ({:.1}M params)",
            nm.memory_bytes() as f64 / (1024.0 * 1024.0),
            nm.param_count() as f64 / 1e6
        ),
        None => "off".to_string(),
    };
    println!(
        "\n--- Training [{label}] | core={:.2}M | ngram_ram={ng_desc} | mode={:?} | eff_layers={} | threads={} ---",
        model.param_count() as f64 / 1e6,
        cfg.mode,
        cfg.num_effective_layers(),
        num_threads
    );

    let t_start = Instant::now();
    let max_start = train_data.len() - seq_len - 2;
    let mut total_grads = ModelGrads::zeros(&cfg);
    let mut total_ng_grads = SparseNgramGrads::new(cfg.d_model);

    // Pre-allocate one TrainWorkspace per thread so training does ZERO heap allocations!
    let mut workspaces: Vec<TrainWorkspace> = (0..num_threads)
        .map(|_| TrainWorkspace::new(&cfg, seq_len))
        .collect();
    let mut thread_grads: Vec<ModelGrads> = (0..num_threads).map(|_| ModelGrads::zeros(&cfg)).collect();
    let mut thread_ng_grads: Vec<SparseNgramGrads> =
        (0..num_threads).map(|_| SparseNgramGrads::new(cfg.d_model)).collect();

    for step in 1..=steps {
        let warmup = (steps / 10).max(10);
        let lr = if step <= warmup {
            base_lr * (step as f32 / warmup as f32)
        } else {
            let prog = (step - warmup) as f32 / (steps - warmup).max(1) as f32;
            base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()))
        };

        let mut starts = Vec::with_capacity(batch_size);
        let mut use_tage_flags = Vec::with_capacity(batch_size);
        let mut use_ngram_flags = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            starts.push(16 + ((rng.next_u64() as usize) % (max_start - 16)));
            use_tage_flags.push(tage.is_some() && rng.next_f32() > 0.25);
            use_ngram_flags.push(ngram_mem.is_some() && rng.next_f32() > 0.15);
        }

        let chunk_sz = (batch_size + num_threads - 1) / num_threads;
        let model_ref = &model;
        let nm_ref = ngram_mem.as_ref();

        let losses: Vec<f64> = thread::scope(|s| {
            let mut handles = Vec::new();
            for (tid, ((ws, lg), lng)) in workspaces
                .iter_mut()
                .zip(thread_grads.iter_mut())
                .zip(thread_ng_grads.iter_mut())
                .enumerate()
            {
                let lo = tid * chunk_sz;
                let hi = (lo + chunk_sz).min(batch_size);
                if lo >= hi {
                    continue;
                }
                let batch_slice = &starts[lo..hi];
                let t_flags = &use_tage_flags[lo..hi];
                let n_flags = &use_ngram_flags[lo..hi];
                handles.push(s.spawn(move || {
                    lg.zero_out();
                    lng.clear();
                    let mut local_loss = 0.0f64;
                    let mut priors_buf: Vec<[f32; VOCAB_SIZE]> = if tage.is_some() {
                        vec![[0.0f32; VOCAB_SIZE]; seq_len]
                    } else {
                        Vec::new()
                    };

                    for ((&st_pos, &use_t), &use_n) in
                        batch_slice.iter().zip(t_flags.iter()).zip(n_flags.iter())
                    {
                        let priors_opt = if use_t {
                            let t_ref = tage.unwrap();
                            for k in 0..seq_len {
                                let abs_pos = st_pos + k + 1;
                                let ctx_start = abs_pos.saturating_sub(max_ctx);
                                t_ref.predict_log_probs(
                                    &train_data[ctx_start..abs_pos],
                                    &mut priors_buf[k],
                                );
                            }
                            Some(priors_buf.as_slice())
                        } else {
                            None
                        };
                        let nm_opt = if use_n { nm_ref } else { None };
                        let ng_opt = if use_n { Some(&mut *lng) } else { None };
                        local_loss += model_ref.forward_backward_batched(
                            train_data, st_pos, ws, nm_opt, priors_opt, lg, ng_opt,
                        );
                    }
                    local_loss
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        total_grads.zero_out();
        total_ng_grads.clear();
        let batch_loss: f64 = losses.iter().sum();
        for tid in 0..losses.len() {
            total_grads.add_assign(&thread_grads[tid]);
            if ngram_mem.is_some() {
                total_ng_grads.merge_from(&thread_ng_grads[tid]);
            }
        }

        let inv_b = 1.0 / batch_size as f32;
        for v in &mut total_grads.emb { *v *= inv_b; }
        for v in &mut total_grads.loop_emb { *v *= inv_b; }
        for v in &mut total_grads.final_norm { *v *= inv_b; }
        for v in &mut total_grads.lm_head { *v *= inv_b; }
        for b in &mut total_grads.blocks {
            for v in &mut b.norm1 { *v *= inv_b; }
            for v in &mut b.conv_w { *v *= inv_b; }
            for v in &mut b.w_z { *v *= inv_b; }
            for v in &mut b.w_h { *v *= inv_b; }
            for v in &mut b.w_g { *v *= inv_b; }
            for v in &mut b.w_o { *v *= inv_b; }
            for v in &mut b.norm2 { *v *= inv_b; }
            for v in &mut b.w_fg { *v *= inv_b; }
            for v in &mut b.w_fu { *v *= inv_b; }
            for v in &mut b.w_fd { *v *= inv_b; }
        }
        total_grads.tage_alpha *= inv_b;

        opt.update(&mut model, &total_grads, lr, 1.0);
        if let Some(ref mut nm) = ngram_mem {
            // Sparse AdaGrad update ONLY on touched RAM buckets!
            nm.sparse_update(&total_ng_grads, lr * 5.0, inv_b, 1e-4);
        }

        if step == 1 || step % 50 == 0 || step == steps {
            let bpb = (batch_loss / batch_size as f64) / std::f64::consts::LN_2;
            let elapsed = t_start.elapsed().as_secs_f64();
            let bytes_seen = step * batch_size * seq_len;
            let kbytes_s = (bytes_seen as f64 / elapsed) / 1000.0;
            println!(
                "  step {step:4}/{steps} | train_bpb={bpb:.3} | lr={lr:.5} | alpha={:.3} | {:.1} KB/s | {:.1}s",
                model.tage_alpha, kbytes_s, elapsed
            );
        }
    }

    (model, ngram_mem)
}

fn run_experiment_v1(args: &[String]) {
    let data_path = args.get(2).map(|s| s.as_str()).unwrap_or("data/tinystories_valid.txt");
    let steps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(400);
    let d_model: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(256);
    let d_ff: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(512);
    let ngram_mb: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(64);
    let tage_mb: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(128);
    let ckpt_path = args.get(8).map(|s| s.as_str()).unwrap_or("checkpoints/v1_tinystories.mlm");

    println!("=== SomeMidnightIdea v1: L3 Ternary + RAM N-Gram Bank + RAM TAGE + Dynamic Loops ===");
    println!(
        "Dataset: {data_path} | steps={steps} | d={d_model} ff={d_ff} | N-gram RAM={ngram_mb}MB | TAGE RAM={tage_mb}MB"
    );

    let raw = fs::read(data_path).expect("failed to read dataset");
    let split = (raw.len() as f64 * 0.95) as usize;
    let train_data = &raw[..split];
    let val_data = &raw[split..];
    let val_eval = &val_data[..val_data.len().min(32_768)];

    let t0 = Instant::now();
    let mut tage = TageTable::new_mb(tage_mb);
    tage.fit_corpus(train_data);
    println!(
        "Fitted RAM TAGE ({:.1} MB) in {:.2}s",
        tage.memory_bytes() as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );

    let threads = thread::available_parallelism().map(|n| n.get().min(16)).unwrap_or(8);
    let batch_size = 16;
    let seq_len = 128;

    let cfg = ModelConfig {
        d_model,
        d_ff,
        n_loop_blocks: 1,
        loop_iters: 2,
        mode: PrecisionMode::Ternary,
    };

    // v0: Ternary L3 Core + RAM TAGE (no N-gram embedding bank)
    let (v0_model, _) = train_model_v1(
        "v0: Ternary L3 + RAM TAGE",
        cfg.clone(),
        train_data,
        None,
        Some(&tage),
        steps,
        batch_size,
        seq_len,
        4e-3,
        threads,
    );
    let v0_eng = InferenceEngine::from_model(&v0_model);
    let r_v0 = eval_engine(&v0_eng, val_eval, None, Some(&mut tage), false, None);

    // v1: Ternary L3 Core + RAM N-Gram Embedding Bank + RAM TAGE
    let (v1_model, v1_ngram) = train_model_v1(
        "v1: Ternary L3 + RAM N-Gram Bank + RAM TAGE",
        cfg.clone(),
        train_data,
        Some(ngram_mb),
        Some(&tage),
        steps,
        batch_size,
        seq_len,
        4e-3,
        threads,
    );
    let v1_eng = InferenceEngine::from_model(&v1_model);
    let r_v1_static = eval_engine(&v1_eng, val_eval, v1_ngram.as_ref(), Some(&mut tage), false, None);
    let r_v1_dyn = eval_engine(
        &v1_eng,
        val_eval,
        v1_ngram.as_ref(),
        Some(&mut tage),
        false,
        Some(1.8), // Early-exit to 1 loop pass when TAGE entropy < 1.8 bits!
    );

    // Save v1 checkpoint!
    save_checkpoint(ckpt_path, &v1_model, v1_ngram.as_ref(), Some(&tage))
        .expect("failed to save checkpoint");
    println!("\nSaved v1 checkpoint to {ckpt_path}");

    // Also test online zero-backprop TAGE adaptation on val_eval (on a cloned/mutated copy)
    let r_v1_online = eval_engine(&v1_eng, val_eval, v1_ngram.as_ref(), Some(&mut tage), true, None);

    println!("\n==================== v0 vs v1 BENCHMARK SUMMARY ====================");
    println!(
        "{:<42} | {:>7} | {:>7} | {:>10} | {:>8}",
        "Configuration", "Val BPB", "Core MB", "1T Bytes/s", "Avg Loop"
    );
    println!("{}", "-".repeat(86));
    println!(
        "{:<42} | {:>7.3} | {:>7.2} | {:>10.0} | {:>8.2}",
        "v0: Ternary L3 + RAM TAGE",
        r_v0.bpb,
        v0_eng.memory_bytes() as f64 / (1024.0 * 1024.0),
        r_v0.bytes_per_sec,
        r_v0.avg_loop_iters
    );
    println!(
        "{:<42} | {:>7.3} | {:>7.2} | {:>10.0} | {:>8.2}",
        "v1: + RAM N-Gram Bank (static 2x loop)",
        r_v1_static.bpb,
        v1_eng.memory_bytes() as f64 / (1024.0 * 1024.0),
        r_v1_static.bytes_per_sec,
        r_v1_static.avg_loop_iters
    );
    println!(
        "{:<42} | {:>7.3} | {:>7.2} | {:>10.0} | {:>8.2}",
        "v1: + Dynamic Early-Exit Loop (<1.8b)",
        r_v1_dyn.bpb,
        v1_eng.memory_bytes() as f64 / (1024.0 * 1024.0),
        r_v1_dyn.bytes_per_sec,
        r_v1_dyn.avg_loop_iters
    );
    println!(
        "{:<42} | {:>7.3} | {:>7.2} | {:>10.0} | {:>8.2}",
        "v1: + Online Zero-Backprop TAGE Adapt",
        r_v1_online.bpb,
        v1_eng.memory_bytes() as f64 / (1024.0 * 1024.0),
        r_v1_online.bytes_per_sec,
        r_v1_online.avg_loop_iters
    );

    // Reload clean TAGE from checkpoint for unbiased generation
    let (_, _, mut clean_tage) = load_checkpoint(ckpt_path).unwrap();
    println!("\n==================== GENERATED PROSE SAMPLES ====================");
    for &(prompt, seed) in &[
        ("Once upon a time, there was a little ", 101u64),
        ("One sunny morning, Lily found a shiny ", 202u64),
        ("Tom wanted to build a big ", 303u64),
    ] {
        let out_v0 = generate_prose(&v0_eng, None, clean_tage.as_mut(), false, None, prompt, 260, 0.75, 0.9, true, seed);
        let out_v1 = generate_prose(&v1_eng, v1_ngram.as_ref(), clean_tage.as_mut(), false, None, prompt, 260, 0.75, 0.9, true, seed);
        println!("\n--- Prompt: {:?} ---", prompt);
        println!("[v0] {out_v0}\n");
        println!("[v1] {out_v1}\n");
    }
}

fn run_generate(args: &[String]) {
    let ckpt_path = args.get(2).map(|s| s.as_str()).unwrap_or("checkpoints/v1_tinystories.mlm");
    let mut prompt_arg: Option<String> = None;
    let mut gen_len: usize = 350;
    let mut temp: f32 = 0.75;
    let mut online_tage = true;
    let mut dynamic_loop = false;

    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" if i + 1 < args.len() => { prompt_arg = Some(args[i + 1].clone()); i += 2; }
            "--len" if i + 1 < args.len() => { gen_len = args[i + 1].parse().unwrap_or(350); i += 2; }
            "--temp" if i + 1 < args.len() => { temp = args[i + 1].parse().unwrap_or(0.75); i += 2; }
            "--no-online-tage" => { online_tage = false; i += 1; }
            "--dynamic-loop" => { dynamic_loop = true; i += 1; }
            _ => { i += 1; }
        }
    }

    let t0 = Instant::now();
    let (model, ngram, mut tage) = load_checkpoint(ckpt_path).expect("failed to load checkpoint");
    let engine = InferenceEngine::from_model(&model);
    println!(
        "Loaded {ckpt_path} in {:.2}s | core={:.2} MB | ngram_ram={:.1} MB | online_tage={online_tage} | dynamic_loop={dynamic_loop}",
        t0.elapsed().as_secs_f64(),
        engine.memory_bytes() as f64 / (1024.0 * 1024.0),
        ngram.as_ref().map(|n| n.memory_bytes() as f64 / (1024.0 * 1024.0)).unwrap_or(0.0)
    );

    let dyn_thresh = if dynamic_loop { Some(1.8) } else { None };

    if let Some(p) = prompt_arg {
        let out = generate_prose(&engine, ngram.as_ref(), tage.as_mut(), online_tage, dyn_thresh, &p, gen_len, temp, 0.9, true, 42);
        println!("\n{out}\n");
    } else {
        println!("Interactive writing mode! Type a story opening and press Enter (empty line to quit):");
        let stdin = io::stdin();
        let mut seed = 42u64;
        loop {
            print!("\n> ");
            io::stdout().flush().unwrap();
            let mut line = String::new();
            if stdin.read_line(&mut line).unwrap() == 0 {
                break;
            }
            let prompt = line.trim_end_matches(&['\r', '\n'][..]);
            if prompt.is_empty() {
                break;
            }
            seed = seed.wrapping_add(17);
            let t1 = Instant::now();
            let out = generate_prose(&engine, ngram.as_ref(), tage.as_mut(), online_tage, dyn_thresh, prompt, gen_len, temp, 0.9, true, seed);
            let dt = t1.elapsed().as_secs_f64();
            println!("\n{out}\n[{:.0} bytes/s]", gen_len as f64 / dt);
        }
    }
}

/// Dedicated long-run trainer with periodic held-out validation, best-checkpoint saving,
/// and live prose progress samples.
fn run_train(args: &[String]) {
    let mut data_path = "data/tinystories_valid.txt".to_string();
    let mut steps: usize = 2000;
    let mut d_model: usize = 384;
    let mut d_ff: usize = 768;
    let mut loop_blocks: usize = 2;
    let mut loop_iters: usize = 2;
    let mut seq_len: usize = 256;
    let mut batch_size: usize = 16;
    let mut ngram_mb: usize = 32;
    let mut tage_mb: usize = 128;
    let mut base_lr: f32 = 3e-3;
    let mut eval_every: usize = 250;
    let mut ckpt_out = "checkpoints/midnight_storyteller.mlm".to_string();

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--data" if i + 1 < args.len() => { data_path = args[i + 1].clone(); i += 2; }
            "--steps" if i + 1 < args.len() => { steps = args[i + 1].parse().unwrap_or(steps); i += 2; }
            "--d-model" if i + 1 < args.len() => { d_model = args[i + 1].parse().unwrap_or(d_model); i += 2; }
            "--d-ff" if i + 1 < args.len() => { d_ff = args[i + 1].parse().unwrap_or(d_ff); i += 2; }
            "--loop-blocks" if i + 1 < args.len() => { loop_blocks = args[i + 1].parse().unwrap_or(loop_blocks); i += 2; }
            "--loop-iters" if i + 1 < args.len() => { loop_iters = args[i + 1].parse().unwrap_or(loop_iters); i += 2; }
            "--seq-len" if i + 1 < args.len() => { seq_len = args[i + 1].parse().unwrap_or(seq_len); i += 2; }
            "--batch" if i + 1 < args.len() => { batch_size = args[i + 1].parse().unwrap_or(batch_size); i += 2; }
            "--ngram-mb" if i + 1 < args.len() => { ngram_mb = args[i + 1].parse().unwrap_or(ngram_mb); i += 2; }
            "--tage-mb" if i + 1 < args.len() => { tage_mb = args[i + 1].parse().unwrap_or(tage_mb); i += 2; }
            "--lr" if i + 1 < args.len() => { base_lr = args[i + 1].parse().unwrap_or(base_lr); i += 2; }
            "--eval-every" if i + 1 < args.len() => { eval_every = args[i + 1].parse().unwrap_or(eval_every); i += 2; }
            "--out" if i + 1 < args.len() => { ckpt_out = args[i + 1].clone(); i += 2; }
            _ => { i += 1; }
        }
    }

    let raw = fs::read(&data_path).expect("failed to read dataset");
    let split = (raw.len() as f64 * 0.95) as usize;
    let train_data = &raw[..split];
    let val_data = &raw[split..];
    let val_eval = &val_data[..val_data.len().min(32_768)];

    let cfg = ModelConfig {
        d_model,
        d_ff,
        n_loop_blocks: loop_blocks,
        loop_iters,
        mode: PrecisionMode::Ternary,
    };

    let t0 = Instant::now();
    let mut tage = TageTable::new_mb(tage_mb);
    tage.fit_corpus(train_data);
    let tage_only_bpb = tage.eval_bpb(val_eval, false);

    let mut model = MidnightModel::new(cfg.clone(), 2026);
    let mut opt = AdamW::new(&cfg, 0.01);
    let mut ngram_mem = if ngram_mb > 0 {
        Some(NgramMemory::new_mb(ngram_mb, cfg.d_model))
    } else {
        None
    };

    let threads = thread::available_parallelism().map(|n| n.get().min(16)).unwrap_or(8);
    let packed_est = InferenceEngine::from_model(&model).memory_bytes() as f64 / (1024.0 * 1024.0);
    println!("=== SomeMidnightIdea Overnight Storyteller Training ===");
    println!(
        "Dataset: {data_path} ({:.2} MB) | steps={steps} | batch={batch_size}x{seq_len} ({:.2} MB total seen)",
        raw.len() as f64 / (1024.0 * 1024.0),
        (steps * batch_size * seq_len) as f64 / (1024.0 * 1024.0)
    );
    println!(
        "Core: d={d_model} ff={d_ff} unique_blks={} eff_layers={} params={:.2}M | packed_L3={packed_est:.2} MB (fp32={:.2} MB)",
        cfg.num_unique_blocks(),
        cfg.num_effective_layers(),
        model.param_count() as f64 / 1e6,
        model.fp32_weight_bytes() as f64 / (1024.0 * 1024.0)
    );
    println!(
        "RAM Memory: N-gram={:.1} MB ({:.1}M sparse params) | TAGE={:.1} MB (fit {:.2}s, pure_val_bpb={tage_only_bpb:.3})",
        ngram_mem.as_ref().map(|n| n.memory_bytes() as f64 / (1024.0 * 1024.0)).unwrap_or(0.0),
        ngram_mem.as_ref().map(|n| n.param_count() as f64 / 1e6).unwrap_or(0.0),
        tage.memory_bytes() as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );

    let mut rng = Rng::new(7777);
    let max_ctx = CONTEXT_LENS[CONTEXT_LENS.len() - 1];
    let max_start = train_data.len() - seq_len - 2;

    let mut total_grads = ModelGrads::zeros(&cfg);
    let mut total_ng_grads = SparseNgramGrads::new(cfg.d_model);
    let mut workspaces: Vec<TrainWorkspace> = (0..threads)
        .map(|_| TrainWorkspace::new(&cfg, seq_len))
        .collect();
    let mut thread_grads: Vec<ModelGrads> = (0..threads).map(|_| ModelGrads::zeros(&cfg)).collect();
    let mut thread_ng_grads: Vec<SparseNgramGrads> =
        (0..threads).map(|_| SparseNgramGrads::new(cfg.d_model)).collect();

    let t_start = Instant::now();
    let mut best_val_bpb = f64::INFINITY;

    for step in 1..=steps {
        let warmup = (steps / 15).max(20);
        let lr = if step <= warmup {
            base_lr * (step as f32 / warmup as f32)
        } else {
            let prog = (step - warmup) as f32 / (steps - warmup).max(1) as f32;
            base_lr * (0.08 + 0.92 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()))
        };

        let mut starts = Vec::with_capacity(batch_size);
        let mut use_tage_flags = Vec::with_capacity(batch_size);
        let mut use_ngram_flags = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            starts.push(16 + ((rng.next_u64() as usize) % (max_start - 16)));
            use_tage_flags.push(rng.next_f32() > 0.25);
            use_ngram_flags.push(ngram_mem.is_some() && rng.next_f32() > 0.15);
        }

        let chunk_sz = (batch_size + threads - 1) / threads;
        let model_ref = &model;
        let nm_ref = ngram_mem.as_ref();
        let tage_ref = &tage;

        let losses: Vec<f64> = thread::scope(|s| {
            let mut handles = Vec::new();
            for (tid, ((ws, lg), lng)) in workspaces
                .iter_mut()
                .zip(thread_grads.iter_mut())
                .zip(thread_ng_grads.iter_mut())
                .enumerate()
            {
                let lo = tid * chunk_sz;
                let hi = (lo + chunk_sz).min(batch_size);
                if lo >= hi {
                    continue;
                }
                let batch_slice = &starts[lo..hi];
                let t_flags = &use_tage_flags[lo..hi];
                let n_flags = &use_ngram_flags[lo..hi];
                handles.push(s.spawn(move || {
                    lg.zero_out();
                    lng.clear();
                    let mut local_loss = 0.0f64;
                    let mut priors_buf = vec![[0.0f32; VOCAB_SIZE]; seq_len];
                    for ((&st_pos, &use_t), &use_n) in
                        batch_slice.iter().zip(t_flags.iter()).zip(n_flags.iter())
                    {
                        let priors_opt = if use_t {
                            for k in 0..seq_len {
                                let abs_pos = st_pos + k + 1;
                                let ctx_start = abs_pos.saturating_sub(max_ctx);
                                tage_ref.predict_log_probs(
                                    &train_data[ctx_start..abs_pos],
                                    &mut priors_buf[k],
                                );
                            }
                            Some(priors_buf.as_slice())
                        } else {
                            None
                        };
                        let nm_opt = if use_n { nm_ref } else { None };
                        let ng_opt = if use_n { Some(&mut *lng) } else { None };
                        local_loss += model_ref.forward_backward_batched(
                            train_data, st_pos, ws, nm_opt, priors_opt, lg, ng_opt,
                        );
                    }
                    local_loss
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        total_grads.zero_out();
        total_ng_grads.clear();
        let batch_loss: f64 = losses.iter().sum();
        for tid in 0..losses.len() {
            total_grads.add_assign(&thread_grads[tid]);
            if ngram_mem.is_some() {
                total_ng_grads.merge_from(&thread_ng_grads[tid]);
            }
        }

        let inv_b = 1.0 / batch_size as f32;
        for v in &mut total_grads.emb { *v *= inv_b; }
        for v in &mut total_grads.loop_emb { *v *= inv_b; }
        for v in &mut total_grads.final_norm { *v *= inv_b; }
        for v in &mut total_grads.lm_head { *v *= inv_b; }
        for b in &mut total_grads.blocks {
            for v in &mut b.norm1 { *v *= inv_b; }
            for v in &mut b.conv_w { *v *= inv_b; }
            for v in &mut b.w_z { *v *= inv_b; }
            for v in &mut b.w_h { *v *= inv_b; }
            for v in &mut b.w_g { *v *= inv_b; }
            for v in &mut b.w_o { *v *= inv_b; }
            for v in &mut b.norm2 { *v *= inv_b; }
            for v in &mut b.w_fg { *v *= inv_b; }
            for v in &mut b.w_fu { *v *= inv_b; }
            for v in &mut b.w_fd { *v *= inv_b; }
        }
        total_grads.tage_alpha *= inv_b;

        opt.update(&mut model, &total_grads, lr, 1.0);
        if let Some(ref mut nm) = ngram_mem {
            nm.sparse_update(&total_ng_grads, lr * 8.0, inv_b, 1e-4);
        }

        if step == 1 || step % 50 == 0 || step == steps {
            let bpb = (batch_loss / batch_size as f64) / std::f64::consts::LN_2;
            let elapsed = t_start.elapsed().as_secs_f64();
            let bytes_seen = step * batch_size * seq_len;
            let kbytes_s = (bytes_seen as f64 / elapsed) / 1000.0;
            println!(
                "  step {step:4}/{steps} | train_bpb={bpb:.3} | lr={lr:.5} | alpha={:.3} | {:.1} KB/s | {:.1}s",
                model.tage_alpha, kbytes_s, elapsed
            );
        }

        if step % eval_every == 0 || step == steps {
            let eng = InferenceEngine::from_model(&model);
            let r_static = eval_engine(&eng, val_eval, ngram_mem.as_ref(), Some(&mut tage), false, None);
            let r_core = eval_engine(&eng, val_eval, ngram_mem.as_ref(), None, false, None);
            let mut tag = "";
            if r_static.bpb < best_val_bpb {
                best_val_bpb = r_static.bpb;
                save_checkpoint(&ckpt_out, &model, ngram_mem.as_ref(), Some(&tage))
                    .expect("failed to save checkpoint");
                tag = " [NEW BEST SAVED]";
            }
            println!(
                "  >>> EVAL @ step {step}: hybrid_val_bpb={:.3} | core+ngram_only={:.3} | 1T={:.0} B/s{tag}",
                r_static.bpb, r_core.bpb, r_static.bytes_per_sec
            );
            let sample = generate_prose(
                &eng,
                ngram_mem.as_ref(),
                Some(&mut tage),
                false,
                None,
                "Once upon a time, there was a little ",
                280,
                0.72,
                0.9,
                true,
                step as u64,
            );
            println!("  >>> SAMPLE: {}\n", sample.replace('\n', " / "));
        }
    }

    println!("=== Training Complete! Best hybrid_val_bpb={best_val_bpb:.3} saved to {ckpt_out} ===");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("bench-kernels") => bench_kernels(),
        Some("bench-infer") => {
            let mode = match args.get(2).map(|s| s.as_str()) {
                Some("dense") => PrecisionMode::Dense,
                _ => PrecisionMode::Ternary,
            };
            let d_model: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(512);
            let d_ff: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1024);
            let loop_blocks: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(2);
            let loop_iters: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(2);
            let steps: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(500);
            bench_infer(mode, d_model, d_ff, loop_blocks, loop_iters, steps);
        }
        Some("experiment-v1") => run_experiment_v1(&args),
        Some("train") => run_train(&args),
        Some("generate") => run_generate(&args),
        _ => {
            println!("Usage:");
            println!("  midnight_lm bench-kernels");
            println!("  midnight_lm bench-infer <dense|ternary> [d_model] [d_ff] [loop_blocks] [loop_iters] [steps]");
            println!("  midnight_lm experiment-v1 [dataset] [steps] [d_model] [d_ff] [ngram_mb] [tage_mb] [ckpt_out]");
            println!("  midnight_lm train [--data ...] [--steps 2000] [--d-model 384] [--d-ff 768] [--loop-blocks 2] [--loop-iters 2] [--seq-len 256] [--ngram-mb 32] [--tage-mb 128] [--out ...]");
            println!("  midnight_lm generate <ckpt_path> [--prompt \"...\"] [--len 350] [--temp 0.75] [--dynamic-loop] [--no-online-tage]");
        }
    }
}
