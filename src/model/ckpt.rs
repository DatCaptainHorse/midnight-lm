//! Zero-dependency binary checkpoint save/load (`.mlm` format) for MidnightModel + NgramMemory + TageTable.

use crate::model::core::{BlockWeights, LinearLayer, MidnightModel, ModelConfig, PrecisionMode};
use crate::model::ngram_mem::NgramMemory;
use crate::model::tage::TageTable;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 4] = b"MLM1";

fn write_f32_slice<W: Write>(w: &mut W, data: &[f32]) -> io::Result<()> {
    w.write_all(&(data.len() as u64).to_le_bytes())?;
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    w.write_all(bytes)
}

fn read_f32_vec<R: Read>(r: &mut R) -> io::Result<Vec<f32>> {
    let mut b8 = [0u8; 8];
    r.read_exact(&mut b8)?;
    let len = u64::from_le_bytes(b8) as usize;
    let mut v = vec![0.0f32; len];
    let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, len * 4) };
    r.read_exact(bytes)?;
    Ok(v)
}

fn write_linear<W: Write>(w: &mut W, l: &LinearLayer) -> io::Result<()> {
    w.write_all(&(l.rows as u64).to_le_bytes())?;
    w.write_all(&(l.cols as u64).to_le_bytes())?;
    write_f32_slice(w, &l.w)
}

fn read_linear<R: Read>(r: &mut R) -> io::Result<LinearLayer> {
    let mut b8 = [0u8; 8];
    r.read_exact(&mut b8)?;
    let rows = u64::from_le_bytes(b8) as usize;
    r.read_exact(&mut b8)?;
    let cols = u64::from_le_bytes(b8) as usize;
    let w = read_f32_vec(r)?;
    let w_ste = vec![0.0; w.len()];
    Ok(LinearLayer {
        rows,
        cols,
        w,
        w_ste,
    })
}

pub fn save_checkpoint<P: AsRef<Path>>(
    path: P,
    model: &MidnightModel,
    ngram: Option<&NgramMemory>,
    tage: Option<&TageTable>,
) -> io::Result<()> {
    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);

    w.write_all(MAGIC)?;
    w.write_all(&(model.cfg.d_model as u64).to_le_bytes())?;
    w.write_all(&(model.cfg.d_ff as u64).to_le_bytes())?;
    w.write_all(&(model.cfg.n_loop_blocks as u64).to_le_bytes())?;
    w.write_all(&(model.cfg.loop_iters as u64).to_le_bytes())?;
    let mode_byte: u8 = match model.cfg.mode {
        PrecisionMode::Dense => 0,
        PrecisionMode::Ternary => 1,
    };
    w.write_all(&[mode_byte])?;
    w.write_all(&model.tage_alpha.to_le_bytes())?;

    write_f32_slice(&mut w, &model.emb)?;
    write_f32_slice(&mut w, &model.loop_emb)?;
    w.write_all(&(model.blocks.len() as u64).to_le_bytes())?;
    for b in &model.blocks {
        write_f32_slice(&mut w, &b.norm1)?;
        write_f32_slice(&mut w, &b.conv_w)?;
        write_linear(&mut w, &b.w_z)?;
        write_linear(&mut w, &b.w_h)?;
        write_linear(&mut w, &b.w_g)?;
        write_linear(&mut w, &b.w_o)?;
        write_f32_slice(&mut w, &b.norm2)?;
        write_linear(&mut w, &b.w_fg)?;
        write_linear(&mut w, &b.w_fu)?;
        write_linear(&mut w, &b.w_fd)?;
    }
    write_f32_slice(&mut w, &model.final_norm)?;
    write_f32_slice(&mut w, &model.lm_head)?;

    // Optional RAM N-gram embedding bank
    if let Some(nm) = ngram {
        w.write_all(&[1u8])?;
        w.write_all(&(nm.num_buckets as u64).to_le_bytes())?;
        write_f32_slice(&mut w, &nm.table)?;
    } else {
        w.write_all(&[0u8])?;
    }

    // Optional RAM TAGE table
    if let Some(t) = tage {
        w.write_all(&[1u8])?;
        t.write_to(&mut w)?;
    } else {
        w.write_all(&[0u8])?;
    }

    w.flush()
}

pub fn load_checkpoint<P: AsRef<Path>>(
    path: P,
) -> io::Result<(MidnightModel, Option<NgramMemory>, Option<TageTable>)> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid MLM1 magic"));
    }

    let mut b8 = [0u8; 8];
    let mut b4 = [0u8; 4];
    let mut b1 = [0u8; 1];

    r.read_exact(&mut b8)?;
    let d_model = u64::from_le_bytes(b8) as usize;
    r.read_exact(&mut b8)?;
    let d_ff = u64::from_le_bytes(b8) as usize;
    r.read_exact(&mut b8)?;
    let n_loop_blocks = u64::from_le_bytes(b8) as usize;
    r.read_exact(&mut b8)?;
    let loop_iters = u64::from_le_bytes(b8) as usize;
    r.read_exact(&mut b1)?;
    let mode = if b1[0] == 0 {
        PrecisionMode::Dense
    } else {
        PrecisionMode::Ternary
    };
    r.read_exact(&mut b4)?;
    let tage_alpha = f32::from_le_bytes(b4);

    let cfg = ModelConfig {
        d_model,
        d_ff,
        n_loop_blocks,
        loop_iters,
        mode,
    };

    let emb = read_f32_vec(&mut r)?;
    let loop_emb = read_f32_vec(&mut r)?;
    r.read_exact(&mut b8)?;
    let n_blocks = u64::from_le_bytes(b8) as usize;
    let mut blocks = Vec::with_capacity(n_blocks);
    for _ in 0..n_blocks {
        blocks.push(BlockWeights {
            norm1: read_f32_vec(&mut r)?,
            conv_w: read_f32_vec(&mut r)?,
            w_z: read_linear(&mut r)?,
            w_h: read_linear(&mut r)?,
            w_g: read_linear(&mut r)?,
            w_o: read_linear(&mut r)?,
            norm2: read_f32_vec(&mut r)?,
            w_fg: read_linear(&mut r)?,
            w_fu: read_linear(&mut r)?,
            w_fd: read_linear(&mut r)?,
        });
    }
    let final_norm = read_f32_vec(&mut r)?;
    let lm_head = read_f32_vec(&mut r)?;

    let mut model = MidnightModel {
        cfg,
        emb,
        loop_emb,
        blocks,
        final_norm,
        lm_head,
        tage_alpha,
    };
    model.sync_ste();

    r.read_exact(&mut b1)?;
    let ngram = if b1[0] == 1 {
        r.read_exact(&mut b8)?;
        let num_buckets = u64::from_le_bytes(b8) as usize;
        let table = read_f32_vec(&mut r)?;
        Some(NgramMemory {
            d_model,
            num_buckets,
            mask: num_buckets - 1,
            table,
            row_acc: vec![1e-4; num_buckets],
        })
    } else {
        None
    };

    r.read_exact(&mut b1)?;
    let tage = if b1[0] == 1 {
        Some(TageTable::read_from(&mut r)?)
    } else {
        None
    };

    Ok((model, ngram, tage))
}
