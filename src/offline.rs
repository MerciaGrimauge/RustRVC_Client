//! ファイル全体を一度に変換する処理（ハイパスは因果的）。

use std::time::Instant;

use anyhow::Result;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

use crate::dsp::{Highpass, f0_to_coarse, rmvpe_decode};
use crate::models::{FEAT_DIM, Models};

pub struct Params {
    pub key: f32,
    pub index_rate: f32,
    pub protect: f32,
    pub seed: u64,
}

pub struct Intermediates {
    pub f0: Vec<f32>,
    pub feats: Vec<f32>,
    pub times_ms: Vec<(&'static str, f64)>,
}

pub fn convert(m: &mut Models, audio16k: &[f32], p: &Params) -> Result<(Vec<f32>, Intermediates)> {
    // 短すぎると反射パディングや窓の計算が成り立たない（0.1 秒未満は扱わない）
    anyhow::ensure!(
        audio16k.len() >= 1600,
        "入力が短すぎる（{} サンプル。0.1 秒以上が必要）",
        audio16k.len()
    );
    let mut times = Vec::new();
    let mut x = audio16k.to_vec();
    Highpass::default().process(&mut x);
    // 前後 1 秒の反射パディング（numpy の mode="reflect" と同じく端の値は繰り返さない）
    let pad = 16000.min(x.len() - 1);
    let mut xp = Vec::with_capacity(x.len() + 2 * pad);
    xp.extend((1..=pad).rev().map(|i| x[i]));
    xp.extend_from_slice(&x);
    xp.extend((1..=pad).map(|i| x[x.len() - 1 - i]));
    let mut p_len = xp.len() / 160;

    let t = Instant::now();
    let (frames, sal) = m.rmvpe(&xp)?;
    let mut f0 = Vec::new();
    rmvpe_decode(&sal, frames, 0.03, &mut f0);
    let shift = 2f32.powf(p.key / 12.0);
    f0.iter_mut().for_each(|v| *v *= shift);
    times.push(("rmvpe", t.elapsed().as_secs_f64() * 1e3));

    let t = Instant::now();
    let (hf, feats0) = m.hubert(&xp)?;
    times.push(("hubert", t.elapsed().as_secs_f64() * 1e3));

    let t = Instant::now();
    let mut feats = feats0.clone();
    if p.index_rate > 0.0 {
        if let Some(r) = m.retrieve(&feats0, hf)? {
            for (f, r) in feats.iter_mut().zip(r.iter()) {
                *f = r * p.index_rate + (1.0 - p.index_rate) * *f;
            }
        }
    }
    times.push(("index", t.elapsed().as_secs_f64() * 1e3));

    // 20ms → 10ms（nearest で 2 倍）
    p_len = p_len.min(hf * 2);
    let mut phone = Vec::with_capacity(p_len * FEAT_DIM);
    for i in 0..p_len {
        let src = i / 2;
        let a = &feats[src * FEAT_DIM..(src + 1) * FEAT_DIM];
        let b = &feats0[src * FEAT_DIM..(src + 1) * FEAT_DIM];
        let f = f0.get(i).copied().unwrap_or(0.0);
        if p.protect < 0.5 {
            let w = if f > 0.0 { 1.0 } else { p.protect };
            phone.extend(a.iter().zip(b).map(|(a, b)| a * w + b * (1.0 - w)));
        } else {
            phone.extend_from_slice(a);
        }
    }
    f0.resize(p_len, 0.0);
    let pitch: Vec<i64> = f0.iter().map(|&v| f0_to_coarse(v)).collect();

    let mut rng = rand::rngs::StdRng::seed_from_u64(p.seed);
    let rnd: Vec<f32> = (0..192 * p_len)
        .map(|_| StandardNormal.sample(&mut rng))
        .map(|v: f32| v * 0.66666)
        .collect();

    let t = Instant::now();
    let out = m.synth(phone, pitch, f0.clone(), rnd, 0)?;
    times.push(("synth", t.elapsed().as_secs_f64() * 1e3));

    let pad_tgt = (pad as u64 * m.tgt_sr as u64 / 16000) as usize;
    let out = out[pad_tgt..out.len().saturating_sub(pad_tgt)].to_vec();
    Ok((
        out,
        Intermediates {
            f0,
            feats,
            times_ms: times,
        },
    ))
}
