//! 入力の AI ノイズ抑制（RNNoise の Rust 版 `nnnoiseless` をライブラリとして使う）。
//!
//! RNNoise は 48kHz・10ms（480 サンプル）単位で動くので、16kHz の入力を 3 倍に上げて掛け、16kHz に戻す。
//! ブロックは 10ms の倍数（20ms 以上）なので、1 ブロックはちょうど 10ms のフレームの整数個になり、フレームを溜める待ちは無い。
//! 遅延は RNNoise の 1 フレーム（10ms）と、上げ下げのフィルター（約 1.0ms＋1.3ms）。`latency_ms` が計算値を返す。

use std::collections::VecDeque;

use nnnoiseless::DenoiseState;

use crate::resample::Resampler;

const FRAME: usize = DenoiseState::FRAME_SIZE;

pub struct Denoiser {
    st: Box<DenoiseState<'static>>,
    up: Resampler,
    down: Resampler,
    /// 48kHz の、まだフレームにならない入力と、16kHz に戻した出力の待ち
    in48: VecDeque<f32>,
    out16: VecDeque<f32>,
    buf_in: Vec<f32>,
    buf_out: Vec<f32>,
    tmp48: Vec<f32>,
    tmp16: Vec<f32>,
    /// 掛けているか（入切の境目でなめらかにつなぐため）
    active: bool,
    raw: Vec<f32>,
}

impl Default for Denoiser {
    fn default() -> Self {
        Self::new()
    }
}

impl Denoiser {
    pub fn new() -> Self {
        let mut d = Self {
            st: DenoiseState::new(),
            up: Resampler::new(16000, 48000, 32),
            down: Resampler::new(48000, 16000, 32),
            in48: VecDeque::with_capacity(FRAME * 8),
            out16: VecDeque::with_capacity(FRAME * 8),
            buf_in: vec![0.0; FRAME],
            buf_out: vec![0.0; FRAME],
            tmp48: Vec::with_capacity(FRAME * 8),
            tmp16: Vec::with_capacity(FRAME * 8),
            active: false,
            raw: Vec::new(),
        };
        d.reset();
        d
    }

    /// 状態を最初に戻す（掛け始めるとき）
    pub fn reset(&mut self) {
        self.st = DenoiseState::new();
        self.up = Resampler::new(16000, 48000, 32);
        self.down = Resampler::new(48000, 16000, 32);
        self.in48.clear();
        self.out16.clear();
    }

    /// 足される遅延（ms）：RNNoise の 1 フレーム＋上げ下げのフィルター
    pub fn latency_ms(&self) -> f64 {
        10.0 + self.up.delay_out() / 48.0 + self.down.delay_out() / 16.0
    }

    /// 16kHz のブロックをその場で処理する。on が false なら何もしない（入切の境目の 1 ブロックだけは、生の音と直線でつなぐ）
    pub fn process(&mut self, x: &mut [f32], on: bool) {
        if !on && !self.active {
            return;
        }
        let starting = on && !self.active;
        if starting {
            self.reset();
        }
        self.raw.clear();
        self.raw.extend_from_slice(x);
        self.tmp48.clear();
        self.up.process(x, &mut self.tmp48);
        self.in48.extend(self.tmp48.iter().map(|v| v * 32768.0));
        self.tmp16.clear();
        while self.in48.len() >= FRAME {
            for (d, s) in self.buf_in.iter_mut().zip(self.in48.drain(..FRAME)) {
                *d = s;
            }
            self.st.process_frame(&mut self.buf_out, &self.buf_in);
            for v in self.buf_out.iter_mut() {
                *v /= 32768.0;
            }
            self.down.process(&self.buf_out, &mut self.tmp16);
        }
        self.out16.extend(self.tmp16.iter().copied());
        let n = x.len();
        // ブロックが 10ms の倍数なら、ここで足りないことはない（足りなければ 0 で埋める）
        let have = self.out16.len().min(n);
        let pad = n - have;
        for (i, v) in x.iter_mut().enumerate() {
            *v = if i < pad {
                0.0
            } else {
                self.out16.pop_front().unwrap_or(0.0)
            };
        }
        // 入切の境目：掛け始めは生の音から、切るときは生の音へ、1 ブロックで直線でつなぐ
        if starting || !on {
            let nf = n.max(1) as f32;
            for (i, (v, &r)) in x.iter_mut().zip(self.raw.iter()).enumerate() {
                let a = (i as f32 + 0.5) / nf;
                let w = if starting { a } else { 1.0 - a };
                *v = *v * w + r * (1.0 - w);
            }
        }
        self.active = on;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift(seed: &mut u32) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        *seed as f32 / u32::MAX as f32 * 2.0 - 1.0
    }

    /// 白色雑音だけの入力は大きく下がり、長さは変わらず、有限の値だけが出る。切ったブロックの後は生のまま
    #[test]
    fn denoiser_reduces_white_noise() {
        let mut d = Denoiser::new();
        let mut seed = 1u32;
        let b = 320;
        let (mut e_in, mut e_out) = (0.0f64, 0.0f64);
        for k in 0..200 {
            let x: Vec<f32> = (0..b).map(|_| xorshift(&mut seed) * 0.05).collect();
            let mut y = x.clone();
            d.process(&mut y, true);
            assert_eq!(y.len(), b);
            assert!(y.iter().all(|v| v.is_finite()));
            if k >= 50 {
                e_in += x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
                e_out += y.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
            }
        }
        let db = 10.0 * (e_out / e_in).log10();
        assert!(db < -10.0, "雑音の下がり方 {db:.1}dB");
        let x: Vec<f32> = (0..b).map(|_| xorshift(&mut seed) * 0.05).collect();
        let mut y = x.clone();
        d.process(&mut y, false);
        let mut y2 = x.clone();
        d.process(&mut y2, false);
        assert_eq!(y2, x, "切った後は生のまま");
        assert!(
            d.latency_ms() > 10.0 && d.latency_ms() < 15.0,
            "遅延 {}",
            d.latency_ms()
        );
    }
}
