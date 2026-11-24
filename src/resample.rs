//! 比率が決まったリサンプラー（L/M の多相 FIR、カイザー窓の sinc）。ストリーミング用で、process の中ではメモリを確保しない。

/// 0 次の第 1 種変形ベッセル関数（カイザー窓用）
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > 1e-12 * sum {
        term *= (x / (2.0 * k)).powi(2);
        sum += term;
        k += 1.0;
    }
    sum
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

pub struct Resampler {
    l: usize,
    m: usize,
    taps: usize,
    /// [phase][tap]
    coeffs: Vec<f32>,
    /// 入力の履歴（直近 taps 個）を 2 倍の長さの配列で持ち、コピーを減らす
    hist: Vec<f32>,
    hpos: usize,
    /// 次の出力の位置（1/L 入力サンプル単位で、最新の入力からの位置）
    phase_acc: usize,
}

impl Resampler {
    /// from_hz → to_hz。taps は 1 位相あたりのタップ数（偶数、32 前後）。
    pub fn new(from_hz: usize, to_hz: usize, taps: usize) -> Self {
        assert!(from_hz > 0 && to_hz > 0, "サンプルレートが 0");
        let g = gcd(from_hz, to_hz);
        let (l, m) = (to_hz / g, from_hz / g);
        // 落とすとき（m > l）は、出力のナイキストの手前で十分に減衰させるため、比率に合わせてタップを増やし、
        // カットオフも少し下げる（48k → 16k なら 128 タップ、遷移の帯は約 7.4 ± 1kHz）
        let down = m > l;
        let taps = if down {
            taps * (m.div_ceil(l) + 1).min(8)
        } else {
            taps
        };
        let total = l * taps;
        // カットオフは、上げたレート（from*L）で見た正規化周波数。両側のナイキストの小さい方の 0.95 倍（落とすときは 0.92 倍）
        let fc = 0.5 / l.max(m) as f64 * if down { 0.92 } else { 0.95 };
        let beta = 8.0;
        let center = (total as f64 - 1.0) / 2.0;
        let mut proto = vec![0.0f64; total];
        for (i, p) in proto.iter_mut().enumerate() {
            let x = i as f64 - center;
            let sinc = if x.abs() < 1e-12 {
                2.0 * fc
            } else {
                (2.0 * std::f64::consts::PI * fc * x).sin() / (std::f64::consts::PI * x)
            };
            let r = 2.0 * i as f64 / (total as f64 - 1.0) - 1.0;
            let w = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / bessel_i0(beta);
            *p = sinc * w * l as f64; // L 倍して音量を保つ
        }
        let mut coeffs = vec![0.0f32; total];
        for ph in 0..l {
            for k in 0..taps {
                coeffs[ph * taps + k] = proto[k * l + ph] as f32;
            }
        }
        Self {
            l,
            m,
            taps,
            coeffs,
            hist: vec![0.0; taps * 2],
            hpos: 0,
            phase_acc: 0,
        }
    }

    /// 遅延（出力側のサンプル数）
    pub fn delay_out(&self) -> f64 {
        // フィルターの中心は、上げたレートで (L*taps-1)/2 サンプル。出力 1 サンプルは上げたレートの M サンプル
        (self.l * self.taps) as f64 / 2.0 / self.m as f64 - 0.5 / self.m as f64
    }

    /// 入力 1 サンプルを足し、その間に出る出力を f に渡す。
    #[inline]
    fn push(&mut self, x: f32, mut f: impl FnMut(f32)) {
        let t = self.taps;
        self.hist[self.hpos] = x;
        self.hist[self.hpos + t] = x;
        self.hpos = (self.hpos + 1) % t;
        // hist[hpos..hpos+t] が古い順の窓
        while self.phase_acc < self.l {
            let ph = self.phase_acc;
            let c = &self.coeffs[ph * t..(ph + 1) * t];
            let w = &self.hist[self.hpos..self.hpos + t];
            let mut acc = 0.0f32;
            // 位相 ph の係数は、新しいサンプルから順に c[0], c[1], ... に対応する
            for k in 0..t {
                acc += c[k] * w[t - 1 - k];
            }
            f(acc);
            self.phase_acc += self.m;
        }
        self.phase_acc -= self.l;
    }

    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        for &x in input {
            self.push(x, |y| out.push(y));
        }
    }

    /// 出力をリングバッファに直接入れる（満杯なら捨てて数を返す）。
    pub fn process_into(&mut self, input: &[f32], prod: &mut rtrb::Producer<f32>) -> u64 {
        let mut dropped = 0u64;
        for &x in input {
            self.push(x, |y| {
                if prod.push(y).is_err() {
                    dropped += 1;
                }
            });
        }
        dropped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(sr: usize, hz: f64, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * hz * i as f64 / sr as f64).sin() as f32 * 0.5)
            .collect()
    }

    #[test]
    fn ratios_and_level() {
        for (from, to, hz) in [
            (48000, 16000, 1000.0),
            (40000, 48000, 1000.0),
            (44100, 16000, 440.0),
            (16000, 48000, 300.0),
        ] {
            let x = sine(from, hz, from);
            let mut r = Resampler::new(from, to, 32);
            let mut y = Vec::new();
            r.process(&x, &mut y);
            let expect = to as f64;
            assert!(
                (y.len() as f64 - expect).abs() <= 2.0,
                "{from}->{to}: {} != {}",
                y.len(),
                expect
            );
            // 中ほどの振幅が 0.5 に近いこと
            let mid = &y[y.len() / 4..y.len() * 3 / 4];
            let peak = mid.iter().fold(0f32, |a, &b| a.max(b.abs()));
            assert!((peak - 0.5).abs() < 0.01, "{from}->{to}: peak {peak}");
            // 正弦波との誤差（遅延をそろえて比べる）
            let d = r.delay_out();
            let ref_y: Vec<f32> = (0..y.len())
                .map(|i| {
                    (2.0 * std::f64::consts::PI * hz * (i as f64 - d) / to as f64).sin() as f32
                        * 0.5
                })
                .collect();
            let err = mid
                .iter()
                .zip(&ref_y[y.len() / 4..y.len() * 3 / 4])
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(err < 0.01, "{from}->{to}: 誤差 {err}");
        }
    }

    fn mid_peak(from: usize, to: usize, hz: f64) -> f32 {
        let x = sine(from, hz, from);
        let mut r = Resampler::new(from, to, 32);
        let mut y = Vec::new();
        r.process(&x, &mut y);
        let mid = &y[y.len() / 4..y.len() * 3 / 4];
        mid.iter().fold(0f32, |a, &b| a.max(b.abs()))
    }

    /// 48k → 16k：声の帯域（〜6kHz）はほぼそのまま通し、16k のナイキスト（8kHz）を超える成分は折り返さない
    #[test]
    fn downsample_band() {
        // 3kHz は ±0.3dB、6kHz は -1dB 以内
        for (hz, lo) in [(3000.0, 0.483), (6000.0, 0.445)] {
            let p = mid_peak(48000, 16000, hz);
            assert!(p > lo && p < 0.52, "{hz}Hz が通らない: {p}");
        }
        for hz in [9000.0, 12000.0, 20000.0] {
            let p = mid_peak(48000, 16000, hz);
            // 0.5 に対して -40dB（0.005）未満
            assert!(p < 0.005, "{hz}Hz が折り返す: {p}");
        }
    }
}
