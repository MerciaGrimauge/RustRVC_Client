//! 信号処理の小物：ハイパス、RMVPE の出力の変換、F0 の量子化。

/// RVC の 48Hz ハイパス（5 次バターワース、16kHz）。scipy.signal.butter(output="sos") の値。
pub const HP_SOS: [[f64; 6]; 3] = [
    [
        0.9699606451838447,
        -0.9699606451838447,
        0.0,
        1.0,
        -0.9813258904926881,
        0.0,
    ],
    [1.0, -2.0, 1.0, 1.0, -1.9696106864374547, 0.9699606452559844],
    [1.0, -2.0, 1.0, 1.0, -1.9880652422382208, 0.9884184800471566],
];

/// 状態を持つハイパス（Direct Form II transposed、2 次ずつ）。ストリーミングでそのまま使える。
#[derive(Clone, Default)]
pub struct Highpass {
    z: [[f64; 2]; 3],
}

impl Highpass {
    pub fn process(&mut self, buf: &mut [f32]) {
        for s in buf.iter_mut() {
            // NaN・inf が 1 つでも入ると状態が壊れて戻らないので、入口で 0 にする
            let mut x = if s.is_finite() { *s as f64 } else { 0.0 };
            for (sec, z) in HP_SOS.iter().zip(self.z.iter_mut()) {
                let (b0, b1, b2, a1, a2) = (sec[0], sec[1], sec[2], sec[4], sec[5]);
                let y = b0 * x + z[0];
                z[0] = b1 * x - a1 * y + z[1];
                z[1] = b2 * x - a2 * y;
                x = y;
            }
            if !x.is_finite() {
                // 念のため：状態が壊れたら初期化する
                self.z = [[0.0; 2]; 3];
                x = 0.0;
            }
            *s = x as f32;
        }
    }
}

pub const RMVPE_BINS: usize = 360;

/// RMVPE の salience (frames × 360) → F0 (Hz)。中心 ±4 ビンの重み付き平均。無声は 0。
pub fn rmvpe_decode(salience: &[f32], frames: usize, thred: f32, out: &mut Vec<f32>) {
    out.clear();
    for t in 0..frames {
        let row = &salience[t * RMVPE_BINS..(t + 1) * RMVPE_BINS];
        let (mut center, mut maxv) = (0usize, f32::MIN);
        for (i, &v) in row.iter().enumerate() {
            if v > maxv {
                maxv = v;
                center = i;
            }
        }
        if maxv <= thred {
            out.push(0.0);
            continue;
        }
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for j in 0..9 {
            // 両端に 4 ビンずつ 0 を足した配列の center..center+9 に相当
            let bin = center as isize + j as isize - 4;
            if bin < 0 || bin >= RMVPE_BINS as isize {
                continue;
            }
            let s = row[bin as usize] as f64;
            let cents = 20.0 * bin as f64 + 1997.3794084376191;
            num += s * cents;
            den += s;
        }
        let cents = num / den;
        let f0 = 10.0 * 2f64.powf(cents / 1200.0);
        out.push(if (f0 - 10.0).abs() < 1e-9 {
            0.0
        } else {
            f0 as f32
        });
    }
}

const F0_MIN: f64 = 50.0;
const F0_MAX: f64 = 1100.0;

/// F0 (Hz) → 1〜255 の粗い値（RVC WebUI と同じ式）。
pub fn f0_to_coarse(f0: f32) -> i64 {
    let mel_min = 1127.0 * (1.0 + F0_MIN / 700.0).ln();
    let mel_max = 1127.0 * (1.0 + F0_MAX / 700.0).ln();
    let mut mel = 1127.0 * (1.0 + f0 as f64 / 700.0).ln();
    if mel > 0.0 {
        mel = (mel - mel_min) * 254.0 / (mel_max - mel_min) + 1.0;
    }
    mel.clamp(1.0, 255.0).round_ties_even() as i64
}
