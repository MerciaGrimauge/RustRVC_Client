//! 入力の自動音量（コンプレッサー＋やわらかいリミッター）。
//!
//! マイクの入力が小さい・ばらつく環境では、一定の倍率だと、小さい声は小さいまま、
//! 大きい声は急に大きくなるという落差が残る。そこで、入力の大きさ（短い窓の RMS）を見て、倍率を目標の大きさに近づける。
//!
//! - 大きさ：16kHz の各サンプルで、2 乗の指数平均（時定数 `DET_MS`）の平方根
//! - 倍率：目標 `TARGET_RMS` ÷ 大きさ を `MIN_GAIN`〜上限（画面の値）に収めた値へ、下げるときは `ATTACK_MS`、
//!   上げるときは `RELEASE_MS` の時定数で近づける（サンプルごとの一次の平滑。段差は出ない）
//! - 雑音の床：大きさが床（絶対の床と、雑音の推定 ＋ `NOISE_MARGIN`）より下の間は、倍率を上げない（今の倍率のまま）。
//!   無音の間の雑音を持ち上げて、ノイズゲートを開けてしまわないため
//! - 最後に、`KNEE` から上を tanh で `CEIL`（1.0 未満）へ漸近させるやわらかいリミッター（頭を切らない）
//!
//! 先読みはしないので遅延は 0。計算は 1 サンプルあたり数回の掛け算と sqrt・tanh（リミッターが掛かるときだけ）。

/// 目標の大きさ（RMS の振幅）-20dBFS。ふつうの声の入力に既定の入力の音量（2 倍）を掛けた大きさに近く、
/// ノイズゲートの既定 0.016（-36dBFS）が声より 16dB 下という関係を、自動音量のオン・オフで変えないため
pub const TARGET_RMS: f32 = 0.1;
/// 大きさを見る窓（指数平均の時定数、ms）。音節の中の山と谷を追える短さで、1 周期の波形には振られない長さ
const DET_MS: f32 = 10.0;
/// 倍率を下げる速さ（時定数、ms）。急に大きくなったとき、数 ms で押さえる
const ATTACK_MS: f32 = 5.0;
/// 倍率を上げる速さ（時定数、ms）。0.2 秒前後でゆっくり上げ、言葉の切れ目ごとに音量が波打たないようにする
const RELEASE_MS: f32 = 200.0;
/// 倍率の下限-12dB。大きすぎる入力は下げるが、下げすぎない（残りはリミッターに任せる）
const MIN_GAIN: f32 = 0.25;
/// 上限の倍率の範囲と既定。上限が低すぎると小さい入力の声を目標の大きさまで持ち上げきれず、
/// 高すぎると雑音の多い環境で無音の間の雑音までノイズゲートを開ける大きさに持ち上げてしまう。
/// 既定の 15 倍は、その両方を避けるための中間の値
pub const MAX_GAIN_RANGE: (f32, f32) = (1.0, 20.0);
pub const MAX_GAIN_DEFAULT: f32 = 15.0;
/// 絶対の雑音の床：上限の倍率で持ち上げても、ノイズゲートの既定（0.016）の半分を超えない大きさ
const FLOOR_OUT: f32 = 0.008;
/// 雑音の推定より何倍（+10dB）大きければ声とみなして倍率を上げるか
const NOISE_MARGIN: f32 = 3.162;
/// 雑音の推定が上がる速さ（dB/秒）。下がるときはすぐ下がる（最小値を追う）。声が数秒続いても声を雑音とみなさない遅さ
const NOISE_RISE_DB_S: f32 = 3.0;
/// リミッター：KNEE までは素通し、その上は tanh で CEIL へ漸近（1.0 を超えない）。
/// 声の山（RMS の 4〜5 倍）が目標の大きさのときはほぼ KNEE の下に収まり、ふだんは掛からない
const KNEE: f32 = 0.6;
const CEIL: f32 = 0.98;

const SR: f32 = 16000.0;

fn coef(ms: f32) -> f32 {
    1.0 - (-1.0 / (ms * 1e-3 * SR)).exp()
}

/// やわらかいリミッター（傾きは KNEE で 1 から連続、出力の絶対値は CEIL 未満）
#[inline]
pub fn soft_limit(x: f32) -> f32 {
    let a = x.abs();
    if a <= KNEE {
        return x;
    }
    let r = CEIL - KNEE;
    (KNEE + r * ((a - KNEE) / r).tanh()).copysign(x)
}

pub struct Agc {
    a_det: f32,
    a_att: f32,
    a_rel: f32,
    noise_rise: f32,
    /// 大きさ（2 乗の指数平均）
    env2: f32,
    /// 雑音の推定（RMS）
    noise: f32,
    /// 今の倍率
    g: f32,
    /// 掛けているか（入切の境目でなめらかにつなぐため）
    active: bool,
    max_gain: f32,
}

impl Default for Agc {
    fn default() -> Self {
        Self::new()
    }
}

impl Agc {
    pub fn new() -> Self {
        Self {
            a_det: coef(DET_MS),
            a_att: coef(ATTACK_MS),
            a_rel: coef(RELEASE_MS),
            noise_rise: 10f32.powf(NOISE_RISE_DB_S / 20.0 / SR),
            env2: 0.0,
            noise: 0.0,
            g: 1.0,
            active: false,
            max_gain: MAX_GAIN_DEFAULT,
        }
    }

    /// 今の倍率（掛けていないときは 0）
    pub fn gain(&self) -> f32 {
        if self.active { self.g } else { 0.0 }
    }

    pub fn active(&self) -> bool {
        self.active
    }

    /// 上限の倍率を変える（実行中に変えてよい。範囲外は丸める）
    pub fn set_max_gain(&mut self, m: f32) {
        self.max_gain = if m.is_finite() {
            m.clamp(MAX_GAIN_RANGE.0, MAX_GAIN_RANGE.1)
        } else {
            MAX_GAIN_DEFAULT
        };
    }

    fn floor_abs(&self) -> f32 {
        FLOOR_OUT / self.max_gain
    }

    /// 16kHz のブロックをその場で処理する。
    /// - on：自動音量を掛ける（このとき呼び出し側は、ストリームの入力の音量を 1 にする。自動音量が置き換える）
    /// - fixed_gain：自動音量を切っている間にストリームが掛ける入力の音量。掛け始めの倍率をこの値から始め、
    ///   切るブロックでは「倍率 ÷ fixed_gain」から 1 へ直線でつなぐ（ストリームが fixed_gain を掛けるので、合わせた倍率がつながる）
    pub fn process(&mut self, x: &mut [f32], on: bool, fixed_gain: f32) {
        let fixed = if fixed_gain.is_finite() && fixed_gain > 0.0 {
            fixed_gain
        } else {
            1.0
        };
        if !on {
            if self.active {
                // 切るブロック：今の倍率から、ストリームの入力の音量へ直線でつなぐ
                let n = x.len().max(1) as f32;
                let r0 = self.g / fixed;
                for (i, v) in x.iter_mut().enumerate() {
                    let a = (i as f32 + 1.0) / n;
                    *v *= r0 + (1.0 - r0) * a;
                }
                self.active = false;
            }
            return;
        }
        if !self.active {
            // 掛け始め：倍率は今の入力の音量から。大きさはこのブロックの RMS から始める（最初の数 ms の追いつきを省く）
            self.g = fixed.clamp(MIN_GAIN, self.max_gain);
            self.env2 = x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32;
            // 雑音の推定も、このブロックの大きさから始める（話している最中に入れたら、最初の言葉の切れ目で下がる。
            // 低い値から始めると、上がる速さが遅いので、続く雑音を声とみなして持ち上げてしまう）
            self.noise = self.env2.max(0.0).sqrt().max(1e-7);
            self.active = true;
        }
        let floor_abs = self.floor_abs();
        for v in x.iter_mut() {
            let s = *v;
            self.env2 += self.a_det * (s * s - self.env2);
            let e = self.env2.max(0.0).sqrt();
            // 雑音の推定：最小値を追い、ゆっくり上がる
            self.noise = if e < self.noise {
                e.max(1e-7)
            } else {
                self.noise * self.noise_rise
            };
            let floor = floor_abs.max(self.noise * NOISE_MARGIN);
            let want = if e > 1e-9 {
                (TARGET_RMS / e).clamp(MIN_GAIN, self.max_gain)
            } else {
                self.max_gain
            };
            if want < self.g {
                self.g += self.a_att * (want - self.g);
            } else if e >= floor {
                // 上げるのは、雑音の床より大きいときだけ
                self.g += self.a_rel * (want - self.g);
            }
            // 上限を下げたときは、上限まで下げる速さで追う
            if self.g > self.max_gain {
                self.g += self.a_att * (self.max_gain - self.g);
            }
            *v = soft_limit(s * self.g);
        }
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

    fn sine(n: usize, amp: f32, f: f32, t0: usize) -> Vec<f32> {
        (0..n)
            .map(|i| amp * (2.0 * std::f32::consts::PI * f * (t0 + i) as f32 / SR).sin())
            .collect()
    }

    /// 話し始める前の無音（雑音の推定を、声より下にしておく。実際の使い方と同じ）
    fn lead_in(a: &mut Agc, fixed: f32) {
        for _ in 0..10 {
            let mut z = vec![0.0f32; 320];
            a.process(&mut z, true, fixed);
        }
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt()
    }

    /// 小さい声（の代わりの 220Hz の正弦波、RMS 0.014）は、目標の大きさ 0.1 に近づく（1 秒後に ±1dB）
    #[test]
    fn agc_small_input_reaches_target() {
        let mut a = Agc::new();
        lead_in(&mut a, 2.0);
        let mut last = Vec::new();
        for k in 0..50 {
            let mut x = sine(320, 0.02, 220.0, k * 320);
            a.process(&mut x, true, 2.0);
            last = x;
        }
        let r = rms(&last);
        let db = 20.0 * (r / TARGET_RMS).log10();
        assert!(
            db.abs() < 1.0,
            "1 秒後の大きさ {r:.4}（目標との差 {db:.2}dB）"
        );
    }

    /// 小さい入力（倍率が上限まで上がった状態）から急に大きくなっても、ピークは 1.0 を超えず、数 ms で押さえる
    #[test]
    fn agc_sudden_loud_never_exceeds_one() {
        let mut a = Agc::new();
        a.set_max_gain(20.0);
        lead_in(&mut a, 1.0);
        let mut t = 0;
        for _ in 0..100 {
            let mut x = sine(320, 0.005, 300.0, t);
            t += 320;
            a.process(&mut x, true, 1.0);
        }
        assert!(a.gain() > 15.0, "小さい入力で倍率が上がる {}", a.gain());
        let mut peak = 0.0f32;
        let mut after20 = 0.0f32;
        for k in 0..25 {
            // 0.9 の大きな音（ふだんの 180 倍）
            let mut x = sine(320, 0.9, 300.0, t);
            t += 320;
            a.process(&mut x, true, 1.0);
            peak = x.iter().fold(peak, |m, v| m.max(v.abs()));
            if k == 1 {
                after20 = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            }
        }
        assert!(peak < 1.0, "ピーク {peak}");
        // 20〜40ms のブロックでは、リミッターに頼らず倍率だけで KNEE 付近まで下がっている
        assert!(after20 < 0.75, "20ms 後のピーク {after20}");
        assert!(
            (a.gain() - MIN_GAIN).abs() < 0.05,
            "大きい入力では倍率は下限 {}",
            a.gain()
        );
    }

    /// 雑音の床より下（-70dBFS の白色雑音）は持ち上げない：倍率は掛け始めの値のまま
    #[test]
    fn agc_does_not_lift_below_noise_floor() {
        let mut a = Agc::new();
        let mut seed = 7u32;
        let mut out_r = 0.0;
        let mut in_r = 0.0;
        for k in 0..150 {
            let x: Vec<f32> = (0..320).map(|_| xorshift(&mut seed) * 0.00055).collect();
            let mut y = x.clone();
            a.process(&mut y, true, 2.0);
            if k >= 50 {
                in_r += rms(&x);
                out_r += rms(&y);
            }
        }
        let ratio = out_r / in_r;
        assert!(
            ratio <= 2.0 + 1e-3,
            "雑音の倍率 {ratio}（掛け始めの 2 倍より上げない）"
        );
        // 0 の入力（デジタルの無音）でも上げない
        for _ in 0..50 {
            let mut y = vec![0.0f32; 320];
            a.process(&mut y, true, 2.0);
        }
        assert!(a.gain() <= 2.0 + 1e-3, "無音で倍率を上げない {}", a.gain());
        // 声の間の、ある程度の雑音（-50dBFS）が続いても、雑音の推定に合わせて上げない
        let mut b = Agc::new();
        for _ in 0..150 {
            let mut y: Vec<f32> = (0..320).map(|_| xorshift(&mut seed) * 0.0055).collect();
            b.process(&mut y, true, 2.0);
        }
        assert!(b.gain() < 3.0, "続く雑音で倍率を上げすぎない {}", b.gain());
    }

    /// 切っているときは入力が 1 サンプルも変わらない
    #[test]
    fn agc_off_is_identity() {
        let mut a = Agc::new();
        let mut seed = 3u32;
        for _ in 0..20 {
            let x: Vec<f32> = (0..320).map(|_| xorshift(&mut seed) * 0.3).collect();
            let mut y = x.clone();
            a.process(&mut y, false, 2.0);
            assert_eq!(x, y);
        }
        assert_eq!(a.gain(), 0.0);
    }

    /// 倍率はサンプルごとに 2% より大きく跳ばない（声の入り・急な大きい音・入切の境目）。
    /// 合わせた倍率（自動音量 × ストリームの入力の音量）も、入切の境目で段差にならない
    #[test]
    fn agc_gain_never_jumps() {
        let mut a = Agc::new();
        let fixed = 2.0f32;
        let mut prev_total = fixed; // 切っている間の合わせた倍率
        let mut t = 0usize;
        // 区間：無音 → 小さい声 → 大きい声 → 小さい声。途中で切って入れ直す
        let plan: Vec<(f32, bool)> = (0..200)
            .map(|k| {
                let amp = match k {
                    0..=19 => 0.0,
                    20..=79 => 0.01,
                    80..=99 => 0.8,
                    _ => 0.01,
                };
                (amp, !(140..150).contains(&k))
            })
            .collect();
        for (amp, on) in plan {
            for _ in 0..320 {
                // 1 サンプルずつ処理して倍率を見る（KNEE の下なので出力 ÷ 入力が倍率）
                let x = if amp > 0.0 { amp * 0.5 } else { 0.0 };
                let s = x * (if t % 2 == 0 { 1.0 } else { -1.0 }) + 1e-4;
                t += 1;
                let mut y = [s];
                let was = a.active();
                a.process(&mut y, on, fixed);
                let stream = if on { 1.0 } else { fixed };
                let total = y[0] / s * stream;
                if (y[0].abs() < KNEE) && (was == on) {
                    let rel = (total - prev_total).abs() / prev_total.max(1e-3);
                    assert!(rel < 0.02, "倍率の跳び {prev_total} → {total}（t={t}）");
                }
                prev_total = if on { a.gain() } else { fixed };
            }
        }
    }

    /// 入切の境目：切るブロックは、今の倍率からストリームの入力の音量へ直線でつなぐ（合わせた倍率の段差が無い）
    #[test]
    fn agc_switch_off_ramps_to_fixed_gain() {
        let mut a = Agc::new();
        lead_in(&mut a, 2.0);
        for k in 0..50 {
            let mut x = sine(320, 0.02, 220.0, k * 320);
            a.process(&mut x, true, 2.0);
        }
        let g = a.gain();
        assert!(g > 4.0);
        let mut ones = vec![0.01f32; 320];
        a.process(&mut ones, false, 2.0);
        // ストリームが 2 倍を掛けたあとの倍率：頭は g に近く、終わりは 2
        let head = ones[0] / 0.01 * 2.0;
        let tail = ones[319] / 0.01 * 2.0;
        assert!((head - g).abs() / g < 0.02, "頭 {head} と今の倍率 {g}");
        assert!((tail - 2.0).abs() < 1e-3, "終わり {tail}");
    }

    #[test]
    fn soft_limit_is_bounded_and_continuous() {
        assert_eq!(soft_limit(0.5), 0.5);
        assert!(soft_limit(100.0) < 1.0 && soft_limit(-100.0) > -1.0);
        let d = soft_limit(KNEE + 1e-4) - soft_limit(KNEE);
        assert!((d / 1e-4 - 1.0).abs() < 0.01, "KNEE での傾き");
        // 単調に増える
        let mut p = -2.0f32;
        let mut prev = soft_limit(p);
        while p < 2.0 {
            p += 0.001;
            let v = soft_limit(p);
            assert!(v >= prev);
            prev = v;
        }
    }
}
