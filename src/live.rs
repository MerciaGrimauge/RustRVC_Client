//! マイク → 変換 → 出力デバイス、を動かす本体（UI と CLI の両方から使う）。

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use ort::environment::Environment;

use crate::audio::{IoStats, mix_format, spawn_capture, spawn_render};
use crate::models::Device;
use crate::resample::Resampler;
use crate::stream::{Stream, StreamParams};

#[derive(Clone, Debug)]
pub struct LiveConfig {
    pub base_dir: PathBuf,
    pub voice_dir: PathBuf,
    pub device: Device,
    pub input_id: Option<String>,
    pub output_id: Option<String>,
    /// モニター用の 2 つ目の出力（None なら使わない）
    pub monitor_id: Option<String>,
    pub params: StreamParams,
    /// 出力のリングに最初に入れておく無音（ms）。推論の時間のゆれを吸収する
    pub prefill_ms: u32,
    /// 低遅延の共有モード（IAudioClient3）を試す
    pub low_latency: bool,
    /// 再生側のデバイスに溜める量（周期の何倍か）
    pub out_target_periods: usize,
    /// 遅延の測定（出力を入力に戻す配線にして使う。出力を変換した声の代わりにクリックにして、入力に戻るまでの時間を測る。変換の処理は回し続ける）
    pub measure_loop: bool,
    /// 診断用：変換した音（合成器のレート）を停止時に wav に書く
    pub record_out: Option<PathBuf>,
    /// チャンク長の自動調整
    pub auto_block: bool,
    /// 開始の時点の出力・モニターの音量と素通し（開始の直後から反映するため）
    pub out_gain: f32,
    pub monitor_gain: f32,
    pub bypass: bool,
    /// 開始の時点の入力の AI ノイズ抑制（既定はオフ）
    pub denoise: bool,
    /// 開始の時点の入力の自動音量（既定はオフ）と、その上限の倍率（`agc.rs`）
    pub agc: bool,
    pub agc_max_gain: f32,
}

impl LiveConfig {
    /// 音量・素通しは既定（1.0・1.0・オフ）で作る
    pub fn new_basic(
        base_dir: PathBuf,
        voice_dir: PathBuf,
        device: Device,
        params: StreamParams,
    ) -> Self {
        Self {
            base_dir,
            voice_dir,
            device,
            input_id: None,
            output_id: None,
            monitor_id: None,
            params,
            prefill_ms: 10,
            low_latency: true,
            out_target_periods: 2,
            measure_loop: false,
            record_out: None,
            auto_block: false,
            out_gain: 1.0,
            monitor_gain: 1.0,
            bypass: false,
            denoise: false,
            agc: false,
            agc_max_gain: crate::agc::MAX_GAIN_DEFAULT,
        }
    }
}

/// 出力のデバイスと入力のデバイスの時計のずれを吸収する。
/// 出力のリングの水位を見て、目標より多ければ 1 ブロックを 1 サンプル縮め、少なければ 1 サンプル伸ばす。
/// 目標は、開始（と予備の入れ直し）から 3 秒間の水位の中央値。1 ブロックに 1 サンプルまでなので、20ms・48kHz で最大 0.1%
struct DriftComp {
    setpoint: Option<f64>,
    learn: Vec<usize>,
    learn_from: Instant,
    ema: f64,
    pub adjusted: u64,
}

impl DriftComp {
    fn new() -> Self {
        Self {
            setpoint: None,
            learn: Vec::with_capacity(512),
            learn_from: Instant::now(),
            ema: 0.0,
            adjusted: 0,
        }
    }
    fn reset(&mut self) {
        self.setpoint = None;
        self.learn.clear();
        self.learn_from = Instant::now();
    }
    /// level：これから足す直前のリングの量（サンプル）。margin：許す幅。relearn：これ以上離れたら目標を覚え直す幅。
    /// home：目標の行き先（予備の量の近く）。目標がこれより多い（一度遅れて溜まった）ときは、少しずつ下げて遅れを戻す。
    /// 戻り値 +1 で伸ばす、-1 で縮める
    /// block_ms：今のブロック長。ならす速さ・目標を下げる速さ・1 回に増減するサンプル数を、時間あたりで同じにするために使う
    fn decide(&mut self, level: usize, margin: f64, relearn: f64, home: f64, block_ms: u32) -> i32 {
        let k = (block_ms as f64 / 20.0).max(1.0);
        match self.setpoint {
            None => {
                // 最初の 0.5 秒は落ち着くのを待ち、その後 2.5 秒の中央値を目標にする
                let t = self.learn_from.elapsed();
                if t > Duration::from_millis(500) && self.learn.len() < self.learn.capacity() {
                    self.learn.push(level);
                }
                if t > Duration::from_secs(3) && !self.learn.is_empty() {
                    self.learn.sort_unstable();
                    let sp = self.learn[self.learn.len() / 2] as f64;
                    self.setpoint = Some(sp);
                    self.ema = sp;
                }
                0
            }
            Some(mut sp) => {
                // 約 1 秒でならす（20ms のブロックで 50 ブロック）
                self.ema += (level as f64 - self.ema) * (0.02 * k).min(0.5);
                // 時計のずれは 1 秒に数サンプルずつしか動かず、ここで少しずつ戻すので、目標から大きく離れることはない。
                // 大きく離れたら（開始の直後の揺れ、デバイス側の量の変化など）、ずれではなく段の変化とみなして目標を覚え直す。
                // 幅は、再生の周期の階段（周期 10ms のデバイスでは 10ms 刻みで動く）より大きくしておく
                if (self.ema - sp).abs() > relearn {
                    self.reset();
                    return 0;
                }
                // 一度遅れて溜まった分は、目標を下げて戻す（約 0.5ms/秒。20ms のブロックで 1 ブロックに 0.5 サンプル）。
                // 下げている間は、上側の許す幅を 0 にして、水位を目標そのものへ寄せる（行き先で止まるように）
                let pulling = sp > home;
                if pulling {
                    sp = (sp - 0.5 * k).max(home);
                    self.setpoint = Some(sp);
                }
                let upper = if pulling { 0.0 } else { margin };
                // 1 回に増減するサンプル数も、時間あたりでそろえる（20ms のブロックで 1 サンプル）
                let n = k.round() as i32;
                if self.ema > sp + upper {
                    self.adjusted += 1;
                    -n
                } else if self.ema < sp - margin {
                    self.adjusted += 1;
                    n
                } else {
                    0
                }
            }
        }
    }
}

/// 時計のずれの補正の幅（サンプル）：許す幅 2ms、覚え直す幅は 8ms と再生の周期の 1.5 倍の大きい方、
/// 目標の行き先は「予備の量＋2ms＋再生の周期」（足す直前の水位は、ふだん予備の量より 1〜2ms 多い。
/// 再生が周期ごとにまとめて取り出すので、測った水位は周期 1 つ分の幅で揺れる。その下端でも予備が残るように周期の分を足す）
fn drift_limits(sr: usize, period_us: u64, prefill_ms: u32) -> (f64, f64, f64) {
    let ms = sr as f64 / 1000.0;
    let period = period_us as f64 / 1000.0 * ms;
    (
        2.0 * ms,
        (8.0 * ms).max(period * 1.5),
        (prefill_ms as f64 + 2.0) * ms + period,
    )
}

/// x を、全体を線形補間して n 個に伸び縮みさせて dst に入れる（1 サンプルの増減でも途切れが出ない）
fn stretch_into(x: &[f32], n: usize, dst: &mut Vec<f32>) {
    dst.clear();
    if x.is_empty() || n == 0 {
        return;
    }
    if n == x.len() || x.len() == 1 {
        dst.extend_from_slice(x);
        return;
    }
    let scale = (x.len() - 1) as f64 / (n - 1).max(1) as f64;
    for i in 0..n {
        let p = i as f64 * scale;
        let j = (p.floor() as usize).min(x.len() - 1);
        let f = (p - j as f64) as f32;
        let a = x[j];
        let b = x[(j + 1).min(x.len() - 1)];
        dst.push(a + (b - a) * f);
    }
}

/// セッションを作る（GPU では何も実行しない。CUDA Graph の記録は warm_up で、変換のスレッドから行う）。
fn build_stream(env: &Environment, cfg: &LiveConfig, p: StreamParams) -> Result<Stream> {
    Stream::new(env, &cfg.base_dir, &cfg.voice_dir, cfg.device, p)
}

/// 最初の数ブロック（CUDA Graph の記録で遅い）を無音で空回しする。
/// 記録中は、ほかのスレッドの一部の GPU 操作が禁止されるので、並列にせず順番に実行する。
fn warm_up(st: &mut Stream) -> Result<()> {
    let silence = vec![0.0f32; st.block_len16()];
    let mut out = Vec::new();
    let par = st.params().parallel;
    st.set_parallel(false);
    // index の割合が 0 でも、記録を済ませるため index を実行する（あとで割合を上げたとき、本番中に記録が走らないように）
    st.set_warming(true);
    let r = (0..4).try_for_each(|_| st.step(&silence, &mut out));
    st.set_warming(false);
    st.set_parallel(par);
    r
}

/// チャンク長の自動調整。候補は 20・40・60・100ms のうち、利用者の選んだ長さ以上で、クロスフェード以上の物。
struct AutoBlock {
    cur: u32,
    /// 候補（短い順）
    blocks: Vec<u32>,
    since: Instant,
    /// 作り直しに失敗したあと、次に試してよい時刻と、次の待ち時間
    cooldown_until: Option<Instant>,
    backoff: Duration,
    /// 縮めるまでの待ち（30 秒から。縮めた直後にまた伸ばしたら倍にする）と、最後に縮めた時刻
    shrink_wait: Duration,
    last_shrink: Option<Instant>,
    win_start: Instant,
    win_max: f64,
    /// 今の 2 秒の窓で、ブロック長の 90% を超えた回数
    win_over: u32,
    /// 直近の 2 秒ごとの最大（新しい順、最大 15 個 = 30 秒）
    hist: std::collections::VecDeque<f64>,
    last_under: u64,
    pub switches: u64,
    pub note: String,
}

// 画面で選べるブロック長はすべて候補に入れる（入っていないと自動調整が黙って効かない）
const BLOCKS: [u32; 4] = [20, 40, 60, 100];

impl AutoBlock {
    /// cur：開始のブロック長（これより短くはしない）。crossfade_ms：これより短いブロックは作れないので候補から外す
    fn new(cur: u32, crossfade_ms: u32) -> Self {
        let mut blocks: Vec<u32> = BLOCKS
            .iter()
            .copied()
            .filter(|&b| b >= cur && b >= crossfade_ms)
            .collect();
        if !blocks.contains(&cur) {
            blocks.insert(0, cur);
        }
        Self {
            cur,
            blocks,
            since: Instant::now(),
            cooldown_until: None,
            backoff: Duration::from_secs(30),
            shrink_wait: Duration::from_secs(30),
            last_shrink: None,
            win_start: Instant::now(),
            win_max: 0.0,
            win_over: 0,
            hist: Default::default(),
            last_under: u64::MAX,
            switches: 0,
            note: String::new(),
        }
    }

    /// 1 ブロックの処理時間と出力の不足の累計を受け取り、切り替えるべきブロック長を返す。
    fn observe(&mut self, el_ms: f64, underrun_total: u64) -> Option<u32> {
        self.win_max = self.win_max.max(el_ms);
        if el_ms > self.cur as f64 * 0.9 {
            self.win_over += 1;
        }
        if self.last_under == u64::MAX {
            self.last_under = underrun_total;
        }
        if self.win_start.elapsed() < Duration::from_secs(2) {
            return None;
        }
        let m = self.win_max;
        let over = self.win_over;
        let under_grew = underrun_total > self.last_under;
        self.last_under = underrun_total;
        self.win_max = 0.0;
        self.win_over = 0;
        self.win_start = Instant::now();
        self.hist.push_front(m);
        self.hist.truncate(15);
        if self.cooldown_until.is_some_and(|t| Instant::now() < t) {
            return None;
        }
        let blocks = &self.blocks;
        let idx = blocks.iter().position(|&b| b == self.cur)?;
        // 長くする：直近 2 秒でブロック長の 90% を超えたブロックが 3 回以上、または出力の不足が増えて処理の最大もブロック長の 80% を超えた。
        // 不足だけ（推論は間に合っている。ほかのアプリの一瞬の山、時計のずれなど）では切り替えない
        // ふだんの処理がブロック長に近い環境でも一瞬の不足だけで伸びないよう、処理のしきい値は 80% と高めにする
        let slow_and_short = under_grew && m > self.cur as f64 * 0.8;
        if (over >= 3 || slow_and_short) && idx + 1 < blocks.len() {
            let next = blocks[idx + 1];
            // 縮めてから「縮めるまでの待ち」と同じ時間のうちにまた伸ばすことになったら、境目の負荷で行き来している。
            // 次に縮めるまでの待ちを倍にする（最大 8 分）
            if self
                .last_shrink
                .is_some_and(|t| t.elapsed() < self.shrink_wait)
            {
                self.shrink_wait = (self.shrink_wait * 2).min(Duration::from_secs(480));
            }
            self.note = format!(
                "処理の最大 {m:.1}ms・90% 超え {over} 回・不足の増加 {under_grew} のため {} → {next}ms",
                self.cur
            );
            return Some(next);
        }
        // 短くする：切り替えから 30 秒たち、直近 30 秒（2 秒ごとの最大 15 個）のうち 14 個以上が、短い方のブロック長の 70% 未満。
        // 短い方の長さで判断する（長いブロックの分の処理の増え方は、下の thr で見込む）。
        // ほかのアプリによるたまの山で戻れなくならないよう、1 個は見逃す
        if idx > 0 && self.since.elapsed() > self.shrink_wait && self.hist.len() == 15 {
            let prev = blocks[idx - 1];
            // 長いブロックはその分だけ処理も長いので、
            // 現在の長さで測った値から判断するときは、長さの差の 0.25 倍を足して見込む
            let thr = prev as f64 * 0.7 + (self.cur - prev) as f64 * 0.25;
            let ok = self.hist.iter().filter(|&&v| v < thr).count();
            if ok >= 14 {
                self.note = format!(
                    "直近 30 秒で {ok}/15 回が {thr:.0}ms 未満のため {} → {prev}ms",
                    self.cur
                );
                return Some(prev);
            }
        }
        None
    }

    fn switched(&mut self, to: u32) {
        // 縮めた時刻は、実際に切り替わった時に記録する（縮める作り直しが失敗したときは記録しない）
        if to < self.cur {
            self.last_shrink = Some(Instant::now());
        }
        self.cur = to;
        self.since = Instant::now();
        self.hist.clear();
        self.switches += 1;
        self.cooldown_until = None;
        self.backoff = Duration::from_secs(30);
        self.restart_window();
    }

    /// 切り替えの瞬間の途切れ（空回しの間）を「不足の増加」と数えないよう、数え始めと窓をやり直す。
    /// ブロック長の切り替えのほか、つなぎ方・先読みの差し替え（ブロック長は同じ）でも呼ぶ。後者では、伸ばす・縮める判断の
    /// 履歴（hist・since）は残す（窓をやり直さないと、差し替えの直後の窓で「不足の増加」がいつも真になり、
    /// 処理がブロック長の 80% を超えるブロックが 1 つあるだけで伸びてしまう）
    fn restart_window(&mut self) {
        self.last_under = u64::MAX;
        self.win_start = Instant::now();
        self.win_max = 0.0;
        self.win_over = 0;
    }

    /// 作り直しに失敗した（VRAM 不足など）。混んでいるときに作り直しを繰り返して負荷を上げないよう、
    /// 次に試すまで待つ（30 秒から倍々、最大 4 分）
    fn failed(&mut self, e: &str) {
        self.note = format!(
            "切り替えに失敗（{} 秒後まで試さない）: {e}",
            self.backoff.as_secs()
        );
        self.since = Instant::now();
        self.cooldown_until = Some(Instant::now() + self.backoff);
        self.backoff = (self.backoff * 2).min(Duration::from_secs(240));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2 秒の窓を 1 つ進める：n 回観測し、最後の 1 回の前に窓の開始を 3 秒前に戻して窓を閉じさせる
    fn window(a: &mut AutoBlock, el_ms: f64, n: usize, under: u64) -> Option<u32> {
        a.win_start = Instant::now();
        let mut r = None;
        for i in 0..n {
            if i + 1 == n {
                a.win_start = Instant::now() - Duration::from_secs(3);
            }
            r = a.observe(el_ms, under);
        }
        r
    }

    #[test]
    fn auto_block_extends_when_slow() {
        let mut a = AutoBlock::new(20, 10);
        // 90% を超えるブロックが 3 回以上 → 伸ばす
        assert_eq!(window(&mut a, 19.0, 5, 0), Some(40));
    }

    #[test]
    fn auto_block_ignores_underrun_when_fast() {
        let mut a = AutoBlock::new(20, 10);
        let _ = window(&mut a, 5.0, 3, 0);
        // 不足は増えたが処理は速い（ブロック長の 80% 未満）→ 伸ばさない
        assert_eq!(window(&mut a, 5.0, 3, 1000), None);
        // ふだんの処理（ブロック長の 80% 未満）で一瞬の不足があっても伸ばさない
        assert_eq!(window(&mut a, 13.0, 3, 1500), None);
        // 不足が増え、処理も 80% を超えている → 伸ばす
        assert_eq!(window(&mut a, 17.0, 1, 2000), Some(40));
    }

    #[test]
    fn auto_block_ignores_swap_gap_after_seam_change() {
        // つなぎ方・先読みの差し替え（ブロック長は同じ）：差し替えの途切れ（例として 2 万サンプル）のあとの窓に 16ms を超える
        // ブロックが 1 つあっても、窓をやり直していれば伸ばさない。やり直さないと伸びる
        let mut a = AutoBlock::new(20, 10);
        let _ = window(&mut a, 13.0, 3, 1000);
        a.restart_window();
        assert_eq!(window(&mut a, 17.0, 1, 21000), None);
        let mut b = AutoBlock::new(20, 10);
        let _ = window(&mut b, 13.0, 3, 1000);
        assert_eq!(window(&mut b, 17.0, 1, 21000), Some(40));
        // やり直したあとも、本当に遅ければ（90% 超えが 3 回）伸ばす
        assert_eq!(window(&mut a, 19.0, 3, 21000), Some(40));
    }

    #[test]
    fn auto_block_never_below_user_choice() {
        let a = AutoBlock::new(60, 10);
        assert_eq!(a.blocks, vec![60, 100]);
        // クロスフェード 30ms のとき、開始が 40ms なら 20ms は候補にしない
        let c = AutoBlock::new(40, 30);
        assert_eq!(c.blocks, vec![40, 60, 100]);
    }

    #[test]
    fn auto_block_backoff_after_failure() {
        let mut a = AutoBlock::new(20, 10);
        assert_eq!(window(&mut a, 19.0, 5, 0), Some(40));
        a.failed("VRAM 不足");
        // 失敗のあとは、遅くても待つ（作り直しを繰り返さない）
        assert_eq!(window(&mut a, 19.0, 5, 0), None);
        assert!(a.backoff >= Duration::from_secs(60));
        a.failed("また");
        assert!(a.backoff >= Duration::from_secs(120));
    }

    #[test]
    fn auto_block_shrinks_after_30s() {
        let mut a = AutoBlock::new(20, 10);
        a.switched(40);
        a.since = Instant::now() - Duration::from_secs(31);
        let mut r = None;
        for _ in 0..15 {
            r = window(&mut a, 5.0, 1, 0);
            if r.is_some() {
                break;
            }
        }
        assert_eq!(r, Some(20));
    }

    /// 縮めた直後にまた伸ばしたら、次に縮めるまでの待ちが倍になる（境目の負荷での行き来を抑える）
    #[test]
    fn auto_block_hysteresis() {
        let mut a = AutoBlock::new(20, 10);
        a.switched(40);
        a.since = Instant::now() - Duration::from_secs(31);
        let mut r = None;
        for _ in 0..15 {
            r = window(&mut a, 5.0, 1, 0);
            if r.is_some() {
                break;
            }
        }
        assert_eq!(r, Some(20));
        a.switched(20);
        // 直後にまた遅くなる → 伸ばす。縮めるまでの待ちは 60 秒に
        assert_eq!(window(&mut a, 19.0, 5, 0), Some(40));
        assert_eq!(a.shrink_wait, Duration::from_secs(60));
    }

    /// 40ms のブロックの処理時間が、縮めるしきい値（20ms の 70% に長さの差 20ms の 0.25 倍を足した 19ms）を下回れば 20ms に戻り、
    /// 上回っていれば戻らない
    #[test]
    fn auto_block_shrinks_below_threshold() {
        let mut a = AutoBlock::new(20, 10);
        a.switched(40);
        a.since = Instant::now() - Duration::from_secs(31);
        let mut r = None;
        for _ in 0..15 {
            r = window(&mut a, 18.0, 1, 0);
            if r.is_some() {
                break;
            }
        }
        assert_eq!(r, Some(20));
        // しきい値の 19ms を超えている（30ms）なら戻らない
        let mut b = AutoBlock::new(20, 10);
        b.switched(40);
        b.since = Instant::now() - Duration::from_secs(31);
        let mut r2 = None;
        for _ in 0..15 {
            r2 = window(&mut b, 30.0, 1, 0);
        }
        assert_eq!(r2, None);
    }

    #[test]
    fn stretch_keeps_ends_and_length() {
        let x: Vec<f32> = (0..960).map(|i| (i as f32 * 0.01).sin()).collect();
        let mut y = Vec::new();
        for n in [959, 960, 961] {
            stretch_into(&x, n, &mut y);
            assert_eq!(y.len(), n);
            assert!((y[0] - x[0]).abs() < 1e-6);
            assert!((y[n - 1] - x[959]).abs() < 1e-6);
            // 1 サンプルの増減では、どこでも元の波形から大きく外れない
            let max_err = y
                .iter()
                .enumerate()
                .map(|(i, v)| (v - x[(i * 959 / (n - 1)).min(959)]).abs())
                .fold(0f32, f32::max);
            assert!(max_err < 0.02, "n={n} err={max_err}");
        }
    }

    #[test]
    fn drift_comp_follows_level() {
        let mut d = DriftComp::new();
        d.learn_from = Instant::now() - Duration::from_secs(4);
        // 目標を 480 サンプルで覚えさせる
        d.learn.push(480);
        assert_eq!(d.decide(480, 96.0, 384.0, 480.0, 20), 0);
        assert_eq!(d.setpoint, Some(480.0));
        // 水位がずっと多い → いずれ縮める（覚え直す幅より内側）
        let mut r = 0;
        for _ in 0..200 {
            r = d.decide(800, 96.0, 384.0, 480.0, 20);
            if r != 0 {
                break;
            }
        }
        assert_eq!(r, -1);
        // 少ない → 伸ばす
        let mut d2 = DriftComp::new();
        d2.setpoint = Some(480.0);
        d2.ema = 480.0;
        let mut r2 = 0;
        for _ in 0..200 {
            r2 = d2.decide(100, 96.0, 384.0, 480.0, 20);
            if r2 != 0 {
                break;
            }
        }
        assert_eq!(r2, 1);
        // 一度遅れて目標が高く覚えられても、行き先（home）へ少しずつ戻る
        let mut d3 = DriftComp::new();
        d3.setpoint = Some(1920.0);
        d3.ema = 1920.0;
        for _ in 0..1000 {
            let lv = d3.ema as usize;
            let _ = d3.decide(lv, 96.0, 2000.0, 480.0, 20);
        }
        assert!(
            d3.setpoint.unwrap() < 1500.0,
            "目標が戻らない: {:?}",
            d3.setpoint
        );
        // 周期 10ms（480 サンプル）のデバイスの階段では覚え直さない
        let (_, relearn, _) = drift_limits(48000, 10_000, 10);
        assert!(relearn > 480.0 * 1.4);
    }
}

/// 出力→入力の折り返しで、クリックが戻ってくるまでの時間を測る。
struct LoopMeasure {
    status: Arc<Mutex<LiveStatus>>,
    started: Instant,
    injected: Option<Instant>,
    results: Vec<f64>,
}

impl LoopMeasure {
    fn new(status: Arc<Mutex<LiveStatus>>) -> Self {
        Self {
            status,
            started: Instant::now(),
            injected: None,
            results: Vec::new(),
        }
    }

    /// inbuf：今回の入力（16kHz）。read_at：この入力を取り出した時刻。out は入力をそのまま出す（バイパス）。
    fn on_block(&mut self, inbuf: &[f32], out: &mut [f32], read_at: Instant, _c: &LiveControls) {
        let b16 = inbuf.len();
        let bo = out.len();
        for (i, o) in out.iter_mut().enumerate() {
            *o = 0.0;
            let _ = i;
        }
        match self.injected {
            None => {
                // 1 秒待ってから、0.5 秒おきにクリックを入れる（最大 10 回）
                let wait = if self.results.is_empty() { 1000 } else { 500 };
                if self.started.elapsed().as_millis() > wait && self.results.len() < 10 {
                    for o in out.iter_mut().take(bo / 20) {
                        *o = 0.8;
                    }
                    self.injected = Some(Instant::now());
                    self.started = Instant::now();
                }
            }
            Some(t0) => {
                if let Some(idx) = inbuf.iter().position(|v| v.abs() > 0.2) {
                    // 入力の中での位置から、その音が届いた時刻を逆算する
                    let arrive =
                        read_at - std::time::Duration::from_secs_f64((b16 - idx) as f64 / 16000.0);
                    let ms = arrive.saturating_duration_since(t0).as_secs_f64() * 1e3;
                    self.results.push(ms);
                    self.injected = None;
                    self.started = Instant::now();
                    let mut s = self.status.lock().unwrap();
                    s.loop_ms = self.results.clone();
                } else if t0.elapsed().as_millis() > 1000 {
                    self.injected = None; // 戻ってこない（配線が違う）
                }
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct LiveStatus {
    pub running: bool,
    pub steps: u64,
    pub proc_ms_avg: f64,
    pub proc_ms_max: f64,
    pub hubert_ms: f64,
    pub rmvpe_ms: f64,
    pub index_ms: f64,
    pub synth_ms: f64,
    /// 推論が 1 ブロックの時間を超えた回数
    pub overruns: u64,
    pub underrun_samples: u64,
    pub dropped_in_samples: u64,
    /// 遅延の見積もり（ms）：入力バッファ＋ブロック＋クロスフェード＋SOLA＋先読み（tail_margin）＋推論＋予備の無音（出力のリングの水位）＋出力バッファ
    pub latency_est_ms: f64,
    pub in_level_db: f32,
    pub out_level_db: f32,
    pub in_low_latency: bool,
    pub out_low_latency: bool,
    pub in_period_ms: f64,
    pub out_period_ms: f64,
    /// 遅延の測定の結果（ms、折り返し 1 回ぶん）
    pub loop_ms: Vec<f64>,
    /// 遅れを溜めないために捨てたブロックの数（入力側・出力側）
    pub skipped_in_blocks: u64,
    pub skipped_out_blocks: u64,
    /// 今のブロック長と、自動調整で切り替えた回数・理由・作り直し中か
    pub block_ms: u32,
    /// 直近の 2 秒の最大の処理時間（自動調整の判断に使う値）
    pub proc_ms_max_2s: f64,
    pub block_switches: u64,
    pub auto_note: String,
    pub rebuilding: bool,
    /// 作り直しの理由がつなぎ方・先読みの切り替えか（false ならブロック長の自動調整）
    pub rebuild_seam: bool,
    /// 今のセッションのクロスフェード・SOLA の長さ（ms）
    pub crossfade_ms: u32,
    pub sola_ms: u32,
    /// 今のセッションの先読み（ms）
    pub tail_ms: u32,
    /// つなぎ方・先読みの切り替えに失敗したときの理由（空なら失敗なし）
    pub seam_note: String,
    /// 今のセッションの声（フォルダ名。最初の報告までは空）
    pub voice: String,
    /// 声の切り替えの作り直し中か
    pub rebuild_voice: bool,
    /// 声の切り替えに失敗したときの知らせ（失敗した声のフォルダ名と理由）。次に切り替えが成功すると消える
    pub voice_failed: Option<(String, String)>,
    /// 直近の声の切り替えの計測：要求を受けてから差し替えまで（ms）と、差し替えで変換が止まった時間（空回し・差し替え。ms）
    pub voice_switch_ms: Option<(f64, f64)>,
    /// モニター側の不足（サンプル、開始してから）
    pub monitor_underrun_samples: u64,
    /// 出力に NaN・inf が出て 0 に置き換えた数
    pub nonfinite: u64,
    /// 時計のずれを吸収するために 1 サンプル伸び縮みさせたブロックの数
    pub drift_adjusted: u64,
    /// ずれの補正の目標と、ならした水位（出力のリングのサンプル数。診断用）
    pub drift_setpoint: f64,
    pub drift_level: f64,
    /// 実際に読み込んだモデルが fp16 版か
    pub fp16_loaded: bool,
    /// 無音・素通しのため推論を止めたブロックの数（開始してから）と、直前のブロックを止めたか
    pub idle_blocks: u64,
    pub idle_now: bool,
    /// 処理時間を数えたブロック（推論したブロック。止めたブロックと温めるブロックは数えない）の数（開始してから）。
    /// 0 の間は処理時間の値がまだ無い（画面は「休み中」と出す）
    pub inferred_blocks: u64,
    /// 入力の AI ノイズ抑制の 1 ブロックあたりの処理時間（ms、直近の報告の間の平均。切っているときは 0）
    pub denoise_ms: f64,
    /// 入力の自動音量の今の倍率（直近のブロックの終わり。切っているときは 0）
    pub agc_gain: f32,
    /// 録音・再生のスレッドを MMCSS に登録できたか
    pub mmcss: bool,
    /// 入力が 2 秒以上届いていない（止めずに知らせる）
    pub input_stalled: bool,
    /// モニターのデバイスが落ちて閉じた（変換は続けている）
    pub monitor_lost: Option<String>,
    /// 開始にかかった時間（ms）：セッションの作成（モデルの読み込み）・空回し（CUDA Graph の記録）・デバイスを開く。診断用
    pub start_ms: [f64; 3],
    pub error: Option<String>,
}

/// 実行中に変えられる値
pub struct LiveControls {
    pub key_milli: AtomicU32,
    pub index_rate_milli: AtomicU32,
    pub out_gain: Arc<AtomicU32>,
    pub monitor_gain: Arc<AtomicU32>,
    pub bypass: AtomicBool,
    /// ノイズゲートのしきい値と、音量を寄せる度合い（f32 のビット）。実行中に変えられる
    pub gate_threshold: AtomicU32,
    pub rms_mix: AtomicU32,
    /// 入力の倍率（f32 のビット）
    pub input_gain: AtomicU32,
    /// つなぎ方の要求（上位 16 ビットがクロスフェード、下位 16 ビットが SOLA の ms）。
    /// 今のセッションと違えば、ブロック長の切り替えと同じく裏でセッションを作り直して差し替える
    pub seam: AtomicU32,
    /// 先読み（`tail_margin`、10ms のフレーム数）の要求。つなぎ方と同じく、今のセッションと違えば裏で作り直して差し替える
    pub tail_margin: AtomicU32,
    /// 声の切り替えの要求。声のフォルダが今のセッションと違えば、裏で新しい声のセッションを作って差し替える。
    /// 変換のスレッドは try_lock で見る（画面が持っていたら次のブロックで見る）
    pub voice_req: Mutex<Option<VoiceSwitch>>,
    /// 無音の間・素通しの間は推論を止める（StreamParams の idle_skip）。実行中に切り替えられる
    pub idle_skip: AtomicBool,
    /// 入力の AI ノイズ抑制（RNNoise、nnnoiseless）。実行中に切り替えられる
    pub denoise: AtomicBool,
    /// 入力の自動音量と、その上限の倍率（f32 のビット）。どちらも実行中に切り替えられる
    pub agc: AtomicBool,
    pub agc_max_gain: AtomicU32,
}

/// 変換中の声の切り替えの要求：新しい声のフォルダと、その声で使う値（声ごとの設定）。値は差し替えた時点で効く
#[derive(Clone, Debug, PartialEq)]
pub struct VoiceSwitch {
    pub voice_dir: PathBuf,
    pub key: f32,
    pub index_rate: f32,
    pub protect: f32,
    pub gate_threshold: f32,
    pub rms_mix: f32,
    pub input_gain: f32,
}

fn pack_seam(crossfade_ms: u32, sola_ms: u32) -> u32 {
    (crossfade_ms << 16) | (sola_ms & 0xffff)
}

/// 作り直しの要求（つなぎ方・先読み）が、今のセッションとどこが違うかの説明（失敗の知らせに使う）
fn rebuild_what(want: (u32, u32), have: (u32, u32)) -> &'static str {
    match (want.0 != have.0, want.1 != have.1) {
        (true, true) => "つなぎ方と先読み",
        (false, true) => "先読み",
        _ => "つなぎ方",
    }
}

impl LiveControls {
    fn new(cfg: &LiveConfig) -> Self {
        let p = &cfg.params;
        Self {
            key_milli: AtomicU32::new(((p.key * 1000.0) as i32) as u32),
            index_rate_milli: AtomicU32::new((p.index_rate * 1000.0) as u32),
            out_gain: Arc::new(AtomicU32::new(cfg.out_gain.to_bits())),
            monitor_gain: Arc::new(AtomicU32::new(cfg.monitor_gain.to_bits())),
            bypass: AtomicBool::new(cfg.bypass),
            gate_threshold: AtomicU32::new(p.gate_threshold.to_bits()),
            rms_mix: AtomicU32::new(p.rms_mix.to_bits()),
            input_gain: AtomicU32::new(p.input_gain.to_bits()),
            seam: AtomicU32::new(pack_seam(p.crossfade_ms, p.sola_ms)),
            tail_margin: AtomicU32::new(p.tail_margin as u32),
            voice_req: Mutex::new(None),
            idle_skip: AtomicBool::new(p.idle_skip),
            denoise: AtomicBool::new(cfg.denoise),
            agc: AtomicBool::new(cfg.agc),
            agc_max_gain: AtomicU32::new(cfg.agc_max_gain.to_bits()),
        }
    }
    /// 声を切り替える（反映は裏でのセッションの作成と差し替えのあと。差し替えまでは今の声で変換を続ける）
    pub fn request_voice(&self, v: VoiceSwitch) {
        *self.voice_req.lock().unwrap_or_else(|e| e.into_inner()) = Some(v);
    }
    /// 先読み（10ms のフレーム数）を変える。反映はつなぎ方と同じく、セッションの作り直しのあと
    pub fn set_tail_margin(&self, frames: u32) {
        self.tail_margin.store(frames, Ordering::Relaxed);
    }
    /// つなぎ方（クロスフェード・SOLA の長さ）を変える。反映はセッションの作り直しのあと（数秒かかる）
    pub fn set_seam(&self, crossfade_ms: u32, sola_ms: u32) {
        self.seam
            .store(pack_seam(crossfade_ms, sola_ms), Ordering::Relaxed);
    }
    pub fn set_input_gain(&self, g: f32) {
        self.input_gain.store(g.to_bits(), Ordering::Relaxed);
    }
    pub fn set_gate(&self, threshold: f32, rms_mix: f32) {
        self.gate_threshold
            .store(threshold.to_bits(), Ordering::Relaxed);
        self.rms_mix.store(rms_mix.to_bits(), Ordering::Relaxed);
    }
    pub fn set_key(&self, key: f32) {
        self.key_milli
            .store(((key * 1000.0) as i32) as u32, Ordering::Relaxed);
    }
    pub fn set_index_rate(&self, r: f32) {
        self.index_rate_milli
            .store((r * 1000.0) as u32, Ordering::Relaxed);
    }
}

pub struct Live {
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    pub status: Arc<Mutex<LiveStatus>>,
    pub controls: Arc<LiveControls>,
}

fn db(rms: f32) -> f32 {
    20.0 * (rms.max(1e-6)).log10()
}

impl Live {
    pub fn start(env: Environment, cfg: LiveConfig) -> Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let status = Arc::new(Mutex::new(LiveStatus::default()));
        let controls = Arc::new(LiveControls::new(&cfg));
        let (stop2, status2, controls2) = (stop.clone(), status.clone(), controls.clone());
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<()>>();
        let worker = std::thread::Builder::new()
            .name("rustrvc-worker".into())
            .spawn(move || {
                // panic でも画面にエラーが届くように包む（音声スレッドは AudioThread の Drop で止まる）
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    worker_main(env, cfg, stop2, status2.clone(), controls2, &ready_tx)
                }));
                let msg = match r {
                    Ok(Ok(())) => None,
                    Ok(Err(e)) => Some(format!("{e:#}")),
                    Err(p) => Some(format!(
                        "変換のスレッドが異常終了: {}",
                        p.downcast_ref::<String>()
                            .cloned()
                            .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                            .unwrap_or_default()
                    )),
                };
                if let Some(msg) = msg {
                    let _ = ready_tx.send(Err(anyhow!(msg.clone())));
                    let mut s = status2.lock().unwrap();
                    s.running = false;
                    s.error = Some(msg);
                }
            })?;
        // モデルの読み込みと音声デバイスの初期化が終わるまで待つ
        match ready_rx.recv_timeout(Duration::from_secs(120)) {
            Ok(Ok(())) => Ok(Self {
                stop,
                worker: Some(worker),
                status,
                controls,
            }),
            Ok(Err(e)) => {
                let _ = worker.join();
                Err(e)
            }
            Err(_) => {
                // あとから読み込みが終わっても動き出さないよう、止める合図を出しておく
                stop.store(true, Ordering::SeqCst);
                Err(anyhow!("起動が 120 秒以内に終わらない"))
            }
        }
    }

    pub fn stop(mut self) {
        self.shutdown();
    }

    fn shutdown(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }

    pub fn snapshot(&self) -> LiveStatus {
        // ロックが壊れていても（変換のスレッドが panic した）、中身は読める
        self.status
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// 変換のスレッドが終わっているか
    pub fn is_finished(&self) -> bool {
        self.worker.as_ref().is_none_or(|w| w.is_finished())
    }
}

impl Drop for Live {
    /// stop を呼ばずに捨てられても（起動中に画面を閉じた、エラーで抜けたなど）、変換のスレッドを止めてデバイスと GPU を放す
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn worker_main(
    env: Environment,
    cfg: LiveConfig,
    stop: Arc<AtomicBool>,
    status: Arc<Mutex<LiveStatus>>,
    controls: Arc<LiveControls>,
    ready: &std::sync::mpsc::Sender<Result<()>>,
) -> Result<()> {
    let t_build = Instant::now();
    // 診断用：RUSTRVC_TRACE=1 のとき、ブロックごとの処理時間と作り直しの各段の時刻を標準エラーに書く（起点は変換のスレッドの開始）
    let trace = std::env::var("RUSTRVC_TRACE").as_deref() == Ok("1");
    let t0 = t_build;
    let tr = |s: String| eprintln!("TRACE {:.1} {s}", t0.elapsed().as_secs_f64() * 1e3);
    let mut st = build_stream(&env, &cfg, cfg.params.clone())?;
    let build_ms = t_build.elapsed().as_secs_f64() * 1e3;
    let t_warm = Instant::now();
    warm_up(&mut st)?;
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1e3;
    // 変換のスレッドは MMCSS に登録しない。GPU の計算を待つ間も CPU を回して待つスレッドの優先度を上げると、
    // 普通の優先度の画面のスレッドが状態のロックを持ったまま止まり、変換のスレッドがそれを待つ（優先度の逆転）おそれがあり、
    // ほかのアプリの邪魔にもなり得るため。MMCSS に登録するのは、ほとんど待っている録音・再生のスレッドだけにする
    let mm = crate::audio::MmcssGuard::none();
    let mut b16 = st.block_len16();
    let mut bo = st.block_len_out();
    let mut tgt_sr = st.tgt_sr() as usize;
    let mut out = Vec::with_capacity(bo);
    // 今のセッションの声（変換中の声の切り替えで変わる。作り直しはどれもこの声で作る）と、声の切り替えの作り直しの要求・
    // 失敗した要求（同じ要求で作り直しを繰り返さない）・失敗の知らせ・要求を受けた時刻・直近の計測
    let mut cur_voice = cfg.voice_dir.clone();
    let mut rebuild_voice: Option<(VoiceSwitch, Instant)> = None;
    let mut voice_failed: Option<VoiceSwitch> = None;
    let mut voice_failed_note: Option<(String, String)> = None;
    let mut voice_switch_ms: Option<(f64, f64)> = None;
    let voice_name = |d: &std::path::Path| {
        d.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    };
    let mut auto = AutoBlock::new(cfg.params.block_ms, cfg.params.crossfade_ms);
    let mut rebuilding: Option<std::sync::mpsc::Receiver<Result<Stream>>> = None;
    // 作り直し中の理由がつなぎ方の切り替えか。失敗したつなぎ方の要求（同じ要求で作り直しを繰り返さない）と、その理由
    // 要求は（つなぎ方, 先読み）の組
    let mut rebuild_seam: Option<(u32, u32)> = None;
    let mut seam_failed: Option<(u32, u32)> = None;
    let mut seam_note = String::new();
    let mut drift = DriftComp::new();
    let mut mdrift = DriftComp::new();
    let mut tmp_out: Vec<f32> = Vec::with_capacity(48000);
    let mut tmp_adj: Vec<f32> = Vec::with_capacity(48000);
    // 入力の AI ノイズ抑制（変換・ゲート・入力の倍率の前に掛ける）と、その処理時間の合計
    let mut denoiser = crate::denoise::Denoiser::new();
    // 入力の自動音量（ノイズ抑制の後、入力の音量・ハイパス・ノイズゲートの前。オンの間は入力の音量を置き換える）
    let mut agc = crate::agc::Agc::new();
    let (mut den_sum, mut den_n) = (0.0f64, 0u64);
    // 推論したブロックの処理時間のならし（推論を止めたブロックの出力を入れる時刻をそろえるのに使う。初期値は 12ms で、推論のたびに実際の値へ近づく）
    let mut idle_wait_ms = 12.0f64;

    let io = Arc::new(IoStats::default());
    let mon_io = Arc::new(IoStats::default());
    let (out_sr, _) = mix_format(cfg.output_id.as_deref(), false).context("出力のデバイス")?;
    let mon_sr = match &cfg.monitor_id {
        Some(id) => mix_format(Some(id), false).context("モニターのデバイス")?.0,
        None => out_sr,
    };
    let (in_prod, mut in_cons) = rtrb::RingBuffer::<f32>::new(16000);
    let (mut out_prod, out_cons) = rtrb::RingBuffer::<f32>::new(out_sr);
    let (mut mon_prod, mon_cons) = rtrb::RingBuffer::<f32>::new(mon_sr);
    let mut out_rs = Resampler::new(tgt_sr, out_sr, 32);
    let mut mon_rs = Resampler::new(tgt_sr, mon_sr, 32);
    let render = spawn_render(
        cfg.output_id.clone(),
        cfg.low_latency,
        cfg.out_target_periods,
        out_cons,
        controls.out_gain.clone(),
        io.clone(),
    );
    let monitor = cfg.monitor_id.clone().map(|id| {
        spawn_render(
            Some(id),
            cfg.low_latency,
            cfg.out_target_periods,
            mon_cons,
            controls.monitor_gain.clone(),
            mon_io.clone(),
        )
    });
    let mut capture = spawn_capture(
        cfg.input_id.clone(),
        16000,
        cfg.low_latency,
        in_prod,
        io.clone(),
    );
    let mut render = render;
    let mut monitor = monitor;
    // デバイスを開けたかを確かめる：入力は最初の音が届くか、出力・モニターは再生のスレッドが開き終えたか（周期が書かれる）。
    // Bluetooth のマイクなど立ち上がりの遅い機器があるので、最大 5 秒待つ。開けなければスレッドがエラーで終わっている
    let opened = |s: &IoStats| s.out_period_us.load(Ordering::Relaxed) > 0;
    let t_open = Instant::now();
    loop {
        if let Some(e) = capture.take_error() {
            return Err(anyhow!("入力デバイスを開けない: {e}"));
        }
        if let Some(e) = render.take_error() {
            return Err(anyhow!("出力デバイスを開けない: {e}"));
        }
        if let Some(e) = monitor.as_mut().and_then(|m| m.take_error()) {
            return Err(anyhow!("モニターのデバイスを開けない: {e}"));
        }
        // 入力は、録音のスレッドがデバイスを開き終えたこと（周期が書かれる）で判断する。音が無い間データを出さない機器でも開始できるように。
        // 実際に音が来ないときは、実行中の「2 秒以上音が届いていない」の知らせで分かる
        let in_opened = io.in_period_us.load(Ordering::Relaxed) > 0 || in_cons.slots() > 0;
        let ready = in_opened && opened(&io) && (monitor.is_none() || opened(&mon_io));
        if ready {
            break;
        }
        if t_open.elapsed() > Duration::from_secs(5) {
            if !in_opened {
                return Err(anyhow!("入力デバイスが 5 秒以内に開かない"));
            }
            return Err(anyhow!("出力のデバイスが 5 秒以内に開かない"));
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    {
        let mut s = status.lock().unwrap();
        s.running = true;
        s.error = None;
        s.fp16_loaded = st.fp16_loaded();
        let _ = mm.ok();
        s.mmcss = io.in_mmcss.load(Ordering::Relaxed) && io.out_mmcss.load(Ordering::Relaxed);
        s.start_ms = [build_ms, warm_ms, t_open.elapsed().as_secs_f64() * 1e3];
    }
    let _ = ready.send(Ok(()));

    let mut inbuf = vec![0.0f32; b16];
    let mut block_ms = st.params().block_ms as f64;
    let mut measure = if cfg.measure_loop {
        Some(LoopMeasure::new(status.clone()))
    } else {
        None
    };
    let (mut skipped_in, mut skipped_out) = (0u64, 0u64);
    let mut recorded: Vec<f32> = Vec::new();
    // 起動までに溜まった入力は捨てる
    while in_cons.pop().is_ok() {}
    let (mut sum, mut n, mut maxv, mut overruns, mut steps) = (0.0f64, 0u64, 0.0f64, 0u64, 0u64);
    // 処理時間を数えたブロックの数（開始してから。LiveStatus::inferred_blocks）
    let mut inferred = 0u64;
    // 直近 2 秒の最大の処理時間（自動調整のオン・オフによらず、いつも計る）
    let (mut w2_start, mut w2_max, mut last_2s_max) = (Instant::now(), 0.0f64, 0.0f64);
    let mut last_report = Instant::now();
    let mut last_input = Instant::now();
    let mut input_stalled = false;
    // 出力のリングの予備を入れ直す合図（最初と、チャンク長の切り替えや不足のあと）
    let mut need_refill = true;
    let mut last_under = io.underrun_out.load(Ordering::Relaxed);
    let mut last_mon_under = mon_io.underrun_out.load(Ordering::Relaxed);
    // 表示する不足は、最初のブロックを出した時点からの数（再生は録音より先に動き出すため）
    let mut under_base: Option<(u64, u64)> = None;
    while !stop.load(Ordering::Relaxed) {
        // チャンク長の切り替え：裏で作ったセッションができていれば差し替える
        if let Some(rx) = &rebuilding {
            let got = match rx.try_recv() {
                Ok(r) => Some(r),
                Err(std::sync::mpsc::TryRecvError::Empty) => None,
                // 作り直しのスレッドが panic などで終わった（送らずに落ちた）
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    Some(Err(anyhow!("作り直しのスレッドが異常終了")))
                }
            };
            if let Some(r) = got {
                rebuilding = None;
                let seam_req = rebuild_seam.take();
                let voice_req = rebuild_voice.take();
                // ブロック長を変えない作り直し（つなぎ方・先読み・声）。自動調整は数え直すだけにする
                let was_seam = seam_req.is_some() || voice_req.is_some();
                let old_block = st.params().block_ms;
                let old_req = (
                    pack_seam(st.params().crossfade_ms, st.params().sola_ms),
                    st.params().tail_margin as u32,
                );
                let mut fail: Option<String> = None;
                match r {
                    Ok(mut new_st) => {
                        // 記録はこのスレッドで行う（この間の入力は、あとで「溜まった分を捨てる」処理で捨てられる）。
                        // 失敗したら（VRAM 不足など）今のセッションのまま続ける
                        // RMVPE は形がブロック長によらないので、今のセッションから移して使い回す（VRAM を 2 重にしない）
                        new_st.adopt_rmvpe(&mut st);
                        // 声の切り替えでは HuBERT も作らずに移す（声によらない）
                        new_st.adopt_hubert(&mut st);
                        let tw = Instant::now();
                        if trace {
                            tr(format!(
                                "swap_begin under={}",
                                io.underrun_out.load(Ordering::Relaxed)
                            ));
                        }
                        match warm_up(&mut new_st) {
                            Ok(()) => {
                                let warm_ms = tw.elapsed().as_secs_f64() * 1e3;
                                new_st.take_state_from(&st);
                                let td = Instant::now();
                                drop(std::mem::replace(&mut st, new_st));
                                if trace {
                                    tr(format!(
                                        "swap_done warm_ms={warm_ms:.1} drop_old_ms={:.1} in_slots={} under={}",
                                        td.elapsed().as_secs_f64() * 1e3,
                                        in_cons.slots(),
                                        io.underrun_out.load(Ordering::Relaxed)
                                    ));
                                }
                                b16 = st.block_len16();
                                bo = st.block_len_out();
                                block_ms = st.params().block_ms as f64;
                                inbuf.resize(b16, 0.0);
                                if let Some((v, t_req)) = &voice_req {
                                    // 声を差し替えた：声ごとの値を今の値にする（画面も、状態の声が変わったのを見て同じ値に切り替える）
                                    cur_voice = v.voice_dir.clone();
                                    controls.set_key(v.key);
                                    controls.set_index_rate(v.index_rate);
                                    controls.set_gate(v.gate_threshold, v.rms_mix);
                                    controls.set_input_gain(v.input_gain);
                                    voice_failed = None;
                                    voice_failed_note = None;
                                    voice_switch_ms = Some((
                                        t_req.elapsed().as_secs_f64() * 1e3,
                                        tw.elapsed().as_secs_f64() * 1e3,
                                    ));
                                    // 合成器のレートが違う声なら、出力側のリサンプラーを作り直す（合成器のレートは声ごとに 32k・40k・48kHz などがあり得る）
                                    if st.tgt_sr() as usize != tgt_sr {
                                        tgt_sr = st.tgt_sr() as usize;
                                        out_rs = Resampler::new(tgt_sr, out_sr, 32);
                                        mon_rs = Resampler::new(tgt_sr, mon_sr, 32);
                                    }
                                    if trace {
                                        tr(format!(
                                            "voice_swap_done voice={} req_to_swap_ms={:.1}",
                                            voice_name(&cur_voice),
                                            voice_switch_ms.unwrap().0
                                        ));
                                    }
                                }
                                // 作り直しと空回しの間に溜まった入力を、1 ブロックに満たない最新の分だけ残して捨てる（開始のときと同じ考え方）。
                                // 下の「2 ブロック以上溜まったら捨てる」だけだと 1〜2 ブロック分が残り、続けて 2 ブロックを出すので、
                                // 出力のリングが 1 ブロック近く多いまま落ち着き、時計のずれの補正がそれを少しずつ戻し続けることになる。
                                // 切り替えの途切れの一部なので、捨てたブロックには数えない
                                while in_cons.slots() >= b16 {
                                    match in_cons.read_chunk(b16) {
                                        Ok(c) => c.commit_all(),
                                        Err(_) => break,
                                    }
                                }
                                if st.params().block_ms != old_block || !was_seam {
                                    auto.switched(st.params().block_ms);
                                } else {
                                    auto.restart_window();
                                }
                                if was_seam {
                                    seam_failed = None;
                                    seam_note.clear();
                                }
                                need_refill = true;
                                // 前のブロック長で測った最大を、新しいブロック長と比べないよう数え直す
                                w2_max = 0.0;
                                last_2s_max = 0.0;
                                w2_start = Instant::now();
                            }
                            Err(e) => {
                                new_st.return_rmvpe(&mut st);
                                new_st.return_hubert(&mut st);
                                fail = Some(format!("{e:#}"));
                            }
                        }
                    }
                    Err(e) => fail = Some(format!("{e:#}")),
                }
                // 失敗の扱い：つなぎ方・先読み・声の切り替えなら、その要求を覚えて繰り返さない（自動調整の待ちには数えない）
                if let Some(e) = fail {
                    if let Some((v, _)) = voice_req {
                        voice_failed_note = Some((voice_name(&v.voice_dir), e));
                        voice_failed = Some(v);
                    } else if let Some(req) = seam_req {
                        seam_failed = Some(req);
                        seam_note = format!(
                            "{}の切り替えに失敗したので、今のまま続けています: {e}",
                            rebuild_what(req, old_req)
                        );
                    } else {
                        auto.failed(&e);
                    }
                }
            }
        }
        // デバイスが抜けた・スレッドが終わったら止めて画面に出す
        if let Some(e) = capture.take_error() {
            return Err(anyhow!("入力が止まった: {e}"));
        }
        if let Some(e) = render.take_error() {
            return Err(anyhow!("出力が止まった: {e}"));
        }
        // モニター（自分で聞く用）が落ちても、メインの出力は続ける。モニターだけ閉じて画面に知らせる
        if let Some(e) = monitor.as_mut().and_then(|m| m.take_error()) {
            monitor = None;
            if let Ok(mut s) = status.lock() {
                s.monitor_lost = Some(format!(
                    "モニターの出力が止まったので閉じました（変換は続いています）: {e}"
                ));
            }
        }
        if in_cons.slots() < b16 {
            // 入力が 2 秒来ないときは止めずに、画面に知らせる（音が無い間イベントを出さない機器・一時的に止まる Bluetooth があるため）。
            // 本当に抜けたときは、録音のスレッドの WASAPI の呼び出しがエラーになって終わる（上の take_error で止める）
            if last_input.elapsed() > Duration::from_secs(2) && !input_stalled {
                input_stalled = true;
                if let Ok(mut s) = status.try_lock() {
                    s.input_stalled = true;
                }
            }
            std::thread::sleep(Duration::from_micros(500));
            continue;
        }
        if input_stalled {
            input_stalled = false;
            if let Ok(mut s) = status.try_lock() {
                s.input_stalled = false;
            }
        }
        last_input = Instant::now();
        // 入力が 2 ブロック以上溜まっていたら、古い分を捨てて最新に合わせる（滞留は出力の遅れとしてずっと残るため）
        while in_cons.slots() >= 2 * b16 {
            if let Ok(c) = in_cons.read_chunk(b16) {
                c.commit_all();
                skipped_in += 1;
            }
        }
        let chunk = in_cons.read_chunk(b16).map_err(|e| anyhow!("{e}"))?;
        let (a, b) = chunk.as_slices();
        inbuf[..a.len()].copy_from_slice(a);
        inbuf[a.len()..].copy_from_slice(b);
        chunk.commit_all();
        // 入力の AI ノイズ抑制（遅延の測定のときは掛けない。クリックを雑音として消さないため）
        let den_on = controls.denoise.load(Ordering::Relaxed) && measure.is_none();
        let td = Instant::now();
        denoiser.process(&mut inbuf, den_on);
        if den_on {
            den_sum += td.elapsed().as_secs_f64() * 1e3;
            den_n += 1;
        }

        st.set_key(controls.key_milli.load(Ordering::Relaxed) as i32 as f32 / 1000.0);
        st.set_index_rate(controls.index_rate_milli.load(Ordering::Relaxed) as f32 / 1000.0);
        st.set_gate(
            f32::from_bits(controls.gate_threshold.load(Ordering::Relaxed)),
            f32::from_bits(controls.rms_mix.load(Ordering::Relaxed)),
        );
        // 入力の自動音量（遅延の測定のときは掛けない。クリックの大きさを変えないため）。オンの間は、ストリームの入力の音量を 1 にする
        // （自動音量が目標の大きさにそろえるので、後から倍率を掛けるとリミッターの後で 1.0 を超え、ゲートの基準もずれるため）
        let fixed_gain = f32::from_bits(controls.input_gain.load(Ordering::Relaxed));
        let agc_on = controls.agc.load(Ordering::Relaxed) && measure.is_none();
        agc.set_max_gain(f32::from_bits(
            controls.agc_max_gain.load(Ordering::Relaxed),
        ));
        agc.process(&mut inbuf, agc_on, fixed_gain);
        st.set_input_gain(if agc_on { 1.0 } else { fixed_gain });
        // 遅延の測定（--measure-loop）では止めない（ふだんと同じ変換の負荷のもとで測るため。入力はほとんど無音なので、止めると負荷が変わる）
        let idle_skip = controls.idle_skip.load(Ordering::Relaxed) && measure.is_none();
        st.set_idle_skip(idle_skip);
        let bypass = controls.bypass.load(Ordering::Relaxed);
        let t = Instant::now();
        // 素通しの間は、推論を止めて入力の窓だけを進める（idle_skip のとき。遅延の測定のときは止めない）
        if bypass && idle_skip {
            st.step_idle(&inbuf, &mut out)?;
        } else {
            st.step(&inbuf, &mut out)?;
        }
        let idle_blk = st.idle();
        // 推論を止めたブロックは、出力をリングに入れる時刻を、推論したときと同じ（直近の推論の時間の後）にそろえる。
        // すぐ入れると、速いブロックと遅いブロックで出力のリングの水位が揺れ、時計のずれの補正が動き、
        // 小さな不足も出る。待つのは CPU を使わない sleep
        if idle_blk {
            if st.last.total == 0.0 {
                let wait = Duration::from_secs_f64((idle_wait_ms / 1e3).min(block_ms / 1e3 * 0.9));
                let el0 = t.elapsed();
                if wait > el0 {
                    std::thread::sleep(wait - el0);
                }
            }
        } else {
            idle_wait_ms = 0.9 * idle_wait_ms + 0.1 * t.elapsed().as_secs_f64() * 1e3;
        }
        if bypass {
            // 素通し：変換せずに入力をそのまま出す（16k → 出力レートは最近傍で引き伸ばす）
            for (i, o) in out.iter_mut().enumerate() {
                *o = inbuf[i * b16 / bo];
            }
        }
        let el = t.elapsed().as_secs_f64() * 1e3;
        if trace {
            let lt = &st.last;
            tr(format!(
                "blk el={el:.2} hub={:.2} rmv={:.2} idx={:.2} syn={:.2} under={} ring={} rebuilding={} bms={}",
                lt.hubert,
                lt.rmvpe,
                lt.index,
                lt.synth,
                io.underrun_out.load(Ordering::Relaxed),
                out_prod.buffer().capacity() - out_prod.slots(),
                rebuilding.is_some() as u8,
                st.params().block_ms
            ));
        }
        if let Some(m) = measure.as_mut() {
            m.on_block(&inbuf, &mut out, t, &controls);
        }
        if cfg.record_out.is_some() {
            recorded.extend_from_slice(&out);
        }
        // 予備の無音：最初・切り替えのあと・出力の不足が起きたあとに、リングの量が予備に満たなければ足す
        // （一度空になると予備が戻らず、小さな揺れでも不足し続けるため）
        let under_now = io.underrun_out.load(Ordering::Relaxed);
        if under_base.is_none() {
            under_base = Some((under_now, mon_io.underrun_out.load(Ordering::Relaxed)));
        }
        if need_refill || under_now > last_under {
            let target = cfg.prefill_ms as usize * out_sr / 1000;
            let level = out_prod.buffer().capacity() - out_prod.slots();
            for _ in level..target {
                let _ = out_prod.push(0.0);
            }
            drift.reset();
        }
        // モニターは主出力と別の時計なので、不足も別に見て入れ直す
        let mon_under_now = mon_io.underrun_out.load(Ordering::Relaxed);
        if monitor.is_some() && (need_refill || mon_under_now > last_mon_under) {
            let mtarget = cfg.prefill_ms as usize * mon_sr / 1000;
            let mlevel = mon_prod.buffer().capacity() - mon_prod.slots();
            for _ in mlevel..mtarget {
                let _ = mon_prod.push(0.0);
            }
            mdrift.reset();
        }
        need_refill = false;
        last_under = under_now;
        last_mon_under = mon_under_now;
        // 出力のリングの量が「予備＋1 ブロック＋余裕 10ms」を超えていたら、このブロックは捨てる（遅れを溜めない）。
        // ふだんは時計のずれを 1 サンプルずつ吸収するので、ここに来るのは大きな揺れのときだけ
        let blk_ms = st.params().block_ms as usize;
        let out_cap = out_prod.buffer().capacity();
        let level = out_cap - out_prod.slots();
        let max_level = (cfg.prefill_ms as usize + blk_ms + 10) * out_sr / 1000;
        if level > max_level {
            skipped_out += 1;
            drift.reset();
        } else {
            tmp_out.clear();
            out_rs.process(&out, &mut tmp_out);
            // 許す幅は 2ms（周期の揺れより大きく、聞こえる遅れより十分小さい）
            let (margin, relearn, home) = drift_limits(
                out_sr,
                io.out_period_us.load(Ordering::Relaxed),
                cfg.prefill_ms,
            );
            let adj = drift.decide(level, margin, relearn, home, blk_ms as u32);
            let n = (tmp_out.len() as i64 + adj as i64).max(1) as usize;
            stretch_into(&tmp_out, n, &mut tmp_adj);
            for &v in &tmp_adj {
                if out_prod.push(v).is_err() {
                    break;
                }
            }
        }
        if monitor.is_some() {
            let level = mon_prod.buffer().capacity() - mon_prod.slots();
            if level <= (cfg.prefill_ms as usize + blk_ms + 10) * mon_sr / 1000 {
                tmp_out.clear();
                mon_rs.process(&out, &mut tmp_out);
                let (margin, relearn, home) = drift_limits(
                    mon_sr,
                    mon_io.out_period_us.load(Ordering::Relaxed),
                    cfg.prefill_ms,
                );
                let adj = mdrift.decide(level, margin, relearn, home, blk_ms as u32);
                let n = (tmp_out.len() as i64 + adj as i64).max(1) as usize;
                stretch_into(&tmp_out, n, &mut tmp_adj);
                for &v in &tmp_adj {
                    if mon_prod.push(v).is_err() {
                        break;
                    }
                }
            } else {
                mdrift.reset();
            }
        }
        // 推論を止めたブロックは、自動調整に数えない（止めている間に「速い」と判定してブロックを縮めない）
        if cfg.auto_block && rebuilding.is_none() && !idle_blk {
            let under = io.underrun_out.load(Ordering::Relaxed);
            if let Some(next) = auto.observe(el, under) {
                if trace {
                    tr(format!(
                        "auto_extend_or_shrink next={next} note={}",
                        auto.note
                    ));
                }
                let mut p = st.params().clone();
                p.block_ms = next;
                p.key = controls.key_milli.load(Ordering::Relaxed) as i32 as f32 / 1000.0;
                p.index_rate = controls.index_rate_milli.load(Ordering::Relaxed) as f32 / 1000.0;
                p.gate_threshold = f32::from_bits(controls.gate_threshold.load(Ordering::Relaxed));
                p.rms_mix = f32::from_bits(controls.rms_mix.load(Ordering::Relaxed));
                p.input_gain = f32::from_bits(controls.input_gain.load(Ordering::Relaxed));
                let (tx, rx) = std::sync::mpsc::channel();
                let (env2, cfg2, vd) = (env.clone(), cfg.clone(), cur_voice.clone());
                let spawned = std::thread::Builder::new()
                    .name("rustrvc-rebuild".into())
                    .spawn(move || {
                        // RMVPE は作らず、切り替えのときに今のセッションから移す（adopt_rmvpe）
                        let _ = tx.send(Stream::new_without_rmvpe(
                            &env2,
                            &cfg2.base_dir,
                            &vd,
                            cfg2.device,
                            p,
                        ));
                    });
                match spawned {
                    Ok(_) => rebuilding = Some(rx),
                    Err(e) => auto.failed(&format!("スレッドを作れない: {e}")),
                }
            }
        }
        // つなぎ方の切り替え（画面の詳細設定）：要求が今のセッションと違えば、ブロック長の切り替えと同じく裏で作り直す。
        // ブロック長は今のまま。失敗した要求は、画面が別の値にするまで繰り返さない
        // 先読み（tail_margin）も同じ形で切り替える
        // 声の切り替え：要求の声が今のセッションと違えば、裏で新しい声のセッションを作る。HuBERT・RMVPE は作らず、
        // 差し替えのときに今のセッションから移す（2 重に載るのは合成器と index だけ）。ブロック長・つなぎ方・先読みは今のまま。
        // 失敗した要求は、画面が別の要求にするまで繰り返さない
        if rebuilding.is_none() {
            // 要求は差し替えた後も残っている（画面が消さない）ので、毎ブロック写さず、作り直すときだけ写す
            // （変換のスレッドで毎ブロック PathBuf を写してメモリを確保しないため）
            let req = controls.voice_req.try_lock().ok().and_then(|g| {
                g.as_ref()
                    .filter(|v| v.voice_dir != cur_voice && voice_failed.as_ref() != Some(*v))
                    .cloned()
            });
            if let Some(v) = req {
                let mut p = st.params().clone();
                p.key = v.key;
                p.index_rate = v.index_rate;
                p.protect = v.protect;
                p.gate_threshold = v.gate_threshold;
                p.rms_mix = v.rms_mix;
                p.input_gain = v.input_gain;
                let (tx, rx) = std::sync::mpsc::channel();
                let (env2, cfg2, vd) = (env.clone(), cfg.clone(), v.voice_dir.clone());
                if trace {
                    tr(format!("voice_rebuild_spawn voice={}", voice_name(&vd)));
                }
                let spawned = std::thread::Builder::new()
                    .name("rustrvc-rebuild".into())
                    .spawn(move || {
                        let tb = Instant::now();
                        let r =
                            Stream::new_for_voice_swap(&env2, &cfg2.base_dir, &vd, cfg2.device, p);
                        if trace {
                            eprintln!(
                                "TRACE {:.1} rebuild_thread_done build_ms={:.1} ok={}",
                                t0.elapsed().as_secs_f64() * 1e3,
                                tb.elapsed().as_secs_f64() * 1e3,
                                r.is_ok()
                            );
                        }
                        let _ = tx.send(r);
                    });
                match spawned {
                    Ok(_) => {
                        rebuilding = Some(rx);
                        rebuild_voice = Some((v, Instant::now()));
                    }
                    Err(e) => {
                        voice_failed_note =
                            Some((voice_name(&v.voice_dir), format!("スレッドを作れない: {e}")));
                        voice_failed = Some(v);
                    }
                }
            }
        }
        let want = (
            controls.seam.load(Ordering::Relaxed),
            controls.tail_margin.load(Ordering::Relaxed),
        );
        let have = (
            pack_seam(st.params().crossfade_ms, st.params().sola_ms),
            st.params().tail_margin as u32,
        );
        if rebuilding.is_none() && want != have && seam_failed != Some(want) {
            let mut p = st.params().clone();
            p.crossfade_ms = want.0 >> 16;
            p.sola_ms = want.0 & 0xffff;
            p.tail_margin = want.1 as usize;
            p.key = controls.key_milli.load(Ordering::Relaxed) as i32 as f32 / 1000.0;
            p.index_rate = controls.index_rate_milli.load(Ordering::Relaxed) as f32 / 1000.0;
            p.gate_threshold = f32::from_bits(controls.gate_threshold.load(Ordering::Relaxed));
            p.rms_mix = f32::from_bits(controls.rms_mix.load(Ordering::Relaxed));
            p.input_gain = f32::from_bits(controls.input_gain.load(Ordering::Relaxed));
            let (tx, rx) = std::sync::mpsc::channel();
            let (env2, cfg2, vd) = (env.clone(), cfg.clone(), cur_voice.clone());
            if trace {
                tr(format!("seam_rebuild_spawn want={want:?} have={have:?}"));
            }
            let spawned = std::thread::Builder::new()
                .name("rustrvc-rebuild".into())
                .spawn(move || {
                    let tb = Instant::now();
                    let r = Stream::new_without_rmvpe(&env2, &cfg2.base_dir, &vd, cfg2.device, p);
                    if trace {
                        eprintln!(
                            "TRACE {:.1} rebuild_thread_done build_ms={:.1} ok={}",
                            t0.elapsed().as_secs_f64() * 1e3,
                            tb.elapsed().as_secs_f64() * 1e3,
                            r.is_ok()
                        );
                    }
                    let _ = tx.send(r);
                });
            match spawned {
                Ok(_) => {
                    rebuilding = Some(rx);
                    rebuild_seam = Some(want);
                }
                Err(e) => {
                    seam_failed = Some(want);
                    seam_note = format!(
                        "{}の切り替えに失敗したので、今のまま続けています: スレッドを作れない: {e}",
                        rebuild_what(want, have)
                    );
                }
            }
        }
        steps += 1;
        // 処理時間の表示は、推論したブロックだけで数える
        if !idle_blk {
            sum += el;
            n += 1;
            inferred += 1;
            maxv = maxv.max(el);
            w2_max = w2_max.max(el);
            if el > block_ms {
                overruns += 1;
            }
        }
        if w2_start.elapsed() >= Duration::from_secs(2) {
            // 窓の間ずっと止めていたら、前の窓の最大を残す
            if w2_max > 0.0 {
                last_2s_max = w2_max;
            }
            w2_max = 0.0;
            w2_start = Instant::now();
        }
        // 状態の報告：画面のスレッドがロックを持っていたら待たずに次の回へ回す（変換のスレッドを止めないため）
        let report = if last_report.elapsed() >= Duration::from_millis(250) {
            match status.try_lock() {
                Ok(g) => Some(g),
                Err(std::sync::TryLockError::WouldBlock) => None,
                Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
            }
        } else {
            None
        };
        if let Some(mut s) = report {
            let lt = &st.last;
            let in_rms = (inbuf.iter().map(|v| v * v).sum::<f32>() / b16 as f32).sqrt();
            let out_rms = (out.iter().map(|v| v * v).sum::<f32>() / bo as f32).sqrt();
            // 報告の間ずっと推論を止めていたら、前の報告の値を残す（0 と出さない）
            let avg = if n > 0 { sum / n as f64 } else { s.proc_ms_avg };
            if n == 0 {
                maxv = s.proc_ms_max;
            }
            s.idle_blocks = st.idle_blocks;
            s.idle_now = idle_blk;
            s.inferred_blocks = inferred;
            s.denoise_ms = if den_n > 0 {
                den_sum / den_n as f64
            } else {
                0.0
            };
            s.agc_gain = agc.gain();
            den_sum = 0.0;
            den_n = 0;
            let in_buf_ms = io.in_period_us.load(Ordering::Relaxed) as f64 / 1000.0;
            let out_buf_ms = io.out_target_us.load(Ordering::Relaxed) as f64 / 1000.0;
            s.in_low_latency = io.in_low_latency.load(Ordering::Relaxed);
            s.out_low_latency = io.out_low_latency.load(Ordering::Relaxed);
            s.in_period_ms = in_buf_ms;
            s.out_period_ms = io.out_period_us.load(Ordering::Relaxed) as f64 / 1000.0;
            s.steps = steps;
            s.proc_ms_avg = avg;
            s.proc_ms_max = maxv;
            // 最初の 2 秒は、まだ窓が閉じていないので今の窓の最大を出す
            s.proc_ms_max_2s = if last_2s_max > 0.0 {
                last_2s_max
            } else {
                w2_max
            };
            if !idle_blk {
                s.hubert_ms = lt.hubert;
                s.rmvpe_ms = lt.rmvpe;
                s.index_ms = lt.index;
                s.synth_ms = lt.synth;
            }
            s.overruns = overruns;
            let (ub, mb) = under_base.unwrap_or((0, 0));
            s.underrun_samples = io.underrun_out.load(Ordering::Relaxed).saturating_sub(ub);
            s.monitor_underrun_samples = mon_io
                .underrun_out
                .load(Ordering::Relaxed)
                .saturating_sub(mb);
            s.nonfinite = st.nonfinite();
            s.drift_adjusted = drift.adjusted;
            s.drift_setpoint = drift.setpoint.unwrap_or(0.0);
            s.drift_level = drift.ema;
            s.dropped_in_samples = io.dropped_in.load(Ordering::Relaxed);
            // 出力のリングに溜まっている量は、予備の設定値ではなく実際の水位（ならした値）を使う
            let ring_ms = if drift.setpoint.is_some() {
                drift.ema * 1000.0 / out_sr as f64
            } else {
                cfg.prefill_ms as f64
            };
            // ブロック＋クロスフェード＋SOLA＋先読み（algorithmic_latency_ms）
            s.latency_est_ms =
                in_buf_ms + st.algorithmic_latency_ms() as f64 + avg + ring_ms + out_buf_ms;
            // 入力の AI ノイズ抑制の遅延（RNNoise の 1 フレーム＋上げ下げのフィルター、約 12ms）
            if den_on {
                s.latency_est_ms += denoiser.latency_ms();
            }
            s.in_level_db = db(in_rms);
            s.out_level_db = db(out_rms);
            s.skipped_in_blocks = skipped_in;
            s.skipped_out_blocks = skipped_out;
            s.block_ms = st.params().block_ms;
            s.block_switches = auto.switches;
            s.auto_note = auto.note.clone();
            s.rebuilding = rebuilding.is_some();
            s.rebuild_seam = rebuild_seam.is_some();
            s.crossfade_ms = st.params().crossfade_ms;
            s.sola_ms = st.params().sola_ms;
            s.tail_ms = st.params().tail_margin as u32 * 10;
            s.seam_note = seam_note.clone();
            s.voice = voice_name(&cur_voice);
            s.rebuild_voice = rebuild_voice.is_some();
            s.voice_failed = voice_failed_note.clone();
            s.voice_switch_ms = voice_switch_ms;
            drop(s);
            sum = 0.0;
            n = 0;
            maxv = 0.0;
            last_report = Instant::now();
        }
    }
    capture.stop()?;
    render.stop()?;
    if let Some(m) = monitor {
        m.stop()?;
    }
    if let Some(p) = &cfg.record_out {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: tgt_sr as u32,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut w = hound::WavWriter::create(p, spec)?;
        for &s in &recorded {
            w.write_sample(s)?;
        }
        w.finalize()?;
    }
    status.lock().unwrap().running = false;
    Ok(())
}
