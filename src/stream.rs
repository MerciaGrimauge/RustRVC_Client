//! リアルタイム変換の本体（音声 I/O とは独立。16kHz のブロックを入れると、出力のブロックが返る）。
//!
//! 窓 = 文脈（extra）＋クロスフェード（C）＋SOLA の探索幅（S）＋ブロック（B）。
//! 毎ブロック、窓の全体で HuBERT と RMVPE を回し、index は末尾の新しいフレームだけ探す（古いフレームは前の結果を使い回す）。
//! 合成器は末尾の C+S+B だけを出し、SOLA でずれを合わせてクロスフェードする。
//! モデルはどれも形を固定したセッション（CUDA Graph）で動かす。

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use ort::environment::Environment;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

use crate::dsp::{Highpass, RMVPE_BINS, f0_to_coarse, rmvpe_decode};
use crate::graph::{Elem, Graph, InputSpec, ThreadedGraph};
use crate::models::{Device, FEAT_DIM, VoiceConfig};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Xfade {
    /// sin²/cos²（振幅が一定）
    Amplitude,
    /// sin/cos（エネルギーが一定）
    Power,
    /// 低域（2kHz 未満）は sin²/cos²、高域は sin/cos
    Split,
}

/// 窓付き sinc のローパス（fc は正規化周波数 = 周波数 / サンプルレート、taps は奇数）
fn lowpass_taps(fc: f32, taps: usize) -> Vec<f32> {
    let m = (taps - 1) as f32 / 2.0;
    let mut h: Vec<f32> = (0..taps)
        .map(|i| {
            let x = i as f32 - m;
            let s = if x == 0.0 {
                2.0 * fc
            } else {
                (2.0 * std::f32::consts::PI * fc * x).sin() / (std::f32::consts::PI * x)
            };
            let w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (taps - 1) as f32).cos();
            s * w
        })
        .collect();
    let sum: f32 = h.iter().sum();
    h.iter_mut().for_each(|v| *v /= sum);
    h
}

/// 位相のずれない（中心を合わせた）FIR。端は 0 で埋める
fn lowpass(x: &[f32], h: &[f32], out: &mut [f32]) {
    let m = h.len() / 2;
    for (i, o) in out.iter_mut().enumerate().take(x.len()) {
        let mut acc = 0.0;
        for (k, &hk) in h.iter().enumerate() {
            let j = i as isize + k as isize - m as isize;
            if j >= 0 && (j as usize) < x.len() {
                acc += hk * x[j as usize];
            }
        }
        *o = acc;
    }
}

#[derive(Clone, Debug)]
pub struct StreamParams {
    /// 1 ブロックの長さ（ms、20 の倍数）
    pub block_ms: u32,
    /// クロスフェードの長さ（ms、10 の倍数）
    pub crossfade_ms: u32,
    /// SOLA の探索幅（ms、10 の倍数）
    pub sola_ms: u32,
    /// 文脈の長さ（ms、20 の倍数）
    pub extra_ms: u32,
    /// デコーダーに渡す左の文脈（10ms のフレーム数、1 以上）
    pub dec_ctx: i64,
    /// RMVPE に渡す窓の長さ（10ms のフレーム数、32 の倍数）
    pub rmvpe_frames: usize,
    /// サイン波の位相をブロックをまたいでつなぐ
    pub phase_sync: bool,
    /// HuBERT と RMVPE を別スレッドで同時に動かす
    pub parallel: bool,
    /// fp16 版のモデル（*.fp16.onnx）があれば使う
    pub fp16: bool,
    /// 合成した末尾のうち捨てるフレーム数（10ms 単位）。窓の右端は「この先の音」を知らずに合成されるため。遅延がこの分増える
    pub tail_margin: usize,
    /// クロスフェードの窓の形
    pub xfade: Xfade,
    /// 合成器の乱数を時刻に結びつける（同じ時刻にはどのブロックでも同じ乱数を渡す）
    pub noise_sync: bool,
    pub key: f32,
    pub index_rate: f32,
    pub protect: f32,
    /// ノイズゲート：入力の直近 100ms の RMS（振幅）がこれ未満なら出力を無音にする。0 で切る
    pub gate_threshold: f32,
    /// 出力の音量を入力の音量に寄せる度合いの逆（RVC WebUI の rms_mix_rate と同じ向き）。1 で寄せない、0 で入力の音量の起伏に揃える
    pub rms_mix: f32,
    /// 入力の倍率（変換とノイズゲートの前に掛ける。1〜5）
    pub input_gain: f32,
    /// 無音の間は推論を止める：ノイズゲートが閉じて出力の倍率が 0 になったブロックからは、HuBERT・RMVPE・index・
    /// 合成器を回さずに無音を出す。入力の窓・F0・位相は更新し続け、ゲートが開いたブロックから推論を再開する。false で常に推論する
    pub idle_skip: bool,
}

impl Default for StreamParams {
    fn default() -> Self {
        // 初期値。チャンクは 20ms（遅延と GPU の負荷の釣り合い）。文脈（extra_ms）と RMVPE の窓は、
        // 長いほど F0 と特徴が安定するが 1 ブロックの処理時間が増えるので、20ms のブロックに収まる長さにする
        Self {
            block_ms: 20,
            crossfade_ms: 10,
            sola_ms: 10,
            extra_ms: 2000,
            dec_ctx: 8,
            rmvpe_frames: 64,
            phase_sync: true,
            parallel: true,
            fp16: true,
            tail_margin: 0,
            // sin²/cos²（振幅が一定）は、前後の相関が低い高域が中央で下がる（最大 −3dB）。等パワーは、相関が高い低域が
            // 中央で上がる。split は低域を sin²/cos²、高域を sin/cos にするので、どちらの帯域も平らに近い
            xfade: Xfade::Split,
            noise_sync: false,
            key: 0.0,
            index_rate: 0.75,
            protect: 0.33,
            // ノイズゲートのしきい値（RMS の振幅）と、出力の音量を入力の音量に半分寄せる値
            gate_threshold: 0.016,
            rms_mix: 0.5,
            // 入力の倍率の既定（画面で選べる範囲は 1〜5 倍）
            input_gain: 2.0,
            idle_skip: true,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct StepTimes {
    pub hubert: f64,
    pub rmvpe: f64,
    pub index: f64,
    pub synth: f64,
    pub total: f64,
    pub sola_offset: usize,
}

pub struct Stream {
    p: StreamParams,
    hp: Highpass,
    win: Vec<f32>,
    blended: Vec<f32>,
    /// 窓の各 10ms フレームの F0（前のブロックの値を左に詰めて使い回し、末尾だけ RMVPE で更新する）
    f0: Vec<f32>,
    hframes: usize,
    t_len: usize,
    fresh: usize,
    out_frames: usize,
    dec_ctx: usize,
    upp: usize,
    tgt_sr: usize,
    /// None は、声の切り替えで作ったばかりで、まだ前の Stream から移していないとき（`adopt_hubert`）
    hubert: Option<Graph>,
    /// None は、チャンク長の切り替えで作ったばかりで、まだ前の Stream から移していないとき（`adopt_rmvpe`）
    rmvpe: Option<ThreadedGraph>,
    index: Option<Graph>,
    synth: Graph,
    sola_buf: Vec<f32>,
    fade_in: Vec<f32>,
    fade_out: Vec<f32>,
    rng: rand::rngs::StdRng,
    /// 帯域を分けるクロスフェード（Xfade::Split）用のローパスと作業領域
    xf_lp: Vec<f32>,
    xf_lf_new: Vec<f32>,
    xf_lf_old: Vec<f32>,
    /// 時刻に結びつけた乱数（noise_sync）：窓の各フレームの潜在の乱数（フレームが先、192 個ずつ）と、音源のノイズ（upp 個ずつ）
    rnd_frames: Vec<f32>,
    noise_frames: Vec<f32>,
    f0_tmp: Vec<f32>,
    phase_base: f64,
    pub last: StepTimes,
    warming: bool,
    /// 出力に出た NaN・inf の数（0 に置き換えた）
    pub nonfinite: u64,
    /// ノイズゲートと音量の調整：前のブロックの終わりの倍率（ブロックの中で直線でつなぐ）、ゲートを開けたままにする残りのブロック数、ならした音量の倍率
    post_gain: f32,
    gate_hold: u32,
    vol_smooth: f32,
    fp16_loaded: bool,
    /// 無音の間に推論を止めた状態（idle_skip）：直前のブロックを止めたか、止めた間に推論していない特徴量のフレーム数
    /// （再開のときに HuBERT の値をそのまま入れる）、F0 を更新していないか、次のブロックで SOLA・クロスフェードを省くか
    idle: bool,
    stale_frames: usize,
    stale_f0: bool,
    resume: bool,
    /// 推論を止めたブロックの数（開始してから）
    pub idle_blocks: u64,
    /// 続けて推論を止めたブロックの数と、止めている間に GPU を温めておくために推論する間隔（ms。0 で温めない）
    idle_run: u32,
    keepalive_ms: u32,
    /// ピークの抑え（apply_gain_limited）の作業領域。毎ブロック確保しないよう使い回す
    gain_lim: Vec<f32>,
    gain_mf: Vec<f32>,
    /// 診断用の RUSTRVC_TRACE=1 か（作るときに 1 回だけ読む。話し始めのたびに環境変数を読まない）
    trace_onset: bool,
}

/// 止めている間に推論する間隔の既定（ms）。環境変数 RUSTRVC_IDLE_KEEPALIVE_MS で変えられる。
/// 長く止めると GPU が省電力の状態に下がり、温めない（0）と再開の最初のブロックが大きく遅れる。
/// 間隔が長い（数百 ms）と、止めている間に GPU が下がり続け、温めるブロック自体が遅くなって途切れる。
/// 40ms ごと（20ms のブロックで 1 つおき）なら途切れがほぼ出ないので、既定は 40ms（止めるのは半分）
const IDLE_KEEPALIVE_MS: u32 = 40;

fn ms16(ms: u32) -> usize {
    ms as usize * 16
}

/// `<dir>/<stem>.onnx` か、fp16 を使う設定で `<stem>.fp16.onnx` があればそちら
fn pick_model(dir: &Path, stem: &str, fp16: bool) -> std::path::PathBuf {
    let f = dir.join(format!("{stem}.fp16.onnx"));
    if fp16 && f.exists() {
        f
    } else {
        dir.join(format!("{stem}.onnx"))
    }
}

impl Stream {
    pub fn new(
        env: &Environment,
        base_dir: &Path,
        voice_dir: &Path,
        device: Device,
        p: StreamParams,
    ) -> Result<Self> {
        Self::build(env, base_dir, voice_dir, device, p, true, true)
    }

    /// チャンク長の切り替え用：RMVPE のセッションを作らない（形はブロック長によらないので、`adopt_rmvpe` で今の Stream から移す）。
    /// 作り直しの間に RMVPE の分の VRAM が 2 重にならない
    pub fn new_without_rmvpe(
        env: &Environment,
        base_dir: &Path,
        voice_dir: &Path,
        device: Device,
        p: StreamParams,
    ) -> Result<Self> {
        Self::build(env, base_dir, voice_dir, device, p, false, true)
    }

    /// 変換中の声の切り替え用：HuBERT と RMVPE のセッションを作らない（声によらないので、`adopt_hubert`・`adopt_rmvpe` で
    /// 今の Stream から移す）。作り直しの間に 2 重に載るのは、声ごとの合成器と index だけになる
    pub fn new_for_voice_swap(
        env: &Environment,
        base_dir: &Path,
        voice_dir: &Path,
        device: Device,
        p: StreamParams,
    ) -> Result<Self> {
        Self::build(env, base_dir, voice_dir, device, p, false, false)
    }

    /// HuBERT を持っていなければ、old から移す（窓の長さと精度が同じときだけ）。移したら true
    pub fn adopt_hubert(&mut self, old: &mut Stream) -> bool {
        let same = self.win.len() == old.win.len() && self.p.fp16 == old.p.fp16;
        if self.hubert.is_none() && same && old.hubert.is_some() {
            self.hubert = old.hubert.take();
            true
        } else {
            false
        }
    }

    /// `adopt_hubert` で移した HuBERT を old へ戻す（新しいセッションの空回しに失敗したとき）
    pub fn return_hubert(&mut self, old: &mut Stream) {
        if old.hubert.is_none() {
            old.hubert = self.hubert.take();
        }
    }

    /// RMVPE を持っていなければ、old から移す（RMVPE の形・精度・並列の設定が同じときだけ）。移したら true
    pub fn adopt_rmvpe(&mut self, old: &mut Stream) -> bool {
        let same = self.p.rmvpe_frames == old.p.rmvpe_frames
            && self.p.fp16 == old.p.fp16
            && self.p.parallel == old.p.parallel;
        if self.rmvpe.is_none() && same && old.rmvpe.is_some() {
            self.rmvpe = old.rmvpe.take();
            true
        } else {
            false
        }
    }

    /// `adopt_rmvpe` で移した RMVPE を old へ戻す（新しいセッションの空回しに失敗したとき）
    pub fn return_rmvpe(&mut self, old: &mut Stream) {
        if old.rmvpe.is_none() {
            old.rmvpe = self.rmvpe.take();
        }
    }

    fn build(
        env: &Environment,
        base_dir: &Path,
        voice_dir: &Path,
        device: Device,
        p: StreamParams,
        with_rmvpe: bool,
        with_hubert: bool,
    ) -> Result<Self> {
        ensure!(
            p.block_ms % 20 == 0 && p.block_ms > 0,
            "block_ms は 20 の倍数"
        );
        ensure!(p.extra_ms % 20 == 0, "extra_ms は 20 の倍数");
        ensure!(
            p.crossfade_ms % 10 == 0 && p.sola_ms % 10 == 0 && p.crossfade_ms > 0,
            "crossfade_ms・sola_ms は 10 の倍数"
        );
        ensure!(p.dec_ctx >= 1, "dec_ctx は 1 以上");
        ensure!(
            p.rmvpe_frames % 32 == 0 && p.rmvpe_frames >= 32,
            "rmvpe_frames は 32 の倍数"
        );
        let voice = VoiceConfig::load(voice_dir)?;
        let tgt_sr = voice.sample_rate()? as usize;
        let upp: usize = voice.upsample_product()?;

        let w = ms16(p.extra_ms + p.crossfade_ms + p.sola_ms + p.block_ms).div_ceil(320) * 320;
        let hframes = w / 320;
        let t_len = w / 160;
        // 合成するのは末尾の C+S+B と、捨てる分（tail_margin）。先頭側の C+S+B だけを使う
        let out_frames = ((p.block_ms + p.crossfade_ms + p.sola_ms) / 10) as usize + p.tail_margin;
        // 引き算の前に長さを確かめる（短いと桁あふれする）
        ensure!(t_len > out_frames + 1, "文脈（extra_ms）が短すぎる");
        let dec_ctx = (p.dec_ctx as usize).min(t_len - out_frames);
        let tail_ms =
            p.block_ms + p.crossfade_ms + p.sola_ms + (dec_ctx + p.tail_margin) as u32 * 10;
        let fresh = ((tail_ms as usize).div_ceil(20) + 1).min(hframes);
        ensure!(p.rmvpe_frames <= t_len + 1, "rmvpe_frames が窓より長い");
        ensure!(
            p.crossfade_ms <= p.block_ms,
            "クロスフェード（{}ms）はブロック長（{}ms）以下にする",
            p.crossfade_ms,
            p.block_ms
        );
        ensure!(
            p.rmvpe_frames / 2 >= (p.block_ms / 10) as usize,
            "rmvpe_frames の半分は、ブロックのフレーム数以上にする"
        );
        ensure!(t_len > out_frames + 1, "文脈（extra_ms）が短すぎる");

        // 実際に fp16 版を読むか（fp16 を選んでも、ファイルが無ければ fp32 になる）
        let is16 = |dir: &Path, stem: &str| {
            pick_model(dir, stem, true)
                .to_string_lossy()
                .ends_with(".fp16.onnx")
        };
        let fp16_loaded = p.fp16
            && is16(voice_dir, "synth_stream")
            && is16(base_dir, "hubert")
            && is16(base_dir, "rmvpe");
        // 診断用：RUSTRVC_TRACE=1 のとき、セッションの作成の各段の時間を標準エラーに書く
        let trace = std::env::var("RUSTRVC_TRACE").as_deref() == Ok("1");
        let tb = std::time::Instant::now();
        let stage = |name: &str| {
            if trace {
                eprintln!(
                    "TRACE_BUILD {name} +{:.1}ms",
                    tb.elapsed().as_secs_f64() * 1e3
                );
            }
        };
        let hubert = if with_hubert {
            Some(Graph::new(
                env,
                &pick_model(base_dir, "hubert", p.fp16),
                device,
                &[("samples", (w + 80) as i64)],
                &[InputSpec {
                    name: "wav16k",
                    elem: Elem::F32,
                    shape: vec![1, (w + 80) as i64],
                }],
                &[("feats", vec![1, hframes as i64, FEAT_DIM as i64])],
            )?)
        } else {
            None
        };
        stage("hubert");
        let rsamples = 160 * (p.rmvpe_frames - 1);
        let rmvpe = if with_rmvpe {
            Some(ThreadedGraph::new(
                p.parallel,
                env,
                &pick_model(base_dir, "rmvpe", p.fp16),
                device,
                vec![("samples".into(), rsamples as i64)],
                ("wav16k".into(), vec![1, rsamples as i64]),
                (
                    "salience".into(),
                    vec![1, p.rmvpe_frames as i64, RMVPE_BINS as i64],
                ),
            )?)
        } else {
            None
        };
        stage("rmvpe");
        let index_path = voice_dir.join("index_knn.onnx");
        let index = if index_path.exists() {
            Some(Graph::new(
                env,
                &index_path,
                device,
                &[("N", fresh as i64)],
                &[InputSpec {
                    name: "feats",
                    elem: Elem::F32,
                    shape: vec![fresh as i64, FEAT_DIM as i64],
                }],
                &[("retrieved", vec![fresh as i64, FEAT_DIM as i64])],
            )?)
        } else {
            None
        };
        stage("index");
        let (t, l, c) = (t_len as i64, out_frames as i64, dec_ctx as i64);
        let ns = (c + l) * upp as i64;
        let synth = Graph::new(
            env,
            &pick_model(voice_dir, "synth_stream", p.fp16),
            device,
            &[("T", t), ("L", l), ("C", c), ("NS", ns)],
            &[
                InputSpec {
                    name: "phone",
                    elem: Elem::F32,
                    shape: vec![1, t, FEAT_DIM as i64],
                },
                InputSpec {
                    name: "pitch",
                    elem: Elem::I64,
                    shape: vec![1, t],
                },
                InputSpec {
                    name: "pitchf",
                    elem: Elem::F32,
                    shape: vec![1, t],
                },
                InputSpec {
                    name: "sid",
                    elem: Elem::I64,
                    shape: vec![1],
                },
                InputSpec {
                    name: "rnd",
                    elem: Elem::F32,
                    shape: vec![1, 192, t],
                },
                InputSpec {
                    name: "noise",
                    elem: Elem::F32,
                    shape: vec![1, ns, 1],
                },
                InputSpec {
                    name: "phase0",
                    elem: Elem::F32,
                    shape: vec![1, 1, 1],
                },
                InputSpec {
                    name: "len_marker",
                    elem: Elem::F32,
                    shape: vec![l],
                },
                InputSpec {
                    name: "ctx_marker",
                    elem: Elem::F32,
                    shape: vec![c],
                },
            ],
            &[("audio", vec![1, 1, l * upp as i64])],
        )?;

        stage("synth");
        let cf = p.crossfade_ms as usize * tgt_sr / 1000;
        // クロスフェードの窓。sin²/cos²（振幅が一定）は、前後で似ていない成分（高域のノイズ）が中央で −3dB になる。
        // 等パワー（sin/cos）は、似ていない成分のエネルギーが一定になる代わりに、よく似た成分は中央で +3dB になる。
        let ph = |i: usize| 0.5 * std::f32::consts::PI * (i as f32 + 0.5) / cf as f32;
        // Split は sin²/cos² を持ち、高域にはその平方根（＝ sin/cos）を使う
        let (fade_in, fade_out): (Vec<f32>, Vec<f32>) = match p.xfade {
            Xfade::Amplitude | Xfade::Split => (0..cf)
                .map(|i| (ph(i).sin().powi(2), ph(i).cos().powi(2)))
                .unzip(),
            Xfade::Power => (0..cf).map(|i| (ph(i).sin(), ph(i).cos())).unzip(),
        };
        let xf_lp = lowpass_taps(2000.0 / tgt_sr as f32, 63);
        let mut s = Self {
            p,
            hp: Highpass::default(),
            win: vec![0.0; w],
            blended: vec![0.0; hframes * FEAT_DIM],
            f0: vec![0.0; t_len],
            hframes,
            t_len,
            fresh,
            out_frames,
            dec_ctx,
            upp,
            tgt_sr,
            hubert,
            rmvpe,
            index,
            synth,
            sola_buf: vec![0.0; cf],
            fade_in,
            fade_out,
            rng: rand::rngs::StdRng::seed_from_u64(0),
            xf_lp,
            xf_lf_new: vec![0.0; cf],
            xf_lf_old: vec![0.0; cf],
            rnd_frames: vec![0.0; t_len * 192],
            noise_frames: vec![0.0; t_len * upp],
            f0_tmp: Vec::new(),
            phase_base: 0.0,
            last: StepTimes::default(),
            warming: false,
            nonfinite: 0,
            post_gain: 1.0,
            gate_hold: 0,
            vol_smooth: 1.0,
            fp16_loaded,
            idle: false,
            stale_frames: 0,
            stale_f0: false,
            resume: false,
            idle_blocks: 0,
            idle_run: 0,
            keepalive_ms: std::env::var("RUSTRVC_IDLE_KEEPALIVE_MS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(IDLE_KEEPALIVE_MS),
            gain_lim: Vec::new(),
            gain_mf: Vec::new(),
            trace_onset: trace,
        };
        s.synth.input_i64("sid")[0] = 0;
        Ok(s)
    }

    pub fn params(&self) -> &StreamParams {
        &self.p
    }
    /// 合成器を fp16 版で読んだか
    pub fn fp16_loaded(&self) -> bool {
        self.fp16_loaded
    }
    /// 出力に出た NaN・inf の数
    pub fn nonfinite(&self) -> u64 {
        self.nonfinite
    }
    pub fn tgt_sr(&self) -> u32 {
        self.tgt_sr as u32
    }
    /// 入力 1 ブロックの 16kHz のサンプル数
    pub fn block_len16(&self) -> usize {
        ms16(self.p.block_ms)
    }
    /// 出力 1 ブロックのサンプル数（合成器のレート）
    pub fn block_len_out(&self) -> usize {
        self.p.block_ms as usize * self.tgt_sr / 1000
    }
    /// アルゴリズムの遅延（ms）：ブロック＋クロスフェード＋SOLA の探索幅
    pub fn algorithmic_latency_ms(&self) -> u32 {
        self.p.block_ms + self.p.crossfade_ms + self.p.sola_ms + self.p.tail_margin as u32 * 10
    }
    pub fn set_key(&mut self, key: f32) {
        self.p.key = key;
    }
    pub fn set_gate(&mut self, threshold: f32, rms_mix: f32) {
        self.p.gate_threshold = threshold.max(0.0);
        self.p.rms_mix = rms_mix.clamp(0.0, 1.0);
    }
    pub fn set_input_gain(&mut self, g: f32) {
        self.p.input_gain = if g.is_finite() {
            g.clamp(0.0, 5.0)
        } else {
            1.0
        };
    }
    pub fn set_index_rate(&mut self, r: f32) {
        self.p.index_rate = r;
    }
    /// HuBERT と RMVPE を同時に動かすか（専用のスレッドは作ったまま、待ち方だけを変える）
    pub fn set_parallel(&mut self, on: bool) {
        self.p.parallel = on;
    }
    /// 空回しの間は、index の割合によらず index も実行する（CUDA Graph の記録を済ませるため）
    pub fn set_warming(&mut self, on: bool) {
        self.warming = on;
        // 空回し（最初の推論で cuDNN の DLL の読み込み・CUDA Graph の記録が入る）の間は、RMVPE を待つ上限を 60 秒にする
        if let Some(r) = self.rmvpe.as_mut() {
            r.set_timeout_secs(if on { 60 } else { 5 });
        }
    }

    /// チャンク長を切り替えたとき、前の Stream から状態を引き継ぐ（窓・F0・特徴量は右端をそろえて写す）。
    /// 引き継がないと、文脈が無音から始まり、約 2 秒かけて元の質に戻る
    pub fn take_state_from(&mut self, old: &Stream) {
        fn copy_tail(dst: &mut [f32], src: &[f32]) {
            let n = dst.len().min(src.len());
            let (dl, sl) = (dst.len(), src.len());
            dst[dl - n..].copy_from_slice(&src[sl - n..]);
        }
        copy_tail(&mut self.win, &old.win);
        copy_tail(&mut self.f0, &old.f0);
        copy_tail(&mut self.blended, &old.blended);
        copy_tail(&mut self.rnd_frames, &old.rnd_frames);
        copy_tail(&mut self.noise_frames, &old.noise_frames);
        self.post_gain = old.post_gain;
        self.gate_hold = old.gate_hold;
        self.vol_smooth = old.vol_smooth;
        self.idle = old.idle;
        self.stale_frames = old.stale_frames.min(self.hframes);
        self.stale_f0 = old.stale_f0;
        self.resume = old.resume;
        self.idle_blocks = old.idle_blocks;
        self.idle_run = old.idle_run;
        if self.sola_buf.len() == old.sola_buf.len() {
            self.sola_buf.copy_from_slice(&old.sola_buf);
        }
        self.hp = old.hp.clone();
        // 位相の基準は窓の先頭のフレームの位置。窓の長さが違えば、そのずれの分の F0 で進める
        let upp_sr = self.upp as f64 / self.tgt_sr as f64;
        let (nl, ol) = (self.f0.len(), old.f0.len());
        let mut ph = old.phase_base;
        if nl < ol {
            for j in 0..ol - nl {
                ph += old.f0[j] as f64 * upp_sr;
            }
        }
        self.phase_base = ph.fract();
    }

    /// 直前のブロックで推論を止めたか（無音の間・素通し）。処理時間の表示・自動調整はこのブロックを数えない
    pub fn idle(&self) -> bool {
        self.idle
    }

    /// 無音の間は推論を止めるか（idle_skip）を変える。実行中に切り替えてよい
    pub fn set_idle_skip(&mut self, on: bool) {
        self.p.idle_skip = on;
    }

    /// 入力の窓を進める（位相の基準・窓・入力の倍率・ハイパス）。推論するブロックと止めるブロックで共通
    fn push_input(&mut self, input: &[f32]) -> Result<()> {
        let b = self.block_len16();
        ensure!(
            input.len() == b,
            "入力の長さが違う: {} != {}",
            input.len(),
            b
        );
        let w = self.win.len();
        let sh10 = b / 160;
        // 位相の基準：窓から外れる古いフレームの分だけ進める（前のブロックの F0 を使う）
        let upp_sr = self.upp as f64 / self.tgt_sr as f64;
        for j in 0..sh10 {
            self.phase_base += self.f0[j] as f64 * upp_sr;
        }
        self.phase_base = self.phase_base.fract();
        if !self.phase_base.is_finite() {
            self.phase_base = 0.0;
        }
        // 窓を左に詰めて、ハイパス済みの新しいブロックを足す
        self.win.copy_within(b.., 0);
        self.win[w - b..].copy_from_slice(input);
        // 入力の倍率（変換とノイズゲートの前）
        let g = self.p.input_gain;
        if g != 1.0 {
            for v in self.win[w - b..].iter_mut() {
                *v *= g;
            }
        }
        self.hp.process(&mut self.win[w - b..]);
        Ok(())
    }

    /// 推論せずに 1 ブロック進める（無音を出す）。特徴量・F0・乱数の窓は左に詰め、新しい分は「未計算」として覚える。
    /// 次に推論するブロックでは、特徴量の未計算の分に HuBERT の値をそのまま入れ、F0 は RMVPE の窓の全体を更新し、
    /// SOLA とクロスフェードは省く（前のブロックの末尾が無いため。頭はゲートの倍率が 0 からなめらかに上げる）
    fn idle_rest(&mut self, out: &mut Vec<f32>) {
        let b = self.block_len16();
        let sh10 = b / 160;
        let shift = b / 320;
        self.blended.copy_within(shift * FEAT_DIM.., 0);
        self.stale_frames = (self.stale_frames + shift).min(self.hframes);
        self.f0.copy_within(sh10.., 0);
        let n = self.f0.len();
        self.f0[n - sh10..].fill(0.0);
        self.stale_f0 = true;
        if self.p.noise_sync {
            let upp = self.upp;
            let rng = &mut self.rng;
            self.rnd_frames.copy_within(sh10 * 192.., 0);
            let n0 = self.rnd_frames.len() - sh10 * 192;
            for v in self.rnd_frames[n0..].iter_mut() {
                let x: f32 = StandardNormal.sample(rng);
                *v = x * 0.66666;
            }
            self.noise_frames.copy_within(sh10 * upp.., 0);
            let m0 = self.noise_frames.len() - sh10 * upp;
            for v in self.noise_frames[m0..].iter_mut() {
                *v = StandardNormal.sample(rng);
            }
        }
        self.sola_buf.fill(0.0);
        self.resume = true;
        self.idle = true;
        self.idle_blocks += 1;
        out.clear();
        out.resize(self.block_len_out(), 0.0);
        self.last = StepTimes::default();
    }

    /// 推論せずに入力の窓だけを進める（素通しの間、idle_skip のとき）。出力は無音。素通しを切ったブロックは、倍率 0 から上げる
    pub fn step_idle(&mut self, input: &[f32], out: &mut Vec<f32>) -> Result<()> {
        // 素通しの間も、keepalive_ms ごとに 1 ブロックだけ推論して GPU を温めておく（出力は呼び出し側が入力で上書きする）
        if self.keepalive_ms > 0
            && self.idle_run + 1 >= self.keepalive_ms.div_ceil(self.p.block_ms.max(1))
        {
            self.step(input, out)?;
            self.idle_run = 0;
            self.idle = true;
            self.post_gain = 0.0;
            return Ok(());
        }
        self.idle_run += 1;
        self.push_input(input)?;
        let _ = self.decide_gate();
        self.idle_rest(out);
        self.post_gain = 0.0;
        Ok(())
    }

    /// ノイズゲート：入力の直近 100ms の RMS。下回っても 100ms は開けたままにする（語尾を切らない）。戻り値は 0 か 1
    fn decide_gate(&mut self) -> f32 {
        fn rms(x: &[f32]) -> f32 {
            if x.is_empty() {
                return 0.0;
            }
            (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
        }
        let w = self.win.len();
        let mut gate = 1.0f32;
        if self.p.gate_threshold > 0.0 {
            let r100 = rms(&self.win[w - 1600.min(w)..]);
            if r100 >= self.p.gate_threshold {
                self.gate_hold = 100u32.div_ceil(self.p.block_ms.max(1));
            } else if self.gate_hold > 0 {
                self.gate_hold -= 1;
            } else {
                gate = 0.0;
            }
        }
        gate
    }

    /// 1 ブロック進める。input は 16kHz・block_len16 サンプル、out には block_len_out サンプルを書く。
    pub fn step(&mut self, input: &[f32], out: &mut Vec<f32>) -> Result<()> {
        let t_all = Instant::now();
        let b = self.block_len16();
        self.push_input(input)?;
        // ゲートは窓を進めた直後に決める（推論の後で決めても値は同じ。窓しか見ないため）
        let gate = self.decide_gate();
        // 無音の間は推論を止める：ゲートが閉じていて、前のブロックで倍率が 0 まで下がりきっている（フェードアウトは済んでいる）。
        // 空回し（CUDA Graph の記録）の間は止めない
        // 止めている間も、keepalive_ms ごとに 1 ブロックだけ推論する（出力は倍率 0 のまま無音）。長く止めると GPU が省電力の状態に
        // 下がり、再開の最初のブロックが大きく遅れて出力が途切れるため
        let keep = self.keepalive_ms > 0
            && self.idle_run + 1 >= self.keepalive_ms.div_ceil(self.p.block_ms.max(1));
        if self.p.idle_skip && !self.warming && gate == 0.0 && self.post_gain == 0.0 && !keep {
            self.idle_run += 1;
            self.idle_rest(out);
            return Ok(());
        }
        // 温めるための推論（無音の間）は、処理時間の表示・自動調整には数えない
        self.idle = self.p.idle_skip && keep && gate == 0.0 && self.post_gain == 0.0;
        self.idle_run = 0;
        let resume = std::mem::take(&mut self.resume);
        let mut times = StepTimes::default();
        let w = self.win.len();
        let sh10 = b / 160; // 10ms フレームでのずれ
        let upp_sr = self.upp as f64 / self.tgt_sr as f64;

        // HuBERT：末尾を 80 サンプル反射で足し、窓の終わりまでのフレームを出す
        let t = Instant::now();
        let hubert = self
            .hubert
            .as_mut()
            .context("HuBERT のセッションがない（声の切り替えの途中）")?;
        {
            let hin = hubert.input_f32("wav16k");
            hin[..w].copy_from_slice(&self.win);
            for i in 1..=80 {
                hin[w - 1 + i] = self.win[w - 1 - i];
            }
        }
        // RMVPE の入力も先に用意し、並列にする場合は別スレッドで回す（HuBERT・index と依存がない）
        let rf = self.p.rmvpe_frames;
        let rs = 160 * (rf - 1);
        let rmvpe = self
            .rmvpe
            .as_mut()
            .context("RMVPE のセッションがない（切り替えの途中）")?;
        rmvpe.input().copy_from_slice(&self.win[w - rs..]);
        let rmvpe_ms = rmvpe.run_with(!self.p.parallel, || hubert.run())?;
        let feats0 = hubert.output("feats");
        times.hubert = t.elapsed().as_secs_f64() * 1e3;

        // index：末尾の新しいフレームだけ探し、古いフレームは前の結果を左に詰めて使う
        let t = Instant::now();
        let hf = self.hframes;
        let shift = b / 320;
        self.blended.copy_within(shift * FEAT_DIM.., 0);
        let s = (hf - self.fresh) * FEAT_DIM;
        let ir = self.p.index_rate;
        match self.index.as_mut() {
            Some(idx) if ir > 0.0 || self.warming => {
                idx.input_f32("feats").copy_from_slice(&feats0[s..]);
                idx.run()?;
                let r = idx.output("retrieved");
                for ((dst, &a), &f) in self.blended[s..]
                    .iter_mut()
                    .zip(r.iter())
                    .zip(feats0[s..].iter())
                {
                    *dst = a * ir + (1.0 - ir) * f;
                }
            }
            _ => self.blended[s..].copy_from_slice(&feats0[s..]),
        }
        // 推論を止めていた間の特徴量（index で探していない分）は、HuBERT の値をそのまま入れる（無音の区間なので index の差は小さい）
        if self.stale_frames > 0 {
            let s0 = (hf - self.stale_frames.min(hf)) * FEAT_DIM;
            if s0 < s {
                self.blended[s0..s].copy_from_slice(&feats0[s0..s]);
            }
            self.stale_frames = 0;
        }
        // blended は古いフレームを使い回すので、NaN・inf が一度入ると窓から押し出されるまで（文脈の長さ）出力が無音になる。書いた所だけ有限か確かめ、だめなら 0 にする
        for v in self.blended[s..].iter_mut() {
            if !v.is_finite() {
                *v = 0.0;
                self.nonfinite += 1;
            }
        }
        times.index = t.elapsed().as_secs_f64() * 1e3;

        // RMVPE（上で実行済み）：窓の末尾 rmvpe_frames 分の F0 を更新（古いフレームは左に詰めて使い回す）
        let t = Instant::now();
        let ratio = 2f32.powf(self.p.key / 12.0);
        self.f0.copy_within(sh10.., 0);
        if let Some(r) = self.rmvpe.as_ref() {
            rmvpe_decode(r.output(), rf, 0.03, &mut self.f0_tmp);
        }
        // RMVPE の窓の 10ms フレーム k は、窓全体のフレーム (t_len - (rf - 1)) + k に当たる（k = rf-1 は窓の外なので使わない）。
        // 更新するのは窓の後ろ半分だけ。前半は左の文脈が足りないので、前のブロックで後ろ半分にいたときの値を残す
        let off = self.t_len - (rf - 1);
        // 推論を止めていた後の最初のブロックは、前半の値が無い（0 で埋めてある）ので、窓の全体を更新する
        let k0 = if std::mem::take(&mut self.stale_f0) {
            0
        } else {
            rf / 2 - 1
        };
        for k in k0..rf - 1 {
            let g = off + k;
            if g < self.t_len {
                self.f0[g] = self.f0_tmp[k] * ratio;
            }
        }
        times.rmvpe = rmvpe_ms + t.elapsed().as_secs_f64() * 1e3;

        // 合成器の入力（10ms ごと）
        let t = Instant::now();
        let t_len = self.t_len;
        {
            let protect = self.p.protect;
            let phone = self.synth.input_f32("phone");
            for i in 0..t_len {
                let src = (i / 2).min(hf - 1);
                let a = &self.blended[src * FEAT_DIM..(src + 1) * FEAT_DIM];
                let o = &feats0[src * FEAT_DIM..(src + 1) * FEAT_DIM];
                let dst = &mut phone[i * FEAT_DIM..(i + 1) * FEAT_DIM];
                if protect < 0.5 {
                    let wgt = if self.f0[i] > 0.0 { 1.0 } else { protect };
                    for ((d, a), o) in dst.iter_mut().zip(a).zip(o) {
                        *d = a * wgt + o * (1.0 - wgt);
                    }
                } else {
                    dst.copy_from_slice(a);
                }
            }
        }
        for (d, &v) in self.synth.input_i64("pitch").iter_mut().zip(self.f0.iter()) {
            *d = f0_to_coarse(v);
        }
        self.synth.input_f32("pitchf").copy_from_slice(&self.f0);
        let start = t_len - self.out_frames - self.dec_ctx;
        let rng = &mut self.rng;
        if self.p.noise_sync {
            // 乱数を時刻に結びつける：窓のフレームごとの乱数を左に詰め、新しいフレームの分だけ引く。
            // 同じ時刻には、どのブロックでも同じ乱数が渡るので、重なる区間の前後がよく似た音になる
            let upp = self.upp;
            self.rnd_frames.copy_within(sh10 * 192.., 0);
            let n0 = self.rnd_frames.len() - sh10 * 192;
            for v in self.rnd_frames[n0..].iter_mut() {
                let n: f32 = StandardNormal.sample(rng);
                *v = n * 0.66666;
            }
            self.noise_frames.copy_within(sh10 * upp.., 0);
            let m0 = self.noise_frames.len() - sh10 * upp;
            for v in self.noise_frames[m0..].iter_mut() {
                *v = StandardNormal.sample(rng);
            }
            // rnd の形は (1,192,T)（チャンネルが先）。内部はフレームが先なので並べ替える
            let rnd = self.synth.input_f32("rnd");
            for t in 0..t_len {
                for c in 0..192 {
                    rnd[c * t_len + t] = self.rnd_frames[t * 192 + c];
                }
            }
            let ns = (self.dec_ctx + self.out_frames) * upp;
            self.synth
                .input_f32("noise")
                .copy_from_slice(&self.noise_frames[start * upp..start * upp + ns]);
        } else {
            for v in self.synth.input_f32("rnd").iter_mut() {
                let n: f32 = StandardNormal.sample(rng);
                *v = n * 0.66666;
            }
            for v in self.synth.input_f32("noise").iter_mut() {
                *v = StandardNormal.sample(rng);
            }
        }
        let phase0 = if self.p.phase_sync {
            let mut ph = self.phase_base;
            for j in 0..start {
                ph += self.f0[j] as f64 * upp_sr;
            }
            ph.fract() as f32
        } else {
            0.0
        };
        self.synth.input_f32("phase0")[0] = phase0;
        self.synth.run()?;
        let y = self.synth.output("audio");
        times.synth = t.elapsed().as_secs_f64() * 1e3;

        // SOLA：前回の末尾（sola_buf）と最もよく合うずれを探してクロスフェード
        let c = self.sola_buf.len();
        let srch = self.p.sola_ms as usize * self.tgt_sr / 1000;
        let bo = self.block_len_out();
        ensure!(y.len() >= c + srch + bo, "合成器の出力が短い: {}", y.len());
        let mut best = (0usize, f32::MIN);
        // 推論を止めていた後の最初のブロックは、前の末尾が無いので、ずれを探さず（0）クロスフェードもしない
        let srch_n = if resume { 0 } else { srch };
        for o in 0..=srch_n {
            let seg = &y[o..o + c];
            let num: f32 = seg.iter().zip(&self.sola_buf).map(|(a, b)| a * b).sum();
            let den: f32 = seg.iter().map(|a| a * a).sum::<f32>().sqrt() + 1e-8;
            let score = num / den;
            if score > best.1 {
                best = (o, score);
            }
        }
        let o = best.0;
        times.sola_offset = o;
        out.clear();
        out.extend_from_slice(&y[o..o + bo]);
        let n = if resume { 0 } else { c.min(bo) };
        if self.p.xfade == Xfade::Split {
            // 低域は sin²/cos²（よく似た成分の振幅を保つ）、高域は sin/cos（似ていない成分のエネルギーを保つ）。
            // 高域 = 元 − 低域 なので、足せば必ず元に戻る
            lowpass(&y[o..o + n], &self.xf_lp, &mut self.xf_lf_new);
            lowpass(&self.sola_buf[..n], &self.xf_lp, &mut self.xf_lf_old);
            for i in 0..n {
                let (lfn, lfo) = (self.xf_lf_new[i], self.xf_lf_old[i]);
                let (hfn, hfo) = (out[i] - lfn, self.sola_buf[i] - lfo);
                let (ai, ao) = (self.fade_in[i], self.fade_out[i]);
                let (pi, po) = (ai.sqrt(), ao.sqrt());
                out[i] = ai * lfn + ao * lfo + pi * hfn + po * hfo;
            }
        } else {
            for i in 0..n {
                out[i] = out[i] * self.fade_in[i] + self.sola_buf[i] * self.fade_out[i];
            }
        }
        self.sola_buf.copy_from_slice(&y[o + bo..o + bo + c]);

        // NaN・inf がデバイスに渡らないようにする（f32::clamp は NaN をそのまま返すため）
        for v in out.iter_mut() {
            if !v.is_finite() {
                *v = 0.0;
                self.nonfinite += 1;
            }
        }
        self.post_process(out, gate, resume);
        times.total = t_all.elapsed().as_secs_f64() * 1e3;
        self.last = times;
        Ok(())
    }

    /// ノイズゲートと、出力の音量を入力の音量に寄せる処理。
    /// どちらもブロックごとに倍率を決め、前のブロックの倍率から直線でつなぐ（段差でプツッと鳴らないように）
    /// gate はこのブロックのゲート（decide_gate の結果）。resume は、推論を止めていた後の最初のブロックか
    fn post_process(&mut self, out: &mut [f32], gate: f32, resume: bool) {
        fn rms(x: &[f32]) -> f32 {
            if x.is_empty() {
                return 0.0;
            }
            (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
        }
        let w = self.win.len();
        let b = self.block_len16();
        // 音量：入力（このブロック＋20ms）と出力の RMS の比を (1 − rms_mix) 乗する。RVC WebUI の rms_mix_rate と同じ考え方。
        // 比はブロック間でならし、0.1〜4 倍に収める
        let mut vol = 1.0f32;
        if self.p.rms_mix < 1.0 {
            let r_in = rms(&self.win[w - (b + 320).min(w)..]);
            let r_out = rms(out);
            let target = if r_out > 1e-5 {
                (r_in / r_out)
                    .max(1e-4)
                    .powf(1.0 - self.p.rms_mix)
                    .clamp(0.1, 4.0)
            } else {
                1.0
            };
            // 診断用：話し始め（倍率 0 からゲートが開いた）のブロックの値を書く（RUSTRVC_TRACE=1）
            if self.trace_onset && self.post_gain == 0.0 && gate > 0.0 {
                eprintln!(
                    "TRACE_ONSET resume={resume} vol_prev={:.3} target={target:.3} r_in={r_in:.5} r_out={r_out:.5}",
                    self.vol_smooth
                );
            }
            // 推論を止めていた後の最初のブロックは、ならさずにこのブロックの比を使う（止める前の語尾の値が残っていると、
            // 話し始めの頭が小さくなる）
            self.vol_smooth = if resume {
                target
            } else {
                0.5 * self.vol_smooth + 0.5 * target
            };
            vol = self.vol_smooth;
        }
        let mut target = gate * vol;
        // 持ち上げても音割れしないよう、このブロックのピークが 0.98 を超えない倍率を目標の上限にする
        let peak = out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let cap = if peak > 1e-6 { 0.98 / peak } else { f32::MAX };
        if target > cap {
            target = cap;
            self.vol_smooth = self.vol_smooth.min(cap.max(0.1));
        }
        let g0 = self.post_gain;
        let last = apply_gain_limited_buf(
            out,
            &self.sola_buf,
            g0,
            target,
            LIMIT_A,
            &mut self.gain_lim,
            &mut self.gain_mf,
        );
        self.post_gain = last;
    }
}

/// ピークの上限をならす幅（サンプル。出力 40kHz で 80 サンプル＝2ms）
const LIMIT_A: usize = 80;

/// 倍率を g0 から target へ半周期の余弦でつなぎ（ブロックの端で傾きが 0）、各サンプルの倍率を、
/// サンプルごとの上限 0.98/|x| を「先 2A の最小 → 後ろ A の平均」でならした曲線で切って掛ける。
/// 上限はブロック単位の段差にならず、前のブロックで最後に実際に掛けた倍率（g0）から続く
/// （前のブロックの側の窓は g0 だけで、次のブロックの頭の実物とは min を取らない）。
/// 先読みには合成済みのこのブロックの続き（`peek` の頭 2A。sola_buf）を使うので遅延は増えない。
/// 各サンプルの倍率は最後にそのサンプル自身の上限 0.98/|x| で切るので、出力の最大は 0.98 を超えない。
/// 戻り値は最後のサンプルに掛けた倍率（次のブロックの g0）（境目のクリックの対策）
#[cfg(test)]
fn apply_gain_limited(out: &mut [f32], peek: &[f32], g0: f32, target: f32, a: usize) -> f32 {
    apply_gain_limited_buf(out, peek, g0, target, a, &mut Vec::new(), &mut Vec::new())
}

/// apply_gain_limited の、作業領域（lim・mf）を呼び出し側が持つ版。中身は毎回作り直すので、前の内容・長さによらず結果は同じ
fn apply_gain_limited_buf(
    out: &mut [f32],
    peek: &[f32],
    g0: f32,
    target: f32,
    a: usize,
    lim: &mut Vec<f32>,
    mf: &mut Vec<f32>,
) -> f32 {
    const GMAX: f32 = 16.0;
    let len = out.len();
    if len == 0 {
        return g0;
    }
    let n = len as f32;
    let pk = (2 * a).min(peek.len());
    // 先読み（peek）の側の上限だけを PEEK_HR 倍に下げて余裕を持たせる。先読みはクロスフェードの前の値で、
    // 次のブロックの実際の頭はわずかに大きくなることがある（1% ほど）。余裕がないと、次のブロックの頭は
    // 過去側の窓が g0 固定のため最後の min(lim[i]) で 1 サンプルだけ切られ、クリックになる。
    // 0.97 は、先読みと実際の頭の差（ふつう数 % 以内）を吸収するための余裕
    const PEEK_HR: f32 = 0.97;
    lim.clear();
    lim.extend(
        out.iter()
            .map(|v| (0.98 / v.abs().max(1e-6)).min(GMAX))
            .chain(
                peek[..pk]
                    .iter()
                    .map(|v| (0.98 * PEEK_HR / v.abs().max(1e-6)).min(GMAX)),
            ),
    );
    let lim = &lim[..];
    let full = lim.len();
    // mf[kk]（k = kk − a）は lim[k ..= k+2a] の最小。k < 0（前のブロックの側）は、前のブロックで
    // 実際に掛けた倍率 g0 だけにする。前のブロックの先読み（sola_buf）と、このブロックの実際の頭
    // （クロスフェードの後）は最大 0.1 ほど違うので、ここで今の頭の上限との min を取ると、前のブロックの
    // 終わりでは見込めなかった下げが境目で段差になる
    mf.clear();
    mf.resize(len + a, 0.0);
    let mf = &mut mf[..];
    for (kk, slot) in mf.iter_mut().enumerate() {
        let k = kk as isize - a as isize;
        if k < 0 {
            *slot = g0.min(GMAX);
            continue;
        }
        let s = k as usize;
        let e = (s + 2 * a + 1).min(full);
        let mut m = GMAX;
        for &l in &lim[s..e] {
            m = m.min(l);
        }
        *slot = m;
    }
    let mut acc: f32 = mf[0..=a].iter().sum();
    let mut last = g0;
    for i in 0..len {
        if i > 0 {
            acc += mf[i + a] - mf[i - 1];
        }
        let env = acc / (a + 1) as f32;
        let r = (i + 1) as f32 / n;
        let r = 0.5 - 0.5 * (std::f32::consts::PI * r).cos();
        // 頭の A サンプルは env に g0 が混ざり、そのサンプル自身の上限を超え得るので、最後に lim[i] で切る
        let g = (g0 + (target - g0) * r).min(env).min(lim[i]);
        out[i] *= g;
        last = g;
    }
    last
}

#[cfg(test)]
mod gain_tests {
    use super::*;

    /// 決まった乱数（xorshift）
    fn noise(seed: &mut u32, n: usize, amp: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 17;
                *seed ^= *seed << 5;
                (*seed as f32 / u32::MAX as f32 * 2.0 - 1.0) * amp
            })
            .collect()
    }

    /// ブロックを続けて流し、各サンプルに掛けた倍率と出力を返す
    fn run(blocks: &[Vec<f32>], targets: &[f32], g_start: f32) -> (Vec<f32>, Vec<f32>) {
        let mut g0 = g_start;
        let mut gains = Vec::new();
        let mut outs = Vec::new();
        for (bi, blk) in blocks.iter().enumerate() {
            let peek: Vec<f32> = blocks.get(bi + 1).cloned().unwrap_or_default();
            let mut o = blk.clone();
            let peak = o.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let cap = if peak > 1e-6 { 0.98 / peak } else { f32::MAX };
            let t = targets[bi].min(cap);
            g0 = apply_gain_limited(&mut o, &peek, g0, t, LIMIT_A);
            for (x, y) in blk.iter().zip(o.iter()) {
                if x.abs() > 1e-3 {
                    gains.push(y / x);
                }
            }
            outs.extend(o);
        }
        (gains, outs)
    }

    #[test]
    fn gain_continuous_at_block_seam() {
        // 前のブロックは静かで倍率が高く（3.4 倍）、次のブロックの頭に大きなピークがある：
        // 境目で倍率を一気に下げると、3.4 → 約 1.96 倍の段差（クリック）になる
        let b = 320;
        let mut seed = 7u32;
        let quiet = noise(&mut seed, b, 0.1);
        let mut loud = noise(&mut seed, b, 0.1);
        loud[10] = 0.5;
        let blocks = vec![quiet.clone(), quiet.clone(), loud, quiet];
        let (gains, outs) = run(&blocks, &[3.4, 3.4, 3.4, 3.4], 3.4);
        // 境目を含め、隣り合うサンプルの倍率の差が小さい（段差がない）。下げは A+1 サンプルの平均で
        // 行うので 1 サンプルの変化は最大で約 (9.8 − 1.96)/81 ≒ 0.1（一気に下げると 1 サンプルで差 1.44）
        for (k, w) in gains.windows(2).enumerate() {
            assert!(
                (w[1] - w[0]).abs() < 0.15,
                "サンプル {k} で倍率が {} → {} と跳んだ",
                w[0],
                w[1]
            );
        }
        // ピークの手前で倍率が実際に下がっている（上限が効いている）
        let gmin = gains.iter().fold(f32::MAX, |m, &g| m.min(g));
        assert!(gmin <= 0.98 / 0.5 + 1e-4, "最小の倍率 {gmin}");
        assert!(outs.iter().all(|v| v.abs() <= 0.98 + 1e-6));
    }

    #[test]
    fn gain_continuous_when_peek_differs_from_actual_head() {
        // 実際の処理では、前のブロックの先読み（sola_buf）と、次のブロックの実際の頭（クロスフェード後）が
        // 違う。先読みではピーク 0.4 だったのが、実際の頭では 0.5 になる場合に、境目で倍率が跳ばないこと
        // （前のブロックの側の窓で実物の上限 1.96 と min を取る作りだと、境目で 3.4 → 約 2.3 の段差になる）
        let b = 320;
        let mut seed = 11u32;
        let quiet = noise(&mut seed, b, 0.1);
        let mut loud = noise(&mut seed, b, 0.1);
        loud[100] = 0.5;
        let mut loud_peek = loud.clone();
        loud_peek[100] = 0.4;
        let blocks = vec![quiet.clone(), quiet.clone(), loud, quiet.clone()];
        let peeks = vec![quiet.clone(), loud_peek, quiet.clone(), Vec::new()];
        let mut g0 = 3.4f32;
        let mut gains = Vec::new();
        let mut outs = Vec::new();
        for (blk, peek) in blocks.iter().zip(peeks.iter()) {
            let mut o = blk.clone();
            let peak = o.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let t = 3.4f32.min(0.98 / peak);
            g0 = apply_gain_limited(&mut o, peek, g0, t, LIMIT_A);
            for (x, y) in blk.iter().zip(o.iter()) {
                if x.abs() > 1e-3 {
                    gains.push(y / x);
                }
            }
            outs.extend(o);
        }
        for (k, w) in gains.windows(2).enumerate() {
            assert!(
                (w[1] - w[0]).abs() < 0.15,
                "サンプル {k} で倍率が {} → {} と跳んだ",
                w[0],
                w[1]
            );
        }
        // ピークのサンプルの倍率は実物の上限 0.98/0.5 以下（先読みの 0.98/0.4 ではない）
        let gpk = outs[2 * b + 100] / 0.5;
        assert!(gpk <= 0.98 / 0.5 + 1e-4, "ピークの倍率 {gpk}");
        let m = outs.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(m <= 0.98 + 1e-6, "出力の最大 {m}");
        // 頭に大きいピークがあり、前のブロックが見込めなかった場合も 0.98 を超えない
        let mut head = noise(&mut seed, b, 0.1);
        head[3] = 0.9;
        let mut o = head.clone();
        apply_gain_limited(&mut o, &[], 3.4, 0.98 / 0.9, LIMIT_A);
        assert!(o.iter().all(|v| v.abs() <= 0.98 + 1e-6));
    }

    /// 先読みのピークより実際の頭のピークが 2% 大きいとき、次のブロックの頭で倍率が 1 サンプルだけ凹む（ハードクリップ）
    /// 箇所の深さの最大を返す。`peek_scale` は先読みに掛ける倍率（PEEK_HR の余裕を打ち消した場合の確認に使う）
    fn head_notch_depth(peek_scale: f32) -> f32 {
        let b = 320;
        let mut seed = 23u32;
        // 振幅 0.05〜0.1 の雑音（倍率を全サンプルで測れるよう、0 に近い値を作らない）
        let mut quiet = || -> Vec<f32> {
            noise(&mut seed, b, 1.0)
                .into_iter()
                .map(|u| u.signum() * (0.05 + 0.05 * u.abs()))
                .collect()
        };
        let q0 = quiet();
        let q1 = quiet();
        let mut head = quiet();
        let q3 = quiet();
        head[2] = 0.51;
        let mut peek = head.clone();
        peek[2] = 0.50;
        let peek: Vec<f32> = peek.iter().map(|v| v * peek_scale).collect();
        let blocks = [q0.clone(), q1, head, q3];
        let peeks = [q0, peek, Vec::new(), Vec::new()];
        let mut g0 = 3.4f32;
        let mut gains = Vec::new();
        for (blk, pk) in blocks.iter().zip(peeks.iter()) {
            let mut o = blk.clone();
            let peak = o.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let t = 3.4f32.min(0.98 / peak);
            g0 = apply_gain_limited(&mut o, pk, g0, t, LIMIT_A);
            assert!(o.iter().all(|v| v.abs() <= 0.98 + 1e-6));
            gains.extend(blk.iter().zip(o.iter()).map(|(x, y)| y / x));
        }
        // 境目（2 個目と 3 個目のブロックの間）の前後 A の範囲で、両隣より低いサンプルの凹みの深さ
        let seam = 2 * b;
        let mut depth = 0.0f32;
        for i in seam - LIMIT_A..seam + LIMIT_A {
            let d = gains[i - 1].min(gains[i + 1]) - gains[i];
            depth = depth.max(d);
        }
        depth
    }

    #[test]
    fn no_hard_clip_when_actual_head_exceeds_peek() {
        // 先読みではピーク 0.50、クロスフェード後の実際の頭では 0.51（2% 大きい）。前のブロックは先読みに合わせた
        // 倍率で終わり、過去側の窓はその g0 固定なので、余裕（PEEK_HR）がないと頭のピークが lim[i] で 1 サンプル切られる
        let d = head_notch_depth(1.0);
        assert!(
            d < 1e-3,
            "境目の頭で倍率が 1 サンプル {d} 凹んだ（ハードクリップ）"
        );
        // このテストが凹みを検出できることの確認：先読みを PEEK_HR で割り戻した場合（余裕なしの上限 0.98/|x| と同じ。
        // d_old はその場合の凹み）には凹みが出る
        let d_old = head_notch_depth(0.97);
        assert!(d_old > 1e-2, "余裕なしの上限で凹みが出ない（{d_old}）");
    }

    #[test]
    fn output_peak_never_exceeds_limit() {
        // 大きい入力・入力の音量 5 倍相当・目標の倍率の組み合わせで、出力の最大が 0.98 を超えない
        let b = 320;
        for &amp in &[0.05f32, 0.3, 0.9, 1.5, 5.0] {
            for &tg in &[0.1f32, 1.0, 4.0, 5.0 * 4.0] {
                for &g_start in &[0.0f32, 1.0, 4.0, 16.0] {
                    let mut seed = 12345u32 ^ (amp.to_bits() >> 3) ^ tg.to_bits();
                    let mut blocks: Vec<Vec<f32>> =
                        (0..8).map(|_| noise(&mut seed, b, amp)).collect();
                    // 境目の頭と終わりに突発的なピークを置く
                    blocks[3][0] = amp * 1.8;
                    blocks[5][b - 1] = -amp * 2.0;
                    blocks[6][b / 2] = amp * 3.0;
                    let (_, outs) = run(&blocks, &vec![tg; blocks.len()], g_start);
                    let m = outs.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    assert!(
                        m <= 0.98 + 1e-5,
                        "amp={amp} target={tg} g0={g_start} で最大 {m}"
                    );
                    assert!(outs.iter().all(|v| v.is_finite()));
                }
            }
        }
    }

    /// 作業領域を使い回さない形の apply_gain_limited（参照用の実装）。同じ結果になることの確かめに使う
    fn apply_gain_limited_ref(
        out: &mut [f32],
        peek: &[f32],
        g0: f32,
        target: f32,
        a: usize,
    ) -> f32 {
        const GMAX: f32 = 16.0;
        let len = out.len();
        if len == 0 {
            return g0;
        }
        let n = len as f32;
        let pk = (2 * a).min(peek.len());
        const PEEK_HR: f32 = 0.97;
        let lim: Vec<f32> = out
            .iter()
            .map(|v| (0.98 / v.abs().max(1e-6)).min(GMAX))
            .chain(
                peek[..pk]
                    .iter()
                    .map(|v| (0.98 * PEEK_HR / v.abs().max(1e-6)).min(GMAX)),
            )
            .collect();
        let full = lim.len();
        let mut mf = vec![0f32; len + a];
        for (kk, slot) in mf.iter_mut().enumerate() {
            let k = kk as isize - a as isize;
            if k < 0 {
                *slot = g0.min(GMAX);
                continue;
            }
            let s = k as usize;
            let e = (s + 2 * a + 1).min(full);
            let mut m = GMAX;
            for &l in &lim[s..e] {
                m = m.min(l);
            }
            *slot = m;
        }
        let mut acc: f32 = mf[0..=a].iter().sum();
        let mut last = g0;
        for i in 0..len {
            if i > 0 {
                acc += mf[i + a] - mf[i - 1];
            }
            let env = acc / (a + 1) as f32;
            let r = (i + 1) as f32 / n;
            let r = 0.5 - 0.5 * (std::f32::consts::PI * r).cos();
            let g = (g0 + (target - g0) * r).min(env).min(lim[i]);
            out[i] *= g;
            last = g;
        }
        last
    }

    #[test]
    fn gain_reused_buffers_match_reference() {
        // 作業領域を使い回しても（前のブロックの長さ・中身が残っていても）、毎回新しく確保する参照の実装とビット単位で同じ出力・倍率になる。
        // ブロック長（20〜100ms の 40kHz）・先読みの長さ（0・短い・2A 以上）・振幅・倍率を変えて続けて流す
        let mut seed = 2026u32;
        let (mut lim, mut mf) = (Vec::new(), Vec::new());
        let (mut g_buf, mut g_ref) = (0.0f32, 0.0f32);
        for step in 0..60 {
            let len = [800usize, 1600, 2400, 4000, 800, 1][step % 6];
            let amp = [0.05f32, 0.3, 0.9, 1.7, 0.01][step % 5];
            let mut blk = noise(&mut seed, len, amp);
            if len > 10 {
                blk[len / 3] = amp * 2.5;
            }
            let peek_len = [0usize, 50, 400][step % 3];
            let peek = noise(&mut seed, peek_len, amp);
            let target = [0.0f32, 1.0, 3.4, 20.0][step % 4];
            let (mut a, mut b) = (blk.clone(), blk);
            g_buf =
                apply_gain_limited_buf(&mut a, &peek, g_buf, target, LIMIT_A, &mut lim, &mut mf);
            g_ref = apply_gain_limited_ref(&mut b, &peek, g_ref, target, LIMIT_A);
            assert_eq!(
                g_buf.to_bits(),
                g_ref.to_bits(),
                "ブロック {step} の最後の倍率"
            );
            assert!(
                a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "ブロック {step} の出力"
            );
        }
        // 長さ 0 のブロックは何もせず g0 を返す
        let mut e: Vec<f32> = Vec::new();
        assert_eq!(
            apply_gain_limited_buf(&mut e, &[], 0.7, 1.0, LIMIT_A, &mut lim, &mut mf),
            0.7
        );
    }

    #[test]
    fn gain_unity_passes_through() {
        // 音量を合わせる 1（倍率 1）・ゲートなしで、ピークが十分低ければ入力のまま
        let mut seed = 99u32;
        let blk = noise(&mut seed, 320, 0.5);
        let mut o = blk.clone();
        let g = apply_gain_limited(&mut o, &[], 1.0, 1.0, LIMIT_A);
        assert!((g - 1.0).abs() < 1e-6);
        for (x, y) in blk.iter().zip(o.iter()) {
            assert!((x - y).abs() < 1e-6);
        }
    }
}
