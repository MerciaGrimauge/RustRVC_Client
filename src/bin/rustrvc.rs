//! RustRVC Client の操作画面。
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

use eframe::egui::{
    self, Color32, CornerRadius, FontFamily, FontId, Margin, RichText, Stroke, TextStyle, Vec2,
};
use ort::environment::Environment;
use rustrvc::audio::{DeviceInfo, list_devices};
use rustrvc::live::{Live, LiveConfig, LiveStatus, VoiceSwitch};
use rustrvc::models::{Device, init_ort};
use rustrvc::stream::StreamParams;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------- 設定

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
struct Settings {
    models_dir: PathBuf,
    voice: String,
    input_id: Option<String>,
    output_id: Option<String>,
    monitor_id: Option<String>,
    key: f32,
    index_rate: f32,
    protect: f32,
    out_gain: f32,
    monitor_on: bool,
    monitor_gain: f32,
    block_ms: u32,
    crossfade_ms: u32,
    /// SOLA（つなぎ目のずれを探す範囲）の長さ。0 で SOLA なし。設定ファイルに項目が無いときは既定の 10
    sola_ms: u32,
    /// 先読み（ms。0・10・20）。合成器の窓の右端の崩れの対策。設定ファイルに項目が無いときと範囲外の値は 0（なし）
    tail_margin_ms: u32,
    extra_ms: u32,
    prefill_ms: u32,
    low_latency: bool,
    /// 使う GPU の名前（nvidia-smi の名前）。空・見つからなければ最初の GPU
    gpu_name: String,
    /// チャンク長の自動調整
    auto_block: bool,
    /// fp16 版のモデルを使う（false で fp32）
    fp16: bool,
    /// 無音の間・素通しの間は推論を止める（既定はオン。設定ファイルに項目が無いときもオン）
    idle_skip: bool,
    /// 入力の AI ノイズ抑制（既定はオフ）
    denoise: bool,
    /// 入力の自動音量（既定はオフ）と、その上限の倍率（1〜20、既定 15。agc.rs の MAX_GAIN_DEFAULT）。マイクの性質なので声ごとには覚えない
    agc: bool,
    agc_max_gain: f32,
    /// ノイズゲートのしきい値（入力の RMS の振幅。0 で切る）
    gate_threshold: f32,
    /// 出力の音量を入力の音量に寄せる強さ（0〜1。画面の値。StreamParams の rms_mix は 1 − この値）
    volume_follow: f32,
    /// 入力の音量（倍率、1〜5）
    input_gain: f32,
    /// 声ごとの設定（声のフォルダ名ごと）。声を選ぶと、その声で前に使った値に戻す。
    /// 上の key などは「今の声」の値で、保存のたびに今の声の分をここへ写す。設定ファイルに項目が無いときは空で、全体の値を使う
    voice_profiles: std::collections::BTreeMap<String, VoiceProfile>,
}

/// 声ごとに覚える値：キー・声の寄せ具合（index の割合）・子音の保護・ノイズゲート・入力の音量・音量を合わせる
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct VoiceProfile {
    key: f32,
    index_rate: f32,
    protect: f32,
    gate_threshold: f32,
    volume_follow: f32,
    input_gain: f32,
}

impl Default for VoiceProfile {
    fn default() -> Self {
        Settings::default().profile()
    }
}

impl VoiceProfile {
    /// 使える範囲に丸める（全体の値と同じ範囲）
    fn sanitize(&mut self) {
        self.key = self.key.clamp(-24.0, 24.0).round();
        self.index_rate = self.index_rate.clamp(0.0, 1.0);
        self.gate_threshold = if self.gate_threshold.is_finite() {
            self.gate_threshold.clamp(0.0, 0.2)
        } else {
            0.016
        };
        self.volume_follow = if self.volume_follow.is_finite() {
            self.volume_follow.clamp(0.0, 1.0)
        } else {
            0.5
        };
        self.input_gain = if self.input_gain.is_finite() {
            self.input_gain.clamp(1.0, 5.0)
        } else {
            2.0
        };
        self.protect = self.protect.clamp(0.0, 0.5);
    }
}

impl Settings {
    /// 今の値（声ごとに覚える分）
    fn profile(&self) -> VoiceProfile {
        VoiceProfile {
            key: self.key,
            index_rate: self.index_rate,
            protect: self.protect,
            gate_threshold: self.gate_threshold,
            volume_follow: self.volume_follow,
            input_gain: self.input_gain,
        }
    }
    fn apply_profile(&mut self, p: &VoiceProfile) {
        self.key = p.key;
        self.index_rate = p.index_rate;
        self.protect = p.protect;
        self.gate_threshold = p.gate_threshold;
        self.volume_follow = p.volume_follow;
        self.input_gain = p.input_gain;
    }
    /// 声の値。覚えていない声（初めて選ぶ声・設定ファイルに声ごとの値が無いとき）は、今の値をそのまま使う
    fn profile_for(&self, voice: &str) -> VoiceProfile {
        self.voice_profiles
            .get(voice)
            .cloned()
            .unwrap_or_else(|| self.profile())
    }
    /// 今の声の値を覚える
    fn store_profile(&mut self) {
        if !self.voice.is_empty() {
            let p = self.profile();
            self.voice_profiles.insert(self.voice.clone(), p);
        }
    }
    /// 停止中に声を選んだとき：今の声の値を覚えてから、選んだ声の値に戻す
    fn select_voice(&mut self, voice: &str) {
        if voice == self.voice {
            return;
        }
        self.store_profile();
        let p = self.profile_for(voice);
        self.voice = voice.to_string();
        self.apply_profile(&p);
    }
}

impl Default for Settings {
    fn default() -> Self {
        let p = StreamParams::default();
        Self {
            models_dir: default_models_dir(),
            voice: String::new(),
            input_id: None,
            output_id: None,
            monitor_id: None,
            key: 0.0,
            index_rate: p.index_rate,
            protect: p.protect,
            out_gain: 1.0,
            monitor_on: false,
            monitor_gain: 0.8,
            block_ms: p.block_ms,
            crossfade_ms: p.crossfade_ms,
            sola_ms: p.sola_ms,
            tail_margin_ms: p.tail_margin as u32 * 10,
            extra_ms: p.extra_ms,
            prefill_ms: 10,
            low_latency: true,
            gpu_name: String::new(),
            auto_block: true,
            fp16: p.fp16,
            idle_skip: p.idle_skip,
            denoise: false,
            agc: false,
            agc_max_gain: rustrvc::agc::MAX_GAIN_DEFAULT,
            gate_threshold: p.gate_threshold,
            volume_follow: 1.0 - p.rms_mix,
            input_gain: p.input_gain,
            voice_profiles: Default::default(),
        }
    }
}

fn exe_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

fn default_models_dir() -> PathBuf {
    // exe の隣の models。開発中（ビルド先のフォルダから動かすとき）は、exe の 2 つ上のフォルダの models
    let near = exe_dir().join("models");
    if near.exists() {
        return near;
    }
    let dev = exe_dir().join("..").join("..").join("models");
    if dev.join("voices").exists() {
        dev
    } else {
        near
    }
}

fn settings_path() -> PathBuf {
    // 環境変数 RUSTRVC_SETTINGS があれば、その設定ファイルを使う（設定を複数持ち分けるときなど）
    if let Ok(p) = std::env::var("RUSTRVC_SETTINGS") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    exe_dir().join("rustrvc.json")
}

/// 設定を読む。壊れていたら既定にして、元のファイルを `.bad` に退避し、理由を返す（画面に出す）
fn load_settings() -> (Settings, Option<String>) {
    let path = settings_path();
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return (Settings::default(), None), // 初回
        Err(e) => {
            return (
                Settings::default(),
                Some(format!(
                    "設定ファイルを読めないので既定で起動しました（{}）: {e}",
                    path.display()
                )),
            );
        }
    };
    match serde_json::from_str::<Settings>(&text) {
        Ok(mut s) => {
            s.sanitize();
            (s, None)
        }
        Err(e) => {
            let bad = path.with_extension("json.bad");
            let kept = match std::fs::rename(&path, &bad) {
                Ok(()) => format!("元のファイルは {}", bad.display()),
                Err(re) => format!("元のファイルを退避できませんでした: {re}"),
            };
            (
                Settings::default(),
                Some(format!(
                    "設定ファイルが壊れていたので既定に戻しました（{kept}）: {e}"
                )),
            )
        }
    }
}

/// 設定を保存する。書き込みの途中で落ちても壊れないよう、一時ファイルに書いてから置き換える
fn save_settings(s: &Settings) -> Result<(), String> {
    let mut s = s.clone();
    // モデルの場所が既定（exe の隣）と同じなら保存しない（フォルダごと移しても動くように）
    if s.models_dir == default_models_dir() {
        s.models_dir = PathBuf::new();
    }
    // 今の声の値を、声ごとの設定にも写す
    s.store_profile();
    let t = serde_json::to_string_pretty(&s).map_err(|e| e.to_string())?;
    let path = settings_path();
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, t)
        .and_then(|_| std::fs::rename(&tmp, &path))
        .map_err(|e| format!("設定を保存できません（{}）: {e}", path.display()))
}

impl Settings {
    /// 読み込んだ値を、使える範囲に丸める
    fn sanitize(&mut self) {
        if self.models_dir.as_os_str().is_empty() || !self.models_dir.join("voices").exists() {
            self.models_dir = default_models_dir();
        }
        let mut p = self.profile();
        p.sanitize();
        self.apply_profile(&p);
        for p in self.voice_profiles.values_mut() {
            p.sanitize();
        }
        // 今の声の分を覚えていれば、その値にする（ふだんは保存のたびに同じ値を写しているので変わらない）
        if let Some(p) = self.voice_profiles.get(&self.voice).cloned() {
            self.apply_profile(&p);
        }
        self.out_gain = self.out_gain.clamp(0.0, 2.0);
        self.monitor_gain = self.monitor_gain.clamp(0.0, 1.5);
        let (lo, hi) = rustrvc::agc::MAX_GAIN_RANGE;
        self.agc_max_gain = if self.agc_max_gain.is_finite() {
            self.agc_max_gain.clamp(lo, hi)
        } else {
            rustrvc::agc::MAX_GAIN_DEFAULT
        };
        if ![20, 40, 60, 100].contains(&self.block_ms) {
            self.block_ms = StreamParams::default().block_ms;
        }
        if ![10, 20, 30].contains(&self.crossfade_ms) || self.crossfade_ms > self.block_ms {
            self.crossfade_ms = 10.min(self.block_ms);
        }
        if ![0, 10].contains(&self.sola_ms) {
            self.sola_ms = StreamParams::default().sola_ms;
        }
        if !TAIL_CHOICES.contains(&self.tail_margin_ms) {
            self.tail_margin_ms = 0;
        }
        // 600ms 未満だと RMVPE の窓（0.64 秒）が入らない
        if self.extra_ms % 20 != 0 || !(600..=4000).contains(&self.extra_ms) {
            self.extra_ms = StreamParams::default().extra_ms;
        }
        self.prefill_ms = self.prefill_ms.clamp(0, 100);
    }
}

/// つなぎ方の形（クロスフェード・SOLA の ms）。合計（設定上の遅延への寄与）はどちらも 20ms で同じ。
/// 「なめらか」は、つなぎ目が 20ms ごとにざらついて聞こえるときに選ぶ。既定は「標準」
const SEAM_STANDARD: (u32, u32) = (10, 10);
const SEAM_SMOOTH: (u32, u32) = (20, 0);

/// 先読みの選択肢（ms）。遅延はその分だけ増える（既定 40ms → 50・60ms）。既定は「なし」。
/// 長くするほど、ブロックの周期の揺れと倍音の濁りが減り、一括変換の音に近づく
const TAIL_CHOICES: [u32; 3] = [0, 10, 20];

/// 先読みの選択肢の表示（0 は「なし」）
fn tail_label(ms: u32) -> String {
    if ms == 0 {
        "なし".to_string()
    } else {
        format!("{ms} ms")
    }
}

impl Settings {
    fn seam(&self) -> (u32, u32) {
        (self.crossfade_ms, self.sola_ms)
    }
    fn set_seam(&mut self, v: (u32, u32)) {
        (self.crossfade_ms, self.sola_ms) = v;
    }
}

/// 入力のデバイスと出力のデバイスが、同じ仮想ケーブルの出口と入口か（例：「Loopback Output (Example Virtual Cable)」と
/// 「Loopback Input (Example Virtual Cable)」）。名前から Input・Output の語を除いて同じなら、そう見なす
fn is_cable_loop(input_name: &str, output_name: &str) -> bool {
    let norm = |s: &str| {
        s.to_lowercase()
            .replace("output", "")
            .replace("input", "")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    };
    let (i, o) = (input_name.to_lowercase(), output_name.to_lowercase());
    i.contains("output") && o.contains("input") && norm(input_name) == norm(output_name)
}

/// GPU の一覧（番号と名前）。nvidia-smi が無ければ番号だけ
fn list_gpus() -> Vec<(i32, String)> {
    let mut cmd = std::process::Command::new("nvidia-smi");
    cmd.args(["--query-gpu=index,name", "--format=csv,noheader"]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW：黒い窓を一瞬出さない
    }
    // ドライバーの不調などで nvidia-smi が返らないとウィンドウが出ないまま固まるので、別のスレッドで動かして 5 秒で諦める
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(cmd.output());
    });
    let got = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap_or_else(|_| Err(std::io::Error::other("nvidia-smi が 5 秒以内に返らない")));
    let mut v: Vec<(i32, String)> = match got {
        Ok(o) => String::from_utf8_lossy(&o.stdout)
            .lines()
            .filter_map(|l| {
                let (i, n) = l.split_once(',')?;
                Some((i.trim().parse().ok()?, n.trim().to_string()))
            })
            .collect(),
        Err(_) => Vec::new(),
    };
    if v.is_empty() {
        v.push((0, "GPU 0".into()));
    }
    v
}

fn list_voices(models_dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(models_dir.join("voices"))
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| {
            e.path().join("config.json").exists() && e.path().join("synth_stream.onnx").exists()
        })
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    v.sort();
    v
}

/// 声のフォルダの任意のファイル：表示名は `display.json` の `name`、画像は `icon.png`。
/// どちらもローカルのフォルダから読むだけ（取得・配布・共有はしない）
const DISPLAY_FILE: &str = "display.json";
const ICON_FILE: &str = "icon.png";
/// 表示名の最大の文字数（長い名前で欄が崩れないように）
const DISPLAY_NAME_MAX: usize = 40;
/// 読む画像のファイルの大きさの上限（バイト）。画面には小さく出すだけなので、大きいファイルは読まない
const ICON_MAX_BYTES: u64 = 4 * 1024 * 1024;
/// 画像を縮めて持つ大きさ（px、長い辺）
const ICON_PX: u32 = 64;

/// `display.json` の中身から表示名を取り出す（`{"name": "…"}`。空・壊れていれば None）
fn parse_display_name(text: &str) -> Option<String> {
    #[derive(Deserialize)]
    struct Display {
        name: Option<String>,
    }
    let d: Display = serde_json::from_str(text).ok()?;
    let n: String = d
        .name?
        .trim()
        .chars()
        .filter(|c| !c.is_control())
        .take(DISPLAY_NAME_MAX)
        .collect();
    if n.is_empty() { None } else { Some(n) }
}

/// PNG のバイト列を、長い辺 ICON_PX 以下に縮めた RGBA にする（幅・高さ・画素）
fn decode_icon(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Png)
        .map_err(|e| e.to_string())?;
    let img = if img.width() > ICON_PX || img.height() > ICON_PX {
        img.thumbnail(ICON_PX, ICON_PX)
    } else {
        img
    };
    let rgba = img.to_rgba8();
    Ok((rgba.width(), rgba.height(), rgba.into_raw()))
}

/// 声の一覧の 1 件：フォルダ名と、任意の表示名・画像
struct VoiceMeta {
    display: Option<String>,
    icon: Option<egui::TextureHandle>,
}

impl VoiceMeta {
    fn load(ctx: &egui::Context, dir: &Path) -> Self {
        let display = std::fs::read_to_string(dir.join(DISPLAY_FILE))
            .ok()
            .and_then(|t| parse_display_name(&t));
        let icon_path = dir.join(ICON_FILE);
        let icon = std::fs::metadata(&icon_path)
            .ok()
            .filter(|m| m.is_file() && m.len() <= ICON_MAX_BYTES)
            .and_then(|_| std::fs::read(&icon_path).ok())
            .and_then(|b| match decode_icon(&b) {
                Ok(v) => Some(v),
                Err(e) => {
                    eprintln!("画像を読めない（{}）: {e}", icon_path.display());
                    None
                }
            })
            .map(|(w, h, px)| {
                let img = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &px);
                ctx.load_texture(
                    format!("voice-icon:{}", dir.display()),
                    img,
                    egui::TextureOptions::LINEAR,
                )
            });
        Self { display, icon }
    }
}

fn load_voice_meta(
    ctx: &egui::Context,
    models_dir: &Path,
    voices: &[String],
) -> std::collections::HashMap<String, VoiceMeta> {
    voices
        .iter()
        .map(|v| {
            (
                v.clone(),
                VoiceMeta::load(ctx, &models_dir.join("voices").join(v)),
            )
        })
        .collect()
}

// ---------------------------------------------------------------- 見た目

/// 配色（暗い背景が基本）
mod theme {
    use eframe::egui::Color32;
    pub const BG: Color32 = Color32::from_rgb(0x12, 0x14, 0x18);
    pub const CARD: Color32 = Color32::from_rgb(0x1b, 0x1e, 0x24);
    pub const CARD_LINE: Color32 = Color32::from_rgb(0x2a, 0x2e, 0x37);
    pub const FIELD: Color32 = Color32::from_rgb(0x24, 0x28, 0x30);
    pub const FIELD_HOVER: Color32 = Color32::from_rgb(0x2c, 0x31, 0x3b);
    pub const TEXT: Color32 = Color32::from_rgb(0xe8, 0xea, 0xee);
    pub const MUTED: Color32 = Color32::from_rgb(0xa0, 0xa7, 0xb5);
    pub const ACCENT: Color32 = Color32::from_rgb(0x5b, 0x8c, 0xff);
    pub const ACCENT_DIM: Color32 = Color32::from_rgb(0x2b, 0x3d, 0x6b);
    pub const GOOD: Color32 = Color32::from_rgb(0x3d, 0xd6, 0x8c);
    pub const WARN: Color32 = Color32::from_rgb(0xf5, 0xb0, 0x41);
    pub const BAD: Color32 = Color32::from_rgb(0xf2, 0x5f, 0x5c);
    // 操作できない部品の、選ばれた・塗った所の色（アクセントの青のままだと、薄くしても操作できるように見えるため）。
    // 描くときに disabled_alpha（0.5）でさらに薄くなり、カードの上では約 (66,71,80)・つまみは約 (82,87,96) になる
    pub const DISABLED_FILL: Color32 = Color32::from_rgb(0x6a, 0x70, 0x7c);
    pub const DISABLED_KNOB: Color32 = Color32::from_rgb(0x8a, 0x90, 0x9c);
}

const BOLD: &str = "bold";

fn setup_fonts(ctx: &egui::Context) {
    // 日本語を出すため、Windows の游ゴシック（無ければメイリオ）を読み込む。フォントは同梱しない
    let mut fonts = egui::FontDefinitions::default();
    let fonts_dir =
        PathBuf::from(std::env::var_os("WINDIR").unwrap_or_else(|| "C:\\Windows".into()))
            .join("Fonts");
    let pairs = [
        (fonts_dir.join("YuGothM.ttc"), fonts_dir.join("YuGothB.ttc")),
        (fonts_dir.join("meiryo.ttc"), fonts_dir.join("meiryob.ttc")),
    ];
    for (regular, bold) in pairs {
        let Ok(r) = std::fs::read(regular) else {
            continue;
        };
        // 游ゴシックは上の余白が小さく、欄の中で文字が上に寄って見えるので、描く位置を少し下げる（文字の大きさの 12%）
        let tweak = || egui::FontTweak {
            y_offset_factor: 0.12,
            ..Default::default()
        };
        fonts.font_data.insert(
            "jp".into(),
            std::sync::Arc::new(egui::FontData::from_owned(r).tweak(tweak())),
        );
        for fam in [FontFamily::Proportional, FontFamily::Monospace] {
            fonts
                .families
                .entry(fam)
                .or_default()
                .insert(0, "jp".into());
        }
        let bold_name = if let Ok(b) = std::fs::read(bold) {
            fonts.font_data.insert(
                "jp_bold".into(),
                std::sync::Arc::new(egui::FontData::from_owned(b).tweak(tweak())),
            );
            "jp_bold"
        } else {
            "jp"
        };
        let mut fam = vec![bold_name.to_string()];
        fam.extend(
            fonts
                .families
                .get(&FontFamily::Proportional)
                .cloned()
                .unwrap_or_default(),
        );
        fonts.families.insert(FontFamily::Name(BOLD.into()), fam);
        break;
    }
    if !fonts.families.contains_key(&FontFamily::Name(BOLD.into())) {
        let p = fonts
            .families
            .get(&FontFamily::Proportional)
            .cloned()
            .unwrap_or_default();
        fonts.families.insert(FontFamily::Name(BOLD.into()), p);
    }
    ctx.set_fonts(fonts);
}

fn setup_style(ctx: &egui::Context) {
    use theme::*;
    let mut v = egui::Visuals::dark();
    v.panel_fill = BG;
    v.window_fill = CARD;
    v.extreme_bg_color = FIELD;
    v.faint_bg_color = CARD;
    // 文字の色は固定しない（固定すると、操作できない部品の文字も白いままになる）
    v.override_text_color = None;
    v.selection.bg_fill = ACCENT;
    v.selection.stroke = Stroke::new(1.0, Color32::WHITE);
    v.hyperlink_color = ACCENT;
    v.window_corner_radius = CornerRadius::same(12);
    v.menu_corner_radius = CornerRadius::same(10);
    v.window_stroke = Stroke::new(1.0, CARD_LINE);
    let r = CornerRadius::same(8);
    for w in [
        &mut v.widgets.noninteractive,
        &mut v.widgets.inactive,
        &mut v.widgets.hovered,
        &mut v.widgets.active,
        &mut v.widgets.open,
    ] {
        w.corner_radius = r;
    }
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, CARD_LINE);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, MUTED);
    v.widgets.inactive.bg_fill = FIELD;
    v.widgets.inactive.weak_bg_fill = FIELD;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, CARD_LINE);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT);
    v.widgets.hovered.bg_fill = FIELD_HOVER;
    v.widgets.hovered.weak_bg_fill = FIELD_HOVER;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT_DIM);
    v.widgets.hovered.fg_stroke = Stroke::new(1.0, TEXT);
    v.widgets.hovered.expansion = 0.0;
    v.widgets.active.bg_fill = ACCENT_DIM;
    v.widgets.active.weak_bg_fill = ACCENT_DIM;
    v.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT);
    v.widgets.active.fg_stroke = Stroke::new(1.0, TEXT);
    v.widgets.active.expansion = 0.0;
    v.widgets.open.bg_fill = FIELD_HOVER;
    v.widgets.open.weak_bg_fill = FIELD_HOVER;
    v.slider_trailing_fill = true;
    // 操作できない部品は、文字・塗りまではっきり薄くする（ドロップダウンの文字が白いまま見えないように）
    v.disabled_alpha = 0.5;
    ctx.set_visuals(v);

    ctx.all_styles_mut(|s| {
        s.text_styles = [
            (
                TextStyle::Heading,
                FontId::new(20.0, FontFamily::Name(BOLD.into())),
            ),
            (TextStyle::Body, FontId::proportional(14.5)),
            (TextStyle::Button, FontId::proportional(14.5)),
            (TextStyle::Small, FontId::proportional(12.0)),
            (TextStyle::Monospace, FontId::monospace(13.5)),
        ]
        .into();
        s.spacing.item_spacing = Vec2::new(10.0, 10.0);
        s.spacing.button_padding = Vec2::new(12.0, 7.0);
        s.spacing.interact_size = Vec2::new(40.0, 30.0);
        s.spacing.slider_width = 260.0;
        s.spacing.combo_height = 320.0;
    });
}

/// 角の丸いカード。見出しつきで、最低の高さ（外側の大きさ、px。0 は指定なし）を指定できる。戻り値の 2 つ目は、描いたカードの外側の高さ
fn card_h<R>(
    ui: &mut egui::Ui,
    title: &str,
    sub: Option<&str>,
    min_h: f32,
    body: impl FnOnce(&mut egui::Ui) -> R,
) -> (R, f32) {
    // 中身の幅は、枠の外で決める（列の幅 − 左右の余白 18px×2 − 枠線）。中の物がはみ出しても列を超えない
    let inner_w = (ui.available_width() - 38.0).max(200.0);
    let r = egui::Frame::new()
        .fill(theme::CARD)
        .stroke(Stroke::new(1.0, theme::CARD_LINE))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(Margin::symmetric(18, 16))
        .show(ui, |ui| {
            ui.set_width(inner_w);
            ui.set_max_width(inner_w);
            // カードの中の行の間隔は 12px（カードの間の CARD_GAP を引き継がない）
            ui.spacing_mut().item_spacing.y = CARD_INNER_GAP;
            // 外側の高さ min_h から、上下の余白（16px×2）と枠線を引いた分を、中身の最低の高さにする
            if min_h > 0.0 {
                ui.set_min_height((min_h - 34.0).max(0.0));
            }
            let top = ui.cursor().top();
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(title)
                        .family(FontFamily::Name(BOLD.into()))
                        .size(15.5)
                        .color(theme::TEXT),
                );
                if let Some(s) = sub {
                    ui.label(RichText::new(s).size(12.5).color(theme::MUTED));
                }
            });
            ui.add_space(4.0);
            let out = body(ui);
            // 中身そのものの高さ（最低の高さで伸ばした分は含めない。縮むときにも追えるように）
            // カーソルは最後の部品の下に行の間隔を足した位置にあるので、その分を引く
            (out, ui.cursor().top() - top - ui.spacing().item_spacing.y)
        });
    let (out, content_h) = r.inner;
    (out, content_h + 34.0)
}

/// カードの間の間隔（縦・横、px）
const CARD_GAP: f32 = 16.0;
/// カードの中の行の間隔（px）
const CARD_INNER_GAP: f32 = 12.0;
const LABEL_W: f32 = 132.0;
const ROW_H: f32 = 32.0;
// 数値の欄の幅。ノイズゲートの「0.016」（5 文字）が入る幅にして、全行で揃える
const VALUE_W: f32 = 64.0;

// 隣の列に高さをそろえて伸ばしたカードで、行の間 1 か所に配る量の上限（px）。残りはカードの下に残す。
// 足した後の行の間隔が、ほかのカードの行の間隔を目立って超えない値にする
const AUDIO_GAP_MAX: f32 = 4.0;
// 「声の設定」は元の行の間隔がほかのカードと同じなので配らない（配ると、開いた状態の行の間隔がほかのカードとずれる）
const VOICE_GAP_MAX: f32 = 0.0;

/// 伸ばしたカードの、行の間 1 か所に足す量（px）。min_h は伸ばした後の外側の高さ（0 は伸ばさない）、natural は自然な高さ
fn stretch_gap(min_h: f32, natural: f32, gaps: f32, max: f32) -> f32 {
    if min_h > 0.0 {
        ((min_h - natural) / gaps).clamp(0.0, max).floor()
    } else {
        0.0
    }
}

/// 声のモデルの欄の左に出す画像の大きさ（px）
const VOICE_ICON: f32 = 28.0;

/// 声の画像を描く場所：横は先に取った場所（slot）の中央、縦は横のドロップダウンの枠（combo）の中央にそろえる
fn icon_rect(slot: egui::Rect, combo: egui::Rect) -> egui::Rect {
    egui::Rect::from_center_size(
        egui::pos2(slot.center().x, combo.center().y),
        Vec2::splat(VOICE_ICON),
    )
}

/// 左に項目名（縦の中央）、右に操作を置く 1 行。hint はマウスを乗せたときの説明
fn field_row(ui: &mut egui::Ui, label: &str, hint: Option<&str>, add: impl FnOnce(&mut egui::Ui)) {
    field_row_dy(ui, LABEL_DY_FIELD, label, hint, add);
}

// 項目名を行の中央から下げる量（px）。右の部品の高さと並べ方で、その縦の中心が変わるため、種類ごとに決める
// （右の部品の縦の中心と、項目名の文字の中心がそろう値）。
// ドロップダウン：中心は行の中央より約 5px 下。フォント側でも約 2px 下げているので 4px
const LABEL_DY_FIELD: f32 = 4.0;
// スライダーと数値の欄：右から並べるので、さらに約 2px 下
const LABEL_DY_SLIDER: f32 = 6.0;
// 枠のある切り替え（セグメント）：枠の分だけ背が高く、約 2.5px 下
const LABEL_DY_SEG: f32 = 6.5;
// トグル：背が低く、上に寄る
const LABEL_DY_TOGGLE: f32 = 1.5;

/// field_row の、項目名を下げる量（px。LABEL_DY_*）を指定できる版
fn field_row_dy(
    ui: &mut egui::Ui,
    dy: f32,
    label: &str,
    hint: Option<&str>,
    add: impl FnOnce(&mut egui::Ui),
) {
    let enabled = ui.is_enabled();
    field_row_en(ui, dy, label, hint, enabled, add);
}

/// field_row_dy の、項目名を暗くするか（enabled = false で暗くする）を指定できる版。行の中の一部の部品だけを
/// 使えない状態にするときに使う（「変換後の声を聞く」：トグルは使えないが、補足の文は明るいまま読ませる）
fn field_row_en(
    ui: &mut egui::Ui,
    dy: f32,
    label: &str,
    hint: Option<&str>,
    enabled: bool,
    add: impl FnOnce(&mut egui::Ui),
) {
    ui.horizontal(|ui| {
        ui.set_min_height(ROW_H);
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(LABEL_W, ROW_H), egui::Sense::hover());
        let col = if enabled && ui.is_enabled() {
            theme::MUTED
        } else {
            theme::MUTED.gamma_multiply(0.5)
        };
        ui.painter().text(
            rect.left_center() + Vec2::new(0.0, dy),
            egui::Align2::LEFT_CENTER,
            label,
            FontId::proportional(14.5),
            col,
        );
        if let Some(h) = hint {
            resp.on_hover_text(h);
        }
        add(ui);
    });
}

/// スライダーの行：スライダーは残りの幅いっぱい、数値の欄は右端にそろえる。
/// trailing は数値の欄の左に置く物（右から並ぶので、左に出したい物ほど後に追加する）
fn slider_row(
    ui: &mut egui::Ui,
    label: &str,
    hint: Option<&str>,
    v: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    decimals: usize,
    step: Option<f64>,
    trailing: impl FnOnce(&mut egui::Ui) -> bool,
) -> bool {
    slider_row_blocked(ui, label, hint, v, range, decimals, step, None, trailing)
}

/// 「処理の状況」の、途切れがあったときの要約。fits（1 行に入るか）が真になる最初の形を返す。
/// 長い形から順に、項目名を短くする。どれも入らなければ、項目の切れ目で 2 行に分ける（項目の途中や「0）」だけで折り返さないように）
fn glitch_summary(
    overruns: u64,
    underrun_samples: u64,
    skipped_blocks: u64,
    fits: impl Fn(&str) -> bool,
) -> String {
    let (o, u, s) = (overruns, underrun_samples, skipped_blocks);
    let cands = [
        format!("途切れあり（間に合わない {o} 回・出力の不足 {u} サンプル・捨てたブロック {s}）"),
        format!("途切れあり（間に合わない {o} 回・出力の不足 {u} サンプル・捨てた {s}）"),
        format!("途切れあり（間に合わない {o} 回・不足 {u} サンプル・捨てた {s}）"),
    ];
    for c in &cands {
        if fits(c) {
            return c.clone();
        }
    }
    format!("途切れあり（間に合わない {o} 回・\n出力の不足 {u} サンプル・捨てたブロック {s}）")
}

/// 「入力の音量（倍）」が、入力の自動音量のために使えないときの理由
const AGC_BLOCK_NOTE: &str = "自動音量がオンの間は使えません";
const AGC_BLOCK_HOVER: &str = "詳細設定の「入力の自動音量」がオンの間は、自動音量が入力の音量を決めるので使えません。オフにすると使えます";

/// 別の設定のために使えない行の、理由の表示。note はスライダーの場所に出す短い文、hover はマウスを乗せたときの説明
#[derive(Clone, Copy)]
struct Blocked<'a> {
    note: &'a str,
    hover: &'a str,
}

/// slider_row の、別の設定のために使えない（blocked）ときに理由を出せる版。使えない間は、スライダーの場所に理由の短い文を
/// 明るいまま出し（「変換後の声を聞く」の補足と同じ扱い）、数値の欄は操作できない表示にする。行の高さは変えない
fn slider_row_blocked(
    ui: &mut egui::Ui,
    label: &str,
    hint: Option<&str>,
    v: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    decimals: usize,
    step: Option<f64>,
    blocked: Option<Blocked<'_>>,
    trailing: impl FnOnce(&mut egui::Ui) -> bool,
) -> bool {
    let mut changed = false;
    let enabled = ui.is_enabled() && blocked.is_none();
    field_row_en(ui, LABEL_DY_SLIDER, label, hint, enabled, |ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(ui.available_width(), ROW_H),
            egui::Layout::right_to_left(egui::Align::Center),
            |ui| {
                let speed = step.unwrap_or(0.01);
                let mut dv = egui::DragValue::new(v)
                    .range(range.clone())
                    .fixed_decimals(decimals)
                    .speed(speed);
                if let Some(s) = step {
                    dv = dv.speed(s * 0.2);
                }
                let r = ui
                    .add_enabled_ui(blocked.is_none(), |ui| ui.add_sized([VALUE_W, 28.0], dv))
                    .inner;
                if let Some(b) = blocked {
                    let _ = r.on_disabled_hover_text(b.hover);
                } else {
                    changed |= r.changed();
                }
                changed |= trailing(ui);
                if let Some(b) = blocked {
                    // 理由の文は左から並べ、入りきらなければ「…」で切る（全文はマウスを乗せると出る）
                    ui.allocate_ui_with_layout(
                        Vec2::new(ui.available_width(), ROW_H),
                        egui::Layout::left_to_right(egui::Align::Center),
                        |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(b.note).size(12.5).color(theme::MUTED),
                                )
                                .truncate(),
                            )
                            .on_hover_text(b.hover);
                        },
                    );
                    return;
                }
                ui.spacing_mut().slider_width = (ui.available_width() - 8.0).max(60.0);
                let mut s = egui::Slider::new(v, range).show_value(false);
                if let Some(st) = step {
                    s = s.step_by(st);
                }
                ui.scope(|ui| {
                    if !ui.is_enabled() {
                        disabled_slider_visuals(ui.visuals_mut());
                    }
                    changed |= ui.add(s).changed();
                });
            },
        );
    });
    changed
}

/// 操作できないスライダーの色：塗りとつまみを灰色にし、つまみの縁を消す。操作できない部品は全体が
/// disabled_alpha（0.5）で薄くなるので、灰色の上にさらに半分の濃さになる。スライダーだけの scope で使う
/// （noninteractive の色を変えるので、数値の欄の文字などに及ばないように）
fn disabled_slider_visuals(v: &mut egui::Visuals) {
    v.selection.bg_fill = theme::DISABLED_FILL;
    v.widgets.noninteractive.bg_fill = theme::DISABLED_KNOB;
    v.widgets.noninteractive.fg_stroke = Stroke::NONE;
}

/// デバイス名を、fits が真になる長さまで「…」で縮める。Windows のデバイス名は「名前 (ドライバーなど)」の形が多く、
/// 区別に要るのは前の名前と括弧の中の後ろ（「Virtual Cable」と「Cable A」など）なので、括弧の中の前を先に削る。
/// 括弧の中の先頭の番号（「2- USB Audio」の「2- 」）は残す。前の名前だけでも収まらないときは、真ん中を削る
fn shorten_device_name(name: &str, fits: impl Fn(&str) -> bool) -> String {
    if fits(name) {
        return name.to_string();
    }
    let chars: Vec<char> = name.chars().collect();
    if let (Some(open), true) = (name.find(" ("), name.ends_with(')')) {
        let head = &name[..open];
        let inner: Vec<char> = name[open + 2..name.len() - 1].chars().collect();
        // 先頭の番号（「2- 」）
        let digits = inner.iter().take_while(|c| c.is_ascii_digit()).count();
        let num: String = if digits > 0 && inner.get(digits) == Some(&'-') {
            let n = digits + 1 + usize::from(inner.get(digits + 1) == Some(&' '));
            inner[..n].iter().collect()
        } else {
            String::new()
        };
        let rest = &inner[num.chars().count()..];
        // 括弧の中の後ろを、語の切れ目から 4 文字以上残せるうちは、この形にする
        for k in (4.min(rest.len())..rest.len()).rev() {
            if rest[rest.len() - k - 1] != ' ' {
                continue;
            }
            let tail: String = rest[rest.len() - k..].iter().collect();
            let s = format!("{head} ({num}…{})", tail.trim_start());
            if fits(&s) {
                return s;
            }
        }
    }
    // 真ん中を削る（前を 2/3、後ろを 1/3 残す）
    for keep in (2..chars.len()).rev() {
        let back = keep / 3;
        let front = keep - back;
        let s: String = chars[..front]
            .iter()
            .chain(std::iter::once(&'…'))
            .chain(chars[chars.len() - back..].iter())
            .collect();
        if fits(&s) {
            return s;
        }
    }
    "…".to_string()
}

/// 枠のある切り替え（選ばれた項目をアクセントの色で塗る）。enabled が false の項目は選べず、hint を出す
fn segmented<T: PartialEq + Copy>(
    ui: &mut egui::Ui,
    v: &mut T,
    opts: &[(T, String, bool)],
    disabled_hint: &str,
) -> bool {
    let mut changed = false;
    egui::Frame::new()
        .fill(theme::FIELD)
        .stroke(Stroke::new(1.0, theme::CARD_LINE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                for (val, label, en) in opts {
                    let sel = *v == *val;
                    let col = if sel { Color32::WHITE } else { theme::TEXT };
                    // 操作できない間は、選ばれた項目をアクセントの青でなく灰色で塗る（スライダー・トグルとそろえる）
                    let sel_fill = if *en && ui.is_enabled() {
                        theme::ACCENT
                    } else {
                        theme::DISABLED_FILL
                    };
                    let b = egui::Button::new(RichText::new(label.as_str()).color(col).size(13.5))
                        .fill(if sel { sel_fill } else { Color32::TRANSPARENT })
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(8))
                        .min_size(Vec2::new(54.0, 26.0));
                    let r = ui.add_enabled(*en, b);
                    let r = if *en {
                        r
                    } else {
                        r.on_disabled_hover_text(disabled_hint)
                    };
                    if r.clicked() && !sel {
                        *v = *val;
                        changed = true;
                    }
                }
            });
        });
    changed
}

fn hint_text(ui: &mut egui::Ui, t: &str) {
    ui.label(RichText::new(t).size(12.5).color(theme::MUTED));
}

/// オン・オフの切り替え（スイッチの形）。オンはアクセントの色の地に白いつまみ（右）、オフは枠つきの暗い地に灰色のつまみ（左）。
/// オフでもつまみが白いとオンと見分けにくいので、つまみの色もオン・オフで変える
fn toggle(ui: &mut egui::Ui, on: &mut bool) -> egui::Response {
    let size = Vec2::new(44.0, 24.0);
    let (rect, mut resp) = ui.allocate_exact_size(size, egui::Sense::click());
    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    if ui.is_rect_visible(rect) {
        let t = ui.ctx().animate_bool(resp.id, *on);
        // 操作できない間は、オンの地をアクセントの青でなく灰色にする（スライダーの塗りとそろえる）
        let (on_bg, on_knob) = if ui.is_enabled() {
            (theme::ACCENT, Color32::WHITE)
        } else {
            (theme::DISABLED_FILL, theme::DISABLED_KNOB)
        };
        let bg = lerp_color(theme::FIELD_HOVER, on_bg, t);
        let r = rect.height() / 2.0;
        ui.painter().rect_filled(rect, r, bg);
        // オフの間だけ枠を出す（地が暗く、カードに溶けないように）
        if t < 1.0 {
            let line = Color32::from_rgb(0x3a, 0x40, 0x4c).gamma_multiply(1.0 - t);
            ui.painter()
                .rect_stroke(rect, r, Stroke::new(1.0, line), egui::StrokeKind::Inside);
        }
        let cx = egui::lerp((rect.left() + r)..=(rect.right() - r), t);
        let knob = lerp_color(theme::MUTED, on_knob, t);
        ui.painter()
            .circle_filled(egui::pos2(cx, rect.center().y), r - 4.0, knob);
    }
    resp
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let f = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgb(f(a.r(), b.r()), f(a.g(), b.g()), f(a.b(), b.b()))
}

/// 音量のメーター（-60〜0 dB）
fn level_meter(ui: &mut egui::Ui, label: &str, db: f32, active: bool) {
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(40.0, 18.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_min_width(40.0);
                ui.label(RichText::new(label).size(12.5).color(theme::MUTED));
            },
        );
        let w = (ui.available_width() - 64.0).max(80.0);
        let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 10.0), egui::Sense::hover());
        let p = ui.painter();
        p.rect_filled(rect, 5.0, theme::FIELD);
        if active {
            let t = ((db + 60.0) / 60.0).clamp(0.0, 1.0);
            let col = if db > -3.0 {
                theme::BAD
            } else if db > -12.0 {
                theme::WARN
            } else {
                theme::GOOD
            };
            let mut fill = rect;
            fill.set_width(rect.width() * t);
            if t > 0.0 {
                p.rect_filled(fill, 5.0, col);
            }
        }
        let txt = if active && db > -119.0 {
            format!("{db:.0} dB")
        } else {
            "—".into()
        };
        ui.label(
            RichText::new(txt)
                .size(12.5)
                .monospace()
                .color(theme::MUTED),
        );
    });
}

/// 「処理時間（平均）」のタイルの値・単位・補足と、値があるか。
/// 無音の間は推論を止めるので、開始してから一度も推論していない間は「休み中」と出す（0.0 と出さない）。
/// 一度でも推論した後に止めている間は、直近の値（変換のスレッドが残す）を出し、補足で休み中と分かるようにする
fn proc_tile(st: &LiveStatus, running: bool) -> (String, &'static str, String, bool) {
    if !running {
        return ("—".into(), "ms", "最大 —".into(), false);
    }
    if st.inferred_blocks == 0 {
        return ("休み中".into(), "", "声が来ると測ります".into(), false);
    }
    let note = if st.idle_now {
        format!("休み中・直前 最大 {:.1} ms", st.proc_ms_max)
    } else {
        format!("最大 {:.1} ms", st.proc_ms_max)
    };
    (format!("{:.1}", st.proc_ms_avg), "ms", note, true)
}

/// 数値を大きく見せるタイル。戻り値はタイル全体（マウスを乗せたときの説明を付けるため）
fn stat_tile(
    ui: &mut egui::Ui,
    width: f32,
    label: &str,
    value: String,
    unit: &str,
    color: Color32,
    note: Option<String>,
) -> egui::Response {
    egui::Frame::new()
        .fill(theme::FIELD)
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            // 親が横並びでも、タイルの中は縦に並べる
            ui.vertical(|ui| {
                ui.set_width(width);
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.label(RichText::new(label).size(12.0).color(theme::MUTED));
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.label(
                        RichText::new(value)
                            .size(22.0)
                            .family(FontFamily::Name(BOLD.into()))
                            .color(color),
                    );
                    ui.label(RichText::new(unit).size(12.5).color(theme::MUTED));
                });
                if let Some(n) = note {
                    ui.add(
                        egui::Label::new(RichText::new(n).size(11.5).color(theme::MUTED))
                            .truncate(),
                    );
                }
            });
        })
        .response
}

/// 処理時間の、ブロック長に対する割合のバー
fn budget_bar(ui: &mut egui::Ui, avg: f64, max: f64, block: f64) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 8.0), egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 4.0, theme::FIELD);
    if block <= 0.0 {
        return;
    }
    let ra = (avg / block).clamp(0.0, 1.0) as f32;
    let rm = (max / block).clamp(0.0, 1.0) as f32;
    let col = if rm > 0.9 {
        theme::BAD
    } else if rm > 0.7 {
        theme::WARN
    } else {
        theme::GOOD
    };
    let mut f = rect;
    f.set_width(rect.width() * ra);
    if ra > 0.0 {
        p.rect_filled(f, 4.0, col);
    }
    if max <= 0.0 {
        return; // 最大がまだ無いとき（停止中・開始直後）は縦線を描かない
    }
    let x = rect.left() + rect.width() * rm;
    p.line_segment(
        [
            egui::pos2(x, rect.top() - 2.0),
            egui::pos2(x, rect.bottom() + 2.0),
        ],
        Stroke::new(2.0, theme::TEXT),
    );
}

fn pill(ui: &mut egui::Ui, text: &str, color: Color32) {
    egui::Frame::new()
        .fill(color.gamma_multiply(0.16))
        .corner_radius(CornerRadius::same(255))
        .inner_margin(Margin::symmetric(12, 5))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 7.0;
                let rtl = ui.layout().prefer_right_to_left();
                let dot = |ui: &mut egui::Ui| {
                    let (r, _) = ui.allocate_exact_size(Vec2::splat(9.0), egui::Sense::hover());
                    ui.painter().circle_filled(r.center(), 4.5, color);
                };
                // 親が右から並べる配置でも、点を文字の左に出す
                if !rtl {
                    dot(ui);
                }
                ui.label(
                    RichText::new(text)
                        .size(13.5)
                        .color(color)
                        .family(FontFamily::Name(BOLD.into())),
                );
                if rtl {
                    dot(ui);
                }
            });
        });
}

fn big_button(text: &str, fill: Color32) -> egui::Button<'static> {
    egui::Button::new(
        RichText::new(text.to_string())
            .size(16.0)
            .color(Color32::WHITE)
            .family(FontFamily::Name(BOLD.into())),
    )
    .fill(fill)
    .stroke(Stroke::NONE)
    .corner_radius(CornerRadius::same(12))
    .min_size(Vec2::new(150.0, 44.0))
}

fn notice(ui: &mut egui::Ui, color: Color32, text: &str) {
    egui::Frame::new()
        .fill(color.gamma_multiply(0.12))
        .stroke(Stroke::new(1.0, color.gamma_multiply(0.5)))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(text).color(color));
        });
}

// ---------------------------------------------------------------- アプリ

enum RunState {
    Stopped,
    Starting(Receiver<Result<Live, String>>),
    Running(Live),
    /// 止めている途中（スレッドの終了を別のスレッドで待つ。画面は固めない）
    Stopping(std::thread::JoinHandle<()>),
}

struct App {
    s: Settings,
    env: Option<Environment>,
    env_error: Option<String>,
    inputs: Vec<DeviceInfo>,
    outputs: Vec<DeviceInfo>,
    voices: Vec<String>,
    /// 声ごとの表示名・画像（声のフォルダ名ごと）
    voice_meta: std::collections::HashMap<String, VoiceMeta>,
    /// 変換中に選んだ、切り替え待ちの声（フォルダ名）。差し替わるまで、s.voice は今の声のまま
    pending_voice: Option<String>,
    gpus: Vec<(i32, String)>,
    run: RunState,
    status: LiveStatus,
    error: Option<String>,
    bypass: bool,
    show_advanced: bool,
    show_perf_more: bool,
    /// 2 列のとき、上の段（声の設定・処理の状況）の高さをそろえる：そろえる高さと、前の描画で測った自然な高さ（左・右）
    row0_target: f32,
    row0_natural: [f32; 2],
    /// 2 列のとき、下の段のオーディオのカードを伸ばす高さ（外側、0 は伸ばさない）・その自然な高さ・今回の描画で測った伸ばしたい高さ
    row1_target: f32,
    row1_natural: f32,
    row1_want: f32,
    /// 詳細設定を開いているとき、「出力とモニター」のカードを伸ばす高さ（外側、0 は伸ばさない）とその自然な高さ。
    /// オーディオのカードの方が自然に長いときは、こちらを伸ばして下端をそろえる
    out_target: f32,
    out_natural: f32,
    out_want: f32,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        setup_fonts(&cc.egui_ctx);
        setup_style(&cc.egui_ctx);
        let (s, settings_error) = load_settings();
        let (env, env_error) = match init_ort(None) {
            Ok(e) => (Some(e), None),
            Err(e) => (None, Some(format!("ONNX Runtime を読み込めません: {e:#}"))),
        };
        let gpus = list_gpus();
        let voices = list_voices(&s.models_dir);
        let voice_meta = load_voice_meta(&cc.egui_ctx, &s.models_dir, &voices);
        let mut app = Self {
            voices,
            voice_meta,
            pending_voice: None,
            gpus,
            s,
            env,
            env_error,
            inputs: list_devices(true).unwrap_or_default(),
            outputs: list_devices(false).unwrap_or_default(),
            run: RunState::Stopped,
            status: LiveStatus::default(),
            error: settings_error,
            bypass: false,
            show_advanced: false,
            show_perf_more: false,
            row0_target: 0.0,
            row0_natural: [0.0; 2],
            row1_target: 0.0,
            row1_natural: 0.0,
            out_target: 0.0,
            out_natural: 0.0,
            out_want: 0.0,
            row1_want: 0.0,
        };
        if !app.voices.contains(&app.s.voice) {
            // 覚えていた声が無い：一覧の最初の声にし、その声の値を覚えていれば戻す
            let first = app.voices.first().cloned().unwrap_or_default();
            let p = app.s.profile_for(&first);
            app.s.voice = first;
            app.s.apply_profile(&p);
        }
        // GPU は名前で覚える。未設定・見つからないときは、最初の GPU を既定にする。
        // nvidia-smi が使えず一覧が仮の物（"GPU 0"）のときは、覚えていた名前を消さない
        let gpu_list_real = !(app.gpus.len() == 1 && app.gpus[0].1 == "GPU 0");
        if gpu_list_real && !app.gpus.iter().any(|(_, n)| *n == app.s.gpu_name) {
            app.s.gpu_name = app.gpus.first().map(|(_, n)| n.clone()).unwrap_or_default();
        }
        app
    }

    fn start(&mut self) {
        let Some(env) = self.env.clone() else { return };
        if !matches!(self.run, RunState::Stopped) {
            return;
        }
        // デバイスの一覧を取り直す（起動の後に挿した機器も見つけるため）
        self.inputs = list_devices(true).unwrap_or_default();
        self.outputs = list_devices(false).unwrap_or_default();
        // GPU の名前が一覧に無い（nvidia-smi が使えないなど）なら、違う GPU で黙って動かないよう止める
        let Some(gpu) = self
            .gpus
            .iter()
            .find(|(_, n)| *n == self.s.gpu_name)
            .map(|(i, _)| *i)
        else {
            self.error = Some(format!(
                "GPU「{}」が見つかりません。「詳細設定」で GPU を選び直してください。",
                self.s.gpu_name
            ));
            return;
        };
        // 保存してあったデバイスが今は無い（USB マイクを外したなど）なら、開く前に知らせる
        let missing = |id: &Option<String>, list: &[DeviceInfo]| {
            id.as_ref()
                .is_some_and(|id| !list.iter().any(|d| &d.id == id))
        };
        for (id, list, what) in [
            (&self.s.input_id, &self.inputs, "入力（マイク）"),
            (&self.s.output_id, &self.outputs, "出力"),
            (&self.s.monitor_id, &self.outputs, "モニターの出力先"),
        ] {
            if missing(id, list) {
                self.error = Some(format!(
                    "{what}のデバイスが見つかりません。つなぎ直すか、選び直してください。"
                ));
                return;
            }
        }
        // 入力と出力（またはモニター）が同じ仮想ケーブルの出口と入口だと、変換した声が入力に戻ってループする。開く前に止める。
        let name = |id: &Option<String>, list: &[DeviceInfo]| {
            id.as_ref()
                .and_then(|id| list.iter().find(|d| &d.id == id).map(|d| d.name.clone()))
        };
        let in_name = name(&self.s.input_id, &self.inputs);
        for (id, what) in [
            (&self.s.output_id, "出力"),
            (&self.s.monitor_id, "モニターの出力先"),
        ] {
            if let (Some(i), Some(o)) = (&in_name, name(id, &self.outputs)) {
                if is_cable_loop(i, &o) {
                    self.error = Some(format!(
                        "入力（{i}）と{what}（{o}）が同じ仮想ケーブルの両端です。変換した声が入力に戻ってループします。入力はマイクを選んでください。"
                    ));
                    return;
                }
            }
        }
        // 設定ファイルの値で、クロスフェードがブロック長を超えていたら合わせる
        self.s.crossfade_ms = self.s.crossfade_ms.min(self.s.block_ms);
        self.status = LiveStatus::default();
        self.pending_voice = None;
        let s = &self.s;
        let params = StreamParams {
            block_ms: s.block_ms,
            crossfade_ms: s.crossfade_ms,
            sola_ms: s.sola_ms,
            tail_margin: (s.tail_margin_ms / 10) as usize,
            extra_ms: s.extra_ms,
            key: s.key,
            index_rate: s.index_rate,
            protect: s.protect,
            fp16: s.fp16,
            gate_threshold: s.gate_threshold,
            rms_mix: 1.0 - s.volume_follow,
            input_gain: s.input_gain,
            idle_skip: s.idle_skip,
            ..StreamParams::default()
        };
        let cfg = LiveConfig {
            base_dir: s.models_dir.join("base"),
            voice_dir: s.models_dir.join("voices").join(&s.voice),
            device: Device::Cuda(gpu),
            input_id: s.input_id.clone(),
            output_id: s.output_id.clone(),
            monitor_id: s.monitor_id.clone(),
            params,
            prefill_ms: s.prefill_ms,
            low_latency: s.low_latency,
            out_target_periods: 2,
            measure_loop: false,
            record_out: None,
            auto_block: s.auto_block,
            // 開始の直後から、今の音量・素通しで鳴らす
            out_gain: s.out_gain,
            monitor_gain: if s.monitor_on && s.monitor_id.is_some() {
                s.monitor_gain
            } else {
                0.0
            },
            bypass: self.bypass,
            denoise: s.denoise,
            agc: s.agc,
            agc_max_gain: s.agc_max_gain,
        };
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            // 受け取り手（画面）が先に閉じても、送れなかった Live は Drop で止まる
            let _ = tx.send(Live::start(env, cfg).map_err(|e| format!("{e:#}")));
        });
        self.error = None;
        self.run = RunState::Starting(rx);
        if let Err(e) = save_settings(&self.s) {
            self.error = Some(e);
        }
    }

    /// 止める。スレッドの終了は別のスレッドで待つ（切り替えの途中などで 1 秒前後かかっても画面は固まらない）
    fn stop(&mut self) {
        // 変換中のときだけ止める。起動中・停止中の状態は捨てずにそのまま残す
        self.run = match std::mem::replace(&mut self.run, RunState::Stopped) {
            RunState::Running(live) => RunState::Stopping(std::thread::spawn(move || live.stop())),
            other => other,
        };
        self.status = LiveStatus::default();
        // 切り替え待ちの声は捨てる（今の声のまま止める）
        self.pending_voice = None;
    }

    /// 声の表示：表示名があれば表示名、無ければフォルダ名
    fn voice_label(&self, v: &str) -> String {
        self.voice_meta
            .get(v)
            .and_then(|m| m.display.clone())
            .unwrap_or_else(|| v.to_string())
    }

    /// 声を選んだ。停止中はすぐ切り替えて、その声の値に戻す。変換中は裏での切り替えを頼む（差し替わるまでは今の声のまま。
    /// 差し替わったら `follow_voice_swap` で値も切り替える）
    fn choose_voice(&mut self, v: String) {
        match &self.run {
            RunState::Stopped => {
                self.s.select_voice(&v);
                if let Err(e) = save_settings(&self.s) {
                    self.error = Some(e);
                }
            }
            RunState::Running(live) => {
                if v == self.s.voice && self.pending_voice.is_none() {
                    return;
                }
                let p = self.s.profile_for(&v);
                live.controls.request_voice(VoiceSwitch {
                    voice_dir: self.s.models_dir.join("voices").join(&v),
                    key: p.key,
                    index_rate: p.index_rate,
                    protect: p.protect,
                    gate_threshold: p.gate_threshold,
                    rms_mix: 1.0 - p.volume_follow,
                    input_gain: p.input_gain,
                });
                self.pending_voice = if v == self.s.voice { None } else { Some(v) };
            }
            // 起動中・停止中は選べない（部品を使えない状態にしてある）
            _ => {}
        }
    }

    /// 変換中：変換のスレッドが声を差し替えたら、画面の声と声ごとの値も切り替える。失敗したら切り替え待ちを解く
    fn follow_voice_swap(&mut self) {
        let st = &self.status;
        if !st.voice.is_empty() && st.voice != self.s.voice {
            let new = st.voice.clone();
            self.s.select_voice(&new);
            if self.pending_voice.as_deref() == Some(new.as_str()) {
                self.pending_voice = None;
            }
            self.apply_controls();
            if let Err(e) = save_settings(&self.s) {
                self.error = Some(e);
            }
        }
        if let (Some(p), Some((failed, _))) = (&self.pending_voice, &self.status.voice_failed) {
            if p == failed {
                self.pending_voice = None;
            }
        }
    }

    /// 終了の前：止め終わるまで待つ（ORT のセッションを使っているスレッドを残したまま終了しない）
    fn stop_and_wait(&mut self) {
        match std::mem::replace(&mut self.run, RunState::Stopped) {
            RunState::Running(live) => live.stop(),
            RunState::Stopping(h) => {
                let _ = h.join();
            }
            RunState::Starting(rx) => {
                // 起動中なら、起動が終わるのを待って止める（最大 120 秒。受け取った Live はここで捨てられ、Drop で止まる）
                if let Ok(Ok(live)) = rx.recv_timeout(Duration::from_secs(120)) {
                    live.stop();
                }
            }
            RunState::Stopped => {}
        }
        self.status = LiveStatus::default();
    }

    fn apply_controls(&self) {
        if let RunState::Running(live) = &self.run {
            let c = &live.controls;
            c.set_key(self.s.key);
            c.set_index_rate(self.s.index_rate);
            c.set_gate(self.s.gate_threshold, 1.0 - self.s.volume_follow);
            c.set_input_gain(self.s.input_gain);
            c.out_gain
                .store(self.s.out_gain.to_bits(), Ordering::Relaxed);
            let mg = if self.s.monitor_on && self.s.monitor_id.is_some() {
                self.s.monitor_gain
            } else {
                0.0
            };
            c.monitor_gain.store(mg.to_bits(), Ordering::Relaxed);
            c.bypass.store(self.bypass, Ordering::Relaxed);
        }
    }

    fn device_combo(
        ui: &mut egui::Ui,
        id: &str,
        list: &[DeviceInfo],
        sel: &mut Option<String>,
        none_label: &str,
    ) -> bool {
        let before = sel.clone();
        let current = match sel.as_ref() {
            None => none_label.to_string(),
            Some(id) => list
                .iter()
                .find(|d| &d.id == id)
                .map(|d| d.name.clone())
                // 保存してあったデバイスが今は無い（「既定」と見間違えないようにする）
                .unwrap_or_else(|| "⚠ 前回のデバイスが見つかりません".to_string()),
        };
        // 長い名前は欄の幅に収まるよう「…」で縮め、▼ がいつも右端に来るようにする（全体はマウスを乗せると出る）。
        // 縮めるときは、区別に要る前の名前と括弧の中の後ろ（「Loopback Output (…Virtual Cable)」の形）を残す
        let combo_w = ui.available_width().min(380.0);
        let font = egui::TextStyle::Button.resolve(ui.style());
        let ctx = ui.ctx().clone();
        let fits_in = |w: f32| {
            let ctx = ctx.clone();
            let font = font.clone();
            move |s: &str| {
                ctx.fonts_mut(|f| {
                    f.layout_no_wrap(s.to_string(), font.clone(), Color32::WHITE)
                        .size()
                        .x
                }) <= w
            }
        };
        let pad = ui.spacing().button_padding.x * 2.0
            + ui.spacing().icon_width
            + ui.spacing().icon_spacing
            + 6.0;
        let shown = shorten_device_name(&current, fits_in(combo_w - pad));
        let resp = egui::ComboBox::from_id_salt(id)
            .width(combo_w)
            .selected_text(shown)
            .show_ui(ui, |ui| {
                ui.selectable_value(sel, None, none_label);
                let item_fits = fits_in(
                    (ui.available_width().max(combo_w) - ui.spacing().button_padding.x * 2.0 - 4.0)
                        .max(80.0),
                );
                for d in list {
                    ui.selectable_value(
                        sel,
                        Some(d.id.clone()),
                        shorten_device_name(&d.name, &item_fits),
                    )
                    .on_hover_text(&d.name);
                }
            });
        resp.response.on_hover_text(current);
        *sel != before
    }

    fn header(&mut self, ui: &mut egui::Ui, running: bool, starting: bool) {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.label(
                    RichText::new("RustRVC Client")
                        .size(24.0)
                        .family(FontFamily::Name(BOLD.into()))
                        .color(theme::TEXT),
                );
                ui.label(
                    RichText::new("リアルタイム ボイスチェンジャー（RVC v2）")
                        .size(12.5)
                        .color(theme::MUTED),
                );
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let can_start = self.env.is_some() && !self.s.voice.is_empty();
                if running {
                    if ui.add(big_button("■  停止", theme::BAD)).clicked() {
                        self.stop();
                    }
                    if self.bypass {
                        pill(ui, "素通し", theme::WARN);
                    } else {
                        pill(ui, "変換中", theme::GOOD);
                    }
                } else if starting {
                    if matches!(self.run, RunState::Stopping(_)) {
                        ui.add_enabled(false, big_button("停止中…", theme::ACCENT_DIM));
                        pill(ui, "停止中", theme::MUTED);
                    } else {
                        ui.add_enabled(false, big_button("読み込み中…", theme::ACCENT_DIM));
                        pill(ui, "準備中", theme::ACCENT);
                    }
                } else {
                    let r = ui.add_enabled(can_start, big_button("▶  開始", theme::ACCENT));
                    if r.clicked() {
                        self.start();
                    }
                    pill(ui, "停止中", theme::MUTED);
                }
            });
        });
    }

    fn voice_card(&mut self, ui: &mut egui::Ui, locked: bool) -> bool {
        let mut changed = false;
        let min_h = self.row0_target;
        // 右の「処理の状況」に高さをそろえて伸ばした分は、5 行の間（4 か所）に少しだけ配り、残りは下に残す
        const VOICE_GAPS: f32 = 4.0;
        let gap = stretch_gap(min_h, self.row0_natural[0], VOICE_GAPS, VOICE_GAP_MAX);
        // 声は、停止中と変換中に選べる（変換中は裏で切り替える）。起動中・停止の途中は選べない
        let can_pick = matches!(self.run, RunState::Stopped | RunState::Running(_));
        let running = matches!(self.run, RunState::Running(_));
        let mut pick: Option<String> = None;
        let (_, nat) = card_h(
            ui,
            "声の設定",
            if locked {
                Some("変換中は、子音の保護を変更できません")
            } else {
                None
            },
            min_h,
            |ui| {
                // 一覧で選ばれて見える声：切り替え待ちならその声
                let cur = self
                    .pending_voice
                    .clone()
                    .unwrap_or_else(|| self.s.voice.clone());
                ui.add_enabled_ui(can_pick, |ui| {
                field_row(ui, "声のモデル", Some("models\\voices の中のフォルダ。変換中に選ぶと、裏で切り替えます"), |ui| {
                    // 画像がある声は、欄の左に小さく出す。横の場所だけを先に取り、描くのはドロップダウンを置いた後で、
                    // その枠の縦の中心にそろえる（行（ROW_H 32px）の中央に置くと、行の上端から置かれる
                    // ドロップダウンの枠（約 36px）より 2〜2.5px 上にずれるため）
                    let icon = self.voice_meta.get(&cur).and_then(|m| m.icon.clone());
                    let icon_slot = icon.as_ref().map(|_| ui.allocate_exact_size(Vec2::splat(VOICE_ICON), egui::Sense::hover()).0);
                    let any_icon = self.voice_meta.values().any(|m| m.icon.is_some());
                    let shown = self.voice_label(&cur);
                    let r = egui::ComboBox::from_id_salt("voice").width(ui.available_width()).selected_text(shown).show_ui(ui, |ui| {
                        for v in &self.voices {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                if any_icon {
                                    match self.voice_meta.get(v).and_then(|m| m.icon.as_ref()) {
                                        Some(t) => {
                                            ui.add(egui::Image::from_texture(egui::load::SizedTexture::from_handle(t)).fit_to_exact_size(Vec2::splat(20.0)).corner_radius(4));
                                        }
                                        None => ui.add_space(20.0),
                                    }
                                }
                                if ui.selectable_label(*v == cur, self.voice_label(v)).on_hover_text(format!("フォルダ：{v}")).clicked() {
                                    pick = Some(v.clone());
                                }
                            });
                        }
                    });
                    if let (Some(tex), Some(slot)) = (&icon, icon_slot) {
                        egui::Image::from_texture(egui::load::SizedTexture::from_handle(tex))
                            .corner_radius(6)
                            .paint_at(ui, icon_rect(slot, r.response.rect));
                    }
                    r.response.on_hover_text(format!("フォルダ：{cur}"));
                });
            });
                if self.voices.is_empty() {
                    notice(
                        ui,
                        theme::WARN,
                        &format!(
                            "声のモデルが見つかりません（{}）",
                            self.s.models_dir.join("voices").display()
                        ),
                    );
                }
                if running {
                    if let Some(p) = &self.pending_voice {
                        let t = format!(
                            "「{}」に切り替えています（数秒）。切り替わるまでは今の声で変換を続けます。",
                            self.voice_label(p)
                        );
                        ui.add(
                            egui::Label::new(RichText::new(t).size(12.5).color(theme::ACCENT))
                                .wrap(),
                        );
                    } else if let Some((v, e)) = &self.status.voice_failed {
                        notice(
                            ui,
                            theme::WARN,
                            &format!(
                                "「{}」に切り替えられなかったので、今の声のまま続けています: {e}",
                                self.voice_label(v)
                            ),
                        );
                    }
                }
                ui.add_space(gap);
                changed |= slider_row(
                    ui,
                    "キー（半音）",
                    Some("声の高さ。男性の声から女性の声にするときは +12 前後"),
                    &mut self.s.key,
                    -24.0..=24.0,
                    0,
                    Some(1.0),
                    |_| false,
                );
                // 数値の欄に小数を打ち込まれても、半音の整数に丸める
                self.s.key = self.s.key.round();
                ui.add_space(gap);
                field_row_dy(
                    ui,
                    LABEL_DY_SEG,
                    "すぐ切り替え",
                    Some(
                        "キー（半音）のプリセットです。押すと、上のキーを −12・0・+12 にします（12 半音で 1 オクターブ）",
                    ),
                    |ui| {
                        let mut k = self.s.key;
                        let opts: Vec<(f32, String, bool)> =
                            [(-12.0, "−12"), (0.0, "0"), (12.0, "+12")]
                                .iter()
                                .map(|&(v, t)| (v, t.to_string(), true))
                                .collect();
                        if segmented(ui, &mut k, &opts, "") {
                            self.s.key = k;
                            changed = true;
                        }
                    },
                );
                ui.add_space(gap);
                changed |= slider_row(
                    ui,
                    "声の寄せ具合",
                    Some(
                        "index の割合（0〜1）。学習した声の特徴にどれだけ寄せるか。上げるほど声が似ますが、滑舌が落ちることがあります。0 で寄せません",
                    ),
                    &mut self.s.index_rate,
                    0.0..=1.0,
                    2,
                    None,
                    |_| false,
                );
                ui.add_space(gap);
                ui.add_enabled_ui(!locked, |ui| {
                slider_row(
                    ui,
                    "子音の保護",
                    Some("上げると、息や子音を元の声のまま残します（protect）。停止中に変更できます"),
                    &mut self.s.protect,
                    0.0..=0.5,
                    2,
                    None,
                    |_| false,
                );
            });
            },
        );
        // 自然な高さには、行の間に配った分を含めない（含めると、次の描画で配る量が揺れる）
        self.row0_natural[0] = nat - gap * VOICE_GAPS;
        if let Some(v) = pick {
            self.choose_voice(v);
        }
        changed
    }

    fn audio_card(&mut self, ui: &mut egui::Ui, locked: bool, running: bool) -> bool {
        let mut changed = false;
        let min_h = self.row1_target;
        // 右の列にそろえて伸ばした分は、5 行の間（4 か所）に少しだけ配り、残りは最後の行の下に残す
        // （下だけが大きく空くと間延びし、行の間に全部を配ると行の間隔がほかのカードとそろわない）
        const AUDIO_GAPS: f32 = 4.0;
        let gap = stretch_gap(min_h, self.row1_natural, AUDIO_GAPS, AUDIO_GAP_MAX);
        let (_, nat) = card_h(
            ui,
            "オーディオ",
            if locked {
                Some("変換中は、デバイスを変更できません")
            } else {
                None
            },
            min_h,
            |ui| {
                ui.add_enabled_ui(!locked, |ui| {
                field_row(ui, "入力（マイク）", None, |ui| {
                    App::device_combo(ui, "in", &self.inputs, &mut self.s.input_id, "既定のデバイス");
                });
                ui.add_space(gap);
                field_row(ui, "出力（ほかのアプリへ）", Some("仮想ケーブルの入口（例：CABLE Input）。声を使うアプリのマイクには出口（CABLE Output）を選ぶ"), |ui| {
                    App::device_combo(ui, "out", &self.outputs, &mut self.s.output_id, "既定のデバイス");
                });
                ui.add_space(gap);
                field_row(ui, "モニターの出力先", Some("変換後の声を自分で聞くための出力（ヘッドホンなど）"), |ui| {
                    App::device_combo(ui, "mon", &self.outputs, &mut self.s.monitor_id, "使わない");
                });
            });
                ui.add_space(gap);
                // マイクの音の処理（変換中も変えられる）
                // 詳細設定の「入力の自動音量」がオンの間は、自動音量が置き換えるので使わない。
                // その間は、スライダーの場所に理由を出す（見出しの「デバイスを変更できません」と同じ理由だと誤解されないように）
                let agc_block = Blocked {
                    note: AGC_BLOCK_NOTE,
                    hover: AGC_BLOCK_HOVER,
                };
                changed |= slider_row_blocked(
                    ui,
                    "入力の音量（倍）",
                    Some(if self.s.agc {
                        "今は使えません：詳細設定の「入力の自動音量」がオンの間は、自動音量が入力の音量を決めます。オフにすると使えます。\nマイクの音を何倍にしてから変換するか（1〜5 倍）。声を拾いにくいときは上げます。ノイズゲートも、上げた後の音で判断します"
                    } else {
                        "マイクの音を何倍にしてから変換するか（1〜5 倍）。声を拾いにくいときは上げます。ノイズゲートも、上げた後の音で判断します。詳細設定の「入力の自動音量」がオンの間は使いません"
                    }),
                    &mut self.s.input_gain,
                    1.0..=5.0,
                    1,
                    None,
                    self.s.agc.then_some(agc_block),
                    |_| false,
                );
                ui.add_space(gap);
                changed |= slider_row(
                    ui,
                    "ノイズゲート",
                    Some(
                        "マイクの音がこの大きさ（RMS）より小さい間は、出力を無音にします。息や部屋の雑音が声に変わるのを防ぎます。0 で切ります",
                    ),
                    &mut self.s.gate_threshold,
                    0.0..=0.1,
                    3,
                    None,
                    |_| false,
                );
                let _ = running; // 入出力のメーターは「処理の状況」のカードに置く（左右の高さをそろえるため）
            },
        );
        // 自然な高さには、行の間に配った分を含めない（含めると、次の描画で配る量が揺れる）
        self.row1_natural = nat - gap * AUDIO_GAPS;
        changed
    }

    /// 出力の音量・モニター・素通し（右の列のカード。左の列が長くなりすぎないよう「オーディオ」のカードから分けてある）
    fn output_card(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        let min_h = self.out_target;
        let (_, nat) = card_h(ui, "出力とモニター", None, min_h, |ui| {
            changed |= slider_row(
                ui,
                "出力の音量",
                None,
                &mut self.s.out_gain,
                0.0..=2.0,
                2,
                None,
                |_| false,
            );
            changed |= slider_row(
                ui,
                "音量を合わせる",
                Some(
                    "出力の音量を、入力（マイク）の音量の変化にどれだけ寄せるか（0〜1）。1 で元の声と同じ起伏になり、0 で寄せません（変換した声の音量のまま）",
                ),
                &mut self.s.volume_follow,
                0.0..=1.0,
                2,
                None,
                |_| false,
            );
            if self.s.out_gain <= 0.001 {
                notice(
                    ui,
                    theme::WARN,
                    "出力の音量が 0 なので、出力先に音が出ません。",
                );
            }
            let has_mon = self.s.monitor_id.is_some();
            // 出力先が無くて使えないときは、項目名を暗くする
            field_row_en(
                ui,
                LABEL_DY_TOGGLE,
                "変換後の声を聞く",
                Some("モニターの出力先に、変換後の声を流す"),
                has_mon,
                |ui| {
                    ui.add_enabled_ui(has_mon, |ui| {
                        changed |= toggle(ui, &mut self.s.monitor_on).changed();
                    });
                    // 補足は操作できない部品の外に置き、薄くしない（薄いと読みにくいため）
                    if !has_mon {
                        hint_text(ui, "モニターの出力先を選ぶと使えます");
                    }
                },
            );
            if has_mon {
                changed |= slider_row(
                    ui,
                    "モニターの音量",
                    None,
                    &mut self.s.monitor_gain,
                    0.0..=1.5,
                    2,
                    None,
                    |_| false,
                );
            }
            field_row_dy(
                ui,
                LABEL_DY_TOGGLE,
                "素通し",
                Some("変換せずに、マイクの音をそのまま出す"),
                |ui| {
                    changed |= toggle(ui, &mut self.bypass).changed();
                    hint_text(ui, "変換せずにそのまま出す");
                },
            );
        });
        self.out_natural = nat;
        changed
    }

    fn perf_card(&mut self, ui: &mut egui::Ui, running: bool) {
        let st = self.status.clone();
        let min_h = self.row0_target;
        let (_, nat) = card_h(
            ui,
            "処理の状況",
            Some(if running {
                "直近の値"
            } else {
                "変換を始めると表示されます"
            }),
            min_h,
            |ui| {
                // 開始の直後（最初の報告まで）は block_ms が 0 なので、設定の値を使う
                let block = if running && st.block_ms > 0 {
                    st.block_ms as f64
                } else {
                    self.s.block_ms as f64
                };
                let gap = 10.0;
                // タイルの枠の内側の余白（左右 12px ずつ）を引いた幅
                let w = ((ui.available_width() - gap * 2.0) / 3.0 - 24.0)
                    .floor()
                    .max(80.0);
                let dash = || "—".to_string();
                ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                let (v1, u1, n1, measured) = proc_tile(&st, running);
                let col = if !measured {
                    theme::MUTED
                } else if st.proc_ms_max_2s > block * 0.9 {
                    theme::BAD
                } else if st.proc_ms_max_2s > block * 0.7 {
                    theme::WARN
                } else {
                    theme::GOOD
                };
                stat_tile(ui, w, "処理時間（平均）", v1, u1, col, Some(n1)).on_hover_text(
                    "推論した 1 ブロックの処理時間です。無音の間は推論を止めて休むので（詳細設定の「無音の間は休む」）、その間は数えず、直前の値を出します",
                );
                let v2 = if running { format!("{:.0}", st.latency_est_ms) } else { dash() };
                stat_tile(ui, w, "遅延の見積もり", v2, "ms", if running { theme::TEXT } else { theme::MUTED }, Some("機器の分を除く".into())).on_hover_text(
                    "変換だけの遅延の見積もりです（ブロックの待ち・推論・クロスフェード・予備の無音など）。マイクやスピーカー、仮想ケーブルなどオーディオのデバイスのバッファの分は含みません。実際の遅延は、その分だけ長くなります",
                );
                let note = if self.s.auto_block { format!("自動調整 {} 回", st.block_switches) } else { "固定".into() };
                let v3 = format!("{}", block as u32);
                let c3 = if running && st.block_ms > self.s.block_ms { theme::WARN } else if running { theme::TEXT } else { theme::MUTED };
                stat_tile(ui, w, "ブロック長", v3, "ms", c3, Some(note));
            });
                ui.add_space(2.0);
                let bar_label = egui::Label::new(
                    RichText::new(format!(
                        "1 回の処理時間（上限 {} ms）。縦線は直近 2 秒の最大",
                        block as u32
                    ))
                    .size(12.5)
                    .color(theme::MUTED),
                )
                .truncate();
                ui.add(bar_label);
                if running {
                    budget_bar(ui, st.proc_ms_avg, st.proc_ms_max_2s, block);
                } else {
                    budget_bar(ui, 0.0, 0.0, block);
                }
                ui.add_space(4.0);
                // 最初の報告までは値が無い（0 dB の満杯に見えないよう、空にする）
                let metering = running && st.steps > 0;
                level_meter(ui, "入力", st.in_level_db, metering);
                level_meter(ui, "出力", st.out_level_db, metering);
                if running && st.input_stalled {
                    notice(
                        ui,
                        theme::WARN,
                        "入力のデバイスから 2 秒以上音が届いていません。マイクの接続や設定を確かめてください。",
                    );
                }
                if running {
                    if let Some(m) = &st.monitor_lost {
                        notice(ui, theme::WARN, m);
                    }
                }
                ui.add_space(2.0);
                if !running {
                    ui.add(
                        egui::Label::new(
                            RichText::new(
                                "「▶ 開始」で変換を始めます。モデルの読み込みに数秒かかります。",
                            )
                            .size(12.5)
                            .color(theme::MUTED),
                        )
                        .wrap(),
                    );
                    return;
                }
                // 要約は 1 行だけ。途切れが無ければ緑、あれば黄色で出す
                let glitches = st.overruns
                    + st.skipped_in_blocks
                    + st.skipped_out_blocks
                    + u64::from(st.underrun_samples > 0);
                let (sum_txt, sum_col) = if glitches == 0 {
                    ("途切れなし".to_string(), theme::GOOD)
                } else {
                    // 列の幅に 1 行で入る形を選ぶ（折り返しで 2 行目が「0）」だけにならないように）
                    let font = FontId::proportional(13.0);
                    let w = ui.available_width();
                    let ctx = ui.ctx().clone();
                    let fits = |s: &str| {
                        ctx.fonts_mut(|f| {
                            f.layout_no_wrap(s.to_string(), font.clone(), Color32::WHITE)
                                .size()
                                .x
                        }) <= w
                    };
                    (
                        glitch_summary(
                            st.overruns,
                            st.underrun_samples,
                            st.skipped_in_blocks + st.skipped_out_blocks,
                            fits,
                        ),
                        theme::WARN,
                    )
                };
                ui.add(egui::Label::new(RichText::new(sum_txt).size(13.0).color(sum_col)).wrap());
                // 詳しい数値は開いたときだけ（長い行で列が広がらないよう、どの行も折り返す）
                // 開閉は「詳細設定」と同じ ▶／▼ の形にそろえる
                let arrow = if self.show_perf_more { "▼" } else { "▶" };
                let head = ui.add(
                    egui::Label::new(
                        RichText::new(format!("{arrow}  詳しい数値"))
                            .size(13.0)
                            .color(theme::MUTED),
                    )
                    .sense(egui::Sense::click()),
                );
                if head.clicked() {
                    self.show_perf_more = !self.show_perf_more;
                }
                if self.show_perf_more {
                    let line = |ui: &mut egui::Ui, t: String| {
                        ui.add(
                            egui::Label::new(RichText::new(t).size(12.5).color(theme::MUTED))
                                .wrap(),
                        );
                    };
                    if st.inferred_blocks == 0 {
                        line(ui, "内訳：まだ推論していません（無音のため休み中）".into());
                    } else {
                        line(
                            ui,
                            format!(
                                "内訳：HuBERT {:.1} ms・RMVPE {:.1} ms・index {:.1} ms・合成 {:.1} ms",
                                st.hubert_ms, st.rmvpe_ms, st.index_ms, st.synth_ms
                            ),
                        );
                    }
                    line(
                        ui,
                        format!("出力の不足：{} サンプル（開始から）", st.underrun_samples),
                    );
                    line(
                        ui,
                        format!(
                            "捨てたブロック：入力 {}・出力 {}",
                            st.skipped_in_blocks, st.skipped_out_blocks
                        ),
                    );
                    if self.s.monitor_id.is_some() {
                        line(
                            ui,
                            format!("モニターの不足：{} サンプル", st.monitor_underrun_samples),
                        );
                    }
                    line(ui, format!("時計のずれの補正：{} 回", st.drift_adjusted));
                    // 無音の間は休む・AI ノイズ抑制の様子
                    line(
                        ui,
                        format!(
                            "無音のため休んだブロック：{}{}",
                            st.idle_blocks,
                            if st.idle_now {
                                "（今は休み中）"
                            } else {
                                ""
                            }
                        ),
                    );
                    if st.denoise_ms > 0.0 {
                        line(
                            ui,
                            format!("AI ノイズ抑制：{:.2} ms/ブロック（CPU）", st.denoise_ms),
                        );
                    }
                    if st.agc_gain > 0.0 {
                        line(ui, format!("入力の自動音量：今 {:.1} 倍", st.agc_gain));
                    }
                    line(
                        ui,
                        format!(
                            "スレッドの優先度：録音・再生は{}、変換は普通",
                            if st.mmcss {
                                "高（MMCSS）"
                            } else {
                                "普通（MMCSS に登録できなかった）"
                            }
                        ),
                    );
                    if st.nonfinite > 0 {
                        line(ui, format!("NaN を 0 に置き換えた回数：{}", st.nonfinite));
                    }
                }
                if self.s.fp16 && !st.fp16_loaded {
                    notice(
                        ui,
                        theme::WARN,
                        "この声のモデルには fp16 版が無いため、fp32 で動いています。",
                    );
                }
                if st.rebuilding && st.rebuild_seam {
                    // つなぎ方が今のセッションと同じなら、切り替えているのは先読み
                    let t = if self.s.seam() == (st.crossfade_ms, st.sola_ms)
                        && self.s.tail_margin_ms != st.tail_ms
                    {
                        format!(
                            "先読みを「{}」に切り替えています（数秒）。切り替わるまでは今の設定で変換を続けます。",
                            tail_label(self.s.tail_margin_ms)
                        )
                    } else {
                        let to = if self.s.seam() == SEAM_SMOOTH {
                            "なめらか"
                        } else {
                            "標準"
                        };
                        format!(
                            "つなぎ方を「{to}」に切り替えています（数秒）。切り替わるまでは今のつなぎ方で変換を続けます。"
                        )
                    };
                    ui.add(
                        egui::Label::new(RichText::new(t).size(12.5).color(theme::ACCENT)).wrap(),
                    );
                } else if st.rebuild_voice {
                    // 声の切り替えの案内は「声の設定」のカードに出す
                } else if st.rebuilding || !st.auto_note.is_empty() {
                    let t = if st.rebuilding {
                        format!("ブロック長の切り替えを準備しています。{}", st.auto_note)
                    } else {
                        st.auto_note.clone()
                    };
                    ui.add(
                        egui::Label::new(RichText::new(t).size(12.5).color(theme::ACCENT)).wrap(),
                    );
                }
                if !st.seam_note.is_empty() {
                    notice(ui, theme::WARN, &st.seam_note);
                }
                // 警告は「いま間に合っていない」ときだけ。自動調整でブロックを伸ばして間に合っている間は、落ち着いた案内にする
                // （伸びたまま戻るまで警告を出し続けないように）
                if st.proc_ms_max_2s > block * 0.9 {
                    notice(
                        ui,
                        theme::WARN,
                        "処理が間に合っていない可能性があります（GPU が混んでいる）。「詳細設定」で、ゲームなど GPU を使うアプリと別の GPU を選ぶと改善する場合があります。",
                    );
                } else if st.block_ms > self.s.block_ms {
                    let extra = st.block_ms - self.s.block_ms;
                    ui.add(
                    egui::Label::new(
                        RichText::new(format!(
                            "GPU が混んでいたので、ブロックを {} ms に伸ばしています（遅延 +{} ms）。余裕が戻れば自動で戻します。",
                            st.block_ms, extra
                        ))
                        .size(12.5)
                        .color(theme::MUTED),
                    )
                    .wrap(),
                );
                }
            },
        );
        self.row0_natural[1] = nat;
    }

    fn advanced_card(&mut self, ui: &mut egui::Ui, locked: bool) {
        let inner_w = (ui.available_width() - 38.0).max(200.0);
        egui::Frame::new()
            .fill(theme::CARD)
            .stroke(Stroke::new(1.0, theme::CARD_LINE))
            .corner_radius(CornerRadius::same(14))
            // 開いているときの下の余白は、ほかのカードの最後の行の下（約 20px）にそろえる。
            // 閉じているときは見出しだけなので、上下 12px のまま
            .inner_margin(Margin { left: 18, right: 18, top: 12, bottom: if self.show_advanced { 19 } else { 12 } })
            .show(ui, |ui| {
                ui.set_width(inner_w);
                ui.set_max_width(inner_w);
                ui.spacing_mut().item_spacing.y = CARD_INNER_GAP;
                let arrow = if self.show_advanced { "▼" } else { "▶" };
                let head = ui.add(
                    egui::Label::new(RichText::new(format!("{arrow}  詳細設定")).family(FontFamily::Name(BOLD.into())).size(15.5).color(theme::TEXT))
                        .sense(egui::Sense::click()),
                );
                if head.clicked() {
                    self.show_advanced = !self.show_advanced;
                }
                if !self.show_advanced {
                    return;
                }
                ui.add_space(4.0);
                // つなぎ方は変換中も変えられる（裏でセッションを作り直して差し替える。ブロック長の自動調整の切り替えと同じ）
                field_row_dy(ui, LABEL_DY_SEG, "つなぎ方", Some("音は短いブロックに分けて変換し、前後を少し重ねてつなぎます。その、ブロックのつなぎ目の処理です。「標準」はクロスフェード 10 ms・SOLA 10 ms、「なめらか」はクロスフェード 20 ms・SOLA なしで、つなぎ目のざらつきが少なくなります。遅延はどちらも同じです"), |ui| {
                    let mut v = self.s.seam();
                    let opts = [(SEAM_STANDARD, "標準".to_string(), true), (SEAM_SMOOTH, "なめらか".to_string(), true)];
                    if segmented(ui, &mut v, &opts, "") {
                        self.s.set_seam(v);
                        if let RunState::Running(live) = &self.run {
                            live.controls.set_seam(v.0, v.1);
                        }
                        if let Err(e) = save_settings(&self.s) {
                            self.error = Some(e);
                        }
                    }
                    let (cf, sola) = self.s.seam();
                    if (cf, sola) == SEAM_SMOOTH {
                        hint_text(ui, "ざらつきが少ない・遅延は同じ");
                    } else if (cf, sola) != SEAM_STANDARD {
                        hint_text(ui, &format!("今はクロスフェード {cf} ms・SOLA {sola} ms"));
                    }
                });
                // 先読みも変換中に変えられる（つなぎ方と同じ作り直し）。既定は「なし」
                field_row_dy(
                    ui,
                    LABEL_DY_SEG,
                    "先読み",
                    Some("つなぎ目の手前の音を良くするため、少し先の音まで待ってから変換します。音質が上がる代わりに、遅延が増えます（10 ms で +10 ms、20 ms で +20 ms）"),
                    |ui| {
                        let mut v = self.s.tail_margin_ms;
                        let opts: Vec<(u32, String, bool)> = TAIL_CHOICES.iter().map(|&t| (t, tail_label(t), true)).collect();
                        if segmented(ui, &mut v, &opts, "") {
                            self.s.tail_margin_ms = v;
                            if let RunState::Running(live) = &self.run {
                                live.controls.set_tail_margin(v / 10);
                            }
                            if let Err(e) = save_settings(&self.s) {
                                self.error = Some(e);
                            }
                        }
                        if self.s.tail_margin_ms > 0 {
                            hint_text(ui, &format!("遅延 +{} ms", self.s.tail_margin_ms));
                        }
                    },
                );
                // 入力の AI ノイズ抑制（既定はオフ）と、無音の間は推論を止める（既定はオン）。どちらも変換中に切り替えられる。
                field_row_dy(
                    ui,
                    LABEL_DY_TOGGLE,
                    "AI ノイズ抑制",
                    Some("マイクの音から、キーボード・ファン・部屋の雑音などを AI（RNNoise）で取り除いてから変換します。遅延が約 12 ms 増え、CPU を少し使います"),
                    |ui| {
                        if toggle(ui, &mut self.s.denoise).changed() {
                            if let RunState::Running(live) = &self.run {
                                live.controls.denoise.store(self.s.denoise, Ordering::Relaxed);
                            }
                            if let Err(e) = save_settings(&self.s) {
                                self.error = Some(e);
                            }
                        }
                        hint_text(ui, if self.s.denoise { "遅延 +12 ms" } else { "入力の雑音を取り除きます" });
                    },
                );
                // 入力の自動音量（既定はオフ。変換中にすぐ切り替わる）と、その上限の倍率
                field_row_dy(
                    ui,
                    LABEL_DY_TOGGLE,
                    "入力の自動音量",
                    Some("マイクの音量の落差をならします（小さいときは持ち上げ、急に大きいときは押さえます）。VR ヘッドセットのマイクなどで入力が小さくなるときに。オンの間は「入力の音量（倍）」を使いません。遅延は増えません"),
                    |ui| {
                        if toggle(ui, &mut self.s.agc).changed() {
                            if let RunState::Running(live) = &self.run {
                                live.controls.agc.store(self.s.agc, Ordering::Relaxed);
                            }
                            if let Err(e) = save_settings(&self.s) {
                                self.error = Some(e);
                            }
                        }
                        hint_text(ui, "音量の落差をならします");
                    },
                );
                let (lo, hi) = rustrvc::agc::MAX_GAIN_RANGE;
                let agc_on = self.s.agc;
                let mut max_changed = false;
                ui.add_enabled_ui(agc_on, |ui| {
                    max_changed = slider_row(
                        ui,
                        "自動音量の上限（倍）",
                        Some("小さい声を最大で何倍まで持ち上げるか。上げるほど小さい声も拾いますが、息や雑音も大きくなります。無音の間の雑音は持ち上げません"),
                        &mut self.s.agc_max_gain,
                        lo..=hi,
                        0,
                        Some(1.0),
                        |_| false,
                    );
                });
                if max_changed {
                    if let RunState::Running(live) = &self.run {
                        live.controls.agc_max_gain.store(self.s.agc_max_gain.to_bits(), Ordering::Relaxed);
                    }
                    if let Err(e) = save_settings(&self.s) {
                        self.error = Some(e);
                    }
                }
                field_row_dy(
                    ui,
                    LABEL_DY_TOGGLE,
                    "無音の間は休む",
                    Some("ノイズゲートで無音になっている間と素通しの間は、変換の計算を止めて GPU を休ませます（ゲームや VR などのアプリと GPU を取り合う時間が減ります）。切ると、無音の間も計算を続けます"),
                    |ui| {
                        if toggle(ui, &mut self.s.idle_skip).changed() {
                            if let RunState::Running(live) = &self.run {
                                live.controls.idle_skip.store(self.s.idle_skip, Ordering::Relaxed);
                            }
                            if let Err(e) = save_settings(&self.s) {
                                self.error = Some(e);
                            }
                        }
                        hint_text(ui, "GPU の負担を減らします");
                    },
                );
                if locked {
                    ui.label(
                        RichText::new("変換中に「つなぎ方」「先読み」を変えると、数秒で切り替わります（切り替わる瞬間に音が 0.5 秒ほど途切れることがあります）。「AI ノイズ抑制」「入力の自動音量」「無音の間は休む」はすぐに切り替わります。ほかの項目は停止してから変更してください。")
                            .size(12.5)
                            .color(theme::MUTED),
                    );
                }
                ui.add_enabled_ui(!locked, |ui| {
                    field_row(ui, "GPU", Some("変換に使う GPU。ゲームや VR などのアプリと別の GPU にすると取り合いで遅れない"), |ui| {
                        egui::ComboBox::from_id_salt("gpu").width(ui.available_width()).selected_text(self.s.gpu_name.clone()).show_ui(ui, |ui| {
                            for (_, n) in &self.gpus {
                                ui.selectable_value(&mut self.s.gpu_name, n.clone(), n);
                            }
                        });
                    });
                    field_row_dy(ui, LABEL_DY_SEG, "精度", Some("fp16 は速く VRAM も少ない。fp32 は計算の誤差がわずかに小さい"), |ui| {
                        segmented(ui, &mut self.s.fp16, &[(true, "fp16".into(), true), (false, "fp32".into(), true)], "");
                    });
                    field_row_dy(ui, LABEL_DY_SEG, "ブロック長", Some("一度に処理する長さ。短いほど遅延が小さく、GPU の負担は大きい"), |ui| {
                        let opts: Vec<(u32, String, bool)> = [20u32, 40, 60, 100].iter().map(|&b| (b, format!("{b} ms"), true)).collect();
                        segmented(ui, &mut self.s.block_ms, &opts, "");
                    });
                    field_row_dy(ui, LABEL_DY_TOGGLE, "自動調整", Some("処理が間に合わないときにブロックを 40・60・100 ms に伸ばし、余裕が戻ると縮める"), |ui| {
                        toggle(ui, &mut self.s.auto_block);
                        hint_text(ui, "間に合わないときはブロックを長くします");
                    });
                    field_row_dy(ui, LABEL_DY_SEG, "クロスフェード", Some("ブロックのつなぎ目を重ねる長さ"), |ui| {
                        let opts: Vec<(u32, String, bool)> = [10u32, 20, 30].iter().map(|&c| (c, format!("{c} ms"), c <= self.s.block_ms)).collect();
                        segmented(ui, &mut self.s.crossfade_ms, &opts, "ブロック長より長くはできません");
                    });
                    if self.s.crossfade_ms > self.s.block_ms {
                        self.s.crossfade_ms = self.s.block_ms;
                    }
                    field_row_dy(ui, LABEL_DY_TOGGLE, "低遅延モード", Some("対応する機器では、デバイスの周期を短くします"), |ui| {
                        toggle(ui, &mut self.s.low_latency);
                        hint_text(ui, "対応機器では処理の間隔を短くします");
                    });
                    ui.horizontal(|ui| {
                        if ui.button("デバイスとモデルの一覧を更新").clicked() {
                            self.inputs = list_devices(true).unwrap_or_default();
                            self.outputs = list_devices(false).unwrap_or_default();
                            self.voices = list_voices(&self.s.models_dir);
                            self.voice_meta = load_voice_meta(ui.ctx(), &self.s.models_dir, &self.voices);
                        }
                        // 既定に戻すのは今の声の値と全体の設定。ほかの声で覚えた値は残す
                        if ui.button("既定に戻す").clicked() {
                            let keep = (self.s.voice.clone(), self.s.input_id.clone(), self.s.output_id.clone(), self.s.monitor_id.clone(), self.s.gpu_name.clone());
                            let profiles = std::mem::take(&mut self.s.voice_profiles);
                            self.s = Settings::default();
                            (self.s.voice, self.s.input_id, self.s.output_id, self.s.monitor_id, self.s.gpu_name) = keep;
                            self.s.voice_profiles = profiles;
                            self.s.store_profile();
                        }
                    });
                });
                if self.status.running || self.status.steps > 0 {
                    let st = &self.status;
                    ui.label(
                        RichText::new(format!(
                            "デバイスの周期  入力 {:.2} ms{} · 出力 {:.2} ms{}",
                            st.in_period_ms,
                            if st.in_low_latency { "（低遅延）" } else { "" },
                            st.out_period_ms,
                            if st.out_low_latency { "（低遅延）" } else { "" }
                        ))
                        .size(12.5)
                        .color(theme::MUTED),
                    );
                }
            });
    }
}

impl eframe::App for App {
    fn ui(&mut self, root: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = root.ctx().clone();
        // 起動処理の結果を受け取る
        if let RunState::Starting(rx) = &self.run {
            let got = match rx.try_recv() {
                Ok(r) => Some(r),
                Err(std::sync::mpsc::TryRecvError::Empty) => None,
                // 起動用のスレッドが panic などで終わった
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    Some(Err("起動の処理が異常終了しました".to_string()))
                }
            };
            if let Some(r) = got {
                self.run = match r {
                    Ok(live) => RunState::Running(live),
                    Err(e) => {
                        self.error = Some(e);
                        RunState::Stopped
                    }
                };
                self.apply_controls();
            }
        }
        if let RunState::Running(live) = &self.run {
            self.status = live.snapshot();
            self.follow_voice_swap();
        }
        if let RunState::Running(live) = &self.run {
            if let Some(e) = self.status.error.clone() {
                self.error = Some(e);
                self.stop();
            } else if live.is_finished() {
                // エラーを書けずに変換のスレッドが終わった（状態のロックが壊れたなど）
                self.error = Some("変換のスレッドが終了しました".into());
                self.stop();
            }
        }
        // 止め終わったら、停止中に戻す
        if let RunState::Stopping(h) = &self.run {
            if h.is_finished() {
                self.run = RunState::Stopped;
            }
        }
        let running = matches!(self.run, RunState::Running(_));
        let starting = matches!(self.run, RunState::Starting(_) | RunState::Stopping(_));
        let locked = running || starting;

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(theme::BG)
                    .inner_margin(Margin::symmetric(20, 16)),
            )
            .show(root, |ui| {
                self.header(ui, running, starting);
                ui.add_space(6.0);
                if let Some(e) = &self.env_error {
                    notice(ui, theme::BAD, e);
                }
                if let Some(e) = &self.error {
                    notice(ui, theme::BAD, &format!("エラー: {e}"));
                }
                // 続きがあることが分かるよう、スクロールバーは常に出す
                let scroll = egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysVisible)
                    .show(ui, |ui| {
                        // カードの間は、縦も横も 16px
                        ui.spacing_mut().item_spacing.y = CARD_GAP;
                        let mut changed = false;
                        if ui.available_width() >= 900.0 {
                            // 横に広いときは 2 列：左に声とオーディオ、右に性能と詳細設定
                            ui.spacing_mut().item_spacing.x = CARD_GAP;
                            ui.columns(2, |cols| {
                                for c in cols.iter_mut() {
                                    c.spacing_mut().item_spacing.y = CARD_GAP;
                                }
                                changed |= self.voice_card(&mut cols[0], locked);
                                let audio_top = cols[0].cursor().top();
                                changed |= self.audio_card(&mut cols[0], locked, running);
                                self.perf_card(&mut cols[1], running);
                                let output_top = cols[1].cursor().top();
                                changed |= self.output_card(&mut cols[1]);
                                self.advanced_card(&mut cols[1], locked);
                                // 下の段：オーディオのカードの下端を、右の列の下端（詳細設定を閉じているとき）か「出力とモニター」の下端
                                // （開いているとき）にそろえる。左の列の下の空きと、左右の下端の数 px の差をなくす（次の描画から効く）
                                let mut out_want = 0.0;
                                if self.show_advanced {
                                    // 開いているとき：自然な高さで比べ、短い方のカードを長い方の下端まで伸ばす
                                    // （オーディオのカードは縮められないため）
                                    let audio_nat_bottom = audio_top + self.row1_natural;
                                    let out_nat_bottom = output_top + self.out_natural;
                                    if out_nat_bottom > audio_nat_bottom {
                                        self.row1_want = out_nat_bottom - audio_top;
                                    } else {
                                        self.row1_want = 0.0;
                                        if audio_nat_bottom > out_nat_bottom {
                                            out_want = audio_nat_bottom - output_top;
                                        }
                                    }
                                } else {
                                    let want = cols[1].min_rect().bottom() - audio_top;
                                    self.row1_want =
                                        if want > self.row1_natural { want } else { 0.0 };
                                }
                                self.out_want = out_want;
                            });
                            if (self.row1_want - self.row1_target).abs() > 0.5 {
                                self.row1_target = self.row1_want;
                                ui.ctx().request_repaint();
                            }
                            if (self.out_want - self.out_target).abs() > 0.5 {
                                self.out_target = self.out_want;
                                ui.ctx().request_repaint();
                            }
                            // 上の段の左右のカードを、前の描画で測った自然な高さの大きい方にそろえる（次の描画から効く）
                            let t = self.row0_natural[0].max(self.row0_natural[1]);
                            if (t - self.row0_target).abs() > 0.5 {
                                self.row0_target = t;
                                ui.ctx().request_repaint();
                            }
                        } else {
                            self.row0_target = 0.0;
                            self.row1_target = 0.0;
                            self.out_target = 0.0;
                            changed |= self.voice_card(ui, locked);
                            changed |= self.audio_card(ui, locked, running);
                            changed |= self.output_card(ui);
                            self.perf_card(ui, running);
                            self.advanced_card(ui, locked);
                        }
                        if changed {
                            self.apply_controls();
                        }
                        // 最後の余白は足さない（足すと、閉じた画面でも中身が数 px はみ出してスクロールできてしまう。
                        // 下の余白は CentralPanel の 16px で足りる）
                    });
                // スクロールしているときは、上に固定した見出しと中身の境に、薄い線と短い影を描く（中身が見出しの下から
                // のぞいて見えないように）。スクロールバーの上には描かない
                if scroll.state.clamped_offset().y > 0.5 {
                    let r = scroll.inner_rect;
                    let p = ui.painter();
                    for i in 0..6 {
                        let a = (60.0 * (1.0 - i as f32 / 6.0)) as u8;
                        let y = r.top() + 1.0 + i as f32;
                        p.hline(
                            r.left()..=r.right(),
                            y + 0.5,
                            Stroke::new(1.0, Color32::from_black_alpha(a)),
                        );
                    }
                    p.hline(
                        r.left()..=r.right(),
                        r.top() + 0.5,
                        Stroke::new(1.0, theme::CARD_LINE),
                    );
                }
            });

        // 変換中はメーターのために細かく、止まっているときは控えめに描き直す
        ctx.request_repaint_after(Duration::from_millis(if running { 66 } else { 250 }));
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        // 設定は先に保存する。止め終わるのを待つが、GPU が応答しないなどで 10 秒を超えたら、そのまま終了する
        let _ = save_settings(&self.s);
        exit_watchdog(Duration::from_secs(10));
        self.stop_and_wait();
    }
}

/// 終了の待ちに上限を付ける：指定の時間がたってもプロセスが残っていたら終了する（止める処理が固まったとき用）
fn exit_watchdog(after: Duration) {
    std::thread::spawn(move || {
        std::thread::sleep(after);
        eprintln!(
            "終了の処理が {} 秒で終わらないため、そのまま終了します",
            after.as_secs()
        );
        std::process::exit(0);
    });
}

fn main() -> eframe::Result<()> {
    // CUDA の番号を nvidia-smi と同じ並び（PCI の順）にする。CUDA を使う前に設定する
    // SAFETY: ほかのスレッドを作る前に、起動の直後に一度だけ設定する
    unsafe { std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID") };
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            // 最初の高さは 860。出力の音量・モニター・素通しは右の列の「出力とモニター」のカードに、
            // 入力の音量・ノイズゲートは左の「オーディオ」のカードにあり、左右の列の高さが近くなる
            .with_inner_size([1040.0, 860.0])
            .with_min_inner_size([560.0, 560.0])
            .with_title("RustRVC Client"),
        ..Default::default()
    };
    eframe::run_native(
        "RustRVC Client",
        opts,
        Box::new(|cc| Ok(Box::new(App::new(cc)))),
    )
}

#[cfg(test)]
mod tests {
    use super::{
        SEAM_SMOOTH, SEAM_STANDARD, Settings, StreamParams, TAIL_CHOICES, VOICE_ICON, decode_icon,
        icon_rect, is_cable_loop, parse_display_name, proc_tile, shorten_device_name, tail_label,
    };
    use rustrvc::live::LiveStatus;

    /// 処理時間のタイル：一度も推論していない間は「休み中」（0.0 と出さない）。推論した後に止めている間は直近の値と「休み中」の補足
    #[test]
    fn proc_tile_while_idle() {
        let mut st = LiveStatus::default();
        let (v, _, n, ok) = proc_tile(&st, false);
        assert_eq!((v.as_str(), n.as_str(), ok), ("—", "最大 —", false));
        // 開始した直後・声が来る前（推論したブロック 0）
        st.idle_now = true;
        let (v, u, _, ok) = proc_tile(&st, true);
        assert_eq!((v.as_str(), u, ok), ("休み中", "", false));
        // 推論した後、止めている間は直近の値を残す
        st.inferred_blocks = 50;
        st.proc_ms_avg = 12.34;
        st.proc_ms_max = 13.0;
        let (v, u, n, ok) = proc_tile(&st, true);
        assert_eq!((v.as_str(), u, ok), ("12.3", "ms", true));
        assert!(n.contains("休み中") && n.contains("13.0"), "{n}");
        // 声が来ている間は、最大の処理時間を出す
        st.idle_now = false;
        let (_, _, n, _) = proc_tile(&st, true);
        assert_eq!(n, "最大 13.0 ms");
    }

    /// 声の画像：縦の中心がドロップダウンの枠の中心と一致し、横は取った場所のまま。大きさは 28px のまま
    #[test]
    fn voice_icon_centered_on_combo() {
        use eframe::egui::{Rect, pos2};
        // 行の上端 155、行の高さ 32 の中央に取った場所（157〜185）と、行の上端から置かれた 36px の枠（155〜191）
        let slot = Rect::from_min_max(pos2(200.0, 157.0), pos2(228.0, 185.0));
        let combo = Rect::from_min_max(pos2(234.0, 155.0), pos2(600.0, 191.0));
        let r = icon_rect(slot, combo);
        assert_eq!(r.center().y, combo.center().y);
        assert_eq!((r.min.y, r.max.y), (159.0, 187.0));
        assert_eq!((r.min.x, r.max.x), (slot.min.x, slot.max.x));
        assert_eq!(r.size(), eframe::egui::Vec2::splat(VOICE_ICON));
    }

    /// 声ごとの設定：声を選ぶとその声で前に使った値に戻る。覚えていない声は今の値のまま。保存して読み直しても同じ
    #[test]
    fn voice_profiles_switch_and_roundtrip() {
        let mut s = Settings::default();
        s.voice = "A".into();
        s.key = 12.0;
        s.index_rate = 0.3;
        s.protect = 0.2;
        s.gate_threshold = 0.03;
        s.volume_follow = 0.4;
        s.input_gain = 3.0;
        // 初めて選ぶ声 B は、今の値（A の値）を引き継ぐ
        s.select_voice("B");
        assert_eq!((s.voice.as_str(), s.key, s.index_rate), ("B", 12.0, 0.3));
        s.key = -5.0;
        s.protect = 0.45;
        // A に戻ると A の値、B に戻ると B の値
        s.select_voice("A");
        assert_eq!(
            (
                s.key,
                s.protect,
                s.gate_threshold,
                s.volume_follow,
                s.input_gain
            ),
            (12.0, 0.2, 0.03, 0.4, 3.0)
        );
        s.select_voice("B");
        assert_eq!((s.key, s.protect), (-5.0, 0.45));
        // 保存（store_profile を含む形）して読み直す
        let mut saved = s.clone();
        saved.store_profile();
        let mut back: Settings =
            serde_json::from_str(&serde_json::to_string(&saved).unwrap()).unwrap();
        back.sanitize();
        assert_eq!(back.voice_profiles, saved.voice_profiles);
        assert_eq!(
            (back.voice.as_str(), back.key, back.protect),
            ("B", -5.0, 0.45)
        );
        back.select_voice("A");
        assert_eq!(back.key, 12.0);
        // 範囲外の値は丸める
        let mut bad: Settings = serde_json::from_str(r#"{"voice": "A", "voice_profiles": {"A": {"key": 99, "input_gain": 0.1}, "B": {"protect": 3}}}"#).unwrap();
        bad.sanitize();
        assert_eq!((bad.key, bad.input_gain), (24.0, 1.0));
        assert_eq!(bad.voice_profiles["B"].protect, 0.5);
    }

    /// 設定ファイルに voice_profiles が無いとき：全体の値をそのまま使い、どの声を選んでも値は変わらない
    #[test]
    fn settings_without_profiles_keep_values() {
        let mut partial: Settings = serde_json::from_str(r#"{"voice": "voice_a", "key": 7, "index_rate": 0.5, "protect": 0.33, "gate_threshold": 0.02, "volume_follow": 0.7, "input_gain": 1.5}"#).unwrap();
        partial.sanitize();
        assert!(partial.voice_profiles.is_empty());
        assert_eq!(
            (
                partial.key,
                partial.index_rate,
                partial.protect,
                partial.gate_threshold,
                partial.volume_follow,
                partial.input_gain
            ),
            (7.0, 0.5, 0.33, 0.02, 0.7, 1.5)
        );
        partial.select_voice("voice_b");
        assert_eq!((partial.key, partial.protect), (7.0, 0.33));
        // 書かれていない項目は既定の値になる
        let d = Settings::default();
        assert_eq!(
            (
                partial.block_ms,
                partial.crossfade_ms,
                partial.sola_ms,
                partial.tail_margin_ms
            ),
            (d.block_ms, d.crossfade_ms, d.sola_ms, d.tail_margin_ms)
        );
    }

    /// 表示名の読み込み：name を取り出す。空・項目なし・壊れたファイルは None、前後の空白と制御文字は除く、長い名前は切る
    #[test]
    fn display_name_parse() {
        assert_eq!(
            parse_display_name(r#"{"name": "声 A"}"#).as_deref(),
            Some("声 A")
        );
        assert_eq!(
            parse_display_name(r#"{"name": "  A\tB  ", "other": 1}"#).as_deref(),
            Some("AB")
        );
        assert_eq!(parse_display_name(r#"{"name": ""}"#), None);
        assert_eq!(parse_display_name(r#"{"title": "x"}"#), None);
        assert_eq!(parse_display_name("not json"), None);
        let long = format!(r#"{{"name": "{}"}}"#, "あ".repeat(100));
        assert_eq!(
            parse_display_name(&long).unwrap().chars().count(),
            super::DISPLAY_NAME_MAX
        );
    }

    /// 画像の読み込み：PNG を読み、大きい画像は長い辺 64px に縮める。PNG でない物は失敗
    #[test]
    fn icon_decode_and_shrink() {
        let enc = |w: u32, h: u32| {
            let img = image::RgbaImage::from_pixel(w, h, image::Rgba([200, 40, 40, 255]));
            let mut buf = std::io::Cursor::new(Vec::new());
            img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
            buf.into_inner()
        };
        let (w, h, px) = decode_icon(&enc(16, 16)).unwrap();
        assert_eq!((w, h, px.len()), (16, 16, 16 * 16 * 4));
        let (w, h, _) = decode_icon(&enc(256, 128)).unwrap();
        assert_eq!((w, h), (64, 32));
        assert!(decode_icon(b"not a png").is_err());
    }

    /// 無音の間は休む・AI ノイズ抑制：既定はオン・オフ、項目が無いときも同じ、保存して読み直すと同じ値
    #[test]
    fn idle_skip_and_denoise_settings() {
        let d = Settings::default();
        assert!(
            d.idle_skip && StreamParams::default().idle_skip,
            "無音の間は休むの既定はオン"
        );
        assert!(!d.denoise, "AI ノイズ抑制の既定はオフ");
        let partial: Settings = serde_json::from_str(r#"{"block_ms": 20}"#).unwrap();
        assert!(
            partial.idle_skip && !partial.denoise,
            "項目が無いときは既定の値"
        );
        for (i, n) in [(false, true), (true, true), (false, false)] {
            let mut s = Settings::default();
            s.idle_skip = i;
            s.denoise = n;
            let back: Settings = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
            assert_eq!((back.idle_skip, back.denoise), (i, n));
        }
    }

    /// 入力の自動音量：既定はオフ・上限 15 倍、項目が無いときも同じ、保存して読み直すと同じ値、
    /// 上限の範囲外は丸める、声ごとの設定には入らない（声を切り替えても変わらない）
    #[test]
    fn agc_settings() {
        let d = Settings::default();
        assert!(!d.agc && d.agc_max_gain == 15.0, "既定はオフ・15 倍");
        let partial: Settings = serde_json::from_str(r#"{"block_ms": 20}"#).unwrap();
        assert!(!partial.agc && partial.agc_max_gain == 15.0);
        let mut s = Settings::default();
        s.agc = true;
        s.agc_max_gain = 18.0;
        let back: Settings = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert!(back.agc && back.agc_max_gain == 18.0);
        let mut bad: Settings = serde_json::from_str(r#"{"agc_max_gain": 99}"#).unwrap();
        bad.sanitize();
        assert_eq!(bad.agc_max_gain, 20.0);
        let mut bad: Settings = serde_json::from_str(r#"{"agc_max_gain": 0.1}"#).unwrap();
        bad.sanitize();
        assert_eq!(bad.agc_max_gain, 1.0);
        let mut v = Settings::default();
        v.voice = "A".into();
        v.agc = true;
        v.agc_max_gain = 12.0;
        v.select_voice("B");
        assert!(
            v.agc && v.agc_max_gain == 12.0,
            "声を切り替えても変わらない"
        );
        assert!(
            !serde_json::to_string(&v.profile()).unwrap().contains("agc"),
            "声ごとの設定に入らない"
        );
    }

    /// 先読み：項目が無いときは「なし」、保存して読み直すと同じ値、範囲外の値は「なし」に戻す。
    /// どの値でも、ストリームに渡すフレーム数は 0〜2 で、遅延は 10ms ずつ増える
    #[test]
    fn tail_margin_settings_load_save_and_range() {
        assert_eq!(Settings::default().tail_margin_ms, 0, "既定は「なし」");
        assert_eq!(StreamParams::default().tail_margin, 0);
        let mut partial: Settings =
            serde_json::from_str(r#"{"block_ms": 20, "crossfade_ms": 10, "sola_ms": 10}"#).unwrap();
        partial.sanitize();
        assert_eq!(partial.tail_margin_ms, 0, "項目が無いときは「なし」");
        for t in TAIL_CHOICES {
            let mut s = Settings::default();
            s.tail_margin_ms = t;
            let mut back: Settings =
                serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
            back.sanitize();
            assert_eq!(back.tail_margin_ms, t, "保存して読み直しても変わらない");
            assert!((back.tail_margin_ms / 10) as usize <= 2);
        }
        for bad in [
            r#"{"tail_margin_ms": 5}"#,
            r#"{"tail_margin_ms": 30}"#,
            r#"{"tail_margin_ms": 1000}"#,
        ] {
            let mut s: Settings = serde_json::from_str(bad).unwrap();
            s.sanitize();
            assert_eq!(s.tail_margin_ms, 0, "範囲外の値は「なし」: {bad}");
        }
        assert_eq!(tail_label(0), "なし");
        assert_eq!(tail_label(20), "20 ms");
    }

    /// つなぎ方：sola_ms が無いときは「標準」、2 つの形の値の対応、範囲外の値は既定に戻す、
    /// 「なめらか」がストリームの設定の検査（クロスフェード ≤ ブロック長、10 の倍数）に通る
    #[test]
    fn seam_settings_load_and_presets() {
        let p = StreamParams::default();
        assert_eq!(SEAM_STANDARD, (p.crossfade_ms, p.sola_ms), "既定は「標準」");
        assert_eq!(SEAM_SMOOTH, (20, 0));
        assert_eq!(
            SEAM_STANDARD.0 + SEAM_STANDARD.1,
            SEAM_SMOOTH.0 + SEAM_SMOOTH.1,
            "遅延は同じ"
        );

        let mut partial: Settings =
            serde_json::from_str(r#"{"block_ms": 20, "crossfade_ms": 10}"#).unwrap();
        partial.sanitize();
        assert_eq!(partial.seam(), SEAM_STANDARD);
        assert_eq!(Settings::default().seam(), SEAM_STANDARD);

        let mut s = Settings::default();
        s.set_seam(SEAM_SMOOTH);
        let mut back: Settings = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        back.sanitize();
        assert_eq!(back.seam(), SEAM_SMOOTH, "保存して読み直しても変わらない");
        for b in [20u32, 40, 60, 100] {
            assert!(SEAM_SMOOTH.0 <= b && SEAM_SMOOTH.0 % 10 == 0 && SEAM_SMOOTH.1 % 10 == 0);
        }

        let mut bad: Settings =
            serde_json::from_str(r#"{"crossfade_ms": 20, "sola_ms": 7}"#).unwrap();
        bad.sanitize();
        assert_eq!(bad.sola_ms, 10);
    }

    #[test]
    fn cable_loop_detects_same_cable() {
        assert!(is_cable_loop(
            "Loopback Output (Example Virtual Cable)",
            "Loopback Input (Example Virtual Cable)"
        ));
        assert!(is_cable_loop(
            "Loopback A Output (Example Cable A)",
            "Loopback A Input (Example Cable A)"
        ));
        // 別のケーブル・マイクとの組み合わせはループではない
        assert!(!is_cable_loop(
            "Loopback A Output (Example Cable A)",
            "Loopback B Input (Example Cable B)"
        ));
        assert!(!is_cable_loop(
            "マイク (Example USB Audio)",
            "Loopback Input (Example Virtual Cable)"
        ));
        assert!(!is_cable_loop(
            "Loopback Output (Example Virtual Cable)",
            "Speakers (Example Audio)"
        ));
    }

    /// デバイス名の縮め方：前の名前と括弧の中の後ろ・先頭の番号を残す（ここでは文字数で収まるかを決める）
    /// 途切れの要約：入る幅なら元の長い形、狭いと項目名を短くし、それでも入らなければ項目の切れ目で 2 行に分ける
    #[test]
    fn glitch_summary_shortens_instead_of_ragged_wrap() {
        let fit = |n: usize| move |s: &str| s.chars().count() <= n;
        let full = super::glitch_summary(0, 0, 0, fit(100));
        assert_eq!(
            full,
            "途切れあり（間に合わない 0 回・出力の不足 0 サンプル・捨てたブロック 0）"
        );
        let n = full.chars().count();
        assert_eq!(
            super::glitch_summary(0, 0, 0, fit(n - 1)),
            "途切れあり（間に合わない 0 回・出力の不足 0 サンプル・捨てた 0）"
        );
        assert_eq!(
            super::glitch_summary(3, 120, 2, fit(n - 5)),
            "途切れあり（間に合わない 3 回・不足 120 サンプル・捨てた 2）"
        );
        let two = super::glitch_summary(3, 120, 2, fit(10));
        let lines: Vec<&str> = two.lines().collect();
        assert_eq!(
            lines,
            [
                "途切れあり（間に合わない 3 回・",
                "出力の不足 120 サンプル・捨てたブロック 2）"
            ]
        );
    }

    /// 操作できないスライダーの色：塗りもつまみもアクセントの青を使わず、つまみの縁を消す
    #[test]
    fn disabled_slider_is_gray() {
        use eframe::egui::{Stroke, Visuals};
        let mut v = Visuals::dark();
        v.selection.bg_fill = super::theme::ACCENT;
        super::disabled_slider_visuals(&mut v);
        for c in [v.selection.bg_fill, v.widgets.noninteractive.bg_fill] {
            assert_ne!(c, super::theme::ACCENT);
            // 灰色（青みが強くない）：青と赤の差が 20 以下
            assert!(i32::from(c.b()) - i32::from(c.r()) <= 20, "{c:?}");
        }
        assert_eq!(v.widgets.noninteractive.fg_stroke, Stroke::NONE);
    }

    #[test]
    fn device_name_keeps_distinguishing_parts() {
        let fit = |n: usize| move |s: &str| s.chars().count() <= n;
        assert_eq!(
            shorten_device_name("Loopback Output (Example Virtual Cable)", fit(40)),
            "Loopback Output (Example Virtual Cable)"
        );
        assert_eq!(
            shorten_device_name("Loopback Output (Example Virtual Cable)", fit(32)),
            "Loopback Output (…Virtual Cable)"
        );
        assert_eq!(
            shorten_device_name("Loopback A Output (Example Cable A)", fit(30)),
            "Loopback A Output (…Cable A)"
        );
        assert_eq!(
            shorten_device_name("スピーカー (2- Example Audio Device)", fit(20)),
            "スピーカー (2- …Device)"
        );
        // 前の名前だけで収まらないときは、真ん中を削る
        let s = shorten_device_name("A very long device name without any parenthesis", fit(20));
        assert!(
            s.chars().count() <= 20
                && s.contains('…')
                && s.starts_with("A very")
                && s.ends_with("sis"),
            "{s}"
        );
    }
}
