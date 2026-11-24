//! WASAPI の録音・再生スレッド（共有モード、イベント駆動）。
//!
//! デバイス本来のフォーマット（多くは 48kHz・ステレオ・float）で開き、チャンネルの変換とリサンプルは自前で行う。
//! 低遅延の共有モード（IAudioClient3、周期を 10ms より短くできる）が使えれば使う。
//! スレッドの中ではメモリの確保・ロックをしない。受け渡しはロックなしのリングバッファ（rtrb）。

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::thread::JoinHandle;

use anyhow::{Result, anyhow, bail};
use wasapi::{
    DeviceEnumerator, Direction, SampleType, StreamMode, TimingMode, WaveFormat, initialize_mta,
};

use crate::resample::Resampler;

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub id: String,
    pub name: String,
}

fn wa<T>(r: Result<T, wasapi::WasapiError>) -> Result<T> {
    r.map_err(|e| anyhow!("WASAPI: {e}"))
}

pub fn list_devices(capture: bool) -> Result<Vec<DeviceInfo>> {
    let _ = initialize_mta();
    let en = wa(DeviceEnumerator::new())?;
    let dir = if capture {
        Direction::Capture
    } else {
        Direction::Render
    };
    let mut v = Vec::new();
    for d in &wa(en.get_device_collection(dir))? {
        let d = wa(d)?;
        v.push(DeviceInfo {
            id: wa(d.get_id())?,
            name: wa(d.get_friendlyname())?,
        });
    }
    Ok(v)
}

/// 名前の一部で探す（大文字小文字は区別しない）。None なら既定のデバイス。
pub fn find_device(capture: bool, name_part: Option<&str>) -> Result<Option<DeviceInfo>> {
    let Some(part) = name_part else {
        return Ok(None);
    };
    let part = part.to_lowercase();
    let list = list_devices(capture)?;
    let found: Vec<_> = list
        .into_iter()
        .filter(|d| d.name.to_lowercase().contains(&part))
        .collect();
    match found.len() {
        0 => Err(anyhow!("デバイスが見つからない: {part}")),
        1 => Ok(found.into_iter().next()),
        _ => Err(anyhow!(
            "複数のデバイスが当てはまる: {:?}",
            found.iter().map(|d| &d.name).collect::<Vec<_>>()
        )),
    }
}

#[derive(Default)]
pub struct IoStats {
    /// 入力のリングが満杯で捨てたサンプル数
    pub dropped_in: AtomicU64,
    /// 出力のリングが空で無音を出したサンプル数（デバイスのレート）
    pub underrun_out: AtomicU64,
    /// 周期（μs）
    pub in_period_us: AtomicU64,
    pub out_period_us: AtomicU64,
    /// 再生側でデバイスに溜まっている量の目標（μs）
    pub out_target_us: AtomicU64,
    /// 低遅延モードかどうか（1 = IAudioClient3）
    pub in_low_latency: AtomicBool,
    pub out_low_latency: AtomicBool,
    /// MMCSS に登録できたか（録音・再生）
    pub in_mmcss: AtomicBool,
    pub out_mmcss: AtomicBool,
}

pub struct AudioThread {
    handle: Option<JoinHandle<Result<()>>>,
    stop: Arc<AtomicBool>,
}

impl Drop for AudioThread {
    /// stop を呼ばずに捨てられても（エラーで抜けたときなど）、スレッドを止めてデバイスを閉じる
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl AudioThread {
    pub fn stop(mut self) -> Result<()> {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            h.join().map_err(|_| anyhow!("音声スレッドが異常終了"))??;
        }
        Ok(())
    }
    /// 終わっていれば、その理由（エラー）を返してスレッドを片づける
    pub fn take_error(&mut self) -> Option<String> {
        if self
            .handle
            .as_ref()
            .map(|h| h.is_finished())
            .unwrap_or(false)
        {
            let h = self.handle.take().unwrap();
            return Some(match h.join() {
                Ok(Ok(())) => "音声スレッドが終了した".into(),
                Ok(Err(e)) => format!("{e:#}"),
                Err(_) => "音声スレッドが異常終了".into(),
            });
        }
        None
    }
    pub fn is_finished(&self) -> bool {
        self.handle
            .as_ref()
            .map(|h| h.is_finished())
            .unwrap_or(true)
    }
}

// ---------------------------------------------------------------- スレッドの優先度（MMCSS）

#[cfg(windows)]
#[link(name = "avrt")]
unsafe extern "system" {
    fn AvSetMmThreadCharacteristicsW(task_name: *const u16, task_index: *mut u32) -> isize;
    fn AvRevertMmThreadCharacteristics(handle: isize) -> i32;
}

/// MMCSS に登録して、このスレッドの優先度を上げる。捨てると元に戻す。
/// 登録するのは録音・再生のスレッドだけ（"Pro Audio"）。変換・RMVPE のスレッドは登録しない（live.rs の worker_main の先頭を参照）。
/// 登録に失敗しても動作は続ける
pub struct MmcssGuard(isize);

impl MmcssGuard {
    pub fn register(task: &str) -> Self {
        // 環境変数 RUSTRVC_NO_MMCSS があれば登録しない（音の途切れなどの切り分け用）
        if std::env::var_os("RUSTRVC_NO_MMCSS").is_some() {
            return MmcssGuard(0);
        }
        #[cfg(windows)]
        {
            let w: Vec<u16> = task.encode_utf16().chain(std::iter::once(0)).collect();
            let mut idx = 0u32;
            // SAFETY: w は NUL 終端の UTF-16、idx は有効なポインター
            let h = unsafe { AvSetMmThreadCharacteristicsW(w.as_ptr(), &mut idx) };
            MmcssGuard(h)
        }
        #[cfg(not(windows))]
        {
            let _ = task;
            MmcssGuard(0)
        }
    }
    pub fn ok(&self) -> bool {
        self.0 != 0
    }
    /// 登録しない（優先度は普通のまま）
    pub fn none() -> Self {
        MmcssGuard(0)
    }
}

impl Drop for MmcssGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.0 != 0 {
            // SAFETY: register で得たハンドル
            unsafe { AvRevertMmThreadCharacteristics(self.0) };
        }
    }
}

/// イベントの待ちが続けてタイムアウトしたら、デバイスが止まった（抜けた・無効になった）とみなす回数（200ms × 10 = 2 秒）
const MAX_TIMEOUTS: u32 = 10;

pub struct Opened {
    pub client: wasapi::AudioClient,
    pub sr: usize,
    pub channels: usize,
    pub period_frames: usize,
    pub low_latency: bool,
}

fn get_device(id: Option<&str>, dir: Direction) -> Result<wasapi::Device> {
    let en = wa(DeviceEnumerator::new())?;
    match id {
        Some(id) => wa(en.get_device(id)),
        None => wa(en.get_default_device(dir)),
    }
}

/// デバイスの共有モードのフォーマット（サンプルレート、チャンネル数）
pub fn mix_format(id: Option<&str>, capture: bool) -> Result<(usize, usize)> {
    let _ = initialize_mta();
    let dir = if capture {
        Direction::Capture
    } else {
        Direction::Render
    };
    let client = wa(get_device(id, dir)?.get_iaudioclient())?;
    let f = wa(client.get_mixformat())?;
    Ok((f.get_samplespersec() as usize, f.get_nchannels() as usize))
}

fn open_client(id: Option<&str>, dir: Direction, low_latency: bool) -> Result<Opened> {
    let dev = get_device(id, dir)?;
    let mut client = wa(dev.get_iaudioclient())?;
    let mix = wa(client.get_mixformat())?;
    let sr = mix.get_samplespersec() as usize;
    let channels = mix.get_nchannels() as usize;
    if mix.get_bitspersample() != 32 || !matches!(wa(mix.get_subformat())?, SampleType::Float) {
        bail!(
            "共有モードのフォーマットが 32bit float ではない（{} bit）",
            mix.get_bitspersample()
        );
    }
    let fmt = WaveFormat::new(32, 32, SampleType::Float, sr, channels, None);
    if low_latency {
        if let Ok(p) = client.get_shared_mode_engine_period(&fmt) {
            if client
                .initialize_shared_audio_stream(&fmt, TimingMode::Events, p.min)
                .is_ok()
            {
                return Ok(Opened {
                    client,
                    sr,
                    channels,
                    period_frames: p.min as usize,
                    low_latency: true,
                });
            }
            client = wa(dev.get_iaudioclient())?;
        }
    }
    let (def_time, _min_time) = wa(client.get_device_period())?;
    wa(client.initialize_client(
        &fmt,
        dir,
        StreamMode::EventsShared {
            autoconvert: false,
            buffer_duration_hns: def_time,
        },
        None,
    ))?;
    let period_frames = (def_time as usize * sr) / 10_000_000;
    Ok(Opened {
        client,
        sr,
        channels,
        period_frames,
        low_latency: false,
    })
}

/// 録音スレッド：デバイスのフォーマット → モノラル → out_sr にリサンプルして producer に入れる。
pub fn spawn_capture(
    id: Option<String>,
    out_sr: usize,
    low_latency: bool,
    mut prod: rtrb::Producer<f32>,
    stats: Arc<IoStats>,
) -> AudioThread {
    let stop = Arc::new(AtomicBool::new(false));
    let stop2 = stop.clone();
    let handle = std::thread::Builder::new()
        .name("capture".into())
        .spawn(move || -> Result<()> {
            let _ = initialize_mta();
            let mm = MmcssGuard::register("Pro Audio");
            stats.in_mmcss.store(mm.ok(), Ordering::Relaxed);
            let o = open_client(id.as_deref(), Direction::Capture, low_latency)?;
            stats.in_period_us.store(
                (o.period_frames * 1_000_000 / o.sr) as u64,
                Ordering::Relaxed,
            );
            stats.in_low_latency.store(o.low_latency, Ordering::Relaxed);
            let ev = wa(o.client.set_get_eventhandle())?;
            let cap = wa(o.client.get_audiocaptureclient())?;
            let bufsize = wa(o.client.get_buffer_size())? as usize;
            let ch = o.channels;
            let mut bytes = vec![0u8; bufsize * ch * 4];
            let mut mono = vec![0.0f32; bufsize];
            let mut rs = Resampler::new(o.sr, out_sr, 32);
            wa(o.client.start_stream())?;
            while !stop2.load(Ordering::Relaxed) {
                if ev.wait_for_event(200).is_err() {
                    // イベントが来ないだけでは止めない（音が無い間イベントを出さない機器があるため）。
                    // 機器に問い合わせて、抜けた・無効になったときのエラー（AUDCLNT_E_DEVICE_INVALIDATED など）だけを拾う
                    wa(cap.get_next_packet_size()).map_err(|e| {
                        anyhow!(
                            "入力のデバイスが使えなくなった（抜けた・無効になった可能性）: {e:#}"
                        )
                    })?;
                    continue;
                }
                while let Some(n) = wa(cap.get_next_packet_size())? {
                    if n == 0 {
                        break;
                    }
                    // バッファ全体を渡す（切ったスライスより実際のパケットが大きいと、wasapi がエラーを返して録音が止まるため）
                    let (frames, _info) = wa(cap.read_from_device(&mut bytes))?;
                    let frames = (frames as usize).min(bufsize);
                    for (f, m) in mono[..frames].iter_mut().enumerate() {
                        let mut s = 0.0f32;
                        for c in 0..ch {
                            let i = (f * ch + c) * 4;
                            s += f32::from_le_bytes([
                                bytes[i],
                                bytes[i + 1],
                                bytes[i + 2],
                                bytes[i + 3],
                            ]);
                        }
                        let v = s / ch as f32;
                        // ドライバーが NaN・inf を渡しても、後段のフィルターの状態を壊さないよう 0 にする
                        *m = if v.is_finite() { v } else { 0.0 };
                    }
                    let d = rs.process_into(&mono[..frames], &mut prod);
                    if d > 0 {
                        stats.dropped_in.fetch_add(d, Ordering::Relaxed);
                    }
                }
            }
            let _ = o.client.stop_stream();
            Ok(())
        })
        .expect("録音スレッドを作れない");
    AudioThread {
        handle: Some(handle),
        stop,
    }
}

/// 再生スレッド：consumer（デバイスのレート、モノラル）から取り出して全チャンネルに出す。
/// デバイスに溜める量は target_periods 周期分までにして、遅延を抑える。足りなければ無音（数を数える）。
pub fn spawn_render(
    id: Option<String>,
    low_latency: bool,
    target_periods: usize,
    mut cons: rtrb::Consumer<f32>,
    gain: Arc<AtomicU32>,
    stats: Arc<IoStats>,
) -> AudioThread {
    let stop = Arc::new(AtomicBool::new(false));
    let stop2 = stop.clone();
    let handle = std::thread::Builder::new()
        .name("render".into())
        .spawn(move || -> Result<()> {
            let _ = initialize_mta();
            let mm = MmcssGuard::register("Pro Audio");
            stats.out_mmcss.store(mm.ok(), Ordering::Relaxed);
            let o = open_client(id.as_deref(), Direction::Render, low_latency)?;
            let ev = wa(o.client.set_get_eventhandle())?;
            let ren = wa(o.client.get_audiorenderclient())?;
            let bufsize = wa(o.client.get_buffer_size())? as usize;
            let ch = o.channels;
            let target = (o.period_frames * target_periods.max(1)).min(bufsize);
            stats.out_period_us.store(
                (o.period_frames * 1_000_000 / o.sr) as u64,
                Ordering::Relaxed,
            );
            stats
                .out_target_us
                .store((target * 1_000_000 / o.sr) as u64, Ordering::Relaxed);
            stats
                .out_low_latency
                .store(o.low_latency, Ordering::Relaxed);
            let mut bytes = vec![0u8; bufsize * ch * 4];
            // 開始前に目標の量だけ無音を入れる
            wa(ren.write_to_device(&bytes[..target * ch * 4], None))?;
            wa(o.client.start_stream())?;
            let mut timeouts = 0u32;
            // 音量は 1 サンプルごとに少しずつ目標へ寄せる（スライダーを動かしたときのジッパー音を防ぐ。約 10ms で追いつく）
            let mut cur_g = f32::from_bits(gain.load(Ordering::Relaxed));
            let g_step = 1.0 / (o.sr as f32 * 0.01);
            while !stop2.load(Ordering::Relaxed) {
                if ev.wait_for_event(200).is_err() {
                    // タイムアウトでもデバイスに問い合わせて、抜けたときのエラーを拾う
                    wa(o.client.get_current_padding())?;
                    timeouts += 1;
                    if timeouts >= MAX_TIMEOUTS {
                        bail!("出力のデバイスが 2 秒間応答しない（抜けた・無効になった可能性）");
                    }
                    continue;
                }
                timeouts = 0;
                let padding = wa(o.client.get_current_padding())? as usize;
                let n = target.saturating_sub(padding);
                if n == 0 {
                    continue;
                }
                let g = f32::from_bits(gain.load(Ordering::Relaxed));
                let mut under = 0u64;
                for f in 0..n {
                    cur_g += (g - cur_g).clamp(-g_step, g_step);
                    let v = match cons.pop() {
                        Ok(v) => (v * cur_g).clamp(-1.0, 1.0),
                        Err(_) => {
                            under += 1;
                            0.0
                        }
                    };
                    let b = v.to_le_bytes();
                    for c in 0..ch {
                        let i = (f * ch + c) * 4;
                        bytes[i..i + 4].copy_from_slice(&b);
                    }
                }
                if under > 0 {
                    stats.underrun_out.fetch_add(under, Ordering::Relaxed);
                }
                wa(ren.write_to_device(&bytes[..n * ch * 4], None))?;
            }
            let _ = o.client.stop_stream();
            Ok(())
        })
        .expect("再生スレッドを作れない");
    AudioThread {
        handle: Some(handle),
        stop,
    }
}
