//! 使い方:
//!   rustrvc-cli offline <base_dir> <voice_dir> <入力 16kHz wav> <出力 wav> [--key N] [--index-rate R] [--protect P] [--cpu]
//!   rustrvc-cli stream  <base_dir> <voice_dir> <入力 16kHz wav> <出力 wav> [--key N] [--index-rate R] [--block MS] [--crossfade MS] [--sola MS] [--extra MS] [--dec-ctx N] [--cpu]
//!   rustrvc-cli live    <base_dir> <voice_dir> [--in <入力>] [--out <出力>] [--seconds N] [--block MS] [--crossfade MS] [--sola MS] [--tail-margin N] ほか（リアルタイム変換。--tail-margin は先読みの 10ms のフレーム数）
//!   rustrvc-cli devices                     デバイスの一覧
//!   rustrvc-cli cable-test --in <入力> --out <出力>   出力から入力までの折り返しの遅延を測る（診断用。変換なし）
//!   既定の GPU は 0（CUDA_DEVICE_ORDER=PCI_BUS_ID の並び）。ほかの GPU は --gpu N。offline は声のフォルダに synth.onnx が要る

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use rustrvc::models::{Device, Models, init_ort};
use rustrvc::offline::{Params, convert};
use rustrvc::stream::{Stream, StreamParams};

fn read_wav_16k(path: &Path) -> Result<Vec<f32>> {
    let mut r = hound::WavReader::open(path)?;
    let spec = r.spec();
    if spec.sample_rate != 16000 {
        bail!("16kHz の wav だけに対応（今は {}Hz）", spec.sample_rate);
    }
    let ch = spec.channels as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect::<Result<_, _>>()?
        }
    };
    Ok(raw
        .chunks(ch)
        .map(|c| c.iter().sum::<f32>() / ch as f32)
        .collect())
}

fn write_wav(path: &Path, data: &[f32], sr: u32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sr,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut w = hound::WavWriter::create(path, spec)?;
    let peak = data.iter().fold(0f32, |a, &b| a.max(b.abs()));
    let g = if peak > 0.99 { 0.99 / peak } else { 1.0 };
    for s in data {
        w.write_sample(s * g)?;
    }
    w.finalize()?;
    Ok(())
}

fn pct(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// rustrvc-cli live <base_dir> <voice_dir> [--in 名前の一部] [--out 名前の一部] [--monitor 名前の一部] [--seconds N] [--prefill MS] [--key N] [--bypass]
fn live(args: &[String]) -> Result<()> {
    use rustrvc::audio::find_device;
    use rustrvc::live::{Live, LiveConfig};
    let mut cfg = LiveConfig {
        base_dir: PathBuf::from(&args[2]),
        voice_dir: PathBuf::from(&args[3]),
        device: Device::Cuda(0),
        input_id: None,
        output_id: None,
        monitor_id: None,
        params: StreamParams::default(),
        prefill_ms: 20,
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
        agc_max_gain: rustrvc::agc::MAX_GAIN_DEFAULT,
    };
    let (mut seconds, mut bypass, mut gain) = (10u64, false, 1.0f32);
    let (mut play, mut play_dev): (Option<PathBuf>, Option<String>) = (None, None);
    let mut i = 4;
    while i < args.len() {
        if args[i] == "--no-idle-skip" {
            cfg.params.idle_skip = false;
            i += 1;
            continue;
        }
        if args[i] == "--denoise" {
            cfg.denoise = true;
            i += 1;
            continue;
        }
        if args[i] == "--agc" {
            cfg.agc = true;
            i += 1;
            continue;
        }
        if args[i] == "--bypass" {
            bypass = true;
            i += 1;
            continue;
        }
        if args[i] == "--auto-block" {
            cfg.auto_block = true;
            i += 1;
            continue;
        }
        if args[i] == "--gpu" {
            cfg.device = Device::Cuda(args.get(i + 1).context("値がない")?.parse()?);
            i += 2;
            continue;
        }
        if args[i] == "--measure-loop" {
            cfg.measure_loop = true;
            i += 1;
            continue;
        }
        if args[i] == "--no-parallel" {
            cfg.params.parallel = false;
            i += 1;
            continue;
        }
        if args[i] == "--fp32" {
            cfg.params.fp16 = false;
            i += 1;
            continue;
        }
        if args[i] == "--no-index" {
            cfg.params.index_rate = 0.0;
            i += 1;
            continue;
        }
        if args[i] == "--no-low-latency" {
            cfg.low_latency = false;
            i += 1;
            continue;
        }
        let v = args.get(i + 1).context("値がない")?;
        match args[i].as_str() {
            "--in" => cfg.input_id = find_device(true, Some(v))?.map(|d| d.id),
            "--out" => cfg.output_id = find_device(false, Some(v))?.map(|d| d.id),
            "--monitor" => cfg.monitor_id = find_device(false, Some(v))?.map(|d| d.id),
            "--seconds" => seconds = v.parse()?,
            "--prefill" => cfg.prefill_ms = v.parse()?,
            "--key" => cfg.params.key = v.parse()?,
            "--block" => cfg.params.block_ms = v.parse()?,
            "--crossfade" => cfg.params.crossfade_ms = v.parse()?,
            "--sola" => cfg.params.sola_ms = v.parse()?,
            "--tail-margin" => cfg.params.tail_margin = v.parse()?,
            "--gate" => cfg.params.gate_threshold = v.parse()?,
            "--rms-mix" => cfg.params.rms_mix = v.parse()?,
            "--input-gain" => cfg.params.input_gain = v.parse()?,
            "--agc-max" => cfg.agc_max_gain = v.parse()?,
            "--gain" => gain = v.parse()?,
            "--target-periods" => cfg.out_target_periods = v.parse()?,
            "--record" => cfg.record_out = Some(PathBuf::from(v)),
            "--play" => play = Some(PathBuf::from(v)),
            "--play-dev" => play_dev = find_device(false, Some(v))?.map(|d| d.id),
            o => bail!("不明な引数: {o}"),
        }
        i += 2;
    }
    let env = init_ort(None)?;
    // 音量・素通しは開始の時点から反映する
    cfg.bypass = bypass;
    cfg.out_gain = gain;
    // 見積もりの式には、実際に使う値（既定ではなく引数で変えた値）を使う
    let used = cfg.params.clone();
    let live = Live::start(env, cfg)?;
    // 診断用（--play）：16kHz の wav を別の出力デバイス（仮想ケーブルなど）に再生して、入力の代わりにする
    let player = match &play {
        Some(p) => {
            use rustrvc::audio::{IoStats, mix_format, spawn_render};
            use rustrvc::resample::Resampler;
            let audio = read_wav_16k(p)?;
            let (sr, _) = mix_format(play_dev.as_deref(), false)?;
            let mut rs = Resampler::new(16000, sr, 32);
            let mut buf = Vec::new();
            rs.process(&audio, &mut buf);
            let (mut prod, cons) = rtrb::RingBuffer::<f32>::new(buf.len() + sr);
            for v in buf {
                let _ = prod.push(v);
            }
            let g = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(1.0f32.to_bits()));
            println!(
                "再生: {}（{:.1} 秒）",
                p.display(),
                audio.len() as f64 / 16000.0
            );
            Some(spawn_render(
                play_dev.clone(),
                true,
                2,
                cons,
                g,
                std::sync::Arc::new(IoStats::default()),
            ))
        }
        None => None,
    };
    for k in 0..seconds {
        std::thread::sleep(std::time::Duration::from_secs(1));
        let s = live.snapshot();
        if let Some(e) = &s.error {
            bail!("停止: {e}");
        }
        if k == 0 {
            println!(
                "入力の周期 {:.2}ms（低遅延モード {}）、出力の周期 {:.2}ms（低遅延モード {}）",
                s.in_period_ms, s.in_low_latency, s.out_period_ms, s.out_low_latency
            );
        }
        println!(
            "[ブロック {}ms 切替 {}{}] 処理 平均 {:.1}ms 最大 {:.1}ms（2 秒の最大 {:.1}）（HuBERT {:.1} RMVPE {:.1} index {:.1} 合成 {:.1}）超過 {} 出力の不足 {} 入力の取りこぼし {} 捨てたブロック 入力{}・出力{} 遅延の見積もり {:.0}ms 入力 {:.0}dB 出力 {:.0}dB {}",
            s.block_ms,
            s.block_switches,
            if s.rebuilding { " 準備中" } else { "" },
            s.proc_ms_avg,
            s.proc_ms_max,
            s.proc_ms_max_2s,
            s.hubert_ms,
            s.rmvpe_ms,
            s.index_ms,
            s.synth_ms,
            s.overruns,
            s.underrun_samples,
            s.dropped_in_samples,
            s.skipped_in_blocks,
            s.skipped_out_blocks,
            s.latency_est_ms,
            s.in_level_db,
            s.out_level_db,
            s.auto_note
        );
        println!(
            "  ずれの補正 {} 回（目標 {:.0}・水位 {:.0} サンプル）MMCSS {} fp16 {}",
            s.drift_adjusted, s.drift_setpoint, s.drift_level, s.mmcss, s.fp16_loaded
        );
        println!(
            "  推論を止めたブロック {}（今 {}）ノイズ抑制 {:.3}ms/ブロック 自動音量の倍率 {:.2}",
            s.idle_blocks, s.idle_now, s.denoise_ms, s.agc_gain
        );
    }
    let s = live.snapshot();
    if !s.loop_ms.is_empty() {
        let mut v = s.loop_ms.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p = &used;
        let alg = (p.crossfade_ms + p.sola_ms) as f64 + p.tail_margin as f64 * 10.0;
        println!(
            "折り返しの測定値（出力側＋入力側）: {} 回、中央値 {:.1}ms、最小 {:.1}ms、最大 {:.1}ms",
            v.len(),
            v[v.len() / 2],
            v[0],
            v[v.len() - 1]
        );
        println!(
            "変換の遅延の見積もり = 折り返し {:.1} ＋ 推論 {:.1} ＋ クロスフェード・SOLA・先読み {:.0} ＋ ブロックの待ち 0〜{} ms = {:.0}〜{:.0}ms",
            v[v.len() / 2],
            s.proc_ms_avg,
            alg,
            p.block_ms,
            v[v.len() / 2] + s.proc_ms_avg + alg,
            v[v.len() / 2] + s.proc_ms_avg + alg + p.block_ms as f64
        );
    }
    live.stop();
    if let Some(p) = player {
        p.stop()?;
    }
    Ok(())
}

/// rustrvc-cli cable-test --in 名前の一部 --out 名前の一部：出力にクリックを出し、入力に戻るまでの時間を測る（変換なし）
fn cable_test(args: &[String]) -> Result<()> {
    use rustrvc::audio::{IoStats, find_device, mix_format, spawn_capture, spawn_render};
    use std::sync::Arc;
    use std::sync::atomic::AtomicU32;
    use std::time::{Duration, Instant};
    let (mut input, mut output) = (None, None);
    let mut i = 2;
    while i + 1 < args.len() {
        match args[i].as_str() {
            "--in" => input = find_device(true, Some(&args[i + 1]))?.map(|d| d.id),
            "--out" => output = find_device(false, Some(&args[i + 1]))?.map(|d| d.id),
            o => bail!("不明な引数: {o}"),
        }
        i += 2;
    }
    let (out_sr, _) = mix_format(output.as_deref(), false)?;
    let stats = Arc::new(IoStats::default());
    let (in_prod, mut in_cons) = rtrb::RingBuffer::<f32>::new(16000);
    let (mut out_prod, out_cons) = rtrb::RingBuffer::<f32>::new(out_sr);
    let gain = Arc::new(AtomicU32::new(1.0f32.to_bits()));
    let render = spawn_render(output, true, 2, out_cons, gain, stats.clone());
    let capture = spawn_capture(input, 16000, true, in_prod, stats.clone());
    std::thread::sleep(Duration::from_millis(500));
    while in_cons.pop().is_ok() {}
    let mut res = Vec::new();
    for _ in 0..10 {
        let t0 = Instant::now();
        for _ in 0..out_sr / 1000 {
            let _ = out_prod.push(0.8);
        }
        let mut got = None;
        let mut n_read = 0usize;
        while t0.elapsed() < Duration::from_millis(1000) {
            while let Ok(v) = in_cons.pop() {
                n_read += 1;
                if got.is_none() && v.abs() > 0.2 {
                    // 残っているサンプル数から、届いた時刻を逆算する
                    let left = in_cons.slots();
                    got = Some(Instant::now() - Duration::from_secs_f64(left as f64 / 16000.0));
                }
            }
            std::thread::sleep(Duration::from_micros(200));
        }
        let _ = n_read;
        if let Some(g) = got {
            res.push(g.duration_since(t0).as_secs_f64() * 1e3);
        }
    }
    render.stop()?;
    capture.stop()?;
    res.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "出力の周期 {:.2}ms・入力の周期 {:.2}ms、折り返し（変換なし）{} 回: 中央値 {:.1}ms、最小 {:.1}ms、最大 {:.1}ms",
        stats
            .out_period_us
            .load(std::sync::atomic::Ordering::Relaxed) as f64
            / 1000.0,
        stats
            .in_period_us
            .load(std::sync::atomic::Ordering::Relaxed) as f64
            / 1000.0,
        res.len(),
        res.get(res.len() / 2).copied().unwrap_or(f64::NAN),
        res.first().copied().unwrap_or(f64::NAN),
        res.last().copied().unwrap_or(f64::NAN)
    );
    Ok(())
}

fn main() -> Result<()> {
    // CUDA の番号を nvidia-smi と同じ並び（PCI の順）にする
    // SAFETY: ほかのスレッドを作る前に一度だけ設定する
    unsafe { std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID") };
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("cable-test") {
        return cable_test(&args);
    }
    if args.get(1).map(|s| s.as_str()) == Some("devices") {
        for (cap, label) in [(true, "入力"), (false, "出力")] {
            println!("[{label}]");
            for d in rustrvc::audio::list_devices(cap)? {
                println!("  {}\t{}", d.name, d.id);
            }
        }
        return Ok(());
    }
    if args.get(1).map(|s| s.as_str()) == Some("live") && args.len() >= 4 {
        return live(&args);
    }
    if args.len() < 6 || !(args[1] == "offline" || args[1] == "stream") {
        bail!(
            "使い方:\n  rustrvc-cli offline|stream <base_dir> <voice_dir> <in.wav> <out.wav> [オプション]\n  rustrvc-cli live <base_dir> <voice_dir> [オプション]\n  rustrvc-cli devices\n  rustrvc-cli cable-test [オプション]\n詳しくは README を見てください。"
        );
    }
    let mode = args[1].as_str();
    let (base, voice, src, dst) = (
        PathBuf::from(&args[2]),
        PathBuf::from(&args[3]),
        PathBuf::from(&args[4]),
        PathBuf::from(&args[5]),
    );
    let mut p = Params {
        key: 0.0,
        index_rate: 0.75,
        protect: 0.33,
        seed: 0,
    };
    let mut sp = StreamParams::default();
    let mut device = Device::Cuda(0);
    let mut denoise = false;
    let (mut agc_on, mut agc_max) = (false, rustrvc::agc::MAX_GAIN_DEFAULT);
    let mut i = 6;
    while i < args.len() {
        if args[i] == "--no-idle-skip" {
            sp.idle_skip = false;
            i += 1;
            continue;
        }
        if args[i] == "--denoise" {
            denoise = true;
            i += 1;
            continue;
        }
        if args[i] == "--agc" {
            agc_on = true;
            i += 1;
            continue;
        }
        if args[i] == "--cpu" {
            device = Device::Cpu;
            i += 1;
            continue;
        }
        if args[i] == "--no-phase-sync" {
            sp.phase_sync = false;
            i += 1;
            continue;
        }
        if args[i] == "--noise-sync" {
            sp.noise_sync = true;
            i += 1;
            continue;
        }
        if args[i] == "--fp32" {
            sp.fp16 = false;
            i += 1;
            continue;
        }
        if args[i] == "--no-parallel" {
            sp.parallel = false;
            i += 1;
            continue;
        }
        if args[i] == "--gpu" {
            device = Device::Cuda(args.get(i + 1).context("値がない")?.parse()?);
            i += 2;
            continue;
        }
        let v = args.get(i + 1).context("値がない")?;
        match args[i].as_str() {
            "--key" => {
                p.key = v.parse()?;
                sp.key = p.key;
            }
            "--index-rate" => {
                p.index_rate = v.parse()?;
                sp.index_rate = p.index_rate;
            }
            "--protect" => {
                p.protect = v.parse()?;
                sp.protect = p.protect;
            }
            "--block" => sp.block_ms = v.parse()?,
            "--crossfade" => sp.crossfade_ms = v.parse()?,
            "--sola" => sp.sola_ms = v.parse()?,
            "--extra" => sp.extra_ms = v.parse()?,
            "--dec-ctx" => sp.dec_ctx = v.parse()?,
            "--rmvpe-frames" => sp.rmvpe_frames = v.parse()?,
            "--tail-margin" => sp.tail_margin = v.parse()?,
            "--gate" => sp.gate_threshold = v.parse()?,
            "--rms-mix" => sp.rms_mix = v.parse()?,
            "--input-gain" => sp.input_gain = v.parse()?,
            "--agc-max" => agc_max = v.parse()?,
            "--xfade" => {
                sp.xfade = match v.as_str() {
                    "power" => rustrvc::stream::Xfade::Power,
                    "split" => rustrvc::stream::Xfade::Split,
                    "amp" => rustrvc::stream::Xfade::Amplitude,
                    o => bail!("--xfade は power・split・amp のどれか: {o}"),
                }
            }
            o => bail!("不明な引数: {o}"),
        }
        i += 2;
    }

    let env = init_ort(None)?;
    let audio = read_wav_16k(&src)?;

    if mode == "offline" {
        let t = std::time::Instant::now();
        let mut m = Models::load(&env, &base, &voice, device)?;
        println!(
            "モデルの読み込み {:.0}ms（{:?}）",
            t.elapsed().as_secs_f64() * 1e3,
            device
        );
        let (out, im) = convert(&mut m, &audio, &p)?;
        println!(
            "入力 {:.2}s → 出力 {:.2}s @ {}Hz、時間 {}",
            audio.len() as f64 / 16000.0,
            out.len() as f64 / m.tgt_sr as f64,
            m.tgt_sr,
            im.times_ms
                .iter()
                .map(|(k, v)| format!("{k} {v:.0}ms"))
                .collect::<Vec<_>>()
                .join("、")
        );
        write_wav(&dst, &out, m.tgt_sr)?;
        return Ok(());
    }

    // stream：ファイルをブロックずつ流し込み、1 ブロックごとの処理時間を測る
    let t = std::time::Instant::now();
    let mut st = Stream::new(&env, &base, &voice, device, sp.clone())?;
    println!(
        "モデルの読み込み {:.0}ms（{:?}）",
        t.elapsed().as_secs_f64() * 1e3,
        device
    );
    let b = st.block_len16();
    println!(
        "設定 {:?}、アルゴリズムの遅延 {}ms",
        sp,
        st.algorithmic_latency_ms()
    );
    let mut out_all = Vec::new();
    let mut blk = Vec::new();
    let (mut tot, mut hub, mut rmv, mut idx, mut syn) = (vec![], vec![], vec![], vec![], vec![]);
    let warmup = 10;
    let mut den = rustrvc::denoise::Denoiser::new();
    let mut agc = rustrvc::agc::Agc::new();
    agc.set_max_gain(agc_max);
    let mut den_ms = Vec::new();
    let mut inb = vec![0.0f32; b];
    let mut idle_n = 0usize;
    for (k, chunk) in audio.chunks_exact(b).enumerate() {
        inb.copy_from_slice(chunk);
        if denoise {
            let td = std::time::Instant::now();
            den.process(&mut inb, true);
            den_ms.push(td.elapsed().as_secs_f64() * 1e3);
        }
        // 入力の自動音量（live と同じく、ノイズ抑制の後。オンの間はストリームの入力の音量を 1 にする）
        if agc_on {
            agc.process(&mut inb, true, sp.input_gain);
            st.set_input_gain(1.0);
        }
        st.step(&inb, &mut blk)?;
        out_all.extend_from_slice(&blk);
        // 推論を止めたブロックは処理時間に数えない
        if st.idle() {
            idle_n += 1;
            continue;
        }
        if k >= warmup {
            let t = &st.last;
            tot.push(t.total);
            hub.push(t.hubert);
            rmv.push(t.rmvpe);
            idx.push(t.index);
            syn.push(t.synth);
        }
    }
    let n = tot.len();
    let block_ms = sp.block_ms as f64;
    let over = tot.iter().filter(|&&v| v > block_ms).count();
    println!("ブロック数 {n}（最初の {warmup} を除く）");
    for (name, v) in [
        ("合計", &mut tot),
        ("HuBERT", &mut hub),
        ("RMVPE", &mut rmv),
        ("index", &mut idx),
        ("合成", &mut syn),
    ] {
        let mean = if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f64>() / v.len() as f64
        };
        println!(
            "  {name}: 平均 {mean:.2}ms、中央値 {:.2}ms、99% {:.2}ms、最大 {:.2}ms",
            pct(v, 0.5),
            pct(v, 0.99),
            pct(v, 1.0)
        );
    }
    println!("  ブロック長 {block_ms}ms を超えた回数 {over}/{n}");
    println!("  推論を止めたブロック {idle_n}/{}", audio.len() / b);
    if denoise {
        println!(
            "  ノイズ抑制: 平均 {:.3}ms、最大 {:.3}ms、遅延 {:.2}ms",
            den_ms.iter().sum::<f64>() / den_ms.len().max(1) as f64,
            pct(&mut den_ms, 1.0),
            den.latency_ms()
        );
    }
    write_wav(&dst, &out_all, st.tgt_sr())?;
    Ok(())
}
