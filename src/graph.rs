//! 形を固定した ONNX のセッション（CUDA では CUDA Graph を使う）。
//!
//! 入出力は GPU 上の固定のテンソルに束ねておき、毎回「CPU 側の入力 → GPU へコピー → 実行 → 出力を CPU へコピー」する。
//! CUDA Graph は入出力のアドレスと形が変わらないことが前提なので、形は作るときに決め、あとから変えない。

use std::path::Path;

use anyhow::{Context, Result};
use ort::{
    environment::Environment,
    ep,
    memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType},
    session::{IoBinding, Session, builder::GraphOptimizationLevel},
    value::Tensor,
};

use crate::models::Device;
use crate::ortx;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    F32,
    I64,
}

enum Buf {
    F32 {
        host: Tensor<f32>,
        dev: Option<Tensor<f32>>,
    },
    I64 {
        host: Tensor<i64>,
        dev: Option<Tensor<i64>>,
    },
}

/// フィールドは書いた順に解放される。束ねたテンソル・IoBinding を、それを作ったセッションより先に解放する
pub struct Graph {
    binding: IoBinding,
    inputs: Vec<(String, Buf)>,
    outputs: Vec<(String, Tensor<f32>, Option<Tensor<f32>>)>,
    sess: Session,
}

pub struct InputSpec<'a> {
    pub name: &'a str,
    pub elem: Elem,
    pub shape: Vec<i64>,
}

/// 入力 1 つ・出力 1 つ（どちらも f32）の Graph を、専用のスレッドで動かすための入れ物。
/// ONNX Runtime の CUDA はスレッドごとに cuBLAS などを準備するので、毎回同じスレッドで実行する。
/// セッションの作成と CUDA Graph の記録も、そのスレッドで行う。
pub struct ThreadedGraph {
    in_buf: Vec<f32>,
    out_buf: Vec<f32>,
    mode: ThreadedMode,
    /// 専用のスレッドの結果を待つ上限（秒）。本番は 5 秒、空回し（最初の推論で DLL の読み込みや CUDA Graph の記録が入る）の間は長くする
    timeout_secs: u64,
    /// エラーの文に出すモデルの名前（ファイル名）
    label: String,
}

type Job = (Vec<f32>, Vec<f32>);
type JobResult = std::result::Result<(Vec<f32>, Vec<f32>, f64), String>;

enum ThreadedMode {
    Inline {
        g: Graph,
        in_name: String,
        out_name: String,
    },
    Thread {
        tx: Option<std::sync::mpsc::Sender<Job>>,
        rx: std::sync::mpsc::Receiver<JobResult>,
        h: Option<std::thread::JoinHandle<()>>,
    },
}

impl Drop for ThreadedGraph {
    /// 送信側を落として専用のスレッドを終わらせ、待つ（セッションと VRAM の解放を、捨てた時点で終わらせる）
    fn drop(&mut self) {
        if let ThreadedMode::Thread { tx, h, .. } = &mut self.mode {
            drop(tx.take());
            if let Some(h) = h.take() {
                let _ = h.join();
            }
        }
    }
}

impl ThreadedGraph {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        threaded: bool,
        env: &Environment,
        path: &Path,
        device: Device,
        dims: Vec<(String, i64)>,
        input: (String, Vec<i64>),
        output: (String, Vec<i64>),
    ) -> Result<Self> {
        let label = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "モデル".into());
        let in_len = input.1.iter().product::<i64>() as usize;
        let out_len = output.1.iter().product::<i64>() as usize;
        let make = {
            let (env, path) = (env.clone(), path.to_path_buf());
            let (dims, input, output) = (dims.clone(), input.clone(), output.clone());
            move || -> Result<Graph> {
                let d: Vec<(&str, i64)> = dims.iter().map(|(n, v)| (n.as_str(), *v)).collect();
                Graph::new(
                    &env,
                    &path,
                    device,
                    &d,
                    &[InputSpec {
                        name: &input.0,
                        elem: Elem::F32,
                        shape: input.1.clone(),
                    }],
                    &[(&output.0, output.1.clone())],
                )
            }
        };
        let mode = if threaded {
            let (tx, rx_job) = std::sync::mpsc::channel::<Job>();
            let (tx_res, rx) = std::sync::mpsc::channel::<JobResult>();
            let (tx_init, rx_init) = std::sync::mpsc::channel::<std::result::Result<(), String>>();
            let (in_name, out_name) = (input.0.clone(), output.0.clone());
            let h = std::thread::Builder::new()
                .name("rustrvc-graph".into())
                .spawn(move || {
                    let mut g = match make() {
                        Ok(g) => {
                            let _ = tx_init.send(Ok(()));
                            g
                        }
                        Err(e) => {
                            let _ = tx_init.send(Err(format!("{e:#}")));
                            return;
                        }
                    };
                    // MMCSS には登録しない（変換のスレッドと同じ理由。live.rs の worker_main の先頭を参照）
                    while let Ok((inp, mut out)) = rx_job.recv() {
                        let t = std::time::Instant::now();
                        g.input_f32(&in_name).copy_from_slice(&inp);
                        let r = g.run().map(|_| {
                            out.copy_from_slice(g.output(&out_name));
                            (inp, out, t.elapsed().as_secs_f64() * 1e3)
                        });
                        if tx_res.send(r.map_err(|e| format!("{e:#}"))).is_err() {
                            break;
                        }
                    }
                })?;
            rx_init
                .recv()
                .map_err(|_| anyhow::anyhow!("専用のスレッドが起動しない"))?
                .map_err(|e| anyhow::anyhow!(e))?;
            ThreadedMode::Thread {
                tx: Some(tx),
                rx,
                h: Some(h),
            }
        } else {
            ThreadedMode::Inline {
                g: make()?,
                in_name: input.0,
                out_name: output.0,
            }
        };
        Ok(Self {
            in_buf: vec![0.0; in_len],
            out_buf: vec![0.0; out_len],
            mode,
            timeout_secs: 5,
            label,
        })
    }

    /// 結果を待つ上限（秒）を変える。空回しの間は長く、本番は 5 秒にする
    pub fn set_timeout_secs(&mut self, secs: u64) {
        self.timeout_secs = secs.max(1);
    }

    pub fn input(&mut self) -> &mut [f32] {
        &mut self.in_buf
    }

    pub fn output(&self) -> &[f32] {
        &self.out_buf
    }

    /// 実行する。専用のスレッドがある場合は、その間に `meanwhile` をこのスレッドで実行する（serial なら終わってから実行する）。
    /// 戻り値は実行にかかった時間（ms）。
    pub fn run_with(
        &mut self,
        serial: bool,
        meanwhile: impl FnOnce() -> Result<()>,
    ) -> Result<f64> {
        match &mut self.mode {
            ThreadedMode::Inline {
                g,
                in_name,
                out_name,
            } => {
                meanwhile()?;
                let t = std::time::Instant::now();
                g.input_f32(in_name).copy_from_slice(&self.in_buf);
                g.run()?;
                self.out_buf.copy_from_slice(g.output(out_name));
                Ok(t.elapsed().as_secs_f64() * 1e3)
            }
            ThreadedMode::Thread { tx, rx, .. } => {
                let (in_len, out_len) = (self.in_buf.len(), self.out_buf.len());
                let job = (
                    std::mem::take(&mut self.in_buf),
                    std::mem::take(&mut self.out_buf),
                );
                let sent = match tx.as_ref() {
                    Some(t) => t.send(job).map_err(|e| Some(e.0)),
                    None => Err(None),
                };
                if let Err(back) = sent {
                    // 送れなかったら、バッファを戻してからエラーにする（長さ 0 のまま残さない）
                    match back {
                        Some((i, o)) => {
                            self.in_buf = i;
                            self.out_buf = o;
                        }
                        None => {
                            self.in_buf = vec![0.0; in_len];
                            self.out_buf = vec![0.0; out_len];
                        }
                    }
                    anyhow::bail!("専用のスレッドが止まっている");
                }
                let mut meanwhile = Some(meanwhile);
                let r_meanwhile = if serial {
                    Ok(())
                } else {
                    (meanwhile.take().unwrap())()
                };
                // GPU の呼び出しが戻らない（ドライバーの固まりなど）ときに、変換のスレッドまで止まり続けないよう、上限で諦める
                // 本番は 5 秒、空回しの間は長くする（set_timeout_secs）
                let limit = self.timeout_secs;
                let label = &self.label;
                let got = rx
                    .recv_timeout(std::time::Duration::from_secs(limit))
                    .map_err(|e| match e {
                        std::sync::mpsc::RecvTimeoutError::Timeout => anyhow::anyhow!(
                            "{label} の処理が {limit} 秒以内に終わらない（GPU が応答しない可能性）"
                        ),
                        std::sync::mpsc::RecvTimeoutError::Disconnected => {
                            anyhow::anyhow!("専用のスレッドが止まっている")
                        }
                    })
                    .and_then(|r| r.map_err(|e| anyhow::anyhow!(e)));
                let (inp, out, ms) = match got {
                    Ok(v) => v,
                    Err(e) => {
                        // 失敗してもバッファの長さを戻しておく（次に呼んだときに長さ 0 の配列で panic しないよう）
                        self.in_buf = vec![0.0; in_len];
                        self.out_buf = vec![0.0; out_len];
                        return Err(e);
                    }
                };
                self.in_buf = inp;
                self.out_buf = out;
                r_meanwhile?;
                if let Some(m) = meanwhile {
                    m()?;
                }
                Ok(ms)
            }
        }
    }
}

impl Graph {
    /// dims: ONNX の名前付きの次元を固定する値。outputs: 出力の名前と形（f32 だけ）。
    pub fn new(
        env: &Environment,
        path: &Path,
        device: Device,
        dims: &[(&str, i64)],
        inputs: &[InputSpec],
        outputs: &[(&str, Vec<i64>)],
    ) -> Result<Self> {
        let mut b = ortx!(Session::builder(env))?;
        b = ortx!(b.with_optimization_level(GraphOptimizationLevel::Level3))?;
        // 計算は GPU なので、CPU のスレッドは 1 本で足りる。待ちの間の空回り（スピン）もしない（CPU の使用率を抑える）
        b = ortx!(b.with_intra_threads(1))?;
        b = ortx!(b.with_inter_threads(1))?;
        b = ortx!(b.with_intra_op_spinning(false))?;
        for (name, v) in dims {
            b = ortx!(b.with_dimension_override(*name, *v))?;
        }
        if let Device::Cuda(id) = device {
            let mut cuda = ep::CUDA::default()
                .with_device_id(id)
                .with_conv_algorithm_search(match std::env::var("RUSTRVC_CONV_SEARCH").as_deref() {
                    // 環境変数 RUSTRVC_CONV_SEARCH で、cuDNN の畳み込みの計算方法の選び方を変えられる（既定は heuristic）
                    Ok("exhaustive") => ep::cuda::ConvAlgorithmSearch::Exhaustive,
                    Ok("default") => ep::cuda::ConvAlgorithmSearch::Default,
                    _ => ep::cuda::ConvAlgorithmSearch::Heuristic,
                })
                .with_cuda_graph(true);
            if std::env::var("RUSTRVC_VRAM_SAVE")
                .map(|v| v != "0")
                .unwrap_or(true)
            {
                // VRAM を抑える：必要な分だけ確保し、cuDNN の作業領域を最大にしない（RUSTRVC_VRAM_SAVE=0 で切る）
                cuda = cuda
                    .with_arena_extend_strategy(ep::ArenaExtendStrategy::SameAsRequested)
                    .with_conv_max_workspace(false);
            }
            b = ortx!(b.with_execution_providers([cuda.build().error_on_failure()]))?;
        }
        let sess = ortx!(b.commit_from_file(path))
            .with_context(|| format!("読み込みに失敗: {}", path.display()))?;
        let host_alloc = Allocator::default();
        let dev_alloc = match device {
            Device::Cuda(id) => Some(ortx!(Allocator::new(
                &sess,
                ortx!(MemoryInfo::new(
                    AllocationDevice::CUDA,
                    id,
                    AllocatorType::Device,
                    MemoryType::Default
                ))?
            ))?),
            Device::Cpu => None,
        };
        let mut binding = ortx!(sess.create_binding())?;
        let mut ins = Vec::new();
        for s in inputs {
            let buf = match s.elem {
                Elem::F32 => {
                    let host = ortx!(Tensor::<f32>::new(&host_alloc, s.shape.clone()))?;
                    let dev = match &dev_alloc {
                        Some(a) => Some(ortx!(Tensor::<f32>::new(a, s.shape.clone()))?),
                        None => None,
                    };
                    ortx!(binding.bind_input(s.name, dev.as_ref().unwrap_or(&host)))?;
                    Buf::F32 { host, dev }
                }
                Elem::I64 => {
                    let host = ortx!(Tensor::<i64>::new(&host_alloc, s.shape.clone()))?;
                    let dev = match &dev_alloc {
                        Some(a) => Some(ortx!(Tensor::<i64>::new(a, s.shape.clone()))?),
                        None => None,
                    };
                    ortx!(binding.bind_input(s.name, dev.as_ref().unwrap_or(&host)))?;
                    Buf::I64 { host, dev }
                }
            };
            ins.push((s.name.to_string(), buf));
        }
        let mut outs = Vec::new();
        for (name, shape) in outputs {
            let mut host = ortx!(Tensor::<f32>::new(&host_alloc, shape.clone()))?;
            let mut dev = match &dev_alloc {
                Some(a) => Some(ortx!(Tensor::<f32>::new(a, shape.clone()))?),
                None => None,
            };
            match dev.as_mut() {
                Some(d) => ortx!(binding.bind_output(*name, d.view_mut()))?,
                None => ortx!(binding.bind_output(*name, host.view_mut()))?,
            }
            outs.push((name.to_string(), host, dev));
        }
        Ok(Self {
            sess,
            binding,
            inputs: ins,
            outputs: outs,
        })
    }

    fn idx(&self, name: &str) -> usize {
        self.inputs
            .iter()
            .position(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("入力 {name} がない"))
    }

    /// CPU 側の入力バッファ（f32）。
    pub fn input_f32(&mut self, name: &str) -> &mut [f32] {
        let i = self.idx(name);
        match &mut self.inputs[i].1 {
            Buf::F32 { host, .. } => host.try_extract_tensor_mut::<f32>().expect("f32").1,
            Buf::I64 { .. } => panic!("{name} は i64"),
        }
    }

    /// CPU 側の入力バッファ（i64）。
    pub fn input_i64(&mut self, name: &str) -> &mut [i64] {
        let i = self.idx(name);
        match &mut self.inputs[i].1 {
            Buf::I64 { host, .. } => host.try_extract_tensor_mut::<i64>().expect("i64").1,
            Buf::F32 { .. } => panic!("{name} は f32"),
        }
    }

    /// CPU 側の出力（run のあとに読む）。
    pub fn output(&self, name: &str) -> &[f32] {
        let (_, host, _) = self
            .outputs
            .iter()
            .find(|(n, _, _)| n == name)
            .unwrap_or_else(|| panic!("出力 {name} がない"));
        host.try_extract_tensor::<f32>().expect("f32").1
    }

    pub fn run(&mut self) -> Result<()> {
        for (_, buf) in self.inputs.iter_mut() {
            match buf {
                Buf::F32 { host, dev: Some(d) } => ortx!(host.copy_into(d))?,
                Buf::I64 { host, dev: Some(d) } => ortx!(host.copy_into(d))?,
                _ => {}
            }
        }
        drop(ortx!(self.sess.run_binding(&self.binding))?);
        for (_, host, dev) in self.outputs.iter_mut() {
            if let Some(d) = dev {
                ortx!(d.copy_into(host))?;
            }
        }
        Ok(())
    }
}
