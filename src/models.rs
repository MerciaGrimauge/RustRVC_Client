//! ONNX のモデル群（HuBERT・RMVPE・合成器・index 検索）の読み込みと実行。

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use ort::{
    environment::Environment,
    ep,
    session::{Session, builder::GraphOptimizationLevel},
    value::Tensor,
};
use serde::Deserialize;

use crate::ortx;

pub const FEAT_DIM: usize = 768;

#[derive(Debug, Deserialize)]
pub struct VoiceConfig {
    pub name: String,
    pub version: String,
    pub f0: i64,
    pub sr: Option<String>,
    pub config: Vec<serde_json::Value>,
}

impl VoiceConfig {
    /// 声のフォルダの config.json を読み、中身を確かめる（エラーにはファイル名を入れる）
    pub fn load(voice_dir: &Path) -> Result<Self> {
        let path = voice_dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("読めない: {}", path.display()))?;
        let v: VoiceConfig = serde_json::from_str(&text)
            .with_context(|| format!("形式が違う: {}", path.display()))?;
        v.validate()
            .with_context(|| format!("対応していない声のモデル: {}", path.display()))?;
        Ok(v)
    }

    /// RVC v2・F0 ありで、サンプルレートとアップサンプルの積が合っていること
    pub fn validate(&self) -> Result<()> {
        if self.version != "v2" {
            bail!("RVC v2 だけに対応（version = {}）", self.version);
        }
        if self.f0 != 1 {
            bail!("F0 ありのモデルだけに対応");
        }
        let sr = self.sample_rate()?;
        if !(8000..=96000).contains(&sr) {
            bail!("サンプルレートが範囲外: {sr}");
        }
        let upp = self.upsample_product()?;
        // 合成器は 10ms（100 フレーム／秒）ごとに upp サンプルを出す
        if upp * 100 != sr as usize {
            bail!("アップサンプルの積（{upp}）とサンプルレート（{sr}）が合わない");
        }
        Ok(())
    }

    /// config の 13 番目（upsample_rates）の積
    pub fn upsample_product(&self) -> Result<usize> {
        let a = self
            .config
            .get(12)
            .and_then(|v| v.as_array())
            .context("config に upsample_rates がない")?;
        let mut p = 1usize;
        for v in a {
            let r = usize::try_from(
                v.as_u64()
                    .context("upsample_rates に数値でない要素がある")?,
            )
            .context("upsample_rates の値が大きすぎる")?;
            p = p
                .checked_mul(r)
                .context("upsample_rates の積が大きすぎる")?;
        }
        Ok(p)
    }

    /// 合成器の出力のサンプルレート（config の最後の要素）。
    pub fn sample_rate(&self) -> Result<u32> {
        self.config
            .last()
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .context("config の最後にサンプルレートがない")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(version: &str, f0: i64, ups: serde_json::Value, sr: u64) -> VoiceConfig {
        let mut c: Vec<serde_json::Value> = (0..12).map(|_| serde_json::Value::from(0)).collect();
        c.push(ups);
        c.extend([
            serde_json::Value::from(0),
            serde_json::Value::from(0),
            serde_json::Value::from(0),
            serde_json::Value::from(sr),
        ]);
        VoiceConfig {
            name: "t".into(),
            version: version.into(),
            f0,
            sr: None,
            config: c,
        }
    }

    #[test]
    fn validate_voice_config() {
        // 40k の RVC v2（10・10・2・2 = 400）
        assert!(
            cfg("v2", 1, serde_json::json!([10, 10, 2, 2]), 40000)
                .validate()
                .is_ok()
        );
        assert!(
            cfg("v1", 1, serde_json::json!([10, 10, 2, 2]), 40000)
                .validate()
                .is_err()
        );
        assert!(
            cfg("v2", 0, serde_json::json!([10, 10, 2, 2]), 40000)
                .validate()
                .is_err()
        );
        // 積とサンプルレートが合わない
        assert!(
            cfg("v2", 1, serde_json::json!([10, 10, 2, 2]), 48000)
                .validate()
                .is_err()
        );
        // 数値でない要素
        assert!(
            cfg("v2", 1, serde_json::json!([10, "x", 2, 2]), 40000)
                .validate()
                .is_err()
        );
        // 要素が足りない
        let mut short = cfg("v2", 1, serde_json::json!([10, 10, 2, 2]), 40000);
        short.config.truncate(5);
        assert!(short.validate().is_err());
    }
}

/// ONNX Runtime の DLL を読み込み、環境を作る。DLL は環境変数 ORT_DYLIB_PATH か引数で指定する。
pub fn init_ort(dylib: Option<&Path>) -> Result<Environment> {
    let path: PathBuf = match dylib {
        Some(p) => p.to_path_buf(),
        // 環境変数が無ければ、exe の隣の onnxruntime.dll（配布の形）を使う
        None => match std::env::var_os("ORT_DYLIB_PATH") {
            Some(p) => PathBuf::from(p),
            None => {
                let near = std::env::current_exe()
                    .ok()
                    .and_then(|e| e.parent().map(|d| d.join("onnxruntime.dll")));
                near.filter(|p| p.exists()).context("onnxruntime.dll が見つかりません（exe の隣に置くか、ORT_DYLIB_PATH を設定してください）")?
            }
        },
    };
    let builder = ortx!(ort::init_from(&path))?;
    ortx!(builder.with_name("rustrvc").build())
}

fn open(env: &Environment, path: &Path, device: Device) -> Result<Session> {
    let mut b = ortx!(Session::builder(env))?;
    b = ortx!(b.with_optimization_level(GraphOptimizationLevel::Level3))?;
    b = match device {
        Device::Cuda(id) => {
            // 入力の形が変わるたびの総当たり探索で音が止まらないよう、探索は軽い方式にする
            let cuda = ep::CUDA::default()
                .with_device_id(id)
                .with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Heuristic);
            ortx!(b.with_execution_providers([cuda.build().error_on_failure()]))?
        }
        Device::Cpu => b,
    };
    ortx!(b.commit_from_file(path)).with_context(|| format!("読み込みに失敗: {}", path.display()))
}

#[derive(Clone, Copy, Debug)]
pub enum Device {
    Cuda(i32),
    Cpu,
}

pub struct Models {
    pub hubert: Session,
    pub rmvpe: Session,
    pub synth: Session,
    pub index: Option<Session>,
    pub voice: VoiceConfig,
    pub tgt_sr: u32,
}

impl Models {
    pub fn load(
        env: &Environment,
        base_dir: &Path,
        voice_dir: &Path,
        device: Device,
    ) -> Result<Self> {
        let voice: VoiceConfig =
            serde_json::from_str(&std::fs::read_to_string(voice_dir.join("config.json"))?)?;
        if voice.version != "v2" || voice.f0 != 1 {
            bail!("v2・F0 ありのモデルだけに対応: {}", voice.name);
        }
        let tgt_sr = voice.sample_rate()?;
        let index_path = voice_dir.join("index_knn.onnx");
        Ok(Self {
            hubert: open(env, &base_dir.join("hubert.onnx"), device)?,
            rmvpe: open(env, &base_dir.join("rmvpe.onnx"), device)?,
            synth: open(env, &voice_dir.join("synth.onnx"), device)?,
            index: if index_path.exists() {
                Some(open(env, &index_path, device)?)
            } else {
                None
            },
            voice,
            tgt_sr,
        })
    }

    /// 16kHz 波形 → 特徴量（frames × 768、20ms ごと）。
    pub fn hubert(&mut self, wav16k: &[f32]) -> Result<(usize, Vec<f32>)> {
        let input = ortx!(Tensor::from_array((
            vec![1i64, wav16k.len() as i64],
            wav16k.to_vec()
        )))?;
        let out = ortx!(self.hubert.run(ort::inputs!["wav16k" => input]))?;
        let (shape, data) = ortx!(out["feats"].try_extract_tensor::<f32>())?;
        Ok((shape[1] as usize, data.to_vec()))
    }

    /// RMVPE に渡せる長さ（フレーム数が 32 の倍数）に、末尾を 0 で埋めた長さ。
    pub fn rmvpe_len(samples: usize) -> usize {
        let frames = samples / 160 + 1;
        let frames32 = 32 * ((frames - 1) / 32 + 1);
        160 * (frames32 - 1)
    }

    /// 16kHz 波形 → salience（frames × 360、10ms ごと）。長さは rmvpe_len に合わせて埋める。
    pub fn rmvpe(&mut self, wav16k: &[f32]) -> Result<(usize, Vec<f32>)> {
        let frames = wav16k.len() / 160 + 1;
        let mut buf = wav16k.to_vec();
        buf.resize(Self::rmvpe_len(wav16k.len()), 0.0);
        let input = ortx!(Tensor::from_array((vec![1i64, buf.len() as i64], buf)))?;
        let out = ortx!(self.rmvpe.run(ort::inputs!["wav16k" => input]))?;
        let (_shape, data) = ortx!(out["salience"].try_extract_tensor::<f32>())?;
        Ok((frames, data[..frames * crate::dsp::RMVPE_BINS].to_vec()))
    }

    /// 特徴量（n × 768）→ index の上位 8 件の重み付き平均（n × 768）。
    pub fn retrieve(&mut self, feats: &[f32], n: usize) -> Result<Option<Vec<f32>>> {
        let Some(sess) = self.index.as_mut() else {
            return Ok(None);
        };
        let input = ortx!(Tensor::from_array((
            vec![n as i64, FEAT_DIM as i64],
            feats.to_vec()
        )))?;
        let out = ortx!(sess.run(ort::inputs!["feats" => input]))?;
        let (_shape, data) = ortx!(out["retrieved"].try_extract_tensor::<f32>())?;
        Ok(Some(data.to_vec()))
    }

    /// 合成器。phone は frames × 768（10ms ごと）、rnd は 192 × frames。
    pub fn synth(
        &mut self,
        phone: Vec<f32>,
        pitch: Vec<i64>,
        pitchf: Vec<f32>,
        rnd: Vec<f32>,
        sid: i64,
    ) -> Result<Vec<f32>> {
        let n = pitch.len() as i64;
        let out = ortx!(self.synth.run(ort::inputs![
            "phone" => ortx!(Tensor::from_array((vec![1i64, n, FEAT_DIM as i64], phone)))?,
            "phone_lengths" => ortx!(Tensor::from_array((vec![1i64], vec![n])))?,
            "pitch" => ortx!(Tensor::from_array((vec![1i64, n], pitch)))?,
            "pitchf" => ortx!(Tensor::from_array((vec![1i64, n], pitchf)))?,
            "sid" => ortx!(Tensor::from_array((vec![1i64], vec![sid])))?,
            "rnd" => ortx!(Tensor::from_array((vec![1i64, 192, n], rnd)))?,
        ]))?;
        let (_shape, data) = ortx!(out["audio"].try_extract_tensor::<f32>())?;
        Ok(data.to_vec())
    }
}
