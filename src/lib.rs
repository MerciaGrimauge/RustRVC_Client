//! RustRVC Client: RVC v2 の声のモデルを ONNX Runtime で動かすクライアント。

pub mod agc;
pub mod audio;
pub mod denoise;
pub mod dsp;
pub mod graph;
pub mod live;
pub mod models;
pub mod offline;
pub mod resample;
pub mod stream;

/// ort の各種エラーを anyhow に変える（ort のエラー型には Send でないものがある）。
#[macro_export]
macro_rules! ortx {
    ($e:expr) => {
        $e.map_err(|e| anyhow::anyhow!("{e}"))
    };
}
