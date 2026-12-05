# Third-party notices

This file lists third-party software used by RustRVC Client. The source code of RustRVC Client itself is licensed under the MIT License (see `LICENSE`).

このファイルは、RustRVC Client が使うほかのソフトウェアの一覧です。RustRVC Client 自体のソースコードは MIT ライセンスです（`LICENSE`）。

## 1. Retrieval-based-Voice-Conversion-WebUI (RVC)

The Rust program does not contain RVC's source code (the conversion tools in `tools/` adapt parts of it; see section 4), but its inference pipeline is implemented to match the method of RVC v2 (for example the 48 Hz high-pass filter coefficients, the RMVPE pitch decoding, the coarse-pitch formula, the feature retrieval blending and the `protect` handling). The streaming window layout (context, crossfade, SOLA search and block), the SOLA alignment and the `rms_mix` volume matching follow the approach of RVC WebUI's real-time GUI (`gui_v1.py`, `infer/lib/rtrvc.py`). The models it runs are expected to be exported from RVC v2 models.

Rust のプログラムは RVC のソースコードを含みません（`tools/` の変換スクリプトは一部を改変して使っています。4 節）が、推論の処理は RVC v2 の方式に合わせて作っています（48Hz のハイパスの係数、RMVPE の音高の変換、粗い音高の式、index の混ぜ方、`protect` の扱いなど）。ストリーミングの窓の構成（文脈・クロスフェード・SOLA の探索幅・ブロック）、SOLA の位置合わせ、`rms_mix` の音量の合わせ方は、RVC WebUI のリアルタイムの GUI（`gui_v1.py`・`infer/lib/rtrvc.py`）の方式に合わせています。動かすモデルは、RVC v2 のモデルから書き出した物を前提にしています。

- Project: Retrieval-based-Voice-Conversion-WebUI — https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI
- License: MIT

```
MIT License

Copyright (c) 2023 liujing04
Copyright (c) 2023 源文雨
Copyright (c) 2023 Ftps

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. Runtime components installed separately (not included) / 利用者が別に入れる物（同梱しない）

These are loaded at run time and are **not distributed** with this repository or its releases. Obtain them from their official sources and follow their licenses.

実行のときに読み込む物で、このリポジトリにも Release にも **入っていません**。公式の入手先から入手し、それぞれのライセンスに従ってください。

| Component | License |
|---|---|
| ONNX Runtime (GPU) 1.32 — Microsoft | MIT License |
| NVIDIA CUDA Toolkit 13 (runtime libraries) | NVIDIA CUDA Toolkit End User License Agreement |
| NVIDIA cuDNN 9 | NVIDIA cuDNN Software License Agreement |

Models (HuBERT, RMVPE, voice models) are not included either. Their licenses and the rights to the voices are the user's responsibility.

モデル（HuBERT・RMVPE・声のモデル）も入っていません。そのライセンスと声の権利は、利用者が確かめてください。

## 3. Rust crates / Rust の crate

The crates below are the packages listed in `Cargo.lock` (including platform-specific crates that may not be compiled on Windows). Licenses were taken from the `license` field of each crate's `Cargo.toml` as published on crates.io. They are compiled into the executables when you build. Each crate's full license text is included in its source package.

下の表は `Cargo.lock` にある全パッケージです（Windows ではビルドされない、ほかの OS 用の crate も含みます）。ライセンスは、crates.io で公開されている各 crate の `Cargo.toml` の `license` 欄から写しました。ビルドすると実行ファイルに組み込まれます。各 crate のライセンスの全文は、その crate のソースに入っています。

The release zip contains `THIRD_PARTY_LICENSES.txt`, which collects the license files (LICENSE, COPYING, NOTICE and similar) from the source package of every crate built into the Windows executables. For a crate whose package has no license file and no NOTICE file, the crate is used under Apache-2.0 (when offered, including "MIT OR Apache-2.0") or BSL-1.0, and the standard text of that license (kept in `.github/licenses/`) is included.

Release の zip には `THIRD_PARTY_LICENSES.txt` を入れています。Windows の実行ファイルに組み込まれる各 crate のソースのパッケージから、ライセンスのファイル（LICENSE・COPYING・NOTICE など）を集めた物です。パッケージにライセンスのファイルも NOTICE のファイルも無い crate は、Apache-2.0（「MIT OR Apache-2.0」のように選べる物を含む）か BSL-1.0 のもとで使い、そのライセンスの標準の本文（`.github/licenses/` にある物）を入れています。

Notes / 注意:

- `nnnoiseless` (BSD-3-Clause) is linked into the executables. Its copyright notice and license are reproduced in `THIRD_PARTY_LICENSES.txt` in the release zip. / `nnnoiseless`（BSD-3-Clause）は実行ファイルに組み込まれます。その著作権表示とライセンスは、Release の zip の `THIRD_PARTY_LICENSES.txt` に入れています。
- `nnnoiseless` is a port of RNNoise and contains RNNoise's trained model weights (Xiph.Org Foundation, BSD-3-Clause). The RNNoise copyright notice and license are part of the `nnnoiseless` license file and are included in the same way. / `nnnoiseless` は RNNoise の移植で、RNNoise の学習済みの重み（Xiph.Org Foundation、BSD-3-Clause）を含みます。RNNoise の著作権表示とライセンスは `nnnoiseless` のライセンスのファイルにあり、同じく入れています。
- The Rust standard library (std, core, alloc and their dependencies; MIT OR Apache-2.0, Copyright (c) The Rust Project Contributors) is linked into the executables. It is used under MIT; its license text is the first section of `THIRD_PARTY_LICENSES.txt`, and the release zip also contains `COPYRIGHT-rust-library.html`, the standard library's notice file copied from the Rust toolchain used for the build. / Rust の標準ライブラリ（std・core・alloc とその依存先。MIT OR Apache-2.0、Copyright (c) The Rust Project Contributors）は実行ファイルに組み込まれます。MIT のもとで使い、その本文を `THIRD_PARTY_LICENSES.txt` の最初の節に入れています。Release の zip には、ビルドに使った Rust のツールチェーンから写した標準ライブラリの表示のファイル `COPYRIGHT-rust-library.html` も入れています。
- `epaint_default_fonts` includes fonts under OFL-1.1 and the Ubuntu Font Licence. Both license texts are included in `THIRD_PARTY_LICENSES.txt`. / `epaint_default_fonts` は OFL-1.1 と Ubuntu Font Licence のフォントを含みます。どちらの本文も `THIRD_PARTY_LICENSES.txt` に入れています。
- If you distribute executables you built yourself, include the same notices (for example by running `python .github/scripts/collect_licenses.py THIRD_PARTY_LICENSES.txt`, which also writes `COPYRIGHT-rust-library.html` next to it). / 自分でビルドした実行ファイルを配る場合は、同じ表示を添えてください（`python .github/scripts/collect_licenses.py THIRD_PARTY_LICENSES.txt` で作れます。隣に `COPYRIGHT-rust-library.html` も書き出します）。
- For crates with a choice of licenses ("OR"), RustRVC Client uses them under a permissive option (MIT or Apache-2.0 where available).

| Crate | Version | License |
|---|---|---|
| ab_glyph | 0.2.32 | Apache-2.0 |
| ab_glyph_rasterizer | 0.1.10 | Apache-2.0 |
| accesskit | 0.25.2 | MIT OR Apache-2.0 |
| accesskit_atspi_common | 0.21.1 | MIT OR Apache-2.0 |
| accesskit_consumer | 0.39.2 | MIT OR Apache-2.0 |
| accesskit_ios | 0.2.2 | MIT OR Apache-2.0 |
| accesskit_macos | 0.27.2 | MIT OR Apache-2.0 |
| accesskit_unix | 0.24.1 | MIT OR Apache-2.0 |
| accesskit_windows | 0.35.2 | MIT OR Apache-2.0 |
| accesskit_winit | 0.34.2 | Apache-2.0 |
| adler2 | 2.0.1 | 0BSD OR MIT OR Apache-2.0 |
| ahash | 0.8.12 | MIT OR Apache-2.0 |
| android-activity | 0.6.1 | MIT OR Apache-2.0 |
| android-properties | 0.2.2 | MIT |
| anyhow | 1.0.104 | MIT OR Apache-2.0 |
| anymap3 | 1.1.0 | BlueOak-1.0.0 OR MIT OR Apache-2.0 |
| arboard | 3.7.0 | MIT OR Apache-2.0 |
| array-init | 2.1.0 | MIT OR Apache-2.0 |
| arrayref | 0.3.9 | BSD-2-Clause |
| arrayvec | 0.7.8 | MIT OR Apache-2.0 |
| as-raw-xcb-connection | 1.0.1 | MIT OR Apache-2.0 |
| async-broadcast | 0.7.2 | MIT OR Apache-2.0 |
| async-channel | 2.5.0 | Apache-2.0 OR MIT |
| async-executor | 1.14.1 | Apache-2.0 OR MIT |
| async-io | 2.6.0 | Apache-2.0 OR MIT |
| async-lock | 3.5.0 | Apache-2.0 OR MIT |
| async-process | 2.5.0 | Apache-2.0 OR MIT |
| async-recursion | 1.2.0 | MIT OR Apache-2.0 |
| async-signal | 0.2.14 | Apache-2.0 OR MIT |
| async-task | 4.7.1 | Apache-2.0 OR MIT |
| async-trait | 0.1.92 | MIT OR Apache-2.0 |
| atomic-waker | 1.1.2 | Apache-2.0 OR MIT |
| atspi | 0.29.0 | Apache-2.0 OR MIT |
| atspi-common | 0.13.0 | Apache-2.0 OR MIT |
| atspi-proxies | 0.13.0 | Apache-2.0 OR MIT |
| autocfg | 1.5.1 | Apache-2.0 OR MIT |
| bitflags | 1.3.2 | MIT/Apache-2.0 |
| bitflags | 2.13.2 | MIT OR Apache-2.0 |
| block2 | 0.5.1 | MIT |
| block2 | 0.6.2 | MIT |
| blocking | 1.7.0 | Apache-2.0 OR MIT |
| bumpalo | 3.20.4 | MIT OR Apache-2.0 |
| bytemuck | 1.25.2 | Zlib OR Apache-2.0 OR MIT |
| bytemuck_derive | 1.12.1 | Zlib OR Apache-2.0 OR MIT |
| byteorder-lite | 0.1.0 | Unlicense OR MIT |
| bytes | 1.12.2 | MIT |
| calloop | 0.13.0 | MIT |
| calloop | 0.14.5 | MIT |
| calloop-wayland-source | 0.3.0 | MIT |
| calloop-wayland-source | 0.4.1 | MIT |
| cc | 1.11.2 | MIT OR Apache-2.0 |
| cfg-if | 1.0.5 | MIT OR Apache-2.0 |
| cfg_aliases | 0.2.2 | MIT |
| cgl | 0.3.2 | MIT / Apache-2.0 |
| clipboard-win | 5.4.3 | BSL-1.0 |
| color | 0.3.3 | Apache-2.0 OR MIT |
| combine | 4.6.9 | MIT |
| concurrent-queue | 2.5.0 | Apache-2.0 OR MIT |
| core-foundation | 0.9.4 | MIT OR Apache-2.0 |
| core-foundation-sys | 0.8.7 | MIT OR Apache-2.0 |
| core-graphics | 0.23.2 | MIT OR Apache-2.0 |
| core-graphics-types | 0.1.3 | MIT OR Apache-2.0 |
| crc32fast | 1.5.5 | MIT OR Apache-2.0 |
| crossbeam-utils | 0.8.23 | MIT OR Apache-2.0 |
| crunchy | 0.2.4 | MIT |
| cursor-icon | 1.2.0 | MIT OR Apache-2.0 OR Zlib |
| dispatch | 0.2.0 | MIT |
| dispatch2 | 0.3.1 | Zlib OR Apache-2.0 OR MIT |
| dlib | 0.5.3 | MIT |
| document-features | 0.2.12 | MIT OR Apache-2.0 |
| downcast-rs | 1.2.1 | MIT/Apache-2.0 |
| dpi | 0.1.2 | Apache-2.0 AND MIT |
| easyfft | 0.4.2 | MIT OR Apache-2.0 |
| ecolor | 0.37.0 | MIT OR Apache-2.0 |
| eframe | 0.37.0 | MIT OR Apache-2.0 |
| egui | 0.37.0 | MIT OR Apache-2.0 |
| egui-winit | 0.37.0 | MIT OR Apache-2.0 |
| egui_glow | 0.37.0 | MIT OR Apache-2.0 |
| either | 1.19.0 | MIT OR Apache-2.0 |
| emath | 0.37.0 | MIT OR Apache-2.0 |
| endi | 1.1.1 | MIT |
| enumflags2 | 0.7.12 | MIT OR Apache-2.0 |
| enumflags2_derive | 0.7.12 | MIT OR Apache-2.0 |
| epaint | 0.37.0 | MIT OR Apache-2.0 |
| epaint_default_fonts | 0.37.0 | (MIT OR Apache-2.0) AND OFL-1.1 AND Ubuntu-font-1.0 |
| equivalent | 1.0.3 | Apache-2.0 OR MIT |
| errno | 0.3.15 | MIT OR Apache-2.0 |
| error-code | 3.4.0 | BSL-1.0 |
| euclid | 0.22.14 | MIT OR Apache-2.0 |
| event-listener | 5.4.2 | Apache-2.0 OR MIT |
| event-listener-strategy | 0.5.4 | Apache-2.0 OR MIT |
| fastrand | 2.5.0 | Apache-2.0 OR MIT |
| fax | 0.2.7 | MIT |
| fdeflate | 0.3.7 | MIT OR Apache-2.0 |
| fearless_simd | 0.4.1 | Apache-2.0 OR MIT |
| find-msvc-tools | 0.1.15 | MIT OR Apache-2.0 |
| flate2 | 1.1.11 | MIT OR Apache-2.0 |
| foldhash | 0.2.0 | Zlib |
| font-types | 0.12.7 | MIT OR Apache-2.0 |
| foreign-types | 0.5.0 | MIT/Apache-2.0 |
| foreign-types-macros | 0.2.4 | MIT/Apache-2.0 |
| foreign-types-shared | 0.3.1 | MIT/Apache-2.0 |
| futures-core | 0.3.34 | MIT OR Apache-2.0 |
| futures-io | 0.3.34 | MIT OR Apache-2.0 |
| futures-lite | 2.6.1 | Apache-2.0 OR MIT |
| futures-macro | 0.3.34 | MIT OR Apache-2.0 |
| futures-task | 0.3.34 | MIT OR Apache-2.0 |
| futures-util | 0.3.34 | MIT OR Apache-2.0 |
| generic_singleton | 0.5.3 | MIT OR Apache-2.0 |
| gethostname | 1.1.0 | Apache-2.0 |
| getrandom | 0.3.4 | MIT OR Apache-2.0 |
| getrandom | 0.4.3 | MIT OR Apache-2.0 |
| gl_generator | 0.14.0 | Apache-2.0 |
| glifo | 0.3.0 | Apache-2.0 OR MIT |
| glow | 0.17.0 | MIT OR Apache-2.0 OR Zlib |
| glutin | 0.32.3 | Apache-2.0 |
| glutin-winit | 0.5.0 | MIT |
| glutin_egl_sys | 0.7.1 | Apache-2.0 |
| glutin_wgl_sys | 0.6.1 | Apache-2.0 |
| guillotiere | 0.7.0 | MIT/Apache-2.0 |
| half | 2.7.1 | MIT OR Apache-2.0 |
| harfrust | 0.12.0 | MIT |
| hashbrown | 0.17.1 | MIT OR Apache-2.0 |
| hermit-abi | 0.5.3 | MIT OR Apache-2.0 |
| hex | 0.4.3 | MIT OR Apache-2.0 |
| hound | 3.5.1 | Apache-2.0 |
| image | 0.25.10 | MIT OR Apache-2.0 |
| indexmap | 2.14.2 | Apache-2.0 OR MIT |
| itertools | 0.15.0 | MIT OR Apache-2.0 |
| itoa | 1.0.19 | MIT OR Apache-2.0 |
| jni | 0.22.4 | MIT OR Apache-2.0 |
| jni-macros | 0.22.4 | MIT OR Apache-2.0 |
| jni-sys | 0.3.1 | MIT OR Apache-2.0 |
| jni-sys | 0.4.1 | MIT OR Apache-2.0 |
| jni-sys-macros | 0.4.1 | MIT OR Apache-2.0 |
| jobserver | 0.1.35 | MIT OR Apache-2.0 |
| js-sys | 0.3.107 | MIT OR Apache-2.0 |
| khronos_api | 3.1.0 | Apache-2.0 |
| kurbo | 0.13.1 | Apache-2.0 OR MIT |
| libc | 0.2.191 | MIT OR Apache-2.0 |
| libloading | 0.8.9 | ISC |
| libloading | 0.9.1 | ISC |
| libm | 0.2.16 | MIT |
| libredox | 0.1.25 | MIT |
| linebender_resource_handle | 0.1.1 | Apache-2.0 OR MIT |
| linux-raw-sys | 0.4.15 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| linux-raw-sys | 0.12.1 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| litrs | 1.0.1 | MIT OR Apache-2.0 |
| lock_api | 0.4.14 | MIT OR Apache-2.0 |
| log | 0.4.35 | MIT OR Apache-2.0 |
| matrixmultiply | 0.3.11 | MIT/Apache-2.0 |
| memchr | 2.8.3 | Unlicense OR MIT |
| memmap2 | 0.9.12 | MIT OR Apache-2.0 |
| memoffset | 0.9.1 | MIT |
| miniz_oxide | 0.8.9 | MIT OR Zlib OR Apache-2.0 |
| miniz_oxide | 0.9.1 | MIT OR Zlib OR Apache-2.0 |
| moxcms | 0.8.1 | BSD-3-Clause OR Apache-2.0 |
| ndarray | 0.17.2 | MIT OR Apache-2.0 |
| ndk | 0.9.0 | MIT OR Apache-2.0 |
| ndk-context | 0.1.1 | MIT OR Apache-2.0 |
| ndk-sys | 0.6.0+11769913 | MIT OR Apache-2.0 |
| nnnoiseless | 0.5.2 | BSD-3-Clause |
| nohash-hasher | 0.2.0 | Apache-2.0 OR MIT |
| num-complex | 0.4.6 | MIT OR Apache-2.0 |
| num-integer | 0.1.47 | MIT OR Apache-2.0 |
| num-traits | 0.2.19 | MIT OR Apache-2.0 |
| num_enum | 0.7.6 | BSD-3-Clause OR MIT OR Apache-2.0 |
| num_enum_derive | 0.7.6 | BSD-3-Clause OR MIT OR Apache-2.0 |
| objc-sys | 0.3.5 | MIT |
| objc2 | 0.5.3 | MIT |
| objc2 | 0.6.5 | MIT |
| objc2-app-kit | 0.2.2 | MIT |
| objc2-app-kit | 0.3.2 | Zlib OR Apache-2.0 OR MIT |
| objc2-cloud-kit | 0.2.2 | MIT |
| objc2-contacts | 0.2.2 | MIT |
| objc2-core-data | 0.2.2 | MIT |
| objc2-core-foundation | 0.3.2 | Zlib OR Apache-2.0 OR MIT |
| objc2-core-graphics | 0.3.2 | Zlib OR Apache-2.0 OR MIT |
| objc2-core-image | 0.2.2 | MIT |
| objc2-core-location | 0.2.2 | MIT |
| objc2-encode | 4.1.0 | MIT |
| objc2-foundation | 0.2.2 | MIT |
| objc2-foundation | 0.3.2 | MIT |
| objc2-io-surface | 0.3.2 | Zlib OR Apache-2.0 OR MIT |
| objc2-link-presentation | 0.2.2 | MIT |
| objc2-metal | 0.2.2 | MIT |
| objc2-quartz-core | 0.2.2 | MIT |
| objc2-symbols | 0.2.2 | MIT |
| objc2-ui-kit | 0.2.2 | MIT |
| objc2-ui-kit | 0.3.2 | Zlib OR Apache-2.0 OR MIT |
| objc2-uniform-type-identifiers | 0.2.2 | MIT |
| objc2-user-notifications | 0.2.2 | MIT |
| once_cell | 1.21.4 | MIT OR Apache-2.0 |
| orbclient | 0.3.55 | MIT |
| ordered-stream | 0.2.0 | MIT OR Apache-2.0 |
| ort | 2.0.0-rc.15 | MIT OR Apache-2.0 |
| ort-sys | 2.0.0-rc.15 | MIT OR Apache-2.0 |
| owned_ttf_parser | 0.25.1 | Apache-2.0 |
| parking | 2.2.1 | Apache-2.0 OR MIT |
| parking_lot | 0.12.5 | MIT OR Apache-2.0 |
| parking_lot_core | 0.9.12 | MIT OR Apache-2.0 |
| peniko | 0.6.1 | Apache-2.0 OR MIT |
| percent-encoding | 2.3.2 | MIT OR Apache-2.0 |
| phf | 0.14.0 | MIT |
| phf_generator | 0.14.0 | MIT |
| phf_macros | 0.14.0 | MIT |
| phf_shared | 0.14.0 | MIT |
| pin-project | 1.1.13 | Apache-2.0 OR MIT |
| pin-project-internal | 1.1.13 | Apache-2.0 OR MIT |
| pin-project-lite | 0.2.17 | Apache-2.0 OR MIT |
| piper | 0.2.5 | MIT OR Apache-2.0 |
| pkg-config | 0.3.34 | MIT OR Apache-2.0 |
| plain | 0.2.3 | MIT/Apache-2.0 |
| png | 0.18.1 | MIT OR Apache-2.0 |
| polling | 3.11.0 | Apache-2.0 OR MIT |
| polycool | 0.4.0 | MIT OR Apache-2.0 |
| portable-atomic | 1.15.0 | Apache-2.0 OR MIT |
| portable-atomic-util | 0.2.8 | Apache-2.0 OR MIT |
| ppv-lite86 | 0.2.21 | MIT OR Apache-2.0 |
| primal-check | 0.3.4 | MIT OR Apache-2.0 |
| proc-macro-crate | 3.5.0 | MIT OR Apache-2.0 |
| proc-macro2 | 1.0.107 | MIT OR Apache-2.0 |
| profiling | 1.0.18 | MIT OR Apache-2.0 |
| pxfm | 0.1.30 | BSD-3-Clause OR Apache-2.0 |
| quick-error | 2.0.1 | MIT/Apache-2.0 |
| quick-xml | 0.41.0 | MIT |
| quote | 1.0.47 | MIT OR Apache-2.0 |
| r-efi | 5.3.0 | MIT OR Apache-2.0 OR LGPL-2.1-or-later |
| r-efi | 6.0.0 | MIT OR Apache-2.0 OR LGPL-2.1-or-later |
| rand | 0.9.5 | MIT OR Apache-2.0 |
| rand_chacha | 0.9.0 | MIT OR Apache-2.0 |
| rand_core | 0.9.5 | MIT OR Apache-2.0 |
| rand_distr | 0.5.1 | MIT OR Apache-2.0 |
| raw-window-handle | 0.6.2 | MIT OR Apache-2.0 OR Zlib |
| rawpointer | 0.2.1 | MIT/Apache-2.0 |
| read-fonts | 0.41.0 | MIT OR Apache-2.0 |
| realfft | 3.5.1 | MIT |
| redox_syscall | 0.4.1 | MIT |
| redox_syscall | 0.5.18 | MIT |
| redox_syscall | 0.9.5 | MIT |
| rtrb | 0.4.1 | MIT OR Apache-2.0 |
| rustc_version | 0.4.1 | MIT OR Apache-2.0 |
| rustfft | 6.4.1 | MIT OR Apache-2.0 |
| rustix | 0.38.44 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| rustix | 1.1.6 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| rustversion | 1.0.23 | MIT OR Apache-2.0 |
| same-file | 1.0.6 | Unlicense/MIT |
| scoped-tls | 1.0.1 | MIT/Apache-2.0 |
| scopeguard | 1.2.0 | MIT OR Apache-2.0 |
| sctk-adwaita | 0.10.1 | MIT |
| self_cell | 1.3.0 | Apache-2.0 OR GPL-2.0-only |
| semver | 1.0.28 | MIT OR Apache-2.0 |
| send_wrapper | 0.6.0 | MIT/Apache-2.0 |
| serde | 1.0.229 | MIT OR Apache-2.0 |
| serde_core | 1.0.229 | MIT OR Apache-2.0 |
| serde_derive | 1.0.229 | MIT OR Apache-2.0 |
| serde_json | 1.0.154 | MIT OR Apache-2.0 |
| serde_repr | 0.1.21 | MIT OR Apache-2.0 |
| shlex | 2.0.1 | MIT OR Apache-2.0 |
| signal-hook-registry | 1.4.8 | MIT OR Apache-2.0 |
| simd-adler32 | 0.3.10 | MIT |
| simd_cesu8 | 1.2.0 | Apache-2.0 OR MIT |
| simdutf8 | 0.1.5 | MIT OR Apache-2.0 |
| siphasher | 1.0.4 | MIT OR Apache-2.0 |
| skrifa | 0.44.0 | MIT OR Apache-2.0 |
| slab | 0.4.12 | MIT |
| slotmap | 1.1.1 | Zlib |
| smallvec | 1.16.5 | MIT OR Apache-2.0 |
| smithay-client-toolkit | 0.19.2 | MIT |
| smithay-client-toolkit | 0.20.0 | MIT |
| smithay-clipboard | 0.7.3 | MIT |
| smol_str | 0.2.2 | MIT OR Apache-2.0 |
| static_assertions | 1.1.0 | MIT OR Apache-2.0 |
| strength_reduce | 0.2.4 | MIT OR Apache-2.0 |
| strict-num | 0.1.1 | MIT |
| syn | 2.0.119 | MIT OR Apache-2.0 |
| syn | 3.0.10 | MIT OR Apache-2.0 |
| tempfile | 3.27.0 | MIT OR Apache-2.0 |
| thiserror | 1.0.69 | MIT OR Apache-2.0 |
| thiserror | 2.0.21 | MIT OR Apache-2.0 |
| thiserror-impl | 1.0.69 | MIT OR Apache-2.0 |
| thiserror-impl | 2.0.21 | MIT OR Apache-2.0 |
| tiff | 0.11.3 | MIT |
| tiny-skia | 0.11.4 | BSD-3-Clause |
| tiny-skia-path | 0.11.4 | BSD-3-Clause |
| tokio | 1.54.1 | MIT |
| toml_datetime | 1.1.3+spec-1.1.0 | MIT OR Apache-2.0 |
| toml_edit | 0.25.19+spec-1.1.0 | MIT OR Apache-2.0 |
| toml_parser | 1.1.5+spec-1.1.0 | MIT OR Apache-2.0 |
| tracing | 0.1.44 | MIT |
| tracing-attributes | 0.1.31 | MIT |
| tracing-core | 0.1.36 | MIT |
| transpose | 0.2.3 | MIT OR Apache-2.0 |
| ttf-parser | 0.25.1 | MIT OR Apache-2.0 |
| uds_windows | 1.2.1 | MIT |
| unicode-general-category | 1.1.0 | Apache-2.0 |
| unicode-ident | 1.0.27 | (MIT OR Apache-2.0) AND Unicode-3.0 |
| unicode-properties | 0.1.5 | (MIT OR Apache-2.0) AND Unicode-3.0 |
| unicode-segmentation | 1.13.3 | MIT OR Apache-2.0 |
| uuid | 1.29.3 | Apache-2.0 OR MIT |
| vello_common | 0.2.0 | Apache-2.0 OR MIT |
| vello_cpu | 0.2.0 | Apache-2.0 OR MIT |
| version_check | 0.9.5 | MIT/Apache-2.0 |
| walkdir | 2.5.0 | Unlicense/MIT |
| wasapi | 0.27.0 | MIT |
| wasip2 | 1.0.4+wasi-0.2.12 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| wasm-bindgen | 0.2.130 | MIT OR Apache-2.0 |
| wasm-bindgen-futures | 0.4.80 | MIT OR Apache-2.0 |
| wasm-bindgen-macro | 0.2.130 | MIT OR Apache-2.0 |
| wasm-bindgen-macro-support | 0.2.130 | MIT OR Apache-2.0 |
| wasm-bindgen-shared | 0.2.130 | MIT OR Apache-2.0 |
| wayland-backend | 0.3.17 | MIT |
| wayland-client | 0.31.15 | MIT |
| wayland-csd-frame | 0.3.0 | MIT |
| wayland-cursor | 0.31.14 | MIT |
| wayland-protocols | 0.32.13 | MIT |
| wayland-protocols-experimental | 20250721.0.1 | MIT |
| wayland-protocols-misc | 0.3.12 | MIT |
| wayland-protocols-plasma | 0.3.12 | MIT |
| wayland-protocols-wlr | 0.3.12 | MIT |
| wayland-scanner | 0.31.11 | MIT |
| wayland-sys | 0.31.11 | MIT |
| web-sys | 0.3.107 | MIT OR Apache-2.0 |
| web-time | 1.1.0 | MIT OR Apache-2.0 |
| weezl | 0.1.12 | MIT OR Apache-2.0 |
| winapi-util | 0.1.11 | Unlicense OR MIT |
| windows | 0.62.2 | MIT OR Apache-2.0 |
| windows-collections | 0.3.2 | MIT OR Apache-2.0 |
| windows-core | 0.62.2 | MIT OR Apache-2.0 |
| windows-future | 0.3.2 | MIT OR Apache-2.0 |
| windows-implement | 0.60.2 | MIT OR Apache-2.0 |
| windows-interface | 0.59.3 | MIT OR Apache-2.0 |
| windows-link | 0.2.1 | MIT OR Apache-2.0 |
| windows-numerics | 0.3.1 | MIT OR Apache-2.0 |
| windows-result | 0.4.1 | MIT OR Apache-2.0 |
| windows-strings | 0.5.1 | MIT OR Apache-2.0 |
| windows-sys | 0.52.0 | MIT OR Apache-2.0 |
| windows-sys | 0.59.0 | MIT OR Apache-2.0 |
| windows-sys | 0.61.2 | MIT OR Apache-2.0 |
| windows-targets | 0.52.6 | MIT OR Apache-2.0 |
| windows-threading | 0.2.1 | MIT OR Apache-2.0 |
| windows_aarch64_gnullvm | 0.52.6 | MIT OR Apache-2.0 |
| windows_aarch64_msvc | 0.52.6 | MIT OR Apache-2.0 |
| windows_i686_gnu | 0.52.6 | MIT OR Apache-2.0 |
| windows_i686_gnullvm | 0.52.6 | MIT OR Apache-2.0 |
| windows_i686_msvc | 0.52.6 | MIT OR Apache-2.0 |
| windows_x86_64_gnu | 0.52.6 | MIT OR Apache-2.0 |
| windows_x86_64_gnullvm | 0.52.6 | MIT OR Apache-2.0 |
| windows_x86_64_msvc | 0.52.6 | MIT OR Apache-2.0 |
| winit | 0.30.13 | Apache-2.0 |
| winnow | 1.0.5 | MIT |
| wit-bindgen | 0.57.1 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| x11-dl | 2.21.0 | MIT |
| x11rb | 0.13.2 | MIT OR Apache-2.0 |
| x11rb-protocol | 0.13.2 | MIT OR Apache-2.0 |
| xcursor | 0.3.11 | MIT |
| xkbcommon-dl | 0.4.2 | MIT |
| xkeysym | 0.2.1 | MIT OR Apache-2.0 OR Zlib |
| xml-rs | 0.8.29 | MIT |
| zbus | 5.19.0 | MIT |
| zbus-lockstep | 0.5.2 | MIT |
| zbus-lockstep-macros | 0.5.2 | MIT |
| zbus_macros | 5.19.0 | MIT |
| zbus_names | 4.3.5 | MIT |
| zbus_xml | 5.2.1 | MIT |
| zcheapstr | 1.2.0 | MIT |
| zerocopy | 0.8.63 | BSD-2-Clause OR Apache-2.0 OR MIT |
| zerocopy-derive | 0.8.63 | BSD-2-Clause OR Apache-2.0 OR MIT |
| zlib-rs | 0.6.8 | Zlib |
| zmij | 1.0.23 | MIT |
| zune-core | 0.5.3 | MIT OR Apache-2.0 OR Zlib |
| zune-jpeg | 0.5.15 | MIT OR Apache-2.0 OR Zlib |
| zvariant | 5.15.1 | MIT |
| zvariant_derive | 5.15.1 | MIT |
| zvariant_utils | 4.2.0 | MIT |

## 4. Conversion tools (`tools/`) / 変換のスクリプト（`tools/`）

The Python scripts in `tools/` are part of RustRVC Client (MIT License). They do not include RVC WebUI or any Python package. `tools/export_synth_stream.py` contains code adapted from RVC WebUI (MIT License, section 1): `SineGenExt` is a modified version of its `SineGen` computation, and `SynthStream.forward` follows the inference path of its synthesizer. The ONNX export steps in `tools/convert_voice.py` (dummy inputs, input names and dynamic axes) follow RVC WebUI's `tools/export_onnx.py`. `tools/hubert_model.py` is an independent PyTorch implementation of HuBERT Base, written to match the parameter names and the module structure of the HuBERT weights from fairseq (MIT License, https://github.com/facebookresearch/fairseq) so that `hubert_base.pt` can be loaded as is; it contains no fairseq code.

`tools/` の Python のスクリプトは RustRVC Client の一部です（MIT ライセンス）。RVC WebUI も Python のパッケージも同梱していません。`tools/export_synth_stream.py` には、RVC WebUI（MIT ライセンス。1 節）のコードを改変した部分があります。`SineGenExt` は `SineGen` の計算を変えた物で、`SynthStream.forward` は合成器の推論の流れに沿っています。`tools/convert_voice.py` の ONNX の書き出しの手順（ダミーの入力・入力の名前・動的な次元）は、RVC WebUI の `tools/export_onnx.py` に倣っています。`tools/hubert_model.py` は、`hubert_base.pt` をそのまま読めるよう、fairseq（MIT ライセンス、https://github.com/facebookresearch/fairseq）の HuBERT の重みの名前と構造に合わせて PyTorch で独自に書いた HuBERT Base の実装で、fairseq のコードは含みません。

### RVC WebUI (obtained separately, not included) / RVC WebUI（利用者が別に用意する。同梱しない）

The scripts import RVC WebUI's synthesizer (`infer.lib.infer_pack.models_onnx`) and RMVPE (`infer.lib.rmvpe`) code at run time. Clone RVC WebUI yourself and pass its folder with `--rvc-webui` or the environment variable `RVC_WEBUI_DIR`. Its license is shown in section 1.

スクリプトは、実行のときに RVC WebUI の合成器（`infer.lib.infer_pack.models_onnx`）と RMVPE（`infer.lib.rmvpe`）のコードを import します。RVC WebUI は自分で取ってきて、そのフォルダを `--rvc-webui` か環境変数 `RVC_WEBUI_DIR` で指定してください。ライセンスは 1 節のとおりです。

### Python packages (installed separately, not included) / Python のパッケージ（利用者が別に入れる。同梱しない）

Installed by the user with `pip install -r tools/requirements.txt`. Follow each package's license. `tools/convert_gui.py` uses only tkinter from the Python standard library and needs no extra package.

利用者が `pip install -r tools/requirements.txt` で入れる物です。それぞれのライセンスに従ってください。`tools/convert_gui.py` は Python の標準ライブラリの tkinter だけを使い、ほかのパッケージは要りません。

| Package | License | Note |
|---|---|---|
| PyTorch (`torch`) | BSD-3-Clause | required |
| NumPy (`numpy`) | BSD-3-Clause | required |
| SciPy (`scipy`) | BSD-3-Clause | required (imported by RVC WebUI) |
| librosa | ISC | required (imported by RVC WebUI's RMVPE code) |
| ONNX (`onnx`) | Apache-2.0 | required |
| ONNX Runtime (`onnxruntime`) | MIT | required |
| safetensors | Apache-2.0 | required |
| torchaudio | BSD-2-Clause | optional (extra HuBERT check) |
| faiss (`faiss-cpu`) | MIT | optional (index types other than IndexFlatL2) |

These packages have their own dependencies, which are installed by pip with their own licenses. The model files given to the scripts (`hubert_base.pt`, `rmvpe.pt`, voice models and indexes) are not included; their licenses and the rights to the voices are the user's responsibility.

これらのパッケージが依存する物も pip が入れ、それぞれのライセンスに従います。スクリプトに渡すモデルのファイル（`hubert_base.pt`・`rmvpe.pt`・声のモデル・index）も同梱していません。そのライセンスと声の権利は、利用者が確かめてください。
