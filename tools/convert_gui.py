r"""Simple window for the model conversion scripts (make_base.py and make_voice.py).

Start it with the same Python that has the packages from requirements.txt:
  python convert_gui.py

It only fills in the command-line options and runs make_base.py / make_voice.py as a child
process with this Python, showing their output. Nothing is converted by this file itself.

Voice models in the .pth format are intentionally not supported (see TEXTS["voice_pth_note"]).
"""

import os
import queue
import re
import subprocess
import sys
import threading
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
REPO_DIR = TOOLS_DIR.parent
DEFAULT_BASE_OUT = REPO_DIR / "models" / "base"
DEFAULT_VOICES_OUT = REPO_DIR / "models" / "voices"
ENV_RVC_WEBUI = "RVC_WEBUI_DIR"

# File types that can run code when they are loaded (pickle-based PyTorch files and archives).
UNSAFE_VOICE_SUFFIXES = (".pth", ".pt", ".ckpt", ".pkl", ".pickle", ".bin", ".zip", ".tar")

# ---------------------------------------------------------------------------------------------
# Texts (Japanese and English). Every key must exist in both languages.
# ---------------------------------------------------------------------------------------------

TEXTS = {
    "ja": {
        "title": "RustRVC Client モデルの変換",
        "language": "言語 / Language",
        "rvc_webui": "RVC WebUI のフォルダ",
        "rvc_webui_hint": "RVC WebUI を置いたフォルダ（中に infer というフォルダがある所）。別に用意してください。",
        "browse": "選ぶ…",
        "tab_base": "基本モデル",
        "tab_voice": "声のモデル",
        "base_intro": "すべての声で共通に使う 2 つのモデルを変換します。最初に 1 回だけ行えば足ります。",
        "hubert": "HuBERT（hubert_base.pt）",
        "rmvpe": "RMVPE（rmvpe.pt）",
        "base_pt_note": "hubert_base.pt と rmvpe.pt は、プログラムの実行を防ぐ読み方（weights_only=True）で読み、危険を減らしています。"
        "信頼できる入手先のファイルだけを使ってください。",
        "base_out": "出力先のフォルダ",
        "base_out_hint": "ふつうは models\\base のままにします。",
        "voice_intro": "自分の声のモデル（RVC v2・F0 あり）を、このソフトで使える形に変換します。",
        "voice_pth_note": "声のモデルの .pth には、わざと対応していません。.pth は読み込むときにプログラムが実行され得る形式なので、"
        "安全のためです。重み（.safetensors）と設定（.json）の 2 つのファイルを用意してください。",
        "weights": "重み（.safetensors）",
        "config": "設定（.json）",
        "index": "検索用のデータ（.index、なくても可）",
        "index_hint": "あると、元の声の特徴に近づけやすくなります。",
        "voice_name": "声の名前（フォルダ名）",
        "voice_name_hint": "半角の英数字と - _ . だけ。空なら重みのファイル名を使います。",
        "display_name": "表示名（任意）",
        "display_name_hint": "画面の声の一覧に出る名前。日本語も使えます。",
        "voice_out": "出力先のフォルダ",
        "voice_out_hint": "ふつうは models\\voices のままにします。この中に声の名前のフォルダができます。",
        "details": "詳細な設定を表示",
        "fp16": "軽い版（fp16）も作る",
        "offline": "ファイルを一度に変換する用の版（synth.onnx）も作る",
        "kmeans": "大きな検索用データを縮める（k-means）",
        "verify": "変換の後に、元のモデルと出力を比べて確かめる",
        "start_base": "基本モデルを変換する",
        "start_voice": "声のモデルを変換する",
        "cancel": "中止",
        "log": "ログ",
        "clear_log": "ログを消す",
        "status_ready": "準備ができています。",
        "status_running": "変換しています…（数分かかることがあります）",
        "status_ok": "完了しました。",
        "status_failed": "失敗しました（終了コード {code}）。ログの最後のほうを見てください。",
        "status_cancelled": "中止しました。途中まで書かれたファイルが残っていることがあります。",
        "status_start_error": "起動できませんでした: {error}",
        "error_title": "入力を確かめてください",
        "err_need_base_file": "hubert_base.pt と rmvpe.pt の、少なくとも一方を選んでください。",
        "err_file_missing": "ファイルが見つかりません: {path}",
        "err_need_file": "「{field}」を選んでください。",
        "err_need_folder": "「{field}」を入れてください。",
        "err_wrong_type": "「{field}」には {expected} のファイルを選んでください: {path}",
        "err_rvc_missing": "RVC WebUI のフォルダを入れてください（RMVPE と声のモデルの変換に要ります）。",
        "err_rvc_invalid": "RVC WebUI のフォルダではないようです（infer\\lib\\infer_pack\\models_onnx.py がありません）: {path}",
        "err_bad_name": "声の名前には、半角の英数字と - _ . だけを使ってください（先頭は英数字）: {name}",
        "err_pth": "「{field}」に .pth などのファイルが指定されています。",
        "err_unsafe_content": "「{field}」のファイルは、中身が .pth などの形式のようです。",
        "busy": "変換の途中です。終わるか中止するまで待ってください。",
        "quit_while_running": "変換の途中です。中止して閉じますか？",
        "filter_pt": "PyTorch の基本モデル (*.pt)",
        "filter_safetensors": "重み (*.safetensors)",
        "filter_json": "設定 (*.json)",
        "filter_index": "検索用のデータ (*.index, *.npy)",
    },
    "en": {
        "title": "RustRVC Client model conversion",
        "language": "Language / 言語",
        "rvc_webui": "RVC WebUI folder",
        "rvc_webui_hint": "The folder where RVC WebUI is placed (the one that contains a folder named infer). Get it separately.",
        "browse": "Browse…",
        "tab_base": "Base models",
        "tab_voice": "Voice model",
        "base_intro": "Converts the two models shared by all voices. You only need to do this once.",
        "hubert": "HuBERT (hubert_base.pt)",
        "rmvpe": "RMVPE (rmvpe.pt)",
        "base_pt_note": "hubert_base.pt and rmvpe.pt are read with weights_only=True, which guards against running code when they are loaded. "
        "Only use files from a source you trust.",
        "base_out": "Output folder",
        "base_out_hint": "Normally keep it as models\\base.",
        "voice_intro": "Converts your own voice model (RVC v2 with F0) into the format this software uses.",
        "voice_pth_note": "Voice models in the .pth format are intentionally not supported. A .pth file can run code when it is "
        "loaded, so it is refused for your safety. Please prepare the two files: the weights (.safetensors) and the "
        "settings (.json).",
        "weights": "Weights (.safetensors)",
        "config": "Settings (.json)",
        "index": "Search data (.index, optional)",
        "index_hint": "Helps the result sound closer to the original voice.",
        "voice_name": "Voice name (folder name)",
        "voice_name_hint": "Letters, digits, -, _ and . only. If empty, the weights file name is used.",
        "display_name": "Display name (optional)",
        "display_name_hint": "The name shown in the voice list of the app.",
        "voice_out": "Output folder",
        "voice_out_hint": "Normally keep it as models\\voices. A folder with the voice name is made inside it.",
        "details": "Show detailed settings",
        "fp16": "Also make the light version (fp16)",
        "offline": "Also make the version for converting whole files at once (synth.onnx)",
        "kmeans": "Shrink large search data (k-means)",
        "verify": "After converting, check the output against the original model",
        "start_base": "Convert base models",
        "start_voice": "Convert voice model",
        "cancel": "Cancel",
        "log": "Log",
        "clear_log": "Clear log",
        "status_ready": "Ready.",
        "status_running": "Converting… (this can take a few minutes)",
        "status_ok": "Finished.",
        "status_failed": "Failed (exit code {code}). See the end of the log.",
        "status_cancelled": "Cancelled. Partly written files may be left behind.",
        "status_start_error": "Could not start: {error}",
        "error_title": "Please check the input",
        "err_need_base_file": "Choose at least one of hubert_base.pt and rmvpe.pt.",
        "err_file_missing": "File not found: {path}",
        "err_need_file": "Please choose \"{field}\".",
        "err_need_folder": "Please fill in \"{field}\".",
        "err_wrong_type": "\"{field}\" needs a {expected} file: {path}",
        "err_rvc_missing": "Please fill in the RVC WebUI folder (needed for RMVPE and for voice models).",
        "err_rvc_invalid": "This does not look like an RVC WebUI folder (infer\\lib\\infer_pack\\models_onnx.py is missing): {path}",
        "err_bad_name": "Use only letters, digits, - _ and . in the voice name (starting with a letter or digit): {name}",
        "err_pth": "A .pth (or similar) file was given for \"{field}\".",
        "err_unsafe_content": "The file for \"{field}\" looks like a .pth (or similar) file inside.",
        "busy": "A conversion is running. Wait until it ends or cancel it.",
        "quit_while_running": "A conversion is running. Cancel it and close?",
        "filter_pt": "PyTorch base model (*.pt)",
        "filter_safetensors": "Weights (*.safetensors)",
        "filter_json": "Settings (*.json)",
        "filter_index": "Search data (*.index, *.npy)",
    },
}

LANGUAGES = (("ja", "日本語"), ("en", "English"))


def tr(lang, key, **kw):
    """Text for `key` in `lang` (falls back to English)."""
    table = TEXTS.get(lang) or TEXTS["en"]
    text = table.get(key, TEXTS["en"].get(key, key))
    return text.format(**kw) if kw else text


def detect_language():
    """'ja' when the Windows display language (or the locale) is Japanese, otherwise 'en'."""
    try:
        if sys.platform == "win32":
            import ctypes

            langid = ctypes.windll.kernel32.GetUserDefaultUILanguage()
            return "ja" if (langid & 0x3FF) == 0x11 else "en"
    except Exception:
        pass
    try:
        import locale

        name = (locale.getlocale()[0] or "") + " " + os.environ.get("LANG", "")
        return "ja" if name.lower().startswith(("ja", "japanese")) or " ja" in name.lower() else "en"
    except Exception:
        return "en"


# ---------------------------------------------------------------------------------------------
# Checks and command lines (no window needed)
# ---------------------------------------------------------------------------------------------


class InputError(Exception):
    """A problem with the user's input. `key` and `kw` select the message in TEXTS."""

    def __init__(self, key, **kw):
        super().__init__(key)
        self.key = key
        self.kw = kw

    def message(self, lang):
        text = tr(lang, self.key, **self.kw)
        if self.key in ("err_unsafe_content", "err_pth"):
            text = text + "\n\n" + tr(lang, "voice_pth_note")
        return text


def is_unsafe_voice_file(path):
    """True when the path names a .pth (or another code-running) file instead of .safetensors/.json/.index."""
    name = str(path).strip().strip('"').lower()
    return any(name.endswith(s) for s in UNSAFE_VOICE_SUFFIXES)


def _looks_like_safetensors(head, size):
    """A safetensors file starts with the header length (u64, little endian) and a JSON header."""
    if len(head) < 9:
        return False
    length = int.from_bytes(head[:8], "little")
    return 2 <= length <= size - 8 and head[8:9] == b"{"


def looks_like_pickle_or_zip(path):
    """Look at the first bytes only (no loading): PyTorch .pth files are zip archives or raw pickles.

    A safetensors file is recognised first: its header length can start with the byte 0x80,
    the same first byte as a pickle.
    """
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            head = f.read(9)
    except OSError:
        return False
    if _looks_like_safetensors(head, size):
        return False
    return head.startswith(b"PK\x03\x04") or head[:1] == b"\x80"


def _clean(value):
    return (value or "").strip().strip('"').strip()


def _check_rvc_webui(folder):
    folder = _clean(folder)
    if not folder:
        raise InputError("err_rvc_missing")
    marker = Path(folder) / "infer" / "lib" / "infer_pack" / "models_onnx.py"
    if not marker.is_file():
        raise InputError("err_rvc_invalid", path=folder)
    return folder


def _check_file(value, field, suffixes=None, expected=None, required=True, voice=False):
    value = _clean(value)
    if not value:
        if required:
            raise InputError("err_need_file", field=field)
        return None
    if voice and is_unsafe_voice_file(value):
        raise InputError("err_pth", field=field)
    if suffixes and not value.lower().endswith(tuple(suffixes)):
        raise InputError("err_wrong_type", field=field, expected=expected or "/".join(suffixes), path=value)
    if not Path(value).is_file():
        raise InputError("err_file_missing", path=value)
    if voice and looks_like_pickle_or_zip(value):
        raise InputError("err_unsafe_content", field=field)
    return value


# Unbuffered output and UTF-8 text, so the log shows lines as they come and any language.
PY_FLAGS = ("-u", "-X", "utf8")

VOICE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
WINDOWS_RESERVED = {"con", "prn", "aux", "nul"} | {f"com{i}" for i in range(1, 10)} | {f"lpt{i}" for i in range(1, 10)}


def check_voice_name(name):
    name = _clean(name)
    if not VOICE_NAME_RE.match(name) or name.endswith(".") or name.lower().split(".")[0] in WINDOWS_RESERVED:
        raise InputError("err_bad_name", name=name)
    return name


def build_base_command(opts, lang="en", python=None):
    """Command line for make_base.py.

    opts: dict with hubert, rmvpe, out, rvc_webui (strings) and fp16 (bool).
    Raises InputError when something is missing or wrong.
    """
    hubert = _check_file(opts.get("hubert"), tr(lang, "hubert"), (".pt",), ".pt", required=False)
    rmvpe = _check_file(opts.get("rmvpe"), tr(lang, "rmvpe"), (".pt",), ".pt", required=False)
    if not hubert and not rmvpe:
        raise InputError("err_need_base_file")
    out = _clean(opts.get("out"))
    if not out:
        raise InputError("err_need_folder", field=tr(lang, "base_out"))
    cmd = [python or sys.executable, *PY_FLAGS, str(TOOLS_DIR / "make_base.py")]
    if hubert:
        cmd += ["--hubert", hubert]
    if rmvpe:
        cmd += ["--rmvpe", rmvpe, "--rvc-webui", _check_rvc_webui(opts.get("rvc_webui"))]
    cmd += ["--out", out]
    if not opts.get("fp16", True):
        cmd.append("--no-fp16")
    return cmd


def build_voice_command(opts, lang="en", python=None):
    """Command line for make_voice.py.

    opts: dict with weights, config, index, name, display_name, out, rvc_webui (strings) and
    fp16, offline, kmeans, verify (bools). Raises InputError when something is missing or wrong,
    including when a .pth file is given.
    """
    weights = _check_file(opts.get("weights"), tr(lang, "weights"), (".safetensors",), ".safetensors", voice=True)
    config = _check_file(opts.get("config"), tr(lang, "config"), (".json",), ".json", voice=True)
    index = _check_file(
        opts.get("index"), tr(lang, "index"), (".index", ".npy"), ".index / .npy", required=False, voice=True
    )
    name = _clean(opts.get("name")) or Path(weights).stem
    name = check_voice_name(name)
    out = _clean(opts.get("out"))
    if not out:
        raise InputError("err_need_folder", field=tr(lang, "voice_out"))
    rvc = _check_rvc_webui(opts.get("rvc_webui"))
    cmd = [python or sys.executable, *PY_FLAGS, str(TOOLS_DIR / "make_voice.py"),
           "--safetensors", weights, "--config", config]
    if index:
        cmd += ["--index", index]
    cmd += ["--out", out, "--name", name]
    display = (opts.get("display_name") or "").strip()
    if display:
        cmd += ["--display-name", display]
    cmd += ["--rvc-webui", rvc]
    if not opts.get("fp16", True):
        cmd.append("--no-fp16")
    if not opts.get("offline", True):
        cmd.append("--no-offline")
    if not opts.get("kmeans", True):
        cmd.append("--no-kmeans")
    if not opts.get("verify", True):
        cmd.append("--no-verify")
    return cmd


# ---------------------------------------------------------------------------------------------
# Child process (only the process started here is ever stopped)
# ---------------------------------------------------------------------------------------------


class Runner:
    """Runs one command, sends its output lines to a queue, and can stop that process."""

    def __init__(self, out_queue):
        self.q = out_queue
        self.proc = None
        self.cancelled = False

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, cmd):
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.cancelled = False
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(TOOLS_DIR),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=flags,
        )
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()

    def _pump(self, proc):
        for raw in iter(proc.stdout.readline, b""):
            self.q.put(("line", raw.decode("utf-8", errors="replace").rstrip("\r\n")))
        proc.stdout.close()
        self.q.put(("exit", proc.wait()))

    def cancel(self):
        if self.running():
            self.cancelled = True
            self.proc.terminate()


# ---------------------------------------------------------------------------------------------
# Window
# ---------------------------------------------------------------------------------------------


def run_app():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    lang = tk.StringVar(value=detect_language())
    texts = []  # (widget, key, option)

    def t(key, **kw):
        return tr(lang.get(), key, **kw)

    def reg(widget, key, option="text"):
        texts.append((widget, key, option))
        widget.configure(**{option: t(key)})
        return widget

    v = {
        "rvc_webui": tk.StringVar(value=os.environ.get(ENV_RVC_WEBUI, "")),
        "hubert": tk.StringVar(),
        "rmvpe": tk.StringVar(),
        "base_out": tk.StringVar(value=str(DEFAULT_BASE_OUT)),
        "base_fp16": tk.BooleanVar(value=True),
        "weights": tk.StringVar(),
        "config": tk.StringVar(),
        "index": tk.StringVar(),
        "name": tk.StringVar(),
        "display_name": tk.StringVar(),
        "voice_out": tk.StringVar(value=str(DEFAULT_VOICES_OUT)),
        "fp16": tk.BooleanVar(value=True),
        "offline": tk.BooleanVar(value=True),
        "kmeans": tk.BooleanVar(value=True),
        "verify": tk.BooleanVar(value=True),
        "status": tk.StringVar(),
    }

    root.minsize(640, 560)
    main = ttk.Frame(root, padding=10)
    main.pack(fill="both", expand=True)
    main.columnconfigure(0, weight=1)

    def wrap_label(parent, key, **kw):
        lbl = ttk.Label(parent, wraplength=600, justify="left", **kw)
        return reg(lbl, key)

    # Language and RVC WebUI (shared)
    top = ttk.Frame(main)
    top.grid(row=0, column=0, sticky="ew")
    top.columnconfigure(1, weight=1)
    reg(ttk.Label(top), "language").grid(row=0, column=0, sticky="w")
    lang_box = ttk.Combobox(top, state="readonly", width=10, values=[n for _, n in LANGUAGES])
    lang_box.grid(row=0, column=1, sticky="w", padx=6, pady=2)
    lang_box.set(dict(LANGUAGES)[lang.get()])

    def file_row(parent, row, key, var, kind, filetypes=None, hint=None):
        reg(ttk.Label(parent), key).grid(row=row, column=0, sticky="w", pady=2)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="ew", padx=6, pady=2)

        def browse():
            if kind == "dir":
                path = filedialog.askdirectory(initialdir=var.get() or None)
            else:
                path = filedialog.askopenfilename(**({"filetypes": filetypes()} if filetypes else {}))
            if path:
                var.set(str(Path(path)))

        reg(ttk.Button(parent, command=browse), "browse").grid(row=row, column=2, pady=2)
        if hint:
            lbl = ttk.Label(parent, foreground="#555555", wraplength=460, justify="left")
            reg(lbl, hint).grid(row=row + 1, column=1, columnspan=2, sticky="w", padx=6)

    rvc = ttk.Frame(main)
    rvc.grid(row=1, column=0, sticky="ew", pady=(6, 0))
    rvc.columnconfigure(1, weight=1)
    file_row(rvc, 0, "rvc_webui", v["rvc_webui"], "dir", hint="rvc_webui_hint")

    nb = ttk.Notebook(main)
    nb.grid(row=2, column=0, sticky="ew", pady=8)

    # Base models tab
    base = ttk.Frame(nb, padding=8)
    base.columnconfigure(1, weight=1)
    nb.add(base, text="")
    wrap_label(base, "base_intro").grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 4))
    pt_types = lambda: [(t("filter_pt"), "*.pt")]  # noqa: E731
    file_row(base, 1, "hubert", v["hubert"], "file", pt_types)
    file_row(base, 2, "rmvpe", v["rmvpe"], "file", pt_types)
    wrap_label(base, "base_pt_note", foreground="#1f5f99").grid(row=3, column=0, columnspan=3, sticky="w", pady=4)
    file_row(base, 4, "base_out", v["base_out"], "dir", hint="base_out_hint")
    base_details = ttk.Frame(base)
    show_base = tk.BooleanVar(value=False)
    reg(ttk.Checkbutton(base, variable=show_base,
                        command=lambda: base_details.grid() if show_base.get() else base_details.grid_remove()),
        "details").grid(row=6, column=0, columnspan=3, sticky="w", pady=(6, 0))
    base_details.grid(row=7, column=0, columnspan=3, sticky="w", padx=16)
    reg(ttk.Checkbutton(base_details, variable=v["base_fp16"]), "fp16").grid(row=0, column=0, sticky="w")
    base_details.grid_remove()
    start_base = reg(ttk.Button(base), "start_base")
    start_base.grid(row=8, column=0, columnspan=3, sticky="e", pady=(8, 0))

    # Voice model tab
    voice = ttk.Frame(nb, padding=8)
    voice.columnconfigure(1, weight=1)
    nb.add(voice, text="")
    wrap_label(voice, "voice_intro").grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 4))
    note = tk.Label(voice, wraplength=600, justify="left", bg="#fff4d6", fg="#5a3d00", padx=8, pady=6,
                    relief="solid", borderwidth=1, anchor="w")
    reg(note, "voice_pth_note").grid(row=1, column=0, columnspan=3, sticky="ew", pady=(0, 6))
    file_row(voice, 2, "weights", v["weights"], "file", lambda: [(t("filter_safetensors"), "*.safetensors")])
    file_row(voice, 3, "config", v["config"], "file", lambda: [(t("filter_json"), "*.json")])
    file_row(voice, 4, "index", v["index"], "file", lambda: [(t("filter_index"), "*.index *.npy")], hint="index_hint")
    for row, key, var, hint in ((6, "voice_name", v["name"], "voice_name_hint"),
                                (8, "display_name", v["display_name"], "display_name_hint")):
        reg(ttk.Label(voice), key).grid(row=row, column=0, sticky="w", pady=2)
        ttk.Entry(voice, textvariable=var).grid(row=row, column=1, sticky="ew", padx=6, pady=2)
        lbl = ttk.Label(voice, foreground="#555555", wraplength=460, justify="left")
        reg(lbl, hint).grid(row=row + 1, column=1, columnspan=2, sticky="w", padx=6)
    file_row(voice, 10, "voice_out", v["voice_out"], "dir", hint="voice_out_hint")
    voice_details = ttk.Frame(voice)
    show_voice = tk.BooleanVar(value=False)
    reg(ttk.Checkbutton(voice, variable=show_voice,
                        command=lambda: voice_details.grid() if show_voice.get() else voice_details.grid_remove()),
        "details").grid(row=12, column=0, columnspan=3, sticky="w", pady=(6, 0))
    voice_details.grid(row=13, column=0, columnspan=3, sticky="w", padx=16)
    for i, key in enumerate(("fp16", "offline", "kmeans", "verify")):
        reg(ttk.Checkbutton(voice_details, variable=v[key]), key).grid(row=i, column=0, sticky="w")
    voice_details.grid_remove()
    start_voice = reg(ttk.Button(voice), "start_voice")
    start_voice.grid(row=14, column=0, columnspan=3, sticky="e", pady=(8, 0))

    # Log and status
    log_head = ttk.Frame(main)
    log_head.grid(row=3, column=0, sticky="ew")
    log_head.columnconfigure(0, weight=1)
    reg(ttk.Label(log_head), "log").grid(row=0, column=0, sticky="w")
    log_frame = ttk.Frame(main)
    log_frame.grid(row=4, column=0, sticky="nsew")
    main.rowconfigure(4, weight=1)
    log_frame.columnconfigure(0, weight=1)
    log_frame.rowconfigure(0, weight=1)
    log = tk.Text(log_frame, height=12, wrap="word", state="disabled", font=("Consolas", 9))
    log.grid(row=0, column=0, sticky="nsew")
    sb = ttk.Scrollbar(log_frame, command=log.yview)
    sb.grid(row=0, column=1, sticky="ns")
    log.configure(yscrollcommand=sb.set)
    log.tag_configure("ok", foreground="#1a7f37")
    log.tag_configure("bad", foreground="#c62828")

    def log_write(text, tag=None):
        log.configure(state="normal")
        log.insert("end", text + "\n", tag)
        log.see("end")
        log.configure(state="disabled")

    def clear_log():
        log.configure(state="normal")
        log.delete("1.0", "end")
        log.configure(state="disabled")

    reg(ttk.Button(log_head, command=clear_log), "clear_log").grid(row=0, column=1, sticky="e")

    bottom = ttk.Frame(main)
    bottom.grid(row=5, column=0, sticky="ew", pady=(6, 0))
    bottom.columnconfigure(0, weight=1)
    status = tk.Label(bottom, textvariable=v["status"], anchor="w", justify="left", wraplength=480)
    status.grid(row=0, column=0, sticky="ew")
    cancel_btn = reg(ttk.Button(bottom, state="disabled"), "cancel")
    cancel_btn.grid(row=0, column=1, sticky="e")

    state = {"status_key": "status_ready", "status_kw": {}, "status_color": "#000000"}

    def set_status(key, color="#000000", **kw):
        state.update(status_key=key, status_kw=kw, status_color=color)
        v["status"].set(t(key, **kw))
        status.configure(fg=color)

    def apply_language():
        root.title(t("title"))
        for widget, key, option in texts:
            widget.configure(**{option: t(key)})
        nb.tab(0, text=t("tab_base"))
        nb.tab(1, text=t("tab_voice"))
        v["status"].set(t(state["status_key"], **state["status_kw"]))

    def on_lang(_event=None):
        names = {n: code for code, n in LANGUAGES}
        lang.set(names.get(lang_box.get(), "en"))
        apply_language()

    lang_box.bind("<<ComboboxSelected>>", on_lang)

    q = queue.Queue()
    runner = Runner(q)

    def set_busy(busy):
        s = "disabled" if busy else "normal"
        start_base.configure(state=s)
        start_voice.configure(state=s)
        cancel_btn.configure(state="normal" if busy else "disabled")

    def launch(builder, opts):
        if runner.running():
            messagebox.showinfo(t("title"), t("busy"))
            return
        try:
            cmd = builder(opts, lang.get())
        except InputError as e:
            messagebox.showerror(t("error_title"), e.message(lang.get()))
            return
        log_write("> " + subprocess.list2cmdline(cmd[1 + len(PY_FLAGS):]))
        try:
            runner.start(cmd)
        except OSError as e:
            set_status("status_start_error", "#c62828", error=str(e))
            return
        set_busy(True)
        set_status("status_running")

    start_base.configure(command=lambda: launch(build_base_command, {
        "hubert": v["hubert"].get(), "rmvpe": v["rmvpe"].get(), "out": v["base_out"].get(),
        "rvc_webui": v["rvc_webui"].get(), "fp16": v["base_fp16"].get(),
    }))
    start_voice.configure(command=lambda: launch(build_voice_command, {
        "weights": v["weights"].get(), "config": v["config"].get(), "index": v["index"].get(),
        "name": v["name"].get(), "display_name": v["display_name"].get(), "out": v["voice_out"].get(),
        "rvc_webui": v["rvc_webui"].get(), "fp16": v["fp16"].get(), "offline": v["offline"].get(),
        "kmeans": v["kmeans"].get(), "verify": v["verify"].get(),
    }))
    cancel_btn.configure(command=runner.cancel)

    def poll():
        try:
            while True:
                kind, value = q.get_nowait()
                if kind == "line":
                    log_write(value)
                else:
                    set_busy(False)
                    if runner.cancelled:
                        set_status("status_cancelled", "#8a5a00")
                        log_write(t("status_cancelled"), "bad")
                    elif value == 0:
                        set_status("status_ok", "#1a7f37")
                        log_write(t("status_ok"), "ok")
                    else:
                        set_status("status_failed", "#c62828", code=value)
                        log_write(t("status_failed", code=value), "bad")
        except queue.Empty:
            pass
        root.after(100, poll)

    def on_close():
        if runner.running():
            if not messagebox.askyesno(t("title"), t("quit_while_running")):
                return
            runner.cancel()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    set_status("status_ready")
    apply_language()
    root.after(100, poll)
    root.mainloop()


if __name__ == "__main__":
    run_app()
