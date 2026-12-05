"""Collect the full license texts of the Rust crates that are built into the executables.

Reads `cargo metadata --format-version 1` (run by this script, or read from a file with
--metadata), walks the dependency graph from the root package (normal and build
dependencies; dev-dependencies are skipped) and writes one text file with the license
files found in each crate's package directory.

The Rust standard library is linked into the executables too, but it is not in the
dependency graph. The output therefore starts with a section for it, and the notice file
of the standard library that ships with the Rust toolchain
(share/doc/rust/COPYRIGHT-library.html) is copied next to the output as
COPYRIGHT-rust-library.html. It lists the standard library's own dependencies.

Usage:
    python collect_licenses.py OUTPUT [--metadata FILE] [--target TRIPLE] [--offline]
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

DEFAULT_TARGET = "x86_64-pc-windows-msvc"

# File names (lower case) that hold license or notice texts.
NAME_PREFIXES = ("license", "licence", "copying", "copyright", "notice", "unlicense", "patents")
NAME_PARTS = ("license", "licence")
NAME_STEMS = ("ofl", "ufl")
# Source and build files are never license texts, even if the name matches.
SKIP_EXTENSIONS = {
    ".rs", ".toml", ".json", ".yml", ".yaml", ".py", ".c", ".h", ".cc", ".cpp", ".hpp",
    ".js", ".ts", ".html", ".css", ".sh", ".ps1", ".bat", ".lock", ".orig", ".svg",
    ".png", ".jpg", ".ttf", ".otf", ".woff", ".woff2",
}
SKIP_DIRS = {"target", ".git", ".github", "node_modules"}
MAX_DEPTH = 3
MAX_FILE_SIZE = 512 * 1024

SEPARATOR = "=" * 78

# Standard license texts used for crates whose package contains no license file.
STANDARD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "licenses")
STANDARD_TEXTS = {"Apache-2.0": "Apache-2.0.txt", "BSL-1.0": "BSL-1.0.txt"}
# The Rust project's LICENSE-MIT (https://github.com/rust-lang/rust).
RUST_MIT_TEXT = "Rust-MIT.txt"
RUST_COPYRIGHT_NAME = "COPYRIGHT-rust-library.html"


def copy_rust_library_notice(output):
    """Copy the toolchain's COPYRIGHT-library.html next to OUTPUT. Returns the rustc version."""
    sysroot = subprocess.run(
        ["rustc", "--print", "sysroot"], check=True, stdout=subprocess.PIPE, text=True
    ).stdout.strip()
    version = subprocess.run(
        ["rustc", "--version"], check=True, stdout=subprocess.PIPE, text=True
    ).stdout.strip()
    source = os.path.join(sysroot, "share", "doc", "rust", "COPYRIGHT-library.html")
    if not os.path.isfile(source):
        print(f"ERROR the Rust toolchain has no {source}", file=sys.stderr)
        sys.exit(1)
    shutil.copyfile(source, os.path.join(os.path.dirname(os.path.abspath(output)), RUST_COPYRIGHT_NAME))
    return version


def rust_std_section(rustc_version):
    lines = [
        SEPARATOR,
        "Rust standard library (std, core, alloc and their dependencies)",
        "License: MIT OR Apache-2.0",
        "Repository: https://github.com/rust-lang/rust",
        SEPARATOR,
    ]
    text = (
        f"The executables statically link the Rust standard library of the toolchain used for the build ({rustc_version}).\n"
        "It is used here under the MIT license, whose text follows. The standard library's own\n"
        "dependencies (for example hashbrown) and their license notices are listed in\n"
        f"{RUST_COPYRIGHT_NAME}, copied from that toolchain (share/doc/rust/COPYRIGHT-library.html).\n\n"
        "--- LICENSE-MIT of the Rust project ---\n\n"
        + read_text(os.path.join(STANDARD_DIR, RUST_MIT_TEXT))
    )
    return "\n".join(lines) + "\n\n" + text


def choose_standard_license(expression):
    """Pick a license with a bundled standard text from an SPDX expression such as
    "MIT OR Apache-2.0". Only plain ids and OR choices are handled."""
    if not expression or " AND " in expression or "WITH" in expression or "(" in expression:
        return None
    options = [x.strip() for x in expression.replace("/", " OR ").split(" OR ")]
    for name in ("Apache-2.0", "BSL-1.0"):
        if name in options:
            return name
    return None


def is_license_file(name):
    lower = name.lower()
    stem, ext = os.path.splitext(lower)
    if ext in SKIP_EXTENSIONS:
        return False
    if lower.startswith(NAME_PREFIXES):
        return True
    if any(part in lower for part in NAME_PARTS):
        return True
    return stem in NAME_STEMS


def find_license_files(package_dir, license_file=None):
    found = []
    for current, dirs, files in os.walk(package_dir):
        rel = os.path.relpath(current, package_dir)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        dirs[:] = sorted(d for d in dirs if d.lower() not in SKIP_DIRS and depth < MAX_DEPTH)
        for name in sorted(files):
            if is_license_file(name):
                found.append(os.path.join(current, name))
    if license_file:
        path = os.path.normpath(os.path.join(package_dir, license_file))
        if os.path.isfile(path) and path not in found:
            found.append(path)
    return found


def read_text(path):
    if os.path.getsize(path) > MAX_FILE_SIZE:
        return None
    with open(path, "rb") as f:
        data = f.read()
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
    return text.rstrip("\n") + "\n"


def load_metadata(args):
    if args.metadata:
        with open(args.metadata, encoding="utf-8") as f:
            return json.load(f)
    cmd = ["cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", args.target]
    if args.offline:
        cmd.append("--offline")
    out = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
    return json.loads(out)


def built_packages(meta):
    """Package ids reachable from the root through normal and build dependencies."""
    resolve = meta["resolve"]
    root = resolve["root"]
    nodes = {n["id"]: n for n in resolve["nodes"]}
    seen = {root}
    stack = [root]
    while stack:
        node = nodes[stack.pop()]
        for dep in node.get("deps", []):
            kinds = {k.get("kind") for k in dep.get("dep_kinds", [])}
            if not kinds or kinds - {"dev"}:
                if dep["pkg"] not in seen:
                    seen.add(dep["pkg"])
                    stack.append(dep["pkg"])
    seen.discard(root)
    return root, seen


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output")
    parser.add_argument("--metadata", help="read cargo metadata JSON from this file")
    parser.add_argument("--target", default=DEFAULT_TARGET)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    meta = load_metadata(args)
    packages = {p["id"]: p for p in meta["packages"]}
    root_id, ids = built_packages(meta)
    root = packages[root_id]
    crates = sorted((packages[i] for i in ids), key=lambda p: (p["name"], p["version"]))

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    rustc_version = copy_rust_library_notice(args.output)

    missing = []
    unhandled = []
    sections = [rust_std_section(rustc_version)]
    for p in crates:
        package_dir = os.path.dirname(p["manifest_path"])
        license_name = p.get("license") or "(not specified)"
        lines = [SEPARATOR, f"{p['name']} {p['version']}", f"License: {license_name}"]
        if p.get("repository"):
            lines.append(f"Repository: {p['repository']}")
        lines.append(SEPARATOR)
        texts = []
        seen_texts = set()
        for path in find_license_files(package_dir, p.get("license_file")):
            text = read_text(path)
            rel = os.path.relpath(path, package_dir).replace(os.sep, "/")
            if text is None:
                texts.append(f"--- {rel} (file too large; see the crate's source package) ---\n")
                continue
            if text in seen_texts:
                continue
            seen_texts.add(text)
            texts.append(f"--- {rel} ---\n\n{text}")
        if not texts:
            missing.append(p)
            chosen = choose_standard_license(license_name)
            if chosen is None:
                unhandled.append(p)
                chosen_text = "(no standard text available for this license expression)\n"
                chosen = license_name
            else:
                chosen_text = read_text(os.path.join(STANDARD_DIR, STANDARD_TEXTS[chosen]))
            texts.append(
                "The package contains no license file. It is licensed under "
                f"{license_name}; it is used here under {chosen}, whose standard text follows. "
                "The package contains no NOTICE file.\n\n"
                f"--- {chosen} (standard text) ---\n\n{chosen_text}"
            )
        sections.append("\n".join(lines) + "\n\n" + "\n".join(texts))

    header = [
        f"Third-party licenses for {root['name']} {root['version']}",
        "",
        "Full license texts of the Rust crates compiled into the executables",
        f"(target {args.target}; generated from Cargo.lock with cargo metadata).",
        "For crates offered under a choice of licenses, all texts in the package are included.",
        "The first section covers the Rust standard library, which is linked into the executables",
        f"but is not a crate in Cargo.lock (see also {RUST_COPYRIGHT_NAME}).",
        "",
        f"Crates: {len(crates)}",
        "",
    ]
    header += [f"  {p['name']} {p['version']}  ({p.get('license') or 'not specified'})" for p in crates]
    header.append("")

    with open(args.output, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(header) + "\n" + "\n".join(sections))

    print(f"{len(crates)} crates, {len(missing)} without a license file", file=sys.stderr)
    for p in missing:
        print(f"  no license file: {p['name']} {p['version']} ({p.get('license')})", file=sys.stderr)
    if unhandled:
        for p in unhandled:
            print(f"  ERROR no standard text for: {p['name']} {p['version']} ({p.get('license')})", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
