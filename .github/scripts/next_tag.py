"""Print the next release tag: v<version>-build.<n>.

<version> is package.version in Cargo.toml. Existing tag names (or refs such as
refs/tags/v0.1.0-build.3) are read from standard input, one per line. <n> is one more
than the largest build number already used for the same version, so it starts at 1
when the version changes.

Usage:
    python next_tag.py Cargo.toml < tags.txt
    python next_tag.py Cargo.toml --version     (print only <version>)
"""

import re
import sys
import tomllib


def main():
    # LF only, also on Windows, so shell command substitution gets a clean value.
    sys.stdout.reconfigure(newline="\n")
    with open(sys.argv[1], "rb") as f:
        version = tomllib.load(f)["package"]["version"]
    if "--version" in sys.argv[2:]:
        print(version)
        return
    pattern = re.compile(r"^v" + re.escape(version) + r"-build\.([0-9]+)$")
    used = [0]
    for line in sys.stdin:
        name = line.strip()
        if name.startswith("refs/tags/"):
            name = name[len("refs/tags/"):]
        m = pattern.match(name)
        if m:
            used.append(int(m.group(1)))
    print(f"v{version}-build.{max(used) + 1}")


if __name__ == "__main__":
    main()
