#!/usr/bin/env python3
"""Atomically bump all ESE release version surfaces and run pre-flight release checks."""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def replace_once(path: Path, pattern: str, replacement: str) -> None:
    text = path.read_text(encoding="utf-8")
    new_text, count = re.subn(pattern, replacement, text, count=1, flags=re.MULTILINE)
    if count != 1:
        raise RuntimeError(f"Expected 1 match in {path.relative_to(ROOT)} for pattern {pattern!r}, got {count}")
    path.write_text(new_text, encoding="utf-8")


def bump_version(version: str) -> None:
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError(f"Invalid semver version: {version!r}")

    replace_once(
        ROOT / "studio/package.json",
        r'("version"\s*:\s*")([0-9]+\.[0-9]+\.[0-9]+)(")',
        rf"\g<1>{version}\g<3>",
    )
    replace_once(
        ROOT / "studio/src-tauri/tauri.conf.json",
        r'("version"\s*:\s*")([0-9]+\.[0-9]+\.[0-9]+)(")',
        rf"\g<1>{version}\g<3>",
    )
    replace_once(
        ROOT / "studio/src-tauri/Cargo.toml",
        r'(^version\s*=\s*")([0-9]+\.[0-9]+\.[0-9]+)(")',
        rf"\g<1>{version}\g<3>",
    )
    replace_once(
        ROOT / "studio/src-tauri/Cargo.lock",
        r'(name\s*=\s*"ese-studio"\nversion\s*=\s*")([0-9]+\.[0-9]+\.[0-9]+)(")',
        rf"\g<1>{version}\g<3>",
    )
    replace_once(
        ROOT / "tools/ese.py",
        r'(version="ese )([0-9]+\.[0-9]+\.[0-9]+)(")',
        rf"\g<1>{version}\g<3>",
    )
    replace_once(
        ROOT / "studio/src/App.tsx",
        r'(appVersion, setAppVersion\] = useState\(")([0-9]+\.[0-9]+\.[0-9]+)("\))',
        rf"\g<1>{version}\g<3>",
    )


def run_preflight(version: str, check_notes: bool) -> None:
    cmds = [
        [sys.executable, str(ROOT / ".github/scripts/verify-release-version.py"), "--expected", version],
        [sys.executable, str(ROOT / "scripts/check-docs.py")],
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_release_assets.py", "-v"],
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_cuda_linux_setup.py", "-v"],
    ]
    for cmd in cmds:
        print(f"$ {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
    if check_notes:
        notes = ROOT / f"docs/releases/v{version}.md"
        if not notes.is_file() or notes.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty release notes: {notes.relative_to(ROOT)}")
        print(f"OK: {notes.relative_to(ROOT)} ({notes.stat().st_size} bytes)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="Target semver version without leading 'v', e.g. 2.1.0")
    parser.add_argument("--check-only", action="store_true", help="Only run pre-flight checks without editing files")
    parser.add_argument("--no-notes-check", action="store_true", help="Skip checking docs/releases/v<ver>.md")
    args = parser.parse_args()
    ver = args.version.lstrip("v")
    if not args.check_only:
        bump_version(ver)
        print(f"Bumped all 6 ESE version surfaces to {ver}.")
    run_preflight(ver, check_notes=not args.no_notes_check)
    print(f"All pre-flight release checks PASSED for v{ver}!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
