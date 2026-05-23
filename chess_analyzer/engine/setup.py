"""Download and install an official Stockfish Windows binary into ./bin/stockfish/.

Pulls the latest release from github.com/official-stockfish/Stockfish, picks the
requested CPU variant (avx2 by default — almost all CPUs since ~2013 support
it), unpacks to ./bin/stockfish/, and prints the version string returned by the
binary itself.

Usage:
    python -m chess_analyzer setup-stockfish
    python -m chess_analyzer setup-stockfish --variant bmi2 --version sf_17.1
"""
from __future__ import annotations

import io
import json
import shutil
import ssl
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

_REPO_API = "https://api.github.com/repos/official-stockfish/Stockfish/releases"
_USER_AGENT = "chess-analyzer-setup/0.1"


def _http_get(url: str, accept: str = "application/vnd.github+json") -> bytes:
    req = urllib.request.Request(
        url, headers={"User-Agent": _USER_AGENT, "Accept": accept}
    )
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, context=ctx, timeout=60) as resp:
        return resp.read()


def _latest_release() -> dict:
    raw = _http_get(_REPO_API + "/latest")
    return json.loads(raw)


def _release_by_tag(tag: str) -> dict:
    raw = _http_get(f"{_REPO_API}/tags/{tag}")
    return json.loads(raw)


def _pick_asset(release: dict, variant: str) -> dict:
    target_substrings = ("windows", "x86-64", variant)
    for a in release.get("assets", []):
        name = a["name"].lower()
        if all(s in name for s in target_substrings) and name.endswith(".zip"):
            return a
    asset_names = [a["name"] for a in release.get("assets", [])]
    raise RuntimeError(
        f"No Windows '{variant}' x86-64 zip asset in release "
        f"{release.get('tag_name')!r}. Assets: {asset_names}"
    )


def _download_and_unpack(url: str, out_dir: Path) -> Path:
    print(f"  downloading {url}")
    data = _http_get(url, accept="application/octet-stream")
    print(f"  unpacking {len(data)/1e6:.1f} MB")
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(out_dir)
    # Find the exe — it may be nested one directory deep.
    exe = next(out_dir.rglob("stockfish*.exe"), None)
    if exe is None:
        raise RuntimeError(f"No stockfish*.exe found under {out_dir}")
    # Flatten: move to bin/stockfish/stockfish.exe.
    final = out_dir / "stockfish.exe"
    if exe.resolve() != final.resolve():
        shutil.move(str(exe), str(final))
    return final


def _probe(exe: Path) -> str:
    """Run `uci\nquit\n` and return the `id name` line."""
    proc = subprocess.Popen(
        [str(exe)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write("uci\nquit\n")
    proc.stdin.flush()
    name_line = ""
    try:
        for line in proc.stdout:
            if line.startswith("id name"):
                name_line = line.strip()
                break
    finally:
        proc.wait(timeout=5)
    return name_line


def install_stockfish(
    variant: str = "avx2",
    version: str | None = None,
    install_dir: Path = Path("bin") / "stockfish",
) -> Path:
    if not sys.platform.startswith("win"):
        raise RuntimeError(
            "This installer targets Windows. On other OSes install Stockfish "
            "via your package manager and set STOCKFISH_PATH."
        )
    print(f"Installing Stockfish ({variant}) into {install_dir}/")
    release = _latest_release() if version is None else _release_by_tag(version)
    print(f"  release: {release.get('tag_name')} ({release.get('name')})")
    asset = _pick_asset(release, variant)
    if install_dir.exists():
        for child in install_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    exe = _download_and_unpack(asset["browser_download_url"], install_dir)
    id_name = _probe(exe)
    print(f"  installed: {exe}")
    print(f"  uci id   : {id_name}")
    return exe
