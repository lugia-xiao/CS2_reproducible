"""Finding and fetching the model weights.

The checkpoint is 6.1 GB, too large for git, so it is hosted as a single zip at CHECKPOINT_URL.
`fetch()` downloads it, resumes a partial download with a Range request, checks it against the MD5
pinned below - so a truncated or corrupted download is caught rather than loaded - and unpacks it.

Nothing here contacts the network unless a file is actually missing. `resolve()` is what the rest of the
package calls: it takes whatever the user gave (a path, nothing at all) and returns a directory.

Set `CS2_CHECKPOINT` to use weights you already have; set `CS2_CACHE_DIR` to change where downloads go
(the default follows XDG, `~/.cache/cs2`).
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
import zipfile
from pathlib import Path

# Where the weights are hosted, and what they must hash to. The MD5 is pinned here rather than read from
# the host, so a corrupted or substituted download is caught even if the host says nothing about it.
# Override the URL with CS2_CHECKPOINT_URL (the MD5 check is then skipped, with a warning).
CHECKPOINT_URL = os.environ.get(
    "CS2_CHECKPOINT_URL",
    "https://drive.usercontent.google.com/download"
    "?id=14RfnA1NHbmUqrAQq-ss9Xb6xfl0W8d2-&export=download&confirm=t")
CHECKPOINT_MD5 = "6c9e01c933c98d0ed89038add0b23ee7"
CHECKPOINT_BYTES = 6_447_753_323
ARCHIVE_NAME = "cs2_checkpoint.zip"
DEFAULT_NAME = "cs2-updown-step400"

# What a usable checkpoint directory has to contain: a config, a tokenizer, and weights in one file or
# several. The published checkpoint is sharded, so it also has model.safetensors.index.json, but
# requiring that would reject the single-file checkpoints that smaller models and the tests produce.
REQUIRED = ("config.json", "tokenizer_config.json")
WEIGHTS = ("*.safetensors", "*.bin")


def cache_dir() -> Path:
    if os.environ.get("CS2_CACHE_DIR"):
        return Path(os.environ["CS2_CACHE_DIR"])
    base = os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
    return Path(base) / "cs2"


def looks_like_checkpoint(path) -> bool:
    p = Path(path)
    return (p.is_dir() and all((p / f).exists() for f in REQUIRED)
            and any(next(p.glob(pat), None) for pat in WEIGHTS))


def _what_is_missing(p: Path) -> str:
    missing = [f for f in REQUIRED if not (p / f).exists()]
    if not any(next(p.glob(pat), None) for pat in WEIGHTS):
        missing.append("weights (*.safetensors)")
    return ", ".join(missing) or "nothing"


def resolve(checkpoint=None, *, download=True) -> Path:
    """Return a usable checkpoint directory.

    checkpoint  an explicit path, or None to use $CS2_CHECKPOINT, then the download cache.
    download    when nothing is found locally, fetch the published weights (False raises instead).
    """
    cand = checkpoint or os.environ.get("CS2_CHECKPOINT")
    if cand:
        p = Path(cand).expanduser()
        if not looks_like_checkpoint(p):
            if not p.exists():
                raise FileNotFoundError(f"{p} does not exist")
            raise FileNotFoundError(f"{p} is not a model directory; missing: {_what_is_missing(p)}")
        return p
    cached = cache_dir() / DEFAULT_NAME
    if looks_like_checkpoint(cached):
        return cached
    if not download:
        raise FileNotFoundError(f"no checkpoint at {cached}; run `cs2 fetch` or pass --checkpoint")
    return fetch(cached)


def _md5(path, chunk=1 << 24) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _unpack(archive: Path, dest: Path, log=print) -> None:
    """Extract a checkpoint zip into `dest`, flattening one wrapping directory if the zip has one.

    Member names are checked before anything is written: a downloaded zip is still an archive
    from the network, and an entry named `../..` or `/etc/x` would otherwise escape `dest`.
    """
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        if not names:
            raise RuntimeError(f"{archive.name} is empty")
        for n in names:
            if n.startswith("/") or ".." in Path(n).parts:
                raise RuntimeError(f"{archive.name} contains an unsafe path: {n!r}")
        tops = {Path(n).parts[0] for n in names}
        strip = len(tops) == 1 and all(len(Path(n).parts) > 1 for n in names)
        log(f"  unpacking {archive.name} ({len(names)} files)")
        for n in names:
            rel = Path(*Path(n).parts[1:]) if strip else Path(n)
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(n) as src, open(out, "wb") as f:
                while True:
                    chunk = src.read(1 << 22)
                    if not chunk:
                        break
                    f.write(chunk)


def _download(url: str, dest: Path, size: int | None = None, log=print):
    """Download with resume. A partial file is continued with a Range request, not started over."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    have = tmp.stat().st_size if tmp.exists() else 0
    if size and have == size:
        tmp.replace(dest)
        return
    req = urllib.request.Request(url)
    if have:
        req.add_header("Range", f"bytes={have}-")
        log(f"    resuming at {have / 1e6:,.0f} MB")
    with urllib.request.urlopen(req, timeout=120) as r:         # noqa: S310
        mode = "ab" if have and r.status == 206 else "wb"
        if mode == "wb":
            have = 0
        total = (size or 0) or int(r.headers.get("Content-Length") or 0) + have
        done = have
        with open(tmp, mode) as f:
            while True:
                chunk = r.read(1 << 22)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    pct = 100 * done / total
                    print(f"\r    {dest.name}: {done / 1e6:,.0f} / {total / 1e6:,.0f} MB ({pct:.0f}%)",
                          end="", flush=True)
    print()
    tmp.replace(dest)


def fetch(dest=None, url=None, *, log=print) -> Path:
    """Download the checkpoint into `dest` (default: the cache), verify it and unpack it.

    One file is fetched: a zip of the checkpoint directory. An interrupted download is continued, not
    restarted. The archive is deleted once it is unpacked.
    """
    url = url or CHECKPOINT_URL
    dest = Path(dest or (cache_dir() / DEFAULT_NAME))
    if looks_like_checkpoint(dest):
        log(f"checkpoint already at {dest}")
        return dest
    if not url:
        raise RuntimeError(
            "No checkpoint URL is configured.\n"
            "Either set CS2_CHECKPOINT_URL, or point CS2 at a checkpoint you already have:\n"
            "    export CS2_CHECKPOINT=/path/to/checkpoint      # a directory with config.json + *.safetensors\n"
            "    cs2 predict --checkpoint /path/to/checkpoint ...\n"
            "A checkpoint produced by this pipeline is at\n"
            "    post_training/results/runs/<run>/checkpoints/best")
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / ARCHIVE_NAME
    want = CHECKPOINT_MD5 if url == CHECKPOINT_URL else None
    size = CHECKPOINT_BYTES if url == CHECKPOINT_URL else None
    if want is None:
        log("  note: CS2_CHECKPOINT_URL is set, so the pinned MD5 is not checked")
    if not (archive.exists() and want and _md5(archive) == want):
        log(f"  downloading the checkpoint ({(size or 0) / 1e9:,.1f} GB) -> {dest}")
        _download(url, archive, size, log=log)
        if want:
            got = _md5(archive)
            if got != want:
                archive.unlink(missing_ok=True)
                raise RuntimeError(
                    f"{archive.name}: MD5 {got} does not match the expected {want}; deleted. "
                    f"If the host served an error page instead of the file, try again later or download "
                    f"it by hand and point CS2_CHECKPOINT at the unpacked directory.")
            log("  verified the download against the pinned MD5")
    _unpack(archive, dest, log=log)
    archive.unlink()
    if not looks_like_checkpoint(dest):
        raise RuntimeError(f"{dest} is still not a model directory after downloading; "
                           f"missing: {_what_is_missing(dest)}")
    log(f"checkpoint ready: {dest}")
    return dest
