"""Reproduce the benchmark manifest for the adapter, Astra gateway and shared services."""

from __future__ import annotations
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import zipfile

SERVICE_FILES = ("astra_gateway.py", "decision_tools.py", "start_perception_shards.sh")
ALLOWED = {".py", ".md", ".yml", ".sh"}


def paths(root):
    adapter = root / "policy" / "uni_mapx"
    for f in sorted(adapter.iterdir()):
        if f.name == "__pycache__":
            continue
        if f.is_symlink() or not f.is_file() or f.suffix not in ALLOWED:
            raise ValueError(f"Unrecognized file in adapter {f}")
        yield f
    for name in SERVICE_FILES:
        f = root / "services" / name
        if f.is_symlink() or not f.is_file():
            raise ValueError(f"Missing service {name}")
        yield f


def manifest(root):
    return "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n" for p in paths(root)
    )


def freeze(src, dest):
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    for original in paths(src):
        p = dest / original.relative_to(src)
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, p)
        p.chmod(0o555 if p.suffix == ".sh" else 0o444)
    hashes = manifest(dest)
    assert hashes == manifest(src)
    f = dest / "SHA256SUMS"
    f.write_text(hashes)
    f.chmod(0o444)
    for folder in (dest / "policy/uni_mapx", dest / "policy", dest / "services", dest):
        folder.chmod(0o555)
    return hashlib.sha256(hashes.encode()).hexdigest()


def archive(root, target):
    assert manifest(root) == (root / "SHA256SUMS").read_text()
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in [root / "SHA256SUMS", *paths(root)]:
            entry = zipfile.ZipInfo("Uni-MapX/" + str(f.relative_to(root)))
            entry.external_attr = (0o100755 if f.suffix == ".sh" else 0o100644) << 16
            z.writestr(entry, f.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--src", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    os.umask(0o077)
    print("SHA256(SHA256SUMS)", freeze(args.src, args.dest))
    if args.archive:
        archive(args.dest, args.archive)
