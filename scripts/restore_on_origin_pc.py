"""Restore & SHA-256 Verify Returned RTX 3060 Bundle on PC-1 (`scripts/restore_on_origin_pc.py`).

Usage on PC-1 after receiving `OUTCROP_RETURN_BUNDLE.zip` & `RETURN_MANIFEST.sha256`:
    python scripts/restore_on_origin_pc.py --bundle return_payload/OUTCROP_RETURN_BUNDLE.zip
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]

# Paths preserved on PC-1 unless --overwrite-config is passed
PROTECTED_FILES = {"transfer_config.json"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_manifest(manifest_path: Path) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            mapping[parts[1].strip()] = parts[0].strip().lower()
    return mapping


def restore_bundle(
    bundle_path: Path,
    manifest_path: Path,
    dest_root: Path,
    overwrite_config: bool = False,
) -> int:
    if not bundle_path.exists():
        raise FileNotFoundError(f"Return bundle not found: {bundle_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"SHA256 manifest not found: {manifest_path}")

    manifest = parse_manifest(manifest_path)
    expected_zip_hash = manifest.get(bundle_path.name)
    actual_zip_hash = sha256_file(bundle_path)
    if expected_zip_hash and actual_zip_hash != expected_zip_hash:
        raise ValueError(
            f"Bundle SHA256 mismatch! expected={expected_zip_hash}, actual={actual_zip_hash}"
        )
    print(f"[RESTORE] Bundle SHA256 verified: {actual_zip_hash[:16]}...")

    restored = 0
    mismatches: List[str] = []
    dest_root_resolved = dest_root.resolve()

    with zipfile.ZipFile(bundle_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = Path(info.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe archive entry rejected: {info.filename}")
            if (not overwrite_config) and (rel.as_posix() in PROTECTED_FILES):
                continue

            target = (dest_root_resolved / rel).resolve()
            if not str(target).startswith(str(dest_root_resolved)):
                raise ValueError(f"Path traversal blocked: {info.filename}")

            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f, target.open("wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)

            exp_hash = manifest.get(info.filename)
            if exp_hash:
                got_hash = sha256_file(target)
                if got_hash != exp_hash:
                    mismatches.append(f"{info.filename} (expected {exp_hash[:12]}, got {got_hash[:12]})")
            restored += 1

    if mismatches:
        raise ValueError(f"Post-extraction SHA256 mismatches: {mismatches[:5]}")

    print(f"[RESTORE] Successfully verified & merged {restored} files into {dest_root}")
    for key_file in ["paper/main.pdf", "paper/main.tex", "paper/REVIEW_REPORT.md", "results/master_summary.json"]:
        p = dest_root / key_file
        status = f"OK ({p.stat().st_size:,} bytes)" if p.exists() else "MISSING"
        print(f"  - {key_file:28s}: {status}")
    return restored


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify SHA256 and restore returned RTX 3060 bundle on PC-1.")
    parser.add_argument(
        "--bundle",
        type=Path,
        default=ROOT / "return_payload" / "OUTCROP_RETURN_BUNDLE.zip",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to RETURN_MANIFEST.sha256 (defaults to sibling of --bundle).",
    )
    parser.add_argument("--dest", type=Path, default=ROOT)
    parser.add_argument("--overwrite-config", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = args.manifest if args.manifest is not None else (args.bundle.parent / "RETURN_MANIFEST.sha256")
    try:
        restore_bundle(
            bundle_path=args.bundle,
            manifest_path=manifest,
            dest_root=args.dest,
            overwrite_config=args.overwrite_config,
        )
    except Exception as e:
        print(f"[RESTORE][ERROR] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
