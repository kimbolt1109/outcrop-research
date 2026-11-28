"""Package clean OUTCROP workspace on PC-1 for transfer to PC-2 (RTX 3060).

Creates:
  - OUTCROP_TO_3060_BUNDLE.zip
  - TRANSFER_MANIFEST.sha256 (per-file SHA256 + final bundle ZIP SHA256)
"""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]

EXCLUDED_DIRS = {
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".git",
    "data",
    "return_payload",
    "_smoke_test",
    ".venv",
    "venv",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".pt", ".pth", ".ckpt", ".safetensors", ".aux", ".log", ".out"}
EXCLUDED_FILES = {"OUTCROP_TO_3060_BUNDLE.zip", "TRANSFER_MANIFEST.sha256"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def should_include(rel_path: Path, full_path: Path, max_mb: float = 50.0) -> bool:
    for part in rel_path.parts:
        if part in EXCLUDED_DIRS:
            return False
    if rel_path.name in EXCLUDED_FILES:
        return False
    if rel_path.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    if full_path.stat().st_size > int(max_mb * 1024 * 1024):
        return False
    return True


def pack_bundle(output_dir: Path, bundle_name: str = "OUTCROP_TO_3060_BUNDLE.zip") -> Tuple[Path, Path, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / bundle_name
    manifest_path = output_dir / "TRANSFER_MANIFEST.sha256"

    file_records: List[Tuple[str, str]] = []
    all_files = sorted(p for p in ROOT.rglob("*") if p.is_file())

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for full_p in all_files:
            rel_p = full_p.relative_to(ROOT)
            if not should_include(rel_p, full_p):
                continue
            arcname = (Path("outcrop_research") / rel_p).as_posix()
            zf.write(full_p, arcname=arcname)
            file_records.append((sha256_file(full_p), arcname))

    zip_hash = sha256_file(zip_path)
    lines = [f"{zip_hash}  {bundle_name}"]
    for digest, arcname in file_records:
        lines.append(f"{digest}  {arcname}")
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return zip_path, manifest_path, len(file_records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pack clean outcrop_research bundle for PC-2 (RTX 3060).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT.parent,
        help="Destination directory for OUTCROP_TO_3060_BUNDLE.zip and TRANSFER_MANIFEST.sha256.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    zip_path, manifest_path, count = pack_bundle(args.output_dir)
    print(f"[PACK] Packaged {count} files -> {zip_path} ({zip_path.stat().st_size:,} bytes)")
    print(f"[PACK] SHA256 manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
