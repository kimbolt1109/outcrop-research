"""Automated Stage B Deliverable Audit, Return Packaging & Transfer Back to PC-1.

Steps:
  1. Pre-Return Audit: checks paper/main.tex, paper/main.pdf (or main_readable.md fallback),
     paper/REVIEW_REPORT.md, results/master_summary.json, all 4 figures, and verify_paper_numbers.py.
  2. Clean Return Packaging: builds `return_payload/OUTCROP_RETURN_BUNDLE.zip` +
     `return_payload/RETURN_MANIFEST.sha256` (excluding checkpoints >50MB & data caches).
  3. Automated Transport: reads `transfer_config.json` and attempts configured transports
     in priority order (`git`, `scp`, `synced_folder`, `archive_only`). `archive_only`
     ALWAYS executes as a guaranteed fallback and emits `return_payload/RETURN_RECEIPT.json`.

Supports `--dry-run` for PC-1 Stage A testing without requiring Stage B GPU outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import load_json, save_json

REQUIRED_FIGURES = [
    "fig1_outcrop_concept_and_map",
    "fig2_synthetic_landscapes",
    "fig3_nn_benchmarks",
    "fig4_ablations_and_pareto",
]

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
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".aux", ".log", ".out", ".fls", ".fdb_latexmk", ".synctex.gz"}
HEAVY_CKPT_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".bin"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_pre_return_audit(dry_run: bool) -> Tuple[bool, List[str], Dict[str, Any]]:
    issues: List[str] = []
    details: Dict[str, Any] = {}

    tex_path = ROOT / "paper" / "main.tex"
    pdf_path = ROOT / "paper" / "main.pdf"
    md_fallback = ROOT / "paper" / "main_readable.md"
    review_path = ROOT / "paper" / "REVIEW_REPORT.md"
    master_path = ROOT / "results" / "master_summary.json"

    details["tex_exists"] = tex_path.exists()
    details["pdf_exists"] = pdf_path.exists() and pdf_path.stat().st_size > 1024
    details["md_fallback_exists"] = md_fallback.exists() and md_fallback.stat().st_size > 512
    details["review_exists"] = review_path.exists()
    details["master_summary_exists"] = master_path.exists()

    if not details["tex_exists"]:
        issues.append("Missing paper/main.tex")
    if not details["review_exists"]:
        issues.append("Missing paper/REVIEW_REPORT.md")

    if not dry_run:
        if not (details["pdf_exists"] or details["md_fallback_exists"]):
            issues.append("Missing compiled paper/main.pdf (and no paper/main_readable.md fallback)")
        if not details["master_summary_exists"]:
            issues.append("Missing results/master_summary.json")

        # Check REVIEW_REPORT.md has been populated
        if review_path.exists():
            rev_text = review_path.read_text(encoding="utf-8")
            if "TEMPLATE — TO BE COMPLETED BY PC-2" in rev_text:
                issues.append("paper/REVIEW_REPORT.md still contains unpopulated Stage A template header")

        # Check all 4 figures (PDF + PNG, non-zero)
        fig_dir = ROOT / "figures"
        fig_status: Dict[str, bool] = {}
        for stem in REQUIRED_FIGURES:
            pdf_ok = (fig_dir / f"{stem}.pdf").exists() and (fig_dir / f"{stem}.pdf").stat().st_size > 1024
            png_ok = (fig_dir / f"{stem}.png").exists() and (fig_dir / f"{stem}.png").stat().st_size > 1024
            fig_status[stem] = bool(pdf_ok and png_ok)
            if not (pdf_ok and png_ok):
                issues.append(f"Missing or empty figure outputs for {stem}.{{pdf,png}}")
        details["figures"] = fig_status

        # Run verify_paper_numbers.py
        cmd = [sys.executable, str(ROOT / "scripts" / "verify_paper_numbers.py")]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        details["verify_paper_returncode"] = proc.returncode
        details["verify_paper_stdout"] = proc.stdout.strip()
        if proc.returncode != 0:
            issues.append(f"verify_paper_numbers.py failed (rc={proc.returncode}): {proc.stdout.strip()}")
    else:
        # In dry-run mode on PC-1, verify synthetic-only pre-flight
        cmd = [sys.executable, str(ROOT / "scripts" / "verify_paper_numbers.py"), "--allow-pending"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        details["verify_paper_dry_run_rc"] = proc.returncode
        details["verify_paper_dry_run_stdout"] = proc.stdout.strip()
        if proc.returncode != 0:
            issues.append(f"Pre-flight verify_paper_numbers.py --allow-pending failed: {proc.stdout.strip()}")

    return (len(issues) == 0), issues, details


def build_return_bundle(cfg: Dict[str, Any]) -> Tuple[Path, Path, str, int]:
    arch_cfg = cfg.get("archive_only", {})
    out_dir = ROOT / arch_cfg.get("output_dir", "return_payload")
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_name = arch_cfg.get("bundle_filename", "OUTCROP_RETURN_BUNDLE.zip")
    manifest_name = arch_cfg.get("manifest_filename", "RETURN_MANIFEST.sha256")
    max_ckpt_bytes = int(float(arch_cfg.get("max_checkpoint_mb", 50)) * 1024 * 1024)

    zip_path = out_dir / bundle_name
    manifest_path = out_dir / manifest_name

    records: List[Tuple[str, str]] = []
    all_files = sorted(p for p in ROOT.rglob("*") if p.is_file())

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for full_p in all_files:
            rel_p = full_p.relative_to(ROOT)
            if any(part in EXCLUDED_DIRS for part in rel_p.parts):
                continue
            suf = rel_p.suffix.lower()
            if suf in EXCLUDED_SUFFIXES:
                continue
            if suf in HEAVY_CKPT_SUFFIXES and full_p.stat().st_size > max_ckpt_bytes:
                continue
            if full_p.stat().st_size > max_ckpt_bytes and rel_p.parts[0] not in ("paper", "figures", "results"):
                continue
            arcname = rel_p.as_posix()
            zf.write(full_p, arcname=arcname)
            records.append((sha256_file(full_p), arcname))

    zip_hash = sha256_file(zip_path)
    lines = [f"{zip_hash}  {bundle_name}"]
    for digest, arcname in records:
        lines.append(f"{digest}  {arcname}")
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return zip_path, manifest_path, zip_hash, len(records)


def _try_git_transport(cfg: Dict[str, Any], dry_run: bool) -> Dict[str, Any]:
    gcfg = cfg.get("git", {})
    if not gcfg.get("enabled", False):
        return {"transport": "git", "status": "SKIPPED", "reason": "disabled in transfer_config.json"}
    if dry_run:
        return {
            "transport": "git",
            "status": "DRY_RUN_READY",
            "branch": gcfg.get("return_branch"),
            "remote_url": gcfg.get("remote_url", ""),
        }

    if not (ROOT / ".git").exists():
        return {"transport": "git", "status": "FAILED", "reason": "Not a git repository"}

    branch = gcfg.get("return_branch", "results/rtx3060-complete")
    remote = gcfg.get("remote_name", "origin")
    remote_url = gcfg.get("remote_url", "")
    msg = gcfg.get("commit_message", "Complete RTX 3060 Stage B results")
    retries = int(gcfg.get("max_retries", 3))

    def _run(args: List[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(args, cwd=str(ROOT), capture_output=True, text=True)

    # Ensure remote exists if remote_url is configured
    rem_check = _run(["git", "remote", "get-url", remote])
    if rem_check.returncode != 0 and remote_url:
        _run(["git", "remote", "add", remote, remote_url])

    # Ensure git author identity exists on fresh PC-2 environments
    if not _run(["git", "config", "user.name"]).stdout.strip():
        _run(["git", "config", "user.name", "OUTCROP RTX 3060 Agent"])
    if not _run(["git", "config", "user.email"]).stdout.strip():
        _run(["git", "config", "user.email", "outcrop-3060@local"])

    co = _run(["git", "checkout", "-B", branch])
    if co.returncode != 0:
        return {"transport": "git", "status": "FAILED", "reason": f"git checkout failed: {co.stderr.strip()}"}

    # Stage all non-ignored deliverables (.gitignore excludes data/, heavy *.pt/*.ckpt, return_payload/, aux)
    _run(["git", "add", "-A"])
    status_out = _run(["git", "status", "--porcelain"]).stdout.strip()
    committed = False
    if status_out:
        cm = _run(["git", "commit", "-m", msg])
        if cm.returncode != 0:
            return {"transport": "git", "status": "FAILED", "reason": f"git commit failed: {cm.stderr.strip()}"}
        committed = True

    head_sha = _run(["git", "rev-parse", "HEAD"]).stdout.strip()
    last_err = ""
    for attempt in range(1, retries + 1):
        p = _run(["git", "push", "-u", remote, branch])
        if p.returncode == 0:
            return {
                "transport": "git",
                "status": "SUCCESS",
                "branch": branch,
                "remote": remote,
                "commit_sha": head_sha,
                "new_commit_created": committed,
                "attempt": attempt,
            }
        last_err = p.stderr.strip()
        time.sleep(2 * attempt)
    return {"transport": "git", "status": "FAILED", "branch": branch, "commit_sha": head_sha, "reason": last_err}


def _try_scp_transport(
    cfg: Dict[str, Any], zip_path: Path, manifest_path: Path, zip_hash: str, dry_run: bool
) -> Dict[str, Any]:
    scfg = cfg.get("scp", {})
    if not scfg.get("enabled", False) or not scfg.get("host"):
        return {"transport": "scp", "status": "SKIPPED", "reason": "disabled or host empty in transfer_config.json"}
    if dry_run:
        return {"transport": "scp", "status": "DRY_RUN_READY", "host": scfg.get("host")}

    if not shutil.which("scp"):
        return {"transport": "scp", "status": "FAILED", "reason": "scp executable not found"}

    host = scfg["host"]
    user = scfg.get("user", "")
    port = str(scfg.get("port", 22))
    dest_dir = scfg.get("remote_dest_dir", "return_payload")
    target = f"{user}@{host}" if user else host
    id_args = ["-i", scfg["identity_file"]] if scfg.get("identity_file") else []

    cmd = ["scp", "-P", port, *id_args, str(zip_path), str(manifest_path), f"{target}:{dest_dir}/"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {"transport": "scp", "status": "FAILED", "reason": proc.stderr.strip()}

    verified = False
    if scfg.get("verify_remote_sha256", True) and shutil.which("ssh"):
        remote_zip = f"{dest_dir.rstrip('/')}/{zip_path.name}"
        if scfg.get("remote_os", "linux").lower() == "windows":
            r_cmd = f'powershell -NoProfile -Command "(Get-FileHash -Algorithm SHA256 \'{remote_zip}\').Hash.ToLower()"'
        else:
            r_cmd = f"sha256sum '{remote_zip}' | awk '{{print $1}}'"
        vproc = subprocess.run(["ssh", "-p", port, *id_args, target, r_cmd], capture_output=True, text=True)
        if vproc.returncode == 0 and zip_hash.lower() in vproc.stdout.strip().lower():
            verified = True
        else:
            return {
                "transport": "scp",
                "status": "FAILED",
                "reason": f"Remote SHA256 mismatch or check failed: {vproc.stdout.strip()} {vproc.stderr.strip()}",
            }
    return {"transport": "scp", "status": "SUCCESS", "target": f"{target}:{dest_dir}", "remote_sha256_verified": verified}


def _try_synced_folder_transport(
    cfg: Dict[str, Any], zip_path: Path, manifest_path: Path, zip_hash: str, dry_run: bool
) -> Dict[str, Any]:
    fcfg = cfg.get("synced_folder", {})
    sync_root = fcfg.get("local_sync_dir_on_pc2", "")
    if not fcfg.get("enabled", False) or not sync_root:
        return {"transport": "synced_folder", "status": "SKIPPED", "reason": "disabled or path empty"}
    if dry_run:
        return {"transport": "synced_folder", "status": "DRY_RUN_READY", "dest": sync_root}

    dest_dir = Path(sync_root) / fcfg.get("subfolder", "outcrop_return_payload")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dst_zip = dest_dir / zip_path.name
    dst_man = dest_dir / manifest_path.name
    shutil.copy2(zip_path, dst_zip)
    shutil.copy2(manifest_path, dst_man)
    if sha256_file(dst_zip) != zip_hash:
        return {"transport": "synced_folder", "status": "FAILED", "reason": "Copied ZIP SHA256 mismatch"}
    return {"transport": "synced_folder", "status": "SUCCESS", "dest_dir": dest_dir.as_posix(), "sha256_verified": True}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit, package, and return completed OUTCROP bundle to PC-1.")
    parser.add_argument("--config", type=Path, default=ROOT / "transfer_config.json")
    parser.add_argument("--dry-run", action="store_true", help="Validate packaging & config without requiring Stage B GPU outputs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_json(args.config)

    # Step 1: Pre-return audit
    audit_ok, issues, audit_details = run_pre_return_audit(dry_run=args.dry_run)
    if not audit_ok:
        print("[RETURN][ERROR] Pre-return audit FAILED:")
        for iss in issues:
            print(f"  - {iss}")
        sys.exit(1)
    print("[RETURN] Pre-return audit PASSED.")

    # Step 2: Build verified return bundle
    zip_path, manifest_path, zip_hash, file_count = build_return_bundle(cfg)
    print(f"[RETURN] Built {zip_path.name} ({file_count} files, {zip_path.stat().st_size:,} bytes, sha256={zip_hash[:16]}...)")

    # Step 3: Execute transports in priority order
    transport_logs: List[Dict[str, Any]] = []
    any_remote_success = False
    for mode in cfg.get("transport_priority", ["git", "scp", "synced_folder", "archive_only"]):
        if mode == "git":
            res = _try_git_transport(cfg, args.dry_run)
        elif mode == "scp":
            res = _try_scp_transport(cfg, zip_path, manifest_path, zip_hash, args.dry_run)
        elif mode == "synced_folder":
            res = _try_synced_folder_transport(cfg, zip_path, manifest_path, zip_hash, args.dry_run)
        elif mode == "archive_only":
            # Guaranteed local verified archive fallback
            verified_local = sha256_file(zip_path) == zip_hash and manifest_path.exists()
            res = {
                "transport": "archive_only",
                "status": "SUCCESS" if verified_local else "FAILED",
                "bundle_path": zip_path.as_posix(),
                "manifest_path": manifest_path.as_posix(),
                "sha256": zip_hash,
                "sha256_verified": verified_local,
            }
        else:
            res = {"transport": mode, "status": "SKIPPED", "reason": "unknown transport"}

        transport_logs.append(res)
        if mode != "archive_only" and res.get("status") == "SUCCESS":
            any_remote_success = True

    archive_ok = any(r["transport"] == "archive_only" and r["status"] == "SUCCESS" for r in transport_logs)
    overall_status = (
        ("DRY_RUN_SUCCESS" if args.dry_run else "SUCCESS")
        if (archive_ok or any_remote_success)
        else "FAILED"
    )

    receipt_name = cfg.get("archive_only", {}).get("receipt_filename", "RETURN_RECEIPT.json")
    receipt_path = zip_path.parent / receipt_name
    receipt = {
        "status": overall_status,
        "dry_run": bool(args.dry_run),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "origin_pc": cfg.get("origin_pc", {}),
        "bundle": {
            "path": zip_path.as_posix(),
            "manifest_path": manifest_path.as_posix(),
            "size_bytes": zip_path.stat().st_size,
            "file_count": file_count,
            "sha256": zip_hash,
        },
        "audit": audit_details,
        "transports": transport_logs,
    }
    save_json(receipt, receipt_path)
    print(f"[RETURN] Receipt written -> {receipt_path} (status={overall_status})")

    if args.dry_run:
        # Clean up temporary dry-run archive so repo stays clean on PC-1
        shutil.rmtree(zip_path.parent, ignore_errors=True)
        print("[RETURN] Dry-run artifacts cleaned up.")

    sys.exit(0 if overall_status in ("SUCCESS", "DRY_RUN_SUCCESS") else 1)


if __name__ == "__main__":
    main()
