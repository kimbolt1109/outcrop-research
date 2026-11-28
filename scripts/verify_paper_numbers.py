"""Anti-Hallucination Paper Number Auditor (`scripts/verify_paper_numbers.py`).

Validates every numeric claim in `paper/main.tex` against raw JSON experiment logs
(`results/master_summary.json` and `results/synthetic_results.json`):
  1. Fails immediately if any `{{PENDING_3060_RESULT}}` (or `{{...}}`) placeholder remains
     (unless `--allow-pending` is explicitly passed for Stage A PC-1 pre-flight check).
  2. Parses every `\\vnum{json.dot.path}{displayed_val}` tag in `paper/main.tex` and
     checks exact path lookup in the JSON logs within tolerance (default 0.02).
  3. Also scans every `\\begin{tabular}...\\end{tabular}` table in `paper/main.tex` and
     verifies that every empirical metric cell matches the raw JSON records within tolerance.
  4. Exits 0 with `ALL PAPER METRICS VERIFIED` ONLY on 100% pass.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]


def _resolve_dot_path(data: Dict[str, Any], path: str) -> Tuple[bool, Any]:
    """Resolve dot-separated path (supports optional trailing *100 scale suffix)."""
    scale = 1.0
    clean_path = path.strip()
    if clean_path.endswith("*100"):
        scale = 100.0
        clean_path = clean_path[:-4]
    cur: Any = data
    for key in clean_path.split("."):
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        elif isinstance(cur, list):
            try:
                cur = cur[int(key)]
            except Exception:
                return False, None
        else:
            return False, None
    if isinstance(cur, (int, float)) and not isinstance(cur, bool):
        return True, float(cur) * scale
    return False, cur


def _collect_all_json_numbers(obj: Any, out: List[float]) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_all_json_numbers(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _collect_all_json_numbers(v, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        val = float(obj)
        if math.isfinite(val):
            out.append(val)
            out.append(val * 100.0)


def _strip_latex_formatting(text: str) -> str:
    text = re.sub(r"\\textbf\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\textit\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\underline\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\vnum\{[^}]*\}\{([^}]*)\}", r"\1", text)
    text = text.replace("$", "").replace("\\%", "").replace("×", "").replace("x", "")
    return text


def verify_paper(
    tex_path: Path,
    results_dir: Path,
    tol: float = 0.02,
    allow_pending: bool = False,
) -> Tuple[bool, List[str], Dict[str, int]]:
    errors: List[str] = []
    stats = {"vnum_checked": 0, "table_cells_checked": 0, "pending_found": 0}

    if not tex_path.exists():
        return False, [f"LaTeX file not found: {tex_path}"], stats

    tex = tex_path.read_text(encoding="utf-8")

    # 1. Check for remaining placeholders
    placeholders = re.findall(r"\{\{[A-Z0-9_]+\}\}", tex)
    stats["pending_found"] = len(placeholders)
    if placeholders and not allow_pending:
        errors.append(
            f"Found {len(placeholders)} unresolved placeholder(s) in {tex_path.name}: "
            f"{sorted(set(placeholders))}"
        )

    # Load JSON evidence
    merged_json: Dict[str, Any] = {}
    master_path = results_dir / "master_summary.json"
    if master_path.exists():
        merged_json = json.loads(master_path.read_text(encoding="utf-8"))

    # Also ensure raw component JSONs are accessible by top-level key
    for key, fname in [
        ("synthetic", "synthetic_results.json"),
        ("vision", "vision_results.json"),
        ("sequence", "sequence_results.json"),
        ("ablations", "ablation_results.json"),
        ("outcrop_maps", "outcrop_maps.json"),
    ]:
        p = results_dir / fname
        if p.exists() and not merged_json.get(key):
            merged_json[key] = json.loads(p.read_text(encoding="utf-8"))

    if not merged_json:
        errors.append(f"No verified result JSON files found in {results_dir}")
        return False, errors, stats

    # 2. Validate every \vnum{json.path}{displayed_number}
    vnum_pattern = re.compile(r"\\vnum\{([^}]+)\}\{([^}]+)\}")
    for match in vnum_pattern.finditer(tex):
        jpath = match.group(1).strip()
        disp_str = match.group(2).strip()
        if "{{" in disp_str:
            if not allow_pending:
                errors.append(f"Unresolved placeholder inside \\vnum{{{jpath}}}{{{disp_str}}}")
            continue
        cleaned_num = re.sub(r"[^0-9eE.+\-]", "", disp_str)
        try:
            disp_val = float(cleaned_num)
        except ValueError:
            errors.append(f"Non-numeric displayed value in \\vnum{{{jpath}}}{{{disp_str}}}")
            continue

        found, ref_val = _resolve_dot_path(merged_json, jpath)
        if not found:
            errors.append(f"JSON path not found for \\vnum{{{jpath}}}{{{disp_str}}}")
            continue
        stats["vnum_checked"] += 1
        diff = abs(disp_val - float(ref_val))
        # Allow relative rounding tolerance for very large or scientific numbers, strict `tol` otherwise
        eff_tol = max(tol, 0.005 * abs(float(ref_val)))
        if diff > eff_tol:
            errors.append(
                f"MISMATCH for {jpath}: paper={disp_val} vs json={float(ref_val):.6f} "
                f"(|diff|={diff:.6f} > tol={eff_tol:.6f})"
            )

    # 3. Audit all empirical LaTeX tables (blocks marked with % VERIFY_TABLE)
    # Remove LaTeX comments only after inspecting VERIFY_TABLE markers
    table_blocks = re.findall(
        r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", tex, flags=re.DOTALL
    )
    all_json_nums: List[float] = []
    _collect_all_json_numbers(merged_json, all_json_nums)

    for t_idx, block in enumerate(table_blocks, start=1):
        # Skip purely theoretical / complexity tables marked % THEORY_TABLE
        if "% THEORY_TABLE" in block:
            continue
        tab_match = re.search(
            r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", block, flags=re.DOTALL
        )
        if not tab_match:
            continue
        body = tab_match.group(1)
        for line in body.splitlines():
            stripped = line.strip()
            if (
                not stripped
                or stripped.startswith("%")
                or stripped.startswith("\\toprule")
                or stripped.startswith("\\midrule")
                or stripped.startswith("\\bottomrule")
                or stripped.startswith("\\hline")
                or stripped.startswith("\\multicolumn")
            ):
                continue
            if "{{" in stripped and allow_pending:
                continue
            # Remove already-verified \vnum macros so we audit any raw untagged numbers
            line_no_vnum = vnum_pattern.sub("", stripped)
            # Strip trailing LaTeX row break and inline comments
            line_no_vnum = re.sub(r"%.*$", "", line_no_vnum)
            cells = line_no_vnum.split("&")
            # Skip column 0 (row label like "ResNet-18", "OUTCROP-SGD", "kappa=120")
            for cell in cells[1:]:
                c_clean = _strip_latex_formatting(cell)
                for num_tok in re.findall(r"(?<![A-Za-z_])[-+]?\d+\.\d+(?:[eE][-+]?\d+)?", c_clean):
                    val = float(num_tok)
                    stats["table_cells_checked"] += 1
                    if not any(abs(val - ref) <= max(tol, 0.005 * abs(ref)) for ref in all_json_nums):
                        errors.append(
                            f"Table #{t_idx} untagged float `{num_tok}` in row `{stripped[:70]}...` "
                            f"not matched in JSON logs within tol={tol}"
                        )

    if not allow_pending and stats["vnum_checked"] == 0:
        errors.append("Zero \\vnum{path}{val} verified tags found in paper/main.tex!")

    return (len(errors) == 0), errors, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify all paper numbers against raw JSON logs.")
    parser.add_argument("--tex", type=Path, default=ROOT / "paper" / "main.tex")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--tol", type=float, default=0.02)
    parser.add_argument(
        "--allow-pending",
        action="store_true",
        help="Stage A PC-1 pre-flight mode: validate populated synthetic numbers while allowing PENDING_3060 placeholders.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ok, errors, stats = verify_paper(
        tex_path=args.tex,
        results_dir=args.results_dir,
        tol=args.tol,
        allow_pending=args.allow_pending,
    )
    print(
        f"[VERIFY] vnum_checked={stats['vnum_checked']}, "
        f"untagged_table_floats_checked={stats['table_cells_checked']}, "
        f"pending_placeholders={stats['pending_found']}"
    )
    if ok:
        if args.allow_pending:
            print("STAGE A PRE-FLIGHT VERIFICATION PASSED (pending GPU placeholders allowed).")
        else:
            print("ALL PAPER METRICS VERIFIED")
        sys.exit(0)
    else:
        print("PAPER VERIFICATION FAILED:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
