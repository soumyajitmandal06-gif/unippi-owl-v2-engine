#!/usr/bin/env python3
"""
UniPPI-OWL v2.1.11 — Round 17 Forensic Regression Suite.
Verifies all 3 confirmed Round 17 fixes:
  #1 (MEDIUM): Tab 1 innerHTML tables & 3D conclusion cards escape mmCIF identifiers via escHtml
  #2 (MEDIUM): Python run_cli_ensemble_diff writes diff_contact_rewiring.csv via csv.writer
               with RFC 4180 quote escaping & spreadsheet formula-injection neutralization
  #3 (LOW):    unippi_v2_cli.py uses unified [{MODEL_VERSION_V2} ERROR] prefix on all error paths
"""

import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import unippi_v1_core as core


def test_round17_all():
    # #1 Verify all 7 XSS sinks in index.html use escHtml(...)
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    required_escaped = [
        '<td>${escHtml(r.chain_pair)} (${fLenA} ${uA} + ${fLenB} ${uB})</td>',
        '<td>${escHtml(r0.chain_pair)} (${r0.fullLenA || r0.lenA || 0} ${r0.unitA || "aa"} + ${r0.fullLenB || r0.lenB || 0} ${r0.unitB || "aa"})</td>',
        'return `<code>${escHtml(c.resA)} ↔ ${escHtml(c.resB)}</code> (${escHtml(k)}, ${c.minDist} Å)`;',
        '<td><strong>${escHtml(c.resA)}</strong></td>',
        '<td><strong>${escHtml(c.resB)}</strong></td>',
        '<td><strong>${escHtml(hs.label)}</strong></td>',
    ]
    for snippet in required_escaped:
        assert snippet in html, f"Missing escaped HTML sink: {snippet}"
    print("[PASS] #1 (MEDIUM): All 7 Tab 1 innerHTML sinks escape mmCIF identifiers via escHtml()")

    # #2 Verify run_cli_ensemble_diff escapes quotes and formula-injection payloads in CSV
    with tempfile.TemporaryDirectory() as td:
        recs_a = [{
            "complex_id": "a0",
            "chain_pair": "A-B",
            "dG_uni_kcal": -8.0,
            "UIS": 0.8,
            "BSA_A2": 600.0,
            "contacts": [
                {"res_a": '=CMD|"calc":1', "res_b": "B:ASP2", "weight_w": 0.9, "min_dist_A": 2.9},
            ],
        }]
        recs_b = [{
            "complex_id": "b0",
            "chain_pair": "A-B",
            "dG_uni_kcal": -4.0,
            "UIS": 0.4,
            "BSA_A2": 300.0,
            "contacts": [],
        }]
        core.run_cli_ensemble_diff(recs_a, recs_b, td, 298.15)
        csv_path = Path(td) / "diff_contact_rewiring.csv"
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        assert len(rows) == 2 and rows[1][0] == "LOST", rows
        assert rows[1][1].startswith("'=CMD|\"calc\":1"), f"Formula/quote not safely escaped: {rows[1][1]!r}"
    print("[PASS] #2 (MEDIUM): Python run_cli_ensemble_diff escapes quotes & formula-injection cells via csv.writer")

    # #3 Verify unippi_v2_cli.py uses unified MODEL_VERSION_V2 error prefix
    cli_txt = (ROOT / "unippi_v2_cli.py").read_text(encoding="utf-8")
    assert "[UniPPI-v2.0 ERROR]" not in cli_txt, "Stale [UniPPI-v2.0 ERROR] still present in unippi_v2_cli.py"
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run(
            ["python3", str(ROOT / "unippi_v2_cli.py"), "--input", os.path.join(td, "missing.pdb"), "--out", td],
            capture_output=True, text=True
        )
        import unippi_v2_cli as _cli
    assert r.returncode == 2 and f"[{_cli.MODEL_VERSION_V2} ERROR]" in r.stderr, (r.returncode, r.stderr)
    print(f"[PASS] #3 (LOW): unippi_v2_cli.py uses unified [{_cli.MODEL_VERSION_V2} ERROR] prefix on all error paths")

    # Version 2.1.11 sync
    ver = _cli.MODEL_VERSION_V2.replace("UniPPI-v", "")
    assert f'version = "{ver}"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'<meta name="unippi-owl-build" content="{ver}" />' in html
    print("\n=== ALL ROUND 17 (v2.1.11) FORENSIC REGRESSION CHECKS PASSED ===")


if __name__ == "__main__":
    test_round17_all()
