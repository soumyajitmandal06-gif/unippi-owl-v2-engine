#!/usr/bin/env python3
"""
UniPPI-OWL v2.1.14 — Round 20 Forensic Regression Suite
Verifies all 4 Round 20 fixes:
  R20-1: JS Tab 3 _finiteNums / _cleanFiniteStats / isZeroVariancePair / renderEnsembleDiffResults
         never coerce null/""/undefined dG_uni_kcal (BACKBONE_ONLY_TRACE) to 0.
  R20-2: v2_modules/tier2_inference.py skips BACKBONE_ONLY_TRACE / None / non-finite dG_uni_kcal
         records and sanitizes NaN/Inf features (no fabricated 0.0 dG or 2.09e+304 Kd).
  R20-3: Python run_cli_ensemble_diff _norm_res & JS Tab 3 _normResKeyJS preserve negative
         residue numbers (-5 vs 5) and PDB insertion codes (100A vs 100) without collisions
         or false LOST/GAINED splits.
  R20-4: JS Tab 3 renderEnsembleDiffResults escapes rw.pair / x.pair / tA / tB before innerHTML.
"""

import csv
import math
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import unippi_v1_core as v1
from v2_modules.tier2_inference import run_tier2_inference_on_records


def test_r20_1_js_tab3_null_dg_handling():
    js_script = r"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync("index.html", "utf8");

const mStart = html.indexOf("const meanArr =");
const mEnd = html.indexOf("function sha256Hex16");
const meanArrCode = html.slice(mStart, mEnd);

const sStart = html.indexOf("function logGamma(");
const sEnd = html.indexOf("function renderEnsembleDiffResults(");
const statsCode = html.slice(sStart, sEnd);

const ctx = {
  clamp: (x, lo, hi) => Math.max(lo, Math.min(hi, x)),
  R_GAS_KCAL: 0.00198720425864083,
  Math, Number, Array, console,
};
vm.createContext(ctx);
vm.runInContext(meanArrCode + "\n" + statsCode + `
  const backboneA = [null, null, null];
  const fullAtomB = [-10.4, -10.6, -10.5];
  if (_finiteNums(backboneA).length !== 0) throw new Error("backboneA should have 0 finite nums");
  if (_finiteNums([null, "", undefined, false, true, NaN, Infinity, -10.0]).length !== 1) {
    throw new Error("_finiteNums failed to reject null/empty/bool/NaN/Inf");
  }
  if (welchTTestPVal(backboneA, fullAtomB) !== null) throw new Error("welchTTestPVal coerced null -> 0");
  if (hedgesG(backboneA, fullAtomB) !== null) throw new Error("hedgesG coerced null -> 0");
  if (welchTTestPVal([null, null], [null, null]) !== null) throw new Error("welchTTestPVal([null,null]) != null");
  if (isZeroVariancePair([null, null], [-10.0, -10.0]) !== false) throw new Error("isZeroVariancePair coerced null -> 0");

  // Mixed array: only finite numbers counted
  const mixed = _finiteNums([-10.0, null, -12.0]);
  if (mixed.length !== 2 || Math.abs(meanArr(mixed) - (-11.0)) > 1e-9) {
    throw new Error("mixed finite mean wrong: " + JSON.stringify(mixed));
  }

  // Real finite comparison still works
  const pReal = welchTTestPVal([-10.4, -10.6, -10.5], [-6.1, -6.3, -6.2]);
  const gReal = hedgesG([-10.4, -10.6, -10.5], [-6.1, -6.3, -6.2]);
  if (!(pReal !== null && pReal < 0.001 && gReal !== null && gReal > 5.0)) {
    throw new Error("valid finite Welch/Hedges broken: p=" + pReal + " g=" + gReal);
  }
  console.log("R20-1 JS OK");
`, ctx);
"""
    res = subprocess.run(["node", "-e", js_script], cwd=str(ROOT), capture_output=True, text=True, check=True)
    assert "R20-1 JS OK" in res.stdout
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    assert "const dgAFinite = _finiteNums(subA.map(r=>r.dG_uni_kcal))" in html
    assert "ENERGY N/A (Backbone-Only / Unscorable ΔG)" in html
    print("  [PASS] R20-1: Tab 3 _finiteNums / _cleanFiniteStats / renderEnsembleDiffResults reject null/NaN coercion")


def test_r20_2_tier2_inference_null_and_nan_guards():
    with tempfile.TemporaryDirectory() as td:
        bundle_path = os.path.join(td, "bundle.pkl")
        bundle = {
            "backbone": "physics_ridge_only",
            "physics_cols": ["dG_uni_kcal", "UIS", "wBSA_A2", "SB", "HB", "HP", "NIS"],
            "mu": np.zeros(7),
            "sd": np.ones(7),
            "ym": -1.5,
            "w_r": np.array([0.1, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0]),
        }
        with open(bundle_path, "wb") as f:
            pickle.dump(bundle, f)

        records = [
            # Backbone-only trace with dG_uni_kcal=None -> must be skipped
            {
                "complex_id": "ca_only",
                "chain_pair": "A-B",
                "modality": "PROTEIN-PROTEIN",
                "dG_uni_kcal": None,
                "incomplete_atoms_warning": "BACKBONE_ONLY_TRACE (prot=1.0 at/res)",
                "energy_status": "BACKBONE_ONLY_TRACE",
                "UIS": 0.72,
                "wBSA_A2": 0.0,
            },
            # Non-finite dG_uni_kcal -> must be skipped
            {
                "complex_id": "nan_dg",
                "chain_pair": "A-B",
                "modality": "PROTEIN-PROTEIN",
                "dG_uni_kcal": float("nan"),
                "UIS": 0.70,
            },
            # Valid dG_uni_kcal with NaN auxiliary feature -> sanitized to 0.0, finite Kd
            {
                "complex_id": "nan_uis",
                "chain_pair": "A-B",
                "modality": "PROTEIN-PROTEIN",
                "dG_uni_kcal": -8.5,
                "UIS": float("nan"),
                "wBSA_A2": 1200.0,
                "salt_bridges": 2,
                "h_bonds": 4,
                "hydrophobic_contacts": 10,
                "nis_total": 0.5,
            },
        ]
        out = run_tier2_inference_on_records(records, {}, bundle_path)
        assert len(out) == 1, f"Expected only 1 valid Tier-2 record, got {out}"
        row = out[0]
        assert row["complex_id"] == "nan_uis"
        assert math.isfinite(row["dG_v2_tier2_kcal"]), f"Non-finite dG_v2: {row}"
        assert math.isfinite(row["Kd_v2_tier2_nM"]) and row["Kd_v2_tier2_nM"] < 1e9, f"Overflow Kd: {row}"
    print("  [PASS] R20-2: tier2_inference skips None/BACKBONE_ONLY_TRACE dG and sanitizes NaN/Inf features")


def test_r20_3_negative_res_and_insertion_code_rewiring_parity():
    with tempfile.TemporaryDirectory() as td:
        recs_a = [
            {
                "complex_id": "m1",
                "UIS": 0.85,
                "dG_uni_kcal": -10.5,
                "contacts": [
                    {"res_a": "A:ALA-5", "res_b": "B:GLY10", "min_dist_A": 3.1, "weight_w": 0.9},
                    {"res_a": "A:GLY5", "res_b": "B:GLY10", "min_dist_A": 3.4, "weight_w": 0.9},
                    {"res_a": "A:TRP100A", "res_b": "B:ASP50", "min_dist_A": 2.9, "weight_w": 0.9},
                    {"res_a": "A:TYR100", "res_b": "B:ASP50", "min_dist_A": 3.0, "weight_w": 0.9},
                ],
            }
        ]
        recs_b = [
            {
                "complex_id": "m1",
                "UIS": 0.82,
                "dG_uni_kcal": -9.8,
                "contacts": [
                    {"res_a": "A:ALA-5", "res_b": "B:GLY10", "min_dist_A": 3.2, "weight_w": 0.9},
                    {"res_a": "A:ALA100A", "res_b": "B:ASP50", "min_dist_A": 3.0, "weight_w": 0.9},
                    {"res_a": "A:TYR100", "res_b": "B:ASP50", "min_dist_A": 3.1, "weight_w": 0.9},
                ],
            }
        ]
        v1.run_cli_ensemble_diff(recs_a, recs_b, td, 298.15)
        with open(os.path.join(td, "diff_contact_rewiring.csv"), newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        by_pair = {r["contact_pair"]: r["status"] for r in rows}
        # Negative -5 and positive 5 must remain distinct (A:GLY5 is LOST, A:ALA-5 is PERSISTENT)
        assert by_pair.get("A:ALA-5 <-> B:GLY10") == "PERSISTENT", f"Unexpected rows: {rows}"
        assert by_pair.get("A:GLY5 <-> B:GLY10") == "LOST", f"A:GLY5 collided with A:ALA-5: {rows}"
        # Insertion-code mutation A:TRP100A -> A:ALA100A must be matched as PERSISTENT (not LOST + GAINED)
        assert by_pair.get("A:TRP100A <-> B:ASP50 [B: A:ALA100A <-> B:ASP50]") == "PERSISTENT", f"Insertion-code split: {rows}"
        # Base residue 100 must remain distinct from 100A
        assert by_pair.get("A:TYR100 <-> B:ASP50") == "PERSISTENT", f"100 collided with 100A: {rows}"

    # Verify JS _normResKeyJS matches identical logic
    js_script = r"""
const fs = require("fs");
const html = fs.readFileSync("index.html", "utf8");
const m = html.match(/const _normResKeyJS = [\s\S]*?return `\$\{cid\}:\$\{m \? m\[1\] : fallbackSeq\}`;\s*\};/);
if (!m) throw new Error("_normResKeyJS not found in index.html");
const fn = new Function(m[0] + "; return _normResKeyJS;")(); const _normResKeyJS = fn;
const cases = [
  ["A:ALA-5", -5, "A:-5"],
  ["A:GLY5", 5, "A:5"],
  ["A:TRP100A", 100, "A:100A"],
  ["A:ALA100A", 100, "A:100A"],
  ["A:TYR100", 100, "A:100"],
];
for (const [inp, fb, exp] of cases) {
  const got = _normResKeyJS(inp, fb);
  if (got !== exp) throw new Error(`_normResKeyJS(${inp}) = ${got}, expected ${exp}`);
}
console.log("R20-3 JS OK");
"""
    res = subprocess.run(["node", "-e", js_script], cwd=str(ROOT), capture_output=True, text=True, check=True)
    assert "R20-3 JS OK" in res.stdout
    print("  [PASS] R20-3: Python & JS contact rewiring preserve negative residue numbers and insertion codes")


def test_r20_4_tab3_innerhtml_xss_escaped():
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    assert "<code>${escapeHtml(x.pair)}</code> [${escapeHtml(x.tA)}]" in html
    assert "<code>${escapeHtml(x.pair)}</code> [${escapeHtml(x.tB)}]" in html
    assert "<td><strong>${escapeHtml(rw.pair)}</strong></td>" in html
    assert "<td>${escapeHtml(rw.tA)} → ${escapeHtml(rw.tB)}</td>" in html
    assert "<code>${x.pair}</code>" not in html
    assert "<td><strong>${rw.pair}</strong></td>" not in html
    print("  [PASS] R20-4: Tab 3 conclusion box and rewiring table escape rw.pair / x.pair / channel tags")


if __name__ == "__main__":
    test_r20_1_js_tab3_null_dg_handling()
    test_r20_2_tier2_inference_null_and_nan_guards()
    test_r20_3_negative_res_and_insertion_code_rewiring_parity()
    test_r20_4_tab3_innerhtml_xss_escaped()
    print("\n=== ALL ROUND 20 (v2.1.14) FORENSIC REGRESSION CHECKS PASSED ===")
