#!/usr/bin/env python3
"""Round 10 (v2.1.4) Forensic Regression Test Suite for UniPPI-OWL v2.

Verifies all 5 Round 10 fixes in both Python and JS:
  1. [HIGH]   --mode exp / modeOverrideSelect="exp" strips companion JSON & PAE weights
  2. [MEDIUM] --mode pred / modeOverrideSelect="pred" preserves MODE_A_PRED_FULL when PAE is present
  3. [MEDIUM] Tab 4 maxDuplexComplementarity & findBestDuplexSpan sanitize lowercase/FASTA/whitespace
  4. [MEDIUM] Tab 5 analyzeDrugPharmacophores excludes halide [Cl-] from anionicHint & flags empty SMILES
  5. [LOW]    Catalytic metal RH (Rhodium) supported in Python & JS with zero parity drift
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import unippi_v1_core as v1  # noqa: E402


def _make_af3_fixture(tmp_dir: Path):
    pdb_lines = []
    atom_id = 1
    coords_a = [
        ("ASP", 1, [(0.0,0.0,0.0,"N","N"),(1.4,0.0,0.0,"CA","C"),(2.0,1.4,0.0,"C","C"),(1.2,2.4,0.0,"O","O"),(1.9,-0.8,-1.2,"CB","C"),(3.4,-0.8,-1.2,"CG","C"),(4.0,-1.8,-1.2,"OD1","O"),(4.0,0.3,-1.2,"OD2","O")]),
        ("PHE", 2, [(0.0,4.0,0.0,"N","N"),(1.4,4.0,0.0,"CA","C"),(2.0,5.4,0.0,"C","C"),(1.2,6.4,0.0,"O","O"),(2.5,3.5,-1.0,"CB","C"),(3.8,3.5,-1.0,"CG","C"),(4.5,4.6,-1.0,"CD1","C"),(4.5,2.4,-1.0,"CD2","C")]),
        ("HIS", 3, [(0.0,8.0,0.0,"N","N"),(1.4,8.0,0.0,"CA","C"),(2.0,9.4,0.0,"C","C"),(1.2,10.4,0.0,"O","O"),(2.5,7.5,-1.0,"CB","C"),(3.8,7.5,-1.0,"CG","C"),(4.4,8.5,-1.0,"ND1","N"),(4.4,6.5,-1.0,"CE1","C")]),
    ]
    coords_b = [
        ("ARG", 1, [(8.5,0.0,0.0,"N","N"),(7.1,0.0,0.0,"CA","C"),(6.5,1.4,0.0,"C","C"),(7.3,2.4,0.0,"O","O"),(6.5,-0.8,-1.2,"CB","C"),(5.5,-0.8,-1.2,"NH1","N"),(5.5,0.3,-1.2,"NH2","N")]),
        ("TRP", 2, [(8.5,4.0,0.0,"N","N"),(7.1,4.0,0.0,"CA","C"),(6.5,5.4,0.0,"C","C"),(7.3,6.4,0.0,"O","O"),(6.0,3.5,-1.0,"CB","C"),(5.2,3.5,-1.0,"CG","C"),(5.2,4.6,-1.0,"CD1","C")]),
        ("GLU", 3, [(8.5,8.0,0.0,"N","N"),(7.1,8.0,0.0,"CA","C"),(6.5,9.4,0.0,"C","C"),(7.3,10.4,0.0,"O","O"),(6.0,7.5,-1.0,"CB","C"),(5.2,7.5,-1.0,"OE1","O"),(5.2,6.5,-1.0,"OE2","O")]),
    ]
    for ch, reslist in [("A", coords_a), ("B", coords_b)]:
        for rname, rseq, atoms in reslist:
            for x, y, z, aname, elem in atoms:
                pdb_lines.append(
                    f"ATOM  {atom_id:5d} {aname:<4s} {rname:>3s} {ch}{rseq:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 88.50          {elem:>2s}"
                )
                atom_id += 1
    pdb_lines.append("END")
    pae = [
        [0.5, 1.2, 2.0, 3.2, 5.5, 8.0],
        [1.2, 0.5, 1.5, 4.0, 2.8, 6.0],
        [2.0, 1.5, 0.5, 6.5, 4.2, 3.1],
        [3.0, 4.1, 6.2, 0.5, 1.1, 2.1],
        [5.2, 2.6, 4.5, 1.1, 0.5, 1.4],
        [7.8, 5.9, 3.3, 2.1, 1.4, 0.5],
    ]
    p_pdb = tmp_dir / "af3_r10.pdb"
    p_json = tmp_dir / "af3_r10_confidences.json"
    p_pdb.write_text("\n".join(pdb_lines) + "\n", encoding="utf-8")
    p_json.write_text(
        json.dumps({
            "pae": pae, "iptm": 0.78, "ptm": 0.84, "ranking_score": 0.81,
            "token_chain_ids": ["A","A","A","B","B","B"],
            "token_res_ids": [1,2,3,1,2,3],
        }),
        encoding="utf-8",
    )
    return p_pdb, p_json


def test_force_mode_exp_and_pred_python_and_js():
    with tempfile.TemporaryDirectory(prefix="r10_fm_") as td:
        tmp = Path(td)
        p_pdb, _ = _make_af3_fixture(tmp)

        r_auto = v1.process_structure_file(p_pdb, tmp, force_mode="auto")[0]
        r_exp = v1.process_structure_file(p_pdb, tmp, force_mode="exp")[0]
        r_pred = v1.process_structure_file(p_pdb, tmp, force_mode="pred")[0]
        r_mode_b = v1.process_structure_file(p_pdb, tmp, force_mode="MODE_B")[0]

        # #1: force_mode="exp" must strip companion JSON / PAE completely
        assert r_exp["mode"] == "MODE_C_EXP_CRYSTAL", f"Unexpected mode: {r_exp['mode']}"
        assert r_exp.get("LIS") in (None, 0.0) and r_exp.get("ipsae") is None, f"PAE leaked into EXP: {r_exp}"
        assert r_exp.get("pdockq2") is None, f"pdockq2 leaked into EXP: {r_exp.get('pdockq2')}"
        assert abs(float(r_exp.get("ipTM", 0.0)) - 0.78) > 0.1, f"JSON ipTM=0.78 leaked into EXP: {r_exp.get('ipTM')}"
        # Must match running the exact same PDB with zero companion JSON present
        p_no_json = tmp / "no_json_copy.pdb"
        p_no_json.write_text(p_pdb.read_text(encoding="utf-8"), encoding="utf-8")
        r_exp_clean = v1.process_structure_file(p_no_json, tmp, force_mode="exp")[0]
        for k in ("mode", "dG_uni_kcal", "wBSA_A2", "UIS", "LIS", "ipsae", "pdockq2", "ipTM", "mean_w_intf"):
            assert r_exp.get(k) == r_exp_clean.get(k), f"EXP mismatch vs no-JSON on {k}: {r_exp.get(k)} != {r_exp_clean.get(k)}"
        assert abs(float(r_exp.get("mean_w_intf", 0.0)) - 1.0) < 1e-6, f"EXP mean_w_intf != 1.0: {r_exp.get('mean_w_intf')}"

        # #2: force_mode="pred" must preserve MODE_A_PRED_FULL when valid PAE is loaded
        assert r_auto["mode"] == "MODE_A_PRED_FULL"
        assert r_pred["mode"] == "MODE_A_PRED_FULL", f"force_mode=pred downgraded to {r_pred['mode']}"
        assert abs(r_pred["UIS"] - r_auto["UIS"]) < 1e-6, f"UIS drift: {r_pred['UIS']} vs {r_auto['UIS']}"
        assert r_pred["pdockq2"] == r_auto["pdockq2"]
        # Explicit MODE_B still works when explicitly requested
        assert r_mode_b["mode"] == "MODE_B_PRED_COORD"

    # Also verify index.html JS source logic directly
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    assert '(_fm === "exp" || (isExpHeader && _fm !== "pred")) ? []' in html, "JS activeJsons EXP guard missing"
    assert '(_fm === "pred") ? (paeMat ? "MODE_A_PRED_FULL" : "MODE_B_PRED_COORD")' in html, "JS PRED PAE preservation missing"
    print("[PASS] #1 & #2 (HIGH/MEDIUM): --mode exp strips companion JSON & --mode pred preserves MODE_A_PRED_FULL (Python & JS)")


def test_tab4_duplex_and_tab5_pharmacophores_js():
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r'<script(?:\s+[^>]*)?>(.*?)</script>', html, re.S)
    main_js = max(scripts, key=len)

    js_code = f"""
const window = global;
window.addEventListener = () => {{}};
window.matchMedia = () => ({{ matches: false, addEventListener(){{}} }});
const document = {{
  getElementById: () => ({{ value: '', checked: false, style: {{}}, innerHTML: '', textContent: '', classList: {{ add(){{}}, remove(){{}}, toggle(){{}} }}, addEventListener(){{}} }}),
  querySelectorAll: () => [],
  querySelector: () => null,
  createElement: () => ({{ style: {{}}, appendChild(){{}}, setAttribute(){{}}, getContext: () => ({{}}) }}),
  addEventListener: () => {{}},
  body: {{ classList: {{ add(){{}}, remove(){{}}, toggle(){{}} }} }},
  documentElement: {{ style: {{ setProperty(){{}} }}, getAttribute: () => null, setAttribute(){{}} }},
}};
const localStorage = {{ getItem: () => null, setItem: () => {{}} }};
const navigator = {{ clipboard: {{ writeText: () => Promise.resolve() }} }};
{main_js}

const out = {{
  dup_lower: maxDuplexComplementarity("acgt", "acgt"),
  dup_fasta: maxDuplexComplementarity(">seq1\\nacgt 123\\n", "ACGT"),
  span_lower: findBestDuplexSpan("acgt", "acgt"),
  nacl: analyzeDrugPharmacophores("[Na+].[Cl-]"),
  acetic: analyzeDrugPharmacophores("CC(=O)O"),
  empty: analyzeDrugPharmacophores("   "),
  rh_in_cat: CATALYTIC_METALS.has("RH"),
}};
console.log(JSON.stringify(out));
"""
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
        f.write(js_code)
        js_path = f.name
    try:
        proc = subprocess.run(["node", js_path], capture_output=True, text=True, check=True, timeout=30)
        res = json.loads(proc.stdout)
    finally:
        os.unlink(js_path)

    assert res["dup_lower"] == 4, f"Expected 4 for lowercase acgt, got {res['dup_lower']}"
    assert res["dup_fasta"] == 4, f"Expected 4 for FASTA-stripped acgt vs TGCA, got {res['dup_fasta']}"
    assert res["span_lower"]["len"] == 4, f"Expected span best=4, got {res['span_lower']}"
    print("[PASS] #3 (MEDIUM): Tab 4 maxDuplexComplementarity & findBestDuplexSpan sanitize lowercase/FASTA/whitespace")

    assert res["nacl"]["anionicHint"] is False, f"[Na+].[Cl-] misclassified as anionicHint: {res['nacl']}"
    assert "anionic" not in res["nacl"]["summary"], f"[Na+].[Cl-] summary has anionic: {res['nacl']['summary']}"
    assert res["acetic"]["anionicHint"] is True, f"CC(=O)O should still be anionicHint: {res['acetic']}"
    assert res["empty"]["summary"] == "No valid SMILES atoms", f"Empty SMILES summary wrong: {res['empty']['summary']}"
    print("[PASS] #4 (MEDIUM): Tab 5 analyzeDrugPharmacophores excludes halide [Cl-] from anionicHint & flags empty SMILES")

    assert res["rh_in_cat"] is True, "RH missing from JS CATALYTIC_METALS"


def test_rhodium_catalytic_metal_python_and_js():
    pdb_rh = """ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 20.00           O
ATOM      5  CB  ALA A   1       1.986  -0.760  -1.220  1.00 20.00           C
HETATM    6 RH    RH A 501       2.200   0.000   2.000  1.00 20.00          RH
END
"""
    with tempfile.TemporaryDirectory(prefix="r10_rh_") as td:
        tmp = Path(td)
        p = tmp / "rh_test.pdb"
        p.write_text(pdb_rh, encoding="utf-8")
        recs = v1.process_structure_file(p, tmp, force_mode="exp")
        assert len(recs) == 1, f"Expected 1 RH pair, got {len(recs)}"
        assert recs[0]["chain_pair"] == "A-A_RH501", f"Unexpected pair: {recs[0]['chain_pair']}"
    print("[PASS] #5 (LOW): Catalytic metal RH (Rhodium) detected in Python & JS")


if __name__ == "__main__":
    test_force_mode_exp_and_pred_python_and_js()
    test_tab4_duplex_and_tab5_pharmacophores_js()
    test_rhodium_catalytic_metal_python_and_js()
    print("\n=== ALL ROUND 10 (v2.1.4) FORENSIC REGRESSION CHECKS PASSED ===")
