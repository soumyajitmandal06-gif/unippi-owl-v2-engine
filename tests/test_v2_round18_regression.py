#!/usr/bin/env python3
"""
UniPPI-OWL v2.1.12 — Round 18 Forensic Regression Suite
Covers all 4 confirmed Round 18 defects:
  #1 (MEDIUM): Neutron crystallography Deuterium (D) & Tritium (T) filtered alongside H in Python & JS (PDB + mmCIF)
  #2 (MEDIUM): audit_ternary_glue_cooperativity skips ternary bridges with None/NaN ternary or binary partner dG (no 0.0 fabrication)
  #3 (MEDIUM): Tab 5 validateSmilesSyntaxJS rejects leading branch (C)C, dot-adjacent branches C(.)C/C(.C)C/C(C.)C,
               branch self-loops C1(C)1/[C]1(=O)1, and conflicting ring bond orders C=1CC#1 while accepting valid SMILES
  #4 (LOW):    index.html loadSampleLigand1M17 escapes lastErr via escapeHtml(lastErr) in qList.innerHTML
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

import unippi_v1_core as core
from v2_modules import biophysics_v2 as bv2


def extract_js_engine(html_path: Path) -> str:
    html = html_path.read_text(encoding="utf-8")
    scripts = re.findall(r"<script>([\s\S]*?)</script>", html)
    assert scripts, "No inline <script> found in index.html"
    js = scripts[-1]
    cut = js.find('window.addEventListener("DOMContentLoaded"')
    if cut != -1:
        js = js[:cut]
    return js


def test_1_deuterium_tritium_filter():
    pdb_text = (
        "EXPDTA    NEUTRON DIFFRACTION\n"
        "ATOM      1  N   ARG A   1       0.000   0.000   0.000  1.00 80.00           N\n"
        "ATOM      2  D   ARG A   1       0.500   0.000   0.000  1.00 80.00           D\n"
        "ATOM      3  T   ARG A   1       0.600   0.500   0.000  1.00 80.00           T\n"
        "ATOM      4  CA  ARG A   1       1.500   0.000   0.000  1.00 80.00           C\n"
        "ATOM      5  C   ARG A   1       2.000   1.400   0.000  1.00 80.00           C\n"
        "ATOM      6  O   ARG A   1       2.000   2.600   0.000  1.00 80.00           O\n"
        "ATOM      7  N   GLU B   1       6.500   0.000   0.000  1.00 80.00           N\n"
    )
    cif_text = """data_neutron
_exptl.method 'NEUTRON DIFFRACTION'
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ARG A 1 0.0 0.0 0.0 1.0 80.0 1 A 1
ATOM 2 D D1 . ARG A 1 0.5 0.0 0.0 1.0 80.0 1 A 1
ATOM 3 T T1 . ARG A 1 0.6 0.5 0.0 1.0 80.0 1 A 1
ATOM 4 C CA . ARG A 1 1.5 0.0 0.0 1.0 80.0 1 A 1
ATOM 5 O O . ARG A 1 2.0 2.6 0.0 1.0 80.0 1 A 1
ATOM 6 N N . GLU B 1 6.5 0.0 0.0 1.0 80.0 1 B 1
"""
    with tempfile.TemporaryDirectory() as td:
        p_pdb = Path(td) / "neutron.pdb"
        p_cif = Path(td) / "neutron.cif"
        p_pdb.write_text(pdb_text, encoding="utf-8")
        p_cif.write_text(cif_text, encoding="utf-8")
        py_pdb, _ = core.parse_structure_file(str(p_pdb))
        py_cif, _ = core.parse_structure_file(str(p_cif))
        assert len(py_pdb) == 5, f"Python PDB kept D/T: {[a.element for a in py_pdb]}"
        assert len(py_cif) == 4, f"Python mmCIF kept D/T: {[a.element for a in py_cif]}"
        assert all(a.element not in ("H", "D", "T") for a in py_pdb + py_cif)

    js_code = (
        "const window = {}; const document = { getElementById: () => null, querySelector: () => null, querySelectorAll: () => [], addEventListener: () => {} };\n"
        + extract_js_engine(ROOT / "index.html")
        + f"""
const pdbAtoms = parseStructureText({json.dumps(pdb_text)}, "neutron.pdb").atoms;
const cifAtoms = parseStructureText({json.dumps(cif_text)}, "neutron.cif").atoms;
console.log(JSON.stringify({{ pdb: pdbAtoms.map(a => a.element), cif: cifAtoms.map(a => a.element) }}));
"""
    )
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
        tf.write(js_code)
        js_path = tf.name
    try:
        out = json.loads(subprocess.check_output(["node", js_path], text=True))
    finally:
        os.unlink(js_path)
    assert len(out["pdb"]) == 5, f"JS PDB kept D/T: {out['pdb']}"
    assert len(out["cif"]) == 4, f"JS mmCIF kept D/T: {out['cif']}"
    print("[PASS] #1 (MEDIUM): Deuterium (D) & Tritium (T) filtered alongside H in Python & JS (PDB + mmCIF)")


def test_2_ternary_glue_none_nan_guard():
    # Case A: Ternary bridge has dG_uni_kcal=None (backbone-only) -> must NOT fabricate 0.0 kcal/mol
    recs_none_tern = [
        {"complex_id": "c1", "chain_pair": "A+B-L", "dG_uni_kcal": None, "h_bonds": 2, "contacts": []},
        {"complex_id": "c1", "chain_pair": "A-L", "dG_uni_kcal": -4.0, "h_bonds": 1, "contacts": []},
        {"complex_id": "c1", "chain_pair": "B-L", "dG_uni_kcal": -3.0, "h_bonds": 1, "contacts": []},
    ]
    assert bv2.audit_ternary_glue_cooperativity(recs_none_tern) == [], "Ternary None dG should be skipped"

    # Case B: Ternary bridge has dG_uni_kcal=NaN
    recs_nan_tern = [
        {"complex_id": "c1", "chain_pair": "A+B-L", "dG_uni_kcal": float("nan"), "h_bonds": 2, "contacts": []},
        {"complex_id": "c1", "chain_pair": "A-L", "dG_uni_kcal": -4.0, "h_bonds": 1, "contacts": []},
        {"complex_id": "c1", "chain_pair": "B-L", "dG_uni_kcal": -3.0, "h_bonds": 1, "contacts": []},
    ]
    assert bv2.audit_ternary_glue_cooperativity(recs_nan_tern) == [], "Ternary NaN dG should be skipped"

    # Case C: Present binary partner has dG_uni_kcal=None -> must NOT falsely declare glue_driven=True
    recs_none_bin = [
        {"complex_id": "c1", "chain_pair": "A+B-L", "dG_uni_kcal": -8.0, "h_bonds": 2, "contacts": []},
        {"complex_id": "c1", "chain_pair": "A-L", "dG_uni_kcal": None, "h_bonds": 1, "contacts": []},
        {"complex_id": "c1", "chain_pair": "B-L", "dG_uni_kcal": -3.0, "h_bonds": 1, "contacts": []},
    ]
    assert bv2.audit_ternary_glue_cooperativity(recs_none_bin) == [], "Unknown binary partner dG should be skipped"

    # Case D: Valid finite ternary + binary partners still works
    recs_valid = [
        {"complex_id": "c1", "chain_pair": "A+B-L", "dG_uni_kcal": -7.8, "h_bonds": 3, "contacts": []},
        {"complex_id": "c1", "chain_pair": "A-L", "dG_uni_kcal": -3.1, "h_bonds": 1, "contacts": []},
        {"complex_id": "c1", "chain_pair": "B-L", "dG_uni_kcal": -4.8, "h_bonds": 1, "contacts": []},
    ]
    res = bv2.audit_ternary_glue_cooperativity(recs_valid)
    assert len(res) == 1 and res[0]["glue_driven"] is True and res[0]["glue_bridge_gain_kcal"] == -3.0
    print("[PASS] #2 (MEDIUM): audit_ternary_glue_cooperativity rejects None/NaN ternary & binary partner dG cleanly")


def test_3_smiles_validator_hardening():
    js_code = (
        "const window = {}; const document = { getElementById: () => null, querySelector: () => null, querySelectorAll: () => [], addEventListener: () => {} };\n"
        + extract_js_engine(ROOT / "index.html")
        + r"""
const invalidCases = ["(C)C", "C(.)C", "C(.C)C", "C(C.)C", "C1(C)1", "[C]1(=O)1", "C=1CC#1", "C%10(C)%10", "C=1CC-1"];
const validCases = ["c1ccccc1", "C1CCCCC1", "c1ccccc1-c1ccccc1", "C%10CCCCCCCCCCC%10", "C12C3C4C1C5C4C3C25", "C(=C)", "C=1CCC=1", "C=1CCC1", "F/C=C/F", "CCN.Cl", "C0CCCCC0"];
const badPass = invalidCases.filter(s => validateSmilesSyntaxJS(s) === "");
const goodFail = validCases.filter(s => validateSmilesSyntaxJS(s) !== "").map(s => [s, validateSmilesSyntaxJS(s)]);
console.log(JSON.stringify({ badPass, goodFail }));
"""
    )
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
        tf.write(js_code)
        js_path = tf.name
    try:
        out = json.loads(subprocess.check_output(["node", js_path], text=True))
    finally:
        os.unlink(js_path)
    assert not out["badPass"], f"Invalid SMILES accepted: {out['badPass']}"
    assert not out["goodFail"], f"Valid SMILES rejected: {out['goodFail']}"
    print("[PASS] #3 (MEDIUM): Tab 5 validateSmilesSyntaxJS rejects leading branch, dot-branch, branch self-loops & conflicting ring bonds")


def test_4_sample_loader_xss_escape():
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    assert "Could not load 1M17.cif (${escapeHtml(lastErr)})." in html, "Missing escapeHtml(lastErr) in loadSampleLigand1M17"
    assert "Could not load 1M17.cif (${lastErr}). Check internet" not in html, "Unescaped lastErr still present in qList.innerHTML"
    print("[PASS] #4 (LOW): loadSampleLigand1M17 escapes lastErr via escapeHtml() in qList.innerHTML")


if __name__ == "__main__":
    test_1_deuterium_tritium_filter()
    test_2_ternary_glue_none_nan_guard()
    test_3_smiles_validator_hardening()
    test_4_sample_loader_xss_escape()
    print("\n=== ALL ROUND 18 (v2.1.12) FORENSIC REGRESSION CHECKS PASSED ===")
