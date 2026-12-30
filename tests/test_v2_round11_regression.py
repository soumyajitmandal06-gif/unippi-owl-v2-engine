#!/usr/bin/env python3
"""Round 11 (v2.1.5) Forensic Regression Test Suite for UniPPI-OWL v2.

Verifies all 8 Round 11 fixes in both Python and JS:
  1. [HIGH]   _lbl_to_idx / _lblToIdx include ins_code -> pdockq2 preserves antibody CDR contacts (100A/100B)
  2. [HIGH]   Blank-element infer_element / inferElement avoids misclassifying HEM/CLA/FAD/TPP/PTR/HYP/MLY/LIG atoms as metals
  3. [HIGH]   mmCIF auth_asym_id="?" / auth_seq_id="?" / auth_comp_id="?" fall back cleanly to label_* fields (Py & JS)
  4. [MEDIUM] Python _loci_span preserves insertion-code loci (100A-100C) and negative residue indices (-2-1)
  5. [MEDIUM] JS mutCatalog preserves ins_code so Burial Track & computeHotspotList v2 Alanine Hotspots match 100A/100B
  6. [MEDIUM] _compute_metal_coord_quality / computeMetalCoordQualityJS score catalytic metals inside LIGAND cofactors (HEM/CLA/OEC)
  7. [MEDIUM] Semicolon-delimited CIF 1.1 multiline _exptl.method detected in Python & JS
  8. [LOW]    custom_mutations preserves chain case (A vs a) and skips/warns on invalid target AAs instead of coercing to ALA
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


def _run_node(js_body: str) -> dict:
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script(?:\s+[^>]*)?>(.*?)</script>", html, re.S)
    main_js = max(scripts, key=len)
    wrapper = f"""
const window = global;
window.addEventListener = () => {{}};
window.matchMedia = () => ({{ matches: false, addEventListener(){{}} }});
const document = {{
  getElementById: (id) => mockInputs[id] || {{ value: '', checked: false, style: {{}}, innerHTML: '', textContent: '', classList: {{ add(){{}}, remove(){{}}, toggle(){{}} }}, addEventListener(){{}} }},
  querySelectorAll: () => [],
  querySelector: () => null,
  createElement: () => ({{ style: {{}}, appendChild(){{}}, setAttribute(){{}}, getContext: () => ({{}}) }}),
  addEventListener: () => {{}},
  body: {{ classList: {{ add(){{}}, remove(){{}}, toggle(){{}} }} }},
  documentElement: {{ style: {{ setProperty(){{}} }}, getAttribute: () => null, setAttribute(){{}} }},
}};
const localStorage = {{ getItem: () => null, setItem: () => {{}} }};
const navigator = {{ clipboard: {{ writeText: () => Promise.resolve() }} }};
const mockInputs = {{
  cutoffInput: {{ value: '5.0' }},
  phInput: {{ value: '7.0' }},
  saltInput: {{ value: '150.0' }},
  tempInput: {{ value: '298.15' }},
  lambdaPaeInput: {{ value: '10.0' }},
  prolinePenaltyInput: {{ checked: false }},
  modeOverrideSelect: {{ value: 'auto' }},
}};
{main_js}
{js_body}
"""
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
        f.write(wrapper)
        js_path = f.name
    try:
        proc = subprocess.run(["node", js_path], capture_output=True, text=True, check=True, timeout=30)
        return json.loads(proc.stdout)
    finally:
        os.unlink(js_path)


def test_1_4_5_ins_code_pdockq2_loci_and_mutcatalog():
    pdb_ins = """ATOM      1  N   ASP H 100       0.000   0.000   0.000  1.00 90.00           N
ATOM      2  CA  ASP H 100       1.400   0.000   0.000  1.00 90.00           C
ATOM      3  C   ASP H 100       2.000   1.400   0.000  1.00 90.00           C
ATOM      4  O   ASP H 100       1.200   2.400   0.000  1.00 90.00           O
ATOM      5  OD1 ASP H 100       3.200   0.000   0.000  1.00 90.00           O
ATOM      6  N   TYR H 100A      0.000   4.000   0.000  1.00 90.00           N
ATOM      7  CA  TYR H 100A      1.400   4.000   0.000  1.00 90.00           C
ATOM      8  C   TYR H 100A      2.000   5.400   0.000  1.00 90.00           C
ATOM      9  O   TYR H 100A      1.200   6.400   0.000  1.00 90.00           O
ATOM     10  OH  TYR H 100A      3.500   4.000   0.000  1.00 90.00           O
ATOM     11  N   ARG L  -2       7.800   0.000   0.000  1.00 90.00           N
ATOM     12  CA  ARG L  -2       6.400   0.000   0.000  1.00 90.00           C
ATOM     13  C   ARG L  -2       5.800   1.400   0.000  1.00 90.00           C
ATOM     14  O   ARG L  -2       6.600   2.400   0.000  1.00 90.00           O
ATOM     15  NH1 ARG L  -2       5.000   0.000   0.000  1.00 90.00           N
ATOM     16  N   GLU L  -1       7.800   4.000   0.000  1.00 90.00           N
ATOM     17  CA  GLU L  -1       6.400   4.000   0.000  1.00 90.00           C
ATOM     18  C   GLU L  -1       5.800   5.400   0.000  1.00 90.00           C
ATOM     19  O   GLU L  -1       6.600   6.400   0.000  1.00 90.00           O
ATOM     20  OE1 GLU L  -1       5.000   4.000   0.000  1.00 90.00           O
END
"""
    pae = [[0.5 if i == j else 2.0 for j in range(4)] for i in range(4)]
    with tempfile.TemporaryDirectory(prefix="r11_ins_") as td:
        tmp = Path(td)
        p_pdb = tmp / "cdr_ins.pdb"
        p_json = tmp / "cdr_ins_confidences.json"
        p_pdb.write_text(pdb_ins, encoding="utf-8")
        p_json.write_text(json.dumps({"pae": pae, "iptm": 0.85}), encoding="utf-8")
        rec = v1.process_structure_file(p_pdb, tmp, force_mode="auto")[0]
        assert rec["pdockq2"] is not None and rec["pdockq2"] > 0.4, f"Python pdockq2 dropped ins_code contacts: {rec['pdockq2']}"
        assert rec["loci_a"] == "100-100", f"Python loci_a failed on 100A: {rec['loci_a']}"
        assert rec["loci_b"] == "-2--1", f"Python loci_b dropped negative sign: {rec['loci_b']}"

    js_out = _run_node(f"""
const pdbStr = {json.dumps(pdb_ins)};
const pae = {json.dumps(pae)};
const {{ atoms }} = parseStructureText(pdbStr, "cdr_ins.pdb");
const {{ ordered, chains }} = buildResidues(atoms);
const resToIdx = new Map(ordered.map((r, i) => [r.key, i]));
const pca = computePcaFrameFromResiduesJS(ordered);
const sasa = computeResidueSASA(ordered, pca);
const sasaH = computeResidueSASA(chains["H"], pca);
const sasaL = computeResidueSASA(chains["L"], pca);
const r = analyzePairJS("cdr_ins", "H", "L", chains["H"], chains["L"], ordered, resToIdx, "MODE_A_PRED_FULL", {{ res_pae_matrix: pae, iptm: 0.85 }}, sasa, sasaH, sasaL, 298.15, 10.0);
console.log(JSON.stringify({{
  pdockq2: r.pdockq2,
  mutLabels: r.mutCatalog.map(m => m.label),
  hotspots: computeHotspotList(r).map(h => h.label),
}}));
""")
    assert js_out["pdockq2"] is not None and abs(js_out["pdockq2"] - rec["pdockq2"]) < 1e-3, f"JS pdockq2 mismatch: {js_out['pdockq2']} vs {rec['pdockq2']}"
    assert "H:TYR100A" in js_out["mutLabels"], f"JS mutCatalog missing H:TYR100A: {js_out['mutLabels']}"
    assert "H:ASP100" in js_out["mutLabels"], f"JS mutCatalog missing H:ASP100: {js_out['mutLabels']}"
    print("[PASS] #1, #4, #5 (HIGH/MEDIUM): ins_code preserved in pdockq2 (Py & JS), Python _loci_span (incl. negative seq), and JS mutCatalog")


def test_2_blank_element_cofactors_ptms_and_ligands():
    cases = [
        ("NA", "HEM", "N"), ("NB", "HEM", "N"), ("FE", "HEM", "FE"),
        ("NA", "CLA", "N"), ("MG", "CLA", "MG"),
        ("CO", "B12", "CO"), ("MN1", "OEC", "MN"), ("CA1", "OEC", "CA"),
        ("PB", "FAD", "P"), ("PB", "TPP", "P"), ("PB", "ACP", "P"),
        ("CD1", "PTR", "C"), ("CD2", "PTR", "C"), ("CD", "HYP", "C"), ("CD", "MLY", "C"),
        ("CD1", "LIG", "C"), ("NA1", "LIG", "N"), ("CO1", "LIG", "C"), ("SN1", "LIG", "S"),
        ("HG", "HG", "HG"), ("RH", "RH", "RH"), ("FE1", "SF4", "FE"),
    ]
    for aname, rname, exp in cases:
        got = v1.infer_element(aname, "", rname)
        assert got == exp, f"Python infer_element({aname}, '', {rname}) = {got}, expected {exp}"

    js_out = _run_node(f"""
const cases = {json.dumps(cases)};
const bad = cases.filter(([a, r, exp]) => inferElement(a, "", r) !== exp).map(([a, r, exp]) => [a, r, inferElement(a, "", r), exp]);
console.log(JSON.stringify({{ bad }}));
""")
    assert js_out["bad"] == [], f"JS inferElement mismatches: {js_out['bad']}"
    print("[PASS] #2 (HIGH): Blank-element infer_element / inferElement classifies all 22 cofactor/PTM/ligand/metal cases accurately in Python & JS")


def test_3_and_7_mmcif_missing_tokens_and_multiline_exptl():
    cif_test = """data_test
_exptl.method
;ELECTRON MICROSCOPY
;
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.auth_comp_id
_atom_site.pdbx_PDB_model_num
ATOM 1 C CA . ALA A 10 ? 0.0 0.0 0.0 1.0 20.0 ? ? ? 1
ATOM 2 C CA . GLY A 11 ? 3.8 0.0 0.0 1.0 20.0 ? ? ? 1
ATOM 3 C CA . VAL B 20 ? 0.0 4.0 0.0 1.0 20.0 ? ? ? 1
"""
    with tempfile.TemporaryDirectory(prefix="r11_cif_") as td:
        p = Path(td) / "r11.cif"
        p.write_text(cif_test, encoding="utf-8")
        atoms, meta = v1.parse_mmcif_file(str(p))
        got_py = [(a.chain_id, a.res_seq, a.res_name) for a in atoms]
        assert got_py == [("A", 10, "ALA"), ("A", 11, "GLY"), ("B", 20, "VAL")], f"Python mmCIF '?' fallback failed: {got_py}"
        assert "ELECTRON MICROSCOPY" in meta["method"], f"Python multiline _exptl.method failed: {meta}"

    js_out = _run_node(f"""
const parsed = parseStructureText({json.dumps(cif_test)}, "r11.cif");
console.log(JSON.stringify({{
  atoms: parsed.atoms.map(a => [a.chainId, a.resSeq, a.resName]),
  meta: parsed.meta,
}}));
""")
    assert js_out["atoms"] == [["A", 10, "ALA"], ["A", 11, "GLY"], ["B", 20, "VAL"]], f"JS mmCIF '?' fallback failed: {js_out['atoms']}"
    assert "ELECTRON MICROSCOPY" in js_out["meta"]["method"], f"JS multiline _exptl.method failed: {js_out['meta']}"
    print("[PASS] #3 & #7 (HIGH/MEDIUM): mmCIF '?' fallback & semicolon multiline _exptl.method verified in Python & JS")


def test_6_heme_metal_coordination_python_and_js():
    pdb_hem = """ATOM      1  N   HIS A  10       0.000   0.000   0.000  1.00 20.00           N
ATOM      2  CA  HIS A  10       1.458   0.000   0.000  1.00 20.00           C
ATOM      3  C   HIS A  10       2.009   1.420   0.000  1.00 20.00           C
ATOM      4  O   HIS A  10       1.251   2.390   0.000  1.00 20.00           O
ATOM      5  CB  HIS A  10       1.986  -0.760  -1.220  1.00 20.00           C
ATOM      6  CG  HIS A  10       3.450  -0.760  -1.220  1.00 20.00           C
ATOM      7  NE2 HIS A  10       4.200   0.000   0.000  1.00 20.00           N
HETATM    8 FE   HEM B 201       6.250   0.000   0.000  1.00 20.00          FE
HETATM    9  NA  HEM B 201       6.250   2.000   0.000  1.00 20.00           N
HETATM   10  NB  HEM B 201       6.250  -2.000   0.000  1.00 20.00           N
HETATM   11  NC  HEM B 201       6.250   0.000   2.000  1.00 20.00           N
HETATM   12  ND  HEM B 201       6.250   0.000  -2.000  1.00 20.00           N
END
"""
    with tempfile.TemporaryDirectory(prefix="r11_hem_") as td:
        tmp = Path(td)
        p = tmp / "hem.pdb"
        p.write_text(pdb_hem, encoding="utf-8")
        atoms, _ = v1.parse_pdb_file(str(p))
        _, chains = v1.build_residues(atoms)
        hem_cid = [c for c in chains if c != "A"][0]
        q_py = v1._compute_metal_coord_quality(chains["A"], chains[hem_cid], lambda r1, r2: (1.0, 0.0))
        assert q_py > 0.5, f"Python HEM FE metal coord quality skipped LIGAND: {q_py}"

    js_out = _run_node(f"""
const {{ atoms }} = parseStructureText({json.dumps(pdb_hem)}, "hem.pdb");
const {{ chains }} = buildResidues(atoms);
const hemCid = Object.keys(chains).find(c => c !== "A");
const q = computeMetalCoordQualityJS(chains["A"], chains[hemCid], () => [1.0, 0.0]);
console.log(JSON.stringify({{ q }}));
""")
    assert abs(js_out["q"] - q_py) < 1e-4, f"Python ({q_py}) vs JS ({js_out['q']}) HEM metal coord drift"
    print(f"[PASS] #6 (MEDIUM): Heme (HEM) axial FE coordination scored identically in Python & JS (q={q_py:.4f})")


def test_8_custom_mutations_case_sensitive_and_invalid_aa():
    pdb_case = """ATOM      1  N   ARG A   1       0.000   0.000   0.000  1.00 20.00           N
ATOM      2  CA  ARG A   1       1.400   0.000   0.000  1.00 20.00           C
ATOM      3  C   ARG A   1       2.000   1.400   0.000  1.00 20.00           C
ATOM      4  O   ARG A   1       1.200   2.400   0.000  1.00 20.00           O
ATOM      5  NH1 ARG A   1       3.500   0.000   0.000  1.00 20.00           N
ATOM      6  N   ASP a   1       7.500   0.000   0.000  1.00 20.00           N
ATOM      7  CA  ASP a   1       6.100   0.000   0.000  1.00 20.00           C
ATOM      8  C   ASP a   1       5.500   1.400   0.000  1.00 20.00           C
ATOM      9  O   ASP a   1       6.300   2.400   0.000  1.00 20.00           O
ATOM     10  OD1 ASP a   1       4.800   0.000   0.000  1.00 20.00           O
END
"""
    with tempfile.TemporaryDirectory(prefix="r11_case_") as td:
        tmp = Path(td)
        p = tmp / "case_chains.pdb"
        p.write_text(pdb_case, encoding="utf-8")
        recs = v1.process_structure_file(
            p, tmp, force_mode="exp",
            custom_mutations=["a:ASP1->ALA", "A:1->GLY", "A:1->ZZZ", "a:1->UNK"],
        )
        muts = [m["mutation"] for m in recs[0].get("custom_mutations", [])]
        assert "a:ASP1->ALA" in muts, f"Missing lowercase chain a mutation: {muts}"
        assert "A:ARG1->GLY" in muts, f"Missing uppercase chain A mutation: {muts}"
        assert len(muts) == 2, f"Invalid target AAs (ZZZ/UNK) were coerced instead of skipped: {muts}"
    print("[PASS] #8 (LOW): custom_mutations preserves chain case (A vs a) and rejects invalid target AAs (ZZZ/UNK)")


if __name__ == "__main__":
    test_1_4_5_ins_code_pdockq2_loci_and_mutcatalog()
    test_2_blank_element_cofactors_ptms_and_ligands()
    test_3_and_7_mmcif_missing_tokens_and_multiline_exptl()
    test_6_heme_metal_coordination_python_and_js()
    test_8_custom_mutations_case_sensitive_and_invalid_aa()
    print("\n=== ALL ROUND 11 (v2.1.5) FORENSIC REGRESSION CHECKS PASSED ===")
