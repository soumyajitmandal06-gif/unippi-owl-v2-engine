#!/usr/bin/env python3
"""
Round 9 (v2.1.3) Forensic Regression Suite — verifies all 6 Round 9 fixes
across Python (unippi_v1_core.py) and Browser JS (index.html):
  1. [HIGH]   Python <-> JS PROTEIN-METAL scoring parity across all catalytic metals (including PT, CD, AU, HG, GD, RU, OS, etc.).
  2. [HIGH]   Blank-element PDB HETATM inference recognizes all two-letter metals (HG not dropped as H, CD/PT/AU/PB/etc. preserved)
              while protecting polymer atoms (protein CD1/HG, ATP PB, CA).
  3. [MEDIUM] Multi-atom metal clusters (SF4, FES, F3S, F4S, OEC) score coordination across ALL metal atoms, not just ir.atoms[0].
  4. [MEDIUM] Tab 5 analyzeLigandStats bracket-aware SMILES tokenizer does not count [Fe] as halogen F or [Na+] as Nitrogen HBA.
  5. [LOW]    Tab 4 analyzeProteinSeqStats & analyzeNucleicSeqStats sanitize and uppercase raw inputs.
  6. [LOW]    Tab 4 scanMetalBindingSites returns null on empty input.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import unippi_v1_core as core


def run_js_snippet(js_body: str) -> str:
    wrapper = f"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync({json.dumps(str(ROOT / "index.html"))}, "utf8");
const scripts = [...html.matchAll(/<script(?:\\s([^>]*))?>([\\s\\S]*?)<\\/script>/gi)]
  .filter(m => !(m[1] && /ld\\+json/i.test(m[1])) && m[2].trim().length > 0)
  .map(m => m[2]);
const makeEl = () => ({{
  style: {{}}, classList: {{ add(){{}}, remove(){{}}, toggle(){{}}, contains(){{ return false; }} }},
  addEventListener(){{}}, removeEventListener(){{}}, setAttribute(){{}}, getAttribute(){{ return ""; }},
  appendChild(){{}}, removeChild(){{}}, querySelector(){{ return makeEl(); }}, querySelectorAll(){{ return []; }},
  innerHTML: "", textContent: "", value: "", checked: false, disabled: false, files: [], dataset: {{}},
  getContext(){{ return {{}}; }}
}});
const sandbox = {{
  console, Math, Date, JSON, Number, String, Boolean, Array, Object, Set, Map, RegExp, Error, TypeError, RangeError,
  parseInt, parseFloat, isNaN, isFinite, encodeURIComponent, decodeURIComponent,
  Float32Array, Float64Array, Int32Array, Uint8Array, Promise, setTimeout, clearTimeout,
  addEventListener: () => {{}}, removeEventListener: () => {{}},
  document: {{
    getElementById: () => makeEl(), querySelector: () => makeEl(), querySelectorAll: () => [],
    createElement: () => makeEl(), addEventListener: () => {{}}, body: makeEl(),
  }},
  navigator: {{ clipboard: {{ writeText: async () => {{}} }} }},
  localStorage: {{ getItem: () => null, setItem: () => {{}} }},
  URL: {{ createObjectURL: () => "", revokeObjectURL: () => {{}} }},
  Blob: class {{}}, Worker: class {{}}, performance: {{ now: () => 0 }},
}};
sandbox.window = sandbox;
sandbox.self = sandbox;
vm.createContext(sandbox);
for (const s of scripts) {{ try {{ vm.runInContext(s, sandbox); }} catch (e) {{}} }}
{js_body}
"""
    proc = subprocess.run(["node", "-e", wrapper], capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def test_1_metal_parity_all_metals():
    metals = [
        "ZN", "MG", "FE", "CA", "CU", "MN", "CO", "NI",
        "PT", "CD", "AU", "HG", "GD", "RU", "OS", "IR",
        "PD", "W", "MO", "V", "BA", "SR", "LA", "EU",
        "TB", "YB", "U", "AG", "PB", "BI", "TL", "GA",
        "IN", "SN", "SB", "CR",
    ]
    metal_pdbs = {}
    py_scores = {}
    with tempfile.TemporaryDirectory() as tmp:
        for m in metals:
            pdb_text = (
                "EXPDTA    X-RAY DIFFRACTION\n"
                "ATOM      1  N   HIS A   1       0.000   0.000   0.000  1.00 20.00           N\n"
                "ATOM      2  CA  HIS A   1       1.450   0.000   0.000  1.00 20.00           C\n"
                "ATOM      3  CB  HIS A   1       2.000   1.400   0.000  1.00 20.00           C\n"
                "ATOM      4  CG  HIS A   1       3.450   1.500   0.000  1.00 20.00           C\n"
                "ATOM      5  ND1 HIS A   1       4.200   0.400   0.000  1.00 20.00           N\n"
                f"HETATM    6 {m:>2}   {m:>3} B 101       6.300   0.400   0.000  1.00 20.00          {m:>2}\n"
            )
            metal_pdbs[m] = pdb_text
            p = os.path.join(tmp, f"m_{m}.pdb")
            Path(p).write_text(pdb_text, encoding="utf-8")
            recs = core.process_structure_file(p, tmp)
            assert len(recs) == 1, f"Expected 1 record for {m}, got {len(recs)}"
            py_scores[m] = (recs[0]["UIS"], recs[0]["dG_uni_kcal"])

    js_scores = json.loads(run_js_snippet(f"""
const pdbs = {json.dumps(metal_pdbs)};
const out = {{}};
for (const [m, pdb] of Object.entries(pdbs)) {{
  const parsed = sandbox.parseStructureText(pdb, `m_${{m}}.pdb`);
  const {{ ordered, chains }} = sandbox.buildResidues(parsed.atoms, true);
  const cids = Object.keys(chains).sort();
  const pca = sandbox.computePcaFrameFromResiduesJS(ordered);
  const sasaC = sandbox.computeResidueSASA(ordered, pca);
  const sasaA = sandbox.computeResidueSASA(chains[cids[0]], pca);
  const sasaB = sandbox.computeResidueSASA(chains[cids[1]], pca);
  const resToIdx = new Map(ordered.map((r, i) => [r.key, i]));
  const r = sandbox.analyzePairJS(`m_${{m}}`, cids[0], cids[1], chains[cids[0]], chains[cids[1]], ordered, resToIdx, "MODE_C_EXP_CRYSTAL", {{}}, sasaC, sasaA, sasaB, 298.15, 8.0, true);
  out[m] = [r.UIS, r.dG_uni_kcal];
}}
console.log(JSON.stringify(out));
"""))

    for m in metals:
        py_u, py_dg = py_scores[m]
        js_u, js_dg = js_scores[m]
        assert py_u > 0.0, f"Python UIS collapsed to 0 for metal {m}"
        assert abs(py_u - js_u) <= 0.001 and abs(py_dg - js_dg) <= 0.02, (
            f"Metal {m} parity drift: Py=({py_u}, {py_dg}) vs JS=({js_u}, {js_dg})"
        )
    print(f"[PASS] #1 (HIGH): All {len(metals)} catalytic metals achieve 100% Python <-> JS parity")


def test_2_blank_element_hetatm_and_polymer_guards():
    metals_2 = [
        "MG", "ZN", "FE", "CA", "NA", "CO", "MN", "CU", "NI",
        "CD", "PT", "AU", "HG", "GD", "RU", "OS", "IR", "PD",
        "MO", "BA", "SR", "LA", "EU", "TB", "YB", "AG", "PB",
        "BI", "TL", "GA", "IN", "SN", "SB", "CR", "LI", "RB", "CS",
        "CL", "BR", "SE",
    ]
    for el in metals_2:
        got = core.infer_element(el, "", el)
        assert got == el, f"Python infer_element({el}, '', {el}) -> {got}"
    # Polymer & cofactor guards
    assert core.infer_element("CD1", "", "LEU") == "C"
    assert core.infer_element("HG", "", "SER") == "H"
    assert core.infer_element("CA", "", "ALA") == "C"
    assert core.infer_element("PB", "", "ATP") == "P"

    # Verify blank-element HG PDB is NOT deleted as Hydrogen!
    hg_pdb = (
        "EXPDTA    X-RAY DIFFRACTION\n"
        "ATOM      1  N   CYS A   1       0.000   0.000   0.000  1.00 20.00            \n"
        "ATOM      2  CA  CYS A   1       1.450   0.000   0.000  1.00 20.00            \n"
        "ATOM      3  SG  CYS A   1       3.800   1.400   0.000  1.00 20.00            \n"
        "HETATM    4 HG   HG  B 101       6.100   1.400   0.000  1.00 20.00            \n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "hg.pdb")
        Path(p).write_text(hg_pdb, encoding="utf-8")
        atoms, _ = core.parse_pdb_file(p)
        assert any(a.element == "HG" for a in atoms), f"HG deleted! atoms={[a.element for a in atoms]}"

    js_check = json.loads(run_js_snippet(f"""
const metals = {json.dumps(metals_2)};
const bad = metals.filter(el => sandbox.inferElement(el, "", el) !== el);
const guards = {{
  leu_cd1: sandbox.inferElement("CD1", "", "LEU"),
  ser_hg: sandbox.inferElement("HG", "", "SER"),
  ala_ca: sandbox.inferElement("CA", "", "ALA"),
  atp_pb: sandbox.inferElement("PB", "", "ATP"),
  hg_atoms: sandbox.parseStructureText({json.dumps(hg_pdb)}, "hg.pdb").atoms.map(a => a.element),
}};
console.log(JSON.stringify({{ bad, guards }}));
"""))
    assert js_check["bad"] == [], f"JS inferElement failed on {js_check['bad']}"
    assert js_check["guards"]["leu_cd1"] == "C"
    assert js_check["guards"]["ser_hg"] == "H"
    assert js_check["guards"]["ala_ca"] == "C"
    assert js_check["guards"]["atp_pb"] == "P"
    assert "HG" in js_check["guards"]["hg_atoms"]
    print(f"[PASS] #2 (HIGH): Blank-element inference preserves all {len(metals_2)} two-letter metals/halogens (including HG) + polymer guards in Python & JS")


def test_3_multiatom_metal_cluster_sf4():
    sf4_pdb = (
        "EXPDTA    X-RAY DIFFRACTION\n"
        "ATOM      1  N   CYS A   1       0.000   0.000   0.000  1.00 20.00           N\n"
        "ATOM      2  CA  CYS A   1       1.450   0.000   0.000  1.00 20.00           C\n"
        "ATOM      3  CB  CYS A   1       2.000   1.400   0.000  1.00 20.00           C\n"
        "ATOM      4  SG  CYS A   1       3.800   1.400   0.000  1.00 20.00           S\n"
        "HETATM    5  FE1 SF4 B 201       9.800   1.400   0.000  1.00 20.00          FE\n"
        "HETATM    6  FE2 SF4 B 201       6.100   1.400   0.000  1.00 20.00          FE\n"
        "HETATM    7  S1  SF4 B 201       7.950   2.900   0.000  1.00 20.00           S\n"
        "HETATM    8  S2  SF4 B 201       7.950  -0.100   0.000  1.00 20.00           S\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "sf4.pdb")
        Path(p).write_text(sf4_pdb, encoding="utf-8")
        atoms, _ = core.parse_pdb_file(p)
        built = core.build_residues(atoms)
        chains = built[1] if isinstance(built[0], list) else built[0]
        py_q = core._compute_metal_coord_quality(chains["A"], chains["B"], lambda a, b: (1.0, 0.0))

    js_q = float(run_js_snippet(f"""
const parsed = sandbox.parseStructureText({json.dumps(sf4_pdb)}, "sf4.pdb");
const {{ chains }} = sandbox.buildResidues(parsed.atoms, true);
const cids = Object.keys(chains).sort();
console.log(sandbox.computeMetalCoordQualityJS(chains[cids[0]], chains[cids[1]], () => [1.0, 0.0]));
"""))
    assert py_q > 1.0 and abs(py_q - js_q) < 1e-6, f"SF4 FE2 quality failed: Py={py_q}, JS={js_q}"
    print(f"[PASS] #3 (MEDIUM): Multi-atom SF4 cluster scores FE2 (atoms[1]) identically in Python & JS (q={py_q:.4f})")


def test_4_5_6_studio_tab4_tab5():
    out = json.loads(run_js_snippet("""
console.log(JSON.stringify({
  ferrocene: sandbox.analyzeLigandStats("C1=CC=CC=C1[Fe]2345C6=CC=CC6=2"),
  nacl: sandbox.analyzeLigandStats("[Na+].[Cl-]"),
  aspirin: sandbox.analyzeLigandStats("CC(=O)Oc1ccccc1C(=O)O"),
  prot_dirty: sandbox.analyzeProteinSeqStats("acdef123!*@ghik"),
  nuc_dirty: sandbox.analyzeNucleicSeqStats("augc123!*@"),
  metal_empty: sandbox.scanMetalBindingSites("", "protein"),
}));
"""))
    assert out["ferrocene"]["halogens"] == 0, out["ferrocene"]
    assert out["nacl"]["hba"] == 0 and out["nacl"]["halogens"] == 1, out["nacl"]
    assert out["aspirin"]["heavyEst"] == 13 and out["aspirin"]["hba"] == 4, out["aspirin"]
    assert out["prot_dirty"]["len"] == 9 and out["prot_dirty"]["aromPct"] > 10.0, out["prot_dirty"]
    assert out["nuc_dirty"]["len"] == 4 and out["nuc_dirty"]["gc"] == 50.0, out["nuc_dirty"]
    assert out["metal_empty"] is None, out["metal_empty"]
    print("[PASS] #4, #5, #6: Tab 5 SMILES tokenizer ([Fe]/[Na+]), Tab 4 seq sanitization, and empty metal-site guard verified")


if __name__ == "__main__":
    test_1_metal_parity_all_metals()
    test_2_blank_element_hetatm_and_polymer_guards()
    test_3_multiatom_metal_cluster_sf4()
    test_4_5_6_studio_tab4_tab5()
    print("\n=== ALL ROUND 9 (v2.1.3) FORENSIC REGRESSION CHECKS PASSED ===")
