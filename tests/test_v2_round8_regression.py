#!/usr/bin/env python3
"""
Round 8 (v2.1.2) Forensic Regression Suite — verifies all 4 Round 8 edge-case fixes
across Python (unippi_v1_core.py) and Browser JS (index.html):
  1. [MEDIUM] Custom mutation parser preserves Kabat/Chothia insertion codes & negative residue indices,
              eliminates Cartesian explosion on 100/100A/100B, and includes ins_code in v1 hotspots.
  2. [MEDIUM] Hybrid/multi-method mmCIF loop_ _exptl.method detected in Python & JS.
  3. [MEDIUM] mmCIF files whose first pdbx_PDB_model_num != 1 parse cleanly (while still filtering later models) in Python & JS.
  4. [LOW]    Blank PDB chain ID (' ') does not collide with chain 'A' during altloc deduplication in Python & JS.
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


def test_1_custom_mutations_inscode_and_negative():
    with tempfile.TemporaryDirectory() as tmp:
        ab_pdb = os.path.join(tmp, "ab_cdr.pdb")
        with open(ab_pdb, "w") as f:
            f.write("ATOM      1  CA  ALA H 100      20.000   0.000   0.000  1.00 90.00           C\n")
            f.write("ATOM      2  N   TRP H 100A      0.000   0.000   0.000  1.00 90.00           N\n")
            f.write("ATOM      3  CA  TRP H 100A      1.400   0.000   0.000  1.00 90.00           C\n")
            f.write("ATOM      4  NE1 TRP H 100A      2.800   0.000   0.000  1.00 90.00           N\n")
            f.write("ATOM      5  N   ARG H 100B      0.000   3.000   0.000  1.00 90.00           N\n")
            f.write("ATOM      6  CA  ARG H 100B      1.400   3.000   0.000  1.00 90.00           C\n")
            f.write("ATOM      7  NH1 ARG H 100B      2.800   2.000   0.000  1.00 90.00           N\n")
            f.write("ATOM      8  N   ASP L  -2       5.600   1.000   0.000  1.00 90.00           N\n")
            f.write("ATOM      9  CA  ASP L  -2       4.500   1.000   0.000  1.00 90.00           C\n")
            f.write("ATOM     10  OD1 ASP L  -2       3.500   1.000   0.000  1.00 90.00           O\n")
        res = core.process_structure_file(
            ab_pdb, tmp,
            custom_mutations=["H:100B>GLY", "H:TRP100A->ALA", "H:100>VAL", "L:ASP-2>ALA"]
        )
        assert len(res) == 1, f"Expected 1 pair, got {len(res)}"
        muts = [m["mutation"] for m in res[0]["custom_mutations"]]
        assert len(muts) == 4, f"Expected exactly 4 mutations (no Cartesian explosion), got {muts}"
        assert "H:ARG100B->GLY" in muts, f"Missing H:ARG100B->GLY in {muts}"
        assert "H:TRP100A->ALA" in muts, f"Missing H:TRP100A->ALA in {muts}"
        assert "H:ALA100->VAL" in muts, f"Missing H:ALA100->VAL in {muts}"
        assert "L:ASP-2->ALA" in muts, f"Missing L:ASP-2->ALA in {muts}"

        hs_labels = [h["residue"] for h in res[0]["hotspots"]]
        assert any("100A" in lbl for lbl in hs_labels) or any("100B" in lbl for lbl in hs_labels), (
            f"v1 hotspots missing insertion code: {hs_labels}"
        )
    print("[PASS] #1 (MEDIUM): Custom mutations preserve ins_code & negative res_seq (no Cartesian explosion) + v1 hotspots ins_code")


def test_2_mmcif_loop_exptl_method():
    cif_text = """data_hybrid
loop_
_exptl.entry_id
_exptl.method
1HYB 'X-RAY DIFFRACTION'
1HYB 'NEUTRON DIFFRACTION'
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 C CA . ALA A 1 ? 0.0 0.0 0.0 1.0 20.0 1
ATOM 2 C CA . ALA B 1 ? 3.5 0.0 0.0 1.0 20.0 1
"""
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "hybrid.cif")
        Path(p).write_text(cif_text, encoding="utf-8")
        atoms_py, meta_py = core.parse_mmcif_file(p)
        assert len(atoms_py) == 2
        assert "X-RAY DIFFRACTION" in meta_py["method"] and "NEUTRON DIFFRACTION" in meta_py["method"], meta_py

    js_out = json.loads(run_js_snippet(f"console.log(JSON.stringify(sandbox.parseStructureText({json.dumps(cif_text)}, 'hybrid.cif').meta));"))
    assert "X-RAY DIFFRACTION" in js_out["method"] and "NEUTRON DIFFRACTION" in js_out["method"], js_out
    print("[PASS] #2 (MEDIUM): Hybrid mmCIF loop_ _exptl.method detected in Python & JS")


def test_3_mmcif_first_model_not_1():
    cif_text = """data_m2
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 C CA . ALA A 1 ? 0.0 0.0 0.0 1.0 20.0 2
ATOM 2 C CA . ALA B 1 ? 3.5 0.0 0.0 1.0 20.0 2
ATOM 3 C CA . ALA A 1 ? 50.0 0.0 0.0 1.0 20.0 3
ATOM 4 C CA . ALA B 1 ? 53.5 0.0 0.0 1.0 20.0 3
"""
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "m2.cif")
        Path(p).write_text(cif_text, encoding="utf-8")
        atoms_py, _ = core.parse_mmcif_file(p)
        assert len(atoms_py) == 2, f"Expected 2 atoms from first model (2), got {len(atoms_py)}"

    js_count = int(run_js_snippet(f"console.log(sandbox.parseStructureText({json.dumps(cif_text)}, 'm2.cif').atoms.length);"))
    assert js_count == 2, f"JS expected 2 atoms from first model (2), got {js_count}"
    print("[PASS] #3 (MEDIUM): mmCIF first model != 1 (model 2 kept, model 3 filtered) verified in Python & JS")


def test_4_blank_pdb_chain_no_collision():
    pdb_text = (
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n"
        "ATOM      2  CA  ALA     1       3.500   0.000   0.000  1.00 90.00           C\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "blank_chain.pdb")
        Path(p).write_text(pdb_text, encoding="utf-8")
        atoms_py, _ = core.parse_pdb_file(p)
        chains_py = [a.chain_id for a in atoms_py]
        assert chains_py == ["A", "_"], f"Python expected ['A', '_'], got {chains_py}"

    js_chains = json.loads(run_js_snippet(
        f"console.log(JSON.stringify(sandbox.parseStructureText({json.dumps(pdb_text)}, 'blank.pdb').atoms.map(a => a.chainId)));"
    ))
    assert js_chains == ["A", "_"], f"JS expected ['A', '_'], got {js_chains}"
    print("[PASS] #4 (LOW): Blank PDB chain ID avoids chain 'A' collision (mapped to '_') in Python & JS")


if __name__ == "__main__":
    test_1_custom_mutations_inscode_and_negative()
    test_2_mmcif_loop_exptl_method()
    test_3_mmcif_first_model_not_1()
    test_4_blank_pdb_chain_no_collision()
    print("\n=== ALL ROUND 8 (v2.1.2) FORENSIC REGRESSION CHECKS PASSED ===")
