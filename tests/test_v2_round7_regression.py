#!/usr/bin/env python3
"""
UniPPI-OWL v2.1.1 — Round 7 Forensic Regression Suite
Verifies all 4 Round 7 fixes:
  1. CIF 1.1 tokenizer handles unquoted prime atom names (O2', C1', O3') without shlex ValueError
  2. Insertion codes (e.g. antibody Kabat 100A / 100B) preserved in contacts & Alanine Hotspots (Python & JS)
  3. Browser SPA blocks cross-file JSON attachment on experimental EXPDTA structures
  4. Standalone unippi_v1_core.py CLI supports --mode and rejects physically impossible params; Browser UI exposes modeOverrideSelect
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

import unippi_v1_core as v1
from v2_modules import biophysics_v2 as b2

HTML_TEXT = (ROOT / "index.html").read_text(encoding="utf-8")
JS_CODE = re.findall(r"<script>([\s\S]*?)</script>", HTML_TEXT)[-1]
_cut = JS_CODE.find('window.addEventListener("DOMContentLoaded"')
if _cut != -1:
    JS_CODE = JS_CODE[:_cut]


def _run_node(snippet: str) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(JS_CODE + "\n" + snippet + "\n")
        p = tf.name
    try:
        return subprocess.run(["node", p], capture_output=True, text=True, check=True).stdout.strip()
    finally:
        os.unlink(p)


def test_1_unquoted_prime_mmcif():
    cif_txt = (
        "data_u\nloop_\n"
        "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
        "_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.pdbx_PDB_model_num\n"
        "ATOM 1 O O2' . A R 1 ? 0.0 0.0 0.0 1.0 20.0 1\n"
        "ATOM 2 C C1' . A R 1 ? 1.5 0.0 0.0 1.0 20.0 1\n"
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "unquoted_prime.cif"
        p.write_text(cif_txt, encoding="utf-8")
        py_atoms, _ = v1.parse_mmcif_file(str(p))
        assert len(py_atoms) == 2 and py_atoms[0].name == "O2'" and py_atoms[1].name == "C1'", f"Py parse failed: {py_atoms}"
    js_cnt = int(_run_node(f'console.log(parseStructureText({json.dumps(cif_txt)}, "unquoted_prime.cif").atoms.length);'))
    assert js_cnt == 2
    print("[PASS] #1 (HIGH): CIF 1.1 tokenizer parses unquoted O2'/C1' prime atoms cleanly in Python & JS")


def test_2_insertion_codes_preserved_in_contacts_and_hotspots():
    cif_txt = (
        "data_ins\nloop_\n"
        "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
        "_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.pdbx_PDB_model_num\n"
        "ATOM 1 N N . ARG AA -5 ? 0.0 0.0 0.0 1.0 20.0 1\n"
        "ATOM 2 C CA . ARG AA -5 ? 1.4 0.0 0.0 1.0 20.0 1\n"
        "ATOM 3 N NH1 . ARG AA -5 ? 2.8 0.0 0.0 1.0 20.0 1\n"
        "ATOM 4 N N . ASP AB 100 A 8.0 0.0 0.0 1.0 20.0 1\n"
        "ATOM 5 C CA . ASP AB 100 A 6.6 0.0 0.0 1.0 20.0 1\n"
        "ATOM 6 O OD1 . ASP AB 100 A 5.3 0.0 0.0 1.0 20.0 1\n"
        "ATOM 7 N N . ASP AB 100 B 8.0 3.0 0.0 1.0 20.0 1\n"
        "ATOM 8 C CA . ASP AB 100 B 6.6 3.0 0.0 1.0 20.0 1\n"
        "ATOM 9 O OD1 . ASP AB 100 B 5.3 3.0 0.0 1.0 20.0 1\n"
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ins.cif"
        p.write_text(cif_txt, encoding="utf-8")
        py_rec = v1.process_structure_file(str(p), td)[0]
        py_hs = sorted(h["residue"] for h in b2.compute_alanine_hotspots(py_rec, top_n=10))
        assert py_hs == ["AA:ARG-5", "AB:ASP100A", "AB:ASP100B"], f"Py insertion codes lost: {py_hs}"

    js_hs = sorted(json.loads(_run_node(f"""
const {{ atoms }} = parseStructureText({json.dumps(cif_txt)}, "ins.cif");
const {{ ordered, chains }} = buildResidues(atoms);
const pca = computePcaFrameFromResiduesJS(ordered);
const cIds = Object.keys(chains);
const sA = computeResidueSASA(chains[cIds[0]], pca), sB = computeResidueSASA(chains[cIds[1]], pca), sAB = computeResidueSASA([...chains[cIds[0]], ...chains[cIds[1]]], pca);
const resToIdx = new Map(ordered.map((r, i) => [r.key, i]));
const rec = analyzePairJS("ins", cIds[0], cIds[1], chains[cIds[0]], chains[cIds[1]], ordered, resToIdx, "MODE_C_EXP_CRYSTAL", {{ iptm: null, chain_pair_iptm: null, res_pae_matrix: null, hasJson: false }}, sAB, sA, sB, 298.15, 8.0, true);
console.log(JSON.stringify(computeAlanineHotspotsJS(rec, 10).map(h => h.residue)));
""")))
    assert js_hs == ["AA:ARG-5", "AB:ASP100A", "AB:ASP100B"], f"JS insertion codes lost: {js_hs}"
    print("[PASS] #2 (MEDIUM): Insertion codes (100A/100B) preserved in contacts & Alanine Hotspots (Python & JS)")


def test_3_4_browser_json_guard_and_cli_ui_mode_parity():
    assert "const isExpHeader = " in HTML_TEXT and ("const activeJsons = isExpHeader ? [] :" in HTML_TEXT or "const activeJsons = (_fm === \"exp\" || (isExpHeader && _fm !== \"pred\")) ? [] :" in HTML_TEXT)
    assert 'id="modeOverrideSelect"' in HTML_TEXT
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "t.pdb"
        p.write_text(
            "ATOM      1  CA  ARG A   1       0.000   0.000   0.000  1.00 75.00           C\n"
            "ATOM      2  CA  ASP B   1       4.000   0.000   0.000  1.00 75.00           C\n"
            "END\n"
        )
        proc_bad = subprocess.run([sys.executable, str(ROOT / "unippi_v1_core.py"), "-i", str(p), "-o", td, "--temp", "0"], capture_output=True, text=True)
        assert proc_bad.returncode == 2, f"Expected rc=2 for --temp 0, got {proc_bad.returncode}"
        proc_exp = subprocess.run([sys.executable, str(ROOT / "unippi_v1_core.py"), "-i", str(p), "-o", td, "--mode", "exp"], capture_output=True, text=True)
        assert proc_exp.returncode == 0, f"v1_core --mode exp failed: {proc_exp.stderr}"
    print("[PASS] #3 & #4: Browser EXPDTA JSON guard, UI modeOverrideSelect, and v1_core CLI --mode/param validation verified")


if __name__ == "__main__":
    test_1_unquoted_prime_mmcif()
    test_2_insertion_codes_preserved_in_contacts_and_hotspots()
    test_3_4_browser_json_guard_and_cli_ui_mode_parity()
    print("\n=== ALL ROUND 7 (v2.1.1) FORENSIC REGRESSION CHECKS PASSED ===")
