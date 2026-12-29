#!/usr/bin/env python3
"""
Round 5 Forensic Regression Test Suite (v2.0.9)
Verifies:
  1. Highest-occupancy altloc conformer selection (PDB + mmCIF) with deterministic tie-breaking in both Python and JS.
  2. Inter-chain steric clash vs genuine covalent bond discrimination on non-covalent protein-protein dimers
     (while preserving genuine inter-protein isopeptide bonds and covalent small-molecule drug adducts) in both Python and JS.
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


def _run_js_audit(file_path: Path, filename: str):
    """Run the embedded browser JS engine from index.html via Node.js."""
    import re
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script>([\s\S]*?)</script>", html)
    assert scripts, "No inline <script> found in index.html"
    js_code = scripts[-1]
    cut = js_code.find('window.addEventListener("DOMContentLoaded"')
    if cut != -1:
        js_code = js_code[:cut]

    struct_text = file_path.read_text(encoding="utf-8")
    harness = f"""
{js_code}
const structText = {json.dumps(struct_text)};
const parsed = parseStructureText(structText, {json.dumps(filename)});
const {{ ordered, chains }} = buildResidues(parsed.atoms);
const cIds = Object.keys(chains);
const mode = detectConfidenceModeJS(ordered, parsed.meta, false, null);
const sasaFree = {{}};
for (const cid of cIds) sasaFree[cid] = computeResidueSASA(chains[cid]);
const resToIdx = new Map(ordered.map((r, i) => [r.key, i]));
const confData = {{ iptm: null, chain_pair_iptm: null, res_pae_matrix: null, hasJson: false }};
const out = [];
for (let i = 0; i < cIds.length; i++) {{
  for (let j = i + 1; j < cIds.length; j++) {{
    const ca = cIds[i], cb = cIds[j];
    const pairSasaComp = computeResidueSASA([...chains[ca], ...chains[cb]]);
    const rec = analyzePairJS({json.dumps(filename)}, ca, cb, chains[ca], chains[cb], ordered, resToIdx, mode, confData, pairSasaComp, sasaFree[ca], sasaFree[cb], 298.15, 8.0, cIds.length === 2);
    if (rec) out.push(rec);
  }}
}}
console.log(JSON.stringify({{ atoms: parsed.atoms, results: out }}));
"""
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(harness)
        js_path = tf.name
    try:
        proc = subprocess.run(["node", js_path], capture_output=True, text=True, check=True)
        return json.loads(proc.stdout.strip().splitlines()[-1])
    finally:
        os.unlink(js_path)


def test_altloc_highest_occupancy_pdb_and_mmcif():
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        # 1a. PDB where altloc B (occ=0.70) forms a 2.5 A salt bridge and altloc A (occ=0.30) is 15 A away
        pdb_b_wins = td_path / "altloc_b_gt_a.pdb"
        pdb_b_wins.write_text(
            "ATOM      1  N   ARG A   1       0.000   0.000   0.000  1.00 20.00           N\n"
            "ATOM      2  CA  ARG A   1       1.458   0.000   0.000  1.00 20.00           C\n"
            "ATOM      3  C   ARG A   1       2.009   1.420   0.000  1.00 20.00           C\n"
            "ATOM      4  O   ARG A   1       1.251   2.390   0.000  1.00 20.00           O\n"
            "ATOM      5  CB  ARG A   1       1.986  -0.760  -1.210  1.00 20.00           C\n"
            "ATOM      6  NH1AARG A   1      15.000   0.000   0.000  0.30 20.00           N\n"
            "ATOM      7  NH1BARG A   1       3.400   0.000   0.000  0.70 20.00           N\n"
            "ATOM      8  N   ASP B   1       8.000   0.000   0.000  1.00 20.00           N\n"
            "ATOM      9  CA  ASP B   1       6.542   0.000   0.000  1.00 20.00           C\n"
            "ATOM     10  C   ASP B   1       5.991   1.420   0.000  1.00 20.00           C\n"
            "ATOM     11  O   ASP B   1       6.749   2.390   0.000  1.00 20.00           O\n"
            "ATOM     12  CB  ASP B   1       6.014  -0.760  -1.210  1.00 20.00           C\n"
            "ATOM     13  OD1 ASP B   1       5.900   0.000   0.000  1.00 20.00           O\n"
            "END\n",
            encoding="utf-8",
        )
        # Note: PDB column 17 (0-indexed 16) is altLoc! Let's format strictly in fixed PDB columns.
        def pdb_atom(serial, name, alt, res, chain, resseq, x, y, z, occ, el):
            return f"ATOM  {serial:5d} {name:<4s}{alt:1s}{res:>3s} {chain:1s}{resseq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f} 20.00          {el:>2s}\n"

        pdb_b_wins.write_text(
            pdb_atom(1, " N  ", " ", "ARG", "A", 1, 0.0, 0.0, 0.0, 1.00, "N")
            + pdb_atom(2, " CA ", " ", "ARG", "A", 1, 1.458, 0.0, 0.0, 1.00, "C")
            + pdb_atom(3, " C  ", " ", "ARG", "A", 1, 2.009, 1.420, 0.0, 1.00, "C")
            + pdb_atom(4, " O  ", " ", "ARG", "A", 1, 1.251, 2.390, 0.0, 1.00, "O")
            + pdb_atom(5, " CB ", " ", "ARG", "A", 1, 1.986, -0.760, -1.210, 1.00, "C")
            + pdb_atom(6, " NH1", "A", "ARG", "A", 1, 15.000, 0.0, 0.0, 0.30, "N")
            + pdb_atom(7, " NH1", "B", "ARG", "A", 1, 3.400, 0.0, 0.0, 0.70, "N")
            + pdb_atom(8, " N  ", " ", "ASP", "B", 1, 8.000, 0.0, 0.0, 1.00, "N")
            + pdb_atom(9, " CA ", " ", "ASP", "B", 1, 6.542, 0.0, 0.0, 1.00, "C")
            + pdb_atom(10, " C  ", " ", "ASP", "B", 1, 5.991, 1.420, 0.0, 1.00, "C")
            + pdb_atom(11, " O  ", " ", "ASP", "B", 1, 6.749, 2.390, 0.0, 1.00, "O")
            + pdb_atom(12, " CB ", " ", "ASP", "B", 1, 6.014, -0.760, -1.210, 1.00, "C")
            + pdb_atom(13, " OD1", " ", "ASP", "B", 1, 5.900, 0.0, 0.0, 1.00, "O")
            + "END\n",
            encoding="utf-8",
        )

        py_atoms, _ = core.parse_pdb_file(str(pdb_b_wins))
        nh1_py = [a for a in py_atoms if a.name == "NH1"]
        assert len(nh1_py) == 1 and nh1_py[0].alt_loc == "B" and abs(nh1_py[0].x - 3.4) < 1e-3, f"Py altloc failed: {nh1_py}"
        py_res = core.process_structure_file(str(pdb_b_wins), str(td_path))
        assert len(py_res) == 1 and py_res[0]["salt_bridges"] == 1, f"Py salt bridge expected 1, got {py_res}"

        js_out = _run_js_audit(pdb_b_wins, "altloc_b_gt_a.pdb")
        nh1_js = [a for a in js_out["atoms"] if a["name"] == "NH1"]
        assert len(nh1_js) == 1 and nh1_js[0]["altLoc"] == "B" and abs(nh1_js[0]["x"] - 3.4) < 1e-3, f"JS altloc failed: {nh1_js}"
        assert len(js_out["results"]) == 1 and js_out["results"][0]["salt_bridges"] == 1, f"JS salt bridge expected 1, got {js_out['results']}"

        # 1b. Tie-breaker check: equal occupancy 0.50/0.50 must pick 'A' over 'B' in both Python and JS
        pdb_tie = td_path / "altloc_tie.pdb"
        pdb_tie.write_text(
            pdb_atom(1, " CA ", "B", "ALA", "A", 1, 10.0, 0.0, 0.0, 0.50, "C")
            + pdb_atom(2, " CA ", "A", "ALA", "A", 1, 1.0, 0.0, 0.0, 0.50, "C")
            + "END\n",
            encoding="utf-8",
        )
        py_tie, _ = core.parse_pdb_file(str(pdb_tie))
        js_tie = _run_js_audit(pdb_tie, "altloc_tie.pdb")["atoms"]
        assert py_tie[0].alt_loc == "A" and js_tie[0]["altLoc"] == "A", "Equal occupancy tie-breaker must prefer A"

        # 1c. mmCIF highest-occupancy check
        cif_b_wins = td_path / "altloc_b_gt_a.cif"
        cif_b_wins.write_text(
            "data_test\nloop_\n"
            "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
            "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
            "_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
            "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
            "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.pdbx_PDB_model_num\n"
            "ATOM 1 N NH1 A ARG A 1 ? 15.0 0.0 0.0 0.25 20.0 1\n"
            "ATOM 2 N NH1 B ARG A 1 ? 3.4 0.0 0.0 0.75 20.0 1\n",
            encoding="utf-8",
        )
        py_cif, _ = core.parse_mmcif_file(str(cif_b_wins))
        js_cif = _run_js_audit(cif_b_wins, "altloc_b_gt_a.cif")["atoms"]
        assert py_cif[0].alt_loc == "B" and js_cif[0]["altLoc"] == "B", "mmCIF altloc must pick highest occupancy B"

    print("[PASS] Flaw #1: Highest-occupancy altloc selection (PDB + mmCIF + tie-break) verified in Python & JS")


def test_interchain_steric_clash_vs_covalent_bond():
    def pdb_rec(rec, serial, name, res, chain, resseq, x, y, z, el):
        return f"{rec:<6s}{serial:5d} {name:<4s} {res:>3s} {chain:1s}{resseq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {el:>2s}\n"

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)

        # 2a. Non-covalent protein-protein dimer steric clash (1TIM-like ILE.CG2 <-> SER.O at 1.764 A)
        clash_pdb = td_path / "dimer_clash.pdb"
        clash_pdb.write_text(
            pdb_rec("ATOM", 1, " CA ", "ILE", "A", 46, 0.000, 0.000, 0.000, "C")
            + pdb_rec("ATOM", 2, " CB ", "ILE", "A", 46, 1.500, 0.000, 0.000, "C")
            + pdb_rec("ATOM", 3, " CG2", "ILE", "A", 46, 2.500, 0.000, 0.000, "C")
            + pdb_rec("ATOM", 4, " CA ", "SER", "B", 45, 6.000, 0.000, 0.000, "C")
            + pdb_rec("ATOM", 5, " C  ", "SER", "B", 45, 5.200, 0.000, 0.000, "C")
            + pdb_rec("ATOM", 6, " O  ", "SER", "B", 45, 4.264, 0.000, 0.000, "O")  # 1.764 A from ILE.CG2
            + "END\n",
            encoding="utf-8",
        )
        py_clash = core.process_structure_file(str(clash_pdb), str(td_path))[0]
        js_clash = _run_js_audit(clash_pdb, "dimer_clash.pdb")["results"][0]
        assert py_clash["covalent_bonds"] == 0 and py_clash["steric_clashes"] >= 1, f"Py clash misclassified: {py_clash}"
        assert js_clash["covalent_bonds"] == 0 and js_clash["steric_clashes"] >= 1, f"JS clash misclassified: {js_clash}"
        assert py_clash["covalent_bonds"] == js_clash["covalent_bonds"]
        assert py_clash["steric_clashes"] == js_clash["steric_clashes"]

        # 2b. Genuine inter-protein isopeptide bond (LYS.NZ <-> GLY.C at 1.33 A)
        iso_pdb = td_path / "isopeptide.pdb"
        iso_pdb.write_text(
            pdb_rec("ATOM", 1, " CA ", "LYS", "A", 48, 0.000, 0.000, 0.000, "C")
            + pdb_rec("ATOM", 2, " CB ", "LYS", "A", 48, 1.500, 0.000, 0.000, "C")
            + pdb_rec("ATOM", 3, " NZ ", "LYS", "A", 48, 3.000, 0.000, 0.000, "N")
            + pdb_rec("ATOM", 4, " CA ", "GLY", "B", 76, 5.800, 0.000, 0.000, "C")
            + pdb_rec("ATOM", 5, " C  ", "GLY", "B", 76, 4.330, 0.000, 0.000, "C")  # 1.33 A from LYS.NZ
            + "END\n",
            encoding="utf-8",
        )
        py_iso = core.process_structure_file(str(iso_pdb), str(td_path))[0]
        js_iso = _run_js_audit(iso_pdb, "isopeptide.pdb")["results"][0]
        assert py_iso["covalent_bonds"] == 1 and py_iso["steric_clashes"] == 0, f"Py isopeptide missed: {py_iso}"
        assert js_iso["covalent_bonds"] == 1 and js_iso["steric_clashes"] == 0, f"JS isopeptide missed: {js_iso}"

        # 2c. Genuine covalent small-molecule drug (CYS.SG <-> LIG.C1 at 1.82 A)
        drug_pdb = td_path / "cov_drug.pdb"
        drug_pdb.write_text(
            pdb_rec("ATOM", 1, " CA ", "CYS", "A", 12, 0.000, 0.000, 0.000, "C")
            + pdb_rec("ATOM", 2, " CB ", "CYS", "A", 12, 1.500, 0.000, 0.000, "C")
            + pdb_rec("ATOM", 3, " SG ", "CYS", "A", 12, 3.000, 0.000, 0.000, "S")
            + pdb_rec("HETATM", 4, " C1 ", "DRG", "B", 1, 4.820, 0.000, 0.000, "C")  # 1.82 A from CYS.SG
            + pdb_rec("HETATM", 5, " C2 ", "DRG", "B", 1, 6.200, 0.000, 0.000, "C")
            + pdb_rec("HETATM", 6, " O1 ", "DRG", "B", 1, 7.000, 1.000, 0.000, "O")
            + "END\n",
            encoding="utf-8",
        )
        py_drug = core.process_structure_file(str(drug_pdb), str(td_path))[0]
        js_drug = _run_js_audit(drug_pdb, "cov_drug.pdb")["results"][0]
        assert py_drug["covalent_bonds"] == 1 and py_drug["steric_clashes"] == 0, f"Py cov drug missed: {py_drug}"
        assert js_drug["covalent_bonds"] == 1 and js_drug["steric_clashes"] == 0, f"JS cov drug missed: {js_drug}"

    print("[PASS] Flaw #2: Inter-chain steric clash vs covalent bond discrimination verified in Python & JS")


if __name__ == "__main__":
    test_altloc_highest_occupancy_pdb_and_mmcif()
    test_interchain_steric_clash_vs_covalent_bond()
    print("\n=== ALL ROUND 5 FORENSIC REGRESSION CHECKS PASSED ===")
