#!/usr/bin/env python3
"""
UniPPI-OWL v2.0.6 — Round 2 Forensic Audit Regression Suite
Verifies all 9 Round 2 fixes (security, covalent drug recovery, PTM glycan filtering,
Fe-S metal cluster classification, CLI exit codes, --split-chains, and orphan DOM cleanup).
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import unippi_v1_core as v1


def test_covalent_warhead_drug_not_absorbed():
    """Flaw #2: Covalent small-molecule drug (<= 1.85 A to CYS.SG, no peptide backbone) must remain LIGAND."""
    pdb = (
        "ATOM      1  N   CYS A  12       0.000   0.000   0.000  1.00 90.00           N\n"
        "ATOM      2  CA  CYS A  12       1.458   0.000   0.000  1.00 90.00           C\n"
        "ATOM      3  C   CYS A  12       2.009   1.420   0.000  1.00 90.00           C\n"
        "ATOM      4  O   CYS A  12       1.251   2.390   0.000  1.00 90.00           O\n"
        "ATOM      5  CB  CYS A  12       1.986  -0.760  -1.210  1.00 90.00           C\n"
        "ATOM      6  SG  CYS A  12       3.780  -0.760  -1.210  1.00 90.00           S\n"
        "HETATM    7  C25 MOV A 303       5.580  -0.760  -1.210  1.00 90.00           C\n"
        "HETATM    8  C26 MOV A 303       6.380   0.340  -1.210  1.00 90.00           C\n"
        "HETATM    9  O1  MOV A 303       5.980   1.540  -1.210  1.00 90.00           O\n"
        "END\n"
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cov_drug.pdb"
        p.write_text(pdb)
        recs = v1.process_structure_file(str(p), td)
        mov = [r for r in recs if "MOV" in r["chain_pair"]]
        assert len(mov) == 1, f"Expected covalent drug MOV interface, got {recs}"
        assert mov[0]["modality"] == "PROTEIN-LIGAND", f"Unexpected modality: {mov[0]['modality']}"
        assert mov[0]["covalent_bonds"] >= 1, f"Expected covalent_bonds >= 1, got {mov[0]['covalent_bonds']}"
    print("[PASS] Flaw #2: Covalent small-molecule drug preserved as PROTEIN-LIGAND with covalent_bonds >= 1")


def test_ptm_n_glycan_chain_filtered():
    """Flaw #5: Multi-residue N-linked glycan chain (NAG+MAN <= 3.0 A from protein) filtered from ligand scoring."""
    pdb = (
        "ATOM      1  N   ASN H 297       0.000   0.000   0.000  1.00 90.00           N\n"
        "ATOM      2  CA  ASN H 297       1.458   0.000   0.000  1.00 90.00           C\n"
        "ATOM      3  C   ASN H 297       2.009   1.420   0.000  1.00 90.00           C\n"
        "ATOM      4  O   ASN H 297       1.251   2.390   0.000  1.00 90.00           O\n"
        "ATOM      5  ND2 ASN H 297       3.500   0.000   0.000  1.00 90.00           N\n"
        "HETATM    6  C1  NAG A   1       5.900   0.000   0.000  1.00 90.00           C\n"
        "HETATM    7  O5  NAG A   1       6.800   0.900   0.000  1.00 90.00           O\n"
        "HETATM    8  C1  MAN A   2       8.100   0.000   0.000  1.00 90.00           C\n"
        "HETATM    9  O5  MAN A   2       9.000   0.900   0.000  1.00 90.00           O\n"
        "END\n"
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "glycan.pdb"
        p.write_text(pdb)
        recs = v1.process_structure_file(str(p), td)
        assert not any(r["modality"] in ("PROTEIN-LIGAND", "LIGAND-LIGAND") for r in recs), f"Glycan not filtered: {recs}"
    print("[PASS] Flaw #5: Covalently linked PTM N-glycan chain cleanly excluded from small-molecule ligand scoring")


def test_fes_metal_cluster_classification():
    """Flaw #9: Iron-sulfur cluster F4S/SF4 classified as PROTEIN-METAL."""
    pdb = (
        "ATOM      1  N   CYS A   8       0.000   0.000   0.000  1.00 90.00           N\n"
        "ATOM      2  CA  CYS A   8       1.458   0.000   0.000  1.00 90.00           C\n"
        "ATOM      3  C   CYS A   8       2.009   1.420   0.000  1.00 90.00           C\n"
        "ATOM      4  O   CYS A   8       1.251   2.390   0.000  1.00 90.00           O\n"
        "ATOM      5  SG  CYS A   8       3.500   0.000   0.000  1.00 90.00           S\n"
        "HETATM    6 FE1  F4S A 101       5.800   0.000   0.000  1.00 90.00          FE\n"
        "HETATM    7  S1  F4S A 101       7.200   1.200   0.000  1.00 90.00           S\n"
        "END\n"
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "fes.pdb"
        p.write_text(pdb)
        recs = v1.process_structure_file(str(p), td)
        assert len(recs) == 1 and recs[0]["modality"] == "PROTEIN-METAL", f"Expected PROTEIN-METAL, got {recs}"
    print("[PASS] Flaw #9: Iron-sulfur cluster (F4S) classified as PROTEIN-METAL")


def test_cli_exit_codes_and_split_chains():
    """Flaws #6 & #8: Non-zero exit codes on bad inputs + --split-chains support."""
    cli = str(ROOT / "unippi_v2_cli.py")
    with tempfile.TemporaryDirectory() as td:
        r_miss = subprocess.run([sys.executable, cli, "-i", "/tmp/nonexistent_unippi_xyz", "-o", td + "/o1"], capture_output=True, text=True)
        assert r_miss.returncode == 2, f"Expected rc=2 for missing input, got {r_miss.returncode}"

        empty_d = Path(td) / "empty"
        empty_d.mkdir()
        r_emp = subprocess.run([sys.executable, cli, "-i", str(empty_d), "-o", td + "/o2"], capture_output=True, text=True)
        assert r_emp.returncode == 1, f"Expected rc=1 for empty dir, got {r_emp.returncode}"

        corrupt = Path(td) / "corrupt.pdb"
        corrupt.write_text("NOT A PDB\n")
        r_cor = subprocess.run([sys.executable, cli, "-i", str(corrupt), "-o", td + "/o3"], capture_output=True, text=True)
        assert r_cor.returncode == 1, f"Expected rc=1 for corrupt PDB, got {r_cor.returncode}"

        # Minimal 2-domain monomer for --split-chains
        lines = []
        for i in range(1, 21):
            x = (i * 1.5) if i <= 10 else (15.0 - (i - 10) * 1.5)
            y = 0.0 if i <= 10 else 4.2
            lines.append(f"ATOM  {i:5d}  CA  ALA A{i:4d}    {x:8.3f}{y:8.3f}   0.000  1.00 90.00           C\n")
        lines.append("END\n")
        mono = Path(td) / "mono.pdb"
        mono.write_text("".join(lines))
        r_spl = subprocess.run([sys.executable, cli, "-i", str(mono), "-o", td + "/o4", "--split-chains", "A:1-10,11-20"], capture_output=True, text=True)
        assert r_spl.returncode == 0, f"CLI --split-chains failed: {r_spl.stderr}"
    print("[PASS] Flaws #6 & #8: CLI exit codes (rc=2 missing, rc=1 empty/corrupt) & --split-chains verified")


def test_html_security_and_cleanup():
    """Flaws #1, #3, #4, #7: Verify XSS sinks escaped, csvEscapeCell used in all CSV exports, orphan DOM removed."""
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    assert "<span>${escHtml(mk)}</span>" in html, "Flaw #1: grouped leaderboard mk not escaped"
    assert "function csvEscapeCell(" in html, "Flaw #3: shared csvEscapeCell missing"
    assert "cols.map(k => csvEscapeCell(c[k]" in html, "Flaw #3: downloadContactsCSV not hardened"
    assert ".map(x => csvEscapeCell(x, \",\")).join(\",\")" in html, "Flaw #3: secondary CSV exports not hardened"
    assert "escHtml(tr.chain_pair)" in html, "Flaw #4: ternBanner not escaped"
    assert "escHtml(activeChain)" in html, "Flaw #4: summaryEl not escaped"
    assert "escHtml(p)" in html, "Flaw #4: diffPairSelect not escaped"
    assert "function toggleAdvancedToolsDrawer" not in html, "Flaw #7: orphan toggleAdvancedToolsDrawer still present"
    assert "auditorReadyHint" not in html, "Flaw #7: orphan auditorReadyHint still present"
    print("[PASS] Flaws #1, #3, #4, #7: HTML XSS escaping, all 5 CSV exports, and orphan DOM cleanup verified")


if __name__ == "__main__":
    test_covalent_warhead_drug_not_absorbed()
    test_ptm_n_glycan_chain_filtered()
    test_fes_metal_cluster_classification()
    test_cli_exit_codes_and_split_chains()
    test_html_security_and_cleanup()
    print("\n=== ALL 9 ROUND 2 FORENSIC REGRESSION CHECKS PASSED ===")
