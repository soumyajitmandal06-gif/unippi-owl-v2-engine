#!/usr/bin/env python3
"""
UniPPI-OWL v2.1.8 — Round 14 Forensic Regression Suite.
Verifies all 7 confirmed Round 14 fixes:
  #1 (MEDIUM): Tab 4 analyzeProteinSeqStats & analyzeNucleicSeqStats strip FASTA headers
  #2 (MEDIUM): Tab 5 parseSmilesGraphJS / analyzeDrugPharmacophores exclude explicit [H]/[2H]
               from heavy-atom counts and preserve H-bond donor counts (e.g. [H]O[H] -> hbd=1)
  #3 (MEDIUM): Tab 5 parseSmilesGraphJS detects >8-membered macrocycles (e.g. 12-crown-4)
  #4 (MEDIUM): Python run_cli_ensemble_diff handles dG_uni_kcal=None / UIS=None without TypeError
  #5 (MEDIUM): Python compute_ensemble_jaccard ignores non-dict entries in contacts without AttributeError
  #6 (LOW):    Tab 5 parseSmilesGraphJS uses GF(2) SSSR basis (adamantane -> 3 rings, not 4)
  #7 (LOW):    pyproject.toml version synced to 2.1.8 alongside core/CLI/SPA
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
from v2_modules.biophysics_v2 import compute_ensemble_jaccard


def _run_node_checks():
    node_code = r"""
const fs = require('fs');
const vm = require('vm');
const html = fs.readFileSync('index.html', 'utf8');
const scripts = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m => m[1]);
const mainJs = scripts.reduce((a, b) => a.length > b.length ? a : b, '');
const sandbox = {
  window: {},
  document: { getElementById: () => null, querySelectorAll: () => [], addEventListener: () => {} },
  console, Math, Number, String, Array, Object, Set, Map, RegExp, JSON,
  BigInt, Int32Array, Uint8Array, isNaN, isFinite, parseFloat, parseInt
};
vm.createContext(sandbox);
try { vm.runInContext(mainJs, sandbox); } catch (e) {}

const out = {
  prot_fasta: sandbox.analyzeProteinSeqStats(">my_header_KRDE\nACDEFGHIK"),
  prot_clean: sandbox.analyzeProteinSeqStats("ACDEFGHIK"),
  prot_crlf:  sandbox.analyzeProteinSeqStats(">seq1|desc\r\nACDE\r\nFGHIK"),
  rna_fasta:  sandbox.analyzeNucleicSeqStats(">my_rna_GGGCCC\nAUGCAUGC", "rna"),
  rna_clean:  sandbox.analyzeNucleicSeqStats("AUGCAUGC", "rna"),
  smi: {}
};
for (const [k, smi] of [
  ["water_exp_h",   "[H]O[H]"],
  ["methane_exp_h", "C([H])([H])([H])[H]"],
  ["deut_meoh",     "[2H]C([2H])([2H])O"],
  ["crown12",       "C1COCCOCCOCCO1"],
  ["adamantane",    "C1C2CC3CC1CC(C2)C3"],
  ["cyclopropane",  "C1CC1"],
  ["naphthalene",   "c1ccc2ccccc2c1"],
  ["indole",        "c1ccc2[nH]ccc2c1"],
  ["purine",        "c1ncc2[nH]cnc2n1"],
  ["pyrrole",       "c1cc[nH]c1"],
  ["imidazole",     "c1c[nH]cn1"],
  ["amine_exp_h",   "CC[N]([H])[H]"]
]) {
  const r = sandbox.analyzeDrugPharmacophores(smi);
  out.smi[k] = {
    heavyEst: r.heavyEst, hbd: r.hbd, hba: r.hba,
    ringsEst: r.ringsEst, aromRings: r.aromRings, aliphRings: r.aliphRings,
    basicAmines: r.basicAmines
  };
}
process.stdout.write(JSON.stringify(out));
"""
    res = subprocess.run(["node", "-e", node_code], cwd=str(ROOT), capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def test_js_fixes():
    data = _run_node_checks()

    # #1 FASTA header stripping in Tab 4
    pf, pc, pcrlf = data["prot_fasta"], data["prot_clean"], data["prot_crlf"]
    assert pf["len"] == pc["len"] == pcrlf["len"] == 9, f"Protein len mismatch: {pf} vs {pc}"
    assert abs(pf["q72"] - pc["q72"]) < 1e-9, f"Protein q72 mismatch: {pf} vs {pc}"
    assert pf["basicPatches"] == pc["basicPatches"] == 0, f"Protein basicPatches mismatch: {pf}"
    assert abs(pf["gravy"] - pc["gravy"]) < 1e-9, f"Protein GRAVY mismatch: {pf}"

    rf, rc = data["rna_fasta"], data["rna_clean"]
    assert rf["len"] == rc["len"] == 8, f"RNA len mismatch: {rf} vs {rc}"
    assert rf["q72"] == rc["q72"] == -7, f"RNA q72 mismatch: {rf}"
    assert abs(rf["gc"] - rc["gc"]) < 1e-9 and abs(rf["gc"] - 50.0) < 1e-9, f"RNA GC mismatch: {rf}"
    assert rf["maxPurRun"] == rc["maxPurRun"] == 1, f"RNA maxPurRun mismatch: {rf}"
    print("[PASS] #1 (MEDIUM): Tab 4 analyzeProteinSeqStats & analyzeNucleicSeqStats strip FASTA headers")

    # #2 Explicit hydrogens & isotopes
    smi = data["smi"]
    assert smi["water_exp_h"]["heavyEst"] == 1 and smi["water_exp_h"]["hbd"] == 1 and smi["water_exp_h"]["hba"] == 1, smi["water_exp_h"]
    assert smi["methane_exp_h"]["heavyEst"] == 1 and smi["methane_exp_h"]["hbd"] == 0, smi["methane_exp_h"]
    assert smi["deut_meoh"]["heavyEst"] == 2 and smi["deut_meoh"]["hbd"] == 1 and smi["deut_meoh"]["hba"] == 1, smi["deut_meoh"]
    assert smi["amine_exp_h"]["heavyEst"] == 3 and smi["amine_exp_h"]["basicAmines"] == 1 and smi["amine_exp_h"]["hbd"] == 1, smi["amine_exp_h"]
    print("[PASS] #2 (MEDIUM): Tab 5 SMILES parser strips explicit [H]/[2H] from heavy atoms & preserves HBD/basicAmines")

    # #3 Macrocycles & #6 Bridged cages + aromatic preservation
    assert smi["crown12"]["heavyEst"] == 12 and smi["crown12"]["ringsEst"] == 1 and smi["crown12"]["aliphRings"] == 1 and smi["crown12"]["aromRings"] == 0, smi["crown12"]
    assert smi["adamantane"]["heavyEst"] == 10 and smi["adamantane"]["ringsEst"] == 3 and smi["adamantane"]["aliphRings"] == 3 and smi["adamantane"]["aromRings"] == 0, smi["adamantane"]
    assert smi["cyclopropane"]["ringsEst"] == 1 and smi["cyclopropane"]["aliphRings"] == 1, smi["cyclopropane"]
    assert smi["naphthalene"]["ringsEst"] == 2 and smi["naphthalene"]["aromRings"] == 2, smi["naphthalene"]
    assert smi["indole"]["ringsEst"] == 2 and smi["indole"]["aromRings"] == 2, smi["indole"]
    assert smi["purine"]["ringsEst"] == 2 and smi["purine"]["aromRings"] == 2, smi["purine"]
    assert smi["pyrrole"]["ringsEst"] == 1 and smi["pyrrole"]["aromRings"] == 1 and smi["pyrrole"]["hbd"] == 1, smi["pyrrole"]
    assert smi["imidazole"]["ringsEst"] == 1 and smi["imidazole"]["aromRings"] == 1 and smi["imidazole"]["hbd"] == 1 and smi["imidazole"]["hba"] == 2, smi["imidazole"]
    print("[PASS] #3 & #6 (MEDIUM/LOW): Tab 5 GF(2) SSSR detects 12-crown-4 macrocycle (1 ring), bounds adamantane (3 rings), & preserves fused aromatics")


def test_python_fixes():
    # #4 run_cli_ensemble_diff with dG_uni_kcal=None and UIS=None
    with tempfile.TemporaryDirectory() as td:
        core.run_cli_ensemble_diff(
            [{"complex_id": "a0", "chain_pair": "A-B", "dG_uni_kcal": None, "UIS": 0.6, "BSA_A2": 500.0}],
            [{"complex_id": "b0", "chain_pair": "A-B", "dG_uni_kcal": -8.0, "UIS": 0.8, "BSA_A2": 600.0}],
            td, 298.15
        )
        # Mixed valid + None records
        core.run_cli_ensemble_diff(
            [
                {"complex_id": "a0", "chain_pair": "A-B", "dG_uni_kcal": None, "UIS": None, "BSA_A2": 500.0},
                {"complex_id": "a1", "chain_pair": "A-B", "dG_uni_kcal": -6.0, "UIS": 0.5, "BSA_A2": 520.0},
            ],
            [
                {"complex_id": "b0", "chain_pair": "A-B", "dG_uni_kcal": -8.0, "UIS": 0.8, "BSA_A2": 600.0},
            ],
            td, 298.15
        )
    print("[PASS] #4 (MEDIUM): run_cli_ensemble_diff handles None dG_uni_kcal / UIS gracefully")

    # #5 compute_ensemble_jaccard with non-dict contacts
    res = compute_ensemble_jaccard(
        [
            {"complex_id": "m1_seed1", "chain_pair": "A-B", "contacts": ["not_a_dict", {}, {"res_a": "A:1", "res_b": "B:2"}]},
            {"complex_id": "m1_seed2", "chain_pair": "A-B", "contacts": [123, None, {"res_a": "A:1", "res_b": "B:2"}]},
        ],
        "A-B",
    )
    assert res["n_models"] == 2 and res["mean_jaccard"] == 1.0 and res["core_conserved_contacts"] == 1, res
    print("[PASS] #5 (MEDIUM): compute_ensemble_jaccard ignores non-dict contacts cleanly")


def test_version_sync():
    # #7 Version sync across pyproject.toml, core, CLI, and SPA
    toml_txt = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    core_txt = (ROOT / "unippi_v1_core.py").read_text(encoding="utf-8")
    cli_txt = (ROOT / "unippi_v2_cli.py").read_text(encoding="utf-8")
    html_txt = (ROOT / "index.html").read_text(encoding="utf-8")
    m_toml = re.search(r'version\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"', toml_txt)
    m_cli = re.search(r'MODEL_VERSION_V2\s*=\s*"UniPPI-v([0-9]+\.[0-9]+\.[0-9]+)"', cli_txt)
    m_html = re.search(r'<meta name="unippi-owl-build" content="([0-9]+\.[0-9]+\.[0-9]+)" />', html_txt)
    assert m_toml and m_cli and m_html, "Missing version strings"
    ver = m_toml.group(1)
    assert m_cli.group(1) == ver and m_html.group(1) == ver and f"UniPPI-v{ver}" in core_txt, f"Version mismatch: toml={ver} cli={m_cli.group(1)} html={m_html.group(1)}"
    print(f"[PASS] #7 (LOW): Version {ver} synced across pyproject.toml, unippi_v1_core.py, unippi_v2_cli.py, and index.html")


if __name__ == "__main__":
    test_js_fixes()
    test_python_fixes()
    test_version_sync()
    print("\n=== ALL ROUND 14 (v2.1.8) FORENSIC REGRESSION CHECKS PASSED ===")
