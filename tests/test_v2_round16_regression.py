#!/usr/bin/env python3
"""
UniPPI-OWL v2.1.10 — Round 16 Forensic Regression Suite.
Verifies all 5 confirmed Round 16 fixes:
  #1 (MEDIUM): mmCIF missing chain IDs ('?'/'.') use collision-free blank-chain allocator
               instead of colliding with existing Chain 'A' (Python & JS parity)
  #2 (MEDIUM): Tab 5 isCcdCodeJS treats single-atom organic SMILES (C, O, N, S, P, F, I, B)
               as SMILES rather than aromatic CCD ligands
  #3 (MEDIUM): Tab 6 evParseAfdbCifPlddt auto-rescales 0-1 pLDDT values to 0-100
  #4 (MEDIUM): Browser JS sha256Hex16 encodes UTF-8 bytes identically to Python hashlib.sha256
  #5 (LOW):    Tab 1 applyDomainSplitJS escapes HTML/XSS in warnLog entries via escHtml
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import unippi_v1_core as core


CIF_BLANK_CHAIN = """data_blank
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
ATOM 1 C CA ALA A 1 0.0 0.0 0.0 1.0 90.0
ATOM 2 C CA ALA ? 1 5.0 0.0 0.0 1.0 90.0
ATOM 3 C CA ALA . 2 6.0 0.0 0.0 1.0 90.0
"""


def _run_node_checks():
    node_code = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync('index.html', 'utf8');
const scripts = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m => m[1]);
const mainJs = scripts.reduce((a, b) => a.length > b.length ? a : b, '');
const sb = {
  window: {},
  document: { getElementById: () => null, querySelectorAll: () => [], addEventListener: () => {} },
  console, Math, Number, String, Array, Object, Set, Map, RegExp, JSON,
  BigInt, Int32Array, Uint8Array, Float64Array, isNaN, isFinite, parseFloat, parseInt
};
vm.createContext(sb);
try { vm.runInContext(mainJs, sb); } catch (e) {}

const cifBlank = process.argv[1];
const parsed = sb.parseStructureText(cifBlank, "blank.cif");
const out = {};
out.cif_chains = parsed.atoms.map(a => a.chainId);

// #2 Single-atom organic SMILES vs CCD
out.single_smi = {};
for (const s of ["C", "O", "N", "S", "P", "F", "I", "B", "ATP", "HEM"]) {
  const ph = sb.analyzeDrugPharmacophores(s);
  out.single_smi[s] = { isCcd: sb.isCcdCodeJS(s), heavyEst: ph.heavyEst, ringsEst: ph.ringsEst, hba: ph.hba, hbd: ph.hbd };
}

// #3 evParseAfdbCifPlddt 0-1 scale vs 0-100 scale
const afdb01 = `data_AF01
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_seq_id
_atom_site.B_iso_or_equiv
ATOM CA 1 0.92
ATOM CA 2 0.88
ATOM CA 3 0.75
`;
out.afdb01 = sb.evParseAfdbCifPlddt(afdb01);

// #4 sha256Hex16 UTF-8 parity
out.sha = {};
for (const s of ["", "hello", "café", "ΔG = -8.5 kcal/mol", "🧬protein"]) {
  out.sha[s] = sb.sha256Hex16(s);
}

// #5 applyDomainSplitJS XSS escape
const warnLog = [];
sb.applyDomainSplitJS([], { A: [] }, "<img src=x onerror=alert(1)>", warnLog);
out.warnLog = warnLog;

process.stdout.write(JSON.stringify(out));
"""
    res = subprocess.run(["node", "-e", node_code, CIF_BLANK_CHAIN], cwd=str(ROOT), capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def test_round16_all():
    # #1 Python vs JS mmCIF missing chain ID collision avoidance
    with tempfile.NamedTemporaryFile("w", suffix=".cif", delete=False) as f:
        f.write(CIF_BLANK_CHAIN)
        p = f.name
    try:
        py_atoms, _ = core.parse_structure_file(p)
        py_chains = [a.chain_id for a in py_atoms]
    finally:
        os.unlink(p)

    data = _run_node_checks()
    js_chains = data["cif_chains"]
    assert py_chains == js_chains, f"PY/JS mmCIF blank-chain drift: {py_chains} vs {js_chains}"
    assert py_chains[0] == "A" and py_chains[1] != "A" and py_chains[1] == py_chains[2], py_chains
    print(f"[PASS] #1 (MEDIUM): mmCIF missing chain IDs ('?'/'.') avoid Chain 'A' collision identically in Python & JS ({py_chains})")

    # #2 Single-atom organic SMILES vs CCD
    ss = data["single_smi"]
    for el in ("C", "O", "N", "S", "P", "F", "I", "B"):
        assert ss[el]["isCcd"] is False and ss[el]["heavyEst"] == 1 and ss[el]["ringsEst"] == 0, (el, ss[el])
    assert ss["O"]["hba"] == 1 and ss["O"]["hbd"] == 1, ss["O"]
    assert ss["ATP"]["isCcd"] is True and ss["HEM"]["isCcd"] is True, (ss["ATP"], ss["HEM"])
    print("[PASS] #2 (MEDIUM): Tab 5 isCcdCodeJS classifies single-atom organic SMILES (C/O/N/S/P/F/I/B) as SMILES, keeping ATP/HEM as CCD")

    # #3 evParseAfdbCifPlddt 0-1 -> 0-100 auto-rescaling
    af = data["afdb01"]
    assert af["nRes"] == 3 and af["meanPlddt"] == 85.0 and af["pctDisordered"] == 0.0, af
    print("[PASS] #3 (MEDIUM): Tab 6 evParseAfdbCifPlddt auto-rescales 0-1 pLDDT to 0-100 (mean=85.0, pctDisordered=0.0)")

    # #4 sha256Hex16 UTF-8 parity with Python hashlib.sha256
    for s, js_h in data["sha"].items():
        py_h = hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]
        assert js_h == py_h, f"SHA-256 mismatch for {s!r}: JS={js_h} PY={py_h}"
    print("[PASS] #4 (MEDIUM): Browser JS sha256Hex16 matches Python UTF-8 hashlib.sha256 on ASCII, Latin, Greek, and 4-byte Unicode")

    # #5 applyDomainSplitJS XSS escape
    wl = data["warnLog"]
    assert len(wl) == 1 and "<img" not in wl[0] and "&lt;img" in wl[0], wl
    print("[PASS] #5 (LOW): Tab 1 applyDomainSplitJS escapes HTML/XSS in warnLog via escHtml")

    # Version sync check (forward-compatible)
    import re as _re
    m_t = _re.search(r'version\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    m_h = _re.search(r'<meta name="unippi-owl-build" content="([0-9]+\.[0-9]+\.[0-9]+)" />', (ROOT / "index.html").read_text(encoding="utf-8"))
    assert m_t and m_h and m_t.group(1) == m_h.group(1)
    print("\n=== ALL ROUND 16 (v2.1.10) FORENSIC REGRESSION CHECKS PASSED ===")


if __name__ == "__main__":
    test_round16_all()
