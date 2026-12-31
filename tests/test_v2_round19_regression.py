#!/usr/bin/env python3
"""
UniPPI-OWL v2.1.13 — Round 19 Forensic Regression Suite
Covers all 4 confirmed Round 19 defects:
  #1 (HIGH):   Tab 4 colabSh & exportStudioJob sanitize jobName via safeJobName (no bash syntax error / shell injection)
  #2 (MEDIUM): Tab 3 evaluateFilesQuiet delegates domain splitting to applyDomainSplitJS (negative resSeq, multi-chain)
               and wraps JSZip.loadAsync in try/catch for corrupted ZIPs
  #3 (MEDIUM): Tab 3 evaluateFilesQuiet uses safeFloatJS + [0,1] clamp for iptm, clampPaeJS for PAE,
               and enforces EXPDTA + forceMode JSON confidence guard
  #4 (LOW):    Tab 3 evaluateFilesQuiet excludes LIPID_DETERGENT_EXCLUDED_GLUE from ternary glue classification
"""
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def extract_js_engine(html_path: Path) -> str:
    html = html_path.read_text(encoding="utf-8")
    scripts = re.findall(r"<script>([\s\S]*?)</script>", html)
    assert scripts, "No inline <script> found in index.html"
    js = scripts[-1]
    cut = js.find('window.addEventListener("DOMContentLoaded"')
    if cut != -1:
        js = js[:cut]
    return js


def test_1_colab_sh_and_export_sanitization():
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    idx_safe = html.find('const safeJobName = jobName.replace(/[^A-Za-z0-9_.-]/g, "_")')
    idx_colab = html.find("const colabSh = [")
    assert idx_safe != -1 and idx_colab != -1 and idx_safe < idx_colab, "safeJobName must be computed before colabSh"
    colab_block = html[idx_colab:idx_colab + 600]
    assert "${jobName}" not in colab_block, "Unsanitized ${jobName} still present in colabSh"
    assert "${safeJobName}_boltz.yaml" in colab_block, "colabSh must use safeJobName"
    assert "_safeExportName" in html, "exportStudioJob must sanitize filename"
    print("[PASS] #1 (HIGH): Tab 4 colabSh & exportStudioJob sanitize jobName cleanly (no shell injection / bash syntax break)")


def test_2_3_4_tab3_evaluate_files_quiet():
    js_engine = extract_js_engine(ROOT / "index.html")
    node_test = (
        """
const window = { JSZip: class { async loadAsync() { throw new Error("Corrupted ZIP header"); } } };
let splitVal = "A:-10-5,6-20";
const document = {
  getElementById: (id) => id === "splitChainInput" ? { value: splitVal } : (id === "modeOverrideSelect" ? { value: "auto" } : null),
  querySelector: () => null, querySelectorAll: () => [], addEventListener: () => {}
};
"""
        + js_engine
        + r"""
(async () => {
  // Verify #2a: corrupted ZIP does not crash evaluateFilesQuiet
  const fakeZip = { name: "corrupt.zip", text: async () => "not-a-zip" };
  const zipRes = await evaluateFilesQuiet([fakeZip]);
  if (!Array.isArray(zipRes) || zipRes.length !== 0) throw new Error("Corrupted ZIP should return empty array cleanly");

  // Verify #2b: negative residue domain split works via applyDomainSplitJS
  const pdbNeg = [
    "ATOM      1  N   ARG A -10       0.000   0.000   0.000  1.00 80.00           N",
    "ATOM      2  CA  ARG A -10       1.500   0.000   0.000  1.00 80.00           C",
    "ATOM      3  C   ARG A -10       2.000   1.400   0.000  1.00 80.00           C",
    "ATOM      4  O   ARG A -10       2.000   2.600   0.000  1.00 80.00           O",
    "ATOM      5  NH1 ARG A -10       3.500   0.000   0.000  1.00 80.00           N",
    "ATOM      6  N   GLU A  10       6.500   0.000   0.000  1.00 80.00           N",
    "ATOM      7  CA  GLU A  10       8.000   0.000   0.000  1.00 80.00           C",
    "ATOM      8  C   GLU A  10       8.500   1.400   0.000  1.00 80.00           C",
    "ATOM      9  O   GLU A  10       8.500   2.600   0.000  1.00 80.00           O",
    "ATOM     10  OE1 GLU A  10       6.200   0.000   0.000  1.00 80.00           O",
  ].join("\n");
  const negRes = await evaluateFilesQuiet([{ name: "neg.pdb", text: async () => pdbNeg }]);
  if (!negRes.length || negRes[0].chain_pair !== "A_D1-A_D2") {
    throw new Error("Negative resSeq domain split failed in Tab 3: " + JSON.stringify(negRes.map(r => r.chain_pair)));
  }

  // Verify #3: NaN iptm & negative/NaN PAE are clamped, and EXPDTA blocks stray JSON
  splitVal = "";
  const pdbExp = "EXPDTA    X-RAY DIFFRACTION\n" + pdbNeg.replace(/ A  10/g, " B  10").replace(/ A -10/g, " A   1");
  const badJson = JSON.stringify({ iptm: "N/A", pae: [[-5, null], [NaN, 10]] });
  const expRes = await evaluateFilesQuiet([
    { name: "exp.pdb", text: async () => pdbExp },
    { name: "exp_conf.json", text: async () => badJson }
  ]);
  if (!expRes.length || expRes[0].mode !== "MODE_C_EXP_CRYSTAL") {
    throw new Error("EXPDTA guard failed in Tab 3: " + JSON.stringify(expRes.map(r => r.mode)));
  }
  const predPdb = pdbNeg.replace(/ A  10/g, " B  10").replace(/ A -10/g, " A   1");
  const predRes = await evaluateFilesQuiet([
    { name: "pred.pdb", text: async () => predPdb },
    { name: "pred_conf.json", text: async () => badJson }
  ]);
  if (!predRes.length || Number.isNaN(predRes[0].UIS) || !Number.isFinite(predRes[0].UIS)) {
    throw new Error("NaN leaked in Tab 3 predRes: " + JSON.stringify(predRes));
  }

  // Verify #4: LIPID_DETERGENT_EXCLUDED_GLUE present in evaluateFilesQuiet
  if (!evaluateFilesQuiet.toString().includes("LIPID_DETERGENT_EXCLUDED_GLUE")) {
    throw new Error("evaluateFilesQuiet missing LIPID_DETERGENT_EXCLUDED_GLUE");
  }
  console.log(JSON.stringify({ ok: true, negPair: negRes[0].chain_pair, expMode: expRes[0].mode, predUis: predRes[0].UIS }));
})().catch(e => { console.error(e); process.exit(1); });
"""
    )
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
        tf.write(node_test)
        js_path = tf.name
    try:
        out = json.loads(subprocess.check_output(["node", js_path], text=True))
    finally:
        os.unlink(js_path)
    assert out["ok"] is True
    print(f"[PASS] #2, #3, #4 (MED/LOW): Tab 3 evaluateFilesQuiet verified (negSplit={out['negPair']}, expMode={out['expMode']}, predUis={out['predUis']}, ZIP guard & lipid exclusion)")


if __name__ == "__main__":
    test_1_colab_sh_and_export_sanitization()
    test_2_3_4_tab3_evaluate_files_quiet()
    print("\n=== ALL ROUND 19 (v2.1.13) FORENSIC REGRESSION CHECKS PASSED ===")
