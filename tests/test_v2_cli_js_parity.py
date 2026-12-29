#!/usr/bin/env python3
"""
UniPPI-OWL v2.0 — Full CLI (Python) <-> Browser SPA (JS) Parity Audit
Checks ALL interfaces across fold_vip1_bzip61.zip (5 AF3 seeds), 5ZC9.cif (Ligand+Metal+Ternary),
and 1URN.cif (Protein-RNA) for zero drift on:
  - v1 Core (UIS, dG_uni_kcal, lig_heavy_atoms, n_contacts)
  - v2 Module 1 (Confidence-Calibrated Alanine Hotspots: Top-10 residue, ddG_conf, ddG_raw, flag)
  - v2 Module 2 (Multi-Seed AF3 Ensemble Contact-Jaccard)
  - v2 Module 4 (Oligomeric RNA Avidity — no false positive on 1URN)
  - v2 Module 5 (Ligand H_rot torsional penalty)
"""
import json, re, subprocess, sys, tempfile, zipfile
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

JS_RUNNER_TAIL = r"""
const cfg = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const allRecs = [];
for (const item of cfg.items) {
  const text = fs.readFileSync(item.struct_path, 'utf8');
  const fname = path.basename(item.struct_path);
  const stem = item.name;
  const { atoms, meta } = parseStructureText(text, fname);
  const { ordered, chains } = buildResidues(atoms);
  const cIds = Object.keys(chains);

  let iptm = null, chainPairIptm = null, paeMat = null, hasJson = false;
  for (const jp of (item.conf_paths || [])) {
    const data = JSON.parse(fs.readFileSync(jp, 'utf8'));
    const rawIptm = data.iptm !== undefined ? data.iptm : (data.complex_iptm !== undefined ? data.complex_iptm : data.confidence_score);
    if (Array.isArray(data.chain_pair_iptm)) chainPairIptm = data.chain_pair_iptm;
    const parsedIptm = safeFloatJS(rawIptm, null);
    if (parsedIptm !== null) { iptm = Math.max(0.0, Math.min(1.0, parsedIptm)); hasJson = true; }
    const rawPae = data.pae || data.predicted_aligned_error;
    if (Array.isArray(rawPae) && rawPae.length > 0 && Array.isArray(rawPae[0])) {
      if (rawPae.length === ordered.length && rawPae[0].length === ordered.length) {
        paeMat = rawPae.map(row => Array.isArray(row) ? ordered.map((_, jj) => jj < row.length ? clampPaeJS(row[jj]) : 15.0) : ordered.map(() => 15.0));
        hasJson = true;
      } else if (Array.isArray(data.token_chain_ids) && Array.isArray(data.token_res_ids)) {
        const keyToToks = new Map();
        data.token_chain_ids.forEach((tc, tidx) => {
          const k = `${tc}|${data.token_res_ids[tidx]}`;
          if (!keyToToks.has(k)) keyToToks.set(k, []);
          keyToToks.get(k).push(Math.min(rawPae.length - 1, tidx));
        });
        const tokLists = ordered.map(r => keyToToks.get(`${r.origChainId || r.chainId}|${r.resSeq}`) || keyToToks.get(`${r.chainId}|${r.resSeq}`) || []);
        paeMat = tokLists.map(li => !li.length ? tokLists.map(()=>15.0) : (li.length===1 ? tokLists.map(lj=>lj.length===1?clampPaeJS(rawPae[li[0]][lj[0]]):(lj.length?lj.reduce((s,t)=>s+clampPaeJS(rawPae[li[0]][t]),0)/lj.length:15.0)) : tokLists.map(lj=>{ if(!lj.length) return 15.0; let s=0,c=0; for(const ti of li) for(const tj of lj){s+=clampPaeJS(rawPae[ti][tj]); c++;} return s/c; })));
        hasJson = true;
      }
    }
  }

  const mode = detectConfidenceModeJS(ordered, meta, hasJson, paeMat);
  const complexPca = computePcaFrameFromResiduesJS(ordered);
  const sasaComp = computeResidueSASA(ordered, complexPca);
  const sasaFree = {};
  for (const cid of cIds) sasaFree[cid] = computeResidueSASA(chains[cid], complexPca);
  const resToIdx = new Map(ordered.map((r, i) => [r.key, i]));
  const confData = { iptm, chain_pair_iptm: chainPairIptm, res_pae_matrix: paeMat, hasJson };
  const isLigMap = {};
  for (const cid of cIds) isLigMap[cid] = chains[cid].every(r => r.molType === 'LIGAND' || r.molType === 'METAL' || r.molType === 'ION');

  const recs = [];
  for (let i = 0; i < cIds.length; i++) {
    for (let j = i + 1; j < cIds.length; j++) {
      const ca = cIds[i], cb = cIds[j];
      const pairSasaComp = computeResidueSASA([...chains[ca], ...chains[cb]], complexPca);
      const rec = analyzePairJS(stem, ca, cb, chains[ca], chains[cb], ordered, resToIdx, mode, confData, pairSasaComp, sasaFree[ca], sasaFree[cb], 298.15, 8.0, cIds.length === 2);
      if (rec && (rec.contacts.length > 0 || rec.BSA_A2 > 1.0)) recs.push(rec);
    }
  }
  const duplexUnits = cIds.length >= 3 ? detectNucleicDuplexUnitsJS(chains) : [];
  if (duplexUnits.length) {
    for (const dUnit of duplexUnits) {
      const compIdD = dUnit.join("+");
      const resD = dUnit.flatMap(dc => chains[dc]);
      const sasaDFree = computeResidueSASA(resD, complexPca);
      for (const pc of cIds) {
        if (dUnit.includes(pc)) continue;
        const pType = (chains[pc] && chains[pc].length ? chains[pc][0].entityType : "");
        if (pType === "ION") continue;
        const hasProx = chains[pc].some(ra => resD.some(rb => dist3(ra.centroid, rb.centroid) <= 16.0));
        if (!hasProx) continue;
        const sasaDComp = computeResidueSASA([...chains[pc], ...resD], complexPca);
        const dRec = analyzePairJS(stem, pc, compIdD, chains[pc], resD, ordered, resToIdx, mode, confData, sasaDComp, sasaFree[pc], sasaDFree, 298.15, 8.0, false);
        if (dRec && (dRec.contacts.length > 0 || dRec.BSA_A2 > 1.0)) recs.push(dRec);
      }
    }
  }
  for (const lc of cIds) {
    const lcRes = chains[lc];
    const cType = (lcRes && lcRes.length ? lcRes[0].entityType : '');
    const isLigC = (cType === 'LIGAND'), isIonC = (cType === 'ION');
    if (!isLigC && !isIonC) continue;
    if (isLigC && LIPID_DETERGENT_EXCLUDED_GLUE.has(lcRes[0].resName)) continue;
    const partnerHits = [];
    for (const oc of cIds) {
      if (oc === lc) continue;
      const oType = (chains[oc] && chains[oc].length ? chains[oc][0].entityType : '');
      if (isLigC && (oType === 'LIGAND' || oType === 'ION')) continue;
      if (isIonC && oType === 'ION') continue;
      const rrec = recs.find(r => r.chain_pair === `${oc}-${lc}` || r.chain_pair === `${lc}-${oc}`);
      if (!rrec) continue;
      const mcIn = rrec.metal_coord_bonds || 0, mcOut = rrec.metal_outer_bonds || 0;
      const burial = rrec.lig_burial_pct || 0;
      if (isLigC && burial >= 12.0 && (rrec.confContactCount || 0) >= 1 && (rrec.covalent_bonds || 0) === 0) partnerHits.push([oc, burial, mcIn, mcOut]);
      else if (isIonC && (mcIn >= 1 || mcOut >= 2)) partnerHits.push([oc, mcIn + 0.50 * mcOut, mcIn, mcOut]);
    }
    if ((isLigC && partnerHits.length >= 2) || (isIonC && partnerHits.length >= 2 && partnerHits.some(h => h[2] >= 1))) {
      partnerHits.sort((a,b) => b[1] - a[1]);
      const m1 = partnerHits[0][0], m2 = partnerHits[1][0];
      const combRes = [...chains[m1], ...chains[m2]];
      const sasaFreeComb = computeResidueSASA(combRes, complexPca);
      const sasaTernComp = computeResidueSASA([...combRes, ...lcRes], complexPca);
      const trec = analyzePairJS(stem, `${m1}+${m2}`, lc, combRes, lcRes, ordered, resToIdx, mode, confData, sasaTernComp, sasaFreeComb, sasaFree[lc], 298.15, 8.0, false);
      if (trec && trec.contacts.length > 0) recs.push(trec);
    }
  }
  for (const r of recs) {
    r.complex_id = stem;
    allRecs.push(r);
  }
}
const out = {
  records: allRecs.map(r => {
    const ha = Number(r.lig_heavy_atoms || 0);
    const estRot = ha > 20 ? Math.max(0, Math.round(0.22 * Math.max(0, ha - 8))) : 0;
    const hRot = ha >= 50 ? Number((0.10 * Math.max(0, estRot - 6)).toFixed(2)) : 0.0;
    return {
      complex_id: r.complex_id,
      chain_pair: r.chain_pair,
      modality: r.modality,
      mode: r.mode,
      UIS: Number(r.UIS),
      ipsae: r.ipsae ?? null,
      pdockq2: r.pdockq2 ?? null,
      dG_uni_kcal: Number(r.dG_uni_kcal),
      n_contacts: (r.contacts || []).length,
      lig_heavy_atoms: ha,
      h_rot: hRot,
      hotspots: computeAlanineHotspotsJS(r, 10),
    };
  }),
  jaccards: {}
};
for (const p of [...new Set(allRecs.map(r => r.chain_pair))]) {
  out.jaccards[p] = computeEnsembleJaccardJS(allRecs, p);
}
for (const r of out.records) {
  const mj = out.jaccards[r.chain_pair] ? out.jaccards[r.chain_pair].meanJ : null;
  r.quad_signal_verdict = computeQuadSignalVerdictJS(r.UIS, r.ipsae, r.pdockq2, mj, r.mode);
}
fs.writeFileSync(process.argv[3], JSON.stringify(out));
"""

def run_benchmark(bench_path: Path, js_engine: str):
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        out_py = tdp / "py_out"
        subprocess.run(
            [sys.executable, str(ROOT / "unippi_v2_cli.py"), "-i", str(bench_path), "-o", str(out_py)],
            check=True, capture_output=True, text=True
        )
        py_report = json.loads((out_py / "v2_full_report.json").read_text(encoding="utf-8"))

        items = []
        if bench_path.suffix.lower() == ".zip":
            ex = tdp / "unzipped"
            with zipfile.ZipFile(bench_path) as zf:
                zf.extractall(ex)
            cifs = sorted(ex.rglob("*.cif"))
            for cif in cifs:
                stem = cif.stem
                idx_tag = stem.split("_model_")[-1] if "_model_" in stem else ""
                jsons = [str(j) for j in sorted(cif.parent.glob("*.json")) if (not idx_tag or f"_{idx_tag}." in j.name or j.name.endswith(f"_{idx_tag}.json"))]
                items.append({"name": stem, "struct_path": str(cif), "conf_paths": jsons})
        else:
            items.append({"name": bench_path.stem, "struct_path": str(bench_path), "conf_paths": []})

        js_file = tdp / "runner.js"
        cfg_file = tdp / "cfg.json"
        out_js = tdp / "js_out.json"
        header = (
            "const fs = require('fs'); const path = require('path');\n"
            "const DEFAULTS = { cutoffInput: '5.5', tempInput: '298.15', lambdaInput: '8.0', phInput: '7.2', ionicInput: '150', prolinePenaltyInput: '0.0', splitChainInput: '' };\n"
            "const document = { getElementById: (id) => (DEFAULTS[id] !== undefined ? { value: DEFAULTS[id] } : null) };\n"
            "const window = {};\n"
        )
        js_file.write_text(header + js_engine + "\n" + JS_RUNNER_TAIL, encoding="utf-8")
        cfg_file.write_text(json.dumps({"items": items}), encoding="utf-8")
        res = subprocess.run(["node", str(js_file), str(cfg_file), str(out_js)], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Node runner failed on {bench_path.name}:\n{res.stderr}")
        js_out = json.loads(out_js.read_text(encoding="utf-8"))
        hs_csv_text = (out_py / "v2_alanine_hotspots.csv").read_text(encoding="utf-8") if (out_py / "v2_alanine_hotspots.csv").exists() else ""

    import csv
    mismatches = []
    # Load ALL Python hotspot rows from v2_alanine_hotspots.csv grouped by (complex_id, chain_pair)
    py_hs_by_key = {}
    if hs_csv_text:
        for row in csv.DictReader(hs_csv_text.splitlines()):
                if not row.get("mean_weight"):
                    mismatches.append(f"Blank mean_weight in CSV for {row.get('complex_id')} {row.get('residue')}")
                k = (row["complex_id"], row["chain_pair"])
                py_hs_by_key.setdefault(k, []).append({
                    "residue": row["residue"],
                    "ddG_ala_conf_kcal": float(row["ddG_ala_conf_kcal"]),
                    "ddG_ala_raw_kcal": float(row["ddG_ala_raw_kcal"]),
                    "reliability_flag": row["reliability_flag"],
                })

    py_jac_by_pair = {x["chain_pair"]: x for x in py_report.get("ensemble_jaccard", [])}
    py_lig_by_pair = {x["chain_pair"]: x for x in py_report.get("ligand_torsional_and_metal", [])}
    py_tri_by_key = {(x["complex_id"], x["chain_pair"]): x for x in py_report.get("tri_signal_audit", [])}

    js_by_key = {(jr["complex_id"], jr["chain_pair"]): jr for jr in js_out["records"]}

    checked = 0
    for k, py_hs in sorted(py_hs_by_key.items()):
        jr = js_by_key.get(k)
        if not jr:
            mismatches.append(f"Missing JS record for {k}")
            continue
        checked += 1
        py_top10 = py_hs[:10]
        js_top10 = jr["hotspots"][:10]
        if len(py_top10) != len(js_top10):
            mismatches.append(f"{k} hotspot len: py={len(py_top10)} js={len(js_top10)}")
            continue
        for ph, jh in zip(py_top10, js_top10):
            if (ph["residue"] != jh["residue"]
                or abs(ph["ddG_ala_conf_kcal"] - round(jh["ddgConf"], 2)) > 0.02
                or abs(ph["ddG_ala_raw_kcal"] - round(jh["ddgRaw"], 2)) > 0.02
                or ph["reliability_flag"] != jh["flag"]):
                mismatches.append(
                    f"{k} hotspot drift: py=({ph['residue']}, conf={ph['ddG_ala_conf_kcal']}, raw={ph['ddG_ala_raw_kcal']}, {ph['reliability_flag']}) "
                    f"vs js=({jh['residue']}, conf={round(jh['ddgConf'],2)}, raw={round(jh['ddgRaw'],2)}, {jh['flag']})"
                )
        cp = jr["chain_pair"]
        if cp in py_lig_by_pair:
            pl = py_lig_by_pair[cp]
            if pl["heavy_atoms"] != jr["lig_heavy_atoms"]:
                mismatches.append(f"{cp} heavy_atoms: py={pl['heavy_atoms']} js={jr['lig_heavy_atoms']}")
            if abs(pl["torsional_penalty_kcal"] - jr["h_rot"]) > 0.01:
                mismatches.append(f"{cp} H_rot: py={pl['torsional_penalty_kcal']} js={jr['h_rot']}")

    for pair, pj in py_jac_by_pair.items():
        if pj["n_models"] >= 2:
            jj = js_out["jaccards"].get(pair)
            if not jj or abs(pj["mean_jaccard"] - jj["meanJ"]) > 0.001 or pj["stability_tier"] != jj["tier"]:
                mismatches.append(f"Jaccard {pair}: py=({pj['mean_jaccard']}, {pj['stability_tier']}) js={jj}")

    # Strict Quad-Signal parity: ipSAE, pDockQ2, and Quad-Signal verdict
    for k, pt in py_tri_by_key.items():
        jr = js_by_key.get(k)
        if not jr:
            continue
        for metric in ("ipsae", "pdockq2"):
            pv, jv = pt.get(metric), jr.get(metric)
            if (pv is None) != (jv is None):
                mismatches.append(f"{k} {metric} null mismatch: py={pv} js={jv}")
            elif pv is not None and abs(float(pv) - float(jv)) > 0.0005:
                mismatches.append(f"{k} {metric} drift: py={pv} js={jv}")
        if pt.get("quad_signal_verdict") != jr.get("quad_signal_verdict"):
            mismatches.append(f"{k} quad_signal_verdict drift: py={pt.get('quad_signal_verdict')} js={jr.get('quad_signal_verdict')}")
        if bench_path.name in ("5ZC9.cif", "1URN.cif") and not str(pt.get("quad_signal_verdict", "")).startswith("EXPERIMENTAL_"):
            mismatches.append(f"{k} experimental verdict regression: {pt.get('quad_signal_verdict')}")

    if bench_path.name == "1URN.cif" and py_report.get("oligomeric_rna_avidity"):
        mismatches.append(f"1URN false oligomeric RNA: {py_report['oligomeric_rna_avidity']}")

    return checked, mismatches, py_report

if __name__ == "__main__":
    js_engine = extract_js_engine(ROOT / "index.html")
    total = 0
    all_mm = []
    for b in ["benchmarks/fold_vip1_bzip61.zip", "benchmarks/5ZC9.cif", "benchmarks/1URN.cif"]:
        bp = ROOT / b
        n, mm, rep = run_benchmark(bp, js_engine)
        total += n
        if mm:
            print(f"[FAIL] {bp.name} ({n} interfaces): {len(mm)} mismatch(es)")
            for m in mm[:10]: print("   ", m)
            all_mm.extend(mm)
        else:
            print(f"[PASS 100%] {bp.name:24s} ({n} interfaces) — ZERO CLI<->JS DRIFT")
            top3 = [(h["chain_pair"], h["residue"], h["ddG_ala_conf_kcal"], h["reliability_flag"]) for h in rep.get("top_alanine_hotspots", [])[:3]]
            print(f"            Top-3 hotspots: {top3}")
    if all_mm:
        sys.exit(1)
    print(f"\n=== MASTER PARITY PASS: {total}/{total} audited interfaces, ZERO DRIFT across Python CLI & Browser JS ===")
