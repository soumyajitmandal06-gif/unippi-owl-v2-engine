#!/usr/bin/env python3
"""
UniPPI-OWL v2.0 — Predicted-Structure Validation Harness (AF3 / Boltz-1)
Directly addresses JCIM Executive Editor Critique #1:
  "its main innovation, the use of prediction confidence to assess molecular interfaces,
   has not been validated on predicted structures."

For each predicted complex (.zip or folder with model_*.cif + full_data_*.json + summary_confidences_*.json):
  1. UniPPI-v2.0 Confidence-Weighted UIS (PAE + pLDDT weighting ON)
  2. UniPPI-v2.0 Multi-Seed Ensemble Contact-Jaccard (model_0..model_4)
  3. UniPPI-v2.0 Combined Ensemble Score: UIS_v2_ens = UIS * (0.5 + 0.5 * mean_Jaccard)
  4. UniPPI Unweighted Ablation (w_ij = 1.0 — confidence weighting OFF on same structures)
  5. Raw AF3 ipTM (from summary_confidences / full_data JSON)
  6. Dunbrack ipSAE (2025/2026 AF3 PAE-matrix gold standard)
  7. Raw BSA (unweighted buried surface area)

Usage:
  # Audit a single AF3 zip (e.g. fold_vip1_bzip61.zip):
  python3 benchmarks/run_predicted_structure_benchmark.py --single benchmarks/fold_vip1_bzip61.zip

  # Run full labeled benchmark (e.g. Track 4B 24-pair AF3 positive/decoy set):
  python3 benchmarks/run_predicted_structure_benchmark.py \
      --manifest benchmarks/track4b_manifest.csv \
      --pred_dir /path/to/af3_predictions_folder \
      --out_dir v2_predicted_benchmark_results
"""
from __future__ import annotations
import argparse, csv, json, math, sys, tempfile, zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import unippi_v1_core as core
from v2_modules.biophysics_v2 import compute_ensemble_jaccard


def compute_ipsae_from_pae(pae_mat: List[List[float]], token_chains: List[str], chain_a: str, chain_b: str, pae_cutoff: float = 10.0) -> float:
    """
    Dunbrack (2025/2026) ipSAE metric computed directly from the AF3 PAE matrix:
      ipSAE(A->B) = max_{i in A} mean_{j in B, PAE_ij < cutoff} [ 1 / (1 + (PAE_ij / d0(n_i))^2) ]
      d0(L) = max(1.0, 1.24 * (max(L, 27) - 15)^(1/3) - 1.8)
    Returns max(ipSAE(A->B), ipSAE(B->A)).
    """
    if not pae_mat or not token_chains:
        return 0.0
    pae = np.asarray(pae_mat, dtype=np.float64)
    idx_a = np.array([i for i, c in enumerate(token_chains) if c == chain_a], dtype=int)
    idx_b = np.array([i for i, c in enumerate(token_chains) if c == chain_b], dtype=int)
    if len(idx_a) == 0 or len(idx_b) == 0:
        return 0.0

    def directed(src_idx, dst_idx):
        sub = pae[np.ix_(src_idx, dst_idx)]
        best = 0.0
        for row in sub:
            valid = row[row < pae_cutoff]
            n_val = len(valid)
            if n_val == 0:
                continue
            d0 = max(1.0, 1.24 * ((max(n_val, 27) - 15.0) ** (1.0 / 3.0)) - 1.8)
            score = float(np.mean(1.0 / (1.0 + (valid / d0) ** 2)))
            if score > best:
                best = score
        return best

    return round(max(directed(idx_a, idx_b), directed(idx_b, idx_a)), 4)


def audit_single_af3_job(job_path: Path, job_id: str = "") -> Dict:
    """Audit one AF3/Boltz prediction (.zip or directory) with all 7 metrics + unweighted ablation."""
    job_id = job_id or job_path.stem
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        if job_path.is_file() and job_path.suffix.lower() == ".zip":
            with zipfile.ZipFile(job_path) as zf:
                zf.extractall(tdp)
            work_dir = tdp
        elif job_path.is_dir():
            work_dir = job_path
        else:
            work_dir = job_path.parent

        cifs = sorted(
            x for x in work_dir.rglob("*.cif")
            if "templates" not in x.parts and "__MACOSX" not in x.parts and not x.name.startswith("._") and "template_hit" not in x.name
        )
        if not cifs:
            cifs = sorted(
                x for x in work_dir.rglob("*.pdb")
                if "templates" not in x.parts and "__MACOSX" not in x.parts and not x.name.startswith("._")
            )
        if not cifs:
            raise FileNotFoundError(f"No .cif/.pdb files found in {job_path}")

        weighted_recs = []
        unweighted_recs = []
        iptm_vals, ipsae_vals, pdockq2_vals = [], [], []

        for struct_p in cifs:
            atoms, meta = core.parse_structure_file(str(struct_p))
            ordered, chains = core.build_residues(atoms)
            res_to_idx = {r.key: i for i, r in enumerate(ordered)}
            conf = core.parse_companion_json(str(struct_p), ordered)
            mode = core.detect_confidence_mode(ordered, meta, conf)

            # Extract raw AF3 ipTM and compute Dunbrack ipSAE from full_data JSON
            if conf.get("iptm") is not None:
                iptm_vals.append(float(conf["iptm"]))

            # Find matching full_data json for raw token_chain_ids + pae
            stem = struct_p.stem
            idx_tag = stem.split("_model_")[-1] if "_model_" in stem else ""
            raw_pae, tok_chains = None, None
            for jp in sorted(struct_p.parent.glob("*.json")):
                if "full_data" in jp.name and (not idx_tag or f"_{idx_tag}." in jp.name):
                    try:
                        jd = json.loads(jp.read_text(encoding="utf-8"))
                        if "pae" in jd and "token_chain_ids" in jd:
                            raw_pae, tok_chains = jd["pae"], jd["token_chain_ids"]
                            break
                    except Exception:
                        pass

            sasa_comp = core.compute_residue_sasa(ordered)
            cids = sorted(chains.keys())
            sasa_free = {c: core.compute_residue_sasa(chains[c]) for c in cids}

            # Pick the primary inter-chain interface (highest UIS)
            best_w, best_u = None, None
            best_ipsae = 0.0
            for i in range(len(cids)):
                for j in range(i + 1, len(cids)):
                    ca, cb = cids[i], cids[j]
                    rw = core.analyze_interface_pair(
                        ca, cb, chains[ca], chains[cb], res_to_idx,
                        mode, conf, sasa_comp, sasa_free[ca], sasa_free[cb],
                        temp_k=298.15, lambda_pae=8.0, force_report_if_empty=True
                    )
                    # Unweighted ablation: force EXPERIMENTAL mode (w_ij = 1.0) on same predicted coordinates!
                    ru = core.analyze_interface_pair(
                        ca, cb, chains[ca], chains[cb], res_to_idx,
                        "EXPERIMENTAL", {"iptm": None, "pae_matrix": None, "has_json": False},
                        sasa_comp, sasa_free[ca], sasa_free[cb],
                        temp_k=298.15, lambda_pae=8.0, force_report_if_empty=True
                    )
                    if best_w is None or float(rw["UIS"]) > float(best_w["UIS"]):
                        best_w, best_u = rw, ru
                    if raw_pae is not None and tok_chains is not None:
                        s_ipsae = compute_ipsae_from_pae(raw_pae, tok_chains, ca, cb)
                        if s_ipsae > best_ipsae:
                            best_ipsae = s_ipsae

            if best_w is not None:
                best_w["complex_id"] = stem
                weighted_recs.append(best_w)
                unweighted_recs.append(best_u)
                ipsae_vals.append(best_ipsae)
                if best_w.get("pdockq2") is not None:
                    pdockq2_vals.append(float(best_w["pdockq2"]))

        # Aggregate across seeds (model_0 = top ranked, plus mean across all seeds)
        primary_pair = weighted_recs[0]["chain_pair"]
        jac_info = compute_ensemble_jaccard(weighted_recs, primary_pair)
        mean_jac = float(jac_info["mean_jaccard"]) if jac_info["mean_jaccard"] is not None else 1.0
        uis_w_mean = float(np.mean([float(r["UIS"]) for r in weighted_recs]))
        uis_u_mean = float(np.mean([float(r["UIS"]) for r in unweighted_recs]))
        bsa_mean = float(np.mean([float(r["BSA_A2"]) for r in unweighted_recs]))
        dg_w_mean = float(np.mean([float(r["dG_uni_kcal"]) for r in weighted_recs]))
        iptm_mean = float(np.mean(iptm_vals)) if iptm_vals else 0.0
        ipsae_mean = float(np.mean(ipsae_vals)) if ipsae_vals else 0.0
        pdockq2_mean = float(np.mean(pdockq2_vals)) if pdockq2_vals else 0.0

        return {
            "job_id": job_id,
            "n_models": len(weighted_recs),
            "chain_pair": primary_pair,
            "UniPPI_v2_UIS_weighted": round(uis_w_mean, 4),
            "UniPPI_v2_Jaccard": round(mean_jac, 4),
            "UniPPI_v2_Ensemble_Score": round(uis_w_mean * (0.5 + 0.5 * mean_jac), 4),
            "UniPPI_Unweighted_Ablation_UIS": round(uis_u_mean, 4),
            "AF3_ipTM": round(iptm_mean, 4),
            "Dunbrack_ipSAE": round(ipsae_mean, 4),
            "Zhu_pDockQ2": round(pdockq2_mean, 4),
            "Raw_BSA_A2": round(bsa_mean, 1),
            "dG_weighted_kcal": round(dg_w_mean, 2),
            "stability_tier": jac_info["stability_tier"],
        }


def roc_auc_score_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = sum(np.sum(p > neg) + 0.5 * np.sum(p == neg) for p in pos)
    return float(wins / (len(pos) * len(neg)))


def pr_auc_score_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores)
    yt = y_true[order]
    n_pos = int(np.sum(yt == 1))
    if n_pos == 0:
        return float("nan")
    tp = np.cumsum(yt == 1)
    prec = tp / np.arange(1, len(yt) + 1)
    return float(np.sum(prec[yt == 1]) / n_pos)


def paired_bootstrap_auc(y_true: np.ndarray, sa: np.ndarray, sb: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if np.all(yt == 0) or np.all(yt == 1):
            continue
        diffs.append(roc_auc_score_np(yt, sa[idx]) - roc_auc_score_np(yt, sb[idx]))
    d = np.asarray(diffs)
    return {
        "delta_auc": round(float(np.mean(d)), 4),
        "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
        "p_value": round(float(min(1.0, 2.0 * min(np.mean(d <= 0), np.mean(d >= 0)))), 5),
    }



def threshold_metrics(y_true, scores, thr):
    yp = (scores >= thr).astype(int)
    tp = int(np.sum((y_true == 1) & (yp == 1)))
    tn = int(np.sum((y_true == 0) & (yp == 0)))
    fp = int(np.sum((y_true == 0) & (yp == 1)))
    fn = int(np.sum((y_true == 1) & (yp == 0)))
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    denom = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0.0
    return {"threshold": thr, "TP": tp, "TN": tn, "FP": fp, "FN": fn, "Sensitivity": round(sens, 4), "Specificity": round(spec, 4), "F1": round(f1, 4), "MCC": round(mcc, 4)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", help="Audit a single AF3 zip/folder to inspect all 7 metrics")
    ap.add_argument("--manifest", help="CSV with columns job_id,label (1=binder, 0=decoy)")
    ap.add_argument("--pred_dir", help="Folder containing <job_id>.zip or <job_id>/ subdirectories")
    ap.add_argument("--out_dir", default="v2_predicted_benchmark_results")
    args = ap.parse_args()

    if args.single:
        res = audit_single_af3_job(Path(args.single))
        print(json.dumps(res, indent=2))
        return

    assert args.manifest and args.pred_dir, "Provide --single OR (--manifest and --pred_dir)"
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = Path(args.pred_dir)
    manifest = list(csv.DictReader(open(args.manifest, encoding="utf-8")))
    results = []

    for row in manifest:
        jid = row["job_id"].strip()
        label = int(row["label"])
        cand = [pred_dir / f"{jid}.zip", pred_dir / jid, pred_dir / f"fold_{jid.lower()}.zip", pred_dir / f"fold_{jid.lower()}"]
        found = next((c for c in cand if c.exists()), None)
        if not found:
            # Fuzzy substring fallback
            matches = [p for p in pred_dir.iterdir() if jid.lower() in p.name.lower()]
            found = matches[0] if matches else None
        if not found:
            print(f"[SKIP] Missing prediction for {jid} in {pred_dir}")
            continue
        rec = audit_single_af3_job(found, job_id=jid)
        rec["label"] = label
        results.append(rec)
        print(f"  [{jid:24s} y={label}] UIS_w={rec['UniPPI_v2_UIS_weighted']:.3f}  UIS_unw={rec['UniPPI_Unweighted_Ablation_UIS']:.3f}  Jac={rec['UniPPI_v2_Jaccard']:.3f}  ipTM={rec['AF3_ipTM']:.3f}  ipSAE={rec['Dunbrack_ipSAE']:.3f}")

    assert results, "No matching predictions found!"
    y = np.array([r["label"] for r in results], dtype=int)
    methods = [
        "Raw_BSA_A2",
        "UniPPI_Unweighted_Ablation_UIS",
        "AF3_ipTM",
        "Dunbrack_ipSAE",
        "Zhu_pDockQ2",
        "UniPPI_v2_Jaccard",
        "UniPPI_v2_UIS_weighted",
        "UniPPI_v2_Ensemble_Score",
    ]
    summary = {"n_evaluated": len(results), "n_pos": int(np.sum(y == 1)), "n_neg": int(np.sum(y == 0)), "metrics": {}}
    print("\n=== Predicted-Structure Benchmark Summary (ROC-AUC / PR-AUC) ===")
    for m in methods:
        sc = np.array([float(r[m]) for r in results], dtype=np.float64)
        roc = round(roc_auc_score_np(y, sc), 4)
        pr = round(pr_auc_score_np(y, sc), 4)
        summary["metrics"][m] = {"ROC_AUC": roc, "PR_AUC": pr}
        print(f"  {m:32s}: ROC-AUC={roc:.4f}  PR-AUC={pr:.4f}")

    # Direct ablation test for Dr. Cournia: Confidence-Weighted vs Unweighted!
    s_w = np.array([float(r["UniPPI_v2_UIS_weighted"]) for r in results])
    s_u = np.array([float(r["UniPPI_Unweighted_Ablation_UIS"]) for r in results])
    s_ens = np.array([float(r["UniPPI_v2_Ensemble_Score"]) for r in results])
    s_iptm = np.array([float(r["AF3_ipTM"]) for r in results])
    s_ipsae = np.array([float(r["Dunbrack_ipSAE"]) for r in results])
    s_pdockq2 = np.array([float(r.get("Zhu_pDockQ2", 0.0)) for r in results])
    summary["paired_bootstrap"] = {
        "Weighted_UIS_vs_Unweighted_Ablation": paired_bootstrap_auc(y, s_w, s_u),
        "UniPPI_v2_Ensemble_vs_AF3_ipTM": paired_bootstrap_auc(y, s_ens, s_iptm),
        "UniPPI_v2_Ensemble_vs_Dunbrack_ipSAE": paired_bootstrap_auc(y, s_ens, s_ipsae),
        "UniPPI_v2_Weighted_UIS_vs_Zhu_pDockQ2": paired_bootstrap_auc(y, s_w, s_pdockq2),
    }

    # Paired Wilcoxon test on decoy false-positive suppression (UIS_unweighted vs UIS_weighted on y==0)
    def _wilcoxon_greater(x_arr, y_arr):
        try:
            from scipy.stats import wilcoxon as _sc_wil
            return _sc_wil(x_arr, y_arr, alternative="greater")
        except ImportError:
            diffs = [float(a - b) for a, b in zip(x_arr, y_arr) if abs(float(a - b)) > 1e-12]
            n = len(diffs)
            if n == 0:
                return 0.0, 1.0
            abs_d = [abs(d) for d in diffs]
            order = sorted(range(n), key=lambda i: abs_d[i])
            ranks = [0.0] * n
            i = 0
            while i < n:
                j = i
                while j + 1 < n and abs(abs_d[order[j + 1]] - abs_d[order[i]]) <= 1e-12:
                    j += 1
                avg_r = 0.5 * (i + j) + 1.0
                for k in range(i, j + 1):
                    ranks[order[k]] = avg_r
                i = j + 1
            w_plus = sum(ranks[idx] for idx, d in enumerate(diffs) if d > 0)
            if n <= 20:
                hranks = [int(round(2 * r)) for r in ranks]
                target = int(round(2 * w_plus))
                dp = {0: 1}
                for hr in hranks:
                    ndp = {}
                    for s_val, cnt in dp.items():
                        ndp[s_val] = ndp.get(s_val, 0) + cnt
                        ndp[s_val + hr] = ndp.get(s_val + hr, 0) + cnt
                    dp = ndp
                p_exact = sum(cnt for s_val, cnt in dp.items() if s_val >= target) / (2 ** n)
                return float(w_plus), float(p_exact)
            mean_w = n * (n + 1) / 4.0
            std_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
            z = (w_plus - mean_w - 0.5) / std_w if std_w > 0 else 0.0
            return float(w_plus), float(0.5 * math.erfc(z / math.sqrt(2.0)))

    neg_mask = (y == 0)
    if int(np.sum(neg_mask)) >= 5:
        stat_w, p_w = _wilcoxon_greater(s_u[neg_mask], s_w[neg_mask])
        summary["wilcoxon_decoy_suppression"] = {
            "n_decoys": int(np.sum(neg_mask)),
            "mean_unweighted_UIS_on_decoys": round(float(np.mean(s_u[neg_mask])), 4),
            "mean_weighted_UIS_on_decoys": round(float(np.mean(s_w[neg_mask])), 4),
            "mean_fp_reduction": round(float(np.mean(s_u[neg_mask] - s_w[neg_mask])), 4),
            "wilcoxon_stat": float(stat_w),
            "p_value_one_sided": float(p_w),
        }
    summary["threshold_classification"] = {
        "UniPPI_v2_UIS_weighted_ge_0.45": threshold_metrics(y, s_w, 0.45),
        "UniPPI_Unweighted_Ablation_ge_0.45": threshold_metrics(y, s_u, 0.45),
        "AF3_ipTM_ge_0.60": threshold_metrics(y, s_iptm, 0.60),
        "Dunbrack_ipSAE_ge_0.50": threshold_metrics(y, s_ipsae, 0.50),
        "Zhu_pDockQ2_ge_0.23": threshold_metrics(y, s_pdockq2, 0.23),
    }
    (out_dir / "predicted_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out_dir / "predicted_benchmark_per_complex.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader(); w.writerows(results)
    print(f"\n[SAVED] {out_dir / 'predicted_benchmark_summary.json'}")


if __name__ == "__main__":
    main()
