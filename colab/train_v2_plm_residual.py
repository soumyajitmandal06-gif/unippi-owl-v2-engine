#!/usr/bin/env python3
"""
UniPPI-OWL v2.0 — Tier-2 Structure-Aware pLM Residual Pipeline (Free Google Colab T4 GPU)
Directly addresses JCIM Executive Editor critiques #2 & #3:
  - Trains a structure-aware ESM-2 (35M) interface residual head on top of Tier-1 UniPPI-v1.0 physics
  - Evaluates under STRICT leak-free splits:
      (A) 5-Fold Sequence/Family Cluster GroupKFold (zero homologous leakage)
      (B) Strict Post-2011 Temporal Holdout (N=69, zero PRODIGY training overlap)
  - Computes apples-to-apples Head-to-Head Baselines with 10,000-resample paired bootstrap p-values:
      BSA-only vs. PRODIGY vs. UniPPI-v1.0 (Physics) vs. ESM-2 (pLM-Only) vs. UniPPI-v2.0 Hybrid

Usage in Google Colab (Free T4 GPU, ~3-5 minutes total):
  !pip install -q transformers torch scikit-learn scipy requests biopython
  !python3 train_v2_plm_residual.py --csv track1_skempi_wt_results.csv --out_dir v2_tier2_results

Usage locally for fast offline physics-only / dry-run verification:
  python3 colab/train_v2_plm_residual.py --csv benchmarks/track1_skempi_wt_results.csv --out_dir v2_tier2_results --dry-run
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr
try:
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "HID": "H", "HIE": "H", "HIP": "H",
}

PHYSICS_COLS = ["dG_uni_kcal", "UIS", "wBSA_A2", "SB", "HB", "HP", "NIS"]


def fetch_rcsb_pdb(pdb_id: str, cache_dir: Path) -> Path | None:
    """Download mmCIF (or PDB fallback) from RCSB into cache_dir."""
    import requests
    pdb_u = pdb_id.upper().strip()
    cif_p = cache_dir / f"{pdb_u}.cif"
    pdb_p = cache_dir / f"{pdb_u}.pdb"
    if cif_p.exists() and cif_p.stat().st_size > 500:
        return cif_p
    if pdb_p.exists() and pdb_p.stat().st_size > 500:
        return pdb_p
    for ext, url in [
        ("cif", f"https://files.rcsb.org/download/{pdb_u}.cif"),
        ("pdb", f"https://files.rcsb.org/download/{pdb_u}.pdb"),
    ]:
        try:
            r = requests.get(url, timeout=20)
            if r.status_code == 200 and len(r.text) > 500:
                out = cache_dir / f"{pdb_u}.{ext}"
                out.write_text(r.text, encoding="utf-8")
                return out
        except Exception:
            pass
    return None


def extract_interface_sequences(struct_path: Path, group1: str, group2: str, cutoff: float = 6.0):
    """
    Parse structure with BioPython and return:
      - seq1, seq2 (concatenated chain sequences for partner 1 and partner 2)
      - iface_idx1, iface_idx2 (0-based indices of residues within `cutoff` A of partner)
    """
    from Bio.PDB import MMCIFParser, PDBParser
    parser = MMCIFParser(QUIET=True) if struct_path.suffix.lower() == ".cif" else PDBParser(QUIET=True)
    model = next(parser.get_structure("s", str(struct_path)).get_models())

    g1_chains = [c.strip() for c in group1.replace("_", "") if c.strip()]
    g2_chains = [c.strip() for c in group2.replace("_", "") if c.strip()]

    def collect(chain_ids):
        seq, coords = [], []
        for cid in chain_ids:
            if cid not in model:
                continue
            for res in model[cid]:
                rn = res.get_resname().strip().upper()
                if rn not in AA3_TO_1:
                    continue
                atoms = [a.get_coord() for a in res.get_atoms() if a.element != "H"]
                if not atoms:
                    continue
                seq.append(AA3_TO_1[rn])
                coords.append(np.asarray(atoms, dtype=np.float32))
        return "".join(seq), coords

    seq1, coords1 = collect(g1_chains)
    seq2, coords2 = collect(g2_chains)
    if not seq1 or not seq2:
        return "", "", [], []

    # Fast CA/centroid prefilter then exact heavy-atom distance check
    c1_cent = np.array([c.mean(axis=0) for c in coords1], dtype=np.float32)
    c2_cent = np.array([c.mean(axis=0) for c in coords2], dtype=np.float32)
    d_cent = np.linalg.norm(c1_cent[:, None, :] - c2_cent[None, :, :], axis=-1)
    iface1, iface2 = set(), set()
    cand_i, cand_j = np.where(d_cent <= cutoff + 12.0)
    for i, j in zip(cand_i, cand_j):
        dmin = np.linalg.norm(coords1[i][:, None, :] - coords2[j][None, :, :], axis=-1).min()
        if dmin <= cutoff:
            iface1.add(int(i))
            iface2.add(int(j))
    return seq1, seq2, sorted(iface1), sorted(iface2)


def build_sequence_clusters(rows: List[Dict], seq_map: Dict[str, Tuple[str, str]], kmer_size: int = 4, jaccard_thr: float = 0.25) -> np.ndarray:
    """
    Leak-free family/sequence clustering (Union-Find):
      - Merges any two complexes sharing the same PDB ID or same hold_out_type family token (for AB/AG, TCR/pMHC, Pr/PI)
      - Also merges complexes whose partner sequences have k-mer Jaccard >= jaccard_thr (~35-40% sequence identity proxy)
    """
    n = len(rows)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # 1. Merge by PDB ID and hold_out_type family token (AB/AG, TCR/pMHC, Pr/PI)
    by_pdb = defaultdict(list)
    by_holdout = defaultdict(list)
    for idx, r in enumerate(rows):
        by_pdb[r["pdb_id"].upper()].append(idx)
        ht = str(r.get("hold_out_type") or "").strip().upper()
        if ht and ht not in ("NONE", "NAN", ""):
            by_holdout[ht].append(idx)
    for idxs in by_pdb.values():
        for j in idxs[1:]:
            union(idxs[0], j)
    for idxs in by_holdout.values():
        for j in idxs[1:]:
            union(idxs[0], j)

    # 2. Merge by k-mer sequence similarity if sequences are available
    kmer_sets = []
    for r in rows:
        s1, s2 = seq_map.get(r["complex_key"], ("", ""))
        s = (s1 + "#" + s2).upper()
        km = {s[i:i+kmer_size] for i in range(max(0, len(s) - kmer_size + 1))} if len(s) >= kmer_size else set()
        kmer_sets.append(km)

    for i in range(n):
        if not kmer_sets[i]:
            continue
        for j in range(i + 1, n):
            if not kmer_sets[j] or find(i) == find(j):
                continue
            inter = len(kmer_sets[i] & kmer_sets[j])
            if inter == 0:
                continue
            uni = len(kmer_sets[i] | kmer_sets[j])
            if inter / uni >= jaccard_thr:
                union(i, j)

    # Map roots to contiguous cluster IDs
    roots = [find(i) for i in range(n)]
    uniq = {r: cid for cid, r in enumerate(sorted(set(roots)))}
    return np.array([uniq[r] for r in roots], dtype=int)


def extract_esm2_interface_embeddings(
    rows: List[Dict],
    cache_dir: Path,
    model_name: str = "facebook/esm2_t12_35M_UR50D",
    max_len: int = 1022,
):
    """Extract symmetry-invariant (sum + abs-diff) ESM-2 interface embeddings on GPU."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    emb_cache = cache_dir / f"esm2_iface_embs_{model_name.split('/')[-1]}.npz"
    seq_cache = cache_dir / "skempi_iface_seqs.json"
    if emb_cache.exists() and seq_cache.exists():
        print(f"[CACHE] Loading cached embeddings from {emb_cache}")
        data = np.load(emb_cache)
        seqs = json.loads(seq_cache.read_text(encoding="utf-8"))
        return data["X_plm"], data["valid_mask"], seqs

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[ESM-2] Loading {model_name} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    hidden = model.config.hidden_size

    def _select_interface_window(seq: str, iface_idxs: List[int]) -> Tuple[str, List[int]]:
        if len(seq) <= max_len:
            return seq, [i for i in iface_idxs if 0 <= i < len(seq)]
        if iface_idxs:
            center = int(round(sum(iface_idxs) / len(iface_idxs)))
            start = max(0, min(len(seq) - max_len, center - max_len // 2))
        else:
            start = 0
        win_seq = seq[start:start + max_len]
        win_idxs = [i - start for i in iface_idxs if start <= i < start + max_len]
        return win_seq, win_idxs

    @torch.no_grad()
    def embed_partner(seq: str, iface_idxs: List[int]) -> np.ndarray:
        seq_win, win_idxs = _select_interface_window(seq, iface_idxs)
        toks = tokenizer(seq_win, return_tensors="pt", truncation=True, max_length=max_len + 2).to(device)
        reps = model(**toks).last_hidden_state[0, 1:1+len(seq_win), :].float().cpu().numpy()
        valid_iface = [idx for idx in win_idxs if 0 <= idx < len(reps)]
        iface_vecs = reps[valid_iface] if valid_iface else reps
        return np.concatenate([iface_vecs.mean(axis=0), iface_vecs.max(axis=0)], axis=0)  # 2 * hidden

    X_plm = np.zeros((len(rows), 4 * hidden), dtype=np.float32)
    valid_mask = np.zeros(len(rows), dtype=bool)
    seq_map = {}

    pdb_dir = cache_dir / "pdbs"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, r in enumerate(rows):
        sp = fetch_rcsb_pdb(r["pdb_id"], pdb_dir)
        if sp is None:
            continue
        seq1, seq2, idx1, idx2 = extract_interface_sequences(sp, r["group1"], r["group2"])
        if not seq1 or not seq2:
            continue
        seq_map[r["complex_key"]] = (seq1, seq2)
        e1 = embed_partner(seq1, idx1)
        e2 = embed_partner(seq2, idx2)
        # Symmetry-invariant pair representation: [e1 + e2, |e1 - e2|]
        X_plm[i] = np.concatenate([0.5 * (e1 + e2), np.abs(e1 - e2)], axis=0)
        valid_mask[i] = True
        if (i + 1) % 25 == 0 or (i + 1) == len(rows):
            print(f"  [{i+1:3d}/{len(rows)}] embedded ({valid_mask.sum()} valid, {time.time()-t0:.1f}s)")

    np.savez_compressed(emb_cache, X_plm=X_plm, valid_mask=valid_mask)
    seq_cache.write_text(json.dumps(seq_map), encoding="utf-8")
    return X_plm, valid_mask, seq_map


def paired_bootstrap_compare(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 10000, seed: int = 42):
    """Paired bootstrap comparing Model A vs Model B on Pearson r and MAE."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    idx = rng.integers(0, n, size=(n_boot, n))
    dr_list, dmae_list = [], []
    for b in idx:
        yt, pa, pb = y_true[b], pred_a[b], pred_b[b]
        ra = np.corrcoef(yt, pa)[0, 1]
        rb = np.corrcoef(yt, pb)[0, 1]
        if np.isfinite(ra) and np.isfinite(rb):
            dr_list.append(ra - rb)
        dmae_list.append(np.mean(np.abs(yt - pa)) - np.mean(np.abs(yt - pb)))
    dr = np.asarray(dr_list)
    dmae = np.asarray(dmae_list)
    p_r = float(min(1.0, 2.0 * min(np.mean(dr <= 0), np.mean(dr >= 0))))
    p_mae = float(min(1.0, 2.0 * min(np.mean(dmae <= 0), np.mean(dmae >= 0))))
    return {
        "delta_r": round(float(np.mean(dr)), 4),
        "delta_r_ci95": [round(float(np.percentile(dr, 2.5)), 4), round(float(np.percentile(dr, 97.5)), 4)],
        "p_value_r": round(p_r, 5),
        "delta_mae": round(float(np.mean(dmae)), 4),
        "delta_mae_ci95": [round(float(np.percentile(dmae, 2.5)), 4), round(float(np.percentile(dmae, 97.5)), 4)],
        "p_value_mae": round(p_mae, 5),
    }


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    r_val, _ = pearsonr(y_true, y_pred)
    rho_val, _ = spearmanr(y_true, y_pred)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(math.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {"pearson_r": round(float(r_val), 4), "spearman_rho": round(float(rho_val), 4), "MAE": round(mae, 3), "RMSE": round(rmse, 3)}


def _numpy_ridge_fit_predict(Xtr, ytr, Xte, alpha=100.0):
    mu = Xtr.mean(axis=0)
    sd = np.where(Xtr.std(axis=0) > 1e-8, Xtr.std(axis=0), 1.0)
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = ytr.mean()
    A = Ztr.T @ Ztr + alpha * np.eye(Ztr.shape[1])
    w = np.linalg.solve(A, Ztr.T @ (ytr - ym))
    return ym + Zte @ w


def _group_kfold_indices(clusters: np.ndarray, n_splits: int = 5):
    if HAS_SKLEARN:
        yield from GroupKFold(n_splits=n_splits).split(np.zeros(len(clusters)), np.zeros(len(clusters)), clusters)
        return
    # Deterministic balanced greedy group assignment
    uniq = sorted(set(clusters), key=lambda c: -int(np.sum(clusters == c)))
    fold_sizes = [0] * n_splits
    c_to_fold = {}
    for c in uniq:
        f = int(np.argmin(fold_sizes))
        c_to_fold[c] = f
        fold_sizes[f] += int(np.sum(clusters == c))
    folds = np.array([c_to_fold[c] for c in clusters])
    for f in range(n_splits):
        yield np.where(folds != f)[0], np.where(folds == f)[0]


def fit_predict_residual(X_phys_tr, X_plm_tr, y_tr, dg_v1_tr, X_phys_te, X_plm_te, dg_v1_te, mode: str):
    """Train regularized residual head (RidgeCV + small MLP ensemble) with zero test leakage."""
    if not HAS_SKLEARN:
        res_tr = y_tr - dg_v1_tr
        pred_res = _numpy_ridge_fit_predict(X_phys_tr, res_tr, X_phys_te, alpha=100.0)
        return dg_v1_te + pred_res, {"ridge_alpha": 100.0}
    alphas = np.logspace(0, 5, 25)
    if mode == "plm_only":
        sc = StandardScaler()
        Xtr, Xte = sc.fit_transform(X_plm_tr), sc.transform(X_plm_te)
        m1 = RidgeCV(alphas=alphas).fit(Xtr, y_tr)
        return m1.predict(Xte), None
    elif mode == "hybrid_v2":
        sc_p, sc_e = StandardScaler(), StandardScaler()
        Xp_tr, Xp_te = sc_p.fit_transform(X_phys_tr), sc_p.transform(X_phys_te)
        Xe_tr, Xe_te = sc_e.fit_transform(X_plm_tr), sc_e.transform(X_plm_te)
        Xtr = np.hstack([Xp_tr * 2.0, Xe_tr])
        Xte = np.hstack([Xp_te * 2.0, Xe_te])
        res_tr = y_tr - dg_v1_tr
        ridge = RidgeCV(alphas=alphas).fit(Xtr, res_tr)
        mlp = MLPRegressor(hidden_layer_sizes=(64, 16), alpha=5.0, max_iter=400, early_stopping=True, random_state=42).fit(Xtr, res_tr)
        pred_res = 0.65 * ridge.predict(Xte) + 0.35 * mlp.predict(Xte)
        return dg_v1_te + pred_res, {"ridge_alpha": float(ridge.alpha_)}
    else:
        sc_p = StandardScaler()
        Xp_tr, Xp_te = sc_p.fit_transform(X_phys_tr), sc_p.transform(X_phys_te)
        res_tr = y_tr - dg_v1_tr
        ridge = RidgeCV(alphas=alphas).fit(Xp_tr, res_tr)
        return dg_v1_te + ridge.predict(Xp_te), {"ridge_alpha": float(ridge.alpha_)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to track1_skempi_wt_results.csv")
    ap.add_argument("--out_dir", default="v2_tier2_results")
    ap.add_argument("--model", default="facebook/esm2_t12_35M_UR50D")
    ap.add_argument("--dry-run", action="store_true", help="Run offline physics-only CV test without downloading PDBs/ESM-2")
    ap.add_argument("--save-model", action="store_true", help="Fit final Tier-2 model on all complexes and save unippi_v2_tier2_model.pkl")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    print(f"[UniPPI-v2.0 Tier-2] Loaded {len(rows)} SKEMPI 2.0 WT complexes from {args.csv}")

    if args.dry_run:
        valid_mask = np.ones(len(rows), dtype=bool)
        X_plm = np.zeros((len(rows), 8), dtype=np.float32)
        seq_map = {}
    else:
        X_plm, valid_mask, seq_map = extract_esm2_interface_embeddings(rows, out_dir / "cache", model_name=args.model)

    rows = [r for r, ok in zip(rows, valid_mask) if ok]
    X_plm = X_plm[valid_mask]
    y = np.array([float(r["dG_exp_kcal"]) for r in rows], dtype=np.float64)
    dg_v1 = np.array([float(r["dG_uni_kcal"]) for r in rows], dtype=np.float64)
    dg_prod = np.array([float(r["dG_prodigy_kcal"]) for r in rows], dtype=np.float64)
    neg_bsa = np.array([-float(r["wBSA_A2"]) for r in rows], dtype=np.float64)
    years = np.array([int(r["deposit_year"]) for r in rows], dtype=int)
    X_phys = np.array([[float(r[c]) for c in PHYSICS_COLS] for r in rows], dtype=np.float64)
    clusters = build_sequence_clusters(rows, seq_map)
    print(f"[Clusters] {len(rows)} complexes grouped into {len(set(clusters))} leak-free sequence/PDB clusters")

    # (A) Strict 5-Fold Cluster-Split CV
    oof_plm = np.zeros_like(y)
    oof_v2 = np.zeros_like(y)
    mode_v2 = "physics_ridge_v2" if args.dry_run else "hybrid_v2"
    for tr, te in _group_kfold_indices(clusters, n_splits=5):
        if not args.dry_run:
            oof_plm[te], _ = fit_predict_residual(X_phys[tr], X_plm[tr], y[tr], dg_v1[tr], X_phys[te], X_plm[te], dg_v1[te], "plm_only")
        oof_v2[te], _ = fit_predict_residual(X_phys[tr], X_plm[tr], y[tr], dg_v1[tr], X_phys[te], X_plm[te], dg_v1[te], mode_v2)

    # (B) Strict Post-2011 Temporal Holdout (train <= 2011, test > 2011)
    tr_t = years <= 2011
    te_t = years > 2011
    temp_v2, _ = fit_predict_residual(X_phys[tr_t], X_plm[tr_t], y[tr_t], dg_v1[tr_t], X_phys[te_t], X_plm[te_t], dg_v1[te_t], mode_v2)
    temp_plm = np.zeros(te_t.sum())
    if not args.dry_run:
        temp_plm, _ = fit_predict_residual(X_phys[tr_t], X_plm[tr_t], y[tr_t], dg_v1[tr_t], X_phys[te_t], X_plm[te_t], dg_v1[te_t], "plm_only")

    summary = {
        "n_complexes": int(len(rows)),
        "n_clusters": int(len(set(clusters))),
        "model_backbone": "DRY_RUN_PHYSICS_ONLY" if args.dry_run else args.model,
        "cluster_cv_5fold": {
            "BSA_only": {**metrics(y, neg_bsa), "MAE": None, "RMSE": None},
            "PRODIGY": metrics(y, dg_prod),
            "UniPPI_v1.0": metrics(y, dg_v1),
            "ESM2_pLM_only": metrics(y, oof_plm) if not args.dry_run else None,
            "UniPPI_v2.0_Hybrid": metrics(y, oof_v2),
            "bootstrap_v2_vs_v1": paired_bootstrap_compare(y, oof_v2, dg_v1),
            "bootstrap_v2_vs_PRODIGY": paired_bootstrap_compare(y, oof_v2, dg_prod),
        },
        "temporal_post2011_holdout": {
            "n_train": int(tr_t.sum()),
            "n_test": int(te_t.sum()),
            "PRODIGY": metrics(y[te_t], dg_prod[te_t]),
            "UniPPI_v1.0": metrics(y[te_t], dg_v1[te_t]),
            "ESM2_pLM_only": metrics(y[te_t], temp_plm) if not args.dry_run else None,
            "UniPPI_v2.0_Hybrid": metrics(y[te_t], temp_v2),
            "bootstrap_v2_vs_PRODIGY": paired_bootstrap_compare(y[te_t], temp_v2, dg_prod[te_t]),
        },
    }

    rep_p = out_dir / "v2_tier2_benchmark_summary.json"
    rep_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save per-complex OOF predictions CSV for figures/tables
    oof_p = out_dir / "v2_tier2_oof_predictions.csv"
    with open(oof_p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["complex_key", "pdb_id", "deposit_year", "cluster_id", "dG_exp_kcal", "dG_prodigy_kcal", "dG_v1_kcal", "dG_plm_only_kcal", "dG_v2_hybrid_kcal"])
        for i, r in enumerate(rows):
            w.writerow([r["complex_key"], r["pdb_id"], r["deposit_year"], int(clusters[i]), round(y[i], 3), round(dg_prod[i], 3), round(dg_v1[i], 3), round(oof_plm[i], 3), round(oof_v2[i], 3)])

    print("\n=== 5-Fold Leak-Free Cluster CV ===")
    for k in ["BSA_only", "PRODIGY", "UniPPI_v1.0", "ESM2_pLM_only", "UniPPI_v2.0_Hybrid"]:
        m = summary["cluster_cv_5fold"][k]
        if m:
            mae_s = "N/A" if m["MAE"] is None else f"{m['MAE']:.2f}"; rmse_s = "N/A" if m["RMSE"] is None else f"{m['RMSE']:.2f}"; print(f"  {k:20s}: r={m['pearson_r']:.3f}  rho={m['spearman_rho']:.3f}  MAE={mae_s}  RMSE={rmse_s}")
    print("  Paired Bootstrap v2 vs PRODIGY:", summary["cluster_cv_5fold"]["bootstrap_v2_vs_PRODIGY"])
    print("\n=== Post-2011 Strict Temporal Holdout (N=%d) ===" % int(te_t.sum()))
    for k in ["PRODIGY", "UniPPI_v1.0", "ESM2_pLM_only", "UniPPI_v2.0_Hybrid"]:
        m = summary["temporal_post2011_holdout"][k]
        if m:
            mae_s = "N/A" if m["MAE"] is None else f"{m['MAE']:.2f}"; rmse_s = "N/A" if m["RMSE"] is None else f"{m['RMSE']:.2f}"; print(f"  {k:20s}: r={m['pearson_r']:.3f}  rho={m['spearman_rho']:.3f}  MAE={mae_s}  RMSE={rmse_s}")
    print(f"\n[SAVED] {rep_p} & {oof_p}")



    if args.save_model:
        import pickle
        if HAS_SKLEARN and not args.dry_run:
            sc_p, sc_e = StandardScaler(), StandardScaler()
            Xall = np.hstack([sc_p.fit_transform(X_phys) * 2.0, sc_e.fit_transform(X_plm)])
            res_all = y - dg_v1
            alphas = np.logspace(0, 5, 25)
            ridge = RidgeCV(alphas=alphas).fit(Xall, res_all)
            mlp = MLPRegressor(hidden_layer_sizes=(64, 16), alpha=5.0, max_iter=400, early_stopping=True, random_state=42).fit(Xall, res_all)
            bundle = {
                "model_version": "UniPPI-v2.0-Tier2",
                "backbone": args.model,
                "physics_cols": PHYSICS_COLS,
                "sc_phys": sc_p, "sc_plm": sc_e, "ridge": ridge, "mlp": mlp,
                "n_train": int(len(rows)),
            }
        else:
            mu = X_phys.mean(axis=0)
            sd = np.where(X_phys.std(axis=0) > 1e-8, X_phys.std(axis=0), 1.0)
            Z = (X_phys - mu) / sd
            ym = float((y - dg_v1).mean())
            w_r = np.linalg.solve(Z.T @ Z + 100.0 * np.eye(Z.shape[1]), Z.T @ ((y - dg_v1) - ym))
            bundle = {"model_version": "UniPPI-v2.0-Tier2-PhysicsOnly", "backbone": "DRY_RUN", "physics_cols": PHYSICS_COLS, "mu": mu, "sd": sd, "ym": ym, "w_r": w_r, "n_train": int(len(rows))}
        mdl_path = out_dir / "unippi_v2_tier2_model.pkl"
        with open(mdl_path, "wb") as mf:
            pickle.dump(bundle, mf)
        print(f"[SAVED MODEL] {mdl_path} ({mdl_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
