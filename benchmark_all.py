import argparse
import csv
import os
import pickle
import sys
import time

import faiss
import numpy as np

CIRTORCH_ROOT = os.path.expanduser("~/cnnimageretrieval-pytorch")
sys.path.insert(0, CIRTORCH_ROOT)
from cirtorch.utils.evaluate import compute_map

POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def pad_ranks_to_full(ranks_qk, n_db):
    Q = len(ranks_qk)
    full_ranks = np.zeros((Q, n_db), dtype=np.int32)
    all_ids = np.arange(n_db, dtype=np.int32)

    for q in range(Q):
        top = np.asarray(ranks_qk[q], dtype=np.int32)
        if len(top) >= n_db:
            full_ranks[q] = top[:n_db]
            continue

        k_len = len(top)
        mask = np.ones(n_db, dtype=bool)

        if k_len > 0:
            mask[top] = False
            full_ranks[q, :k_len] = top

        full_ranks[q, k_len:] = all_ids[mask]

    return full_ranks


def l2_normalize(x, axis=-1, eps=1e-12):
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)


def encode_npz(X, model_path):
    """Encodes float32 GeM vectors using saved .npz LSH / PCA-sign / ITQ model."""
    with np.load(model_path, allow_pickle=True) as m:
        mu = m["mu"].astype(np.float32) if "mu" in m else np.zeros((1, X.shape[1]), dtype=np.float32)
        P = m["P"].astype(np.float32)

        return np.packbits(((X - mu) @ P) > 0, axis=1)


def load_ground_truth(dataset_name, data_root):
    base_ds = dataset_name.split("_")[0]

    for sub in [base_ds, os.path.join("test", base_ds)]:
        p = os.path.join(data_root, sub, f"gnd_{base_ds}.pkl")
        if os.path.exists(p):
            with open(p, "rb") as f:
                return pickle.load(f)["gnd"]

    raise FileNotFoundError(f"Ground truth for {dataset_name} not found in {data_root}")


def evaluate_ranks(ranks_qn, gnd, n_db, k_recall=1000, ranks_exact=None):
    full_qn = pad_ranks_to_full(ranks_qn, n_db)
    ranks_nq = full_qn.T

    gnd_med = [
        {"ok": np.concatenate([np.asarray(g["easy"]), np.asarray(g["hard"])]), "junk": np.asarray(g["junk"])}
        for g in gnd
    ]
    map_med, _, mp_med, _ = compute_map(ranks_nq, gnd_med, kappas=[10])

    gnd_hard = [
        {"ok": np.asarray(g["hard"]), "junk": np.concatenate([np.asarray(g["junk"]), np.asarray(g["easy"])])}
        for g in gnd
    ]
    map_hard, _, mp_hard, _ = compute_map(ranks_nq, gnd_hard, kappas=[10])

    recall_k1 = np.nan
    Q = len(ranks_qn)
    hits = 0.0
    valid_q = 0
    for q in range(Q):
        ok = np.concatenate([np.asarray(gnd[q]["easy"], dtype=int), np.asarray(gnd[q]["hard"], dtype=int)])
        if len(ok) == 0:
            continue

        valid_q += 1
        top_q = np.asarray(ranks_qn[q], dtype=np.int32)[:k_recall]
        retrieved = set(top_q.tolist())
        hits += len(retrieved.intersection(ok.tolist())) / len(ok)

    recall_k1 = (hits / valid_q) * 100.0 if valid_q > 0 else np.nan

    return {
        "mAP_M": round(map_med * 100, 2),
        "mAP_H": round(map_hard * 100, 2),
        "mP@10_M": round(mp_med[0] * 100, 2),
        "mP@10_H": round(mp_hard[0] * 100, 2),
        f"recall@{k_recall}": round(recall_k1, 2) if not np.isnan(recall_k1) else "",
    }


def run_stage1_hamming(q_gem, db_gem, q_codes, db_codes, k1):
    """Hamming shortlist + exact GeM re-scoring."""
    Q, N = q_gem.shape[0], db_gem.shape[0]
    k1_eff = min(k1, N)
    ranks = np.zeros((Q, k1_eff), dtype=np.int32)

    t0 = time.perf_counter()
    for q in range(Q):
        hamming = POPCNT_LUT[np.bitwise_xor(db_codes, q_codes[q])].sum(axis=1)
        shortlist = np.argpartition(hamming, k1_eff - 1)[:k1_eff]
        scores = db_gem[shortlist] @ q_gem[q]
        ranks[q] = shortlist[np.argsort(-scores)]

    latency_ms = (time.perf_counter() - t0) * 1000 / Q
    return ranks, latency_ms


def apply_stage2_rerank(stage1_ranks, q_gem, db_gem, s2_lookup_ranks, s2_lookup_inliers, k2=50, min_inliers=10):
    Q, K1 = stage1_ranks.shape
    k2_eff = min(k2, K1)
    reranked_all = np.zeros_like(stage1_ranks)

    t0 = time.perf_counter()
    for q in range(Q):
        inl_map = {int(idx): int(inl) for idx, inl in zip(s2_lookup_ranks[q], s2_lookup_inliers[q])}
        top_k2 = stage1_ranks[q, :k2_eff]

        verified = [int(i) for i in top_k2 if inl_map.get(int(i), 0) >= min_inliers]
        verified.sort(key=lambda i: (-inl_map[i], -float(db_gem[i] @ q_gem[q])))
        ver_set = set(verified)
        unverified = [int(i) for i in top_k2 if int(i) not in ver_set]

        reranked_all[q] = np.concatenate([verified, unverified, stage1_ranks[q, k2_eff:]])

    s2_ms = (time.perf_counter() - t0) * 1000 / Q
    return reranked_all, s2_ms


def main():
    # fmt: off
    parser = argparse.ArgumentParser(description="Benchmark CLIP vs FAISS vs Custom")
    parser.add_argument("--dataset", type=str, default="rparis6k", choices=["roxford5k", "rparis6k"])
    parser.add_argument("--use-r1m", action="store_true", help="Append +10k R1M distractors")
    parser.add_argument("--features-dir", type=str, default="data/features")
    parser.add_argument("--models-dir", type=str, default="data/models")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--k1", type=int, default=1000)
    parser.add_argument("--k2", type=int, default=50)
    parser.add_argument("--min-inliers", type=int, default=10)
    parser.add_argument("--out-csv", type=str, default="results/benchmark_summary.csv")
    args = parser.parse_args()

    # fmt: on

    feat_dir = os.path.join(args.features_dir, args.dataset)
    train_tag = "sfm120k"
    ds_label = f"{args.dataset}+10k" if args.use_r1m else args.dataset

    db_gem = np.load(os.path.join(feat_dir, "db_gem.npy")).astype(np.float32)
    q_gem = np.load(os.path.join(feat_dir, "q_gem.npy")).astype(np.float32)
    ranks_exact_p = os.path.join(feat_dir, "ranks_exact.npy")
    ranks_exact = np.load(ranks_exact_p) if (os.path.exists(ranks_exact_p) and not args.use_r1m) else None

    if args.use_r1m:
        r1m_dir = os.path.join(args.features_dir, "r1m_10k")
        db_gem = np.vstack([db_gem, np.load(os.path.join(r1m_dir, "db_gem.npy")).astype(np.float32)])

    gnd = load_ground_truth(args.dataset, args.data_root)
    N, D = db_gem.shape
    Q = q_gem.shape[0]
    rows = []

    # CLIP Baseline
    # 512 dim float32 feature vectors = 2048 B per image
    db_clip_p = os.path.join(feat_dir, "db_clip.npy")
    q_clip_p = os.path.join(feat_dir, "q_clip.npy")
    r1m_clip_p = os.path.join(args.features_dir, "r1m_10k", "db_clip.npy")
    if os.path.exists(db_clip_p) and os.path.exists(q_clip_p) and (not args.use_r1m or os.path.exists(r1m_clip_p)):
        db_clip = np.load(db_clip_p).astype(np.float32)
        q_clip = np.load(q_clip_p).astype(np.float32)

        if args.use_r1m:
            db_clip = np.vstack(
                [db_clip, np.load(os.path.join(args.features_dir, "r1m_10k", "db_clip.npy")).astype(np.float32)]
            )

        t0 = time.perf_counter()
        ranks_clip = np.argsort(-(q_clip @ db_clip.T), axis=1).astype(np.int32)
        lat_ms = (time.perf_counter() - t0) * 1000 / Q
        rows.append(
            {
                "dataset": ds_label,
                "pipeline": "Baseline",
                "method": "CLIP_ViT-B-16",
                "bits": db_clip.shape[1] * 32,
                "ram_bytes": db_clip.shape[1] * 4,
                "stage2": False,
                "latency_ms": round(lat_ms, 3),
                **evaluate_ranks(ranks_clip, gnd, N, args.k1, ranks_exact),
            }
        )

    # Exact GeM Reference
    # 2048 dim float32 feature vectors = 8192 B per image
    t0 = time.perf_counter()
    ranks_gem = np.argsort(-(q_gem @ db_gem.T), axis=1).astype(np.int32)
    lat_ms = (time.perf_counter() - t0) * 1000 / Q

    if ranks_exact is None:
        ranks_exact = ranks_gem[:, : args.k1]

    rows.append(
        {
            "dataset": ds_label,
            "pipeline": "Reference",
            "method": "Exact_GeM",
            "bits": D * 32,
            "ram_bytes": D * 4,
            "stage2": False,
            "latency_ms": round(lat_ms, 3),
            **evaluate_ranks(ranks_gem, gnd, N, args.k1, ranks_exact),
        }
    )

    # FAISS IVF-PQ + GeM Re-scoring (8B, 16B, 32B per image)
    nlist = min(256, max(32, int(np.sqrt(N))))
    for m_bytes in [8, 16, 32]:
        quantizer = faiss.IndexFlatIP(D)
        pq = faiss.IndexIVFPQ(quantizer, D, nlist, m_bytes, 8, faiss.METRIC_INNER_PRODUCT)
        pq.train(db_gem)
        pq.add(db_gem)
        pq.nprobe = 10

        t0 = time.perf_counter()
        _, I_pq = pq.search(q_gem, min(args.k1, N))
        ranks_faiss = []

        for q in range(Q):
            cands = I_pq[q][I_pq[q] >= 0]
            scores = db_gem[cands] @ q_gem[q]
            reranked = cands[np.argsort(-scores)]
            ranks_faiss.append(reranked)

        lat_ms = (time.perf_counter() - t0) * 1000 / Q

        rows.append(
            {
                "dataset": ds_label,
                "pipeline": "FAISS",
                "method": f"IVFPQ_{m_bytes*8}b+GeM",
                "bits": m_bytes * 8,
                "ram_bytes": m_bytes,
                "stage2": False,
                "latency_ms": round(lat_ms, 3),
                **evaluate_ranks(ranks_faiss, gnd, N, args.k1, ranks_exact),
            }
        )

    # Load Stage 2 lookup table (precomputed RANSAC inliers)
    s2_r_name = "ranks_stage2_exact_r1m_10k_k100.npy" if args.use_r1m else "ranks_stage2_exact_k100.npy"
    s2_i_name = "inliers_stage2_exact_r1m_10k_k100.npy" if args.use_r1m else "inliers_stage2_exact_k100.npy"
    has_s2 = os.path.exists(os.path.join(feat_dir, s2_r_name))
    if has_s2:
        s2_lookup_r = np.load(os.path.join(feat_dir, s2_r_name))
        s2_lookup_i = np.load(os.path.join(feat_dir, s2_i_name))

    # Custom Pipelines: LSH, PCA-sign, ITQ (64, 128, 256 bits) w/o and w/ Stage 2
    for hash_name in ["lsh", "pca-sign", "itq"]:
        for bits in [64, 128, 256]:
            model_p = os.path.join(args.models_dir, f"{hash_name}_{bits}_train-{train_tag}.npz")
            codes_p = os.path.join(feat_dir, f"codes_{hash_name}_{bits}_train-{train_tag}.npy")
            if not os.path.exists(model_p):
                continue

            db_codes = (
                np.load(codes_p)
                if os.path.exists(codes_p)
                else encode_npz(db_gem[: len(db_gem) - (10000 if args.use_r1m else 0)], model_p)
            )
            if args.use_r1m:
                r1m_codes_p = os.path.join(
                    args.features_dir, "r1m_10k", f"codes_{hash_name}_{bits}_train-{train_tag}.npy"
                )
                r1m_codes = (
                    np.load(r1m_codes_p) if os.path.exists(r1m_codes_p) else encode_npz(db_gem[-10000:], model_p)
                )
                db_codes = np.vstack([db_codes, r1m_codes])

            q_codes = encode_npz(q_gem, model_p)

            # Stage 1 only
            s1_ranks, s1_ms = run_stage1_hamming(q_gem, db_gem, q_codes, db_codes, args.k1)
            rows.append(
                {
                    "dataset": ds_label,
                    "pipeline": "Custom_Stage1",
                    "method": f"{hash_name.upper()}_{bits}b+GeM",
                    "bits": bits,
                    "ram_bytes": bits // 8,
                    "stage2": False,
                    "latency_ms": round(s1_ms, 3),
                    **evaluate_ranks(s1_ranks, gnd, N, args.k1, ranks_exact),
                }
            )

            # Stage 1 and Stage 2
            if has_s2:
                s2_ranks, s2_ms = apply_stage2_rerank(
                    s1_ranks,
                    q_gem,
                    db_gem,
                    s2_lookup_r,
                    s2_lookup_i,
                    k2=args.k2,
                    min_inliers=args.min_inliers,
                )
                rows.append(
                    {
                        "dataset": ds_label,
                        "pipeline": "Custom_2Stage",
                        "method": f"{hash_name.upper()}_{bits}b+GeM+RANSAC",
                        "bits": bits,
                        "ram_bytes": bits // 8,
                        "stage2": True,
                        "latency_ms": round(s1_ms + s2_ms, 3),
                        **evaluate_ranks(s2_ranks, gnd, N, args.k1, ranks_exact),
                    }
                )

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    file_exists = os.path.exists(args.out_csv)
    with open(args.out_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)

    print(f"Appended {len(rows)} benchmark rows for {ds_label} to {args.out_csv}")


if __name__ == "__main__":
    main()
