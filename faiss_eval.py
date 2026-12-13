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


def load_ground_truth(dataset_name, data_root):
    gnd_path = os.path.join(data_root, dataset_name, f"gnd_{dataset_name}.pkl")

    with open(gnd_path, "rb") as f:
        cfg = pickle.load(f)

    return cfg["gnd"]


def evaluate_ranks(ranks, gnd, k_recall=1000, ranks_exact=None):
    """
    ranks: shape (N_db, N_queries) for cirtorch compute_map!
    Note: cirtorch expects (N_db, Q), whereas our saved files are (Q, N_db).
    """
    # Medium protocol: easy + hard
    gnd_med = [{"ok": np.concatenate([g["easy"], g["hard"]]), "junk": g["junk"]} for g in gnd]
    map_med, _, mp_med, _ = compute_map(ranks, gnd_med, kappas=[10])

    # Hard protocol: hard only
    gnd_hard = [{"ok": g["hard"], "junk": np.concatenate([g["junk"], g["easy"]])} for g in gnd]
    map_hard, _, mp_hard, _ = compute_map(ranks, gnd_hard, kappas=[10])

    # Recall
    Q = ranks.shape[1]
    hits = 0.0
    valid_q = 0
    for q in range(Q):
        ok = np.concatenate([np.asarray(gnd[q]["easy"], dtype=int), np.asarray(gnd[q]["hard"], dtype=int)])
        if len(ok) == 0:
            continue

        valid_q += 1
        retrieved = set(ranks[:k_recall, q].tolist())
        hits += len(retrieved.intersection(ok.tolist())) / len(ok)

    recall_k1 = hits / valid_q if valid_q > 0 else np.nan

    return {
        "mAP_M": map_med * 100,
        "mAP_H": map_hard * 100,
        "mP@10_M": mp_med[0] * 100,
        "mP@10_H": mp_hard[0] * 100,
        f"recall@{k_recall}": recall_k1 * 100,
    }


def main():
    parser = argparse.ArgumentParser(description="FAISS Baseline Evaluation")
    parser.add_argument("--dataset", type=str, default="roxford5k", choices=["roxford5k", "rparis6k"])
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--features-dir", type=str, default="data/features")
    parser.add_argument("--train-gem", type=str, default="data/features/sfm/db_gem.npy")
    parser.add_argument("--k1", type=int, default=1000, help="Shortlist size K1 for re-scoring")
    parser.add_argument("--out-csv", type=str, default="results/faiss_baseline.csv")
    args = parser.parse_args()

    feat_dir = os.path.join(args.features_dir, args.dataset)
    db_gem = np.load(os.path.join(feat_dir, "db_gem.npy")).astype(np.float32)
    q_gem = np.load(os.path.join(feat_dir, "q_gem.npy")).astype(np.float32)
    ranks_exact_path = os.path.join(feat_dir, "ranks_exact.npy")
    ranks_exact = np.load(ranks_exact_path) if os.path.exists(ranks_exact_path) else None

    gnd = load_ground_truth(args.dataset, args.data_root)
    N, D = db_gem.shape
    Q = q_gem.shape[0]
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    # Load training descriptors for IVF-PQ
    if os.path.exists(args.train_gem):
        train_gem = np.load(args.train_gem).astype(np.float32)
    else:
        print(f"Warning: SFM vectors {args.train_gem} not found, falling back to current dataset db_gem for training")
        train_gem = db_gem

    results = []

    # Exact Flat IP baseline (8192 bytes for image)
    t0 = time.perf_counter()
    index_flat = faiss.IndexFlatIP(D)
    index_flat.add(db_gem)
    t_index = time.perf_counter() - t0

    t0 = time.perf_counter()
    _, I_flat = index_flat.search(q_gem, N)
    t_search_ms = (time.perf_counter() - t0) * 1000 / Q

    metrics = evaluate_ranks(I_flat.T, gnd, k_recall=args.k1, ranks_exact=ranks_exact)
    results.append(
        {
            "dataset": args.dataset,
            "method": "FlatIP_exact",
            "bytes_per_img": D * 4,
            "nlist": 0,
            "nprobe": 0,
            "rescore": False,
            "index_time_s": round(t_index, 4),
            "latency_ms": round(t_search_ms, 3),
            **{k: round(v, 2) for k, v in metrics.items()},
        }
    )

    # IVF-PQ baselines at 8 B, 16 B, 32 B
    nlist = min(1024, max(64, int(np.sqrt(N) * 2)))
    for m_bytes in [8, 16, 32]:
        t0 = time.perf_counter()
        quantizer = faiss.IndexFlatIP(D)
        index_pq = faiss.IndexIVFPQ(quantizer, D, nlist, m_bytes, 8, faiss.METRIC_INNER_PRODUCT)
        index_pq.train(train_gem)
        index_pq.add(db_gem)
        t_index = time.perf_counter() - t0

        # Conytrols how many clusters (Voronoi cells) are searched for each query
        for nprobe in [1, 5, 10, 20, 50]:
            if nprobe > nlist:
                continue
            index_pq.nprobe = nprobe

            # Search top-K1
            t0 = time.perf_counter()
            _, I_pq = index_pq.search(q_gem, args.k1)
            t_pq_ms = (time.perf_counter() - t0) * 1000 / Q

            # Without GeM re-scoring
            full_ranks_raw = np.zeros((Q, N), dtype=np.int32)
            for q in range(Q):
                valid_ids = I_pq[q][I_pq[q] >= 0]
                seen = set(valid_ids.tolist())
                rest = [i for i in range(N) if i not in seen]
                full_ranks_raw[q] = np.concatenate([valid_ids, rest])

            m_raw = evaluate_ranks(full_ranks_raw.T, gnd, k_recall=args.k1, ranks_exact=ranks_exact)
            results.append(
                {
                    "dataset": args.dataset,
                    "method": f"IVFPQ_{m_bytes}B",
                    "bytes_per_img": m_bytes,
                    "nlist": nlist,
                    "nprobe": nprobe,
                    "rescore": False,
                    "index_time_s": round(t_index, 4),
                    "latency_ms": round(t_pq_ms, 3),
                    **{k: round(v, 2) for k, v in m_raw.items()},
                }
            )

            # With exact GeM re-scoring on top-K1
            t0 = time.perf_counter()
            full_ranks_rescore = np.zeros((Q, N), dtype=np.int32)
            for q in range(Q):
                cand_ids = I_pq[q][I_pq[q] >= 0]
                scores = db_gem[cand_ids] @ q_gem[q]
                reranked = cand_ids[np.argsort(-scores)]
                seen = set(reranked.tolist())
                rest = [i for i in range(N) if i not in seen]
                full_ranks_rescore[q] = np.concatenate([reranked, rest])

            t_rescore_ms = (time.perf_counter() - t0) * 1000 / Q

            m_res = evaluate_ranks(full_ranks_rescore.T, gnd, k_recall=args.k1, ranks_exact=ranks_exact)
            results.append(
                {
                    "dataset": args.dataset,
                    "method": f"IVFPQ_{m_bytes}B+GeM",
                    "bytes_per_img": m_bytes,
                    "nlist": nlist,
                    "nprobe": nprobe,
                    "rescore": True,
                    "index_time_s": round(t_index, 4),
                    "latency_ms": round(t_pq_ms + t_rescore_ms, 3),
                    **{k: round(v, 2) for k, v in m_res.items()},
                }
            )

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    file_exists = os.path.exists(args.out_csv)
    with open(args.out_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        if not file_exists:
            writer.writeheader()
        writer.writerows(results)

    print(f"Saved {len(results)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
