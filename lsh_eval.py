# @file lsh_eval.py
# @author Filip Halčišák (xhalci02)
# @brief LSH baseline for stage 1 and shared evaluation utilities.
#        Random-projection LSH codes -> Hamming search on ROxford5k / RParis6k.
#        Reports mAP (Medium/Hard) of the pure Hamming ranking, recall@100/1000 of the
#        Hamming shortlist, mAP after re-scoring the top-1000 with the exact GeM
#        descriptors (coarse-to-fine) and the search time per query.
#        The LSH mean mu is computed on the OTHER test set (ROxford <-> RParis),
#        so nothing is learned from the evaluated data.
#        The functions load, hamming_ranks, rescore, map_mh and recall_at are also
#        used by itq_eval.py.
# @note  mAP is computed with compute_map from cirtorch (cnnimageretrieval-pytorch,
#        MIT License), following the revisited Oxford/Paris protocol.

import os, sys, time
import numpy as np

CIRTORCH = os.path.expanduser('~/cnnimageretrieval-pytorch')
sys.path.insert(0, CIRTORCH)
from cirtorch.datasets.testdataset import configdataset
from cirtorch.utils.evaluate import compute_map

from hashing import lsh_fit, encode

DATA = os.path.join(CIRTORCH, 'data')
TRAIN_OF = {'roxford5k': 'rparis6k', 'rparis6k': 'roxford5k'}   # cross-dataset training


def load(ds):
    """Load database and query GeM descriptors of a dataset: (N, 2048), (Q, 2048) float32."""
    d = os.path.join(DATA, 'features', ds)
    return np.load(os.path.join(d, 'db_gem.npy')), np.load(os.path.join(d, 'q_gem.npy'))


# ---------- Hamming search ----------
def hamming_dist(qcode, dbcodes):
    """Hamming distances between one query code (b/8,) and all database codes (N, b/8)."""
    return np.bitwise_count(np.bitwise_xor(dbcodes, qcode)).sum(axis=1)


def hamming_ranks(qcodes, dbcodes):
    """Full ranking (N, Q) in the cirtorch format: column i = image IDs for query i."""
    ranks = np.empty((dbcodes.shape[0], qcodes.shape[0]), dtype=np.int64)
    for i, qc in enumerate(qcodes):
        ranks[:, i] = np.argsort(hamming_dist(qc, dbcodes), kind='stable')
    return ranks


def rescore(ranks, db, q, K1):
    """Coarse-to-fine: re-order the top-K1 Hamming candidates by exact GeM cosine similarity."""
    out = ranks.copy()
    for i in range(q.shape[0]):
        cand = ranks[:K1, i]
        sims = db[cand] @ q[i]
        out[:K1, i] = cand[np.argsort(-sims, kind='stable')]
    return out


# ---------- evaluation ----------
def map_mh(ranks, gnd):
    """mAP for the Medium and Hard protocols (in %), same as compute_map_and_print in cirtorch."""
    gM = [{'ok': np.concatenate([g['easy'], g['hard']]), 'junk': np.concatenate([g['junk']])} for g in gnd]
    gH = [{'ok': np.concatenate([g['hard']]), 'junk': np.concatenate([g['junk'], g['easy']])} for g in gnd]
    return 100 * compute_map(ranks, gM)[0], 100 * compute_map(ranks, gH)[0]


def recall_at(ranks, gnd, K):
    """Medium protocol: fraction of positives (easy + hard) within the top-K results (in %)."""
    r = []
    for i, g in enumerate(gnd):
        pos = np.concatenate([g['easy'], g['hard']])
        r.append(np.isin(pos, ranks[:K, i]).mean())
    return 100 * float(np.mean(r))


def main():
    print(f"{'dataset':10s} {'method':14s} {'B/img':>5s} | {'M':>6s} {'H':>6s} | "
          f"{'R@100':>6s} {'R@1000':>6s} | {'M+rs':>6s} {'H+rs':>6s} | {'ms/query':>8s}")
    for ds in ['roxford5k', 'rparis6k']:
        cfg = configdataset(ds, os.path.join(DATA, 'test'))
        gnd = cfg['gnd']
        db, q = load(ds)
        train, _ = load(TRAIN_OF[ds])

        # reference: exact search with the uncompressed float GeM descriptors
        ex = np.argsort(-(db @ q.T), axis=0)
        M, H = map_mh(ex, gnd)
        print(f"{ds:10s} {'exact GeM':14s} {db.shape[1]*4:5d} | {M:6.2f} {H:6.2f} | "
              f"{recall_at(ex, gnd, 100):6.1f} {recall_at(ex, gnd, 1000):6.1f} | {'':6s} {'':6s} |")

        for b in [64, 128, 256]:
            model = lsh_fit(train, b)
            dbc, qc = encode(db, model), encode(q, model)
            t = time.perf_counter()
            hr = hamming_ranks(qc, dbc)            # Hamming distances + sorting
            ms = (time.perf_counter() - t) / len(qc) * 1000
            M, H = map_mh(hr, gnd)
            Mr, Hr = map_mh(rescore(hr, db, q, 1000), gnd)
            print(f"{ds:10s} {'LSH '+str(b)+' b':14s} {b//8:5d} | {M:6.2f} {H:6.2f} | "
                  f"{recall_at(hr, gnd, 100):6.1f} {recall_at(hr, gnd, 1000):6.1f} | "
                  f"{Mr:6.2f} {Hr:6.2f} | {ms:8.2f}")
    print("\nM, H = mAP of the Hamming ranking; R@K = recall@K (Medium); "
          "M+rs, H+rs = mAP after GeM re-scoring of the top-1000; ms/query = Hamming search + sorting.")


if __name__ == '__main__':
    main()