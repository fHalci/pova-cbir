# @file ablation_stage1.py
# @author Filip Halčišák (xhalci02)
# @brief Final ablations of stage 1 on ROxford5k / RParis6k (optionally + distractors).
#        --part variance: LSH / PCA-sign / ITQ at 64/128/256 bits trained on 5 random 90 %
#                         subsets of the SfM-120k descriptors (seed = subset + LSH / ITQ
#                         randomness) -> mean and std of mAP, R@K1 and mAP after re-scoring.
#        --part k1:       ITQ (models/itq_<b>_train-sfm120k.npz), K1 in 100 ... 10000:
#                         recall@K1, mAP after GeM re-scoring, time per query of the online
#                         stage 1 (Hamming top-K1 + disk read + re-scoring, as stage1.py).
#        Hamming ties are broken randomly (a stable sort would favour low IDs = test images).
#        Output: results/ablation_variance[_<distr>].csv, results/ablation_k1[_<distr>].csv

import os, time, argparse
import numpy as np

from lsh_eval import configdataset, DATA, load, hamming_dist, rescore, map_mh, recall_at
from hashing import lsh_fit, pca_sign_fit, itq_fit, encode, load_model
from stage1 import DiskVectors, HammingIndex, MODELS

BITS = [64, 128, 256]
K1 = 1000
K2 = 100
K1_LIST = [100, 200, 500, 1000, 2000, 5000, 10000]
DATASETS = ['roxford5k', 'rparis6k']


def hamming_ranks_random(qc, dbc, seed=0):
    """Full Hamming ranking (N, Q); equal distances are ordered randomly."""
    rng = np.random.default_rng(seed)
    N = len(dbc)
    ranks = np.empty((N, len(qc)), dtype=np.int64)
    for i, c in enumerate(qc):
        key = hamming_dist(c, dbc).astype(np.int64) * N + rng.permutation(N)
        ranks[:, i] = np.argsort(key)
    return ranks


def load_db(ds, distractors):
    db, q = load(ds)
    if distractors:
        db = np.concatenate([db, np.load(os.path.join(DATA, 'features', distractors, 'db_gem.npy'))])
    return db, q


def write_csv(path, header, rows):
    os.makedirs('results', exist_ok=True)
    with open(path, 'w') as f:
        f.write(header + '\n')
        for r in rows:
            f.write(','.join(f'{x:.3f}' if isinstance(x, float) else str(x) for x in r) + '\n')
    print(f'\nSaved: {path}')


# ---------------------------------------------------------------- part 1: training variance
def part_variance(args, tag):
    sfm = np.load(os.path.join(DATA, 'features', 'sfm120k_train', 'db_gem.npy'))
    n_sub = int(0.9 * len(sfm))
    data = {ds: (configdataset(ds, os.path.join(DATA, 'test'))['gnd'],) + load_db(ds, args.distractors)
            for ds in DATASETS}
    rows = []
    for s in range(args.seeds):
        sub = sfm[np.random.default_rng(s).choice(len(sfm), n_sub, replace=False)]
        t = time.time()
        for b in BITS:
            models = {'LSH': lsh_fit(sub, b, seed=s), 'PCA-sign': pca_sign_fit(sub, b),
                      'ITQ': itq_fit(sub, b, seed=s)}
            for name, model in models.items():
                for ds, (gnd, db, q) in data.items():
                    hr = hamming_ranks_random(encode(q, model), encode(db, model), seed=s)
                    M, H = map_mh(hr, gnd)
                    Mr, Hr = map_mh(rescore(hr, db, q, K1), gnd)
                    rows.append((ds, len(db), name, b, s, M, H, recall_at(hr, gnd, K1), Mr, Hr))
        print(f'   seed {s}: done in {time.time() - t:.0f} s')

    write_csv(f'results/ablation_variance{tag}.csv',
              'dataset,db_size,method,bits,seed,mAP_M,mAP_H,R@K1,mAP_M_rescore,mAP_H_rescore', rows)
    R = np.array([r[5:] for r in rows])
    keys = [(r[0], r[2], r[3]) for r in rows]
    print(f"\nmean ± std over {args.seeds} training subsets (K1 = {K1}):")
    print(f"{'dataset':10s} {'method':8s} {'bits':>4s} | {'M':>12s} {'H':>12s} | {'R@K1':>12s} | "
          f"{'M+rs':>12s} {'H+rs':>12s}")
    for k in dict.fromkeys(keys):
        m = np.array([kk == k for kk in keys])
        mu, sd = R[m].mean(0), R[m].std(0, ddof=1)
        print(f'{k[0]:10s} {k[1]:8s} {k[2]:4d} | ' +
              ' '.join(f'{a:6.2f} ±{e:4.2f}' for a, e in zip(mu[:2], sd[:2])) + ' | ' +
              f'{mu[2]:6.2f} ±{sd[2]:4.2f} | ' +
              ' '.join(f'{a:6.2f} ±{e:4.2f}' for a, e in zip(mu[3:], sd[3:])))


# ---------------------------------------------------------------- part 2: K1 sweep
def part_k1(args, tag):
    rows = []
    print(f"{'dataset':10s} {'method':8s} {'K1':>6s} | {'R@K1':>6s} | {'M+rs':>6s} {'H+rs':>6s} | "
          f"{'ms hamming':>10s} {'ms disk':>8s} {'ms rescore':>10s} {'ms total':>8s}")
    for ds in DATASETS:
        gnd = configdataset(ds, os.path.join(DATA, 'test'))['gnd']
        db, q = load_db(ds, args.distractors)
        N = len(db)

        # reference: exact search over all float descriptors in RAM
        T = []
        for i in range(len(q)):
            t = time.perf_counter()
            s = db @ q[i]
            np.argpartition(-s, K2)[:K2]
            T.append((time.perf_counter() - t) * 1000)
        ex = np.argsort(-(db @ q.T), axis=0)
        M, H = map_mh(ex, gnd)
        print(f"{ds:10s} {'exact':8s} {'':>6s} | {'':>6s} | {M:6.2f} {H:6.2f} | "
              f"{'':>10s} {'':>8s} {'':>10s} {np.median(T):8.2f}   (N = {N})")
        rows.append((ds, N, 'exact', 2048, N, 100.0, M, H, 0.0, 0.0, 0.0, float(np.median(T))))

        paths = [os.path.join(DATA, 'features', ds, 'db_gem.npy')]
        if args.distractors:
            paths.append(os.path.join(DATA, 'features', args.distractors, 'db_gem.npy'))
        vecs = DiskVectors(paths)
        for _ in vecs.iter_chunks():                                 # warm the OS page cache,
            pass                                                     # same conditions for all K1
        for b in BITS:
            model = load_model(os.path.join(MODELS, f'itq_{b}_train-sfm120k.npz'))
            dbc, qc = encode(db, model), encode(q, model)
            hr = hamming_ranks_random(qc, dbc)
            index = HammingIndex(dbc)
            for k1 in [k for k in K1_LIST if k < N]:
                # accuracy: re-scored top-K1 first, the rest in Hamming order
                Mr, Hr = map_mh(rescore(hr, db, q, k1), gnd)
                r = recall_at(hr, gnd, k1)
                # time of the online stage 1, one query at a time (as stage1.py)
                T = {'hamming': [], 'disk': [], 'rescore': []}
                for i in range(len(q)):
                    t0 = time.perf_counter()
                    cand, _ = index.topk(qc[i], k1)
                    t1 = time.perf_counter()
                    cv = vecs.get(cand)
                    t2 = time.perf_counter()
                    s = cv @ q[i]
                    np.argsort(-s)
                    t3 = time.perf_counter()
                    for key, dt in zip(T, (t1 - t0, t2 - t1, t3 - t2)):
                        T[key].append(dt * 1000)
                med = [float(np.median(v)) for v in T.values()]
                print(f"{ds:10s} {'ITQ ' + str(b):8s} {k1:6d} | {r:6.1f} | {Mr:6.2f} {Hr:6.2f} | "
                      f"{med[0]:10.2f} {med[1]:8.2f} {med[2]:10.2f} {sum(med):8.2f}")
                rows.append((ds, N, 'ITQ', b, k1, r, Mr, Hr, *med, sum(med)))

    write_csv(f'results/ablation_k1{tag}.csv',
              'dataset,db_size,method,bits,K1,R@K1,mAP_M_rescore,mAP_H_rescore,'
              'ms_hamming,ms_disk,ms_rescore,ms_total', rows)
    print('Times: median per query; disk reads may be served from the OS page cache.')


def main():
    ap = argparse.ArgumentParser(description='Final ablations of stage 1.')
    ap.add_argument('--part', choices=['variance', 'k1'], required=True)
    ap.add_argument('--distractors', default=None, help='e.g. r1m_100k')
    ap.add_argument('--seeds', type=int, default=5)
    args = ap.parse_args()
    tag = f'_{args.distractors}' if args.distractors else ''
    if args.part == 'variance':
        part_variance(args, tag)
    else:
        part_k1(args, tag)


if __name__ == '__main__':
    main()