# @file itq_eval.py
# @author Filip Halčišák (xhalci02)
# @brief Evaluation of binary hashing methods for stage 1: LSH vs. PCA-sign vs. ITQ
#        at 64/128/256 bits on ROxford5k and RParis6k.
#        For every method and code length it reports mAP (Medium/Hard) of the pure
#        Hamming ranking, recall@100/1000 of the Hamming shortlist and mAP after
#        re-scoring the top-K1 candidates with the exact GeM descriptors (coarse-to-fine).
#        Training data (--train):
#          cross (default): database of the OTHER test set (ROxford <-> RParis)
#          sfm:             15k subset of retrieval-SfM-120k (as in the proposal),
#                           descriptors from extract_train.py
#        The evaluated test set is never used for training.
#        Distractors (--distractors <name>, e.g. r1m_10k from extract_gem.py) are appended
#        to the database after the test images, so the ground-truth IDs stay valid.
#        Output: results/hashing_train-<train>[_<distractors>].csv
#                data/features/<dataset>/codes_<method>_<b>_train-<train>.npy  (N, b/8) uint8
#                (codes are saved only without distractors)
#                models/<method>_<b>_train-<train set>.npz  (mu, P) for encode()

import os, time, argparse
import numpy as np

from lsh_eval import load, configdataset, DATA, TRAIN_OF, hamming_ranks, rescore, map_mh, recall_at
from hashing import encode, lsh_fit, pca_sign_fit, itq_fit, save_model

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
METHODS = {'LSH': lsh_fit, 'PCA-sign': pca_sign_fit, 'ITQ': itq_fit}
BITS = [64, 128, 256]
K1 = 1000            # size of the Hamming shortlist that is re-scored with exact GeM


def main():
    ap = argparse.ArgumentParser(description='Compare LSH / PCA-sign / ITQ binary codes.')
    ap.add_argument('--train', choices=['cross', 'sfm'], default='cross',
                    help='training data: other test set (cross) or retrieval-SfM-120k subset (sfm)')
    ap.add_argument('--distractors', default=None,
                    help='name of a descriptor folder in data/features/ appended to the database')
    args = ap.parse_args()
    distr = None
    if args.distractors:
        distr = np.load(os.path.join(DATA, 'features', args.distractors, 'db_gem.npy'))
        print(f'>> distractors {args.distractors}: {distr.shape[0]} images appended to the database')
    if args.train == 'sfm':
        sfm = np.load(os.path.join(DATA, 'features', 'sfm120k_train', 'db_gem.npy'))
        print(f'>> training on retrieval-SfM-120k: {sfm.shape[0]} descriptors')
    os.makedirs(MODELS, exist_ok=True)

    rows = []
    hdr = (f"{'dataset':10s} {'method':9s} {'bits':>4s} {'B/img':>5s} | {'M':>6s} {'H':>6s} | "
           f"{'R@100':>6s} {'R@1000':>6s} | {'M+rs':>6s} {'H+rs':>6s} | {'ms/query':>8s}")
    print(hdr)
    for ds in ['roxford5k', 'rparis6k']:
        gnd = configdataset(ds, os.path.join(DATA, 'test'))['gnd']
        db, q = load(ds)
        if distr is not None:
            db = np.concatenate([db, distr])   # distractor IDs follow the test images
        if args.train == 'sfm':
            train, train_name = sfm, 'sfm120k'
        else:
            (train, _), train_name = load(TRAIN_OF[ds]), TRAIN_OF[ds]

        # reference: exact search with the uncompressed float GeM descriptors
        t = time.perf_counter()
        ex = np.argsort(-(db @ q.T), axis=0)
        ms_ex = (time.perf_counter() - t) / len(q) * 1000
        M, H = map_mh(ex, gnd)
        print(f"{ds:10s} {'exact':9s} {'':>4s} {db.shape[1]*4:5d} | {M:6.2f} {H:6.2f} | "
              f"{recall_at(ex, gnd, 100):6.1f} {recall_at(ex, gnd, 1000):6.1f} | {'':6s} {'':6s} | "
              f"{ms_ex:8.2f}   (N = {db.shape[0]})")

        for name, fit in METHODS.items():
            for b in BITS:
                # learn the hashing model and store it for later use (encode)
                model = fit(train, b)
                save_model(os.path.join(MODELS, f'{name.lower()}_{b}_train-{train_name}.npz'), model)

                # encode database and queries, store database codes
                dbc, qc = encode(db, model), encode(q, model)
                if distr is None:
                    np.save(os.path.join(DATA, 'features', ds,
                                         f'codes_{name.lower()}_{b}_train-{args.train}.npy'), dbc)

                # Hamming ranking, then coarse-to-fine re-scoring of the top-K1
                t = time.perf_counter()
                hr = hamming_ranks(qc, dbc)            # Hamming distances + sorting
                ms = (time.perf_counter() - t) / len(qc) * 1000
                M, H = map_mh(hr, gnd)
                Mr, Hr = map_mh(rescore(hr, db, q, K1), gnd)
                r100, r1000 = recall_at(hr, gnd, 100), recall_at(hr, gnd, 1000)
                print(f"{ds:10s} {name:9s} {b:4d} {b//8:5d} | {M:6.2f} {H:6.2f} | "
                      f"{r100:6.1f} {r1000:6.1f} | {Mr:6.2f} {Hr:6.2f} | {ms:8.2f}")
                rows.append((ds, db.shape[0], name, b, b // 8, M, H, r100, r1000, Mr, Hr, ms))

    os.makedirs('results', exist_ok=True)
    csv = f'results/hashing_train-{args.train}' + (f'_{args.distractors}' if args.distractors else '') + '.csv'
    with open(csv, 'w') as f:
        f.write('dataset,db_size,method,bits,bytes,mAP_M,mAP_H,R@100,R@1000,'
                'mAP_M_rescore,mAP_H_rescore,ms_per_query\n')
        for r in rows:
            f.write(','.join(str(x) if not isinstance(x, float) else f'{x:.2f}' for x in r) + '\n')
    print(f"\nSaved: {csv}, codes in data/features/<dataset>/codes_*.npy, "
          f"models in models/.")
    print("M, H = mAP of the Hamming ranking; R@K = recall@K (Medium); "
          "M+rs, H+rs = mAP after GeM re-scoring of the top-1000; "
          "ms/query = search time (exact: float dot products + sorting, codes: Hamming + sorting).")


if __name__ == '__main__':
    main()