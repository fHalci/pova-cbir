# @file check_tail.py
# @author Filip Halčišák (xhalci02)
# @brief Sanity check of the evaluation of a stage-1 shortlist: the top-K2 of the stage-1
#        ranking is kept and the rest of the ranking (needed for mAP) is filled either with
#        the stage-1 order (correct) or with the exact GeM order (optimistic: images missed
#        by stage 1 are brought back by exact search). Prints mAP of both variants.
#        Needs ranks_stage1_full_<tag>.npy from stage1.py.

import os, argparse
import numpy as np

from lsh_eval import configdataset, DATA, load, map_mh


def with_tail(top, tail):
    """Ranking (N, Q): top (Q, K) first, then the remaining IDs in the order of tail (N, Q)."""
    out = np.empty_like(tail)
    for i in range(top.shape[0]):
        rest = tail[:, i][~np.isin(tail[:, i], top[i])]
        out[:, i] = np.concatenate([top[i], rest])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='itq256_r1m_100k')
    ap.add_argument('--distractors', default='r1m_100k')
    ap.add_argument('--k2', type=int, default=100)
    args = ap.parse_args()
    for ds in ['roxford5k', 'rparis6k']:
        gnd = configdataset(ds, os.path.join(DATA, 'test'))['gnd']
        f = os.path.join(DATA, 'features', ds)
        s1 = np.load(os.path.join(f, f'ranks_stage1_full_{args.tag}.npy')).astype(np.int64)
        db, q = load(ds)
        if args.distractors:
            db = np.concatenate([db, np.load(os.path.join(DATA, 'features', args.distractors, 'db_gem.npy'))])
        exact = np.argsort(-(db @ q.T), axis=0)
        top = s1[:args.k2].T
        M1, H1 = map_mh(with_tail(top, s1), gnd)
        M2, H2 = map_mh(with_tail(top, exact), gnd)
        print(f'{ds}: top-{args.k2} of stage 1 + stage-1 tail: {M1:.2f} / {H1:.2f}   '
              f'+ exact GeM tail: {M2:.2f} / {H2:.2f}   (difference {M2 - M1:+.2f} / {H2 - H1:+.2f})')


if __name__ == '__main__':
    main()
