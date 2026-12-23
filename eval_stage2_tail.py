# @file eval_stage2_tail.py
# @author Filip Halčišák (xhalci02)

import os, argparse
import numpy as np

from lsh_eval import configdataset, DATA, load, map_mh
from check_tail import with_tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage2', default='ranks_stage2_stage1_itq128_r1m_100k_k100.npy',
                    help='file name of the stage-2 ranks (Q, K2) in data/features/<dataset>/')
    ap.add_argument('--tag', default='itq128_r1m_100k', help='tag of ranks_stage1_full_<tag>.npy')
    ap.add_argument('--distractors', default='r1m_100k')
    args = ap.parse_args()
    rows = []
    for ds in ['roxford5k', 'rparis6k']:
        gnd = configdataset(ds, os.path.join(DATA, 'test'))['gnd']
        f = os.path.join(DATA, 'features', ds)
        top = np.load(os.path.join(f, args.stage2)).astype(np.int64)            # (Q, K2)
        s1 = np.load(os.path.join(f, f'ranks_stage1_full_{args.tag}.npy')).astype(np.int64)
        db, q = load(ds)
        if args.distractors:
            db = np.concatenate([db, np.load(os.path.join(DATA, 'features', args.distractors, 'db_gem.npy'))])
        assert s1.shape == (len(db), len(q)) and top.shape[0] == len(q), 'shapes do not match'
        k = top.shape[1]
        same = np.mean([len(set(top[i]) & set(s1[:k, i])) / k for i in range(len(q))]) * 100
        print(f'{ds}: stage-2 top-{k} contains {same:.1f} % of the stage-1 top-{k} (should be 100 %)')
        exact = np.argsort(-(db @ q.T), axis=0)
        M1, H1 = map_mh(with_tail(top, s1), gnd)
        M2, H2 = map_mh(with_tail(top, exact), gnd)
        print(f'{ds}: stage 2 + stage-1 tail (correct): {M1:.2f} / {H1:.2f}   '
              f'+ exact GeM tail: {M2:.2f} / {H2:.2f}   (difference {M2 - M1:+.2f} / {H2 - H1:+.2f})')
        rows.append((ds, len(db), args.stage2, args.tag, M1, H1, M2, H2))
    os.makedirs('results', exist_ok=True)
    csv = 'results/stage2_tail_fix.csv'
    new = not os.path.isfile(csv)
    with open(csv, 'a') as fh:
        if new:
            fh.write('dataset,db_size,stage2_file,stage1_tail,mAP_M,mAP_H,mAP_M_exact_tail,mAP_H_exact_tail\n')
        for r in rows:
            fh.write(','.join(f'{x:.2f}' if isinstance(x, float) else str(x) for x in r) + '\n')
    print(f'Appended to {csv}')


if __name__ == '__main__':
    main()
