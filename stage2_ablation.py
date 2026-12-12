# @file stage2_ablation.py
# @author Matej Koscelnik (xkosce01)
# @brief T4 #41 & T5 #35: Speedup and 1-pair vs 3-point RANSAC ablation on
#        ROxford5k and RParis6k (exact shortlist, K2=100, min_inliers in {8, 12}).
#        Outputs:
#          results/stage2_speed_ablation.csv
#          results/stage2_speed_ablation.png

import argparse
import os
import re
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from extract_sift import DiskSIFT
from geom_verify import to_rootsift, verify_pair
from lsh_eval import DATA, configdataset, load, map_mh
from stage2 import mp_at_k, rerank_shortlist


VARIANTS = [
    ('slow_3pt_1000', 'own',      False, 1000, 0),
    ('fast_3pt_1000', 'own_fast', True,  1000, 8),
    ('fast_3pt_750',  'own_fast', True,  750,  8),
    ('fast_3pt_500',  'own_fast', True,  500,  8),
    ('1pair_1000',    '1pair',    True,  1000, 8),
    ('1pair_500',     '1pair',    True,  500,  8),
]


def run_ablation(datasets, k2=100, min_inliers_list=(8, 12), ratio=0.8, thresh=15.0, max_iters=500):
    rows = []
    for ds in datasets:
        cfg = configdataset(ds, os.path.join(DATA, 'test'))
        gnd = cfg['gnd']
        sift_dir = os.path.join(DATA, 'features', ds, 'sift')
        db_sift = DiskSIFT(sift_dir, prefix='db')
        q_sift = DiskSIFT(sift_dir, prefix='q')

        db_gem, q_gem = load(ds)
        full_base = np.argsort(-(db_gem @ q_gem.T), axis=0).astype(np.int64)
        shortlist = full_base[:k2, :].T.copy()
        nq = shortlist.shape[0]

        m0, h0 = map_mh(full_base, gnd)
        mp10_m0, mp10_h0 = mp_at_k(full_base, gnd, k=10)
        print(f'\n>> {ds} baseline (K2=0): mAP M/H = {m0:.2f} / {h0:.2f} | mP@10 = {mp10_m0:.2f} / {mp10_h0:.2f}')

        q_raw = [q_sift.get(qi) for qi in range(nq)]
        slow_total = None

        for vname, method, fast_match, max_kp, bail in VARIANTS:
            q_feats = [(kp[:max_kp], to_rootsift(desc[:max_kp])) for kp, desc in q_raw]

            # Warm-up
            for j in range(min(5, k2)):
                dkp, ddesc = db_sift.get(int(shortlist[0, j]))
                verify_pair(
                    q_feats[0][0], q_feats[0][1],
                    dkp[:max_kp], to_rootsift(ddesc[:max_kp]),
                    ratio=ratio, thresh=thresh, max_iters=max_iters,
                    method=method, fast_match=fast_match, min_inliers_bail=bail, seed=j
                )

            inliers = np.zeros((nq, k2), dtype=np.int32)
            t_load = np.zeros(nq, dtype=np.float64)
            t_match = np.zeros(nq, dtype=np.float64)
            t_ransac = np.zeros(nq, dtype=np.float64)

            for qi in range(nq):
                q_kp, q_rs = q_feats[qi]
                tl = tm = tr = 0.0
                for j in range(k2):
                    did = int(shortlist[qi, j])
                    t0 = time.perf_counter()
                    dkp, ddesc = db_sift.get(did)
                    if max_kp < len(dkp):
                        dkp = dkp[:max_kp]
                        ddesc = ddesc[:max_kp]
                    drs = to_rootsift(ddesc)
                    t1 = time.perf_counter()

                    res = verify_pair(
                        q_kp, q_rs, dkp, drs,
                        ratio=ratio, thresh=thresh, max_iters=max_iters,
                        method=method, fast_match=fast_match, min_inliers_bail=bail,
                        seed=qi * 1000 + j
                    )
                    tl += (t1 - t0) * 1000.0
                    tm += res['t_match_ms']
                    tr += res['t_ransac_ms']
                    inliers[qi, j] = res['n_inliers']
                t_load[qi] = tl
                t_match[qi] = tm
                t_ransac[qi] = tr

            med_load = float(np.median(t_load))
            med_match = float(np.median(t_match))
            med_ransac = float(np.median(t_ransac))
            med_total = med_load + med_match + med_ransac
            if slow_total is None:
                slow_total = med_total
            speedup = slow_total / max(1e-6, med_total)

            for min_inl in min_inliers_list:
                full_reranked = full_base.copy()
                for qi in range(nq):
                    new_head, _ = rerank_shortlist(shortlist[qi], inliers[qi], min_inl)
                    full_reranked[:k2, qi] = new_head
                m, h = map_mh(full_reranked, gnd)
                mp_m, mp_h = mp_at_k(full_reranked, gnd, k=10)
                print(f'   {vname:14s} min_inl={min_inl:2d} | mAP M/H={m:5.2f}/{h:5.2f} | '
                      f'med ms: load={med_load:5.1f} match={med_match:6.1f} ransac={med_ransac:6.1f} '
                      f'total={med_total:6.1f} ({speedup:4.1f}x)')
                rows.append((ds, vname, method, max_kp, k2, min_inl, m, h, mp_m, mp_h,
                             med_load, med_match, med_ransac, med_total, speedup))
    return rows


def plot_ablation(rows, out_png, min_inl=8):
    fig, (ax_lat, ax_map) = plt.subplots(1, 2, figsize=(13, 4.8))

    rox = [r for r in rows if r[0] == 'roxford5k' and r[5] == min_inl]
    rpa = [r for r in rows if r[0] == 'rparis6k' and r[5] == min_inl]

    if rox:
        names = [r[1] for r in rox]
        loads = np.array([r[10] for r in rox])
        matches = np.array([r[11] for r in rox])
        ransacs = np.array([r[12] for r in rox])
        speedups = [r[14] for r in rox]
        x = np.arange(len(names))

        ax_lat.bar(x, loads, label='Disk load + RootSIFT', color='#4c72b0')
        ax_lat.bar(x, matches, bottom=loads, label='RootSIFT match', color='#dd8452')
        ax_lat.bar(x, ransacs, bottom=loads + matches, label='RANSAC', color='#55a868')
        for xi, tot, sp in zip(x, loads + matches + ransacs, speedups):
            ax_lat.text(xi, tot + 40, f'{tot:.0f} ms\n({sp:.1f}x)', ha='center', va='bottom', fontsize=8)
        ax_lat.set_xticks(x)
        ax_lat.set_xticklabels(names, rotation=20, ha='right', fontsize=8)
        ax_lat.set_ylabel('Median latency (ms / query)')
        ax_lat.set_title('Stage 2 Latency Breakdown (ROxford5k, K2=100)')
        ax_lat.set_ylim(0, max(loads + matches + ransacs) * 1.18)
        ax_lat.grid(True, axis='y', alpha=0.3)
        ax_lat.legend(fontsize=8)

        x2 = np.arange(len(names))
        ax_map.plot(x2, [r[6] for r in rox], marker='o', color='#1f77b4', label='ROxford5k Medium')
        ax_map.plot(x2, [r[7] for r in rox], marker='s', linestyle='--', color='#1f77b4', label='ROxford5k Hard')
        if rpa:
            ax_map.plot(x2, [r[6] for r in rpa], marker='o', color='#d62728', label='RParis6k Medium')
            ax_map.plot(x2, [r[7] for r in rpa], marker='s', linestyle='--', color='#d62728', label='RParis6k Hard')
        ax_map.set_xticks(x2)
        ax_map.set_xticklabels(names, rotation=20, ha='right', fontsize=8)
        ax_map.set_ylabel('mAP (%)')
        ax_map.set_title(f'mAP Across Speedup & 1-Pair Variants (K2=100, min_inl={min_inl})')
        ax_map.grid(True, alpha=0.3)
        ax_map.legend(fontsize=8)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png) or '.', exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f'>> Saved plot to {out_png}')


def main():
    ap = argparse.ArgumentParser(description='T4 #41 & T5 #35: Stage 2 speedup and 1-pair vs 3-pt ablation.')
    ap.add_argument('--datasets', default='roxford5k,rparis6k')
    ap.add_argument('--k2', type=int, default=100)
    ap.add_argument('--ratio', type=float, default=0.8)
    ap.add_argument('--thresh', type=float, default=15.0)
    ap.add_argument('--max-iters', type=int, default=500)
    args = ap.parse_args()

    datasets = [d.strip() for d in re.split(r'[,\s]+', args.datasets) if d.strip()]
    rows = run_ablation(datasets, k2=args.k2, min_inliers_list=(8, 12),
                        ratio=args.ratio, thresh=args.thresh, max_iters=args.max_iters)

    os.makedirs('results', exist_ok=True)
    csv_path = 'results/stage2_speed_ablation.csv'
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write('dataset,variant,method,max_kp,K2,min_inliers,mAP_M,mAP_H,mP10_M,mP10_H,'
                'ms_load,ms_match,ms_ransac,ms_total,speedup_vs_slow\n')
        for r in rows:
            f.write(','.join(f'{x:.3f}' if isinstance(x, float) else str(x) for x in r) + '\n')
    print(f'\n>> Saved {csv_path}')
    plot_ablation(rows, 'results/stage2_speed_ablation.png', min_inl=8)


if __name__ == '__main__':
    main()
