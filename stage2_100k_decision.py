# @file stage2_100k_decision.py
# @author Matej Koscelnik (xkosce01)
# @brief T5 #26: Empirical comparison of Precomputed DiskSIFT vs On-the-Fly SIFT
#        for 100k R1M distractors (offline cost, disk footprint, distractor fraction
#        in top-K2 shortlists, and per-query Stage 2 latency with 1 thread vs 4 threads).
#        Outputs: results/stage2_100k_sift_decision.csv

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import re
import time

import cv2
import numpy as np

from extract_sift import DiskSIFT, _list_images
from lsh_eval import DATA, configdataset
from stage2 import build_base_ranking


def extract_single_cv2(path, nfeatures=1000):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0, 0
    sift = cv2.SIFT.create(nfeatures=nfeatures)
    kps, desc = sift.detectAndCompute(img, None)
    n_kp = min(nfeatures, len(kps)) if kps else 0
    bytes_est = n_kp * (128 + 16) + 8
    return n_kp, bytes_est


def benchmark_sample_extraction(img_root, list_path, sample_n=200, nfeatures=1000, workers=4):
    rel = _list_images(img_root, list_path)
    paths = [os.path.normpath(os.path.join(img_root, r)) for r in rel[:sample_n]]

    # Warm-up
    for p in paths[:5]:
        extract_single_cv2(p, nfeatures=nfeatures)

    # 1-thread per-image timing
    times_ms = []
    bytes_list = []
    for p in paths:
        t0 = time.perf_counter()
        _, b = extract_single_cv2(p, nfeatures=nfeatures)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        bytes_list.append(b)

    # Multi-thread batch timing (OpenCV SIFT releases GIL)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda p: extract_single_cv2(p, nfeatures), paths))
    mt_total_ms = (time.perf_counter() - t0) * 1000.0

    return {
        'n_total': len(rel),
        'sample_n': len(paths),
        'med_1t_ms': float(np.median(times_ms)),
        'mean_1t_ms': float(np.mean(times_ms)),
        'mean_mt_ms': mt_total_ms / max(1, len(paths)),
        'avg_kb': float(np.mean(bytes_list)) / 1024.0,
    }


def main():
    ap = argparse.ArgumentParser(description='T5 #26: Precomputed vs On-the-Fly SIFT decision on 100k.')
    ap.add_argument('--datasets', default='roxford5k,rparis6k')
    ap.add_argument('--shortlist', default='exact,stage1_itq128',
                    help='comma-separated shortlist modes (e.g. exact,stage1_itq128,stage1_itq256)')
    ap.add_argument('--distractors', default='r1m_100k')
    ap.add_argument('--img-root', default='~/r1m')
    ap.add_argument('--list', default=None)
    ap.add_argument('--sample-n', type=int, default=200)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--max-kp', type=int, default=1000)
    args = ap.parse_args()

    img_root = os.path.expanduser(args.img_root)
    list_path = args.list
    if not list_path:
        c1 = os.path.join(DATA, 'features', args.distractors, 'images.txt')
        c2 = os.path.join(img_root, f'{args.distractors}.txt')
        list_path = c1 if os.path.isfile(c1) else c2

    stats = benchmark_sample_extraction(
        img_root, list_path, sample_n=args.sample_n, nfeatures=args.max_kp, workers=args.workers
    )
    total_n = stats['n_total']
    est_disk_gb = (stats['avg_kb'] * total_n) / (1024.0 * 1024.0)
    est_offline_1t_h = (stats['mean_1t_ms'] * total_n) / 3600_000.0
    est_offline_mt_h = (stats['mean_mt_ms'] * total_n) / 3600_000.0

    print(f'>> T5 #26 Sample benchmark ({stats["sample_n"]} imgs from {args.distractors}, N={total_n}):')
    print(f'   1-thread SIFT: median={stats["med_1t_ms"]:.2f} ms, mean={stats["mean_1t_ms"]:.2f} ms')
    print(f'   {args.workers}-thread SIFT: mean={stats["mean_mt_ms"]:.2f} ms/img '
          f'(speedup {stats["mean_1t_ms"] / max(1e-6, stats["mean_mt_ms"]):.2f}x)')
    print(f'   Precomputed 100k estimate: ~{est_disk_gb:.2f} GB disk, '
          f'{est_offline_1t_h:.2f} CPU-h (1t) / {est_offline_mt_h:.2f} h ({args.workers}t)')

    rows = []
    for ds in [d.strip() for d in re.split(r'[,\s]+', args.datasets) if d.strip()]:
        cfg = configdataset(ds, os.path.join(DATA, 'test'))
        n_base = cfg['n']
        base_sift = DiskSIFT(os.path.join(DATA, 'features', ds, 'sift'), prefix='db')
        # Measure real DiskSIFT single-image load latency
        t_disk = []
        for idx in range(min(100, n_base)):
            t0 = time.perf_counter()
            base_sift.get(idx)
            t_disk.append((time.perf_counter() - t0) * 1000.0)
        med_disk_ms = float(np.median(t_disk))

        modes = [m.strip() for m in re.split(r'[,\s]+', args.shortlist) if m.strip()]
        for mode in modes:
            sl_path = os.path.join(DATA, 'features', ds, f'ranks_{mode}_{args.distractors}.npy')
            if mode.startswith('stage1_') and not os.path.isfile(sl_path):
                print(f'   [skip] {ds} {mode}: {sl_path} not found')
                continue
            _, shortlist = build_base_ranking(ds, mode, distractors=args.distractors)
            for k2 in (25, 50, 100):
                if k2 > shortlist.shape[1]:
                    continue
                sub = shortlist[:, :k2]
                is_distr = sub >= n_base
                avg_distr = float(is_distr.sum(axis=1).mean())
                distr_pct = 100.0 * float(is_distr.mean())
                uniq_distr = int(np.unique(sub[is_distr]).size)

                proj_disk_ms = k2 * med_disk_ms
                proj_otf_1t_ms = (k2 - avg_distr) * med_disk_ms + avg_distr * stats['mean_1t_ms']
                proj_otf_mt_ms = (k2 - avg_distr) * med_disk_ms + avg_distr * stats['mean_mt_ms']

                print(f'   {ds:10s} [{mode:13s}] K2={k2:3d}: avg_distr={avg_distr:5.1f}/{k2} ({distr_pct:4.1f}%), '
                      f'uniq={uniq_distr:4d} | load/query: disk~{proj_disk_ms:5.1f}ms, '
                      f'OTF-1t~{proj_otf_1t_ms:6.1f}ms, OTF-{args.workers}t~{proj_otf_mt_ms:6.1f}ms')
                rows.append((
                    ds, mode, k2, avg_distr, distr_pct, uniq_distr,
                    stats['mean_1t_ms'], stats['mean_mt_ms'], med_disk_ms,
                    proj_disk_ms, proj_otf_1t_ms, proj_otf_mt_ms,
                    est_disk_gb, est_offline_mt_h,
                ))

    os.makedirs('results', exist_ok=True)
    csv_path = 'results/stage2_100k_sift_decision.csv'
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write('dataset,shortlist,K2,avg_distractors_in_K2,distractor_pct,unique_distractors,'
                'sift_1t_ms_per_img,sift_mt_ms_per_img,disk_ms_per_img,'
                'proj_disk_load_ms,proj_otf_1t_ms,proj_otf_mt_ms,est_100k_disk_GB,est_100k_offline_h\n')
        for r in rows:
            f.write(','.join(f'{x:.3f}' if isinstance(x, float) else str(x) for x in r) + '\n')
    print(f'\n>> Saved {csv_path}')


if __name__ == '__main__':
    main()
