# @file stage2.py
# @author Matej Koscelnik (xkosce01)
# @brief Geometric verification & re-ranking of stage-1 shortlists
#        (exact GeM and stage1_itq128) using RootSIFT + custom affine RANSAC.
#        Sweeps K2 in {25, 50, 100, 200} and min_inliers in {8, 12, 15, 20},
#        reports mAP (Medium/Hard), mP@10, median per-query latency (load/match/RANSAC),
#        RAM and disk bytes/image, and saves:
#          data/features/<dataset>/ranks_stage2_<shortlist>_k100.npy   (Q, 100) int32
#          data/features/<dataset>/inliers_stage2_<shortlist>_k100.npy (Q, 100) int32
#          results/stage2_k2_sweep.csv
#          results/stage2_k2_plot.png

import argparse
import os
import re
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from extract_sift import DiskSIFT, MultiDiskSIFT, OnTheFlySIFT
from geom_verify import to_rootsift, verify_pair
from lsh_eval import DATA, configdataset, hamming_ranks, load, map_mh


def mp_at_k(ranks, gnd, k=10):
    """Mean Precision@K for Medium and Hard protocols (in %), excluding junk."""
    p_m, p_h = [], []
    for i, g in enumerate(gnd):
        junk = set(map(int, g['junk']))
        easy = set(map(int, g['easy']))
        hard = set(map(int, g['hard']))

        ok_m = easy | hard
        rel_m = [int(idx) for idx in ranks[:, i] if int(idx) not in junk][:k]
        if rel_m:
            p_m.append(sum(1 for idx in rel_m if idx in ok_m) / float(len(rel_m)))

        junk_h = junk | easy
        rel_h = [int(idx) for idx in ranks[:, i] if int(idx) not in junk_h][:k]
        if rel_h:
            p_h.append(sum(1 for idx in rel_h if idx in hard) / float(len(rel_h)))
    return 100.0 * float(np.mean(p_m)), 100.0 * float(np.mean(p_h))


def rerank_shortlist(shortlist_row, inliers_row, min_inliers):
    """Put verified candidates (inliers >= min_inliers) first by (-inliers, orig_pos)."""
    k2 = len(shortlist_row)
    verified = [j for j in range(k2) if inliers_row[j] >= min_inliers]
    if not verified:
        return shortlist_row.copy(), inliers_row.copy()
    verified.sort(key=lambda j: (-int(inliers_row[j]), j))
    ver_set = set(verified)
    unverified = [j for j in range(k2) if j not in ver_set]
    order = verified + unverified
    return shortlist_row[order], inliers_row[order]


def build_base_ranking(ds, mode, distractors=None):
    """Return full (N, Q) baseline ranking and (Q, K_avail) shortlist."""
    feat_dir = os.path.join(DATA, 'features', ds)
    if mode == 'exact':
        db, q = load(ds)
        if distractors:
            distr = np.load(os.path.join(DATA, 'features', distractors, 'db_gem.npy'))
            db = np.concatenate([db, distr])
        full = np.argsort(-(db @ q.T), axis=0).astype(np.int64)
        shortlist = full[:200, :].T.copy()
        return full, shortlist

    if mode.startswith('stage1_'):
        tag = mode[len('stage1_'):]
        suffix = f'_{distractors}' if distractors else ''
        full_tag = f'{tag}{suffix}'
        sl_path = os.path.join(feat_dir, f'ranks_stage1_{full_tag}.npy')
        full_path = os.path.join(feat_dir, f'ranks_stage1_full_{full_tag}.npy')

        if os.path.isfile(sl_path):
            shortlist = np.load(sl_path).astype(np.int64)  # (Q, K2_saved)
        elif os.path.isfile(full_path):
            full_s1 = np.load(full_path).astype(np.int64)
            shortlist = full_s1[:100, :].T.copy()
            return full_s1, shortlist
        else:
            raise FileNotFoundError(f'Stage 1 shortlist not found: {sl_path}')

        q_cnt = shortlist.shape[0]
        if os.path.isfile(full_path):
            # Correct Stage-1 evaluation: re-scored K1 followed by Hamming tail from stage1.py
            tail_src = np.load(full_path).astype(np.int64)
        else:
            # Legacy fallback when ranks_stage1_full_*.npy was not generated yet
            tail_src = None
            m_tag = re.match(r'^([a-z-]+?)(\d+)$', tag)
            if m_tag:
                m_name, m_bits = m_tag.group(1), m_tag.group(2)
                models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
                train_other = 'rparis6k' if ds == 'roxford5k' else 'roxford5k'
                candidates = [
                    os.path.join(models_dir, f'{m_name}_{m_bits}_train-sfm120k.npz'),
                    os.path.join(models_dir, f'{m_name}_{m_bits}_train-{train_other}.npz'),
                ]
                model_path = next((p for p in candidates if os.path.isfile(p)), None)
                if model_path:
                    from hashing import load_model, encode
                    db, q = load(ds)
                    if distractors:
                        distr = np.load(os.path.join(DATA, 'features', distractors, 'db_gem.npy'))
                        db = np.concatenate([db, distr])
                    model = load_model(model_path)
                    dbc, qc = encode(db, model), encode(q, model)
                    # Break Hamming ties randomly so low IDs (test images) are not favoured
                    rng = np.random.default_rng(0)
                    n_db = len(dbc)
                    tail_src = np.empty((n_db, len(qc)), dtype=np.int64)
                    for qi in range(len(qc)):
                        d = np.bitwise_count(np.bitwise_xor(dbc, qc[qi])).sum(axis=1).astype(np.int64)
                        tail_src[:, qi] = np.argsort(d * n_db + rng.permutation(n_db))
            if tail_src is None:
                print(f'  [warn] {os.path.basename(full_path)} not found; falling back to exact GeM tail (optimistic)!')
                db, q = load(ds)
                if distractors:
                    distr = np.load(os.path.join(DATA, 'features', distractors, 'db_gem.npy'))
                    db = np.concatenate([db, distr])
                tail_src = np.argsort(-(db @ q.T), axis=0)

        n_db = tail_src.shape[0]
        full = np.empty((n_db, q_cnt), dtype=np.int64)
        for qi in range(q_cnt):
            head = shortlist[qi]
            rest = tail_src[:, qi]
            rest = rest[~np.isin(rest, head)]
            full[:, qi] = np.concatenate([head, rest])
        return full, shortlist

    raise ValueError(f'Unknown shortlist mode: {mode}')


def run_dataset_shortlist(ds, mode, k2_list, min_inliers_list, default_min_inl,
                          ratio, thresh, max_iters, method='own_fast', max_kp=1000,
                          distractors=None, distractor_sift_mode='disk',
                          distractor_img_root='~/r1m', distractor_list=None):
    cfg = configdataset(ds, os.path.join(DATA, 'test'))
    gnd = cfg['gnd']
    feat_dir = os.path.join(DATA, 'features', ds)
    sift_dir = os.path.join(feat_dir, 'sift')

    if distractors:
        if distractor_sift_mode == 'onthefly':
            list_path = distractor_list
            if not list_path:
                cand1 = os.path.join(DATA, 'features', distractors, 'images.txt')
                cand2 = os.path.join(os.path.expanduser(distractor_img_root), f'{distractors}.txt')
                list_path = cand1 if os.path.isfile(cand1) else cand2
            distr_src = OnTheFlySIFT(distractor_img_root, list_path, nfeatures=max_kp, cache=True)
        else:
            distr_src = os.path.join(DATA, 'features', distractors, 'sift')
        db_sift = MultiDiskSIFT([sift_dir, distr_src], prefix='db')
        offsets_kb = db_sift.offsets_nbytes / 1024.0
    else:
        db_sift = DiskSIFT(sift_dir, prefix='db')
        offsets_kb = db_sift.offsets.nbytes / 1024.0
    q_sift = DiskSIFT(sift_dir, prefix='q')
    sift_kb = db_sift.disk_bytes_per_image / 1024.0

    full_base, shortlist = build_base_ranking(ds, mode, distractors=distractors)
    nq, k_avail = shortlist.shape
    valid_k2 = [k for k in sorted(k2_list) if k <= k_avail]
    max_k2 = max(valid_k2)
    bail = min(min_inliers_list) if method in ('own_fast', '1pair') else 0

    # Preload query RootSIFT (70 small queries, ~9 MB total)
    q_feats = []
    for qi in range(nq):
        q_kp, q_desc = q_sift.get(qi)
        q_feats.append((q_kp[:max_kp], to_rootsift(q_desc[:max_kp])))

    # Warm-up (not timed)
    for j in range(min(5, max_k2)):
        dkp, ddesc = db_sift.get(int(shortlist[0, j]))
        verify_pair(q_feats[0][0], q_feats[0][1], dkp[:max_kp], to_rootsift(ddesc[:max_kp]),
                    ratio=ratio, thresh=thresh, max_iters=max_iters,
                    method=method, min_inliers_bail=bail, seed=j)

    inliers = np.zeros((nq, max_k2), dtype=np.int32)
    t_load = np.zeros((nq, max_k2), dtype=np.float64)
    t_match = np.zeros((nq, max_k2), dtype=np.float64)
    t_ransac = np.zeros((nq, max_k2), dtype=np.float64)

    for qi in range(nq):
        q_kp, q_rs = q_feats[qi]
        for j in range(max_k2):
            did = int(shortlist[qi, j])
            t0 = time.perf_counter()
            if hasattr(db_sift, 'get_timed'):
                db_kp, db_desc, raw_load_ms = db_sift.get_timed(did)
                t_rs0 = time.perf_counter()
                if max_kp < len(db_kp):
                    db_kp = db_kp[:max_kp]
                    db_desc = db_desc[:max_kp]
                db_rs = to_rootsift(db_desc)
                rs_ms = (time.perf_counter() - t_rs0) * 1000.0
                load_ms = raw_load_ms + rs_ms
            else:
                db_kp, db_desc = db_sift.get(did)
                if max_kp < len(db_kp):
                    db_kp = db_kp[:max_kp]
                    db_desc = db_desc[:max_kp]
                db_rs = to_rootsift(db_desc)
                load_ms = (time.perf_counter() - t0) * 1000.0

            res = verify_pair(q_kp, q_rs, db_kp, db_rs,
                              ratio=ratio, thresh=thresh, max_iters=max_iters,
                              method=method, min_inliers_bail=bail, seed=qi * 1000 + j)
            t_load[qi, j] = load_ms
            t_match[qi, j] = res['t_match_ms']
            t_ransac[qi, j] = res['t_ransac_ms']
            inliers[qi, j] = res['n_inliers']

    rows = []
    # Baseline K2 = 0
    m0, h0 = map_mh(full_base, gnd)
    mp10_m0, mp10_h0 = mp_at_k(full_base, gnd, k=10)
    print(f'\n>> {ds} [{mode}] (SIFT disk={sift_kb:.1f} kB/img, offsets RAM={offsets_kb:.1f} kB):')
    print(f'   K2=  0 (baseline)       | mAP M/H = {m0:5.2f} / {h0:5.2f} | mP@10 M/H = {mp10_m0:5.2f} / {mp10_h0:5.2f}')
    rows.append((ds, mode, 0, 0, m0, h0, mp10_m0, mp10_h0, 0.0, 0.0, 0.0, 0.0, sift_kb))

    for k2 in valid_k2:
        med_load = float(np.median(t_load[:, :k2].sum(axis=1)))
        med_match = float(np.median(t_match[:, :k2].sum(axis=1)))
        med_ransac = float(np.median(t_ransac[:, :k2].sum(axis=1)))
        med_total = med_load + med_match + med_ransac

        for min_inl in min_inliers_list:
            full_reranked = full_base.copy()
            for qi in range(nq):
                new_head, _ = rerank_shortlist(shortlist[qi, :k2], inliers[qi, :k2], min_inl)
                full_reranked[:k2, qi] = new_head
            m, h = map_mh(full_reranked, gnd)
            mp_m, mp_h = mp_at_k(full_reranked, gnd, k=10)
            mark = '*' if min_inl == default_min_inl else ' '
            print(f'  {mark}K2={k2:3d}, min_inl={min_inl:2d}     | mAP M/H = {m:5.2f} / {h:5.2f} | '
                  f'mP@10 = {mp_m:5.2f} / {mp_h:5.2f} | med ms: load={med_load:5.1f} match={med_match:5.1f} '
                  f'ransac={med_ransac:5.1f} total={med_total:5.1f}')
            rows.append((ds, mode, k2, min_inl, m, h, mp_m, mp_h,
                         med_load, med_match, med_ransac, med_total, sift_kb))

    # Save K2=100 (or max_k2) re-ranked shortlist for downstream alpha-QE
    save_k = min(100, max_k2)
    out_ranks = np.empty((nq, save_k), dtype=np.int32)
    out_inl = np.empty((nq, save_k), dtype=np.int32)
    for qi in range(nq):
        r_row, i_row = rerank_shortlist(shortlist[qi, :save_k], inliers[qi, :save_k], default_min_inl)
        out_ranks[qi] = r_row
        out_inl[qi] = i_row
    suffix = f'_{distractors}' if distractors else ''
    np.save(os.path.join(feat_dir, f'ranks_stage2_{mode}{suffix}_k{save_k}.npy'), out_ranks)
    np.save(os.path.join(feat_dir, f'inliers_stage2_{mode}{suffix}_k{save_k}.npy'), out_inl)
    print(f'>> Saved ranks_stage2_{mode}{suffix}_k{save_k}.npy and inliers_stage2_{mode}{suffix}_k{save_k}.npy')
    return rows


def plot_k2_sweep(rows, default_min_inl, out_png):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax_map, ax_lat = axes

    modes_avail = sorted({r[1] for r in rows})
    plot_mode = 'exact' if 'exact' in modes_avail else (modes_avail[0] if modes_avail else 'exact')

    colors = {'roxford5k': '#1f77b4', 'rparis6k': '#d62728'}
    for ds in sorted({r[0] for r in rows}):
        sub_base = [r for r in rows if r[0] == ds and r[1] == plot_mode and r[2] == 0]
        sub = [r for r in rows if r[0] == ds and r[1] == plot_mode and r[2] > 0 and r[3] == default_min_inl]
        sub.sort(key=lambda r: r[2])
        if not sub or not sub_base:
            continue
        k2s = [r[2] for r in sub]
        m_vals = [r[4] for r in sub]
        h_vals = [r[5] for r in sub]
        c = colors.get(ds, 'black')

        ax_map.plot(k2s, m_vals, marker='o', color=c, label=f'{ds} Medium')
        ax_map.plot(k2s, h_vals, marker='s', linestyle='--', color=c, label=f'{ds} Hard')
        ax_map.axhline(sub_base[0][4], color=c, linestyle=':', alpha=0.5)
        ax_map.axhline(sub_base[0][5], color=c, linestyle=':', alpha=0.5)

        if ds == 'roxford5k':
            loads = np.array([r[8] for r in sub])
            matches = np.array([r[9] for r in sub])
            ransacs = np.array([r[10] for r in sub])
            x = np.arange(len(k2s))
            ax_lat.bar(x, loads, label='Disk load + RootSIFT', color='#4c72b0')
            ax_lat.bar(x, matches, bottom=loads, label='RootSIFT match', color='#dd8452')
            ax_lat.bar(x, ransacs, bottom=loads + matches, label='Affine RANSAC', color='#55a868')
            ax_lat.set_xticks(x)
            ax_lat.set_xticklabels([str(k) for k in k2s])

    ax_map.set_title(f'Stage 2 mAP vs K2 ({plot_mode} shortlist, min_inliers={default_min_inl})')
    ax_map.set_xlabel('Shortlist size K2')
    ax_map.set_ylabel('mAP (%)')
    ax_map.grid(True, alpha=0.3)
    ax_map.legend(fontsize=8)

    ax_lat.set_title('Stage 2 Median Latency per Query (ROxford5k)')
    ax_lat.set_xlabel('Shortlist size K2')
    ax_lat.set_ylabel('Median latency (ms / query)')
    ax_lat.grid(True, axis='y', alpha=0.3)
    ax_lat.legend(fontsize=8)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png) or '.', exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f'>> Saved plot to {out_png}')


def main():
    ap = argparse.ArgumentParser(description='T3 #33 & #40: Stage 2 geometric re-ranking and K2 sweep.')
    ap.add_argument('--datasets', default='roxford5k,rparis6k')
    ap.add_argument('--shortlist', default='exact,stage1_itq128',
                    help='comma-separated shortlist sources: exact, stage1_itq128, stage1_itq256, stage1_learned256, ...')
    ap.add_argument('--k2-list', default='25,50,100,200')
    ap.add_argument('--min-inliers-list', default='8,12,15,20')
    ap.add_argument('--default-min-inliers', type=int, default=12)
    ap.add_argument('--ratio', type=float, default=0.8)
    ap.add_argument('--thresh', type=float, default=15.0)
    ap.add_argument('--max-iters', type=int, default=500)
    ap.add_argument('--method', default='own_fast', choices=['own', 'own_fast', '1pair'])
    ap.add_argument('--max-kp', type=int, default=1000)
    ap.add_argument('--distractors', default=None, help='e.g. r1m_10k')
    ap.add_argument('--distractor-sift-mode', default='disk', choices=['disk', 'onthefly'])
    ap.add_argument('--distractor-img-root', default='~/r1m')
    ap.add_argument('--distractor-list', default=None)
    args = ap.parse_args()

    k2_list = [int(x) for x in re.split(r'[,\s]+', args.k2_list) if x.strip()]
    min_inl_list = [int(x) for x in re.split(r'[,\s]+', args.min_inliers_list) if x.strip()]
    shortlists = [s.strip() for s in re.split(r'[,\s]+', args.shortlist) if s.strip()]

    all_rows = []
    for ds in [d.strip() for d in re.split(r'[,\s]+', args.datasets) if d.strip()]:
        for mode in shortlists:
            all_rows.extend(run_dataset_shortlist(
                ds, mode, k2_list, min_inl_list, args.default_min_inliers,
                args.ratio, args.thresh, args.max_iters,
                method=args.method, max_kp=args.max_kp, distractors=args.distractors,
                distractor_sift_mode=args.distractor_sift_mode,
                distractor_img_root=args.distractor_img_root,
                distractor_list=args.distractor_list,
            ))

    os.makedirs('results', exist_ok=True)
    suffix = f'_{args.distractors}' if args.distractors else ''
    csv_path = f'results/stage2_k2_sweep{suffix}.csv'
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write('dataset,shortlist,K2,min_inliers,mAP_M,mAP_H,mP10_M,mP10_H,'
                'ms_load,ms_match,ms_ransac,ms_total,sift_kB_per_img\n')
        for r in all_rows:
            f.write(','.join(f'{x:.3f}' if isinstance(x, float) else str(x) for x in r) + '\n')
    print(f'\n>> Saved {csv_path}')
    plot_k2_sweep(all_rows, args.default_min_inliers, f'results/stage2_k2_plot{suffix}.png')


if __name__ == '__main__':
    main()
