# @file geom_verify.py
# @author Matej Koscelnik (xkosce01)
# @brief Vectorized RootSIFT matching with Lowe's ratio test (0.8)
#        and custom 3-point affine RANSAC with adaptive early stopping, degeneracy
#        checks, least-squares refit, and unique-point inlier counting.
#        Includes --sanity-check comparing our RANSAC vs cv2.estimateAffine2D on
#        annotated positive (easy/hard) and negative pairs.

import argparse
import math
import os
import sys
import time

import cv2
import numpy as np

from extract_sift import CIRTORCH, DiskSIFT


def to_rootsift(desc, eps=1e-7):
    """Convert SIFT descriptors (k, 128) uint8/float32 to L2-normalized RootSIFT float32."""
    if desc is None or len(desc) == 0:
        return np.empty((0, 128), dtype=np.float32)
    x = desc.astype(np.float32)
    x /= (x.sum(axis=1, keepdims=True) + eps)
    np.sqrt(x, out=x)
    x /= (np.linalg.norm(x, axis=1, keepdims=True) + eps)
    return x


def match_rootsift(q_rs, db_rs, ratio=0.8):
    """Vectorized RootSIFT matching + Lowe's ratio test. Returns (q_idx, db_idx) int32."""
    if len(q_rs) == 0 or len(db_rs) < 2:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    sims = q_rs @ db_rs.T
    top2 = np.argpartition(-sims, 1, axis=1)[:, :2]
    rows = np.arange(len(q_rs))
    s_pair = sims[rows[:, None], top2]

    swap = s_pair[:, 0] < s_pair[:, 1]
    s1 = np.where(swap, s_pair[:, 1], s_pair[:, 0])
    s2 = np.where(swap, s_pair[:, 0], s_pair[:, 1])
    best_db = np.where(swap, top2[:, 1], top2[:, 0])

    # For L2-normalized vectors: ||a - b||^2 = 2 - 2 * (a . b)
    d1_sq = np.maximum(0.0, 2.0 - 2.0 * s1)
    d2_sq = np.maximum(0.0, 2.0 - 2.0 * s2)
    keep = d1_sq < (ratio * ratio) * d2_sq
    return rows[keep].astype(np.int32), best_db[keep].astype(np.int32)


def count_unique_inliers(mask, pts_q, pts_db):
    """Count inliers deduplicated by quantized pixel coordinates on both sides."""
    if not np.any(mask):
        return 0
    uq = set()
    udb = set()
    for (qx, qy), (dx, dy) in zip(np.round(pts_q[mask]).astype(np.int32),
                                  np.round(pts_db[mask]).astype(np.int32)):
        uq.add((int(qx), int(qy)))
        udb.add((int(dx), int(dy)))
    return min(len(uq), len(udb))


def ransac_affine(pts_q, pts_db, thresh=15.0, max_iters=500, confidence=0.995, seed=0):
    """Custom 3-point affine RANSAC with LS refit. Returns (n_unique_inliers, A_2x3, mask)."""
    m = len(pts_q)
    if m < 3:
        return 0, None, np.zeros(m, dtype=bool)

    rng = np.random.default_rng(seed)
    p_hom = np.empty((m, 3), dtype=np.float64)
    p_hom[:, :2] = pts_q
    p_hom[:, 2] = 1.0
    q_pts = pts_db.astype(np.float64)

    thresh_sq = float(thresh) * float(thresh)
    log_1_conf = math.log(1.0 - confidence)
    adaptive_max = int(max_iters)

    best_cnt = 0
    best_mask = None
    it = 0

    while it < adaptive_max:
        it += 1
        idx = rng.choice(m, size=3, replace=False)
        p3 = p_hom[idx]
        if abs(np.linalg.det(p3)) < 1e-2:
            continue

        try:
            m_aff = np.linalg.solve(p3, q_pts[idx])  # (3, 2)
        except np.linalg.LinAlgError:
            continue

        det_l = m_aff[0, 0] * m_aff[1, 1] - m_aff[0, 1] * m_aff[1, 0]
        if not (0.02 < det_l < 50.0):
            continue

        diff = p_hom @ m_aff - q_pts
        err2 = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]
        mask = err2 < thresh_sq
        cnt = int(mask.sum())

        if cnt > best_cnt:
            best_cnt = cnt
            best_mask = mask
            w = best_cnt / float(m)
            w3 = w * w * w
            if w3 >= 1.0 - 1e-12:
                break
            if w3 > 1e-9:
                est = int(math.ceil(log_1_conf / math.log(1.0 - w3)))
                if est < adaptive_max:
                    adaptive_max = max(est, it)

    if best_cnt < 3 or best_mask is None:
        return 0, None, np.zeros(m, dtype=bool)

    m_ls, *_ = np.linalg.lstsq(p_hom[best_mask], q_pts[best_mask], rcond=None)
    diff = p_hom @ m_ls - q_pts
    inlier_mask = (diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]) < thresh_sq
    n_unique = count_unique_inliers(inlier_mask, pts_q, pts_db)
    return n_unique, m_ls.T, inlier_mask


def verify_pair(q_kp, q_rs, db_kp, db_rs, ratio=0.8, thresh=15.0, max_iters=500, method='own', seed=0):
    """Match RootSIFT and run geometric verification ('own' or 'cv2')."""
    t0 = time.perf_counter()
    q_idx, db_idx = match_rootsift(q_rs, db_rs, ratio=ratio)
    t1 = time.perf_counter()

    n_matches = len(q_idx)
    if n_matches < 3:
        return {
            'n_matches': n_matches,
            'n_inliers': 0,
            'A': None,
            'inlier_mask': np.zeros(n_matches, dtype=bool),
            'q_idx': q_idx,
            'db_idx': db_idx,
            't_match_ms': (t1 - t0) * 1000.0,
            't_ransac_ms': (time.perf_counter() - t1) * 1000.0,
        }

    pts_q = q_kp[q_idx, :2]
    pts_db = db_kp[db_idx, :2]

    if method == 'own':
        n_inliers, aff, mask = ransac_affine(
            pts_q, pts_db, thresh=thresh, max_iters=max_iters, seed=seed
        )
    elif method == 'cv2':
        aff, mask_u8 = cv2.estimateAffine2D(
            pts_q, pts_db, method=cv2.RANSAC,
            ransacReprojThreshold=thresh, maxIters=max_iters, confidence=0.995
        )
        if aff is None or mask_u8 is None:
            n_inliers = 0
            mask = np.zeros(n_matches, dtype=bool)
        else:
            mask = mask_u8.ravel().astype(bool)
            n_inliers = count_unique_inliers(mask, pts_q, pts_db)
    else:
        raise ValueError(f'Unknown RANSAC method: {method}')

    t2 = time.perf_counter()
    return {
        'n_matches': n_matches,
        'n_inliers': n_inliers,
        'A': aff,
        'inlier_mask': mask,
        'q_idx': q_idx,
        'db_idx': db_idx,
        't_match_ms': (t1 - t0) * 1000.0,
        't_ransac_ms': (t2 - t1) * 1000.0,
    }


def _load_gray_cropped(path, bbx=None):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    if bbx is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in bbx]
        h, w = img.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            img = img[y1:y2, x1:x2]
    return img


def _save_sanity_plot(cfg, q_idx, pos_id, neg_id, q_sift, db_sift, ratio, thresh, max_iters, out_png):
    q_kp, q_desc = q_sift.get(q_idx)
    p_kp, p_desc = db_sift.get(pos_id)
    n_kp, n_desc = db_sift.get(neg_id)

    q_rs = to_rootsift(q_desc)
    p_rs = to_rootsift(p_desc)
    n_rs = to_rootsift(n_desc)

    res_pos = verify_pair(q_kp, q_rs, p_kp, p_rs, ratio=ratio, thresh=thresh, max_iters=max_iters, method='own')
    res_neg = verify_pair(q_kp, q_rs, n_kp, n_rs, ratio=ratio, thresh=thresh, max_iters=max_iters, method='own')

    q_img = _load_gray_cropped(cfg['qim_fname'](cfg, q_idx), cfg['gnd'][q_idx].get('bbx'))
    p_img = _load_gray_cropped(cfg['im_fname'](cfg, pos_id))
    n_img = _load_gray_cropped(cfg['im_fname'](cfg, neg_id))

    def to_cv_kps(arr):
        return [cv2.KeyPoint(float(x), float(y), float(s), float(a)) for x, y, s, a in arr]

    def to_dmatches(qi, di, mask=None):
        if mask is not None:
            qi, di = qi[mask], di[mask]
        return [cv2.DMatch(int(a), int(b), 0.0) for a, b in zip(qi, di)]

    q_ckp, p_ckp, n_ckp = to_cv_kps(q_kp), to_cv_kps(p_kp), to_cv_kps(n_kp)

    def draw_panel(img2, kp2, res, label, use_inliers):
        dm = to_dmatches(res['q_idx'], res['db_idx'], res['inlier_mask'] if use_inliers else None)
        vis = cv2.drawMatches(
            q_img, q_ckp, img2, kp2, dm[:80], None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        h = 340
        w = max(1, int(round(vis.shape[1] * (h / float(vis.shape[0])))))
        vis = cv2.resize(vis, (w, h), interpolation=cv2.INTER_AREA)
        color = (0, 255, 0) if use_inliers and res['n_inliers'] >= 12 else ((0, 200, 255) if not use_inliers else (0, 0, 255))
        cv2.putText(vis, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.78, color, 2)
        return vis

    p_raw = draw_panel(p_img, p_ckp, res_pos, f'POS id={pos_id}: {res_pos["n_matches"]} raw RootSIFT matches', False)
    n_raw = draw_panel(n_img, n_ckp, res_neg, f'NEG id={neg_id}: {res_neg["n_matches"]} raw RootSIFT matches', False)
    p_inl = draw_panel(p_img, p_ckp, res_pos, f'POS id={pos_id}: {res_pos["n_inliers"]} RANSAC inliers', True)
    n_inl = draw_panel(n_img, n_ckp, res_neg, f'NEG id={neg_id}: {res_neg["n_inliers"]} RANSAC inliers', True)

    def hstack_pad(a, b):
        h = max(a.shape[0], b.shape[0])
        return np.hstack([a, b])

    max_w = max(p_raw.shape[1], n_raw.shape[1], p_inl.shape[1], n_inl.shape[1])

    def pad_w(im):
        if im.shape[1] == max_w:
            return im
        return cv2.copyMakeBorder(im, 0, 0, 0, max_w - im.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0))

    top = np.hstack([pad_w(p_raw), pad_w(n_raw)])
    bot = np.hstack([pad_w(p_inl), pad_w(n_inl)])
    os.makedirs(os.path.dirname(out_png) or '.', exist_ok=True)
    cv2.imwrite(out_png, np.vstack([top, bot]))
    print(f'>> Saved RANSAC sanity visualization to {out_png}')


def run_sanity_check(dataset, ratio, thresh, max_iters, min_inliers):
    from cirtorch.datasets.testdataset import configdataset

    cfg = configdataset(dataset, os.path.join(CIRTORCH, 'data', 'test'))
    sift_dir = os.path.join(CIRTORCH, 'data', 'features', dataset, 'sift')
    db_sift = DiskSIFT(sift_dir, prefix='db')
    q_sift = DiskSIFT(sift_dir, prefix='q')

    rng = np.random.default_rng(42)
    pairs = []
    for qi, g in enumerate(cfg['gnd']):
        if len(g['easy']) > 0:
            pairs.append((qi, int(g['easy'][0]), 'easy'))
        if len(g['hard']) > 0:
            pairs.append((qi, int(g['hard'][0]), 'hard'))
        excl = set(map(int, g['easy'])) | set(map(int, g['hard'])) | set(map(int, g['junk']))
        negs = []
        while len(negs) < 2:
            cand = int(rng.integers(0, cfg['n']))
            if cand not in excl and cand not in negs:
                negs.append(cand)
                pairs.append((qi, cand, 'negative'))

    print(f'>> T2 #46 Sanity check on {dataset}: {len(pairs)} pairs (ratio={ratio}, thresh={thresh}px)')
    rows = []
    for method in ('own', 'cv2'):
        by_type = {'easy': [], 'hard': [], 'negative': []}
        for qi, di, label in pairs:
            q_kp, q_desc = q_sift.get(qi)
            db_kp, db_desc = db_sift.get(di)
            res = verify_pair(
                q_kp, to_rootsift(q_desc), db_kp, to_rootsift(db_desc),
                ratio=ratio, thresh=thresh, max_iters=max_iters, method=method, seed=qi * 1000 + di
            )
            by_type[label].append((res['n_matches'], res['n_inliers'], res['t_match_ms'], res['t_ransac_ms']))

        print(f'\n  Method: {method}')
        for label in ('easy', 'hard', 'negative'):
            arr = np.array(by_type[label], dtype=np.float64)
            matches_m, matches_med = arr[:, 0].mean(), np.median(arr[:, 0])
            inl_m, inl_med = arr[:, 1].mean(), np.median(arr[:, 1])
            pass_rate = 100.0 * (arr[:, 1] >= min_inliers).mean()
            t_match = np.median(arr[:, 2])
            t_ransac = np.median(arr[:, 3])
            print(f'    {label:8s} (n={len(arr):3d}): matches mean/med={matches_m:5.1f}/{matches_med:5.1f} | '
                  f'inliers mean/med={inl_m:5.1f}/{inl_med:5.1f} | >= {min_inliers}: {pass_rate:5.1f}% | '
                  f'med ms: match={t_match:.2f}, ransac={t_ransac:.2f}')
            rows.append((dataset, method, label, len(arr), matches_m, matches_med, inl_m, inl_med,
                         pass_rate, t_match, t_ransac))

    os.makedirs('results', exist_ok=True)
    csv_path = 'results/ransac_sanity_check.csv'
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write('dataset,method,pair_type,n_pairs,matches_mean,matches_median,inliers_mean,'
                'inliers_median,pass_rate_pct,ms_match_median,ms_ransac_median\n')
        for r in rows:
            f.write(','.join(f'{x:.3f}' if isinstance(x, float) else str(x) for x in r) + '\n')
    print(f'\n>> Saved {csv_path}')

    # Visual check on query #0
    g0 = cfg['gnd'][0]
    pos0 = int(g0['easy'][0]) if len(g0['easy']) > 0 else int(g0['hard'][0])
    excl0 = set(map(int, g0['easy'])) | set(map(int, g0['hard'])) | set(map(int, g0['junk']))
    neg0 = next(i for i in range(cfg['n']) if i not in excl0)
    _save_sanity_plot(cfg, 0, pos0, neg0, q_sift, db_sift, ratio, thresh, max_iters,
                      'results/ransac_sanity_check.png')


def main():
    ap = argparse.ArgumentParser(description='T2 #39 & #46: RootSIFT matching + custom affine RANSAC.')
    ap.add_argument('--sanity-check', action='store_true', help='run pos/neg sanity check vs cv2.estimateAffine2D')
    ap.add_argument('--dataset', default='roxford5k', choices=['roxford5k', 'rparis6k'])
    ap.add_argument('--ratio', type=float, default=0.8)
    ap.add_argument('--thresh', type=float, default=15.0)
    ap.add_argument('--max-iters', type=int, default=500)
    ap.add_argument('--min-inliers', type=int, default=12)
    args = ap.parse_args()

    if args.sanity_check:
        run_sanity_check(args.dataset, args.ratio, args.thresh, args.max_iters, args.min_inliers)
    else:
        ap.print_help()


if __name__ == '__main__':
    main()
