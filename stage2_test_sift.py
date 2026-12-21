# @file stage2_test_sift.py
# @author Matej Koscelnik (xkosce01)
# @brief sanity check: extract SIFT (nfeatures=1000) with OpenCV, transform to
#        RootSIFT, match with vectorized Lowe's ratio test (0.8) on a positive vs.
#        negative image pair from ROxford5k/RParis6k, and save a headless
#        visualization to results/sift_sanity_check.png.

import argparse
import os
import sys

import cv2
import numpy as np

CIRTORCH = os.path.expanduser('~/cnnimageretrieval-pytorch')
sys.path.insert(0, CIRTORCH)


def to_rootsift(desc, eps=1e-7):
    """Convert uint8/float SIFT descriptors (N, 128) to L2-normalized RootSIFT float32."""
    if desc is None or len(desc) == 0:
        return np.empty((0, 128), dtype=np.float32)
    x = desc.astype(np.float32)
    x /= (x.sum(axis=1, keepdims=True) + eps)
    np.sqrt(x, out=x)
    x /= (np.linalg.norm(x, axis=1, keepdims=True) + eps)
    return x


def match_rootsift_ratio(q_desc, db_desc, ratio=0.8):
    """Vectorized RootSIFT matching with Lowe's ratio test. Returns list of cv2.DMatch."""
    if len(q_desc) == 0 or len(db_desc) < 2:
        return []
    # For L2-normalized vectors, ||a - b||^2 = 2 - 2 * (a . b)
    sims = q_desc @ db_desc.T
    dists = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * sims))
    idx2 = np.argpartition(dists, 2, axis=1)[:, :2]
    rows = np.arange(len(q_desc))
    d_pair = dists[rows[:, None], idx2]
    order = np.argsort(d_pair, axis=1)
    best_idx = idx2[rows, order[:, 0]]
    d1 = d_pair[rows, order[:, 0]]
    d2 = d_pair[rows, order[:, 1]]
    keep = d1 < ratio * d2
    return [
        cv2.DMatch(_queryIdx=int(qi), _trainIdx=int(ti), _distance=float(dist))
        for qi, ti, dist in zip(rows[keep], best_idx[keep], d1[keep])
    ]


def load_gray_cropped(path, bbx=None):
    """Load grayscale image and optionally crop to (x1, y1, x2, y2) bounding box."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f'Could not read image: {path}')
    if bbx is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in bbx]
        h, w = img.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            img = img[y1:y2, x1:x2]
    return img


def resize_to_height(img, height=480):
    scale = height / float(img.shape[0])
    width = max(1, int(round(img.shape[1] * scale)))
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser(description='T1 #55 SIFT + RootSIFT sanity check on a pos/neg pair.')
    ap.add_argument('--dataset', default='roxford5k', choices=['roxford5k', 'rparis6k'])
    ap.add_argument('--query-idx', type=int, default=0)
    ap.add_argument('--nfeatures', type=int, default=1000)
    ap.add_argument('--ratio', type=float, default=0.8)
    ap.add_argument('--out', default='results/sift_sanity_check.png')
    args = ap.parse_args()

    from cirtorch.datasets.testdataset import configdataset

    data_test = os.path.join(CIRTORCH, 'data', 'test')
    cfg = configdataset(args.dataset, data_test)
    gnd = cfg['gnd'][args.query_idx]

    q_path = cfg['qim_fname'](cfg, args.query_idx)
    pos_pool = list(gnd['easy']) if len(gnd['easy']) > 0 else list(gnd['hard'])
    if not pos_pool:
        raise RuntimeError(f'Query {args.query_idx} has no positive images.')
    pos_id = int(pos_pool[0])

    excluded = set(map(int, gnd['easy'])) | set(map(int, gnd['hard'])) | set(map(int, gnd['junk']))
    neg_id = next(i for i in range(cfg['n']) if i not in excluded)

    q_img = load_gray_cropped(q_path, gnd.get('bbx'))
    pos_img = load_gray_cropped(cfg['im_fname'](cfg, pos_id))
    neg_img = load_gray_cropped(cfg['im_fname'](cfg, neg_id))

    sift = cv2.SIFT.create(nfeatures=args.nfeatures)
    q_kp, q_desc = sift.detectAndCompute(q_img, None)
    p_kp, p_desc = sift.detectAndCompute(pos_img, None)
    n_kp, n_desc = sift.detectAndCompute(neg_img, None)

    q_rs = to_rootsift(q_desc)
    p_rs = to_rootsift(p_desc)
    n_rs = to_rootsift(n_desc)

    pos_matches = match_rootsift_ratio(q_rs, p_rs, ratio=args.ratio)
    neg_matches = match_rootsift_ratio(q_rs, n_rs, ratio=args.ratio)

    print(f'>> Dataset: {args.dataset}, query #{args.query_idx} ({cfg["qimlist"][args.query_idx]})')
    print(f'   Query keypoints   : {len(q_kp)}')
    print(f'   Positive (id={pos_id:4d}): {len(p_kp)} keypoints -> {len(pos_matches)} RootSIFT matches')
    print(f'   Negative (id={neg_id:4d}): {len(n_kp)} keypoints -> {len(neg_matches)} RootSIFT matches')

    vis_pos = cv2.drawMatches(
        q_img, q_kp, pos_img, p_kp, pos_matches[:60], np.empty((0, 0), dtype=np.uint8),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    vis_neg = cv2.drawMatches(
        q_img, q_kp, neg_img, n_kp, neg_matches[:60], np.empty((0, 0), dtype=np.uint8),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    vis_pos = resize_to_height(vis_pos, 420)
    vis_neg = resize_to_height(vis_neg, 420)
    max_w = max(vis_pos.shape[1], vis_neg.shape[1])

    def pad_width(im, w):
        if im.shape[1] == w:
            return im
        return cv2.copyMakeBorder(im, 0, 0, 0, w - im.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0))

    cv2.putText(vis_pos, f'POSITIVE id={pos_id}: {len(pos_matches)} matches', (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.putText(vis_neg, f'NEGATIVE id={neg_id}: {len(neg_matches)} matches', (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    combined = np.vstack([pad_width(vis_pos, max_w), pad_width(vis_neg, max_w)])
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    cv2.imwrite(args.out, combined)
    print(f'>> Saved visualization to {args.out}')


if __name__ == '__main__':
    main()
