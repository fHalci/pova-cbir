# @file pairs.py
# @author Filip Halčišák (xhalci02)
# @brief Matching / non-matching pairs of retrieval-SfM-120k training images for the learned
#        hashing layer (extension of stage 1). Works on precomputed GeM descriptors of the
#        15k-image subset (extract_gem.py --name sfm120k_train), no images are needed.
#          - positive pairs (y = 1): the official query-positive pairs of retrieval-SfM-120k
#            (images that share 3D points of the same landmark), kept if both images are in
#            the subset
#          - negative pairs (y = 0): for every positive anchor one hard negative (one of the
#            most similar images from a DIFFERENT cluster = different landmark, by GeM cosine)
#            and one random negative from another cluster; re-sampled every epoch
#        The 'train' split is used for training, the 'val' split for validation.
#        Running this file prints the pair statistics and runs one training epoch of a
#        tanh hashing layer with a contrastive loss as a smoke test.

import os, pickle, time, argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from lsh_eval import DATA

FEATURES = os.path.join(DATA, 'features', 'sfm120k_train')
DB_PKL = os.path.join(DATA, 'train', 'retrieval-SfM-120k', 'retrieval-SfM-120k.pkl')


def load_subset():
    """GeM descriptors (N, 2048) of the training subset and the image IDs (cids) of the rows."""
    X = np.load(os.path.join(FEATURES, 'db_gem.npy'))
    with open(os.path.join(FEATURES, 'images.txt')) as f:
        cids = [os.path.basename(l.strip()) for l in f if l.strip()]
    assert len(cids) == len(X), 'images.txt does not match db_gem.npy'
    return X, cids


class SplitPairs:
    """Positive pairs and negative sampling for one split ('train' or 'val') of retrieval-SfM-120k."""

    def __init__(self, X, cids, db, split, n_hard=10, chunk=2048):
        d = db[split]
        row_of = {c: i for i, c in enumerate(cids)}
        sub = np.array([row_of.get(c, -1) for c in d['cids']])      # db index -> subset row (-1 = absent)
        cluster = np.asarray(d['cluster'])

        present = sub >= 0
        self.rows = sub[present]                                    # subset rows that belong to this split
        self.row_cluster = np.full(len(X), -1)
        self.row_cluster[self.rows] = cluster[present]

        q, p = sub[np.asarray(d['qidxs'])], sub[np.asarray(d['pidxs'])]
        keep = (q >= 0) & (p >= 0) & (q != p)
        self.pos = np.unique(np.stack([q[keep], p[keep]], axis=1), axis=0)   # (P, 2) subset rows

        anchors = np.unique(self.pos[:, 0])
        self.hard = {}
        Xs = X[self.rows]
        cl_s = self.row_cluster[self.rows]
        for i in range(0, len(anchors), chunk):
            a = anchors[i:i + chunk]
            S = X[a] @ Xs.T                                         # cosine similarities
            S[self.row_cluster[a][:, None] == cl_s[None, :]] = -np.inf
            top = np.argpartition(-S, n_hard, axis=1)[:, :n_hard]
            for r, t in zip(a, top):
                self.hard[int(r)] = self.rows[t]

    def epoch_pairs(self, rng):
        """All pairs of one epoch: positives + one hard and one random negative per positive."""
        P = len(self.pos)
        a, b = self.pos[:, 0], self.pos[:, 1]
        hard = np.array([rng.choice(self.hard[int(x)]) for x in a])
        rnd = self.rows[rng.integers(0, len(self.rows), P)]
        clash = self.row_cluster[rnd] == self.row_cluster[a]        # same landmark by chance -> resample
        while clash.any():
            rnd[clash] = self.rows[rng.integers(0, len(self.rows), clash.sum())]
            clash = self.row_cluster[rnd] == self.row_cluster[a]
        A = np.concatenate([a, a, a])
        B = np.concatenate([b, hard, rnd])
        y = np.concatenate([np.ones(P), np.zeros(P), np.zeros(P)]).astype(np.float32)
        return A, B, y


class PairDataset(Dataset):
    """Returns (xa, xb, y): two GeM descriptors and 1 = same landmark, 0 = different."""

    def __init__(self, X, A, B, y):
        self.X, self.A, self.B, self.y = torch.from_numpy(X), A, B, torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[self.A[i]], self.X[self.B[i]], self.y[i]


def pair_loader(X, split_pairs, epoch, batch_size=256, shuffle=True, seed=0):
    """DataLoader over the pairs of one epoch (negatives re-sampled with a per-epoch seed)."""
    A, B, y = split_pairs.epoch_pairs(np.random.default_rng(seed + epoch))
    return DataLoader(PairDataset(X, A, B, y), batch_size=batch_size, shuffle=shuffle)


def load_pairs(n_hard=10):
    X, cids = load_subset()
    with open(DB_PKL, 'rb') as f:
        db = pickle.load(f)
    return X, SplitPairs(X, cids, db, 'train', n_hard), SplitPairs(X, cids, db, 'val', n_hard)


def contrastive(ha, hb, y, margin):
    """y = 1: pull together (d^2); y = 0: push apart until the distance reaches the margin."""
    d = (ha - hb).norm(dim=1)
    return (0.5 * y * d ** 2 + 0.5 * (1 - y) * torch.relu(margin - d) ** 2).mean()


def main():
    ap = argparse.ArgumentParser(description='Build SfM-120k pairs and run one smoke-test epoch.')
    ap.add_argument('--bits', type=int, default=128)
    args = ap.parse_args()

    t = time.time()
    X, tr, va = load_pairs()
    print(f'>> pairs built in {time.time() - t:.1f} s')
    for name, s in [('train', tr), ('val', va)]:
        n_cl = len(np.unique(s.row_cluster[s.rows]))
        print(f'   {name}: {len(s.rows)} images in {n_cl} clusters, {len(s.pos)} positive pairs '
              f'-> {3 * len(s.pos)} pairs per epoch (1 positive : 2 negatives)')

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    layer = torch.nn.Linear(X.shape[1], args.bits).to(dev)
    opt = torch.optim.Adam(layer.parameters(), lr=1e-3)
    margin = args.bits ** 0.5

    def val_loss():
        with torch.no_grad():
            L = [contrastive(torch.tanh(layer(xa.to(dev))), torch.tanh(layer(xb.to(dev))), y.to(dev), margin).item()
                 for xa, xb, y in pair_loader(X, va, 0, shuffle=False)]
        return float(np.mean(L))

    xa, xb, y = next(iter(pair_loader(X, tr, 0)))
    print(f'>> one batch: xa {tuple(xa.shape)}, xb {tuple(xb.shape)}, y {tuple(y.shape)}, '
          f'positives in batch {int(y.sum())}')
    print(f'>> val loss before: {val_loss():.4f}')
    t = time.time()
    for xa, xb, y in pair_loader(X, tr, 0):
        xa, xb, y = xa.to(dev), xb.to(dev), y.to(dev)
        loss = contrastive(torch.tanh(layer(xa)), torch.tanh(layer(xb)), y, margin)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f'>> one epoch on {dev}: {time.time() - t:.1f} s, val loss after: {val_loss():.4f}')


if __name__ == '__main__':
    main()
