# @file train_hash.py
# @author Filip Halčišák (xhalci02)
# @brief Learned hashing layer h = tanh(W x + c), initialised from ITQ, trained on
#        retrieval-SfM-120k pairs (contrastive + quantisation loss); early stopping on
#        10 % held-out landmarks. Saved in the (mu, P) form of hashing.py.
#        --eval: ITQ vs. learned layer on ROxford5k / RParis6k (optionally + distractors).
#        Output: models/learned_<b>_train-sfm120k.npz, results/learned_*.csv

import os, time, pickle, argparse, copy
import numpy as np
import torch

from lsh_eval import configdataset, DATA, load, hamming_ranks, rescore, map_mh, recall_at
from hashing import itq_fit, encode, save_model, load_model
from pairs import load_subset, SplitPairs, pair_loader, DB_PKL

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
BITS = [64, 128, 256]
K1 = 1000


# ---------------------------------------------------------------- data split
def split_landmarks(X, cids, db, val_frac=0.1, seed=0):
    """Hold out val_frac of the training landmarks (clusters with >= 2 images in the subset).

    Returns the pairs of the remaining landmarks (SplitPairs) and the rows / clusters of the
    held-out images (for the retrieval validation)."""
    d = db['train']
    cl_of = {c: k for c, k in zip(d['cids'], d['cluster'])}
    row_cl = np.array([cl_of.get(c, -1) for c in cids])              # -1 = image from the 'val' split
    cl, cnt = np.unique(row_cl[row_cl >= 0], return_counts=True)
    usable = cl[cnt >= 2]
    rng = np.random.default_rng(seed)
    held = set(rng.choice(usable, int(round(val_frac * len(usable))), replace=False).tolist())

    # training pairs: hide the held-out landmarks by removing their images from the id list
    d_fit = dict(d)
    d_fit['cids'] = [c if k not in held else '' for c, k in zip(d['cids'], d['cluster'])]
    fit_pairs = SplitPairs(X, cids, {'train': d_fit}, 'train')

    val_rows = np.nonzero(np.isin(row_cl, list(held)))[0]
    fit_rows = np.nonzero(~np.isin(row_cl, list(held)))[0]           # everything else (for ITQ init)
    return fit_pairs, fit_rows, val_rows, row_cl[val_rows]


def val_map(codes, labels):
    """mAP of the Hamming ranking inside the held-out set, relevant = same landmark."""
    B = np.unpackbits(codes, axis=1).astype(np.float32) * 2 - 1      # +-1, (V, b)
    D = (B.shape[1] - B @ B.T) / 2                                   # Hamming distances
    np.fill_diagonal(D, np.inf)                                      # the query itself is not ranked
    order = np.argsort(D, axis=1, kind='stable')[:, :-1]
    rel = labels[order] == labels[:, None]
    n_rel = rel.sum(1)
    ok = n_rel > 0
    prec = np.cumsum(rel, 1) / np.arange(1, rel.shape[1] + 1)
    ap = (prec * rel).sum(1)[ok] / n_rel[ok]
    return 100 * ap.mean()


# ---------------------------------------------------------------- model
class HashLayer(torch.nn.Module):
    """h = tanh(W x + c); initialised from an ITQ model (mu, P) scaled to unit std."""

    def __init__(self, mu, P, scale):
        super().__init__()
        self.lin = torch.nn.Linear(P.shape[0], P.shape[1])
        with torch.no_grad():
            self.lin.weight.copy_(torch.from_numpy((P / scale).T.copy()))
            self.lin.bias.copy_(torch.from_numpy(-(mu @ P) / scale))

    def forward(self, x):
        return torch.tanh(self.lin(x))

    def to_model(self):
        """Convert to the (mu, P) form of hashing.py: sign(W x + c) = sign((x - mu) @ P)."""
        W = self.lin.weight.detach().cpu().double().numpy()          # (b, D)
        c = self.lin.bias.detach().cpu().double().numpy()            # (b,)
        P = W.T                                                      # (D, b)
        mu = np.linalg.lstsq(P.T, -c, rcond=None)[0]                 # P^T mu = -c (exact, b < D)
        return mu.astype(np.float32), P.astype(np.float32)

    @torch.no_grad()
    def codes(self, X, dev):
        z = self.lin(torch.from_numpy(X).to(dev)).cpu().numpy()
        return np.packbits(z > 0, axis=1)


def loss_fn(ha, hb, y, margin, lam):
    b = ha.shape[1]
    d = ((ha - hb) ** 2).sum(1) / (4 * b)                            # fraction of differing bits
    contr = (y * d + (1 - y) * torch.relu(margin - d)).mean()
    quant = ((ha.abs() - 1) ** 2).mean() + ((hb.abs() - 1) ** 2).mean()
    return contr + lam * quant, d


def train_bits(X, fit_pairs, fit_rows, val_rows, val_lab, b, args, dev, log):
    mu, P = itq_fit(X[fit_rows], b)                                  # ITQ on the training landmarks only
    scale = float(((X[fit_rows] - mu) @ P).std())
    net = HashLayer(mu, P, scale).to(dev)
    itq_val = val_map(encode(X[val_rows], (mu, P)), val_lab)
    assert abs(val_map(net.codes(X[val_rows], dev), val_lab) - itq_val) < 1e-6, 'init != ITQ'

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    best = (itq_val, 0, copy.deepcopy(net.state_dict()))
    print(f'\n== {b} bits: ITQ init val mAP {itq_val:.2f}  (scale {scale:.4f})')
    for ep in range(1, args.epochs + 1):
        net.train()
        t, L, dpos, dneg = time.time(), [], [], []
        for xa, xb, y in pair_loader(X, fit_pairs, ep, batch_size=args.batch, seed=args.seed):
            xa, xb, y = xa.to(dev), xb.to(dev), y.to(dev)
            loss, d = loss_fn(net(xa), net(xb), y, args.margin, args.lam)
            opt.zero_grad()
            loss.backward()
            opt.step()
            L.append(loss.item())
            dpos.append(d[y == 1].mean().item())
            dneg.append(d[y == 0].mean().item())
        net.eval()
        vm = val_map(net.codes(X[val_rows], dev), val_lab)
        mark = ''
        if vm > best[0]:
            best, mark = (vm, ep, copy.deepcopy(net.state_dict())), ' *'
        print(f'   epoch {ep:2d}: loss {np.mean(L):.4f}, d_pos {np.mean(dpos):.3f}, '
              f'd_neg {np.mean(dneg):.3f}, val mAP {vm:.2f}  ({time.time() - t:.1f} s){mark}')
        log.append((b, ep, np.mean(L), np.mean(dpos), np.mean(dneg), vm))

    net.load_state_dict(best[2])
    model = net.to_model()
    
    same = (encode(X, model) == net.codes(X, dev)).mean() * 100
    print(f'   best epoch {best[1]}: val mAP {best[0]:.2f} (ITQ {itq_val:.2f}); '
          f'(mu, P) conversion: {same:.3f} % identical code bytes')
    save_model(os.path.join(MODELS, f'learned_{b}_train-sfm120k.npz'), model)
    return itq_val, best[0], best[1]


# ---------------------------------------------------------------- test evaluation
def evaluate(distractors):
    distr = None
    if distractors:
        distr = np.load(os.path.join(DATA, 'features', distractors, 'db_gem.npy'))
    rows = []
    print(f"{'dataset':10s} {'method':8s} {'bits':>4s} | {'M':>6s} {'H':>6s} | {'R@100':>6s} {'R@1000':>6s} | "
          f"{'M+rs':>6s} {'H+rs':>6s}")
    for ds in ['roxford5k', 'rparis6k']:
        gnd = configdataset(ds, os.path.join(DATA, 'test'))['gnd']
        db, q = load(ds)
        if distr is not None:
            db = np.concatenate([db, distr])
        for b in BITS:
            for name in ['itq', 'learned']:
                model = load_model(os.path.join(MODELS, f'{name}_{b}_train-sfm120k.npz'))
                hr = hamming_ranks(encode(q, model), encode(db, model))
                M, H = map_mh(hr, gnd)
                Mr, Hr = map_mh(rescore(hr, db, q, K1), gnd)
                r100, r1000 = recall_at(hr, gnd, 100), recall_at(hr, gnd, K1)
                print(f'{ds:10s} {name:8s} {b:4d} | {M:6.2f} {H:6.2f} | {r100:6.1f} {r1000:6.1f} | '
                      f'{Mr:6.2f} {Hr:6.2f}')
                rows.append((ds, db.shape[0], name, b, M, H, r100, r1000, Mr, Hr))
    os.makedirs('results', exist_ok=True)
    csv = 'results/learned_vs_itq' + (f'_{distractors}' if distractors else '') + '.csv'
    with open(csv, 'w') as f:
        f.write('dataset,db_size,method,bits,mAP_M,mAP_H,R@100,R@1000,mAP_M_rescore,mAP_H_rescore\n')
        for r in rows:
            f.write(','.join(f'{x:.2f}' if isinstance(x, float) else str(x) for x in r) + '\n')
    print(f'\nSaved: {csv}')


def main():
    ap = argparse.ArgumentParser(description='Train a tanh hashing layer initialised from ITQ.')
    ap.add_argument('--bits', default='64,128,256')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--margin', type=float, default=0.4, help='negatives: target bit-difference fraction')
    ap.add_argument('--lam', type=float, default=0.1, help='weight of the quantisation loss')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--eval', action='store_true', help='only evaluate saved models on ROxford/RParis')
    ap.add_argument('--distractors', default=None, help='with --eval, e.g. r1m_100k')
    args = ap.parse_args()

    if args.eval:
        evaluate(args.distractors)
        return

    torch.manual_seed(args.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    X, cids = load_subset()
    with open(DB_PKL, 'rb') as f:
        db = pickle.load(f)
    fit_pairs, fit_rows, val_rows, val_lab = split_landmarks(X, cids, db, seed=args.seed)
    print(f'>> train: {len(fit_pairs.pos)} positive pairs ({3 * len(fit_pairs.pos)} pairs/epoch), '
          f'ITQ init on {len(fit_rows)} images; val: {len(val_rows)} images of '
          f'{len(np.unique(val_lab))} held-out landmarks; device {dev}')
    print(f'   margin {args.margin}, lambda {args.lam}, lr {args.lr}, epochs {args.epochs}')

    os.makedirs(MODELS, exist_ok=True)
    log, summary = [], []
    for b in [int(x) for x in args.bits.split(',')]:
        summary.append((b,) + train_bits(X, fit_pairs, fit_rows, val_rows, val_lab, b, args, dev, log))

    os.makedirs('results', exist_ok=True)
    with open('results/learned_train.csv', 'w') as f:
        f.write('bits,epoch,loss,d_pos,d_neg,val_mAP\n')
        for r in log:
            f.write(','.join(f'{x:.4f}' if isinstance(x, float) else str(x) for x in r) + '\n')
    print('\nValidation mAP (held-out landmarks, Hamming ranking):')
    for b, itq, best, ep in summary:
        print(f'   {b:3d} bits: ITQ {itq:.2f} -> learned {best:.2f} (epoch {ep})')
    print('Models saved to models/learned_<b>_train-sfm120k.npz; '
          'next: python3 train_hash.py --eval')


if __name__ == '__main__':
    main()
