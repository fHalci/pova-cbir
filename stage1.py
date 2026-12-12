# @file stage1.py
# @author Filip Halčišák (xhalci02)
# @brief Stage 1 of the retrieval system as it runs online, on the real descriptors:
#          1. only the packed binary codes of the database are kept in RAM,
#          2. Hamming search (XOR + popcount) and selection of the top-K1 candidates
#             without sorting the whole database (argpartition),
#          3. the float GeM descriptors are read from disk (memory-mapped .npy) only for
#             the K1 candidates and the candidates are re-scored by exact cosine similarity,
#          4. the top-K2 shortlist is saved for stage 2 (RANSAC re-ranking).
#        Reports recall@K1, recall@K2 and mAP of the stage-1 output, the time of every step
#        per query and the RAM of the index; verifies the Hamming distances bit by bit.
#        The hashing model is the one trained by itq_eval.py (models/<method>_<b>_train-*.npz).
#        Output: data/features/<dataset>/ranks_stage1_<method><b>[_<distractors>].npy  (Q, K2) int32
#                data/features/<dataset>/scores_stage1_<method><b>[_<distractors>].npy (Q, K2) float32
#                results/stage1.csv (appended)
#        Distractor IDs follow the test images: ID >= N_test is distractor ID - N_test.

import os, time, argparse
import numpy as np

from lsh_eval import configdataset, DATA, map_mh, recall_at
from hashing import encode, load_model

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')


class DiskVectors:
    """Float GeM descriptors of the database (test images + distractors) read from disk on demand."""

    def __init__(self, paths):
        self.parts = [np.load(p, mmap_mode='r') for p in paths]      # nothing is loaded into RAM
        self.offsets = np.cumsum([0] + [len(p) for p in self.parts])

    def __len__(self):
        return int(self.offsets[-1])

    def get(self, ids):
        """Descriptors (len(ids), D) for the given database IDs, read only for these rows."""
        out = np.empty((len(ids), self.parts[0].shape[1]), dtype=np.float32)
        for k, part in enumerate(self.parts):
            lo, hi = self.offsets[k], self.offsets[k + 1]
            m = (ids >= lo) & (ids < hi)
            if m.any():
                local = ids[m] - lo
                order = np.argsort(local)                              # read in file order
                rows = np.empty_like(local)
                rows[order] = np.arange(len(local))
                out[np.nonzero(m)[0]] = part[local[order]][rows]
        return out

    def iter_chunks(self, size=20000):
        for part in self.parts:
            for i in range(0, len(part), size):
                yield np.asarray(part[i:i + size])


class HammingIndex:
    """Packed binary codes in RAM, searched by Hamming distance."""

    def __init__(self, codes):
        self.codes = np.ascontiguousarray(codes)                       # (N, b/8) uint8
        self.words = self.codes.view(np.uint64) if self.codes.shape[1] % 8 == 0 else None

    @property
    def nbytes(self):
        return self.codes.nbytes

    def distances(self, qcode):
        if self.words is not None:                                     # 8 bytes at once
            q = np.ascontiguousarray(qcode).view(np.uint64)
            return np.bitwise_count(self.words ^ q).sum(axis=1, dtype=np.uint32)
        return np.bitwise_count(self.codes ^ qcode).sum(axis=1, dtype=np.uint32)

    def topk(self, qcode, k):
        """IDs of the k nearest codes (not sorted) and all distances."""
        d = self.distances(qcode)
        k = min(k, len(d) - 1)
        return np.argpartition(d, k)[:k], d


def check_bits(index, qcodes, n=3):
    """Compare the popcount distances with a plain bit-by-bit comparison."""
    db_bits = np.unpackbits(index.codes, axis=1)
    for qc in qcodes[:n]:
        ref = (db_bits != np.unpackbits(qc)).sum(axis=1)
        assert np.array_equal(index.distances(qc), ref), 'Hamming distance mismatch'
    return True


def main():
    ap = argparse.ArgumentParser(description='Online stage 1: Hamming top-K1 + GeM re-scoring from disk.')
    ap.add_argument('--datasets', default='roxford5k,rparis6k')
    ap.add_argument('--method', default='itq', choices=['itq', 'pca-sign', 'lsh'])
    ap.add_argument('--bits', type=int, default=128)
    ap.add_argument('--train', default='sfm120k', help='training set name in the model file name')
    ap.add_argument('--distractors', default=None, help='e.g. r1m_100k')
    ap.add_argument('--k1', type=int, default=1000)
    ap.add_argument('--k2', type=int, default=100)
    args = ap.parse_args()

    model_fn = os.path.join(MODELS, f'{args.method}_{args.bits}_train-{args.train}.npz')
    model = load_model(model_fn)
    print(f'>> model {os.path.basename(model_fn)}, K1 = {args.k1}, K2 = {args.k2}')
    rows = []
    for ds in args.datasets.split(','):
        gnd = configdataset(ds, os.path.join(DATA, 'test'))['gnd']
        paths = [os.path.join(DATA, 'features', ds, 'db_gem.npy')]
        if args.distractors:
            paths.append(os.path.join(DATA, 'features', args.distractors, 'db_gem.npy'))
        vecs = DiskVectors(paths)
        q = np.load(os.path.join(DATA, 'features', ds, 'q_gem.npy'))

        # offline: build the index (encode the whole database chunk by chunk)
        t = time.perf_counter()
        index = HammingIndex(np.concatenate([encode(c, model) for c in vecs.iter_chunks()]))
        t_index = time.perf_counter() - t
        check_bits(index, encode(q[:3], model))

        # online: one query at a time
        T = {'encode': [], 'hamming': [], 'disk': [], 'rescore': []}
        ranks = np.empty((len(q), args.k2), dtype=np.int32)
        scores = np.empty((len(q), args.k2), dtype=np.float32)
        full = np.empty((len(vecs), len(q)), dtype=np.int64)          # only for mAP, not timed
        for i in range(len(q)):
            t0 = time.perf_counter()
            qc = encode(q[i:i + 1], model)[0]
            t1 = time.perf_counter()
            cand, d = index.topk(qc, args.k1)
            t2 = time.perf_counter()
            cv = vecs.get(cand)
            t3 = time.perf_counter()
            s = cv @ q[i]
            order = np.argsort(-s)
            t4 = time.perf_counter()
            for key, dt in zip(T, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
                T[key].append(dt * 1000)
            ranks[i], scores[i] = cand[order[:args.k2]], s[order[:args.k2]]
            # evaluation only: re-scored K1 first, the rest of the database in Hamming order
            rest = np.argsort(d, kind='stable')
            rest = rest[~np.isin(rest, cand)]
            full[:, i] = np.concatenate([cand[order], rest])

        tag = f'{args.method}{args.bits}' + (f'_{args.distractors}' if args.distractors else '')
        out = os.path.join(DATA, 'features', ds)
        np.save(os.path.join(out, f'ranks_stage1_{tag}.npy'), ranks)
        np.save(os.path.join(out, f'scores_stage1_{tag}.npy'), scores)

        M, H = map_mh(full, gnd)
        r1, r2 = recall_at(full, gnd, args.k1), recall_at(full, gnd, args.k2)
        med = {k: float(np.median(v)) for k, v in T.items()}
        total = sum(med.values())
        float_mb = len(vecs) * q.shape[1] * 4 / 1e6
        print(f'\n{ds}: N = {len(vecs)}, index built in {t_index:.1f} s, Hamming check OK')
        print(f'  RAM: codes {index.nbytes / 1e6:.2f} MB (float GeM on disk: {float_mb:.0f} MB)')
        print(f'  mAP M / H = {M:.2f} / {H:.2f}, recall@K1 = {r1:.1f} %, recall@K2 = {r2:.1f} %')
        print('  ms/query (median): ' + ', '.join(f'{k} {v:.2f}' for k, v in med.items())
              + f', total {total:.2f}')
        print(f'  saved ranks_stage1_{tag}.npy ({len(q)}, {args.k2}) for stage 2')
        rows.append((ds, len(vecs), args.method, args.bits, args.k1, args.k2, M, H, r1, r2,
                     index.nbytes / 1e6, med['encode'], med['hamming'], med['disk'], med['rescore'], total))

    os.makedirs('results', exist_ok=True)
    csv = 'results/stage1.csv'
    new = not os.path.isfile(csv)
    with open(csv, 'a') as f:
        if new:
            f.write('dataset,db_size,method,bits,K1,K2,mAP_M,mAP_H,recall_K1,recall_K2,index_MB,'
                    'ms_encode,ms_hamming,ms_disk,ms_rescore,ms_total\n')
        for r in rows:
            f.write(','.join(f'{x:.3f}' if isinstance(x, float) else str(x) for x in r) + '\n')
    print(f'\nAppended to {csv}')


if __name__ == '__main__':
    main()
