# @file extract_sift.py
# @author Matej Koscelnik (xkosce01)
# @brief Parallel SIFT extraction (<=1000 strongest keypoints, uint8 descriptors,
#        float32 (x, y, size, angle) keypoints; queries cropped to bounding box).
#        Stores compact flat mmap-friendly arrays in data/features/<dataset>/sift/:
#          db_sift_desc.npy    (total_kp, 128) uint8
#          db_sift_kp.npy      (total_kp, 4)   float32  [x, y, size, angle]
#          db_sift_offsets.npy (N + 1,)        int64
#          q_sift_desc.npy, q_sift_kp.npy, q_sift_offsets.npy (for test datasets)
#        Also provides DiskSIFT for on-demand mmap loading during stage 2.

import argparse
import multiprocessing as mp
import os
import re
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np

CIRTORCH = os.environ.get('CIRTORCH_ROOT', os.path.expanduser('~/cnnimageretrieval-pytorch'))
sys.path.insert(0, CIRTORCH)

_WORKER_SIFT = None
_WORKER_NFEATURES = 1000


def _init_worker(nfeatures):
    global _WORKER_SIFT, _WORKER_NFEATURES
    _WORKER_NFEATURES = nfeatures
    _WORKER_SIFT = cv2.SIFT.create(nfeatures=nfeatures)


def extract_one(task):
    """Extract up to nfeatures SIFT keypoints & uint8 descriptors from one image."""
    path, bbx = task
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return np.empty((0, 4), dtype=np.float32), np.empty((0, 128), dtype=np.uint8)

    if bbx is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in bbx]
        h, w = img.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            img = img[y1:y2, x1:x2]

    sift = _WORKER_SIFT if _WORKER_SIFT is not None else cv2.SIFT.create(nfeatures=_WORKER_NFEATURES)
    kps, desc = sift.detectAndCompute(img, None)
    if not kps or desc is None or len(kps) == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty((0, 128), dtype=np.uint8)

    if len(kps) > _WORKER_NFEATURES:
        order = np.argsort([-kp.response for kp in kps])[:_WORKER_NFEATURES]
        kps = [kps[i] for i in order]
        desc = desc[order]

    kp_arr = np.array([[kp.pt[0], kp.pt[1], kp.size, kp.angle] for kp in kps], dtype=np.float32)
    desc_arr = np.clip(np.round(desc), 0, 255).astype(np.uint8)
    return kp_arr, desc_arr


def _pack_and_save(tasks, out_dir, prefix, nfeatures, workers):
    """Run multiprocessing SIFT extraction and save flat .npy arrays atomically."""
    n = len(tasks)
    t0 = time.perf_counter()
    if workers <= 1:
        _init_worker(nfeatures)
        results = [extract_one(t) for t in tasks]
    else:
        chunksize = max(1, min(64, n // (workers * 4) + 1))
        with mp.Pool(processes=workers, initializer=_init_worker, initargs=(nfeatures,)) as pool:
            results = pool.map(extract_one, tasks, chunksize=chunksize)
    elapsed = time.perf_counter() - t0

    offsets = np.zeros(n + 1, dtype=np.int64)
    for i, (kp_arr, _) in enumerate(results):
        offsets[i + 1] = offsets[i] + len(kp_arr)

    total_kp = int(offsets[-1])
    kp_all = np.empty((total_kp, 4), dtype=np.float32)
    desc_all = np.empty((total_kp, 128), dtype=np.uint8)
    for i, (kp_arr, desc_arr) in enumerate(results):
        lo, hi = offsets[i], offsets[i + 1]
        if hi > lo:
            kp_all[lo:hi] = kp_arr
            desc_all[lo:hi] = desc_arr

    tmp_dir = os.path.join(tempfile.gettempdir(), f'sift_tmp_{os.getpid()}_{prefix}')
    os.makedirs(tmp_dir, exist_ok=True)
    files = {
        f'{prefix}_sift_desc.npy': desc_all,
        f'{prefix}_sift_kp.npy': kp_all,
        f'{prefix}_sift_offsets.npy': offsets,
    }
    try:
        for fn, arr in files.items():
            np.save(os.path.join(tmp_dir, fn), arr)
        os.makedirs(out_dir, exist_ok=True)
        total_bytes = 0
        for fn in files:
            src = os.path.join(tmp_dir, fn)
            dst = os.path.join(out_dir, fn)
            total_bytes += os.path.getsize(src)
            shutil.copy2(src, dst)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    avg_kp = total_kp / max(1, n)
    kb_per_img = (total_bytes / 1024.0) / max(1, n)
    rate = n / max(1e-6, elapsed)
    print(f'  [{prefix}] N={n}, total_kp={total_kp} (avg {avg_kp:.1f}/img), '
          f'{elapsed:.1f} s ({rate:.1f} img/s), {total_bytes / 1e6:.2f} MB ({kb_per_img:.1f} kB/img)')


class DiskSIFT:
    """On-demand SIFT loader backed by mmap_mode='r' .npy files (0 DB feature RAM)."""

    def __init__(self, sift_dir, prefix='db', local_cache_dir='/content/sift_cache'):
        src_dir = os.path.abspath(sift_dir)
        real_dir = os.path.realpath(sift_dir)
        use_dir = src_dir
        if local_cache_dir and '/content/drive' in real_dir:
            ds_tag = os.path.basename(os.path.dirname(src_dir))
            cache_dir = os.path.join(local_cache_dir, ds_tag)
            os.makedirs(cache_dir, exist_ok=True)
            for suffix in ('desc.npy', 'kp.npy', 'offsets.npy'):
                fn = f'{prefix}_sift_{suffix}'
                src = os.path.join(src_dir, fn)
                dst = os.path.join(cache_dir, fn)
                if not os.path.isfile(dst) or os.path.getsize(dst) != os.path.getsize(src):
                    shutil.copy2(src, dst)
            use_dir = cache_dir

        self.desc_path = os.path.join(use_dir, f'{prefix}_sift_desc.npy')
        self.kp_path = os.path.join(use_dir, f'{prefix}_sift_kp.npy')
        self.offsets_path = os.path.join(use_dir, f'{prefix}_sift_offsets.npy')

        self.desc = np.load(self.desc_path, mmap_mode='r')
        self.kp = np.load(self.kp_path, mmap_mode='r')
        self.offsets = np.load(self.offsets_path)

    def __len__(self):
        return len(self.offsets) - 1

    @property
    def disk_bytes_per_image(self):
        total = (os.path.getsize(self.desc_path) +
                 os.path.getsize(self.kp_path) +
                 os.path.getsize(self.offsets_path))
        return total / max(1, len(self))

    def get(self, idx):
        """Return (kp_float32, desc_uint8) contiguous arrays for image idx."""
        lo = int(self.offsets[idx])
        hi = int(self.offsets[idx + 1])
        if hi <= lo:
            return np.empty((0, 4), dtype=np.float32), np.empty((0, 128), dtype=np.uint8)
        return np.array(self.kp[lo:hi], copy=True), np.array(self.desc[lo:hi], copy=True)


class OnTheFlySIFT:
    """On-demand SIFT extractor from raw image files (0 disk feature storage, 0 RAM index)."""

    def __init__(self, img_root, list_file, nfeatures=1000, cache=True):
        self.img_root = os.path.expanduser(img_root)
        self.paths = [
            os.path.normpath(os.path.join(self.img_root, rel))
            for rel in _list_images(self.img_root, os.path.expanduser(list_file) if list_file else None)
        ]
        self.nfeatures = nfeatures
        self.sift = cv2.SIFT.create(nfeatures=nfeatures)
        self.cache = cache
        self._cache = {}
        self._extract_ms = {}

    def __len__(self):
        return len(self.paths)

    @property
    def offsets_nbytes(self):
        return 0

    @property
    def disk_bytes_per_image(self):
        return 0.0

    def get_timed(self, idx):
        """Return (kp_float32, desc_uint8, uncached_extract_ms)."""
        idx = int(idx)
        if idx in self._cache:
            kp, desc = self._cache[idx]
            return kp, desc, self._extract_ms[idx]

        t0 = time.perf_counter()
        img = cv2.imread(self.paths[idx], cv2.IMREAD_GRAYSCALE)
        if img is None:
            kp_arr = np.empty((0, 4), dtype=np.float32)
            desc_arr = np.empty((0, 128), dtype=np.uint8)
        else:
            kps, desc = self.sift.detectAndCompute(img, None)
            if not kps or desc is None or len(kps) == 0:
                kp_arr = np.empty((0, 4), dtype=np.float32)
                desc_arr = np.empty((0, 128), dtype=np.uint8)
            else:
                if len(kps) > self.nfeatures:
                    order = np.argsort([-kp.response for kp in kps])[:self.nfeatures]
                    kps = [kps[i] for i in order]
                    desc = desc[order]
                kp_arr = np.array([[kp.pt[0], kp.pt[1], kp.size, kp.angle] for kp in kps], dtype=np.float32)
                desc_arr = np.clip(np.round(desc), 0, 255).astype(np.uint8)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._extract_ms[idx] = dt_ms
        if self.cache:
            self._cache[idx] = (kp_arr, desc_arr)
        return kp_arr, desc_arr, dt_ms

    def get(self, idx):
        kp, desc, _ = self.get_timed(idx)
        return kp, desc


class MultiDiskSIFT:
    """Concatenated SIFT providers across test + distractor datasets (ID >= N_test -> distractor)."""

    def __init__(self, sift_sources, prefix='db', local_cache_dir='/content/sift_cache'):
        self.parts = [
            DiskSIFT(d, prefix=prefix, local_cache_dir=local_cache_dir) if isinstance(d, str) else d
            for d in sift_sources
        ]
        self.offsets = np.cumsum([0] + [len(p) for p in self.parts])

    def __len__(self):
        return int(self.offsets[-1])

    @property
    def offsets_nbytes(self):
        return sum(p.offsets_nbytes if hasattr(p, 'offsets_nbytes') else p.offsets.nbytes for p in self.parts)

    @property
    def disk_bytes_per_image(self):
        total = sum(p.disk_bytes_per_image * len(p) for p in self.parts)
        return total / max(1, len(self))

    def get_timed(self, idx):
        idx = int(idx)
        part_i = int(np.searchsorted(self.offsets[1:], idx, side='right'))
        local_idx = idx - int(self.offsets[part_i])
        part = self.parts[part_i]
        if hasattr(part, 'get_timed'):
            return part.get_timed(local_idx)
        t0 = time.perf_counter()
        kp, desc = part.get(local_idx)
        return kp, desc, (time.perf_counter() - t0) * 1000.0

    def get(self, idx):
        idx = int(idx)
        part_i = int(np.searchsorted(self.offsets[1:], idx, side='right'))
        local_idx = idx - int(self.offsets[part_i])
        return self.parts[part_i].get(local_idx)


def _list_images(root, list_file):
    if list_file:
        with open(list_file, encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip()]
    rel = []
    for d, _, files in os.walk(root):
        for fn in files:
            if fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                rel.append(os.path.relpath(os.path.join(d, fn), root))
    return sorted(rel)


def main():
    ap = argparse.ArgumentParser(description='T1 #57: Parallel SIFT extraction (<=1000 keypoints, uint8).')
    ap.add_argument('--datasets', default='roxford5k,rparis6k',
                    help='comma-separated test datasets (roxford5k,rparis6k)')
    ap.add_argument('--root', default=None, help='custom image folder (for distractors / Holidays)')
    ap.add_argument('--list', default=None, help='text file of relative paths under --root')
    ap.add_argument('--name', default=None, help='output folder name in data/features/<name>/sift/')
    ap.add_argument('--nfeatures', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=0, help='0 = os.cpu_count()')
    ap.add_argument('--skip-existing', action='store_true')
    args = ap.parse_args()

    workers = args.workers if args.workers > 0 else (os.cpu_count() or 4)
    feat_root = os.path.join(CIRTORCH, 'data', 'features')

    if args.root:
        if not args.name:
            raise ValueError('--name is required when --root is provided')
        root = os.path.expanduser(args.root)
        rel = _list_images(root, os.path.expanduser(args.list) if args.list else None)
        tasks = [(os.path.normpath(os.path.join(root, r)), None) for r in rel]
        out_dir = os.path.join(feat_root, args.name, 'sift')
        off_path = os.path.join(out_dir, 'db_sift_offsets.npy')
        if args.skip_existing and os.path.isfile(off_path) and len(np.load(off_path)) - 1 == len(tasks):
            print(f'>> {args.name}: SIFT already exists ({len(tasks)} images), skipping')
            return
        print(f'>> Extracting SIFT for {args.name} ({len(tasks)} images, workers={workers}) ...')
        _pack_and_save(tasks, out_dir, 'db', args.nfeatures, workers)
        return

    from cirtorch.datasets.testdataset import configdataset
    data_test = os.path.join(CIRTORCH, 'data', 'test')
    for ds in [d.strip() for d in re.split(r'[,\s]+', args.datasets) if d.strip()]:
        cfg = configdataset(ds, data_test)
        out_dir = os.path.join(feat_root, ds, 'sift')
        db_off = os.path.join(out_dir, 'db_sift_offsets.npy')
        q_off = os.path.join(out_dir, 'q_sift_offsets.npy')

        if args.skip_existing and os.path.isfile(db_off) and os.path.isfile(q_off):
            if len(np.load(db_off)) - 1 == cfg['n'] and len(np.load(q_off)) - 1 == cfg['nq']:
                print(f'>> {ds}: SIFT already exists (db={cfg["n"]}, q={cfg["nq"]}), skipping')
                continue

        print(f'>> Extracting SIFT for {ds} (db={cfg["n"]}, q={cfg["nq"]}, workers={workers}) ...')
        db_tasks = [(cfg['im_fname'](cfg, i), None) for i in range(cfg['n'])]
        q_tasks = [(cfg['qim_fname'](cfg, i), tuple(cfg['gnd'][i]['bbx'])) for i in range(cfg['nq'])]
        _pack_and_save(db_tasks, out_dir, 'db', args.nfeatures, workers)
        _pack_and_save(q_tasks, out_dir, 'q', args.nfeatures, workers)
        print(f'>> Saved {ds} SIFT to {out_dir}')


if __name__ == '__main__':
    main()
