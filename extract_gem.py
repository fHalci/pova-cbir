# @file extract_gem.py
# @author Filip Halčišák (xhalci02)
# @brief Extracts GeM descriptors for an arbitrary set of images (training images,
#        distractors) with the same settings as the test descriptors: ResNet101-GeM,
#        multi-scale [1, 1/sqrt(2), 1/2], learned whitening retrieval-SfM-120k,
#        L2 normalization.
#        Usage:
#          SfM-120k training subset (descriptors for ITQ training):
#            python3 extract_gem.py --root ~/sfm/ims --list ~/sfm/subset.txt --name sfm120k_train
#          R1M distractors (all images under --root, sorted by path):
#            python3 extract_gem.py --root ~/r1m --name r1m_10k
#        Output: <cirtorch>/data/features/<name>/db_gem.npy (N, 2048) float32
#                <cirtorch>/data/features/<name>/images.txt (row i = image ID i)
#        Images are processed in chunks (--chunk) that are saved to <name>/parts/;
#        an interrupted run continues from the last finished chunk when started again.
#        Truncated JPEG files (e.g. from an interrupted download) are loaded as far as
#        possible instead of stopping the extraction; their number is reported.
# @note  Uses network loading, extract_vectors and whitenapply from cirtorch
#        (cnnimageretrieval-pytorch, MIT License); the network is loaded exactly
#        as in cirtorch/examples/test.py.

import os, sys, time, argparse
import numpy as np
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True    # do not crash on a damaged image file

CIRTORCH = os.path.expanduser('~/cnnimageretrieval-pytorch')
sys.path.insert(0, CIRTORCH)
from torch.utils.model_zoo import load_url
from torchvision import transforms
from cirtorch.networks.imageretrievalnet import init_network, extract_vectors
from cirtorch.utils.whiten import whitenapply
from cirtorch.utils.general import get_data_root

NETWORK_URL = ('http://cmp.felk.cvut.cz/cnnimageretrieval/data/networks/'
               'retrieval-SfM-120k/retrievalSfM120k-resnet101-gem-b80fb85.pth')   # same as in test.py
WHITENING = 'retrieval-SfM-120k'
MS = [1, 1 / 2 ** (1 / 2), 1 / 2]
IMAGE_SIZE = 1024


def load_net():
    """Load the pretrained ResNet101-GeM exactly as cirtorch/examples/test.py does."""
    state = load_url(NETWORK_URL, model_dir=os.path.join(get_data_root(), 'networks'))
    meta = state['meta']
    net_params = {
        'architecture': meta['architecture'], 'pooling': meta['pooling'],
        'local_whitening': meta.get('local_whitening', False), 'regional': meta.get('regional', False),
        'whitening': meta.get('whitening', False), 'mean': meta['mean'], 'std': meta['std'],
        'pretrained': False,
    }
    net = init_network(net_params)
    net.load_state_dict(state['state_dict'])
    if 'Lw' in meta:
        net.meta['Lw'] = meta['Lw']       # precomputed whitening
    return net


def list_images(root, list_file):
    """Relative image paths: from list_file, or all files under root sorted by path."""
    if list_file:
        with open(list_file) as f:
            return [l.strip() for l in f if l.strip()]
    rel = []
    for d, _, files in os.walk(root):
        rel += [os.path.relpath(os.path.join(d, fn), root) for fn in files]
    return sorted(rel)


def is_truncated(path):
    """A complete JPEG file ends with the end-of-image marker FF D9."""
    if not path.lower().endswith(('.jpg', '.jpeg')):
        return False
    if os.path.getsize(path) < 2:
        return True
    with open(path, 'rb') as f:
        f.seek(-2, os.SEEK_END)
        return f.read(2) != b'\xff\xd9'


def main():
    ap = argparse.ArgumentParser(description='Extract GeM descriptors for a set of images.')
    ap.add_argument('--root', required=True, help='folder with the images')
    ap.add_argument('--list', default=None, help='text file with image paths relative to --root')
    ap.add_argument('--name', required=True, help='output folder name in data/features/')
    ap.add_argument('--chunk', type=int, default=5000, help='images per saved chunk')
    args = ap.parse_args()

    root = os.path.expanduser(args.root)
    rel = list_images(root, os.path.expanduser(args.list) if args.list else None)
    images = [os.path.normpath(os.path.join(root, r)) for r in rel]
    keep = [os.path.isfile(p) for p in images]
    if not all(keep):
        print(f'!! {keep.count(False)} files missing -> skipping them')
        images = [p for p, k in zip(images, keep) if k]
        rel = [r for r, k in zip(rel, keep) if k]
    print(f'>> images to process: {len(images)}')
    n_trunc = sum(is_truncated(p) for p in images)
    if n_trunc:
        print(f'!! {n_trunc} truncated JPEG files, they are loaded as far as possible')

    net = load_net()
    msp = net.pool.p.item()               # GeM parameter p, as in test.py for multi-scale
    print(f'>> multi-scale {MS}, msp = {msp:.4f}')
    net.cuda()
    net.eval()
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=net.meta['mean'], std=net.meta['std']),
    ])

    out = os.path.join(get_data_root(), 'features', args.name)
    parts_dir = os.path.join(out, 'parts')
    os.makedirs(parts_dir, exist_ok=True)
    Lw = net.meta['Lw'][WHITENING]['ms']

    t = time.time()
    n_chunks = (len(images) + args.chunk - 1) // args.chunk
    parts = []
    for c in range(n_chunks):
        part_fn = os.path.join(parts_dir, f'part_{c:04d}_of_{n_chunks:04d}_{args.chunk}.npy')
        parts.append(part_fn)
        if os.path.isfile(part_fn):
            print(f'>> chunk {c + 1}/{n_chunks} already done, skipping')
            continue
        print(f'>> chunk {c + 1}/{n_chunks}')
        chunk = images[c * args.chunk:(c + 1) * args.chunk]
        vecs = extract_vectors(net, chunk, IMAGE_SIZE, transform, ms=MS, msp=msp).numpy()   # (D, n)
        vecs_lw = whitenapply(vecs, Lw['m'], Lw['P'])      # (D, n), whitened and L2-normalized
        np.save(part_fn, vecs_lw.T.astype(np.float32))
    print(f'\n>> extraction: {(time.time() - t) / 60:.1f} min')

    X = np.concatenate([np.load(p) for p in parts])
    np.save(os.path.join(out, 'db_gem.npy'), X)
    with open(os.path.join(out, 'images.txt'), 'w') as f:
        f.write('\n'.join(rel) + '\n')
    print(f'>> saved {X.shape} to {out}, norms of the first 3: {np.linalg.norm(X[:3], axis=1).round(3)}')


if __name__ == '__main__':
    main()
