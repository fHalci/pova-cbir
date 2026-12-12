# @file extract_train.py
# @author Filip Halčišák (xhalci02)
# @brief Extracts GeM descriptors for a random 15k-image subset of the retrieval-SfM-120k
#        training set, with the same settings as the test descriptors (ResNet101-GeM,
#        multi-scale [1, 1/sqrt(2), 1/2], learned whitening, L2 normalization).
#        The descriptors are used to train the binary hashing (PCA-sign, ITQ) on data
#        disjoint from the ROxford5k / RParis6k test sets.
#        Output: data/features/sfm120k_train/db_gem.npy (N, 2048) float32, images.txt


import os, sys, time
import numpy as np
import torch

CIRTORCH = os.path.expanduser('~/cnnimageretrieval-pytorch')
sys.path.insert(0, CIRTORCH)
from torch.utils.model_zoo import load_url
from torchvision import transforms
from cirtorch.networks.imageretrievalnet import init_network, extract_vectors
from cirtorch.utils.whiten import whitenapply
from cirtorch.utils.general import get_data_root

NETWORK_URL = ('http://cmp.felk.cvut.cz/cnnimageretrieval/data/networks/'
               'retrieval-SfM-120k/retrievalSfM120k-resnet101-gem-b80fb85.pth')   # tá istá ako v test.py
WHITENING = 'retrieval-SfM-120k'
MS = [1, 1 / 2 ** (1 / 2), 1 / 2]
IMAGE_SIZE = 1024
SFM = os.path.expanduser('~/sfm')
OUT = os.path.join(get_data_root(), 'features', 'sfm120k_train')


def load_net():
    """Načíta sieť presne ako cirtorch/examples/test.py."""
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
        net.meta['Lw'] = meta['Lw']
    return net


def main():
    with open(os.path.join(SFM, 'subset.txt')) as f:
        rel = [l.strip() for l in f if l.strip()]
    images = [os.path.normpath(os.path.join(SFM, 'ims', r)) for r in rel]
    missing = [p for p in images if not os.path.isfile(p)]
    if missing:
        print(f'!! chýba {len(missing)} súborov, napr. {missing[0]} -> preskakujem ich')
        keep = [os.path.isfile(p) for p in images]
        images = [p for p, k in zip(images, keep) if k]
        rel = [r for r, k in zip(rel, keep) if k]
    print(f'>> obrázkov na spracovanie: {len(images)}')

    net = load_net()
    msp = net.pool.p.item()           # GeM parameter p, rovnako ako test.py pri multi-scale
    print(f'>> multi-scale {MS}, msp = {msp:.4f}')
    net.cuda()
    net.eval()
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=net.meta['mean'], std=net.meta['std']),
    ])

    t = time.time()
    vecs = extract_vectors(net, images, IMAGE_SIZE, transform, ms=MS, msp=msp).numpy()   # (D, N)
    print(f'>> extrakcia: {(time.time() - t) / 60:.1f} min')

    Lw = net.meta['Lw'][WHITENING]['ms']
    vecs_lw = whitenapply(vecs, Lw['m'], Lw['P'])      # (D, N), po whiteningu a L2 normalizácii

    os.makedirs(OUT, exist_ok=True)
    X = vecs_lw.T.astype(np.float32)
    np.save(os.path.join(OUT, 'db_gem.npy'), X)
    with open(os.path.join(OUT, 'images.txt'), 'w') as f:
        f.write('\n'.join(rel) + '\n')
    print(f'>> uložené {X.shape} do {OUT}, normy prvých 3: {np.linalg.norm(X[:3], axis=1).round(3)}')


if __name__ == '__main__':
    main()
