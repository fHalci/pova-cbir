# @file hashing.py
# @author Filip Halčišák (xhalci02)
# @brief Binary hashing of global descriptors for fast Hamming-space search (stage 1).
#        Every model is a pair (mu, P); a code is sign((X - mu) @ P), packed into bytes
#        (b bits -> b/8 bytes per image).
#        - LSH:      P = random Gaussian projection (D, b), untrained baseline
#        - PCA-sign: P = top-b principal components, no rotation (ablation)
#        - ITQ:      P = PCA (D, b) @ learned orthogonal rotation R (b, b),
#                    Gong & Lazebnik, "Iterative Quantization", CVPR 2011
#        encode(X, model) maps any descriptors to codes (used also for query expansion);
#        save_model / load_model store the (mu, P) pair as .npz.

import numpy as np


def pack(bits):
    """Pack a boolean bit matrix (N, b) into bytes (N, b/8) uint8."""
    return np.packbits(bits.astype(np.uint8), axis=1)


def encode(X, model):
    """Encode descriptors X (N, D) with a model (mu, P) into packed binary codes (N, b/8).

    Used for the database, the queries and the expanded queries in query expansion.
    """
    mu, P = model
    return pack((X - mu) @ P > 0)


def lsh_fit(train, b, seed=0):
    """Random-projection LSH: b random Gaussian hyperplanes through the training mean."""
    rng = np.random.default_rng(seed)
    mu = train.mean(axis=0)
    W = rng.standard_normal((train.shape[1], b)).astype(np.float32)
    return mu, W


def pca(train, b):
    """Return the mean and the top-b principal components (D, b), sorted by variance."""
    X = train.astype(np.float64)
    mu = X.mean(axis=0)
    Xc = X - mu
    lam, U = np.linalg.eigh(Xc.T @ Xc / (len(X) - 1))   # eigenvalues in ascending order
    order = np.argsort(lam)[::-1][:b]                    # indices of the b largest
    return mu, U[:, order]


def pca_sign_fit(train, b):
    """PCA to b dimensions followed by sign quantization, without rotation (ablation of ITQ)."""
    mu, P = pca(train, b)
    return mu.astype(np.float32), P.astype(np.float32)


def itq_fit(train, b, n_iter=50, seed=0, verbose=False):
    """ITQ (Gong & Lazebnik 2011): PCA to b dimensions + orthogonal rotation R
    minimizing the quantization error ||B - V R||_F^2 by alternating optimization."""
    mu, P = pca(train, b)
    V = (train.astype(np.float64) - mu) @ P              # projected training data (N, b)
    rng = np.random.default_rng(seed)
    R, _ = np.linalg.qr(rng.standard_normal((b, b)))      # random initial rotation
    for it in range(n_iter):
        B = np.sign(V @ R)                                # step 1: best codes for fixed R
        U, _, Wt = np.linalg.svd(V.T @ B)                 # step 2: orthogonal Procrustes problem
        R = U @ Wt                                        #         best rotation for fixed B
        if verbose and (it % 10 == 0 or it == n_iter - 1):
            err = np.linalg.norm(np.sign(V @ R) - V @ R) ** 2 / len(V)
            print(f'    ITQ iter {it:2d}: quantization error {err:.4f}')
    return mu.astype(np.float32), (P @ R).astype(np.float32)


def save_model(path, model):
    """Save a model (mu, P) to an .npz file."""
    np.savez(path, mu=model[0], P=model[1])


def load_model(path):
    """Load a model (mu, P) from an .npz file."""
    z = np.load(path)
    return z['mu'], z['P']