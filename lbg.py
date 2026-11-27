"""
lbg.py - Linde-Buzo-Gray (LBG) codebook generation using the splitting method.

Algorithm (as in the lecture):
1. Start with ONE codeword: the centroid (mean) of all training vectors.
2. Split every codeword x into two:  y = x - eps,  z = x + eps.
3. Assign every vector to the nearest codeword (Manhattan distance) and
    recompute each codeword as the mean of its vectors. After the final split
    this is repeated until the assignment stops changing (or max iterations);
    after earlier splits a single pass is done, exactly as in the lecture example.
4. Repeat steps 2-3 until the codebook has K codewords.

If K is not a power of two, the last split only splits the codewords with the
highest distortion, so exactly K codewords are produced.
"""

import numpy as np

from utils import nearest_codewords


def _update_centroids(vectors, indices, dists, codebook):
    """Recompute centroids; re-seed empty clusters with the worst-fit vector."""
    k, dim = codebook.shape
    counts = np.bincount(indices, minlength=k)
    new_cb = np.zeros((k, dim), dtype=np.float64)
    for j in range(dim):
        new_cb[:, j] = np.bincount(indices, weights=vectors[:, j], minlength=k)
    nonempty = counts > 0
    new_cb[nonempty] /= counts[nonempty, None]

    empty = np.flatnonzero(~nonempty)
    if empty.size:
        work = dists.copy()
        for c in empty:
            worst = int(work.argmax())
            new_cb[c] = vectors[worst]
            work[worst] = -1.0  # do not reuse the same vector
    return new_cb.astype(np.float32)


def _refine(vectors, codebook, max_iter, tol):
    """Run LBG (Lloyd-style) iterations until convergence."""
    prev_idx = None
    prev_total = None
    iterations = 0
    for iterations in range(1, max_iter + 1):
        idx, dists = nearest_codewords(vectors, codebook)
        total = float(dists.sum())
        if prev_idx is not None:
            if np.array_equal(idx, prev_idx):
                break  # no change -> stop
            if prev_total > 0 and abs(prev_total - total) <= tol * prev_total:
                break  # distortion no longer improving
        codebook = _update_centroids(vectors, idx, dists, codebook)
        prev_idx, prev_total = idx, total
    return codebook, iterations


def _split(vectors, codebook, target, epsilon):
    """Split codewords (all of them, or only the worst ones for the last step)."""
    m = codebook.shape[0]
    if 2 * m <= target:
        return np.concatenate([codebook - epsilon, codebook + epsilon], axis=0)
    # Partial split: only `target - m` codewords are split (highest distortion).
    extra = target - m
    idx, dists = nearest_codewords(vectors, codebook)
    cluster_cost = np.bincount(idx, weights=dists, minlength=m)
    chosen = set(np.argsort(-cluster_cost)[:extra].tolist())
    rows = []
    for i in range(m):
        if i in chosen:
            rows.append(codebook[i] - epsilon)
            rows.append(codebook[i] + epsilon)
        else:
            rows.append(codebook[i])
    return np.stack(rows, axis=0)


def generate_codebook(blocks, k, epsilon=1.0, max_iter=50, tol=1e-4, verbose=False,intermediate_iters=1):
    """Generate a codebook of `k` codewords with LBG + splitting.

    blocks : (N, D) array of training vectors (the image blocks)
    intermediate_iters : number of assign/update passes after each split that does
        NOT yet reach the final size. The default (1) follows the lecture example,
        which does a single assign + average pass per level and iterates to
        convergence only once the codebook is complete. Use `max_iter` to run every
        level to convergence.
    Returns a float32 (k, D) codebook (callers round/clip it to uint8).
    """
    vectors = np.asarray(blocks, dtype=np.float32)
    n = vectors.shape[0]
    if k < 1:
        raise ValueError("Codebook size must be >= 1")
    if k > n:
        raise ValueError(f"Codebook size ({k}) cannot exceed the number of blocks ({n}).")

    codebook = vectors.mean(axis=0, keepdims=True)  # step 1: global centroid
    while codebook.shape[0] < k:
        codebook = _split(vectors, codebook, k, epsilon)           # step 2
        final = codebook.shape[0] >= k
        codebook, iters = _refine(vectors, codebook,max_iter if final else intermediate_iters, tol)                  # step 3

        if verbose:
            print(f"  LBG: {codebook.shape[0]:>5} codewords ({iters} iterations)")
    if k == 1 and verbose:
        print("  LBG: 1 codeword (global mean)")
    return codebook
