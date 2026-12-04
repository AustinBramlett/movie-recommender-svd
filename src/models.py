
import numpy as np


def bias_baseline(R):
    mu = np.nanmean(R)

    b_user = np.nanmean(R - mu, axis=1)
    residual = R - mu - b_user[:, None]

    b_item = np.zeros(R.shape[1])

    for i in range(R.shape[1]):
        b_item[i] = np.nanmean(residual[:, i])

    b_user = np.nan_to_num(b_user)

    return mu, b_user, b_item

def baseline(R):
    return bias_baseline(R)

def baseline_matrix(R):
    """Full matrix of baseline predictions."""
    mu, b_user, b_item = baseline(R)
    return mu + b_user[:, None] + b_item[None, :]


def rank_k(U, s, Vt, k):
    """Creates a rank-k approximation using SVD."""
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]


def iterative_svd_predict(R, k, n_iter=15):
    """Predicts missing ratings using iterative SVD."""
    known = ~np.isnan(R)
    B = baseline_matrix(R)
    X = np.where(known, R - B, 0.0)

    for _ in range(n_iter):
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        L = rank_k(U, s, Vt, k)
        X = np.where(known, R - B, L)

    return L + B
