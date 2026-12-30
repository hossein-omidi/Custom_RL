"""CFFF Kirchhoff plate. SI units, unit mean-square shapes, physical modal displacements."""

from functools import lru_cache
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh, lstsq
from scipy.special import eval_jacobi


@lru_cache(maxsize=16)
def _degrees_and_norm(n, p):
    i = np.arange(n)
    scale = np.sqrt(2 * i + 2 * p + 1)
    i.setflags(write=False)
    scale.setflags(write=False)
    return i, scale


def basis(x, n, p, d=0):
    """x^p times shifted Jacobi polynomials, orthonormal on [0,1]."""
    x = np.asarray(x)[..., None]
    i, scale = _degrees_and_norm(n, p)

    def J(k):
        return eval_jacobi(np.maximum(i - k, 0), k, 2 * p + k, 2 * x - 1) * (i >= k)

    a = i + 2 * p + 1
    if d == 0:
        # For k=0, max(i-k, 0) is i and the degree mask is all ones.
        v = x**p * eval_jacobi(i, 0, 2 * p, 2 * x - 1)
    elif d == 1:
        v = x**p * a * J(1) + (p * x ** (p - 1) * J(0) if p else 0)
    else:
        v = (
            x**p * a * (a + 1) * J(2)
            + (2 * p * x ** (p - 1) * a * J(1) if p else 0)
            + (p * (p - 1) * x ** (p - 2) * J(0) if p >= 2 else 0)
        )
    return v * scale


@lru_cache(maxsize=32, typed=True)
def _transverse_basis(y_over_B, n):
    # Only the transverse basis is constant along a straight pass.
    values = basis(y_over_B, n, 0)
    values.setflags(write=False)
    return values


def shapes(V, L, B, x, y):
    n = V.shape[0]
    yb = y / B
    by = _transverse_basis(yb, n) if type(yb) in (float, np.float64) else basis(yb, n, 0)
    return np.einsum("...i,ijk,...j->...k", basis(x / L, n, 2), V, by)


def component(fun, k, x, y):
    return fun(x, y)[..., k]


def eigenpairs(E, nu, h, L, B, rho_a, count, n=14):
    if not (0 < count <= n * n and min(E, h, L, B, rho_a) > 0 and -1 < nu < 0.5):
        raise ValueError("Invalid plate or Ritz dimensions")
    t, w = leggauss(n + 3)
    t = (t + 1) / 2

    def gram(p, i, j):
        return basis(t, n, p, i).T @ ((w / 2)[:, None] * basis(t, n, p, j))

    def A(i, j, k, l):
        return np.kron(gram(2, i, k), gram(0, j, l)) / (L ** (i + k) * B ** (j + l))

    D = E * h**3 / (12 * (1 - nu**2))
    K = (
        D
        * L
        * B
        * (
            A(2, 0, 2, 0)
            + A(0, 2, 0, 2)
            + nu * (A(2, 0, 0, 2) + A(0, 2, 2, 0))
            + 2 * (1 - nu) * A(1, 1, 1, 1)
        )
    )
    M = rho_a * L * B * A(0, 0, 0, 0)
    vals, V = eigh(K, M, subset_by_index=(0, count - 1))
    if np.any(vals <= 0):
        raise ValueError("Nonpositive bending eigenvalue")
    V *= np.sqrt(rho_a * L * B) * np.sign(V[np.abs(V).argmax(axis=0), np.arange(count)])
    return np.sqrt(vals), V.reshape(n, n, count), M, K


def membrane(E, nu, h, L, B, V, r=12):
    """Minimize plane-stress energy over u,v vanishing only on x=0.
    U = 0.5 (q tensor q)^T H (q tensor q). Uses engineering shear.
    """
    n, _, k = V.shape
    t, w = leggauss(max(2 * n + 4, r + 2))
    t = (t + 1) / 2
    weights = np.sqrt(np.outer(w, w).ravel() * L * B / 4)

    def deriv(p, m, i, j):
        return np.kron(basis(t, m, p, i), basis(t, m, 0, j)) / (L**i * B**j)

    dx = deriv(1, r, 1, 0)
    dy = deriv(1, r, 0, 1)
    z = np.zeros_like(dx)
    wx = deriv(2, n, 1, 0) @ V.reshape(-1, k)
    wy = deriv(2, n, 0, 1) @ V.reshape(-1, k)

    def pair(x, y):
        return (x[:, :, None] * y[:, None, :]).reshape(-1, k * k)

    C = E * h / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])

    def weighted(rows):
        T = np.stack(rows, axis=1)
        return (weights[:, None, None] * (np.linalg.cholesky(C).T @ T)).reshape(-1, T.shape[-1])

    A = weighted([np.c_[dx, z], np.c_[z, dy], np.c_[dy, dx]])
    G = weighted([0.5 * pair(wx, wx), 0.5 * pair(wy, wy), pair(wx, wy)])
    coeff, _, rank, _ = lstsq(A, G, lapack_driver="gelsy")
    if rank != A.shape[1]:
        raise ValueError("Rank-deficient membrane basis")
    R = G - A @ coeff
    return R.T @ R


def restoring(H, q):
    S = (H @ np.outer(q, q).ravel()).reshape(q.size, q.size)
    return (S + S.T) @ q


@lru_cache(maxsize=8)
def structural_data(E, nu, h, L, B, rho_a, count):
    omega, V, _, _ = eigenpairs(E, nu, h, L, B, rho_a, count)
    H = membrane(E, nu, h, L, B, V)
    for data in (omega, V, H):
        data.setflags(write=False)
    return omega, V, H
