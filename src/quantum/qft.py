"""Gate-level quantum Fourier transform for the E10 verification.

Conventions
-----------
``QFT|j> = N^{-1/2} sum_k exp(+2*pi*i*j*k/N) |k>``, so the adjoint ``QFT^dagger``
is numpy's ``fft`` with ``norm="ortho"``.  The 2-D transform on a 128x128 image
is ``QFT^dagger (x) QFT^dagger``, i.e. ``numpy.fft.fft2(x, norm="ortho")``.

The circuit is the standard textbook decomposition: for each qubit ``j`` a
Hadamard, then controlled-phase gates from every later qubit ``k`` with angle
``pi / 2**(k-j)``, and finally ``n//2`` swaps that undo the bit reversal.  For
seven qubits that is ``7 + 21 + 3 = 31`` gates, so the two-axis 128x128
transform is 62 gates on 14 qubits.  Qubit 0 is the least-significant bit,
matching :mod:`src.quantum.simulator`.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "apply_qft",
    "qft2",
    "qft_gate_count",
    "qft2_gate_count",
    "qft_matrix",
    "postselection_probability",
]

_H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)


def qft_gate_count(n: int) -> int:
    """Hadamards + controlled phases + swaps for an ``n``-qubit QFT."""
    n = int(n)
    return n + n * (n - 1) // 2 + n // 2


def qft2_gate_count(n_side: int) -> int:
    """Gates for the separable 2-D QFT on an ``n_side x n_side`` image."""
    n = int(round(np.log2(int(n_side))))
    if 2 ** n != int(n_side):
        raise ValueError("side length must be a power of two")
    return 2 * qft_gate_count(n)


def qft_matrix(n: int) -> np.ndarray:
    """Explicit ``2**n x 2**n`` QFT matrix (small ``n`` only)."""
    N = 2 ** int(n)
    j = np.arange(N)[:, None]
    k = np.arange(N)[None, :]
    return np.exp(2j * np.pi * j * k / N) / np.sqrt(N)


def _apply_1q(psi: np.ndarray, n: int, q: int, U: np.ndarray) -> np.ndarray:
    batch = psi.shape[0]
    v = psi.reshape(batch, 2 ** (n - 1 - q), 2, 2 ** q)
    a = v[:, :, 0, :].copy()
    b = v[:, :, 1, :].copy()
    v[:, :, 0, :] = U[0, 0] * a + U[0, 1] * b
    v[:, :, 1, :] = U[1, 0] * a + U[1, 1] * b
    return v.reshape(batch, -1)


def _apply_cp(psi: np.ndarray, n: int, control: int, target: int, theta: float) -> None:
    idx = np.arange(2 ** n)
    both = (((idx >> control) & 1) & ((idx >> target) & 1)).astype(bool)
    psi[:, both] *= np.exp(1j * theta)


def _apply_swap(psi: np.ndarray, n: int, a: int, b: int) -> None:
    idx = np.arange(2 ** n)
    flip = ((idx >> a) ^ (idx >> b)) & 1
    new_idx = idx ^ (flip << a) ^ (flip << b)
    psi[:, :] = psi[:, new_idx]


def apply_qft(psi: np.ndarray, n: int, inverse: bool = False) -> np.ndarray:
    """Apply the ``n``-qubit QFT (or its adjoint) to rows of ``psi``."""
    psi = np.atleast_2d(np.asarray(psi, dtype=np.complex128)).copy()
    n = int(n)
    if psi.shape[1] != 2 ** n:
        raise ValueError(f"statevectors must have length {2 ** n}")
    if not inverse:
        # The raw H/CP layers produce the DFT with the input basis bit-reversed,
        # so the swaps belong at the start (equivalently, on the input labels).
        for i in range(n // 2):
            _apply_swap(psi, n, i, n - 1 - i)
        for j in range(n):
            psi = _apply_1q(psi, n, j, _H)
            for k in range(j + 1, n):
                _apply_cp(psi, n, k, j, np.pi / 2 ** (k - j))
    else:
        for j in reversed(range(n)):
            for k in reversed(range(j + 1, n)):
                _apply_cp(psi, n, k, j, -np.pi / 2 ** (k - j))
            psi = _apply_1q(psi, n, j, _H)
        for i in reversed(range(n // 2)):
            _apply_swap(psi, n, i, n - 1 - i)
    return psi


def qft2(images: np.ndarray, inverse: bool = False) -> np.ndarray:
    """Separable 2-D QFT on a batch of square images, ``(batch, N, N)``."""
    X = np.asarray(images, dtype=np.complex128)
    if X.ndim != 3 or X.shape[1] != X.shape[2]:
        raise ValueError("expected (batch, N, N) images")
    batch, N, _ = X.shape
    n = int(round(np.log2(N)))
    if 2 ** n != N:
        raise ValueError("image side must be a power of two")
    rows = apply_qft(X.reshape(batch * N, N), n, inverse).reshape(batch, N, N)
    cols = apply_qft(rows.transpose(0, 2, 1).reshape(batch * N, N), n, inverse)
    return cols.reshape(batch, N, N).transpose(0, 2, 1)


def postselection_probability(x: np.ndarray, mask: np.ndarray) -> float:
    """``||A x||^2 / ||x||^2`` for the k-space mask ``A`` (Parseval, ortho)."""
    x = np.asarray(x, dtype=np.float64)
    k = np.fft.fft2(x, norm="ortho")
    num = float(np.sum(np.abs(np.asarray(mask, dtype=np.float64) * k) ** 2))
    den = float(np.sum(np.abs(k) ** 2))
    if den == 0.0:
        return float("nan")
    return num / den
