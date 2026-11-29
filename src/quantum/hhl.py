"""A small, exact statevector HHL solver for the E11 cost-model check.

This is a 4x4 toy, not a reconstruction method: it exists to confirm that the
gate counts and the ``O(kappa^2)`` scaling quoted in the E11 analysis correspond
to a circuit that actually inverts a small system.  Everything is dense
``complex128`` linear algebra on at most seven qubits.

Register layout (qubit 0 is the least-significant bit, matching
:mod:`src.quantum.simulator`)::

    qubits 0..n_b-1      solution register, initial state |b>
    qubits n_b..n_b+n_c-1  clock register, initial state |0>
    qubit  n_b+n_c       HHL ancilla, initial state |0>

The circuit is the textbook one: QPE with ``U = exp(2 pi i A)``, a controlled
``R_y`` rotation with ``sin(theta_k/2) = C/lambda_k`` on the clock value
``lambda_k = k / 2**n_c``, inverse QPE, then postselection on ancilla ``= 1`` and
clock ``= 0``.  Eigenvalues of ``A`` must lie in ``(0, 1)``; the caller scales
``A`` so that they do.  The classical ``numpy.linalg.solve`` is the reference.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from src.quantum.qft import qft_gate_count, qft_matrix

__all__ = ["hhl_solve", "ry"]


def ry(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def _embed(op: np.ndarray, targets: list[int], n: int) -> np.ndarray:
    """Full ``2**n`` operator applying ``op`` on ``targets`` (``targets[0]`` = LSB of ``op``)."""
    k = len(targets)
    U = np.zeros((2 ** n, 2 ** n), dtype=np.complex128)
    for col in range(2 ** n):
        bits = [(col >> q) & 1 for q in range(n)]
        sub = sum(bits[q] << i for i, q in enumerate(targets))
        for r in range(2 ** k):
            out = bits.copy()
            for i, q in enumerate(targets):
                out[q] = (r >> i) & 1
            row = sum(out[q] << q for q in range(n))
            U[row, col] += op[r, sub]
    return U


def _controlled_block(U: np.ndarray, n_b: int, control: int, n: int) -> np.ndarray:
    """``diag(I, U)`` with the control qubit as the most-significant op bit."""
    op = np.eye(2 ** (n_b + 1), dtype=np.complex128)
    op[2 ** n_b:, 2 ** n_b:] = U
    return _embed(op, list(range(n_b)) + [control], n)


def hhl_solve(A: np.ndarray, b: np.ndarray, n_clock: int = 4, C: float | None = None) -> dict:
    """Run the HHL circuit for ``A x = b`` and compare with ``numpy.linalg.solve``.

    ``A`` must be Hermitian positive definite with eigenvalues in ``(0, 1)``.
    ``C`` defaults to ``0.9 * min(lambda)``; the rotation is skipped on the
    (unreachable for PD ``A``) clock value zero.
    """
    A = np.asarray(A, dtype=np.complex128)
    N = A.shape[0]
    n_b = int(round(np.log2(N)))
    if 2 ** n_b != N:
        raise ValueError("A must be 2**n_b x 2**n_b")
    eig = np.linalg.eigvalsh(A)
    if eig.min() <= 0.0 or eig.max() >= 1.0:
        raise ValueError("eigenvalues of A must lie in (0, 1)")
    n_c = int(n_clock)
    n = n_b + n_c + 1
    clock = list(range(n_b, n_b + n_c))
    ancilla = n_b + n_c

    if C is None:
        C = 0.9 * float(eig.min())
    C = float(C)
    if not (0.0 < C <= float(eig.min())):
        raise ValueError("C must be positive and at most min(lambda)")

    b = np.asarray(b, dtype=np.complex128).ravel()
    psi = np.zeros(2 ** n, dtype=np.complex128)
    psi[:N] = b / np.linalg.norm(b)

    # --- QPE ---------------------------------------------------------------
    H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
    for q in clock:
        psi = _embed(H, [q], n) @ psi
    for j, c in enumerate(clock):
        U = expm(2j * np.pi * (2 ** j) * A)
        psi = _controlled_block(U, n_b, c, n) @ psi
    QFT = qft_matrix(n_c)
    psi = _embed(QFT.conj().T, clock, n) @ psi

    # --- controlled rotation ----------------------------------------------
    op = np.zeros((2 ** (n_c + 1), 2 ** (n_c + 1)), dtype=np.complex128)
    clamped = 0
    for k in range(2 ** n_c):
        lam = k / 2 ** n_c
        if k == 0:
            theta = 0.0
        elif lam <= C:
            # No admissible rotation: 1/lambda would exceed 1/C.  Clamp to a full
            # flip and count it; for exact QPE these clock values are unpopulated.
            theta = np.pi
            clamped += 1
        else:
            theta = 2.0 * np.arcsin(C / lam)
        op[2 * k:2 * k + 2, 2 * k:2 * k + 2] = ry(theta)
    psi = _embed(op, [ancilla] + clock, n) @ psi

    # --- inverse QPE -------------------------------------------------------
    psi = _embed(QFT, clock, n) @ psi
    for j, c in reversed(list(enumerate(clock))):
        U = expm(-2j * np.pi * (2 ** j) * A)
        psi = _controlled_block(U, n_b, c, n) @ psi
    for q in reversed(clock):
        psi = _embed(H, [q], n) @ psi

    # --- postselection -----------------------------------------------------
    tensor = psi.reshape([2] * n)
    keep = np.zeros_like(tensor)
    # axis for qubit q is (n - 1 - q)
    sl = [slice(None)] * n
    sl[n - 1 - ancilla] = 1
    for q in clock:
        sl[n - 1 - q] = 0
    keep[tuple(sl)] = tensor[tuple(sl)]
    success = float(np.sum(np.abs(keep) ** 2))
    sol = np.zeros(N, dtype=np.complex128)
    for idx in range(N):
        bits = [(idx >> q) & 1 for q in range(n_b)]
        qubit_bits = bits + [0] * n_c + [1]      # clock = 0, ancilla = 1
        sol[idx] = keep[tuple(qubit_bits[::-1])]  # axis 0 is the highest qubit
    if np.linalg.norm(sol) == 0.0:
        raise FloatingPointError("HHL postselection returned the zero vector")

    exact = np.linalg.solve(A, b)
    exact = exact / np.linalg.norm(exact)
    sol_n = sol / np.linalg.norm(sol)
    fidelity = float(abs(np.vdot(sol_n, exact)) ** 2)

    return dict(
        n_qubits=n, n_solution_qubits=n_b, n_clock=n_c, C=C,
        success_probability=success,
        fidelity_vs_exact=fidelity,
        relative_error=float(np.linalg.norm(sol_n - exact) / np.linalg.norm(exact)),
        gate_counts=dict(
            hadamards=2 * n_c,
            oracle_blocks=2 * n_c,
            qft_gates=2 * qft_gate_count(n_c),
            rotation=1,
            note="each oracle block is exp(+/-2 pi i 2^j A); its own cost is O(N^2) "
                 "dense or O(s log N) sparse and is not decomposed into elementary gates here",
        ),
        eigenvalues=[float(v) for v in eig],
        clock_resolution=1.0 / 2 ** n_c,
    )
