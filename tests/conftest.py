"""
Las pruebas no requieren ompingpu: usan un OMP de referencia simple en torch.
"""
import pytest
import torch

import dasksvd


def omp_referencia(D, Y, XTX=None, n_nonzero_coefs=1, tol=1e-8, batch_size=2000):
    """OMP muestra por muestra (lento, solo para pruebas). Retorna (N, n_atoms)."""
    out = torch.zeros(Y.shape[1], D.shape[1], dtype=D.dtype, device=D.device)
    for i in range(Y.shape[1]):
        y = Y[:, i]
        r, S, c = y.clone(), [], None
        for _ in range(n_nonzero_coefs):
            j = int(torch.argmax(torch.abs(D.T @ r)))
            if j in S:
                break
            S.append(j)
            c = torch.linalg.lstsq(D[:, S], y.unsqueeze(1)).solution.squeeze(1)
            r = y - D[:, S] @ c
            if r.norm() < tol:
                break
        if c is not None:
            out[i, S] = c
    return out


@pytest.fixture(autouse=True)
def usar_omp_referencia():
    dasksvd.set_omp_function(omp_referencia)
    yield
    dasksvd.set_omp_function(None)


@pytest.fixture
def datos():
    """3 clases separables: cada una es ruido alrededor de un patrón distinto."""
    g = torch.Generator().manual_seed(0)
    n, f = 30, 16
    t = torch.linspace(0, 1, f)
    patrones = torch.stack([torch.sin(2 * torch.pi * k * t) for k in (1, 3, 5)])
    X = torch.cat([patrones[c] + 0.1 * torch.randn(n, f, generator=g) for c in range(3)])
    y = torch.arange(3).repeat_interleave(n)
    return X, y
