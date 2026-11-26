import pytest
import torch

from dasksvd import DASKsvd2, KSVD_gpu, update_dictionary_approx


def test_fit_forma_y_normas(datos):
    X, y = datos
    D = DASKsvd2(X, y, 0.5, 0.2, 1, ItDas=2, ItKsvd=2, seed=0).fit(verbose=False)
    assert D.shape == (1, 16, 6)
    assert torch.allclose(D[0].norm(dim=0), torch.ones(6), atol=1e-5)


def test_grilla_de_parametros(datos):
    X, y = datos
    D = DASKsvd2(X, y, 0.5, 0.2, 1, ItDas=2, ItKsvd=2).fit([[0.7, 0.1], [1, 0]], verbose=False)
    assert D.shape[0] == 2


def test_float64(datos):
    X, y = datos
    D = DASKsvd2(X.double(), y, 0.5, 0.2, 1, ItDas=1, ItKsvd=2).fit(verbose=False)
    assert D.dtype == torch.float64


def test_reproducible_con_seed(datos):
    X, y = datos
    a = DASKsvd2(X, y, 0.5, 0.2, 1, ItDas=2, ItKsvd=2, seed=3).fit(verbose=False)
    b = DASKsvd2(X, y, 0.5, 0.2, 1, ItDas=2, ItKsvd=2, seed=3).fit(verbose=False)
    assert torch.equal(a, b)


def test_labels_arbitrarios_y_lista(datos):
    X, y = datos
    D = DASKsvd2(X, (y * 10 + 5).tolist(), 0.5, 0.2, 1, ItDas=1, ItKsvd=1).fit(verbose=False)
    assert D.shape == (1, 16, 3)


@pytest.mark.parametrize("kwargs", [
    dict(p_percent=0.01), dict(p_percent=1.5), dict(pdescuento=0), dict(sparsity=0),
    dict(discMeasureParams=[0.7, 0.5]),
])
def test_validaciones(datos, kwargs):
    X, y = datos
    base = dict(p_percent=0.5, sparsity=0.2, redundance=1)
    base.update(kwargs)
    with pytest.raises(ValueError):
        DASKsvd2(X, y, **base)


def test_una_sola_clase(datos):
    X, _ = datos
    with pytest.raises(ValueError):
        DASKsvd2(X, torch.zeros(len(X)), 0.5, 0.2, 1)


def test_reemplazo_de_atomos_sin_uso():
    g = torch.Generator().manual_seed(0)
    Y = torch.randn(16, 40, generator=g)
    D = torch.nn.functional.normalize(torch.randn(16, 8, generator=g), dim=0)
    X = torch.zeros(8, 40)
    X[:4] = torch.randn(4, 40, generator=g)
    D2, _ = update_dictionary_approx(D.clone(), Y, X.clone())
    assert not torch.allclose(D2[:, 4:], D[:, 4:])
    assert torch.allclose(D2.norm(dim=0), torch.ones(8), atol=1e-5)


def test_ksvd_reduce_error(datos):
    X, _ = datos
    Y = X.T
    _, X1 = KSVD_gpu(Y, 16, 0.25, 1, verbose=False, generator=torch.Generator().manual_seed(0))
    D5, X5 = KSVD_gpu(Y, 16, 0.25, 5, verbose=False, generator=torch.Generator().manual_seed(0))
    assert torch.norm(Y - D5 @ X5) < torch.norm(Y) * 0.5
