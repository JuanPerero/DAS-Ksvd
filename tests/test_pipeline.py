import pytest
import torch

import dasksvd
from dasksvd import ModelDASKSVD, ReconstructionClassifier, DASKsvd2
from dasksvd.mlp import MLPtrainer


def config(tmp_path, usar_mlp):
    return {
        "device": "cpu",
        "proyect_path": {"result_path": str(tmp_path)},
        "model_parameters": {
            "name_model": "m_", "usar_mlp": usar_mlp,
            "dask_model": {"p_percent": 0.5, "sparsity": 0.2, "redundance": 1,
                           "ItDas": 3, "ItKsvd": 2, "discMeasureParams": [[0.7, 0.1]],
                           "addnoice": 0.0, "seed": 0},
            "mlp_model": {"batch_size": 16, "num_epochs": 30,
                          "layers": {"input_layer": -1, "hidden_layer": 16, "output_layer": -1},
                          "learning_rate": 1e-2, "patience": 5, "save_interval": 5},
        },
    }


@pytest.mark.parametrize("modo", ["src", "bloque"])
def test_clasificador_reconstruccion(datos, modo):
    X, y = datos
    das = DASKsvd2(X, y, 0.5, 0.2, 1, ItDas=3, ItKsvd=2, addnoice=0, seed=0)
    D = das.fit(verbose=False)[0]
    clf = ReconstructionClassifier(D, das.ntargets, das.Itdas, sparsity=0.2, modo=modo)
    assert clf.scores(X).shape == (len(X), 3)
    assert (clf.predict(X) == y).float().mean() > 0.8


@pytest.mark.parametrize("usar_mlp", [True, False])
def test_model_entrena_guarda_y_carga(datos, tmp_path, usar_mlp):
    X, y = datos
    y = y * 2 + 1                                  # labels 1, 3, 5
    m = ModelDASKSVD(config(tmp_path, usar_mlp))
    m.train_model((X, y, X, y), "0")
    pred = m.predict_labels(X)
    assert (pred == y).float().mean() > 0.8

    m2 = ModelDASKSVD({})
    m2.load_model(str(tmp_path / "m_0.pth"))
    assert torch.equal(m2.predict_labels(X), pred)


def test_train_mlp_only(datos, tmp_path):
    X, y = datos
    m = ModelDASKSVD(config(tmp_path, False))
    m.train_model((X, y, X, y), "0")
    m2 = ModelDASKSVD(config(tmp_path, True))
    m2.train_mlp_only((X, y, X, y), str(tmp_path / "m_0.pth"), "1")
    assert (tmp_path / "m_1.pth").exists()
    assert m2.predict(X).shape == (len(X), 3)


def test_mlp_conserva_el_mejor_modelo():
    torch.manual_seed(0)
    params = {"batch_size": 8, "num_epochs": 15, "learning_rate": 0.5, "patience": 15,
              "layers": {"input_layer": 4, "hidden_layer": 8, "output_layer": 2}}
    x = torch.randn(64, 4); y = (x[:, 0] > 0).long()
    xv = torch.randn(32, 4); yv = torch.randint(0, 2, (32,))     # val ruidosa
    tr = MLPtrainer(params, "cpu")
    tr.fit(tr.create_loader(x, y, 8), tr.create_loader(xv, yv, 32, weighted_sampling=False), verbose=False)
    tr.model.eval()
    with torch.no_grad():
        loss = torch.nn.functional.cross_entropy(tr.model(xv), yv).item()
    assert loss == pytest.approx(min(tr.valloss), rel=1e-5)


def test_sin_ompingpu_da_error_claro():
    dasksvd.set_omp_function(None)
    import sys
    sys.modules["ompingpu"] = None                 # simula que no está instalado
    try:
        with pytest.raises(ImportError, match="ompingpu"):
            dasksvd.get_omp_function()
    finally:
        del sys.modules["ompingpu"]
