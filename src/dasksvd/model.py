"""
ModelDASKSVD — pipeline completo: diccionario DAS-KSVD + clasificador.

Flujo de entrenamiento
----------------------
1. DASKsvd2.fit(discMeasureParams)  → D_Phi  (n_grilla, features, ItDas * n_clases)
2. Clasificador sobre D_Phi[grilla_idx]:
   - usar_mlp = True  : codificación OMP de train/val y MLP sobre los coeficientes
   - usar_mlp = False : clasificación por reconstrucción (ver classifiers.py),
                        sin entrenamiento adicional

Configuración (diccionario `parametros`)
----------------------------------------
{
    "device": "cuda",
    "proyect_path": {"result_path": "resultados/"},      # opcional: si falta, no se guarda
    "model_parameters": {
        "name_model": "ModelDASKSVD_fold_",
        "usar_mlp": true,
        "grilla_idx": 0,                                  # opcional
        "dask_model": {
            "p_percent": 0.2, "sparsity": 0.2, "redundance": 1,
            "ItDas": 50, "ItKsvd": 20,
            "discMeasureParams": [[0.7, 0.1]],
            "pdescuento": 0.5, "addnoice": 0.1,
            "omp_batch_size": 2000,
            "seed": null,                                 # opcional
            "modo_reconstruccion": "src"                  # "src" o "bloque" (usar_mlp=false)
        },
        "mlp_model": {
            "batch_size": 1000, "num_epochs": 100,
            "layers": {"input_layer": -1, "hidden_layer": 100, "output_layer": -1},
            "learning_rate": 1e-4, "patience": 10, "save_interval": 5
        }
    }
}

"input_layer": -1 → ItDas * n_clases;  "output_layer": -1 → n_clases.

Labels
------
Los labels pueden ser cualquier valor; internamente se mapean a índices
0 .. n_clases-1 en el orden de las clases ordenadas (self.clases).
`predict` devuelve puntajes por índice de clase y `predict_labels` los labels.
"""
import os

import torch

from ._omp import sparse_code
from .classifiers import reconstruction_scores
from .core import DASKsvd2
from .mlp import MLPnet, MLPtrainer


class ModelDASKSVD:
    def __init__(self, parametros: dict):
        self.parametros = parametros

        self.D_Phi = None       # (n_grilla, features, n_atoms) tras train_model
        self.net = None         # MLPnet
        self.clases = None      # labels originales, ordenados

        self.trainloss_net: list = []
        self.valloss_net: list = []

        self.usar_mlp = parametros.get("model_parameters", {}).get("usar_mlp", True)

    # ─────────────────────────────────────────────────────────────────────────
    # Utilidades internas
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def _dask_cfg(self):
        return self.parametros["model_parameters"]["dask_model"]

    @property
    def _device(self):
        return self.parametros.get("device", "cpu")

    @property
    def _grilla_idx(self):
        return self.parametros["model_parameters"].get("grilla_idx", 0)

    @property
    def diccionario(self):
        """Diccionario usado para clasificar: D_Phi[grilla_idx], (features, n_atoms)."""
        return self.D_Phi[self._grilla_idx]

    def _a_indices(self, y):
        """Mapea labels originales a índices 0 .. n_clases-1."""
        clases = self.clases.to(y.device)
        idx = torch.searchsorted(clases, y.to(clases.dtype))
        idx = idx.clamp(max=clases.numel() - 1)
        if not torch.equal(clases[idx], y.to(clases.dtype)):
            raise ValueError("Hay labels que no estaban en los datos de entrenamiento")
        return idx

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Codifica x (N, features) con OMP sobre el diccionario → (N, n_atoms)."""
        return sparse_code(x, self.diccionario, self._dask_cfg["sparsity"],
                           self._dask_cfg.get("omp_batch_size", 2000))

    def _ruta_guardado(self, interation_name):
        ruta = self.parametros.get("proyect_path", {}).get("result_path")
        if ruta is None:
            return None
        nombre = self.parametros["model_parameters"].get("name_model", "ModelDASKSVD_")
        return os.path.join(ruta, nombre + interation_name + ".pth")

    def _entrenar_mlp(self, x_train, y_train, x_val, y_val):
        # el MLP trabaja en float32, aunque el diccionario sea float64
        gamma_train = self._encode(x_train).float()
        gamma_val = self._encode(x_val).float()

        mlp_params = self.parametros["model_parameters"]["mlp_model"]
        layers = mlp_params["layers"]
        if layers["input_layer"] == -1:
            layers["input_layer"] = self.D_Phi.shape[2]
        if layers["output_layer"] == -1:
            layers["output_layer"] = self.clases.numel()
        if layers["output_layer"] != self.clases.numel():
            raise ValueError(f"output_layer={layers['output_layer']} no coincide con "
                             f"la cantidad de clases ({self.clases.numel()})")

        trainer = MLPtrainer(mlp_params, self._device)
        loader_train = trainer.create_loader(gamma_train, y_train, batch_size=mlp_params["batch_size"])
        loader_val = trainer.create_loader(gamma_val, y_val, batch_size=mlp_params["batch_size"])
        trainer.fit(loader_train, loader_val)

        self.net = trainer.model
        self.trainloss_net = trainer.trainloss
        self.valloss_net = trainer.valloss

    # ─────────────────────────────────────────────────────────────────────────
    # Entrenamiento
    # ─────────────────────────────────────────────────────────────────────────

    def train_model(self, datos: tuple, interation_name: str = "NULL") -> None:
        """
        Entrena el modelo completo para un fold.

        datos           : (x_train, y_train, x_val, y_val) — tensores
        interation_name : sufijo para el archivo guardado (ej. "0", "1", ...)
        """
        x_train, y_train, x_val, y_val = (t.to(self._device) for t in datos)
        cfg = self._dask_cfg

        self.clases = torch.unique(y_train)
        y_train_idx = self._a_indices(y_train)
        y_val_idx = self._a_indices(y_val)

        # ── 1. Diccionario DAS-KSVD ───────────────────────────────────────
        print("[ModelDASKSVD] Iniciando aprendizaje del diccionario DAS-KSVD...")
        learner = DASKsvd2(
            X=x_train,
            Y=y_train_idx,
            p_percent=cfg["p_percent"],
            sparsity=cfg["sparsity"],
            redundance=cfg["redundance"],
            ItDas=cfg["ItDas"],
            ItKsvd=cfg["ItKsvd"],
            pdescuento=cfg.get("pdescuento", 0.5),
            addnoice=cfg.get("addnoice", 0.1),
            discMeasureParams=cfg["discMeasureParams"],
            device=self._device,
            seed=cfg.get("seed"),
        )
        self.D_Phi = learner.fit(omp_batch_size=cfg.get("omp_batch_size", 2000))
        print(f"[ModelDASKSVD] Diccionario aprendido. Forma D_Phi: {tuple(self.D_Phi.shape)}")

        # ── 2. Clasificador ───────────────────────────────────────────────
        self.usar_mlp = self.parametros["model_parameters"].get("usar_mlp", True)
        if self.usar_mlp:
            print("[ModelDASKSVD] Codificando con OMP y entrenando el MLP...")
            self._entrenar_mlp(x_train, y_train_idx, x_val, y_val_idx)
        else:
            print("[ModelDASKSVD] usar_mlp=False — se clasifica por reconstrucción "
                  f"(modo '{cfg.get('modo_reconstruccion', 'src')}').")
            self.net = None
            self.trainloss_net, self.valloss_net = [], []

        # ── 3. Guardado ───────────────────────────────────────────────────
        ruta = self._ruta_guardado(interation_name)
        if ruta is not None:
            self.save_model(ruta)

    def train_mlp_only(self, datos: tuple, source_model_path: str,
                       interation_name: str = "NULL") -> None:
        """
        Reutiliza el diccionario de un checkpoint existente y entrena SOLO el MLP.
        """
        x_train, y_train, x_val, y_val = (t.to(self._device) for t in datos)

        self.load_dictionary_only(source_model_path)
        if self.clases is None:
            self.clases = torch.unique(y_train)
        self.usar_mlp = True
        self._entrenar_mlp(x_train, self._a_indices(y_train), x_val, self._a_indices(y_val))

        ruta = self._ruta_guardado(interation_name)
        if ruta is not None:
            self.save_model(ruta, source_model_path=source_model_path)

    # ─────────────────────────────────────────────────────────────────────────
    # Predicción
    # ─────────────────────────────────────────────────────────────────────────

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Puntajes por clase (N, n_clases): logits del MLP (usar_mlp=True) o
        energía explicada por reconstrucción (usar_mlp=False). argmax = clase.
        """
        x = x.to(self._device)
        if self.usar_mlp:
            self.net.eval()
            with torch.no_grad():
                return self.net(self._encode(x).to(next(self.net.parameters()).dtype))

        cfg = self._dask_cfg
        return reconstruction_scores(
            x, self.diccionario, self.clases.numel(), cfg["ItDas"], cfg["sparsity"],
            modo=cfg.get("modo_reconstruccion", "src"),
            omp_batch_size=cfg.get("omp_batch_size", 2000),
        )

    def predict_labels(self, x: torch.Tensor) -> torch.Tensor:
        """Labels predichos (en los valores originales de las clases)."""
        idx = self.predict(x).argmax(dim=1)
        return self.clases.to(idx.device)[idx]

    # ─────────────────────────────────────────────────────────────────────────
    # Guardado y carga
    # ─────────────────────────────────────────────────────────────────────────

    def save_model(self, path: str, **extra) -> None:
        carpeta = os.path.dirname(path)
        if carpeta:
            os.makedirs(carpeta, exist_ok=True)
        torch.save({
            "parametros": self.parametros,
            "D_Phi": self.D_Phi.detach().cpu(),
            "clases": self.clases.detach().cpu(),
            "usar_mlp": self.usar_mlp,
            "net_state_dict": self.net.state_dict() if self.usar_mlp else None,
            **extra,
        }, path)
        print(f"[ModelDASKSVD] Checkpoint guardado en: {path}")

    def _clases_desde_checkpoint(self, checkpoint):
        if checkpoint.get("clases") is not None:
            return checkpoint["clases"]
        # checkpoints viejos: las clases eran 0 .. n_clases-1
        n_clases = checkpoint["D_Phi"].shape[2] // self._dask_cfg["ItDas"]
        return torch.arange(n_clases)

    def load_dictionary_only(self, model_path: str) -> None:
        """Carga solo D_Phi (y las clases) de un checkpoint, sin tocar parametros ni el MLP."""
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        self.D_Phi = checkpoint["D_Phi"].to(self._device)
        self.clases = self._clases_desde_checkpoint(checkpoint)

    def load_model(self, model_path: str) -> None:
        """Carga D_Phi, las clases y los pesos del MLP desde un archivo .pth."""
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)

        self.parametros = checkpoint["parametros"]
        self.D_Phi = checkpoint["D_Phi"].to(self._device)
        self.clases = self._clases_desde_checkpoint(checkpoint)
        self.usar_mlp = checkpoint.get("usar_mlp", True)

        if self.usar_mlp:
            layers = self.parametros["model_parameters"]["mlp_model"]["layers"]
            self.net = MLPnet(layers["input_layer"], layers["hidden_layer"], layers["output_layer"])
            self.net.load_state_dict(checkpoint["net_state_dict"])
            self.net.to(self._device).eval()
        else:
            self.net = None
        print(f"[ModelDASKSVD] Modelo cargado desde: {model_path}")
