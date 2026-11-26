"""
Clasificador MLP y su trainer.

Clases
------
MLPnet     : red de una capa oculta (entrada → ReLU → salida)
MLPtrainer : entrenamiento con Adam, early stopping y muestreo balanceado por clase
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler


class MLPnet(nn.Module):
    """
    Perceptrón multicapa de una capa oculta.

    Arquitectura: Linear → ReLU → Linear (sin softmax, compatible con CrossEntropyLoss)
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


class MLPtrainer:
    """
    Entrena un MLPnet con Adam, early stopping y weighted random sampling.

    Parámetros esperados en `params`
    ---------------------------------
    layers        : dict con input_layer, hidden_layer, output_layer
    batch_size    : int
    num_epochs    : int
    learning_rate : float
    patience      : int   — épocas sin mejora antes de detener
    save_interval : int   — cada cuántas mejoras se guarda un checkpoint parcial
                            (solo si se pasa checkpoint_path)
    weight_decay  : float — opcional, por defecto 1e-5

    checkpoint_path : ruta opcional para el checkpoint parcial del mejor modelo.
                      None (por defecto) no guarda nada durante el entrenamiento.
    """

    def __init__(self, params: dict, device: str = "cuda", checkpoint_path=None):
        self.params = params
        self.device = device
        self.checkpoint_path = checkpoint_path
        layers = params["layers"]

        self.model = MLPnet(
            layers["input_layer"],
            layers["hidden_layer"],
            layers["output_layer"],
        ).to(device)

        self.trainloss: list = []
        self.valloss: list = []

    def create_loader(self, xdata, ydata, batch_size: int = 32,
                      weighted_sampling: bool = True) -> DataLoader:
        """
        Crea un DataLoader con muestreo balanceado por clase (por defecto).
        Los labels deben ser índices 0 .. n_clases-1.
        """
        labels = ydata.long().reshape(-1)
        dataset = TensorDataset(xdata, labels)
        if not weighted_sampling:
            return DataLoader(dataset, batch_size=batch_size, shuffle=True)

        class_counts = torch.bincount(labels).float()
        class_weights = torch.where(class_counts > 0, 1.0 / class_counts,
                                    torch.zeros_like(class_counts))
        sample_weights = class_weights[labels]
        sampler = WeightedRandomSampler(
            weights=sample_weights.cpu(),
            num_samples=len(sample_weights),
            replacement=True,
        )
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler)

    def fit(self, train_loader: DataLoader, val_loader: DataLoader,
            lossfunction=None, verbose: bool = True) -> None:
        """Entrenamiento con early stopping. Al terminar, carga el mejor modelo."""
        model = self.model
        patience = self.params["patience"]
        num_epochs = self.params["num_epochs"]
        save_interval = self.params.get("save_interval", 1)

        loss_func = (lossfunction or nn.CrossEntropyLoss()).to(self.device)
        optimizer = torch.optim.Adam(
            params=filter(lambda p: p.requires_grad, model.parameters()),
            lr=self.params["learning_rate"],
            weight_decay=self.params.get("weight_decay", 1e-5),
        )

        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0
        save_counter = 0

        if verbose:
            print("[MLP] Iniciando entrenamiento...")

        for epoch in range(num_epochs):
            # ── Train ─────────────────────────────────────────────────────
            model.train()
            train_loss, n_batches = 0.0, 0
            for xb, yb in train_loader:
                optimizer.zero_grad()
                loss = loss_func(model(xb), yb)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                n_batches += 1
            train_loss /= max(n_batches, 1)
            self.trainloss.append(train_loss)

            # ── Validación ────────────────────────────────────────────────
            model.eval()
            val_loss, n_batches = 0.0, 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    val_loss += loss_func(model(xb), yb).item()
                    n_batches += 1
            val_loss /= max(n_batches, 1)
            self.valloss.append(val_loss)

            if verbose:
                print(f"[MLP] Época [{epoch + 1}/{num_epochs}] "
                      f"train: {train_loss:.4f}  val: {val_loss:.4f}", end="\r")

            # ── Early stopping ────────────────────────────────────────────
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                # copia: state_dict() devuelve referencias a los pesos, que el
                # optimizador sigue modificando en las épocas siguientes
                best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
                save_counter += 1
                if self.checkpoint_path is not None and save_counter >= save_interval:
                    save_counter = 0
                    torch.save(best_state, self.checkpoint_path)
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    if verbose:
                        print(f"\n[MLP] Early stopping en época {epoch + 1}.")
                    break

        if verbose:
            print()
        if best_state is not None:
            model.load_state_dict(best_state)
