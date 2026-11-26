"""
Clasificación por reconstrucción sobre un diccionario DAS-KSVD.

El diccionario D_Phi[g] que devuelve ``DASKsvd2.fit`` tiene los átomos
agrupados por clase en bloques contiguos de ``atomos_por_clase`` (= ItDas)
columnas, en el orden de las clases ordenadas (``DASKsvd2.ntargets``).

Modos
-----
"src"    : como en SRC (Wright et al., 2009). Se codifica x una sola vez con
           el diccionario completo y, para cada clase c, se reconstruye usando
           solo los coeficientes de su bloque: x_c = D δ_c(γ).
"bloque" : se codifica x por separado con el sub-diccionario de cada clase
           (OMP restringido al bloque): x_c = D_c γ_c.

En ambos casos el puntaje de la clase c es la energía explicada

    s_c = 1 - ||x - x_c||² / ||x||²

y la clase predicha es la de mayor puntaje (equivale al menor residuo).
"""
import torch

from ._omp import sparse_code

MODOS = ("src", "bloque")


def reconstruction_scores(x, D, n_clases, atomos_por_clase, sparsity,
                          modo="src", omp_batch_size=2000):
    """
    Puntajes de energía explicada por clase.

    x                : (N, n_features)
    D                : (n_features, n_clases * atomos_por_clase)
    sparsity         : proporción de coeficientes no nulos (sobre el diccionario
                       completo en "src", sobre cada bloque en "bloque")
    Retorna scores (N, n_clases).
    """
    if modo not in MODOS:
        raise ValueError(f"modo debe ser uno de {MODOS}; se recibió {modo!r}")
    if D.shape[1] != n_clases * atomos_por_clase:
        raise ValueError(
            f"El diccionario tiene {D.shape[1]} átomos; se esperaban "
            f"n_clases * atomos_por_clase = {n_clases * atomos_por_clase}")

    x = x.to(device=D.device, dtype=D.dtype)
    energia = (x ** 2).sum(dim=1).clamp_min(torch.finfo(x.dtype).tiny)
    scores = torch.empty(x.shape[0], n_clases, device=D.device, dtype=D.dtype)

    gamma = sparse_code(x, D, sparsity, omp_batch_size) if modo == "src" else None

    for c in range(n_clases):
        bloque = slice(c * atomos_por_clase, (c + 1) * atomos_por_clase)
        Dc = D[:, bloque]
        if modo == "src":
            gc = gamma[:, bloque]
        else:
            gc = sparse_code(x, Dc, sparsity, omp_batch_size)
        residuo = x - gc @ Dc.T
        scores[:, c] = 1 - (residuo ** 2).sum(dim=1) / energia
    return scores


class ReconstructionClassifier:
    """
    Clasificador por mínimo residuo de reconstrucción (estilo SRC).

    Ejemplo
    -------
        D = das.fit()[0]
        clf = ReconstructionClassifier(D, das.ntargets, atomos_por_clase=das.Itdas,
                                       sparsity=0.2, modo="src")
        y_pred = clf.predict(x_test)
    """

    def __init__(self, D, clases, atomos_por_clase, sparsity, modo="src",
                 omp_batch_size=2000):
        self.D = D
        self.clases = torch.as_tensor(clases)
        self.atomos_por_clase = int(atomos_por_clase)
        self.sparsity = sparsity
        self.modo = modo
        self.omp_batch_size = omp_batch_size
        if modo not in MODOS:
            raise ValueError(f"modo debe ser uno de {MODOS}; se recibió {modo!r}")

    @property
    def n_clases(self):
        return self.clases.numel()

    def scores(self, x):
        """Energía explicada por clase, (N, n_clases)."""
        return reconstruction_scores(x, self.D, self.n_clases, self.atomos_por_clase,
                                     self.sparsity, self.modo, self.omp_batch_size)

    def predict_index(self, x):
        """Índice de la clase predicha (0 .. n_clases-1)."""
        return self.scores(x).argmax(dim=1)

    def predict(self, x):
        """Label de la clase predicha (en los valores originales de las clases)."""
        idx = self.predict_index(x)
        return self.clases.to(idx.device)[idx]
