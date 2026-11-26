"""
dasksvd — aprendizaje de diccionarios discriminativos DAS-KSVD (K-SVD + OMP)
en PyTorch, para CPU o GPU, con clasificadores MLP y por reconstrucción.
"""
from ._omp import get_omp_function, omp_batch, set_omp_function, sparse_code
from .classifiers import ReconstructionClassifier, reconstruction_scores
from .core import DASKsvd2, KSVD_gpu, update_dictionary_approx
from .mlp import MLPnet, MLPtrainer
from .model import ModelDASKSVD

try:
    from ._version import __version__
except ImportError:          # código usado sin instalar
    __version__ = "0.0.0+desconocida"

__all__ = [
    "DASKsvd2", "KSVD_gpu", "update_dictionary_approx",
    "ModelDASKSVD", "MLPnet", "MLPtrainer",
    "ReconstructionClassifier", "reconstruction_scores",
    "omp_batch", "sparse_code", "set_omp_function", "get_omp_function",
    "__version__",
]
