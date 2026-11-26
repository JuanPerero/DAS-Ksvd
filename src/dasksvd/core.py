"""
DAS-KSVD: aprendizaje de diccionarios discriminativos con K-SVD + OMP.

La codificación OMP se delega a ``ompingpu.omp_batch`` (dependencia externa);
ver ``dasksvd.set_omp_function`` para usar otra implementación.

Funciona en CPU o GPU: todos los tensores se crean en el device y con el
dtype de los datos de entrada.
"""
import warnings

import torch as tc
from torch.nn import functional as F

from ._omp import omp_batch


# Umbral para considerar que un coeficiente es "usado" (distinto de cero)
TOL_SOPORTE = 1e-10
# Norma mínima de un átomo o señal para no considerarlo degenerado
TOL_NORMA = 1e-8


# ─────────────────────────────────────────────────────────────────────────────
# K-SVD
# ─────────────────────────────────────────────────────────────────────────────

def _reemplazar_atomos(D, Y, X, atomos, generator=None):
    """
    Reemplaza los átomos indicados (sin uso o degenerados) por las señales
    peor representadas, normalizadas. Cada señal se usa una sola vez; si no
    alcanzan, el resto se inicializa al azar. Los coeficientes de esos
    átomos quedan en cero.
    """
    atomos = tc.as_tensor(atomos, device=D.device, dtype=tc.long)
    D[:, atomos] = 0
    X[atomos, :] = 0

    residual = Y - D @ X
    res_norms = tc.norm(residual, dim=0)
    sig_norms = tc.norm(Y, dim=0)
    res_norms[sig_norms <= TOL_NORMA] = -float("inf")

    n_validas = int((sig_norms > TOL_NORMA).sum())
    n_desde_datos = min(len(atomos), n_validas)
    if n_desde_datos > 0:
        peores = tc.topk(res_norms, n_desde_datos).indices
        D[:, atomos[:n_desde_datos]] = Y[:, peores] / sig_norms[peores]

    n_azar = len(atomos) - n_desde_datos
    if n_azar > 0:
        aleatorios = tc.randn(D.size(0), n_azar, device=D.device, dtype=D.dtype,
                              generator=generator)
        D[:, atomos[n_desde_datos:]] = F.normalize(aleatorios, p=2, dim=0)


def update_dictionary_approx(D, Y, X, generator=None, reemplazar=True):
    """
    Actualización de diccionario de K-SVD aproximado (una iteración de
    potencia por átomo en lugar de la SVD de E_k).

    D: (n_features, n_atoms)  — se modifica en el lugar
    Y: (n_features, n_samples)
    X: (n_atoms, n_samples)   — se modifica en el lugar

    Si reemplazar=True, los átomos sin uso o degenerados se reemplazan por
    las señales peor representadas al final del barrido.
    """
    a_reemplazar = []

    for k in range(D.size(1)):
        indices = tc.abs(X[k, :]) >= TOL_SOPORTE
        if not indices.any():
            a_reemplazar.append(k)          # átomo sin uso
            continue

        g = X[k, indices]
        if not tc.isfinite(g).all():
            warnings.warn(f"[KSVD] átomo {k}: coeficientes NaN/Inf antes del update; se omite")
            continue

        d_old = D[:, k].clone()
        D[:, k] = 0                         # excluir la contribución propia del átomo
        X_sop = X[:, indices]

        # d = E_k @ g, sin materializar E_k
        d = Y[:, indices] @ g - D @ (X_sop @ g)
        if not tc.isfinite(d).all():
            warnings.warn(f"[KSVD] átomo {k}: d con NaN/Inf; se revierte")
            D[:, k] = d_old
            continue

        d_norm = tc.norm(d)
        if d_norm < TOL_NORMA:
            X[k, :] = 0
            a_reemplazar.append(k)          # átomo degenerado
            continue
        d = d / d_norm

        # coeficientes nuevos g = d^T E_k (con la columna k todavía en cero)
        new_g = d @ Y[:, indices] - (d @ D) @ X_sop
        if not tc.isfinite(new_g).all():
            warnings.warn(f"[KSVD] átomo {k}: coeficientes nuevos con NaN/Inf; se revierte")
            D[:, k] = d_old
            continue

        D[:, k] = d
        X[k, indices] = new_g

    if reemplazar and a_reemplazar:
        _reemplazar_atomos(D, Y, X, a_reemplazar, generator)

    return D, X


def KSVD_gpu(Y, n_atoms, sparsity_level, n_iter, verbose=True,
             omp_batch_size=2000, generator=None):
    """
    K-SVD (CPU o GPU, según el device de Y).

    Y              : datos a codificar (n_features, n_samples)
    n_atoms        : cantidad de átomos del diccionario
    sparsity_level : proporción de coeficientes no nulos (0 < q <= 1);
                     k = max(1, int(q * n_atoms))
    n_iter         : iteraciones máximas (>= 1)
    omp_batch_size : tamaño de lote para omp_batch
    generator      : torch.Generator opcional (reproducibilidad)

    Retorna D (n_features, n_atoms) y X (n_atoms, n_samples).
    """
    if n_iter < 1:
        raise ValueError("n_iter debe ser >= 1")

    n_features = Y.size(0)
    D = F.normalize(
        tc.randn(n_features, n_atoms, device=Y.device, dtype=Y.dtype, generator=generator),
        p=2, dim=0,
    )
    k = max(1, int(sparsity_level * n_atoms))

    for j in range(n_iter):
        X = omp_batch(D, Y, XTX=D.T @ D, n_nonzero_coefs=k, tol=1e-8,
                      batch_size=omp_batch_size).T
        if not tc.isfinite(X).all():
            warnings.warn(f"[KSVD] iteración {j}: OMP devolvió valores NaN/Inf")

        D_old = D.clone()
        # en la última iteración no se reemplazan átomos: quedarían sin coeficientes
        ultima = j == n_iter - 1
        D, X = update_dictionary_approx(D, Y, X, generator, reemplazar=not ultima)
        if not tc.isfinite(D).all():
            warnings.warn(f"[KSVD] iteración {j}: el diccionario tiene NaN/Inf")

        converg = tc.norm(D - D_old)
        if verbose:
            print(f"Iteracion KSVD: {j}  Diferencia en diccionario: {converg.item():.3e}  "
                  f"Error de reconstruccion: {tc.norm(Y - D @ X).item():.3e}", end="\r")
        if converg < 1e-6:
            break

    if verbose:
        print()
    return D, X


# ─────────────────────────────────────────────────────────────────────────────
# DAS-KSVD
# ─────────────────────────────────────────────────────────────────────────────

class DASKsvd2:
    '''
    X : Datos de entrada para entrenamiento, dispuesto en forma de "samples x features"
        Ej: 200 señales de 128 muestras de longitud (200x128)

    Y : Labels, Targets o clases de los datos en X, vector de cantidad igual a los samples
        Ej: vector de 200 elementos correspondiente a las 200 señales (unidimensional).
        Se requieren al menos 2 clases.

    p_percent: porcentaje de elementos por clase utilizados para el entrenamiento en cada iteracion.
        El porcentaje se calcula sobre la clase menos frecuente y debe dar al menos 1 muestra.

    sparsity : proporcion de componentes no nulos de las representaciones (0 < q <= 1).
        k = max(1, int(q * n_atomos))

    redundance : define la cantidad de atomos del diccionario en funcion a la longitud de las señales
        Ej: Si se define un factor de redundancia de 2 y la señal tiene 128 features, el diccionario
        tendrá un tamaño de 128 x 256 atomos

    ItDas : Cantidad de iteraciones del DAS-Ksvd. Se extrae un átomo por clase en cada iteración,
        por lo que el diccionario final tiene ItDas * n_clases átomos

    ItKsvd : Iteraciones del metodo Ksvd

    pdescuento : factor por el que se multiplica la probabilidad de los samples seleccionados
        en cada iteracion del DAS

    addnoice : desvío del ruido gaussiano que se suma al subconjunto de cada iteración DAS,
        relativo al desvío estándar global de X. 0 lo desactiva.

    discMeasureParams : coeficientes (a, b) de la medida de discriminación de átomos:
            puntaje = a * m_af + b * m_cm + (1 - a - b) * m_re
        con a, b >= 0 y a + b <= 1. Puede ser un par [0.8, 0.1] o una lista de pares
        [[1, 0], [0.1, 0.5], [0.8, 0.2]] (una grilla de diccionarios por par).
        Se usa en fit() cuando no se pasan discriminadores.

    device : 'cpu' o 'cuda'. X e Y se mueven a este device.

    seed : semilla opcional para reproducibilidad (selección de datos, ruido e inicialización)
    '''
    def __init__(self, X, Y, p_percent, sparsity, redundance, ItDas=20, ItKsvd=15,
                 pdescuento=0.5, addnoice=0.1, discMeasureParams=(1, 0), device='cpu',
                 seed=None):
        X = tc.as_tensor(X)
        Y = tc.as_tensor(Y)
        if X.dim() != 2:
            raise ValueError(f"X debe ser 2D (samples x features); forma recibida {tuple(X.shape)}")
        if Y.dim() != 1 or Y.size(0) != X.size(0):
            raise ValueError("Y debe ser un vector con un label por cada fila de X")
        if not 0 < p_percent <= 1:
            raise ValueError("p_percent debe cumplir 0 < p_percent <= 1")
        if not 0 < pdescuento <= 1:
            raise ValueError("pdescuento debe cumplir 0 < pdescuento <= 1")
        if not 0 < sparsity <= 1:
            raise ValueError("sparsity debe cumplir 0 < sparsity <= 1")
        if ItDas < 1 or ItKsvd < 1:
            raise ValueError("ItDas e ItKsvd deben ser >= 1")
        if addnoice < 0:
            raise ValueError("addnoice debe ser >= 0")

        self.device = device
        self.X = X.to(device)
        if not self.X.is_floating_point():
            self.X = self.X.float()
        self.targets = Y.to(device)

        self.q = sparsity
        self.r = redundance
        self.Itdas = ItDas
        self.ItKsvd = ItKsvd
        self.probdiscont = pdescuento       # descuento de probabilidad de los samples seleccionados
        self.desvnoice = addnoice           # desvío relativo del ruido agregado
        self.escala_ruido = self.X.std()
        self.DiscCoeficient = self._normalizar_params(discMeasureParams)

        self.generator = None
        if seed is not None:
            self.generator = tc.Generator(device=self.X.device)
            self.generator.manual_seed(seed)

        self.ntargets, self.countclass = tc.unique(self.targets, return_counts=True)
        if self.ntargets.numel() < 2:
            raise ValueError("Se requieren al menos 2 clases en Y")
        self.idx_por_clase = [tc.nonzero(self.targets == c).squeeze(1) for c in self.ntargets]

        self.ndataxit = int(int(tc.min(self.countclass)) * p_percent)
        if self.ndataxit < 1:
            raise ValueError(
                f"p_percent={p_percent} selecciona 0 muestras por clase "
                f"(la clase menos frecuente tiene {int(tc.min(self.countclass))})")

        self.natoms = int(self.r * self.X.shape[1])
        if self.natoms < self.ntargets.numel():
            raise ValueError("redundance * n_features debe dar al menos un átomo por clase")

        self.D_Phi = None

    # ─────────────────────────────────────────────────────────────────────

    def _normalizar_params(self, params):
        """Convierte un par [a, b] o una lista de pares en un tensor (n_pares, 2) y lo valida."""
        p = params if isinstance(params, tc.Tensor) else tc.tensor(params, dtype=tc.float64)
        p = p.to(tc.float64).reshape(-1, 2)
        if (p < 0).any() or (p.sum(dim=1) > 1 + 1e-9).any():
            raise ValueError(
                f"Coeficientes de discriminación inválidos {p.tolist()}: "
                "cada par (a, b) debe cumplir a, b >= 0 y a + b <= 1")
        return p

    # ─────────────────────────────────────────────────────────────────────

    def fit(self, discriminadores=None, **kwargs):
        """
        Aprende el diccionario discriminativo.

        discriminadores : par o lista de pares (a, b); si es None se usa discMeasureParams
        kwargs          : omp_batch_size (2000), verbose (True)

        Retorna D_Phi de forma (n_pares, n_features, ItDas * n_clases).
        """
        omp_batch_size = kwargs.get("omp_batch_size", 2000)
        verbose = kwargs.get("verbose", True)

        params = self.DiscCoeficient if discriminadores is None \
            else self._normalizar_params(discriminadores)
        params = params.to(device=self.X.device, dtype=self.X.dtype)
        numgrilla = params.size(0)

        elems, m = self.X.shape
        ncl = self.ntargets.numel()
        probabilitydist = tc.full((elems,), 1.0 / elems, dtype=tc.float64, device=self.X.device)
        DPhi = tc.zeros((numgrilla, m, self.Itdas * ncl), device=self.X.device, dtype=self.X.dtype)

        for itdas in range(self.Itdas):
            if verbose:
                print(f" - Iteracion DAS-KSVD {itdas + 1}/{self.Itdas}")
            indices, probabilitydist = self.selecciondatos(probabilitydist)

            Xsub = self.X[indices]
            if self.desvnoice > 0:
                Xsub = Xsub + self.desvnoice * self.escala_ruido * tc.randn(
                    Xsub.shape, device=Xsub.device, dtype=Xsub.dtype, generator=self.generator)

            # Aprendizaje por K-SVD
            Phi, gamma = KSVD_gpu(Xsub.T, self.natoms, self.q, self.ItKsvd, verbose=verbose,
                                  omp_batch_size=omp_batch_size, generator=self.generator)

            # Discriminación de átomos
            coefDisc, bestclass, _, frecuencias = self.DiscAtoms(
                Xsub, gamma, Phi, self.targets[indices], params)
            coefDisc = tc.nan_to_num(coefDisc, nan=0.0)
            usados = frecuencias.amax(dim=0) > 0      # átomos activos en alguna muestra

            # Extracción del mejor átomo de cada clase
            for gridit in range(numgrilla):
                elegidos = tc.zeros(self.natoms, dtype=tc.bool, device=self.X.device)
                for itcl in range(ncl):
                    seleccion = (bestclass == itcl) & usados & ~elegidos
                    if seleccion.any():
                        puntaje = tc.where(seleccion, coefDisc[gridit], -float("inf"))
                    else:
                        warnings.warn(
                            f"[DAS] iteración {itdas}: ningún átomo tiene como clase principal "
                            f"a {self.ntargets[itcl].item()}; se usa el de mayor frecuencia "
                            "de activación en esa clase")
                        puntaje = tc.where(elegidos, -float("inf"), frecuencias[itcl])
                    item = int(puntaje.argmax())
                    elegidos[item] = True
                    DPhi[gridit, :, itcl * self.Itdas + itdas] = Phi[:, item]   # átomos en columnas
        if verbose:
            print()
        self.D_Phi = DPhi
        return DPhi

    # ─────────────────────────────────────────────────────────────────────

    def selecciondatos(self, probin):
        """
        Selecciona ndataxit muestras por clase según probin (sin reemplazo).
        Retorna los índices seleccionados y la distribución con la probabilidad
        de esos índices multiplicada por pdescuento.
        """
        ncl = len(self.idx_por_clase)
        selected = tc.empty(self.ndataxit * ncl, dtype=tc.long, device=probin.device)
        for i, idx in enumerate(self.idx_por_clase):
            p = probin[idx]
            sub = tc.multinomial(p / p.sum(), self.ndataxit, replacement=False,
                                 generator=self.generator)
            selected[i * self.ndataxit:(i + 1) * self.ndataxit] = idx[sub]
        probout = probin.clone()
        probout[selected] *= self.probdiscont
        return selected, probout

    # ─────────────────────────────────────────────────────────────────────

    def DiscAtoms(self, datos, represent, dicc, labels, parametros):
        """
        Medidas de discriminación por átomo (vectorizadas).

        datos      : (N, n_features)
        represent  : (n_atoms, N)          coeficientes
        dicc       : (n_features, n_atoms)
        labels     : (N,)
        parametros : (n_pares, 2)

        Los átomos sin uso (frecuencia 0 en todas las clases) quedan con c1 = 0
        y deben excluirse de la selección (se hace en fit).

        Medidas, comparando la clase principal c1 y la secundaria c2 de cada átomo
        (las dos de mayor frecuencia de activación):
          m_af : frecuencia de activación       (f1 - f2) / f1
          m_cm : magnitud media de coeficiente  (a1 - a2) / a1  si a1 > a2, si no 0
          m_re : error de representación sin el átomo, por clase
                 (e1 - e2) / e1  si e1 > e2, si no 0
                 con e_c = ||E_c + g_c d^T||_F / n_c

        Retorna (puntajes (n_pares, n_atoms), c1, c2, frecuencias (n_clases, n_atoms)).
        """
        G = represent.T                                      # (N, n_atoms)
        M = (labels[None, :] == self.ntargets[:, None]).to(G.dtype)   # (n_clases, N)
        n_cl = M.sum(dim=1, keepdim=True)                    # (n_clases, 1)
        ar = tc.arange(G.size(1), device=G.device)

        # -- Frecuencia de activación
        frec = (M @ (G.abs() >= TOL_SOPORTE).to(G.dtype)) / n_cl             # (n_clases, n_atoms)
        orden = tc.argsort(frec, dim=0, descending=True, stable=True)
        c1, c2 = orden[0], orden[1]
        f1, f2 = frec[c1, ar], frec[c2, ar]
        m_af = tc.where(f1 > 0, (f1 - f2) / f1, tc.zeros_like(f1))

        # -- Magnitud de coeficiente
        mag = (M @ G.abs()) / n_cl
        a1, a2 = mag[c1, ar], mag[c2, ar]
        m_cm = tc.where(a1 > a2, (a1 - a2) / a1, tc.zeros_like(a1))

        # -- Error de representación sin el átomo
        #    ||E_c + g d^T||^2 = ||E_c||^2 + 2 g^T E_c d + ||g||^2 ||d||^2   (en float64)
        G64, D64, M64 = G.double(), dicc.double(), M.double()
        E = datos.double() - G64 @ D64.T                     # (N, n_features)
        e2 = M64 @ (E ** 2).sum(dim=1)                       # (n_clases,)
        cruz = M64 @ (G64 * (E @ D64))                       # (n_clases, n_atoms)
        g2 = M64 @ (G64 ** 2)
        d2 = (D64 ** 2).sum(dim=0)
        err = tc.sqrt(tc.clamp(e2[:, None] + 2 * cruz + g2 * d2, min=0)) / n_cl.double()
        r1, r2 = err[c1, ar], err[c2, ar]
        m_re = tc.where(r1 > r2, (r1 - r2) / r1, tc.zeros_like(r1)).to(G.dtype)

        a, b = parametros[:, :1], parametros[:, 1:]
        comp = a * m_af + b * m_cm + (1 - a - b) * m_re
        return comp, c1, c2, frec
