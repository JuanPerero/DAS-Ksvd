"""
Acceso a la implementación de OMP.

Por defecto se usa ``ompingpu.omp_batch`` (dependencia externa, se instala
aparte). Se importa recién cuando se necesita, así ``import dasksvd`` funciona
aunque ``ompingpu`` no esté instalado.

Para usar otra implementación (por ejemplo, una de CPU o una de prueba):

    import dasksvd
    dasksvd.set_omp_function(mi_omp)

La función debe tener la firma de ``ompingpu.omp_batch``:

    fn(D, Y, XTX=D.T @ D, n_nonzero_coefs=k, tol=1e-8, batch_size=2000)

con D (n_features, n_atoms), Y (n_features, N), y devolver los coeficientes
con forma (N, n_atoms).
"""

_omp_fn = None


def set_omp_function(fn):
    """Define la función OMP que usa toda la librería. ``None`` vuelve a ompingpu."""
    global _omp_fn
    _omp_fn = fn


def get_omp_function():
    """Devuelve la función OMP activa (importa ompingpu la primera vez)."""
    global _omp_fn
    if _omp_fn is None:
        try:
            from ompingpu import omp_batch as fn
        except ImportError as e:
            raise ImportError(
                "dasksvd necesita la librería 'ompingpu' (función omp_batch), que se "
                "instala por separado. Instalala o definí otra implementación con "
                "dasksvd.set_omp_function(fn)."
            ) from e
        _omp_fn = fn
    return _omp_fn


def omp_batch(D, Y, XTX=None, n_nonzero_coefs=1, tol=1e-8, batch_size=2000):
    """
    Codificación OMP por lotes.

    D : (n_features, n_atoms)
    Y : (n_features, N)
    Retorna los coeficientes con forma (N, n_atoms).
    """
    if XTX is None:
        XTX = D.T @ D
    return get_omp_function()(D, Y, XTX=XTX, n_nonzero_coefs=n_nonzero_coefs,
                              tol=tol, batch_size=batch_size)


def sparse_code(x, D, sparsity, omp_batch_size=2000):
    """
    Codifica las muestras x con el diccionario D.

    x        : (N, n_features)
    D        : (n_features, n_atoms)
    sparsity : proporción de coeficientes no nulos; k = max(1, int(sparsity * n_atoms))
    Retorna gamma (N, n_atoms).
    """
    x = x.to(device=D.device, dtype=D.dtype)
    k = max(1, int(sparsity * D.shape[1]))
    return omp_batch(D, x.T, XTX=D.T @ D, n_nonzero_coefs=k, tol=1e-8,
                     batch_size=omp_batch_size)
