# dasksvd

Implementación en PyTorch del algoritmo **DAS-KSVD** para aprender diccionarios discriminativos. Usa K-SVD para aprender el diccionario y OMP para codificar. Funciona en CPU o GPU según el `device` de los datos.

La librería incluye:

- `DASKsvd2`: aprende el diccionario discriminativo, con un bloque de `ItDas` átomos por clase.
- `KSVD_gpu`: K-SVD aproximado; reemplaza los átomos que no usa ninguna muestra.
- `ReconstructionClassifier`: clasifica por el menor residuo de reconstrucción, como SRC. Tiene dos modos, `"src"` y `"bloque"`.
- `MLPnet` y `MLPtrainer`: un clasificador MLP entrenado sobre los coeficientes OMP.
- `ModelDASKSVD`: el pipeline completo (diccionario + clasificador), con guardado y carga del modelo.

## Instalación

```bash
pip install "git+https://github.com/JuanPerero/DAS-Ksvd.git"
```

Para instalar una versión específica (un tag):

```bash
pip install "git+https://github.com/JuanPerero/DAS-Ksvd.git@v0.1.0"
```

Para actualizar a la última versión del repositorio:

```bash
pip install --upgrade "git+https://github.com/JuanPerero/DAS-Ksvd.git"
```

La versión se toma de los tags de git con setuptools-scm. Un commit posterior al tag `v0.1.0` se instala como `0.1.1.devN+g<hash>`, así que `--upgrade` detecta cada commit nuevo. La versión instalada se ve con `dasksvd.__version__`.

Para desarrollar, instalá la librería en modo editable desde una copia local del repositorio:

```bash
pip install -e ".[test]"
pytest
```

### Dependencia externa: `ompingpu`

Para codificar con OMP se usa `ompingpu.omp_batch`. Esa librería no está en PyPI y hay que instalarla aparte. `import dasksvd` funciona sin ella; el error aparece recién cuando se necesita OMP.

También se puede usar otra implementación de OMP que tenga la misma firma:

```python
import dasksvd

def mi_omp(D, Y, XTX=None, n_nonzero_coefs=1, tol=1e-8, batch_size=2000):
    ...  # D: (features, atomos), Y: (features, N) -> coeficientes (N, atomos)

dasksvd.set_omp_function(mi_omp)
```

## Uso

### Diccionario y clasificación por reconstrucción

```python
import torch
from dasksvd import DASKsvd2, ReconstructionClassifier

# X: (muestras, features), y: (muestras,)
das = DASKsvd2(X, y, p_percent=0.2, sparsity=0.2, redundance=1,
               ItDas=50, ItKsvd=20, discMeasureParams=[0.7, 0.1],
               device="cuda", seed=0)
D_Phi = das.fit()                 # (n_pares, features, ItDas * n_clases)

clf = ReconstructionClassifier(D_Phi[0], das.ntargets, atomos_por_clase=das.Itdas,
                               sparsity=0.2, modo="src")
y_pred = clf.predict(X_test)
```

Hay dos modos de reconstrucción:

- `"src"` codifica la muestra una sola vez con el diccionario completo. Después reconstruye con los coeficientes del bloque de cada clase.
- `"bloque"` codifica la muestra con el sub-diccionario de cada clase por separado.

El puntaje de cada clase es la energía explicada, `1 - ||x - x_c||² / ||x||²`.

### Pipeline completo

```python
from dasksvd import ModelDASKSVD

model = ModelDASKSVD(parametros)              # ver el docstring de dasksvd/model.py
model.train_model((x_train, y_train, x_val, y_val), "0")
scores = model.predict(x_test)                # (N, n_clases)
labels = model.predict_labels(x_test)
model.load_model("resultados/ModelDASKSVD_fold_0.pth")
```

Con `"usar_mlp": false` no se entrena el MLP: el modelo clasifica por reconstrucción, en el modo que indique `dask_model.modo_reconstruccion`.

### Medida de discriminación

Cada átomo recibe este puntaje:

```
a * m_af + b * m_cm + (1 - a - b) * m_re
```

Cada par `(a, b)` tiene que cumplir `a, b >= 0` y `a + b <= 1`. Las medidas son:

- `m_af`: frecuencia de activación.
- `m_cm`: magnitud de los coeficientes.
- `m_re`: error de representación.

Si se pasa una lista de pares, se aprende un diccionario por cada par.

## Estructura

```
src/dasksvd/
    core.py         K-SVD y DASKsvd2
    classifiers.py  clasificación por reconstrucción
    mlp.py          MLPnet y MLPtrainer
    model.py        ModelDASKSVD (pipeline)
    _omp.py         acceso a OMP (ompingpu o la función que se defina)
tests/              pruebas (usan un OMP de referencia, no requieren ompingpu)
```
