# Proyecto Final: Implementación de Máquinas de Vectores de Soporte (SVM) desde Cero

**Asignatura:** Inteligencia Artificial  
**Integrantes:** Jean Villasmil, Daniel Quintero  
**Fecha:** 9 de Diciembre, 2026

## Descripción del Problema

El presente proyecto tiene como objetivo responder a la siguiente pregunta de investigación:

> *¿Es posible implementar desde cero una librería de SVM (clasificación SVC y regresión $\varepsilon$-SVR con kernels lineal y RBF) en Python/NumPy puro, logrando paridad numérica exacta frente a `scikit-learn` (LIBSVM en C++), y cuál es el costo computacional real al escalar el tamaño de los datos?*

Para ello, se desarrolló un paquete llamado `svm_from_scratch` que implementa el algoritmo **Sequential Minimal Optimization (SMO)** para resolver los problemas duales de SVM, sin utilizar librerías de optimización cuadrática (QP) externas.

### Conjuntos de Datos Utilizados

Para validar la implementación, se utilizaron tres conjuntos de datos públicos:

1. **Clasificación (SVC):** *Breast Cancer Wisconsin (Diagnostic)*.
   - **Fuente:** [UCI Machine Learning Repository (ID 17)](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic))
   - **Descripción:** 569 muestras, 30 variables numéricas. Objetivo binario: Maligno (37.3%) vs. Benigno (62.7%).
2. **Regresión (SVR):** *Diabetes Progression*.
   - **Fuente:** [Scikit-Learn / Stanford](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html)
   - **Descripción:** 442 muestras, 10 variables clínicas. Objetivo continuo: progresión de la diabetes al año (rango 25–346).
3. **Validación Visual:** Datos sintéticos `make_moons` (200 muestras, 2D) y onda sinusoidal (100 muestras, 1D) con `seed=42`.

> **Nota:** Los datasets se cargan directamente a través de `scikit-learn` en el código, por lo que no es necesario descargar archivos pesados manualmente.

---

## Métodos

### 1. Formulación Matemática Dual
Se resolvieron los siguientes problemas duales:

- **Clasificación (`MySVC`):**
  $$\max_{\alpha} \sum_{i=1}^n \alpha_i - \frac{1}{2} \sum_{i,j} \alpha_i \alpha_j y_i y_j K(x_i, x_j) \quad \text{s.a.} \quad 0 \le \alpha_i \le C, \; \sum_i \alpha_i y_i = 0$$

- **Regresión (`MySVR`):** Con $\beta_i = \alpha_i - \alpha_i^*$):
  $$\min_{\beta} \frac{1}{2} \beta^\top K \beta + \varepsilon \|\beta\|_1 - y^\top \beta \quad \text{s.a.} \quad -C \le \beta_i \le C, \; \sum_i \beta_i = 0$$

### 2. Kernels Implementados
- **Lineal:** $K(x, z) = x^\top z$
- **RBF (Gaussiano):** $K(x, z) = \exp(-\gamma \|x - z\|_2^2)$, vectorizado usando $\|x - z\|^2 = \|x\|^2 + \|z\|^2 - 2x^\top z$ con recorte numérico en cero.

### 3. Algoritmo SMO (Sequential Minimal Optimization)
- **`MySVC` (SMO de Platt, 1998):** Actualización analítica de pares de multiplicadores $(\alpha_{i_1}, \alpha_{i_2})$ acotada a $[L, H]$. Utiliza una caché incremental de errores $E_i$ actualizada en $O(N)$ y una heurística de segunda elección que maximiza $|E_1 - E_2|$.
- **`MySVR` (SMO Exacto Cuadrático a Trozos):** Selección del conjunto de trabajo (WSS, estilo Keerthi/Shevade) por máxima violación KKT. Resuelve el subproblema 1D convexo cuadrático a trozos (con quiebres en $\beta_j = 0$ y $\beta_j = s$ de forma exacta en cada iteración.

### 4. Protocolo Experimental (Sin Fuga de Datos)
1. **Partición 60% Train / 20% Val / 20% Test** (estratificada en clasificación).
2. **Estandarización limpia:** `StandardScaler.fit()` se aplica **solo sobre `Train`** durante la validación y sobre `Train+Val` antes de evaluar `Test`.
3. **Evaluación única en Test:** Los hiperparámetros ($C, \gamma, \varepsilon$) se eligen exclusivamente en `Val`; el conjunto `Test` se toca una sola vez al final.

---

## Resultados

### 1. Paridad Numérica y Rendimiento (SVC)
Los resultados demuestran una concordancia del **100%** en las predicciones entre `MySVC` y `sklearn.svm.SVC`.

| Modelo | Accuracy | Precision | Recall | F1 | ROC_AUC | SVs | Train(ms) | Pred(ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MySVC (Lineal)** | 0.9737 | 0.9859 | 0.9722 | 0.9790 | 0.9964 | 32 | 308.01 | 0.143 |
| **Sklearn SVC (Lineal)** | 0.9737 | 0.9859 | 0.9722 | 0.9790 | 0.9964 | 32 | 6.76 | 0.877 |
| **MySVC (RBF)** | 0.9825 | 0.9861 | 0.9861 | 0.9861 | 0.9977 | 52 | 118.46 | 0.332 |
| **Sklearn SVC (RBF)** | 0.9825 | 0.9861 | 0.9861 | 0.9861 | 0.9977 | 52 | 4.23 | 1.033 |

> **Concordancia de predicciones:** Lineal: 100.00% | RBF: 100.00%

**Matrices de Confusión y Curvas ROC (SVC RBF):**
Ambos modelos generan exactamente la misma matriz (41 Verdaderos Negativos, 1 Falso Positivo, 1 Falso Negativo, 71 Verdaderos Positivos) y una curva ROC idéntica con un **AUC = 0.9977**.

*![Matrices de Confusión y ROC](results/grafica2.png)*

### 2. Paridad Numérica y Rendimiento (SVR)
La correlación entre las predicciones de `MySVR` y `sklearn.svm.SVR` es de **1.000000**.

| Modelo | RMSE | MAE | R2 | SVs | Train(ms) | Pred(ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MySVR (Lineal)** | 54.6585 | 43.2442 | 0.4361 | 332 | 1365.91 | 0.726 |
| **Sklearn SVR (Lineal)** | 54.6582 | 43.2440 | 0.4361 | 332 | 18.62 | 1.130 |
| **MySVR (RBF)** | 50.0068 | 38.9658 | 0.5280 | 306 | 191.20 | 1.408 |
| **Sklearn SVR (RBF)** | 50.0067 | 38.9658 | 0.5280 | 306 | 9.07 | 2.119 |

> **Paridad:** MaxDiff Lineal: 0.00717 | MaxDiff RBF: 0.00067 | Correlación RBF: 1.000000

*![Predicciones SVR](results/grafica3.png)*

### 3. Escalabilidad Computacional
La implementación desde cero es numéricamente exacta, pero presenta un costo computacional mayor debido a que se ejecuta en Python/NumPy puro frente a C++ optimizado.

| N (Muestras) | MySVC(s) | SkSVC(s) | Ratio_SVC | MySVR(s) | SkSVR(s) | Ratio_SVR |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 100 | 0.0175 | 0.0022 | 7.9x | 0.0125 | 0.0028 | 4.5x |
| 250 | 0.1482 | 0.0052 | 28.5x | 0.0274 | 0.0061 | 4.5x |
| 500 | 0.3113 | 0.0106 | 29.3x | 0.1537 | 0.0165 | 9.3x |
| 1000 | 0.6375 | 0.0297 | 21.5x | 0.4449 | 0.0663 | 6.7x |
| 1500 | 0.7018 | 0.0677 | 10.4x | 0.9444 | 0.1610 | 5.9x |

*![Escalabilidad](results/grafica4.png)*

### 4. Validación Geométrica (Datos Sintéticos)
El kernel RBF demuestra ser esencial para datos no lineales:
- **Clasificación (`make_moons`):** El kernel lineal alcanza 0.840 de exactitud, mientras que el RBF salta a **0.980** usando 46 vectores de soporte.
- **Regresión (Onda Sinusoidal):** El kernel lineal obtiene $R^2 = 0.014$, mientras que el RBF captura la curvatura con $\varepsilon = 0.25$, logrando **$R^2 = 0.937$** con solo 21 vectores de soporte.

*![Validación Geométrica](results/grafico1.png)*

---

## Análisis de Errores y Conclusiones

### Análisis de Errores en Regresión (SVR)
Al analizar los residuos ($y - \hat{y}$), se observa un **sesgo sistemático en los extremos** (regresión hacia la media). El modelo tiende a sobreestimar valores bajos (y < 100) y subestimar valores altos (y > 250).

*![Análisis de Residuos SVR](results/grafica6.png)*

**Casos concretos de error (Top-5):**
- **ID #56:** Valor real 52.0, predicho 201.8 (Residuo -149.8). El paciente tenía un BMI alto (+0.84) pero una progresión inusualmente baja.
- **ID #9:** Valor real 310.0, predicho 198.4 (Residuo +111.6). El modelo subestimó un caso extremo a pesar de tener un `z_s5` muy alto (+1.39).

### Análisis de Errores en Clasificación (SVC)
El modelo solo cometió 2 errores en el conjunto de prueba (Accuracy 98.25%).
- **ID #541 (Falso Positivo):** Real Benigno, predicho Maligno. El modelo se sesgó por un valor atípicamente alto en `mean texture` (z = +1.31), ignorando el resto de variables que estaban en la media.
- **ID #73 (Falso Negativo):** Real Maligno, predicho Benigno. Ocurrió lo contrario: un `mean texture` bajo (z = -0.79) engañó al modelo.

*![Análisis de Errores SVC](results/grafica5.png)*

### Conclusiones Finales
1. **Paridad Alcanzada:** Es posible replicar el comportamiento de una librería industrial (LIBSVM) usando únicamente Python/NumPy. La concordancia del 100% en clasificación y la correlación de 1.000000 en regresión validan la correctitud matemática del algoritmo SMO implementado.
2. **Costo Computacional:** El "precio" de implementar desde cero es el tiempo de ejecución (hasta 30x más lento en SVC). Sin embargo, para $N \le 1500$, los tiempos son perfectamente manejables (< 1 segundo).
3. **Limitaciones Inherentes al Modelo:** Los errores encontrados (regresión hacia la media en SVR y sesgo por features dominantes en SVC) no son fallos de la implementación, sino características propias de las SVM con kernels RBF y parámetros específicos, ya que `scikit-learn` comete exactamente los mismos errores.
4. **Rigor Experimental:** La separación estricta de datos (Train/Val/Test) y el análisis de errores con casos concretos demuestran que los resultados son robustos y no producto de data leakage.

---

## Instalación y Reproducción

### Requisitos Previos
- Python 3.9 o superior.
- Se recomienda crear un entorno virtual.

### Instalación
1. Clona este repositorio:
   ```bash
   git clone https://github.com/DanielAlej12/ProyectoFinal-IA.git
   cd ProyectoFinal-IA
   ```
2. Instala las dependencias:
    ```bash
    pip install -r requirements.txt
    ```

### Reproducir los Resultados
El proyecto está diseñado para ser ejecutado de forma modular:

1. **Ejecutar las pruebas unitarias** (valida la paridad con scikit-learn en < 1 minuto):
    ```bash
    python tests/test_svm.py
    ```
    *Salida esperada:* `4/4 pruebas unitarias aprobadas exitosamente.`

2. **Generar los gráficos y tablas de resultados:**
Puedes abrir y ejecutar el notebook principal:

    ```bash
    jupyter notebook presentacion_proyecto_svm.ipynb
    ```

    O exportarlo a diapositivas HTML:

    ```bash
    jupyter nbconvert presentacion_proyecto_svm.ipynb --to slides --post serve
    ```

### Estructura del Proyecto

```
├── svm_from_scratch/
│   ├── __init__.py
│   ├── kernels.py       # Implementación vectorizada de kernels Lineal y RBF
│   ├── svc.py           # Clasificador MySVC (SMO de Platt)
│   └── svr.py           # Regresor MySVR (SMO Exacto Cuadrático a Trozos)
├── tests/
│   └── test_svm.py      # Pruebas unitarias y de paridad con scikit-learn
├── results/             # Carpeta con las imágenes generadas (.png)
├── presentacion_proyecto_svm.ipynb  # Notebook principal con todo el análisis
├── requirements.txt     # Dependencias del proyecto
└── README.md            # Este informe
```

El archivo `requirements.txt` contiene las siguientes dependencias (versiones probadas):

```
numpy>=1.24.0
scipy>=1.10.0
scikit-learn>=1.2.0
matplotlib>=3.7.0
seaborn>=0.12.0
jupyter>=1.0.0
```