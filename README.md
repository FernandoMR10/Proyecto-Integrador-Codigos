# Evaluación Comparativa de Algoritmos de ML para Clasificación de Exoplanetas

Este repositorio contiene el código fuente, la configuración del entorno y los resultados experimentales del proyecto integrador titulado:

> **Evaluación comparativa de algoritmos de aprendizaje automático para la clasificación de candidatos a exoplanetas**

**Asignatura:** Investigación en Matemáticas Aplicadas y Computación (IMAC) — 7.º semestre, Grupo 1701  
**Institución:** Facultad de Estudios Superiores Acatlán (UNAM)  
**Autores:** González Sánchez Raúl Alejandro y Martínez Rodríguez Fernando

---

## 1. Descripción del proyecto

El objetivo de esta investigación es evaluar y comparar el desempeño de siete algoritmos de aprendizaje automático supervisado para resolver un problema de clasificación binaria de Objetos de Interés de Kepler (KOIs), utilizando características físicas, orbitales y astronómicas procedentes del NASA Exoplanet Archive.

El problema consiste en distinguir entre dos categorías:

- **CONFIRMED:** objetos cuya condición de exoplaneta ha sido confirmada.
- **FALSE POSITIVE:** objetos identificados como falsos positivos.

Para evitar la fuga de información (*data leakage*), se excluyeron variables asociadas con diagnósticos previos y banderas de validación, como `koi_score`, `koi_fpflag_*` y `kepler_name`.

La investigación utiliza trece características predictoras y compara siete clasificadores mediante validación cruzada estratificada de diez pliegues y evaluación sobre un conjunto de prueba independiente.

### Modelos evaluados

Se implementaron los siguientes algoritmos:

1. Gaussian Naive Bayes.
2. Árbol de Decisión.
3. Random Forest.
4. XGBoost.
5. LightGBM.
6. CatBoost.
7. Histogram Gradient Boosting.

---

## 2. Requisitos previos e instalación

### 2.1. Clonar el repositorio

```bash
git clone https://github.com/FernandoMR10/Proyecto-Integrador-Codigos.git
cd Proyecto-Integrador-Codigos
```

### 2.2. Crear y activar el entorno virtual

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS (Bash/Zsh):**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2.3. Instalar dependencias

```bash
pip install -r requirements.txt
```

---

## 3. Estructura del repositorio

```text
Proyecto-Integrador-Codigos/
│
├── .venv/
│
├── cumulative_2026.10.19_20.00.40.csv
│
├── evaluacion_modelos_exoplanetas.py
│
├── requirements.txt
│
├── .gitignore
│
├── resultados/
│   ├── tabla1_cv.csv
│   ├── tabla2_prueba.csv
│   ├── tabla3_pruebas.csv
│   ├── datos_particion.csv
│   ├── ablation_A_fuga.csv
│   ├── ablation_B_desbalance.csv
│   ├── importancia_CatBoost.csv
│   ├── importancia_LightGBM.csv
│   ├── importancia_Hist_Gradient_Boosting.csv
│   └── figura1_importancia.png
│
└── README.md
```

Los archivos de resultados se generan mediante la ejecución del script principal.

---

## 4. Ejecución del código

Es necesario colocar el archivo de datos de Kepler en el directorio raíz del proyecto y activar el entorno virtual.

Posteriormente, ejecutar:

```bash
python evaluacion_modelos_exoplanetas.py
```

### 4.1. Procedimiento experimental

El script implementa las siguientes etapas:

**1) Preparación de los datos:** Se carga la tabla acumulativa del NASA Exoplanet Archive y se conservan únicamente las observaciones CONFIRMED y FALSE POSITIVE.

**2) Selección de características:** Se utilizan trece variables astronómicas y se excluyen las características relacionadas con diagnósticos previos que podrían introducir fuga de información.

**3) Partición de datos:** Se realiza una división estratificada del 80 % para entrenamiento y 20 % para prueba independiente, utilizando `random_state=42`.

**4) Preprocesamiento:** Se implementa imputación de valores faltantes mediante la mediana y escalamiento robusto mediante `RobustScaler`. Estos procedimientos se ajustan dentro del entrenamiento de cada pliegue para evitar que la información de validación o prueba influya en el preprocesamiento.

**5) Balanceo de clases:** Se utiliza SMOTE dentro de cada pliegue de entrenamiento de la validación cruzada. De esta manera, las observaciones sintéticas no intervienen en los respectivos conjuntos de validación.

**6) Validación cruzada:** Se realiza una validación cruzada estratificada de diez pliegues para comparar los siete clasificadores mediante F1-Score y ROC-AUC, además de registrar precisión, Recall y exactitud.

**7) Evaluación independiente:** Los modelos se entrenan con el conjunto completo de entrenamiento y se evalúan sobre el 20 % reservado para prueba, utilizando las mismas métricas de clasificación.

**8) Análisis estadístico:** Se realizan comparaciones estadísticas entre determinados modelos, incluyendo el ajuste de Holm para las comparaciones múltiples.

**9) Importancia de características:** Se aplica importancia por permutación utilizando la disminución del F1-Score como criterio, comparando CatBoost, LightGBM e Histogram Gradient Boosting.

Los clasificadores utilizan los hiperparámetros predeterminados de sus respectivas bibliotecas. No se implementó una búsqueda de hiperparámetros mediante Grid Search.

---

## 5. Resultados experimentales

### 5.1. Distribución del conjunto de datos

El archivo original contenía 9,564 registros. Después de seleccionar las categorías CONFIRMED y FALSE POSITIVE y excluir los registros CANDIDATE, se obtuvo una muestra de 7,587 observaciones.

| Categoría | Registros |
|---|---:|
| FALSE POSITIVE | 4,839 |
| CONFIRMED | 2,748 |
| **Total** | **7,587** |

La partición estratificada produjo los siguientes conjuntos:

| Conjunto | Registros | Proporción |
|---|---:|---:|
| Entrenamiento | 6,069 | 80 % |
| Prueba independiente | 1,518 | 20 % |
| **Total** | **7,587** | **100 %** |

SMOTE se aplica exclusivamente durante el entrenamiento de cada pliegue y no modifica el conjunto de prueba independiente.

### 5.2. Resultados de validación cruzada

Se realizó una validación cruzada estratificada de diez pliegues sobre el conjunto de entrenamiento.

Los siguientes resultados corresponden al promedio de los pliegues:

| Modelo | F1-Score | ROC-AUC |
|---|---:|---:|
| Gaussian Naive Bayes | 0.712 ± 0.012 | 0.881 ± 0.013 |
| Árbol de Decisión | 0.828 ± 0.020 | 0.867 ± 0.016 |
| Random Forest | 0.884 ± 0.015 | 0.969 ± 0.007 |
| XGBoost | 0.894 ± 0.014 | 0.974 ± 0.005 |
| LightGBM | 0.896 ± 0.014 | 0.974 ± 0.007 |
| **CatBoost** | **0.898 ± 0.015** | **0.975 ± 0.006** |
| Histogram Gradient Boosting | 0.895 ± 0.014 | 0.974 ± 0.007 |

CatBoost obtuvo el mejor F1-Score promedio durante la validación cruzada, con un valor de 0.898.

### 5.3. Evaluación sobre el conjunto de prueba independiente

Se evaluaron los siete clasificadores sobre las 1,518 observaciones reservadas para prueba.

| Modelo | Exactitud | Precisión | Recall | F1-Score | ROC-AUC | Tiempo entren. (s) |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian Naive Bayes | 0.723 | 0.571 | 0.955 | 0.714 | 0.893 | 0.183 |
| Árbol de Decisión | 0.881 | 0.827 | 0.849 | 0.838 | 0.874 | 0.744 |
| Random Forest | 0.930 | 0.885 | 0.927 | 0.906 | 0.976 | 2.886 |
| XGBoost | 0.933 | 0.896 | 0.922 | 0.909 | 0.980 | 1.426 |
| LightGBM | 0.934 | 0.891 | 0.933 | 0.911 | 0.981 | 0.490 |
| **CatBoost** | **0.939** | **0.898** | **0.940** | **0.918** | **0.982** | **9.367** |
| Histogram Gradient Boosting | 0.937 | 0.894 | 0.936 | 0.915 | 0.980 | 1.680 |

CatBoost obtuvo el mejor desempeño general en el conjunto de prueba, alcanzando un F1-Score de 0.918 y un ROC-AUC de 0.982.

Histogram Gradient Boosting y LightGBM también presentaron resultados competitivos, con F1-Scores de 0.915 y 0.911, respectivamente.

### 5.4. Importancia de las características

Se utilizó importancia por permutación para identificar las características que contribuyen en mayor medida al desempeño de los tres modelos seleccionados.

La importancia se cuantificó mediante la disminución del F1-Score al permutar individualmente cada característica.

**Figura 1. Importancia de características mediante permutación para CatBoost, LightGBM e Histogram Gradient Boosting.**

La variable `koi_prad`, correspondiente al radio planetario, presentó la mayor contribución predictiva en los tres modelos. También destacaron `koi_model_snr`, `koi_period` y `koi_duration`.

Los resultados muestran que las características físicas y orbitales del sistema constituyen elementos relevantes para la clasificación de los objetos de interés de Kepler.

---

## 6. Análisis complementarios

### 6.1. Análisis de fuga de información

Se realizó un experimento de ablación para estudiar el efecto de incorporar características relacionadas con diagnósticos previos del catálogo.

Se compararon configuraciones con las características astronómicas seleccionadas y configuraciones que incorporaban variables como `koi_score` y las banderas `koi_fpflag_*`.

El experimento permitió examinar cómo la incorporación de información relacionada con la clasificación puede incrementar artificialmente las métricas predictivas.

### 6.2. Análisis del desbalance de clases

Se compararon distintas estrategias para abordar el desbalance de clases, incluyendo SMOTE, ponderación de clases y ausencia de una estrategia adicional de balanceo.

El análisis consideró F1-Score, precisión y Recall, con el propósito de identificar las diferencias entre las estrategias y su efecto sobre la detección de exoplanetas confirmados.

### 6.3. Comparaciones estadísticas

Se realizaron comparaciones estadísticas entre determinados clasificadores utilizando los resultados de validación cruzada.

Se incorporó un ajuste de Holm para controlar la multiplicidad de las comparaciones. Los resultados se documentan en `tabla3_pruebas.csv`.

---

## 7. Reproducibilidad y consideraciones éticas

El proyecto utiliza datos astronómicos de acceso público procedentes del NASA Exoplanet Archive.

Para favorecer la reproducibilidad experimental se documentaron la selección de características, la partición estratificada, los procedimientos de preprocesamiento, las estrategias de balanceo y las métricas utilizadas.

Se utilizó una semilla aleatoria de 42 en los procedimientos correspondientes. Los experimentos se implementaron en Python mediante bibliotecas especializadas en análisis de datos y aprendizaje automático.

El código fuente y los archivos de resultados se encuentran disponibles en este repositorio.

---

## 8. Fuente de datos y referencias

**Fuente de datos:** NASA Exoplanet Archive, tabla acumulativa de Kepler Objects of Interest (KOI).

Archivo utilizado: `cumulative_2026.10.19_20.00.40.csv`.

Fecha de acceso: 19 de octubre de 2026.

Sitio oficial: https://exoplanetarchive.ipac.caltech.edu/

**Repositorio del proyecto:**

https://github.com/FernandoMR10/Proyecto-Integrador-Codigos.git

**Licencia:** MIT.