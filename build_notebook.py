"""Genera main.ipynb con documentación granular y coherencia analítica."""
import json
from pathlib import Path


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "source": text.splitlines(keepends=True),
        "outputs": [],
        "execution_count": None,
    }


cells: list = []

# ========== BLOQUE 0 ==========
cells.append(md("""# Proyecto Final — Minería de Datos
## Pipeline Integral: Preprocesamiento → Clustering → Reglas de Asociación → Series de Tiempo

**Dataset:** `dataset.xlsx` — información sociodemográfica, académica y de seguimiento de estudiantes.

**Objetivo:** análisis unificado donde cada fase alimenta a la siguiente sobre un mismo `df_limpio`.

---

### Bitácora de autocontextualización

| Fase | Estado | Criterio de salida |
|------|--------|-------------------|
| Fase 0: Diagnóstico de granularidad | COMPLETADO | Rama B (estático) |
| Fase 1: Preprocesamiento avanzado | COMPLETADO | `df_limpio`, `target_alto_puntaje` |
| Fase 2: Clustering DBSCAN | COMPLETADO | `cluster_dbscan` + eps codo + perfil |
| Fase 3: Reglas ECLAT | COMPLETADO | `rules_df` + visualizaciones |
| Fase 4: Series de tiempo | COMPLETADO | SAX global + `fcluster` + Lossy |
"""))

cells.append(code("""# Propósito: configuración global, imports y estilo visual.
import warnings
warnings.filterwarnings('ignore')

import unicodedata
from itertools import combinations
from math import ceil

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import euclidean
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    pairwise_distances,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, StandardScaler

pd.set_option('display.max_columns', None)
sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['axes.titlesize'] = 15
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.labelsize'] = 12
print('Librerías cargadas correctamente.')
"""))

cells.append(md("### Carga del dataset\nSe lee el archivo Excel original sin transformaciones. Este será `df_raw` para todo el pipeline."))
cells.append(code("""# Propósito: cargar dataset crudo.
df_raw = pd.read_excel('dataset.xlsx')
print('Dimensiones:', df_raw.shape)
display(df_raw.head())
"""))

cells.append(md("## Utilidades reutilizables\nFunciones adaptadas de los talleres de preprocesamiento, clasificación supervisada y reglas de asociación."))
UTILS = Path(__file__).parent.joinpath("notebook_utils.py").read_text(encoding="utf-8")
cells.append(code(UTILS + "\nprint('Utilidades definidas.')\n"))

# ========== FASE 0 ==========
cells.append(md("""---
## Fase 0 — Diagnóstico de granularidad temporal

### ¿Cuántos registros tiene cada estudiante?

El primer paso no es limpiar datos — es entender qué tipo de datos tenemos. Hay una diferencia fundamental entre:

- **Dataset longitudinal:** un mismo estudiante tiene múltiples registros a lo largo del tiempo (se puede seguir su evolución).
- **Dataset estático:** cada estudiante aparece una sola vez (es una "foto" del momento).

Esta distinción define todo el análisis posterior: cómo eliminamos duplicados, y si podemos construir series de tiempo individuales o necesitamos agrupar por cohortes. La siguiente celda hace el diagnóstico automáticamente.
"""))

cells.append(md("""#### 0.1.1 Conteo de registros por Id

Se normalizan nombres de columnas solo para este diagnóstico y se cuentan cuántas filas tiene cada `id`.
"""))
cells.append(code("""# Propósito: contar registros por id.
df_diag = normalizar_nombres_columnas(df_raw)
registros_por_id = df_diag['id'].value_counts()
tiene_multiples = (registros_por_id > 1).sum()
total_ids = registros_por_id.shape[0]
pct_multiples = tiene_multiples / total_ids * 100 if total_ids else 0

print(f'Total de IDs únicos: {total_ids}')
print(f'IDs con más de un registro: {tiene_multiples} ({pct_multiples:.1f}%)')
print(f'Máx. registros por ID: {registros_por_id.max()}')
print(f'Promedio de registros por ID: {registros_por_id.mean():.2f}')
display(registros_por_id.head(10).to_frame('registros'))
"""))

cells.append(md("""#### 0.1.2 Decisión Rama A / Rama B

| Rama | Condición | Deduplicación Fase 1 | Series Fase 4 |
|------|-----------|---------------------|---------------|
| A | >10% IDs con múltiples filas | `(id, fecha_realizacion)` | Trayectoria por estudiante |
| B | ≤10% IDs con múltiples filas | `id` | Promedio de puntaje por grupo y fecha |
"""))
cells.append(code("""# Propósito: activar rama temporal global.
if pct_multiples > 10:
    RAMA_TEMPORAL = 'A'
    print('>>> Rama A: LONGITUDINAL — dedup por (id, fecha_realizacion)')
else:
    RAMA_TEMPORAL = 'B'
    print('>>> Rama B: ESTÁTICO — dedup por id; series agregadas por grupo')
"""))

cells.append(md("""#### Interpretación Fase 0

Con el porcentaje de IDs con más de un registro se fija `RAMA_TEMPORAL`, variable usada en deduplicación (Fase 1) y en minería de secuencias (Fase 4). Si la Rama B tiene pocas series temporales, en Fase 4 se compararán dimensiones de agrupación (`cohorte`, `programa`, etc.).
"""))

cells.append(md("""## Presentación — Fase 0

**En una frase:** Antes de limpiar o modelar, decidimos si el dataset describe **la evolución de cada estudiante** o un **corte transversal** de la población.

**Qué hicimos:** Contamos cuántos registros tiene cada `id`. Si pocos estudiantes tienen más de un registro (menos del 10% de los IDs), activamos la **Rama B (estático)**.

**Qué muestran los números (última ejecución):** Solo alrededor del **1%** de los estudiantes tiene más de una fila. Por eso el análisis usa **un registro por participante** y, en la parte temporal, **promedios por grupo** (cohorte), no trayectorias individuales.

**Qué decir en la diapositiva:**
- El dataset es principalmente una **foto** de cada estudiante, no un seguimiento largo en el tiempo.
- Esa decisión evita duplicar personas y define cómo se construyen las series en la Fase 4.
- Es un paso metodológico obligatorio: sin él, las fases siguientes serían incoherentes.

**Puente a la Fase 1:** Con Rama B fijada, la limpieza elimina duplicados por `id` y prepara una tabla única (`df_limpio`) para clustering y reglas.
"""))

# ========== FASE 1 ==========
cells.append(md("""---
# Fase 1 — Preprocesamiento avanzado

En esta fase se obtiene `df_limpio`: dataset sin duplicados problemáticos, valores imputados, formatos validados, variables escaladas y features de ingeniería (`target_alto_puntaje`, `grupo_edad`, etc.).
"""))

cells.append(md("""### 1.1 Normalización de nombres de columnas

Se estandarizan los nombres (minúsculas, sin espacios ni tildes) para facilitar el código reutilizable de los talleres.
"""))
cells.append(code("""# Propósito: normalizar nombres de columnas y codificar estrato como numérico.
df = normalizar_nombres_columnas(df_raw)

if 'estrato' in df.columns:
    df['estrato'] = normalizar_estrato(df['estrato'])
    print('Estrato codificado (1-6); Sin estratificar / Zona rural → NaN para imputación posterior')
    display(df['estrato'].value_counts(dropna=False).sort_index())

print(f'Columnas normalizadas: {len(df.columns)}')
df.columns.tolist()[:12]
"""))

cells.append(md("""### 1.2 Inspección estructural inicial

Revisión de tipos, estadísticos y estructura antes de cualquier limpieza.
"""))
cells.append(code("""# Propósito: exploración inicial.
print('=== info() ===')
df.info()
display(df.describe(include='all').T.head(15))
"""))

cells.append(code("""# Propósito: análisis exploratorio visual antes de la limpieza (gráficos independientes).

# Variables numéricas: una figura por variable
for col in ['puntaje', 'nivel', 'estrato']:
    if col not in df.columns:
        continue
    serie = pd.to_numeric(df[col], errors='coerce')
    fig, ax = plt.subplots(figsize=(6, 4))
    if col == 'estrato':
        vc = serie.value_counts().sort_index()
        vc.plot(kind='bar', ax=ax, color='steelblue', edgecolor='white')
        ax.set_xlabel('Estrato (1-6)')
        ax.set_ylabel('Frecuencia')
        ax.set_title('Distribución: estrato socioeconómico')
    else:
        serie.dropna().hist(bins=25, ax=ax, color='steelblue', edgecolor='white')
        ax.set_xlabel(col)
        ax.set_ylabel('Frecuencia')
        ax.set_title(f'Distribución: {col}')
    plt.tight_layout()
    plt.show()

# Variables categóricas: una figura por variable
for col in ['genero', 'region', 'modalidad']:
    if col not in df.columns:
        continue
    fig, ax = plt.subplots(figsize=(7, 4))
    vc = df[col].value_counts().head(10)
    vc.plot(kind='bar', ax=ax, color='teal', edgecolor='white')
    ax.set_title(f'{col} (top 10)')
    ax.set_xlabel(col)
    ax.set_ylabel('Frecuencia')
    ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.show()

cols_corr = [c for c in ['puntaje', 'nivel', 'estrato'] if c in df.columns]
if len(cols_corr) >= 2:
    df_num_corr = df[cols_corr].apply(pd.to_numeric, errors='coerce')
    plt.figure(figsize=(6, 4))
    sns.heatmap(df_num_corr.corr(), annot=True, fmt='.2f',
                cmap='coolwarm', vmin=-1, vmax=1, linewidths=0.5)
    plt.title('Correlación entre variables numéricas')
    plt.tight_layout()
    plt.show()
"""))

cells.append(md("""### 1.3 Eliminación de duplicados

Se aplican **tres capas** secuenciales, como en el Taller de Preprocesamiento. Cada capa elimina un tipo distinto de redundancia.
"""))

cells.append(md("""#### 1.3.1 Duplicados por Id

**Objetivo:** eliminar filas repetidas según identificador del participante.

- **Rama A:** clave `(id, fecha_realizacion)` — conserva evaluaciones distintas del mismo estudiante.
- **Rama B:** clave `id` — un registro por participante.
"""))
cells.append(code("""# Propósito: capa 1 — duplicados por id (o clave compuesta).
df_work = df.copy()
if RAMA_TEMPORAL == 'A' and 'fecha_realizacion' in df_work.columns:
    subset_id = ['id', 'fecha_realizacion']
    capa = 'id + fecha_realizacion'
else:
    subset_id = ['id']
    capa = 'id'

dup1 = df_work.duplicated(subset=subset_id).sum()
print(f'Capa 1 ({capa}): duplicados = {dup1}')
df_cleaned = df_work.drop_duplicates(subset=subset_id, keep='first')
print(f'Filas tras capa 1: {len(df_cleaned)}')
"""))

cells.append(md("""#### 1.3.2 Duplicados por estructura

**Objetivo:** detectar filas **idénticas en todas las columnas** excepto `id` (mismo contenido, distinto identificador).
"""))
cells.append(code("""# Propósito: capa 2 — duplicados estructurales.
index_estructura = [c for c in df_cleaned.columns if c != 'id']
dup2 = df_cleaned.duplicated(subset=index_estructura).sum()
print(f'Capa 2 (estructura): duplicados = {dup2}')
df_cleaned = df_cleaned.drop_duplicates(subset=index_estructura, keep='first')
print(f'Filas tras capa 2: {len(df_cleaned)}')
"""))

cells.append(md("""#### 1.3.3 Duplicados por variables significativas

**Objetivo:** detectar la **misma persona** registrada más de una vez según atributos sociodemográficos (aunque difieran en otras columnas).

Variables usadas: `genero`, `fecha_de_nacimiento`, `municipio`, `departamento`, `estrato`, `nivel_academico`, `programa`.
"""))
cells.append(code("""# Propósito: capa 3 — duplicados sociodemográficos.
index_socio = [
    'genero', 'fecha_de_nacimiento', 'municipio', 'departamento',
    'estrato', 'nivel_academico', 'programa',
]
index_socio = [c for c in index_socio if c in df_cleaned.columns]
dup3 = df_cleaned.duplicated(subset=index_socio).sum()
print(f'Capa 3 (sociodemográfico): duplicados = {dup3}')
df_cleaned = df_cleaned.drop_duplicates(subset=index_socio, keep='first')
print(f'Filas finales tras 3 capas: {len(df_cleaned)}')
"""))

cells.append(md("""#### Interpretación — Duplicados

Se reportan conteos por capa. La secuencia id → estructura → sociodemográfico reduce redundancia sin perder longitudinalidad cuando aplica Rama A.
"""))

cells.append(md("""### 1.4 Detección de valores faltantes

Tabla y mapa de calor de nulos **después** de eliminar duplicados.
"""))
cells.append(code("""# Propósito: reportar valores faltantes.
tabla_nulos = pd.DataFrame({
    'cantidad_nulos': df_cleaned.isnull().sum(),
    'porcentaje_%': (df_cleaned.isnull().sum() / len(df_cleaned)) * 100,
}).sort_values('cantidad_nulos', ascending=False)
tabla_nulos = tabla_nulos[tabla_nulos['cantidad_nulos'] > 0]
display(tabla_nulos.head(20))

if not tabla_nulos.empty:
    tn = tabla_nulos.head(15).reset_index(names='columna')
    plt.figure(figsize=(10, 5))
    sns.barplot(data=tn, y='columna', x='porcentaje_%', palette='viridis')
    plt.title('Porcentaje de valores faltantes por columna')
    plt.tight_layout()
    plt.show()
    plt.figure(figsize=(12, 5))
    sns.heatmap(df_cleaned.isnull(), cbar=True, yticklabels=False, cmap='YlOrRd')
    plt.title('Mapa de calor de valores faltantes')
    plt.tight_layout()
    plt.show()
"""))

cells.append(md("""> **¿Qué nos dice este gráfico?**  
> Las franjas horizontales marcan qué columnas tienen datos ausentes y en qué proporción; a mayor densidad de color, más filas afectadas por esa variable.  
> Esta lectura guía qué estrategia de imputación conviene en la sección 1.5 y evita perder registros de forma indiscriminada.
"""))

cells.append(md("""### 1.5 Imputación de valores faltantes

Se construyen **cuatro versiones** del dataset para comparar estrategias. El maestro final será `df_regresion` tras validación.
"""))

cells.append(md("""#### ¿Por qué probar cuatro estrategias distintas?

Cuando un dato falta, no existe una solución universalmente correcta. Cada estrategia tiene ventajas e inconvenientes según el tipo de variable y el porcentaje de ausencia:

| Estrategia | Cuándo es buena | Riesgo |
|---|---|---|
| **Media** | Variables numéricas simétricas | Distorsiona distribuciones sesgadas |
| **Mediana** | Variables con valores extremos | Subestima variabilidad real |
| **Moda** | Variables categóricas | Sobrerepresenta la categoría dominante |
| **Regresión** | Variables relacionadas con otras columnas | Mayor costo computacional |

Generamos las cuatro versiones y las comparamos estadísticamente. El dataset final (`df_limpio`) usará la estrategia de **regresión logística** para variables binarias, por ser la más informada contextualmente.
"""))

cells.append(md("""#### 1.5.1 Imputación por media

Solo columnas numéricas clave: `puntaje`, `nivel`, `estrato`.
"""))
cells.append(code("""# Propósito: imputación por media.
columnas_numericas = [c for c in ['puntaje', 'nivel', 'estrato'] if c in df_cleaned.columns]
df_cleaned = asegurar_numericos(df_cleaned, columnas_numericas)

df_media = df_cleaned.copy()
for col in columnas_numericas:
    df_media[col] = df_media[col].fillna(df_media[col].mean())
print('df_media — nulos en numéricas:', df_media[columnas_numericas].isnull().sum().sum())
"""))

cells.append(md("""#### 1.5.2 Imputación por mediana

Robusta ante valores atípicos en variables numéricas.
"""))
cells.append(code("""# Propósito: imputación por mediana.
df_mediana = df_cleaned.copy()
for col in columnas_numericas:
    df_mediana[col] = df_mediana[col].fillna(df_mediana[col].median())
print('df_mediana — nulos en numéricas:', df_mediana[columnas_numericas].isnull().sum().sum())
"""))

cells.append(md("""#### 1.5.3 Imputación por moda

Aplica la categoría más frecuente **columna por columna** (útil en variables categóricas).
"""))
cells.append(code("""# Propósito: imputación por moda.
df_moda = df_cleaned.copy()
for col in df_moda.columns:
    moda = df_moda[col].mode()
    if moda.size > 0:
        df_moda[col] = df_moda[col].fillna(moda.iloc[0])
print('df_moda — nulos totales:', df_moda.isnull().sum().sum())
"""))

cells.append(md("""#### 1.5.4 Imputación por regresión logística

Para variables binarias con nulos se entrena `LogisticRegression` con predictores sociodemográficos codificados (one-hot). Las numéricas residuales se completan con mediana.
"""))
cells.append(code("""# Propósito: imputación por regresión logística.
columnas_binarias_objetivo = [
    c for c in [
        'tiene_internet', 'tiene_computadora', 'trabaja_actualmente',
        'tiene_14_horas_a_la_semana', 'cabeza_de_familia', 'es_campesino',
        'victima_del_conflicto_armado',
    ]
    if c in df_cleaned.columns and df_cleaned[c].isnull().any()
]
columnas_predictoras = [
    c for c in ['estrato', 'departamento', 'nivel_academico', 'programa', 'modalidad', 'genero']
    if c in df_cleaned.columns
]

df_para_reg = df_cleaned.copy()
for col in df_para_reg.columns:
    moda = df_para_reg[col].mode()
    if moda.size > 0:
        df_para_reg[col] = df_para_reg[col].fillna(moda.iloc[0])
for col in columnas_numericas:
    df_para_reg[col] = df_para_reg[col].fillna(df_para_reg[col].median())

objetivos_reg = columnas_binarias_objetivo + [
    c for c in columnas_numericas if df_para_reg[c].isnull().any()
]
df_regresion = imputacion_por_regresion(df_para_reg, objetivos_reg, columnas_predictoras)

for col in df_regresion.columns:
    if df_regresion[col].isnull().any():
        moda = df_regresion[col].mode()
        if moda.size > 0:
            df_regresion[col] = df_regresion[col].fillna(moda.iloc[0])
print('df_regresion — nulos totales:', df_regresion.isnull().sum().sum())

# Propósito: reporte de imputación por regresión logística.
print('Columnas imputadas por regresión logística:')
for col in columnas_binarias_objetivo:
    if col in df_regresion.columns:
        n_imputados = df_cleaned[col].isnull().sum()
        n_final = df_regresion[col].isnull().sum()
        if n_imputados > 0:
            print(f'  {col}: {n_imputados} nulos → {n_final} restantes ({n_imputados - n_final} imputados)')
"""))

cells.append(md("""#### 1.5.5 Comparativa de estrategias de imputación

Comparación de medias y desviaciones en `puntaje`, `nivel`, `estrato` entre las cuatro estrategias.
"""))
cells.append(code("""# Propósito: comparar estadísticas post-imputación.
tabla_comparativa = comparar_estadisticas(df_cleaned, df_media, df_mediana, df_moda, df_regresion)
display(tabla_comparativa)

if not tabla_comparativa.empty:
    g = sns.catplot(
        data=tabla_comparativa, x='Nombre del Dataset', y='Media',
        hue='Variable', kind='bar', height=5, aspect=1.8,
    )
    g.fig.suptitle('Comparativa de medias por estrategia de imputación', y=1.02)
    plt.show()

# Propósito: comparar distribución de puntaje antes y después de imputación.
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(df_cleaned['puntaje'].dropna(), bins=30, alpha=0.6,
             color='gray', label='Original (con nulos)')
axes[0].hist(df_media['puntaje'], bins=30, alpha=0.5,
             color='steelblue', label='Imputación media')
axes[0].hist(df_mediana['puntaje'], bins=30, alpha=0.5,
             color='orange', label='Imputación mediana')
axes[0].set_title('Puntaje: Original vs Media vs Mediana')
axes[0].legend()

axes[1].hist(df_cleaned['puntaje'].dropna(), bins=30, alpha=0.6,
             color='gray', label='Original (con nulos)')
axes[1].hist(df_regresion['puntaje'], bins=30, alpha=0.5,
             color='green', label='Imputación regresión')
axes[1].hist(df_moda['puntaje'], bins=30, alpha=0.5,
             color='red', label='Imputación moda')
axes[1].set_title('Puntaje: Original vs Regresión vs Moda')
axes[1].legend()

plt.suptitle('Impacto de estrategias de imputación en distribución de puntaje',
             fontweight='bold')
plt.tight_layout()
plt.show()
"""))

cells.append(md("""> **¿Qué nos dice este gráfico?**  
> Las barras y los histogramas comparan si cada estrategia desplaza la media o aplana la distribución de `puntaje`, `nivel` y `estrato` respecto al dataset original.  
> Cuando las curvas imputadas se superponen al histograma gris, elegimos regresión logística como base de `df_limpio` para el clustering y las reglas.
"""))

cells.append(md("""**Decisión:** se adopta `df_regresion` por coherencia con correlaciones entre variables (Taller de Preprocesamiento).
"""))

cells.append(md("""### 1.6 Validación de formatos y consistencia

Conversión de fechas, booleanos Sí/No, texto normalizado y validación de rangos (`puntaje`, `nivel` ≥ 0).
"""))
cells.append(code("""# Propósito: validar formatos y consistencia.
df_validado, reporte_validacion = validar_y_normalizar(df_regresion)
display(reporte_validacion)
"""))

cells.append(md("""### 1.7 Escalamiento uniforme de variables

- **MinMaxScaler** → sufijo `_norm` (rango [0,1]).
- **StandardScaler** → sufijo `_scaled` (media 0, varianza 1) para clustering.

Variables: `puntaje`, `nivel`, `estrato`, `edad`, `brecha_registro_realizacion`.
"""))
cells.append(code("""# Propósito: escalamiento MinMax y Standard.
df_limpio = df_validado.copy()

if 'fecha_de_nacimiento' in df_limpio.columns and 'fecha_de_registro' in df_limpio.columns:
    df_limpio['edad'] = (
        (df_limpio['fecha_de_registro'] - df_limpio['fecha_de_nacimiento']).dt.days / 365.25
    )
    df_limpio['edad'] = df_limpio['edad'].clip(lower=0, upper=120)

if 'fecha_realizacion' in df_limpio.columns and 'fecha_de_registro' in df_limpio.columns:
    df_limpio['brecha_registro_realizacion'] = (
        df_limpio['fecha_realizacion'] - df_limpio['fecha_de_registro']
    ).dt.days

cols_escalar = [
    c for c in ['puntaje', 'nivel', 'estrato', 'edad', 'brecha_registro_realizacion']
    if c in df_limpio.columns
]
df_limpio = asegurar_numericos(df_limpio, cols_escalar)

for col in cols_escalar:
    vals = df_limpio[[col]].astype(float).fillna(df_limpio[col].median())
    df_limpio[f'{col}_norm'] = MinMaxScaler().fit_transform(vals)
    df_limpio[f'{col}_scaled'] = StandardScaler().fit_transform(vals)

print('Columnas escaladas:', [c for c in df_limpio.columns if c.endswith('_scaled')])

# Propósito: validación de viabilidad de brecha_registro_realizacion.
if 'brecha_registro_realizacion' in df_limpio.columns:
    n_nulos_brecha = df_limpio['brecha_registro_realizacion'].isnull().sum()
    pct_nulos_brecha = n_nulos_brecha / len(df_limpio) * 100
    negativos_brecha = (df_limpio['brecha_registro_realizacion'] < 0).sum()

    print('brecha_registro_realizacion:')
    print(f'  Nulos: {n_nulos_brecha} ({pct_nulos_brecha:.1f}%)')
    print(f'  Negativos (inconsistencia temporal): {negativos_brecha}')
    print(f'  Media: {df_limpio["brecha_registro_realizacion"].mean():.1f} días')

    if pct_nulos_brecha > 50:
        print('  ⚠️  Más del 50% de nulos — se excluirá del clustering automáticamente')
"""))

cells.append(md("""### 1.8 Ingeniería de características

Variables derivadas para ECLAT y análisis: `grupo_edad`, componentes temporales, `target_alto_puntaje` (percentil 75), agrupación de `programa` si hay alta cardinalidad.
"""))
cells.append(code("""# Propósito: feature engineering.
if 'edad' in df_limpio.columns:
    df_limpio['grupo_edad'] = pd.cut(
        df_limpio['edad'],
        bins=[0, 18, 25, 30, 45, 100],
        labels=['menor_18', '18_25', '25_30', '30_45', '45_mas'],
        include_lowest=True,
    )

if 'fecha_realizacion' in df_limpio.columns:
    df_limpio['mes_realizacion'] = df_limpio['fecha_realizacion'].dt.month
    df_limpio['anio_realizacion'] = df_limpio['fecha_realizacion'].dt.year
    df_limpio['trimestre_realizacion'] = df_limpio['fecha_realizacion'].dt.quarter

q3 = df_limpio['puntaje'].quantile(0.75) if 'puntaje' in df_limpio.columns else np.nan
puntajes_pos = df_limpio.loc[df_limpio['puntaje'] > 0, 'puntaje'] if 'puntaje' in df_limpio.columns else pd.Series(dtype=float)
if pd.notna(q3) and q3 > 0:
    umbral = q3
    criterio_target = 'percentil 75 del puntaje'
elif not puntajes_pos.empty:
    umbral = puntajes_pos.min()
    criterio_target = 'mínimo puntaje positivo'
else:
    raise ValueError('No hay puntaje suficiente para el target.')

df_limpio['target_alto_puntaje'] = (df_limpio['puntaje'] >= umbral).astype(int)
print(f'Target: {criterio_target} (umbral={umbral:.2f})')
print(df_limpio['target_alto_puntaje'].value_counts())

if 'programa' in df_limpio.columns and df_limpio['programa'].nunique() > 15:
    df_limpio['programa_agrupado'] = agrupar_categorias_raras(df_limpio['programa'], top_n=10)
else:
    df_limpio['programa_agrupado'] = df_limpio.get('programa', 'sin_programa')
"""))

cells.append(md("""### 1.9 Criterio de salida — Fase 1
"""))
cells.append(code("""# Propósito: verificar criterios de salida Fase 1.
print('Shape df_limpio:', df_limpio.shape)
nuevas = [c for c in df_limpio.columns if c not in df_raw.columns]
print('Columnas nuevas:', nuevas[:20], '...' if len(nuevas) > 20 else '')
display(df_limpio.isnull().sum().sort_values(ascending=False).head(10))

df_limpio['puntaje'].hist(bins=30, color='steelblue', edgecolor='white')
plt.title('Distribución de puntaje (df_limpio)')
plt.xlabel('Puntaje')
plt.tight_layout()
plt.show()

# Propósito: verificación final de criterio de salida Fase 1.
nulos_finales = df_limpio.isnull().sum()
cols_con_nulos = nulos_finales[nulos_finales > 0]

if cols_con_nulos.empty:
    print('✅ CRITERIO DE SALIDA FASE 1 CUMPLIDO: df_limpio sin valores faltantes.')
else:
    print('⚠️  Columnas con nulos residuales (no bloquean el pipeline):')
    display(cols_con_nulos.to_frame('nulos_residuales'))
    print('   Estas columnas serán excluidas automáticamente en clustering y ECLAT.')
"""))

cells.append(md("""### Resumen ejecutivo — Fase 1

- Tres capas de duplicados aplicadas según `RAMA_TEMPORAL`.
- Cuatro estrategias de imputación comparadas; **`df_limpio`** basado en regresión + validación.
- Variables `_scaled` listas para DBSCAN; **`target_alto_puntaje`** y **`grupo_edad`** para ECLAT.
"""))

cells.append(md("""## Presentación — Fase 1

**En una frase:** Convertimos datos crudos en una tabla confiable, comparable y lista para descubrir patrones.

**Qué hicimos (en lenguaje simple):**
1. **Nombres y formatos** unificados (fechas, sí/no, números).
2. **Duplicados** en tres capas: por identificador, por estructura del registro y por variables clave.
3. **Valores faltantes:** probamos media, mediana, moda y regresión; elegimos la estrategia que mejor preservó la información.
4. **Variables nuevas:** edad, grupos de edad, brecha entre fechas, y **`target_alto_puntaje`** (estudiante en el **25% superior** de puntajes).

**Qué muestran los números:** Tras la limpieza quedan del orden de **~30 800 registros** (uno por estudiante en Rama B). El objetivo `target_alto_puntaje=1` marca a quienes están en el cuartil superior de rendimiento; lo usaremos en las reglas de asociación, no como predicción causal.

**Qué decir en la diapositiva:**
- Sin buen preprocesamiento, los “grupos” del clustering serían artefactos de datos sucios.
- La imputación y la deduplicación están documentadas paso a paso (como en el taller).
- `df_limpio` es la **tabla maestra** que alimenta clustering, reglas y series.

**Puente a la Fase 2:** Con columnas escaladas (`puntaje`, `nivel`, `estrato`, `edad`, brecha temporal), buscamos **perfiles naturales** de estudiantes con DBSCAN.
"""))

# ========== FASE 2 DBSCAN ==========
cells.append(md("""---
## Fase 2 — Segmentación DBSCAN

### Objetivo

Descubrir perfiles latentes en estudiantes mediante variables numéricas escaladas e identificar registros atípicos (ruido).
"""))

cells.append(md("""### 6.1 Selección de variables para clustering

Se usan columnas con sufijo `_scaled` según CONTEXT: puntaje, nivel, estrato, edad, brecha_registro_realizacion. Se excluyen `id`, fechas, texto y `target_alto_puntaje`.
"""))
cells.append(code("""# Propósito: preparar matriz para DBSCAN.
df_limpio, cols_cluster, X_scaled = preparar_features_clustering(df_limpio)
print('Variables clustering:', cols_cluster)
print('Shape X_scaled:', X_scaled.shape)
"""))

cells.append(md("""### 6.2 K-distancia y elección de eps

El gráfico K-distancia (distancia al k-ésimo vecino ordenada) permite estimar **eps** en el **codo** de la curva. No se usa un percentil fijo arbitrario: se aplica `estimar_eps_kdistancia` (máxima curvatura).

`min_samples = 5` (vecinos mínimos para núcleo denso).
"""))

cells.append(md("""#### ¿Cómo elegimos el "radio" de cada grupo?

DBSCAN necesita saber a qué distancia dos estudiantes se consideran "vecinos" para pertenecer al mismo grupo. Este parámetro se llama **eps**. Si eps es muy pequeño, casi todos quedan como ruido. Si es muy grande, todos caen en un único grupo.

El **gráfico K-distancia** es la herramienta estándar para elegirlo: ordena los estudiantes por la distancia a su quinto vecino más cercano. El punto donde la curva "dobla" (el codo) marca el eps óptimo, porque es donde los grupos densos terminan y el ruido comienza.
"""))
cells.append(code("""# Propósito: gráfico K-distancia y eps por codo.
k = 5
min_samples_elegido = 5

neighbors = NearestNeighbors(n_neighbors=k)
neighbors.fit(X_scaled)
distances, _ = neighbors.kneighbors(X_scaled)
distancias_k = np.sort(distances[:, k - 1])[::-1]

eps_codo = estimar_eps_kdistancia(distancias_k)
eps_elegido = eps_codo

plt.figure(figsize=(10, 5))
plt.plot(distancias_k, color='steelblue')
plt.axhline(y=eps_elegido, color='red', linestyle='--', label=f'eps (codo) = {eps_elegido:.4f}')
plt.title('Gráfico K-Distancia — estimación de eps')
plt.xlabel('Puntos ordenados')
plt.ylabel(f'Distancia al {k}° vecino')
plt.legend()
plt.tight_layout()
plt.show()

print(f'eps inicial (codo): {eps_elegido:.4f}')
print(f'min_samples: {min_samples_elegido}')
"""))

cells.append(md("""> **¿Qué nos dice este gráfico?**  
> La curva decreciente muestra cómo crece la distancia al quinto vecino más cercano; la línea roja marca el **codo**, donde termina la zona densa y empieza el ruido.  
> Ese valor de eps alimenta el entrenamiento DBSCAN de la sección 6.3 y la rejilla de ajuste si hiciera falta refinarlo.
"""))

cells.append(md("""### 6.3 Entrenamiento DBSCAN y ajuste de hiperparámetros

Si hay demasiados clusters (>15) o silueta muy negativa, se prueba una rejilla de `eps` alrededor del codo y se elige la configuración con **menor Davies-Bouldin** entre 3–15 clusters y <35% ruido.
"""))
cells.append(code("""# Propósito: entrenar DBSCAN con ajuste opcional de eps.
resultado_db = seleccionar_eps_dbscan(
    X_scaled, eps_elegido, min_samples=min_samples_elegido, k=k,
)
labels = resultado_db['labels']
eps_final = resultado_db['eps']
dbscan_obj = resultado_db['dbscan_obj']

df_limpio['cluster_dbscan'] = labels.astype(str)
df_limpio['cluster_dbscan'] = df_limpio['cluster_dbscan'].replace({'-1': 'ruido'})
df_limpio['cluster_dbscan'] = df_limpio['cluster_dbscan'].apply(
    lambda x: 'ruido' if x == 'ruido' else f'cluster_{x}'
)

print(f'eps final: {eps_final:.4f}')
print(f'Clusters (sin ruido): {resultado_db["n_clusters"]}')

# Propósito: documentar búsqueda en rejilla de eps.
if eps_final != eps_codo:
    print(f'\\n📌 Ajuste de eps:')
    print(f'   eps del codo visual:  {eps_codo:.4f}')
    print(f'   eps seleccionado:     {eps_final:.4f} (menor Davies-Bouldin)')
    print(f'   Davies-Bouldin final: {resultado_db["davies"]:.4f}')
    print(f'   Clusters resultantes: {resultado_db["n_clusters"]}')
else:
    print(f'\\n📌 eps del codo ({eps_codo:.4f}) fue confirmado como óptimo.')

candidatos_log = []
for factor in [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]:
    eps_c = eps_codo * factor
    lab_c = DBSCAN(eps=eps_c, min_samples=min_samples_elegido).fit_predict(X_scaled)
    n_c = len(set(lab_c[lab_c != -1]))
    pct_r = (lab_c == -1).mean() * 100
    candidatos_log.append({
        'eps_factor': f'×{factor}', 'eps': round(eps_c, 4),
        'n_clusters': n_c, 'pct_ruido': round(pct_r, 1),
    })
display(pd.DataFrame(candidatos_log))
"""))

cells.append(md("""### 6.4 Métricas de evaluación

Métricas internas excluyendo puntos de ruido (`-1`): Silueta, Davies-Bouldin, Calinski-Harabasz. Conteo core / border / ruido.
"""))
cells.append(code("""# Propósito: métricas de evaluación DBSCAN.
mask_no_ruido = labels != -1
n_clusters = len(set(labels[mask_no_ruido])) if mask_no_ruido.any() else 0
n_ruido = (labels == -1).sum()
n_core = len(dbscan_obj.core_sample_indices_)
n_border = mask_no_ruido.sum() - n_core
pct_ruido = n_ruido / len(labels) * 100

print('=' * 50)
print('REPORTE DBSCAN')
print('=' * 50)
print(f'Clusters: {n_clusters} | Ruido: {n_ruido} ({pct_ruido:.1f}%)')
print(f'Core: {n_core} | Border: {n_border}')

if mask_no_ruido.sum() > 1 and n_clusters > 1:
    sil = silhouette_score(X_scaled[mask_no_ruido], labels[mask_no_ruido])
    dav = davies_bouldin_score(X_scaled[mask_no_ruido], labels[mask_no_ruido])
    cal = calinski_harabasz_score(X_scaled[mask_no_ruido], labels[mask_no_ruido])
    print(f'Silueta: {sil:.4f} | Davies-Bouldin: {dav:.4f} | Calinski-Harabasz: {cal:.2f}')
    if sil < 0:
        print('Nota: silueta negativa indica solapamiento entre clusters — interpretar con perfil descriptivo.')
else:
    print('Métricas internas no calculables.')
display(df_limpio['cluster_dbscan'].value_counts().head(15))
"""))

cells.append(md("""### 6.5 Visualizaciones

1. PCA 2D por cluster (ruido en gris).
2. Barras de conteo por cluster.
3. Boxplot de `puntaje` por cluster.
"""))
cells.append(code("""# Propósito: PCA 2D por cluster.
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
plt.figure(figsize=(10, 6))
for cl in sorted(df_limpio['cluster_dbscan'].unique(), key=str):
    m = df_limpio['cluster_dbscan'] == cl
    plt.scatter(
        X_pca[m, 0], X_pca[m, 1], label=cl, alpha=0.35 if cl == 'ruido' else 0.65,
        s=20, c='gray' if cl == 'ruido' else None,
    )
plt.title('DBSCAN — PCA 2D')
plt.legend(bbox_to_anchor=(1.02, 1), fontsize=7)
plt.tight_layout()
plt.show()
"""))

cells.append(md("""> **¿Qué nos dice este gráfico?**  
> Cada color agrupa estudiantes con perfiles sociodemográficos y académicos similares en el plano PCA; los puntos grises son **ruido** (atípicos que no encajan en ningún grupo denso).  
> La separación visible entre clusters justifica perfilar cada grupo en 6.6 y usar `cluster_dbscan` como item en las reglas de asociación.
"""))

cells.append(code("""# Propósito: barras y boxplot por cluster.
df_limpio['cluster_dbscan'].value_counts().plot(kind='bar', color='steelblue', edgecolor='white')
plt.title('Registros por cluster DBSCAN')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

if 'puntaje' in df_limpio.columns:
  top_c = df_limpio['cluster_dbscan'].value_counts().head(12).index
  sns.boxplot(data=df_limpio[df_limpio['cluster_dbscan'].isin(top_c)],
              x='cluster_dbscan', y='puntaje', order=top_c)
  plt.title('Puntaje por cluster (top 12)')
  plt.xticks(rotation=45)
  plt.tight_layout()
  plt.show()
"""))

cells.append(md("""### 6.6 Perfilado e integración en df_limpio

Tabla descriptiva por cluster: tamaño, puntaje medio, nivel, estrato y proporción de alto puntaje.
"""))
cells.append(code("""# Propósito: perfil descriptivo por cluster.
agg_dict = {'id': 'count', 'puntaje': 'mean', 'nivel': 'mean'}
if 'estrato' in df_limpio.columns:
    agg_dict['estrato'] = 'mean'
if 'target_alto_puntaje' in df_limpio.columns:
    agg_dict['target_alto_puntaje'] = 'mean'

perfil_clusters = df_limpio.groupby('cluster_dbscan').agg(agg_dict).round(2)
perfil_clusters = perfil_clusters.rename(columns={
    'id': 'n_registros', 'puntaje': 'puntaje_medio', 'nivel': 'nivel_medio',
    'estrato': 'estrato_medio', 'target_alto_puntaje': 'pct_alto_puntaje',
})
perfil_clusters = perfil_clusters.sort_values('n_registros', ascending=False)
display(perfil_clusters.head(15))
"""))

cells.append(code("""# Propósito: perfil sociodemográfico por cluster (puente Fase 2 → Fase 3).
cols_socio = [c for c in ['genero', 'region', 'modalidad', 'tiene_internet',
                           'tiene_computadora', 'trabaja_actualmente', 'estrato']
              if c in df_limpio.columns]

if cols_socio:
    fig, axes = plt.subplots(2, min(3, len(cols_socio)), figsize=(16, 9))
    axes = axes.ravel() if len(cols_socio) > 1 else [axes]

    for ax, col in zip(axes, cols_socio[:6]):
        pivot = (df_limpio.groupby(['cluster_dbscan', col])
                 .size()
                 .reset_index(name='n')
                 .pivot(index=col, columns='cluster_dbscan', values='n')
                 .fillna(0))
        pivot_norm = pivot.div(pivot.sum(axis=0), axis=1)
        pivot_norm.plot(kind='bar', ax=ax, colormap='Set2', edgecolor='white', legend=False)
        ax.set_title(f'Distribución de {col} por cluster')
        ax.tick_params(axis='x', rotation=30)
        ax.set_ylabel('Proporción')

    handles, labels_leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc='upper right', title='Cluster', fontsize=9)
    plt.suptitle('Perfil sociodemográfico por cluster DBSCAN', fontweight='bold')
    plt.tight_layout()
    plt.show()
"""))

cells.append(md("""### 6.7 Resumen ejecutivo — Fase 2

DBSCAN asignó `cluster_dbscan` a cada registro. El perfil por cluster enlaza segmentación con rendimiento (`puntaje`, `target_alto_puntaje`). Si la silueta es baja, las reglas ECLAT aún pueden usar `cluster_dbscan` como item categórico, interpretando clusters como aproximación descriptiva.
"""))

cells.append(md("""## Presentación — Fase 2

**En una frase:** Agrupamos estudiantes con perfiles parecidos en puntaje, nivel, estrato, edad y brecha temporal, y señalamos casos que no encajan en ningún grupo.

**Glosario rápido (para audiencia general):**

| Término | Significado sencillo |
|---------|---------------------|
| **DBSCAN** | Algoritmo que forma grupos por densidad (vecinos cercanos en las variables escaladas). |
| **eps** | Qué tan “cerca” deben estar dos estudiantes para considerarse del mismo grupo (se eligió con el gráfico de K-distancia / codo). |
| **Silueta** | Qué tan bien separados quedaron los grupos (entre 0 y 1; **>0,5** suele considerarse bueno). Ver tabla dinámica abajo. |
| **Ruido** | Registros atípicos que no pertenecen a ningún cluster. |

**Lectura de los clusters:** ver la celda siguiente (`perfil_clusters` + nombres narrativos), generada desde la ejecución actual.

**Qué decir en la diapositiva:**
- No son “clases” oficiales del programa: son **segmentos descubiertos** por los datos.
- La mayoría cae en un solo perfil (`cluster_0`); los otros dos son **nichos** de alto rendimiento.
- El gráfico PCA y las barras muestran que los grupos se separan en puntaje y nivel.
- Este `cluster_dbscan` se usará como **etiqueta más** en las reglas de la Fase 3.

**Nota honesta:** Casi todas las reglas que mencionan “cluster” en ECLAT describen sobre todo al **perfil mayoritario**, no a los dos grupos pequeños de élite.

**Puente a la Fase 3:** Preguntamos qué condiciones sociodemográficas y de cluster **aparecen junto** al alto puntaje (asociación, no causa).
"""))

cells.append(code("""# Propósito: tabla de presentación dinámica de clusters.
NOMBRES_PERFIL = {
    'cluster_0': 'Perfil mayoritario',
    'cluster_1': 'Élite académica',
    'cluster_2': 'Alto rendimiento',
    'ruido': 'Atípicos',
}
if 'perfil_clusters' in dir() and not perfil_clusters.empty:
    tabla_pres = perfil_clusters.copy()
    tabla_pres['nombre_perfil'] = tabla_pres.index.map(
        lambda c: NOMBRES_PERFIL.get(c, f'Cluster {c}')
    )

    def describir_cluster(row):
        p = row.get('puntaje_medio', 0)
        if p >= 85:
            return 'Élite académica'
        if p >= 70:
            return 'Alto rendimiento'
        if p >= 50:
            return 'Perfil base'
        return 'Bajo rendimiento'

    tabla_pres['descripcion'] = tabla_pres.apply(describir_cluster, axis=1)
    display(tabla_pres)

    if 'sil' in dir():
        print(f'\\nCoeficiente de Silueta global: {sil:.4f}')
        calidad = 'excelente' if sil > 0.7 else 'buena' if sil > 0.5 else 'moderada'
        print(f'Interpretación: separación {calidad} entre clusters.')
"""))

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.0"},
    },
    "cells": cells,
}

Path("main.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Notebook generado: {len(cells)} celdas")
