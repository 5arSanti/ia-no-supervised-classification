"""Genera main.ipynb: Preprocesamiento + segmentación DBSCAN."""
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

cells.append(md("""# Segmentación de estudiantes — Preprocesamiento + DBSCAN

**Dataset:** `dataset.xlsx` — datos sociodemográficos y académicos de estudiantes.

**Objetivo:** limpiar los datos y descubrir perfiles de estudiantes mediante clustering no supervisado (DBSCAN).
"""))

cells.append(code("""# ============================================================
# PASO 1: IMPORTAR LIBRERÍAS
# ============================================================

import warnings
warnings.filterwarnings('ignore')

import unicodedata
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

pd.set_option('display.max_columns', None)
sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['axes.titlesize'] = 15
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.labelsize'] = 12
print('Librerías cargadas correctamente.')
"""))

cells.append(code("""# ============================================================
# PASO 2: CARGAR Y EXPLORAR EL DATASET
# ============================================================

df_raw = pd.read_excel('dataset.xlsx')
print(f'Filas: {df_raw.shape[0]} | Columnas: {df_raw.shape[1]}')
print()
display(df_raw.head())

print('=== info() ===')
df_raw.info()

tabla_nulos_raw = df_raw.isnull().sum()
tabla_nulos_raw = tabla_nulos_raw[tabla_nulos_raw > 0].sort_values(ascending=False)
if tabla_nulos_raw.empty:
    print('Sin valores faltantes en el dataset crudo.')
else:
    print('Valores faltantes (crudo):')
    display(tabla_nulos_raw.to_frame('nulos'))

cols_corr = [c for c in df_raw.columns if any(
    k in str(c).lower() for k in ('puntaje', 'nivel', 'estrato')
)]
if len(cols_corr) >= 2:
    df_num_corr = df_raw[cols_corr].apply(pd.to_numeric, errors='coerce')
    plt.figure(figsize=(6, 4))
    sns.heatmap(df_num_corr.corr(), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1)
    plt.title('Correlación entre variables numéricas clave')
    plt.tight_layout()
    plt.show()
"""))

UTILS = Path(__file__).parent.joinpath("notebook_utils.py").read_text(encoding="utf-8")
cells.append(code(
    "# ============================================================\n"
    "# PASO 3: UTILIDADES\n"
    "# ============================================================\n\n"
    + UTILS
    + "\nprint('Utilidades definidas.')\n"
))

cells.append(code("""# ============================================================
# PASO 4: PREPROCESAMIENTO
# ============================================================
# Dataset transversal: un registro por estudiante (dedup por id).

# --- 4.1 Normalizar nombres y estrato ---
df = normalizar_nombres_columnas(df_raw)
if 'estrato' in df.columns:
    df['estrato'] = normalizar_estrato(df['estrato'])
    print('Estrato codificado (1-6).')
print(f'Columnas: {len(df.columns)}')

# --- 4.2 Eliminar duplicados (3 capas, clave id) ---
df_work = df.copy()
subset_id = ['id']

dup1 = df_work.duplicated(subset=subset_id).sum()
df_cleaned = df_work.drop_duplicates(subset=subset_id, keep='first')
print(f'Capa 1 (id): duplicados = {dup1} → filas = {len(df_cleaned)}')

index_estructura = [c for c in df_cleaned.columns if c != 'id']
dup2 = df_cleaned.duplicated(subset=index_estructura).sum()
df_cleaned = df_cleaned.drop_duplicates(subset=index_estructura, keep='first')
print(f'Capa 2 (estructura): duplicados = {dup2} → filas = {len(df_cleaned)}')

index_socio = [
    'genero', 'fecha_de_nacimiento', 'municipio', 'departamento',
    'estrato', 'nivel_academico', 'programa',
]
index_socio = [c for c in index_socio if c in df_cleaned.columns]
dup3 = df_cleaned.duplicated(subset=index_socio).sum()
df_cleaned = df_cleaned.drop_duplicates(subset=index_socio, keep='first')
print(f'Capa 3 (sociodemográfico): duplicados = {dup3} → filas = {len(df_cleaned)}')

# --- 4.3 Valores faltantes ---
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

# --- 4.4 Imputación (regresión logística / lineal) ---
columnas_numericas = [c for c in ['puntaje', 'nivel', 'estrato'] if c in df_cleaned.columns]
df_cleaned = asegurar_numericos(df_cleaned, columnas_numericas)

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
df_imputado = imputacion_por_regresion(df_para_reg, objetivos_reg, columnas_predictoras)

for col in df_imputado.columns:
    if df_imputado[col].isnull().any():
        moda = df_imputado[col].mode()
        if moda.size > 0:
            df_imputado[col] = df_imputado[col].fillna(moda.iloc[0])

print('Nulos tras imputación:', df_imputado.isnull().sum().sum())
for col in columnas_binarias_objetivo:
    if col in df_imputado.columns:
        n_antes = df_cleaned[col].isnull().sum()
        if n_antes > 0:
            n_despues = df_imputado[col].isnull().sum()
            print(f'  {col}: {n_antes} nulos → {n_despues} restantes')

# --- 4.5 Validar formatos ---
df_validado, reporte_validacion = validar_y_normalizar(df_imputado)
display(reporte_validacion)

# --- 4.6 Escalamiento y variables derivadas ---
df_limpio = df_validado.copy()

if 'fecha_de_nacimiento' in df_limpio.columns and 'fecha_de_registro' in df_limpio.columns:
    df_limpio['edad'] = (
        (df_limpio['fecha_de_registro'] - df_limpio['fecha_de_nacimiento']).dt.days / 365.25
    )
    df_limpio['edad'] = df_limpio['edad'].clip(lower=0, upper=120)

if 'edad' in df_limpio.columns:
    df_limpio['grupo_edad'] = pd.cut(
        df_limpio['edad'],
        bins=[0, 18, 25, 30, 45, 100],
        labels=['menor_18', '18_25', '25_30', '30_45', '45_mas'],
        include_lowest=True,
    )

cols_escalar = [c for c in ['puntaje', 'nivel', 'estrato', 'edad'] if c in df_limpio.columns]
df_limpio = asegurar_numericos(df_limpio, cols_escalar)

for col in cols_escalar:
    vals = df_limpio[[col]].astype(float).fillna(df_limpio[col].median())
    df_limpio[f'{col}_scaled'] = StandardScaler().fit_transform(vals)

print('Columnas escaladas:', [c for c in df_limpio.columns if c.endswith('_scaled')])
print('Shape df_limpio:', df_limpio.shape)

df_limpio['puntaje'].hist(bins=30, color='steelblue', edgecolor='white')
plt.title('Distribución de puntaje (df_limpio)')
plt.xlabel('Puntaje')
plt.tight_layout()
plt.show()

nulos_finales = df_limpio.isnull().sum()
cols_con_nulos = nulos_finales[nulos_finales > 0]
if cols_con_nulos.empty:
    print('✓ df_limpio listo para clustering.')
else:
    print('Columnas con nulos residuales (se excluyen del clustering si aplica):')
    display(cols_con_nulos.to_frame('nulos_residuales'))
"""))

cells.append(code("""# ============================================================
# PASO 5: PREPARAR VARIABLES PARA DBSCAN
# ============================================================

df_limpio, cols_cluster, X_scaled = preparar_features_clustering(df_limpio)
print('Variables clustering:', cols_cluster)
print('Shape X_scaled:', X_scaled.shape)
"""))

cells.append(code("""# ============================================================
# PASO 6: GRÁFICO K-DISTANCIA Y ELECCIÓN DE eps
# ============================================================
# DBSCAN agrupa por densidad: eps define qué tan cerca deben estar dos puntos.
# El codo de la curva K-distancia sugiere un eps razonable.

k = 5
min_samples_elegido = 5

neighbors = NearestNeighbors(n_neighbors=k)
neighbors.fit(X_scaled)
distances, _ = neighbors.kneighbors(X_scaled)
distancias_k = np.sort(distances[:, k - 1])[::-1]

eps_elegido = estimar_eps_kdistancia(distancias_k)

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

cells.append(code("""# ============================================================
# PASO 7: ENTRENAR DBSCAN Y EVALUAR
# ============================================================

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

if eps_final != eps_elegido:
    print(f'Ajuste de eps: codo={eps_elegido:.4f} → seleccionado={eps_final:.4f}')
    print(f'Davies-Bouldin: {resultado_db["davies"]:.4f}')
else:
    print(f'eps del codo confirmado como óptimo.')

candidatos_log = []
for factor in [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]:
    eps_c = eps_elegido * factor
    lab_c = DBSCAN(eps=eps_c, min_samples=min_samples_elegido).fit_predict(X_scaled)
    n_c = len(set(lab_c[lab_c != -1]))
    pct_r = (lab_c == -1).mean() * 100
    candidatos_log.append({
        'eps_factor': f'×{factor}', 'eps': round(eps_c, 4),
        'n_clusters': n_c, 'pct_ruido': round(pct_r, 1),
    })
display(pd.DataFrame(candidatos_log))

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

sil = None
if mask_no_ruido.sum() > 1 and n_clusters > 1:
    sil = silhouette_score(X_scaled[mask_no_ruido], labels[mask_no_ruido])
    dav = davies_bouldin_score(X_scaled[mask_no_ruido], labels[mask_no_ruido])
    cal = calinski_harabasz_score(X_scaled[mask_no_ruido], labels[mask_no_ruido])
    print(f'Silueta: {sil:.4f} | Davies-Bouldin: {dav:.4f} | Calinski-Harabasz: {cal:.2f}')
    if sil < 0:
        print('Nota: silueta negativa — interpretar con el perfil descriptivo.')
else:
    print('Métricas internas no calculables.')

display(df_limpio['cluster_dbscan'].value_counts().head(15))
"""))

cells.append(code("""# ============================================================
# PASO 8: VISUALIZAR E INTERPRETAR CLUSTERS
# ============================================================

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

df_limpio['cluster_dbscan'].value_counts().plot(kind='bar', color='steelblue', edgecolor='white')
plt.title('Registros por cluster DBSCAN')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

if 'puntaje' in df_limpio.columns:
    top_c = df_limpio['cluster_dbscan'].value_counts().head(12).index
    sns.boxplot(
        data=df_limpio[df_limpio['cluster_dbscan'].isin(top_c)],
        x='cluster_dbscan', y='puntaje', order=top_c,
    )
    plt.title('Puntaje por cluster (top 12)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

agg_dict = {'id': 'count', 'puntaje': 'mean', 'nivel': 'mean'}
if 'estrato' in df_limpio.columns:
    agg_dict['estrato'] = 'mean'

perfil_clusters = df_limpio.groupby('cluster_dbscan').agg(agg_dict).round(2)
perfil_clusters = perfil_clusters.rename(columns={
    'id': 'n_registros', 'puntaje': 'puntaje_medio', 'nivel': 'nivel_medio',
    'estrato': 'estrato_medio',
})
perfil_clusters = perfil_clusters.sort_values('n_registros', ascending=False)
display(perfil_clusters.head(15))

cols_socio = [
    c for c in ['genero', 'region', 'modalidad', 'tiene_internet',
                'tiene_computadora', 'trabaja_actualmente', 'estrato']
    if c in df_limpio.columns
]
if cols_socio:
    fig, axes = plt.subplots(2, min(3, len(cols_socio)), figsize=(16, 9))
    axes = axes.ravel() if len(cols_socio) > 1 else [axes]
    for ax, col in zip(axes, cols_socio[:6]):
        pivot = (
            df_limpio.groupby(['cluster_dbscan', col]).size()
            .reset_index(name='n')
            .pivot(index=col, columns='cluster_dbscan', values='n')
            .fillna(0)
        )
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

NOMBRES_PERFIL = {
    'cluster_0': 'Perfil mayoritario',
    'cluster_1': 'Élite académica',
    'cluster_2': 'Alto rendimiento',
    'ruido': 'Atípicos',
}

def describir_cluster(row):
    p = row.get('puntaje_medio', 0)
    if p >= 85:
        return 'Élite académica'
    if p >= 70:
        return 'Alto rendimiento'
    if p >= 50:
        return 'Perfil base'
    return 'Bajo rendimiento'

tabla_pres = perfil_clusters.copy()
tabla_pres['nombre_perfil'] = tabla_pres.index.map(
    lambda c: NOMBRES_PERFIL.get(c, f'Cluster {c}')
)
tabla_pres['descripcion'] = tabla_pres.apply(describir_cluster, axis=1)
display(tabla_pres)

if sil is not None:
    calidad = 'excelente' if sil > 0.7 else 'buena' if sil > 0.5 else 'moderada'
    print(f'Coeficiente de Silueta: {sil:.4f} — separación {calidad}.')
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
