# Propósito: funciones auxiliares del pipeline (celda de utilidades del notebook).

import re


def normalizar_estrato(serie):
    # Convierte etiquetas tipo "Estrato 1" a entero 1-6; categorías especiales → NaN.
    def _map_valor(valor):
        if pd.isna(valor):
            return np.nan
        texto = quitar_tildes_texto(str(valor).strip().lower())
        if texto.startswith('estrato'):
            match = re.search(r'(\d+)', texto)
            if match:
                return float(match.group(1))
        if texto in ('sin estratificar', 'zona rural', 'no estratificado', 'no aplica'):
            return np.nan
        numerico = pd.to_numeric(texto, errors='coerce')
        if pd.notna(numerico) and 1 <= numerico <= 6:
            return float(numerico)
        return np.nan

    return serie.map(_map_valor)


def asegurar_numericos(df, columnas):
    # Convierte columnas a tipo numérico para imputación y escalamiento.
    out = df.copy()
    for col in columnas:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors='coerce')
    return out


def normalizar_nombres_columnas(df):
    # Normaliza nombres de columnas a snake_case sin tildes ni signos.
    out = df.copy()
    out.columns = (
        out.columns.str.strip()
        .str.lower()
        .str.replace(' ', '_')
        .str.replace('¿', '')
        .str.replace('?', '')
    )
    for old, new in [('á', 'a'), ('é', 'e'), ('í', 'i'), ('ó', 'o'), ('ú', 'u'), ('ñ', 'n')]:
        out.columns = out.columns.str.replace(old, new)
    return out


def quitar_tildes_texto(valor):
    if pd.isna(valor) or not isinstance(valor, str):
        return valor
    nfkd = unicodedata.normalize('NFKD', valor)
    return ''.join(c for c in nfkd if not unicodedata.combining(c))


def agrupar_categorias_raras(serie, top_n=10, etiqueta='otro'):
    top = serie.value_counts().head(top_n).index
    return serie.where(serie.isin(top), etiqueta)


def imputacion_por_regresion(df_cleaned, columnas_objetivo, columnas_predictoras):
    from sklearn.linear_model import LinearRegression, LogisticRegression

    df_reg = df_cleaned.copy()
    columnas_booleanas = [
        'tiene_internet', 'tiene_computadora', 'trabaja_actualmente',
        'tiene_14_horas_a_la_semana', 'cabeza_de_familia', 'es_campesino',
        'victima_del_conflicto_armado',
    ]

    for columna_objetivo in columnas_objetivo:
        if columna_objetivo not in df_reg.columns:
            continue
        if df_reg[columna_objetivo].isnull().sum() == 0:
            continue

        preds = [c for c in columnas_predictoras if c in df_reg.columns and c != columna_objetivo]
        if not preds:
            continue

        cols_work = list(dict.fromkeys(preds + [columna_objetivo]))
        df_work = df_reg.loc[:, cols_work].copy()
        for c in preds:
            df_work[c] = df_work[c].astype(str)

        df_train = df_work[df_work[columna_objetivo].notna()].copy()
        df_missing = df_work[df_work[columna_objetivo].isna()].copy()
        if df_train.empty or df_missing.empty:
            continue

        X_train = pd.get_dummies(df_train[preds], drop_first=True)
        X_missing = pd.get_dummies(df_missing[preds], drop_first=True)
        X_missing = X_missing.reindex(columns=X_train.columns, fill_value=0)

        y_raw = df_train[columna_objetivo]
        if columna_objetivo in columnas_booleanas:
            y_train = (
                y_raw.astype(str).str.lower().str.strip()
                .str.replace('sí', 'si').str.replace('¿', '').str.replace('?', '')
                .map({'si': 1, 'no': 0, 'true': 1, 'false': 0, '1': 1, '0': 0})
            )
            mask = y_train.notna()
            X_train, y_train = X_train.loc[mask], y_train.loc[mask].astype(int)
            if len(y_train.unique()) < 2:
                continue
            modelo = LogisticRegression(max_iter=1000)
            modelo.fit(X_train, y_train)
            pred = modelo.predict(X_missing)
            df_reg.loc[df_missing.index, columna_objetivo] = pred
        else:
            y_train = pd.to_numeric(y_raw, errors='coerce')
            mask = y_train.notna()
            X_train, y_train = X_train.loc[mask], y_train.loc[mask]
            if X_train.empty:
                continue
            modelo = LinearRegression()
            modelo.fit(X_train, y_train)
            pred = modelo.predict(X_missing)
            df_reg.loc[df_missing.index, columna_objetivo] = pred

    return df_reg


def validar_y_normalizar(df):
    df_clean = df.copy()
    inconsistencias = {}

    columnas_fecha = ['fecha_de_nacimiento', 'fecha_de_registro', 'fecha_realizacion']
    for col in columnas_fecha:
        if col in df_clean.columns:
            df_clean[col] = pd.to_datetime(df_clean[col], errors='coerce')

    if 'fecha_realizacion' in df_clean.columns and 'fecha_de_registro' in df_clean.columns:
        mask = df_clean['fecha_realizacion'].notna() & df_clean['fecha_de_registro'].notna()
        inc = (df_clean.loc[mask, 'fecha_realizacion'] < df_clean.loc[mask, 'fecha_de_registro']).sum()
        inconsistencias['fecha_realizacion_menor_registro'] = int(inc)

    for col in ['id', 'puntaje', 'nivel']:
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
            invalidos = (df_clean[col] < 0).sum()
            inconsistencias[col] = int(invalidos)
            df_clean.loc[df_clean[col] < 0, col] = np.nan

    if 'estrato' in df_clean.columns:
        if df_clean['estrato'].dtype == object or df_clean['estrato'].dtype.name == 'string':
            df_clean['estrato'] = normalizar_estrato(df_clean['estrato'])
        else:
            df_clean['estrato'] = pd.to_numeric(df_clean['estrato'], errors='coerce')
        fuera_rango = ((df_clean['estrato'] < 1) | (df_clean['estrato'] > 6)).sum()
        inconsistencias['estrato'] = int(fuera_rango)
        df_clean.loc[(df_clean['estrato'] < 1) | (df_clean['estrato'] > 6), 'estrato'] = np.nan

    columnas_booleanas = [
        'cabeza_de_familia', 'es_campesino', 'victima_del_conflicto_armado',
        'tiene_computadora', 'tiene_internet', 'tiene_14_horas_a_la_semana', 'trabaja_actualmente',
    ]
    boolean_mapping = {
        'si': True, 'no': False, 'sí': True, '1': True, '0': False,
        'true': True, 'false': False,
    }

    for col in columnas_booleanas:
        if col not in df_clean.columns:
            continue
        temp = df_clean[col].astype(str).str.lower().str.strip()
        temp = temp.str.replace('sí', 'si').str.replace('¿', '').str.replace('?', '')
        mapped = temp.map(boolean_mapping)
        df_clean[col] = mapped.where(mapped.notna(), df_clean[col])
        invalidos = df_clean[col].notna() & ~df_clean[col].isin([True, False])
        inconsistencias[col] = int(invalidos.sum())

    columnas_texto = ['municipio', 'programa', 'empresa_donde_trabaja', 'departamento']
    for col in columnas_texto:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].astype(str).str.strip().str.lower()
            df_clean[col] = df_clean[col].apply(quitar_tildes_texto)

    reporte = pd.DataFrame({
        'Variable': list(inconsistencias.keys()),
        'Registros_Invalidos': list(inconsistencias.values()),
    }).sort_values('Registros_Invalidos', ascending=False)

    return df_clean, reporte


def estimar_eps_kdistancia(distancias_k):
    # Estima eps en el codo de la curva K-distancia (maxima curvatura por diferencias).
    d = np.sort(np.asarray(distancias_k, dtype=float))[::-1]
    if len(d) < 3:
        return float(np.median(d)) if len(d) else 0.5
    x = np.arange(len(d))
    dy = np.diff(d)
    d2y = np.diff(dy)
    if len(d2y) == 0:
        idx = int(len(d) * 0.9)
    else:
        idx = int(np.argmax(np.abs(d2y))) + 1
    idx = min(max(idx, 1), len(d) - 1)
    return float(d[idx])


def seleccionar_eps_dbscan(X_scaled, eps_base, min_samples=5, k=5):
    # Ajusta eps si hay demasiados clusters; elige menor Davies-Bouldin en rango razonable.
    from sklearn.cluster import DBSCAN
    from sklearn.metrics import davies_bouldin_score

    candidatos = sorted(set([
        eps_base * f for f in [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
    ] if eps_base > 0 else [0.3, 0.5, 0.7, 1.0]))
    mejor = {
        'eps': eps_base, 'labels': None, 'davies': np.inf,
        'n_clusters': 0, 'dbscan_obj': None,
    }

    for eps in candidatos:
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        labels = dbscan.fit_predict(X_scaled)
        mask = labels != -1
        n_cl = len(set(labels[mask])) if mask.any() else 0
        pct_ruido = (labels == -1).mean() * 100
        if n_cl < 2 or n_cl > 15 or pct_ruido > 35:
            continue
        davies = davies_bouldin_score(X_scaled[mask], labels[mask])
        if davies < mejor['davies']:
            mejor = {
                'eps': eps, 'labels': labels, 'davies': davies,
                'n_clusters': n_cl, 'dbscan_obj': dbscan,
            }

    if mejor['labels'] is None:
        dbscan = DBSCAN(eps=eps_base, min_samples=min_samples)
        labels = dbscan.fit_predict(X_scaled)
        mejor = {
            'eps': eps_base,
            'labels': labels,
            'davies': np.nan,
            'n_clusters': len(set(labels[labels != -1])),
            'dbscan_obj': dbscan,
        }
    return mejor


def preparar_features_clustering(df, columnas_base=None):
    # Prepara matriz escalada para DBSCAN con columnas CONTEXT.
    from sklearn.preprocessing import StandardScaler

    if columnas_base is None:
        columnas_base = ['puntaje', 'nivel', 'estrato', 'edad']
    df_num = asegurar_numericos(df, columnas_base)
    cols_scaled = []
    for col in columnas_base:
        if col not in df_num.columns:
            continue
        s = df_num[col].astype(float)
        if s.notna().sum() == 0:
            continue
        med = s.median()
        s = s.fillna(med)
        ss = StandardScaler()
        nombre = f'{col}_scaled'
        df_num[nombre] = ss.fit_transform(s.values.reshape(-1, 1)).ravel()
        cols_scaled.append(nombre)
    X = df_num[cols_scaled].astype(float).values
    return df_num, cols_scaled, X
