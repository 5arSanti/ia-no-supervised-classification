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


def comparar_estadisticas(df_original, df_media, df_mediana, df_moda, df_regresion):
    datasets = {
        'DF Original': df_original,
        'DF Media': df_media,
        'DF Mediana': df_mediana,
        'DF Moda': df_moda,
        'DF Regresion': df_regresion,
    }
    resultados = []
    for nombre, dataset in datasets.items():
        cols = [c for c in ['puntaje', 'nivel', 'estrato'] if c in dataset.columns]
        if not cols:
            continue
        resumen = pd.DataFrame({
            'Nombre del Dataset': nombre,
            'Variable': cols,
            'Media': [dataset[c].mean() for c in cols],
            'Mediana': [dataset[c].median() for c in cols],
            'Desv_Estandar': [dataset[c].std() for c in cols],
        })
        resultados.append(resumen)
    return pd.concat(resultados, ignore_index=True) if resultados else pd.DataFrame()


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


def build_transactions(product_binary_df):
    return [
        list(product_binary_df.columns[row.values == 1])
        for _, row in product_binary_df.iterrows()
    ]


def run_eclat(data, min_support, max_len, product_cols=None):
    if product_cols is None:
        product_cols = list(data.columns)
    product_cols = [c for c in product_cols if c in data.columns]
    data_products = data[product_cols].fillna(0).astype(int)
    transactions = build_transactions(data_products)
    n = len(transactions)
    if n == 0:
        return pd.DataFrame(columns=['itemset', 'support']), {}, data_products

    tid_lists = {}
    for tid, trans in enumerate(transactions):
        for item in trans:
            tid_lists.setdefault(item, set()).add(tid)

    support_cache = {}
    frequent_itemsets = []
    items = sorted(tid_lists.keys())

    for size in range(1, max_len + 1):
        for combo in combinations(items, size):
            tids = tid_lists[combo[0]].copy()
            for item in combo[1:]:
                tids &= tid_lists[item]
                if not tids:
                    break
            if not tids:
                continue
            support = len(tids) / n
            if support >= min_support:
                key = frozenset(combo)
                support_cache[key] = support
                frequent_itemsets.append({'itemset': key, 'support': round(support, 4)})

    if not frequent_itemsets:
        return pd.DataFrame(columns=['itemset', 'support']), support_cache, data_products

    freq_df = (
        pd.DataFrame(frequent_itemsets)
        .sort_values(['support', 'itemset'], ascending=[False, True])
        .reset_index(drop=True)
    )
    return freq_df, support_cache, data_products


def generate_rules(freq_itemsets_df, support_map, min_confidence=0.0, min_lift=0.0):
    rules = []
    if freq_itemsets_df.empty:
        return pd.DataFrame(columns=[
            'antecedent', 'consequent', 'support', 'confidence', 'lift', 'affinity', 'score',
        ])

    valid_rows = freq_itemsets_df[freq_itemsets_df['itemset'].apply(len) >= 2]
    for _, row in valid_rows.iterrows():
        itemset = row['itemset']
        sup_itemset = support_map.get(itemset, float(row['support']))
        for item in itemset:
            ant = frozenset([item])
            con = itemset - ant
            sup_ant = support_map.get(ant, 0.0)
            sup_con = support_map.get(con, 0.0)
            if sup_ant > 0 and sup_con > 0:
                confidence = sup_itemset / sup_ant
                lift = confidence / sup_con
                if confidence < min_confidence or lift < min_lift:
                    continue
                rules.append({
                    'antecedent': ', '.join(sorted(ant)),
                    'consequent': ', '.join(sorted(con)),
                    'support': round(sup_itemset, 4),
                    'confidence': round(confidence, 4),
                    'lift': round(lift, 4),
                    'affinity': round(confidence * lift, 4),
                    'score': round(0.4 * sup_itemset + 0.3 * confidence + 0.3 * lift, 4),
                })

    if not rules:
        return pd.DataFrame(columns=[
            'antecedent', 'consequent', 'support', 'confidence', 'lift', 'affinity', 'score',
        ])

    return pd.DataFrame(rules).sort_values(
        by=['lift', 'confidence'], ascending=False,
    ).reset_index(drop=True)


def paa(serie, n_segments=5):
    serie = np.array(serie, dtype=float)
    n = len(serie)
    if n == 0:
        return np.zeros(n_segments)
    if n < n_segments:
        return np.interp(np.linspace(0, n - 1, n_segments), np.arange(n), serie)
    indices = np.array_split(np.arange(n), n_segments)
    return np.array([serie[idx].mean() for idx in indices])


def calcular_breakpoints_sax(series_paa_list, alphabet=None):
    # Calcula breakpoints globales a partir de todos los valores PAA del corpus.
    if alphabet is None:
        alphabet = ['Bajo', 'Medio', 'Alto']
    valores = np.concatenate([np.asarray(p, dtype=float).ravel() for p in series_paa_list if len(p) > 0])
    if len(valores) == 0:
        return np.array([])
    n_bins = len(alphabet)
    if n_bins <= 1:
        return np.array([])
    percentiles = np.linspace(0, 100, n_bins + 1)[1:-1]
    return np.percentile(valores, percentiles)


def sax(serie_paa, breakpoints=None, alphabet=None):
    # Discretiza PAA a simbolos; breakpoints deben ser globales para comparabilidad.
    if alphabet is None:
        alphabet = ['Bajo', 'Medio', 'Alto']
    serie_paa = np.asarray(serie_paa, dtype=float)
    if len(serie_paa) == 0:
        return ''
    if breakpoints is None or len(breakpoints) == 0:
        breakpoints = calcular_breakpoints_sax([serie_paa], alphabet)
    if len(breakpoints) == 0:
        indices = np.zeros(len(serie_paa), dtype=int)
    else:
        indices = np.digitize(serie_paa, breakpoints)
    indices = np.clip(indices, 0, len(alphabet) - 1)
    return '-'.join([alphabet[i] for i in indices])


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
        columnas_base = ['puntaje', 'nivel', 'estrato', 'edad', 'brecha_registro_realizacion']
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


def elegir_dimension_temporal(df, candidatos=None, min_puntos=3):
    # Compara dimensiones de agrupacion para series agregadas Rama B.
    if candidatos is None:
        candidatos = ['cohorte', 'programa_agrupado', 'programa', 'lote', 'region']
    candidatos = [c for c in candidatos if c in df.columns]
    filas = []
    df_ts = df.dropna(subset=['puntaje', 'fecha_realizacion']).copy()
    for col in candidatos:
        ag = (
            df_ts.groupby([col, 'fecha_realizacion'])['puntaje']
            .mean()
            .reset_index()
            .sort_values([col, 'fecha_realizacion'])
        )
        series = ag.groupby(col)['puntaje'].apply(list)
        n_validas = (series.apply(len) >= min_puntos).sum()
        long_media = series.apply(len).mean() if len(series) else 0
        filas.append({
            'dimension': col,
            'series_validas': int(n_validas),
            'longitud_media': round(long_media, 2),
        })
    tabla = pd.DataFrame(filas).sort_values(
        ['series_validas', 'longitud_media'], ascending=False,
    )
    mejor = tabla.iloc[0]['dimension'] if not tabla.empty else candidatos[0]
    return mejor, tabla


def construir_series_df(df, rama, grupo_col=None, min_puntos=3):
    # Construye series_df segun Rama A (por id) o B (agregado por grupo).
    df_ts = df.dropna(subset=['puntaje']).copy()
    if rama == 'A':
        df_ts = df_ts.dropna(subset=['fecha_realizacion'])
        out = (
            df_ts.sort_values(['id', 'fecha_realizacion'])
            .groupby('id')['puntaje']
            .apply(list)
            .reset_index()
            .rename(columns={'puntaje': 'serie_puntaje'})
        )
        out = out[out['serie_puntaje'].apply(len) >= min_puntos]
        out['grupo'] = out['id'].astype(str)
    else:
        if grupo_col is None:
            grupo_col, _ = elegir_dimension_temporal(df_ts)
        df_ts = df_ts.dropna(subset=['fecha_realizacion'])
        ag = (
            df_ts.groupby([grupo_col, 'fecha_realizacion'])['puntaje']
            .mean()
            .reset_index()
            .sort_values([grupo_col, 'fecha_realizacion'])
        )
        out = (
            ag.groupby(grupo_col)['puntaje']
            .apply(list)
            .reset_index()
            .rename(columns={'puntaje': 'serie_puntaje', grupo_col: 'grupo'})
        )
        out = out[out['serie_puntaje'].apply(len) >= min_puntos]
        out['id'] = out['grupo'].astype(str)
    return out, grupo_col if rama == 'B' else 'id'


def extraer_subsecuencias(secuencias, longitud):
    subsecuencias = []
    for seq in secuencias:
        partes = seq.split('-')
        for i in range(len(partes) - longitud + 1):
            subsecuencias.append('-'.join(partes[i:i + longitud]))
    return subsecuencias


def lossy_counting(stream, epsilon):
    w = ceil(1 / epsilon)
    D = {}
    for i, elemento in enumerate(stream):
        ventana_actual = i // w + 1
        if elemento in D:
            D[elemento] = (D[elemento][0] + 1, D[elemento][1])
        else:
            D[elemento] = (1, ventana_actual - 1)
        if (i + 1) % w == 0:
            D = {k: v for k, v in D.items() if v[0] + v[1] > ventana_actual}
    return {k: v[0] for k, v in D.items()}
