"""Motor de predicción del aplicativo de tamizaje (sin dependencia de Streamlit)."""
import io
import json
import math
import unicodedata
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost

CARPETA_APP = Path(__file__).resolve().parent
RAIZ = CARPETA_APP.parent
# En el despliegue (GitHub / Streamlit Cloud) el modelo va en app/modelo/;
# en el proyecto local se usa trabajao_1_diabetes/modelos/.
_CARPETA_MODELO = CARPETA_APP / 'modelo'
if not (_CARPETA_MODELO / 'modelo_entrenado_xgboost.joblib').exists():
    _CARPETA_MODELO = RAIZ / 'modelos'
RUTA_MODELO = _CARPETA_MODELO / 'modelo_entrenado_xgboost.joblib'
RUTA_FICHA = _CARPETA_MODELO / 'modelo_entrenado_xgboost.json'
RUTA_CATALOGO = CARPETA_APP / 'catalogo_variables.json'
RUTA_BANDAS = CARPETA_APP / 'bandas_riesgo.json'

NOMBRES_LEGIBLES = {
    'edad': 'Edad',
    'imc': 'Índice de masa corporal (IMC)',
    'perimetro_abdominal': 'Perímetro abdominal',
    'presion_sistolica': 'Presión sistólica',
    'presion_diastolica': 'Presión diastólica',
    'altitud_m': 'Altitud de residencia',
    'nivel_educativo': 'Nivel educativo',
    'quintil_riqueza': 'Quintil de riqueza',
    'phq9_total': 'Puntaje de depresión (PHQ-9)',
    'dias_ensalada_semana': 'Días de ensalada por semana',
    'sexo_mujer': 'Sexo',
    'hipertension_dx': 'Hipertensión diagnosticada',
    'seguro_tipo': 'Tipo de seguro',
    'region_natural': 'Región natural',
    'departamento': 'Departamento',
}

NIVELES_EDUCATIVOS = {
    '0': 'Sin nivel', '1': 'Inicial', '2': 'Primaria', '3': 'Secundaria',
    '4': 'Superior no universitaria', '5': 'Superior universitaria',
}

DEPARTAMENTOS = {
    '1': 'Amazonas', '2': 'Áncash', '3': 'Apurímac', '4': 'Arequipa', '5': 'Ayacucho',
    '6': 'Cajamarca', '7': 'Callao', '8': 'Cusco', '9': 'Huancavelica', '10': 'Huánuco',
    '11': 'Ica', '12': 'Junín', '13': 'La Libertad', '14': 'Lambayeque', '15': 'Lima',
    '16': 'Loreto', '17': 'Madre de Dios', '18': 'Moquegua', '19': 'Pasco', '20': 'Piura',
    '21': 'Puno', '22': 'San Martín', '23': 'Tacna', '24': 'Tumbes', '25': 'Ucayali',
}


def cargar_ficha():
    with open(RUTA_FICHA, encoding='utf-8') as f:
        return json.load(f)


def cargar_modelo():
    return joblib.load(RUTA_MODELO)


def valor_umbral(u):
    """Admite umbrales como número o como diccionario {'umbral': x}."""
    return float(u['umbral']) if isinstance(u, dict) else float(u)


def umbrales(ficha):
    return (valor_umbral(ficha['umbrales']['unico_recall_0.80']),
            valor_umbral(ficha['umbrales']['f1_maximo']))


def clave_codigo(v):
    """Normaliza un código numérico a texto sin decimales ('4.0' -> '4')."""
    try:
        f = float(v)
        return str(int(f)) if f == int(f) else str(v)
    except (TypeError, ValueError):
        return str(v)


def construir_filas(lista_valores, ficha, catalogo):
    """Arma el DataFrame (una fila por diccionario) con los tipos que espera el pipeline (versión vectorizada).

    lista_valores: lista de dict variable -> valor (None o NaN para faltante en numéricas).
    Las nominales se envían como texto con el mismo formato del entrenamiento
    (el catálogo guarda el texto exacto de cada categoría).
    """
    filas = []
    for valores in lista_valores:
        fila = {}
        for c in ficha['grupos']['numericas'] + ficha['grupos']['binarias']:
            v = valores.get(c)
            fila[c] = np.nan if v is None else float(v)
        for c in ficha['grupos']['nominales']:
            v = valores.get(c)
            if v is None:
                fila[c] = 'faltante'
                continue
            exactos = catalogo['nominales'][c]['valores']
            mapa = {clave_codigo(x): x for x in exactos}
            fila[c] = mapa.get(clave_codigo(v), str(v))
        filas.append(fila)
    return pd.DataFrame(filas)[ficha['variables']]


def construir_fila(valores, ficha, catalogo):
    """Igual que construir_filas, para una sola persona."""
    return construir_filas([valores], ficha, catalogo)


def predecir(modelo, df):
    return modelo.predict_proba(df)[:, 1]


def variable_original(nombre_col, variables):
    n = nombre_col.split('__', 1)[1]
    if n.startswith('missingindicator_'):
        n = n[len('missingindicator_'):]
    for c in sorted(variables, key=len, reverse=True):
        if n == c or n.startswith(c + '_'):
            return c
    raise ValueError(f'No se pudo asignar la columna {nombre_col}')


def contribuciones(modelo, df, variables):
    """Contribuciones SHAP (log-odds) agregadas por variable original. Devuelve DataFrame filas x variables."""
    pre = modelo.named_steps['pre']
    Xt = np.asarray(pre.transform(df), dtype=np.float32)
    booster = modelo.named_steps['m'].get_booster()
    contrib = booster.predict(xgboost.DMatrix(Xt), pred_contribs=True)[:, :-1]
    orig = np.array([variable_original(n, variables) for n in pre.get_feature_names_out()])
    return pd.DataFrame({v: contrib[:, orig == v].sum(axis=1) for v in pd.unique(orig)})


def nivel_alerta(prob, t_unico, t_f1):
    if prob >= t_f1:
        return 'alto'
    if prob >= t_unico:
        return 'alerta'
    return 'sin_alerta'


def banda_de(prob, bandas):
    for b in bandas['bandas']:
        if b['desde'] <= prob < b['hasta']:
            return b
    return bandas['bandas'][-1]


def cargar_json(ruta):
    with open(ruta, encoding='utf-8') as f:
        return json.load(f)


# =====================================================================================================
# Guardar y cargar evaluaciones (JSON / CSV). Funciones puras, sin Streamlit.
# =====================================================================================================
FORMATO = 'tamizaje-diabetes-v1'
TOL_COINCIDENCIA = 1e-6

# Orden de las 15 variables del modelo (el mismo del formulario).
VARIABLES_ENTRADA = ['edad', 'sexo_mujer', 'nivel_educativo', 'departamento', 'region_natural', 'altitud_m',
                     'quintil_riqueza', 'seguro_tipo', 'imc', 'perimetro_abdominal', 'presion_sistolica',
                     'presion_diastolica', 'hipertension_dx', 'phq9_total', 'dias_ensalada_semana']
ENTERAS = {'edad', 'phq9_total', 'dias_ensalada_semana'}
ETIQUETAS_BINARIAS = {'sexo_mujer': {1: 'Mujer', 0: 'Hombre'}, 'hipertension_dx': {1: 'Sí', 0: 'No'}}
_SINONIMOS_BINARIAS = {
    'sexo_mujer': {'1': 1, 'mujer': 1, 'femenino': 1, 'f': 1, '0': 0, 'hombre': 0, 'masculino': 0, 'm': 0},
    'hipertension_dx': {'1': 1, 'si': 1, 'yes': 1, '0': 0, 'no': 0},
}
NIVELES = {'sin_alerta': 'Sin alerta', 'alerta': 'Alerta', 'alto': 'Prioritario'}


def _texto_normal(x):
    """Minúsculas y sin tildes, para comparar etiquetas."""
    t = unicodedata.normalize('NFKD', str(x)).encode('ascii', 'ignore').decode('ascii')
    return t.strip().lower()


def valores_por_defecto(catalogo):
    """Valores iniciales del formulario (los mismos que usa la app)."""
    n = catalogo['numericas']
    dep = '15'
    return {
        'edad': int(n['edad']['mediana']), 'sexo_mujer': 1, 'nivel_educativo': '3.0', 'departamento': dep,
        'region_natural': catalogo['region_sugerida_por_departamento'].get(dep, 'Lima Metropolitana'),
        'altitud_m': float(catalogo['altitud_mediana_por_departamento'].get(dep, n['altitud_m']['mediana'])),
        'quintil_riqueza': '3', 'seguro_tipo': 'SIS', 'imc': round(n['imc']['mediana'], 1),
        'perimetro_abdominal': round(n['perimetro_abdominal']['mediana'], 1),
        'presion_sistolica': round(n['presion_sistolica']['mediana'], 0),
        'presion_diastolica': round(n['presion_diastolica']['mediana'], 0),
        'hipertension_dx': 0, 'phq9_total': int(n['phq9_total']['mediana']),
        'dias_ensalada_semana': int(n['dias_ensalada_semana']['mediana']),
    }


def _a_numero(v):
    if isinstance(v, bool):
        raise ValueError('no es un número')
    if isinstance(v, str):
        v = v.strip().replace(',', '.')
        if v == '':
            raise ValueError('está vacío')
    x = float(v)
    if math.isnan(x) or math.isinf(x):
        raise ValueError('no es un número finito')
    return x


def validar_entrada(var, v, catalogo):
    """Devuelve (valor_interno, error, advertencia). Acepta nominales por código interno o etiqueta legible."""
    if isinstance(v, dict):  # {'etiqueta': ..., 'codigo': ...}: se prueba el código y luego la etiqueta
        ultimo = None
        for k in ('codigo', 'etiqueta'):
            if k in v and v[k] is not None:
                r = validar_entrada(var, v[k], catalogo)
                if r[1] is None:
                    return r
                ultimo = r
        return ultimo or (None, 'falta el valor', None)
    if v is None or (isinstance(v, str) and not v.strip()):
        return None, 'falta el valor', None
    if var in ETIQUETAS_BINARIAS:
        clave = _texto_normal(clave_codigo(v))
        if clave in _SINONIMOS_BINARIAS[var]:
            return _SINONIMOS_BINARIAS[var][clave], None, None
        validos = ' / '.join(ETIQUETAS_BINARIAS[var].values())
        return None, f'valor "{v}" no válido (use {validos})', None
    if var in catalogo['nominales']:
        info = catalogo['nominales'][var]
        mapa = {}
        for cod in info['valores']:
            mapa[_texto_normal(clave_codigo(cod))] = cod
        for cod, et in info['etiquetas'].items():
            mapa.setdefault(_texto_normal(et), cod)
        clave = _texto_normal(clave_codigo(v))
        if clave in mapa:
            return mapa[clave], None, None
        ej = ', '.join(list(info['etiquetas'].values())[:6])
        return None, f'valor "{v}" no válido; ejemplos de etiquetas: {ej}', None
    c = catalogo['numericas'][var]
    try:
        x = _a_numero(v)
    except (ValueError, TypeError) as e:
        return None, f'valor "{v}" no es numérico ({e})', None
    if var in ENTERAS:
        if x != int(x):
            return None, f'debe ser un número entero (recibido {x:g})', None
        x = int(x)
    if x < c['min'] or x > c['max']:
        return None, f'{x:g} está fuera del rango permitido ({c["min"]:g}–{c["max"]:g})', None
    adv = None
    if x < c['p1'] or x > c['p99']:
        adv = f'{x:g} está fuera del rango habitual de los datos ({c["p1"]:g}–{c["p99"]:g})'
    return (x if var in ENTERAS else float(x)), None, adv


def validar_registro(reg, catalogo, requerir_formato=True):
    """Valida un registro. Devuelve dict con valores (internos), errores y advertencias."""
    res = {'id': '', 'valores': None, 'errores': [], 'advertencias': [], 'prob_guardada': None,
           'nivel_guardado': None}
    if not isinstance(reg, dict):
        res['errores'].append('el registro no es un objeto JSON')
        return res
    res['id'] = str(reg.get('id') or '')
    if requerir_formato and reg.get('formato') != FORMATO:
        res['errores'].append(f'"formato" debe ser "{FORMATO}" (recibido: {reg.get("formato")!r})')
    entradas = reg.get('entradas')
    if not isinstance(entradas, dict):
        res['errores'].append('falta el bloque "entradas"')
        return res
    valores = {}
    for var in VARIABLES_ENTRADA:
        if var not in entradas:
            res['errores'].append(f'falta la variable "{var}"')
            continue
        val, err, adv = validar_entrada(var, entradas[var], catalogo)
        if err:
            res['errores'].append(f'{var}: {err}')
        else:
            valores[var] = val
            if adv:
                res['advertencias'].append(f'{var}: {adv}')
    if not res['errores']:
        res['valores'] = valores
    resultado = reg.get('resultado')
    if isinstance(resultado, dict):
        try:
            res['prob_guardada'] = _a_numero(resultado.get('probabilidad'))
            res['nivel_guardado'] = resultado.get('nivel')
        except (ValueError, TypeError):
            res['advertencias'].append('el resultado guardado no tiene una probabilidad válida y se ignora')
    return res


def leer_archivo(nombre, contenido, catalogo):
    """Lee un JSON (objeto, lista, o {'registros': [...]}) o un CSV con las 15 columnas.

    Devuelve {'error_global': str|None, 'registros': [validados], 'invalidos': [validados con errores]}.
    Cada elemento lleva 'indice' (desde 1).
    """
    salida = {'error_global': None, 'registros': [], 'invalidos': []}
    es_csv = str(nombre).lower().endswith('.csv')
    try:
        texto = contenido.decode('utf-8-sig') if isinstance(contenido, (bytes, bytearray)) else str(contenido)
    except UnicodeDecodeError:
        salida['error_global'] = 'El archivo no está en codificación UTF-8.'
        return salida
    if es_csv:
        try:
            df = pd.read_csv(io.StringIO(texto), sep=None, engine='python', dtype=str, keep_default_na=False)
        except Exception as e:  # noqa: BLE001
            salida['error_global'] = f'No se pudo leer el CSV: {e}'
            return salida
        df.columns = [c.strip() for c in df.columns]
        faltan = [v for v in VARIABLES_ENTRADA if v not in df.columns]
        if faltan:
            salida['error_global'] = 'Al CSV le faltan columnas: ' + ', '.join(faltan)
            return salida
        if df.empty:
            salida['error_global'] = 'El CSV no tiene filas.'
            return salida
        regs = [{'id': (r['id'] if 'id' in df.columns else ''), 'entradas': {v: r[v] for v in VARIABLES_ENTRADA}}
                for r in df.to_dict('records')]
        requerir = False
    else:
        try:
            datos = json.loads(texto)
        except json.JSONDecodeError as e:
            salida['error_global'] = f'El archivo no es un JSON válido ({e}).'
            return salida
        if isinstance(datos, dict) and isinstance(datos.get('registros'), list):
            datos = datos['registros']
        regs = datos if isinstance(datos, list) else [datos]
        if not regs:
            salida['error_global'] = 'El archivo no contiene registros.'
            return salida
        requerir = True
    for i, reg in enumerate(regs, start=1):
        v = validar_registro(reg, catalogo, requerir_formato=requerir)
        v['indice'] = i
        (salida['invalidos'] if v['errores'] else salida['registros']).append(v)
    return salida


def porcentaje_top(prob, cuantiles):
    """% de personas de 2025 con probabilidad >= prob (interpolando con los cuantiles)."""
    q = np.asarray(cuantiles, dtype=float)
    frac_menor = float(np.interp(prob, q, np.linspace(0, 1, len(q))))
    return 100 * (1 - frac_menor)


def entradas_legibles(valores, catalogo):
    """Entradas tal como las ve el usuario: etiqueta legible y código interno en las categóricas."""
    sal = {}
    for var in VARIABLES_ENTRADA:
        v = valores[var]
        if var in ETIQUETAS_BINARIAS:
            sal[var] = {'etiqueta': ETIQUETAS_BINARIAS[var][int(v)], 'codigo': int(v)}
        elif var in catalogo['nominales']:
            sal[var] = {'etiqueta': catalogo['nominales'][var]['etiquetas'].get(v, str(v)), 'codigo': v}
        else:
            sal[var] = int(v) if var in ENTERAS else float(v)
    return sal


def armar_registro(valores, prob, contrib, ficha, catalogo, bandas, id_texto='', fecha=None):
    """Registro completo (esquema tamizaje-diabetes-v1). contrib: Series de contribuciones SHAP por variable."""
    t_u, t_f = umbrales(ficha)
    prob = float(prob)
    b = banda_de(prob, bandas)
    prev = bandas['prevalencia_2025']
    sube = contrib[contrib > 0].sort_values(ascending=False).head(5)
    baja = contrib[contrib < 0].sort_values().head(5)

    def factores(serie):
        return [{'variable': k, 'nombre': NOMBRES_LEGIBLES[k], 'contribucion_shap': float(v)}
                for k, v in serie.items()]
    return {
        'formato': FORMATO,
        'fecha': fecha or datetime.now().isoformat(timespec='seconds'),
        'modelo': {'nombre': ficha.get('modelo'), 'fecha': ficha.get('fecha'),
                   'umbrales': {'alerta': t_u, 'prioritario': t_f}},
        'id': id_texto or '',
        'entradas': entradas_legibles(valores, catalogo),
        'resultado': {
            'probabilidad': prob,
            'nivel': nivel_alerta(prob, t_u, t_f),
            'veces_promedio': prob / prev,
            'top_porcentaje': porcentaje_top(prob, bandas['cuantiles_prob_2025']),
            'banda': {'desde': b['desde'], 'hasta': b['hasta'],
                      'porcentaje_diabetes': b['porcentaje_diabetes'], 'n': b['n']},
            'factores_principales': {'suben': factores(sube), 'bajan': factores(baja)},
        },
    }


def evaluar_lote(modelo, lista_valores, ficha, catalogo, bandas, ids=None, fecha=None):
    """Evalúa varias personas de una vez (una sola llamada al modelo). Devuelve lista de registros."""
    df = construir_filas(lista_valores, ficha, catalogo)
    probs = predecir(modelo, df)
    contrib = contribuciones(modelo, df, ficha['variables'])
    ids = ids or [''] * len(lista_valores)
    return [armar_registro(v, probs[i], contrib.iloc[i], ficha, catalogo, bandas, ids[i], fecha)
            for i, v in enumerate(lista_valores)]


def aplanar_registro(reg):
    """Una fila plana (códigos internos) de un registro; sirve para CSV y también se puede volver a cargar."""
    fila = {'id': reg.get('id', ''), 'fecha': reg.get('fecha', '')}
    for var in VARIABLES_ENTRADA:
        e = reg['entradas'][var]
        fila[var] = e['codigo'] if isinstance(e, dict) else e
    r = reg['resultado']
    fila.update({'probabilidad': r['probabilidad'], 'nivel': r['nivel'], 'veces_promedio': r['veces_promedio'],
                 'top_porcentaje': r['top_porcentaje']})
    if 'verificacion' in reg:
        fila['probabilidad_guardada'] = reg['verificacion']['probabilidad_guardada']
        fila['coincide'] = reg['verificacion']['coincide']
    return fila


def registros_a_csv(registros):
    return pd.DataFrame([aplanar_registro(r) for r in registros]).to_csv(index=False)


def registros_a_json(registros):
    return json.dumps(registros, ensure_ascii=False, indent=2)


def plantilla_registro(catalogo, ficha):
    """Registro de ejemplo (sin resultado) con los valores por defecto del formulario."""
    return {'formato': FORMATO, 'id': 'ejemplo-1', 'entradas': entradas_legibles(valores_por_defecto(catalogo),
                                                                                    catalogo)}
