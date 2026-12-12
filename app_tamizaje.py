"""Aplicativo académico de tamizaje de diabetes (ENDES 2019-2024). No es una herramienta diagnóstica."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import motor  # noqa: E402

st.set_page_config(page_title='Tamizaje de diabetes (académico)', page_icon='🩺', layout='centered')


@st.cache_resource
def _modelo():
    return motor.cargar_modelo()


@st.cache_data
def _datos():
    return motor.cargar_ficha(), motor.cargar_json(motor.RUTA_CATALOGO), motor.cargar_json(motor.RUTA_BANDAS)


try:
    FICHA, CAT, BANDAS = _datos()
    MODELO = _modelo()
except FileNotFoundError as e:
    st.error(f'Falta un archivo: {e}. Ejecute primero `preparar_app.py` (ver README.md).')
    st.stop()

T_UNICO, T_F1 = motor.umbrales(FICHA)
NUM = CAT['numericas']
M_U = FICHA['metricas_2025']['umbral_unico']
PREV = BANDAS['prevalencia_2025']

st.title('🩺 Tamizaje de diabetes')
st.warning(
    '**Herramienta académica de TAMIZAJE, no de diagnóstico.** El modelo se entrenó con la ENDES 2019–2024 '
    '(diabetes diagnosticada por un médico y autorreportada por la persona). Tiene falsos positivos y falsos '
    'negativos: el resultado no reemplaza una evaluación médica ni un examen de glucosa.')


# ---------------------------------------------------------------- Estado del formulario (claves fijas)
DEF = motor.valores_por_defecto(CAT)
REGIONES = CAT['nominales']['region_natural']['valores']


def advertir(nombre, valor, var, unidad=''):
    c = NUM[var]
    if valor < c['p1'] or valor > c['p99']:
        st.caption(f'⚠️ {nombre} ({valor:g}{unidad}) está fuera del rango habitual de los datos '
                   f'({c["p1"]:.0f}–{c["p99"]:.0f}{unidad}); el resultado puede ser menos fiable.')


def etiquetas(var):
    return CAT['nominales'][var]['etiquetas']


def selector(texto, var, key, **kw):
    vals = CAT['nominales'][var]['valores']
    et = etiquetas(var)
    return st.selectbox(texto, vals, format_func=lambda v: et[v], key=key, **kw)


def valores_a_estado(v):
    """Escribe los valores internos de una persona en los widgets (antes de que se creen)."""
    ss = st.session_state
    ss['in_edad'] = int(v['edad'])
    ss['in_sexo'] = 'Mujer' if int(v['sexo_mujer']) == 1 else 'Hombre'
    ss['in_nivel_educativo'] = v['nivel_educativo']
    ss['in_departamento'] = v['departamento']
    ss['in_region_natural'] = v['region_natural']
    ss['in_altitud_m'] = float(v['altitud_m'])
    ss['in_quintil_riqueza'] = v['quintil_riqueza']
    ss['in_seguro_tipo'] = v['seguro_tipo']
    ss['in_imc'] = float(v['imc'])
    ss['in_perimetro_abdominal'] = float(v['perimetro_abdominal'])
    ss['in_presion_sistolica'] = float(v['presion_sistolica'])
    ss['in_presion_diastolica'] = float(v['presion_diastolica'])
    ss['in_hipertension'] = 'Sí' if int(v['hipertension_dx']) == 1 else 'No'
    ss['in_phq9_total'] = int(v['phq9_total'])
    ss['in_dias_ensalada_semana'] = int(v['dias_ensalada_semana'])


def estado_a_valores():
    ss = st.session_state
    return {'edad': ss['in_edad'], 'sexo_mujer': 1 if ss['in_sexo'] == 'Mujer' else 0,
            'nivel_educativo': ss['in_nivel_educativo'], 'departamento': ss['in_departamento'],
            'region_natural': ss['in_region_natural'], 'altitud_m': ss['in_altitud_m'],
            'quintil_riqueza': ss['in_quintil_riqueza'], 'seguro_tipo': ss['in_seguro_tipo'],
            'imc': ss['in_imc'], 'perimetro_abdominal': ss['in_perimetro_abdominal'],
            'presion_sistolica': ss['in_presion_sistolica'], 'presion_diastolica': ss['in_presion_diastolica'],
            'hipertension_dx': 1 if ss['in_hipertension'] == 'Sí' else 0,
            'phq9_total': ss['in_phq9_total'], 'dias_ensalada_semana': ss['in_dias_ensalada_semana']}


def _mismos_valores(a, b):
    if a is None or b is None or set(a) != set(b):
        return False
    return all(abs(float(a[k]) - float(b[k])) < 1e-9 if k in NUM or k in motor.ETIQUETAS_BINARIAS or k == 'altitud_m'
               else str(a[k]) == str(b[k]) for k in a)


if 'in_edad' not in st.session_state:
    valores_a_estado(DEF)
st.session_state.setdefault('historial', [])


def al_cambiar_departamento():
    """Sugiere región y altitud mediana del departamento (no se ejecuta al precargar un archivo)."""
    dep = st.session_state['in_departamento']
    reg = CAT['region_sugerida_por_departamento'].get(dep)
    if reg in REGIONES:
        st.session_state['in_region_natural'] = reg
    st.session_state['in_altitud_m'] = float(CAT['altitud_mediana_por_departamento'].get(dep, NUM['altitud_m']['mediana']))


def evaluar():
    """Callback del botón Evaluar: calcula, guarda en 'ultima' y añade al historial."""
    valores = estado_a_valores()
    id_texto = str(st.session_state.get('in_id_nota', '')).strip()
    reg = motor.evaluar_lote(MODELO, [valores], FICHA, CAT, BANDAS, [id_texto])[0]
    st.session_state['ultima'] = {'valores': valores, 'registro': reg}
    st.session_state['historial'].append(reg)


def limpiar_historial():
    st.session_state['historial'] = []


def _fmt_pct(p, dec=1):
    return f'{100 * p:.{dec}f}'.replace('.', ',')


def precargar(item):
    """Pasa una persona validada al formulario y recuerda su resultado guardado (si lo trae)."""
    valores_a_estado(item['valores'])
    ref = None
    if item.get('prob_guardada') is not None:
        ref = {'prob': item['prob_guardada'], 'nivel': item.get('nivel_guardado'), 'valores': item['valores']}
    st.session_state['referencia'] = ref
    st.session_state['carga'] = {'modo': 'uno', 'advertencias': item.get('advertencias', []), 'invalidos': [],
                                 'referencia': ref}


def procesar_archivo(archivo):
    """Lee y valida el archivo subido, una sola vez por archivo."""
    ss = st.session_state
    firma = (archivo.name, archivo.size, getattr(archivo, 'file_id', None))
    if ss.get('_firma_archivo') == firma:
        return
    ss['_firma_archivo'] = firma
    ss.pop('lote', None)
    lec = motor.leer_archivo(archivo.name, archivo.getvalue(), CAT)
    ss['carga'] = {'modo': 'error', 'error': lec['error_global'], 'invalidos': lec['invalidos'], 'advertencias': []}
    if lec['error_global']:
        return
    total = len(lec['registros']) + len(lec['invalidos'])
    if total == 1 and lec['registros']:
        precargar(lec['registros'][0])
        return
    if not lec['registros']:
        ss['carga']['modo'] = 'sin_validos'
        return
    items = lec['registros']
    regs = motor.evaluar_lote(MODELO, [it['valores'] for it in items], FICHA, CAT, BANDAS,
                              [it['id'] for it in items])
    for it, r in zip(items, regs):
        it['registro'] = r
        pa = r['resultado']['probabilidad']
        it['coincide'] = None if it['prob_guardada'] is None else abs(pa - it['prob_guardada']) <= motor.TOL_COINCIDENCIA
        if it['prob_guardada'] is not None:
            r['verificacion'] = {'probabilidad_guardada': it['prob_guardada'], 'coincide': bool(it['coincide'])}
    ss['lote'] = {'items': items}
    ss['carga'] = {'modo': 'lote', 'archivo': archivo.name, 'invalidos': lec['invalidos'], 'advertencias': []}


def mostrar_carga():
    c = st.session_state.get('carga')
    if not c:
        return
    if c['modo'] == 'error':
        if c.get('error'):
            st.error(c['error'])
    elif c['modo'] == 'sin_validos':
        st.error('Ningún registro del archivo es válido; no se evaluó nada.')
    elif c['modo'] == 'uno':
        st.success('Datos cargados: revisa y presiona Evaluar.')
        for a in c['advertencias']:
            st.warning(f'Advertencia: {a}.')
        ref = c.get('referencia')
        if ref:
            nv = motor.NIVELES.get(ref.get('nivel'), 'sin nivel')
            st.info(f'Resultado guardado: {_fmt_pct(ref["prob"])} %, nivel {nv.lower()}.')
    if c.get('invalidos'):
        st.error(f'{len(c["invalidos"])} registro(s) no válido(s) (se omiten):')
        st.markdown('\n'.join(f'- Registro {v["indice"]}' + (f' ({v["id"]})' if v['id'] else '') + ': '
                              + '; '.join(v['errores']) for v in c['invalidos']))


def mostrar_lote():
    lote = st.session_state.get('lote')
    if not lote:
        return
    items = lote['items']
    st.markdown('**Validación por lote**')
    filas = []
    for it in items:
        r = it['registro']
        e = r['entradas']
        filas.append({
            'N.º': it['indice'], 'Id': it['id'] or f'registro {it["indice"]}', 'Edad': e['edad'],
            'Sexo': e['sexo_mujer']['etiqueta'],
            'Prob. guardada (%)': '—' if it['prob_guardada'] is None else _fmt_pct(it['prob_guardada']),
            'Prob. actual (%)': _fmt_pct(r['resultado']['probabilidad']),
            'Coincide': '—' if it['coincide'] is None else ('Sí' if it['coincide'] else 'No'),
            'Nivel': motor.NIVELES[r['resultado']['nivel']]})
    st.dataframe(pd.DataFrame(filas), hide_index=True, use_container_width=True)
    n = len(items)
    n_alerta = sum(it['registro']['resultado']['nivel'] != 'sin_alerta' for it in items)
    n_prior = sum(it['registro']['resultado']['nivel'] == 'alto' for it in items)
    n_dif = sum(it['coincide'] is False for it in items)
    st.markdown(f'**Resumen:** {n} evaluados · {n_alerta} con alerta (incluye prioritarios) · {n_prior} prioritarios · '
                f'{n_dif} difieren del resultado guardado.')
    regs = [it['registro'] for it in items]
    d1, d2 = st.columns(2)
    d1.download_button('Descargar resultados del lote (JSON)', motor.registros_a_json(regs),
                       'resultados_lote.json', 'application/json', key='dl_lote_json')
    d2.download_button('Descargar resultados del lote (CSV)', motor.registros_a_csv(regs).encode('utf-8-sig'),
                       'resultados_lote.csv', 'text/csv', key='dl_lote_csv')
    opciones = list(range(n))
    elegido = st.selectbox('Pasar un registro al formulario', opciones, key='sel_lote',
                           format_func=lambda i: f'{filas[i]["N.º"]} · {filas[i]["Id"]} · {filas[i]["Edad"]} años')
    if st.button('Pasar al formulario', key='btn_pasar'):
        precargar(items[elegido])
        st.rerun()


# ---------------------------------------------------------------- Guardar y cargar
with st.expander('Guardar y cargar evaluaciones'):
    st.caption('Nada se guarda en el servidor: las evaluaciones se descargan como archivo y se recuperan subiéndolo.')
    st.text_input('Identificador / nota (opcional)', key='in_id_nota', max_chars=80,
                  help='No es una variable del modelo: solo ayuda a reconocer la evaluación al guardarla.')
    st.caption('⚠️ No escriba nombres ni datos personales identificables (use un código o una nota genérica).')

    archivo = st.file_uploader('Cargar evaluaciones (JSON, o CSV con las 15 columnas de las variables)',
                               type=['json', 'csv'], key='archivo_carga')
    if archivo is not None:
        procesar_archivo(archivo)
    else:
        for k in ('_firma_archivo', 'carga', 'lote'):
            st.session_state.pop(k, None)
    mostrar_carga()
    mostrar_lote()

    st.markdown('**Historial de esta sesión**')
    hist = st.session_state['historial']
    if hist:
        st.dataframe(pd.DataFrame([{
            'Id': r['id'], 'Fecha': r['fecha'].replace('T', ' '), 'Edad': r['entradas']['edad'],
            'Sexo': r['entradas']['sexo_mujer']['etiqueta'],
            'Probabilidad (%)': _fmt_pct(r['resultado']['probabilidad']),
            'Nivel': motor.NIVELES[r['resultado']['nivel']]} for r in hist]),
            hide_index=True, use_container_width=True)
        h1, h2, h3 = st.columns(3)
        h1.download_button('Descargar historial (JSON)', motor.registros_a_json(hist), 'historial_evaluaciones.json',
                           'application/json', key='dl_hist_json')
        h2.download_button('Descargar historial (CSV)', motor.registros_a_csv(hist).encode('utf-8-sig'),
                           'historial_evaluaciones.csv', 'text/csv', key='dl_hist_csv')
        h3.button('Limpiar historial', on_click=limpiar_historial, key='btn_limpiar')
    else:
        st.caption('Aún no hay evaluaciones en esta sesión.')

    st.markdown('**Plantilla**')
    st.download_button('Descargar plantilla JSON', motor.registros_a_json(motor.plantilla_registro(CAT, FICHA)),
                       'plantilla_evaluacion.json', 'application/json', key='dl_plantilla',
                       help='Un registro de ejemplo con los valores por defecto, para preparar casos y cargarlos.')

# ---------------------------------------------------------------- Formulario (15 variables del modelo)
st.header('Datos de la persona')

st.subheader('Datos personales y contexto')
c1, c2, c3 = st.columns(3)
with c1:
    edad = st.number_input('Edad (años)', min_value=int(NUM['edad']['min']), max_value=int(NUM['edad']['max']),
                           step=1, key='in_edad')
    sexo = st.selectbox('Sexo', ['Mujer', 'Hombre'], key='in_sexo')
    educ = selector('Nivel educativo', 'nivel_educativo', 'in_nivel_educativo')
with c2:
    dep = selector('Departamento de residencia', 'departamento', 'in_departamento',
                   on_change=al_cambiar_departamento)
    region = st.selectbox('Región natural', REGIONES, key='in_region_natural',
                          help='Se sugiere según el departamento; puede cambiarla.')
    altitud = st.number_input('Altitud de residencia (m s. n. m.)', 0.0, 5500.0, step=10.0, key='in_altitud_m',
                              help='Se autocompleta con la altitud mediana del departamento; puede editarla.')
with c3:
    quintil = selector('Quintil de riqueza del hogar', 'quintil_riqueza', 'in_quintil_riqueza')
    seguro = selector('Tipo de seguro de salud', 'seguro_tipo', 'in_seguro_tipo')
advertir('La edad', edad, 'edad', ' años')

st.subheader('Medidas')
c1, c2, c3, c4 = st.columns(4)
imc = c1.number_input('IMC (kg/m²)', 10.0, 80.0, step=0.1, key='in_imc',
                      help='Índice de masa corporal = peso (kg) / talla (m) al cuadrado.')
peri = c2.number_input('Perímetro abdominal (cm)', 40.0, 200.0, step=0.5, key='in_perimetro_abdominal')
sist = c3.number_input('Presión sistólica (mmHg)', 60.0, 260.0, step=1.0, key='in_presion_sistolica')
dias = c4.number_input('Presión diastólica (mmHg)', 30.0, 160.0, step=1.0, key='in_presion_diastolica')
advertir('El IMC', imc, 'imc')
advertir('El perímetro abdominal', peri, 'perimetro_abdominal', ' cm')
advertir('La presión sistólica', sist, 'presion_sistolica')
advertir('La presión diastólica', dias, 'presion_diastolica')

st.subheader('Salud y hábitos')
c1, c2, c3 = st.columns(3)
hta = c1.selectbox('Hipertensión diagnosticada por un médico', ['No', 'Sí'], key='in_hipertension')
phq = c2.number_input('Puntaje PHQ-9 (0–27)', 0, 27, step=1, key='in_phq9_total',
                      help='Suma de las 9 preguntas del cuestionario de depresión PHQ-9 (cada una de 0 a 3 puntos): '
                           '0–4 mínimo, 5–9 leve, 10–14 moderado, 15–19 moderadamente severo, 20–27 severo.')
ensalada = c3.number_input('Días por semana que come ensalada', 0, 7, step=1, key='in_dias_ensalada_semana')

# ---------------------------------------------------------------- Resultado
def porc(x, dec=0):
    return f'{100 * x:.{dec}f}'.replace('.', ',')


def coma(x, dec=1):
    return f'{x:.{dec}f}'.replace('.', ',')


def texto_top(top):
    if top < 1:
        return 'menos del 1'
    return coma(top, 0) if top >= 10 else coma(top, 1)


def linea_explicativa(prob, prev, u1, u2, cuantiles):
    top = motor.porcentaje_top(prob, cuantiles)
    if prob >= prev:
        comparacion = f'{coma(prob / prev, 1)} veces el promedio de la población ({porc(prev, 1)} %)'
    else:
        comparacion = f'por debajo del promedio de la población ({porc(prev, 1)} %)'
    if top < 50:
        posicion = f'Está en el {texto_top(top)} % de personas con mayor riesgo.'
    else:
        posicion = f'Su riesgo es menor que el de aproximadamente el {texto_top(100 - top)} % de la población.'
    return (f'{porc(prob, 1)} %: {comparacion}. {posicion} '
            f'Alerta desde {porc(u1, 1)} %; tamizaje prioritario desde {porc(u2, 1)} %.')


def _panel(ax, xmax, p, prev, u1, u2, titulo=None, ticks=None):
    colores = {'verde': '#cfe8cf', 'naranja': '#fbdcae', 'rojo': '#f2b8b0'}
    for a, b, c in [(0, u1, colores['verde']), (u1, u2, colores['naranja']), (u2, 100, colores['rojo'])]:
        ax.axvspan(a, b, ymin=0.0, ymax=0.5, color=c, lw=0)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 2.0)
    # Marcadores
    ax.vlines(prev, 0, 1.0, color='#555555', ls='--', lw=1.3)
    ax.vlines(p, 0, 1.0, color='#1a1a1a', lw=3)
    ax.plot([p], [1.0], marker='v', color='#1a1a1a', ms=9, clip_on=False)
    # Etiquetas sin superposición: si están cerca, una arriba y otra más alta
    cerca = abs(p - prev) < 0.3 * xmax
    def alinear(x):
        return 'right' if x > 0.75 * xmax else ('left' if x < 0.1 * xmax else 'center')
    y_p = y_prev = 1.12
    ha_p, ha_prev = alinear(p), alinear(prev)
    if cerca:  # el de menor valor va arriba (con línea guía) y el otro abajo
        if p < prev:
            y_p, ha_p, ha_prev = 1.55, 'left', alinear(prev)
            ax.vlines(p, 1.0, 1.55, color='#1a1a1a', lw=0.8)
        else:
            y_prev, ha_prev, ha_p = 1.55, 'left', alinear(p)
            ax.vlines(prev, 1.0, 1.55, color='#555555', lw=0.8)
    ax.text(prev, y_prev, f'Promedio {coma(prev, 1)} %', ha=ha_prev, va='bottom', fontsize=8, color='#555555')
    ax.text(p, y_p, f'Esta persona: {coma(p, 1)} %', ha=ha_p, va='bottom', fontsize=9,
            color='#1a1a1a', fontweight='bold')
    ax.set_yticks([])
    for s in ('left', 'right', 'top'):
        ax.spines[s].set_visible(False)
    if ticks is not None:
        ax.set_xticks(ticks)
    ax.tick_params(axis='x', labelsize=8)
    if titulo:
        ax.set_title(titulo, fontsize=9, loc='left', color='#333333')


def figura_escala(prob, prev, u1, u2):
    p, pv, a, b = 100 * prob, 100 * prev, 100 * u1, 100 * u2
    xz = min(100, max(40, p + 10))
    paso = 10 if xz > 50 else 5
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 4.2), facecolor='white',
                                   gridspec_kw={'height_ratios': [1, 1], 'hspace': 0.95})
    _panel(ax1, 100, p, pv, a, b, ticks=range(0, 101, 10))
    ax1.set_xlabel('Probabilidad estimada de tener diabetes diagnosticada (%)', fontsize=8)
    _panel(ax2, xz, p, pv, a, b, titulo=f'Detalle 0–{coma(xz, 0)} %', ticks=np.arange(0, xz + 0.1, paso))
    ax2.set_xlabel('Probabilidad estimada (%)', fontsize=8)
    from matplotlib.patches import Patch
    asas = [Patch(color='#cfe8cf', label=f'Sin alerta: < {coma(a, 1)} %'),
            Patch(color='#fbdcae', label=f'Alerta: {coma(a, 1)}–{coma(b, 1)} %'),
            Patch(color='#f2b8b0', label=f'Prioritario: ≥ {coma(b, 1)} %')]
    fig.legend(handles=asas, loc='lower center', ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.93, bottom=0.2)
    return fig


st.button('Evaluar', type='primary', use_container_width=True, on_click=evaluar)

if 'ultima' in st.session_state:
    ult = st.session_state['ultima']
    reg = ult['registro']
    prob = reg['resultado']['probabilidad']
    nivel = reg['resultado']['nivel']
    if not _mismos_valores(ult['valores'], estado_a_valores()):
        st.info('Cambió algún dato del formulario desde la última evaluación: presione Evaluar para actualizar.')

    st.header('Resultado')
    ref = st.session_state.get('referencia')
    if ref:
        if not _mismos_valores(ref['valores'], ult['valores']):
            st.info('Datos modificados respecto al archivo cargado: no se compara con el resultado guardado '
                    f'({_fmt_pct(ref["prob"])} %).')
        elif abs(prob - ref['prob']) <= motor.TOL_COINCIDENCIA:
            st.success(f'El resultado actual ({_fmt_pct(prob)} %) coincide con el guardado en el archivo.')
        else:
            st.warning(f'El resultado cambió: guardado {_fmt_pct(ref["prob"])} %, actual {_fmt_pct(prob)} %. '
                       'Puede deberse a un cambio de modelo.')
    col_izq, col_der = st.columns([1, 2])
    with col_izq:
        st.metric('Probabilidad estimada', f'{porc(prob, 1)} %')
        st.caption(linea_explicativa(prob, PREV, T_UNICO, T_F1, BANDAS['cuantiles_prob_2025']))
    with col_der:
        fig_e = figura_escala(prob, PREV, T_UNICO, T_F1)
        st.pyplot(fig_e, use_container_width=True)
        plt.close(fig_e)
    st.caption('La escala va de 0 a 100 %. Un valor como 20 % parece bajo, pero es varias veces el promedio; '
               'por eso activa la alerta. La alerta indica prioridad para hacer una prueba, no un diagnóstico.')
    if nivel == 'sin_alerta':
        st.success('**Sin signos de alerta relevantes.** Esto no descarta diabetes.')
    elif nivel == 'alerta':
        st.warning('**Signos de alerta: se recomienda tamizaje de diabetes.**')
    else:
        st.error('**Signos de alerta altos: se recomienda tamizaje prioritario.**')
    st.write('Este resultado **no es un diagnóstico**. Se recomienda consultar con un profesional de salud para '
             'una prueba de **glucosa en ayunas** o de **hemoglobina glicosilada (HbA1c)**.')
    st.download_button('Descargar esta evaluación (JSON)', motor.registros_a_json(reg),
                       f'evaluacion_{reg["fecha"].replace(":", "-")}.json', 'application/json', key='dl_actual')

    st.subheader('¿Qué tan confiable es este resultado?')
    b = motor.banda_de(prob, BANDAS)
    pct = b['porcentaje_diabetes']
    n_txt = f'{b["n"]:,}'.replace(',', '.')
    if pct is not None:
        pct_txt = f'{pct:.1f}'.replace('.', ',')
        st.metric('Probabilidad observada en personas similares', f'{pct_txt} %',
                  f'Según {n_txt} personas de 2025 con un puntaje parecido', delta_color='off')
        if nivel != 'sin_alerta':
            falsos = f'{(100 - pct) / 10:.1f}'.replace('.', ',')
            st.markdown(
                f'Entre las **{n_txt}** personas de 2025 con un puntaje parecido, el **{pct_txt} %** tenía diabetes '
                f'diagnosticada. Es decir, en este rango aproximadamente **{falsos} de cada 10 alertas** resultan ser '
                f'falsos positivos. Por eso se recomienda la **prueba confirmatoria** (glucosa en ayunas o HbA1c).')
        else:
            resto = f'{100 - pct:.1f}'.replace('.', ',')
            st.markdown(
                f'Entre las **{n_txt}** personas con un puntaje parecido, el **{pct_txt} %** sí tenía diabetes '
                f'(posible falso negativo); el **{resto} %** no. Que no haya alerta **no descarta** la diabetes.')

    with st.expander('Desempeño general del modelo (todas las personas de 2025)'):
        vpn = BANDAS['vpn_umbral_unico']
        st.markdown(
            f'Son **promedios del modelo** con el criterio de alerta, no la probabilidad de este caso:\n'
            f'- De cada 100 personas **con** diabetes, el sistema alerta a unas **{porc(M_U["recall"])}**.\n'
            f'- De cada 100 personas **sin** diabetes, unas **{porc(M_U["especificidad"])}** no reciben alerta '
            f'(las demás reciben una alerta innecesaria).\n'
            f'- De cada 100 personas **con alerta**, solo unas **{porc(M_U["vpp"])}** tienen diabetes: '
            f'por eso una alerta **no es un diagnóstico**.\n'
            f'- De cada 100 personas **sin alerta**, unas **{porc(vpn)}** no tienen diabetes; '
            f'aun así, **no la descarta**.')

    st.subheader('Factores que más influyeron en este resultado')
    fp = reg['resultado']['factores_principales']
    serie = sorted([(f['variable'], f['contribucion_shap']) for f in fp['suben'] + fp['bajan']], key=lambda kv: kv[1])
    if serie:
        serie = sorted(serie, key=lambda kv: kv[1])
        fig, ax = plt.subplots(figsize=(7, 0.45 * len(serie) + 1))
        ax.barh([motor.NOMBRES_LEGIBLES[k] for k, _ in serie], [v for _, v in serie],
                color=['#c0392b' if v > 0 else '#2e6fa7' for _, v in serie])
        ax.axvline(0, color='black', lw=0.8)
        ax.set_xlabel('Efecto sobre el riesgo (← baja | sube →)')
        ax.set_title('Rojo: aumenta el riesgo · Azul: lo reduce')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption('Contribuciones SHAP (escala logarítmica de probabilidades) de este modelo para esta persona. '
                   'Indican asociación estadística, no causalidad.')
