# Tamizaje de diabetes – ENDES Perú

Aplicativo web académico de **tamizaje** (no diagnóstico) que estima la probabilidad de diabetes diagnosticada a partir de 15 variables, con un modelo XGBoost entrenado con la ENDES 2019–2024 y evaluado en 2025.

- Muestra el nivel de alerta (sin alerta / alerta / prioritario), la probabilidad frente al promedio de la población, la confiabilidad del resultado en personas con un puntaje parecido y los factores que más influyeron.
- Una alerta **no es un diagnóstico**: indica prioridad para una prueba confirmatoria (glucosa en ayunas o HbA1c).

## Ejecutar localmente

```
pip install -r requirements.txt
streamlit run app_tamizaje.py
```

## Contenido

- `app_tamizaje.py`: interfaz (Streamlit).
- `motor.py`: carga del modelo, predicción y explicación (SHAP).
- `modelo/`: modelo entrenado y su ficha (variables, umbrales, métricas).
- `catalogo_variables.json`, `bandas_riesgo.json`: catálogos y cifras agregadas de 2025 (sin datos individuales).

## Guardar y cargar evaluaciones

La app no guarda datos en el servidor. En el desplegable **"Guardar y cargar evaluaciones"**:

- **Descargar** cada evaluación (JSON) o el historial de la sesión (JSON o CSV).
- **Cargar** un JSON de un registro para rellenar el formulario, o un JSON/CSV con varios registros para evaluarlos por lote y comprobar si el resultado coincide con el guardado.
- **Plantilla JSON** para preparar casos. Ejemplo: `ejemplos/ejemplo_alto_riesgo.json`.
- CSV por lote: las 15 columnas del modelo con códigos internos (`edad, imc, perimetro_abdominal, presion_sistolica, presion_diastolica, altitud_m, nivel_educativo, quintil_riqueza, phq9_total, dias_ensalada_semana, sexo_mujer, hipertension_dx, seguro_tipo, region_natural, departamento`) y una columna `id` opcional.

No incluyas nombres ni datos personales identificables en el identificador.
