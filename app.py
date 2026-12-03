import joblib
import pandas as pd
import plotly.express as px
import sklearn
import streamlit as st
from groq import Groq

st.set_page_config(
    page_title="Educación Predictiva • datos.gob.mx",
    page_icon="🎓",
    layout="wide",
)

MODELOS_GROQ_PREFERIDOS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
EXCLUIR_EN_MODELO = ("whisper", "guard", "tts", "orpheus", "embed")


@st.cache_resource
def cargar_artefacto():
    return joblib.load("modelo_educacion.pkl")


@st.cache_data(ttl=3600, show_spinner=False)
def obtener_modelo_groq_activo(api_key: str) -> str:
    """Devuelve un modelo de chat disponible en Groq (con preferencia por los de la lista)."""
    client = Groq(api_key=api_key)
    ids = [
        m.id for m in client.models.list().data
        if not any(x in m.id.lower() for x in EXCLUIR_EN_MODELO)
    ]
    for pref in MODELOS_GROQ_PREFERIDOS:
        if pref in ids:
            return pref
    if ids:
        return ids[0]
    return MODELOS_GROQ_PREFERIDOS[0]


def leer_api_key() -> str:
    """Lee la clave de st.secrets sin fallar si no existe secrets.toml."""
    try:
        return st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        return ""


try:
    artefacto = cargar_artefacto()
except FileNotFoundError:
    st.error("No se encontró 'modelo_educacion.pkl'. Ejecuta primero: python train_model.py")
    st.stop()

if artefacto.get("sklearn_version") != sklearn.__version__:
    st.warning(
        f"El modelo se entrenó con scikit-learn {artefacto.get('sklearn_version')} y aquí "
        f"hay {sklearn.__version__}. Vuelve a ejecutar train_model.py para evitar errores."
    )

modelo = artefacto["modelo"]
accuracy = artefacto["accuracy"]
linea_base = artefacto["linea_base"]
resumen_campus = artefacto["resumen_campus"].copy()

# Encabezado
st.title("🎓 Predicción de Perfil Académico y Estrategia Educativa (COLPOS)")
st.markdown(
    "Análisis predictivo con datos abiertos de **datos.gob.mx** (*4to Trimestre 2025*) "
    "para orientar becas de posgrado, movilidad internacional e infraestructura científica."
)

# Métricas superiores
col1, col2, col3, col4 = st.columns(4)
col1.metric(
    "Precisión del modelo (validación cruzada)",
    f"{accuracy * 100:.1f}%",
    f"{(accuracy - linea_base) * 100:+.1f} pts vs. línea base ({linea_base * 100:.1f}%)",
)
col2.metric("Registros analizados", f"{artefacto['n_registros']:,}")
col3.metric("Campus evaluados", len(artefacto["campus"]))
col4.metric("Programas académicos", len(artefacto["postgrados"]))

if accuracy <= linea_base:
    st.info(
        "El modelo no supera a la línea base (predecir siempre la clase más frecuente). "
        "Tómalo como una estimación orientativa, no como una predicción confiable."
    )

st.divider()

# Panel lateral con controles de entrada (X)
st.sidebar.header("⚙️ Parámetros de consulta")
campus_sel = st.sidebar.selectbox("Campus", artefacto["campus"])
postgrado_sel = st.sidebar.selectbox("Programa / Postgrado", artefacto["postgrados"])
orientacion_sel = st.sidebar.selectbox("Orientación / Línea", artefacto["orientaciones"])
nacionalidad_sel = st.sidebar.selectbox("Nacionalidad", artefacto["nacionalidades"])

# Predicción en tiempo real
entrada = pd.DataFrame(
    [
        {
            "campus": campus_sel,
            "postgrado": postgrado_sel,
            "orientacion": orientacion_sel,
            "nacionalidad": nacionalidad_sel,
        }
    ]
)

probas = dict(zip(modelo.classes_, modelo.predict_proba(entrada)[0]))
prob_posgrado = probas.get(1, 0.0) * 100
prob_pregrado = probas.get(0, 0.0) * 100
es_pos = prob_posgrado >= prob_pregrado

etiqueta_pred = (
    "Posgrado / Investigación (Maestría o Doctorado)"
    if es_pos
    else "Pregrado / Técnico / Licenciatura"
)

# Resultados de ML y gráficas
izq, der = st.columns([1.1, 1.4])

with izq:
    st.subheader("🔮 Resultado del modelo predictivo")
    st.success(f"**Perfil predicho:** {etiqueta_pred}")

    m1, m2 = st.columns(2)
    m1.metric("Prob. Posgrado", f"{prob_posgrado:.1f}%")
    m2.metric("Prob. Pregrado/Técnico", f"{prob_pregrado:.1f}%")

    niveles = ["Pregrado / Técnico", "Posgrado / Investigación"]
    fig_prob = px.bar(
        x=niveles,
        y=[prob_pregrado, prob_posgrado],
        labels={"x": "Nivel de formación", "y": "Probabilidad (%)"},
        title="Distribución de probabilidad (predict_proba)",
        color=niveles,
        color_discrete_sequence=["#60a5fa", "#8b5cf6"],
    )
    fig_prob.update_layout(showlegend=False, height=300)
    st.plotly_chart(fig_prob, width="stretch")

with der:
    st.subheader("📊 Panorama en datos.gob.mx")
    resumen_campus["Nivel"] = resumen_campus["es_posgrado"].map(
        {1: "Posgrado", 0: "Pregrado/Técnico"}
    )
    fig_campus = px.bar(
        resumen_campus,
        x="campus",
        y="registros",
        color="Nivel",
        barmode="group",
        title="Registros por campus y nivel académico",
        color_discrete_sequence=["#8b5cf6", "#34d399"],
    )
    fig_campus.update_layout(height=395)
    st.plotly_chart(fig_campus, width="stretch")

st.divider()

# Integración con Groq API
st.subheader("🤖 Recomendaciones estratégicas y de impacto social (Groq AI)")

if st.button("✨ Generar estrategia educativa con IA", type="primary"):
    api_key = leer_api_key()
    if not api_key:
        st.error("Falta configurar 'GROQ_API_KEY' en .streamlit/secrets.toml o en Streamlit Cloud.")
    else:
        with st.spinner("Consultando modelo activo en Groq..."):
            try:
                client = Groq(api_key=api_key, timeout=30)
                modelo_activo = obtener_modelo_groq_activo(api_key)

                prompt = f"""
Eres un asesor de políticas públicas educativas en México especializado en datos abiertos (datos.gob.mx).
Con base en la siguiente estimación de Machine Learning sobre matrícula del Colegio de Postgraduados (COLPOS):
- Campus: {campus_sel}
- Programa: {postgrado_sel}
- Orientación: {orientacion_sel}
- Nacionalidad del estudiante: {nacionalidad_sel}
- Perfil estimado por el modelo: {etiqueta_pred} (probabilidad: {max(prob_posgrado, prob_pregrado):.1f}%)

Genera una propuesta ejecutiva breve en español con 3 puntos concretos:
1. Asignación de becas y apoyos económicos (por ejemplo SECIHTI, antes CONAHCYT, o movilidad internacional si es extranjero).
2. Fortalecimiento de infraestructura y vinculación científica según la orientación agrícola/tecnológica.
3. Impacto social regional esperado en la zona del campus {campus_sel}.
"""

                respuesta = client.chat.completions.create(
                    model=modelo_activo,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.5,
                )

                st.caption(f"Modelo Groq utilizado: `{modelo_activo}`")
                st.markdown(respuesta.choices[0].message.content)
            except Exception as e:
                st.error(f"Error al conectar con Groq API: {e}")
