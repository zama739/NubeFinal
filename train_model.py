"""Entrena el modelo de perfil académico (posgrado vs. pregrado/técnico) con datos del COLPOS.

Cambios respecto a la versión anterior:
- Se elimina la variable `total`: es la matrícula del campus (un solo valor por campus),
  así que repite la información de `campus` y no describe al estudiante.
- Se agrupan los registros idénticos (el CSV tiene ~92% de filas repetidas). La división
  entrenamiento/prueba se hace sobre combinaciones ÚNICAS, para que una misma fila no
  quede en ambos conjuntos y la precisión no se infle.
- Se pondera por número de registros, de modo que el modelo respeta cuántos alumnos
  hay en cada combinación.
- Se evalúa con validación cruzada (no un solo 80/20) y se reporta una línea base (siempre predecir la clase mayoritaria) para interpretar la precisión.
- Se guarda un artefacto ligero (sin el DataFrame completo) con la versión de scikit-learn.
"""
import sys
import unicodedata
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("total_alumnos_4to_tri_25.csv")
SALIDA = Path("modelo_educacion.pkl")
FEATURES = ["campus", "postgrado", "orientacion", "nacionalidad"]


def limpiar_texto(texto: str) -> str:
    texto = " ".join(str(texto).split())  # quita espacios dobles y de los extremos
    sin_acentos = "".join(
        c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn"
    )
    return sin_acentos.title()


NACIONALIDADES = {
    "Cuba": "Cubana",
    "Colombia": "Colombiana",
    "Haiti": "Haitiana",
    "Peru": "Peruana",
    "Ecuador": "Ecuatoriana",
    "Nicaragua": "Nicaraguense",
    "Bolivia": "Boliviana",
    "Uruguay": "Uruguaya",
    "Nigeria": "Nigeriana",
    "Republica Dominicana": "Dominicana",
    "Brasil": "Brasilena",
    "Costa Rica": "Costarricense",
    "Honduras": "Hondurena",
    "E. U. America": "Estadounidense",
}


def es_posgrado(grado: str) -> int:
    return int(any(k in grado for k in ("Doctorado", "Maestria", "Especial")))


# 1. Carga y limpieza
df = pd.read_csv(CSV)
for col in ["campus", "grado_academico", "postgrado", "orientacion", "nacionalidad"]:
    df[col] = df[col].apply(limpiar_texto)
df["nacionalidad"] = df["nacionalidad"].replace(NACIONALIDADES)
df = df.drop(columns=["periodicidad", "total"], errors="ignore").dropna()

# 2. Variable objetivo: 1 = Posgrado, 0 = Pregrado/Técnico
df["es_posgrado"] = df["grado_academico"].apply(es_posgrado)

# 3. Combinaciones únicas con su número de registros
unico = (
    df.groupby(FEATURES + ["es_posgrado"]).size().reset_index(name="n")
)
# Si una misma combinación aparece con ambas clases, el modelo verá las dos con su peso.
print(f"Registros: {len(df):,} | combinaciones únicas: {len(unico):,}")

X = unico[FEATURES]
y = unico["es_posgrado"]
w = unico["n"]

# 4. Pipeline
modelo = Pipeline(
    steps=[
        ("preprocesador", ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore"), FEATURES)]
        )),
        ("clasificador", RandomForestClassifier(n_estimators=200, random_state=42)),
    ]
)

# 5. Evaluación: validación cruzada estratificada (5 pliegues x 5 repeticiones) sobre
#    combinaciones únicas. Con solo ~100 combinaciones, un único 80/20 sería muy ruidoso.
accs, bases = [], []
for semilla in range(5):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=semilla)
    for tr, te in skf.split(X, y):
        m = clone(modelo)
        m.fit(X.iloc[tr], y.iloc[tr], clasificador__sample_weight=w.iloc[tr])
        pred = m.predict(X.iloc[te])
        accs.append(accuracy_score(y.iloc[te], pred, sample_weight=w.iloc[te]))
        mayoritaria = int(y.iloc[tr].mode()[0])
        bases.append(accuracy_score(y.iloc[te], [mayoritaria] * len(te), sample_weight=w.iloc[te]))

acc_ponderada = float(sum(accs) / len(accs))
base_ponderada = float(sum(bases) / len(bases))
print(f"Precisión (validación cruzada, ponderada por registros): {acc_ponderada * 100:.2f}%")
print(f"Línea base (siempre la clase mayoritaria):              {base_ponderada * 100:.2f}%")
if acc_ponderada <= base_ponderada:
    print("AVISO: el modelo no supera la línea base; las variables disponibles aportan poca señal.")

# 6. Entrenamiento final con todos los datos y exportación
modelo.fit(X, y, clasificador__sample_weight=w)

resumen_campus = (
    df.groupby(["campus", "es_posgrado"]).size().reset_index(name="registros")
)

artefacto = {
    "modelo": modelo,
    "accuracy": acc_ponderada,
    "linea_base": base_ponderada,
    "n_registros": len(df),
    "campus": sorted(df["campus"].unique().tolist()),
    "postgrados": sorted(df["postgrado"].unique().tolist()),
    "orientaciones": sorted(df["orientacion"].unique().tolist()),
    "nacionalidades": sorted(df["nacionalidad"].unique().tolist()),
    "resumen_campus": resumen_campus,
    "sklearn_version": sklearn.__version__,
}
joblib.dump(artefacto, SALIDA)
print(f"Archivo '{SALIDA}' exportado (scikit-learn {sklearn.__version__}).")
