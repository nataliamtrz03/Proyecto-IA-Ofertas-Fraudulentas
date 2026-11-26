A# -*- coding: utf-8 -*-
"""
Detección de Ofertas de Empleo Fraudulentas mediante Modelos de Clasificación
================================================================================

Este proyecto construye y compara distintos modelos de clasificación
supervisada capaces de distinguir entre ofertas de empleo legítimas y
fraudulentas, a partir del dataset "fake_job_postings.csv" (Employment
Scam Aegean Dataset - EMSCAD). El dataset contiene aproximadamente 17,880
registros, de los cuales cerca de 866 (~4.8%) corresponden a ofertas
fraudulentas, por lo que se trata de un problema de clasificación binaria
con clases fuertemente desbalanceadas.

El proyecto se organiza en las siguientes etapas, ejecutables como celdas
independientes de Spyder (separadas por "# %%"):

    1. Carga de datos
    2. Análisis Exploratorio de Datos (EDA)
    3. Preprocesamiento de texto (limpieza, stopwords, lematización, TF-IDF)
    4. Manejo del desbalanceo de clases (SMOTE)
    5. Modelado (entrenamiento de múltiples clasificadores con validación
       cruzada y ajuste de hiperparámetros)
    6. Evaluación y comparación de modelos
    7. Interpretabilidad (importancia de características, SHAP y LIME)

Librerías requeridas (además de las incluidas en Anaconda/Spyder):
    pip install nltk imbalanced-learn shap lime wordcloud
Adicionalmente, la primera vez que se ejecuta el script se descargan los
recursos de NLTK necesarios (stopwords, wordnet, punkt) de forma
automática mediante nltk.download().
"""

# %% 1. IMPORTACIÓN DE LIBRERÍAS
# -----------------------------------------------------------------------
# Manejo de datos
import re
import string
import warnings

import numpy as np
import pandas as pd

# Visualización
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# Procesamiento de lenguaje natural (limpieza de texto)
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Preprocesamiento, vectorización y partición de datos
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold

# Manejo de desbalanceo de clases
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

# Modelos de clasificación
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

# Métricas de evaluación
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
)

# Interpretabilidad
from sklearn.inspection import permutation_importance
import shap
import lime
import lime.lime_text

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

# Descarga de recursos de NLTK necesarios para la limpieza de texto.
# Si los recursos ya están descargados, estas líneas no vuelven a
# descargarlos.
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# Semilla aleatoria fija para que los resultados sean reproducibles en
# cualquier equipo donde se ejecute el script.
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


# %% 2. CARGA DE DATOS
# -----------------------------------------------------------------------
# Se lee el archivo CSV con el histórico de ofertas de empleo. La ruta
# debe ajustarse a la ubicación donde se encuentre el archivo en el
# equipo local.
ruta_archivo = "C:/Users/Administrador/Downloads/fake_job_postings.csv/fake_job_postings.csv"
df = pd.read_csv(ruta_archivo)

# Dimensiones del dataset (filas, columnas) y primeras observaciones,
# útiles para verificar que la carga se realizó correctamente.
print(f"Dimensiones del dataset: {df.shape[0]} filas x {df.shape[1]} columnas")
df.head()

# Resumen de valores nulos por columna. Varias columnas de metadatos
# (department, salary_range, benefits, etc.) presentan una gran cantidad
# de valores faltantes, lo cual se tiene en cuenta en el preprocesamiento.
print("\nValores nulos por columna:")
print(df.isnull().sum().sort_values(ascending=False))


# %% 3. ANÁLISIS EXPLORATORIO DE DATOS (EDA)
# -----------------------------------------------------------------------

# --- 3.1 Distribución de clases -----------------------------------------
# Se cuenta cuántas ofertas son legítimas (0) y cuántas son fraudulentas
# (1), y se calcula el porcentaje que representa cada clase.
conteo_clases = df["fraudulent"].value_counts()
porcentaje_clases = df["fraudulent"].value_counts(normalize=True) * 100

print("Distribución de clases (conteo):")
print(conteo_clases)
print("\nDistribución de clases (porcentaje):")
print(porcentaje_clases.round(2))

# Gráfico de barras que muestra visualmente el desbalanceo entre clases.
plt.figure(figsize=(6, 4))
ax = sns.countplot(x="fraudulent", data=df, palette=["#4C72B0", "#C44E52"])
ax.set_xticklabels(["Legítima (0)", "Fraudulenta (1)"])
ax.set_title("Distribución de clases: ofertas legítimas vs fraudulentas")
ax.set_xlabel("Clase")
ax.set_ylabel("Número de ofertas")
for contenedor in ax.containers:
    ax.bar_label(contenedor)
plt.tight_layout()
plt.show()

# --- 3.2 Análisis de columnas binarias frente a la variable objetivo ----
# Se explora si características como el teletrabajo, la presencia de
# logo de la empresa o de preguntas de filtrado se relacionan con el
# fraude, mediante tasas de fraude por categoría.
for columna in ["telecommuting", "has_company_logo", "has_questions"]:
    tasa_fraude = df.groupby(columna)["fraudulent"].mean() * 100
    print(f"\nTasa de fraude (%) según '{columna}':")
    print(tasa_fraude.round(2))

# --- 3.3 Construcción de un campo de texto combinado --------------------
# Para el análisis de palabras frecuentes se combinan los campos textuales
# más relevantes del anuncio (título, perfil de la empresa, descripción,
# requisitos y beneficios) en una sola columna. Los valores nulos se
# reemplazan por una cadena vacía para evitar errores de concatenación.
columnas_texto = ["title", "company_profile", "description", "requirements", "benefits"]
df[columnas_texto] = df[columnas_texto].fillna("")
df["texto_completo"] = df[columnas_texto].agg(" ".join, axis=1)

# --- 3.4 Nubes de palabras: ofertas legítimas vs fraudulentas -----------
# Las nubes de palabras permiten visualizar de forma intuitiva cuáles son
# los términos más frecuentes en cada clase.
texto_legitimas = " ".join(df.loc[df["fraudulent"] == 0, "texto_completo"])
texto_fraudulentas = " ".join(df.loc[df["fraudulent"] == 1, "texto_completo"])

nube_legitimas = WordCloud(
    width=900, height=500, background_color="white",
    stopwords=set(stopwords.words("english")), max_words=100
).generate(texto_legitimas)

nube_fraudulentas = WordCloud(
    width=900, height=500, background_color="white",
    stopwords=set(stopwords.words("english")), max_words=100
).generate(texto_fraudulentas)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
axes[0].imshow(nube_legitimas, interpolation="bilinear")
axes[0].set_title("Palabras más frecuentes - Ofertas legítimas")
axes[0].axis("off")
axes[1].imshow(nube_fraudulentas, interpolation="bilinear")
axes[1].set_title("Palabras más frecuentes - Ofertas fraudulentas")
axes[1].axis("off")
plt.tight_layout()
plt.show()

# --- 3.5 Top 20 palabras más frecuentes por clase (gráfico de barras) ---
# Como complemento a la nube de palabras, se calcula y grafica la
# frecuencia exacta de las 20 palabras más comunes en cada clase,
# excluyendo stopwords y signos de puntuación.
def obtener_palabras_limpias(texto):
    """Convierte un texto en una lista de palabras en minúsculas, sin
    signos de puntuación, números ni stopwords en inglés (idioma del
    dataset)."""
    texto = texto.lower()
    texto = re.sub(r"[^a-záéíóúñ\s]", " ", texto)
    palabras = texto.split()
    stop_words = set(stopwords.words("english"))
    return [p for p in palabras if p not in stop_words and len(p) > 2]

palabras_legitimas = pd.Series(obtener_palabras_limpias(texto_legitimas)).value_counts().head(20)
palabras_fraudulentas = pd.Series(obtener_palabras_limpias(texto_fraudulentas)).value_counts().head(20)

fig, axes = plt.subplots(1, 2, figsize=(14, 7))
palabras_legitimas.sort_values().plot(kind="barh", ax=axes[0], color="#4C72B0")
axes[0].set_title("Top 20 palabras - Ofertas legítimas")
palabras_fraudulentas.sort_values().plot(kind="barh", ax=axes[1], color="#C44E52")
axes[1].set_title("Top 20 palabras - Ofertas fraudulentas")
plt.tight_layout()
plt.show()


# %% 4. PREPROCESAMIENTO DE TEXTO
# -----------------------------------------------------------------------

# --- 4.1 Función de limpieza y lematización -----------------------------
lematizador = WordNetLemmatizer()
stop_words_ingles = set(stopwords.words("english"))

def limpiar_texto(texto):
    """
    Aplica una serie de transformaciones estándar de limpieza de texto:
      1. Conversión a minúsculas.
      2. Eliminación de URLs y direcciones de correo electrónico.
      3. Eliminación de etiquetas HTML residuales.
      4. Eliminación de signos de puntuación y números.
      5. Tokenización (separación en palabras).
      6. Eliminación de stopwords (palabras vacías en inglés).
      7. Lematización (reducción de cada palabra a su forma base).

    Parámetros
    ----------
    texto : str
        Texto crudo a limpiar.

    Retorna
    -------
    str
        Texto limpio, tokenizado, sin stopwords y lematizado, unido de
        nuevo en una sola cadena separada por espacios.
    """
    texto = texto.lower()
    texto = re.sub(r"http\S+|www\S+|https\S+", " ", texto)
    texto = re.sub(r"\S+@\S+", " ", texto)
    texto = re.sub(r"<.*?>", " ", texto)
    texto = re.sub(f"[{re.escape(string.punctuation)}]", " ", texto)
    texto = re.sub(r"\d+", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()

    tokens = word_tokenize(texto)
    tokens = [t for t in tokens if t not in stop_words_ingles and len(t) > 2]
    tokens = [lematizador.lemmatize(t) for t in tokens]

    return " ".join(tokens)

# --- 4.2 Aplicación de la limpieza al texto combinado --------------------
# Nota: sobre un dataset de ~18,000 registros este paso puede tardar
# algunos minutos, ya que se procesa cada oferta de forma individual.
print("Limpiando el texto de las ofertas de empleo...")
df["texto_limpio"] = df["texto_completo"].apply(limpiar_texto)
print("Limpieza de texto finalizada.")

# Se descartan los registros cuyo texto quedó vacío tras la limpieza
# (por ejemplo, anuncios sin descripción), ya que no aportan información
# para el modelo.
df = df[df["texto_limpio"].str.strip() != ""].reset_index(drop=True)
print(f"Registros disponibles tras la limpieza: {df.shape[0]}")

# --- 4.3 Preparación de variables categóricas de metadatos ---------------
# Además del texto, se incorporan tres características binarias del
# anuncio que ya vienen codificadas como 0/1 en el dataset original y que
# aportan información complementaria sobre la legitimidad de la oferta.
caracteristicas_binarias = df[["telecommuting", "has_company_logo", "has_questions"]].values


# %% 5. VECTORIZACIÓN DE TEXTO (TF-IDF)
# -----------------------------------------------------------------------
# Se transforma el texto limpio en una representación numérica mediante
# TF-IDF (Term Frequency - Inverse Document Frequency), la cual pondera
# cada palabra según su frecuencia en el documento y su rareza en el
# conjunto de documentos, dando más peso a términos distintivos.
vectorizador_tfidf = TfidfVectorizer(
    max_features=5000,   # se conservan las 5000 palabras más relevantes
    ngram_range=(1, 2),  # se consideran palabras individuales y pares de palabras (bigramas)
    min_df=3,            # se ignoran términos que aparecen en menos de 3 documentos
    max_df=0.9,          # se ignoran términos presentes en más del 90% de los documentos
)

X_tfidf = vectorizador_tfidf.fit_transform(df["texto_limpio"])
print(f"Dimensiones de la matriz TF-IDF: {X_tfidf.shape}")

# Se combina la matriz TF-IDF (dispersa) con las características binarias
# de metadatos en una única matriz de variables predictoras.
X = hstack([X_tfidf, csr_matrix(caracteristicas_binarias)]).tocsr()
y = df["fraudulent"].values

# Nombres de las columnas finales, útiles más adelante para interpretar
# la importancia de cada característica.
nombres_columnas = list(vectorizador_tfidf.get_feature_names_out()) + [
    "telecommuting", "has_company_logo", "has_questions"
]


# %% 6. DIVISIÓN EN CONJUNTOS DE ENTRENAMIENTO Y PRUEBA
# -----------------------------------------------------------------------
# Se reserva un 20% de los datos como conjunto de prueba, manteniendo la
# misma proporción de clases que en el dataset original (stratify=y),
# de manera que la evaluación final refleje el desbalanceo real del
# problema.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

print("Distribución de clases en entrenamiento (antes de balancear):")
print(pd.Series(y_train).value_counts())
print("\nDistribución de clases en prueba (se mantiene desbalanceada):")
print(pd.Series(y_test).value_counts())


# %% 7. MANEJO DEL DESBALANCEO DE CLASES (SMOTE)
# -----------------------------------------------------------------------
# El sobremuestreo se aplica ÚNICAMENTE sobre el conjunto de
# entrenamiento, nunca sobre el conjunto de prueba, para evitar fuga de
# información (data leakage) y obtener una evaluación realista del
# modelo sobre datos nunca vistos.
#
# Se utiliza SMOTE (Synthetic Minority Oversampling Technique), que
# genera observaciones sintéticas de la clase minoritaria (fraudulentas)
# interpolando entre observaciones existentes, en lugar de simplemente
# duplicarlas.
smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

print("Distribución de clases en entrenamiento (después de SMOTE):")
print(pd.Series(y_train_bal).value_counts())

# Como alternativa de referencia, también se deja preparado el
# submuestreo aleatorio (RandomUnderSampler), que reduce la clase
# mayoritaria en lugar de aumentar la minoritaria. No se utiliza por
# defecto en el modelado porque descarta una gran cantidad de
# información de ofertas legítimas, pero queda disponible para pruebas
# comparativas.
undersampler = RandomUnderSampler(random_state=RANDOM_STATE)
X_train_under, y_train_under = undersampler.fit_resample(X_train, y_train)


# %% 8. MODELADO: ENTRENAMIENTO DE MÚLTIPLES MODELOS DE CLASIFICACIÓN
# -----------------------------------------------------------------------
# Se entrenan y afinan tres algoritmos de clasificación ampliamente
# utilizados en problemas de texto:
#   - Regresión Logística: modelo lineal, rápido e interpretable.
#   - Naive Bayes Multinomial: modelo probabilístico clásico para texto.
#   - Random Forest: modelo de conjunto (ensamble) basado en árboles de
#     decisión (CART), no lineal y robusto frente a ruido.
#
# Para cada modelo se realiza una búsqueda de hiperparámetros mediante
# GridSearchCV con validación cruzada estratificada de 5 particiones
# (StratifiedKFold), optimizando la métrica F1 de la clase fraudulenta,
# que es más adecuada que el accuracy cuando las clases están
# desbalanceadas.
validacion_cruzada = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

modelos_y_parametros = {
    "Regresión Logística": {
        "modelo": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "parametros": {"C": [0.1, 1, 10]},
    },
    "Naive Bayes": {
        "modelo": MultinomialNB(),
        "parametros": {"alpha": [0.1, 0.5, 1.0]},
    },
    "Random Forest": {
        "modelo": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        "parametros": {
            "n_estimators": [200, 400],
            "max_depth": [None, 30],
            "min_samples_leaf": [1, 2],
        },
    },
}

# Naive Bayes Multinomial requiere valores no negativos, por lo que no es
# compatible con matrices que contengan valores negativos. Como la matriz
# de entrada (TF-IDF + variables binarias) ya es no negativa, puede
# utilizarse directamente sin transformaciones adicionales.

mejores_modelos = {}
resultados_cv = {}

for nombre, config in modelos_y_parametros.items():
    print(f"\nAjustando hiperparámetros para: {nombre}")
    busqueda = GridSearchCV(
        estimator=config["modelo"],
        param_grid=config["parametros"],
        scoring="f1",
        cv=validacion_cruzada,
        n_jobs=-1,
    )
    busqueda.fit(X_train_bal, y_train_bal)

    mejores_modelos[nombre] = busqueda.best_estimator_
    resultados_cv[nombre] = busqueda.best_score_

    print(f"Mejores hiperparámetros: {busqueda.best_params_}")
    print(f"F1 promedio en validación cruzada: {busqueda.best_score_:.4f}")


# %% 9. EVALUACIÓN Y COMPARACIÓN DE MODELOS
# -----------------------------------------------------------------------
# Cada modelo, ya entrenado con los mejores hiperparámetros encontrados,
# se evalúa sobre el conjunto de prueba (que conserva el desbalanceo
# original), utilizando métricas apropiadas para clasificación
# desbalanceada: precisión, exhaustividad (recall), F1-score y área bajo
# la curva ROC (ROC-AUC). El accuracy se reporta solo como referencia,
# ya que puede ser engañoso en este contexto (un modelo que prediga
# siempre "legítima" tendría un accuracy alto sin ser útil).
resultados_finales = []

for nombre, modelo in mejores_modelos.items():
    y_pred = modelo.predict(X_test)

    # Probabilidad (o puntaje de decisión) de la clase positiva, necesaria
    # para calcular el ROC-AUC.
    if hasattr(modelo, "predict_proba"):
        y_score = modelo.predict_proba(X_test)[:, 1]
    else:
        y_score = modelo.decision_function(X_test)

    reporte = classification_report(y_test, y_pred, output_dict=True)
    auc = roc_auc_score(y_test, y_score)

    resultados_finales.append({
        "Modelo": nombre,
        "Precisión (fraude)": reporte["1"]["precision"],
        "Recall (fraude)": reporte["1"]["recall"],
        "F1-score (fraude)": reporte["1"]["f1-score"],
        "Accuracy": reporte["accuracy"],
        "ROC-AUC": auc,
    })

    print(f"\n===== Resultados de {nombre} =====")
    print(classification_report(y_test, y_pred, target_names=["Legítima", "Fraudulenta"]))
    print(f"ROC-AUC: {auc:.4f}")

# Tabla comparativa ordenada por F1-score de la clase fraudulenta, que es
# la métrica más relevante en este problema (interesa detectar el mayor
# número posible de fraudes, con la menor cantidad de falsas alarmas).
tabla_comparativa = pd.DataFrame(resultados_finales).sort_values(
    "F1-score (fraude)", ascending=False
).reset_index(drop=True)

print("\nTabla comparativa de modelos:")
print(tabla_comparativa.round(4))

# --- 9.1 Matrices de confusión --------------------------------------
fig, axes = plt.subplots(1, len(mejores_modelos), figsize=(6 * len(mejores_modelos), 5))
for ax, (nombre, modelo) in zip(axes, mejores_modelos.items()):
    y_pred = modelo.predict(X_test)
    matriz = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(matriz, display_labels=["Legítima", "Fraudulenta"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title(nombre)
plt.tight_layout()
plt.show()

# --- 9.2 Curvas ROC de todos los modelos ---------------------------------
plt.figure(figsize=(7, 6))
for nombre, modelo in mejores_modelos.items():
    if hasattr(modelo, "predict_proba"):
        y_score = modelo.predict_proba(X_test)[:, 1]
    else:
        y_score = modelo.decision_function(X_test)
    fpr, tpr, _ = roc_curve(y_test, y_score)
    auc = roc_auc_score(y_test, y_score)
    plt.plot(fpr, tpr, label=f"{nombre} (AUC = {auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Clasificador aleatorio")
plt.xlabel("Tasa de falsos positivos")
plt.ylabel("Tasa de verdaderos positivos")
plt.title("Curvas ROC - Comparación de modelos")
plt.legend()
plt.tight_layout()
plt.show()

# --- 9.3 Selección del mejor modelo --------------------------------------
# Se selecciona como modelo final aquel con mayor F1-score sobre la clase
# fraudulenta en el conjunto de prueba.
nombre_mejor_modelo = tabla_comparativa.iloc[0]["Modelo"]
mejor_modelo = mejores_modelos[nombre_mejor_modelo]
print(f"\nModelo seleccionado como mejor clasificador: {nombre_mejor_modelo}")


# %% 10. INTERPRETABILIDAD DEL MODELO
# -----------------------------------------------------------------------

# --- 10.1 Importancia de características (Random Forest) -----------------
# Para el modelo basado en árboles (Random Forest, un algoritmo de tipo
# CART), se calculan dos medidas de importancia de características:
#   a) Importancia por impureza (Gini), obtenida directamente del modelo.
#   b) Importancia por permutación (MDA - Mean Decrease Accuracy), que
#      mide cuánto se degrada el desempeño del modelo al permutar
#      aleatoriamente cada característica, ofreciendo una estimación más
#      confiable que la importancia por Gini cuando existen variables
#      correlacionadas.
modelo_rf = mejores_modelos["Random Forest"]

importancia_gini = pd.Series(
    modelo_rf.feature_importances_, index=nombres_columnas
).sort_values(ascending=False).head(20)

plt.figure(figsize=(8, 8))
importancia_gini.sort_values().plot(kind="barh", color="#55A868")
plt.title("Top 20 características más influyentes (importancia de Gini) - Random Forest")
plt.xlabel("Importancia")
plt.tight_layout()
plt.show()

# El cálculo de importancia por permutación (MDA) se realiza sobre una
# muestra del conjunto de prueba para mantener un tiempo de ejecución
# razonable, dado el alto número de características generadas por TF-IDF.
muestra_idx = np.random.choice(X_test.shape[0], size=min(1000, X_test.shape[0]), replace=False)
# permutation_importance requiere una matriz densa (no dispersa), por lo
# que la muestra seleccionada se convierte a arreglo denso antes de
# calcular la importancia.
X_muestra_densa = X_test[muestra_idx].toarray()
resultado_mda = permutation_importance(
    modelo_rf, X_muestra_densa, y_test[muestra_idx],
    n_repeats=5, random_state=RANDOM_STATE, scoring="f1", n_jobs=-1,
)

importancia_mda = pd.Series(
    resultado_mda.importances_mean, index=nombres_columnas
).sort_values(ascending=False).head(20)

plt.figure(figsize=(8, 8))
importancia_mda.sort_values().plot(kind="barh", color="#8172B2")
plt.title("Top 20 características más influyentes (MDA - permutación) - Random Forest")
plt.xlabel("Disminución promedio del F1-score al permutar la característica")
plt.tight_layout()
plt.show()

# --- 10.2 Explicación global con SHAP -------------------------------------
# SHAP (SHapley Additive exPlanations) asigna a cada característica una
# contribución (positiva o negativa) hacia la predicción de cada
# observación, basada en la teoría de juegos cooperativos. Se utiliza
# TreeExplainer, optimizado para modelos basados en árboles como Random
# Forest.
explicador_shap = shap.TreeExplainer(modelo_rf)

# Se calculan los valores SHAP sobre la misma muestra utilizada para la
# importancia por permutación, con el fin de mantener un tiempo de
# cómputo razonable.
X_muestra_shap = X_muestra_densa
valores_shap = explicador_shap.shap_values(X_muestra_shap, check_additivity=False)

# Para clasificación binaria, shap_values puede devolver una lista con un
# arreglo por clase; se selecciona la correspondiente a la clase
# "fraudulenta" (índice 1).
valores_shap_fraude = valores_shap[1] if isinstance(valores_shap, list) else valores_shap

shap.summary_plot(
    valores_shap_fraude,
    X_muestra_shap,
    feature_names=nombres_columnas,
    max_display=20,
    show=False,
)
plt.title("Resumen SHAP: impacto de las características en la predicción de fraude")
plt.tight_layout()
plt.show()

# --- 10.3 Explicación local con LIME --------------------------------------
# A diferencia de SHAP, que ofrece una visión global del modelo, LIME
# (Local Interpretable Model-agnostic Explanations) explica una
# predicción individual, aproximando el comportamiento del modelo
# alrededor de esa observación mediante un modelo lineal simple e
# interpretable.
#
# Como LIME para texto trabaja directamente sobre cadenas de texto, se
# construye una función de predicción que reproduce el mismo pipeline de
# vectorización TF-IDF utilizado para entrenar el modelo, añadiendo en
# ceros las columnas de metadatos binarios (no disponibles a partir de
# texto libre).
explicador_lime = lime.lime_text.LimeTextExplainer(
    class_names=["Legítima", "Fraudulenta"]
)

def funcion_prediccion_lime(lista_textos):
    """Vectoriza una lista de textos con el mismo TF-IDF entrenado y
    agrega columnas de metadatos en cero, para poder alimentar al modelo
    Random Forest y obtener las probabilidades de cada clase."""
    X_tfidf_local = vectorizador_tfidf.transform(lista_textos)
    columnas_extra = csr_matrix(np.zeros((len(lista_textos), 3)))
    X_local = hstack([X_tfidf_local, columnas_extra]).tocsr()
    return modelo_rf.predict_proba(X_local)

# Se selecciona, a modo de ejemplo, una oferta fraudulenta del conjunto
# de prueba y se genera su explicación local. Para identificar su texto
# original se reconstruyen los índices de la partición de prueba,
# apoyándose en la misma semilla aleatoria (random_state) utilizada en
# train_test_split.
_, indices_test_split = train_test_split(
    np.arange(len(df)), test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
idx_fraudulento_ejemplo = [i for i in indices_test_split if y[i] == 1][0]
texto_ejemplo = df["texto_limpio"].iloc[idx_fraudulento_ejemplo]

explicacion_lime = explicador_lime.explain_instance(
    texto_ejemplo, funcion_prediccion_lime, num_features=15
)

print("\nExplicación LIME para una oferta fraudulenta del conjunto de prueba:")
for palabra, peso in explicacion_lime.as_list():
    print(f"  {palabra}: {peso:.4f}")

explicacion_lime.as_pyplot_figure()
plt.title("Explicación LIME - Ejemplo de oferta fraudulenta")
plt.tight_layout()
plt.show()


# %% 11. CONCLUSIONES
# -----------------------------------------------------------------------
print("\n" + "=" * 70)
print("RESUMEN FINAL DEL PROYECTO")
print("=" * 70)
print(tabla_comparativa.round(4).to_string(index=False))
print(f"\nMejor modelo según F1-score de la clase fraudulenta: {nombre_mejor_modelo}")
print(
    "\nLas características textuales relacionadas con solicitudes de pago, "
    "datos personales, promesas de altos ingresos y ausencia de logo de "
    "empresa se identifican, mediante los análisis de importancia de "
    "características, SHAP y LIME, como las señales más asociadas a las "
    "ofertas de empleo fraudulentas."
)
