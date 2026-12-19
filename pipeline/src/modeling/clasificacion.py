"""
Clasificador de misoginia en letras (P1 y P3): línea base, regresión logística,
árbol CART podado, bosque aleatorio, Naive Bayes multinomial, SVM lineal y
boosting sobre TF-IDF, comparados con validación cruzada por artista.

El conjunto de prueba se aparta antes de entrenar. `ejecutar_clasificacion` no lo
usa; solo lo toca `evaluar_prueba`, que se corre una vez, cuando el modelo y el
umbral ya quedaron decididos después del checkpoint con el stakeholder.

Este script se ejecuta desde pipeline/ con:
    python -m src.modeling.clasificacion
    python -m src.modeling.clasificacion --evaluar-prueba
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

sys.path.append(str(Path(__file__).resolve().parents[2]))

from config.parametros import CLASIFICACION, SEMILLA  # noqa: E402
from config.rutas import RUTA_GRAPHS_E3, RUTA_MODELADO, RUTA_RESULTADOS_E3, ruta_letras  # noqa: E402
from src.eda.estilo import COLORES, REFERENCIA, aplicar_estilo, estilo_serie  # noqa: E402
from src.modeling.corpus import arreglos, escribir_muestra, leer_corpus  # noqa: E402
from src.modeling.figuras import guardar_figura  # noqa: E402
from src.modeling.particion import pliegues_validacion, separar_prueba  # noqa: E402
from src.registro import registrar_etapa, seccion  # noqa: E402

UMBRAL_OMISION = 0.5
UMBRALES = np.round(np.arange(0.05, 0.96, 0.01), 2)
PALABRAS_FIGURA = 15
# Canciones mínimas para reportar un macrogénero por separado.
CANCIONES_MINIMAS_GENERO = 40


def a_denso(matriz: object) -> np.ndarray:
    """Convierte la matriz dispersa del TF-IDF en una densa, que es lo que acepta el boosting.

    Args:
        matriz (object): matriz dispersa de scipy.

    Returns:
        np.ndarray: la misma matriz, densa.
    """
    return matriz.toarray()


def con_texto(estimador: object) -> Pipeline:
    """Antepone el vocabulario TF-IDF de palabras y pares a un estimador.

    Args:
        estimador (object): clasificador de scikit-learn sin ajustar.

    Returns:
        Pipeline: vocabulario y clasificador, que se ajustan juntos en cada pliegue.
    """
    return make_pipeline(
        TfidfVectorizer(min_df=CLASIFICACION["frecuencia_minima"], ngram_range=(1, CLASIFICACION["ngramas"]),
                        max_features=CLASIFICACION["rasgos_maximos"], sublinear_tf=True), estimador)


def modelos_candidatos() -> dict[str, list[tuple[str, Pipeline]]]:
    """Declara la línea base y los modelos con sus hiperparámetros.

    El vocabulario va dentro de cada modelo, así que en cada pliegue se ajusta
    solo con las canciones de entrenamiento.

    Returns:
        dict[str, list[tuple[str, Pipeline]]]: por modelo, la descripción y el
            estimador de cada combinación.
    """
    return {
        "línea base": [("predice según la frecuencia de clases",
                        con_texto(DummyClassifier(strategy="stratified", random_state=SEMILLA)))],
        "regresión logística": [
            (f"C={c}", con_texto(LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=SEMILLA)))
            for c in CLASIFICACION["regresion_logistica_c"]],
        "árbol CART": [
            (f"poda α={a}", con_texto(DecisionTreeClassifier(ccp_alpha=a, class_weight="balanced", random_state=SEMILLA)))
            for a in CLASIFICACION["arbol_alfa_poda"]],
        "bosque aleatorio": [
            (f"hojas mínimas={h}", con_texto(RandomForestClassifier(
                CLASIFICACION["bosque_arboles"], min_samples_leaf=h, class_weight="balanced_subsample",
                n_jobs=-1, random_state=SEMILLA)))
            for h in CLASIFICACION["bosque_hojas_minimas"]],
        # El modelo de texto que recomienda el capítulo de minería de textos del curso.
        "Naive Bayes multinomial": [
            (f"α={a}", con_texto(MultinomialNB(alpha=a))) for a in CLASIFICACION["naive_bayes_alfa"]],
        # LinearSVC no da probabilidades; la calibración de Platt se aprende dentro del ajuste.
        "SVM lineal": [
            (f"C={c}", con_texto(CalibratedClassifierCV(
                LinearSVC(C=c, class_weight="balanced", random_state=SEMILLA), method="sigmoid", cv=3, ensemble=False)))
            for c in CLASIFICACION["svm_lineal_c"]],
        "boosting": [
            (f"tasa={t}, iteraciones={n}", con_texto(make_pipeline(
                FunctionTransformer(a_denso, accept_sparse=True),
                HistGradientBoostingClassifier(learning_rate=t, max_iter=n, class_weight="balanced",
                                               random_state=SEMILLA))))
            for t, n in CLASIFICACION["boosting_tasa_iteraciones"]],
    }


def medir(y: np.ndarray, probabilidad: np.ndarray, umbral: float) -> dict[str, float]:
    """Calcula las métricas de una predicción.

    Args:
        y (np.ndarray): etiqueta real.
        probabilidad (np.ndarray): probabilidad de ser misógina.
        umbral (float): desde qué probabilidad se marca como misógina.

    Returns:
        dict[str, float]: precisión, recall y F1 de la clase misógina, F1 macro
            (la métrica oficial de MiSonGyny), ROC-AUC y PR-AUC.
    """
    marcada = probabilidad >= umbral
    return {
        "precision": float(precision_score(y, marcada, zero_division=0)),
        "recall": float(recall_score(y, marcada)),
        "f1": float(f1_score(y, marcada)),
        "f1_macro": float(f1_score(y, marcada, average="macro")),
        "roc_auc": float(roc_auc_score(y, probabilidad)),
        "pr_auc": float(average_precision_score(y, probabilidad)),
    }


def validar(modelo: Pipeline, x: np.ndarray, y: np.ndarray,
            pliegues: list[tuple[np.ndarray, np.ndarray]]) -> tuple[list[dict[str, float]], np.ndarray]:
    """Evalúa un modelo con validación cruzada.

    Args:
        modelo (Pipeline): estimador sin ajustar.
        x (np.ndarray): letras de entrenamiento.
        y (np.ndarray): etiquetas de entrenamiento.
        pliegues (list): resultado de `pliegues_validacion`.

    Returns:
        tuple[list[dict[str, float]], np.ndarray]: métricas de cada pliegue y la
            probabilidad de cada canción cuando quedó fuera del ajuste.
    """
    probabilidad = np.zeros(len(y))
    metricas = []
    for ajuste, validacion in pliegues:
        ajustado = clone(modelo).fit(x[ajuste], y[ajuste])
        probabilidad[validacion] = ajustado.predict_proba(x[validacion])[:, 1]
        metricas.append(medir(y[validacion], probabilidad[validacion], UMBRAL_OMISION))
    return metricas, probabilidad


def comparar_modelos(x: np.ndarray, y: np.ndarray, pliegues: list[tuple[np.ndarray, np.ndarray]]
                     ) -> tuple[pl.DataFrame, dict[str, tuple[Pipeline, np.ndarray]]]:
    """Compara todos los candidatos y se queda con la mejor combinación de cada modelo.

    Args:
        x (np.ndarray): letras de entrenamiento.
        y (np.ndarray): etiquetas de entrenamiento.
        pliegues (list): resultado de `pliegues_validacion`.

    Returns:
        tuple: tabla con media y desviación de cada métrica, y por modelo el
            mejor estimador con sus probabilidades fuera de pliegue.
    """
    filas, mejores = [], {}
    for nombre, opciones in modelos_candidatos().items():
        for descripcion, modelo in opciones:
            metricas, probabilidad = validar(modelo, x, y, pliegues)
            fila = {"modelo": nombre, "hiperparametros": descripcion}
            for m in metricas[0]:
                valores = [p[m] for p in metricas]
                fila |= {m: float(np.mean(valores)), f"{m}_de": float(np.std(valores, ddof=1))}
            filas.append(fila)
            if nombre not in mejores or fila["pr_auc"] > mejores[nombre][0]:
                mejores[nombre] = (fila["pr_auc"], modelo, probabilidad, descripcion)
    tabla = pl.DataFrame(filas).with_columns(
        pl.struct("modelo", "hiperparametros").map_elements(
            lambda f: mejores[f["modelo"]][3] == f["hiperparametros"], return_dtype=pl.Boolean).alias("mejor_del_modelo"))
    return tabla, {n: (m[1], m[2]) for n, m in mejores.items()}


def calibrar(modelo: Pipeline, x: np.ndarray, y: np.ndarray, grupos: np.ndarray) -> CalibratedClassifierCV:
    """Ajusta el modelo y corrige sus probabilidades para que sean proporciones reales.

    El modelo balancea las clases, así que sus probabilidades salen infladas. La
    corrección (Platt) se aprende con pliegues por grupo dentro de los mismos datos
    de ajuste. Después, entre las canciones con 70 %, cerca de 7 de 10 son
    misóginas, y el promedio estima el índice sin usar un umbral.

    Args:
        modelo (Pipeline): estimador sin ajustar.
        x (np.ndarray): letras.
        y (np.ndarray): etiquetas.
        grupos (np.ndarray): grupo de cada canción.

    Returns:
        CalibratedClassifierCV: modelo ajustado y calibrado.
    """
    return CalibratedClassifierCV(clone(modelo), method="sigmoid", cv=pliegues_validacion(y, grupos), ensemble=False).fit(x, y)


def probabilidad_calibrada(modelo: Pipeline, x: np.ndarray, y: np.ndarray, grupos: np.ndarray,
                           pliegues: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Calcula la probabilidad calibrada de cada canción cuando quedó fuera del ajuste.

    Args:
        modelo (Pipeline): estimador sin ajustar.
        x (np.ndarray): letras de entrenamiento.
        y (np.ndarray): etiquetas de entrenamiento.
        grupos (np.ndarray): grupos de entrenamiento.
        pliegues (list): resultado de `pliegues_validacion`.

    Returns:
        np.ndarray: probabilidades.
    """
    probabilidad = np.zeros(len(y))
    for ajuste, validacion in pliegues:
        probabilidad[validacion] = calibrar(modelo, x[ajuste], y[ajuste], grupos[ajuste]).predict_proba(x[validacion])[:, 1]
    return probabilidad


def tabla_indice(y: np.ndarray, probabilidad: np.ndarray, generos: np.ndarray, umbral: float) -> pl.DataFrame:
    """Compara el índice real con el estimado, en total y por macrogénero.

    Args:
        y (np.ndarray): etiquetas.
        probabilidad (np.ndarray): probabilidades calibradas fuera de pliegue.
        generos (np.ndarray): macrogénero de cada canción.
        umbral (float): umbral de la lista de canciones.

    Returns:
        pl.DataFrame: por grupo, canciones, proporción real, proporción marcada
            con el umbral, promedio de probabilidades, y precisión, recall y tasa
            de falsos positivos de la lista.
    """
    filas = []
    for grupo in ["total", *sorted(set(generos))]:
        dentro = np.ones(len(y), dtype=bool) if grupo == "total" else generos == grupo
        if dentro.sum() < CANCIONES_MINIMAS_GENERO:
            continue
        real, p = y[dentro], probabilidad[dentro]
        marcada = p >= umbral
        filas.append({
            "grupo": grupo, "canciones": int(dentro.sum()), "real": float(real.mean()),
            "con_umbral": float(marcada.mean()), "con_probabilidades": float(p.mean()),
            "precision": float(real[marcada].mean()) if marcada.any() else None,
            "recall": float(marcada[real == 1].mean()), "falsos_positivos": float(marcada[real == 0].mean()),
        })
    return pl.DataFrame(filas)


def figura_indice(tabla: pl.DataFrame, carpeta: Path) -> None:
    """Dibuja por género el índice real y sus dos estimaciones.

    Args:
        tabla (pl.DataFrame): resultado de `tabla_indice`.
        carpeta (Path): carpeta de destino.
    """
    aplicar_estilo()
    orden = tabla.sort("real")
    fig, eje = plt.subplots(figsize=(7.5, 0.55 * orden.height + 1.4))
    posiciones = list(range(orden.height))
    series = [("real", "real (etiqueta humana)", COLORES[0], "o"),
              ("con_probabilidades", "promedio de probabilidades", COLORES[2], "^"),
              ("con_umbral", "contando las marcadas", COLORES[1], "s")]
    extremos = orden.select(minimo=pl.min_horizontal([s[0] for s in series]), maximo=pl.max_horizontal([s[0] for s in series]))
    eje.hlines(posiciones, extremos["minimo"], extremos["maximo"], color=REFERENCIA, linewidth=1, zorder=1)
    for columna, nombre, color, marca in series:
        eje.scatter(orden[columna], posiciones, color=color, marker=marca, s=60, label=nombre, zorder=2)
    eje.set_yticks(posiciones, [f"{g} ({n:,})" for g, n in orden.select("grupo", "canciones").iter_rows()])
    eje.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    eje.set(xlabel="Canciones misóginas", xlim=(-0.03, 1))
    eje.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3, fontsize=9)
    guardar_figura(fig, carpeta, "indice_por_genero")


def tabla_umbrales(y: np.ndarray, probabilidad: np.ndarray) -> pl.DataFrame:
    """Mide el efecto de mover el umbral, con el costo de cada error de config.yaml.

    Args:
        y (np.ndarray): etiquetas.
        probabilidad (np.ndarray): probabilidades fuera de pliegue.

    Returns:
        pl.DataFrame: una fila por umbral.
    """
    filas = []
    for umbral in UMBRALES:
        vn, fp, fn, vp = confusion_matrix(y, probabilidad >= umbral, labels=[0, 1]).ravel()
        filas.append({
            "umbral": float(umbral), "falsos_positivos": int(fp), "falsos_negativos": int(fn), "marcadas": int(vp + fp),
            "precision": float(vp / (vp + fp)) if vp + fp else None, "recall": float(vp / (vp + fn)),
            "costo": float(fp * CLASIFICACION["costo_falso_positivo"] + fn * CLASIFICACION["costo_falso_negativo"]),
        })
    return pl.DataFrame(filas)


def elegir_umbral(tabla: pl.DataFrame) -> float:
    """Toma el umbral de menor costo; si hay empate, el más alto.

    Args:
        tabla (pl.DataFrame): resultado de `tabla_umbrales`.

    Returns:
        float: umbral.
    """
    return float(tabla.sort(["costo", "umbral"], descending=[False, True])["umbral"][0])


def importancia(modelo: CalibratedClassifierCV) -> pl.DataFrame:
    """Obtiene cuánto pesa cada palabra en el modelo ajustado.

    Args:
        modelo (CalibratedClassifierCV): resultado de `calibrar`.

    Returns:
        pl.DataFrame: `rasgo` y `peso`; en la regresión el signo dice hacia qué
            clase empuja y en el bosque no hay signo.
    """
    ajustado = modelo.calibrated_classifiers_[0].estimator
    vocabulario, estimador = ajustado[0], ajustado[-1]
    pesos = estimador.coef_[0] if hasattr(estimador, "coef_") else estimador.feature_importances_
    return pl.DataFrame({"rasgo": vocabulario.get_feature_names_out().tolist(), "peso": np.asarray(pesos, dtype=float)}).sort(
        "peso", descending=True)


def figura_clases(y: np.ndarray, carpeta: Path) -> None:
    """Dibuja cuántas canciones hay de cada clase.

    Args:
        y (np.ndarray): etiquetas de todo el corpus.
        carpeta (Path): carpeta de destino.
    """
    aplicar_estilo()
    fig, eje = plt.subplots(figsize=(7, 2.4))
    conteos = [int((y == 0).sum()), int((y == 1).sum())]
    barras = eje.barh(["No misógina", "Misógina"], conteos, color=[REFERENCIA, COLORES[1]], height=0.6)
    eje.bar_label(barras, [f"{c:,} ({c / len(y):.0%})" for c in conteos], padding=4)
    eje.set(xlabel="Canciones con letra", xlim=(0, max(conteos) * 1.2))
    eje.grid(axis="y", visible=False)
    guardar_figura(fig, carpeta, "clases")


def figura_curvas(y: np.ndarray, mejores: dict[str, tuple[Pipeline, np.ndarray]], carpeta: Path) -> None:
    """Dibuja la curva de precisión y recall de cada modelo en validación.

    Args:
        y (np.ndarray): etiquetas de entrenamiento.
        mejores (dict): resultado de `comparar_modelos`.
        carpeta (Path): carpeta de destino.
    """
    aplicar_estilo()
    fig, eje = plt.subplots(figsize=(7, 4.5))
    for i, (nombre, (_, probabilidad)) in enumerate((n, v) for n, v in mejores.items() if n != "línea base"):
        precision, recall, _ = precision_recall_curve(y, probabilidad)
        eje.plot(recall[:-1], precision[:-1], color=COLORES[i], linestyle=estilo_serie(i)["linestyle"],
                 label=f"{nombre} (PR-AUC {average_precision_score(y, probabilidad):.2f})")
    eje.axhline(y.mean(), color=REFERENCIA, linestyle=":", label=f"al azar ({y.mean():.2f})")
    eje.set(xlabel="Recall", ylabel="Precisión", ylim=(0, 1.02), xlim=(0, 1))
    eje.legend(loc="lower left")
    guardar_figura(fig, carpeta, "curvas_pr_validacion")


def figura_umbral(tabla: pl.DataFrame, umbral: float, carpeta: Path) -> None:
    """Dibuja precisión, recall y costo según el umbral.

    Args:
        tabla (pl.DataFrame): resultado de `tabla_umbrales`.
        umbral (float): umbral elegido.
        carpeta (Path): carpeta de destino.
    """
    aplicar_estilo()
    fig, (arriba, abajo) = plt.subplots(2, 1, figsize=(7, 5.4), sharex=True)
    for i, (columna, nombre) in enumerate([("precision", "precisión"), ("recall", "recall")]):
        arriba.plot(tabla["umbral"], tabla[columna], color=COLORES[i], linestyle=estilo_serie(i)["linestyle"], label=nombre)
    abajo.plot(tabla["umbral"], tabla["costo"], color=COLORES[6])
    for eje in (arriba, abajo):
        eje.axvline(UMBRAL_OMISION, color=REFERENCIA, linestyle=":", label="por omisión (0.50)")
        eje.axvline(umbral, color=COLORES[7], linestyle="--", label=f"menor costo ({umbral:.2f})")
    arriba.set(ylabel="Proporción")
    arriba.legend(ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9)
    abajo.set(xlabel="Umbral de decisión",
              ylabel=f"Costo ({CLASIFICACION['costo_falso_positivo']}·FP + {CLASIFICACION['costo_falso_negativo']}·FN)")
    guardar_figura(fig, carpeta, "umbral")


def figura_importancia(tabla: pl.DataFrame, carpeta: Path) -> None:
    """Dibuja las palabras que más pesan; a cada lado si el modelo tiene signo.

    Args:
        tabla (pl.DataFrame): resultado de `importancia`.
        carpeta (Path): carpeta de destino.
    """
    aplicar_estilo()
    con_signo = tabla["peso"].min() < 0
    elegidas = pl.concat([tabla.head(PALABRAS_FIGURA), tabla.tail(PALABRAS_FIGURA)]) if con_signo else tabla.head(PALABRAS_FIGURA)
    fig, eje = plt.subplots(figsize=(7, 7 if con_signo else 4.5))
    eje.barh(elegidas["rasgo"].to_list(), elegidas["peso"].to_list(),
             color=[COLORES[1] if p > 0 else REFERENCIA for p in elegidas["peso"]])
    eje.invert_yaxis()
    eje.grid(axis="y", visible=False)
    eje.set_xlabel("Peso en el modelo (positivo: empuja hacia misógina)" if con_signo else "Importancia (sin signo)")
    guardar_figura(fig, carpeta, "importancia")


def ejecutar_clasificacion(corpus: pl.DataFrame | None = None, salida: Path = RUTA_RESULTADOS_E3,
                           imagenes: Path = RUTA_GRAPHS_E3, modelos: Path = RUTA_MODELADO) -> dict:
    """Aparta la prueba, compara modelos en validación, elige umbral y guarda todo.

    Args:
        corpus (pl.DataFrame | None): corpus; None lee MiSonGyny con sus letras
            y actualiza la muestra del repositorio.
        salida (Path): carpeta de tablas y métricas.
        imagenes (Path): carpeta de figuras.
        modelos (Path): carpeta local del modelo ajustado.

    Returns:
        dict: métricas de validación, las mismas de metrics_validacion.json.
    """
    seccion("Clasificación")
    if corpus is None:
        corpus = leer_corpus()
        escribir_muestra(corpus)
    x, y, grupos = arreglos(corpus)
    prueba = separar_prueba(y, grupos)
    assert not set(grupos[prueba]) & set(grupos[~prueba]), "un grupo quedó en entrenamiento y en prueba"
    x_e, y_e, grupos_e = x[~prueba], y[~prueba], grupos[~prueba]
    pliegues = pliegues_validacion(y_e, grupos_e)
    print(f"Entrenamiento: {len(y_e):,} ({y_e.mean():.1%} misóginas); prueba apartada: {prueba.sum():,} ({y[prueba].mean():.1%})")

    tabla, mejores = comparar_modelos(x_e, y_e, pliegues)
    nombre = max((n for n in mejores if n != "línea base"),
                 key=lambda n: tabla.filter(pl.col("modelo") == n)["pr_auc"].max())
    modelo = mejores[nombre][0]
    probabilidad = probabilidad_calibrada(modelo, x_e, y_e, grupos_e, pliegues)
    umbrales = tabla_umbrales(y_e, probabilidad)
    umbral = elegir_umbral(umbrales)
    modelo = calibrar(modelo, x_e, y_e, grupos_e)
    indice = tabla_indice(y_e, probabilidad, corpus["macrogenero"].to_numpy()[~prueba], umbral)
    pesos = importancia(modelo)

    metricas = {
        "semilla": SEMILLA,
        "particion": {
            "canciones": len(y), "grupos": len(set(grupos)), "grupo_mayor": int(np.bincount(grupos).max()),
            "entrenamiento": len(y_e), "entrenamiento_misoginas": int(y_e.sum()),
            "prueba": int(prueba.sum()), "prueba_misoginas": int(y[prueba].sum()),
        },
        "modelo": nombre,
        "hiperparametros": tabla.filter((pl.col("modelo") == nombre) & pl.col("mejor_del_modelo"))["hiperparametros"][0],
        "umbral": umbral,
        "indice": {c: indice[c][0] for c in ("real", "con_umbral", "con_probabilidades")},
        "validacion_umbral_omision": medir(y_e, probabilidad, UMBRAL_OMISION),
        "validacion_umbral_elegido": medir(y_e, probabilidad, umbral),
    }
    for carpeta in (salida, modelos):
        carpeta.mkdir(parents=True, exist_ok=True)
    tabla.write_csv(salida / "modelos_validacion.csv")
    umbrales.write_csv(salida / "umbrales.csv")
    indice.write_csv(salida / "indice_por_genero.csv")
    pesos.head(50).write_csv(salida / "importancia.csv")
    (salida / "metrics_validacion.json").write_text(json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8")
    joblib.dump(modelo, modelos / "modelo.joblib")
    figura_clases(y, imagenes)
    figura_curvas(y_e, mejores, imagenes)
    figura_umbral(umbrales, umbral, imagenes)
    figura_importancia(pesos, imagenes)
    figura_indice(indice, imagenes)
    with pl.Config(tbl_rows=20, tbl_cols=20, tbl_width_chars=220, float_precision=3):
        print(tabla, umbrales.filter(pl.col("umbral") == umbral), indice)
    print(json.dumps(metricas, ensure_ascii=False, indent=2))
    registrar_etapa("clasificacion", "modelo", len(y), len(y_e), f"{nombre}, umbral {umbral:.2f}; prueba sin usar")
    return metricas


def clasificacion_o_aviso() -> None:
    """Corre la clasificación si las letras están en esta computadora.

    Las letras no se suben por derechos de autor, así que en un clon limpio no
    existen: ahí se conservan los resultados del repositorio y se avisa cómo
    descargarlas.
    """
    if ruta_letras("corpus").exists():
        ejecutar_clasificacion()
        return
    print("Clasificación omitida: faltan las letras. Para descargarlas (solo uso local):\n"
          "    python -m src.ingestion.collection.lrclib --origen corpus\n"
          "El modo --sample sí entrena, con las huellas de palabras del repositorio.")


def evaluar_prueba() -> dict[str, float]:
    """Evalúa una sola vez el modelo final en el conjunto de prueba.

    Se niega a correr si ya hay un resultado, para que la prueba no se use para
    elegir nada.

    Returns:
        dict[str, float]: métricas en prueba con el umbral elegido.
    """
    destino = RUTA_RESULTADOS_E3 / "metrics_prueba.json"
    if destino.exists():
        raise RuntimeError(f"{destino.name} ya existe: la prueba se evalúa una sola vez")
    validacion = json.loads((RUTA_RESULTADOS_E3 / "metrics_validacion.json").read_text(encoding="utf-8"))
    x, y, grupos = arreglos(leer_corpus())
    prueba = separar_prueba(y, grupos)
    if int(prueba.sum()) != validacion["particion"]["prueba"]:
        raise RuntimeError("el corpus cambió desde que se entrenó el modelo; hay que volver a entrenar")
    probabilidad = joblib.load(RUTA_MODELADO / "modelo.joblib").predict_proba(x[prueba])[:, 1]
    metricas = medir(y[prueba], probabilidad, validacion["umbral"])
    metricas["indice_real"] = float(y[prueba].mean())
    metricas["indice_estimado"] = float(probabilidad.mean())
    metricas["matriz_confusion"] = confusion_matrix(y[prueba], probabilidad >= validacion["umbral"]).tolist()
    destino.write_text(json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metricas, ensure_ascii=False, indent=2))
    return metricas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clasificador de misoginia en letras.")
    parser.add_argument("--evaluar-prueba", action="store_true", help="evalúa el modelo final en prueba (una sola vez)")
    if parser.parse_args().evaluar_prueba:
        evaluar_prueba()
    else:
        ejecutar_clasificacion()
