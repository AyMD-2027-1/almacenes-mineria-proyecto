"""
Tipo de misoginia en letras (P3 y P4): sexualización, violencia u odio, que
corresponden a la violencia sexual, física y psicológica de la LGAMVLV.

Es un segundo paso sobre el clasificador de misoginia. El modelo de tipo se
entrena solo con canciones misóginas (tarea 2 de MiSonGyny) y responde: si esta
canción fuera misógina, ¿de qué tipo sería? El índice de cada tipo es el
promedio de P(misógina) × P(tipo | misógina), con ambas probabilidades
calibradas, así que los tres tipos suman el índice de misoginia.

Usa la misma partición por artista que `clasificacion`; el conjunto de prueba
solo lo toca `evaluar_prueba`, una vez.

Este script se ejecuta desde pipeline/ con:
    python -m src.modeling.tipo
    python -m src.modeling.tipo --evaluar-prueba
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

sys.path.append(str(Path(__file__).resolve().parents[2]))

from config.parametros import CATEGORIAS_MISONGYNY, SEMILLA, TIPO  # noqa: E402
from config.rutas import RUTA_GRAPHS_E3, RUTA_MODELADO, RUTA_RESULTADOS_E3, ruta_letras  # noqa: E402
from src.eda.estilo import COLORES, FONDO, REFERENCIA, TINTA, aplicar_estilo  # noqa: E402
from src.modeling.clasificacion import (  # noqa: E402
    CANCIONES_MINIMAS_GENERO,
    con_texto,
    modelos_candidatos,
    probabilidad_calibrada,
)
from src.modeling.corpus import arreglos, leer_corpus  # noqa: E402
from src.modeling.figuras import guardar_figura  # noqa: E402
from src.modeling.particion import pliegues_validacion, separar_prueba  # noqa: E402
from src.registro import registrar_etapa, seccion  # noqa: E402

TIPOS = ["S", "V", "H"]
NOMBRES = {t: CATEGORIAS_MISONGYNY[t]["categoria"] for t in TIPOS}
LIMITE_PROBABILIDAD = 1e-4


def modelos_tipo() -> dict[str, list[tuple[str, Pipeline]]]:
    """Declara la línea base y los modelos de tipo con sus hiperparámetros.

    Returns:
        dict[str, list[tuple[str, Pipeline]]]: por modelo, la descripción y el
            estimador de cada combinación.
    """
    return {
        "línea base": [("predice según la frecuencia de cada tipo",
                        con_texto(DummyClassifier(strategy="stratified", random_state=SEMILLA)))],
        "regresión logística": [
            (f"C={c}", con_texto(LogisticRegression(C=c, class_weight="balanced", max_iter=3000, random_state=SEMILLA)))
            for c in TIPO["regresion_logistica_c"]],
        "árbol CART": [
            (f"poda α={a}", con_texto(DecisionTreeClassifier(ccp_alpha=a, class_weight="balanced", random_state=SEMILLA)))
            for a in TIPO["arbol_alfa_poda"]],
        "bosque aleatorio": [
            (f"hojas mínimas={h}", con_texto(RandomForestClassifier(
                TIPO["bosque_arboles"], min_samples_leaf=h, class_weight="balanced_subsample", n_jobs=-1,
                random_state=SEMILLA)))
            for h in TIPO["bosque_hojas_minimas"]],
    }


def en_orden(modelo: object, x: np.ndarray) -> np.ndarray:
    """Predice la probabilidad de cada tipo con las columnas en el orden de TIPOS.

    Args:
        modelo (object): clasificador ajustado.
        x (np.ndarray): letras o rasgos.

    Returns:
        np.ndarray: una fila por canción y una columna por tipo.
    """
    clases = list(modelo.classes_)
    return modelo.predict_proba(x)[:, [clases.index(t) for t in TIPOS]]


def validar_tipo(modelo: Pipeline, x: np.ndarray, tipo: np.ndarray, misogina: np.ndarray,
                 pliegues: list[tuple[np.ndarray, np.ndarray]]) -> tuple[list[dict[str, float]], np.ndarray]:
    """Evalúa un modelo de tipo con los pliegues del clasificador de misoginia.

    En cada pliegue se ajusta con las canciones misóginas de entrenamiento y
    predice todas las de validación, porque el índice necesita el tipo de cada
    canción aunque no sea misógina. Las métricas se miden solo en las misóginas,
    que son las que tienen un tipo.

    Args:
        modelo (Pipeline): estimador sin ajustar.
        x (np.ndarray): letras de entrenamiento.
        tipo (np.ndarray): etiqueta de tipo ("NR" si no es misógina).
        misogina (np.ndarray): 1 si la canción es misógina.
        pliegues (list): resultado de `pliegues_validacion`.

    Returns:
        tuple[list[dict[str, float]], np.ndarray]: F1 macro y exactitud de cada
            pliegue, y la probabilidad de cada tipo fuera de pliegue.
    """
    probabilidad = np.zeros((len(tipo), len(TIPOS)))
    metricas = []
    for ajuste, validacion in pliegues:
        ajuste = ajuste[misogina[ajuste] == 1]
        ajustado = clone(modelo).fit(x[ajuste], tipo[ajuste])
        probabilidad[validacion] = en_orden(ajustado, x[validacion])
        medidas = validacion[misogina[validacion] == 1]
        prediccion = np.array(TIPOS)[probabilidad[medidas].argmax(axis=1)]
        metricas.append({"f1_macro": float(f1_score(tipo[medidas], prediccion, labels=TIPOS, average="macro")),
                         "exactitud": float(accuracy_score(tipo[medidas], prediccion))})
    return metricas, probabilidad


def comparar_tipos(x: np.ndarray, tipo: np.ndarray, misogina: np.ndarray, pliegues: list[tuple[np.ndarray, np.ndarray]]
                   ) -> tuple[pl.DataFrame, dict[str, tuple[Pipeline, np.ndarray]]]:
    """Valida cada combinación de modelo e hiperparámetros.

    Args:
        x (np.ndarray): letras de entrenamiento.
        tipo (np.ndarray): etiqueta de tipo.
        misogina (np.ndarray): 1 si la canción es misógina.
        pliegues (list): resultado de `pliegues_validacion`.

    Returns:
        tuple[pl.DataFrame, dict]: media y desviación de cada métrica por
            combinación, y por modelo su mejor estimador con sus probabilidades.
    """
    filas, mejores = [], {}
    for nombre, opciones in modelos_tipo().items():
        for descripcion, modelo in opciones:
            metricas, probabilidad = validar_tipo(modelo, x, tipo, misogina, pliegues)
            tabla = pl.DataFrame(metricas)
            fila = {"modelo": nombre, "hiperparametros": descripcion}
            for columna in tabla.columns:
                fila[columna], fila[f"{columna}_de"] = float(tabla[columna].mean()), float(tabla[columna].std())
            filas.append(fila)
            if nombre not in mejores or fila["f1_macro"] > mejores[nombre][0]:
                mejores[nombre] = (fila["f1_macro"], modelo, probabilidad, descripcion)
    tabla = pl.DataFrame(filas).with_columns(
        pl.struct("modelo", "hiperparametros").map_elements(
            lambda f: mejores[f["modelo"]][3] == f["hiperparametros"], return_dtype=pl.Boolean).alias("mejor_del_modelo"))
    return tabla, {n: (m[1], m[2]) for n, m in mejores.items()}


def rasgos_calibracion(probabilidad: np.ndarray) -> np.ndarray:
    """Pasa las probabilidades de tipo a logaritmos para calibrarlas.

    Args:
        probabilidad (np.ndarray): probabilidad de cada tipo.

    Returns:
        np.ndarray: logaritmo de cada probabilidad, recortada para evitar infinitos.
    """
    return np.log(np.clip(probabilidad, LIMITE_PROBABILIDAD, 1))


def calibrar_tipo(probabilidad: np.ndarray, tipo: np.ndarray, misogina: np.ndarray,
                  pliegues: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Calibra las probabilidades de tipo fuera de pliegue.

    El modelo balanceado separa mejor los tipos pero exagera los menos
    frecuentes. Una regresión logística multinomial sobre sus logaritmos
    devuelve probabilidades que sí reflejan cuántas canciones hay de cada tipo.
    En cada pliegue se ajusta solo con los otros, para no usar la etiqueta de
    una canción en su propia probabilidad.

    Args:
        probabilidad (np.ndarray): probabilidad fuera de pliegue del modelo elegido.
        tipo (np.ndarray): etiqueta de tipo.
        misogina (np.ndarray): 1 si la canción es misógina.
        pliegues (list): resultado de `pliegues_validacion`.

    Returns:
        np.ndarray: probabilidad calibrada de cada tipo.
    """
    rasgos = rasgos_calibracion(probabilidad)
    calibrada = np.zeros_like(probabilidad)
    for ajuste, validacion in pliegues:
        ajuste = ajuste[misogina[ajuste] == 1]
        calibrador = LogisticRegression(max_iter=3000, random_state=SEMILLA).fit(rasgos[ajuste], tipo[ajuste])
        calibrada[validacion] = en_orden(calibrador, rasgos[validacion])
    return calibrada


def tabla_clases(tipo: np.ndarray, probabilidad: np.ndarray, misogina: np.ndarray) -> pl.DataFrame:
    """Mide precisión y recall de cada tipo con la clase más probable.

    Args:
        tipo (np.ndarray): etiqueta de tipo.
        probabilidad (np.ndarray): probabilidad fuera de pliegue sin calibrar.
        misogina (np.ndarray): 1 si la canción es misógina.

    Returns:
        pl.DataFrame: una fila por tipo.
    """
    real = tipo[misogina == 1]
    prediccion = np.array(TIPOS)[probabilidad[misogina == 1].argmax(axis=1)]
    precision, recall, f1, canciones = precision_recall_fscore_support(real, prediccion, labels=TIPOS, zero_division=0)
    return pl.DataFrame({
        "tipo": TIPOS, "nombre": [NOMBRES[t] for t in TIPOS],
        "violencia": [CATEGORIAS_MISONGYNY[t]["tipo_lgamvlv"] for t in TIPOS], "canciones": canciones.tolist(),
        "precision": precision.tolist(), "recall": recall.tolist(), "f1": f1.tolist(),
    })


def tabla_indice_tipo(misogina_estimada: np.ndarray, probabilidad: np.ndarray, tipo: np.ndarray,
                      generos: np.ndarray) -> pl.DataFrame:
    """Compara, por tipo y macrogénero, la proporción real con la estimada.

    También calcula la estimación ingenua de repartir el índice de misoginia con
    la mezcla de tipos del entrenamiento, igual en todos los géneros: el modelo
    de tipo solo vale la pena si se equivoca menos que ella.

    Args:
        misogina_estimada (np.ndarray): P(misógina) calibrada de cada canción.
        probabilidad (np.ndarray): P(tipo | misógina) calibrada de cada canción.
        tipo (np.ndarray): etiqueta de tipo.
        generos (np.ndarray): macrogénero de cada canción.

    Returns:
        pl.DataFrame: por grupo y tipo, canciones, proporción real, estimada y
            con mezcla fija.
    """
    mezcla = np.array([(tipo[tipo != "NR"] == t).mean() for t in TIPOS])
    filas = []
    for grupo in ["total", *sorted(set(generos))]:
        dentro = np.ones(len(tipo), dtype=bool) if grupo == "total" else generos == grupo
        if dentro.sum() < CANCIONES_MINIMAS_GENERO:
            continue
        for i, t in enumerate(TIPOS):
            filas.append({
                "grupo": grupo, "tipo": t, "nombre": NOMBRES[t], "canciones": int(dentro.sum()),
                "real": float((tipo[dentro] == t).mean()),
                "estimado": float((misogina_estimada[dentro] * probabilidad[dentro, i]).mean()),
                "mezcla_fija": float(misogina_estimada[dentro].mean() * mezcla[i]),
            })
    return pl.DataFrame(filas).with_columns(
        (pl.col("estimado") - pl.col("real")).abs().alias("error"),
        (pl.col("mezcla_fija") - pl.col("real")).abs().alias("error_mezcla_fija"),
    )


def palabras_por_tipo(ajustado: Pipeline) -> pl.DataFrame:
    """Lista las palabras con más peso hacia cada tipo en el modelo final.

    Solo aplica a modelos lineales; para otros devuelve una tabla vacía.

    Args:
        ajustado (Pipeline): vocabulario y clasificador ajustados.

    Returns:
        pl.DataFrame: por tipo, las palabras o pares con mayor peso, en orden.
    """
    clasificador = ajustado[-1]
    if not hasattr(clasificador, "coef_"):
        return pl.DataFrame(schema={"tipo": pl.String, "nombre": pl.String, "orden": pl.Int64, "rasgo": pl.String,
                                    "peso": pl.Float64})
    rasgos = ajustado[0].get_feature_names_out()
    filas = []
    for t in TIPOS:
        pesos = clasificador.coef_[list(clasificador.classes_).index(t)]
        for orden, i in enumerate(np.argsort(pesos)[::-1][:TIPO["palabras_por_tipo"]], start=1):
            filas.append({"tipo": t, "nombre": NOMBRES[t], "orden": orden, "rasgo": str(rasgos[i]), "peso": float(pesos[i])})
    return pl.DataFrame(filas)


def deteccion_por_tipo(misogina_estimada: np.ndarray, tipo: np.ndarray, umbral: float) -> pl.DataFrame:
    """Mide qué tanto detecta el modelo binario cada tipo de misoginia.

    Args:
        misogina_estimada (np.ndarray): P(misógina) calibrada fuera de pliegue.
        tipo (np.ndarray): etiqueta de tipo ("NR" si no es misógina).
        umbral (float): umbral elegido del modelo binario.

    Returns:
        pl.DataFrame: por tipo, canciones, proporción marcada con el umbral y
            probabilidad media de ser misógina.
    """
    filas = []
    for t in [*TIPOS, "NR"]:
        dentro = tipo == t
        filas.append({"tipo": t, "nombre": NOMBRES.get(t, "no misógina"), "canciones": int(dentro.sum()),
                      "marcadas": float((misogina_estimada[dentro] >= umbral).mean()),
                      "probabilidad_media": float(misogina_estimada[dentro].mean())})
    return pl.DataFrame(filas)


def f1_cuatro_clases(misogina_estimada: np.ndarray, probabilidad: np.ndarray, tipo: np.ndarray, umbral: float,
                     pliegues: list[tuple[np.ndarray, np.ndarray]]) -> list[float]:
    """Mide el sistema de dos pasos como la tarea 2 de MiSonGyny 2025, con cuatro clases.

    Una canción es "NR" si su probabilidad de ser misógina queda bajo el umbral;
    si no, toma el tipo más probable.

    Args:
        misogina_estimada (np.ndarray): P(misógina) calibrada fuera de pliegue.
        probabilidad (np.ndarray): probabilidad de tipo sin calibrar.
        tipo (np.ndarray): etiqueta de tipo.
        umbral (float): umbral elegido del modelo binario.
        pliegues (list): resultado de `pliegues_validacion`.

    Returns:
        list[float]: F1 macro de cada pliegue.
    """
    prediccion = np.where(misogina_estimada >= umbral, np.array(TIPOS)[probabilidad.argmax(axis=1)], "NR")
    return [float(f1_score(tipo[v], prediccion[v], labels=["NR", *TIPOS], average="macro")) for _, v in pliegues]


def figura_confusion(tipo: np.ndarray, probabilidad: np.ndarray, misogina: np.ndarray, carpeta: Path) -> None:
    """Dibuja la matriz de confusión de los tipos, en proporción de cada fila.

    Args:
        tipo (np.ndarray): etiqueta de tipo.
        probabilidad (np.ndarray): probabilidad fuera de pliegue sin calibrar.
        misogina (np.ndarray): 1 si la canción es misógina.
        carpeta (Path): carpeta de destino.
    """
    aplicar_estilo()
    real = tipo[misogina == 1]
    matriz = confusion_matrix(real, np.array(TIPOS)[probabilidad[misogina == 1].argmax(axis=1)], labels=TIPOS)
    proporcion = matriz / matriz.sum(axis=1, keepdims=True)
    fig, eje = plt.subplots(figsize=(5.6, 4.4))
    eje.imshow(proporcion, cmap=LinearSegmentedColormap.from_list("azul", [FONDO, COLORES[0]]), vmin=0, vmax=1)
    for i in range(len(TIPOS)):
        for j in range(len(TIPOS)):
            eje.text(j, i, f"{proporcion[i, j]:.0%}\n({matriz[i, j]})", ha="center", va="center", fontsize=9,
                     color="white" if proporcion[i, j] > 0.55 else TINTA)
    etiquetas = [NOMBRES[t] for t in TIPOS]
    eje.set_xticks(range(len(TIPOS)), etiquetas)
    eje.set_yticks(range(len(TIPOS)), [f"{n} ({c})" for n, c in zip(etiquetas, matriz.sum(axis=1))])
    eje.set(xlabel="Tipo predicho", ylabel="Tipo real (etiqueta humana)")
    eje.grid(False)
    guardar_figura(fig, carpeta, "tipo_confusion")


def figura_indice_tipo(tabla: pl.DataFrame, carpeta: Path) -> None:
    """Dibuja por tipo y macrogénero la proporción real y sus dos estimaciones.

    Args:
        tabla (pl.DataFrame): resultado de `tabla_indice_tipo`.
        carpeta (Path): carpeta de destino.
    """
    aplicar_estilo()
    grupos = tabla.filter(pl.col("tipo") == TIPOS[0]).sort("real")["grupo"].to_list()
    fig, ejes = plt.subplots(1, len(TIPOS), figsize=(10, 0.5 * len(grupos) + 1.8), sharey=True)
    series = [("real", "real (etiqueta humana)", COLORES[0], "o"), ("estimado", "modelo de tipo", COLORES[2], "^"),
              ("mezcla_fija", "misma mezcla en todos los géneros", COLORES[1], "s")]
    for eje, t in zip(ejes, TIPOS):
        parte = tabla.filter(pl.col("tipo") == t)
        valores = {c: [parte.filter(pl.col("grupo") == g)[c][0] for g in grupos] for c, *_ in series}
        posiciones = range(len(grupos))
        eje.hlines(posiciones, np.min(list(valores.values()), axis=0), np.max(list(valores.values()), axis=0),
                   color=REFERENCIA, linewidth=1, zorder=1)
        for columna, nombre, color, marca in series:
            eje.scatter(valores[columna], posiciones, color=color, marker=marca, s=50, label=nombre, zorder=2)
        eje.set_title(f"{NOMBRES[t]} ({CATEGORIAS_MISONGYNY[t]['tipo_lgamvlv']})", fontsize=10)
        eje.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=None))
        eje.set_xlim(left=-0.005)
    ejes[0].set_yticks(range(len(grupos)), grupos)
    ejes[1].set_xlabel("Canciones de ese tipo")
    ejes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncols=3, fontsize=9)
    guardar_figura(fig, carpeta, "indice_tipo_por_genero")


def ejecutar_tipo(corpus: pl.DataFrame | None = None, salida: Path = RUTA_RESULTADOS_E3,
                  imagenes: Path = RUTA_GRAPHS_E3, modelos: Path = RUTA_MODELADO) -> dict:
    """Compara modelos de tipo en validación, calibra el elegido y estima el índice por tipo.

    Necesita el resultado de `ejecutar_clasificacion` en la misma carpeta, porque
    el índice por tipo parte de la probabilidad de ser misógina.

    Args:
        corpus (pl.DataFrame | None): corpus; None lee MiSonGyny con sus letras.
        salida (Path): carpeta de tablas y métricas.
        imagenes (Path): carpeta de figuras.
        modelos (Path): carpeta local de los modelos ajustados.

    Returns:
        dict: métricas de validación, las mismas de metrics_tipo_validacion.json.
    """
    seccion("Tipo de misoginia")
    corpus = leer_corpus() if corpus is None else corpus
    x, y, grupos = arreglos(corpus)
    tipo = corpus["tipo"].to_numpy()
    prueba = separar_prueba(y, grupos)
    x_e, y_e, grupos_e, tipo_e = x[~prueba], y[~prueba], grupos[~prueba], tipo[~prueba]
    assert set(tipo_e[y_e == 1]) <= set(TIPOS), "hay canciones misóginas sin tipo"
    pliegues = pliegues_validacion(y_e, grupos_e)

    tabla, mejores = comparar_tipos(x_e, tipo_e, y_e, pliegues)
    nombre = max((n for n in mejores if n != "línea base"),
                 key=lambda n: tabla.filter(pl.col("modelo") == n)["f1_macro"].max())
    modelo, probabilidad = mejores[nombre]
    calibrada = calibrar_tipo(probabilidad, tipo_e, y_e, pliegues)

    binario = json.loads((salida / "metrics_validacion.json").read_text(encoding="utf-8"))
    modelo_binario = dict(modelos_candidatos()[binario["modelo"]])[binario["hiperparametros"]]
    misogina_estimada = probabilidad_calibrada(modelo_binario, x_e, y_e, grupos_e, pliegues)
    indice = tabla_indice_tipo(misogina_estimada, calibrada, tipo_e, corpus["macrogenero"].to_numpy()[~prueba])
    clases = tabla_clases(tipo_e, probabilidad, y_e)
    deteccion = deteccion_por_tipo(misogina_estimada, tipo_e, binario["umbral"])
    cuatro = f1_cuatro_clases(misogina_estimada, probabilidad, tipo_e, binario["umbral"], pliegues)

    final = clone(modelo).fit(x_e[y_e == 1], tipo_e[y_e == 1])
    calibrador = LogisticRegression(max_iter=3000, random_state=SEMILLA).fit(
        rasgos_calibracion(probabilidad[y_e == 1]), tipo_e[y_e == 1])
    generos = indice.filter(pl.col("grupo") != "total")
    metricas = {
        "modelo": nombre,
        "hiperparametros": tabla.filter((pl.col("modelo") == nombre) & pl.col("mejor_del_modelo"))["hiperparametros"][0],
        "canciones_misoginas": int(y_e.sum()),
        "tipos": {t: int((tipo_e == t).sum()) for t in TIPOS},
        "f1_macro": float(tabla.filter((pl.col("modelo") == nombre) & pl.col("mejor_del_modelo"))["f1_macro"][0]),
        "error_indice_por_genero": float(generos["error"].mean()),
        "error_indice_por_genero_maximo": float(generos["error"].max()),
        "error_mezcla_fija_por_genero": float(generos["error_mezcla_fija"].mean()),
        "error_mezcla_fija_por_genero_maximo": float(generos["error_mezcla_fija"].max()),
        "f1_macro_cuatro_clases": float(np.mean(cuatro)),
        "f1_macro_cuatro_clases_de": float(np.std(cuatro, ddof=1)),
        "umbral_binario": binario["umbral"],
    }
    for carpeta in (salida, modelos):
        carpeta.mkdir(parents=True, exist_ok=True)
    tabla.write_csv(salida / "tipo_modelos_validacion.csv")
    palabras_por_tipo(final).write_csv(salida / "tipo_palabras.csv")
    clases.write_csv(salida / "tipo_clases.csv")
    deteccion.write_csv(salida / "tipo_deteccion.csv")
    indice.write_csv(salida / "indice_tipo_por_genero.csv")
    (salida / "metrics_tipo_validacion.json").write_text(json.dumps(metricas, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
    joblib.dump({"modelo": final, "calibrador": calibrador}, modelos / "modelo_tipo.joblib")
    figura_confusion(tipo_e, probabilidad, y_e, imagenes)
    figura_indice_tipo(indice, imagenes)
    with pl.Config(tbl_rows=40, tbl_cols=12, tbl_width_chars=220, float_precision=3):
        print(tabla, clases, indice)
    print(json.dumps(metricas, ensure_ascii=False, indent=2))
    registrar_etapa("tipo", "modelo", len(y), int(y_e.sum()), f"{nombre}, F1 macro {metricas['f1_macro']:.2f}; prueba sin usar")
    return metricas


def tipo_o_aviso() -> None:
    """Corre el modelo de tipo si las letras están en esta computadora."""
    if ruta_letras("corpus").exists():
        ejecutar_tipo()
        return
    print("Tipo de misoginia omitido: faltan las letras (ver la etapa clasificacion).")


def predecir_tipo(ajustado: dict, x: np.ndarray) -> np.ndarray:
    """Calcula la probabilidad calibrada de cada tipo con el modelo guardado.

    Args:
        ajustado (dict): contenido de modelo_tipo.joblib.
        x (np.ndarray): letras.

    Returns:
        np.ndarray: P(tipo | misógina), una columna por tipo.
    """
    return en_orden(ajustado["calibrador"], rasgos_calibracion(en_orden(ajustado["modelo"], x)))


def evaluar_prueba() -> dict:
    """Evalúa una sola vez el modelo de tipo en el conjunto de prueba.

    Returns:
        dict: F1 macro, métricas por tipo y el índice real y estimado de cada tipo.
    """
    destino = RUTA_RESULTADOS_E3 / "metrics_tipo_prueba.json"
    if destino.exists():
        raise RuntimeError(f"{destino.name} ya existe: la prueba se evalúa una sola vez")
    corpus = leer_corpus()
    x, y, grupos = arreglos(corpus)
    tipo = corpus["tipo"].to_numpy()
    prueba = separar_prueba(y, grupos)
    ajustado = joblib.load(RUTA_MODELADO / "modelo_tipo.joblib")
    probabilidad = predecir_tipo(ajustado, x[prueba])
    sin_calibrar = en_orden(ajustado["modelo"], x[prueba])
    misogina_estimada = joblib.load(RUTA_MODELADO / "modelo.joblib").predict_proba(x[prueba])[:, 1]
    misoginas = y[prueba] == 1
    prediccion = np.array(TIPOS)[sin_calibrar[misoginas].argmax(axis=1)]
    metricas = {
        "f1_macro": float(f1_score(tipo[prueba][misoginas], prediccion, labels=TIPOS, average="macro")),
        "clases": tabla_clases(tipo[prueba], sin_calibrar, y[prueba]).to_dicts(),
        "indice": {t: {"real": float((tipo[prueba] == t).mean()),
                       "estimado": float((misogina_estimada * probabilidad[:, i]).mean())} for i, t in enumerate(TIPOS)},
    }
    destino.write_text(json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metricas, ensure_ascii=False, indent=2))
    return metricas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tipo de misoginia en letras.")
    parser.add_argument("--evaluar-prueba", action="store_true", help="evalúa el modelo de tipo en prueba (una sola vez)")
    if parser.parse_args().evaluar_prueba:
        evaluar_prueba()
    else:
        ejecutar_tipo()
