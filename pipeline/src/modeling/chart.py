"""
Índice de misoginia de la música que se escucha en México (P1 y P3): aplica los
modelos finales a las letras del Top 200 de Spotify México, 2015–2025.

Cada canción en español recibe P(misógina) y P(tipo | misógina). El índice de un
periodo, género o entidad es el promedio de esas probabilidades ponderado por
streams: la proporción estimada de lo escuchado que es misógino. Las letras en
otros idiomas quedan fuera, porque los modelos se entrenaron en español; su peso
se reporta como cobertura.

Las letras y las probabilidades de cada canción se quedan en local; al
repositorio solo suben los índices agregados.

Este script se ejecuta desde pipeline/ con:
    python -m src.ingestion.collection.lrclib --origen chart
    python -m src.modeling.chart
"""

import json
import re
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.ticker import PercentFormatter

sys.path.append(str(Path(__file__).resolve().parents[2]))

from config.parametros import CHART, CLASIFICACION  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from config.rutas import (  # noqa: E402
    RUTA_CATALOGO_ENTIDADES,
    RUTA_ESTRELLA,
    RUTA_GRAPHS_E3,
    RUTA_LIMPIO_CANCIONES,
    RUTA_LIMPIO_CONSUMO,
    RUTA_MODELADO,
    RUTA_PESOS_ENTIDAD,
    RUTA_RESULTADOS_E3,
    ruta_letras,
)
from src.eda.estilo import COLORES, REFERENCIA, aplicar_estilo, estilo_serie  # noqa: E402
from src.modeling.corpus import arreglos, leer_corpus  # noqa: E402
from src.modeling.particion import separar_prueba  # noqa: E402
from src.modeling.figuras import guardar_figura  # noqa: E402
from src.modeling.tipo import NOMBRES, TIPOS, predecir_tipo  # noqa: E402
from src.registro import registrar_etapa, seccion  # noqa: E402

PALABRA = re.compile(r"[a-záéíóúñü']+")
ESPANOL, INGLES = "español", "inglés"
COLUMNAS_TIPO = [f"p_{t}" for t in TIPOS]


def idioma(letra: str | None) -> str | None:
    """Decide si una letra está en español o en inglés por sus palabras vacías.

    Cuenta cuántas palabras de la letra están en la lista de palabras vacías de
    cada idioma (config.yaml) y elige el que tenga más. Una letra con mezcla de
    los dos, común en el urbano latino, queda en el idioma que predomina.

    Args:
        letra (str | None): letra de la canción.

    Returns:
        str | None: "español", "inglés", o None si no hay letra.
    """
    if not letra:
        return None
    palabras = PALABRA.findall(letra.lower())
    if not palabras:
        return None
    espanol = sum(p in CHART["palabras_espanol"] for p in palabras)
    ingles = sum(p in CHART["palabras_ingles"] for p in palabras)
    return ESPANOL if espanol >= ingles else INGLES


def leer_chart() -> pl.DataFrame:
    """Une el catálogo del chart con sus letras y el idioma de cada una.

    Returns:
        pl.DataFrame: una fila por canción con `track_id`, `artista`,
            `macrogenero`, `en_corpus_misongyny`, `letra`, `palabras` e `idioma`.
    """
    letras = pl.read_parquet(ruta_letras("chart")).rename({"id_cancion": "track_id"})
    chart = pl.read_parquet(RUTA_LIMPIO_CANCIONES).select("track_id", "artista", "macrogenero", "en_corpus_misongyny")
    return chart.join(letras.select("track_id", "letra"), on="track_id", how="left").with_columns(
        pl.col("letra").str.count_matches(r"\w+").fill_null(0).alias("palabras"),
        pl.col("letra").map_elements(idioma, return_dtype=pl.String).alias("idioma"),
    )


def probabilidad_sin_estilo(modelo: CalibratedClassifierCV, letras: np.ndarray) -> np.ndarray:
    """Recalcula P(misógina) anulando el peso de las palabras del habla urbana.

    Es una prueba de sensibilidad: si el índice de un género cambia mucho sin
    esas palabras, su nivel depende del estilo y no del contenido.

    Args:
        modelo (CalibratedClassifierCV): modelo binario final.
        letras (np.ndarray): letras.

    Returns:
        np.ndarray: probabilidad calibrada sin las palabras de estilo.
    """
    calibrado = modelo.calibrated_classifiers_[0]
    vocabulario, regresion = calibrado.estimator[0], calibrado.estimator[-1]
    estilo = set(CHART["palabras_estilo"])
    conservar = np.array([not set(r.split()) & estilo for r in vocabulario.get_feature_names_out()])
    puntaje = vocabulario.transform(letras) @ (regresion.coef_[0] * conservar) + regresion.intercept_[0]
    return calibrado.calibrators[0].predict(puntaje)


def vistas_al_entrenar(letras: np.ndarray) -> np.ndarray:
    """Marca las canciones del chart cuya letra ya estaba en el entrenamiento.

    Usa la misma regla que la partición: similitud coseno de 0.80 o más entre
    letras. Para esas canciones la probabilidad no es una predicción nueva.

    Args:
        letras (np.ndarray): letras del chart.

    Returns:
        np.ndarray: True si la letra es casi igual a una de entrenamiento.
    """
    x, y, grupos = arreglos(leer_corpus())
    entrenamiento = x[~separar_prueba(y, grupos)]
    vocabulario = TfidfVectorizer(sublinear_tf=True).fit(list(entrenamiento) + list(letras))
    similitud = vocabulario.transform(letras) @ vocabulario.transform(entrenamiento).T
    return similitud.max(axis=1).toarray().ravel() >= CLASIFICACION["similitud_duplicado"]


def clasificar(chart: pl.DataFrame) -> pl.DataFrame:
    """Aplica los modelos finales a las canciones en español con letra suficiente.

    Args:
        chart (pl.DataFrame): resultado de `leer_chart`.

    Returns:
        pl.DataFrame: `track_id`, `p_misogina`, la probabilidad de cada tipo
            (p_S, p_V, p_H) ya multiplicada por p_misogina, `p_sin_estilo` y
            `vista_al_entrenar`.
    """
    clasificables = chart.filter((pl.col("idioma") == ESPANOL)
                                 & (pl.col("palabras") >= CLASIFICACION["palabras_minimas"]))
    letras = np.array(clasificables["letra"].to_list(), dtype=object)
    modelo = joblib.load(RUTA_MODELADO / "modelo.joblib")
    misogina = modelo.predict_proba(letras)[:, 1]
    tipos = predecir_tipo(joblib.load(RUTA_MODELADO / "modelo_tipo.joblib"), letras) * misogina[:, None]
    return clasificables.select("track_id").with_columns(
        pl.Series("p_misogina", misogina), *[pl.Series(c, tipos[:, i]) for i, c in enumerate(COLUMNAS_TIPO)],
        pl.Series("p_sin_estilo", probabilidad_sin_estilo(modelo, letras)),
        pl.Series("vista_al_entrenar", vistas_al_entrenar(letras)))


def indice_ponderado(consumo: pl.DataFrame, por: list[str], peso: str = "streams") -> pl.DataFrame:
    """Calcula el índice de misoginia y de cada tipo ponderado por streams.

    Las canciones sin clasificar (otro idioma o sin letra) cuentan para la
    cobertura pero no para el índice.

    Args:
        consumo (pl.DataFrame): una fila por canción y periodo con la columna de
            peso, `p_misogina` (nula si no se clasificó) y las de tipo. Si trae
            `clave_cancion`, las versiones de una misma canción cuentan una vez.
        por (list[str]): columnas por las que se agrupa.
        peso (str): columna que pondera, streams o streams repartidos a una entidad.

    Returns:
        pl.DataFrame: por grupo, streams, cobertura, canciones clasificadas,
            índice de misoginia y de cada tipo.
    """
    clasificada = pl.col("p_misogina").is_not_null()
    con_peso = pl.col(peso).filter(clasificada)
    cancion = (pl.coalesce("clave_cancion", "track_id") if "clave_cancion" in consumo.columns
               else pl.col("track_id"))
    return consumo.group_by(por).agg(
        pl.col(peso).sum().alias("streams"),
        (con_peso.sum() / pl.col(peso).sum()).alias("cobertura"),
        cancion.filter(clasificada).n_unique().alias("canciones"),
        ((pl.col("p_misogina") * pl.col(peso)).filter(clasificada).sum() / con_peso.sum()).alias("indice"),
        *[((pl.col(c) * pl.col(peso)).filter(clasificada).sum() / con_peso.sum()).alias(f"indice_{c[2:]}")
          for c in COLUMNAS_TIPO],
        ((pl.col("p_sin_estilo") * pl.col(peso)).filter(clasificada).sum() / con_peso.sum()).alias("indice_sin_estilo"),
        (pl.col(peso).filter(clasificada & pl.col("vista_al_entrenar")).sum() / con_peso.sum()).alias("vistas_al_entrenar"),
    ).sort(por)


def figura_anual(tabla: pl.DataFrame, carpeta: Path) -> None:
    """Dibuja el índice nacional por año, separado en sus tres tipos.

    Args:
        tabla (pl.DataFrame): índice por año (`indice_ponderado` por `anio`).
        carpeta (Path): carpeta de destino.
    """
    aplicar_estilo()
    fig, eje = plt.subplots(figsize=(8, 4.4))
    anios = tabla["anio"].to_list()
    # Cada tipo lleva su trama además de su color, para leerse en escala de grises.
    areas = eje.stackplot(anios, *[tabla[f"indice_{t}"] for t in TIPOS], colors=[COLORES[i] for i in (0, 1, 7)],
                          alpha=0.85, labels=[f"{NOMBRES[t]}" for t in TIPOS], edgecolor="white", linewidth=0.5)
    for area, trama in zip(areas, ("", "///", "...")):
        area.set_hatch(trama)
    eje.plot(anios, tabla["indice"], color="black", linewidth=1.2, marker="o", markersize=4, label="total")
    eje.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    eje.set(xlabel="Año", ylabel="Streams de canciones misóginas (estimado)", xticks=anios, ylim=(0, None))
    eje.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=4, fontsize=9)
    guardar_figura(fig, carpeta, "chart_indice_anual")


def figura_generos(tabla: pl.DataFrame, carpeta: Path) -> None:
    """Dibuja el índice por año de los macrogéneros con más streams.

    Args:
        tabla (pl.DataFrame): índice por macrogénero y año.
        carpeta (Path): carpeta de destino.
    """
    aplicar_estilo()
    principales = (tabla.with_columns((pl.col("streams") * pl.col("cobertura")).alias("clasificados"))
                   .group_by("macrogenero").agg(pl.col("clasificados").sum()).sort("clasificados", descending=True)
                   .filter(~pl.col("macrogenero").is_in(CHART["generos_fuera_de_figura"]))
                   .head(CHART["generos_en_figura"])["macrogenero"].to_list())
    fig, eje = plt.subplots(figsize=(8, 4.4))
    for i, genero in enumerate(principales):
        parte = tabla.filter(pl.col("macrogenero") == genero).sort("anio").with_columns(
            pl.when(pl.col("canciones") >= CHART["canciones_minimas_anio"]).then(pl.col("indice")).alias("indice"))
        eje.plot(parte["anio"], parte["indice"], label=genero, **estilo_serie(i))
    eje.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    eje.set(xlabel="Año", ylabel="Streams de canciones misóginas (estimado)", xticks=sorted(tabla["anio"].unique()),
            ylim=(0, None))
    eje.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=len(principales), fontsize=9)
    guardar_figura(fig, carpeta, "chart_indice_genero")


def figura_entidades(tabla: pl.DataFrame, nacional: float, carpeta: Path) -> None:
    """Dibuja el índice de cada entidad en todo el periodo, frente al nacional.

    Args:
        tabla (pl.DataFrame): índice por entidad (todo el periodo).
        nacional (float): índice nacional del mismo periodo.
        carpeta (Path): carpeta de destino.
    """
    aplicar_estilo()
    orden = tabla.sort("indice")
    fig, eje = plt.subplots(figsize=(7, 0.24 * orden.height + 1.2))
    posiciones = range(orden.height)
    eje.hlines(posiciones, nacional, orden["indice"], color=REFERENCIA, linewidth=1)
    eje.scatter(orden["indice"], posiciones, color=COLORES[0], s=30, zorder=2)
    eje.axvline(nacional, color=COLORES[1], linestyle="--", linewidth=1.2, label=f"nacional ({nacional:.1%})")
    eje.legend(loc="lower right", fontsize=9)
    eje.set_yticks(posiciones, orden["entidad"].to_list(), fontsize=8)
    eje.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    eje.set(xlabel="Streams de canciones misóginas (estimado), 2015–2025")
    guardar_figura(fig, carpeta, "chart_indice_entidad")


def ejecutar_chart(salida: Path = RUTA_RESULTADOS_E3, imagenes: Path = RUTA_GRAPHS_E3) -> dict:
    """Clasifica el chart y guarda los índices por año, mes, género y entidad.

    Args:
        salida (Path): carpeta de tablas.
        imagenes (Path): carpeta de figuras.

    Returns:
        dict: resumen de cobertura y del índice nacional.
    """
    seccion("Índice del chart")
    chart = leer_chart()
    probabilidades = clasificar(chart)
    RUTA_MODELADO.mkdir(parents=True, exist_ok=True)
    chart.select("track_id", "macrogenero", "idioma", "en_corpus_misongyny").join(
        probabilidades, on="track_id", how="left").write_parquet(RUTA_MODELADO / "chart_probabilidades.parquet")

    # Una canción puede tener varios identificadores de Spotify (sencillo, álbum,
    # reedición). El índice pondera por streams y no cambia, pero las canciones se
    # cuentan con la clave de canción del DW.
    claves = pl.read_parquet(RUTA_ESTRELLA / "dim_cancion.parquet", columns=["spotify_id", "clave_cancion"]).rename(
        {"spotify_id": "track_id"})
    consumo = (
        pl.read_parquet(RUTA_LIMPIO_CONSUMO).filter(pl.col("streams") > 0)
        .join(claves, on="track_id", how="left")
        .join(chart.select("track_id", "artista", "macrogenero", "idioma"), on="track_id", how="left")
        .join(probabilidades, on="track_id", how="left")
        .with_columns(pl.col("fecha").dt.year().alias("anio"))
    )
    anual = indice_ponderado(consumo, ["anio"])
    mensual = indice_ponderado(consumo, ["fecha"])
    generos = indice_ponderado(consumo, ["macrogenero", "anio"])
    generos_total = indice_ponderado(consumo, ["macrogenero"])
    idiomas = consumo.group_by(pl.col("idioma").fill_null("sin letra")).agg(pl.col("streams").sum()).with_columns(
        (pl.col("streams") / pl.col("streams").sum()).alias("proporcion")).sort("streams", descending=True)

    entidades = pl.read_parquet(RUTA_CATALOGO_ENTIDADES).select("cve_ent", "entidad").unique("cve_ent")
    por_entidad = consumo.join(pl.read_parquet(RUTA_PESOS_ENTIDAD).select("artista", "anio", "cve_ent", "peso"),
                               on=["artista", "anio"], how="inner").with_columns(
        (pl.col("streams") * pl.col("peso")).alias("streams_entidad"))
    entidad_anio = indice_ponderado(por_entidad, ["cve_ent", "anio"], "streams_entidad").join(
        entidades, on="cve_ent", how="left")
    entidad = indice_ponderado(por_entidad, ["cve_ent"], "streams_entidad").join(entidades, on="cve_ent", how="left")

    salida.mkdir(parents=True, exist_ok=True)
    for nombre, tabla in (("chart_indice_anual", anual), ("chart_indice_mensual", mensual),
                          ("chart_indice_genero_anio", generos), ("chart_indice_genero", generos_total),
                          ("chart_idiomas", idiomas), ("chart_indice_entidad_anio", entidad_anio),
                          ("chart_indice_entidad", entidad)):
        tabla.write_csv(salida / f"{nombre}.csv")
    figura_anual(anual, imagenes)
    figura_generos(generos, imagenes)
    nacional = indice_ponderado(consumo.with_columns(pl.lit(1).alias("todo")), ["todo"])
    figura_entidades(entidad, nacional["indice"][0], imagenes)

    distintas = chart.join(claves, on="track_id", how="left")
    resumen = {
        "canciones": chart.height,
        "canciones_distintas": distintas["clave_cancion"].n_unique(),
        "clasificadas_distintas": distintas.filter(pl.col("track_id").is_in(probabilidades["track_id"].implode()))[
            "clave_cancion"].n_unique(), "con_letra": int((chart["palabras"] >= CLASIFICACION["palabras_minimas"]).sum()),
        "clasificadas": probabilidades.height,
        "cobertura_streams": float(consumo.filter(pl.col("p_misogina").is_not_null())["streams"].sum()
                                   / consumo["streams"].sum()),
        "indice_2015_2025": nacional["indice"][0],
        "indice_sin_estilo_2015_2025": nacional["indice_sin_estilo"][0],
        "canciones_vistas_al_entrenar": int(probabilidades["vista_al_entrenar"].sum()),
        "streams_vistos_al_entrenar": nacional["vistas_al_entrenar"][0],
    }
    (salida / "metrics_chart.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
    with pl.Config(tbl_rows=40, tbl_cols=12, tbl_width_chars=200, float_precision=3):
        print(idiomas, anual, generos_total, entidad.sort("indice"))
    print(resumen)
    registrar_etapa("chart", "indice", chart.height, probabilidades.height,
                    f"canciones en español clasificadas; cobertura {resumen['cobertura_streams']:.0%} de los streams")
    return resumen


def chart_o_aviso() -> None:
    """Corre el índice del chart si sus letras están en esta computadora."""
    if ruta_letras("chart").exists() and (RUTA_MODELADO / "modelo_tipo.joblib").exists():
        ejecutar_chart()
        return
    print("Índice del chart omitido: faltan las letras del chart o los modelos. Para descargarlas (solo uso local):\n"
          "    python -m src.ingestion.collection.lrclib --origen chart")


if __name__ == "__main__":
    ejecutar_chart()
