"""
Corpus del clasificador: cada canción de MiSonGyny con su etiqueta humana, el
tipo de misoginia, su letra y el grupo con el que se parte.

También escribe la muestra del repositorio. Como las letras tienen derechos de
autor, la muestra no las incluye: cada palabra se cambia por una huella y se
guardan en orden alfabético, de modo que la letra no se puede reconstruir.
"""

import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.append(str(Path(__file__).resolve().parents[2]))

from config.parametros import CLASIFICACION, SEMILLA  # noqa: E402
from config.rutas import RUTA_DATA_SAMPLE, RUTA_RESULTADOS_E3, ruta_letras, ruta_raw  # noqa: E402
from src.cleaning.limpieza import MISOGINA_TAREA_1  # noqa: E402
from src.ingestion.generos import artista_principal, comparable, generos_por_artista  # noqa: E402
from src.modeling.particion import asignar_grupos  # noqa: E402
from src.registro import registrar_etapa  # noqa: E402

RUTA_MUESTRA_LETRAS = RUTA_DATA_SAMPLE / "muestra_letras_huellas.csv"
PALABRA = re.compile(r"\w\w+")
# Caracteres de la huella de cada palabra.
LARGO_HUELLA = 8
SIN_GENERO = "sin dato"
NO_RELACIONADA = "NR"


def tipos_del_corpus(corpus: pl.DataFrame) -> pl.Series:
    """Asigna a cada canción la etiqueta de tipo de la tarea 2 de MiSonGyny.

    La tarea 2 usa las mismas canciones que la tarea 1 con otros identificadores,
    así que se une por título y artista. Las canciones no misóginas que no están
    en la tarea 2 quedan como "NR" (no relacionada).

    Args:
        corpus (pl.DataFrame): canciones con `titulo`, `artista` y `misogina`.

    Returns:
        pl.Series: "S" (sexualización), "V" (violencia), "H" (odio), "NR", o
            nulo si una canción misógina no tiene tipo.
    """
    crudo = pl.read_parquet(ruta_raw("stg_misongyny")).filter(pl.col("archivo_origen").str.contains("Task_2"))
    respuestas = crudo.filter(pl.col("archivo_origen").str.starts_with("TEST_LABELS")).select("id", pl.col("label").alias("respuesta"))
    clave = (pl.col("titulo").str.to_lowercase().str.strip_chars() + "|"
             + pl.col("artista").str.to_lowercase().str.strip_chars()).alias("clave")
    tipos = (
        crudo.filter(~pl.col("archivo_origen").str.starts_with("TEST_LABELS")).join(respuestas, on="id", how="left")
        .select(pl.col("song_title").alias("titulo"), pl.col("song_artist").alias("artista"),
                pl.coalesce("label", "respuesta").alias("tipo"))
        .select(clave, "tipo").unique("clave", keep="first", maintain_order=True)
    )
    unidos = corpus.select(clave, "misogina").join(tipos, on="clave", how="left", maintain_order="left")
    return unidos.select(
        pl.when(pl.col("tipo").is_null() & ~pl.col("misogina")).then(pl.lit(NO_RELACIONADA)).otherwise(pl.col("tipo"))
    ).to_series().alias("tipo")


def macrogenero_del_corpus(artistas: pl.Series) -> pl.Series:
    """Asigna el macrogénero de E2 a los artistas del corpus que también están en el chart.

    Solo sirve para medir el modelo por género; nunca es una variable del modelo.

    Args:
        artistas (pl.Series): artista de cada canción.

    Returns:
        pl.Series: macrogénero, o "sin dato" si el artista no está en el chart.
    """
    generos = generos_por_artista().filter(~pl.col("macrogenero").is_in(["sin etiqueta", "otro"])).select(
        comparable(pl.col("artista")).alias("nombre"), "macrogenero").unique("nombre", keep="first", maintain_order=True)
    principales = pl.DataFrame({"nombre": [artista_principal(a) for a in artistas]}).select(comparable(pl.col("nombre")))
    return principales.join(generos, on="nombre", how="left", maintain_order="left")["macrogenero"].fill_null(SIN_GENERO)


def leer_corpus() -> pl.DataFrame:
    """Une las etiquetas de la tarea 1 con las letras y asigna los grupos.

    Returns:
        pl.DataFrame: una fila por canción con letra: `id`, `titulo`, `artista`,
            `misogina` (bool), `letra`, `grupo`, `macrogenero` y `tipo`.
    """
    crudo = pl.read_parquet(ruta_raw("stg_misongyny")).filter(pl.col("archivo_origen").str.contains("Task_1"))
    respuestas = crudo.filter(pl.col("archivo_origen").str.starts_with("TEST_LABELS")).select("id", pl.col("label").alias("respuesta"))
    etiquetadas = (
        crudo.filter(~pl.col("archivo_origen").str.starts_with("TEST_LABELS"))
        .join(respuestas, on="id", how="left")
        .select("id", pl.col("song_title").alias("titulo"), pl.col("song_artist").alias("artista"),
                pl.coalesce("label", "respuesta").replace_strict(MISOGINA_TAREA_1, return_dtype=pl.Boolean).alias("misogina"))
    )
    letras = pl.read_parquet(ruta_letras("corpus")).rename({"id_cancion": "id"})
    completo = etiquetadas.join(letras, on="id", how="left").with_columns(
        pl.col("letra").str.count_matches(r"\w+").fill_null(0).alias("palabras")
    )
    usable = pl.col("palabras") >= CLASIFICACION["palabras_minimas"]
    RUTA_RESULTADOS_E3.mkdir(parents=True, exist_ok=True)
    completo.group_by("misogina").agg(pl.len().alias("etiquetadas"), usable.sum().alias("con_letra")).with_columns(
        (pl.col("con_letra") / pl.col("etiquetadas")).alias("cobertura")
    ).sort("misogina").write_csv(RUTA_RESULTADOS_E3 / "corpus_cobertura.csv")

    corpus = completo.filter(usable).sort("id").unique(["titulo", "artista"], keep="first", maintain_order=True)
    registrar_etapa("clasificacion", "corpus", etiquetadas.height, corpus.height, "canciones de MiSonGyny con letra")
    return corpus.select("id", "titulo", "artista", "misogina", "letra").with_columns(
        pl.Series("grupo", asignar_grupos(corpus["artista"].to_list(), corpus["letra"].to_list())),
        macrogenero_del_corpus(corpus["artista"]).alias("macrogenero"),
        tipos_del_corpus(corpus),
    )


def huellas(letra: str) -> str:
    """Cambia cada palabra por una huella y las ordena para que no se pueda leer la letra.

    Args:
        letra (str): letra de la canción.

    Returns:
        str: huellas separadas por espacios, en orden alfabético.
    """
    return " ".join(sorted("h" + hashlib.sha256(p.encode()).hexdigest()[:LARGO_HUELLA] for p in PALABRA.findall(letra.lower())))


def escribir_muestra(corpus: pl.DataFrame) -> None:
    """Guarda en data/sample/ la muestra del modo `--sample`.

    Args:
        corpus (pl.DataFrame): resultado de `leer_corpus`.
    """
    muestra = corpus.sample(min(CLASIFICACION["canciones_muestra"], corpus.height), seed=SEMILLA).sort("id").select(
        "id", "misogina", "grupo", "macrogenero", "tipo", pl.col("letra").map_elements(huellas, return_dtype=pl.String)
    )
    muestra.write_csv(RUTA_MUESTRA_LETRAS)
    print(f"{RUTA_MUESTRA_LETRAS.name}: {muestra.height:,} canciones, sin letra")


def arreglos(corpus: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Separa el corpus en lo que piden los modelos.

    Args:
        corpus (pl.DataFrame): resultado de `leer_corpus`.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: letras, etiqueta (1 si es
            misógina) y grupo.
    """
    return (np.array(corpus["letra"].to_list(), dtype=object), corpus["misogina"].cast(pl.Int8).to_numpy(),
            corpus["grupo"].to_numpy())
