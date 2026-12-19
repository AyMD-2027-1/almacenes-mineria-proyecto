"""
Busca en LRCLIB la letra de las canciones del corpus MiSonGyny (para entrenar el
clasificador) y del catálogo de Kworb (para clasificarlas). Una letra solo se
acepta si el título coincide y el artista también, con la misma comparación de
nombres que usa la limpieza.

Las letras tienen derechos de autor: se quedan en data/descargas/letras/, que no
se sube al repositorio ni a BigQuery. De aquí solo salen variables derivadas.

Si se interrumpe, al volver a correr solo busca las canciones que faltan y las
que dieron error.

Este script se ejecuta desde pipeline/ con:
    python -m src.ingestion.collection.lrclib --origen corpus
    python -m src.ingestion.collection.lrclib --origen chart
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl

sys.path.append(str(Path(__file__).resolve().parents[3]))

from config.parametros import TABLA_KWORB_CATALOGO  # noqa: E402
from config.rutas import ruta_letras, ruta_raw  # noqa: E402
from src.ingestion.generos import artista_principal, comparable  # noqa: E402
from src.registro import seccion  # noqa: E402

URL_BUSQUEDA = "https://lrclib.net/api/search?"
AGENTE = "lyrics-research/1.0"
CONEXIONES = 2
INTENTOS = 6
ESPERA_SEGUNDOS = 40
GUARDAR_CADA = 150
ESQUEMA = {"id_cancion": pl.String, "estado": pl.String, "letra": pl.String}
ENTRE_PARENTESIS = r"\(.*?\)|\[.*?\]"


def canciones_por_buscar(origen: str) -> pl.DataFrame:
    """Lista las canciones de una de las dos fuentes.

    Args:
        origen (str): "corpus" para MiSonGyny o "chart" para el catálogo de Kworb.

    Returns:
        pl.DataFrame: columnas `id_cancion`, `titulo` y `artista`.
    """
    if origen == "corpus":
        # La tarea 2 es un subconjunto de la tarea 1, así que basta con esta.
        tabla = pl.read_parquet(ruta_raw("stg_misongyny")).filter(
            pl.col("archivo_origen").str.contains("Task_1") & ~pl.col("archivo_origen").str.starts_with("TEST_LABELS")
        )
        return tabla.select(pl.col("id").alias("id_cancion"), pl.col("song_title").alias("titulo"),
                            pl.col("song_artist").alias("artista")).sort("id_cancion")
    return pl.read_parquet(ruta_raw(TABLA_KWORB_CATALOGO)).select(
        pl.col("track_id").alias("id_cancion"), "titulo", "artista").sort("id_cancion")


def elegir_resultado(resultados: list[dict], titulo: str, artista: str) -> tuple[str, str | None]:
    """Elige la primera letra cuyo título y artista coinciden con los buscados.

    Args:
        resultados (list[dict]): respuesta de LRCLIB.
        titulo (str): título buscado.
        artista (str): artista buscado.

    Returns:
        tuple[str, str | None]: estado ("encontrada", "instrumental" o
            "no_encontrada") y la letra.
    """
    if not resultados:
        return "no_encontrada", None
    nombres = pl.DataFrame(
        {
            "titulo": [titulo, *[r.get("trackName") or "" for r in resultados]],
            "artista": [artista, *[r.get("artistName") or "" for r in resultados]],
        }
    ).select(comparable(pl.col("titulo").str.replace_all(ENTRE_PARENTESIS, "")), comparable(pl.col("artista")))
    (titulo_b, artista_b), *candidatos = nombres.rows()
    instrumental = False
    for resultado, (t, a) in zip(resultados, candidatos, strict=True):
        if t != titulo_b or not a or not artista_b or not (a in artista_b or artista_b in a):
            continue
        if resultado.get("plainLyrics"):
            return "encontrada", resultado["plainLyrics"]
        instrumental = instrumental or bool(resultado.get("instrumental"))
    return ("instrumental" if instrumental else "no_encontrada"), None


def consultar(titulo: str, artista: str) -> list[dict]:
    """Hace una búsqueda en LRCLIB; si el servidor pide esperar, espera y reintenta.

    Args:
        titulo (str): título.
        artista (str): artista.

    Returns:
        list[dict]: resultados de la búsqueda.

    Raises:
        OSError: si se acaban los intentos.
    """
    consulta = urllib.parse.urlencode({"track_name": titulo, "artist_name": artista})
    solicitud = urllib.request.Request(URL_BUSQUEDA + consulta, headers={"User-Agent": AGENTE})
    for intento in range(1, INTENTOS + 1):
        try:
            with urllib.request.urlopen(solicitud, timeout=ESPERA_SEGUNDOS) as respuesta:
                return json.load(respuesta)
        except (OSError, ValueError) as error:
            pausa = 3 * intento
            if isinstance(error, urllib.error.HTTPError) and (error.headers.get("Retry-After") or "").isdigit():
                pausa = max(pausa, int(error.headers["Retry-After"]))
            time.sleep(pausa)
    raise OSError("LRCLIB no respondió")


def buscar_letra(cancion: dict[str, str]) -> dict[str, str | None]:
    """Busca una canción; si no aparece, prueba con el título limpio y el artista principal.

    Args:
        cancion (dict[str, str]): `id_cancion`, `titulo` y `artista`.

    Returns:
        dict[str, str | None]: `id_cancion`, `estado` y `letra`.
    """
    titulo, artista = cancion["titulo"], cancion["artista"]
    simple = (re.sub(ENTRE_PARENTESIS, "", titulo).strip() or titulo, artista_principal(artista))
    estado, letra = "no_encontrada", None
    try:
        for t, a in dict.fromkeys([(titulo, artista), simple]):
            estado, letra = elegir_resultado(consultar(t, a), t, a)
            if estado != "no_encontrada":
                break
    except OSError:
        estado = "error"
    return {"id_cancion": cancion["id_cancion"], "estado": estado, "letra": letra}


def ejecutar_lrclib(origen: str) -> pl.DataFrame:
    """Busca las letras pendientes de una fuente y las guarda por lotes.

    Args:
        origen (str): "corpus" o "chart".

    Returns:
        pl.DataFrame: una fila por canción, con `estado` y `letra`.
    """
    seccion(f"LRCLIB: letras de {origen}")
    destino = ruta_letras(origen)
    destino.parent.mkdir(parents=True, exist_ok=True)
    hechas = pl.read_parquet(destino) if destino.exists() else pl.DataFrame(schema=ESQUEMA)
    hechas = hechas.filter(pl.col("estado") != "error")
    pendientes = canciones_por_buscar(origen).join(hechas, on="id_cancion", how="anti").to_dicts()
    print(f"Canciones por buscar: {len(pendientes):,}", flush=True)
    with ThreadPoolExecutor(CONEXIONES) as conexiones:
        for i in range(0, len(pendientes), GUARDAR_CADA):
            lote = list(conexiones.map(buscar_letra, pendientes[i : i + GUARDAR_CADA]))
            hechas = pl.concat([hechas, pl.DataFrame(lote, schema=ESQUEMA)])
            hechas.write_parquet(destino)
            print(f"{min(i + GUARDAR_CADA, len(pendientes)):,} de {len(pendientes):,}", flush=True)
    print(hechas["estado"].value_counts(sort=True))
    return hechas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Descarga de letras de LRCLIB (solo uso local).")
    parser.add_argument("--origen", choices=["corpus", "chart"], required=True)
    ejecutar_lrclib(parser.parse_args().origen)
