"""
Calcula qué búsquedas de Google Trends por artista y año faltan para que, en
cada año, la parte de los streams repartida con el Trends del propio artista
llegue a `cobertura_trends` de config.yaml. Toma primero a los artistas más
escuchados del año.

Genera en data/descargas/trends/ los archivos que se pegan en la consola del
navegador, con trends_descarga.js incluido:
    faltantes_temas.js: paso 1, busca los temas posibles de cada artista nuevo.
    faltantes_descarga.js: paso 2, descarga el interés por estado. Solo se
        genera si ya existe temas_revisados.json, con el tema elegido de cada
        artista ({artista: {keyword, titulo, tipo}}); un artista con null no
        tiene un tema confiable y no se descarga.

Necesita que el pipeline haya corrido hasta la etapa de pesos. Se ejecuta
desde pipeline/ con:
    python -m src.ingestion.collection.trends_faltantes
"""

import json
import sys
from pathlib import Path

import polars as pl

sys.path.append(str(Path(__file__).resolve().parents[3]))

from config.parametros import COBERTURA_TRENDS, TABLAS_TRENDS_ARTISTA, TRENDS_EXCLUIDOS  # noqa: E402
from config.rutas import RUTA_DESCARGAS, RUTA_PESOS_ENTIDAD  # noqa: E402
from src.loading.pesos import consumo_artista_anio, leer_trends  # noqa: E402
from src.registro import seccion  # noqa: E402

RUTA_TRENDS = RUTA_DESCARGAS / "trends"
# El tema elegido para cada artista, revisado a mano; se guarda junto al script para que la descarga se repita igual.
RUTA_TEMAS_REVISADOS = Path(__file__).with_name("trends_temas_revisados.json")
# Nombre genérico de Kworb para canciones sin artista identificado.
SIN_ARTISTA = ["Unknown Artist"]


def faltantes() -> pl.DataFrame:
    """Elige las combinaciones de artista y año que faltan para llegar a la cobertura.

    Returns:
        pl.DataFrame: columnas `anio`, `artista`, `streams` y `cobertura`
            (float, la del año si se descarga hasta esa fila y todas sirven).
    """
    consumo = consumo_artista_anio().select("artista", "anio", "streams")
    origen = pl.read_parquet(RUTA_PESOS_ENTIDAD).select("artista", "anio", "origen_peso").unique()
    descargadas = leer_trends(TABLAS_TRENDS_ARTISTA).select("artista", pl.col("anio").cast(pl.Int64)).unique()
    datos = consumo.join(origen, on=["artista", "anio"]).with_columns(pl.col("streams").sum().over("anio").alias("total"))
    cubierto = (
        datos.filter(pl.col("origen_peso") == "artista_anio").group_by("anio").agg(pl.col("streams").sum().alias("cubierto"))
    )
    return (
        datos.filter(pl.col("origen_peso") != "artista_anio")
        .filter(~pl.col("artista").is_in([*TRENDS_EXCLUIDOS, *SIN_ARTISTA]))
        .join(descargadas, on=["artista", "anio"], how="anti")
        .join(cubierto, on="anio", how="left")
        .sort(["anio", "streams", "artista"], descending=[False, True, False])
        .with_columns(((pl.col("cubierto") + pl.col("streams").cum_sum().over("anio")) / pl.col("total")).alias("cobertura"))
        .filter(pl.col("cobertura") - pl.col("streams") / pl.col("total") < COBERTURA_TRENDS)
        .select("anio", "artista", "streams", "cobertura")
    )


def temas_conocidos() -> dict[str, dict[str, str]]:
    """Lee de staging el tema que ya se usó con cada artista.

    Returns:
        dict[str, dict[str, str]]: para cada artista, su `keyword`, `titulo` y `tipo`.
    """
    temas = leer_trends(TABLAS_TRENDS_ARTISTA).select("artista", "tema_trends", "titulo_tema", "tipo_tema").unique()
    assert temas["artista"].is_unique().all(), "hay artistas con más de un tema en staging"
    return {a: {"keyword": k, "titulo": t, "tipo": p} for a, k, t, p in temas.iter_rows()}


def escribir_js(archivo: str, llamada: str) -> None:
    """Guarda un archivo que se pega en la consola, con las funciones de descarga incluidas.

    Args:
        archivo (str): nombre del archivo.
        llamada (str): instrucción de JavaScript que se ejecuta al final.
    """
    funciones = (Path(__file__).parent / "trends_descarga.js").read_text(encoding="utf-8")
    ruta = RUTA_TRENDS / archivo
    ruta.write_text(f"(async () => {{\n{funciones}\n{llamada}\n}})();\n", encoding="utf-8")
    print(f"Guardado {ruta}")


def ejecutar_faltantes() -> pl.DataFrame:
    """Calcula la lista, la resume por año y genera los archivos para el navegador.

    Returns:
        pl.DataFrame: resultado de `faltantes`.
    """
    seccion("Búsquedas de Trends que faltan")
    RUTA_TRENDS.mkdir(parents=True, exist_ok=True)
    lista = faltantes()
    print(lista.group_by("anio").agg(pl.len().alias("descargas"), pl.col("cobertura").max()).sort("anio"))
    conocidos = temas_conocidos()
    nuevos = lista.filter(~pl.col("artista").is_in(list(conocidos)))["artista"].unique().sort().to_list()
    print(f"{lista.height} descargas; {len(nuevos)} artistas nuevos por identificar")
    escribir_js("faltantes_temas.js", f'await ejecutarTemas({json.dumps(nuevos, ensure_ascii=False)}, "trends_temas_faltantes");')

    if RUTA_TEMAS_REVISADOS.exists():
        revisados = json.loads(RUTA_TEMAS_REVISADOS.read_text(encoding="utf-8"))
        sin_revisar = [a for a in nuevos if a not in revisados]
        assert not sin_revisar, f"artistas sin tema revisado: {sin_revisar}"
        temas = conocidos | {a: t for a, t in revisados.items() if t}
        anios = {a: sorted(g["anio"].to_list()) for (a,), g in lista.group_by("artista", maintain_order=True) if a in temas}
        usados = {a: temas[a] for a in anios}
        escribir_js("faltantes_descarga.js", f"await ejecutarDescarga({json.dumps(anios, ensure_ascii=False)}, "
                    f'{json.dumps(usados, ensure_ascii=False)}, "trends_artista_anio_ampliado");')
    return lista


if __name__ == "__main__":
    ejecutar_faltantes()
