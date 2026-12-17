"""
Arma en local la capa silver que definió E1: las tablas limpias con sus llaves
comunes, que son la única entrada del esquema estrella.

Parte del dataset limpio y de los pesos, y agrega lo que el DW necesita de
staging: los nombres y términos de Google Trends y la prevalencia nacional de
la ENDIREH. Deja un Parquet por tabla en data/data-processed/silver/, que
src/loading/carga_silver.py sube a BigQuery.

Este script se ejecuta desde pipeline/ con:
    python -m src.loading.silver
"""

import sys
from pathlib import Path

import polars as pl

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from config.parametros import TABLAS_TRENDS_ARTISTA  # noqa: E402
from config.rutas import (  # noqa: E402
    RUTA_CATALOGO_ENTIDADES,
    RUTA_LIMPIO_CANCIONES,
    RUTA_LIMPIO_CONSUMO,
    RUTA_LIMPIO_CONTEXTO,
    RUTA_LIMPIO_ENTIDADES,
    RUTA_LIMPIO_VIOLENCIA,
    RUTA_PESOS_ENTIDAD,
    RUTA_SILVER,
    ruta_raw,
)
from src.ingestion.ensamblado import LLAVE_DELITO, PREVALENCIAS  # noqa: E402
from src.loading.pesos import leer_trends  # noqa: E402
from src.registro import registrar_etapa, seccion  # noqa: E402

# Columnas que identifican cada fila de las tablas de silver.
LLAVES_SILVER = {
    "slv_cat_entidades": ["nombre"],
    "slv_entidades": ["cve_ent"],
    "slv_charts_mes": ["track_id", "fecha"],
    "slv_canciones": ["track_id"],
    "slv_contexto_entidad_anio": ["cve_ent", "anio"],
    "slv_endireh_nacional": ["anio"],
    "slv_violencia_mes": ["cve_ent", "fecha", "origen", *LLAVE_DELITO],
    "slv_pesos_trends": ["artista", "anio", "cve_ent"],
}


def leer_silver(tabla: str) -> pl.DataFrame:
    """Lee la copia local de una tabla de silver.

    Args:
        tabla (str): nombre de la tabla, por ejemplo "slv_canciones".

    Returns:
        pl.DataFrame: la tabla completa.
    """
    ruta = RUTA_SILVER / f"{tabla}.parquet"
    if not ruta.exists():
        raise FileNotFoundError(f"falta {ruta.name}; primero se corre la etapa silver")
    return pl.read_parquet(ruta)


def entidades_con_trends() -> pl.DataFrame:
    """Agrega a cada entidad el nombre con el que aparece en Google Trends.

    Returns:
        pl.DataFrame: una fila por entidad, con `nombre_trends`.
    """
    trends = pl.read_parquet(ruta_raw("stg_trends_macrogenero_anio"), columns=["geo_code", "region_trends"]).unique()
    return pl.read_parquet(RUTA_LIMPIO_ENTIDADES).join(
        trends.rename({"geo_code": "iso_3166_2", "region_trends": "nombre_trends"}), on="iso_3166_2", how="left"
    )


def canciones_con_trends() -> pl.DataFrame:
    """Agrega a cada canción el término de Google Trends con el que se buscó a su artista.

    Returns:
        pl.DataFrame: una fila por canción, con `termino_trends` (nulo si el
            artista no se buscó).
    """
    terminos = (
        leer_trends(TABLAS_TRENDS_ARTISTA)
        .select("artista", pl.format("{} ({})", "titulo_tema", "tema_trends").alias("termino_trends"))
        .unique("artista", keep="first", maintain_order=True)
    )
    return pl.read_parquet(RUTA_LIMPIO_CANCIONES).join(terminos, on="artista", how="left")


def endireh_nacional() -> pl.DataFrame:
    """Toma de la ENDIREH la prevalencia nacional de cada tipo de violencia.

    Returns:
        pl.DataFrame: una fila por levantamiento, con una columna por prevalencia.
    """
    return (
        pl.read_parquet(ruta_raw("stg_endireh_2021_prevalencias"))
        .filter(
            pl.col("entidad") == "Estados Unidos Mexicanos",
            pl.col("persona_agresora") == "total",
            pl.col("medida") == "estimacion",
        )
        .select(
            pl.col("levantamiento").cast(pl.Int64).alias("anio"),
            pl.col("tipo_violencia").replace_strict(PREVALENCIAS),
            pl.col("valor").cast(pl.Float64),
        )
        .pivot(on="tipo_violencia", index="anio", values="valor")
    )


def ejecutar_silver() -> dict[str, pl.DataFrame]:
    """Arma las tablas de silver, revisa que su llave sea única y las guarda.

    Returns:
        dict[str, pl.DataFrame]: las tablas, por nombre.
    """
    seccion("Capa silver en local")
    RUTA_SILVER.mkdir(parents=True, exist_ok=True)
    tablas = {
        "slv_cat_entidades": pl.read_parquet(RUTA_CATALOGO_ENTIDADES),
        "slv_entidades": entidades_con_trends(),
        "slv_charts_mes": pl.read_parquet(RUTA_LIMPIO_CONSUMO),
        "slv_canciones": canciones_con_trends(),
        "slv_contexto_entidad_anio": pl.read_parquet(RUTA_LIMPIO_CONTEXTO),
        "slv_endireh_nacional": endireh_nacional(),
        "slv_violencia_mes": pl.read_parquet(RUTA_LIMPIO_VIOLENCIA),
        "slv_pesos_trends": pl.read_parquet(RUTA_PESOS_ENTIDAD),
    }
    for nombre, tabla in tablas.items():
        if tabla.select(LLAVES_SILVER[nombre]).is_duplicated().any():
            raise ValueError(f"{nombre}: la llave {LLAVES_SILVER[nombre]} se repite")
        tablas[nombre] = tabla.sort(LLAVES_SILVER[nombre])
        tablas[nombre].write_parquet(RUTA_SILVER / f"{nombre}.parquet")
        print(f"{nombre:<28} {tabla.height:>8,} filas  {tabla.width:>3} columnas")
        registrar_etapa("silver", nombre, None, tabla.height, "armada en local")
    return tablas


if __name__ == "__main__":
    ejecutar_silver()
