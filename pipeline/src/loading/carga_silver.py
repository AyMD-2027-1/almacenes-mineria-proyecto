"""
Sube la capa silver a BigQuery y la vuelve a leer, para que el esquema estrella
se arme con lo que quedó en el dataset misoginia_silver.

Crea el dataset si no existe. Cada tabla se reemplaza completa con un load job
y se descarga por la lectura directa de filas; BigQuery no cobra ninguna de las
dos. Si lo descargado no es igual a lo que se subió, la etapa se detiene. No
modifica staging ni el DW.

Este script se ejecuta desde pipeline/ con:
    python -m src.loading.carga_silver
"""

import sys
from pathlib import Path

import polars as pl
from google.cloud import bigquery
from polars.testing import assert_frame_equal

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from config.parametros import DATASETS, PROYECTO_GCP, UBICACION  # noqa: E402
from config.rutas import RUTA_SILVER  # noqa: E402
from src.ingestion.ingesta import crear_cliente  # noqa: E402
from src.loading.silver import LLAVES_SILVER, leer_silver  # noqa: E402
from src.registro import registrar_etapa, seccion  # noqa: E402


def subir_tabla(cliente: bigquery.Client, tabla: str, destino: str) -> None:
    """Reemplaza una tabla de silver en BigQuery con su Parquet local.

    Args:
        cliente (bigquery.Client): cliente de BigQuery.
        tabla (str): nombre de la tabla.
        destino (str): nombre completo de la tabla en BigQuery.
    """
    config = bigquery.LoadJobConfig(
        source_format=bigquery.SourceFormat.PARQUET,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )
    with open(RUTA_SILVER / f"{tabla}.parquet", "rb") as archivo:
        cliente.load_table_from_file(archivo, destino, job_config=config).result()


def descargar_tabla(cliente: bigquery.Client, tabla: str, destino: str, esquema: pl.Schema) -> pl.DataFrame:
    """Lee una tabla de silver desde BigQuery, sin ejecutar una consulta.

    Args:
        cliente (bigquery.Client): cliente de BigQuery.
        tabla (str): nombre de la tabla.
        destino (str): nombre completo de la tabla en BigQuery.
        esquema (pl.Schema): columnas y tipos de la tabla local.

    Returns:
        pl.DataFrame: la tabla, ordenada por su llave.
    """
    filas = cliente.list_rows(cliente.get_table(destino)).to_arrow(create_bqstorage_client=False)
    return pl.from_arrow(filas).select(esquema.names()).cast(dict(esquema)).sort(LLAVES_SILVER[tabla])


def ejecutar_carga_silver() -> None:
    """Sube cada tabla de silver, la descarga y deja esa copia para la etapa estrella."""
    seccion("Carga de silver")
    locales = {tabla: leer_silver(tabla) for tabla in LLAVES_SILVER}
    cliente = crear_cliente()
    dataset = bigquery.Dataset(f"{PROYECTO_GCP}.{DATASETS['silver']}")
    dataset.location = UBICACION
    cliente.create_dataset(dataset, exists_ok=True)
    for tabla, local in locales.items():
        destino = f"{PROYECTO_GCP}.{DATASETS['silver']}.{tabla}"
        subir_tabla(cliente, tabla, destino)
        descargada = descargar_tabla(cliente, tabla, destino, local.schema)
        try:
            assert_frame_equal(local, descargada)
        except AssertionError as error:
            raise ValueError(f"{tabla}: lo que quedó en BigQuery no es igual a lo local") from error
        descargada.write_parquet(RUTA_SILVER / f"{tabla}.parquet")
        print(f"{tabla:<28} {descargada.height:>8,} filas, igual que en local")
        registrar_etapa("carga_silver", tabla, local.height, descargada.height, "load job WRITE_TRUNCATE y lectura")


if __name__ == "__main__":
    ejecutar_carga_silver()
