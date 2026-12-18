"""
Rutas de los notebooks y scripts de las prácticas 3 y 4 sobre la ENDIREH 2021.

Los notebooks y `src/` se copiaron sin cambios. Antes leían el extracto que nos
dio Emma Jiménez; ahora leen el que reconstruye el pipeline con
    python -m src.ingestion.collection.endireh_microdatos
(se corre desde pipeline/).
"""

from pathlib import Path

RUTA_PIPELINE = Path(__file__).resolve().parents[4] / "pipeline"

# Carpeta donde el pipeline deja endireh_2021.csv.
RUTA_DATA_RAW = RUTA_PIPELINE / "data" / "descargas" / "endireh"
# Carpeta donde la limpieza de la práctica 3 guarda endireh_2021_clean.csv.
RUTA_DATA_PROCESSED = RUTA_PIPELINE / "data" / "data-processed" / "endireh_personas"
RUTA_DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
