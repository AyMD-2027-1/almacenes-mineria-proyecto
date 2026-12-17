"""
Pruebas de las validaciones: comprueban que una configuración inválida, una copia
local vieja o una tabla ausente detienen el pipeline. No consultan BigQuery.

Este script se ejecuta desde pipeline/ con:
    python -m unittest -v
"""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from google.api_core.exceptions import NotFound

from config.parametros import PARAMETROS
from config.validacion import validar_parametros
from run_pipeline import ETAPAS_BIGQUERY, elegir_etapas
from src.ingestion import ingesta

# Cambios que vuelven inválida la configuración: sección, clave y valor.
CAMBIOS_INVALIDOS = [
    ("datasets", "dw", None),
    ("bigquery", "max_bytes_billed", 0),
    ("ventana", "fin", PARAMETROS["ventana"]["inicio"]),
    ("limpieza", "iqr_factor", -1),
    ("reduccion", "alfa", 5),
    ("muestreo", "filas_limite", "muchas"),
    ("ingesta", "stg_rnpdno", {"columnas": []}),
]


class PruebasValidacion(unittest.TestCase):
    """Comprueba que cada validación rechaza lo que debe."""

    def test_rechaza_valores_invalidos(self) -> None:
        """Cada cambio inválido se rechaza y el mensaje nombra la clave."""
        for seccion, clave, valor in CAMBIOS_INVALIDOS:
            with self.subTest(seccion=seccion, clave=clave):
                parametros = copy.deepcopy(PARAMETROS)
                parametros[seccion][clave] = valor
                with self.assertRaisesRegex(ValueError, seccion if seccion == "ventana" else clave):
                    validar_parametros(parametros)

    def test_rechaza_copia_local_vieja(self) -> None:
        """Una copia local con otras columnas se rechaza."""
        with self.assertRaisesRegex(ValueError, "stg_prueba"):
            ingesta.validar_copia_local("stg_prueba", ["edad"], ["edad", "sexo"])

    def test_se_detiene_si_falta_una_tabla(self) -> None:
        """La ingesta se detiene si una tabla declarada no existe en staging."""
        with (
            tempfile.TemporaryDirectory() as carpeta,
            patch.object(ingesta, "RUTA_DATA_RAW", Path(carpeta)),
            patch.object(ingesta, "ruta_raw", lambda tabla: Path(carpeta) / tabla),
            patch.object(ingesta, "crear_cliente") as crear_cliente,
        ):
            crear_cliente.return_value.get_table.side_effect = NotFound("no existe")
            with self.assertRaisesRegex(ValueError, "no existe en staging"):
                ingesta.ejecutar_ingesta()

    def test_sin_carga_nunca_escribe(self) -> None:
        """Con --sin-carga no se elige ninguna etapa que escriba en BigQuery."""
        self.assertFalse(ETAPAS_BIGQUERY & set(elegir_etapas(None, None, sin_carga=True)))
        for etapa in ETAPAS_BIGQUERY:
            with self.subTest(etapa=etapa), self.assertRaises(ValueError):
                elegir_etapas(None, etapa, sin_carga=True)


if __name__ == "__main__":
    unittest.main()
