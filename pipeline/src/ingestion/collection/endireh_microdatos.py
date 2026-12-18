"""
Reconstruye a partir de los microdatos de INEGI el extracto por persona de la
ENDIREH 2021 (`endireh_2021.csv`, 110,127 mujeres y 24 columnas) que nos dio
Emma Jiménez en la práctica 3 y que no quedó respaldado.

El extracto une tres tablas de los microdatos por `ID_PER`: la sección IV
(situación de la pareja, ingresos y recursos), la sección III (estado conyugal)
y la sección XIV (violencia de la pareja actual o última). Varias columnas del
extracto tienen un nombre que no corresponde a la pregunta de la que salen;
`ORIGEN` guarda la pregunta real de cada una, según el descriptor de la base
de datos de INEGI.

Después de armarlo se repiten los pasos de los notebooks de las prácticas y se
comparan con las 45 cifras que quedaron guardadas en sus salidas. Este script
no es parte del pipeline ni sube nada a staging.

Este script se ejecuta desde pipeline/ con:
    python -m src.ingestion.collection.endireh_microdatos
"""

import sys
import urllib.request
import zipfile
from pathlib import Path

import polars as pl

sys.path.append(str(Path(__file__).resolve().parents[3]))

from config.parametros import ENDIREH_MICRODATOS  # noqa: E402
from config.rutas import RUTA_DESCARGAS  # noqa: E402
from src.registro import seccion  # noqa: E402

# Columna del extracto: (tabla de INEGI, pregunta, qué mide en realidad).
ORIGEN = {
    "cve_entidad": ("TB_SEC_IV", "CVE_ENT", "Clave de la entidad"),
    "nom_entidad": ("TB_SEC_IV", "NOM_ENT", "Nombre de la entidad"),
    "cve_municipio": ("TB_SEC_IV", "CVE_MUN", "Clave del municipio"),
    "nom_municipio": ("TB_SEC_IV", "NOM_MUN", "Nombre del municipio"),
    "edad_primer_union": ("TB_SEC_IV", "P4AB_2", "Tiempo que el esposo o pareja lleva sin vivir con ella"),
    "num_hijos": ("TB_SEC_IV", "P4AB_1", "Tipo de unión (libre, iglesia, iglesia y civil, civil)"),
    "nivel_escolaridad": ("TB_SEC_IV", "T_INSTRUM", "Tipo de cuestionario aplicado (A1 a C2)"),
    "estado_civil_id": ("TB_SEC_III", "P3_1", "Estado conyugal verificado"),
    "estado_civil_desc": ("TB_SEC_III", "P3_1", "Etiqueta del estado conyugal"),
    "estrato_socioeconomico": ("TB_SEC_IV", "ESTRATO", "Estrato del diseño muestral"),
    "pareja_trabaja_id": ("TB_SEC_IV", "P4_1", "Si ella trabaja por un ingreso"),
    "pareja_trabaja_desc": ("TB_SEC_IV", "P4_1", "Etiqueta de P4_1"),
    "ingreso_pareja": ("TB_SEC_IV", "P4_2", "Cuánto gana ella por su trabajo"),
    "dinero_propio_id": ("TB_SEC_IV", "P4_11", "Si cuenta con dinero que puede usar como quiera"),
    "dinero_propio_desc": ("TB_SEC_IV", "P4_11", "Etiqueta de P4_11"),
    "apoyo_gobierno_id": ("TB_SEC_IV", "P4_8_6", "Si recibe dinero de programas de gobierno"),
    "apoyo_gobierno_desc": ("TB_SEC_IV", "P4_8_6", "Etiqueta de P4_8_6"),
    "tiene_ahorros_id": ("TB_SEC_IV", "P4_12_3", "Si algún miembro del hogar tiene ahorros"),
    "tiene_ahorros_desc": ("TB_SEC_IV", "P4_12_3", "Etiqueta de P4_12_3"),
    "propietaria_vivienda_id": ("TB_SEC_IV", "P4_12_4", "Si algún miembro del hogar es dueño de la vivienda"),
    "propietaria_vivienda_desc": ("TB_SEC_IV", "P4_12_4", "Etiqueta de P4_12_4"),
    "sufrio_violencia_pareja": ("TB_SEC_XIV", "P14_1_*", "Algún acto de la pareja ocurrió muchas veces"),
    "factor_expansion": ("TB_SEC_IV", "FAC_MUJ", "Factor de expansión de la mujer"),
    "anio_encuesta": ("", "", "Constante 2021"),
}

ESTADO_CONYUGAL = {1: "Unión libre", 2: "Separada", 3: "Divorciada", 4: "Viuda", 5: "Casada", 6: "Soltera"}
SI_NO = {1: "Sí", 2: "No"}

# El extracto nombra "EL CARMEN" al municipio 010 de Nuevo León, que en los
# microdatos se llama "CARMEN", igual que el de Campeche.
NOMBRES_MUNICIPIO = {(19, 10): "EL CARMEN"}


def descargar_microdatos() -> Path:
    """Descarga y descomprime el ZIP de microdatos si no está ya en la carpeta de descargas.

    Returns:
        Path: carpeta con los CSV de las tablas.
    """
    carpeta = RUTA_DESCARGAS / ENDIREH_MICRODATOS["carpeta"]
    tablas = carpeta / "bd_endireh_2021_csv"
    if tablas.exists():
        return tablas
    carpeta.mkdir(parents=True, exist_ok=True)
    archivo_zip = carpeta / "bd_endireh_2021_csv.zip"
    peticion = urllib.request.Request(ENDIREH_MICRODATOS["url"], headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(peticion) as respuesta, open(archivo_zip, "wb") as destino:
        destino.write(respuesta.read())
    with zipfile.ZipFile(archivo_zip) as z:
        z.extractall(carpeta)
    return tablas


def leer_tabla(carpeta: Path, nombre: str) -> pl.DataFrame:
    """Lee una tabla de los microdatos como texto, con las celdas vacías como nulos.

    Args:
        carpeta (Path): carpeta con los CSV de INEGI.
        nombre (str): nombre de la tabla sin extensión, por ejemplo "TB_SEC_IV".

    Returns:
        pl.DataFrame: la tabla con todas sus columnas como texto.
    """
    tabla = pl.read_csv(carpeta / f"{nombre}.csv", encoding="latin1", infer_schema_length=0)
    return tabla.with_columns([pl.col(c).str.strip_chars().replace("", None) for c in tabla.columns])


def construir_extracto(carpeta: Path) -> pl.DataFrame:
    """Une las tres tablas y nombra las columnas como en el extracto de la práctica 3.

    Args:
        carpeta (Path): carpeta con los CSV de INEGI.

    Returns:
        pl.DataFrame: una fila por mujer entrevistada, con las 24 columnas del extracto.
    """
    iv = leer_tabla(carpeta, "TB_SEC_IV")
    iii = leer_tabla(carpeta, "TB_SEC_III")
    xiv = leer_tabla(carpeta, "TB_SEC_XIV")
    actos = [c for c in xiv.columns if c.startswith("P14_1_")]
    # 1 es "muchas veces"; "pocas veces" (2) y "una vez" (3) quedan en 0.
    violencia = xiv.select(
        "ID_PER",
        pl.any_horizontal([pl.col(c) == "1" for c in actos]).fill_null(False).cast(pl.Int64)
        .alias("sufrio_violencia_pareja"),
    )
    entero = lambda c: pl.col(c).cast(pl.Int64)  # noqa: E731
    extracto = (
        iv.join(iii.select("ID_PER", "P3_1"), on="ID_PER", how="left", validate="1:1")
        .join(violencia, on="ID_PER", how="left", validate="1:1")
        .select(
            entero("CVE_ENT").alias("cve_entidad"),
            pl.col("NOM_ENT").alias("nom_entidad"),
            entero("CVE_MUN").alias("cve_municipio"),
            pl.col("NOM_MUN").alias("nom_municipio"),
            pl.col("P4AB_2").cast(pl.Float64).alias("edad_primer_union"),
            pl.col("P4AB_1").cast(pl.Float64).alias("num_hijos"),
            pl.col("T_INSTRUM").alias("nivel_escolaridad"),
            entero("P3_1").alias("estado_civil_id"),
            entero("P3_1").replace_strict(ESTADO_CONYUGAL).alias("estado_civil_desc"),
            entero("ESTRATO").alias("estrato_socioeconomico"),
            entero("P4_1").alias("pareja_trabaja_id"),
            entero("P4_1").replace_strict(SI_NO).alias("pareja_trabaja_desc"),
            pl.col("P4_2").cast(pl.Float64).alias("ingreso_pareja"),
            entero("P4_11").alias("dinero_propio_id"),
            entero("P4_11").replace_strict(SI_NO).alias("dinero_propio_desc"),
            entero("P4_8_6").alias("apoyo_gobierno_id"),
            entero("P4_8_6").replace_strict(SI_NO).alias("apoyo_gobierno_desc"),
            entero("P4_12_3").alias("tiene_ahorros_id"),
            entero("P4_12_3").replace_strict(SI_NO).alias("tiene_ahorros_desc"),
            entero("P4_12_4").alias("propietaria_vivienda_id"),
            entero("P4_12_4").replace_strict(SI_NO).alias("propietaria_vivienda_desc"),
            pl.col("sufrio_violencia_pareja"),
            entero("FAC_MUJ").alias("factor_expansion"),
            pl.lit(2021, dtype=pl.Int64).alias("anio_encuesta"),
        )
    )
    for (entidad, municipio), nombre in NOMBRES_MUNICIPIO.items():
        extracto = extracto.with_columns(
            pl.when((pl.col("cve_entidad") == entidad) & (pl.col("cve_municipio") == municipio))
            .then(pl.lit(nombre)).otherwise(pl.col("nom_municipio")).alias("nom_municipio")
        )
    return extracto


def comprobar_contra_notebooks(extracto: pl.DataFrame) -> list[tuple[str, object, object]]:
    """Repite los pasos de los notebooks y compara con las cifras de sus salidas guardadas.

    Los pasos son los de `eda.ipynb` y `limpieza_de_datos.ipynb`: conteos del
    archivo crudo, quitar filas idénticas, pasar 98/99 y 999998/999999 a nulos
    y detectar atípicos con el rango intercuartílico. En el notebook las
    celdas de imputación no se ejecutaron antes de los atípicos, así que aquí
    tampoco se imputa.

    Args:
        extracto (pl.DataFrame): resultado de `construir_extracto`.

    Returns:
        list[tuple[str, object, object]]: nombre, valor obtenido y valor del notebook.
    """
    df = extracto
    r = [
        ("filas y columnas", df.shape, (110127, 24)),
        ("nombres de municipio distintos", df["nom_municipio"].n_unique(), 1206),
    ]
    for columna, esperado in [("cve_entidad", 32), ("cve_municipio", 269), ("edad_primer_union", 71),
                              ("num_hijos", 5), ("nivel_escolaridad", 6), ("estado_civil_id", 6),
                              ("estrato_socioeconomico", 4), ("ingreso_pareja", 546), ("factor_expansion", 3004)]:
        r.append((f"valores distintos de {columna}", df[columna].n_unique(), esperado))
    for columna, esperado in [("edad_primer_union", 85567), ("ingreso_pareja", 61147), ("num_hijos", 19436)]:
        r.append((f"nulos de {columna}", df[columna].null_count(), esperado))
    for columna, esperado in [("ingreso_pareja", 86351.046039), ("factor_expansion", 458.774588),
                              ("num_hijos", 2.517571), ("edad_primer_union", 13.198453)]:
        r.append((f"media de {columna}", round(df[columna].mean(), 6), esperado))
    for columna, valores, esperado in [("edad_primer_union", [0.0, 97.0], 3478), ("edad_primer_union", [98.0], 656),
                                       ("edad_primer_union", [99.0], 227), ("ingreso_pareja", [999998.0], 3963),
                                       ("ingreso_pareja", [999999.0], 32)]:
        r.append((f"{columna} en {valores}", df.filter(pl.col(columna).is_in(valores)).height, esperado))
    for columna, esperado in [("pareja_trabaja_desc", 48980), ("dinero_propio_desc", 57662),
                              ("apoyo_gobierno_desc", 15174), ("tiene_ahorros_desc", 11940),
                              ("propietaria_vivienda_desc", 72990)]:
        r.append((f"respuestas Sí en {columna}", int((df[columna] == "Sí").sum()), esperado))
    r.append(("sufrio_violencia_pareja igual a 1", int(df["sufrio_violencia_pareja"].sum()), 19306))
    r.append(("estrato 2", int((df["estrato_socioeconomico"] == 2).sum()), 57200))

    r.append(("filas idénticas", int(df.is_duplicated().sum()), 7882))
    df = df.unique()
    r.append(("filas sin las idénticas", df.height, 105753))
    r.append(("ingreso_pareja igual a 999997", df.filter(pl.col("ingreso_pareja") == 999997.0).height, 63))
    df = df.with_columns(
        pl.when(pl.col("edad_primer_union").is_in([98.0, 99.0])).then(None)
        .otherwise(pl.col("edad_primer_union")).alias("edad_primer_union"),
        pl.when(pl.col("ingreso_pareja").is_in([999998.0, 999999.0])).then(None)
        .otherwise(pl.col("ingreso_pareja")).alias("ingreso_pareja"),
    )
    for columna, esperado in [("edad_primer_union", 82091), ("num_hijos", 19231), ("ingreso_pareja", 60860)]:
        r.append((f"nulos de {columna} después de limpiar", df[columna].null_count(), esperado))
    nulos = df.filter(pl.col("ingreso_pareja").is_null())
    por_estado = dict(nulos.group_by("estado_civil_desc").len().rows())
    for estado, esperado in [("Casada", 26463), ("Unión libre", 12187), ("Soltera", 10634), ("Viuda", 7104)]:
        r.append((f"nulos de ingreso_pareja en {estado}", por_estado.get(estado), esperado))
    por_trabajo = dict(nulos.group_by("pareja_trabaja_desc").len().rows())
    for valor, esperado in [("No", 56894), ("Sí", 3966)]:
        r.append((f"nulos de ingreso_pareja con pareja_trabaja {valor}", por_trabajo.get(valor), esperado))
    for columna, esperado in [("edad_primer_union", (-17.5, 34.5, 990)), ("num_hijos", (-2.0, 6.0, 0)),
                              ("ingreso_pareja", (-4500.0, 9900.0, 4921))]:
        q1, q3 = df[columna].quantile(0.25), df[columna].quantile(0.75)
        bajo, alto = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        fuera = df.filter((pl.col(columna) < bajo) | (pl.col(columna) > alto)).height
        r.append((f"cercas y atípicos de {columna}", (round(bajo, 2), round(alto, 2), fuera), esperado))
    return r


def ejecutar_endireh_microdatos() -> pl.DataFrame:
    """Descarga los microdatos, arma el extracto, lo guarda y lo compara con los notebooks.

    Returns:
        pl.DataFrame: el extracto reconstruido.
    """
    seccion("ENDIREH 2021, extracto por persona de las prácticas 3 y 4")
    extracto = construir_extracto(descargar_microdatos())
    destino = RUTA_DESCARGAS / ENDIREH_MICRODATOS["salida"]
    destino.parent.mkdir(parents=True, exist_ok=True)
    extracto.write_csv(destino)
    print(f"{destino.name}: {extracto.height:,} filas y {extracto.width} columnas")

    comprobaciones = comprobar_contra_notebooks(extracto)
    for nombre, obtenido, esperado in comprobaciones:
        print(f"{'igual  ' if obtenido == esperado else 'DISTINTO'} {nombre}: {obtenido} (notebook: {esperado})")
    distintas = [c for c in comprobaciones if c[1] != c[2]]
    print(f"{len(comprobaciones) - len(distintas)} de {len(comprobaciones)} cifras iguales a las de los notebooks")
    assert not distintas, "el extracto reconstruido no coincide con el de la práctica 3"
    return extracto


if __name__ == "__main__":
    ejecutar_endireh_microdatos()
