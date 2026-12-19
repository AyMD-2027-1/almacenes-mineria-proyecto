"""
Reglas de asociación entre las características de una canción del chart y su
etiqueta de misoginia (P1 y P3).

Una transacción es una canción del chart de Spotify México con etiqueta humana de
MiSonGyny; sus versiones con distinto identificador de Spotify cuentan una sola
vez. Sus ítems son el macrogénero y el país del artista, la época en la que
entró al chart, su mejor posición, cuántas semanas estuvo y si es misógina. La
categoría (sexualización, violencia, odio) no es un ítem: implica por definición
que la canción es misógina y solo daría reglas triviales.

Este script se ejecuta desde pipeline/ con:
    python -m src.modeling.reglas
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
from mlxtend.frequent_patterns import association_rules, fpgrowth

sys.path.append(str(Path(__file__).resolve().parents[2]))

from config.parametros import REGLAS  # noqa: E402
from config.rutas import (  # noqa: E402
    RUTA_DATA_SAMPLE,
    RUTA_ESTRELLA,
    RUTA_GRAPHS_E3,
    RUTA_RESULTADOS_E3,
)
from src.eda.estilo import TINTA, aplicar_estilo  # noqa: E402
from src.modeling.figuras import guardar_figura  # noqa: E402
from src.registro import registrar_etapa, seccion  # noqa: E402

RUTA_MUESTRA_TRANSACCIONES = RUTA_DATA_SAMPLE / "muestra_transacciones.csv"
MISOGINA = "letra: misógina"
NO_MISOGINA = "letra: no misógina"
# Macrogéneros que no describen a la canción; no generan ítem.
SIN_GENERO = ["sin etiqueta", "otro"]
# Columnas de la tabla transaccional que identifican a la canción y no son ítems.
IDENTIFICADORES = ["track_id", "artista"]


def nivel(valor: pl.Expr, cortes: dict[str, int], resto: str) -> pl.Expr:
    """Discretiza un número con los cortes de config.yaml.

    Args:
        valor (pl.Expr): columna numérica.
        cortes (dict[str, int]): nombre de cada nivel y su último valor, de menor a mayor.
        resto (str): nombre del nivel que sigue al último corte.

    Returns:
        pl.Expr: nombre del nivel.
    """
    expresion = pl.when(valor.is_null()).then(None)
    for nombre, limite in cortes.items():
        expresion = expresion.when(valor <= limite).then(pl.lit(nombre))
    return expresion.otherwise(pl.lit(resto))


def epoca(anio: pl.Expr) -> pl.Expr:
    """Asigna la época de config.yaml a un año.

    Args:
        anio (pl.Expr): año.

    Returns:
        pl.Expr: nombre de la época más reciente que ya había empezado.
    """
    expresion = pl.when(anio.is_null()).then(None)
    for nombre, inicio in sorted(REGLAS["epocas"].items(), key=lambda e: -e[1]):
        expresion = expresion.when(anio >= inicio).then(pl.lit(nombre))
    return expresion.otherwise(None)


def leer_del_dw() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Lee del esquema estrella las canciones y su consumo nacional por mes.

    Las versiones de una canción comparten `clave_cancion` y se juntan en una
    sola: la de menor `track_id` entre las que tienen etiqueta de MiSonGyny, o
    entre todas si ninguna la tiene. En cada mes se toma la mejor posición de las
    versiones y el máximo de sus semanas, para no contar dos veces una semana en
    que aparecieron ambas. El hecho repite los valores nacionales en cada entidad, así que se toma
    una fila por canción y mes.

    Returns:
        tuple[pl.DataFrame, pl.DataFrame]: canciones con `track_id`, `artista`,
            `macrogenero`, `pais_artista` y `es_misogina`, y consumo con `track_id`,
            `fecha`, `mejor_posicion` y `semanas_en_chart`.
    """
    dimension = pl.read_parquet(RUTA_ESTRELLA / "dim_cancion.parquet", columns=[
        "cancion_key", "spotify_id", "clave_cancion", "artista_principal", "macrogenero", "pais_artista",
        "es_misogina"])
    representante = (
        dimension.sort(pl.col("es_misogina").is_null(), "spotify_id")
        .group_by("clave_cancion", maintain_order=True)
        .agg(pl.col("spotify_id").first().alias("track_id"))
    )
    claves = dimension.join(representante, on="clave_cancion").select("cancion_key", "track_id")
    canciones = (
        dimension.join(representante, on="clave_cancion")
        .filter(pl.col("spotify_id") == pl.col("track_id"))
        .select("track_id", pl.col("artista_principal").alias("artista"), "macrogenero", "pais_artista", "es_misogina")
    )
    fechas = pl.read_parquet(RUTA_ESTRELLA / "dim_fecha.parquet", columns=["fecha_key", "fecha"])
    consumo = (
        pl.read_parquet(RUTA_ESTRELLA / "fact_consumo_musical.parquet", columns=[
            "cancion_key", "fecha_key", "mejor_posicion_nacional", "semanas_en_chart_nacional"])
        .unique(["cancion_key", "fecha_key"])
        .join(claves, on="cancion_key")
        .join(fechas, on="fecha_key")
        .group_by("track_id", "fecha")
        .agg(
            pl.col("mejor_posicion_nacional").min().alias("mejor_posicion"),
            pl.col("semanas_en_chart_nacional").max().alias("semanas_en_chart"),
        )
    )
    return canciones, consumo


def construir_transacciones(canciones: pl.DataFrame, consumo: pl.DataFrame) -> pl.DataFrame:
    """Arma la tabla transaccional: una fila por canción y una columna por atributo.

    Args:
        canciones (pl.DataFrame): canciones del DW, con `artista` y `es_misogina`.
        consumo (pl.DataFrame): consumo nacional, una fila por canción y mes.

    Returns:
        pl.DataFrame: `track_id`, `artista` y un ítem por columna; nulo si el
            dato no existe.
    """
    historia = consumo.group_by("track_id").agg(
        pl.col("fecha").min().dt.year().alias("anio_entrada"),
        pl.col("mejor_posicion").min(),
        pl.col("semanas_en_chart").sum().alias("semanas"),
    )
    return (
        canciones.filter(pl.col("es_misogina").is_not_null())
        .join(historia, on="track_id")
        .select(
            "track_id",
            "artista",
            pl.when(~pl.col("macrogenero").is_in(SIN_GENERO))
            .then(pl.format("género: {}", "macrogenero")).alias("genero"),
            pl.when(pl.col("pais_artista").is_not_null())
            .then(pl.when(pl.col("pais_artista") == "MX").then(pl.lit("artista: de México"))
                  .otherwise(pl.lit("artista: de otro país"))).alias("pais"),
            pl.format("entrada: {}", epoca(pl.col("anio_entrada"))).alias("epoca"),
            pl.format("posición: {}", nivel(pl.col("mejor_posicion"), REGLAS["posiciones"], "top 51-200")).alias("posicion"),
            pl.format("permanencia: {}", nivel(pl.col("semanas"), REGLAS["permanencias"], "más de 26 semanas")).alias("permanencia"),
            pl.when("es_misogina").then(pl.lit(MISOGINA)).otherwise(pl.lit(NO_MISOGINA)).alias("letra"),
        )
        .sort("track_id")
    )


def matriz_de_items(transacciones: pl.DataFrame) -> pd.DataFrame:
    """Convierte las transacciones en la matriz lógica que pide mlxtend.

    Args:
        transacciones (pl.DataFrame): resultado de `construir_transacciones`.

    Returns:
        pd.DataFrame: una fila por canción y una columna lógica por ítem.
    """
    identificadores = [c for c in IDENTIFICADORES if c in transacciones.columns]
    largo = transacciones.unpivot(index=identificadores, value_name="item").drop_nulls("item")
    ancho = largo.with_columns(pl.lit(True).alias("si")).pivot(on="item", index="track_id", values="si").fill_null(False)
    ancho = ancho.sort("track_id").drop("track_id")
    return pd.DataFrame({c: ancho[c].to_numpy() for c in sorted(ancho.columns)})


def minar(matriz: pd.DataFrame, soporte: float, confianza: float) -> pl.DataFrame:
    """Ejecuta FP-Growth y deja todas las reglas que pasan los umbrales.

    Args:
        matriz (pd.DataFrame): matriz lógica de ítems.
        soporte (float): soporte mínimo.
        confianza (float): confianza mínima.

    Returns:
        pl.DataFrame: antecedente y consecuente (listas ordenadas), soporte,
            confianza, lift y canciones que cumplen la regla completa.
    """
    esquema = {"antecedente": pl.List(pl.String), "consecuente": pl.List(pl.String), "soporte": pl.Float64,
               "confianza": pl.Float64, "lift": pl.Float64, "canciones": pl.Int64}
    frecuentes = fpgrowth(matriz, min_support=soporte, use_colnames=True, max_len=REGLAS["items_maximos"])
    if frecuentes.empty:
        return pl.DataFrame(schema=esquema)
    reglas = association_rules(frecuentes, metric="confidence", min_threshold=confianza)
    return pl.DataFrame(
        [
            (sorted(r.antecedents), sorted(r.consequents), r.support, r.confidence, r.lift, round(r.support * len(matriz)))
            for r in reglas.itertuples()
        ],
        schema=esquema, orient="row",
    )


def filtrar(reglas: pl.DataFrame) -> pl.DataFrame:
    """Quita las reglas que no responden la pregunta, las triviales y las redundantes.

    Se quedan las que concluyen solo si la letra es misógina o no: las demás
    (por ejemplo, regional mexicano implica artista de México) describen el
    chart y no a P1. Después se quitan las de lift menor o igual a 1 y las que
    agregan ítems sin subir la confianza frente a cualquier regla más corta, se
    haya conservado o no.

    Args:
        reglas (pl.DataFrame): resultado de `minar`.

    Returns:
        pl.DataFrame: reglas útiles, de mayor a menor lift.
    """
    candidatas = reglas.filter(
        pl.col("consecuente").list.len() == 1,
        pl.col("consecuente").list.first().is_in([MISOGINA, NO_MISOGINA]),
        pl.col("lift") > 1,
    ).with_columns(pl.col("consecuente").list.first())
    filas = candidatas.sort(pl.col("antecedente").list.len(), pl.col("antecedente").list.join("|")).to_dicts()
    utiles = []
    for regla in filas:
        items = set(regla["antecedente"])
        redundante = any(
            otra["consecuente"] == regla["consecuente"] and set(otra["antecedente"]) < items
            and regla["confianza"] < otra["confianza"] + REGLAS["mejora_minima"]
            for otra in filas
        )
        if not redundante:
            utiles.append(regla)
    return pl.DataFrame(utiles, schema=candidatas.schema).sort(
        ["lift", "soporte"], descending=True
    ).with_columns(pl.col("antecedente").list.join(" + "))


def agregar_artistas(reglas: pl.DataFrame, transacciones: pl.DataFrame, matriz: pd.DataFrame) -> pl.DataFrame:
    """Agrega cuántos artistas sostienen cada regla y su confianza si cada artista cuenta una vez.

    Si la confianza por artista queda muy debajo de la confianza, la regla depende
    de unos cuantos artistas con muchas canciones.

    Args:
        reglas (pl.DataFrame): resultado de `filtrar`.
        transacciones (pl.DataFrame): tabla transaccional, con `artista`.
        matriz (pd.DataFrame): matriz lógica de ítems, con las canciones ordenadas
            por `track_id`.

    Returns:
        pl.DataFrame: las mismas reglas con `artistas` y `confianza_por_artista`.
    """
    artistas = transacciones.sort("track_id")["artista"]
    sostenes, confianzas = [], []
    for antecedente, consecuente in reglas.select("antecedente", "consecuente").iter_rows():
        cumplen = pl.DataFrame({
            "artista": artistas,
            "antecedente": matriz[antecedente.split(" + ")].all(axis=1).to_numpy(),
            "consecuente": matriz[consecuente].to_numpy(),
        }).filter(pl.col("antecedente"))
        sostenes.append(cumplen.filter(pl.col("consecuente"))["artista"].n_unique())
        por_artista = cumplen.group_by("artista", maintain_order=True).agg(pl.col("consecuente").mean())
        confianzas.append(por_artista["consecuente"].mean())
    return reglas.with_columns(
        pl.Series("artistas", sostenes, dtype=pl.Int64),
        pl.Series("confianza_por_artista", confianzas, dtype=pl.Float64),
    )


def tabla_sensibilidad(matriz: pd.DataFrame) -> pl.DataFrame:
    """Cuenta cuántas reglas deja cada combinación de umbrales.

    Args:
        matriz (pd.DataFrame): matriz lógica de ítems.

    Returns:
        pl.DataFrame: soporte, confianza, canciones mínimas, reglas totales y reglas útiles.
    """
    filas = []
    for c in REGLAS["combinaciones"]:
        reglas = minar(matriz, c["soporte"], c["confianza"])
        utiles = filtrar(reglas)
        filas.append({
            "soporte": c["soporte"], "confianza": c["confianza"],
            "canciones_minimas": int(-(-c["soporte"] * len(matriz) // 1)),
            "reglas": reglas.height, "reglas_utiles": utiles.height,
            "concluyen_misogina": utiles.filter(pl.col("consecuente") == MISOGINA).height,
            "elegida": c["soporte"] == REGLAS["soporte_minimo"] and c["confianza"] == REGLAS["confianza_minima"],
        })
    return pl.DataFrame(filas)


def figura_reglas(reglas: pl.DataFrame, carpeta: Path) -> None:
    """Dibuja soporte contra confianza, con el lift en color.

    Args:
        reglas (pl.DataFrame): reglas útiles.
        carpeta (Path): carpeta de destino.
    """
    aplicar_estilo()
    fig, eje = plt.subplots(figsize=(8, 4.8))
    marcas = {MISOGINA: ("o", "concluye que es misógina"), NO_MISOGINA: ("s", "concluye que no lo es")}
    limites = {"vmin": 1, "vmax": reglas["lift"].max()}
    puntos = None
    for consecuente, (marca, texto) in marcas.items():
        grupo = reglas.filter(pl.col("consecuente") == consecuente)
        if grupo.height:
            puntos = eje.scatter(grupo["soporte"].to_numpy(), grupo["confianza"].to_numpy(), c=grupo["lift"].to_numpy(),
                                 cmap="Blues", marker=marca, s=70, edgecolor=TINTA, linewidth=0.7, label=texto, **limites)
    fig.colorbar(puntos, ax=eje, label="Lift")
    eje.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    eje.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    eje.set_axisbelow(True)
    eje.set(xlabel="Soporte (parte de las canciones)", ylabel="Confianza")
    eje.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=2)
    guardar_figura(fig, carpeta, "reglas_dispersion")


def ejecutar_reglas(transacciones: pl.DataFrame | None = None, salida: Path = RUTA_RESULTADOS_E3,
                    imagenes: Path = RUTA_GRAPHS_E3) -> pl.DataFrame:
    """Construye las transacciones, compara umbrales y guarda las reglas.

    Args:
        transacciones (pl.DataFrame | None): tabla transaccional; None la arma con
            el esquema estrella y actualiza la copia de data/sample/.
        salida (Path): carpeta de las tablas.
        imagenes (Path): carpeta de la figura.

    Returns:
        pl.DataFrame: reglas útiles con los umbrales elegidos.
    """
    seccion("Reglas de asociación")
    if transacciones is None:
        transacciones = construir_transacciones(*leer_del_dw())
        transacciones.write_csv(RUTA_MUESTRA_TRANSACCIONES)
    matriz = matriz_de_items(transacciones)
    base = matriz[MISOGINA].mean()
    print(f"Transacciones: {len(matriz):,}; ítems distintos: {matriz.shape[1]}; misóginas: {base:.1%}")

    salida.mkdir(parents=True, exist_ok=True)
    sensibilidad = tabla_sensibilidad(matriz)
    reglas = filtrar(minar(matriz, REGLAS["soporte_minimo"], REGLAS["confianza_minima"]))
    if "artista" in transacciones.columns:
        reglas = agregar_artistas(reglas, transacciones, matriz)
    sensibilidad.write_csv(salida / "reglas_sensibilidad.csv")
    reglas.write_csv(salida / "reglas.csv")
    pl.DataFrame({"item": list(matriz.columns), "canciones": [int(matriz[c].sum()) for c in matriz.columns]}).sort(
        "canciones", descending=True).write_csv(salida / "reglas_items.csv")
    figura_reglas(reglas, imagenes)
    with pl.Config(tbl_rows=30, fmt_str_lengths=110, tbl_width_chars=200):
        print(sensibilidad, reglas)
    registrar_etapa("reglas", "reglas", len(matriz), reglas.height, "reglas útiles con los umbrales elegidos")
    return reglas


if __name__ == "__main__":
    ejecutar_reglas()
