"""
Índice de misoginia del chart frente a la violencia de género registrada (P2 y
P4 de E0).

P2 se responde de tres formas, porque cada una falla de manera distinta:
- entre entidades: el índice de cada entidad contra sus tasas del SESNSP y la
  prevalencia de la ENDIREH. Lo afecta cómo registra cada fiscalía (E2, H4).
- dentro de cada entidad: se quita el promedio de cada entidad y de cada año, y
  se correlacionan las desviaciones. Así cada estado se compara consigo mismo y
  no pesa lo que pasó en todo el país.
- serie nacional mensual: en niveles y en cambio contra el mismo mes del año
  anterior, porque dos series con tendencia se correlacionan aunque no tengan
  relación.

El homicidio doloso total sirve de control: si el índice se correlaciona igual
con él, la relación no es propia de la violencia de género.

P4 compara la mezcla de tipos de la música con la del SESNSP y la ENDIREH, y la
correlación entre entidades de cada tipo con su delito correspondiente.

Solo lee los índices agregados que guarda `chart` y los datos de E2, así que no
necesita las letras.

Este script se ejecuta desde pipeline/ con:
    python -m src.modeling.correlacion
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.ticker import PercentFormatter
from scipy import stats

sys.path.append(str(Path(__file__).resolve().parents[2]))

from config.parametros import CORRELACION  # noqa: E402
from config.rutas import RUTA_ANALITICO_VIOLENCIA, RUTA_GRAPHS_E3, RUTA_RESULTADOS_E3  # noqa: E402
from src.eda.estilo import COLORES, REFERENCIA, aplicar_estilo  # noqa: E402
from src.eda.vistas import contexto, tasas_entidad_anio, violencia  # noqa: E402
from src.modeling.figuras import guardar_figura  # noqa: E402
from src.registro import registrar_etapa, seccion  # noqa: E402

# Delitos del SESNSP que se comparan y el nombre con que se reportan. "control"
# es el homicidio doloso de hombres y mujeres.
DELITOS = {"feminicida": "Feminicidio", "sexual": "Delitos sexuales", "física": "Lesiones dolosas (mujeres)",
           "sin distinguir": "Violencia familiar", "control": "Homicidio doloso (control)"}
# ENDIREH: prevalencia de violencia contra las mujeres de 15 años y más, por tipo.
PREVALENCIAS = {"prevalencia_total": "Total", "prevalencia_psicologica": "Psicológica",
                "prevalencia_fisica": "Física", "prevalencia_sexual": "Sexual",
                "prevalencia_economica_patrimonial": "Económica o patrimonial"}
# Tipo del índice de la música que corresponde a cada delito o prevalencia (P4).
PAREJAS_TIPO = [("indice_S", "sexual", "prevalencia_sexual"), ("indice_V", "física", "prevalencia_fisica"),
                ("indice_H", "sin distinguir", "prevalencia_psicologica")]
NOMBRE_INDICE = {"indice": "Misoginia total", "indice_S": "Sexualización", "indice_V": "Violencia",
                 "indice_H": "Odio"}


def tasas() -> pl.DataFrame:
    """Calcula la tasa por 100 mil mujeres de cada delito, por entidad y año.

    Las lesiones usan las víctimas mujeres, porque las carpetas incluyen
    hombres; el resto usa carpetas. El homicidio de control usa carpetas.

    Returns:
        pl.DataFrame: una fila por entidad y año, con una columna por delito.
    """
    poblacion = contexto().select("cve_ent", pl.col("anio").cast(pl.Int32), "poblacion_mujeres")
    control = (violencia().filter((pl.col("origen") == "SESNSP") & (pl.col("tipo_lgamvlv") == "control"))
               .group_by("cve_ent", "anio").agg(pl.col("carpetas").sum())
               .join(poblacion, on=["cve_ent", "anio"])
               .select("cve_ent", "anio", (pl.col("carpetas") / pl.col("poblacion_mujeres") * 1e5).alias("control")))
    genero = tasas_entidad_anio().with_columns(
        pl.when(pl.col("tipo_lgamvlv") == "física").then(pl.col("tasa_victimas")).otherwise(pl.col("tasa_carpetas"))
        .alias("tasa")).pivot("tipo_lgamvlv", index=["cve_ent", "anio"], values="tasa")
    return genero.join(control, on=["cve_ent", "anio"], how="left").sort("cve_ent", "anio")


def correlacionar(x: np.ndarray, y: np.ndarray) -> dict:
    """Calcula Spearman y Pearson con su p-valor, ignorando faltantes.

    Args:
        x (np.ndarray): primera variable.
        y (np.ndarray): segunda variable.

    Returns:
        dict: `n`, `spearman`, `p_spearman`, `pearson` y `p_pearson`.
    """
    validos = ~(np.isnan(x) | np.isnan(y))
    x, y = x[validos], y[validos]
    spearman = stats.spearmanr(x, y)
    pearson = stats.pearsonr(x, y)
    return {"n": int(validos.sum()), "spearman": float(spearman.statistic), "p_spearman": float(spearman.pvalue),
            "pearson": float(pearson.statistic), "p_pearson": float(pearson.pvalue)}


def quitar_efectos(tabla: pl.DataFrame, columnas: list[str]) -> pl.DataFrame:
    """Resta a cada columna el promedio de su entidad y de su año (doble centrado).

    Lo que queda es cuánto se aparta una entidad, en un año, de lo que se
    esperaría por ser esa entidad y por ser ese año.

    Args:
        tabla (pl.DataFrame): panel con `cve_ent` y `anio`.
        columnas (list[str]): columnas a centrar.

    Returns:
        pl.DataFrame: el mismo panel con las columnas centradas.
    """
    return tabla.with_columns(
        (pl.col(c) - pl.col(c).mean().over("cve_ent") - pl.col(c).mean().over("anio") + pl.col(c).mean()).alias(c)
        for c in columnas)


def entre_entidades(indice: pl.DataFrame, delitos: pl.DataFrame, endireh: pl.DataFrame) -> pl.DataFrame:
    """Correlaciona el índice de cada entidad con sus tasas y prevalencias.

    Para el SESNSP usa todo el periodo; para la ENDIREH, el índice del mismo año
    de la encuesta. Repite el SESNSP sin las entidades con problemas de registro.

    Args:
        indice (pl.DataFrame): índice por entidad y año.
        delitos (pl.DataFrame): tasas por entidad y año (`tasas`).
        endireh (pl.DataFrame): prevalencias por entidad y año de la encuesta.

    Returns:
        pl.DataFrame: una fila por índice, medida y muestra.
    """
    anios = CORRELACION["anios"]
    periodo = (indice.filter(pl.col("anio").is_between(*anios))
               .group_by("cve_ent").agg(*[((pl.col(c) * pl.col("streams")).sum() / pl.col("streams").sum()).alias(c)
                                          for c in NOMBRE_INDICE]))
    promedio = delitos.filter(pl.col("anio").is_between(*anios)).group_by("cve_ent").agg(
        pl.col(d).mean() for d in DELITOS)
    corte = periodo.join(promedio, on="cve_ent")
    sin_registro = corte.filter(~pl.col("cve_ent").is_in(CORRELACION["entidades_registro_dudoso"]))
    filas = []
    for columna in NOMBRE_INDICE:
        for delito, nombre in DELITOS.items():
            for muestra, datos in (("32 entidades", corte), ("sin registro dudoso", sin_registro)):
                filas.append({"indice": columna, "fuente": "SESNSP", "medida": nombre, "muestra": muestra,
                              "periodo": f"{anios[0]}–{anios[1]}",
                              **correlacionar(datos[columna].to_numpy(), datos[delito].to_numpy())})
        for prevalencia, nombre in PREVALENCIAS.items():
            datos = endireh.join(indice, on=["cve_ent", "anio"])
            filas.append({"indice": columna, "fuente": "ENDIREH", "medida": nombre, "muestra": "32 entidades × 2 años",
                          "periodo": ", ".join(str(a) for a in sorted(endireh["anio"].unique())),
                          **correlacionar(datos[columna].to_numpy(), datos[prevalencia].to_numpy())})
    return pl.DataFrame(filas)


def dentro_de_entidades(indice: pl.DataFrame, delitos: pl.DataFrame) -> pl.DataFrame:
    """Correlaciona los cambios de cada entidad respecto a sí misma.

    Args:
        indice (pl.DataFrame): índice por entidad y año.
        delitos (pl.DataFrame): tasas por entidad y año.

    Returns:
        pl.DataFrame: una fila por índice y delito.
    """
    panel = indice.filter(pl.col("anio").is_between(*CORRELACION["anios"])).join(
        delitos, on=["cve_ent", "anio"]).drop_nulls(list(DELITOS))
    centrado = quitar_efectos(panel, list(NOMBRE_INDICE) + list(DELITOS))
    return pl.DataFrame([
        {"indice": c, "medida": nombre, **correlacionar(centrado[c].to_numpy(), centrado[d].to_numpy())}
        for c in NOMBRE_INDICE for d, nombre in DELITOS.items()])


def serie_nacional(mensual: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Une el índice nacional mensual con las tasas nacionales del mismo mes.

    Args:
        mensual (pl.DataFrame): índice nacional por mes (`chart`).

    Returns:
        tuple[pl.DataFrame, pl.DataFrame]: la serie unida y sus correlaciones en
            niveles y en cambio anual.
    """
    anios = CORRELACION["anios"]
    poblacion = (contexto().group_by(pl.col("anio").cast(pl.Int32)).agg(pl.col("poblacion_mujeres").sum()))
    datos = violencia().filter((pl.col("origen") == "SESNSP") & pl.col("tipo_lgamvlv").is_in(list(DELITOS)))
    medida = pl.when(pl.col("tipo_lgamvlv") == "física").then(pl.col("victimas_mujeres")).otherwise(pl.col("carpetas"))
    nacional = (datos.group_by("fecha", "anio", "tipo_lgamvlv").agg(medida.sum().alias("total"))
                .join(poblacion, on="anio").with_columns((pl.col("total") / pl.col("poblacion_mujeres") * 1e5)
                                                         .alias("tasa"))
                .pivot("tipo_lgamvlv", index="fecha", values="tasa"))
    serie = (mensual.with_columns(pl.col("fecha").str.to_date())
             .filter(pl.col("fecha").dt.year().is_between(*anios))
             .join(nacional, on="fecha").sort("fecha"))
    cambio = serie.with_columns(pl.col(c) - pl.col(c).shift(12) for c in list(NOMBRE_INDICE) + list(DELITOS))[12:]
    filas = [{"indice": c, "medida": nombre, "forma": forma,
              **correlacionar(datos_forma[c].to_numpy(), datos_forma[d].to_numpy())}
             for forma, datos_forma in (("niveles", serie), ("cambio anual", cambio))
             for c in NOMBRE_INDICE for d, nombre in DELITOS.items()]
    return serie, pl.DataFrame(filas)


def composicion(anual: pl.DataFrame, delitos: pl.DataFrame, endireh: pl.DataFrame) -> pl.DataFrame:
    """Compara la mezcla de tipos de la música con la de las fuentes oficiales (P4).

    La música se mide como parte de los streams misóginos que es de cada tipo.
    El SESNSP, como parte de las tasas de delitos sexuales, lesiones y violencia
    familiar; la ENDIREH, con la prevalencia nacional de cada tipo.

    Args:
        anual (pl.DataFrame): índice nacional por año (`chart`).
        delitos (pl.DataFrame): tasas por entidad y año.
        endireh (pl.DataFrame): prevalencias por entidad y año de la encuesta.

    Returns:
        pl.DataFrame: fuente, tipo de la LGAMVLV, medida y valor.
    """
    anios = CORRELACION["anios"]
    musica = anual.filter(pl.col("anio").is_between(*anios)).with_columns(
        (pl.col("streams") * pl.col("cobertura")).alias("peso"))
    total = (musica["indice"] * musica["peso"]).sum()
    filas = [{"fuente": "Música (este proyecto)", "tipo_lgamvlv": tipo, "categoria": nombre,
              "valor": float((musica[columna] * musica["peso"]).sum() / total), "unidad": "parte de lo misógino"}
             for columna, tipo, nombre in (("indice_S", "sexual", "Sexualización"), ("indice_V", "física", "Violencia"),
                                           ("indice_H", "psicológica", "Odio"))]
    poblacion = contexto().select("cve_ent", pl.col("anio").cast(pl.Int32), "poblacion_mujeres")
    registrada = (delitos.filter(pl.col("anio").is_between(*anios)).join(poblacion, on=["cve_ent", "anio"])
                  .select(*[(pl.col(d) * pl.col("poblacion_mujeres")).sum().alias(d)
                            for d in ("sexual", "física", "sin distinguir")]))
    suma = sum(registrada[d][0] for d in registrada.columns)
    filas += [{"fuente": "SESNSP", "tipo_lgamvlv": tipo, "categoria": DELITOS[d], "valor": registrada[d][0] / suma,
               "unidad": "parte de los registros"}
              for d, tipo in (("sexual", "sexual"), ("física", "física"), ("sin distinguir", "psicológica y física"))]
    peso = pl.col("poblacion_mujeres_15_mas")
    nacional = endireh.select(*[((pl.col(p) * peso).sum() / peso.sum()).alias(p) for p in PREVALENCIAS])
    filas += [{"fuente": "ENDIREH", "tipo_lgamvlv": tipo, "categoria": PREVALENCIAS[p],
               "valor": nacional[p][0] / 100, "unidad": "prevalencia en los últimos 12 meses"}
              for p, tipo in (("prevalencia_sexual", "sexual"), ("prevalencia_fisica", "física"),
                              ("prevalencia_psicologica", "psicológica"),
                              ("prevalencia_economica_patrimonial", "económica y patrimonial"))]
    return pl.DataFrame(filas)


def por_tipo(indice: pl.DataFrame, delitos: pl.DataFrame, endireh: pl.DataFrame) -> pl.DataFrame:
    """Correlaciona, entre entidades, cada tipo de la música con su delito y su prevalencia.

    Args:
        indice (pl.DataFrame): índice por entidad y año.
        delitos (pl.DataFrame): tasas por entidad y año.
        endireh (pl.DataFrame): prevalencias por entidad y año de la encuesta.

    Returns:
        pl.DataFrame: una fila por tipo y fuente.
    """
    entre = entre_entidades(indice, delitos, endireh).filter(pl.col("muestra") != "sin registro dudoso")
    filas = []
    for columna, delito, prevalencia in PAREJAS_TIPO:
        for fuente, medida in (("SESNSP", DELITOS[delito]), ("ENDIREH", PREVALENCIAS[prevalencia])):
            filas.append(entre.filter((pl.col("indice") == columna) & (pl.col("fuente") == fuente)
                                      & (pl.col("medida") == medida)))
    return pl.concat(filas)


def figura_entidades(indice: pl.DataFrame, delitos: pl.DataFrame, carpeta: Path) -> None:
    """Dibuja el índice de cada entidad contra dos tasas: violencia familiar y homicidio.

    Args:
        indice (pl.DataFrame): índice por entidad y año.
        delitos (pl.DataFrame): tasas por entidad y año.
        carpeta (Path): carpeta de destino.
    """
    aplicar_estilo()
    anios = CORRELACION["anios"]
    datos = (indice.filter(pl.col("anio").is_between(*anios)).group_by("cve_ent", "entidad")
             .agg(((pl.col("indice") * pl.col("streams")).sum() / pl.col("streams").sum()).alias("indice"))
             .join(delitos.filter(pl.col("anio").is_between(*anios)).group_by("cve_ent")
                   .agg(pl.col(d).mean() for d in DELITOS), on="cve_ent"))
    dudosas = pl.col("cve_ent").is_in(CORRELACION["entidades_registro_dudoso"])
    fig, ejes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for eje, delito in zip(ejes, ("sin distinguir", "sexual")):
        for filtro, color, marca, etiqueta in ((~dudosas, COLORES[0], "o", "entidad"),
                                               (dudosas, COLORES[1], "^", "registro dudoso (E2)")):
            parte = datos.filter(filtro)
            eje.scatter(parte[delito], parte["indice"], color=color, marker=marca, s=30, label=etiqueta, zorder=2)
        r = correlacionar(datos["indice"].to_numpy(), datos[delito].to_numpy())
        eje.set(xlabel=f"{DELITOS[delito]} (tasa anual por 100 mil mujeres)", title=f"Spearman {r['spearman']:.2f} "
                f"(p = {r['p_spearman']:.2f}, n = {r['n']})")
        eje.title.set_fontsize(10)
    ejes[0].set_ylabel(f"Índice de misoginia, {anios[0]}–{anios[1]}")
    ejes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    # La leyenda va fuera de los ejes para no tapar puntos.
    manijas, etiquetas = ejes[0].get_legend_handles_labels()
    fig.legend(manijas, etiquetas, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncols=2, fontsize=9,
               frameon=False)
    guardar_figura(fig, carpeta, "correlacion_entidades")


def figura_serie(serie: pl.DataFrame, carpeta: Path) -> None:
    """Dibuja el índice nacional mensual junto a dos tasas nacionales, en escala relativa.

    Args:
        serie (pl.DataFrame): serie nacional unida (`serie_nacional`).
        carpeta (Path): carpeta de destino.
    """
    aplicar_estilo()
    fig, eje = plt.subplots(figsize=(8.5, 4))
    for columna, nombre, color, linea in (("indice", "Índice de misoginia", "black", "-"),
                                          ("sin distinguir", DELITOS["sin distinguir"], COLORES[0], "--"),
                                          ("sexual", DELITOS["sexual"], COLORES[1], ":")):
        valores = serie[columna]
        eje.plot(serie["fecha"], valores / valores.mean(), label=nombre, color=color, linestyle=linea,
                 linewidth=1.8 if columna == "indice" else 1.3)
    eje.axhline(1, color=REFERENCIA, linewidth=0.8)
    eje.set(xlabel="Mes", ylabel="Valor entre su promedio de 2015 a 2025")
    eje.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3, fontsize=9)
    guardar_figura(fig, carpeta, "correlacion_serie_nacional")


def ejecutar_correlacion(salida: Path = RUTA_RESULTADOS_E3, imagenes: Path = RUTA_GRAPHS_E3) -> dict:
    """Calcula las correlaciones de P2 y la comparación de tipos de P4.

    Args:
        salida (Path): carpeta de tablas; también es de donde lee los índices.
        imagenes (Path): carpeta de figuras.

    Returns:
        dict: las correlaciones principales.
    """
    seccion("Correlación con la violencia registrada")
    indice = pl.read_csv(salida / "chart_indice_entidad_anio.csv")
    delitos = tasas()
    endireh = contexto().filter(pl.col("prevalencia_total").is_not_null()).select(
        "cve_ent", pl.col("anio").cast(pl.Int64), "poblacion_mujeres_15_mas", *PREVALENCIAS)

    entre = entre_entidades(indice, delitos, endireh)
    dentro = dentro_de_entidades(indice, delitos)
    serie, nacional = serie_nacional(pl.read_csv(salida / "chart_indice_mensual.csv"))
    mezcla = composicion(pl.read_csv(salida / "chart_indice_anual.csv"), delitos, endireh)
    tipos = por_tipo(indice, delitos, endireh)
    for nombre, tabla in (("correlacion_entre_entidades", entre), ("correlacion_dentro_entidades", dentro),
                          ("correlacion_nacional", nacional), ("tipos_fuentes", mezcla),
                          ("correlacion_por_tipo", tipos)):
        tabla.write_csv(salida / f"{nombre}.csv")
    figura_entidades(indice, delitos, imagenes)
    figura_serie(serie, imagenes)

    def una(tabla: pl.DataFrame, **filtro) -> dict:
        fila = tabla.filter(*[pl.col(k) == v for k, v in filtro.items()]).row(0, named=True)
        return {k: fila[k] for k in ("n", "spearman", "p_spearman", "pearson", "p_pearson")}

    resumen = {
        "entre_entidades": {d: una(entre, indice="indice", fuente="SESNSP", medida=n, muestra="32 entidades")
                            for d, n in DELITOS.items()},
        "dentro_entidades": {d: una(dentro, indice="indice", medida=n) for d, n in DELITOS.items()},
        "nacional_cambio_anual": {d: una(nacional, indice="indice", medida=n, forma="cambio anual")
                                  for d, n in DELITOS.items()},
        "comparaciones": entre.height + dentro.height + nacional.height,
    }
    (salida / "metrics_correlacion.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2),
                                                     encoding="utf-8")
    with pl.Config(tbl_rows=80, tbl_cols=12, tbl_width_chars=220, float_precision=3):
        print(entre.filter(pl.col("indice") == "indice"), dentro.filter(pl.col("indice") == "indice"),
              nacional.filter(pl.col("indice") == "indice"), mezcla, tipos)
    registrar_etapa("correlacion", "indice frente a violencia", indice.height, resumen["comparaciones"],
                    "correlaciones entre entidades, dentro de cada entidad y nacionales")
    return resumen


def correlacion_o_aviso() -> None:
    """Corre la correlación si ya están el índice del chart y los datos de violencia."""
    if (RUTA_RESULTADOS_E3 / "chart_indice_entidad_anio.csv").exists() and RUTA_ANALITICO_VIOLENCIA.exists():
        ejecutar_correlacion()
        return
    print("Correlación omitida: falta el índice del chart (etapa chart) o los datos de violencia (E2).")


if __name__ == "__main__":
    ejecutar_correlacion()
