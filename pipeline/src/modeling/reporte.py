"""
Convierte los resultados del modelado en tablas de Markdown que las páginas de E3
insertan con `include`, para que ninguna cifra de una tabla se copie a mano.

Este script se ejecuta desde pipeline/ con:
    python -m src.modeling.reporte
"""

import json
import sys
from pathlib import Path

import polars as pl

sys.path.append(str(Path(__file__).resolve().parents[2]))

from config.parametros import CHART  # noqa: E402
from config.rutas import RUTA_RESULTADOS_E3  # noqa: E402
from src.registro import seccion  # noqa: E402

REGLAS_REPORTE = 10
UMBRALES_REPORTE = [0.3, 0.4, 0.5, 0.6, 0.7]
METRICAS = {"precision": "Precisión", "recall": "Recall", "f1": "F1", "f1_macro": "F1 macro", "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC"}


def tabla_markdown(encabezados: list[str], filas: list[list[str]]) -> str:
    """Arma una tabla de Markdown.

    Args:
        encabezados (list[str]): nombre de cada columna.
        filas (list[list[str]]): celdas ya formateadas.

    Returns:
        str: la tabla, terminada en salto de línea.
    """
    lineas = [encabezados, ["---"] * len(encabezados), *filas]
    return "\n".join("| " + " | ".join(linea) + " |" for linea in lineas) + "\n"


def guardar(nombre: str, texto: str) -> None:
    """Guarda un fragmento; el guion bajo evita que Quarto lo publique como página.

    Args:
        nombre (str): nombre sin extensión.
        texto (str): contenido en Markdown.
    """
    (RUTA_RESULTADOS_E3 / f"_{nombre}.md").write_text(texto, encoding="utf-8")
    print(f"_{nombre}.md")


def reporte_reglas() -> None:
    """Escribe las tablas de sensibilidad y de las reglas principales."""
    sensibilidad = pl.read_csv(RUTA_RESULTADOS_E3 / "reglas_sensibilidad.csv")
    guardar("reglas_sensibilidad", tabla_markdown(
        ["Soporte", "Confianza", "Canciones mínimas", "Reglas", "Reglas útiles", "Concluyen misógina", "Elegida"],
        [[f"{f['soporte']:.0%}", f"{f['confianza']:.0%}", str(f["canciones_minimas"]), str(f["reglas"]),
          str(f["reglas_utiles"]), str(f["concluyen_misogina"]), "sí" if f["elegida"] else ""]
         for f in sensibilidad.to_dicts()]))
    reglas = pl.read_csv(RUTA_RESULTADOS_E3 / "reglas.csv").head(REGLAS_REPORTE)
    guardar("reglas_principales", tabla_markdown(
        ["#", "Si la canción es…", "entonces la letra es…", "Soporte", "Confianza", "Lift", "Canciones"],
        [[str(i), f["antecedente"], f["consecuente"].removeprefix("letra: "), f"{f['soporte']:.1%}",
          f"{f['confianza']:.0%}", f"{f['lift']:.2f}", str(f["canciones"])]
         for i, f in enumerate(reglas.to_dicts(), start=1)]))


def reporte_clasificacion() -> None:
    """Escribe las tablas de cobertura, partición, modelos y umbrales."""
    cobertura = pl.read_csv(RUTA_RESULTADOS_E3 / "corpus_cobertura.csv")
    guardar("corpus_cobertura", tabla_markdown(
        ["Clase", "Etiquetadas", "Con letra", "Cobertura"],
        [["Misógina" if f["misogina"] else "No misógina", f"{f['etiquetadas']:,}", f"{f['con_letra']:,}",
          f"{f['cobertura']:.0%}"] for f in cobertura.to_dicts()]))

    metricas = json.loads((RUTA_RESULTADOS_E3 / "metrics_validacion.json").read_text(encoding="utf-8"))
    p = metricas["particion"]
    guardar("particion", tabla_markdown(
        ["Conjunto", "Canciones", "Misóginas", "Uso"],
        [["Entrenamiento y validación", f"{p['entrenamiento']:,}", f"{p['entrenamiento_misoginas'] / p['entrenamiento']:.1%}",
          "comparar modelos y elegir umbral, con 5 pliegues"],
         ["Prueba", f"{p['prueba']:,}", f"{p['prueba_misoginas'] / p['prueba']:.1%}", "una sola evaluación, al final"]]))

    modelos = pl.read_csv(RUTA_RESULTADOS_E3 / "modelos_validacion.csv").filter("mejor_del_modelo")
    guardar("modelos", tabla_markdown(
        ["Modelo", "Hiperparámetros", *METRICAS.values()],
        [[f["modelo"][:1].upper() + f["modelo"][1:], f["hiperparametros"], *[f"{f[m]:.2f} ± {f[m + '_de']:.2f}" for m in METRICAS]]
         for f in modelos.to_dicts()]))

    umbrales = pl.read_csv(RUTA_RESULTADOS_E3 / "umbrales.csv")
    elegidos = sorted({*UMBRALES_REPORTE, metricas["umbral"]})
    guardar("umbrales", tabla_markdown(
        ["Umbral", "Marcadas", "Falsos positivos", "Falsos negativos", "Precisión", "Recall", "Costo"],
        [[f"**{f['umbral']:.2f}** (elegido)" if f["umbral"] == metricas["umbral"] else f"{f['umbral']:.2f}",
          f"{f['marcadas']:,}", f"{f['falsos_positivos']:,}", f"{f['falsos_negativos']:,}",
          f"{f['precision']:.2f}" if f["precision"] is not None else "–", f"{f['recall']:.2f}", f"{f['costo']:,.0f}"]
         for f in umbrales.filter(pl.col("umbral").is_in(elegidos)).to_dicts()]))


def reporte_indice() -> None:
    """Escribe la tabla del índice real y estimado por macrogénero."""
    tabla = pl.read_csv(RUTA_RESULTADOS_E3 / "indice_por_genero.csv")
    guardar("indice_por_genero", tabla_markdown(
        ["Grupo", "Canciones", "Real", "Promedio de probabilidades", "Contando las marcadas", "Recall de la lista",
         "Falsos positivos de la lista"],
        [[f["grupo"].capitalize(), f"{f['canciones']:,}", f"{f['real']:.0%}", f"{f['con_probabilidades']:.0%}",
          f"{f['con_umbral']:.0%}", f"{f['recall']:.0%}", f"{f['falsos_positivos']:.1%}"] for f in tabla.to_dicts()]))


def reporte_alternativa_texto() -> None:
    """Escribe la comparación del TF-IDF con los embeddings y su combinación."""
    tabla = pl.read_csv(RUTA_RESULTADOS_E3 / "alternativa_texto.csv")
    guardar("alternativa_texto", tabla_markdown(
        ["Variante", "PR-AUC", "ROC-AUC", "F1 macro (0.50)", "Umbral", "Precisión", "Recall",
         "Limpias de urbano latino marcadas", "Error medio del índice"],
        [[f["variante"][:1].upper() + f["variante"][1:], f"{f['pr_auc']:.3f} ± {f['pr_auc_de']:.3f}",
          f"{f['roc_auc']:.3f}", f"{f['f1_macro_omision']:.3f}", f"{f['umbral']:.2f}", f"{f['precision']:.2f}",
          f"{f['recall']:.2f}", f"{f['falsos_positivos_urbano']:.0%}", f"{f['error_indice'] * 100:.1f} puntos"]
         for f in tabla.to_dicts()]))


def reporte_alternativa_tipo() -> None:
    """Escribe la comparación de TF-IDF y embeddings para el tipo de misoginia."""
    tabla = pl.read_csv(RUTA_RESULTADOS_E3 / "alternativa_texto_tipo.csv")
    guardar("alternativa_texto_tipo", tabla_markdown(
        ["Variante", "F1 macro de los tipos", "Error medio del índice por tipo", "Error máximo"],
        [[f["variante"][:1].upper() + f["variante"][1:], f"{f['f1_macro']:.2f} ± {f['f1_macro_de']:.2f}",
          f"{f['error_indice'] * 100:.1f} puntos", f"{f['error_indice_maximo'] * 100:.1f} puntos"]
         for f in tabla.to_dicts()]))


def reporte_tipo() -> None:
    """Escribe las tablas del modelo de tipo: comparación, clases e índice por género."""
    modelos = pl.read_csv(RUTA_RESULTADOS_E3 / "tipo_modelos_validacion.csv").filter(pl.col("mejor_del_modelo"))
    guardar("tipo_modelos", tabla_markdown(
        ["Modelo", "Hiperparámetros", "F1 macro", "Exactitud"],
        [[f["modelo"][:1].upper() + f["modelo"][1:], f["hiperparametros"], f"{f['f1_macro']:.2f} ± {f['f1_macro_de']:.2f}",
          f"{f['exactitud']:.2f} ± {f['exactitud_de']:.2f}"] for f in modelos.to_dicts()]))
    clases = pl.read_csv(RUTA_RESULTADOS_E3 / "tipo_clases.csv")
    guardar("tipo_clases", tabla_markdown(
        ["Tipo", "Violencia (LGAMVLV)", "Canciones", "Precisión", "Recall", "F1"],
        [[f["nombre"].capitalize(), f["violencia"], f"{f['canciones']:,}", f"{f['precision']:.2f}", f"{f['recall']:.2f}",
          f"{f['f1']:.2f}"] for f in clases.to_dicts()]))
    palabras = pl.read_csv(RUTA_RESULTADOS_E3 / "tipo_palabras.csv")
    if palabras.height:
        guardar("tipo_palabras", tabla_markdown(
            ["Tipo", "Palabras y pares con más peso"],
            [[nombre.capitalize(), ", ".join(f'"{r}"' for r in parte.sort("orden")["rasgo"])]
             for (nombre,), parte in palabras.group_by("nombre", maintain_order=True)]))
    metricas = json.loads((RUTA_RESULTADOS_E3 / "metrics_tipo_validacion.json").read_text(encoding="utf-8"))
    deteccion = pl.read_csv(RUTA_RESULTADOS_E3 / "tipo_deteccion.csv")
    guardar("tipo_deteccion", tabla_markdown(
        ["Tipo", "Canciones", f"Marcadas por el modelo binario (umbral {metricas['umbral_binario']:.2f})",
         "Probabilidad media de ser misógina"],
        [[f["nombre"].capitalize(), f"{f['canciones']:,}", f"{f['marcadas']:.0%}", f"{f['probabilidad_media']:.2f}"]
         for f in deteccion.to_dicts()]))
    guardar("tipo_cuatro_clases", (
        f"Medido como la tarea 2 de MiSonGyny 2025, con cuatro clases (no misógina y los tres tipos), el sistema de dos "
        f"pasos obtiene un F1 macro de {metricas['f1_macro_cuatro_clases']:.2f} ± "
        f"{metricas['f1_macro_cuatro_clases_de']:.2f} en validación.\n"))
    guardar("tipo_error", (
        f"El modelo sí ayuda. Por género, su error medio es de {metricas['error_indice_por_genero'] * 100:.1f} puntos "
        f"(máximo {metricas['error_indice_por_genero_maximo'] * 100:.1f}), contra "
        f"{metricas['error_mezcla_fija_por_genero'] * 100:.1f} (máximo "
        f"{metricas['error_mezcla_fija_por_genero_maximo'] * 100:.1f}) con la mezcla fija.\n"))
    indice = pl.read_csv(RUTA_RESULTADOS_E3 / "indice_tipo_por_genero.csv").filter(pl.col("grupo") != "sin dato")
    guardar("indice_tipo", tabla_markdown(
        ["Grupo", "Canciones", "Tipo", "Real", "Modelo de tipo", "Misma mezcla en todos"],
        [[f["grupo"].capitalize(), f"{f['canciones']:,}", f["nombre"], f"{f['real']:.1%}", f"{f['estimado']:.1%}",
          f"{f['mezcla_fija']:.1%}"] for f in indice.to_dicts()]))


def reporte_chart() -> None:
    """Escribe las tablas del índice del chart: por año, por género y por entidad."""
    metricas = json.loads((RUTA_RESULTADOS_E3 / "metrics_chart.json").read_text(encoding="utf-8"))
    anual = pl.read_csv(RUTA_RESULTADOS_E3 / "chart_indice_anual.csv")
    guardar("chart_anual", tabla_markdown(
        ["Año", "Streams en español", "Canciones", "Índice", "Sexualización", "Violencia", "Odio",
         "Sin palabras de estilo"],
        [[str(f["anio"]), f"{f['cobertura']:.0%}", f"{f['canciones']:,}", f"{f['indice']:.1%}", f"{f['indice_S']:.1%}",
          f"{f['indice_V']:.1%}", f"{f['indice_H']:.1%}", f"{f['indice_sin_estilo']:.1%}"] for f in anual.to_dicts()]))
    generos = pl.read_csv(RUTA_RESULTADOS_E3 / "chart_indice_genero.csv").with_columns(
        (pl.col("streams") * pl.col("cobertura")).alias("clasificados")).sort("clasificados", descending=True)
    guardar("chart_generos", tabla_markdown(
        ["Macrogénero", "Parte de los streams clasificados", "Canciones", "Índice", "Sexualización", "Violencia", "Odio",
         "Sin palabras de estilo"],
        [[f["macrogenero"].capitalize(), f"{f['clasificados'] / generos['clasificados'].sum():.0%}",
          f"{f['canciones']:,}", f"{f['indice']:.1%}", f"{f['indice_S']:.1%}", f"{f['indice_V']:.1%}",
          f"{f['indice_H']:.1%}", f"{f['indice_sin_estilo']:.1%}"] for f in generos.to_dicts()]))
    entidad = pl.read_csv(RUTA_RESULTADOS_E3 / "chart_indice_entidad.csv").sort("indice", descending=True)
    guardar("chart_entidades", tabla_markdown(
        ["Entidad", "Índice", "Sexualización", "Violencia", "Odio"],
        [[f["entidad"], f"{f['indice']:.1%}", f"{f['indice_S']:.1%}", f"{f['indice_V']:.1%}", f"{f['indice_H']:.1%}"]
         for f in entidad.to_dicts()]))
    guardar("chart_resumen", (
        f"El chart tiene {metricas['canciones_distintas']:,} canciones distintas con {metricas['canciones']:,} "
        f"identificadores de Spotify, porque algunas aparecen en varias versiones. De esos identificadores, "
        f"{metricas['con_letra']:,} tienen letra en LRCLIB y {metricas['clasificadas']:,} están en español "
        f"({metricas['clasificadas_distintas']:,} canciones distintas); esas suman el "
        f"{metricas['cobertura_streams']:.0%} de los "
        f"streams de 2015 a 2025. En todo el periodo, el índice nacional es de "
        f"{metricas['indice_2015_2025']:.1%}, que es la parte estimada de lo que se escuchó en español que es "
        f"misógino. Sin las palabras de estilo baja a {metricas['indice_sin_estilo_2015_2025']:.1%}.\n"))


def valor_p(p: float) -> str:
    """Escribe un p-valor con tres decimales, o "< 0.001"."""
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def reporte_correlacion() -> None:
    """Escribe las tablas de la correlación con la violencia registrada (P2) y de tipos (P4)."""
    columnas = ["Spearman", "p-valor", "Pearson", "p-valor", "n"]

    def numeros(f: dict) -> list[str]:
        return [f"{f['spearman']:.2f}", valor_p(f["p_spearman"]), f"{f['pearson']:.2f}", valor_p(f["p_pearson"]),
                str(f["n"])]

    entre = pl.read_csv(RUTA_RESULTADOS_E3 / "correlacion_entre_entidades.csv").filter(pl.col("indice") == "indice")
    guardar("correlacion_entre", tabla_markdown(
        ["Fuente", "Medida", "Muestra", *columnas],
        [[f["fuente"], f["medida"], f["muestra"], *numeros(f)] for f in entre.to_dicts()]))
    dentro = pl.read_csv(RUTA_RESULTADOS_E3 / "correlacion_dentro_entidades.csv").filter(pl.col("indice") == "indice")
    guardar("correlacion_dentro", tabla_markdown(
        ["Delito (SESNSP)", *columnas], [[f["medida"], *numeros(f)] for f in dentro.to_dicts()]))
    nacional = pl.read_csv(RUTA_RESULTADOS_E3 / "correlacion_nacional.csv").filter(pl.col("indice") == "indice")
    guardar("correlacion_nacional", tabla_markdown(
        ["Delito (SESNSP)", "Forma", *columnas],
        [[f["medida"], f["forma"], *numeros(f)] for f in nacional.to_dicts()]))
    tipos = pl.read_csv(RUTA_RESULTADOS_E3 / "correlacion_por_tipo.csv")
    nombres = {"indice_S": "Sexualización", "indice_V": "Violencia", "indice_H": "Odio"}
    guardar("correlacion_por_tipo", tabla_markdown(
        ["Tipo en la música", "Fuente", "Medida", *columnas],
        [[nombres[f["indice"]], f["fuente"], f["medida"], *numeros(f)] for f in tipos.to_dicts()]))
    mezcla = pl.read_csv(RUTA_RESULTADOS_E3 / "tipos_fuentes.csv")
    guardar("tipos_fuentes", tabla_markdown(
        ["Fuente", "Categoría", "Tipo (LGAMVLV)", "Valor", "Qué mide"],
        [[f["fuente"], f["categoria"], f["tipo_lgamvlv"], f"{f['valor']:.0%}", f["unidad"]] for f in mezcla.to_dicts()]))


def caja(titulo: str, valor: str, contexto: str, icono: str, color: str = "light") -> str:
    """Arma una caja de valor de Quarto Dashboards en Markdown.

    Args:
        titulo (str): qué mide la cifra.
        valor (str): la cifra.
        contexto (str): contra qué compararla (meta, periodo anterior o promedio).
        icono (str): nombre de un ícono de Bootstrap.
        color (str): color de la caja.

    Returns:
        str: el bloque de la caja.
    """
    return f'::: {{.valuebox icon="{icono}" color="{color}"}}\n{titulo}\n\n{valor}\n\n{contexto}\n:::\n'


def reporte_dashboard() -> None:
    """Escribe las cajas de indicadores del dashboard, cada una con su contexto."""
    metricas = json.loads((RUTA_RESULTADOS_E3 / "metrics_chart.json").read_text(encoding="utf-8"))
    anual = pl.read_csv(RUTA_RESULTADOS_E3 / "chart_indice_anual.csv").sort("anio")
    primero = anual.row(0, named=True)
    pico = anual.sort("indice").row(-1, named=True)
    generos = pl.read_csv(RUTA_RESULTADOS_E3 / "chart_indice_genero.csv")
    urbano = generos.filter(pl.col("macrogenero") == "urbano latino").row(0, named=True)
    por_anio = pl.read_csv(RUTA_RESULTADOS_E3 / "chart_indice_genero_anio.csv").filter(
        (pl.col("macrogenero") == "regional mexicano") & (pl.col("canciones") >= CHART["canciones_minimas_anio"]))
    regional_min = por_anio.filter(pl.col("anio") == CHART["anio_base_regional"]).row(0, named=True)
    regional_fin = por_anio.sort("anio").row(-1, named=True)
    entre = pl.read_csv(RUTA_RESULTADOS_E3 / "correlacion_entre_entidades.csv").filter(
        (pl.col("indice") == "indice") & (pl.col("muestra") != "sin registro dudoso"))
    positivas = entre.filter((pl.col("spearman") > 0) & (pl.col("p_spearman") < 0.05))
    mayor = entre.sort("spearman").row(-1, named=True)
    nacional = metricas["indice_2015_2025"]
    guardar("dash_portada", "\n".join([
        caja("Índice 2015–2025", f"{nacional:.1%}",
             f"{primero['indice']:.0%} en {primero['anio']}, {pico['indice']:.0%} en {pico['anio']}",
             "music-note-list", "primary"),
        caja("Urbano latino", f"{urbano['indice']:.1%}", f"{urbano['indice'] / nacional:.1f} veces el índice nacional",
             "soundwave"),
        caja(f"Regional mexicano en {regional_fin['anio']}", f"{regional_fin['indice']:.0%}",
             f"{regional_min['indice']:.0%} en {regional_min['anio']}", "graph-up-arrow"),
        caja("Relación con la violencia por entidad", "Ninguna" if positivas.is_empty() else f"{positivas.height}",
             f"la más alta: {mayor['spearman']:.2f} (p = {mayor['p_spearman']:.2f})", "geo-alt"),
    ]))
    validacion = json.loads((RUTA_RESULTADOS_E3 / "metrics_validacion.json").read_text(encoding="utf-8"))
    modelos = pl.read_csv(RUTA_RESULTADOS_E3 / "modelos_validacion.csv")
    base = modelos.filter(pl.col("modelo") == "línea base").row(0, named=True)
    elegido = modelos.filter((pl.col("modelo") == "regresión logística") & pl.col("mejor_del_modelo")).row(0, named=True)
    indice, umbral = validacion["indice"], validacion["validacion_umbral_elegido"]
    grupos = pl.read_csv(RUTA_RESULTADOS_E3 / "indice_por_genero.csv")
    urbano_val = grupos.filter(pl.col("grupo") == "urbano latino").row(0, named=True)
    regional_val = grupos.filter(pl.col("grupo") == "regional mexicano").row(0, named=True)
    guardar("dash_modelo", "\n".join([
        caja("F1 macro del clasificador", f"{elegido['f1_macro']:.2f}", f"línea base: {base['f1_macro']:.2f}",
             "check2-circle", "primary"),
        caja("Índice estimado en validación", f"{indice['con_probabilidades']:.1%}", f"real: {indice['real']:.1%}",
             "bullseye"),
        caja(f"Precisión con umbral {validacion['umbral']:.2f}", f"{umbral['precision']:.0%}",
             f"pero solo encuentra {umbral['recall']:.0%} de las misóginas", "funnel"),
        caja("Urbano latino no misógino marcado", f"{urbano_val['falsos_positivos']:.0%}",
             f"regional mexicano: encuentra {regional_val['recall']:.0%} de las misóginas", "exclamation-triangle"),
    ]))


def ejecutar_reporte() -> None:
    """Escribe todos los fragmentos para los que ya hay resultados."""
    seccion("Tablas del reporte de E3")
    reporte_reglas()
    if (RUTA_RESULTADOS_E3 / "metrics_validacion.json").exists():
        reporte_clasificacion()
        reporte_indice()
    if (RUTA_RESULTADOS_E3 / "tipo_modelos_validacion.csv").exists():
        reporte_tipo()
    if (RUTA_RESULTADOS_E3 / "alternativa_texto.csv").exists():
        reporte_alternativa_texto()
    if (RUTA_RESULTADOS_E3 / "alternativa_texto_tipo.csv").exists():
        reporte_alternativa_tipo()
    if (RUTA_RESULTADOS_E3 / "metrics_chart.json").exists():
        reporte_chart()
    if (RUTA_RESULTADOS_E3 / "metrics_correlacion.json").exists():
        reporte_correlacion()
    if all((RUTA_RESULTADOS_E3 / f).exists() for f in ("metrics_chart.json", "metrics_correlacion.json",
                                                         "metrics_validacion.json")):
        reporte_dashboard()


if __name__ == "__main__":
    ejecutar_reporte()
