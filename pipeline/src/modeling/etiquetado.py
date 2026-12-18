"""
Muestra del chart etiquetada a mano: el criterio de éxito técnico de E0
(precisión y recall por periodo) y la violencia económica y patrimonial, que
MiSonGyny no etiqueta.

Hay dos pasos, con el etiquetado humano en medio:

1. `--crear-muestra` elige canciones del chart por periodo y grupo de género y
   escribe, para cada persona que etiqueta, una página HTML local con las letras
   y los botones para marcar. La página guarda lo marcado en el navegador y lo
   descarga como CSV. No muestra la probabilidad del modelo, para que la
   etiqueta no se contagie de ella.
2. `--evaluar` lee los CSV, mide el acuerdo entre las dos personas en las
   canciones compartidas y calcula precisión, recall e índice por periodo.

La muestra, las páginas y las etiquetas tienen letras o se derivan de ellas, así
que se quedan en `data/descargas/etiquetado/`, fuera de Git. Al repositorio solo
suben las métricas.

Este script se ejecuta desde pipeline/ con:
    python -m src.modeling.etiquetado --crear-muestra
    python -m src.modeling.etiquetado --evaluar
"""

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import cohen_kappa_score

sys.path.append(str(Path(__file__).resolve().parents[2]))

from config.parametros import ETIQUETADO, SEMILLA  # noqa: E402
from config.rutas import (  # noqa: E402
    RUTA_DESCARGAS,
    RUTA_LIMPIO_CANCIONES,
    RUTA_LIMPIO_CONSUMO,
    RUTA_MODELADO,
    RUTA_RESULTADOS_E3,
    ruta_letras,
)
from src.registro import registrar_etapa, seccion  # noqa: E402

RUTA_ETIQUETADO = RUTA_DESCARGAS / "etiquetado"
COMPARTIDA = "las dos"
SI, NO, DUDA = "sí", "no", "no se puede decidir"


# Reglas que se muestran junto a cada letra. Resumen de la guía de etiquetado
# (entregas/E3_entrega_final/guia_etiquetado.qmd); si cambia una, cambia la otra.
REGLAS = """
<h3>¿Es misógina?</h3>
<p>Sí, cuando la letra degrada, cosifica, controla, amenaza o desprecia a las mujeres por ser mujeres. Se juzga solo lo
que dice la letra, sin pensar en la fama del artista o del género.</p>
<h3>Tipos</h3>
<dl>
<dt>Sexualización (S) · se acerca a la violencia sexual</dt>
<dd>Expresiones que implican o mencionan conducta sexual, usan términos sexuales o hacen insinuaciones. Cuenta cuando
reduce a la mujer a su cuerpo, la trata como objeto o premio, o ignora si consiente.</dd>
<dt>Violencia (V) · se acerca a la violencia física</dt>
<dd>Amenazas, daño físico o abuso verbal. Amenazar, golpear, matar, forzar o presumir el daño.</dd>
<dt>Odio (H) · se acerca a la violencia psicológica</dt>
<dd>Lenguaje ofensivo o sesgado, desprecio o antagonismo. Insultos, humillación, celotipia, control, decir que las
mujeres valen menos.</dd>
<dt>Económica o patrimonial (E)</dt>
<dd>Controlar su dinero o sus ingresos, o quitarle, retener o destruir sus bienes, documentos o recursos. MiSonGyny no
tiene este tipo, así que el modelo nunca lo predice. Las canciones donde es el principal se cuentan aparte.</dd>
</dl>
<p>El <b>tipo principal</b> es el que domina la letra. En <b>tipos presentes</b> van todos los que aparezcan, aunque
sea en un verso.</p>
<h3>Casos difíciles</h3>
<ul>
<li><b>Sexual explícito.</b> Es sexualización si la mujer aparece como objeto o cuerpo, o si se ignora su
consentimiento. Deseo mutuo entre iguales se marca "no", aunque sea explícito.</li>
<li><b>Desamor.</b> Una ruptura triste se marca "no", salvo que culpe o desprecie a la mujer por ser mujer, o que la
amenace o la controle ("eres mía", "si no eres mía no eres de nadie").</li>
<li><b>Cita o crítica.</b> Si la letra narra la misoginia para criticarla, "no". Si no queda claro, "no se puede
decidir" con un comentario.</li>
<li><b>Dos idiomas.</b> Se juzga también la parte en inglés si se entiende.</li>
<li><b>Letra equivocada o cortada.</b> "No se puede decidir" con el comentario "letra equivocada".</li>
</ul>
<p><small>"No se puede decidir" solo cuando de verdad no se pueda: esas canciones quedan fuera del cálculo.
Fuentes: MiSonGyny 2025, tarea 2, y LGAMVLV, artículo 6.</small></p>
"""


def periodo(anio: pl.Expr) -> pl.Expr:
    """Asigna el periodo de la muestra según los cortes de config.yaml."""
    primero, segundo = ETIQUETADO["cortes_periodo"]
    return (pl.when(anio <= primero).then(pl.lit(f"2015–{primero}"))
            .when(anio <= segundo).then(pl.lit(f"{primero + 1}–{segundo}"))
            .otherwise(pl.lit(f"{segundo + 1}–2025")))


def candidatas() -> pl.DataFrame:
    """Lista las canciones que pueden entrar a la muestra.

    Quedan las que el modelo clasificó (en español y con letra), que no tienen
    etiqueta de MiSonGyny y cuya letra no estaba en el entrenamiento. Cada una
    se asigna al año en que tuvo más streams.

    Returns:
        pl.DataFrame: `track_id`, `titulo`, `artista`, `anio`, `periodo` y `grupo`.
    """
    probabilidades = pl.read_parquet(RUTA_MODELADO / "chart_probabilidades.parquet").filter(
        pl.col("p_misogina").is_not_null() & ~pl.col("vista_al_entrenar") & ~pl.col("en_corpus_misongyny"))
    pico = (pl.read_parquet(RUTA_LIMPIO_CONSUMO).with_columns(pl.col("fecha").dt.year().alias("anio"))
            .group_by("track_id", "anio").agg(pl.col("streams").sum())
            .sort("streams", "track_id", descending=[True, False]).unique("track_id", keep="first"))
    canciones = pl.read_parquet(RUTA_LIMPIO_CANCIONES).select("track_id", "titulo", "artista")
    return (probabilidades.select("track_id", "macrogenero").join(pico.select("track_id", "anio"), on="track_id")
            .join(canciones, on="track_id")
            .with_columns(periodo(pl.col("anio")).alias("periodo"),
                          pl.when(pl.col("macrogenero").is_in(ETIQUETADO["generos_propios"]))
                          .then(pl.col("macrogenero")).otherwise(pl.lit("otros")).alias("grupo"))
            .sort("track_id"))


def elegir(canciones: pl.DataFrame) -> pl.DataFrame:
    """Elige el mismo número de canciones en cada periodo y grupo, y reparte el trabajo.

    Cada estrato aporta sus primeras canciones a las compartidas, que etiquetan
    las dos personas para medir el acuerdo. El resto se reparte en partes
    iguales. El orden de cada página es aleatorio, para no etiquetar por bloques
    de género o año.

    Args:
        canciones (pl.DataFrame): resultado de `candidatas`.

    Returns:
        pl.DataFrame: las canciones elegidas con `asignada_a` y `orden`.
    """
    generador = np.random.default_rng(SEMILLA)
    por_estrato = ETIQUETADO["canciones_por_estrato"]
    estratos = canciones.partition_by("periodo", "grupo", maintain_order=True)
    compartidas_por_estrato = -(-ETIQUETADO["compartidas"] // len(estratos))
    personas = ETIQUETADO["personas"]
    elegidas = []
    for i, estrato in enumerate(sorted(estratos, key=lambda e: (e["periodo"][0], e["grupo"][0]))):
        indices = generador.choice(estrato.height, size=min(por_estrato, estrato.height), replace=False)
        muestra = estrato[indices.tolist()]
        asignadas = [COMPARTIDA] * compartidas_por_estrato
        asignadas += [personas[(i + j) % len(personas)] for j in range(muestra.height - compartidas_por_estrato)]
        elegidas.append(muestra.with_columns(pl.Series("asignada_a", asignadas[:muestra.height])))
    muestra = pl.concat(elegidas)
    return muestra.with_columns(pl.Series("orden", generador.permutation(muestra.height) + 1)).sort("orden")


def pagina(persona: str | None, canciones: pl.DataFrame) -> str:
    """Escribe la página HTML de etiquetado.

    Con una persona, la página es suya y trae sus canciones en orden. Sin
    persona, la página es para todo el equipo: pide el nombre, muestra primero
    las canciones compartidas y luego las demás en un orden que depende del
    nombre, para que cada quien empiece por canciones distintas.

    Args:
        persona (str | None): nombre de quien etiqueta, o None para la página del equipo.
        canciones (pl.DataFrame): canciones con `track_id`, `titulo`, `artista`, `letra` y,
            en la del equipo, `asignada_a`.

    Returns:
        str: la página completa.
    """
    datos = json.dumps([{"id": f["track_id"], "titulo": f["titulo"], "artista": f["artista"], "letra": f["letra"],
                         "compartida": f.get("asignada_a") == COMPARTIDA} for f in canciones.to_dicts()],
                       ensure_ascii=False)
    equipo = persona is None
    clave = "etiquetado-equipo" if equipo else f"etiquetado-{persona}"
    titulo = "Etiquetado del equipo" if equipo else f"Etiquetado de {persona}"
    nombre_fijo = json.dumps(persona or "")
    campo_nombre = ('<p><label>Tu nombre: <input id="nombre" size="28" placeholder="Nombre y apellido"></label> '
                    '<small>Escríbelo antes de empezar; ordena tus canciones y va en el CSV.</small></p>'
                    if equipo else "")
    instrucciones = ("Empieza por las 24 compartidas, que etiqueta todo el equipo, y sigue con las que puedas."
                     if equipo else "Consulta la guía antes de empezar.")
    return f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>{html.escape(titulo)}</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 1240px; margin: 2rem auto; padding: 0 1rem; color: #222; }}
.columnas {{ display: grid; grid-template-columns: minmax(0, 1fr) 400px; gap: 1.5rem; align-items: start; }}
.reglas {{ position: sticky; top: 1rem; max-height: calc(100vh - 2rem); overflow-y: auto; font-size: .88rem;
  line-height: 1.4; background: #fbfaf7; border: 1px solid #ddd; border-radius: 6px; padding: .2rem 1rem; }}
.reglas h3 {{ font-size: 1rem; margin: .9rem 0 .3rem; }}
.reglas dt {{ font-weight: 600; margin-top: .5rem; }}
.reglas dd {{ margin: .1rem 0 0 0; }}
.reglas ul {{ padding-left: 1.1rem; }}
@media (max-width: 900px) {{ .columnas {{ grid-template-columns: 1fr; }} .reglas {{ position: static; max-height: none; }} }}
.letra {{ white-space: pre-wrap; background: #f6f5f2; padding: 1rem; border-radius: 6px; max-height: 55vh;
  overflow-y: auto; line-height: 1.45; }}
fieldset {{ border: 1px solid #ccc; border-radius: 6px; margin: .8rem 0; }}
label {{ display: inline-block; margin: .2rem .9rem .2rem 0; }}
.barra {{ display: flex; gap: .5rem; align-items: center; margin: 1rem 0; }}
button {{ padding: .45rem .9rem; }}
small {{ color: #666; }}
</style></head><body>
<h1>{html.escape(titulo)}</h1>
{campo_nombre}
<p><small>Lo marcado se guarda solo en este navegador. Al terminar, o antes de cerrar, usa "Descargar CSV".
{instrucciones}</small></p>
<div class="barra"><button id="ant">← Anterior</button><span id="pos"></span><button id="sig">Siguiente →</button>
<button id="pend">Ir a la primera sin marcar</button><button id="csv">Descargar CSV</button></div>
<div class="columnas"><main>
<h2 id="titulo"></h2>
<div class="letra" id="letra"></div>
<form id="f">
<fieldset><legend>¿La letra es misógina? <small>(otro clic en la opción marcada la quita)</small></legend>
<label><input type="radio" name="misogina" value="{SI}"> Sí</label>
<label><input type="radio" name="misogina" value="{NO}"> No</label>
<label><input type="radio" name="misogina" value="{DUDA}"> No se puede decidir</label></fieldset>
<fieldset><legend>Si es misógina, tipo principal (uno) <small>(otro clic en la opción marcada la quita)</small></legend>
<label title="Conducta o términos sexuales; reduce a la mujer a cuerpo u objeto"><input type="radio" name="tipo" value="S"> Sexualización</label>
<label title="Amenazas, daño físico o abuso verbal"><input type="radio" name="tipo" value="V"> Violencia</label>
<label title="Insultos, desprecio, humillación, celos o control"><input type="radio" name="tipo" value="H"> Odio</label>
<label title="Controlar su dinero, o quitarle o destruirle bienes o documentos"><input type="radio" name="tipo" value="E"> Económica o patrimonial</label></fieldset>
<fieldset><legend>Tipos presentes (todos los que haya)</legend>
<label title="Conducta o términos sexuales; reduce a la mujer a cuerpo u objeto"><input type="checkbox" name="presentes" value="S"> Sexualización</label>
<label title="Amenazas, daño físico o abuso verbal"><input type="checkbox" name="presentes" value="V"> Violencia</label>
<label title="Insultos, desprecio, humillación, celos o control"><input type="checkbox" name="presentes" value="H"> Odio</label>
<label title="Controlar su dinero, o quitarle o destruirle bienes o documentos"><input type="checkbox" name="presentes" value="E"> Económica o patrimonial</label></fieldset>
<fieldset><legend>Comentario (opcional)</legend><textarea name="comentario" rows="2" style="width:100%"></textarea>
</fieldset></form>
</main>
<aside class="reglas">{REGLAS}</aside></div>
<script>
const todas = {datos};
const clave = {json.dumps(clave)};
const marcas = JSON.parse(localStorage.getItem(clave) || "{{}}");
const campo = document.getElementById("nombre");
let nombre = {nombre_fijo} || localStorage.getItem(clave + "-nombre") || "";
let canciones = todas;
let i = 0;
const f = document.getElementById("f");
function semilla(texto) {{ let h = 2166136261;
  for (const c of texto.toLowerCase().trim()) {{ h ^= c.codePointAt(0); h = Math.imul(h, 16777619); }} return h >>> 0; }}
function ordenar() {{
  if (!campo) return;
  let x = semilla(nombre || "sin nombre");
  const azar = () => {{ x = (Math.imul(x, 1664525) + 1013904223) >>> 0; return x / 4294967296; }};
  const resto = todas.filter(c => !c.compartida);
  for (let k = resto.length - 1; k > 0; k--) {{ const j = Math.floor(azar() * (k + 1)); [resto[k], resto[j]] = [resto[j], resto[k]]; }}
  canciones = todas.filter(c => c.compartida).concat(resto);
}}
if (campo) {{
  campo.value = nombre; ordenar();
  campo.addEventListener("change", () => {{ nombre = campo.value.trim();
    localStorage.setItem(clave + "-nombre", nombre); ordenar(); i = 0; mostrar(); }});
}}
function guardar() {{
  const d = new FormData(f);
  marcas[canciones[i].id] = {{misogina: d.get("misogina") || "", tipo: d.get("tipo") || "",
    presentes: d.getAll("presentes").join("|"), comentario: d.get("comentario") || ""}};
  localStorage.setItem(clave, JSON.stringify(marcas));
  mostrarPosicion();
}}
function mostrarPosicion() {{
  const hechas = canciones.filter(c => (marcas[c.id] || {{}}).misogina).length;
  document.getElementById("pos").textContent = `${{i + 1}} de ${{canciones.length}} · marcadas: ${{hechas}}`;
}}
function mostrar() {{
  const c = canciones[i], m = marcas[c.id] || {{}};
  document.getElementById("titulo").textContent = `${{c.titulo}} · ${{c.artista}}` + (campo && c.compartida ? " (compartida)" : "");
  document.getElementById("letra").textContent = c.letra;
  document.getElementById("letra").scrollTop = 0;
  f.reset();
  for (const el of f.elements) {{
    if (el.name === "misogina" || el.name === "tipo") el.checked = el.value === m[el.name];
    if (el.name === "presentes") el.checked = (m.presentes || "").split("|").includes(el.value);
    if (el.name === "comentario") el.value = m.comentario || "";
  }}
  mostrarPosicion();
}}
f.addEventListener("change", guardar);
for (const r of f.querySelectorAll('input[type="radio"]')) {{
  r.closest("label").addEventListener("mousedown", () => {{ r.dataset.estaba = r.checked ? "1" : ""; }});
  r.addEventListener("click", () => {{ if (r.dataset.estaba) {{ r.checked = false; r.dataset.estaba = ""; guardar(); }} }});
}}
f.addEventListener("input", guardar);
document.getElementById("ant").onclick = () => {{ if (i > 0) {{ i--; mostrar(); }} }};
document.getElementById("sig").onclick = () => {{ if (i < canciones.length - 1) {{ i++; mostrar(); }} }};
document.getElementById("pend").onclick = () => {{
  const j = canciones.findIndex(c => !(marcas[c.id] || {{}}).misogina); if (j >= 0) {{ i = j; mostrar(); }} }};
document.getElementById("csv").onclick = () => {{
  if (campo && !nombre) {{ alert("Escribe tu nombre arriba antes de descargar."); campo.focus(); return; }}
  const q = v => '"' + String(v).replaceAll('"', '""') + '"';
  const filas = [["track_id", "persona", "misogina", "tipo", "presentes", "comentario"].join(",")];
  for (const c of canciones) {{ const m = marcas[c.id] || {{}};
    filas.push([c.id, nombre, m.misogina || "", m.tipo || "", m.presentes || "", m.comentario || ""]
      .map(q).join(",")); }}
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["\\ufeff" + filas.join("\\n")], {{type: "text/csv"}}));
  const archivo = "etiquetas_" + nombre.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "")
    .replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "") + ".csv";
  a.download = archivo; a.click();
}};
mostrar();
</script></body></html>
"""


def escribir_paginas(muestra: pl.DataFrame) -> None:
    """Escribe la página de etiquetado de cada persona, en el orden de la muestra.

    Volver a escribirlas no cambia la muestra ni borra lo ya marcado, que vive
    en el navegador con la misma clave.

    Args:
        muestra (pl.DataFrame): la muestra, con `track_id`, `titulo`, `artista`, `asignada_a` y `orden`.
    """
    letras = pl.read_parquet(ruta_letras("chart")).select(pl.col("id_cancion").alias("track_id"), "letra")
    for persona in ETIQUETADO["personas"]:
        suyas = (muestra.filter(pl.col("asignada_a").is_in([persona, COMPARTIDA])).sort("orden")
                 .join(letras, on="track_id", maintain_order="left"))
        ruta = RUTA_ETIQUETADO / f"etiquetar_{persona.lower().replace(' ', '_')}.html"
        ruta.write_text(pagina(persona, suyas), encoding="utf-8")
        print(f"{ruta.name}: {suyas.height} canciones")
    todas = muestra.sort("orden").join(letras, on="track_id", maintain_order="left")
    ruta = RUTA_ETIQUETADO / "etiquetar_equipo.html"
    ruta.write_text(pagina(None, todas), encoding="utf-8")
    print(f"{ruta.name}: {todas.height} canciones, para cualquier persona del equipo")


def crear_muestra() -> pl.DataFrame:
    """Elige la muestra y escribe una página de etiquetado por persona.

    Returns:
        pl.DataFrame: la muestra, sin letras.
    """
    seccion("Muestra del chart para etiquetar a mano")
    RUTA_ETIQUETADO.mkdir(parents=True, exist_ok=True)
    destino = RUTA_ETIQUETADO / "muestra.csv"
    if destino.exists():
        raise RuntimeError(f"{destino} ya existe. La muestra se elige una sola vez; bórrala solo si nadie ha empezado.")
    muestra = elegir(candidatas())
    muestra.write_csv(destino)
    escribir_paginas(muestra)
    with pl.Config(tbl_rows=20):
        print(muestra.group_by("periodo", "grupo").len().sort("periodo", "grupo"))
    registrar_etapa("etiquetado", "muestra", None, muestra.height, "canciones del chart elegidas para etiquetar a mano")
    return muestra


def crear_ejemplos() -> pl.DataFrame:
    """Arma el grupo aparte de canciones candidatas a violencia económica o patrimonial.

    Junta las canciones que un estudio clasifica así y las del chart con más
    coincidencias de frases sobre dinero, regalos o bienes, fuera de la muestra
    aleatoria. Escribe una página de etiquetado para revisarlas juntas.

    Returns:
        pl.DataFrame: las candidatas, sin letras.
    """
    seccion("Ejemplos de violencia económica o patrimonial")
    config = ETIQUETADO["ejemplos_economica"]
    muestra = pl.read_csv(RUTA_ETIQUETADO / "muestra.csv").select("track_id")
    letras = pl.read_parquet(ruta_letras("chart")).select(pl.col("id_cancion").alias("track_id"), "letra")
    chart = (pl.read_parquet(RUTA_LIMPIO_CANCIONES).select("track_id", "titulo", "artista")
             .join(letras.filter(pl.col("letra").is_not_null()), on="track_id")
             .join(muestra, on="track_id", how="anti")
             .with_columns(pl.sum_horizontal(pl.col("letra").str.to_lowercase().str.count_matches(p)
                                             for p in config["patrones"]).alias("coincidencias")))
    fuente = pl.DataFrame(config["con_fuente"]).with_columns(pl.lit("estudio").alias("origen"))
    con_fuente = chart.join(fuente, on=["titulo", "artista"]).unique("track_id")
    por_palabras = (chart.join(con_fuente.select("track_id"), on="track_id", how="anti")
                    .filter(pl.col("coincidencias") >= config["coincidencias_minimas"])
                    .unique(["titulo", "artista"], keep="first")
                    .sort("coincidencias", "track_id", descending=[True, False]).head(config["candidatas_maximas"])
                    .with_columns(pl.lit("palabras").alias("origen")))
    ejemplos = pl.concat([con_fuente, por_palabras], how="diagonal_relaxed").with_columns(
        pl.int_range(1, pl.len() + 1).alias("orden"))
    ejemplos.drop("letra").write_csv(RUTA_ETIQUETADO / "ejemplos_economica.csv")
    ruta = RUTA_ETIQUETADO / "etiquetar_ejemplos.html"
    ruta.write_text(pagina("ejemplos", ejemplos), encoding="utf-8")
    print(f"{ruta.name}: {ejemplos.height} canciones ({con_fuente.height} con fuente)")
    return ejemplos.drop("letra")


def evaluar_ejemplos() -> pl.DataFrame:
    """Compara las etiquetas de los ejemplos con lo que dice el modelo.

    Returns:
        pl.DataFrame: por canción etiquetada, la etiqueta y la probabilidad y el tipo más probable del modelo.
    """
    etiquetas = pl.read_csv(RUTA_ETIQUETADO / "etiquetas_ejemplos.csv", infer_schema=False)
    modelo = pl.read_parquet(RUTA_MODELADO / "chart_probabilidades.parquet").with_columns(
        pl.concat_list("p_S", "p_V", "p_H").list.arg_max().replace_strict({0: "S", 1: "V", 2: "H"}, default=None)
        .alias("tipo_modelo"))
    tabla = (pl.read_csv(RUTA_ETIQUETADO / "ejemplos_economica.csv").join(etiquetas, on="track_id")
             .join(modelo.select("track_id", "p_misogina", "tipo_modelo"), on="track_id", how="left")
             .with_columns(pl.col("presentes").fill_null("").str.contains("E").alias("economica")))
    resumen = {"candidatas": tabla.height,
               "con_economica_o_patrimonial": int(tabla["economica"].sum()),
               "economica_principal": int((tabla["tipo"] == "E").sum()),
               "probabilidad_media_con_economica": tabla.filter(pl.col("economica"))["p_misogina"].mean()}
    (RUTA_RESULTADOS_E3 / "metrics_ejemplos_economica.json").write_text(
        json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
    print(tabla.select("titulo", "artista", "origen", "misogina", "tipo", "presentes", "p_misogina", "tipo_modelo"))
    print(resumen)
    return tabla


def wilson(aciertos: int, total: int) -> tuple[float, float]:
    """Intervalo de Wilson al 95 % para una proporción.

    Args:
        aciertos (int): casos favorables.
        total (int): casos totales.

    Returns:
        tuple[float, float]: límites inferior y superior, o (nan, nan) sin casos.
    """
    if total == 0:
        return float("nan"), float("nan")
    z, p = 1.96, aciertos / total
    centro = (p + z**2 / (2 * total)) / (1 + z**2 / total)
    margen = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / (1 + z**2 / total)
    return float(centro - margen), float(centro + margen)


def etiquetas_finales(etiquetas: pl.DataFrame, muestra: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Une las etiquetas de todas las personas y mide su acuerdo.

    Si una canción la etiquetó una sola persona, vale esa etiqueta. Si la
    etiquetaron varias, vale la que tenga mayoría estricta. Los empates se
    escriben en `desacuerdos.csv` para resolverlos en la columna
    `misogina_final`; mientras no se resuelvan, quedan fuera. El acuerdo se mide
    con kappa de Cohen entre cada par de personas que comparten al menos 10
    canciones, y se reporta su promedio.

    Args:
        etiquetas (pl.DataFrame): todas las filas de los CSV descargados.
        muestra (pl.DataFrame): la muestra.

    Returns:
        tuple[pl.DataFrame, dict]: una etiqueta por canción y el acuerdo.
    """
    marcadas = (etiquetas.filter(pl.col("misogina").is_in([SI, NO, DUDA]) & pl.col("persona").is_not_null())
                .unique(["persona", "track_id"], keep="last"))
    personas = sorted(marcadas["persona"].unique())
    tabla = marcadas.pivot("persona", index="track_id", values="misogina")
    kappas, acuerdos = [], []
    for k, a in enumerate(personas):
        for b in personas[k + 1:]:
            comunes = tabla.select(a, b).drop_nulls()
            if comunes.height >= 10:
                acuerdos.append(float((comunes[a] == comunes[b]).mean()))
                if comunes[a].n_unique() > 1 or comunes[b].n_unique() > 1:
                    kappas.append(float(cohen_kappa_score(comunes[a], comunes[b])))
    acuerdo = {"personas": len(personas), "pares_comparados": len(acuerdos),
               "acuerdo_simple": float(np.mean(acuerdos)) if acuerdos else None,
               "kappa_cohen": float(np.mean(kappas)) if kappas else None}

    votos = marcadas.group_by("track_id", "misogina").agg(pl.len().alias("votos"), pl.col("tipo").mode().first(),
                                                         pl.col("presentes").mode().first())
    totales = votos.group_by("track_id").agg(pl.col("votos").sum().alias("total"))
    ganadoras = (votos.join(totales, on="track_id").filter(pl.col("votos") * 2 > pl.col("total"))
                 .select("track_id", "misogina", "tipo", "presentes"))
    empates = (marcadas.join(ganadoras.select("track_id"), on="track_id", how="anti")
               .group_by("track_id").agg((pl.col("persona") + ": " + pl.col("misogina")).str.join("; ")
                                         .alias("etiquetas")).sort("track_id"))
    resueltas = RUTA_ETIQUETADO / "desacuerdos.csv"
    previas = pl.read_csv(resueltas, infer_schema=False) if resueltas.exists() else None
    if previas is not None and "misogina_final" in previas.columns:
        empates = empates.join(previas.select("track_id", "misogina_final"), on="track_id", how="left")
    else:
        empates = empates.with_columns(pl.lit(None, pl.String).alias("misogina_final"))
    empates.with_columns(pl.col("misogina_final").fill_null("")).write_csv(resueltas)
    hechas = empates.filter(pl.col("misogina_final").is_in([SI, NO, DUDA])).select(
        "track_id", pl.col("misogina_final").alias("misogina"), pl.lit(None, pl.String).alias("tipo"),
        pl.lit(None, pl.String).alias("presentes"))
    acuerdo |= {"desacuerdos": empates.height, "desacuerdos_resueltos": hechas.height,
                "compartidas_marcadas": int(muestra.filter(pl.col("asignada_a") == COMPARTIDA)
                                            .join(ganadoras, on="track_id").height)}
    return pl.concat([ganadoras, hechas], how="vertical_relaxed").filter(
        pl.col("track_id").is_in(muestra["track_id"].implode())), acuerdo


def evaluar() -> dict:
    """Calcula el acuerdo, la precisión, el recall y el índice por periodo contra las etiquetas.

    Returns:
        dict: las métricas guardadas en `metrics_etiquetado.json`.
    """
    seccion("Evaluación contra la muestra etiquetada a mano")
    muestra = pl.read_csv(RUTA_ETIQUETADO / "muestra.csv")
    archivos = sorted(a for a in RUTA_ETIQUETADO.glob("etiquetas_*.csv") if a.name != "etiquetas_ejemplos.csv")
    if not archivos:
        raise FileNotFoundError(f"No hay etiquetas en {RUTA_ETIQUETADO}. Descarga el CSV desde cada página.")
    etiquetas = pl.concat([pl.read_csv(a, infer_schema=False) for a in archivos])
    finales, acuerdo = etiquetas_finales(etiquetas, muestra)
    umbral = json.loads((RUTA_RESULTADOS_E3 / "metrics_validacion.json").read_text(encoding="utf-8"))["umbral"]
    datos = (finales.filter(pl.col("misogina").is_in([SI, NO]))
             .join(muestra.select("track_id", "periodo", "grupo"), on="track_id")
             .join(pl.read_parquet(RUTA_MODELADO / "chart_probabilidades.parquet").select("track_id", "p_misogina"),
                   on="track_id")
             .with_columns((pl.col("misogina") == SI).alias("real"), (pl.col("p_misogina") >= umbral).alias("marcada")))
    filas = []
    for nombre, parte in [("total", datos)] + [(p, datos.filter(pl.col("periodo") == p))
                                                for p in sorted(datos["periodo"].unique())]:
        vp = int((parte["real"] & parte["marcada"]).sum())
        marcadas, reales = int(parte["marcada"].sum()), int(parte["real"].sum())
        filas.append({"periodo": nombre, "canciones": parte.height, "misoginas": reales,
                      "precision": vp / marcadas if marcadas else None, "precision_ic": wilson(vp, marcadas),
                      "recall": vp / reales if reales else None, "recall_ic": wilson(vp, reales),
                      "indice_real": reales / parte.height if parte.height else None,
                      "indice_modelo": float(parte["p_misogina"].mean()) if parte.height else None})
    tabla = pl.DataFrame(filas).with_columns(
        pl.col("precision_ic").list.get(0).alias("precision_ic_inf"), pl.col("precision_ic").list.get(1)
        .alias("precision_ic_sup"), pl.col("recall_ic").list.get(0).alias("recall_ic_inf"),
        pl.col("recall_ic").list.get(1).alias("recall_ic_sup")).drop("precision_ic", "recall_ic")
    tabla.write_csv(RUTA_RESULTADOS_E3 / "etiquetado_por_periodo.csv")
    presentes = finales.filter(pl.col("misogina") == SI)["presentes"].fill_null("")
    resumen = {"umbral": umbral, "canciones_muestra": muestra.height, "etiquetadas": finales.height,
               "no_se_puede_decidir": int((finales["misogina"] == DUDA).sum()), **acuerdo,
               "con_violencia_economica_o_patrimonial": int(presentes.str.contains("E").sum()),
               "economica_o_patrimonial_principal": int((finales.filter(pl.col("misogina") == SI)["tipo"]
                                                         .fill_null("") == "E").sum()),
               "misoginas": int((finales["misogina"] == SI).sum())}
    (RUTA_RESULTADOS_E3 / "metrics_etiquetado.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2),
                                                                encoding="utf-8")
    with pl.Config(tbl_cols=12, tbl_width_chars=200, float_precision=2):
        print(tabla)
    print(resumen)
    registrar_etapa("etiquetado", "evaluacion", muestra.height, finales.height, "canciones del chart etiquetadas")
    return resumen


if __name__ == "__main__":
    argumentos = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    accion = argumentos.add_mutually_exclusive_group(required=True)
    accion.add_argument("--crear-muestra", action="store_true", help="elige la muestra y escribe las páginas")
    accion.add_argument("--rehacer-paginas", action="store_true",
                        help="vuelve a escribir las páginas con la muestra que ya existe")
    accion.add_argument("--evaluar", action="store_true", help="mide el modelo contra las etiquetas")
    accion.add_argument("--crear-ejemplos", action="store_true",
                        help="arma el grupo aparte de violencia económica o patrimonial")
    accion.add_argument("--evaluar-ejemplos", action="store_true", help="compara los ejemplos con el modelo")
    opciones = argumentos.parse_args()
    if opciones.crear_muestra:
        crear_muestra()
    elif opciones.crear_ejemplos:
        crear_ejemplos()
    elif opciones.evaluar_ejemplos:
        evaluar_ejemplos()
    elif opciones.rehacer_paginas:
        escribir_paginas(pl.read_csv(RUTA_ETIQUETADO / "muestra.csv"))
    else:
        evaluar()
