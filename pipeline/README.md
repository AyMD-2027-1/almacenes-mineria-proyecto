# Pipeline: de staging al DW y modelado

Lleva los datos de la capa de staging en BigQuery (`misoginia_staging`) hasta el esquema estrella poblado
(`misoginia_dw`) y ejecuta las vistas del DataMart (`misoginia_mart`). Las tablas limpias
intermedias se cargan a `misoginia_silver`, de donde sale el esquema estrella. La descripción completa, con las
decisiones y los resultados, está en el sitio: E2 · EDA y preparación.

## Flujo

```mermaid
flowchart TB
  F["Fuentes<br/>SESNSP, Kworb, Trends, INEGI, MusicBrainz…"] -->|carga única| B[("misoginia_staging<br/>datos crudos")]
  B -->|ingesta| R["data-raw<br/>copia local de staging"]
  R -->|calidad · ensamblado| A["dataset analítico<br/>sin limpiar"]
  A -->|eda| H["tablas y figuras del EDA"]
  A -->|limpieza| L["dataset limpio"]
  L -->|reduccion · muestreo| T["tabla de decisión<br/>y muestra del repositorio"]
  A --> V["verificacion<br/>antes contra después"]
  L --> V
  L -->|pesos · silver| P["tablas slv_<br/>en local"]
  R -->|Trends y ENDIREH nacional| P
  P -->|carga_silver| S[("misoginia_silver<br/>datos limpios")]
  S -->|estrella| E["esquema estrella<br/>en local"]
  E -->|carga| G[("misoginia_dw<br/>5 dimensiones y 2 hechos")]
  G -->|vistas SQL| M[("misoginia_mart<br/>7 vistas P1–P4")]
```

Los cilindros están en BigQuery y los rectángulos son archivos locales o revisiones. El texto de cada flecha es la
etapa de `run_pipeline.py` que hace ese paso, salvo la carga de las fuentes a staging, que se hizo una sola vez. Con
`--sin-carga` se omiten `carga_silver` y `carga`, y la estrella usa la copia local de silver.

## Requisitos

- Python 3.12
- Google Cloud SDK (`gcloud`) con acceso al proyecto `proyecto-511216`
- Quarto, solo para compilar el sitio

- Permiso en ese proyecto para leer `misoginia_staging` y ejecutar consultas; para las cargas, también para escribir en
  `misoginia_silver`, `misoginia_dw` y `misoginia_mart`
- Las tablas de `misoginia_dw` ya creadas con `sql/ddl_dw.sql`, que el pipeline no ejecuta (en el proyecto existen desde E1)

## Instalación

Desde la carpeta `pipeline/`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Autenticación

El pipeline usa las credenciales de aplicación por defecto (ADC) de `gcloud`; no hay llaves en el repositorio y
ningún archivo `.json` se sube (`.gitignore`).

```bash
gcloud auth application-default login
gcloud auth application-default set-quota-project proyecto-511216
```

## Ejecución

```bash
python run_pipeline.py              # todo: de staging al DataMart
python run_pipeline.py --sin-carga  # todo menos escribir en BigQuery
python run_pipeline.py --desde limpieza
python run_pipeline.py --solo eda
```

| Etapa | Qué hace | Escribe en BigQuery |
|---|---|---|
| `ingesta` | Copia las tablas de staging a `data/data-raw/` (solo las que faltan) | No (solo lee) |
| `calidad` | Diagnóstico de cada tabla de staging | No |
| `ensamblado` | Dataset analítico al grano de E1 | No |
| `eda` | Estadística descriptiva, Gini, entropía, cobertura y figuras | No |
| `limpieza` | Tratamientos y registro de limpieza | No |
| `reduccion` | χ², correlación, PCA y tabla de decisión | No |
| `muestreo` | Comprueba que no hace falta muestrear y escribe `data/sample/` | No |
| `verificacion` | Antes contra después | No |
| `reglas` | Reglas de asociación: transacciones, sensibilidad, reglas y figura (E3) | No |
| `clasificacion` | Línea base y clasificadores de letras en validación; umbral e importancia (E3) | No |
| `tipo` | Tipo de misoginia (sexualización, violencia, odio) con la misma partición; índice por tipo (E3) | No |
| `chart` | Aplica los modelos a las letras del Top 200 y calcula el índice por año, mes, género y entidad (E3). Necesita las letras del chart en local: `python -m src.ingestion.collection.lrclib --origen chart` | No |
| `correlacion` | Correlaciona el índice con el SESNSP y la ENDIREH entre entidades, dentro de cada entidad y en la serie nacional; compara la mezcla de tipos (E3). Solo usa los índices agregados | No |

La muestra del chart etiquetada a mano no es una etapa, porque necesita trabajo humano entre sus dos pasos:
`python -m src.modeling.etiquetado --crear-muestra` elige las canciones y escribe una página de etiquetado por persona,
y `python -m src.modeling.etiquetado --evaluar` mide el modelo contra las etiquetas. Las páginas y las etiquetas
tienen letras y se quedan en `data/descargas/etiquetado/`. La guía está en
`entregas/E3_entrega_final/guia_etiquetado.qmd`.
| `reporte` | Tablas de Markdown que insertan las páginas de E3 | No |
| `pesos` | Reparto del consumo nacional entre entidades | No |
| `silver` | Tablas `slv_`, única entrada del esquema estrella | No |
| `carga_silver` | Sube silver a `misoginia_silver` y la vuelve a leer | **Sí** |
| `estrella` | Dimensiones y hechos con el esquema del DDL | No |
| `carga` | Carga al DW, valida, recrea y ejecuta el DataMart | **Sí** |

Cada etapa también se puede correr sola, por ejemplo `python -m src.cleaning.limpieza`.

**Tiempo aproximado.** Ingesta desde cero: unos 2 minutos (unos 150 MB escaneados en BigQuery). De `calidad` a
`estrella`: unos 10 segundos. Carga y DataMart: alrededor de 1 minuto.

**Costo.** La ingesta lee solo las columnas declaradas y cada consulta tiene un tope de 1 GB facturado. Las cargas
al DW son *load jobs*, que BigQuery no cobra. La primera ingesta queda guardada en `data/data-raw/` y no se vuelve a
consultar.

**Idempotencia.** La etapa `carga_silver` reemplaza sus tablas completas. La etapa `carga` vacía las tablas del DW y
las vuelve a llenar, y las vistas se crean con
`CREATE OR REPLACE`: correr el pipeline dos veces deja el mismo resultado.

## Modelado (E3)

**Modo de muestra.** Corre reglas y clasificación con `data/sample/`, sin BigQuery ni credenciales:

```bash
python run_pipeline.py --sample
```

Tarda unos 20 segundos (40 contando el arranque de Python) y deja todo en `data/data-processed/modelado_muestra/`, sin tocar los
resultados del reporte. Sirve para ver el efecto de cambiar un parámetro de `config.yaml`, como `soporte_minimo` o
`costo_falso_positivo`. Sus cifras no son las del proyecto, porque entrena con menos canciones.

**Letras.** El clasificador completo necesita las letras de LRCLIB, que tienen derechos de autor y no se suben. Se
descargan una vez, solo para uso local:

```bash
python -m src.ingestion.collection.lrclib --origen corpus
python -m src.modeling.clasificacion
```

Sin ellas, la etapa `clasificacion` se omite con un aviso y se conservan los resultados del repositorio. La muestra
`muestra_letras_huellas.csv` cambia cada palabra por una huella y las ordena, así que la letra no se puede leer.

**Prueba.** El conjunto de prueba se evalúa una sola vez, cuando el modelo y el umbral ya están decididos:

```bash
python -m src.modeling.clasificacion --evaluar-prueba
python -m src.modeling.tipo --evaluar-prueba
```

**Alternativa de minería de textos.** Compara los modelos elegidos de misoginia y de tipo con embeddings de modelos
preentrenados y su combinación; corre después de `clasificacion` y `tipo`. No es parte del pipeline por omisión porque necesita PyTorch y descarga unos 2 GB de modelos; también
requiere las letras. Los vectores se guardan en `data/data-processed/modelado/` y la tabla, en
`entregas/E3_entrega_final/resultados/alternativa_texto.csv` y `alternativa_texto_tipo.csv`:

```bash
pip install -r requirements-texto.txt
python -m src.modeling.alternativa_texto
python -m src.modeling.reporte
```

**Pruebas automáticas.** `python -m pytest -v`. También corren en cada pull request con GitHub Actions, junto con el
modo de muestra.

**Prueba desde un clon limpio (E3).** Se clonó la rama `e3-clasificador` de GitHub en una carpeta nueva y se siguió
este README sin pasos adicionales. Se hizo con un asistente de IA, como se declara en el uso de IA de E3; falta que la
repita una persona del equipo que no escribió el modelado.

| Dato | Resultado |
|---|---|
| Fecha | 18 de diciembre de 2026 |
| Commit probado | `747d22f` |
| Máquina | MacBook con macOS y Python 3.12, sin credenciales de BigQuery |
| Instalación | `python3.12 -m venv .venv` y `pip install -r requirements.txt`, sin errores |
| Comandos | `python run_pipeline.py --sample` y `python -m pytest -q` |
| Resultado | El modo de muestra termina en 21.6 s (38 s con el arranque). 27 pruebas pasan y 4 se omiten: son las de grano del DW completo, que necesitan la etapa `estrella`, y en el clon las cubre la prueba con un DW de ejemplo |

## Salidas

| Carpeta | Contenido | Se sube al repositorio |
|---|---|---|
| `data/data-raw/` | Copia local de staging | No |
| `data/data-processed/` | Dataset analítico, limpio, tablas del EDA, reducción, verificación, estrella y resultados del DataMart | No |
| `data/descargas/` | Fuentes descargadas de un sitio (Kworb, Trends, MusicBrainz, INEGI) | No |
| `data/sample/` | Muestra pequeña de las tablas limpias, en CSV | Sí |
| `logs/registro_etapas.csv` | Filas de entrada y salida de cada etapa | No |
| `logs/registro_limpieza.csv` | Registro de limpieza | No |
| `../entregas/E2_eda_preparacion/img/` | Figuras | Sí |

## Configuración

Los parámetros principales están en `config.yaml`: proyecto y datasets, tope de bytes, semilla (42), ventana
(2015-01 a 2025-12), columnas de cada tabla de staging, equivalencias de entidad, mapeo LGAMVLV, reglas de
macrogénero, umbrales de limpieza y reducción, y la regla de los pesos. Las rutas están en `config/rutas.py` y son
relativas a la carpeta del proyecto.

## Extracción de fuentes (una sola vez)

Algunas fuentes no están en BigQuery de origen: se descargan de un sitio y se suben a staging como tablas nuevas.
Los scripts que lo hacen están en `src/ingestion/collection/`, aparte de los módulos del pipeline. Esto ya está
hecho y **no es parte del pipeline**; solo hace falta repetirlo para actualizar una fuente. Los
archivos descargados quedan en `data/descargas/`, una carpeta por fuente (no se suben al repositorio).

| Fuente | Script | Tabla de staging | Tiempo |
|---|---|---|---|
| Kworb, Top 200 semanal completo | `python -m src.ingestion.collection.kworb` | `stg_kworb_catalogo_completo`, `stg_kworb_mx_semanal_completo` | unas 5 horas (1.5 s entre páginas; se puede interrumpir y retomar) |
| MusicBrainz, artistas nuevos | `python -m src.ingestion.collection.musicbrainz` | `stg_musicbrainz_tags_completo` | unos 25 minutos |
| ENDIREH 2021 (tabulado de INEGI, cuadro 21.2) | `python -m src.ingestion.collection.endireh` | `stg_endireh_2021_prevalencias` | segundos |
| ENDUTIH 2015–2025 (tabulados de INEGI) | `python -m src.ingestion.collection.endutih` | `stg_endutih_usuarios_entidad_anio` | segundos |
| Google Trends por género y por artista | descarga desde el navegador (`src/ingestion/collection/trends_descarga.js`) | `stg_trends_macrogenero_anio`, `stg_trends_artista_anio`, `stg_trends_artista_anio_completo` | unos 30 minutos por tanda |
| Google Trends, artistas que faltan para cubrir el 90 % de cada año | `python -m src.ingestion.collection.trends_faltantes` arma los archivos para pegar en la consola del navegador; los temas revisados a mano están en `trends_temas_revisados.json` | `stg_trends_artista_anio_ampliado` | alrededor de una hora |

Después de generar los CSV se suben con:

```bash
python -m src.ingestion.collection.carga_staging --tablas stg_endireh_2021_prevalencias
```

La carga usa `WRITE_EMPTY`: si la tabla ya existe en staging no se toca.

## Estructura

```
pipeline/
├── run_pipeline.py      punto de entrada
├── config.yaml          parámetros
├── config/              rutas, lectura y validación de parámetros
├── requirements.txt     versiones fijadas
├── requirements-texto.txt  PyTorch y embeddings, solo para la alternativa de minería de textos
├── tests/               pruebas automáticas (`python -m pytest -v`)
├── src/
│   ├── registro.py      registro de etapas
│   ├── ingestion/       copia de staging, entidades, géneros y ensamblado
│   │   └── collection/  scripts que recopilaron las fuentes nuevas y las subieron a staging
│   ├── eda/             inspección, medidas, descriptiva, concentración, cobertura
│   ├── cleaning/        calidad y limpieza
│   ├── reduction/       χ², correlación, PCA
│   ├── sampling/        muestreo
│   ├── verification/    antes contra después
│   ├── loading/         pesos, capa silver, esquema estrella y carga al DW
│   └── modeling/        reglas de asociación, clasificador de letras, tipo de misoginia, alternativa de texto y reporte (E3)
├── data/
│   ├── descargas/       fuentes descargadas de un sitio, una carpeta por fuente (no se sube)
│   └── sample/          muestra que se sube al repositorio
└── logs/                registros de cada corrida
```
