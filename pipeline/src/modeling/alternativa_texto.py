"""
Alternativa de minería de textos (P1): embeddings de modelos preentrenados y su
combinación con el TF-IDF, comparados contra el modelo elegido.

Sigue el capítulo de minería de textos del curso: misma validación cruzada, otra
representación. Cada letra se convierte en un vector denso con un modelo
preentrenado y sobre ese vector se ajusta una regresión logística. Después, una
segunda regresión logística combina las probabilidades del TF-IDF y de los
embeddings, como el sistema ganador de MiSonGyny 2025.

Usa solo las canciones de entrenamiento y los mismos pliegues por artista que
`clasificacion`; el conjunto de prueba no se toca. No forma parte del pipeline
por omisión porque necesita PyTorch y descargar los modelos (unos 2 GB):

    pip install -r requirements-texto.txt
    python -m src.modeling.alternativa_texto

Los vectores se guardan en data/data-processed/modelado/ para no recalcularlos.
"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

sys.path.append(str(Path(__file__).resolve().parents[2]))

from config.parametros import ALTERNATIVA_TEXTO, SEMILLA  # noqa: E402
from config.rutas import RUTA_MODELADO, RUTA_RESULTADOS_E3  # noqa: E402
from src.modeling.clasificacion import (  # noqa: E402
    CANCIONES_MINIMAS_GENERO,
    UMBRAL_OMISION,
    elegir_umbral,
    medir,
    modelos_candidatos,
    tabla_umbrales,
    validar,
)
from src.modeling.corpus import arreglos, leer_corpus  # noqa: E402
from src.modeling.particion import pliegues_validacion, separar_prueba  # noqa: E402
from src.registro import registrar_etapa, seccion  # noqa: E402

GENERO_VIGILADO = "urbano latino"
LIMITE_PROBABILIDAD = 1e-4


def logit(probabilidad: np.ndarray) -> np.ndarray:
    """Pasa probabilidades a la escala de la regresión logística.

    Args:
        probabilidad (np.ndarray): valores entre 0 y 1.

    Returns:
        np.ndarray: log(p / (1 - p)), con p recortada para evitar infinitos.
    """
    p = np.clip(probabilidad, LIMITE_PROBABILIDAD, 1 - LIMITE_PROBABILIDAD)
    return np.log(p / (1 - p))


def apilar(probabilidades: list[np.ndarray], y: np.ndarray,
           pliegues: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Combina o calibra probabilidades fuera de pliegue con una regresión logística.

    Para cada pliegue, la regresión se ajusta solo con los otros pliegues, así
    que la etiqueta de una canción nunca influye en su propia probabilidad. Con
    una sola entrada equivale a la calibración de Platt.

    Args:
        probabilidades (list[np.ndarray]): probabilidad fuera de pliegue de cada
            modelo base.
        y (np.ndarray): etiquetas.
        pliegues (list): resultado de `pliegues_validacion`.

    Returns:
        np.ndarray: probabilidad combinada y calibrada de cada canción.
    """
    rasgos = np.column_stack([logit(p) for p in probabilidades])
    salida = np.zeros(len(y))
    for ajuste, validacion in pliegues:
        meta = LogisticRegression(random_state=SEMILLA).fit(rasgos[ajuste], y[ajuste])
        salida[validacion] = meta.predict_proba(rasgos[validacion])[:, 1]
    return salida


def dispositivo() -> str:
    """Elige dónde calcular: GPU de Apple, GPU de NVIDIA o procesador.

    Returns:
        str: nombre del dispositivo para PyTorch.
    """
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def embeddings(clave: str, letras: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Convierte cada letra en un vector con un modelo preentrenado.

    Args:
        clave (str): modelo en la sección alternativa_texto de config.yaml.
        letras (np.ndarray): letras de entrenamiento.
        ids (np.ndarray): identificador de cada canción, para validar el caché.

    Returns:
        np.ndarray: una fila normalizada por canción.
    """
    cache = RUTA_MODELADO / f"embeddings_{clave}.npz"
    if cache.exists():
        guardado = np.load(cache, allow_pickle=True)
        if np.array_equal(guardado["ids"], ids):
            print(f"{clave}: vectores leídos del caché")
            return guardado["vectores"]
    from sentence_transformers import SentenceTransformer
    ajustes = ALTERNATIVA_TEXTO["modelos_embeddings"][clave]
    modelo = SentenceTransformer(ajustes["nombre"], device=dispositivo())
    modelo.max_seq_length = ajustes["largo_maximo"]
    vectores = modelo.encode([ajustes["prefijo"] + letra for letra in letras], batch_size=ajustes["lote"],
                             normalize_embeddings=True, show_progress_bar=True)
    RUTA_MODELADO.mkdir(parents=True, exist_ok=True)
    np.savez(cache, ids=ids, vectores=vectores)
    return vectores


def probabilidad_embeddings(vectores: np.ndarray, y: np.ndarray,
                            pliegues: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Ajusta la regresión logística sobre los vectores, pliegue por pliegue.

    Args:
        vectores (np.ndarray): resultado de `embeddings`.
        y (np.ndarray): etiquetas.
        pliegues (list): resultado de `pliegues_validacion`.

    Returns:
        np.ndarray: probabilidad fuera de pliegue de cada canción.
    """
    probabilidad = np.zeros(len(y))
    for ajuste, validacion in pliegues:
        modelo = LogisticRegression(C=ALTERNATIVA_TEXTO["regresion_logistica_c"], class_weight="balanced",
                                    max_iter=5000, random_state=SEMILLA).fit(vectores[ajuste], y[ajuste])
        probabilidad[validacion] = modelo.predict_proba(vectores[validacion])[:, 1]
    return probabilidad


def resumir(nombre: str, y: np.ndarray, probabilidad: np.ndarray, generos: np.ndarray,
            pliegues: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """Mide una variante con las mismas reglas que el modelo elegido.

    Args:
        nombre (str): nombre de la variante.
        y (np.ndarray): etiquetas.
        probabilidad (np.ndarray): probabilidad calibrada fuera de pliegue.
        generos (np.ndarray): macrogénero de cada canción.
        pliegues (list): resultado de `pliegues_validacion`.

    Returns:
        dict: PR-AUC por pliegue (media y desviación), F1 macro con umbral 0.5,
            métricas con el umbral de menor costo, falsos positivos en urbano
            latino y error medio del índice por macrogénero.
    """
    pr_auc = [average_precision_score(y[v], probabilidad[v]) for _, v in pliegues]
    umbral = elegir_umbral(tabla_umbrales(y, probabilidad))
    elegido = medir(y, probabilidad, umbral)
    limpias = (generos == GENERO_VIGILADO) & (y == 0)
    grandes = [g for g in np.unique(generos) if (generos == g).sum() >= CANCIONES_MINIMAS_GENERO]
    return {
        "variante": nombre,
        "pr_auc": float(np.mean(pr_auc)), "pr_auc_de": float(np.std(pr_auc, ddof=1)),
        "roc_auc": elegido["roc_auc"],
        "f1_macro_omision": medir(y, probabilidad, UMBRAL_OMISION)["f1_macro"],
        "umbral": umbral, "precision": elegido["precision"], "recall": elegido["recall"],
        "falsos_positivos_urbano": float((probabilidad[limpias] >= umbral).mean()),
        "error_indice": float(np.mean([abs(probabilidad[generos == g].mean() - y[generos == g].mean())
                                       for g in grandes])),
    }


def ejecutar_alternativa_texto() -> pl.DataFrame:
    """Compara TF-IDF, embeddings y su combinación en validación y guarda la tabla.

    Returns:
        pl.DataFrame: una fila por variante, la misma de alternativa_texto.csv.
    """
    seccion("Alternativa de minería de textos")
    corpus = leer_corpus()
    x, y, grupos = arreglos(corpus)
    prueba = separar_prueba(y, grupos)
    x_e, y_e, grupos_e = x[~prueba], y[~prueba], grupos[~prueba]
    ids = corpus["id"].to_numpy()[~prueba]
    generos = corpus["macrogenero"].to_numpy()[~prueba]
    pliegues = pliegues_validacion(y_e, grupos_e)

    elegido = json.loads((RUTA_RESULTADOS_E3 / "metrics_validacion.json").read_text(encoding="utf-8"))
    tfidf = dict(modelos_candidatos()[elegido["modelo"]])[elegido["hiperparametros"]]
    base = {f"TF-IDF + {elegido['modelo']} ({elegido['hiperparametros']}), el elegido": validar(tfidf, x_e, y_e, pliegues)[1]}
    for clave in ALTERNATIVA_TEXTO["modelos_embeddings"]:
        base[f"embeddings {clave} + regresión logística"] = probabilidad_embeddings(
            embeddings(clave, x_e, ids), y_e, pliegues)

    filas = [resumir(n, y_e, apilar([p], y_e, pliegues), generos, pliegues) for n, p in base.items()]
    filas.append(resumir("combinación de las anteriores", y_e, apilar(list(base.values()), y_e, pliegues), generos,
                         pliegues))
    tabla = pl.DataFrame(filas)
    RUTA_RESULTADOS_E3.mkdir(parents=True, exist_ok=True)
    tabla.write_csv(RUTA_RESULTADOS_E3 / "alternativa_texto.csv")
    with pl.Config(tbl_rows=10, tbl_cols=12, tbl_width_chars=220, float_precision=3):
        print(tabla)
    registrar_etapa("alternativa_texto", "comparación", len(y), len(y_e), "embeddings y combinación; prueba sin usar")
    return tabla


if __name__ == "__main__":
    ejecutar_alternativa_texto()
