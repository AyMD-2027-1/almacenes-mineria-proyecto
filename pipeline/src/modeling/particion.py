"""
Partición sin fuga para el clasificador de letras.

Dos canciones van siempre del mismo lado si comparten al artista principal o si
su letra es casi la misma (covers y versiones). Sin esto, el modelo podría
acertar en prueba por reconocer a un artista o una letra que ya vio.
"""

import numpy as np
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from config.parametros import CLASIFICACION, SEMILLA
from src.ingestion.generos import artista_principal, comparable


def letras_casi_iguales(letras: list[str], umbral: float) -> list[tuple[int, int]]:
    """Encuentra los pares de letras con similitud coseno alta.

    Solo mira el texto, nunca la etiqueta, así que no filtra información.

    Args:
        letras (list[str]): letras.
        umbral (float): similitud mínima.

    Returns:
        list[tuple[int, int]]: posiciones de cada par, la menor primero.
    """
    matriz = TfidfVectorizer(sublinear_tf=True).fit_transform(letras)
    similitud = (matriz @ matriz.T).tocoo()
    return [(int(i), int(j)) for i, j, s in zip(similitud.row, similitud.col, similitud.data, strict=True)
            if i < j and s >= umbral]


def asignar_grupos(artistas: list[str], letras: list[str]) -> np.ndarray:
    """Une en un grupo las canciones del mismo artista principal o con letra casi igual.

    Args:
        artistas (list[str]): nombre del artista de cada canción.
        letras (list[str]): letra de cada canción.

    Returns:
        np.ndarray: número de grupo de cada canción.
    """
    principales = pl.DataFrame({"a": [artista_principal(a) for a in artistas]}).select(comparable(pl.col("a")))["a"]
    padre = list(range(len(artistas)))

    def raiz(i: int) -> int:
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    primera: dict[str, int] = {}
    pares = [(primera.setdefault(a, i), i) for i, a in enumerate(principales) if a]
    for i, j in pares + letras_casi_iguales(letras, CLASIFICACION["similitud_duplicado"]):
        padre[raiz(j)] = raiz(i)
    return np.unique([raiz(i) for i in range(len(artistas))], return_inverse=True)[1]


def separar_prueba(y: np.ndarray, grupos: np.ndarray) -> np.ndarray:
    """Aparta el conjunto de prueba: grupos completos y con la proporción de clases del total.

    Args:
        y (np.ndarray): etiqueta de cada canción.
        grupos (np.ndarray): grupo de cada canción.

    Returns:
        np.ndarray: True en las canciones de prueba.
    """
    pliegues = StratifiedGroupKFold(CLASIFICACION["pliegues_prueba"], shuffle=True, random_state=SEMILLA)
    _, prueba = next(pliegues.split(np.zeros(len(y)), y, grupos))
    es_prueba = np.zeros(len(y), dtype=bool)
    es_prueba[prueba] = True
    return es_prueba


def pliegues_validacion(y: np.ndarray, grupos: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Divide el entrenamiento en pliegues de validación cruzada, también por grupos.

    Args:
        y (np.ndarray): etiqueta de cada canción de entrenamiento.
        grupos (np.ndarray): grupo de cada canción de entrenamiento.

    Returns:
        list[tuple[np.ndarray, np.ndarray]]: posiciones de ajuste y de validación.
    """
    pliegues = StratifiedGroupKFold(CLASIFICACION["pliegues_validacion"], shuffle=True, random_state=SEMILLA)
    return list(pliegues.split(np.zeros(len(y)), y, grupos))
