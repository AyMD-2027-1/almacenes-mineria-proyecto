"""
Guarda las figuras de E3 en la carpeta de imágenes de la entrega, o en la carpeta
local de la muestra cuando se corre el modo de muestra.
"""

from pathlib import Path

import matplotlib.pyplot as plt


def guardar_figura(fig: plt.Figure, carpeta: Path, nombre: str) -> Path:
    """Guarda una figura en PNG y la cierra.

    Args:
        fig (plt.Figure): figura a guardar.
        carpeta (Path): carpeta de destino.
        nombre (str): nombre del archivo sin extensión.

    Returns:
        Path: ruta del archivo guardado.
    """
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f"{nombre}.png"
    fig.savefig(ruta)
    plt.close(fig)
    return ruta
