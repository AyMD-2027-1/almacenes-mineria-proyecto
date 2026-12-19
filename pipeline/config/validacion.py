"""
Validación de config.yaml. Se ejecuta al importar config/parametros.py, así que
ninguna etapa arranca con una configuración inválida.
"""

from datetime import date

# Datasets de BigQuery que usa el pipeline.
DATASETS_REQUERIDOS = ["staging", "dw", "mart"]
# Parámetros que deben ser enteros mayores que cero, por sección.
ENTEROS_POSITIVOS = [
    ("bigquery", "max_bytes_billed"),
    ("genero", "etiquetas_usadas"),
    ("limpieza", "meses_cero_inicial_min"),
    ("limpieza", "edad_maxima"),
    ("muestreo", "filas_limite"),
    ("muestreo", "canciones_muestra"),
    ("reglas", "items_maximos"),
    ("clasificacion", "pliegues_prueba"),
    ("clasificacion", "pliegues_validacion"),
    ("clasificacion", "frecuencia_minima"),
]
# Parámetros que deben ser números mayores que cero, por sección.
NUMEROS_POSITIVOS = [
    ("limpieza", "z_robusto_umbral"),
    ("limpieza", "iqr_factor"),
    ("reduccion", "esperada_minima"),
    ("clasificacion", "costo_falso_positivo"),
    ("clasificacion", "costo_falso_negativo"),
]
# Parámetros que deben estar entre cero y uno, sin incluirlos, por sección.
PROPORCIONES = [
    ("reduccion", "alfa"),
    ("reduccion", "cramer_v_min"),
    ("reduccion", "rho_redundancia"),
    ("reduccion", "pca_varianza_objetivo"),
    ("verificacion", "tolerancia"),
    ("reglas", "soporte_minimo"),
    ("reglas", "confianza_minima"),
    ("clasificacion", "similitud_duplicado"),
]


def es_numero(valor: object) -> bool:
    """Indica si un valor del YAML es un número.

    Args:
        valor (object): valor leído de config.yaml.

    Returns:
        bool: True si es entero o decimal; los valores lógicos no cuentan.
    """
    return isinstance(valor, (int, float)) and not isinstance(valor, bool)


def buscar_errores(parametros: dict) -> list[str]:
    """Revisa los valores de la configuración.

    Args:
        parametros (dict): contenido de config.yaml.

    Returns:
        list[str]: un mensaje por cada problema; vacía si todo es válido.
    """
    errores = []
    if not parametros.get("proyecto_gcp"):
        errores.append("falta proyecto_gcp")
    datasets = parametros.get("datasets") or {}
    errores += [f"falta el dataset {d}" for d in DATASETS_REQUERIDOS if not datasets.get(d)]
    if type(parametros.get("semilla")) is not int:
        errores.append("semilla debe ser un entero")

    ventana = parametros.get("ventana") or {}
    inicio, fin = ventana.get("inicio"), ventana.get("fin")
    if not (isinstance(inicio, date) and isinstance(fin, date) and inicio < fin):
        errores.append("ventana debe traer dos fechas, con inicio anterior a fin")

    reglas = [
        (ENTEROS_POSITIVOS, "un entero mayor que 0", lambda v: type(v) is int and v > 0),
        (NUMEROS_POSITIVOS, "un número mayor que 0", lambda v: es_numero(v) and v > 0),
        (PROPORCIONES, "un número entre 0 y 1", lambda v: es_numero(v) and 0 < v < 1),
    ]
    for claves, descripcion, cumple in reglas:
        for seccion, clave in claves:
            valor = (parametros.get(seccion) or {}).get(clave)
            if not cumple(valor):
                errores.append(f"{seccion}.{clave} debe ser {descripcion} y es {valor!r}")

    tablas = parametros.get("ingesta") or {}
    if not tablas:
        errores.append("ingesta no declara ninguna tabla")
    for tabla, especificacion in tablas.items():
        columnas = (especificacion or {}).get("columnas")
        if not columnas:
            errores.append(f"{tabla} no declara columnas")
        elif len(columnas) != len(set(columnas)):
            errores.append(f"{tabla} repite columnas")
    return errores


def validar_parametros(parametros: dict) -> None:
    """Detiene el pipeline si la configuración no es válida.

    Args:
        parametros (dict): contenido de config.yaml.

    Raises:
        ValueError: si hay algún problema; el mensaje los lista todos.
    """
    errores = buscar_errores(parametros)
    if errores:
        raise ValueError("config.yaml no es válido:\n- " + "\n- ".join(errores))
