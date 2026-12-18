"""
Pruebas del modelado de E3: partición sin fuga, resultados reproducibles con la
semilla, rangos válidos y grano único del DW. Usan data/sample/ o datos hechos a
mano, así que corren en un clon limpio sin BigQuery.

Este script se ejecuta desde pipeline/ con:
    python -m pytest -v
"""

import json
from datetime import date

import numpy as np
import polars as pl
import pytest

from config.parametros import REGLAS
from config.rutas import RUTA_ESTRELLA
from src.loading import estrella
from src.modeling import alternativa_texto, chart, clasificacion, corpus, correlacion, etiquetado, particion, reglas, tipo

GRANO_DW = {
    "dim_cancion": ["spotify_id"],
    "dim_entidad": ["cve_ent"],
    "fact_consumo_musical": ["cancion_key", "entidad_key", "fecha_key"],
    "fact_violencia": ["entidad_key", "fecha_key", "tipo_violencia_key"],
}


@pytest.fixture(scope="module")
def muestra() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Letras en huellas, etiquetas y grupos de la muestra del repositorio."""
    return corpus.arreglos(pl.read_csv(corpus.RUTA_MUESTRA_LETRAS))


@pytest.fixture(scope="module")
def transacciones() -> pl.DataFrame:
    """Tabla transaccional del repositorio."""
    return pl.read_csv(reglas.RUTA_MUESTRA_TRANSACCIONES)


def test_grupos_unen_artista_y_covers() -> None:
    """Mismo artista principal o misma letra quedan en un grupo; lo demás, aparte."""
    cover = "una letra cualquiera que se repite igual en dos versiones"
    grupos = particion.asignar_grupos(
        ["Anuel AA & Travis Barker", "Anuel AA", "Luis Miguel", "José José", "Juan Gabriel"],
        ["primera canción del artista", "otra distinta sin relación", cover, cover, "nada que ver con el resto"])
    assert grupos[0] == grupos[1]
    assert grupos[2] == grupos[3]
    assert len(set(grupos)) == 3


def test_particion_sin_fuga(muestra: tuple) -> None:
    """Ningún grupo aparece en dos lados, ni en la prueba ni en los pliegues."""
    _, y, grupos = muestra
    prueba = particion.separar_prueba(y, grupos)
    assert 0 < prueba.sum() < len(y)
    assert not set(grupos[prueba]) & set(grupos[~prueba])
    y_e, grupos_e = y[~prueba], grupos[~prueba]
    for ajuste, validacion in particion.pliegues_validacion(y_e, grupos_e):
        assert not set(grupos_e[ajuste]) & set(grupos_e[validacion])


def test_vocabulario_solo_de_entrenamiento() -> None:
    """Una palabra que solo está en validación no entra al vocabulario del modelo."""
    modelo = clasificacion.modelos_candidatos()["regresión logística"][0][1]
    modelo.fit(np.array(["amor cielo", "amor cielo", "amor cielo", "amor noche"], dtype=object), [0, 1, 0, 1])
    assert "secreta" not in modelo[0].vocabulary_
    assert "amor" in modelo[0].vocabulary_


def test_reproducible_con_semilla(muestra: tuple) -> None:
    """Dos corridas dan la misma partición y las mismas probabilidades."""
    x, y, grupos = muestra
    assert (particion.separar_prueba(y, grupos) == particion.separar_prueba(y, grupos)).all()
    pliegues = particion.pliegues_validacion(y, grupos)
    for nombre in ("regresión logística", "árbol CART", "bosque aleatorio"):
        modelo = clasificacion.modelos_candidatos()[nombre][0][1]
        _, primera = clasificacion.validar(modelo, x, y, pliegues)
        _, segunda = clasificacion.validar(modelo, x, y, pliegues)
        np.testing.assert_allclose(primera, segunda)


def test_rangos_del_clasificador(muestra: tuple) -> None:
    """Probabilidades, métricas y umbral quedan entre 0 y 1."""
    x, y, grupos = muestra
    modelo = clasificacion.modelos_candidatos()["regresión logística"][0][1]
    metricas, probabilidad = clasificacion.validar(modelo, x, y, particion.pliegues_validacion(y, grupos))
    assert ((probabilidad >= 0) & (probabilidad <= 1)).all()
    assert all(0 <= v <= 1 for m in metricas for v in m.values())
    assert 0 < clasificacion.elegir_umbral(clasificacion.tabla_umbrales(y, probabilidad)) < 1


def test_indice_calibrado(muestra: tuple) -> None:
    """El promedio de probabilidades calibradas estima la proporción real con menos de 5 puntos de error."""
    x, y, grupos = muestra
    modelo = clasificacion.modelos_candidatos()["regresión logística"][0][1]
    probabilidad = clasificacion.probabilidad_calibrada(modelo, x, y, grupos, particion.pliegues_validacion(y, grupos))
    assert abs(probabilidad.mean() - y.mean()) < 0.05


def test_umbral_sube_con_el_costo_del_falso_positivo(monkeypatch: pytest.MonkeyPatch, muestra: tuple) -> None:
    """Si señalar sin razón cuesta más, el umbral elegido no baja."""
    x, y, grupos = muestra
    modelo = clasificacion.modelos_candidatos()["regresión logística"][0][1]
    _, probabilidad = clasificacion.validar(modelo, x, y, particion.pliegues_validacion(y, grupos))
    umbrales = []
    for costo in (1, 2, 5):
        monkeypatch.setitem(clasificacion.CLASIFICACION, "costo_falso_positivo", costo)
        umbrales.append(clasificacion.elegir_umbral(clasificacion.tabla_umbrales(y, probabilidad)))
    assert umbrales == sorted(umbrales)


def test_combinacion_sin_fuga(muestra: tuple) -> None:
    """La combinación de un pliegue no cambia si se alteran las etiquetas de ese pliegue."""
    _, y, grupos = muestra
    pliegues = particion.pliegues_validacion(y, grupos)
    azar = np.random.default_rng(0)
    bases = [azar.uniform(0.01, 0.99, len(y)) for _ in range(2)]
    original = alternativa_texto.apilar(bases, y, pliegues)
    _, validacion = pliegues[0]
    alterada = y.copy()
    alterada[validacion] = 1 - alterada[validacion]
    np.testing.assert_allclose(alternativa_texto.apilar(bases, alterada, pliegues)[validacion], original[validacion])
    assert ((original > 0) & (original < 1)).all()


def test_tipo_solo_en_misoginas() -> None:
    """Toda canción misógina tiene un tipo y ninguna otra lo tiene."""
    letras = pl.read_csv(corpus.RUTA_MUESTRA_LETRAS)
    assert set(letras.filter(pl.col("misogina"))["tipo"]) <= set(tipo.TIPOS)
    assert set(letras.filter(~pl.col("misogina"))["tipo"]) == {corpus.NO_RELACIONADA}


def test_modelo_de_tipo(muestra: tuple) -> None:
    """El modelo de tipo da una probabilidad por tipo a cada canción, y suman 1."""
    x, y, grupos = muestra
    tipos = pl.read_csv(corpus.RUTA_MUESTRA_LETRAS)["tipo"].to_numpy()
    pliegues = particion.pliegues_validacion(y, grupos)
    modelo = tipo.modelos_tipo()["regresión logística"][0][1]
    metricas, probabilidad = tipo.validar_tipo(modelo, x, tipos, y, pliegues)
    assert probabilidad.shape == (len(y), len(tipo.TIPOS))
    np.testing.assert_allclose(probabilidad.sum(axis=1), 1)
    np.testing.assert_allclose(tipo.calibrar_tipo(probabilidad, tipos, y, pliegues).sum(axis=1), 1)
    assert all(0 <= m["f1_macro"] <= 1 for m in metricas)


def test_indice_por_tipo_suma_el_de_misoginia() -> None:
    """Sumar los tres tipos da el índice de misoginia de cada grupo."""
    azar = np.random.default_rng(0)
    misogina = azar.uniform(size=200)
    probabilidad = azar.dirichlet(np.ones(len(tipo.TIPOS)), size=200)
    tipos = azar.choice(["S", "V", "H", "NR"], size=200)
    tabla = tipo.tabla_indice_tipo(misogina, probabilidad, tipos, np.array(["pop"] * 100 + ["rock"] * 100))
    for grupo, parte in tabla.group_by("grupo"):
        dentro = slice(None) if grupo[0] == "total" else slice(0, 100) if grupo[0] == "pop" else slice(100, 200)
        assert parte["estimado"].sum() == pytest.approx(misogina[dentro].mean())


def test_muestra_sin_letras() -> None:
    """La muestra del repositorio solo trae huellas en orden alfabético."""
    muestra = pl.read_csv(corpus.RUTA_MUESTRA_LETRAS)
    assert set(muestra.columns) == {"id", "misogina", "grupo", "macrogenero", "tipo", "letra"}
    for texto in muestra["letra"]:
        palabras = texto.split(" ")
        assert palabras == sorted(palabras)
        assert all(len(p) == corpus.LARGO_HUELLA + 1 and p.startswith("h") for p in palabras)


def test_reglas_validas(transacciones: pl.DataFrame) -> None:
    """Las reglas respetan los umbrales, y soporte, confianza y lift son coherentes."""
    matriz = reglas.matriz_de_items(transacciones)
    utiles = reglas.filtrar(reglas.minar(matriz, REGLAS["soporte_minimo"], REGLAS["confianza_minima"]))
    assert utiles.height >= 10
    assert utiles["soporte"].is_between(REGLAS["soporte_minimo"], 1).all()
    assert utiles["confianza"].is_between(REGLAS["confianza_minima"], 1).all()
    assert (utiles["lift"] > 1).all()
    for regla in utiles.to_dicts():
        cumplen = matriz[regla["antecedente"].split(" + ")].all(axis=1)
        assert regla["confianza"] == pytest.approx(matriz.loc[cumplen, regla["consecuente"]].mean())


def test_transacciones_unicas(transacciones: pl.DataFrame) -> None:
    """Cada canción es una sola transacción."""
    assert transacciones["track_id"].is_unique().all()


@pytest.mark.parametrize("tabla", GRANO_DW)
def test_grano_unico_en_el_dw(tabla: str) -> None:
    """Ninguna tabla del esquema estrella repite su grano."""
    ruta = RUTA_ESTRELLA / f"{tabla}.parquet"
    if not ruta.exists():
        pytest.skip("requiere la etapa estrella; en un clon limpio la cubre test_grano_unico_del_hecho_de_consumo")
    assert not pl.read_parquet(ruta, columns=GRANO_DW[tabla]).is_duplicated().any()


def dw_de_ejemplo(pesos_repetidos: bool = False) -> dict[str, pl.DataFrame]:
    """Arma con datos hechos a mano las entradas del hecho de consumo: 3 canciones, 2 meses y 32 entidades."""
    entidades = pl.DataFrame({"entidad_key": range(1, 33), "cve_ent": range(1, 33)})
    canciones = pl.DataFrame({"cancion_key": [1, 2, 3], "spotify_id": ["a", "b", "c"],
                              "artista_principal": ["X", "X", "Y"], "es_misogina": [True, False, None],
                              "categoria_misoginia": ["sexualización", None, None]})
    tipos = pl.DataFrame({"tipo_violencia_key": [-1, 7], "origen": ["no aplica", "clasificador"],
                          "categoria_origen": [None, "sexualización"]})
    contexto = pl.DataFrame({"contexto_key": range(1, 33), "cve_ent": range(1, 33), "anio": [2020] * 32,
                             "es_nacional": [False] * 32})
    consumo = pl.DataFrame({"track_id": ["a", "a", "b", "c"], "fecha": [date(2020, 1, 1), date(2020, 2, 1)] * 2,
                            "streams": [100.0, 50.0, 30.0, 20.0], "semanas_en_chart": [4, 3, 2, 1],
                            "mejor_posicion": [1, 5, 9, 200]})
    pesos = pl.DataFrame({"artista": ["X"] * 32 + ["Y"] * 32, "anio": [2020] * 64, "cve_ent": list(range(1, 33)) * 2,
                          "origen_peso": ["trends_artista"] * 64, "interes_busqueda": [50] * 64,
                          "peso": [1 / 32] * 64})
    if pesos_repetidos:
        pesos = pl.concat([pesos, pesos.head(1)])
    return {"entidades": entidades, "canciones": canciones, "tipos": tipos, "contexto": contexto,
            "slv_charts_mes": consumo, "slv_pesos_trends": pesos}


def test_grano_unico_del_hecho_de_consumo(monkeypatch: pytest.MonkeyPatch) -> None:
    """El reparto entre entidades deja una fila por canción, entidad y mes y conserva los streams."""
    datos = dw_de_ejemplo()
    monkeypatch.setattr(estrella, "leer_silver", lambda tabla: datos[tabla])
    hechos = estrella.fact_consumo_musical(datos["canciones"], datos["tipos"], datos["entidades"], datos["contexto"])
    assert not hechos.select(GRANO_DW["fact_consumo_musical"]).is_duplicated().any()
    assert hechos.height == 4 * 32
    assert hechos["streams_estimados"].sum() == pytest.approx(200.0)
    assert set(hechos.filter(pl.col("cancion_key") == 1)["tipo_violencia_key"]) == {7}
    assert set(hechos.filter(pl.col("cancion_key") != 1)["tipo_violencia_key"]) == {estrella.NO_APLICA}


def test_pesos_repetidos_rompen_el_grano(monkeypatch: pytest.MonkeyPatch) -> None:
    """Si un artista tuviera dos pesos para la misma entidad y año, el pipeline se detiene."""
    datos = dw_de_ejemplo(pesos_repetidos=True)
    monkeypatch.setattr(estrella, "leer_silver", lambda tabla: datos[tabla])
    with pytest.raises(AssertionError):
        estrella.fact_consumo_musical(datos["canciones"], datos["tipos"], datos["entidades"], datos["contexto"])


def test_prueba_se_evalua_una_vez(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Si ya hay métricas de prueba, no se vuelve a evaluar."""
    (tmp_path / "metrics_prueba.json").write_text(json.dumps({}), encoding="utf-8")
    monkeypatch.setattr(clasificacion, "RUTA_RESULTADOS_E3", tmp_path)
    with pytest.raises(RuntimeError, match="una sola vez"):
        clasificacion.evaluar_prueba()


def test_idioma_de_la_letra():
    """Las letras se separan en español e inglés por sus palabras vacías."""
    assert chart.idioma("que la noche es para ti y para mí cuando todo se acaba") == chart.ESPANOL
    assert chart.idioma("you know that I like it when you call my name") == chart.INGLES
    assert chart.idioma(None) is None


def test_indice_del_chart_ponderado_por_streams():
    """El índice pondera por streams y deja fuera de él a las canciones sin clasificar."""
    consumo = pl.DataFrame({
        "anio": [2020, 2020, 2020], "track_id": ["a", "b", "c"], "streams": [300.0, 100.0, 600.0],
        "p_misogina": [1.0, 0.0, None], "p_S": [0.5, 0.0, None], "p_V": [0.3, 0.0, None], "p_H": [0.2, 0.0, None],
        "p_sin_estilo": [0.5, 0.0, None], "vista_al_entrenar": [True, False, None],
    })
    fila = chart.indice_ponderado(consumo, ["anio"]).row(0, named=True)
    assert fila["cobertura"] == pytest.approx(0.4)
    assert fila["indice"] == pytest.approx(0.75)
    assert fila["indice_S"] + fila["indice_V"] + fila["indice_H"] == pytest.approx(fila["indice"])
    assert fila["indice_sin_estilo"] == pytest.approx(0.375)
    assert fila["vistas_al_entrenar"] == pytest.approx(0.75)


def test_doble_centrado_quita_entidad_y_anio():
    """Tras quitar el promedio de entidad y de año, un panel aditivo queda en cero."""
    panel = pl.DataFrame({"cve_ent": [1, 1, 2, 2], "anio": [2020, 2021, 2020, 2021],
                          "x": [1.0, 3.0, 11.0, 13.0]})
    centrado = correlacion.quitar_efectos(panel, ["x"])
    assert np.allclose(centrado["x"].to_numpy(), 0)


def test_correlacion_ignora_faltantes():
    """La correlación descarta los pares con algún faltante y reporta cuántos usó."""
    r = correlacion.correlacionar(np.array([1.0, 2.0, 3.0, np.nan]), np.array([2.0, 4.0, 6.0, 1.0]))
    assert r["n"] == 3 and r["spearman"] == pytest.approx(1.0) and r["pearson"] == pytest.approx(1.0)


def test_intervalo_de_wilson():
    """El intervalo de Wilson contiene la proporción y queda dentro de [0, 1]."""
    inferior, superior = etiquetado.wilson(8, 10)
    assert 0 <= inferior < 0.8 < superior <= 1
    assert all(np.isnan(etiquetado.wilson(0, 0)))


def test_muestra_estratificada_y_compartida():
    """Cada estrato aporta las mismas canciones y las compartidas salen de todos."""
    canciones = pl.DataFrame({
        "track_id": [f"t{i}" for i in range(80)], "titulo": ["x"] * 80, "artista": ["y"] * 80,
        "anio": [2016] * 40 + [2024] * 40, "periodo": ["a"] * 40 + ["b"] * 40,
        "grupo": (["g1"] * 20 + ["g2"] * 20) * 2, "macrogenero": ["m"] * 80,
    })
    muestra = etiquetado.elegir(canciones)
    por_estrato = etiquetado.ETIQUETADO["canciones_por_estrato"]
    assert muestra.group_by("periodo", "grupo").len()["len"].to_list() == [por_estrato] * 4
    compartidas = muestra.filter(pl.col("asignada_a") == etiquetado.COMPARTIDA)
    assert compartidas.group_by("periodo", "grupo").len().height == 4
    assert muestra["track_id"].n_unique() == muestra.height
