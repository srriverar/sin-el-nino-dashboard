#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 SIN · EL NIÑO ENERGY DASHBOARD  —  Generación, hidrología, capacidad,
 emisiones, margen y costo marginal del Sistema Interconectado Colombiano (SIN)
================================================================================

Aplicación Streamlit AUTOCONTENIDA que ejecuta, en vivo y desde cero, todo el
pipeline de análisis del notebook `01_ETL_exploracion_v1.ipynb` (v1 → v4):

    v1  ETL + catálogos maestros + EDA por tecnología ................ [Manuel Fajardo]
    v2  Balance, precio, hidrología y contexto operativo ............. [Manuel Fajardo]
    v3  Capacidad, factor de planta, emisiones y Fenómeno del Niño ... [Sergio Rivera]
    v4  Indisponibilidad, margen disponible, costo marginal y ENSO económico [Sergio Rivera]

Qué hace la app en cada arranque
--------------------------------
 1. Lee de la API pública de XM (servapibi.xm.com.co) la VENTANA MÁS RECIENTE
    CERRADA (último mes, D-1) y descarga por bloques ≤ 31 días con reintentos.
 2. Transforma el formato ancho de XM (Values_Hour01…Hour24) a modelo
    dimensional (fact_generacion, dim_plantas, gen_enriquecida, resumen_diario).
 3. Calcula los indicadores de v2/v3/v4: matriz por tecnología, perfil horario,
    concentración por agente, capacidad efectiva neta (CEN), factor de planta,
    emisiones/intensidad de CO₂, indisponibilidad, margen y costo marginal.
 4. Construye el análisis ENSO: ONI (NOAA CPC) + aportes/embalses/precio desde
    2015 y margen/costo desde 2016, detección de eventos Niño/Niña, correlaciones
    rezagadas, climatología por fase y tabla de impacto por evento.
 5. Renderiza cada figura con una LEYENDA que dice qué decisión o conclusión se
    puede tomar, priorizando las que afectan el FENÓMENO DEL NIÑO.

Fuentes y licencia de los datos
-------------------------------
· XM S.A. E.S.P. — API pública de Bienda: https://servapibi.xm.com.co
  (wrapper de referencia: https://github.com/EquipoAnaliticaXM/API_XM)
· NOAA Climate Prediction Center — ONI: https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt

Créditos
--------
Manuel Fernando Fajardo Rodríguez — Senior Electrical Engineer · Power Systems ·
Data Science — Experiencia en estudios de sistemas de potencia; automatización y
análisis de datos para el sector eléctrico; Maestría en Ingeniería Eléctrica,
Universidad Nacional de Colombia.  Autor de las celdas v1 y v2 (Secciones 0–6 y
Anexos), originadas en el repositorio:
    https://github.com/mffajardor/solar-generation-colombia-dash

Prof. Sergio Rivera, PhD, SMIEEE — Universidad Nacional de Colombia (Departamento
de Ingeniería Eléctrica y Electrónica, Facultad de Ingeniería, Bogotá). Profesor
Titular, Director del Departamento, ex-coordinador de la Maestría y el Doctorado
en Ingeniería Eléctrica (2018-2022). Ingeniero Eléctrico UNAL (2001), Especialista
en Sistemas de Distribución (2004), PhD en Ingeniería Eléctrica (Instituto de
Energía Eléctrica, Universidad Nacional de San Juan, 2011), Postdoctoral Associate
en MIT (2013-2014) y Postdoctoral Fellow en Masdar Institute (2014); Fulbright
Scholar en University of Florida. Investigación y docencia en sistemas de potencia,
redes inteligentes, microrredes, optimización, IA aplicada a energía y mercados
eléctricos; +100 publicaciones; ganador de competencias IEEE en optimización de
redes con renovables.  Autor de las celdas v3 y v4 (Secciones 7–12): capacidad,
factor de planta, emisiones, Fenómeno del Niño, indisponibilidad, margen y costo
marginal.

Esta app reproduce esas celdas con código propio, equivalente y ejecutable sin
Jupyter. Los datos derivados se cachean en `data/raw` y `data/reference`.
================================================================================
"""
from __future__ import annotations

import concurrent.futures as _fut
import datetime as dt
import io
import json
import logging
import math
import os
import re
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

warnings.filterwarnings("ignore", category=FutureWarning)


def _compat_ancho() -> None:
    """Hace que `use_container_width=True` siga sirviendo en Streamlit 1.49+ y 2.x.

    Desde 1.49 el parámetro canónico es `width="stretch"` y `use_container_width` está
    deprecado (aviso visible en consola y eliminación anunciada). En vez de reescribir las
    ~23 llamadas del tablero —y romperlas en versiones viejas— se traduce el kwarg aquí:
    si la versión instalada acepta `width`, se usa; si no, se deja el antiguo. Si el nuevo
    fuera rechazado, se reintenta con el viejo. Así el mismo `app.py` corre en 1.32 y en 2.x.
    """
    import functools
    import inspect
    for nombre in ("plotly_chart", "dataframe", "table", "json"):
        original = getattr(st, nombre, None)
        if original is None or getattr(original, "_appmanuel_ancho", False):
            continue
        try:
            acepta_width = "width" in inspect.signature(original).parameters
        except (TypeError, ValueError):
            acepta_width = False
        if not acepta_width:
            continue

        @functools.wraps(original)
        def envuelto(*args, _orig=original, **kwargs):
            if kwargs.pop("use_container_width", None) is not None:
                try:
                    return _orig(*args, width="stretch", **kwargs)
                except TypeError:
                    return _orig(*args, use_container_width=True, **kwargs)
            return _orig(*args, **kwargs)
        envuelto._appmanuel_ancho = True                        # type: ignore[attr-defined]
        setattr(st, nombre, envuelto)


_compat_ancho()
# --- Arranque a prueba de confusiones -------------------------------------
# Si alguien ejecuta `python app.py` (en vez de `streamlit run app.py`) Streamlit
# corre en "bare mode": no hay servidor ni sesión, los widgets no responden y el
# log se inunda de avisos `missing ScriptRunContext` que tapan lo importante.
# Lo detectamos, callamos el ruido y dejamos una instrucción clara.
def _guardia_bare_mode() -> bool:
    """True si estamos en *bare mode* (`python app.py`). Sin efectos bajo `streamlit run`.

    En bare mode se muestra el aviso y el programa termina con código 0, salvo que
    el usuario pida explícitamente seguir con `APPMANUEL_BARE=1` (útil para refrescar
    la carpeta `data/raw` sin abrir navegador).
    """
    try:
        from streamlit.runtime import exists as _runtime_exists
        if _runtime_exists():
            return False
    except Exception:                                     # noqa: BLE001 (Streamlit < 1.30)
        return False
    # El registro de niveles de Streamlit es propio: los loggers creados después
    # heredan el nivel global, así que hay que bajar el nivel global (no solo uno).
    try:
        from streamlit.logger import set_log_level as _nivel_global
        _nivel_global("error")
    except Exception:                                     # noqa: BLE001 (Streamlit viejo)
        logging.getLogger("streamlit").setLevel(logging.ERROR)
    print("\n" + "=" * 74)
    print("  Se ejecuto `python app.py`: Streamlit esta en modo sin servidor.")
    print("  Ese modo NO levanta la interfaz (de ahi los 'missing ScriptRunContext').")
    print("")
    print("  Comando correcto, dentro de C:\\AppManuel y con el .venv activado:")
    print("")
    print("      streamlit run app.py")
    print("")
    print("  y abre http://localhost:8501 en el navegador.")
    print("  (Alternativa: doble clic en Iniciar_Dashboard.bat)")
    print("=" * 74 + "\n")
    opt_out = os.environ.get("APPMANUEL_BARE", "").strip().lower()
    if opt_out not in ("1", "true", "si", "yes"):
        print("  Se detuvo aquí a propósito: en modo sin servidor los widgets no responden y")
        print("  la consola se llenaría de ~900 avisos 'missing ScriptRunContext'.")
        print("")
        print("  Para usar este mismo archivo como REFRESCO DE DATOS sin interfaz:")
        print("")
        print("      set APPMANUEL_BARE=1 && python app.py")
        print("")
        raise SystemExit(0)
    print("  APPMANUEL_BARE=1 -> continuando en modo sin servidor (solo refresca datos).\n")
    return True


# Solo cuando el archivo ES el programa principal: `tools/*.py` y las pruebas importan
# `app.py` como librería (ahí no hay runtime y el aviso sería un falso positivo).
_en_bare_mode = _guardia_bare_mode() if __name__ == "__main__" else False



# ==============================================================================
# 0 · CONFIGURACIÓN, RUTAS Y CATÁLOGO DE MÉTRICAS
# ==============================================================================
APP_NOMBRE = "SIN · El Niño Energy Dashboard"
APP_VERSION = "v4.1-app (Streamlit)"
API_BASE = "https://servapibi.xm.com.co"
URL_ONI = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
URL_ONI_ALT = "https://psl.noaa.gov/data/correlation/oni.data"
REPO_V1_V2 = "https://github.com/mffajardor/solar-generation-colombia-dash"
PERIODO_MAX_API = 31          # límite duro de la API por petición
UMBRAL_NINO = 0.5            # °C ONI
UMBRAL_NINA = -0.5
UMBRAL_EMBALSES_ALERTA = 60  # % volumen útil
UMBRAL_EMBALSES_CRITICO = 40
HORAS_PICO = (17, 22)        # convención XM: H01 = 00:00-01:00
HORAS_VALLE = (0 + 1, 6)
DIAS_VENTANA_POR_DEFECTO = 30
CATALOGO_MAX_ANTIGUEDAD = 14  # días antes de refrescar dim_* maestros


def _detectar_base_dir() -> Path:
    r"""Carpeta de trabajo: la del `app.py` (C:\AppManuel en local, raíz del repo en la nube).

    Se puede forzar con las variables de entorno APP_MANUEL_HOME / APP_MANUEL_DIR
    (útil si `app.py` queda dentro de una subcarpeta como `src\`).
    """
    env = os.environ.get("APP_MANUEL_HOME") or os.environ.get("APP_MANUEL_DIR")
    candidatos: list[Path] = []
    if env:
        candidatos.append(Path(env))
    aqui = Path(__file__).resolve().parent
    candidatos.append(aqui)
    try:
        if Path.cwd() not in candidatos:
            candidatos.append(Path.cwd())
    except OSError:
        pass
    for c in candidatos:
        try:
            if (c / "data").exists() or (c / "src").exists() or (c / "certs").exists():
                return c
        except OSError:
            continue
    return aqui


BASE_DIR = _detectar_base_dir()
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REF_DIR = DATA_DIR / "reference"
CERTS_DIR = BASE_DIR / "certs"
SRC_DIR = BASE_DIR / "src"
FIG_DIR = PROCESSED_DIR / "figuras_app"

for _d in (RAW_DIR, PROCESSED_DIR, REF_DIR, FIG_DIR):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:                       # fs de solo lectura (algún PaaS)
        pass

BUNDLE_SSL = CERTS_DIR / "upme_bundle.pem"


def _activar_bundle_ssl() -> str:
    """Equivalente a las celdas 3-4 del notebook: bundle Sectigo p/ geo.upme.gov.co.

    XM no lo necesita (certificado válido); solo se usa para el módulo opcional de
    geografía UPME. Devuelve la ruta del bundle o una cadena explicativa.
    """
    if BUNDLE_SSL.exists():
        os.environ.setdefault("SSL_CERT_FILE", str(BUNDLE_SSL))
        return str(BUNDLE_SSL)
    return "no encontrado (no hace falta para XM; solo para UPME)"


COLORES_TECNO = {
    "HIDRAULICA": "#1f77b4", "TERMICA": "#7f7f7f", "SOLAR": "#f1c232",
    "EOLICA": "#29c5e4", "COGENERADOR": "#2e8b57", "BAGAZO": "#8bc34a",
    "BIOMASA": "#689f38", "OTRO": "#c200b0",
}
COLORES_METRICA = {
    "generacion": "#1565c0", "demanda": "#d9662d", "precio": "#8c564b",
    "embalses": "#2e7d32", "aportes": "#4caf50", "escasez": "#b71c1c",
    "nino": "#d62728", "nina": "#1f77b4", "neutro": "#9e9e9e",
}
PALETA_RECTYPE = {
    "AUTOG PEQ. ESCALA": "#FFE082", "GEN. DISTRIBUIDA": "#FFC107",
    "AUTOGENERADOR": "#FF8F00", "NORMAL": "#2196F3", "FILO DE AGUA": "#90CAF9",
    "FILO AGUA ESPECIAL": "#42A5F5", "CICLO COMBINADO": "#EF5350",
    "COGENERADOR": "#9E9E9E",
}


def color_tecnologia(tec: Any) -> str:
    return COLORES_TECNO.get(str(tec).upper().strip(), COLORES_TECNO["OTRO"])


@dataclass(frozen=True)
class Metrica:
    """Entrada del catálogo de métricas XM (equivalente a METRICAS_API* del nb)."""
    nombre: str
    metric_id: str
    entity: str
    tipo: str                       # 'hourly' | 'daily' | 'list'
    prefijo: str
    unidad: str
    desc: str
    peso: int = 0                   # 1 = tardo (DispoCome/Combustible/CO2Eq)
    retraso_meses: int = 0          # rezago esperado de publicación
    clave_entidades: str = ""       # forzado (list → ListEntities)

    @property
    def endpoint(self) -> str:
        if self.tipo == "list":
            return "Lists"
        return "hourly" if self.tipo == "hourly" else "daily"

    @property
    def clave(self) -> str:
        if self.clave_entidades:
            return self.clave_entidades
        return {"hourly": "HourlyEntities", "daily": "DailyEntities",
                "list": "ListEntities"}[self.tipo]


# ---------------------------- colores y convenciones -------------------------
ROJO = "#c62828"; AZUL = "#1f77b4"; CELESTE = "#4fc3f7"; VERDE = "#2e7d32"
AMBAR = "#f9a825"; NARANJA = "#ef6c00"; GRIS = "#616161"; AZUL_SUAVE = "#90caf9"
MARGEN = dict(l=46, r=18, t=44, b=40)

TECNOLOGIAS_ORDEN = ["HIDRAULICA", "TERMICA", "SOLAR", "EOLICA", "COGENERADOR", "BAGAZO",
                     "BIOMASA", "GAS", "CARBON", "TÉRMICA", "SIN CATALOGAR"]
TECNOLOGIAS_DIAGNOSTICO = ["SOLAR", "EOLICA", "BIOMASA", "BAGAZO", "COGENERADOR", "OTRO"]
TERMICA_KEYS = ("TERMICA", "TÉRMICA", "CARBON", "GAS", "ACOPLADA", "TURBINAGAS", "DIesel")
RENOVABLES_TECH = {"SOLAR", "EOLICA", "BIOMASA", "BAGAZO", "GEOTERMICA", "MAREOMOTRIZ"}
COLOR_TECNOLOGIAS = {
    "HIDRAULICA": "#1f77b4", "HIDROELÉCTRICA": "#1f77b4", "HIDROLOGICA": "#1565c0",
    "TERMICA": "#8d6e63", "TÉRMICA": "#8d6e63", "TERMOELECTRICA": "#795548",
    "CARBON": "#5d4037", "GAS": "#ef6c00", "SOLAR": "#f9a825", "EOLICA": "#26a69a",
    "COGENERADOR": "#2e7d32", "BAGAZO": "#7cb342", "BIOMASA": "#558b2f",
    "GEOTERMICA": "#ad1457", "OTRO": "#9e9e9e", "SIN CATALOGAR": "#bdbdbd",
}
COLORES_FASE = {"El Niño": ROJO, "La Niña": "#1565c0", "Neutral": "#9e9e9e", "Sin ONI": "#e0e0e0"}
ORDEN_FASE = ("La Niña", "Neutral", "El Niño")
LAGS_MES = list(range(0, 13))

# --- rutas de referencia (semillas versionadas en el repo) -------------------
ONI_SEED = REF_DIR / "oni_noaa.csv"
NINO34_URL = "https://www.cpc.ncep.noaa.gov/data/indices/ersst5.nino.mth.91-20.ascii"
NINO_MENSUAL = REF_DIR / "nino_mensual.csv"
V4_MENSUAL = REF_DIR / "v4_mensual.csv"
MODELO_DIR = PROCESSED_DIR
VENTANA_POR_DEFECTO = DIAS_VENTANA_POR_DEFECTO
CEN_M2_POR_MM = 1e6      # 1 mm sobre 1 km² = 1 000 m³; se usa solo en el índice notebook

# --- créditos (aparecen en el pie de página del tablero) --------------------
AUTOR_APP = [{
    "nombre": "Manuel Fernando Fajardo Rodríguez",
    "cargo": "Senior Electrical Engineer · Power Systems · Data Science",
    "perfil": "Automatización y analítica de datos para el sector eléctrico colombiano; autor de "
              "las celdas v1 y v2 (Secciones 0-6 y Anexos) del notebook que esta app ejecuta.",
    "contacto": f"Repositorio de origen (v1-v2): {REPO_V1_V2}",
    "nota": "Maestría en Ingeniería Eléctrica, Universidad Nacional de Colombia.",
}]
AUTOR_V3 = [{
    "nombre": "Prof. Sergio Rivera, PhD, SMIEEE — Universidad Nacional de Colombia",
    "cargo": "Profesor Titular · Depto. de Ingeniería Eléctrica y Electrónica (ex-Director)",
    "perfil": "Ing. Eléctrico UNAL (2001), Especialista en Sistemas de Distribución (2004), PhD en "
              "Ingeniería Eléctrica (Instituto de Energía Eléctrica, UNSJ, 2011); Postdoc Associate "
              "en MIT (2013-14), Postdoctoral Fellow en Masdar Institute (2014), Fulbright Visiting "
              "Scholar en University of Florida y Gambrinus Fellow en TU Dortmund (2019). Líneas: "
              "confiabilidad de sistemas de potencia, redes inteligentes, microrredes, ERNC, "
              "optimización heurística y aprendizaje automático; +100 publicaciones.",
    "contacto": "srriverar@unal.edu.co · ORCID 0000-0002-2995-1147",
    "nota": "Autor de las celdas v3 y v4 (Secciones 7-12): CEN, factor de planta, emisiones, "
            "fenómeno El Niño/La Niña, indisponibilidad, margen y costo marginal.",
}]

#: repositorio donde vive el notebook original (v1-v4, 212 celdas) y esta app
REPO_NOTEBOOK = "https://github.com/srriverar/sin-el-nino-dashboard"
NOTA_REPO = (
    f"El código de las versiones **v1 a v4** (el notebook `01_ETL_exploracion_v1.ipynb`, 212 celdas, y "
    f"su port a esta app) se puede revisar en [{REPO_NOTEBOOK.replace('https://', '')}]({REPO_NOTEBOOK})."
)
FUENTE = ("Información operativa **pública de XM S.A. E.S.P.** (API Bienda, https://servapibi.xm.com.co) "
          "**y datos climáticos de NOAA/CPC** (ONI y anomalías Niño-3.4 / Niño1+2, "
          "cpc.ncep.noaa.gov/data/indices); aviso ENSO citado: CPC 13-ago-2026 e IRI 19-ago-2026. "
          "Las consultas a XM usan los mismos `metric_id` que expone la librería oficial "
          "`pydataxm.pydatasimem`")
NOTA_METODOLOGICA = (
    "Prototipo académico independiente: **no es una herramienta oficial de XM** ni sustituye las "
    "cifras del CNO/ASM ni la publicación oficial del operador. Esta app no importa "
    "`pydataxm.pydatasimem`: llama directamente a los mismos endpoints REST que esa librería envuelve "
    "(`ListadoRecursos`, `Gene`, `DemaReal`, `PrecBolsNaci`, `PorcVoluUtilDiar`, `CostMargDesp`, "
    "`EmisionesCO2`, …), de modo que cualquier cifra es reproducible con `pydataxm`. Los indicadores del "
    "mercado salen de consultas en vivo a la API de XM y del cálculo local con las mismas fórmulas del "
    "notebook; el análisis ENSO combina el índice ONI oficial de NOAA/CPC con las semillas mensuales de "
    "`data/reference`. Los meses sin ONI publicado heredan la última fase oficial y se marcan como "
    "‘provisional’.")


def fuente_nota() -> str:
    return f"{FUENTE}. {NOTA_METODOLOGICA}"


def _cert_envio():
    """Ruta del bundle CA local (upme_bundle.pem) si existe; si no, el store del sistema."""
    if CERTS_DIR.exists():
        for candidato in sorted(CERTS_DIR.glob("*bundle*.pem")):
            return str(candidato)
    return True


# --- v1/v2 (Manuel Fajardo) --------------------------------------------------
METRICAS_V2: dict[str, Metrica] = {
    "Gene_Sistema": Metrica("Gene_Sistema", "Gene", "Recurso", "hourly", "Gene_Sistema", "kWh/h",
                            "Generación real por recurso; el tablero la agrega a nivel sistema y "
                            "por tecnología (dim_plantas)"),
    "Gene_Recurso": Metrica("Gene_Recurso", "Gene", "Recurso", "hourly", "Gene_Recurso", "kWh/h",
                            "Detalle por planta (para factor de planta y concentración de mercado)"),
    "DemaReal_Sistema": Metrica("DemaReal_Sistema", "DemaReal", "Sistema", "hourly", "DemaReal_Sistema",
                                "kWh/h", "Demanda real horaria del SIN (kWh por hora → MW)"),
    "PrecBolsNaci_Sistema": Metrica("PrecBolsNaci_Sistema", "PrecBolsNaci", "Sistema", "hourly",
                                    "PrecBolsNaci_Sistema", "COP/kWh", "Precio de bolsa nacional (horas)"),
    "PPPrecBolsNaci_Sistema": Metrica("PPPrecBolsNaci_Sistema", "PPPrecBolsNaci", "Sistema", "daily",
                                      "PPPrecBolsNaci_Sistema", "COP/kWh", "Precio de bolsa ponderado diario"),
    "PorcVoluUtilDiar_Sistema": Metrica("PorcVoluUtilDiar_Sistema", "PorcVoluUtilDiar", "Sistema",
                                        "daily", "PorcVoluUtilDiar", "%", "Volumen útil de embalses"),
    "PorcApor_Sistema": Metrica("PorcApor_Sistema", "PorcApor", "Sistema", "daily", "PorcApor_Sistema", "%",
                                "Aportes hídricos como % de la media histórica"),
    "AporEner_Sistema": Metrica("AporEner_Sistema", "AporEner", "Sistema", "daily", "AporEner_Sistema", "kWh",
                                "Aportes de energía hídrica (kWh/día)"),
    "PrecEsca_Sistema": Metrica("PrecEsca_Sistema", "PrecEsca", "Sistema", "daily", "PrecEsca_Sistema",
                                "COP/kWh", "Precio de escasez (señal de emergencia)"),
}
CATALOGOS: dict[str, Metrica] = {
    "ListadoRecursos": Metrica("ListadoRecursos", "ListadoRecursos", "Sistema", "list",
                               "dim_plantas", "—", "Catálogo de recursos/plantas del SIN",
                               clave_entidades="ListEntities"),
    "ListadoAgentes": Metrica("ListadoAgentes", "ListadoAgentes", "Sistema", "list",
                              "dim_agentes", "—", "Agentes del Mercado de Energía Mayorista",
                              clave_entidades="ListEntities"),
    "ListadoRios": Metrica("ListadoRios", "ListadoRios", "Sistema", "list",
                           "dim_rios", "—", "Ríos / cuencas del SIN", clave_entidades="ListEntities"),
}
# --- v3 (Sergio Rivera) ------------------------------------------------------
METRICAS_V3: dict[str, Metrica] = {
    "CapEfecNeta_Recurso": Metrica("CapEfecNeta_Recurso", "CapEfecNeta", "Recurso", "daily",
                                   "CapEfecNeta_Recurso", "kW", "Capacidad Efectiva Neta por recurso (CEN)",
                                   peso=1),
    "DemaMaxPot_Sistema": Metrica("DemaMaxPot_Sistema", "DemaMaxPot", "Sistema", "daily",
                                  "DemaMaxPot_Sistema", "kW", "Demanda máxima de potencia programada",
                                  retraso_meses=2),
    "DispoCome_Recurso": Metrica("DispoCome_Recurso", "DispoCome", "Recurso", "hourly",
                                 "DispoCome_Recurso", "kW",
                                 "Disponibilidad comercial por recurso (todas las plantas × 24 h)", peso=1),
    "EmisionesCO2_RecursoComb": Metrica("EmisionesCO2_RecursoComb", "EmisionesCO2", "RecursoComb",
                                        "hourly", "EmisionesCO2_RecursoComb", "tCO2",
                                        "Emisiones de CO2 por recurso y combustible", peso=1),
    "EmisionesCO2Eq_Recurso": Metrica("EmisionesCO2Eq_Recurso", "EmisionesCO2Eq", "Recurso", "hourly",
                                      "EmisionesCO2Eq_Recurso", "tCO2eq", "CO2 equivalente por recurso", peso=1),
    "ConsCombustibleMBTU_Recurso": Metrica("ConsCombustibleMBTU_Recurso", "ConsCombustibleMBTU",
                                           "Recurso", "hourly", "ConsCombustibleMBTU_Recurso", "MBTU",
                                           "Consumo de combustible por recurso (Values.Name = combustible, "
                                           "Values.code = planta)", peso=1),
    "factorEmisionCO2e_Sistema": Metrica("factorEmisionCO2e_Sistema", "factorEmisionCO2e", "Sistema",
                                         "hourly", "factorEmisionCO2e", "gCO2e/kWh",
                                         "Factor de emisión del margen de operación del SIN", peso=1),
}
# Series mensuales ligeras del bloque ENSO: nombre clave → prefijo del CSV en cache/data\raw.
# (En el notebook se llamaban METRICAS_NINO_V3; aquí basta con el prefijo porque la agregación
#  mensual se hace sobre los CSV ya bajados por el pipeline principal.)
PREFIJOS_NINO: dict[str, str] = {"aportes": "PorcApor_Sistema",
                                 "embalses": "PorcVoluUtilDiar_Sistema",
                                 "precio": "PPPrecBolsNaci_Sistema"}
# alias privado, usado por funciones internas del módulo
_PREFIJOS_NINO = PREFIJOS_NINO
METRICAS_NINO: dict[str, Metrica] = {
    "aportes_pct": METRICAS_V2["PorcApor_Sistema"],
    "embalses_pct": METRICAS_V2["PorcVoluUtilDiar_Sistema"],
    "precio_pond": METRICAS_V2["PPPrecBolsNaci_Sistema"],
}
# --- v4 (Sergio Rivera) ------------------------------------------------------
METRICAS_V4: dict[str, Metrica] = {
    "CostMargDesp_Sistema": Metrica("CostMargDesp_Sistema", "CostMargDesp", "Sistema", "hourly",
                                    "CostMargDesp_Sistema", "COP/kWh",
                                    "Costo marginal de despacho programado (fija el precio de la hora)"),
}
_log_lock = threading.Lock()
BITACORA: list[dict[str, Any]] = []


def bitacora(msg: str, nivel: str = "info") -> None:
    """Registro de ejecución visible en la UI (tab 'Bitácora')."""
    fila = {"ts": dt.datetime.now().strftime("%H:%M:%S"), "nivel": nivel, "msg": msg}
    with _log_lock:
        BITACORA.append(fila)
    print(f"[{fila['ts']}] {nivel.upper():5s} {msg}")


def historial() -> pd.DataFrame:
    with _log_lock:
        return pd.DataFrame(list(BITACORA))


# ==============================================================================
# 0b · PROGRESO DE CARGA (etapas V1-V4) y caché de figuras
# ==============================================================================
#: etiqueta legible de cada etapa + qué tipo de dato toca (para el panel de carga)
ETAPAS: dict[str, tuple[str, str]] = {
    "V1": ("V1 · Extracción (14-19 consultas en paralelo)",
           "API REST pública de XM `servapibi.xm.com.co` + caché en CSV local `data/raw`"),
    "V2": ("V2 · ETL y normalización",
           "transformación en memoria: wide→long, horas 1-24, unidades (fracción→%), duplicados, NaN"),
    "V3": ("V3 · Cruces, KPIs y linaje",
           "catálogo `ListadoRecursos`/`ListadoAgentes` (CSV locales) × generación por planta + resumen diario"),
    "V4": ("V4 · ENSO (NOAA) y capa v4",
           "CSV público de NOAA/CPC (oni.ascii.txt), semillas `data/reference` y CEN/emisiones de XM"),
    "OK": ("Listo · tablas analíticas compuestas",
           "ctx completo disponible para las 44 figuras de las 9 pestañas"),
}


class Progreso:
    """Bitácora de etapas *thread-safe*: el pipeline corre en un hilo y la UI lo lee."""

    __slots__ = ("_lock", "frac", "etapa", "lineas", "t0", "tf", "ticks", "fin")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.frac = 0.0
        self.etapa = ETAPAS["V1"][0]
        self.lineas: list[tuple[str, str, str]] = []
        self.t0 = time.time()
        self.tf: float | None = None
        self.ticks = 0
        self.fin = False

    def __call__(self, frac: float, txt: str, etapa: str = "") -> None:
        with self._lock:
            try:
                self.frac = max(self.frac, min(1.0, float(frac)))
            except (TypeError, ValueError):
                pass
            if etapa:
                self.etapa = etapa
            self.ticks += 1
            self.lineas.append((dt.datetime.now().strftime("%H:%M:%S"), self.etapa, txt))
            if len(self.lineas) > 80:
                del self.lineas[: len(self.lineas) - 80]

    def cerrar(self) -> None:
        with self._lock:
            self.fin, self.tf, self.frac = True, time.time(), 1.0

    def instantanea(self) -> tuple[float, str, list, float, float | None, int, bool]:
        with self._lock:
            return (self.frac, self.etapa, list(self.lineas), self.t0, self.tf, self.ticks, self.fin)


#: progreso de la carga en curso (lo usa `construir_contexto` si no le pasan uno explícito)
_PROGRESO_ACTIVO: list[Any] = [None]


# --- caché de figuras ---------------------------------------------------------
#: reconstruir 45 figuras Plotly en cada rerun (filtro, toggle, recarga) costaba ~2-4 s;
#: se indexan por (figura, firma de los datos, argumentos) y se reutiliza el objeto.
_FIG_CACHE: dict[tuple, Any] = {}
_FIG_CACHE_FIRMA: list[str] = [""]


def figura_cacheada(clave: str, fn: Any, *args: Any, **kw: Any) -> Any:
    """Ejecuta `fn(*args)` una sola vez por combinación de datos y la guarda en memoria.

    La firma (`ctx["_firma"]`) cambia cuando cambian ventana, métricas activas o modo, así
    que nunca se sirve una figura construida con otros datos. Si `fn` lanza, no se cachea
    el fallo: la próxima interacción lo vuelve a intentar.
    """
    ctx = args[0] if args and isinstance(args[0], dict) else {}
    firma = str(ctx.get("_firma", "")) or "sin-firma"
    if _FIG_CACHE_FIRMA[0] != firma:
        _FIG_CACHE.clear()
        _FIG_CACHE_FIRMA[0] = firma
    try:
        idargs = repr([(a if not isinstance(a, pd.DataFrame) else f"<df {len(a)}>") for a in args[1:]])
        idkw = repr(sorted((k, str(v)) for k, v in kw.items()))
    except Exception:                                             # noqa: BLE001
        idargs = idkw = ""
    k = (clave, firma, idargs, idkw)
    if k in _FIG_CACHE:
        return _FIG_CACHE[k]
    res = fn(*args, **kw)
    if len(_FIG_CACHE) > 160:
        _FIG_CACHE.clear()
    _FIG_CACHE[k] = res
    return res


# ==============================================================================
# 1 · CAPA DE DATOS: cliente XM con caché, reintentos y sonda de rezago
# ==============================================================================
_SESION = threading.local()


def _sesion() -> requests.Session:
    if not hasattr(_SESION, "s"):
        s = requests.Session()
        s.headers.update({"Content-Type": "application/json",
                          "User-Agent": "sin-el-nino-dashboard/1.0 (+streamlit)"})
        a = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=32)
        s.mount("https://", a)
        _SESION.s = s
    return _SESION.s


def _parseos_json(r: requests.Response) -> dict:
    """json() tolerante: XM a veces responde 200 con texto vacío."""
    txt = (r.text or "").strip()
    if not txt:
        return {}
    import json as _json
    try:
        return _json.loads(txt)
    except Exception:
        return {}


def post_xm(endpoint: str, metric_id: str, entity: str, ini: dt.date, fin: dt.date,
            reintentos: int = 4, pausa: float = 1.5, timeout: int = 180):
    """POST crudo a la API de Bienda. Devuelve la lista de 'Items' ([] si no hay datos)."""
    cuerpo = {"MetricId": metric_id, "StartDate": ini.isoformat(),
              "EndDate": fin.isoformat(), "Entity": entity, "Filter": []}
    url = f"{API_BASE}/{endpoint}"
    ultimo = ""
    for intento in range(1, reintentos + 1):
        try:
            r = _sesion().post(url, json=cuerpo, timeout=timeout)
            if r.status_code == 200:
                return _parseos_json(r).get("Items", []) or []
            ultimo = f"HTTP {r.status_code}: {r.text[:120]}"
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(pausa * intento)
                continue
            if "supera el maximo rango" in r.text:            # guardia defensiva
                return []
            break
        except requests.exceptions.RequestException as exc:
            ultimo = f"{type(exc).__name__}: {exc}"[:140]
            time.sleep(pausa * intento)
    raise RuntimeError(f"XM {endpoint} {metric_id}/{entity} {ini}→{fin} falló — {ultimo}")


def items_a_dataframe(items: list, clave: str) -> pd.DataFrame:
    """Items de Bienda → DataFrame ancho (Date + Values_HourXX / Code + Value / atributos)."""
    if not items:
        return pd.DataFrame(columns=["Date"])
    try:                                            # ruta idéntica a la del notebook
        df = pd.json_normalize(items, clave, "Date", sep="_")
        if "Date" not in df.columns and "Date_" in df.columns:
            df = df.rename(columns={"Date_": "Date"})
        return df
    except Exception:                               # plan B manual (tolerante a schemas)
        filas: list[dict] = []
        for it in items:
            fecha = it.get("Date")
            for ent in it.get(clave, []) or []:
                vals = ent.get("Values") if isinstance(ent.get("Values"), dict) else {}
                fila = {"Date": fecha, "Id": ent.get("Id")}
                for k, v in vals.items():
                    fila[f"Values_{k}"] = v
                for k, v in ent.items():
                    if k in ("Values",):
                        continue
                    if isinstance(v, (str, int, float)) or v is None:
                        fila[f"Values_{k}" if k == "Value" else k] = v
                filas.append(fila)
        return pd.DataFrame(filas)


def _nombre_cache(m: Metrica, ini: dt.date, fin: dt.date) -> str:
    return f"{m.prefijo}_{ini:%Y-%m-%d}_{fin:%Y-%m-%d}.csv"


def guardar_cache(df: pd.DataFrame, m: Metrica, ini: dt.date, fin: dt.date):
    try:
        ruta = RAW_DIR / _nombre_cache(m, ini, fin)
        df.to_csv(ruta, index=False)
        return ruta
    except OSError:
        return None


def buscar_cache(m: Metrica, ini: dt.date, fin: dt.date) -> tuple[pd.DataFrame, Path | None]:
    """Caché local exacta o contenedora (reutiliza el archivo que cubra [ini,fin])."""
    if not RAW_DIR.exists():
        return pd.DataFrame(), None
    exacta = RAW_DIR / _nombre_cache(m, ini, fin)
    if exacta.exists():
        try:
            return pd.read_csv(exacta), exacta
        except Exception:
            pass
    mejor: tuple[pd.Timestamp, pd.Timestamp, Path] | None = None
    for ruta in sorted(RAW_DIR.glob(f"{m.prefijo}_*.csv")):
        try:
            bruto = pd.read_csv(ruta, usecols=["Date"])
            fech = pd.to_datetime(bruto["Date"], errors="coerce").dropna()
            if fech.empty:
                continue
            cubre = fech.min().date() <= ini and fech.max().date() >= fin
            if cubre and (mejor is None or fech.max() > mejor[1]):
                mejor = (fech.min(), fech.max(), ruta)
        except Exception:
            continue
    if mejor:
        try:
            df = pd.read_csv(mejor[2])
            return df, mejor[2]
        except Exception:
            pass
    return pd.DataFrame(), None


def _bloques(ini: dt.date, fin: dt.date, max_dias: int = PERIODO_MAX_API):
    out, cur = [], ini
    while cur <= fin:
        nxt = min(cur + dt.timedelta(days=max_dias - 1), fin)
        out.append((cur, nxt))
        cur = nxt + dt.timedelta(days=1)
    return out


def descargar_metrica(m: Metrica, ini: dt.date, fin: dt.date, usar_cache: bool = True,
                       forzar: bool = False, pausa: float = 0.25) -> tuple[pd.DataFrame, str]:
    """Descarga [ini,fin] en bloques ≤31 días con reintentos. Devuelve (df, origen)."""
    if m.tipo == "list":          # los catálogos ignoran el rango: una sola petición
        bloques = [(ini, fin)]
    else:
        bloques = _bloques(ini, fin)
    partes, errores = [], []
    for n, (b_ini, b_fin) in enumerate(bloques, 1):
        for intento in range(3):
            try:
                items = post_xm(m.endpoint, m.metric_id, m.entity, b_ini, b_fin)
                if items:
                    partes.append(items_a_dataframe(items, m.clave))
                break
            except Exception as exc:                      # noqa: BLE001
                if intento == 2:
                    errores.append(f"{b_ini}→{b_fin}: {exc}")
                else:
                    time.sleep(1.2 * (intento + 1))
        if pausa and len(bloques) > 1:
            time.sleep(pausa)
    if not partes:
        if errores:
            bitacora(f"{m.metric_id}: sin datos ({errores[0][:120]})", "warn")
        return pd.DataFrame(columns=["Date"]), "sin datos"
    df = pd.concat(partes, ignore_index=True)
    if "Date" in df.columns:
        df = df.drop_duplicates().sort_values("Date").reset_index(drop=True)
    if usar_cache and not forzar:
        guardar_cache(df, m, ini, fin)
    origen = f"descargado ({len(bloques)} bloque(s))"
    if errores:
        origen += f" · {len(errores)} bloque(s) fallidos"
        bitacora(f"{m.metric_id}: {len(errores)} bloque(s) fallidos", "warn")
    return df, origen


def sondea_metrica(m: Metrica, ini: dt.date, fin: dt.date) -> bool:
    """True si la métrica ya está publicada en [ini,fin] (equivalente a _sondar_metrica)."""
    try:
        return bool(post_xm(m.endpoint, m.metric_id, m.entity, ini, fin, reintentos=2, pausa=0.6))
    except Exception:                                     # noqa: BLE001
        return False


def ventana_efectiva(m: Metrica, ini: dt.date, fin: dt.date,
                     max_meses: int = 14) -> tuple[dt.date, dt.date, str]:
    """Retrocede mes a mes hasta la ventana más reciente CON datos (rezago de XM)."""
    for k in range(max_meses + 1):
        desp = dt.timedelta(days=30 * k)
        i2, f2 = ini - desp, fin - desp
        if f2 < dt.date(2010, 1, 1):
            break
        son_ini = max(i2, f2 - dt.timedelta(days=3))
        if sondea_metrica(m, son_ini, f2):
            return i2, f2, ("ventana original" if k == 0 else f"desplazada {k} mes(es) por rezago")
    return ini, fin, "sin datos en la retro-búsqueda (se intenta igual)"


def descargar_ventana(m: Metrica, ini: dt.date, fin: dt.date, *, modo: str = "auto",
                      forzar: bool = False, sonda: bool = True) -> dict[str, Any]:
    """Unidad de trabajo del pipeline: cachea, respeta rezagos y reporta linaje.

    modo: 'auto' (caché→API), 'api' (fuerza red), 'cache' (solo local), 'offline' (nada).
    """
    res: dict[str, Any] = {"metrica": m.nombre, "metric_id": m.metric_id,
                           "entity": m.entity, "filas": 0, "origen": "—",
                           "inicio": ini, "fin": fin, "nota": "", "ok": False}
    if modo == "offline":
        res["origen"] = "offline"
        res["nota"] = "modo sin conexión: no se carga esta métrica"
        return res

    if modo in ("auto", "cache"):
        df, ruta = buscar_cache(m, ini, fin)
        if not df.empty:
            if m.tipo != "list" and "Date" in df.columns:
                df = filtrar_por_periodo(df, ini, fin)
            if not df.empty:
                res.update(df=df, filas=len(df), origen=f"caché · {ruta.name if ruta else 'local'}",
                           ok=True)
                return res
        if modo == "cache":
            res["origen"] = "sin caché"
            res["nota"] = f"no hay {m.prefijo}_*.csv en data/raw para la ventana pedida"
            return res

    ini_ef, fin_ef, nota = (ini, fin, "ventana original")
    if m.tipo != "list" and sonda:
        ini_ef, fin_ef, nota = ventana_efectiva(m, ini, fin)
    df, origen = descargar_metrica(m, ini_ef, fin_ef, usar_cache=(modo != "offline"), forzar=forzar)
    if df.empty:
        res.update(origen="API sin datos", nota=nota,
                   inicio_efectivo=ini_ef, fin_efectivo=fin_ef)
        return res
    if m.tipo != "list" and "Date" in df.columns:
        recortado = filtrar_por_periodo(df, ini, fin)
        if not recortado.empty:
            df = recortado
        else:
            nota += " · datos solo disponibles hasta " + str(rango_fechas(df)[1] if rango_fechas(df) else "—") \
                     + " (rezago de publicación; la serie se usa tal cual)"
    res.update(df=df, filas=len(df), ok=not df.empty,
               origen=f"API XM · {origen}" if not df.empty else origen,
               nota=nota, inicio_efectivo=ini_ef, fin_efectivo=fin_ef)
    return res


# ==============================================================================
# 2 · ETL: del formato ancho de XM al modelo dimensional (celdas 21-27 · v1/v2)
# ==============================================================================
def columnas_horarias(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if str(c).startswith("Values_Hour")]
    return sorted(cols, key=lambda c: int(re.search(r"(\d+)$", str(c)).group(1)))


def filtrar_por_periodo(df: pd.DataFrame, ini: dt.date, fin: dt.date) -> pd.DataFrame:
    if df is None or df.empty or "Date" not in df.columns:
        return pd.DataFrame()
    f = pd.to_datetime(df["Date"], errors="coerce").dt.date
    return df.loc[f.between(ini, fin)].copy().reset_index(drop=True)


def rango_fechas(df: pd.DataFrame) -> tuple[dt.date, dt.date] | None:
    if df is None or df.empty or "Date" not in df.columns:
        return None
    f = pd.to_datetime(df["Date"], errors="coerce").dropna()
    return None if f.empty else (f.min().date(), f.max().date())


def agregar_timestamp(df: pd.DataFrame, col_fecha: str = "Fecha", col_hora: str = "Hora") -> pd.DataFrame:
    out = df.copy()
    out[col_fecha] = pd.to_datetime(out[col_fecha])
    out["Timestamp"] = out[col_fecha] + pd.to_timedelta(out[col_hora].astype(int) - 1, unit="h")
    return out


def wide_to_long(df_raw: pd.DataFrame, nombre_valor: str, codigo_col: str = "Values_code",
                 codigo_nombre: str = "Codigo", factor: float = 1.0) -> pd.DataFrame:
    """Métrica horaria (Values_Hour01…24) → largo: una fila por fecha×hora×código."""
    if df_raw is None or df_raw.empty or "Date" not in df_raw.columns:
        return pd.DataFrame(columns=["Fecha", "Hora", "Timestamp", codigo_nombre, nombre_valor])
    horas = columnas_horarias(df_raw)
    if not horas:
        return pd.DataFrame(columns=["Fecha", "Hora", "Timestamp", codigo_nombre, nombre_valor])
    col_codigo = next((c for c in (codigo_col, "Values_code", "Values_Code") if c in df_raw.columns), None)
    id_vars = ["Date"] + ([col_codigo] if col_codigo else [])
    largo = df_raw.melt(id_vars=id_vars, value_vars=horas, var_name="_h", value_name=nombre_valor)
    largo["Hora"] = largo["_h"].astype(str).str.extract(r"(\d+)$")[0].astype(int)
    largo = largo.drop(columns="_h").rename(columns={"Date": "Fecha"})
    if col_codigo:
        largo = largo.rename(columns={col_codigo: codigo_nombre})
    else:
        largo[codigo_nombre] = "Sistema"
    largo[codigo_nombre] = largo[codigo_nombre].astype(str).str.strip()
    largo["Fecha"] = pd.to_datetime(largo["Fecha"], errors="coerce").dt.date
    largo[nombre_valor] = pd.to_numeric(largo[nombre_valor], errors="coerce") * factor
    largo = largo.dropna(subset=["Fecha"])
    largo = agregar_timestamp(largo)
    return (largo[["Fecha", "Hora", "Timestamp", codigo_nombre, nombre_valor]]
            .sort_values(["Fecha", "Hora"]).reset_index(drop=True))


def detectar_columna_valor_diaria(df: pd.DataFrame) -> str | None:
    for c in ("Values_Value", "Value", "Values_value", "Value_Value"):
        if c in df.columns:
            return c
    excluir = {"Id", "Date", "Values_code", "Values_Code", "Code", "Name", "MetricId"}
    for c in df.columns:
        if c in excluir or "Hour" in str(c):
            continue
        if pd.to_numeric(df[c], errors="coerce").notna().any():
            return c
    return None


def daily_to_long(df_raw: pd.DataFrame, nombre_valor: str, factor: float = 1.0,
                  agregacion: str = "mean") -> pd.DataFrame:
    """Métrica diaria de XM → una fila por fecha (con conversión de unidad opcional)."""
    if df_raw is None or df_raw.empty:
        return pd.DataFrame(columns=["Fecha", nombre_valor])
    col = detectar_columna_valor_diaria(df_raw)
    if col is None:
        return pd.DataFrame(columns=["Fecha", nombre_valor])
    out = df_raw[["Date", col]].rename(columns={"Date": "Fecha", col: nombre_valor})
    out["Fecha"] = pd.to_datetime(out["Fecha"], errors="coerce").dt.date
    out[nombre_valor] = pd.to_numeric(out[nombre_valor], errors="coerce") * factor
    out = out.dropna(subset=["Fecha", nombre_valor])
    return (out.groupby("Fecha", as_index=False)[nombre_valor].agg(agregacion)
             .sort_values("Fecha").reset_index(drop=True))


def daily_to_long_recurso(df_raw: pd.DataFrame, nombre_valor: str, factor: float = 1.0) -> pd.DataFrame:
    """Métrica diaria POR RECURSO (CapEfecNeta: Date + Code + Value) conservando el código."""
    vacio = pd.DataFrame(columns=["Fecha", "Codigo_Planta", nombre_valor])
    if df_raw is None or df_raw.empty:
        return vacio
    col_codigo = next((c for c in ("Code", "Values_Code", "Values_code") if c in df_raw.columns), None)
    col_valor = detectar_columna_valor_diaria(df_raw)
    if col_codigo is None or col_valor is None:
        return vacio
    out = df_raw[["Date", col_codigo, col_valor]].rename(
        columns={"Date": "Fecha", col_codigo: "Codigo_Planta", col_valor: nombre_valor})
    out["Fecha"] = pd.to_datetime(out["Fecha"], errors="coerce").dt.date
    out["Codigo_Planta"] = out["Codigo_Planta"].astype(str).str.strip()
    out[nombre_valor] = pd.to_numeric(out[nombre_valor], errors="coerce") * factor
    out = out.dropna(subset=["Fecha", nombre_valor])
    return (out.groupby(["Fecha", "Codigo_Planta"], as_index=False)[nombre_valor].mean()
             .sort_values(["Fecha", "Codigo_Planta"]).reset_index(drop=True))


COMBUSTIBLES_XM = {"CARBON", "GAS", "ACPM", "COMBUSTOLEO", "COMBUSTIBLEO", "BAGAZO",
                  "BIOMASA", "JET A1", "JETA1", "GAS-JET A1", "FUEL OIL", "NAFTA", "OTRO"}


def wide_to_long_combustible(df_raw: pd.DataFrame, nombre_valor: str) -> pd.DataFrame:
    """Emisiones/combustible (entity=RecursoComb): planta y combustible según CONTENIDO.

    Quirk verificado en la API: EmisionesCO2 trae la planta en `Values_Name` y el
    combustible en `Values_code`; ConsCombustibleMBTU los invierte. No se decide
    por el nombre de la columna sino por cuál tiene más valores dentro del set de
    combustibles de XM (misma lógica que la celda v3 del notebook).
    """
    cols = ["Fecha", "Hora", "Timestamp", "Codigo_Planta", "Combustible", nombre_valor]
    if df_raw is None or df_raw.empty:
        return pd.DataFrame(columns=cols)
    cand_a = next((c for c in ("Values_code", "Values_Code") if c in df_raw.columns), None)
    cand_b = "Values_Name" if "Values_Name" in df_raw.columns else None
    if cand_a is None or cand_b is None:
        return pd.DataFrame(columns=cols)
    na = df_raw[cand_b].astype(str).str.upper().str.strip()
    nb = df_raw[cand_a].astype(str).str.upper().str.strip()
    if na.isin(COMBUSTIBLES_XM).mean() >= nb.isin(COMBUSTIBLES_XM).mean():
        col_comb, col_planta = cand_b, cand_a
    else:
        col_comb, col_planta = cand_a, cand_b
    horas = columnas_horarias(df_raw)
    if not horas:
        return pd.DataFrame(columns=cols)
    largo = df_raw.melt(id_vars=["Date", col_planta, col_comb], value_vars=horas,
                        var_name="_h", value_name=nombre_valor)
    largo["Hora"] = largo["_h"].astype(str).str.extract(r"(\d+)$")[0].astype(int)
    largo = largo.drop(columns="_h").rename(columns={"Date": "Fecha", col_planta: "Codigo_Planta",
                                                     col_comb: "Combustible"})
    largo["Codigo_Planta"] = largo["Codigo_Planta"].astype(str).str.strip()
    largo["Combustible"] = (largo["Combustible"].astype(str).str.upper().str.strip()
                            .replace({"NAN": "N/D", "NONE": "N/D"}))
    largo["Fecha"] = pd.to_datetime(largo["Fecha"], errors="coerce").dt.date
    largo[nombre_valor] = pd.to_numeric(largo[nombre_valor], errors="coerce")
    largo = largo.dropna(subset=["Fecha", nombre_valor])
    largo = agregar_timestamp(largo)
    return largo[cols].sort_values(["Fecha", "Hora"]).reset_index(drop=True)


MAPA_DIM_PLANTAS = {
    "Values_Code": "Codigo_Planta", "Values_Name": "Nombre_Planta", "Values_Type": "Tecnologia",
    "Values_EnerSource": "Fuente_Energia", "Values_RecType": "Tipo_Recurso",
    "Values_CompanyCode": "Codigo_Agente", "Values_Disp": "Tipo_Despacho",
    "Values_OperStartdate": "Fecha_Inicio_Op", "Values_State": "Estado",
}


def preparar_dim_plantas(df: pd.DataFrame) -> pd.DataFrame:
    """Catálogo ListadoRecursos → dim_plantas limpia y sin duplicados."""
    if df is None or df.empty:
        return pd.DataFrame(columns=list(MAPA_DIM_PLANTAS.values()))
    cols = {k: v for k, v in MAPA_DIM_PLANTAS.items() if k in df.columns}
    out = df[list(cols.keys())].rename(columns=cols).copy()
    if "Codigo_Planta" not in out.columns:                      # esquema alternativo
        for a, b in (("Code", "Codigo_Planta"), ("Name", "Nombre_Planta"), ("Type", "Tecnologia")):
            if a in out.columns:
                out = out.rename(columns={a: b})
    out["Codigo_Planta"] = out["Codigo_Planta"].astype(str).str.strip()
    if "Tecnologia" in out.columns:
        out["Tecnologia"] = (out["Tecnologia"].astype(str).str.strip().str.upper()
                             .replace({"NAN": pd.NA, "NONE": pd.NA}))
    return (out.drop_duplicates(subset=["Codigo_Planta"], keep="first")
              .sort_values("Codigo_Planta").reset_index(drop=True))


def normalizar_tecnologia(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "Tecnologia" not in df.columns:
        return df
    out = df.copy()
    out["Tecnologia"] = (out["Tecnologia"].astype(str).str.strip().str.upper()
                        .replace({"NAN": "SIN CATALOGAR", "NONE": "SIN CATALOGAR"}))
    return out


def transformar_generacion(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`transformar_generacion` del notebook v1 (Hour01→00:00 … Hour24→23:00)."""
    gen = wide_to_long(df_raw, "Generacion_kWh", codigo_nombre="Codigo_Planta")
    return gen, gen


# ==============================================================================
# 3 · ETL de sistema y enriquecimientos (v1 · v2) + hallazgos automáticos
# ==============================================================================
def enriquecer_generacion(gen: pd.DataFrame, dim: pd.DataFrame) -> pd.DataFrame:
    """Añade dim_plantas; las plantas sin catálogo NO se pierden (queda 'SIN CATALOGAR')."""
    if gen.empty:
        return gen
    out = gen.copy()
    if dim is not None and not dim.empty:
        cols = [c for c in ("Codigo_Planta", "Tecnologia", "Fuente_Energia", "Tipo_Recurso",
                            "Nombre_Planta", "Tipo_Despacho") if c in dim.columns]
        out = out.merge(dim[cols].drop_duplicates(subset=["Codigo_Planta"]),
                        on="Codigo_Planta", how="left")
        for c in ("Tecnologia", "Fuente_Energia", "Tipo_Recurso", "Tipo_Despacho"):
            if c in out.columns:
                out[c] = out[c].fillna("SIN CATALOGAR")
    else:
        out["Tecnologia"] = "SIN CATALOGAR"
    if "Tecnologia" not in out.columns:
        out["Tecnologia"] = "SIN CATALOGAR"
    out["Es_Renovable"] = out["Tecnologia"].astype(str).str.upper().isin(RENOVABLES_TECH)
    return normalizar_tecnologia(out)


def verificar_y_corregir_integridad(sistema: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Hora de más → se recorta; hueco de una hora → se interpola linealmente."""
    if sistema.empty:
        return sistema, {}
    df = sistema.copy()
    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    antes = len(df)
    df = df.drop_duplicates(subset=["Timestamp"]).sort_values("Timestamp").reset_index(drop=True)
    huecos = df["Timestamp"].diff().dt.total_seconds().div(3600).fillna(1)
    n_interp = int((huecos > 1.5).sum())
    report = {"filas_antes": antes, "filas_despues": len(df), "huecos_interpolados": n_interp}
    if 0 < n_interp <= len(df) * 0.1 and "Timestamp" in df.columns:
        df = df.set_index("Timestamp")
        num = df.select_dtypes("number").resample("h").interpolate(limit=2).reindex(df.index)
        for c in num.columns:
            if c in df.columns:
                df[c] = num[c]
        df = df.reset_index()
    return df, report


def sistema_hora_a_dia(sistema: pd.DataFrame) -> pd.DataFrame:
    """Sistema horario -> resumen diario + perfil medio por hora."""
    diario = perfil = pd.DataFrame()
    if sistema.empty or "Fecha" not in sistema.columns:
        return diario, perfil
    num = [c for c in sistema.select_dtypes("number").columns if c not in ("Fecha", "Hora")]
    diario = sistema.groupby("Fecha", as_index=False)[num].agg({"sum", "mean", "max", "min"}
                                                                if len(num) > 1 else ["sum", "mean"])
    diario.columns = ["_".join([str(x) for x in c if x]).strip("_") for c in diario.columns]
    if "Hora" in sistema.columns:
        perfil = sistema.groupby("Hora", as_index=False)[num].mean()
    return diario, perfil


# ==============================================================================
# 1c · AUDITORÍA DE COMPLETITUD: días que XM aún publica preliminares
# ==============================================================================
#: feeds cuya suma diaria debe ser ~constante: si un día cae muy por debajo de su
#: mediana, el día NO bajó: XM todavía no lo cerró (publica D+1/D+2 por cortes).
FEEDS_SENSIBLES = ("DemaReal_Sistema", "Gene_Sistema", "Gene_Recurso", "DemaMaxPot_Sistema")
UMBRAL_DIA_PRELIMINAR = float(os.environ.get("APP_MANUEL_UMBRAL_DIA", "0.60"))
MIRADA_DIAS_FINALES = 4            # solo se sospecha de los últimos días de la serie


def _totales_diarios_feed(df_raw: pd.DataFrame) -> pd.Series:
    """Suma diaria de un crudo 'wide' de XM (Date + Values_HourNN o Value)."""
    if df_raw is None or df_raw.empty or "Date" not in df_raw.columns:
        return pd.Series(dtype="float64")
    d = df_raw.copy()
    d["_f"] = pd.to_datetime(d["Date"], errors="coerce").dt.date
    horas = [c for c in d.columns if str(c).startswith("Values_Hour")]
    if horas:
        for c in horas:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        ser = d.groupby("_f")[horas].sum().sum(axis=1)
        nh = d.assign(_nh=d[horas].notna().sum(axis=1)).groupby("_f")["_nh"].max()
    elif "Value" in d.columns:
        d["_v"] = pd.to_numeric(d["Value"], errors="coerce")
        ser = d.groupby("_f")["_v"].sum()
        nh = d.groupby("_f")["_v"].size()
    else:
        return pd.Series(dtype="float64")
    return pd.DataFrame({"total": ser, "horas": nh}).dropna(subset=["total"])["total"]


def podar_dias_provisionales(res: dict[str, dict[str, Any]], *, incluir: bool = False,
                             progreso=None) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """Detecta (y por defecto excluye) los días que XM todavía trae a medias.

    Regla, verificable: para cada feed volumétrico se compara el total del día con la
    mediana de sus propios días (excluyendo los 4 últimos). Si el día cae por debajo del
    60 % de esa mediana **y** es uno de los últimos de la serie, está preliminar: no es
    que la demanda haya caído, es que XM aún no cierra el día (las primeras entregas
    llegan con una fracción de las horas/agentes reportados). Se excluye de TODOS los
    feeds a la vez para que ningún agregado mezcle un día cerrado con uno abierto (ese
    era el origen del 'balance = +209 GWh' y de la caída de demanda del 75 %).
    """
    totales = {nom: _totales_diarios_feed(r.get("df", pd.DataFrame()))
               for nom, r in res.items() if isinstance(r, dict) and r.get("df") is not None}
    totales = {k: v for k, v in totales.items() if k in FEEDS_SENSIBLES and not v.empty and len(v) >= 6}
    if not totales:
        return res, pd.DataFrame()
    sospecha: dict[Any, dict[str, float]] = {}
    for nom, ser in totales.items():
        base = ser.iloc[:-MIRADA_DIAS_FINALES] if len(ser) > MIRADA_DIAS_FINALES else ser
        med = float(base.median()) if len(base) else float("nan")
        if not np.isfinite(med) or med <= 0:
            continue
        ultimos = list(ser.index)[-MIRADA_DIAS_FINALES:]
        for f in ultimos:
            val = float(ser.loc[f])
            ratio = val / med
            if ratio < UMBRAL_DIA_PRELIMINAR:
                d = sospecha.setdefault(f, {"min_ratio": ratio, "feeds": []})
                d["min_ratio"] = min(d["min_ratio"], ratio)
                d["feeds"].append(f"{nom} {val:,.0f} vs mediana {med:,.0f}")
    if not sospecha:
        return res, pd.DataFrame()
    filas = [{"Fecha": f, "día de la semana": dt.date(*map(int, str(f).split("-"))).strftime("%A"),
              "ratio mínimo vs mediana": f"{d['min_ratio'] * 100:,.0f} %",
              "feeds que lo delatan": "; ".join(d["feeds"][:3]),
              "tratado como": "EXCLUIDO de los agregados" if not incluir else "incluido (aviso activo)"}
             for f, d in sorted(sospecha.items())]
    prov = pd.DataFrame(filas)
    if progreso:
        try:
            progreso(0.55, "[app] Auditoría de completitud (no existe en el notebook): días "
                     "provisionales en XM: " + ", ".join(str(x) for x in sorted(sospecha)) +
                     ("" if incluir else " → excluidos de los agregados"), ETAPAS["V2"][0])
        except Exception:                                         # noqa: BLE001
            pass
    if incluir:
        return res, prov
    limpi = {}
    for nom, r in res.items():
        df = r.get("df")
        if not isinstance(df, pd.DataFrame) or df.empty or "Date" not in df.columns:
            limpi[nom] = r
            continue
        fchas = pd.to_datetime(df["Date"], errors="coerce").dt.date
        if not fchas.isin(sospecha).any():
            limpi[nom] = r
            continue
        df2 = df.loc[~fchas.isin(sospecha)].reset_index(drop=True)
        r2 = dict(r)
        r2.update(df=df2, filas=len(df2),
                  nota=(r.get("nota", "") + f" · excluidos {len(sospecha)} día(s) preliminar(es)").strip(" ·"))
        limpi[nom] = r2
    bitacora(f"Completitud: {len(sospecha)} día(s) preliminares de XM excluidos de todos los feeds "
             f"({', '.join(str(x) for x in sorted(sospecha))}); umbral {UMBRAL_DIA_PRELIMINAR:.0%} de la "
             f"mediana del propio feed", "warn")
    return limpi, prov


def validar_tablas_analiticas(tablas: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Espejo de `validar_tablas_analiticas` (celda 61 del notebook): reglas de rango y unicidad.

    No oculta observaciones: reporta nulos, valores fuera de rango y duplicados del grano
    (planta × fecha × hora) por tabla. Es la prueba de que los números que se grafican vienen
    de tablas sanas; la app amplía el cuadriculado del notebook con las tablas de v3/v4.
    """
    reglas = [
        ("fact_generacion", "gen", "Generacion_kWh", 0, None),
        ("fact_demanda", "sistema", "Demanda_MW", 0, None),
        ("fact_precio", "sistema", "Precio_Bolsa_COP_kWh", None, None),
        ("costo_marginal", "costo_marginal", "Costo_Marginal_COP_kWh", None, None),
        ("fact_embalses", "embalses", "Volumen_Pct", 0, 100),
        ("fact_aportes", "aportes", "Aportes_kWh", 0, None),
        # Aportes_Pct en la app es "% de la media histórica": puede superar 100 sin ser un error,
        # por eso se exige piso (0) pero no techo, a diferencia del nivel de embalses.
        ("fact_aportes_pct", "aportes_pct", "Aportes_Pct", 0, None),
        ("fact_emisiones", "emisiones", "tCO2", 0, None),
        ("fact_capacidad", "cen_recurso", "Potencia_Confiable_kW", 0, None),
        ("resumen_diario", "resumen", "Demanda_GWh", 0, None),
        ("resumen_diario_precio", "resumen", "Precio_Ponderado_COP_kWh", 0, None),
    ]
    filas = []
    for nombre, clave_tabla, columna, minimo, maximo in reglas:
        df = tablas.get(clave_tabla)
        if df is None or getattr(df, "empty", True) or columna not in getattr(df, "columns", []):
            continue
        valores = pd.to_numeric(df[columna], errors="coerce")
        fuera = pd.Series(False, index=df.index)
        if minimo is not None:
            fuera |= valores < minimo
        if maximo is not None:
            fuera |= valores > maximo
        # grano tal como lo define el notebook, ampliado con la dimensión de detalle que traiga la tabla
        claves = [x for x in ("Codigo_Planta", "Fecha", "Hora", "Combustible", "Zona", "Region")
                  if x in df.columns]
        duplicados = int(df.duplicated(claves).sum()) if len(claves) >= 2 else 0
        horas = (int(pd.to_numeric(df["Hora"], errors="coerce").dropna().nunique())
                 if "Hora" in df.columns else 0)
        dias = (int(pd.to_datetime(df["Fecha"], errors="coerce").dt.date.nunique())
                if "Fecha" in df.columns else 0)
        nulos = int(valores.isna().sum())
        fuera_n = int(fuera.sum())
        estado = ("🔴 fuera de rango" if fuera_n else
                  ("🟠 nulos estructurales" if nulos else "🟢 ok"))
        filas.append({"tabla": nombre, "columna": columna, "filas": int(len(df)),
                      "días": dias, "horas_vistas": int(horas),
                      "grano": "horaria (24 h)" if horas else "diaria",
                      "nulos_valor": int(nulos), "fuera_rango": int(fuera_n),
                      "duplicados_grano": int(duplicados), "grano_revisado": " × ".join(claves),
                      "estado": estado})
    out = pd.DataFrame(filas)
    for _c in ("filas", "días", "horas_vistas", "nulos_valor", "fuera_rango", "duplicados_grano"):
        if _c in out:                       # tipos duros: st.dataframe serializa con Arrow
            out[_c] = pd.to_numeric(out[_c], errors="coerce").fillna(0).astype(int)
    if not out.empty:
        mal = out.loc[out["estado"].str.startswith("🔴"), "tabla"].tolist()
        nul = out.loc[out["estado"].str.startswith("🟠"), "tabla"].tolist()
        if mal:
            bitacora(f"Validación (c61): {len(mal)} tabla(s) con valores fuera de rango: {', '.join(mal)}", "error")
        if nul:
            bitacora(f"Validación (c61): nulos estructurales (planta/hora que no reportó) en "
                     f"{', '.join(nul)} — no se imputan, se grafican como ausencia", "info")
        else:
            bitacora(f"Validación (c61): {len(out)} tablas analíticas sin valores fuera de rango y "
                     f"sin duplicados de grano", "info")
    return out


def resumen_diario(sistema: pd.DataFrame, embalses: pd.DataFrame, aportes: pd.DataFrame,
                   escasez: pd.DataFrame, precio_pond: pd.DataFrame | None = None) -> pd.DataFrame:
    """Tabla clave v2: balance, participación térmica, precio medio/banda, embalses, escasez."""
    if sistema is None or sistema.empty:
        return pd.DataFrame()
    col_precio = next((c for c in ("Costo_Marginal_COP_kWh", "Precio_Bolsa_COP_kWh")
                       if c in sistema.columns and sistema[c].notna().any()), None)
    col_dem = "Demanda_MW" if "Demanda_MW" in sistema.columns else None
    if col_dem and col_precio:
        base = sistema.groupby("Fecha", as_index=False).agg(
            Demanda_MWh=(col_dem, "sum"), Costo_Total_COP=(col_precio, "sum"), Horas=("Hora", "nunique"))
        base["Precio_Ponderado_COP_kWh"] = (1e3 * base["Costo_Total_COP"]
                                            / base["Demanda_MWh"].replace(0, np.nan))
        base["Demanda_GWh"] = base["Demanda_MWh"] / 1e3
        base = base.merge(sistema.groupby("Fecha")[col_precio].agg(Precio_Min_COP_kWh="min",
                                                                   Precio_Max_COP_kWh="max"),
                          on="Fecha", how="left")
    else:
        base = sistema.groupby("Fecha", as_index=False).size()
        if col_dem:
            d = sistema.groupby("Fecha", as_index=False)[col_dem].sum()
            base = base.merge(d.rename(columns={col_dem: "Demanda_MWh"}), on="Fecha", how="left")
            base["Demanda_GWh"] = base["Demanda_MWh"] / 1e3
    if precio_pond is not None and not precio_pond.empty and "Precio_Ponderado_COP_kWh" in precio_pond:
        pp = precio_pond.copy()
        pp["Fecha"] = pd.to_datetime(pp["Fecha"]).dt.date
        base = base.drop(columns=["Precio_Ponderado_COP_kWh"], errors="ignore").merge(
            pp[["Fecha", "Precio_Ponderado_COP_kWh"]], on="Fecha", how="left")
    cols_gen_h = [c for c in sistema.columns if str(c).startswith("Gen_")]
    if cols_gen_h:
        diaria = sistema.groupby("Fecha", as_index=False)[cols_gen_h].sum()
        for c in cols_gen_h:
            diaria[c] = diaria[c] / 1e3          # sistema está en MW → Σ24h = MWh → /1e3 = GWh
        diaria = diaria.rename(columns={c: f"{c}_GWh" for c in cols_gen_h})
        base = base.merge(diaria, on="Fecha", how="left")
        cols_gwh = [f"{c}_GWh" for c in cols_gen_h]
        base["Generacion_Total_GWh"] = base[cols_gwh].sum(axis=1)
        term = [c for c in cols_gwh if any(k in c.upper() for k in TERMICA_KEYS)]
        if term:
            base["Participacion_Termica_pct"] = (100 * base[term].sum(axis=1)
                                                  / base["Generacion_Total_GWh"].replace(0, np.nan))
        if "Demanda_GWh" in base:
            base["Balance_GWh"] = base["Generacion_Total_GWh"] - base["Demanda_GWh"]
    if "Tecnologia" in sistema.columns and "Generacion_MW" in sistema.columns:
        tec = (sistema.pivot_table(index="Fecha", columns="Tecnologia", values="Generacion_MW",
                                   aggfunc="sum").fillna(0.0))
        tec.columns = [f"Gen_{c}_GWh" for c in tec.columns]
        base = base.merge((tec / 1e3).reset_index(), on="Fecha", how="left")
        cols_gwh = [c for c in base.columns if c.startswith("Gen_")]
        base["Generacion_Total_GWh"] = base[cols_gwh].sum(axis=1)
        term = [c for c in cols_gwh if any(k in c for k in TERMICA_KEYS)]
        base["Participacion_Termica_pct"] = 100 * base[term].sum(axis=1) / base["Generacion_Total_GWh"].replace(0, np.nan)
        base["Balance_GWh"] = base["Generacion_Total_GWh"] - base.get("Demanda_GWh")
    if embalses is not None and not embalses.empty:
        e = embalses.rename(columns={"Volumen_Pct": "Embalses_Pct"})
        base = base.merge(e[["Fecha", "Embalses_Pct"]].drop_duplicates("Fecha"), on="Fecha", how="left")
    if aportes is not None and not aportes.empty:
        a = aportes.copy()
        if "Aportes_Pct" in a.columns:
            base = base.merge(a[["Fecha", "Aportes_Pct"]].drop_duplicates("Fecha"), on="Fecha", how="left")
    if escasez is not None and not escasez.empty:
        es = escasez.rename(columns=lambda c: c if c == "Fecha" else f"Escasez_{c}")
        base = base.merge(es.drop_duplicates("Fecha"), on="Fecha", how="left")
    if "Precio_Ponderado_COP_kWh" in base.columns and "Embalses_Pct" in base.columns:
        base["Alerta_Crisis"] = ((base["Precio_Ponderado_COP_kWh"] > 300)
                                 | (base["Embalses_Pct"] < 45)).fillna(False)
    return base.sort_values("Fecha").reset_index(drop=True)


def _corr(df: pd.DataFrame, a: str, b: str) -> float:
    if a not in df.columns or b not in df.columns:
        return float("nan")
    s = df[[a, b]].dropna()
    if len(s) < 8 or s.std().min() == 0:
        return float("nan")
    return float(s.corr().iloc[0, 1])


def construir_hallazgos(v: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    """Versión v2 de `construir_hallazgos`: lee SOLO columnas que existan (robusta)."""
    R: list[dict[str, Any]] = []
    rd = v.get("resumen_diario", pd.DataFrame())
    if not rd.empty:
        d = rd
        dias = len(d)
        p = float(d["Precio_Ponderado_COP_kWh"].mean()) if "Precio_Ponderado_COP_kWh" in d else float("nan")
        e = float(d["Embalses_Pct"].mean()) if "Embalses_Pct" in d else float("nan")
        a = float(d["Aportes_Pct"].mean()) if "Aportes_Pct" in d else float("nan")
        R.append({"tipo": "contexto", "titulo": f"{dias} días, precio medio {p:.0f} COP/kWh, "
                  f"embalses {e:.1f} %" if np.isfinite(e) else f"{dias} días analizados",
                  "detalle": "Ventana analizada por el tablero (selección de arriba).",
                  "valor": p})
        dias_altos = int((d["Precio_Ponderado_COP_kWh"] > 1.5 * d["Precio_Ponderado_COP_kWh"].median()).sum()) \
            if "Precio_Ponderado_COP_kWh" in d else 0
        R.append({"tipo": "precio",
                  "titulo": f"{dias_altos} día(s) con precio sobre 1.5× la mediana",
                  "detalle": "Horas caras: el despacho térmico marca el precio. Si coinciden con "
                             "embalses bajos y aporte bajo, el patrón es de estrés hídrico (Niño).",
                  "valor": dias_altos})
        if np.isfinite(p) and dias >= 6 and "Precio_Ponderado_COP_kWh" in d:
            mitad = max(dias // 2, 1)
            p1 = float(d["Precio_Ponderado_COP_kWh"].iloc[:mitad].mean())
            p2 = float(d["Precio_Ponderado_COP_kWh"].iloc[mitad:].mean())
            if p1 > 0:
                delta = 100 * (p2 - p1) / p1
                if abs(delta) >= 12:
                    R.append({"tipo": "tendencia", "titulo": f"Precio {'subió' if delta > 0 else 'bajó'} "
                              f"{abs(delta):.0f} % en la 2ª mitad de la ventana",
                              "detalle": "Una escalada sostenida con aportes a la baja es la firma "
                                         "operativa típica de El Niño.", "valor": delta})
        if np.isfinite(e) and "Embalses_Pct" in d:
            evo = float(d["Embalses_Pct"].iloc[-1] - d["Embalses_Pct"].iloc[0])
            if abs(evo) >= 1.0:
                R.append({"tipo": "embalses", "titulo": f"Embalses {'cedieron' if evo < 0 else 'subieron'} "
                          f"{abs(evo):.1f} pp en la ventana (media {e:.1f} %)",
                          "detalle": f"Curva hidrológica {'descendente' if evo < 0 else 'ascendente'}: "
                                     "bajar de 55 % con el precio al alza activa alerta por sequía.",
                          "valor": evo})
        for umbral in (55, 45, 35, 30):
            if "Embalses_Pct" in d and (d["Embalses_Pct"] < umbral).any():
                R.append({"tipo": "riesgo", "titulo": f"Hubo días con embalses por debajo de {umbral} %",
                          "detalle": "Zonas críticas del SIP (umbrales de seguridad 55/45/35/30 %). "
                                     "Con El Niño la recuperación posterior es más lenta.",
                          "valor": umbral})
        if "Participacion_Termica_pct" in d:
            pt = float(d["Participacion_Termica_pct"].mean())
            pmax = float(d["Participacion_Termica_pct"].max())
            if pt >= 70 or pmax >= 85:
                R.append({"tipo": "riesgo", "titulo": f"Termica media {pt:.0f} % (pico {pmax:.0f} %)",
                          "detalle": "El país depende del despacho térmico; la vulnerabilidad al "
                                     "precio del gas y al costo de escasez queda expuesta.", "valor": pt})
        elif "Participacion_Termica_pct" in d:
            pt2 = float(d["Participacion_Termica_pct"].mean())
            R.append({"tipo": "contexto", "titulo": f"Participación térmica media {pt2:.0f} %",
                      "detalle": "Bajo: la hidráulica cubre el grueso de la demanda.", "valor": pt2})
    sd = v.get("sistema_diario", pd.DataFrame())
    if sd.empty and not rd.empty:
        sd = rd
    if "Balance_GWh" in sd.columns and not sd[sd["Balance_GWh"] < 0].empty:
        R.append({"tipo": "riesgo", "titulo": "Hubo días con generación < demanda",
                  "detalle": "Revisar importaciones o datos incompletos: es la condición que antecede "
                             "a racionamientos en episodios El Niño severos.", "valor": None})
    if "Gen_HIDRO_GWh" in sd.columns and "Gen_SOLAR_GWh" in sd.columns:
        ratio = sd["Gen_SOLAR_GWh"].sum() / max(sd["Gen_HIDRO_GWh"].sum(), 1e-9)
        if ratio > 0.25:
            R.append({"tipo": "contexto", "titulo": f"Solar = {100 * ratio:.0f} % de la hidroel\u00e9ctrica",
                      "detalle": "El solar ya amortigua parte del golpe de El Niño (genera justo cuando "
                                 "menos llueve), pero no sustituye almacenamiento.", "valor": ratio})
    corr = v.get("correlaciones", pd.DataFrame())
    if corr is not None and not corr.empty and "Embalses_Pct" in corr.index:
        for objetivo in ("Precio_Ponderado_COP_kWh", "Costo_Marginal_COP_kWh"):
            if objetivo in corr.columns:
                c = float(corr.loc["Embalses_Pct", objetivo])
                if np.isfinite(c) and abs(c) > 0.3:
                    R.append({"tipo": "correlacion",
                              "titulo": f"Embalses vs {objetivo}: r = {c:+.2f}",
                              "detalle": "Correlación negativa = a menos agua, más precio: el canal "
                                         "físico que explica por qué El Niño encarece el SIN.",
                              "valor": c})
                break
    if "Tecnologia" in v.get("gen_enriquecida", pd.DataFrame()).columns:
        ge = v["gen_enriquecida"]
        tec = ge["Tecnologia"].value_counts()
        top = tec.index[0] if len(tec) else ""
        if top:
            R.append({"tipo": "contexto", "titulo": f"Recurso con más registros horarios: {top}",
                      "detalle": "Util para saber donde se concentra la informacion (y el riesgo) del mercado.",
                      "valor": None})
    return R


# ==============================================================================
# 4 · v3 · CEN, factores de planta, emisiones y marginalidad (Prof. Sergio Rivera)
# ==============================================================================
def _cero(idx) -> np.ndarray:
    return np.zeros(len(idx))


def col_def(cen_tec: pd.DataFrame) -> np.ndarray:
    return np.zeros(len(cen_tec))


def resumen_capacidad(cap_df: pd.DataFrame, dema_max: pd.DataFrame | None = None,
                      dim: pd.DataFrame | None = None) -> pd.DataFrame:
    """CEN diario por tecnología + margen de reserva sobre la demanda máxima."""
    if cap_df is None or cap_df.empty:
        return pd.DataFrame()
    df = cap_df.copy()
    df["Fecha"] = pd.to_datetime(df["Fecha"])
    if dim is not None and not dim.empty and "Tecnologia" not in df.columns:
        pares = ("Codigo_Planta", "Tecnologia")
        if all(c in dim.columns for c in pares):
            df = df.merge(dim[list(pares)].drop_duplicates("Codigo_Planta"),
                          on="Codigo_Planta", how="left")
            df["Tecnologia"] = df["Tecnologia"].fillna("SIN CATALOGAR").astype(str).str.upper()
    if "Tecnologia" not in df.columns:
        df["Tecnologia"] = "TODAS"
    cen_tec = df.pivot_table(index="Fecha", columns="Tecnologia", values="Potencia_Confiable_kW",
                             aggfunc="sum", fill_value=0.0) / 1e3
    cen_tec["TOTAL_MW"] = cen_tec.sum(axis=1)
    diag = [c for c in cen_tec.columns if c in TECNOLOGIAS_DIAGNOSTICO]
    def col_de(*nombres, defecto=0.0):
        for n in nombres:
            if n in cen_tec.columns:
                return cen_tec[n].to_numpy()
        return np.full(len(cen_tec), defecto)

    hid = cen_tec[[c for c in cen_tec.columns if "HIDR" in c]].sum(axis=1) if any("HIDR" in c for c in cen_tec.columns) else None
    term = cen_tec[[c for c in cen_tec.columns if "TERM" in c or "CARB" in c or c == "GAS"]].sum(axis=1) \
        if any(("TERM" in c or "CARB" in c) for c in cen_tec.columns) else None
    cen = pd.DataFrame({"Fecha": cen_tec.index,
                        "CEN_Total_MW": cen_tec["TOTAL_MW"].to_numpy(),
                        "CEN_Hidro_MW": hid.to_numpy() if hid is not None else col_def(cen_tec),
                        "CEN_Termica_MW": term.to_numpy() if term is not None else col_def(cen_tec),
                        "CEN_Renovables_VG_MW": cen_tec[diag].sum(axis=1).to_numpy() if diag else col_def(cen_tec)})
    for c in cen_tec.columns:
        if c not in ("TOTAL_MW",):
            cen[f"CEN_{c}_MW"] = cen_tec[c].to_numpy()
    if dema_max is not None and not dema_max.empty:
        d = dema_max.copy()
        d["Fecha"] = pd.to_datetime(d["Fecha"])
        cen = pd.merge(cen, d.rename(columns={"Demanda_MW": "DemaMax_MW"})[["Fecha", "DemaMax_MW"]],
                       on="Fecha", how="outer").sort_values("Fecha").reset_index(drop=True)
        cen["Margen_MW"] = cen["CEN_Total_MW"] - cen["DemaMax_MW"]
        cen["Margen_pct"] = 100 * cen["Margen_MW"] / cen["CEN_Total_MW"].replace(0, np.nan)
        cen["Margen_Critico"] = cen["Margen_pct"] < 15
    return cen.sort_values("Fecha").reset_index(drop=True)


def factores_planta(gen: pd.DataFrame, cap: pd.DataFrame, dim: pd.DataFrame) -> pd.DataFrame:
    """FP (%) = kWh generados en el mes / (kW de CEN × horas del mes)."""
    if gen is None or gen.empty or cap is None or cap.empty:
        return pd.DataFrame()
    g = gen.copy()
    g["Fecha"] = pd.to_datetime(g["Fecha"])
    g["Mes"] = g["Fecha"].dt.to_period("M").astype(str)
    gen_mes = (g.groupby(["Mes", "Codigo_Planta"])["Generacion_kWh"].sum()
                .rename("Gen_kWh_Mes").reset_index())
    c = cap.copy()
    c["Fecha"] = pd.to_datetime(c["Fecha"])
    c["Mes"] = c["Fecha"].dt.to_period("M").astype(str)
    horas = c.groupby("Mes")["Fecha"].nunique() * 24
    cap_mes = (c.groupby(["Mes", "Codigo_Planta"])["Potencia_Confiable_kW"].mean()
                .rename("CEN_kW").reset_index())
    cap_mes["Horas_Mes"] = cap_mes["Mes"].map(horas)
    fp = gen_mes.merge(cap_mes, on=["Mes", "Codigo_Planta"], how="inner")
    fp["FP_pct"] = 100 * fp["Gen_kWh_Mes"] / (fp["CEN_kW"] * fp["Horas_Mes"]).replace(0, np.nan)
    if dim is not None and not dim.empty:
        fp = fp.merge(dim[["Codigo_Planta", "Nombre_Planta", "Tecnologia", "Fuente_Energia"]]
                      .drop_duplicates("Codigo_Planta"), on="Codigo_Planta", how="left")
    return fp.sort_values(["Mes", "FP_pct"], ascending=[True, False]).reset_index(drop=True)


def agregar_emisiones_diarias(emb: pd.DataFrame) -> pd.DataFrame:
    if emb is None or emb.empty:
        return pd.DataFrame()
    df = emb.copy()
    df["Fecha"] = pd.to_datetime(df["Fecha"])
    cols = [c for c in ("tCO2", "Consumo_Combustible_MBTU", "Energia_MWh", "Horas") if c in df.columns]
    df["_dia"] = df["Fecha"].dt.date
    out = df.groupby("_dia", as_index=False)[cols].sum().rename(columns={"_dia": "Fecha"})
    if "Horas" not in out.columns:
        out["Horas"] = df.groupby("_dia")["Hora"].nunique().values
    if "Energia_MWh" in out.columns:
        out["Intensidad_tCO2_MWh"] = out["tCO2"] / out["Energia_MWh"].replace(0, np.nan)
    return out


def calcular_intensidad_emision(emisiones: pd.DataFrame, energia: pd.DataFrame,
                               col_energia: str = "Gen_TERMICA_GWh") -> pd.DataFrame:
    """Intensidad (tCO2/MWh) = tCO2 del parque térmico ÷ energía entregada por el sistema.

    La API no expone una columna `Energia_MWh` por recurso-combustible, así que se usa la
    demanda diaria (proxy estándar del notebook para el factor del despacho).
    """
    if emisiones is None or emisiones.empty:
        return emisiones if emisiones is not None else pd.DataFrame()
    out = emisiones.copy()
    col_t = next((c for c in ("tCO2_XM", "tCO2") if c in out.columns), None)
    if col_t is None:
        return out
    if energia is None or energia.empty or col_energia not in energia:
        out["Energia_MWh"] = np.nan
        return out
    e = energia.copy()
    e["Fecha"] = pd.to_datetime(e["Fecha"]).dt.date
    out["Fecha"] = pd.to_datetime(out["Fecha"]).dt.date
    out = out.merge(e[["Fecha", col_energia]].drop_duplicates("Fecha"), on="Fecha", how="left")
    out["Energia_MWh"] = pd.to_numeric(out[col_energia], errors="coerce") * 1e3
    out["Intensidad_tCO2_MWh"] = out[col_t] / out["Energia_MWh"].replace(0, np.nan)
    return out


def bandas_emision(intensidad: float) -> str:
    if not np.isfinite(intensidad):
        return "sin dato"
    return "baja" if intensidad < 0.2 else ("media" if intensidad <= 0.4 else "alta")


def cruzar_diario_v4(sistema: pd.DataFrame, indisp: pd.DataFrame) -> pd.DataFrame:
    """`cruce_diario_v4` del notebook: diario de demanda/CEN/disponibilidad/costo × indisponibilidad."""
    if sistema is None or sistema.empty or "Fecha" not in sistema.columns:
        return pd.DataFrame()
    agg: dict[str, tuple[str, str]] = {}
    if "Demanda_MW" in sistema:
        agg["Demanda_MW_Dia"] = ("Demanda_MW", "mean")
        agg["Demanda_Max_Dia_MW"] = ("Demanda_MW", "max")
    for destino, origen in (("CEN_MW_Dia", "CEN_MW"), ("Disp_MW_Dia", "Disp_MW")):
        if origen in sistema.columns and pd.to_numeric(sistema[origen], errors="coerce").notna().any():
            agg[destino] = (origen, "mean")
    if "Costo_Marginal_COP_kWh" in sistema:
        agg["Costo_Marginal_COP_kWh_Dia"] = ("Costo_Marginal_COP_kWh", "mean")
        agg["Costo_Total_Dia_COP"] = ("Costo_Marginal_COP_kWh", "sum")
    if "Precio_Bolsa_COP_kWh" in sistema:
        agg["Precio_Bolsa_Dia_COP_kWh"] = ("Precio_Bolsa_COP_kWh", "mean")
    if not agg:
        return pd.DataFrame()
    agg["Horas"] = ("Hora", "nunique") if "Hora" in sistema else ("Fecha", "count")
    a = sistema.groupby("Fecha", as_index=False).agg(**agg)
    if "Costo_Total_Dia_COP" in a and "Demanda_MW_Dia" in a and "Horas" in a:
        a["Precio_Ponderado_Dia_COP_kWh"] = (1e3 * a["Costo_Total_Dia_COP"]
                                             / (a["Demanda_MW_Dia"] * a["Horas"]).replace(0, np.nan))
    if "CEN_MW_Dia" in a and "Demanda_Max_Dia_MW" in a:
        a["Margen_Dia_pct"] = (100 * (a["CEN_MW_Dia"] - a["Demanda_Max_Dia_MW"])
                               / a["CEN_MW_Dia"].replace(0, np.nan))
    if indisp is not None and not indisp.empty:
        b = indisp.copy()
        b["Fecha"] = pd.to_datetime(b["Fecha"]).dt.date
        keep = [c for c in ("Fecha", "Indisponibilidad_pct", "Reserva_Operativa_MW", "CEN_sin_reporte_pct",
                            "CEN_kW", "DemaMax_MW") if c in b.columns]
        a = a.merge(b[keep].drop_duplicates("Fecha"), on="Fecha", how="inner")
    if "CEN_kW" in a and "CEN_MW_Dia" not in a:
        a["CEN_MW_Dia"] = pd.to_numeric(a["CEN_kW"], errors="coerce") / 1e3
    return a


# ==============================================================================
# 5 · MOTOR El NIÑO / ONI (celdas 150-155 y 204-207 del notebook)
# ==============================================================================
def leer_oni_csv() -> pd.DataFrame | None:
    """Lee la semilla versionada (data/reference/oni_noaa.csv) → tabla Mes/ONI."""
    for ruta in (ONI_SEED, REF_DIR / "oni_noaa.csv"):
        if not Path(ruta).exists():
            continue
        try:
            df = pd.read_csv(ruta)
        except Exception:                                         # noqa: BLE001
            continue
        if {"Fecha", "ONI"} <= set(df.columns):
            out = pd.DataFrame({"Mes": pd.to_datetime(df["Fecha"]).dt.strftime("%Y-%m"),
                                "ONI": pd.to_numeric(df["ONI"], errors="coerce")})
            return out.dropna().drop_duplicates("Mes").sort_values("Mes").reset_index(drop=True)
        if {"year", "season", "anom"} <= set(df.columns):
            return parse_oni_noaa(df)
    return None


def descargar_oni_noaa(forzar: bool = True) -> pd.DataFrame | None:
    """ONI oficial del CPC (o PSL si lo espeja), con mismo formato del seed.

    Formato NOAA `oni.ascii.txt`: columnas YR / SEAS / ANOM, una estación de 3 meses por fila.
    La etiqueta de estación se asigna al MES CENTRAL (DJF → enero), que es la convención del
    notebook y la que permite alinear el índice con la serie mensual de embalses/aportes/precio.
    """
    if ONI_SEED.exists() and not forzar:
        return leer_oni_csv()
    import io as _io
    central = {"DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6, "JJA": 7,
               "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12}
    for url in (URL_ONI, URL_ONI_ALT):
        try:
            txt = _sesion().get(url, timeout=90, verify=_cert_envio()).text
        except Exception as exc:                                  # noqa: BLE001
            bitacora(f"ONI no disponible en {url.split('/')[2]} ({type(exc).__name__}) "
                     f"· uso la semilla local", "warn")
            continue
        filas: list[dict[str, Any]] = []
        if "oni.ascii" in url:
            try:
                bruto = pd.read_csv(_io.StringIO(txt), sep=r"\s+")
            except Exception:                                     # noqa: BLE001
                continue
            bruto = bruto.rename(columns={c: str(c).strip().upper() for c in bruto.columns})
            cols = {c: c for c in bruto.columns}
            anio_c = next((cols.get(k) for k in ("YR", "YEAR") if k in cols), None)
            sea_c = next((cols.get(k) for k in ("SEAS", "SEASON") if k in cols), None)
            anom_c = next((cols.get(k) for k in ("ANOM", "ANO") if k in cols), None)
            if not (anio_c and sea_c and anom_c):
                continue
            for _, r in bruto.iterrows():
                try:
                    anio = int(r[anio_c]); anom = float(r[anom_c])
                except (TypeError, ValueError):
                    continue
                mes = central.get(str(r[sea_c]).strip().upper())
                if mes is None or not np.isfinite(anom):
                    continue
                filas.append({"Mes": f"{anio}-{mes:02d}", "ONI": anom,
                              "Estacion": str(r[sea_c]).strip().upper()})
        else:                                                     # PSL: año + 12 valores mensuales
            for linea in txt.splitlines():
                partes = linea.split()
                if len(partes) != 13 or not partes[0][:4].isdigit():
                    continue
                anio = int(partes[0][:4])
                for mes, val in enumerate(partes[1:], start=1):
                    try:
                        v = float(val)
                    except ValueError:
                        continue
                    if v > -90:                                   # PSL marca -99.99 los huecos
                        filas.append({"Mes": f"{anio}-{mes:02d}", "ONI": v, "Estacion": "PSL"})
        if filas:
            df = pd.DataFrame(filas).dropna(subset=["ONI"]).sort_values("Mes").drop_duplicates("Mes")
            df = df.reset_index(drop=True)
            try:
                df.assign(Fecha=pd.to_datetime(df["Mes"] + "-01")).to_csv(ONI_SEED, index=False)
                bitacora(f"ONI NOAA actualizado: {len(df)} meses (último {df['Mes'].iloc[-1]} = "
                         f"{df['ONI'].iloc[-1]:+.2f} °C)")
            except OSError:
                bitacora("ONI descargado pero el disco está de solo lectura: uso solo memoria", "warn")
            return df[["Mes", "ONI"]]
    return leer_oni_csv()


def parse_oni_noaa(bruto: pd.DataFrame) -> pd.DataFrame:
    """Normaliza cualquier formato ONI (Mes/ONI, Fecha/ONI o year/season/anom) → Mes, ONI."""
    if bruto is None or bruto.empty:
        return pd.DataFrame(columns=["Mes", "ONI"])
    df = bruto.copy()
    if {"Mes", "ONI"} <= set(df.columns):
        return df[["Mes", "ONI"]].dropna().sort_values("Mes").reset_index(drop=True)
    if {"Fecha", "ONI"} <= set(df.columns):
        out = pd.DataFrame({"Mes": pd.to_datetime(df["Fecha"]).dt.strftime("%Y-%m"),
                            "ONI": pd.to_numeric(df["ONI"], errors="coerce")})
        return out.dropna().sort_values("Mes").reset_index(drop=True)
    MAPA = {"DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
            "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12}
    if {"year", "season", "anom"} <= set(df.columns):
        df["mes_num"] = df["season"].astype(str).str.strip().str.upper().map(MAPA)
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
        df["anom"] = pd.to_numeric(df["anom"], errors="coerce")
        df = df.dropna(subset=["year", "mes_num", "anom"])
        out = pd.DataFrame({"Mes": df["year"].astype(int).astype(str) + "-"
                            + df["mes_num"].astype(int).map(lambda m: f"{m:02d}"),
                            "ONI": df["anom"]})
        return out.drop_duplicates("Mes").sort_values("Mes").reset_index(drop=True)
    return pd.DataFrame(columns=["Mes", "ONI"])


def clasificar_fase(oni: pd.Series, umbral: float = UMBRAL_NINO) -> pd.Series:
    return pd.Series(np.where(oni >= umbral, "El Niño", np.where(oni <= -umbral, "La Niña", "Neutral")),
                     index=oni.index, dtype="object")


def fuerza_evento(oni: pd.Series) -> tuple[float, str]:
    if oni is None or oni.empty or not np.isfinite(oni).any():
        return float("nan"), "—"
    p = float(oni.max()) if oni.max() >= 0 else float(-oni.min())
    etiqueta = ("Muy fuerte (≥2.0)" if p >= 2.0 else "Fuerte (1.5–1.99)" if p >= 1.5
                else "Moderado (1.2–1.49)" if p >= 1.2 else "Débil (<1.2)")
    return p, etiqueta


def detectar_eventos_enso(nino: pd.DataFrame, min_meses: int = 5) -> pd.DataFrame:
    """Agrupa meses consecutivos de la misma fase (|ONI| ≥ 0.5) → tabla de eventos."""
    if nino is None or nino.empty or "Fase" not in nino.columns:
        return pd.DataFrame()
    d = nino.copy()
    d["Mes"] = pd.PeriodIndex(d["Mes"].astype(str), freq="M")
    d = d.sort_values("Mes").reset_index(drop=True)
    d["idx_anterior"] = d["Mes"].diff().dt.days if hasattr(d["Mes"].diff(), "dt") else None
    delta = d["Mes"].astype("int64").diff()
    nuevo = (d["Fase"] != d["Fase"].shift(1)) | (delta > 1)
    grupo = nuevo.cumsum()
    filas = []
    for _, g in d.loc[d["Fase"] != "Neutral"].groupby(grupo):
        dur = len(g)
        pico, etiqueta = fuerza_evento(g["ONI"])
        if dur < min_meses:
            continue
        filas.append({"Fase": g["Fase"].iloc[0], "Inicio": str(g["Mes"].min()), "Fin": str(g["Mes"].max()),
                      "Duración_meses": dur, "Pico_ONI": round(pico, 2), "Intensidad": etiqueta,
                      "ONI_promedio": round(float(g["ONI"].mean()), 2)})
    out = pd.DataFrame(filas)
    if not out.empty:
        out = out.sort_values("Inicio").reset_index(drop=True)
        out.insert(0, "#", range(1, len(out) + 1))
    return out


def serie_mensual_desde_crudos(prefijos: dict[str, str], ini: dt.date, fin: dt.date,
                               cen_mw_promedio: float | None = None) -> pd.DataFrame:
    """Agrega los CSV de `data/raw` en medias mensuales (mismas fórmulas del notebook v3).

    Se usa para alargar la serie histórica con lo ya descargado (sin tocar la API):
    claves 'aportes' y 'embalses' vienen como % o fracción y 'precio' en COP/kWh.
    """
    filas: dict[str, dict[str, float]] = {}
    for clave, prefijo in prefijos.items():
        for ruta in sorted(RAW_DIR.glob(f"{prefijo}_*.csv")):
            try:
                bruto = pd.read_csv(ruta)
            except Exception:                                     # noqa: BLE001
                continue
            if "Date" not in bruto.columns:
                continue
            horas = columnas_horarias(bruto)
            if horas:                                             # horaria → media de las 24 h
                num = bruto[horas].apply(pd.to_numeric, errors="coerce")
                bruto["_v"] = num.mean(axis=1)
            else:                                                 # diaria → columna Value
                col = detectar_columna_valor_diaria(bruto)
                if col is None:
                    continue
                bruto["_v"] = pd.to_numeric(bruto[col], errors="coerce")
            fechas = pd.to_datetime(bruto["Date"], errors="coerce")
            ok = fechas.notna() & bruto["_v"].notna()
            bruto = bruto.loc[ok].copy()
            if bruto.empty:
                continue
            bruto["Mes"] = fechas[ok].dt.to_period("M").astype(str)
            bruto["Dia"] = fechas[ok].dt.day
            if clave in ("aportes", "embalses"):
                med = float(np.nanmedian(bruto["_v"]))
                if np.isfinite(med) and abs(med) <= 2.0:          # XM la manda como fracción
                    bruto["_v"] = bruto["_v"] * 100.0
            for mes, g in bruto.groupby("Mes"):
                destino = filas.setdefault(str(mes), {})
                media = float(g["_v"].mean())
                if clave == "aportes":
                    destino["Aportes_Pct"] = media
                    dias = int(g["Dia"].nunique())
                    destino["dias_aportes"] = dias
                    if cen_mw_promedio:                            # índice notebook, mm equivalentes
                        destino["Aportes_mm_equiv"] = media / 100.0 * cen_mw_promedio * 86.4 * dias
                elif clave == "embalses":
                    destino["Embalses_Pct"] = media
                elif clave == "precio":
                    destino["Precio_Ponderado_COP"] = media
    if not filas:
        return pd.DataFrame()
    out = pd.DataFrame.from_dict(filas, orient="index").rename_axis("Mes").reset_index()
    return out.sort_values("Mes").reset_index(drop=True)


def meses_semilla_por_defecto() -> int:
    """Meses que la app baja de la API para sembrar la serie del Niño si falta la semilla.

    Se cambia con la variable de entorno APP_MANUEL_NINO_MESES (1-24). Más meses = serie
    histórica más larga en la pestaña El Niño, pero más descargas en el primer arranque.
    """
    try:
        n = int(os.environ.get("APP_MANUEL_NINO_MESES", "4"))
    except (TypeError, ValueError):
        n = 4
    return max(1, min(n, 24))


def sembrar_nino_local(meses: int | None = None) -> int:
    """Baja las 3 series diarias ligeras del ENSO para los últimos `meses` meses y las cachea.

    Se usa SOLO si `data/reference/nino_mensual.csv` no existe (p. ej. descarga suelta de app.py):
    así la pestaña El Niño tiene historia aunque nadie haya ejecutado `tools/build_seeds.py`.
    Devuelve el número de filas agregadas.
    """
    meses = meses_semilla_por_defecto() if meses is None else max(1, int(meses))
    fin = _hoy()
    ini = (fin - dt.timedelta(days=30 * meses))
    bajadas = 0
    for clave, m in (("aportes", METRICAS_V2["PorcApor_Sistema"]),
                     ("embalses", METRICAS_V2["PorcVoluUtilDiar_Sistema"]),
                     ("precio", METRICAS_V2["PPPrecBolsNaci_Sistema"])):
        try:
            df, origen = descargar_metrica(m, ini, fin, usar_cache=True, forzar=False, pausa=0.15)
        except Exception as exc:                                  # noqa: BLE001
            bitacora(f"siembra ENSO {m.metric_id}: falló ({str(exc)[:110]})", "warn")
            continue
        bajadas += len(df)
        bitacora(f"siembra ENSO {m.metric_id}: {len(df)} filas desde {ini} ({origen})")
    return bajadas


def construir_nino_mensual(on_path: Path | None = None, forzar_recarga: bool = False,
                           modo: str = "auto", meses_semilla: int | None = None) -> dict[str, Any]:
    """nino_mensual.csv = hidrometeorología 2015→ + ONI + fase + lag. Se incrementa en local."""
    nota = ""
    hist = pd.DataFrame()
    if NINO_MENSUAL.exists():
        try:
            hist = pd.read_csv(NINO_MENSUAL)
        except Exception:                                         # noqa: BLE001
            hist = pd.DataFrame()
    if hist.empty:
        # No hay semilla versionada (típico al copiar solo app.py): agregamos lo que ya esté en
        # data/raw y, si hay red, bajamos los últimos `meses_semilla` meses de las 3 series ligeras.
        n_meses = meses_semilla_por_defecto() if meses_semilla is None else max(1, int(meses_semilla))
        if modo in ("auto", "api"):
            bitacora(f"sembrando serie ENSO: bajando {n_meses} meses de PorcApor/PorcVoluUtilDiar/"
                     f"PPPrecBolsNaci (solo la primera vez; queda en data/raw y data/reference)")
            try:
                n_filas = sembrar_nino_local(n_meses)
                if not n_filas:
                    bitacora("siembra ENSO: la API no devolvió filas (¿sin red?)", "warn")
            except Exception as exc:                              # noqa: BLE001
                bitacora(f"siembra ENSO no completada: {str(exc)[:120]}", "warn")
        hist = serie_mensual_desde_crudos(_PREFIJOS_NINO, dt.date(2015, 1, 1), _hoy())
        if hist.empty:
            nota = ("Sin `data/reference/nino_mensual.csv` y sin red para sembrarlo: la pestaña "
                    "El Niño solo mostrará el ONI de NOAA. Corre "
                    "`python tools\\build_seeds.py nino` (una vez) para la serie 2015→ completa.")
            bitacora(nota, "warn")
        else:
            bitacora(f"Serie ENSO sembrada en local: {len(hist)} meses (sin semilla versionada; "
                     f"para 2015→ ejecuta tools/build_seeds.py nino)")
    oni_bruto = None
    if forzar_recarga or not ONI_SEED.exists():
        oni_bruto = descargar_oni_noaa()
    if oni_bruto is None:
        oni_bruto = leer_oni_csv()
    if oni_bruto is None:
        return {"df": hist, "eventos": detectar_eventos_enso(_asegurar_fase(hist)),
                "estado": None, "nota": "Sin serie ONI (falló NOAA y no hay reference/oni_noaa.csv). "
                                        "Incluí el archivo en el repo o ejecuta tools/build_seeds.py oni."}
    oni = parse_oni_noaa(oni_bruto)
    if not hist.empty and "Mes" in hist.columns:
        base = hist.copy()
        if str(base["Mes"].max()) < str(oni["Mes"].max()):
            base = base.merge(serie_mensual_desde_crudos(_PREFIJOS_NINO, dt.date(2015, 1, 1), _hoy()),
                              on="Mes", how="outer")
    else:
        base = serie_mensual_desde_crudos(_PREFIJOS_NINO, dt.date(2015, 1, 1), _hoy())
    if base is None or base.empty:
        base = pd.DataFrame(columns=["Mes"])
    if "Mes" not in base.columns:
        base["Mes"] = pd.NA
    base = base.dropna(subset=["Mes"])
    base = base.merge(oni, on="Mes", how="outer")
    base = base.sort_values("Mes").reset_index(drop=True)
    base["Fase"] = clasificar_fase(base["ONI"].ffill() if base["ONI"].isna().any() else base["ONI"])
    if base["ONI"].isna().any():
        base.loc[base["ONI"].isna(), "Fase"] = "Sin ONI"
    base["Mes_pd"] = pd.PeriodIndex(base["Mes"].astype(str), freq="M")
    base = base.sort_values("Mes_pd").reset_index(drop=True)
    for lag in LAGS_MES:
        base[f"ONI_lag{lag}"] = base["ONI"].shift(lag)
    if not base.empty:
        ult = base["Mes_pd"].max()
        ult_mes = str(ult)
        ult_oni = float(base.loc[base["Mes"] == ult_mes, "ONI"].iloc[0])
        base.loc[base["Mes"] == ult_mes, "Es_Ultimo_Mes"] = True
        nota = (f"Último mes con datos: {ult_mes} · ONI {ult_oni:+.2f} °C · "
                f"{'El Niño activo' if ult_oni >= UMBRAL_NINO else 'Niña' if ult_oni <= -UMBRAL_NINO else 'Neutral'}")
        base["Es_Ultimo_Mes"] = base["Es_Ultimo_Mes"].fillna(False)
    eventos = detectar_eventos_enso(base)
    en_curso = None
    if not eventos.empty:
        ultimo_evento = eventos.iloc[-1]
        if ultimo_evento["Fase"] == "El Niño" and str(ultimo_evento["Fin"]) >= str(base["Mes"].max()):
            en_curso = ultimo_evento
    return {"df": base, "eventos": eventos, "estado": en_curso, "nota": nota, "oni_bruto": oni_bruto}


def _asegurar_fase(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty or "Fase" in df.columns:
        return df if df is not None else pd.DataFrame()
    out = df.copy()
    if "ONI" in out.columns:
        out["Fase"] = clasificar_fase(out["ONI"])
    return out


def estado_enso_mes_actual(nino: pd.DataFrame) -> dict[str, Any]:
    """Resumen del estado ENSO en el mes de corte (para el semáforo/banner)."""
    if nino is None or nino.empty or "ONI" not in nino.columns:
        return {}
    d = nino.copy()
    d["Mes_pd"] = pd.PeriodIndex(d["Mes"].astype(str), freq="M")
    d = d.sort_values("Mes_pd")
    ult = d.iloc[-1]
    oni = float(ult.get("ONI", np.nan))
    fase = ult.get("Fase", "—")
    # fuerza en curso: máximo ONI del evento activo
    pico = oni
    if fase == "El Niño":
        i = len(d) - 1
        while i > 0 and d.iloc[i - 1].get("Fase") == "El Niño" \
                and (d["Mes_pd"].iloc[i] - d["Mes_pd"].iloc[i - 1]).n == 1:
            i -= 1
        pico = float(d["ONI"].iloc[i:len(d)].max())
    return {"mes": str(d["Mes_pd"].iloc[-1]), "oni": oni, "pico": pico, "fase": fase,
            "serie_meses": int(len(d)), "inicio_evento": str(d["Mes_pd"].iloc[i]) if fase == "El Niño" else None}


def tabla_impacto_enso(df: pd.DataFrame, variables: list[str], min_obs: int = 3) -> pd.DataFrame:
    """Media de cada variable por fase + delta Niño-Neutral + correlación con ONI."""
    if df is None or df.empty:
        return pd.DataFrame()
    filas = []
    for var in variables:
        if var not in df.columns:
            continue
        sub = df[["Fase", var]].dropna()
        if sub.empty:
            continue
        prom = {f: float(sub.loc[sub["Fase"] == f, var].mean()) for f in ("El Niño", "La Niña", "Neutral")}
        dif = prom.get("El Niño", np.nan) - prom.get("Neutral", np.nan)
        pct = (100 * dif / prom["Neutral"]) if prom.get("Neutral") else np.nan
        r = float(df[[var, "ONI"]].dropna().corr().iloc[0, 1]) if len(df[[var, "ONI"]].dropna()) > 4 else np.nan
        filas.append({"variable": var, "n_El_Nino": int((sub["Fase"] == "El Niño").sum()),
                      "media_Neutral": prom.get("Neutral", np.nan),
                      "media_El_Nino": prom.get("El Niño", np.nan),
                      "media_La_Nina": prom.get("La Niña", np.nan),
                      "delta_El_Nino_vs_Neutral": dif, "delta_pct": pct, "corr_ONI": r})
    out = pd.DataFrame(filas)
    if not out.empty:
        out["relevante"] = out["n_El_Nino"] >= min_obs
    return out



def _hoy() -> dt.date:
    """Fecha de hoy en el equipo que ejecuta la app (las ventanas restan el rezago de XM).

    `construir_contexto` toma `fin = _hoy() - 1 día` porque Bienda publica el día D al
    día D+1; `sembrar_*` y la sonda de disponibilidad usan `_hoy()` a secas.
    """
    return dt.date.today()


def metricas_seleccionadas(opciones: dict[str, bool]) -> list[Metrica]:
    """Construye la lista de métricas a consultar (METRICAS_API / _V2 / _V3 / _V4 del notebook)."""
    tabla = {**METRICAS_V2, **METRICAS_V3, **METRICAS_V4}
    sel = [tabla[k] for k, v in opciones.items() if v and k in tabla]
    vistos: set[str] = set()
    out = []
    for m in sel + list(CATALOGOS.values()):
        if m.metric_id in vistos:
            continue
        vistos.add(m.metric_id)
        out.append(m)
    return out


def _concat_parts(parts: list[pd.DataFrame]) -> pd.DataFrame:
    parts = [p for p in parts if p is not None and not p.empty]
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def procesar_todas_las_metricas(opciones: dict[str, bool]) -> list[dict[str, Any]]:
    """Reemplazo del bucle `for m in METRICAS_API: pd.DataFrame.from_records(...)` del notebook."""
    return [{"metrica": m.nombre, "metric_id": m.metric_id, "entidad": m.entity, "unidad": m.unidad,
             "descripcion": m.desc, "peso": m.peso, "rezago_meses": m.retraso_meses}
            for m in metricas_seleccionadas(opciones)]


def construir_contexto(dias: int, opciones: dict[str, bool], modo: str = "auto",
                       progreso=None, incluir_provisionales: bool = False) -> dict[str, Any]:
    """Descarga + ETL completo. Devuelve `ctx` con todas las tablas del notebook.

    modo: 'auto' | 'api' | 'cache' | 'offline'  (offline = solo data/raw y data/reference).
    """
    etapa_actual = {"v": ETAPAS["V1"][0]}

    progreso = progreso or _PROGRESO_ACTIVO[0]

    def hitos(txt: str, frac: float | None = None, etapa: str | None = None,
              celda: int | tuple[int, int] | None = None):
        """Hito del pipeline → bitácora + panel de progreso (si hay).

        `etapa` es la clave de `ETAPAS` ('V1'..'V4','OK'): al cambiarla, la UI anuncia en qué
        capa del notebook va y qué tipo de dato está tocando en ese momento. `celda` (o
        `(inicio, fin)`) es el ancla dentro de `01_ETL_exploracion_v1.json`: se imprime en el
        progreso para que se pueda seguir celda por celda qué se está ejecutando.
        """
        if etapa and etapa in ETAPAS:
            rango = celdas_de_etapa(etapa)
            etapa_actual["v"] = (f"{ETAPAS[etapa][0]} — {ETAPAS[etapa][1]}"
                                 + (f" · notebook {rango}" if rango else ""))
        if celda is not None:
            txt = f"[nb {'celda %d' % celda if isinstance(celda, int) else 'celdas %d-%d' % tuple(celda)}] {txt}"
        bitacora(txt, "info")
        if progreso:
            try:
                progreso(frac if frac is not None else 0.0, txt, etapa_actual["v"])
            except Exception:                                     # noqa: BLE001
                pass

    fin = _hoy() - dt.timedelta(days=1)
    ini = fin - dt.timedelta(days=dias - 1)
    hitos(f"Ventana pedida: {ini} → {fin} ({dias} días) · modo {modo}", 0.02)
    modo_descarga = {"api": "api", "auto": "auto", "cache": "cache", "offline": "offline"}[modo]
    sonda = modo in ("api", "auto")

    res: dict[str, dict[str, Any]] = {}
    # 1)+2) catálogos (Metadata → dimensiones) y métricas del mercado, EN PARALELO.
    # Seriales eran ~17 viajes de red uno tras otro: eso era lo que se veía como "app congelada".
    tareas = metricas_seleccionadas(opciones)            # ya incluye los 3 catálogos, sin duplicados
    orden = [m.nombre for m in tareas]
    if modo_descarga == "offline":
        for m in tareas:
            res[m.nombre] = {"metrica": m.nombre, "metric_id": m.metric_id, "entity": m.entity,
                             "filas": 0, "origen": "offline", "inicio": ini, "fin": fin,
                             "nota": "modo sin conexión: la métrica no se carga", "ok": False}
        hitos(f"Modo Referencia: se omiten {len(tareas)} consultas y se trabaja con data/reference", 0.5, "V2")
    else:
        total = max(1, len(tareas))
        contador = {"n": 0, "lock": threading.Lock()}

        def _una(m: Metrica) -> tuple[str, dict[str, Any]]:
            es_cat = m.tipo == "list"
            # los catálogos van sin sonda de rezago (son series completas) y respetan el modo elegido
            r = descargar_ventana(m, ini, fin, modo=("api" if modo_descarga == "api" else modo_descarga),
                                  forzar=(modo == "api"), sonda=(sonda and not es_cat))
            if not es_cat and not r.get("ok"):
                time.sleep(0.6)                    # el 503 de XM suele ser transitorio
                r = descargar_ventana(m, ini, fin, modo=modo_descarga, forzar=False, sonda=False)
            with contador["lock"]:
                contador["n"] += 1
                n = contador["n"]
            notas = f" · {r['nota']}" if r.get("nota") else ""
            hitos(f"[{n}/{total}] {m.metric_id}/{m.entity} · {int(r.get('filas') or 0):,} filas · "
                  f"{r.get('origen', '—')}{notas}", 0.04 + 0.46 * n / total, "V1", celda=(8, 11))
            return m.nombre, r

        hitos(f"Consultando {total} feeds en paralelo (5 hilos): API pública de XM y, si ya existe, "
              f"el CSV de data/raw", 0.03, "V1", celda=(7, 20))
        try:
            obreros = max(1, min(int(os.environ.get("APP_MANUEL_OBREROS", "5") or 5), total))
            with _fut.ThreadPoolExecutor(max_workers=obreros, thread_name_prefix="xm") as ex:
                salidas = list(ex.map(_una, tareas))
        except Exception as exc:                                   # noqa: BLE001
            bitacora(f"El paralelismo falló ({type(exc).__name__}: {str(exc)[:120]}); se repite en serie", "warn")
            hitos("Descarga serial de respaldo", 0.05, "V1")
            salidas = [_una(m) for m in tareas]
        fuera = dict(salidas)
        res.update({nom: fuera[nom] for nom in orden if nom in fuera})
    # 2b) auditoría de completitud ANTES de cualquier agregado: XM publica el día D en D+1/D+2
    #     y las primeras entregas llegan con una fracción del día. Sin este paso, el último día
    #     aparece como "la demanda cayó 75 %" y el balance (gen − dem) se infla +200 GWh.
    res, prov_dias = podar_dias_provisionales(res, incluir=bool(incluir_provisionales),
                                              progreso=progreso)
    fin_efectiva = fin
    for _nom in ("DemaReal_Sistema", "Gene_Sistema", "PrecBolsNaci_Sistema"):
        _df = res.get(_nom, {}).get("df", pd.DataFrame()) if isinstance(res.get(_nom), dict) else pd.DataFrame()
        if isinstance(_df, pd.DataFrame) and not _df.empty and "Date" in _df.columns:
            _mx = pd.to_datetime(_df["Date"], errors="coerce").max()
            if pd.notna(_mx):
                fin_efectiva = min(fin_efectiva, _mx.date())
                break
    if fin_efectiva != fin or not prov_dias.empty:
        hitos(f"Último día con datos cerrados: {fin_efectiva} (la ventana pedía hasta {fin}; "
              f"{len(prov_dias)} día(s) siguen preliminares en XM)", 0.56, "V2")
    hitos("Normalizando y uniendo tablas (wide→long, unidades, 24 h por día)…", 0.58, "V2",
          celda=(59, 60))

    # --------------------------- ETL ------------------------------------------------
    def pct_o_fraccion(df: pd.DataFrame, col: str) -> pd.DataFrame:
        """XM manda PorcApor/PorcVoluUtilDiar como fracción (0.68) → escalar a % solo si hace falta."""
        if df is None or df.empty or col not in df.columns:
            return df if df is not None else pd.DataFrame()
        out = df.copy()
        med = float(np.nanmedian(pd.to_numeric(out[col], errors="coerce"))) if out[col].notna().any() else np.nan
        if np.isfinite(med) and abs(med) <= 2.0:
            out[col] = out[col] * 100.0
            bitacora(f"{col}: detectada fracción (mediana {med:.3f}) → convertida a % (×100)", "info")
        return out

    gen_raw = res.get("Gene_Sistema", {}).get("df", pd.DataFrame())
    if gen_raw is None or (hasattr(gen_raw, "empty") and gen_raw.empty):
        gen_raw = res.get("Gene_Recurso", {}).get("df", pd.DataFrame())
    if gen_raw is None:
        gen_raw = pd.DataFrame()
    gen = wide_to_long(gen_raw, "Generacion_kWh", codigo_nombre="Codigo_Planta")
    dim_raw = res.get("ListadoRecursos", {}).get("df", pd.DataFrame())
    dim = preparar_dim_plantas(dim_raw) if isinstance(dim_raw, pd.DataFrame) else pd.DataFrame()
    gen_enr = enriquecer_generacion(gen, dim)
    tec_raw = res.get("Gene_Recurso", {}).get("df", pd.DataFrame())
    gen_tec = (wide_to_long(tec_raw, "Generacion_kWh", codigo_nombre="Codigo_Planta")
               if isinstance(tec_raw, pd.DataFrame) and not tec_raw.empty else pd.DataFrame())

    dem = daily_to_long(res.get("DemaReal_Sistema", {}).get("df", pd.DataFrame()), "Demanda_MWh")
    dem_h = wide_to_long(res.get("DemaReal_Sistema", {}).get("df", pd.DataFrame()), "Demanda_MW",
                         codigo_nombre="Codigo")
    emb = pct_o_fraccion(daily_to_long(res.get("PorcVoluUtilDiar_Sistema", {}).get("df", pd.DataFrame()),
                                       "Volumen_Pct"), "Volumen_Pct")
    apo_energia = daily_to_long(res.get("AporEner_Sistema", {}).get("df", pd.DataFrame()),
                                "Aportes_kWh")
    if not apo_energia.empty:
        apo_energia["Aportes_GWh"] = apo_energia["Aportes_kWh"] / 1e6
    apo_pct = pct_o_fraccion(daily_to_long(res.get("PorcApor_Sistema", {}).get("df", pd.DataFrame()),
                                           "Aportes_Pct"), "Aportes_Pct")
    apo = apo_pct.copy()
    if not apo_energia.empty:
        apo = apo.merge(apo_energia[["Fecha", "Aportes_GWh"]], on="Fecha", how="outer")
    esc = daily_to_long(res.get("PrecEsca_Sistema", {}).get("df", pd.DataFrame()), "Precio_COP_kWh")
    precio_pond = daily_to_long(res.get("PPPrecBolsNaci_Sistema", {}).get("df", pd.DataFrame()),
                                "Precio_Ponderado_COP_kWh")
    precio_h = wide_to_long(res.get("PrecBolsNaci_Sistema", {}).get("df", pd.DataFrame()),
                            "Precio_Bolsa_COP_kWh", codigo_nombre="Codigo")
    cen_recurso = daily_to_long_recurso(res.get("CapEfecNeta_Recurso", {}).get("df", pd.DataFrame()),
                                        "Potencia_Confiable_kW")
    dema_max = daily_to_long(res.get("DemaMaxPot_Sistema", {}).get("df", pd.DataFrame()), "Demanda_MW")
    if not dema_max.empty:
        med = float(np.nanmedian(dema_max["Demanda_MW"])) if dema_max["Demanda_MW"].notna().any() else np.nan
        if np.isfinite(med) and med > 1e5:          # vendría en kW → pasar a MW
            dema_max["Demanda_MW"] /= 1e3
    disp = pd.DataFrame()
    disp_raw = res.get("DispoCome_Recurso", {}).get("df", pd.DataFrame())
    if isinstance(disp_raw, pd.DataFrame) and not disp_raw.empty:
        disp_h = wide_to_long(disp_raw, "Disp_kW", codigo_nombre="Codigo_Planta")
        if not disp_h.empty:
            disp = (disp_h.groupby(["Fecha", "Hora"], as_index=False)["Disp_kW"].sum()
                    .groupby("Fecha", as_index=False)["Disp_kW"].mean()
                    .rename(columns={"Disp_kW": "Disp_MW"}))
            disp["Disp_MW"] = disp["Disp_MW"] / 1e3
            bitacora(f"DispoCome: {len(disp_h):,} filas horario-planta → {len(disp)} días (media de la "
                     f"suma horaria, kW→MW)")
    emis = wide_to_long_combustible(res.get("EmisionesCO2_RecursoComb", {}).get("df", pd.DataFrame()), "tCO2")
    comb = wide_to_long_combustible(res.get("ConsCombustibleMBTU_Recurso", {}).get("df", pd.DataFrame()),
                                    "Consumo_Combustible_MBTU")
    cm = wide_to_long(res.get("CostMargDesp_Sistema", {}).get("df", pd.DataFrame()),
                      "Costo_Marginal_COP_kWh", codigo_nombre="Codigo")
    fe_raw = res.get("factorEmisionCO2e_Sistema", {}).get("df", pd.DataFrame())
    fe_h = (wide_to_long(fe_raw, "Factor_Emision_gCO2e_kWh", codigo_nombre="Codigo")
            if isinstance(fe_raw, pd.DataFrame) and not fe_raw.empty else pd.DataFrame())
    fe_dia = (fe_h.groupby("Fecha", as_index=False)["Factor_Emision_gCO2e_kWh"].mean()
              if fe_h is not None and not fe_h.empty else pd.DataFrame())

    # sistema horario (equivalente a la celda v2: join demanda/precio/embalses/escasez)
    sistema = pd.DataFrame()
    if not dem_h.empty:
        sistema = dem_h.copy()
        sistema["Demanda_MW"] = pd.to_numeric(sistema["Demanda_MW"], errors="coerce") / 1e3
        if not cm.empty:
            sistema = sistema.merge(cm[["Timestamp", "Costo_Marginal_COP_kWh"]], on="Timestamp", how="left")
        else:
            sistema["Costo_Marginal_COP_kWh"] = np.nan
        if not precio_h.empty:
            sistema = sistema.merge(precio_h[["Timestamp", "Precio_Bolsa_COP_kWh"]], on="Timestamp", how="left")
        if not esc.empty:
            e = esc.copy(); e["Fecha"] = pd.to_datetime(e["Fecha"])
            sistema = sistema.merge(e.rename(columns={"Precio_COP_kWh": "Precio_Escasez_COP_kWh"})
                                    [["Fecha", "Precio_Escasez_COP_kWh"]], on="Fecha", how="left")
        if not emb.empty:
            b = emb.copy(); b["Fecha"] = pd.to_datetime(b["Fecha"])
            sistema = sistema.merge(b.rename(columns={"Volumen_Pct": "Embalses_Pct"})[["Fecha", "Embalses_Pct"]],
                                    on="Fecha", how="left")
        if not apo_pct.empty:
            a = apo_pct.copy(); a["Fecha"] = pd.to_datetime(a["Fecha"])
            sistema = sistema.merge(a[["Fecha", "Aportes_Pct"]], on="Fecha", how="left")
        if not gen_enr.empty:
            g = gen_enr.copy()
            g["Generacion_MW"] = pd.to_numeric(g["Generacion_kWh"], errors="coerce") / 1e3
            gg = g.groupby(["Timestamp", "Tecnologia"])["Generacion_MW"].sum().reset_index()
            piv = gg.pivot_table(index="Timestamp", columns="Tecnologia", values="Generacion_MW",
                                 aggfunc="sum", fill_value=0.0)
            piv.columns = [f"Gen_{c}" for c in piv.columns]
            sistema = sistema.merge(piv.reset_index(), on="Timestamp", how="left")
        sistema, rep = verificar_y_corregir_integridad(sistema)
        sistema["Fecha"] = pd.to_datetime(sistema["Timestamp"]).dt.date
    elif not gen_enr.empty:
        sistema = gen_enr.groupby(["Fecha", "Hora", "Timestamp"], as_index=False)["Generacion_kWh"].sum()
        sistema = sistema.rename(columns={"Generacion_kWh": "Generacion_MW"})
        sistema["Demanda_MW"] = np.nan
        sistema["Costo_Marginal_COP_kWh"] = np.nan

    dm = dema_max.copy()
    if not dm.empty:
        dm["Fecha"] = pd.to_datetime(dm["Fecha"])
    if not sistema.empty and "Demanda_MW" in sistema.columns:
        dmr = (sistema.groupby("Fecha", as_index=False)["Demanda_MW"].max()
               .rename(columns={"Demanda_MW": "Demanda_MW"}))
        dmr["Fecha"] = pd.to_datetime(dmr["Fecha"])
        if dm.empty:
            dm = dmr
            if not dm.empty:
                bitacora("Demanda máxima: XM aún no publica `DemaMaxPot` para la ventana; se usó el "
                         "máximo horario de `DemaReal` (demanda real) como sustituto del margen de reserva")
        else:
            dm = pd.concat([dm, dmr]).drop_duplicates("Fecha", keep="first").sort_values("Fecha")
    dema_max = dm if not dm.empty else dema_max
    # v4: disponibilidad
    indisp = sistema_v4 = pd.DataFrame()
    if not disp.empty and not cen_recurso.empty:
        cen_dia = cen_recurso.groupby("Fecha", as_index=False)["Potencia_Confiable_kW"].sum()
        cen_dia = cen_dia.rename(columns={"Potencia_Confiable_kW": "CEN_kW"})
        cen_dia["CEN_kW"] = cen_dia["CEN_kW"] / 1e3
        d = disp.copy()
        d["Fecha"] = pd.to_datetime(d["Fecha"]).dt.date
        cruce = d.merge(cen_dia, on="Fecha", how="inner")
        cruce["Indisponibilidad_pct"] = 100 * (1 - cruce["Disp_MW"] / cruce["CEN_kW"].replace(0, np.nan))
        cruce["Reserva_Operativa_MW"] = cruce["Disp_MW"] - (cruce.get("Demanda_MW", pd.Series(np.nan)))
        indisp = cruce
    elif not cen_recurso.empty and not dema_max.empty:  # proxy con DemaMaxPot/demanda real
        d = dema_max.copy(); d["Fecha"] = pd.to_datetime(d["Fecha"]).dt.date
        cen_dia = cen_recurso.groupby("Fecha", as_index=False)["Potencia_Confiable_kW"].sum()
        cen_dia["CEN_MW"] = pd.to_numeric(cen_dia.pop("Potencia_Confiable_kW")) / 1e3
        cruce = d.merge(cen_dia, on="Fecha", how="inner")
        cruce["Indisponibilidad_pct"] = 100 * (1 - cruce["Demanda_MW"] / cruce["CEN_MW"].replace(0, np.nan))
        cruce["Reserva_Operativa_MW"] = cruce["CEN_MW"] - cruce["Demanda_MW"]
        cruce = cruce.rename(columns={"Demanda_MW": "Demanda_MW_Dia"})
        indisp = cruce
    if not sistema.empty and "Demanda_MW" in sistema.columns and not cm.empty:
        sistema_v4 = sistema.copy()
        if cen_recurso is not None and not cen_recurso.empty:
            _cd = cen_recurso.copy()
            _cd["Fecha"] = pd.to_datetime(_cd["Fecha"]).dt.date
            _cen = _cd.groupby("Fecha", as_index=False)["Potencia_Confiable_kW"].sum()
            _cen["CEN_MW"] = pd.to_numeric(_cen.pop("Potencia_Confiable_kW")) / 1e3
            sistema_v4 = sistema_v4.merge(_cen, on="Fecha", how="left")
        else:
            sistema_v4["CEN_MW"] = np.nan
    resumen = resumen_diario(sistema, emb, apo_pct, esc, precio_pond)
    hitos("Cruce con dim_plantas, resúmenes diarios y validación (c61)…", 0.62, "V3")

    # factores de planta (usa la serie ENSO mensual si hay crudos; si no, solo la ventana)
    fp = factores_planta(gen_enr if not gen_enr.empty else gen_tec, cen_recurso, dim)
    cen_diario = resumen_capacidad(cen_recurso, dm if not dm.empty else None, dim)
    fp = factores_planta(gen_enr if not gen_enr.empty else gen_tec, cen_recurso, dim)
    emisiones_dia = agregar_emisiones_diarias(emis)
    if not emisiones_dia.empty and not comb.empty:
        c = comb.copy(); c["Fecha"] = pd.to_datetime(c["Fecha"]).dt.date
        por_dia = c.groupby("Fecha", as_index=False)["Consumo_Combustible_MBTU"].sum()
        emisiones_dia = emisiones_dia.merge(por_dia, on="Fecha", how="left")
    contexto_emisiones = {"fuente_intensidad": "sin datos", "col_energia": None}
    if not emisiones_dia.empty:
        emisiones_dia = emisiones_dia.rename(columns={"tCO2": "tCO2_XM"})
        if not emis.empty and "Codigo_Planta" in emis.columns:
            cobertura = (emis.assign(_d=pd.to_datetime(emis["Fecha"]).dt.date)
                         .groupby("_d")["Codigo_Planta"].nunique().rename("Recursos_reportados"))
            emisiones_dia = emisiones_dia.merge(
                cobertura.reset_index().rename(columns={"_d": "Fecha"}), on="Fecha", how="left")
        col_ene = next((c for c in ("Gen_TERMICA_GWh", "Generacion_Total_GWh", "Demanda_GWh")
                        if c in resumen.columns), None)
        contexto_emisiones["col_energia"] = col_ene
        if col_ene:
            emisiones_dia = calcular_intensidad_emision(emisiones_dia, resumen, col_ene)
            emisiones_dia = emisiones_dia.rename(columns={"Intensidad_tCO2_MWh": "Intensidad_ratio_MWh"})
            contexto_emisiones["fuente_intensidad"] = f"ratio tCO₂ XM ÷ {col_ene}"
        if not fe_dia.empty:
            f = fe_dia.copy()
            f["Fecha"] = pd.to_datetime(f["Fecha"]).dt.date
            emisiones_dia = emisiones_dia.merge(f[["Fecha", "Factor_Emision_gCO2e_kWh"]],
                                                on="Fecha", how="left")
            emisiones_dia["Intensidad_tCO2_MWh"] = (
                emisiones_dia["Factor_Emision_gCO2e_kWh"].astype(float) / 1e3)
            contexto_emisiones["fuente_intensidad"] = "factorEmisionCO2e (factor oficial XM)"
            bitacora(f"Intensidad del despacho: se usa `factorEmisionCO2e` de XM (media "
                     f"{emisiones_dia['Intensidad_tCO2_MWh'].mean():.3f} tCO₂e/MWh) porque "
                     f"`EmisionesCO2/RecursoComb` solo cubre parte del parque térmico")
        if "Intensidad_tCO2_MWh" in emisiones_dia:
            emisiones_dia["Banda_Emision"] = emisiones_dia["Intensidad_tCO2_MWh"].map(bandas_emision)
    cruce_v4 = cruzar_diario_v4(sistema_v4 if not sistema_v4.empty else sistema, indisp)
    correlaciones = pd.DataFrame()
    if not resumen.empty:
        cols = [c for c in ("Precio_Ponderado_COP_kWh", "Embalses_Pct", "Aportes_Pct",
                            "Participacion_Termica_pct", "Balance_GWh", "Demanda_GWh") if c in resumen]
        if len(cols) > 1:
            correlaciones = resumen[cols].corr()
    hallazgos = construir_hallazgos({"resumen_diario": resumen, "sistema_diario": pd.DataFrame(),
                                     "correlaciones": correlaciones, "gen_enriquecida": gen_enr,
                                     "dim_plantas": dim})
    hitos("Motor El Niño (ONI + fases + eventos, celdas 155-159)…", 0.70, "V4")
    nino_res = construir_nino_mensual(forzar_recarga=(modo in ("auto", "api")), modo=modo)
    nino_df = nino_res["df"]
    # el mes en curso (parcial) se incorpora desde las tablas diarias ya descargadas:
    if not nino_df.empty:
        mes_actual = f"{fin:%Y-%m}"
        ya = set(nino_df["Mes"].astype(str))
        fila_cur: dict[str, Any] = {"Mes": mes_actual}
        if not emb.empty:
            fila_cur["Embalses_Pct"] = float(emb["Volumen_Pct"].mean())
        if not apo_pct.empty:
            fila_cur["Aportes_Pct"] = float(apo_pct["Aportes_Pct"].mean())
        if not precio_pond.empty:
            fila_cur["Precio_Ponderado_COP"] = float(precio_pond["Precio_Ponderado_COP_kWh"].mean())
        elif not esc.empty:
            fila_cur["Precio_Ponderado_COP"] = float(esc["Precio_COP_kWh"].mean())
        if len(fila_cur) > 1 and mes_actual not in ya:
            nino_df = pd.concat([nino_df, pd.DataFrame([fila_cur])], ignore_index=True)
            nino_df = nino_df.sort_values("Mes").reset_index(drop=True)
            nino_df["Mes_pd"] = pd.PeriodIndex(nino_df["Mes"].astype(str), freq="M")
            nino_df["Es_Ultimo_Mes"] = nino_df["Mes_pd"] == nino_df["Mes_pd"].max()
            nino_df = nino_df.drop(columns=["Mes_pd"])
            bitacora(f"MES_ACTUAL: {mes_actual} añadido a la serie ENSO desde la ventana "
                     f"(embalses {fila_cur.get('Embalses_Pct', float('nan')):.1f} %, aportes "
                     f"{fila_cur.get('Aportes_Pct', float('nan')):.1f} %, precio "
                     f"{fila_cur.get('Precio_Ponderado_COP', float('nan')):,.0f} COP/kWh)")
    calidad = validar_tablas_analiticas({
        "gen": gen, "sistema": sistema, "costo_marginal": cm, "embalses": emb, "aportes": apo_energia,
        "aportes_pct": apo_pct, "emisiones": emis, "cen_recurso": cen_recurso, "resumen": resumen})
    hitos(f"Validación de tablas analíticas (celda 61 del notebook): {len(calidad)} tablas revisadas · "
          f"{int((calidad['fuera_rango'] > 0).sum()) if not calidad.empty else 0} fuera de rango · "
          f"{int((calidad['nulos_valor'] > 0).sum()) if not calidad.empty else 0} con nulos "
          f"estructurales (planta/hora que no reporta)", 0.79, "V3", celda=61)
    hitos("Composición de tablas analíticas y v3/v4…", 0.80, "V4", celda=(120, 212))
    n34 = descargar_nino34(forzar=(modo == "api"))
    nino_df = anadir_fase_operativa(nino_df, n34)
    eventos = detectar_eventos_enso(nino_df) if nino_df is not None and not nino_df.empty \
        else nino_res.get("eventos", pd.DataFrame())
    impacto = tabla_impacto_enso(
        nino_df, [v for v in ("Embalses_Pct", "Aportes_Pct", "Precio_Ponderado_COP", "Nino1_2",
                              "Nino3_4") if nino_df is not None and not nino_df.empty and v in nino_df.columns])

    # serie ENSO-económica v4 (mensual): seed + mes en curso
    v4_serie = pd.DataFrame()
    if V4_MENSUAL.exists():
        try:
            v4_serie = pd.read_csv(V4_MENSUAL)
        except Exception:                                         # noqa: BLE001
            v4_serie = pd.DataFrame()
    if not v4_serie.empty and not cen_diario.empty:
        cen_prom = float(pd.to_numeric(cen_diario["CEN_Total_MW"], errors="coerce").mean())
        nino_df["CEN_MW_promedio"] = cen_prom
    # ★ sobre los boxplots: últimos valores de la ventana (margen real si DispoCome activo)
    extras_cur = {}
    if not resumen.empty:
        extras_cur["Precio_Ponderado_COP_kWh"] = float(resumen["Precio_Ponderado_COP_kWh"].mean()) \
            if "Precio_Ponderado_COP_kWh" in resumen else None
        extras_cur["Embalses_Pct"] = float(resumen["Embalses_Pct"].mean()) if "Embalses_Pct" in resumen else None
        extras_cur["Aportes_Pct"] = float(resumen["Aportes_Pct"].mean()) if "Aportes_Pct" in resumen else None
    # v4 c203: impacto por episodio ENSO como tabla (sin figura; la figura se retiró a pedido del autor)
    v4_tabla_impacto = tabla_impacto_eventos_v4({"v4_serie": v4_serie, "cruce_v4": cruce_v4,
                                                 "nino": nino_df, "nino_eventos": eventos})
    if not v4_tabla_impacto.empty:
        hitos(f"v4 c203 · impacto por episodio ENSO: {len(v4_tabla_impacto)} eventos con Δ% vs "
              f"régimen neutral", 0.98, "V4")
    hitos(f"Listo: ctx completo con las tablas de las {len(FIGURES)} figuras", 1.0, "OK")

    linaje = [{"métrica": r["metrica"], "metric_id": r["metric_id"], "entidad": r["entity"],
               "filas": r["filas"], "origen": r.get("origen", ""), "nota": r.get("nota", ""),
               "inicio": str(r.get("inicio")), "fin": str(r.get("fin")), "ok": r.get("ok")}
              for r in res.values()]
    cat_por_codigo = (dim.set_index("Codigo_Planta").to_dict("index") if not dim.empty else {})
    # la "firma" identifica el estado de datos con el que se construyó cada figura (ver figura_cacheada)
    firma = (f"{_hoy():%Y%m%d}|{dias}|{modo}|prov={'1' if incluir_provisionales else '0'}|"
             + ",".join(f"{k}={int(v)}" for k, v in sorted(opciones.items())))
    return {
        "ini": ini, "fin": fin, "dias": dias, "modo": modo, "_firma": firma,
        "fin_efectiva": fin_efectiva, "dias_provisionales": prov_dias,
        "incluir_provisionales": bool(incluir_provisionales),
        "raw": {k: v for k, v in res.items()},
        "linaje": pd.DataFrame(linaje),
        "dim_plantas": dim, "catalogo_agentes": res.get("ListadoAgentes", {}).get("df", pd.DataFrame()),
        "rios": res.get("ListadoRios", {}).get("df", pd.DataFrame()),
        "cat_por_codigo": cat_por_codigo,
        "gen": gen, "gen_enr": gen_enr, "gen_tec": gen_tec,
        "demanda_diaria": dem, "sistema": sistema, "resumen": resumen,
        "embalses": emb, "aportes": apo, "aportes_pct": apo_pct, "escasez": esc,
        "cen_recurso": cen_recurso, "cen_diario": cen_diario, "dema_max": dema_max,
        "precio_pond": precio_pond, "precio_bolsa_h": precio_h,
        "disp_come": disp, "indisp": indisp, "cruce_v4": cruce_v4, "sistema_v4": sistema_v4,
        "emisiones": emis, "emisiones_dia": emisiones_dia, "combustible": comb, "costo_marginal": cm,
        "fp": fp, "correlaciones": correlaciones, "hallazgos": hallazgos,
        "factor_emision_dia": fe_dia, "notas_emisiones": contexto_emisiones,
        "nino": nino_df, "nino_estado": nino_res.get("estado"), "nino_eventos": eventos,
        "impacto": impacto, "nino34": n34, "_v4_tabla_impacto": v4_tabla_impacto, "calidad": calidad,
        "nino_nota": nino_res.get("nota", ""), "v4_serie": v4_serie, "extras_cur": extras_cur,
        "generado": dt.datetime.now().isoformat(timespec="seconds"),
    }


def sistema_v4_h(sistema: pd.DataFrame, cen_por_fecha: pd.DataFrame | None) -> pd.DataFrame:
    """Marca la hora más tensa del día (margen mínimo) — celda v4 del notebook."""
    if sistema is None or sistema.empty:
        return sistema if sistema is not None else pd.DataFrame()
    out = sistema.copy()
    if cen_por_fecha is not None and not cen_por_fecha.empty:
        c = cen_por_fecha.copy()
        c["Fecha"] = pd.to_datetime(c["Fecha"]).dt.date if "Fecha" in c else c["Fecha"]
        col = "CEN_Total_MW" if "CEN_Total_MW" in c.columns else None
        if col:
            out = out.merge(c[["Fecha", col]], on="Fecha", how="left")
            out["Margen_MW"] = out[col] - out.get("Demanda_MW", pd.Series(np.nan))
            out["Margen_pct"] = 100 * out["Margen_MW"] / out[col].replace(0, np.nan)
    if "Costo_Marginal_COP_kWh" in out:
        out["Costo_Marginal_COP_kWh"] = pd.to_numeric(out["Costo_Marginal_COP_kWh"], errors="coerce")
    return out


# ============================ ENSO: capa en tiempo real ========================
def descargar_nino34(forzar: bool = False) -> pd.DataFrame:
    """Anomalías mensuales Niño1+2/3/4/3.4 (ERSSTv5, base 1991-2020). Caché en data/reference."""
    ruta = REF_DIR / "nino34_mensual.csv"
    if ruta.exists() and not forzar:
        try:
            return pd.read_csv(ruta)
        except Exception:                                         # noqa: BLE001
            pass
    for url in (NINO34_URL,):
        try:
            bruto = _sesion().get(url, timeout=90, verify=_cert_envio()).text
        except Exception as exc:                                  # noqa: BLE001
            bitacora(f"Niño3.4 no disponible ({type(exc).__name__}); uso el archivo local", "warn")
            continue
        filas = []
        for lin in bruto.splitlines():
            p = lin.split()
            if len(p) < 10 or not p[0].strip().isdigit():
                continue
            ano, mes = int(p[0]), int(p[1])
            if not (1950 <= ano <= 2100) or not (1 <= mes <= 12):
                continue
            try:
                _n12, a12, _n3, a3, _n4, a4, _n34, a34 = (float(x) for x in p[2:10])
            except ValueError:
                continue
            filas.append({"Mes": f"{ano}-{mes:02d}", "Nino1_2": a12, "Nino3": a3, "Nino3_4": a34})
        if filas:
            df = pd.DataFrame(filas)
            try:
                df.to_csv(ruta, index=False)
            except OSError:
                pass
            bitacora(f"Niño1+2/3.4 descargados de CPC: {len(df)} meses (último {df['Mes'].iloc[-1]})")
            return df
    if ruta.exists():
        try:
            return pd.read_csv(ruta)
        except Exception:                                         # noqa: BLE001
            pass
    return pd.DataFrame()


def anadir_fase_operativa(nino: pd.DataFrame, n34: pd.DataFrame) -> pd.DataFrame:
    """Añade Niño1+2/Niño3.4 y una FASE OPERATIVA que no deja el mes en curso 'sin datos'.

    Regla (documentada en el tablero): los meses sin ONI publicado heredan la última fase
    oficial; así 'agosto 2026' queda dentro del evento activo en lugar de quedar vacío,
    y se marca con ★ para no confundirlo con un dato oficial de NOAA.
    """
    if nino is None or nino.empty:
        return nino if nino is not None else pd.DataFrame()
    out = nino.copy()
    if n34 is not None and not n34.empty:
        out = out.merge(n34, on="Mes", how="left")
    for c in ("Nino1_2", "Nino3", "Nino3_4"):
        if c not in out.columns:
            out[c] = np.nan
    if "Fase" not in out.columns:
        out["Fase"] = clasificar_fase(out.get("ONI", pd.Series(np.nan, index=out.index)))
    out["Es_Ultimo_Mes"] = out.get("Es_Ultimo_Mes", pd.Series(False, index=out.index)).fillna(False)
    publicados = out["ONI"].notna()
    ultima_fase = out.loc[publicados, "Fase"].iloc[-1] if publicados.any() else "Sin ONI"
    out["Fase_operativa"] = out["Fase"].where(publicados, ultima_fase)
    out["ONI_operativo"] = out["ONI"].where(publicados, out.loc[publicados, "ONI"].iloc[-1] if publicados.any() else np.nan)
    out["Prov"] = ~publicados & (out["Fase_operativa"] != "Sin ONI")
    # proxy de intensificación: Niño1+2 (el índice que más pesa en lluvia de Colombia)
    if out["Nino1_2"].notna().any():
        out["Nino1_2_z"] = (out["Nino1_2"] - out["Nino1_2"].expanding().mean()) / out["Nino1_2"].expanding().std()
    return out


def resumen_evento_actual(nino: pd.DataFrame) -> dict[str, Any]:
    """Narrativa del evento en curso con números verificados dentro del app."""
    if nino is None or nino.empty or "ONI_operativo" not in nino.columns:
        return {}
    d = nino.copy()
    d["Mes_pd"] = pd.PeriodIndex(d["Mes"].astype(str), freq="M")
    d = d.sort_values("Mes_pd").reset_index(drop=True)
    hist = d["ONI"].dropna()
    if hist.empty:
        return {}
    # arranque del evento: último cruce hacia arriba de +0.5 con |ONI| sostenido
    pub = d[d["ONI"].notna()].reset_index(drop=True)
    i = len(pub) - 1
    inicio = pub.loc[i, "Mes"]
    while i > 0 and pub.loc[i - 1, "ONI"] >= UMBRAL_NINO:
        i -= 1
        inicio = pub.loc[i, "Mes"]
    if pub.loc[i, "ONI"] < UMBRAL_NINO:
        i_evento = None
    else:
        i_evento = i
    pico = float(pub.loc[i_evento:, "ONI"].max()) if i_evento is not None else float("nan")
    mes_ult = str(d["Mes_pd"].iloc[-1])
    oni_ult = float(d["ONI_operativo"].iloc[-1])
    n12 = d["Nino1_2"].dropna()
    n12_max = float(n12.max()) if not n12.empty else float("nan")
    comparables = int((d["ONI"] >= pico - 0.15).sum()) if np.isfinite(pico) else 0
    top_hist = float(d["ONI"].nlargest(6).mean())
    return {"inicio_oficial": inicio, "meses_activos": (len(pub) - i_evento) if i_evento is not None else 0,
            "pico_oni": pico, "oni_ultimo": oni_ult, "mes_ultimo": mes_ult,
            "nino1_2": float(n12.iloc[-1]) if not n12.empty else float("nan"),
            "nino1_2_record": n12_max, "top_hist_mean": top_hist,
            "es_el_nino": (not np.isfinite(pico) or pico >= UMBRAL_NINO) and oni_ult >= UMBRAL_NINO,
            "fuerza": fuerza_evento(pub.loc[i_evento:, "ONI"])[1] if i_evento is not None else "—"}


# ==============================================================================
# 7 · FIGURAS PLOTLY + LEYENDAS (cada una dice QUÉ MUESTRA y QUÉ SE DECIDE)
# ==============================================================================
def _leyenda(titulo: str, muestra: str, decision: str, nino: str, fuente: str = "") -> str:
    txt = (f"**📖 {titulo} — qué muestra y para qué sirve**\n\n"
           f"- **Qué muestra:** {muestra}\n- **Decisión / conclusión:** {decision}\n")
    if nino:
        txt += f"- **Lente El Niño:** {nino}\n"
    if fuente:
        txt += f"- **Fuente / método:** {fuente}\n"
    return txt


def _fig(base: dict, height: int = 420) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(template="plotly_white", height=height, margin=MARGEN,
                      hovermode="x unified", legend=dict(orientation="h", y=1.14, x=0),
                      plot_bgcolor="#fcfcfe")
    return fig


def _eje_ventana(fig: go.Figure, ctx: dict, meses: int | None = None) -> go.Figure:
    """Recorta el eje X a la ventana evaluada (o a los últimos `meses` meses).

    Regla del tablero: un gráfico operativo no debe empezar en 1950 cuando el usuario
    está mirando 12-31 días. Solo se recorta la *vista* (`xaxis.range`), no los datos,
    así que el zoom del lector sigue pudiendo abrirse hasta el inicio de la serie.
    Se ignoran los ejes horarios (0-23) y categóricos, que no son fechas reales.
    Si el sidebar activó `historial_completo`, no recorta nada.
    """
    try:
        if ctx.get("historial_completo"):
            return fig
        fin = pd.to_datetime(str(ctx.get("fin_efectiva") or ctx["fin"])) + pd.Timedelta(days=1)
        ini = fin - pd.DateOffset(months=meses) if meses else pd.to_datetime(str(ctx["ini"]))
        if ini >= fin:
            ini = fin - pd.DateOffset(days=45)
        fechap = False
        for t in fig.data:
            x = getattr(t, "x", None)
            if x is None:
                continue
            try:
                vals = x.to_list() if isinstance(x, pd.Series) else list(x)
            except Exception:                                     # noqa: BLE001
                continue
            if all(re.fullmatch(r"[Hh]\d{1,2}|\d{1,2}", str(v)) for v in vals[:8] if str(v)):
                continue                                   # eje horario categórico (H01..H24): no es fecha
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)   # dateutil no infiere formatos mixtos
                ts = pd.to_datetime(pd.Series(vals), errors="coerce").dropna()
            if not ts.empty and ts.max() >= pd.Timestamp("1990-01-01"):
                fechap = True
                break
        if not fechap:
            return fig
        fig.update_xaxes(range=[ini.strftime("%Y-%m-%d"), fin.strftime("%Y-%m-%d")])
    except Exception:                                             # noqa: BLE001
        pass
    return fig


_ID_FIGURA = 0


_MESES_ES = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
             "septiembre", "octubre", "noviembre", "diciembre")


def _mes_es(periodo: Any) -> str:
    """`2026-06` → `junio de 2026` (`strftime('%B')` devuelve el mes en inglés)."""
    try:
        per = pd.Period(str(periodo)[:7], freq="M")
        return f"{_MESES_ES[per.month - 1]} de {per.year}"
    except Exception:                                             # noqa: BLE001
        return str(periodo)


def _fecha_es(fecha: Any) -> str:
    """`2026-08-26` → `26 de agosto de 2026` (el `strftime('%B')` de Python da el mes en inglés)."""
    try:
        t = pd.to_datetime(str(fecha))
        return f"{t.day} de {_MESES_ES[t.month - 1]} de {t.year}"
    except Exception:                                             # noqa: BLE001
        return str(fecha)


def _coma(x: Any, dec: int = 1, signo: bool = True) -> str:
    """Número con coma decimal como se lee en español: `+1,4` (NOAA/CPC lo publica así)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(v):
        return "s/d"
    f = f"{v:+.{dec}f}" if signo else f"{v:.{dec}f}"
    return f.replace(".", ",")


def _clave_fig(prefijo: str = "fig") -> str:
    """ID único por `st.plotly_chart`.

    Streamlit 1.62 lanza `StreamlitDuplicateElementId` si dos gráficos reciben un spec
    idéntico (pasa al pintar el heatmap 'Todo el SIN' repetido, o dos figuras vacías), y ese
    error corta la ejecución de la página. Numerar los elementos lo evita siempre.
    """
    global _ID_FIGURA
    _ID_FIGURA += 1
    slug = re.sub(r"[^a-z0-9]+", "-", str(prefijo).lower()).strip("-")[:36] or "fig"
    return f"{slug}-{_ID_FIGURA}"


def _ordenar_por_fecha(p: pd.DataFrame, etiquetas: pd.Series, fechas: Any) -> pd.DataFrame:
    """Ordena las filas de un pivot cuyas etiquetas son `'05-ago'` usando la fecha real.

    Antes se reparseaba el índice con `pd.to_datetime(idx, format="%d-%b")`, que en Python
    3.13+ lanza DeprecationWarning (fecha sin año) y en 3.15 cambiará de comportamiento.
    Ordenar desde la columna de fechas evita el parseo inverso.
    """
    try:
        mapa = (pd.DataFrame({"et": list(etiquetas), "f": pd.to_datetime(pd.Series(list(fechas)))})
                .dropna().groupby("et")["f"].min().sort_values())
        nuevas = [e for e in mapa.index if e in p.index]
        nuevas += [e for e in p.index if e not in set(mapa.index)]
        return p.loc[nuevas]
    except Exception:                                             # noqa: BLE001
        return p


def _vline_anotada(fig: go.Figure, x: Any, texto: str, color: str = "#555",
                    dash: str = "dash", arriba: bool = True) -> go.Figure:
    """add_vline + annotation separados (plotly 6 no promedia fechas en annotation_text)."""
    xf = x if isinstance(x, str) else (x.strftime("%Y-%m-%d") if hasattr(x, "strftime") else x)
    fig.add_vline(x=xf, line=dict(color=color, width=1.6, dash=dash))
    if texto:
        fig.add_annotation(x=xf, yref="paper", y=1.06 if arriba else -0.16, text=texto,
                           showarrow=False, font=dict(size=9.5, color=color))
    return fig


def _meses_azules(nino: pd.DataFrame) -> tuple[list, list]:
    """Bandas de trasfondo: meses El Niño (rojo) y La Niña (azul) para sobreponer en series."""
    if nino is None or nino.empty or "Fase_operativa" not in nino.columns:
        return [], []
    d = nino.copy()
    d["Mes_pd"] = pd.PeriodIndex(d["Mes"].astype(str), freq="M")
    d = d.sort_values("Mes_pd")
    nin, nina = [], []
    for fase, caja in (("El Niño", nin), ("La Niña", nina)):
        for _, g in d.groupby((d["Fase_operativa"] != fase).cumsum()):
            g = g[g["Fase_operativa"] == fase]
            if len(g) >= 2:
                caja.append((str(g["Mes_pd"].min().to_timestamp().date()),
                             str(g["Mes_pd"].max().to_timestamp().date())))
    return nin, nina


def _con_bandas(fig: go.Figure, nino: pd.DataFrame, eje_x="x") -> go.Figure:
    nin, nina = _meses_azules(nino)
    for i, (a, b) in enumerate(nin):
        fig.add_vrect(x0=a, x1=b, fillcolor="rgba(220,20,60,0.10)", line_width=0,
                      annotation_text="El Niño" if i == 0 else None, annotation_position="top left",
                      layer="below")
    for i, (a, b) in enumerate(nina):
        fig.add_vrect(x0=a, x1=b, fillcolor="rgba(31,119,180,0.08)", line_width=0,
                      line_dash="dot", layer="below")
    return fig


def _escala_tecnicas() -> dict[str, str]:
    return {t: COLOR_TECNOLOGIAS.get(t, "#9aa0a6") for t in TECNOLOGIAS_ORDEN}


def fig_balance_diario(ctx: dict) -> dict | None:
    r = ctx["resumen"]
    if r.empty or "Generacion_Total_GWh" not in r:
        return None
    fig = _fig(ctx)
    tec = [c for c in r.columns if c.startswith("Gen_") and c != "Gen_Total_GWh"]
    orden = [f"Gen_{t}_GWh" for t in TECNOLOGIAS_ORDEN if f"Gen_{t}_GWh" in tec]
    otros = [c for c in tec if c not in orden]
    for c in orden + otros:
        fig.add_trace(go.Bar(x=r["Fecha"], y=r[c], name=c.replace("Gen_", "").replace("_GWh", ""),
                             marker_color=_escala_tecnicas().get(c.replace("Gen_", "").replace("_GWh", ""), "#b0b0b0"),
                             hovertemplate="%{y:,.0f} GWh<extra>" + c + "</extra>"))
    if "Demanda_GWh" in r:
        fig.add_trace(go.Scatter(x=r["Fecha"], y=r["Demanda_GWh"], name="Demanda",
                                 line=dict(color="#111111", width=2.4, dash="dash")))
    if "Balance_GWh" in r:
        fig.add_trace(go.Scatter(x=r["Fecha"], y=r["Balance_GWh"], name="Balance (gen−dem)",
                                 yaxis="y2", line=dict(color=AMBAR, width=1.6)))
        fig.update_layout(yaxis2=dict(title="Balance GWh", overlaying="y", side="right",
                                      showgrid=False, zeroline=False))
    fig.update_layout(barmode="stack", xaxis_title="Día", yaxis_title="Energía (GWh/día)", height=460)
    pib = r.get("Participacion_Termica_pct", pd.Series(dtype=float))
    nino_txt = (f"Participación térmica media {float(pib.mean()):.0f} %: cuanto más alta, más expuesto "
                f"estás al precio del gas en sequía." if len(pib.dropna()) else "")
    return {"fig": fig, "leyenda": _leyenda(
        "Balance diario generación vs. demanda",
        "Barras apiladas de generación por tecnología contra la línea de demanda, y el balance "
        "diario (GWh) en el eje derecho.",
        "Los días con balance negativo o con la térmica dominando son los que primero se aprietan "
        "en sequía: ahí se justifica comprar energía, programar mantenimiento fuera de seco o "
        "asegurar combustible.",
        nino_txt, f"XM Bienda · Gene/Recurso agregado a nivel sistema y DemaReal/Sistema · "
                   f"{ctx['dias']} días. La generación medida en el parque (que incluye autogeneración) "
                   f"puede exceder la demanda del sistema en 5-15 % por pérdidas y recursos fuera de "
                   f"despacho: es normal, no un error.")}


def fig_perfil_horario(ctx: dict) -> dict | None:
    s = ctx["sistema"]
    if s.empty or "Hora" not in s:
        return None
    g = s.groupby("Hora", as_index=False).agg(Demanda_MW=("Demanda_MW", "mean"),
                                              Precio=("Costo_Marginal_COP_kWh", "mean"))
    if g.empty:
        return None
    fig = _fig(ctx, 400)
    pico_h = int(g.loc[g["Demanda_MW"].idxmax(), "Hora"])
    valle_h = int(g.loc[g["Demanda_MW"].idxmin(), "Hora"])
    col = [ROJO if h in HORAS_PICO else (CELESTE if h < 6 else AZUL_SUAVE) for h in g["Hora"]]
    fig.add_trace(go.Bar(x=g["Hora"], y=g["Demanda_MW"], name="Demanda media", marker_color=col))
    fig.add_trace(go.Scatter(x=g["Hora"], y=g["Precio"], name="Costo marginal medio", yaxis="y2",
                             line=dict(color=AMBAR, width=2.4, shape="spline")))
    fig.update_layout(yaxis2=dict(title="COP/kWh", overlaying="y", side="right", showgrid=False),
                      xaxis_title="Hora local (CO)", yaxis_title="Demanda media (MW)",
                      annotations=[dict(x=pico_h, y=float(g["Demanda_MW"].max()), text=f"pico {pico_h}:00",
                                        showarrow=True, arrowhead=2, ay=-30, font=dict(color=ROJO))])
    return {"fig": fig, "leyenda": _leyenda(
        "Perfil horario medio (¿cuándo se aprieta el sistema?)",
        "Demanda media por hora con las horas pico (17-22 h) en rojo y el costo marginal medio "
        "sobreimpreso; el valle solar suele verse al mediodía.",
        "Define en qué horas conviene desplazar carga, poner baterías o firmar contratos: si el "
        "precio medio del pico es muy superior al del valle, cada MWh movido vale dinero.",
        f"En El Niño la franja 17-22 h es la que primero sube de precio (hidro al límite y térmica "
        f"caro de tarde-noche). Diferencial medio actual: "
        f"{float(g.loc[g['Hora'].isin(HORAS_PICO), 'Precio'].mean() - g.loc[g['Hora'] == valle_h, 'Precio'].mean()):,.0f} COP/kWh."
        if g["Precio"].notna().any() else "", f"{len(s):,} filas horario-hora del sistema")}


def fig_precio_diario(ctx: dict) -> dict | None:
    r = ctx["resumen"]
    if r.empty or "Precio_Ponderado_COP_kWh" not in r:
        return None
    fig = _fig(ctx, 430)
    med = float(r["Precio_Ponderado_COP_kWh"].median())
    umbral = 1.5 * med
    if {"Precio_Min_COP_kWh", "Precio_Max_COP_kWh"} <= set(r.columns):
        fig.add_trace(go.Scatter(x=pd.concat([r["Fecha"], r["Fecha"][::-1]]),
                                 y=pd.concat([r["Precio_Max_COP_kWh"], r["Precio_Min_COP_kWh"][::-1]]),
                                 fill="toself", fillcolor="rgba(31,119,180,0.12)", line=dict(width=0),
                                 name="Rango intradía min–max", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=r["Fecha"], y=r["Precio_Ponderado_COP_kWh"], name="Precio ponderado",
                             line=dict(color=AZUL, width=2.6)))
    fig.add_hline(y=umbral, line=dict(color=AMBAR, dash="dash"),
                  annotation_text=f"1.5× mediana ({umbral:,.0f})", annotation_font_size=10)
    if "Escasez_Precio_COP_kWh" in r or any("Escasez" in c for c in r.columns):
        col_es = next(c for c in r.columns if "Escasez" in c and "Precio" in c)
        fig.add_trace(go.Bar(x=r["Fecha"], y=r[col_es], name="Precio de escasez", yaxis="y2",
                             marker_color="rgba(146,64,197,0.55)"))
        fig.update_layout(yaxis2=dict(title="COP/kWh escasez", overlaying="y", side="right", showgrid=False))
    dias_altos = r[r["Precio_Ponderado_COP_kWh"] > umbral]
    fig.update_layout(xaxis_title="Día", yaxis_title="COP/kWh", height=430)
    return {"fig": fig, "leyenda": _leyenda(
        "Precio diario del mercado (señal más rápida del estrés hídrico)",
        f"Precio ponderado por demanda con la banda min–max intradía, la línea de 1.5× la mediana "
        f"y, si está disponible, el precio de escasez en barras moradas.",
        f"{len(dias_altos)} de {len(r)} días quedaron por encima de 1.5× la mediana: son la lista "
        f"de días para activar coberturas, renegociar PPA indexados o revisar ofertas de venta.",
        "Un precio que se mantiene arriba de la mediana mientras los embalses caen es el patrón "
        "clásico de inicio de El Niño; en 2023 y 2024 el precio diario superó 4 000 COP/kWh.",
        "Costo_Marginal/PorcApor/PPPrecBolsNaci · XM Bienda")}


def fig_embalses_aportes(ctx: dict) -> dict | None:
    r = ctx["resumen"]
    if r.empty or "Embalses_Pct" not in r:
        return None
    fig = _fig(ctx, 440)
    fig.add_trace(go.Scatter(x=r["Fecha"], y=r["Embalses_Pct"], name="Embalses (% volumen útil)",
                             line=dict(color=AZUL, width=2.8), fill="tozeroy", fillcolor="rgba(31,119,180,0.10)"))
    for u, c in ((55, AMBAR), (45, NARANJA), (35, ROJO)):
        fig.add_hline(y=u, line=dict(color=c, dash="dot"), line_width=1,
                      annotation_text=f"umbral {u} %", annotation_font_size=9,
                      annotation_position="bottom right")
    if "Aportes_Pct" in r:
        fig.add_trace(go.Bar(x=r["Fecha"], y=r["Aportes_Pct"], name="Aportes (% media histórica)", yaxis="y2",
                             marker_color="rgba(26,138,74,0.55)"))
        fig.update_layout(yaxis2=dict(title="% de la media histórica", range=[0, 220], overlaying="y",
                                      side="right", showgrid=False))
    # Solo las franjas ENSO que tocan la ventana: si no, el eje X se estiraba hasta 1950.
    ini_v, fin_v = pd.Timestamp(ctx["ini"]), pd.Timestamp(ctx["fin"])
    for x0, x1 in _meses_azules(ctx["nino"])[0]:
        t0, t1 = pd.Timestamp(x0), pd.Timestamp(x1)
        if t1 < ini_v or t0 > fin_v:
            continue
        fig.add_vrect(x0=max(t0, ini_v).date(), x1=min(t1, fin_v).date(), line_width=0,
                      fillcolor="rgba(220,20,60,0.07)", layer="below")
    fig.update_layout(xaxis_title="Día (ventana analizada)", yaxis_title="Embalses (% volumen útil)",
                      xaxis=dict(range=[ini_v - pd.Timedelta(days=1), fin_v + pd.Timedelta(days=1)],
                                 dtick="D3" if (fin_v - ini_v).days <= 45 else "M1"))
    ini_v2 = float(r["Embalses_Pct"].iloc[0]); fin_v2 = float(r["Embalses_Pct"].iloc[-1])
    franjas = sum(1 for x0, x1 in _meses_azules(ctx["nino"])[0]
                  if pd.Timestamp(x1) >= ini_v and pd.Timestamp(x0) <= fin_v)
    return {"fig": fig, "leyenda": _leyenda(
        "Embalses y aportes en la ventana (la variable que define El Niño)",
        f"Evolución del volumen útil día a día entre {ctx['ini']} y {ctx['fin']}, con los umbrales de "
        "seguridad del CNO (55/45/35 %) y, solo si caen dentro de la ventana, las franjas rojas de "
        f"episodio El Niño ({franjas} mes(es) franja(s) visible(s)). El eje X no se estira a la "
        "historia completa: lo que ves es tu ventana.",
        f"Los embalses pasaron de {ini_v2:.1f} % a {fin_v2:.1f} % ({fin_v2 - ini_v2:+.1f} pp). Con "
        "umbrales cruzados y aportes < 80 % de la media, el operador entra en modo ahorro de agua.",
        "Durante El Niño la recuperación de embalses se retrasa 2-4 meses: un nivel bajo en agosto-"
        "septiembre no se corrige hasta el primer pico de lluvias (octubre-noviembre en la Orinoquía).",
        "PorcApor/PorcVoluUtilDiar + AporEner (diaria) · umbrales: CNO")}



def fig_heatmap_tecnologia_hora(ctx: dict) -> dict | None:
    s = ctx["gen_enr"]
    if s.empty or "Tecnologia" not in s or "Hora" not in s:
        return None
    p = s.pivot_table(index="Tecnologia", columns="Hora", values="Generacion_kWh", aggfunc="sum",
                      fill_value=0.0) / 1e6          # kWh → GWh
    p = p.reindex([t for t in TECNOLOGIAS_ORDEN if t in p.index])
    fig = _fig(ctx, max(300, 40 * len(p) + 140))
    fig.add_trace(go.Heatmap(z=p.values, x=[f"{h:02d}h" for h in p.columns], y=p.index.astype(str),
                            colorscale="YlGnBu", name="GWh medios",
                            hovertemplate="%{y} · %{x}<br>%{z:,.1f} GWh<extra></extra>"))
    fig.update_layout(xaxis_title="Hora", yaxis_title="Tecnología",
                      annotations=[dict(text="← franja 17-22 h: horas pico", x=19.5, y=len(p) - 0.4,
                                        showarrow=False, font=dict(size=10, color=ROJO))])
    sol = p.loc["SOLAR"].max() / max(p.loc["SOLAR"].sum() / 24, 1e-9) if "SOLAR" in p.index else float("nan")
    return {"fig": fig, "leyenda": _leyenda(
        "Matriz tecnología × hora (dónde está la energía)",
        "Generación media diaria (GWh) de cada tecnología en cada hora del día.",
        "Se ve el 'duck curve': si el mediodía solar es alto y el pico de la tarde lo cubre la "
        "térmica, la tecnología cara manda el precio 4-6 horas al día. Ahí es donde una batería o "
        "una hidro con regulación valen más que otra solar.",
        "El Niño reduce la hidro y no afecta al solar (a veces lo mejora por menos nube); por eso "
        "en sequía el contraste mediodía-noche se amplía.",
        "Gene/Mercado + ListadoRecursos (dim_plantas)" if sol == sol else "Gene/Mercado + ListadoRecursos")}


def fig_matriz_correlaciones(ctx: dict) -> dict | None:
    c = ctx["correlaciones"]
    if c is None or c.empty:
        return None
    fig = _fig(ctx, 430)
    fig.add_trace(go.Heatmap(z=c.values, x=c.columns.tolist(), y=c.index.tolist(), zmin=-1, zmax=1,
                            colorscale=[[0, ROJO], [0.5, "white"], [1, AZUL]], name="Pearson r",
                            text=np.round(c.values, 2), texttemplate="%{text}", textfont=dict(size=10),
                            hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>"))
    fig.update_layout(xaxis_title="Variable", yaxis_title="Variable", xaxis_tickangle=-30)
    try:
        r_ea = float(c.loc["Embalses_Pct", "Aportes_Pct"])
        r_ep = float(c.loc["Embalses_Pct", "Precio_Ponderado_COP_kWh"])
    except Exception:                                             # noqa: BLE001
        r_ea = r_ep = float("nan")
    return {"fig": fig, "leyenda": _leyenda(
        "Matriz de correlaciones (embalses · aportes · precio · térmica)",
        "Coeficiente de Pearson entre las variables diarias de la ventana; azul = positiva, rojo = negativa.",
        f"Aguas más aportes r={r_ea:+.2f}; embalses vs precio r={r_ep:+.2f}. Si la segunda es "
        "negativa y fuerte, el mercado ya está poniendo precio a la escasez de agua: es tu señal de "
        "cierre de posiciones o de asegurar gas.",
        "Es EL indicador que se rompe primero en El Niño; una r cercana a −0.7 predice que cada "
        "10 pp de embalses movieron el precio de forma sostenida.",
        "Pearson sobre medios diarios; n = %d días (no causal)" % len(ctx["resumen"]))}


def fig_perfiles_por_tecnologia(ctx: dict) -> dict | None:
    s = ctx["gen_enr"]
    if s.empty or "Tecnologia" not in s or "Hora" not in s:
        return None
    p = s.groupby(["Tecnologia", "Hora"])["Generacion_kWh"].sum().unstack(fill_value=0.0) / 1e6
    fig = _fig(ctx, 420)
    for t in [x for x in TECNOLOGIAS_ORDEN if x in p.index]:
        fig.add_trace(go.Scatterpolar(r=p.loc[t].tolist(), theta=[f"{h:02d}h" for h in p.columns],
                                      name=str(t), line_color=_escala_tecnicas()[t], line_width=2))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, title="GWh")), height=460,
                      legend=dict(orientation="v", x=1.02, y=1))
    return {"fig": fig, "leyenda": _leyenda(
        "Perfiles diarios por tecnología (radar de 24 h)",
        "Cómo se reparte cada tecnología a lo largo del día.",
        "Complementariedad: si tu cartera es solar+hidro, el radar muestra que no se solapan; si "
        "eres consumidor, tu hora de menor costo es donde el radar de térmica está bajo.",
        "En El Niño el área de la hidro se encoge en la noche (cuando más se necesita): la forma "
        "del radar cambia más que el total.", "Generación XM agregada por hora")}


def fig_embalses_zonas(ctx: dict) -> dict | None:
    """`graficar_embalses_zonas` del notebook: banda normal/alerta/crítico + mínimo anotado."""
    e = ctx["embalses"]
    if e is None or e.empty or "Volumen_Pct" not in e.columns:
        return None
    d = e.dropna(subset=["Volumen_Pct"]).copy()
    if d.empty:
        return None
    fig = _fig(ctx, 400)
    fig.add_hrect(y0=UMBRAL_EMBALSES_ALERTA, y1=100, fillcolor="rgba(76,175,80,.13)", line_width=0,
                  annotation_text=f"Zona normal (> {UMBRAL_EMBALSES_ALERTA} %)", annotation_font_size=9)
    fig.add_hrect(y0=UMBRAL_EMBALSES_CRITICO, y1=UMBRAL_EMBALSES_ALERTA,
                  fillcolor="rgba(255,193,7,.16)", line_width=0,
                  annotation_text=f"Zona de alerta ({UMBRAL_EMBALSES_CRITICO}-{UMBRAL_EMBALSES_ALERTA} %)",
                  annotation_font_size=9)
    fig.add_hrect(y0=0, y1=UMBRAL_EMBALSES_CRITICO, fillcolor="rgba(244,67,54,.16)", line_width=0,
                  annotation_text=f"Zona crítica (< {UMBRAL_EMBALSES_CRITICO} %)", annotation_font_size=9)
    fig.add_trace(go.Scatter(x=d["Fecha"], y=d["Volumen_Pct"], mode="lines+markers", name="% volumen útil",
                             line=dict(color=AZUL, width=2.6), marker=dict(size=4),
                             hovertemplate="%{x|%d-%b}<br>%{y:.1f} %<extra></extra>"))
    imin = int(d["Volumen_Pct"].idxmin())
    fig.add_trace(go.Scatter(x=[d["Fecha"].iloc[imin]], y=[d["Volumen_Pct"].iloc[imin]], mode="markers",
                             marker=dict(symbol="triangle-down", size=13, color=ROJO,
                                         line=dict(width=1, color="white")), name="mínimo del periodo"))
    fig.add_annotation(x=d["Fecha"].iloc[imin], y=float(d["Volumen_Pct"].iloc[imin]),
                       text=f"mín {d['Volumen_Pct'].iloc[imin]:.1f} %<br>{d['Fecha'].iloc[imin]:%d-%b}",
                       showarrow=True, arrowhead=1, ay=34, font=dict(size=10, color=ROJO))
    fig.update_layout(xaxis_title="Día", yaxis_title="% del volumen útil (promedio nacional)",
                      yaxis_range=[0, 100])
    en_alerta = int((d["Volumen_Pct"] < UMBRAL_EMBALSES_ALERTA).sum())
    en_critico = int((d["Volumen_Pct"] < UMBRAL_EMBALSES_CRITICO).sum())
    return {"fig": fig, "leyenda": _leyenda(
        "Embalses contra las zonas de alerta del operador",
        f"Nivel promedio del sistema día a día sobre las bandas normal (>{UMBRAL_EMBALSES_ALERTA} %), "
        f"alerta ({UMBRAL_EMBALSES_CRITICO}-{UMBRAL_EMBALSES_ALERTA} %) y crítica (<{UMBRAL_EMBALSES_CRITICO} %), "
        f"con el mínimo del periodo marcado. Días en alerta: {en_alerta}; en crítico: {en_critico}.",
        "Mientras la curva esté en la banda verde, el riesgo de racionamiento es bajo y el precio lo "
        "fija el costo variable de la térmica; en cuanto entra en ámbar, la prioridad pasa a preservar "
        "agua y el precio empieza a despegar.",
        "El termómetro de El Niño es la VELOCIDAD con la que la curva cruza de verde a ámbar: en los "
        "episodios fuertes el cruce ocurre entre julio y septiembre y la salida demora hasta el primer "
        "pico de lluvias.",
        "PorcVoluUtilDiar/Sistema · umbrales de la celda v2 del notebook "
        f"({UMBRAL_EMBALSES_ALERTA}/{UMBRAL_EMBALSES_CRITICO} %)")}


def fig_08_aportes_historico(ctx: dict) -> dict | None:
    n = ctx["nino"]
    if n is None or n.empty:
        return None
    col = next((c for c in ("Aportes_mm_equiv", "Aportes_Pct") if c in n.columns), None)
    if col is None:
        return None
    d = n.dropna(subset=[col]).copy()
    if d.empty:
        return None
    d["Mes_pd"] = pd.PeriodIndex(d["Mes"].astype(str), freq="M")
    med_mes = d.groupby(d["Mes_pd"].dt.month)[col].mean().rename("Media histórica")
    fig = _fig(ctx, 400)
    unidad = "mm equivalentes al CEN" if col == "Aportes_mm_equiv" else "% de la media histórica"
    fig.add_trace(go.Scatter(x=d["Mes_pd"].dt.to_timestamp(), y=d[col],
                             name="Aportes (mm equivalentes)", line=dict(color=VERDE, width=2.2)))
    fig.add_trace(go.Scatter(x=d["Mes_pd"].dt.to_timestamp(),
                                            y=d["Mes_pd"].dt.month.map(med_mes),
                                            name="Media 2015-2026 por mes",
                                            line=dict(color="#777", dash="dot", width=1.4)))
    fig.update_layout(xaxis_title="Mes", yaxis_title=f"Aportes ({unidad})")
    fig = _eje_ventana(fig, ctx, meses=24)
    return {"fig": fig, "leyenda": _leyenda(
        "Aportes contra su propia media histórica (12 años de contexto)",
        f"Aportes hídricos mensuales ({unidad}) frente a la media climatológica del mismo mes, "
        "construida con la propia serie 2015→hoy (no con Normales Meteorológicas, para que la "
        "comparación sea interna y reproducible).",
        "Meses por debajo de la línea gris = hidrología deficitaria: sube la probabilidad de "
        "despacho térmico y de precio alto en las siguientes 4-8 semanas.",
        "En El Niño los aportes caen por debajo de la media sobre todo entre junio-septiembre y "
        "diciembre-febrero; el gráfico marca dónde estás tú hoy dentro de ese ciclo.",
        "construir_nino_mensual + AporEner/CapEfecNeta (XM)" if d is not None else "")}


# --- constantes del bloque `graficar_perfil_horario_precios` (celdas 52 y 84 del notebook) -------
EFICIENCIA_RT_SAEB = float(os.environ.get("APP_MANUEL_ETA_RT", "0.87"))   # ida-vuelta batería
HORAS_PICO_NB = (18, 22)      # el notebook usa 18-22; la app operativa usa HORAS_PICO=(17,22)
HORAS_VALLE_NB = (1, 6)


def fig_v2_05b_precio_horario_saeb(ctx: dict) -> dict | None:
    """Espejo fiel de `graficar_perfil_horario_precios` (celdas 84-85): boxplot horario del precio
    + spreads bruto y ajustado por eficiencia de ida-vuelta, los insumos exploratorios del SAEB.

    El notebook devuelve `(fig, kpis)`; aquí la figura va a Plotly y los KPIs quedan en
    `ctx['kpis_saeb']` para que la pestaña de costos los pueda citar en texto.
    """
    d = ctx.get("sistema", pd.DataFrame())
    col_precio = next((x for x in ("Precio_Bolsa_COP_kWh", "Costo_Marginal_COP_kWh")
                       if d is not None and not d.empty and x in d.columns), None)
    if d is None or d.empty or col_precio is None:
        return None
    dd = d[["Fecha", "Hora", col_precio]].copy()
    dd[col_precio] = pd.to_numeric(dd[col_precio], errors="coerce")
    dd["Hora"] = pd.to_numeric(dd["Hora"], errors="coerce")
    dd = dd.dropna(subset=["Hora", col_precio])
    if dd.empty:
        return None
    dd["Hora"] = dd["Hora"].astype(int)
    fig = _fig(ctx, 430)
    horas = sorted(dd["Hora"].unique().tolist())
    for h in horas:
        v = dd.loc[dd["Hora"] == h, col_precio].to_numpy(dtype="float64")
        if v.size < 2:
            continue
        color = ("#C62828" if HORAS_PICO_NB[0] <= h <= HORAS_PICO_NB[1]
                 else ("#1976D2" if HORAS_VALLE_NB[0] <= h <= HORAS_VALLE_NB[1] else "#90A4AE"))
        fig.add_trace(go.Box(y=v, x=[f"H{h:02d}"] * v.size, name=f"H{h:02d}", legendgroup="box",
                             showlegend=False, marker_color=color, boxpoints="outliers",
                             jitter=0.25, hovertemplate=f"H{h:02d}" + " · %{y:,.0f} COP/kWh<extra></extra>"))
    pico = dd.loc[dd["Hora"].between(*HORAS_PICO_NB), col_precio]
    valle = dd.loc[dd["Hora"].between(*HORAS_VALLE_NB), col_precio]
    p_pico = float(pico.mean()) if len(pico) else float("nan")
    p_valle = float(valle.mean()) if len(valle) else float("nan")
    spread_bruto = p_pico - p_valle
    spread_neto = p_pico - p_valle / EFICIENCIA_RT_SAEB          # fórmula literal del notebook
    kpis = {"precio_pico_prom": p_pico, "precio_valle_prom": p_valle,
            "spread_bruto_COP_kWh": spread_bruto,
            "spread_ajustado_eficiencia_COP_kWh": spread_neto,
            "eficiencia_rt_referencia": EFICIENCIA_RT_SAEB,
            "horas_pico": HORAS_PICO_NB, "horas_valle": HORAS_VALLE_NB,
            "fuente_precio": col_precio}
    ctx["kpis_saeb"] = kpis
    if np.isfinite(p_pico):
        fig.add_hline(y=p_pico, line=dict(color="#C62828", dash="dot", width=1.5), opacity=0.8,
                      annotation_text=f"pico {p_pico:,.0f}", annotation_font_size=9)
    if np.isfinite(p_valle):
        fig.add_hline(y=p_valle, line=dict(color="#1976D2", dash="dot", width=1.5), opacity=0.8,
                      annotation_text=f"valle {p_valle:,.0f}", annotation_font_size=9)
    fig.update_layout(yaxis_title=f"{col_precio} (COP/kWh)",
                      xaxis_title="Hora XM (H01 = 00:00-01:00) · rojo = pico 18-22, azul = valle 1-6",
                      title_text="Distribución horaria del precio — valle (azul) y pico (rojo), con el "
                                 "spread que paga un almacenamiento",
                      title_font_size=13, yaxis=dict(tickformat=",.0f"), margin=dict(b=78))
    _eje_ventana(fig, ctx)          # el eje X aquí es categórico (H01..H24): se autocentra
    return {"fig": fig, "leyenda": _leyenda(
        "Celdas 84-85 del notebook (`fig_v2_05`): caja-bigote horario del precio y spread pico-valle",
        f"Por cada hora de la ventana se dibuja la caja de los precios observados (sin atípicos, como "
        f"en el notebook). Fuente del precio: `{col_precio}`. Encima, las dos medias de referencia: pico "
        f"{p_pico:,.0f} y valle {p_valle:,.0f} COP/kWh. El spread bruto vale {spread_bruto:,.0f} COP/kWh "
        f"y el ajustado por eficiencia de ida-y-vuelta (η = {EFICIENCIA_RT_SAEB:.2f}, constante "
        f"`EFICIENCIA_RT_SAEB` del notebook, configurable con `APP_MANUEL_ETA_RT`) vale {spread_neto:,.0f} "
        "COP/kWh con la fórmula literal del cuaderno: `pico − valle/η`.",
        "Un almacenamiento (SAEB/bombéo) solo se paga si el spread ajustado supera su costo variable de "
        "operación: con este número se decide si el arbitraje horario es real o si el proyecto depende de "
        "la prima de capacidad. La caja también dice con qué frecuencia el pico es caro de verdad: si el "
        "bigote inferior del pico no llega al promedio del valle, el arbitraje es estructural y no "
        "accidental.",
        "En El Niño el spread se abre por arriba: el valle sube (menos agua, hidro reservando) y el pico "
        "sube más (térmica cara en la noche). Un spread que pasa de ~60 a >120 COP/kWh dentro de la "
        "ventana es la señal temprana de tensión, antes de que se vea en el promedio diario.",
        f"{col_precio} (PrecBolsNaci/CostMargDesp) · {len(dd):,} observaciones-hora · {len(horas)} horas · "
        "η_rt 0,87 del notebook")}


def fig_v2_04_precio_pares(ctx: dict) -> dict | None:
    """Espejo de `graficar_correlacion_separada` (celdas 76-80): scatter individual precio vs X.

    El notebook dibujaba un panel por par (precio vs participación térmica, precio vs embalses,
    precio vs aportes) con tendencia y `r`; aquí van en una sola fila de 3 para que se comparen
    a ojo. `r` es Pearson sobre los días de la ventana y la recta es mínimos cuadrados (grado 1),
    igual que `_configurar_scatter_correlacion`.
    """
    r = ctx.get("resumen", pd.DataFrame())
    if r is None or r.empty:
        return None
    col_y = next((x for x in ("Precio_Ponderado_COP_kWh", "Precio_Prom_COP") if x in r.columns), None)
    if col_y is None:
        return None
    pares = [("Participacion_Termica_pct", "Participación térmica (%)", "#7f7f7f"),
             ("Embalses_Pct", "Nivel de embalses (%)", "#1565c0"),
             ("Aportes_Pct", "Aportes (% de la media)", "#2e7d32")]
    pares = [x for x in pares if x[0] in r.columns]
    if not pares:
        return None
    fig = make_subplots(rows=1, cols=len(pares),
                        subplot_titles=[f"vs {t}" for _c, t, _k in pares])
    rs, notas = [], []
    for i, (col, titulo, color) in enumerate(pares, start=1):
        d = r[[col, col_y]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(d) < 4:
            continue
        x, y = d[col].to_numpy(dtype="float64"), d[col_y].to_numpy(dtype="float64")
        fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name=titulo, legendgroup=f"p{i}",
                                 marker=dict(color=color, size=8, opacity=.75,
                                             line=dict(color="white", width=.6)),
                                 hovertemplate=f"{titulo} %{{x:,.1f}}<br>precio %{{y:,.0f}} COP/kWh"
                                               "<extra></extra>"), row=1, col=i)
        if np.isfinite(x).all() and float(np.std(x)) > 0:
            b1, b0 = np.polyfit(x, y, 1)
            xs = np.linspace(float(x.min()), float(x.max()), 20)
            fig.add_trace(go.Scatter(x=xs, y=b0 + b1 * xs, mode="lines", showlegend=False,
                                     legendgroup=f"p{i}", line=dict(color=ROJO, width=2, dash="dash")),
                          row=1, col=i)
            pear = float(np.corrcoef(x, y)[0, 1])
        else:
            pear = float("nan")
        rs.append((titulo, pear, len(d)))
        notas.append(f"{titulo}: r = {pear:+.2f} (n={len(d)})")
    if not rs:
        return None
    fig.update_layout(height=360, margin=dict(t=74, b=64),
                      title_text="Precio de bolsa contra las tres variables que lo explican — "
                                 "lectura individual de cada par",
                      title_font_size=13, showlegend=False,
                      annotations=[dict(text="Análisis exploratorio; correlación no implica causalidad.",
                                        xref="paper", yref="paper", x=0.5, y=-0.14, showarrow=False,
                                        font=dict(size=9, color="#546E7A"))])
    for i in range(1, len(pares) + 1):
        fig.update_xaxes(title_text=pares[i - 1][1], row=1, col=i, showgrid=True, gridwidth=.5)
        fig.update_yaxes(title_text="COP/kWh" if i == 1 else "", row=1, col=i, showgrid=True,
                         gridwidth=.5, tickformat=",.0f")
    mejor = max(rs, key=lambda t: abs(t[1]) if np.isfinite(t[1]) else -1)
    return {"fig": fig, "leyenda": _leyenda(
        "Celdas 76-80 del notebook (`fig_v2_04_1`/`fig_v2_04_2`): cada par en su propio scatter",
        "Tres nubes de puntos diarias con su recta de mínimos cuadrados y su r de Pearson. La matriz "
        "de correlaciones dice *cuánto*; estos paneles dicen *cómo* (lineal, con umbral, o plano). "
        + " · ".join(notas),
        f"El par con más fuerza en esta ventana es «{mejor[0]}» (r = {mejor[1]:+.2f}): es la variable "
        "que conviene monitoriar para anticipar la factura. Si el precio sube con la participación "
        "térmica pero la nube se curva hacia arriba al final, el costo no es lineal: estás entrando en "
        "horas de escasez, donde un MW adicional vale 10-50× más.",
        "En El Niño la nube «embalses → precio» se inclina hacia abajo a la izquierda (embalses bajos y "
        "precio alto) y la «térmica → precio» se aprieta: la dispersión que *desaparece* es la señal de "
        "que el mercado ya descuenta la sequía.",
        "resumen_diario (Demanda · Precio_Ponderado · Participación térmica · Embalses · Aportes) · "
        f"{len(r)} días")}


def fig_09_heatmap_precio_hora(ctx: dict) -> dict | None:
    s = ctx["sistema"]
    if s.empty or "Costo_Marginal_COP_kWh" not in s:
        return None
    d = s.copy()
    d["Dia"] = pd.to_datetime(d["Fecha"]).dt.strftime("%d-%b")
    p = d.pivot_table(index="Dia", columns="Hora", values="Costo_Marginal_COP_kWh", aggfunc="mean")
    p = _ordenar_por_fecha(p, d["Dia"], d["Fecha"])
    fig = _fig(ctx, min(720, 16 * len(p) + 170))
    fig.add_trace(go.Heatmap(z=p.values, x=[f"{h:02d}h" for h in p.columns], y=p.index.astype(str),
                            colorscale=[[0, "#f7fbff"], [0.55, AMBAR], [1, ROJO]], name="COP/kWh",
                            hovertemplate="%{y} · %{x}<br>%{z:,.0f} COP/kWh<extra></extra>"))
    fig.update_layout(xaxis_title="Hora", yaxis_title="Día", yaxis_autorange="reversed")
    q95 = float(np.nanquantile(p.values.astype(float), 0.95))
    return {"fig": fig, "leyenda": _leyenda(
        "Heatmap precio hora × día (el mapa del riesgo horario)",
        f"Costo marginal medio por hora y día; los bloques en rojo son horas ≥ percentil 95 ({q95:,.0f} COP/kWh).",
        "Si las franjas rojas se corren hacia la tarde-noche y crecen en ancho, el costo de la "
        "energía ya no es un evento puntual sino una tendencia: toca renegociar contratos o mover "
        "carga.",
        "En El Niño las franjas rojas se extienden de 3-4 a 8-10 horas diarias (térmica mandando el "
        "precio casi toda la noche).", "CostMargDesp/Sistema (hourly) · XM Bienda")}


def fig_10_perfiles_solares(ctx: dict) -> dict | None:
    g = ctx["gen_enr"]
    if g is None or g.empty or "Tecnologia" not in g:
        return None
    sol = g[g["Tecnologia"].isin(["SOLAR"])]
    if sol.empty:
        return None
    d = sol.copy()
    d["Mes"] = pd.to_datetime(d["Fecha"]).dt.strftime("%Y-%m")
    p = d.pivot_table(index="Mes", columns="Hora", values="Generacion_kWh", aggfunc="sum") / 1e6
    p = p.loc[sorted(p.index)]
    fig = _fig(ctx, 380)
    fig.add_trace(go.Heatmap(z=p.values, x=[f"{h:02d}h" for h in p.columns], y=p.index.astype(str),
                            colorscale="Sunset", name="GWh"))
    fig.update_layout(xaxis_title="Hora", yaxis_title="Mes", yaxis_autorange="reversed")
    return {"fig": fig, "leyenda": _leyenda(
        "Perfiles solares (producción por hora y mes)",
        "Generación solar agregada por hora, organizada por mes.",
        "Si la franja productiva se acorta o baja de intensidad, tus horas de autoconsumo se "
        "reducen: revisa el dimensionamiento de baterías antes de la próxima temporada seca.",
        "Paradoja útil: en El Niño el solar suele producir MÁS (menos nubosidad) justo cuando la "
        "hidro cae; por eso es el activo de cobertura natural del sistema colombiano.", "Gene/Mercado")}


# ------------------------------ figuras v3 (Prof. Rivera) ----------------------
def fig_v3_01_cen_margen(ctx: dict) -> dict | None:
    c = ctx["cen_diario"]
    if c is None or c.empty:
        return None
    fig = _fig(ctx, 460)
    cols = [x for x in c.columns if x.startswith("CEN_") and x.endswith("_MW") and x != "CEN_Total_MW"]
    orden = [f"CEN_{t}_MW" for t in TECNOLOGIAS_ORDEN if f"CEN_{t}_MW" in cols]
    for col in orden + [x for x in cols if x not in orden]:
        fig.add_trace(go.Scatter(x=c["Fecha"], y=c[col], name=col.replace("CEN_", "").replace("_MW", ""),
                                stackgroup="cen",
                                line=dict(width=0.5, color=_escala_tecnicas().get(col.replace("CEN_", "").replace("_MW", ""), "#999"))))
    if "Margen_pct" in c:
        fig.add_trace(go.Scatter(x=c["Fecha"], y=c["Margen_pct"], name="Margen de reserva (%)", yaxis="y2",
                                 line=dict(color=ROJO, width=2.6)))
        fig.add_hline(y=15, line=dict(color=ROJO, dash="dash"), annotation_text="15 % crítico",
                      annotation_font_size=10, yref="y2")
    fig.update_layout(yaxis_title="Capacidad Efectiva Neta (MW)",
                      yaxis2=dict(title="Margen (%)", overlaying="y", side="right", showgrid=False),
                      xaxis_title="Día")
    mrg = c.get("Margen_pct", pd.Series(dtype=float)).dropna()
    crit = int((mrg < 15).sum()) if len(mrg) else 0
    return {"fig": fig, "leyenda": _leyenda(
        "CEN por tecnología y margen de reserva diario",
        "Capacidad Efectiva Neta apilada por tecnología (MW) y margen de reserva sobre la demanda "
        "máxima programada, con la línea de 15 % marcada como crítico.",
        f"{crit} día(s) con margen < 15 % en la ventana. Si el margen cae y la térmica domina el "
        "apilado, el sistema pierde respaldo: es el momento de congelar salidas por mantenimiento.",
        "El Niño ataca dos veces: baja la CEN hidráulica (menos agua) y sube la demanda (sequía/calor); "
        "el margen se comprime por los dos extremos.",
        "CapEfecNeta/Recurso + DemaMaxPot/Sistema (rezago ~2-6 semanas en esta última)")}


def fig_v3_01b_capacidad_composicion(ctx: dict) -> dict | None:
    """Espejo fiel de `graficar_capacidad_composicion` (celda 131, `fig_v3_01` del notebook v3).

    Panel A: CEN media por tecnología con su participación y el conteo de recursos.
    Panel B: evolución diaria de la CEN apilada por tecnología. Mismas fórmulas que el cuaderno
    (media de `Potencia_Confiable_kW/1e3` por día y tecnología).
    """
    cap = ctx.get("cen_recurso", pd.DataFrame())
    if cap is None or cap.empty:
        return None
    dim = ctx.get("dim_plantas", pd.DataFrame())
    d = cap.copy()
    if "Tecnologia" not in d.columns and dim is not None and not dim.empty \
            and "Tecnologia" in dim and "Codigo_Planta" in d.columns:
        d = d.merge(dim[["Codigo_Planta", "Tecnologia"]].drop_duplicates("Codigo_Planta"),
                    on="Codigo_Planta", how="left")
    if "Tecnologia" not in d.columns:
        return None
    d["Tecnologia"] = d["Tecnologia"].fillna("SIN CATALOGAR").astype(str).str.upper()
    d["Fecha"] = pd.to_datetime(d["Fecha"], errors="coerce")
    col = next((x for x in ("Potencia_Confiable_kW", "CEN_kW", "Capacidad_kW") if x in d.columns), None)
    if col is None:
        return None
    d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["Fecha", col])
    if d.empty:
        return None
    diario = d.pivot_table(index="Fecha", columns="Tecnologia", values=col, aggfunc="sum",
                           fill_value=0.0) / 1e3            # MW por día × tecnología
    res = pd.DataFrame({
        "CEN_MW_medio": diario.mean(),
        "Recursos": d.groupby("Tecnologia")["Codigo_Planta"].nunique() if "Codigo_Planta" in d else 0,
    }).sort_values("CEN_MW_medio")
    if res.empty:
        return None
    res["Participacion_pct"] = 100 * res["CEN_MW_medio"] / float(res["CEN_MW_medio"].sum() or np.nan)
    fig = make_subplots(rows=1, cols=2, column_widths=[0.42, 0.58],
                        subplot_titles=("CEN media por tecnología", "Evolución diaria de la CEN (MW)"))
    for tec in res.index:
        color = color_tecnologia(str(tec))
        fig.add_trace(go.Bar(y=[str(tec)], x=[float(res.loc[tec, "CEN_MW_medio"])], orientation="h",
                             name=str(tec), marker_color=color, legendgroup=str(tec), showlegend=False,
                             customdata=[[float(res.loc[tec, "Participacion_pct"]),
                                          int(res.loc[tec, "Recursos"] or 0)]],
                             hovertemplate=f"{tec}: %{{x:,.0f}} MW · %{{customdata[0]:.1f}} % · "
                                           "n=%{customdata[1]}<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=diario.index, y=diario[tec], name=str(tec), stackgroup="one",
                                 line=dict(width=.6, color=color), legendgroup=str(tec),
                                 hovertemplate=f"{tec}: %{{y:,.0f}} MW<extra></extra>"), row=1, col=2)
    maxmo = float(res["CEN_MW_medio"].max())
    for i, tec in enumerate(res.index):
        fig.add_annotation(text=f"{res.loc[tec, 'CEN_MW_medio']:,.0f} MW ({res.loc[tec, 'Participacion_pct']:.1f} %)",
                           x=maxmo * 1.02, y=str(tec), xanchor="left", showarrow=False, font=dict(size=8.5),
                           xref="x", yref="y")
    fig.update_layout(height=430, margin=dict(t=70, b=58),
                      title_text="De qué está hecho el parque: CEN efectiva neta por tecnología y su "
                                 "evolución diaria",
                      title_font_size=13, legend=dict(orientation="h", y=1.11, x=0, font=dict(size=9)),
                      barmode="stack")
    fig.update_xaxes(range=[0, maxmo * 1.42], tickformat=",.0f", title_text="CEN media (MW)", row=1, col=1)
    fig.update_yaxes(title_text="", row=1, col=1)
    fig.update_yaxes(title_text="MW", row=1, col=2, tickformat=",.0f")
    _eje_ventana(fig, ctx)
    hid = sum(float(res.loc[t, "Participacion_pct"]) for t in res.index if "HIDR" in t)
    term = sum(float(res.loc[t, "Participacion_pct"]) for t in res.index
               if any(k in t for k in ("TERM", "CARB", "GAS")))
    var = float(diario.sum(axis=1).pct_change().abs().max() * 100) if len(diario) > 1 else 0.0
    return {"fig": fig, "leyenda": _leyenda(
        "Celda 131 del notebook (`fig_v3_01`): composición y evolución de la CEN del SIN",
        "Izquierda: los MW efectivos netos medios de cada tecnología en la ventana, con su % del total "
        "y cuántos recursos aporta (etiqueta al lado de la barra, como en el cuaderno). Derecha: la suma "
        "apilada por día, para ver si la capacidad disponible se mueve (mantenimientos, fuera de "
        f"servicio, reposición estacional). La CEN total varió hasta {var:.1f} % de un día para otro.",
        f"Con {hid:.0f} % hídrico y {term:.0f} % térmico de la CEN, la exposición del sistema a una "
        "sequía se lee aquí antes que en el precio: si la franja térmica es la que crece en los días "
        "secos, tu tarifa está indexada al combustible. Un parque con solar/eólica crecientes amortigua "
        "el golpe de la hidro, pero no cubre la noche.",
        "En El Niño la hidro pierde *energía*, no *capacidad*: por eso este gráfico se ve plano mientras "
        "el factor de planta (celda 139) se desploma. La mezcla de capacidad que ves aquí es el techo de "
        "lo que el Niño puede ajustar; el resto lo pone el despacho térmico y su CO₂.",
        "CapEfecNeta/Recurso × ListadoRecursos · " + f"{len(diario)} días × {len(res)} tecnologías")}


def fig_v3_02_fp_tecnologia(ctx: dict) -> dict | None:
    """Factor de planta por tecnología: media ponderada por CEN (no promedio de plantas).

    Se pintan las dos lecturas posibles para que el gráfico no se preste a error: la barra es el FP
    energético de la tecnología (ΣkWh ÷ (ΣkW × horas)) y el rombo negro es la mediana del FP de las
    plantas individuales. Los valores van escritos fuera de la barra con `cliponaxis=False`, así el
    solar (FP bajo pero relevante) se lee siempre.
    """
    fp = ctx.get("fp")
    if fp is None or fp.empty or "Tecnologia" not in fp or "FP_pct" not in fp:
        return None
    d = fp.copy()
    for c in ("Gen_kWh_Mes", "CEN_kW", "Horas_Mes", "FP_pct"):
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d["Tecnologia"] = d["Tecnologia"].astype(str).str.upper().replace({"NAN": "SIN CATALOGAR"})
    if not {"Gen_kWh_Mes", "CEN_kW", "Horas_Mes"}.issubset(d.columns):
        g = d.dropna(subset=["FP_pct"]).groupby("Tecnologia", as_index=False)["FP_pct"].agg(
            FP_pond="mean", n="size")
    else:
        agg = d.groupby("Tecnologia", as_index=False).agg(
            Gen_kWh=("Gen_kWh_Mes", "sum"), CEN_kW=("CEN_kW", "sum"),
            Horas=("Horas_Mes", "max"), n=("Codigo_Planta", "nunique"))
        agg["FP_pond"] = 100 * agg["Gen_kWh"] / (agg["CEN_kW"] * agg["Horas"]).replace(0, np.nan)
        agg["n"] = agg["n"].astype(int)
        g = agg
    med = d.dropna(subset=["FP_pct"]).groupby("Tecnologia", as_index=False)["FP_pct"].median(
    ).rename(columns={"FP_pct": "FP_mediana"})
    g = g.merge(med, on="Tecnologia", how="left")
    g = g[g["n"] >= 1].sort_values("FP_pond", ascending=True).reset_index(drop=True)
    if g.empty or not np.isfinite(g["FP_pond"]).any():
        return None
    fig = _fig(ctx, max(340, 46 * len(g) + 150))
    colores = [COLOR_TECNOLOGIAS.get(str(t).upper(), "#9aa0a6") for t in g["Tecnologia"]]
    fig.add_trace(go.Bar(x=g["FP_pond"], y=[str(t).title() for t in g["Tecnologia"]], orientation="h",
                         marker_color=colores, name="FP energético (ΣkWh ÷ ΣkW·h)",
                         text=[f"{v:.1f} %" for v in g["FP_pond"]], textposition="outside",
                         textfont=dict(size=11, color="#222"), cliponaxis=False,
                         customdata=pd.DataFrame({"cen": g.get("CEN_kW", pd.Series([float("nan")] * len(g))),
                                                  "gen": g.get("Gen_kWh", pd.Series([float("nan")] * len(g))),
                                                  "n": g["n"]}),
                         hovertemplate=("%{y}: FP %{x:.1f} %<br>CEN %{customdata[0]:,.0f} MW · "
                                        "energía %{customdata[1]:,.0f} MWh · %{customdata[2]} planta(s)"
                                        "<extra></extra>")))
    fig.add_trace(go.Scatter(x=g["FP_mediana"], y=[str(t).title() for t in g["Tecnologia"]], mode="markers",
                             marker=dict(symbol="diamond", size=10, color="#111",
                                         line=dict(color="white", width=1.2)),
                             name="Mediana FP por planta",
                             hovertemplate="%{y}: mediana por planta %{x:.1f} %<extra></extra>"))
    fig.add_vline(x=100, line=dict(color=ROJO, width=1, dash="dash"),
                  annotation_text="100 % = generó toda su CEN todas las horas", annotation_font_size=9,
                  annotation_position="top right")
    tope = float(np.nanmax(list(g["FP_pond"].dropna()) + list(g["FP_mediana"].dropna())))
    fig.update_layout(xaxis=dict(title="Factor de planta (%)", range=[0, max(115, tope * 1.30)]),
                      yaxis_title=None, legend=dict(orientation="h", y=1.10, x=0),
                      title_text="Factor de planta por tecnología · ponderado por energía, no por planta",
                      title_font_size=13)
    filas = []
    for _, f in g.sort_values("FP_pond", ascending=False).iterrows():
        filas.append(f"{str(f['Tecnologia']).title()} {float(f['FP_pond']):.1f} % "
                     f"(mediana por planta {float(f['FP_mediana']):.1f} %, {int(f['n'])} pl.)")
    return {"fig": fig, "leyenda": _leyenda(
        "¿Qué tan aprovechada está la capacidad instalada de cada tecnología?",
        "FP = kWh generados ÷ (kW de CEN × horas del mes). La barra pondera por energía (Σ de todas las "
        "plantas de la tecnología); el rombo negro es la mediana del FP planta a planta. La línea roja "
        "marca el techo físico: 100 % significaría generar toda la CEN todas las horas.",
        (" · ".join(filas[:5]) + ". Si la barra y el rombo se separan mucho, hay plantas de la "
         "tecnología que arrastran el promedio (mantenimiento o restricción)."),
        "En El Niño la barra de HIDRAULICA cae y la de TERMICA/COGENERADOR sube: esa tijera es la "
        "medida más rápida de cuánto carbón o gas se está encendiendo para tapar el hueco de agua.",
        "factores_planta(): Gene + CapEfecNeta (misma fórmula que la celda v3, ahora agregada por "
        "energía)")}



def fig_v3_03_fp_plantas(ctx: dict) -> dict | None:
    fp = ctx["fp"]
    if fp is None or fp.empty:
        return None
    tec = fp.get("Tecnologia", pd.Series("TODAS", index=fp.index))
    sub = fp.assign(Tecnologia=tec).dropna(subset=["FP_pct"])
    if sub.empty:
        return None
    fig = _fig(ctx, 420)
    for t in [x for x in TECNOLOGIAS_ORDEN if x in set(sub["Tecnologia"])]:
        d = sub[sub["Tecnologia"] == t]
        fig.add_trace(go.Box(y=d["FP_pct"], name=t, marker_color=_escala_tecnicas()[t],
                             boxpoints="suspectedoutliers"))
    fig.update_layout(yaxis_title="Factor de planta (%)", xaxis_title="Tecnología")
    return {"fig": fig, "leyenda": _leyenda(
        "Distribución del factor de planta por tecnología",
        "Caja y bigotes del FP mensual de cada planta, agrupado por tecnología.",
        "Las colas bajas señalan plantas que no rinden (mantenimiento, restricción, recurso): "
        "candidatas a revisión antes de firmarles un PPA de capacidad.",
        "En sequía las plantas térmicas con FP alto y CEN alta son las que sostienen el sistema; "
        "conócelas porque serán las que negocien el precio.", "FP mensual por planta")}


def fig_v3_04b_heatmap_fp_diario(ctx: dict) -> dict | None:
    """Espejo fiel de `graficar_heatmap_factor_planta_diario` (celda 139 del notebook, `fig_v3_04`).

    FP diario del SIN por tecnología = 100 · ΣGWh(día,tec) / (CEN_MW(día,tec) · 24 h), con las
    tecnologías ordenadas por FP promedio — exactamente la fórmula y el orden del notebook.
    """
    g = ctx.get("gen_enr", pd.DataFrame())
    cap = ctx.get("cen_recurso", pd.DataFrame())
    if g is None or g.empty or cap is None or cap.empty:
        return None
    if "Tecnologia" not in g.columns:
        return None
    dim = ctx.get("dim_plantas", pd.DataFrame())
    cap = cap.copy()
    if "Tecnologia" not in cap.columns and "Codigo_Planta" in cap.columns \
            and dim is not None and not dim.empty and "Tecnologia" in dim:
        cap = cap.merge(dim[["Codigo_Planta", "Tecnologia"]].drop_duplicates("Codigo_Planta"),
                        on="Codigo_Planta", how="left")
    if "Tecnologia" not in cap.columns:
        cap["Tecnologia"] = "TODAS"
    cap["Tecnologia"] = cap["Tecnologia"].fillna("SIN CATALOGAR").astype(str).str.upper()
    gg = g.copy()
    gg["Fecha"] = pd.to_datetime(gg["Fecha"], errors="coerce")
    cap["Fecha"] = pd.to_datetime(cap["Fecha"], errors="coerce")
    col_cap = next((x for x in ("Potencia_Confiable_kW", "CEN_kW", "Capacidad_kW") if x in cap), None)
    if col_cap is None or "Generacion_kWh" not in gg:
        return None
    gen_dia = (gg.dropna(subset=["Fecha"]).groupby(["Fecha", "Tecnologia"])["Generacion_kWh"]
               .sum(min_count=1).unstack() / 1e3)                      # MWh como en el notebook
    cen_dia = (cap.dropna(subset=["Fecha"]).pivot_table(
        index="Fecha", columns="Tecnologia", values=col_cap, aggfunc="sum", fill_value=0.0) / 1e3)
    tec = [t for t in gen_dia.columns if t in cen_dia.columns]
    if not tec or gen_dia.empty:
        return None
    fp = 100.0 * gen_dia[tec] / (cen_dia[tec].replace(0, np.nan) * 24.0)
    fp = fp.dropna(how="all", axis=0).dropna(how="all", axis=1)
    if fp.empty:
        return None
    orden = fp.mean().sort_values(ascending=False).index
    fp = fp[orden]
    dias = [f"{pd.Timestamp(d):%d %b}" for d in fp.index]
    z = fp.T.reindex(list(orden)).values.astype(float)                  # filas = tecnología, cols = día
    fig = _fig(ctx, max(320, 26 * len(orden) + 170))
    fig.add_trace(go.Heatmap(z=z, x=dias, y=list(orden), name="FP %", colorscale="YlGnBu",
                             zmin=0, zmax=100, colorbar=dict(title="FP %"),
                             xgap=0.6, ygap=0.6, showscale=True,
                             hovertemplate="%{y} · %{x}<br>FP %{z:.1f} %<extra></extra>"))
    if len(dias) <= 16:                                   # anotación dentro de la celda, como en el notebook
        for iy, tec in enumerate(orden):
            for ix in range(len(dias)):
                val = z[iy][ix]
                if np.isfinite(val):
                    fig.add_annotation(x=dias[ix], y=tec, text=f"{val:.0f}", showarrow=False,
                                       font=dict(size=8, color=("white" if val > 62 else "#111")))
    fig.update_layout(xaxis_title="Día (la ventana bajo evaluación)", yaxis_title="",
                      title_text="Factor de planta diario del SIN por tecnología — "
                                 "generación real ÷ (CEN del día × 24 h)",
                      title_font_size=13, yaxis=dict(automargin=True))
    _eje_ventana(fig, ctx)
    pico = float(np.nanmax(z)) if z.size else float("nan")
    bajo = float(np.nanmin(z)) if z.size else float("nan")
    peor_tec = str(orden[-1]) if len(orden) else "—"
    mejor_tec = str(orden[0]) if len(orden) else "—"
    return {"fig": fig, "leyenda": _leyenda(
        "Celda 139 del notebook (`fig_v3_04`): mapa de calor del factor de planta diario",
        "Cada celda es un día × tecnología: GWh generados ese día divididos por la energía teórica "
        "de esa tecnología ese día (CEN efectiva × 24 h), en %. Se ve si las plantas trabajan cerca de "
        "su máximo o arrastran restricciones/fuera de servicio. Escala fija 0-100 % para poder comparar "
        "días entre sí; las tecnologías van ordenadas de mayor a menor FP promedio.",
        f"FP máximo {pico:.0f} % y mínimo {bajo:.0f} % en la ventana. La tecnología con el FP más alto "
        f"es {mejor_tec} (está al límite: cualquier mantenimiento duele) y la más holgada es "
        f"{peor_tec}. Un día oscuro en toda la fila de térmica = despacho por debajo de lo que podrías "
        "pagar; un día claro = estás comprando energía cara y cara también en CO₂.",
        "En El Niño la fila HÍDRICA se apaga en los días secos y las filas TÉRMICA/CARBÓN se encienden: "
        "ese desplazamiento en el mapa es la foto del mecanismo de transmisión, y anticipa el precio. "
        "Solar con FP plano y bajo en episodio ENSO = menos amortiguación de la que promete su CEN.",
        "Gene_Sistema/Gene_Recurso ⊕ CapEfecNeta/Recurso · "
        f"{len(dias)} días × {len(orden)} tecnologías")}


def fig_v3_04_costo_distribucion(ctx: dict) -> dict | None:
    cm = ctx["costo_marginal"]
    if cm is None or cm.empty or "Costo_Marginal_COP_kWh" not in cm:
        return None
    v = cm["Costo_Marginal_COP_kWh"].dropna()
    fig = _fig(ctx, 400)
    fig.add_trace(go.Histogram(x=v, nbinsx=70, name="Horas", marker_color=AZUL))
    for q, nom, col in ((0.5, "mediana", VERDE), (0.95, "p95", AMBAR), (0.99, "p99", ROJO)):
        val = float(np.quantile(v, q))
        fig.add_vline(x=val, line=dict(color=col, dash="dash"), annotation_text=f"{nom} {val:,.0f}",
                      annotation_font_size=10)
    fig.update_layout(xaxis_title="Costo marginal de despacho (COP/kWh)", yaxis_title="Horas")
    p99 = float(np.quantile(v, 0.99)); med = float(np.median(v))
    return {"fig": fig, "leyenda": _leyenda(
        "Distribución del costo marginal (el precio real del sistema)",
        f"Histograma horario del costo marginal de despacho con mediana ({med:,.0f}) y percentiles "
        f"95/99 ({p99:,.0f} COP/kWh).",
        "Si la cola derecha pesa (muchas horas sobre p95), el contrato a precio fijo te protege: el "
        "costo esperado de compra está dominado por esas horas.",
        f"El Niño engrosa la cola: en episodios previos el p99 se multiplicó ×3 respecto a años "
        f"neutrales, porque el precio pasa a fijarlo la térmica más cara.",
        "CostMargDesp/Sistema (hourly) · XM Bienda")}


def fig_v3_05_costo_vs_aportes(ctx: dict) -> dict | None:
    r = ctx["resumen"]
    if r.empty or "Precio_Ponderado_COP_kWh" not in r or "Aportes_Pct" not in r:
        return None
    fig = _fig(ctx, 420)
    fase = ctx["nino"].get("Fase_operativa")
    fig.add_trace(go.Scatter(x=r["Aportes_Pct"], y=r["Precio_Ponderado_COP_kWh"], mode="markers",
                             name="días", marker=dict(size=9, color=AZUL, opacity=.7,
                                                      line=dict(width=.5, color="white"))))
    z = np.polyfit(r["Aportes_Pct"], r["Precio_Ponderado_COP_kWh"], 1)
    xs = np.linspace(r["Aportes_Pct"].min(), r["Aportes_Pct"].max(), 50)
    fig.add_trace(go.Scatter(x=xs, y=np.polyval(z, xs), name="tendencia", line=dict(color=ROJO, dash="dash")))
    fig.update_layout(xaxis_title="Aportes (% de la media histórica)", yaxis_title="Precio ponderado (COP/kWh)",
                      hovermode="closest")
    cc = float(r[["Aportes_Pct", "Precio_Ponderado_COP_kWh"]].dropna().corr().iloc[0, 1])
    return {"fig": fig, "leyenda": _leyenda(
        "Aportes vs precio (el canal físico de El Niño)",
        "Cada punto es un día: aportes relativos en X, precio del mercado en Y, con la recta de ajuste.",
        f"r = {cc:+.2f}. Si es claramente negativa, cada punto porcentual que caigan los aportes "
        "tiene un precio asociado: es tu elástico para valorar coberturas o proyectos de eficiencia.",
        "Este es el gráfico que se convierte en 'pantalla de control' durante El Niño: aportes bajo "
        "50 % con precio sobre el p95 histórico = escenario de alerta operativa.",
        "AporEner + CostMargDesp (diario)")}


def fig_v3_06_emisiones(ctx: dict) -> dict | None:
    e = ctx.get("emisiones_dia", pd.DataFrame())
    col_t = next((c for c in ("tCO2_XM", "tCO2") if c in e.columns), None)
    if e is None or e.empty or col_t is None:
        return None
    fig = _fig(ctx, 430)
    fig.add_trace(go.Bar(x=e["Fecha"], y=e[col_t], name="tCO₂/día (declarados por XM)",
                         marker_color="rgba(87,60,28,.75)"))
    if "Intensidad_tCO2_MWh" in e:
        fig.add_trace(go.Scatter(x=e["Fecha"], y=e["Intensidad_tCO2_MWh"], name="tCO₂/MWh", yaxis="y2",
                                 line=dict(color=ROJO, width=2.2)))
        for um, col in ((0.2, VERDE), (0.4, AMBAR)):
            fig.add_hline(y=um, line=dict(color=col, dash="dot"), yref="y2", annotation_text=f"{um} tCO₂/MWh",
                          annotation_font_size=9)
        fig.update_layout(yaxis2=dict(title="Intensidad (tCO₂/MWh)", overlaying="y", side="right", showgrid=False))
    fig.update_layout(xaxis_title="Día", yaxis_title="Emisiones (tCO₂/día)", barmode="stack")
    tot = float(e[col_t].sum())
    inte = float(pd.to_numeric(e.get("Intensidad_tCO2_MWh", pd.Series(dtype=float)),
                                errors="coerce").mean())
    nrec = e["Recursos_reportados"].mean() if "Recursos_reportados" in e else float("nan")
    fuente_int = (ctx.get("notas_emisiones") or {}).get("fuente_intensidad", "ratio XM")
    return {"fig": fig, "leyenda": _leyenda(
        "Emisiones diarias e intensidad de carbono del despacho",
        ("tCO₂ declarados por XM por día (barras; XM reporta "
         f"{nrec:.0f} recursos-combustible/día) y, sobre el eje derecho, la intensidad del despacho en "
         f"tCO₂e/MWh según {fuente_int}, con las bandas 0.2/0.4 que separan despacho limpio / medio / "
         "sucio.") if nrec == nrec else
        (f"tCO₂ declarados por XM por día y la intensidad del despacho en tCO₂e/MWh según {fuente_int}, "
         "con las bandas 0.2/0.4 que separan despacho limpio / medio / sucio."),
        f"En la ventana se declararon {tot:,.0f} tCO₂ con intensidad media {inte:.3f} tCO₂e/MWh. "
        "Si compras energía en el mercado, esa es tu huella Alcance 2 implícita: úsala para exigir "
        "contratos con respaldo renovable cuando la proyección de ENSO es cálida.",
        "En El Niño las emisiones suben porque la térmica sustituye a la hidro: el factor de emisión "
        "promedio del país (~0.12-0.15 tCO₂/MWh típicos) puede duplicarse en los peores meses.",
        "EmisionesCO2/RecursoComb · factorEmisionCO2e (UPME/XM)")}


def fig_v3_07_ranking_plantas(ctx: dict) -> dict | None:
    e = ctx.get("emisiones", pd.DataFrame())
    if e is None or e.empty or "Codigo_Planta" not in e or "tCO2" not in e:
        return None
    g = (e.groupby("Codigo_Planta").agg(tCO2=("tCO2", "sum"), horas=("Hora", "nunique"))
          .sort_values("tCO2", ascending=False).head(15))
    dim = ctx["dim_plantas"]
    if dim is not None and not dim.empty:
        g = g.reset_index().merge(dim[["Codigo_Planta", "Nombre_Planta", "Tecnologia", "Fuente_Energia"]]
                                  .drop_duplicates("Codigo_Planta"), on="Codigo_Planta", how="left")
    else:
        g = g.reset_index()
    fig = _fig(ctx, 470)
    teces = g.get("Tecnologia", pd.Series("—", index=g.index)).astype(str)
    for tec_grupo in sorted(teces.unique()):
        msk = teces == tec_grupo
        fig.add_trace(go.Bar(
            x=g.loc[msk].get("Nombre_Planta", g.loc[msk]["Codigo_Planta"]), y=g.loc[msk]["tCO2"],
            marker_color=_escala_tecnicas().get(tec_grupo, "#8d6e63"), name=tec_grupo,
            customdata=np.stack([g.loc[msk]["horas"].to_numpy(),
                                 g.loc[msk].get("Fuente_Energia", pd.Series("", index=g.index)).astype(str).to_numpy()],
                                axis=-1),
            hovertemplate="%{x}<br>%{y:,.0f} tCO₂ · %{customdata[0]:.0f} h despachadas<br>"
                          "%{customdata[1]}<extra>" + tec_grupo + "</extra>"))
    fig.update_layout(xaxis_tickangle=-30, yaxis_title="Emisiones totales en la ventana (tCO₂)",
                      xaxis_title="Planta")
    return {"fig": fig, "leyenda": _leyenda(
        "Top 15 plantas emisoras (Pareto del carbono)",
        "Emisiones acumuladas por planta en la ventana, coloreadas por tecnología, con sus horas "
        "despachadas en el hover.",
        "El 20 % de las plantas genera el 80 % del CO₂: si tu objetivo es descarbonizar la compra o "
        "renegociar un portafolio, empieza por la cabeza de esta barra.",
        "En El Niño este ranking se mueve: las plantas de carbón/gas del interior escalan puestos, "
        "y un portafolio 'verde' puede dejar de serlo por效应 del despacho.",
        "EmisionesCO2/RecursoComb (la planta va en Values_Name o Values_code según el contenido)")}


def fig_v3_08_margen_reserva_bandas(ctx: dict) -> dict | None:
    c = ctx["cen_diario"]
    if c is None or c.empty or "Margen_pct" not in c:
        return None
    d = c.dropna(subset=["Margen_pct"])
    if d.empty:
        return None
    fig = _fig(ctx, 380)
    fig.add_trace(go.Scatter(x=d["Fecha"], y=d["Margen_pct"], mode="lines+markers", name="Margen %",
                             marker=dict(size=5, color=np.where(d["Margen_pct"] < 15, ROJO,
                                       np.where(d["Margen_pct"] < 25, AMBAR, VERDE))),
                             line=dict(color="#555", width=1)))
    fig.add_hrect(y0=0, y1=15, fillcolor="rgba(220,20,60,.10)", line_width=0, annotation_text="crítico")
    fig.add_hrect(y0=15, y1=25, fillcolor="rgba(255,165,2,.10)", line_width=0, annotation_text="ajustado")
    fig.update_layout(yaxis_title="Margen de reserva (%)", xaxis_title="Día")
    return {"fig": fig, "leyenda": _leyenda(
        "Margen de reserva con bandas de riesgo",
        "Margen (CEN − demanda máxima) sobre la CEN, con bandas <15 % (crítico) y 15-25 % (ajustado).",
        "Los días en la banda roja son los días en que una falla cualquiera puede forzar "
        "administración de demanda; ahí es donde un gran consumidor negocia interruptibilidad.",
        "En El Niño severo (2015-16, 2023-24) el margen pasó semanas en banda roja entre agosto y "
        "noviembre: usa este gráfico como termómetro del riesgo físico.",
        "CapEfecNeta (diaria, por recurso) vs DemaMaxPot (rezago de semanas)")}


# ------------------------------ figuras ENSO / Niño ----------------------------
def fig_enso_01_oni(ctx: dict) -> dict | None:
    n = ctx["nino"]
    if n is None or n.empty or "ONI" not in n:
        return None
    d = n.dropna(subset=["ONI"]).copy()
    if d.empty:
        return None
    d["Mes_pd"] = pd.PeriodIndex(d["Mes"].astype(str), freq="M")
    fig = _fig(ctx, 430)
    col = np.where(d["ONI"] >= UMBRAL_NINO, ROJO, np.where(d["ONI"] <= -UMBRAL_NINO, CELESTE, "#9aa0a6"))
    fig.add_trace(go.Bar(x=d["Mes_pd"].dt.to_timestamp(), y=d["ONI"], name="ONI (3 meses)",
                         marker_color=col, hovertemplate="%{x|%b-%Y}: %{y:+.2f} °C<extra></extra>"))
    for y, c, txt in ((UMBRAL_NINO, ROJO, "+0.5 El Niño"), (-UMBRAL_NINO, CELESTE, "−0.5 La Niña")):
        fig.add_hline(y=y, line=dict(color=c, dash="dash"), annotation_text=txt, annotation_font_size=10)
    ult = d["Mes_pd"].iloc[-1]
    fig.add_annotation(x=ult.to_timestamp(), y=float(d["ONI"].iloc[-1]) + 0.25,
                       text=f"<b>último dato NOAA: {ult}</b><br>ONI {d['ONI'].iloc[-1]:+.2f} °C · "
                            f"{'EL NIÑO ACTIVO' if d['ONI'].iloc[-1] >= UMBRAL_NINO else 'neutral'}",
                       showarrow=True, arrowhead=2, ax=-60, ay=-30, font=dict(size=11, color=ROJO),
                       bgcolor="rgba(255,255,255,.9)", bordercolor=ROJO)
    hoy_pd = pd.PeriodIndex([f"{_hoy():%Y-%m}"], freq="M")[0]
    if hoy_pd > ult:
        fig.add_vrect(x0=(ult + 1).to_timestamp().strftime("%Y-%m-%d"),
                      x1=hoy_pd.to_timestamp().strftime("%Y-%m-%d"),
                      fillcolor="rgba(220,20,60,.18)", line_width=0,
                      annotation_text="ago-2026: mes en curso<br>(sin ONI publicado)", annotation_font_size=9,
                      layer="below")
    fig.update_layout(xaxis_title="Mes (etiqueta = mes central de la estación de 3 meses)",
                      yaxis_title="Anomalía Niño3.4 (°C)")
    fig = _eje_ventana(fig, ctx, meses=84)
    return {"fig": fig, "leyenda": _leyenda(
        "Índice ONI completo (1950 → hoy) con el episodio 2026 resaltado",
        "Anomalía de temperatura superficial del Pacífico central (Niño3.4), suavizada a 3 meses. "
        "Barras rojas = El Niño (≥ +0.5 °C), azules = La Niña.",
        f"El cruce sostenido de +0.5 en {d['Mes'].iloc[-1]} marca el INICIO OPERATIVO del evento; "
        f"comparado con la historia, un pico como el actual (≥ +1.3) implica en Colombia 10-25 % "
        "menos lluvia y presión al alza sobre el precio.",
        "AGOSTO 2026: NOAA aún no publica el ONI de la estación JAS (sale inicios de septiembre), "
        "pero su Advisory del 13-ago-2026 ya declara El Niño activo y en fortalecimiento; el recuadro "
        "rojo del gráfico es exactamente ese hueco de publicación.",
        "CPC/NOAA oni.ascii.txt (se actualiza en cada arranque si hay red)")}


def fig_enso_02_evolutivo(ctx: dict) -> dict | None:
    """Embalses / aportes / precio DENTRO de la ventana, coloreados por la fase ENSO del mes.

    Versión 'ventana' de fig_v3_09: el eje X es exactamente el período bajo estudio, porque el
    cuadro largo (2015→) ya se ve en la pestaña 🕐 Perfiles × hora (panel ENSO de 4 filas).
    """
    r = ctx["resumen"]
    n = ctx.get("nino", pd.DataFrame())
    if r is None or r.empty or "Embalses_Pct" not in r:
        return None
    d = r.copy()
    d["Fecha"] = pd.to_datetime(d["Fecha"], errors="coerce")
    d["Mes"] = d["Fecha"].dt.to_period("M").astype(str)
    fase = oni = None
    if isinstance(n, pd.DataFrame) and not n.empty and "Mes" in n:
        nn = n[["Mes"] + [c for c in ("Fase", "ONI") if c in n.columns]].drop_duplicates("Mes")
        d = d.merge(nn, on="Mes", how="left")
        if "Fase" in d:
            fase = dict(zip(d["Mes"], d["Fase"]))
        if "ONI" in d:
            oni = dict(zip(d["Mes"], pd.to_numeric(d["ONI"], errors="coerce")))
    paneles = [("Embalses_Pct", "Embalses (% vol. útil)", AZUL),
               ("Aportes_Pct", "Aportes (% media histórica)", VERDE),
               ("Precio_Ponderado_COP_kWh", "Precio de bolsa (COP/kWh)", AMBAR)]
    uso = [p for p in paneles if p[0] in d.columns]
    if not uso:
        return None
    fig = make_subplots(rows=len(uso), cols=1, shared_xaxes=True, vertical_spacing=0.09,
                        subplot_titles=[t for _c, t, _k in uso])
    for i, (col, titulo, color) in enumerate(uso, start=1):
        y = pd.to_numeric(d[col], errors="coerce")
        fig.add_trace(go.Scatter(x=d["Fecha"], y=y, name=titulo, line=dict(color=color, width=2.1),
                                 fill="tozeroy" if i == 1 else None,
                                 fillcolor=_hex_a_rgba(color, 0.08) if i == 1 else None,
                                 mode="lines+markers", marker=dict(size=4),
                                 customdata=[str(fase.get(m, "Neutral")) for m in d["Mes"]] if fase else None,
                                 hovertemplate="%{x|%d %b} · %{y:,.1f}<extra>" + titulo + "</extra>"),
                      row=i, col=1)
        colores = [COLORES_FASE.get(fase.get(m, "Neutral"), "#9e9e9e") for m in d["Mes"]] if fase else None
        if colores:
            fig.add_trace(go.Bar(x=d["Fecha"], y=[0.020 * float(np.nanmax(y)) if np.isfinite(np.nanmax(y)) else 0.02] * len(d),
                                 marker_color=colores, width=0.9, showlegend=False, hoverinfo="skip"),
                          row=i, col=1)
    for yv, txt in ((60, "60 % alerta"), (40, "40 % crítico")):
        fig.add_hline(y=yv, row=1, col=1, line=dict(color="gray", width=1, dash="dash"),
                      annotation_text=txt, annotation_font_size=8.5, annotation_position="right")
    if any(c[0] == "Aportes_Pct" for c in uso):
        fig.add_hline(y=100, row=2 if any(x[0] == "Aportes_Pct" for x in uso[:2]) else 1, col=1,
                      line=dict(color=VERDE, width=1, dash="dot"),
                      annotation_text="media histórica", annotation_font_size=8.5,
                      annotation_position="right")
    for i in range(1, len(uso) + 1):
        fig.update_xaxes(row=i, col=1, range=[d["Fecha"].min() - pd.Timedelta(days=1),
                                              d["Fecha"].max() + pd.Timedelta(days=1)],
                         dtick="D3" if len(d) <= 45 else "M1")
    fig.update_yaxes(title_text="%" " / COP·kWh⁻¹")
    fig.update_layout(height=250 * len(uso) + 110, showlegend=False,
                      title_text=f"Fase ENSO y variables del SIN en la ventana {ctx['ini']} → {ctx['fin']} "
                                 "(franja de color = fase del mes)", title_font_size=13)
    textos = []
    for m in sorted(set(d["Mes"])):
        sub = d[d["Mes"] == m]
        if sub.empty:
            continue
        f_ = (fase or {}).get(m, "Neutral")
        o_ = (oni or {}).get(m, float("nan"))
        textos.append(f"{m}: fase {f_}" + (f", ONI {float(o_):+.2f} °C" if o_ == o_ else "") +
                      f", embalses medios {float(pd.to_numeric(sub['Embalses_Pct'], errors='coerce').mean()):.1f} %")
    return {"fig": fig, "leyenda": _leyenda(
        "Embalses, aportes y precio SOLO en la ventana bajo estudio (con su fase ENSO)",
        f"Tres paneles apilados comparten el eje X de {len(d)} día(s): {', '.join(t for _c, t, _k in uso)}. "
        "La barra de fondo de cada panel pinta la fase del mes (rojo = El Niño, azul = La Niña, gris = "
        "neutral) según el ONI de NOAA, no según un supuesto del tablero.",
        (" · ".join(textos) + ". Léelo así: si la línea de embalses baja mientras la de precio sube "
         "dentro del mismo mes rojo, el mecanismo ENSO→hidro→precio ya está operando en tu ventana."),
        "Cuando NOAA publique el ONI de la estación JAS-2026 (septiembre), el mes rojo pasa de "
        "'fase estimada' a 'fase oficial': la forma de las tres curvas ya es la evidencia previa.",
        "resumen_diario (v2) × nino_mensual (fase/ONI por mes)")}





def fig_enso_05_scatter(ctx: dict, var: str = "Embalses_Pct") -> dict | None:
    n = ctx["nino"]
    if n is None or n.empty or var not in n or "ONI" not in n:
        return None
    d = n.dropna(subset=[var, "ONI"])
    if d.empty:
        return None
    fig = _fig(ctx, 400)
    for f in ORDEN_FASE:
        s = d[d["Fase_operativa"] == f] if "Fase_operativa" in d else d[d["Fase"] == f]
        if s.empty:
            continue
        fig.add_trace(go.Scatter(x=s["ONI"], y=s[var], mode="markers", name=f,
                                 marker=(dict(color=COLORES_FASE[f], size=9, opacity=.8, symbol="diamond")
                                         if f == "El Niño" else dict(color=COLORES_FASE[f], size=7, opacity=.7)),
                                 customdata=s["Mes"], hovertemplate="%{customdata}<br>ONI %{x:.2f} → "
                                 + var + " %{y:.1f}<extra>" + f + "</extra>"))
    r = float(d[[var, "ONI"]].corr().iloc[0, 1])
    z = np.polyfit(d["ONI"], d[var], 1)
    xs = np.linspace(d["ONI"].min(), d["ONI"].max(), 40)
    fig.add_trace(go.Scatter(x=xs, y=np.polyval(z, xs), name=f"ajuste (r={r:+.2f})",
                             line=dict(color="#333", dash="dash", width=1.5)))
    u = d.iloc[-1]
    fig.add_trace(go.Scatter(x=[u["ONI"]], y=[u[var]], mode="markers", name="último mes",
                             marker=dict(symbol="star", size=16, color="black",
                                         line=dict(width=1.2, color="white"))))
    fig.update_layout(xaxis_title="ONI (°C)", yaxis_title=var, hovermode="closest")
    return {"fig": fig, "leyenda": _leyenda(
        f"ONI vs {var}: la recta que convierte clima en número operativo",
        "Cada punto es un mes desde 2015; la pendiente dice cuánto se mueve "
        f"{var.replace('_Pct', ' %').replace('_COP', ' COP/kWh')} por cada °C de ONI. r = {r:+.2f}.",
        f"Con el ONI actual puede estimar {var} esperado: si tu pronóstico interno es más optimista "
        "que la recta, estás subestimando el riesgo de este trimestre.",
        "La estrella negra es el último mes disponible (agosto 2026 con ONI heredado): si cae fuera "
        "de la nube, el evento está siendo más fuerte que la media histórica.",
        "serie mensual 2015→ + ONI NOAA")}


def fig_enso_06_ultima_onda(ctx: dict) -> dict | None:
    n = ctx["nino"]
    if n is None or n.empty or "Nino1_2" not in n:
        return None
    d = n.copy()
    d["Mes_pd"] = pd.PeriodIndex(d["Mes"].astype(str), freq="M")
    d = d[d["Mes_pd"] >= pd.Period("2023-01", freq="M")].dropna(subset=["Nino1_2"])
    if d.empty:
        return None
    fig = _fig(ctx, 380)
    fig.add_trace(go.Scatter(x=d["Mes_pd"].dt.to_timestamp(), y=d["Nino1_2"], name="Niño1+2 (Pacífico oriental)",
                             line=dict(color=ROJO, width=2.6),
                             fill="tozeroy", fillcolor="rgba(220,20,60,.10)"))
    fig.add_trace(go.Scatter(x=d["Mes_pd"].dt.to_timestamp(), y=d.get("Nino3_4", pd.Series(np.nan, index=d.index)),
                             name="Niño3.4 (Pacífico central)", line=dict(color=AZUL, width=2)))
    fig.add_hline(y=UMBRAL_NINO, line=dict(color="#888", dash="dot"), annotation_text="+0.5 (umbral)")
    _vline_anotada(fig, pd.Timestamp("2026-08-01"), "hoy: agosto 2026", ROJO)
    fig.update_layout(xaxis_title="Mes", yaxis_title="Anomalía (°C)")
    maximo = float(d["Nino1_2"].max())
    fig = _eje_ventana(fig, ctx, meses=48)
    return {"fig": fig, "leyenda": _leyenda(
        "El índice que sí mira Colombia: Niño1+2 (costa de Perú/Ecuador) vs Niño3.4",
        "Anomalías mensuales ERSSTv5 (base 1991-2020). Niño1+2 es el índice mejor correlacionado con "
        "la lluvia en Colombia y el último en publicarse (jun-2026).",
        f"Niño1+2 alcanzó {maximo:+.2f} °C en la serie reciente, por encima del Niño3.4: esa "
        "disparidad suele anunciar déficit de lluvia más severo del que sugiere el ONI. Revisa tus "
        "supuestos de hidrología para el IV trimestre.",
        "Mientras el Niño1+2 siga por encima del Niño3.4, el evento tiene 'leña' para intensificarse: "
        "es el patrón de 1982-83, 1997-98 y 2015-16.",
        "CPC ersst5.nino.mth.91-20.ascii")}


# ------------------------------ figuras v4 (disponibilidad) --------------------
def fig_v4_02_disponibilidad(ctx: dict) -> dict | None:
    i = ctx["indisp"]
    if i is None or i.empty or "Indisponibilidad_pct" not in i:
        return None
    fig = _fig(ctx, 430)
    fig.add_trace(go.Scatter(x=i["Fecha"], y=i["Indisponibilidad_pct"], name="Indisponibilidad %",
                             line=dict(color=NARANJA, width=2.4), fill="tozeroy",
                             fillcolor="rgba(255,127,14,.18)"))
    for u in (15, 30):
        fig.add_hline(y=u, line=dict(color=ROJO if u == 30 else AMBAR, dash="dash"),
                      annotation_text=f"{u} %", annotation_font_size=9)
    if "Reserva_Operativa_MW" in i:
        fig.add_trace(go.Scatter(x=i["Fecha"], y=i["Reserva_Operativa_MW"], name="Reserva operativa (MW)",
                                 yaxis="y2", line=dict(color=AZUL, width=1.8, dash="dot")))
        fig.update_layout(yaxis2=dict(title="MW", overlaying="y", side="right", showgrid=False))
    fig.update_layout(xaxis_title="Día", yaxis_title="Indisponibilidad (% de la CEN)")
    med = float(i["Indisponibilidad_pct"].mean()); mx = float(i["Indisponibilidad_pct"].max())
    return {"fig": fig, "leyenda": _leyenda(
        "Indisponibilidad del parque (100 % − disponible/CEN)",
        f"Porcentaje diario de capacidad no disponible por mantenimiento o avería, con la reserva "
        f"operativa de fondo. Media {med:.1f} %, máximo {mx:.1f} % en la ventana.",
        "Un indisponible alto reduce el margen real: si se combina con El Niño, la probabilidad de "
        "escasez crece multiplicativamente. Programar mantenimientos en meses húmedos es la regla.",
        "Históricamente, los meses de El Niño con indisponibilidad > 12 % coincidieron con los picos "
        "de precio más violentos (falla de respaldo en plena sequía).",
        "DispoCome/Sistema (opcional) o proxy DemaMaxPot/CapEfecNeta · nota en la bitácora")}


def fig_v4_03_heatmap_indisp(ctx: dict) -> dict | None:
    e = ctx["emisiones"]
    if e is None or e.empty or "Codigo_Planta" not in e or "Hora" not in e:
        return None
    d = e.copy()
    d["Dia"] = pd.to_datetime(d["Fecha"]).dt.strftime("%d-%b")
    p = d.pivot_table(index="Dia", columns="Hora", values="tCO2", aggfunc="sum", fill_value=0.0)
    p = _ordenar_por_fecha(p, d["Dia"], d["Fecha"])
    fig = _fig(ctx, min(700, 14 * len(p) + 170))
    fig.add_trace(go.Heatmap(z=p.values, x=[f"{h:02d}h" for h in p.columns], y=p.index.astype(str),
                            colorscale="Hot", name="tCO₂"))
    fig.update_layout(xaxis_title="Hora", yaxis_title="Día", yaxis_autorange="reversed")
    return {"fig": fig, "leyenda": _leyenda(
        "Mapa térmico de despacho térmico por hora (proxy de indisponibilidad hidroeléctrica)",
        "tCO₂ emitidos por hora y día: cuando el heatmap se enciende de madrugada o al mediodía, "
        "significa que la hidro no alcanza y la térmica cubre lo que el agua no da.",
        "Si los bloques calientes aparecen fuera del pico nocturno, hay escasez estructural, no "
        "estacional: revisa los contratos de capacidad.",
        "En El Niño este mapa pierde su forma 'de pico' y se vuelve uniforme: la térmica corre 24/7.",
        "EmisionesCO2/RecursoComb (hourly)")}


def fig_v4_04_matriz_cruce(ctx: dict) -> dict | None:
    c = ctx["cruce_v4"]
    if c is None or c.empty:
        return None
    cols = [x for x in ("Indisponibilidad_pct", "Costo_Marginal_COP_kWh_Dia", "Precio_Ponderado_Dia_COP_kWh",
                        "Demanda_MW_Dia", "CEN_MW_Dia", "Reserva_Operativa_MW") if x in c]
    if len(cols) < 2:
        return None
    mat = c[cols].corr()
    fig = _fig(ctx, 420)
    fig.add_trace(go.Heatmap(z=mat.values, x=cols, y=cols, zmin=-1, zmax=1, text=np.round(mat.values, 2),
                             texttemplate="%{text}", colorscale=[[0, ROJO], [.5, "white"], [1, AZUL]],
                             hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>"))
    fig.update_layout(xaxis_tickangle=-25, yaxis_title="Variable")
    return {"fig": fig, "leyenda": _leyenda(
        "Cruce disponibilidad × precio × demanda (¿qué explica el costo?)",
        "Matriz de correlación de la tabla `cruce_diario_v4` construida por el notebook.",
        "Si indisponibilidad correlaciona más con el precio que la propia demanda, tu riesgo viene "
        "del lado de la oferta (fallas/mantenimientos), no del consumo: otra palanca, otra acción.",
        "En El Niño ambas variables se pelean el timón del precio; esta matriz permite atribuir de "
        "forma rápida quien mando ese mes.", "cruce_diario_v4 (inner join por Fecha)")}


def fig_v4_05_enso_economico(ctx: dict) -> dict | None:
    """"El Nino en dinero" (v4 c13, fig_v4_05): costo marginal por fase ENSO y plata real de la ventana.

    Antes dependia solo de la semilla `data/reference/v4_mensual.csv` y, si no estaba, la subpestana
    quedaba vacia. Ahora la base mensual se arma con la semilla + los meses de la ventana
    (`cruce_diario_v4`) y, si aun falta historia, se dibuja igual la version diaria con el gasto real:
    la lectura economica nunca queda en blanco y la leyenda dice que hace falta para el contraste por fase.
    """
    mensual = v4_mensual_para_enso(ctx)
    hist_ok = (isinstance(mensual, pd.DataFrame) and not mensual.empty
               and "Costo_Marginal_COP_kWh" in mensual.columns and len(mensual) >= 4)
    d = mensual.copy() if hist_ok else pd.DataFrame()
    if hist_ok:
        d["ts"] = pd.PeriodIndex(d["Mes"].astype(str), freq="M").to_timestamp()
        for c in ("Costo_Marginal_COP_kWh", "Margen_pct_mean", "Margen_pct_min"):
            if c in d.columns:
                d[c] = pd.to_numeric(d[c], errors="coerce")
        d = d.dropna(subset=["ts", "Costo_Marginal_COP_kWh"]).sort_values("ts").reset_index(drop=True)
        hist_ok = len(d) >= 4

    # Plata de la ventana: precio (o costo marginal) medio por dia × energia demandada
    r = ctx.get("resumen", pd.DataFrame())
    cv = ctx.get("cruce_v4", pd.DataFrame())
    dia = None
    desde = ""
    if isinstance(r, pd.DataFrame) and not r.empty and "Demanda_GWh" in r.columns:
        col_p = next((c for c in ("Precio_Ponderado_COP_kWh", "Precio_Prom_COP") if c in r.columns), None)
        if col_p:
            dia = pd.DataFrame({"Fecha": r["Fecha"], "Demanda_GWh": r["Demanda_GWh"],
                                "precio": r[col_p]})
            desde = "resumen_diario (v2)"
    if dia is None and isinstance(cv, pd.DataFrame) and not cv.empty \
            and {"Demanda_MW_Dia", "Costo_Marginal_COP_kWh_Dia"}.issubset(cv.columns):
        dia = pd.DataFrame({"Fecha": cv["Fecha"], "Demanda_GWh": cv["Demanda_MW_Dia"],
                            "precio": cv["Costo_Marginal_COP_kWh_Dia"]})
        desde = "cruce_diario_v4 (v4)"
    if dia is not None:
        for c in ("Demanda_GWh", "precio"):
            dia[c] = pd.to_numeric(dia[c], errors="coerce")
        dia["Fecha"] = pd.to_datetime(dia["Fecha"], errors="coerce")
        # COP/kWh × GWh = MCOP  (1 GWh = 1e6 kWh, y 1 MCOP = 1e6 COP: se cancelan)
        dia["MCOP"] = dia["precio"] * dia["Demanda_GWh"]
        dia = dia.dropna(subset=["Fecha", "MCOP"]).sort_values("Fecha").reset_index(drop=True)
        if dia.empty:
            dia = None
    if not hist_ok and dia is None:
        return None

    fase_mes: dict[str, str] = {}
    n_ = ctx.get("nino", pd.DataFrame())
    if isinstance(n_, pd.DataFrame) and not n_.empty and "Fase" in n_.columns:
        nn = n_.copy()
        nn["Mes"] = nn["Mes"].astype(str)
        fase_mes = dict(zip(nn["Mes"], nn["Fase"].astype(str)))
    prom_fase: dict[str, float] = {}
    if hist_ok and "Fase" in d.columns:
        for f, sub_f in d.groupby(d["Fase"].astype(str)):
            v = pd.to_numeric(sub_f["Costo_Marginal_COP_kWh"], errors="coerce").mean()
            if np.isfinite(v) and len(sub_f) >= 2:
                prom_fase[f] = float(v)

    def _busca_fase(prefijo: str) -> str | None:
        for f in prom_fase:
            if f.upper().replace("I\u0301", "I").replace("\u00d1", "N").startswith(prefijo):
                return f
        return None

    f_nino = _busca_fase("EL NIN")
    f_neu = _busca_fase("NEUTRAL")
    hay_contraste = bool(f_nino and f_neu and prom_fase.get(f_neu, 0) > 0)

    paneles: list[str] = []
    if hist_ok:
        paneles.append("mensual")
    if hay_contraste:
        paneles.append("fases")
    if dia is not None:
        paneles.append("gasto")
    titulos = {"mensual": f"Costo marginal medio mensual por fase ENSO ({len(d)} meses)",
               "fases": "Costo medio por fase: cuanto agrega El Nino",
               "gasto": f"Gasto diario de la ventana ({len(dia)} dias) y acumulado"}
    hay_margen = (hist_ok and "Margen_pct_mean" in d
                  and pd.to_numeric(d.get("Margen_pct_mean"), errors="coerce").notna().any())
    specs = [[{"secondary_y": True}] if (k == "gasto" or (k == "mensual" and hay_margen))
              else [{}] for k in paneles]
    fig = make_subplots(rows=len(paneles), cols=1, vertical_spacing=0.15, specs=specs,
                        subplot_titles=[titulos[k] for k in paneles])
    for num, k in enumerate(paneles, start=1):
        if k == "mensual":
            colf = [COLORES_FASE.get(str(f), "#9aa0a6") for f in d.get("Fase", pd.Series(["Neutral"] * len(d)))]
            fig.add_trace(go.Bar(x=d["ts"], y=d["Costo_Marginal_COP_kWh"], name="Costo marginal (COP/kWh)",
                                 marker_color=colf,
                                 hovertemplate="%{x|%b-%Y} · %{y:,.0f} COP/kWh<extra>costo</extra>"),
                          row=num, col=1, secondary_y=False)
            if "Margen_pct_mean" in d and pd.to_numeric(d["Margen_pct_mean"], errors="coerce").notna().any():
                fig.add_trace(go.Scatter(x=d["ts"], y=pd.to_numeric(d["Margen_pct_mean"], errors="coerce"),
                                         name="Margen de reserva (%)", line=dict(color="#222", width=1.8),
                                         hovertemplate="%{x|%b-%Y} · %{y:.1f} %<extra>margen</extra>"),
                              row=num, col=1, secondary_y=True)
                fig.update_yaxes(title_text="Margen (%)", row=num, col=1, secondary_y=True)
            fig.update_yaxes(title_text="COP/kWh", row=num, col=1, secondary_y=False)
            fig.update_xaxes(title_text="Mes", row=num, col=1)
        elif k == "fases":
            fig.add_trace(go.Bar(x=[str(f).title() for f in prom_fase], y=list(prom_fase.values()),
                                 marker_color=[COLORES_FASE.get(f, "#9aa0a6") for f in prom_fase],
                                 name="Costo medio por fase", text=[f"{v:,.0f}" for v in prom_fase.values()],
                                 textposition="outside", cliponaxis=False,
                                 hovertemplate="%{x}: %{y:,.0f} COP/kWh<extra></extra>"),
                          row=num, col=1, secondary_y=False)
            fig.update_yaxes(title_text="COP/kWh", row=num, col=1)
            fig.update_xaxes(title_text="Fase ENSO del mes", row=num, col=1)
        else:
            dm = dia["Fecha"].dt.to_period("M").astype(str)
            fig.add_trace(go.Bar(x=dia["Fecha"], y=dia["MCOP"],
                                 marker_color=[COLORES_FASE.get(fase_mes.get(m, "Neutral"), "#9aa0a6")
                                               for m in dm],
                                 name="Gasto diario (MCOP)",
                                 hovertemplate="%{x|%d %b} · %{y:,.0f} MCOP<extra>gasto</extra>"),
                          row=num, col=1, secondary_y=False)
            fig.add_trace(go.Scatter(x=dia["Fecha"], y=dia["MCOP"].cumsum(), name="Acumulado (MCOP)",
                                     line=dict(color="#0d47a1", width=2),
                                     hovertemplate="%{x|%d %b} · acum. %{y:,.0f} MCOP<extra></extra>"),
                          row=num, col=1, secondary_y=True)
            fig.update_yaxes(title_text="MCOP / día", row=num, col=1, secondary_y=False)
            fig.update_yaxes(title_text="MCOP acumulado", row=num, col=1, secondary_y=True)
            fig.update_xaxes(title_text="Día de la ventana", row=num, col=1,
                             dtick="D3" if len(dia) <= 45 else "M1")
    fig.update_layout(height=310 * len(paneles) + 110, legend=dict(orientation="h", y=1.10, x=0),
                      title_text="Cuanto cuesta El Nino: costo por fase y gasto real de la ventana",
                      title_font_size=13)
    delta = (100 * (prom_fase[f_nino] - prom_fase[f_neu]) / prom_fase[f_neu]) if hay_contraste else None
    comparacion = (f"En los {len(d)} meses de la base, el costo marginal medio de los meses de El Nino fue "
                   f"{prom_fase[f_nino]:,.0f} COP/kWh contra {prom_fase[f_neu]:,.0f} en meses "
                   f"neutrales ({delta:+.0f} %).") if delta is not None else ""
    gasto_txt = (f"La ventana suma {float(dia['MCOP'].sum()):,.0f} MCOP de energia comprada "
                 f"(media de {float(dia['MCOP'].mean()):,.0f} MCOP/dia en {len(dia)} dia(s))."
                 ) if dia is not None else ""
    nota_base = ("base mensual: semilla v4_mensual.csv + meses de la ventana" if hist_ok else
                 "base: solo la ventana — para el contraste por fase hace falta "
                 "`python tools\build_seeds.py v4` (data/reference/v4_mensual.csv)")
    fig = _eje_ventana(fig, ctx, meses=60)
    return {"fig": fig, "leyenda": _leyenda(
        "El Nino en dinero (fig_v4_05 del notebook, ahora siempre dibujable)",
        "Periodo y grupos, explicitos: las barras mensuales usan la base v4 (2015-01 -> ultimo mes "
        "cerrado, o la reconstruccion desde la ventana si la semilla falta) y el grupo de cada mes sale "
        "de la fase oficial del ONI con umbral +-0,5 C (El Nino >= +0,5; Nina <= -0,5; Neutral en el "
        "resto). El gasto en millones de COP (MCOP) se suma dia a dia DENTRO de la ventana elegida como "
        "precio COP/kWh x demanda GWh, y el sobrecosto por fase resta el promedio de los meses Neutral "
        "del mismo periodo. Barras = costo marginal medio por mes (o por dia de la ventana) pintadas "
        f"segun la fase ENSO: rojo El Nino, azul Nina, gris neutral. La linea es el margen de reserva "
        f"cuando hay CEN y, en el panel del gasto, el acumulado. Fuente del gasto: {desde or 'n/d'}. "
        + nota_base,
        ((" ".join(x for x in (comparacion, gasto_txt) if x)) or
         "Hace falta al menos un mes neutral y uno de El Nino en la base para cuantificar el sobrecosto."),
        "Agosto-2026 es el punto mas reciente: si ya esta en rojo y el acumulado diario queda por encima "
        "de la recta de los dias previos, el sobrecosto del episodio esta corriendo, no esperando. Ese es "
        "el numero que se lleva a la mesa de compras de energia.",
        "v4_mensual + cruce_diario_v4 + ONI NOAA (fase por mes)")}





# ==============================================================================
# 7b · PERFILES × HORA, MATRICES Y ÁMBITOS OPERATIVOS (notebook v2 c31-38 ·
#      v3 c21/c24 · v4 c7/c8). Todo se calcula sobre `ctx` ya descargado.
# ==============================================================================
MAPA_OPERATIVO = REF_DIR / "mapa_operativo.csv"

# Niveles equivalentes a NIVELES_OPERATIVOS del notebook (Área/Subárea SIMEM) más los
# que XM sí expone hoy en `ListadoRecursos` (tecnología, recurso, agente, estado).
NIVELES_AMBITO: dict[str, str] = {
    "Nacional (todo el SIN)": "",
    "Tecnología": "Tecnologia",
    "Tipo de recurso": "Tipo_Recurso",
    "Agente / empresa": "Agente_Nombre",
    "Estado operativo (XM)": "Estado_Operativo",
    "Área operativa (SIMEM)": "Area_Operativa",
    "Subárea operativa (SIMEM)": "Subarea_Operativa",
}


def _slug_operativo(texto: Any) -> str:
    """`_slug_operativo` del notebook: etiqueta → fragmento seguro para archivo."""
    import unicodedata
    normalizado = unicodedata.normalize("NFKD", str(texto))
    ascii_texto = normalizado.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "_", ascii_texto.lower()).strip("_") or "ambito"


def cargar_mapa_operativo() -> pd.DataFrame:
    """`data/reference/mapa_operativo.csv` (Codigo_Planta, Area_Operativa, Subarea_Operativa).

    Es el equivalente al `mapa_operativo` que el notebook construía con
    `src/actualizar_areas_operativas_simem.py`. Sin ese archivo, las figuras de
    'ámbito' siguen funcionando con las dimensiones de XM y el selector omite
    Área/Subárea (así lo documenta `data/reference/LEEME_mapa_operativo.txt`).
    """
    if not MAPA_OPERATIVO.exists():
        return pd.DataFrame(columns=["Codigo_Planta", "Area_Operativa", "Subarea_Operativa"])
    try:
        d = pd.read_csv(MAPA_OPERATIVO, dtype={"Codigo_Planta": str})
    except Exception as exc:                                  # noqa: BLE001
        bitacora(f"mapa_operativo.csv ilegible ({type(exc).__name__}); ignoro las áreas SIMEM", "warn")
        return pd.DataFrame(columns=["Codigo_Planta", "Area_Operativa", "Subarea_Operativa"])
    if "Codigo_Planta" not in d.columns:
        return d.iloc[0:0]
    d["Codigo_Planta"] = d["Codigo_Planta"].astype(str).str.strip()
    for c in ("Area_Operativa", "Subarea_Operativa"):
        if c not in d.columns:
            d[c] = pd.NA
    return d.drop_duplicates("Codigo_Planta")


def gen_con_ambito(ctx: dict) -> pd.DataFrame:
    """`gen_enr` + columnas de ámbito (agente, estado, y Área/Subárea si hay mapa)."""
    g = ctx.get("gen_enr")
    if g is None or g.empty or "Tecnologia" not in g.columns:
        return pd.DataFrame()
    out = g.copy()
    dim = ctx.get("dim_plantas", pd.DataFrame())
    if dim is not None and not dim.empty and "Codigo_Planta" in dim.columns:
        d = dim.drop_duplicates("Codigo_Planta").set_index("Codigo_Planta")
        if "Codigo_Agente" in d.columns:
            ag = ctx_agentes_lookup()
            out["Agente_Nombre"] = (out["Codigo_Planta"].astype(str).map(lambda c: ag.get(c, "sin agente"))
                                    if ag else d["Codigo_Agente"].astype(str).reindex(
                                        out["Codigo_Planta"].astype(str)).values)
        if "Estado" in d.columns:
            out["Estado_Operativo"] = d["Estado"].astype(str).str.upper().reindex(
                out["Codigo_Planta"].astype(str)).values
    mp = cargar_mapa_operativo()
    if not mp.empty and "Area_Operativa" in mp:
        m = mp.set_index("Codigo_Planta")
        out["Area_Operativa"] = m["Area_Operativa"].reindex(out["Codigo_Planta"].astype(str)).values
        if "Subarea_Operativa" in m:
            out["Subarea_Operativa"] = m["Subarea_Operativa"].reindex(
                out["Codigo_Planta"].astype(str)).values
        out["Area_Operativa"] = out["Area_Operativa"].fillna("Sin asignar")
        if "Subarea_Operativa" in out:
            out["Subarea_Operativa"] = out["Subarea_Operativa"].fillna("Sin asignar")
    else:
        out["Area_Operativa"] = pd.NA
        out["Subarea_Operativa"] = pd.NA
    return out


def niveles_disponibles(gen: pd.DataFrame) -> dict[str, str]:
    """Niveles del selector que realmente tienen ≥2 valores en los datos."""
    salida: dict[str, str] = {}
    for nombre, col in NIVELES_AMBITO.items():
        if not col:
            salida[nombre] = col
            continue
        if col in gen.columns and gen[col].notna().any() and gen[col].astype(str).nunique(dropna=True) >= 2:
            salida[nombre] = col
    return salida


def filtrar_ambito(gen: pd.DataFrame, nivel: str, ambito: str) -> pd.DataFrame:
    """`filtrar_generacion_operativa` del notebook: 'Nacional' = todas las filas."""
    col = NIVELES_AMBITO.get(nivel, "")
    if not col or ambito in ("Nacional", "Todas", "") or col not in gen.columns:
        return gen.copy()
    return gen.loc[gen[col].astype(str).eq(str(ambito))].copy()


def perfil_tecnologia_hora(datos: pd.DataFrame) -> pd.DataFrame:
    """`preparar_perfil_tecnologia` (v2): total tecnología×fecha×hora y promedio entre días.

    Se suma primero por día (para no promediar plantas individuales y llamarlo
    'total tecnológico') y después se promedia entre los días de la ventana.
    """
    req = {"Tecnologia", "Fecha", "Hora", "Generacion_kWh"}
    if datos is None or datos.empty or not req.issubset(datos.columns):
        return pd.DataFrame()
    diario = (datos.groupby(["Tecnologia", "Fecha", "Hora"], as_index=False)["Generacion_kWh"]
              .sum(min_count=1))
    if diario.empty:
        return pd.DataFrame()
    perfil = (diario.groupby(["Tecnologia", "Hora"], as_index=False)["Generacion_kWh"].mean()
              .rename(columns={"Generacion_kWh": "Generacion_GWh"})
              .assign(Generacion_GWh=lambda d: pd.to_numeric(d["Generacion_GWh"], errors="coerce") / 1e6))
    dias = int(diario["Fecha"].nunique())
    perfil.attrs["dias"] = dias
    return perfil


def _orden_por_total(perfil: pd.DataFrame, col_valor: str = "Generacion_GWh") -> list[str]:
    orden = (perfil.groupby("Tecnologia")[col_valor].sum().sort_values(ascending=False).index.tolist())
    return [t for t in orden if str(t) != "SIN CATALOGAR"] + [t for t in orden if str(t) == "SIN CATALOGAR"]


def _pivote_tec_hora(perfil: pd.DataFrame) -> pd.DataFrame:
    piv = perfil.pivot_table(index="Tecnologia", columns="Hora", values="Generacion_GWh",
                             aggfunc="mean", fill_value=0.0)
    return piv.reindex(_orden_por_total(perfil))


def fig_v2_08_heatmap_tecno_hora(ctx: dict) -> dict | None:
    """`graficar_heatmap_tecno_hora` (v2): tecnología × hora en GWh/h *promedio diario*."""
    perfil = perfil_tecnologia_hora(gen_con_ambito(ctx) if "gen_enr" in ctx else ctx.get("gen"))
    if perfil.empty:
        return None
    piv = _pivote_tec_hora(perfil)
    if piv.empty:
        return None
    horas = [int(c) for c in piv.columns]
    fig = _fig(ctx, max(340, 46 * len(piv) + 150))
    fig.add_trace(go.Heatmap(z=piv.values.astype(float), x=[f"H{h:02d}" for h in horas],
                             y=[str(t).title() for t in piv.index], colorscale="YlOrRd",
                             name="GWh/h promedio", colorbar=dict(title="GWh/h"),
                             hovertemplate="%{y} · %{x}<br>%{z:.2f} GWh/h<extra></extra>"))
    if len(piv) <= 9 and len(horas) <= 24:                      # ≈ seaborn annot=True
        for i, _t in enumerate(piv.index):
            for j, h in enumerate(horas):
                v = float(piv.values[i, j])
                fig.add_annotation(x=f"H{h:02d}", y=str(_t).title(), text=f"{v:.2f}",
                                   showarrow=False, font=dict(size=8.5,
                                   color="white" if v > 0.62 * float(np.nanmax(piv.values)) else "#333"))
    pico = perfil.loc[perfil["Generacion_GWh"].idxmax()]
    fig.update_layout(xaxis_title="Hora XM (H01 = 00:00-01:00)", yaxis_title="Tecnología",
                      yaxis=dict(autorange="reversed"),
                      title_text=(f"Perfil horario de generación total por tecnología · promedio de "
                                  f"{perfil.attrs.get('dias', '?')} día(s)"),
                      title_font_size=13)
    solar = (piv.loc["SOLAR"] if "SOLAR" in piv.index else None)
    nota_sol = (f" El solar concentra {100 * float(solar.max()) / max(float(solar.sum()) / 24, 1e-9):.1f}× su "
                f"media diaria en H{int(solar.astype(float).idxmax()):02d}: la rampa de la tarde (17-22 h) "
                "queda del lado térmico." if solar is not None and solar.sum() > 0 else "")
    return {"fig": fig, "leyenda": _leyenda(
        "Mapa de calor tecnología × hora (promedio diario de la ventana)",
        "Cada celda es la generación media por hora de esa tecnología en GWh/h (primero se suma el "
        "día completo por tecnología y luego se promedia entre días, igual que la celda v2 del "
        "notebook).",
        "Las filas concentradas a la derecha (17-22 h) son las que fijan el precio: ahí no hay solar "
        "y la hidro está cara. Un proyecto de batería o de hidro con regulación vale por esas horas, "
        "no por el total mensual." + nota_sol,
        "En El Niño la fila HIDRAULICA se aplana y la térmica ocupa el hueco: si ves la franja 17-22 h "
        "más 'cuadrada' que en años neutrales, el costo marginal ya no baja en la madrugada.",
        "Gene/Recurso + ListadoRecursos · promedio de "
        f"{perfil.attrs.get('dias', '?')} días (data/raw)")}


def fig_v2_08b_perfiles_tecnologia_hora(ctx: dict) -> dict | None:
    """`graficar_perfiles_tecnologia_hora` (v2): pequeños múltiplos con área y pico anotado."""
    perfil = perfil_tecnologia_hora(gen_con_ambito(ctx) if "gen_enr" in ctx else ctx.get("gen"))
    if perfil.empty:
        return None
    orden = _orden_por_total(perfil)
    if not orden:
        return None
    columnas = 2
    filas = int(np.ceil(len(orden) / columnas))
    fig = make_subplots(rows=filas, cols=columnas, subplot_titles=[str(t).title() for t in orden],
                        vertical_spacing=0.13, horizontal_spacing=0.09)
    for i, tec in enumerate(orden):
        fila, colu = divmod(i, columnas)
        d = perfil[perfil["Tecnologia"] == tec].sort_values("Hora")
        color = COLOR_TECNOLOGIAS.get(str(tec).upper(), "#607D8B")
        fig.add_trace(go.Scatter(x=d["Hora"], y=d["Generacion_GWh"], name=str(tec).title(),
                                 mode="lines+markers", line=dict(color=color, width=2.4),
                                 marker=dict(size=4), showlegend=False,
                                 hovertemplate="H%{x:02d} · %{y:.2f} GWh/h<extra></extra>"),
                      row=fila + 1, col=colu + 1)
        fig.add_trace(go.Scatter(x=d["Hora"], y=d["Generacion_GWh"], fill="tozeroy",
                                 line=dict(width=0), marker=dict(size=0),
                                 fillcolor=_hex_a_rgba(color, 0.18), showlegend=False,
                                 hoverinfo="skip"), row=fila + 1, col=colu + 1)
        if not d.empty:
            k = int(d["Generacion_GWh"].idxmax()) if d["Generacion_GWh"].notna().any() else None
            if k is not None:
                hp = int(d.loc[k, "Hora"]); vp = float(d.loc[k, "Generacion_GWh"])
                fig.add_annotation(row=fila + 1, col=colu + 1, xref="x", yref="y", x=hp, y=vp,
                                   text=f"Pico H{hp:02d} · {vp:.2f} GWh", showarrow=True,
                                   arrowhead=1, ax=0, ay=-26, font=dict(size=9, color=color),
                                   bgcolor="rgba(255,255,255,.9)", bordercolor=color, borderpad=3)
    for i in range(len(orden), filas * columnas):
        fila, colu = divmod(i, columnas)
        fig.update_xaxes(row=fila + 1, col=colu + 1, visible=False)
        fig.update_yaxes(row=fila + 1, col=colu + 1, visible=False)
    fig.update_xaxes(tickmode="array", tickvals=list(range(1, 25, 3)),
                     ticktext=[f"H{h:02d}" for h in range(1, 25, 3)], title_text=None)
    fig.update_yaxes(title_text="GWh/h")
    fig.update_layout(height=300 * filas + 90, title_text="Perfiles horarios promedio por tecnología "
                      "(alternativa legible al mapa de calor)", title_font_size=13)
    picos = []
    for tec in orden[:4]:
        d = perfil[perfil["Tecnologia"] == tec]
        if not d.empty and d["Generacion_GWh"].notna().any():
            k = int(d["Generacion_GWh"].idxmax())
            picos.append(f"{str(tec).title()} H{int(d.loc[k, 'Hora']):02d}")
    return {"fig": fig, "leyenda": _leyenda(
        "Perfiles horarios por tecnología (cada panel con su propia escala)",
        "Promedio entre días de la ventana, en GWh/h. La escala es independiente por panel para que "
        "se vea la forma de la curva aunque la tecnología sea pequeña.",
        "Compara la hora del pico, no la altura: si el pico solar cae a las 12-13 h y el de la "
        "térmica a las 18-19 h, el solar no te sirve en las horas caras y el contrato vale menos.",
        ("Picos detectados: " + " · ".join(picos) + ". En El Niño el hueco entre el pico solar y el "
         "pico térmico se ensancha (menos hidro disponible para rellenar la tarde).") if picos else
        "En El Niño el hueco entre el pico solar y el pico térmico se ensancha.",
        f"promedio de {perfil.attrs.get('dias', '?')} días · Gene/Recurso + ListadoRecursos")}


def fig_v2_08d_scope_heatmap(ctx: dict, nivel: str, ambito: str) -> dict | None:
    """`graficar_heatmap_operativo` (v2 c33): tecnología × hora del ámbito elegido."""
    gen = gen_con_ambito(ctx)
    if gen.empty:
        return None
    sub = filtrar_ambito(gen, nivel, ambito)
    return _fig_scope_perfil(ctx, sub, nivel, ambito, modo="heatmap")


def fig_v2_08e_scope_perfiles(ctx: dict, nivel: str, ambito: str) -> dict | None:
    """`graficar_perfiles_operativos` (v2 c33): un panel por tecnología del ámbito elegido."""
    gen = gen_con_ambito(ctx)
    if gen.empty:
        return None
    sub = filtrar_ambito(gen, nivel, ambito)
    return _fig_scope_perfil(ctx, sub, nivel, ambito, modo="paneles")


def _fig_scope_perfil(ctx: dict, sub: pd.DataFrame, nivel: str, ambito: str, modo: str,
                      geo: bool = False) -> dict | None:
    """Núcleo común de las figuras 08d/08e/08g/08h: perfil tecnología×hora de un ámbito."""
    perfil = perfil_tecnologia_hora(sub)
    if perfil.empty:
        return None
    etiqueta = f"{ambito} ({nivel})" if nivel != "Nacional (todo el SIN)" else "Nacional (todo el SIN)"
    letra = ("d" if modo == "heatmap" else "e") if not geo else ("g" if modo == "heatmap" else "h")
    escala = "YlGnBu" if geo else "YlOrRd"
    sufijo = f"fig_v2_08{letra}_{_slug_operativo(nivel)}_{_slug_operativo(etiqueta)}"
    if modo == "heatmap":
        piv = _pivote_tec_hora(perfil)
        if piv.empty:
            return None
        horas = [int(c) for c in piv.columns]
        fig = _fig(ctx, max(300, 44 * len(piv) + 130))
        fig.add_trace(go.Heatmap(z=piv.values.astype(float), x=[f"H{h:02d}" for h in horas],
                                 y=[str(t).title() for t in piv.index], colorscale=escala,
                                 colorbar=dict(title="GWh/h"), name="GWh/h",
                                 hovertemplate="%{y} · %{x}<br>%{z:.2f} GWh/h<extra></extra>"))
        fig.update_layout(yaxis=dict(autorange="reversed"), xaxis_title="Hora XM",
                          title_text=f"Generación por tecnología y hora — {etiqueta}",
                          title_font_size=13)
        total = float(piv.values.sum())
        pico = np.unravel_index(int(np.nanargmax(piv.values)), piv.shape)
        lectura = (f"En {etiqueta}, la tecnología {str(piv.index[pico[0]]).title()} domina la hora "
                   f"H{horas[pico[1]]:02d} con {piv.values[pico]:.2f} GWh/h (media diaria).")
    else:
        orden = _orden_por_total(perfil)
        if not orden:
            return None
        columnas = 2
        filas = int(np.ceil(len(orden) / columnas))
        fig = make_subplots(rows=filas, cols=columnas, subplot_titles=[str(t).title() for t in orden],
                            vertical_spacing=0.14)
        for i, tec in enumerate(orden):
            fila, colu = divmod(i, columnas)
            d = perfil[perfil["Tecnologia"] == tec].sort_values("Hora")
            color = COLOR_TECNOLOGIAS.get(str(tec).upper(), "#607D8B")
            fig.add_trace(go.Scatter(x=d["Hora"], y=d["Generacion_GWh"], mode="lines+markers",
                                     line=dict(color=color, width=2), marker=dict(size=4),
                                     name=str(tec).title(), showlegend=False,
                                     hovertemplate="H%{x:02d} · %{y:.2f} GWh/h<extra></extra>"),
                          row=fila + 1, col=colu + 1)
            fig.add_trace(go.Scatter(x=d["Hora"], y=d["Generacion_GWh"], fill="tozeroy",
                                     line=dict(width=0), marker=dict(size=0),
                                     fillcolor=_hex_a_rgba(color, 0.16), hoverinfo="skip",
                                     showlegend=False), row=fila + 1, col=colu + 1)
        for i in range(len(orden), filas * columnas):
            fila, colu = divmod(i, columnas)
            fig.update_xaxes(row=fila + 1, col=colu + 1, visible=False)
            fig.update_yaxes(row=fila + 1, col=colu + 1, visible=False)
        fig.update_xaxes(tickmode="array", tickvals=list(range(1, 25, 4)),
                         ticktext=[f"H{h:02d}" for h in range(1, 25, 4)])
        fig.update_yaxes(title_text="GWh/h")
        fig.update_layout(height=290 * filas + 80, showlegend=False,
                          title_text=f"Perfiles horarios de generación — {etiqueta}",
                          title_font_size=13)
        horas_pico = []
        for tec in orden[:5]:
            d = perfil[perfil["Tecnologia"] == tec]
            if len(d) and d["Generacion_GWh"].notna().any():
                k = int(d["Generacion_GWh"].idxmax())
                horas_pico.append(f"{str(tec).title()} H{int(d.loc[k, 'Hora']):02d}")
        lectura = ("Picos: " + " · ".join(horas_pico)) if horas_pico else "Perfil del ámbito calculado."
        total = float(perfil["Generacion_GWh"].sum())
    n_dias = perfil.attrs.get("dias", "?")
    return {"fig": fig, "leyenda": _leyenda(
        f"Ámbito operativo/geográfico: {etiqueta} — perfil tecnología × hora",
        f"Mismo cálculo que el notebook (preparar_perfil_tecnologia): suma por tecnología×día×hora, "
        f"promedio entre los {n_dias} día(s) de la ventana, en GWh/h. Identificador interno: {sufijo}.",
        lectura + " Si el ámbito elegido concentra hidráulica, su perfil es la señal anticipada del "
        "estrés: cuando esa fila se aplana a las 18-21 h, entra térmica y sube el precio.",
        "Compara el mismo gráfico entre un mes neutral y uno de El Niño: la caída del área bajo la "
        "curva hidráulica en la franja 17-22 h es el número que hay que defender en el comité.",
        "Gene/Recurso + ListadoRecursos"
        + (" + mapa_operativo.csv (SIMEM)" if "SIMEM" in nivel else "") + f" · {n_dias} días")}


def _hex_a_rgba(hexo: str, alfa: float) -> str:
    """'#rrggbb' → 'rgba(r,g,b,a)' (plotly necesita el alfa explícito para rellenar)."""
    h = str(hexo).lstrip("#")
    if len(h) != 6:
        return f"rgba(96,125,139,{alfa})"
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alfa})"


def fig_v2_08g_geo_heatmap(ctx: dict, nivel: str, ambito: str) -> dict | None:
    """`graficar_heatmap_geografico` (v2 c35, fig_v2_08g): tecnología × hora de un ámbito geográfico."""
    gen = gen_con_ambito(ctx)
    if gen.empty:
        return None
    return _fig_scope_perfil(ctx, filtrar_ambito(gen, nivel, ambito), nivel, ambito,
                             "heatmap", geo=True)


def fig_v2_08h_geo_perfiles(ctx: dict, nivel: str, ambito: str) -> dict | None:
    """`graficar_perfiles_geograficos` (v2 c35, fig_v2_08h): paneles por tecnología del ámbito."""
    gen = gen_con_ambito(ctx)
    if gen.empty:
        return None
    return _fig_scope_perfil(ctx, filtrar_ambito(gen, nivel, ambito), nivel, ambito,
                             "paneles", geo=True)


def fig_v2_09_heatmap_precio_dia_hora(ctx: dict) -> dict | None:
    """`graficar_heatmap_precio_dia_hora` (v2 c38): día × hora del precio de bolsa (divergente)."""
    ph = ctx.get("precio_bolsa_h", pd.DataFrame())
    if ph is None or ph.empty or "Precio_Bolsa_COP_kWh" not in ph:
        ph = ctx.get("sistema", pd.DataFrame())
        if ph is None or ph.empty or "Precio_Bolsa_COP_kWh" not in ph:
            return None
    d = ph.copy()
    d["Fecha"] = pd.to_datetime(d["Fecha"], errors="coerce")
    d = d.dropna(subset=["Fecha", "Hora", "Precio_Bolsa_COP_kWh"])
    if d.empty:
        return None
    piv = d.pivot_table(index="Fecha", columns="Hora", values="Precio_Bolsa_COP_kWh", aggfunc="mean")
    if piv.empty or piv.shape[0] == 0:
        return None
    filas = [f"{t:%d %b}" for t in piv.index]
    horas = [int(c) for c in piv.columns]
    fig = _fig(ctx, max(420, 20 * len(piv) + 150))
    z = piv.values.astype(float)
    vmed = float(np.nanmedian(z))
    fig.add_trace(go.Heatmap(z=z, x=[f"H{h:02d}" for h in horas], y=filas, name="COP/kWh",
                             colorscale=[[0.0, "#1a9850"], [0.5, "#ffffbf"], [1.0, "#d73027"]],
                             zmid=vmed, colorbar=dict(title="COP/kWh"),
                             hovertemplate="%{y} · %{x}<br>%{z:,.0f} COP/kWh<extra></extra>"))
    fig.update_layout(xaxis_title="Hora XM (H01 = 00:00-01:00)", yaxis_title="Fecha",
                      yaxis=dict(autorange="reversed"),
                      title_text="Precio de bolsa — día × hora (verde = barato, rojo = caro)",
                      title_font_size=13)
    por_hora = pd.Series(np.nanmean(z, axis=0), index=[f"H{h:02d}" for h in horas]).sort_values(ascending=False)
    caras = ", ".join(por_hora.head(3).index.tolist())
    baratas = ", ".join(por_hora.tail(3).index.tolist())
    spread = float(np.nanmax(z) - np.nanmin(z))
    return {"fig": fig, "leyenda": _leyenda(
        "Mapa de calor del precio de bolsa (día × hora) — dónde se gana o se pierde dinero",
        "Cada fila es un día de la ventana y cada columna una hora; el color es el precio medio de la "
        f"hora (escala centrada en la mediana {vmed:,.0f} COP/kWh para que el rojo sea realmente caro).",
        f"Las horas más caras del período son {caras} y las más baratas {baratas}; la distancia "
        f"máximo-mínimo de la matriz es {spread:,.0f} COP/kWh. Ese *spread* es lo que cobra (o "
        "pierde) quien puede mover carga entre horas: baterías, bombeo o un consumo interruptible.",
        "Bajo El Niño las columnas 17-22 h se encienden casi todos los días y el valle del mediodía "
        "se estrecha: si el rojo empieza a invadir la madrugada, el sistema ya no tiene respaldo y "
        "el riesgo de racionamiento/regulación sube.",
        "PrecBolsNaci/Sistema (horario) · "
        f"{len(piv)} día(s) × {len(horas)} horas")}



def _serie_month_ts(mes: pd.Series) -> pd.Series:
    return pd.PeriodIndex(mes.astype(str), freq="M").to_timestamp()


def fig_v3_09_dashboard_enso(ctx: dict) -> dict | None:
    """`graficar_dashboard_enso` (v3 c21): ONI + aportes + embalses + precio, con eventos sombreados.

    El eje X se recorta al período con datos del SIN (lección del notebook: el ONI llega a 1950 y
    las series de XM solo a 2015, si no, todo se aplasta a la derecha).
    """
    n = ctx.get("nino", pd.DataFrame())
    if n is None or n.empty or "ONI" not in n.columns:
        return None
    cols_xm = [c for c in ("Aportes_Pct", "Embalses_Pct", "Precio_Ponderado_COP") if c in n.columns]
    d = n.copy()
    d["Mes_pd"] = pd.PeriodIndex(d["Mes"].astype(str), freq="M")
    d = d.sort_values("Mes_pd").reset_index(drop=True)
    d["ts"] = d["Mes_pd"].dt.to_timestamp()
    if cols_xm and d[cols_xm].notna().any(axis=1).any():
        inicio = d.loc[d[cols_xm].notna().any(axis=1), "ts"].min()
    else:
        inicio = d["ts"].min()
    d = d[d["ts"] >= inicio].reset_index(drop=True)
    if d.empty:
        return None
    if "Aportes_Pct" in d:
        d["Aportes_mm3"] = pd.to_numeric(d["Aportes_Pct"], errors="coerce").rolling(3, min_periods=1).mean()
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.075,
                        subplot_titles=("Índice ONI (NOAA CPC) — rojo Niño · azul Niña · gris neutro",
                                        "Aportes hídricos al SIN (% de la media histórica)",
                                        "Embalses del SIN (% de volumen útil) — bandas 60 / 40 %",
                                        "Precio de bolsa ponderado (COP/kWh)"))
    oni = pd.to_numeric(d["ONI"], errors="coerce")
    colores = [ROJO if v >= 0.5 else "#1f77b4" if v <= -0.5 else "#bbbbbb" for v in oni.fillna(0)]
    fig.add_trace(go.Bar(x=d["ts"], y=oni, marker_color=colores, name="ONI (°C)", showlegend=False,
                         hovertemplate="%{x|%b-%Y} · ONI %{y:+.2f} °C<extra></extra>"), row=1, col=1)
    for yv, cc, txt in ((0.5, ROJO, "umbral Niño +0.5"), (-0.5, "#1f77b4", "umbral Niña -0.5")):
        fig.add_hline(y=yv, row=1, col=1, line=dict(color=cc, width=1, dash="dot"),
                      annotation_text=txt, annotation_font_size=8.5, annotation_position="right")
    if "Aportes_Pct" in d:
        fig.add_trace(go.Scatter(x=d["ts"], y=d["Aportes_Pct"], name="Aportes mensual",
                                 line=dict(color=CELESTE, width=1.4), opacity=0.65,
                                 hovertemplate="%{x|%b-%Y} · %{y:.0f} %<extra></extra>"), row=2, col=1)
    if "Aportes_mm3" in d:
        fig.add_trace(go.Scatter(x=d["ts"], y=d["Aportes_mm3"], name="Aportes media móvil 3m",
                                 line=dict(color="#0d3b66", width=2.2),
                                 hovertemplate="%{x|%b-%Y} · %{y:.0f} %<extra></extra>"), row=2, col=1)
    fig.add_hline(y=100, row=2, col=1, line=dict(color=VERDE, width=1, dash="dot"),
                  annotation_text="media histórica (100 %)", annotation_font_size=8.5,
                  annotation_position="right")
    if "Embalses_Pct" in d:
        fig.add_trace(go.Scatter(x=d["ts"], y=d["Embalses_Pct"], name="Embalses %",
                                 line=dict(color=VERDE, width=1.8),
                                 hovertemplate="%{x|%b-%Y} · %{y:.1f} %<extra></extra>"), row=3, col=1)
    for yv in (60, 40):
        fig.add_hline(y=yv, row=3, col=1, line=dict(color="gray", width=1, dash="dash"),
                      annotation_text=f"{yv} %", annotation_font_size=8.5, annotation_position="right")
    if "Precio_Ponderado_COP" in d:
        fig.add_trace(go.Scatter(x=d["ts"], y=d["Precio_Ponderado_COP"], name="Precio (COP/kWh)",
                                 line=dict(color="#8c564b", width=1.8),
                                 hovertemplate="%{x|%b-%Y} · %{y:,.0f} COP/kWh<extra></extra>"), row=4, col=1)
    ev = ctx.get("nino_eventos", pd.DataFrame())
    franjas = []
    if isinstance(ev, pd.DataFrame) and not ev.empty and {"Inicio", "Fin", "Fase"}.issubset(ev.columns):
        for _, e in ev.iterrows():
            t0 = pd.Period(str(e["Inicio"])[:7], freq="M").to_timestamp()
            t1 = pd.Period(str(e["Fin"])[:7], freq="M").to_timestamp(how="end")
            if t1 < inicio:
                continue
            franjas.append((max(t0, inicio), t1, ROJO if "Niño" in str(e["Fase"]) else "#1f77b4"))
    for t0, t1, cc in franjas:
        for r in range(1, 5):
            fig.add_vrect(x0=t0, x1=t1, row=r, col=1, line_width=0,
                          fillcolor=_hex_a_rgba(cc, 0.10), layer="below")
    fig.update_xaxes(range=[inicio, d["ts"].max() + pd.offsets.MonthEnd(0)], showgrid=True,
                     title_text=None)
    fig.update_yaxes(title_text="°C", row=1, col=1)
    fig.update_yaxes(title_text="% media", row=2, col=1)
    fig.update_yaxes(title_text="% vol. útil", row=3, col=1)
    fig.update_yaxes(title_text="COP/kWh", row=4, col=1)
    fig.update_layout(height=820, legend=dict(orientation="h", y=1.055, x=0),
                      title_text=f"El Niño vs. operación del SIN · {inicio:%Y} → {d['ts'].max():%b-%Y} "
                                 "(sombras = episodios ENSO)", title_font_size=13.5)
    ult = d.iloc[-1]

    def _kpi(campo: str, fmt: str = "{:.0f}", alt: str = "sin dato") -> str:
        v = ult.get(campo)
        try:
            return fmt.format(float(v)) if v is not None and np.isfinite(float(v)) else alt
        except (TypeError, ValueError):
            return alt

    nino_idx = [i for i, (a, b, c) in enumerate(franjas) if c == ROJO and b >= d["ts"].max() - pd.offsets.MonthEnd(0)]
    fig = _eje_ventana(fig, ctx, meses=60)
    return {"fig": fig, "leyenda": _leyenda(
        "Panel ENSO de 4 filas (misma figura que fig_v3_09 del notebook, con el eje X recortado)",
        "Cuatro series alineadas en el mismo mes: ONI de NOAA, aportes al SIN, volumen útil de "
        f"embalses y precio de bolsa. Las sombras rojas/azules son los episodios detectados por "
        f"`detectar_eventos_enso` ({len(franjas)} con traslape en la ventana). El eje X arranca en "
        f"{inicio:%Y} (primer mes con datos de XM), no en 1950.",
        f"Último mes con datos: {ult['ts']:%b-%Y} · ONI {_kpi('ONI', '{:+.2f}')} °C · aportes "
        f"{_kpi('Aportes_Pct')} % · embalses {_kpi('Embalses_Pct', '{:.1f}')} % · precio "
        f"{_kpi('Precio_Ponderado_COP', '{:,.0f}')} COP/kWh. Lean las filas de arriba a abajo: el ONI "
        "adelanta al resto 1-3 meses.",
        ("Agosto-2026 aparece en la última sombra roja sin ONI oficial (NOAA lo publica en septiembre): "
         "las tres filas inferiores sí tienen dato de mercado, y esa es la evidencia operativa."
         if nino_idx else "Sin episodio activo traslapeando el final de la serie."),
        "nino_mensual (XM 2015→, sembrada local si falta) + ONI NOAA CPC + eventos propios")}


def fig_v3_11_climatologia_fase(ctx: dict) -> dict | None:
    """`graficar_boxplots_fase_enso` (v3 c24): distribución por fase + ★ media de la ventana actual."""
    n = ctx.get("nino", pd.DataFrame())
    if n is None or n.empty or "Fase" not in n.columns:
        return None
    config = (("Aportes_Pct", "Aportes (% media histórica)", VERDE, 100.0),
              ("Embalses_Pct", "Embalses (% vol. útil)", AZUL, 60.0),
              ("Precio_Ponderado_COP", "Precio de bolsa (COP/kWh)", AMBAR, None))
    usadas = [c for c, *_ in config if c in n.columns]
    if not usadas:
        return None
    d = n.dropna(subset=["ONI"]).copy()
    orden_fases = ["La Niña", "Neutral", "El Niño"]
    relleno = {"La Niña": "#9ecae1", "Neutral": "#cfcfcf", "El Niño": "#f4a582"}
    fig = make_subplots(rows=1, cols=len(usadas),
                        subplot_titles=[t for c, t, *_ in config if c in usadas],
                        horizontal_spacing=0.075)
    textos: list[str] = []
    for j, (col, titulo, color, ref) in enumerate([cfg for cfg in config if cfg[0] in usadas], start=1):
        for fase in orden_fases:
            v = pd.to_numeric(d.loc[d["Fase"] == fase, col], errors="coerce").dropna()
            if len(v) < 3:
                continue
            fig.add_trace(go.Box(y=v, name=f"{fase} (n={len(v)})", legendgroup=fase,
                                 showlegend=(j == 1), marker_color=relleno[fase],
                                 line=dict(color="#555", width=1),
                                 boxpoints="outliers", hovertemplate=f"{fase} · %{{y:.1f}}<extra></extra>"),
                          row=1, col=j)
        if ref is not None:
            fig.add_hline(y=ref, row=1, col=j, line=dict(color=color, width=1, dash="dot"),
                          annotation_text=f"ref {ref:g}", annotation_font_size=8.5,
                          annotation_position="right")
        extra = ctx.get("extras_cur", {}) or {}
        clave_extra = {"Aportes_Pct": "Aportes_Pct", "Embalses_Pct": "Embalses_Pct",
                       "Precio_Ponderado_COP": "Precio_Ponderado_COP_kWh"}[col]
        val = extra.get(clave_extra)
        if val is not None and np.isfinite(float(val)):
            fig.add_trace(go.Scatter(x=[None], y=[float(val)], mode="markers",
                                     marker=dict(symbol="star", size=17, color="crimson",
                                                 line=dict(color="white", width=1)),
                                     name=f"Ventana actual {float(val):,.0f}",
                                     hovertemplate=f"Ventana actual: {float(val):,.1f}<extra></extra>"),
                          row=1, col=j)
            prom_nino = pd.to_numeric(d.loc[d["Fase"] == "El Niño", col], errors="coerce").mean()
            prom_neu = pd.to_numeric(d.loc[d["Fase"] == "Neutral", col], errors="coerce").mean()
            if np.isfinite(prom_nino) and np.isfinite(prom_neu) and prom_neu:
                textos.append(f"{titulo.split(' (')[0]}: hoy {float(val):,.0f} vs. media Niño "
                              f"{prom_nino:,.0f} y neutrales {prom_neu:,.0f} "
                              f"({100 * (prom_nino - prom_neu) / prom_neu:+.0f} % por ser Niño)")
    if not fig.data:
        return None
    fig.update_yaxes(title_text=None)
    fig.update_layout(height=430, boxmode="overlay", boxgap=0.15, boxgroupgap=0.12,
                      legend=dict(orientation="h", y=1.14, x=0),
                      title_text="Climatología operativa por fase ENSO · ★ = media de la ventana que "
                                 "estás mirando arriba", title_font_size=13)
    return {"fig": fig, "leyenda": _leyenda(
        "¿En qué régimen opera hoy el SIN? (fig_v3_11 del notebook, con la ventana actual marcada)",
        "Caja y bigotes de cada variable mensual 2015→ agrupada por fase ENSO (La Niña / Neutral / "
        f"El Niño). La estrella roja es el promedio de la ventana seleccionada ({ctx['ini']} → "
        f"{ctx['fin']}), para que veas en qué cola cae el presente.",
        (" · ".join(textos) if textos else
         "Compara la estrella con la mediana de cada caja: si cae fuera de la caja de 'El Niño', el "
         "régimen actual es más severo que los eventos históricos de la serie."),
        "Si la estrella está en el borde inferior de aportes y en el superior de precio, el escenario "
        "de precio al alza está validado por climatología, no solo por la tendencia de 30 días.",
        f"nino_mensual (2015→) + ONI NOAA · fase por mes ({len(d)} meses clasificados)")}


def fig_v4_02_costo_marginal(ctx: dict) -> dict | None:
    """`graficar_costo_marginal` (v4 c7): serie diaria con banda mín-máx + perfil horario vs demanda."""
    sis = ctx.get("sistema_v4", pd.DataFrame())
    if sis is None or sis.empty or "Costo_Marginal_COP_kWh" not in sis.columns:
        sis = ctx.get("sistema", pd.DataFrame())
    if sis is None or sis.empty or "Costo_Marginal_COP_kWh" not in sis.columns:
        return None
    d = sis.copy()
    d["Fecha"] = pd.to_datetime(d["Fecha"], errors="coerce")
    d["Costo_Marginal_COP_kWh"] = pd.to_numeric(d["Costo_Marginal_COP_kWh"], errors="coerce")
    d = d.dropna(subset=["Fecha", "Hora", "Costo_Marginal_COP_kWh"])
    if d.empty:
        return None
    d["_dia"] = d["Fecha"].dt.date
    diario = (d.groupby("_dia", as_index=False)
              .agg(Costo_medio=("Costo_Marginal_COP_kWh", "mean"),
                   Costo_min=("Costo_Marginal_COP_kWh", "min"),
                   Costo_max=("Costo_Marginal_COP_kWh", "max"))
              .rename(columns={"_dia": "Fecha"}))
    diario["Fecha"] = pd.to_datetime(diario["Fecha"])
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.16,
                        specs=[[{}], [{"secondary_y": True}]],
                        subplot_titles=(f"Costo marginal de despacho diario vs precio de bolsa "
                                        f"({len(diario)} días)",
                                        "Perfil horario medio: costo marginal vs demanda (doble eje)"))
    fig.add_trace(go.Scatter(x=pd.concat([diario["Fecha"], diario["Fecha"][::-1]]),
                              y=pd.concat([diario["Costo_max"], diario["Costo_min"][::-1]]),
                              fill="toself", fillcolor=_hex_a_rgba("#1565c0", 0.18), line=dict(width=0),
                              name="Rango mín-máx diario", hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=diario["Fecha"], y=diario["Costo_medio"], name="Costo marginal medio",
                             line=dict(color="#1565c0", width=2.4),
                             hovertemplate="%{x|%d %b} · %{y:,.0f} COP/kWh<extra></extra>"), row=1, col=1)
    if "Precio_Prom_COP" in ctx.get("resumen", pd.DataFrame()):
        rd = ctx["resumen"].copy()
        rd["Fecha"] = pd.to_datetime(rd["Fecha"], errors="coerce")
        fig.add_trace(go.Scatter(x=rd["Fecha"], y=rd["Precio_Prom_COP"], name="Precio de bolsa medio",
                                 line=dict(color="#8c564b", width=1.8, dash="dash"),
                                 hovertemplate="%{x|%d %b} · %{y:,.0f} COP/kWh<extra></extra>"),
                      row=1, col=1)
    elif "Precio_Bolsa_COP_kWh" in d:
        pre = d.groupby("Fecha", as_index=False)["Precio_Bolsa_COP_kWh"].mean()
        fig.add_trace(go.Scatter(x=pre["Fecha"], y=pre["Precio_Bolsa_COP_kWh"], name="Precio de bolsa medio",
                                 line=dict(color="#8c564b", width=1.8, dash="dash"),
                                 hovertemplate="%{x|%d %b} · %{y:,.0f} COP/kWh<extra></extra>"),
                      row=1, col=1)
    per_c = d.groupby("Hora")["Costo_Marginal_COP_kWh"].mean()
    fig.add_trace(go.Scatter(x=per_c.index, y=per_c.values, name="Costo marginal",
                             line=dict(color="#1565c0", width=2.2, shape="spline"), marker=dict(size=5),
                             hovertemplate="H%{x:02d} · %{y:,.0f} COP/kWh<extra></extra>"),
                  row=2, col=1, secondary_y=False)
    if "Demanda_MW" in d:
        per_d = d.groupby("Hora")["Demanda_MW"].mean()
        fig.add_trace(go.Scatter(x=per_d.index, y=per_d.values, name="Demanda",
                                 line=dict(color="#d9662d", width=2, dash="dash"),
                                 hovertemplate="H%{x:02d} · %{y:,.0f} MW<extra></extra>"),
                      row=2, col=1, secondary_y=True)
    if len(per_c) >= 3:
        h_max, h_min = int(per_c.idxmax()), int(per_c.idxmin())
        fig.add_annotation(row=2, col=1, x=h_max, y=float(per_c.loc[h_max]),
                           text=f"hora más cara · H{h_max:02d} · {per_c.max():,.0f} COP/kWh",
                           showarrow=True, arrowhead=1, ay=-30, ax=0, align="center",
                           font=dict(size=9, color="#0d47a1"), bgcolor="rgba(255,255,255,.92)",
                           bordercolor="#1565c0", borderpad=3)
        fig.add_annotation(row=2, col=1, x=h_min, y=float(per_c.loc[h_min]),
                           text=f"hora más barata · H{h_min:02d} · {per_c.min():,.0f} COP/kWh",
                           showarrow=True, arrowhead=1, ay=32, ax=0, align="center",
                           font=dict(size=9, color="#1b5e20"), bgcolor="rgba(255,255,255,.92)",
                           bordercolor="#2e7d32", borderpad=3)
    fig.update_xaxes(title_text="Hora XM (H01 = 00:00-01:00)", row=2, col=1,
                     tickmode="array", tickvals=list(range(1, 25, 3)),
                     ticktext=[f"H{h:02d}" for h in range(1, 25, 3)])
    fig.update_yaxes(title_text="COP/kWh", row=1, col=1)
    fig.update_yaxes(title_text="Costo marginal (COP/kWh)", row=2, col=1, secondary_y=False)
    if "Demanda_MW" in d:
        fig.update_yaxes(title_text="Demanda (MW)", row=2, col=1, secondary_y=True)
    fig.update_layout(height=700, legend=dict(orientation="h", y=1.09, x=0),
                      title_text="Costo marginal: cuánto cuesta despachar cada hora de esta ventana",
                      title_font_size=13)
    pico = per_c.max() if len(per_c) else float("nan")
    valle = per_c.min() if len(per_c) else float("nan")
    dif = (pico - valle) if np.isfinite(pico) and np.isfinite(valle) else float("nan")
    dif_dia = float((diario["Costo_max"] - diario["Costo_min"]).mean())
    return {"fig": fig, "leyenda": _leyenda(
        "Costo marginal diario (con su banda intra-día) y perfil horario — fig_v4_02 del notebook",
        "Arriba: media diaria con la franja mín-máx de las 24 horas y, si está, el precio de bolsa "
        "medio. Abajo: promedio por hora del costo (eje izq.) y de la demanda (eje der.).",
        f"La hora más cara del promedio horario está en H{int(per_c.idxmax()):02d} ({pico:,.0f} COP/kWh) "
        f"y la más barata en H{int(per_c.idxmin()):02d} ({valle:,.0f}): un diferencial de {dif:,.0f} "
        f"COP/kWh. Dentro de un mismo día el costo oscila {dif_dia:,.0f} COP/kWh en promedio, así que "
        "el precio medio diario esconde la mitad del riesgo.",
        "Cuando la banda mín-máx se ensancha y el perfil horario se vuelve bimodal (mañana + 17-20 h), "
        "el sistema está dependiendo del despacho térmico: es la firma de El Niño y el momento de fijar "
        "contratos a término o mover la carga.",
        "CostMargDesp/Sistema (horario) + DemaReal + PrecBolsNaci · "
        f"{len(diario)} día(s) × {int(d['Hora'].nunique())} h")}


def fig_v4_03_heatmap_costo_dia_hora(ctx: dict) -> dict | None:
    """`graficar_heatmap_costo_dia_hora` (v4 c8): día × hora del costo marginal (divergente)."""
    for clave in ("sistema_v4", "sistema", "costo_marginal"):
        d = ctx.get(clave, pd.DataFrame())
        if d is not None and not d.empty and "Costo_Marginal_COP_kWh" in d.columns:
            break
    else:
        return None
    d = d.copy()
    d["Fecha"] = pd.to_datetime(d["Fecha"], errors="coerce")
    d["Costo_Marginal_COP_kWh"] = pd.to_numeric(d["Costo_Marginal_COP_kWh"], errors="coerce")
    d = d.dropna(subset=["Fecha", "Hora", "Costo_Marginal_COP_kWh"])
    if d.empty:
        return None
    piv = d.pivot_table(index="Fecha", columns="Hora", values="Costo_Marginal_COP_kWh", aggfunc="mean")
    if piv.empty:
        return None
    horas = [int(c) for c in piv.columns]
    z = piv.values.astype(float)
    fig = _fig(ctx, max(430, 20 * len(piv) + 150))
    fig.add_trace(go.Heatmap(z=z, x=[f"H{h:02d}" for h in horas],
                             y=[f"{t:%d %b}" for t in piv.index], name="COP/kWh",
                             colorscale=[[0.0, "#1a9850"], [0.5, "#ffffbf"], [1.0, "#d73027"]],
                             zmid=float(np.nanmedian(z)), colorbar=dict(title="COP/kWh"),
                             xgap=0.6, ygap=0.6,
                             hovertemplate="%{y} · %{x}<br>%{z:,.0f} COP/kWh<extra></extra>"))
    fig.update_layout(xaxis_title="Hora XM", yaxis_title="Fecha", yaxis=dict(autorange="reversed"),
                      title_text="Costo marginal de despacho — día × hora (verde = barato, rojo = caro)",
                      title_font_size=13)
    por_hora = pd.Series(np.nanmean(z, axis=0), index=[f"H{h:02d}" for h in horas]).sort_values(ascending=False)
    por_dia = pd.Series(np.nanmean(z, axis=1), index=[f"{t:%d %b}" for t in piv.index]).sort_values(ascending=False)
    return {"fig": fig, "leyenda": _leyenda(
        "Mapa de calor del costo marginal (fig_v4_03): dónde y cuándo se dispara el despacho",
        "Media horaria del costo marginal de cada día de la ventana. Escala divergente centrada en la "
        f"mediana ({np.nanmedian(z):,.0f} COP/kWh), así el rojo significa 'caro para este período'.",
        f"Horas más caras: {', '.join(por_hora.head(3).index)}. Horas más baratas: "
        f"{', '.join(por_hora.tail(3).index)}. Días más caros: {', '.join(por_dia.head(2).index)}. "
        "Si tu consumo puede moverse de las primeras a las segundas, ese es tu ahorro directo.",
        "En El Niño el rojo se corre hacia la madrugada y se queda en la tarde: la señal de que la "
        "hidro ya no baja el costo en la madrugada (está reservando agua) es exactamente este mapa.",
        "CostMargDesp/Sistema · "
        f"{len(piv)} día(s) × {len(horas)} horas")}




# ------------------------------------------------------------- CO₂ + ENSO-economía
def _emisiones_largas(ctx: dict) -> pd.DataFrame:
    """`fact_emisiones` del notebook: tCO₂ por fecha×hora×combustible (de EmisionesCO2/RecursoComb)."""
    e = ctx.get("emisiones", pd.DataFrame())
    if e is None or e.empty or "tCO2" not in e.columns or "Combustible" not in e.columns:
        return pd.DataFrame()
    d = e.copy()
    d["Fecha"] = pd.to_datetime(d["Fecha"], errors="coerce")
    d["tCO2"] = pd.to_numeric(d["tCO2"], errors="coerce")
    d["Combustible"] = d["Combustible"].astype(str).str.upper().str.strip()
    return d.dropna(subset=["Fecha", "Hora", "tCO2"])


def fig_v3_05_emisiones_diarias(ctx: dict) -> dict | None:
    """`graficar_emisiones_diarias` (v3 c13): área apilada por combustible + intensidad vs factor XM."""
    d = _emisiones_largas(ctx)
    if d.empty:
        return None
    d["_dia"] = d["Fecha"].dt.date
    diario = d.groupby(["_dia", "Combustible"], as_index=False)["tCO2"].sum()
    if diario.empty:
        return None
    piv = diario.pivot_table(index="_dia", columns="Combustible", values="tCO2", aggfunc="sum",
                             fill_value=0.0) / 1e3                      # tCO₂ → ktCO₂
    piv.index = pd.to_datetime(pd.Index(piv.index))
    piv = piv[piv.sum(axis=0).sort_values(ascending=False).index.tolist()]
    paleta = {"CARBON": "#4d4d4d", "GAS": "#e07b39", "ACPM": "#b8860b", "COMBUSTOLEO": "#8c564b",
              "BAGAZO": "#7aa464", "COQUE": "#5d4037", "Fuel OIl": "#37474f"}
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.14, row_heights=[0.58, 0.42],
                        subplot_titles=("Emisiones de CO₂ del parque reportado, por combustible (ktCO₂/día)",
                                        "Intensidad realizada vs factor oficial XM (tCO₂e/MWh)"))
    for col in piv.columns:
        fig.add_trace(go.Scatter(x=piv.index, y=piv[col], name=str(col).title(), stackgroup="one",
                                 line=dict(width=0.6, color=paleta.get(str(col).upper(), "#c200b0")),
                                 hovertemplate="%{x} · %{y:,.1f} ktCO₂<extra>" + str(col).title() + "</extra>"),
                      row=1, col=1)
    ed = ctx.get("emisiones_dia", pd.DataFrame())
    if isinstance(ed, pd.DataFrame) and not ed.empty:
        e = ed.copy()
        e["Fecha"] = pd.to_datetime(e["Fecha"], errors="coerce")
        if "Intensidad_ratio_MWh" in e:
            fig.add_trace(go.Scatter(x=e["Fecha"], y=e["Intensidad_ratio_MWh"], name="Intensidad realizada",
                                     line=dict(color=VERDE, width=2),
                                     hovertemplate="%{x|%d %b} · %{y:.2f} tCO₂/MWh<extra></extra>"),
                          row=2, col=1)
        if "Intensidad_tCO2_MWh" in e:
            fig.add_trace(go.Scatter(x=e["Fecha"], y=e["Intensidad_tCO2_MWh"], name="Factor XM (margen)",
                                     line=dict(color="#1565c0", width=2, dash="dash"),
                                     hovertemplate="%{x|%d %b} · %{y:.2f} tCO₂e/MWh<extra></extra>"),
                          row=2, col=1)
        for yv in (0.2, 0.4):
            fig.add_hline(y=yv, row=2, col=1, line=dict(color=AMBAR if yv == 0.2 else ROJO, width=1, dash="dot"),
                          annotation_text=f"banda {yv}", annotation_font_size=8.5, annotation_position="right")
    fig.update_xaxes(title_text=None, row=1, col=1)
    fig.update_xaxes(title_text="Fecha", row=2, col=1)
    fig.update_yaxes(title_text="ktCO₂ / día", row=1, col=1)
    fig.update_yaxes(title_text="tCO₂(e)/MWh", row=2, col=1)
    fig.update_layout(height=620, legend=dict(orientation="h", y=1.10, x=0),
                      title_text="Huella de CO₂ de la ventana — el costo oculto del episodio El Niño",
                      title_font_size=13)
    total = float(piv.values.sum())
    top_comb = str(piv.sum(axis=0).idxmax()).title()
    share = 100 * float(piv.sum(axis=0).max()) / max(total, 1e-9)
    nota = ctx.get("notas_emisiones", {}) or {}
    return {"fig": fig, "leyenda": _leyenda(
        "Emisiones diarias por combustible + intensidad (fig_v3_05 del notebook)",
        f"Panel superior: ktCO₂ por día apilados por combustible, a partir de `EmisionesCO2/RecursoComb` "
        f"(parque reportado, no todo el SIN: {nota.get('fuente_intensidad', 'sin nota de fuente')}). "
        "Panel inferior: la intensidad realizada (tCO₂ ÷ energía de la ventana) contra el factor oficial "
        "de XM para el margen de operación, que es por definición más alto porque mide la hora marginal.",
        f"Total de la ventana: {total:,.0f} ktCO₂, con {top_comb} aportando el {share:.0f} %. Si la "
        "curva de GAS sube mientras la de CARBÓN se aplana, el mix está cambiando de carbón a gas "
        "(menos CO₂/MWh pero más costo marginal).",
        "En El Niño el panel superior se infla en las horas 17-22 h: cada ktCO₂ extra ahí es térmica "
        "cubriendo el hueco hidro, y es exactamente lo que el regulador mira para el cargo por "
        "restricción.",
        "EmisionesCO2/RecursoComb + ConsCombustibleMBTU + factorEmisionCO2e (métricas pesadas: "
        "activar en la barra lateral)")}


def fig_v3_06_perfil_horario_emisiones(ctx: dict) -> dict | None:
    """`graficar_perfil_horario_emisiones` (v3 c14): emisiones por hora + intensidad vs solar."""
    d = _emisiones_largas(ctx)
    if d.empty:
        return None
    por_hora = d.groupby(["Hora", "Combustible"], as_index=False)["tCO2"].mean().pivot_table(
        index="Hora", columns="Combustible", values="tCO2", aggfunc="mean", fill_value=0.0)
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.17,
                        subplot_titles=("Perfil horario medio de emisiones por combustible (tCO₂/h)",
                                        "Intensidad horaria vs participación solar (%)"))
    paleta = ["#4d4d4d", "#e07b39", "#b8860b", "#8c564b", "#7aa464", "#c200b0", "#37474f"]
    for j, col in enumerate(por_hora.columns):
        fig.add_trace(go.Bar(x=por_hora.index.astype(int), y=por_hora[col], name=str(col).title(),
                             marker_color=paleta[j % len(paleta)], showlegend=(j < 8),
                             hovertemplate="H%{x:02d} · %{y:,.1f} tCO₂/h<extra>" + str(col).title() + "</extra>"),
                      row=1, col=1)
    sis = ctx.get("sistema", pd.DataFrame())
    if sis is not None and not sis.empty and "Demanda_MW" in sis:
        dd = sis.copy()
        dd["Demanda_MW"] = pd.to_numeric(dd["Demanda_MW"], errors="coerce")
        dem_h = dd.groupby("Hora")["Demanda_MW"].mean()
        emis_h = d.groupby("Hora")["tCO2"].mean()
        inten = (emis_h / dem_h.replace(0, np.nan)).dropna()
        if len(inten) >= 3:
            fig.add_trace(go.Scatter(x=inten.index.astype(int), y=inten.values, name="Intensidad (tCO₂/MWh)",
                                    line=dict(color="#1565c0", width=2.2, shape="spline"), marker=dict(size=5)),
                          row=2, col=1)
    gen = gen_con_ambito(ctx)
    if not gen.empty and "Tecnologia" in gen:
        tot_h = gen.groupby("Hora")["Generacion_kWh"].mean()
        sol = (gen[gen["Tecnologia"].astype(str).str.upper().str.contains("SOLAR", na=False)]
               .groupby("Hora")["Generacion_kWh"].mean())
        if len(sol) and len(tot_h):
            pct = (100 * sol / tot_h.replace(0, np.nan)).dropna()
            if len(pct):
                fig.add_trace(go.Scatter(x=pct.index.astype(int), y=pct.values, name="Participación solar (%)",
                                         fill="tozeroy", line=dict(color="#b7950b", width=1.6),
                                         fillcolor="rgba(241,194,50,.28)",
                                         hovertemplate="H%{x:02d} · %{y:.1f} %<extra></extra>"),
                              row=2, col=1)
    for r in (1, 2):
        fig.update_xaxes(tickmode="array", tickvals=list(range(1, 25, 3)),
                         ticktext=[f"H{h:02d}" for h in range(1, 25, 3)],
                         title_text="Hora XM (H01 = 00:00-01:00)", row=r, col=1)
    fig.update_yaxes(title_text="tCO₂ / hora", row=1, col=1)
    fig.update_yaxes(title_text="tCO₂/MWh  ·  % solar", row=2, col=1)
    fig.update_layout(height=650, barmode="stack", legend=dict(orientation="h", y=1.10, x=0),
                      title_text="Emisiones por hora: el mediodía limpio y la tarde sucia", title_font_size=13)
    if por_hora.empty:
        return None
    total_h = por_hora.sum(axis=1)
    return {"fig": fig, "leyenda": _leyenda(
        "Perfil horario de emisiones vs participación solar (fig_v3_06 del notebook)",
        "Arriba: media de tCO₂ por hora y combustible en la ventana (barras apiladas). Abajo: "
        "intensidad horaria (tCO₂ de la hora ÷ demanda media de la hora) y, de fondo, cuánta energía "
        "solar había en esa hora.",
        f"La hora más contaminante es H{int(total_h.idxmax()):02d} ({total_h.max():,.1f} tCO₂/h) y la "
        f"menos limpia del mediodía cae donde el solar pesa más: si el valle de intensidad coincide con "
        "el pico solar, tu consumo vale más corrido a esas horas.",
        "En El Niño el valle del mediodía se mantiene pero la tarde sube: la solar no desaparece con la "
        "sequía, lo que desaparece es la hidro que apagaba las 18-21 h. Por eso el CO₂ nocturno es el "
        "mejor termómetro del episodio.",
        "EmisionesCO2/RecursoComb + Gene/Recurso + DemaReal")}


def fig_v3_07_top_emisores_pareto(ctx: dict) -> dict | None:
    """`graficar_top_emisores` (v3 c15): top 15 plantas emisoras + curva de Pareto acumulada."""
    e = ctx.get("emisiones", pd.DataFrame())
    if e is None or e.empty or "Codigo_Planta" not in e.columns:
        return None
    d = e.copy()
    d["tCO2"] = pd.to_numeric(d.get("tCO2"), errors="coerce")
    d = d.dropna(subset=["tCO2"])
    if d.empty:
        return None
    dim = ctx.get("dim_plantas", pd.DataFrame())
    top = (d.groupby("Codigo_Planta", as_index=False)["tCO2"].sum()
           .sort_values("tCO2", ascending=False).head(25).reset_index(drop=True))
    total = float(d["tCO2"].sum())
    if top.empty or total <= 0:
        return None
    if dim is not None and not dim.empty:
        cat = dim.drop_duplicates("Codigo_Planta").set_index("Codigo_Planta")
        for origen, destino in (("Nombre_Planta", "Nombre"), ("Tecnologia", "Tecnologia")):
            if origen in cat.columns:
                top[destino] = top["Codigo_Planta"].astype(str).map(cat[origen])
    top["Nombre"] = top.get("Nombre", pd.Series(top["Codigo_Planta"])).fillna(top["Codigo_Planta"])
    top["Part_pct"] = 100 * top["tCO2"] / total
    top["Acum_pct"] = top["Part_pct"].cumsum()
    n = min(15, len(top))
    sub = top.head(n)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.11,
                        column_widths=[0.58, 0.42],
                        specs=[[{"type": "bar"}, {"type": "xy"}]],
                        subplot_titles=(f"Top {n} plantas emisoras (ktCO₂ de la ventana)",
                                        "Curva de Pareto acumulada (% del total del parque reportado)"))
    colores = [COLOR_TECNOLOGIAS.get(str(t).upper(), "#c200b0") for t in sub.get("Tecnologia", [])]
    fig.add_trace(go.Bar(y=[str(x)[:30] for x in sub["Nombre"]][::-1], x=(sub["tCO2"] / 1e3)[::-1],
                         orientation="h", marker_color=colores[::-1] if colores else "#c200b0",
                         name="ktCO₂", showlegend=False, customdata=sub["Part_pct"][::-1],
                         hovertemplate="%{y} · %{x:,.1f} ktCO₂ · %{customdata:.1f} % del total<extra></extra>"),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=list(range(1, len(top) + 1)), y=top["Acum_pct"], name="Acumulado %",
                             mode="lines+markers", line=dict(color=AZUL, width=2.2),
                             hovertemplate="planta #%{x} · %{y:.1f} % acumulado<extra></extra>"),
                  row=1, col=2)
    i50 = int((top["Acum_pct"] < 50).sum()) + 1
    fig.add_hline(y=50, row=1, col=2, line=dict(color=ROJO, width=1, dash="dot"),
                  annotation_text="50 %", annotation_font_size=8.5, annotation_position="right")
    fig.add_vline(x=i50, row=1, col=2, line=dict(color=ROJO, width=1, dash="dot"))
    fig.update_yaxes(title_text="Planta", row=1, col=1)
    fig.update_xaxes(title_text="ktCO₂", row=1, col=1)
    fig.update_xaxes(title_text="Rango de planta (1 = mayor emisora)", row=1, col=2)
    fig.update_yaxes(title_text="% acumulado", range=[0, 100], row=1, col=2)
    fig.update_layout(height=max(430, 26 * n + 150), showlegend=False,
                      title_text="Quién emite: concentración del CO₂ del parque reportado",
                      title_font_size=13)
    return {"fig": fig, "leyenda": _leyenda(
        "Ranking de emisoras + Pareto (fig_v3_07 del notebook)",
        f"ktCO₂ acumulados por planta en la ventana (solo el parque que reporta `EmisionesCO2/"
        f"RecursoComb`, {int(d['Codigo_Planta'].nunique())} recursos) y, a la derecha, el porcentaje "
        f"acumulado. La línea roja marca que con las primeras {i50} plantas ya cubres el 50 % del CO₂.",
        f"La primera planta representa {float(top['Part_pct'].iloc[0]):.1f} % del total reportado. "
        "Esa es la concentración de riesgo: si esa unidad entra en indisponibilidad programada, el "
        "CO₂ y el precio se mueven juntos.",
        "En sequía las plantas del top son las que sostienen el sistema; conviene saber quién las opera "
        "(filtro 'Agente' arriba) porque serán tu contraparte en las horas caras.",
        "EmisionesCO2/RecursoComb × ListadoRecursos · ventana "
        f"{ctx['ini']} → {ctx['fin']}")}


def fig_v3_08_correlacion_extendida(ctx: dict) -> dict | None:
    """`v3 c16`: matriz de correlación diaria del contexto operativo + emisiones (triángulo superior)."""
    rd = ctx.get("resumen", pd.DataFrame())
    ed = ctx.get("emisiones_dia", pd.DataFrame())
    if rd is None or rd.empty:
        return None
    d = rd.copy()
    d["Fecha"] = pd.to_datetime(d["Fecha"], errors="coerce")
    if isinstance(ed, pd.DataFrame) and not ed.empty:
        e = ed.copy()
        e["Fecha"] = pd.to_datetime(e["Fecha"], errors="coerce")
        cols_e = [c for c in ("tCO2_XM", "Intensidad_ratio_MWh", "Intensidad_tCO2_MWh",
                             "Consumo_Combustible_MBTU") if c in e.columns]
        if cols_e:
            d = d.merge(e[["Fecha"] + cols_e], on="Fecha", how="left")
    candidatas = {"Precio_Prom_COP": "Precio (COP/kWh)", "Precio_Ponderado_COP_kWh": "Precio pond. (COP/kWh)",
                  "Embalses_Pct": "Embalses (%)", "Aportes_Pct": "Aportes (% media)",
                  "Participacion_Termica_pct": "Part. térmica (%)", "Generacion_Total_GWh": "Gen. total (GWh)",
                  "Demanda_GWh": "Demanda (GWh)", "tCO2_XM": "Emisiones (tCO₂)",
                  "Intensidad_ratio_MWh": "Intensidad (tCO₂/MWh)", "Intensidad_tCO2_MWh": "Factor XM (tCO₂e/MWh)",
                  "Consumo_Combustible_MBTU": "Consumible (MBTU)", "Balance_GWh": "Balance (GWh)",
                  "Gen_SOLAR_GWh": "Gen. solar (GWh)", "Gen_HIDRAULICA_GWh": "Gen. hidro (GWh)",
                  "Gen_TERMICA_GWh": "Gen. térmica (GWh)"}
    uso = [c for c in candidatas if c in d.columns and pd.to_numeric(d[c], errors="coerce").notna().sum() >= 5]
    if len(uso) < 3:
        return None
    dd = d.copy()
    for c in uso:
        dd[c] = pd.to_numeric(dd[c], errors="coerce")
    corr = dd[uso].corr(method="pearson")
    etiq = [candidatas[c] for c in uso]
    z = corr.values.astype(float).copy()
    mascara = np.triu(np.ones_like(z, dtype=bool), k=1)          # solo el triángulo inferior, como el notebook
    z[mascara] = np.nan
    fig = _fig(ctx, max(460, 40 * len(uso) + 160))
    fig.add_trace(go.Heatmap(z=z, x=etiq, y=etiq, zmin=-1, zmax=1, name="Pearson r",
                             colorscale=[[0, "#2166ac"], [0.5, "#f7f7f7"], [1, "#b2182b"]],
                             colorbar=dict(title="r"), xgap=2, ygap=2,
                             hovertemplate="%{y} ↔ %{x}<br>r=%{z:.2f}<extra></extra>"))
    for i in range(len(etiq)):
        for j in range(len(etiq)):
            if not mascara[i, j] and np.isfinite(z[i, j]):
                fig.add_annotation(x=etiq[j], y=etiq[i], text=f"{z[i, j]:+.2f}", showarrow=False,
                                   font=dict(size=9, color="white" if abs(z[i, j]) > 0.55 else "#222"))
    fig.update_layout(xaxis_tickangle=-32, yaxis=dict(autorange="reversed"),
                      title_text=f"Correlación diaria — emisiones vs contexto operativo ({len(dd)} días)",
                      title_font_size=13)
    pares = []
    for a, b in (("tCO2_XM", "Participacion_Termica_pct"), ("Intensidad_ratio_MWh", "Gen_SOLAR_GWh"),
                 ("Precio_Prom_COP", "tCO2_XM"), ("Embalses_Pct", "Precio_Ponderado_COP_kWh")):
        if a in uso and b in uso and np.isfinite(corr.loc[a, b]):
            pares.append(f"{candidatas[a]} ↔ {candidatas[b]}: r={corr.loc[a, b]:+.2f}")
    return {"fig": fig, "leyenda": _leyenda(
        "Matriz de correlación extendida (v3 c16): precio, agua, térmica y CO₂ en un solo cuadro",
        f"Pearson sobre los {len(dd)} días de la ventana, con las {len(uso)} variables que tienen ≥5 "
        "observaciones. Solo se pinta el triángulo inferior (la diagonal es redundante), igual que en "
        "el notebook, y cada celda lleva el valor escrito.",
        ("Lecturas clave: " + " · ".join(pares[:3]) + ".") if pares else
        "Lee los valores absolutos > 0.5: son los pares que se mueven juntos.",
        "El par que importa en El Niño es Embalses ↔ Precio (negativo esperado) y Part. térmica ↔ CO₂ "
        "(positivo casi 1): si el primero se debilita, el mercado ya está descontando racionamiento o "
        "intervención, no solo hidrología.",
        "resumen_diario (v2) × emisiones_diarias (v3), inner join por Fecha")}


def v4_mensual_para_enso(ctx: dict) -> pd.DataFrame:
    """Serie mensual con margen: semilla `v4_mensual.csv` ⊕ meses de la ventana (equivalente a
    `nino_v4_mensual` del notebook v4). Se construye el margen a partir de CEN/demanda."""
    def _con_margen(f: pd.DataFrame) -> pd.DataFrame:
        d = f.copy()
        if "Mes" not in d.columns:
            return d
        cen = pd.to_numeric(d.get("CEN_MW"), errors="coerce")
        dem = pd.to_numeric(d.get("Demanda_MW"), errors="coerce")
        dmx = pd.to_numeric(d.get("DemaMax_MW", d.get("DemaMaxProm_MW")), errors="coerce")
        if cen is not None and dem is not None and cen.notna().any():
            d["Margen_pct_mean"] = 100 * (cen - dem) / cen.replace(0, np.nan)
            if dmx is not None:
                d["Margen_pct_min"] = 100 * (cen - dmx) / cen.replace(0, np.nan)
        return d

    sem = ctx.get("v4_serie", pd.DataFrame())
    partes = []
    if isinstance(sem, pd.DataFrame) and not sem.empty:
        partes.append(_con_margen(sem))
    cv = ctx.get("cruce_v4", pd.DataFrame())
    if isinstance(cv, pd.DataFrame) and not cv.empty and "Fecha" in cv.columns:
        c = cv.copy()
        c["Fecha"] = pd.to_datetime(c["Fecha"], errors="coerce")
        c["Mes"] = c["Fecha"].dt.to_period("M").astype(str)
        agg = {}
        for destino, origen in (("Demanda_MW", "Demanda_MW_Dia"), ("CEN_MW", "CEN_MW_Dia"),
                                ("Costo_Marginal_COP_kWh", "Costo_Marginal_COP_kWh_Dia"),
                                ("DemaMax_MW", "Demanda_Max_Dia_MW")):
            if origen in c.columns:
                agg[destino] = (origen, "mean")
        hay_margen_min = {"Demanda_Max_Dia_MW", "CEN_MW_Dia"}.issubset(c.columns)
        if hay_margen_min:
            agg["_dem_max"] = ("Demanda_Max_Dia_MW", "max")
            agg["_cen_media"] = ("CEN_MW_Dia", "mean")
        if not agg:
            return pd.DataFrame() if not partes else pd.concat(partes, ignore_index=True)
        mensual = c.groupby("Mes", as_index=False).agg(**agg)
        if hay_margen_min:
            mensual["Margen_pct_min"] = (100 * (mensual["_cen_media"] - mensual["_dem_max"])
                                         / mensual["_cen_media"].replace(0, np.nan))
            mensual = mensual.drop(columns=["_dem_max", "_cen_media"])
        partes.append(mensual)
    if not partes:
        return pd.DataFrame()
    out = pd.concat(partes, ignore_index=True).drop_duplicates("Mes", keep="first").sort_values("Mes")
    n = ctx.get("nino", pd.DataFrame())
    if isinstance(n, pd.DataFrame) and not n.empty and "Mes" in n:
        nn = n[["Mes", "ONI", "Fase"] + (["Aportes_Pct"] if "Aportes_Pct" in n else [])].copy()
        nn["Mes"] = nn["Mes"].astype(str)
        out["Mes"] = out["Mes"].astype(str)
        out = out.merge(nn, on="Mes", how="left")
    return out.reset_index(drop=True)


def _num(v: object, defecto: float = float("nan")) -> float:
    """Escalares posiblemente ausentes/None → float sin romper la tabla."""
    try:
        f = float(pd.to_numeric(pd.Series([v]), errors="coerce").iloc[0])
    except Exception:                                             # noqa: BLE001
        return defecto
    return f if np.isfinite(f) else defecto


def tabla_impacto_eventos_v4(ctx: dict) -> pd.DataFrame:
    """`v4 c203` del notebook: impacto de cada episodio ENSO como Δ% frente al régimen Neutral.

    Es la tabla que antes iba pegada a una figura; ahora es un cálculo propio de la app (y se ve
    como tabla en 🔥 CO₂ y economía ENSO), porque el número —no la barra— es lo que se contrata.
    Fórmula literal del notebook: Δ% = 100 · (media_meses_episodio − media_meses_Neutral) / media_Neutral,
    con grupos de `clasificar_fase(ONI)` (±0,5 °C) y episodios de `detectar_eventos_enso` (≥5 meses),
    tomando solo episodios con ≥2 meses traslapeando la base mensual.
    """
    d = v4_mensual_para_enso(ctx)
    ev = ctx.get("nino_eventos", pd.DataFrame())
    if d is None or d.empty or "Fase" not in d or not isinstance(ev, pd.DataFrame) or ev.empty:
        return pd.DataFrame()
    d = d.copy()
    d["ts"] = pd.PeriodIndex(d["Mes"].astype(str), freq="M").to_timestamp()
    metricas = [("Costo_Marginal_COP_kWh", "Costo marginal"), ("Margen_pct_mean", "Margen medio"),
                ("Margen_pct_min", "Margen mínimo"), ("Aportes_Pct", "Aportes")]
    metricas = [(cc, t) for cc, t in metricas if cc in d.columns]
    if not metricas:
        return pd.DataFrame()
    base = {cc: float(pd.to_numeric(d.loc[d["Fase"] == "Neutral", cc], errors="coerce").mean())
            for cc, _t in metricas}
    filas = []
    for _, e in ev.iterrows():
        t0 = pd.Period(str(e["Inicio"])[:7], freq="M").to_timestamp()
        t1 = pd.Period(str(e["Fin"])[:7], freq="M").to_timestamp(how="end")
        dentro = d[(d["ts"] >= t0) & (d["ts"] <= t1)]
        if len(dentro) < 2:
            continue
        fila = {"Evento": f"{t0:%Y-%m}→{t1:%Y-%m}", "Fase": str(e.get("Fase", "")),
                "Meses": int(len(dentro)), "Meses_ini": f"{t0:%Y-%m}", "Meses_fin": f"{t1:%Y-%m}",
                "ONI pico (°C)": _num(e.get("Pico_ONI", e.get("ONI_pico"))),
                "ONI promedio (°C)": _num(e.get("ONI_promedio")),
                "Duración (meses)": int(_num(e.get("Duración_meses"), 0) or 0),
                "Clasificación": str(e.get("Intensidad", ""))}
        for cc, t in metricas:
            v = float(pd.to_numeric(dentro[cc], errors="coerce").mean())
            b = base.get(cc, float("nan"))
            fila[t] = (100 * (v - b) / b) if b and np.isfinite(b) else float("nan")
        filas.append(fila)
    tabla = pd.DataFrame(filas)
    if tabla.empty:
        return tabla
    return tabla.drop(columns=["Meses_ini", "Meses_fin"]).tail(14).reset_index(drop=True)


def fig_v4_17_hallazgos_v4(ctx: dict) -> dict | None:
    """`v4 c17`: los hallazgos v4 en un render legible (tabla KPI + lectura accionable)."""
    filas: list[dict[str, str]] = []
    d = v4_mensual_para_enso(ctx)
    kpis: dict[str, Any] = {}
    if not d.empty and "ONI" in d:
        for col, clave in (("Margen_pct_mean", "corr_oni_margen"), ("Costo_Marginal_COP_kWh", "corr_oni_costo"),
                           ("Aportes_Pct", "corr_oni_aportes")):
            if col in d.columns:
                pr = d[["ONI", col]].dropna()
                if len(pr) > 6 and pr[col].nunique() > 2:
                    kpis[clave] = round(float(np.corrcoef(pr["ONI"], pr[col])[0, 1]), 2)
                    filas.append({"Hallazgo": f"Correlación ONI ↔ {col.replace('_pct', '').replace('_COP_kWh', '')}",
                                  "Valor": f"r = {kpis[clave]:+.2f}",
                                  "Lectura": ("el ONI explica el comportamiento de esta variable; úsalo "
                                              "como indicador adelantado" if abs(kpis[clave]) >= 0.4 else
                                              "relación débil en esta base: no tomes decisiones solo por el ONI")})
    cv = ctx.get("cruce_v4", pd.DataFrame())
    if isinstance(cv, pd.DataFrame) and not cv.empty:
        if "Costo_Marginal_COP_kWh_Dia" in cv:
            v = float(pd.to_numeric(cv["Costo_Marginal_COP_kWh_Dia"], errors="coerce").mean())
            filas.append({"Hallazgo": "Costo marginal medio de la ventana", "Valor": f"{v:,.0f} COP/kWh",
                          "Lectura": "multiplicar por la energía comprada da el costo de energía "
                                     "(antes de pedágios y restricciones)"})
        if "Indisponibilidad_pct" in cv:
            v = float(pd.to_numeric(cv["Indisponibilidad_pct"], errors="coerce").mean())
            filas.append({"Hallazgo": "Indisponibilidad media de la ventana", "Valor": f"{v:.1f} %",
                          "Lectura": ("reserva operativa ajustada: una falla intempestiva pesa más en el precio"
                                      if v > 12 else "parque disponible holgado; el riesgo está en el agua, no en las fallas")})
    cm = ctx.get("costo_marginal", pd.DataFrame())
    if isinstance(cm, pd.DataFrame) and not cm.empty and "Costo_Marginal_COP_kWh" in cm:
        v = pd.to_numeric(cm["Costo_Marginal_COP_kWh"], errors="coerce").dropna()
        if len(v):
            p99, med = float(np.quantile(v, 0.99)), float(np.median(v))
            filas.append({"Hallazgo": "Cola del costo marginal (p99 / mediana)",
                          "Valor": f"{p99:,.0f} / {med:,.0f} COP/kWh",
                          "Lectura": f"las horas de cola cuestan {p99 / max(med, 1):.1f}× la mediana: "
                                     "ahí se define la rentabilidad de flexible o interruptible"})
    emb = ctx.get("embalses", pd.DataFrame())
    if isinstance(emb, pd.DataFrame) and not emb.empty and "Volumen_Pct" in emb:
        v = pd.to_numeric(emb["Volumen_Pct"], errors="coerce").dropna()
        if len(v):
            filas.append({"Hallazgo": "Volumen útil (cierre vs apertura de la ventana)",
                          "Valor": f"{float(v.iloc[-1]):.1f} % ({float(v.iloc[-1]) - float(v.iloc[0]):+.1f} pp)",
                          "Lectura": ("tendencia a la baja: el mercado entrará en modo ahorro de agua"
                                      if v.iloc[-1] < v.iloc[0] else "los embalses están repuntando")})
    if not filas:
        return None
    t = pd.DataFrame(filas)
    ancho_col = [220, 150, 0]
    fig = go.Figure(go.Table(header=dict(values=list(t.columns), fill_color="#eef2f7",
                                         line=dict(color="white", width=1), font=dict(size=11.5, color="#222"),
                                         align="left", height=28),
                             cells=dict(values=[t["Hallazgo"], t["Valor"], t["Lectura"]],
                                        fill_color=[["#fbfcfe", "#ffffff"] * 8, ["#fbfcfe", "#ffffff"] * 8],
                                        align=["left", "left", "left"], height=30,
                                        line=dict(color="#e8e8e8", width=1), font=dict(size=10.5)),
                             columnwidth=ancho_col))
    fig.update_layout(height=90 + 32 * len(t), margin=dict(l=8, r=8, t=8, b=8),
                      template="plotly_white")
    return {"fig": fig, "leyenda": _leyenda(
        "Hallazgos v4 (celda 17 del notebook, versión legible): los 4-6 números que se defienden solos",
        "Se calculan sobre las tablas ya construidas (cruce_diario_v4, costo marginal horario, serie "
        "mensual ENSO-v4); no hay supuestos del autor. Si una base no existe en el modo actual, esa fila "
        "no aparece en vez de inventarse.",
        "Las dos filas que mueven dinero son la cola del costo marginal (p99 vs mediana) y la "
        "correlación ONI↔costo: la primera dice cuánto vale la flexibilidad, la segunda cuánto puedes "
        "anticipar.",
        "En El Niño, una correlación ONI↔costo ≥ +0.4 con p99/mediana > 2× es la señal para cerrar "
        "contratos a término ahora y no en octubre.",
        "cruce_diario_v4 + CostMargDesp + v4_mensual ⊕ serie local + ONI NOAA")}


FIGURES: dict[str, tuple] = {
    # etiqueta (clave) → (función, subpestaña, título)
    "balance":          (fig_balance_diario,        "resumen", "Balance diario generación vs demanda"),
    "perfil":           (fig_perfil_horario,        "resumen", "Perfil horario (24 h)"),
    "precio":           (fig_precio_diario,         "resumen", "Precio diario del mercado"),
    "embalses":         (fig_embalses_aportes,      "resumen", "Embalses y aportes"),
    "cen":              (fig_v3_01_cen_margen,      "resumen", "CEN y margen de reserva (v3)"),
    "capacidad":        (fig_v3_01b_capacidad_composicion,    "resumen", "Composición de la CEN por tecnología (v3)"),
    "margen_bandas":    (fig_v3_08_margen_reserva_bandas, "resumen", "Margen de reserva por bandas"),
    "v4_01":            (fig_v4_02_disponibilidad,  "resumen", "Indisponibilidad (v4)"),
    "tec_hora":         (fig_heatmap_tecnologia_hora, "generacion", "Matriz tecnología × hora"),
    "corr":             (fig_matriz_correlaciones,  "generacion", "Matriz de correlaciones"),
    "corr_pares":       (fig_v2_04_precio_pares,    "generacion", "Precio vs térmica / embalses / aportes"),
    "perfiles":         (fig_perfiles_por_tecnologia, "generacion", "Perfiles por tecnología"),
    "solares":          (fig_10_perfiles_solares,   "generacion", "Perfiles solares"),
    "fp_tec":           (fig_v3_02_fp_tecnologia,   "generacion", "Factor de planta por tecnología"),
    "fp_plantas":       (fig_v3_03_fp_plantas,      "generacion", "Factor de planta por planta"),
    "fp_dia":           (fig_v3_04b_heatmap_fp_diario,        "generacion", "Factor de planta diario × tecnología (v3 fig_v3_04)"),
    "zonas":            (fig_embalses_zonas,        "hidrologia", "Embalses por zona"),
    "aportes_hist":     (fig_08_aportes_historico,  "hidrologia", "Aportes vs media histórica (24 meses)"),
    "nino_oni":         (fig_enso_01_oni,           "nino", "ONI últimos 7 años (1950→ con el toggle)"),
    "nino_evo":         (fig_enso_02_evolutivo,     "nino", "Embalses/aportes/precio por fase"),
    "nino_scatter_apo": (lambda c: fig_enso_05_scatter(c, "Aportes_Pct"), "nino", "ONI vs aportes"),
    "nino_scatter_pre": (lambda c: fig_enso_05_scatter(c, "Precio_Ponderado_COP"), "nino", "ONI vs precio"),
    "nino_onda":        (fig_enso_06_ultima_onda,   "nino", "Niño1+2 vs Niño3.4 (últimos 4 años)"),
    "escasez":          (fig_v3_05_costo_vs_aportes, "costos", "Aportes vs precio"),
    "costo_dist":       (fig_v3_04_costo_distribucion, "costos", "Distribución del costo marginal"),
    "precio_saeb":      (fig_v2_05b_precio_horario_saeb,      "costos", "Precio por hora + spread pico-valle (SAEB)"),
    "heatmap_precio":   (fig_09_heatmap_precio_hora, "costos", "Heatmap precio × hora"),
    "emisiones":        (fig_v3_06_emisiones,       "costos", "Emisiones diarias"),
    "pareto":           (fig_v3_07_ranking_plantas, "costos", "Top plantas emisoras"),
    "v4_heat":          (fig_v4_03_heatmap_indisp, "v4", "Heatmap despacho térmico"),
    "v4_matriz":        (fig_v4_04_matriz_cruce,   "v4", "Matriz disponibilidad × precio"),
    "v4_enso":          (fig_v4_05_enso_economico, "v4", "El Niño en dinero (ventana + 5 años)"),
    # --- pestaña nueva A · perfiles × hora y matrices (notebook v2 c31-38 · v3 c21/24 · v4 c7/8)
    "mat_tec_hora":     (fig_v2_08_heatmap_tecno_hora,          "matrices", "Heatmap tecnología × hora (promedio diario)"),
    "mat_perfiles":     (fig_v2_08b_perfiles_tecnologia_hora,   "matrices", "Perfiles horarios por tecnología (pico anotado)"),
    "mat_precio":       (fig_v2_09_heatmap_precio_dia_hora,    "matrices", "Heatmap precio día × hora"),
    "mat_costo":        (fig_v4_02_costo_marginal,             "matrices", "Costo marginal: serie diaria + perfil horario"),
    "mat_costo_dh":     (fig_v4_03_heatmap_costo_dia_hora,     "matrices", "Heatmap costo marginal día × hora"),
    "mat_enso":         (fig_v3_09_dashboard_enso,             "matrices", "Panel ENSO (ONI · aportes · embalses · precio)"),
    "mat_fase":         (fig_v3_11_climatologia_fase,          "matrices", "Climatología por fase ENSO con la ventana actual ★"),
    # --- pestaña nueva B · CO₂ (v3 c13-16) y economía del ENSO (v4 c14-17)
    "co2_emis":         (fig_v3_05_emisiones_diarias,          "co2en", "Emisiones diarias por combustible + intensidad"),
    "co2_perfil":       (fig_v3_06_perfil_horario_emisiones,   "co2en", "Perfil horario de emisiones vs solar"),
    "co2_pareto":       (fig_v3_07_top_emisores_pareto,        "co2en", "Top emisoras y curva de Pareto"),
    "co2_corr":         (fig_v3_08_correlacion_extendida,      "co2en", "Correlación extendida (emisiones × contexto)"),
    "en_hallazgos":     (fig_v4_17_hallazgos_v4,               "co2en", "Hallazgos v4 en tabla legible (v4 c17)"),
}


# ==============================================================================
# 1z · MAPA Celda↔Figura y COBERTURA del notebook (verificación celda por celda)
# ==============================================================================
#: Convención: número de celda = **índice absoluto dentro de `cells` del JSON del notebook,
#: 0-based, contando markdown y código** (el mismo de `analysis/cells.txt` y de
#: `python tools/verificar_celdas.py`). El `In [n]` de Jupyter no coincide: cuenta solo código.
#: Regenerar los tres literales:  `python tools/verificar_celdas.py --literal`
#: Comprobar coherencia (sale 1 si algo quedó sin espejo):  `python tools/verificar_celdas.py`
COBERTURA_NB: dict[str, tuple[str, tuple[tuple[int, int], ...]]] = {
    "figura": ("la celda construye una figura que la app muestra", ((70, 94), (110, 114), (129, 129), (131, 131), (135, 135), (137, 137), (139, 139), (141, 141), (143, 143), (145, 145), (147, 147), (149, 149), (155, 155), (157, 157), (159, 159), (161, 161), (163, 163), (167, 167), (169, 169), (171, 171), (176, 176), (178, 178), (180, 180), (182, 182), (184, 184), (186, 186), (188, 188), (190, 190), (195, 195), (197, 197), (199, 199), (201, 201), (203, 203), (205, 205), (207, 207))),   # 63 celdas
    "cálculo portado": ("cálculo del notebook reproducido en app.py (función indicada)", ((2, 2), (4, 5), (7, 10), (12, 17), (19, 19), (21, 23), (25, 27), (30, 31), (33, 33), (35, 38), (40, 40), (43, 43), (45, 45), (48, 48), (50, 69), (95, 99), (101, 106), (109, 109), (115, 116), (121, 121), (123, 123), (125, 125), (127, 127), (133, 133), (165, 165), (209, 209))),   # 72 celdas
    "salida en notebook": ("print/.head()/display → caption y tablas de la app", ((100, 100), (107, 108))),   # 3 celdas
    "config/imports": ("imports y %pip → requirements.txt y cabecera de app.py", ((3, 3),)),   # 1 celdas
    "documentación": ("markdown: secciones, portadas y notas del cuaderno", ((0, 1), (6, 6), (11, 11), (18, 18), (20, 20), (24, 24), (28, 29), (32, 32), (34, 34), (39, 39), (41, 42), (44, 44), (46, 47), (49, 49), (117, 120), (122, 122), (124, 124), (126, 126), (128, 128), (130, 130), (132, 132), (134, 134), (136, 136), (138, 138), (140, 140), (142, 142), (144, 144), (146, 146), (148, 148), (150, 154), (156, 156), (158, 158), (160, 160), (162, 162), (164, 164), (166, 166), (168, 168), (170, 170), (172, 175), (177, 177), (179, 179), (181, 181), (183, 183), (185, 185), (187, 187), (189, 189), (191, 194), (196, 196), (198, 198), (200, 200), (202, 202), (204, 204), (206, 206), (208, 208), (210, 211))),   # 73 celdas
}

CELDAS_NB: dict[str, tuple[int, int]] = {
    'aportes_hist': (88, 90),
    'balance': (70, 71),
    'capacidad': (131, 131),
    'cen': (129, 129),
    'co2_corr': (149, 149),
    'co2_emis': (143, 143),
    'co2_pareto': (147, 147),
    'co2_perfil': (145, 145),
    'corr': (81, 83),
    'corr_pares': (76, 80),
    'costo_dist': (186, 186),
    'embalses': (86, 89),
    'emisiones': (141, 143),
    'en_hallazgos': (207, 207),
    'escasez': (76, 77),
    'fp_dia': (139, 139),
    'fp_plantas': (137, 137),
    'fp_tec': (135, 135),
    'heatmap_precio': (110, 111),
    'margen_bandas': (129, 129),
    'mat_costo': (186, 186),
    'mat_costo_dh': (188, 188),
    'mat_enso': (161, 161),
    'mat_fase': (167, 205),
    'mat_perfiles': (93, 94),
    'mat_precio': (110, 111),
    'mat_tec_hora': (91, 92),
    'nino_evo': (159, 161),
    'nino_onda': (155, 155),
    'nino_oni': (157, 157),
    'nino_scatter_apo': (163, 163),
    'nino_scatter_pre': (163, 163),
    'pareto': (147, 147),
    'perfil': (72, 73),
    'perfiles': (93, 94),
    'precio': (74, 75),
    'precio_saeb': (84, 85),
    'solares': (112, 114),
    'tec_hora': (91, 92),
    'v4_01': (182, 184),
    'v4_enso': (195, 199),
    'v4_heat': (143, 145),
    'v4_matriz': (180, 190),
    'zonas': (86, 87),
}

CALC_APP_NB: dict[int, str] = {
    2: "requirements.txt / pip install pydataxm",
    4: "cabecera de imports de app.py",
    5: "cabecera de imports de app.py",
    7: "obtener_generacion → descargar_metrica",
    8: "descargar_ventana",
    9: "descargar_ventana",
    10: "descargar_ventana",
    12: "_detectar_base_dir",
    13: "items_a_dataframe",
    14: "preparar_dim_plantas",
    15: "preparar_dim_plantas",
    16: "_encontrar_catalogo_mas_reciente → buscar_cache, cargar_catalogos → buscar_cache",
    17: "preparar_dim_plantas",
    19: "actualizar_catalogos_maestros → preparar_dim_plantas",
    21: "transformar_generacion → transformar_generacion, preparar_dim_plantas → preparar_dim_plantas",
    22: "transformar_generacion",
    23: "preparar_dim_plantas",
    25: "verificar_y_corregir_integridad → verificar_y_corregir_integridad",
    26: "preparar_dim_plantas",
    27: "verificar_y_corregir_integridad",
    30: "enriquecer_generacion",
    31: "enriquecer_generacion",
    33: "perfil_tecnologia_hora",
    35: "enriquecer_generacion",
    36: "ctx_agentes_lookup",
    37: "ctx_agentes_lookup",
    38: "ctx_agentes_lookup",
    40: "enriquecer_generacion",
    43: "enriquecer_generacion",
    45: "enriquecer_generacion",
    48: "preparar_dim_plantas",
    50: "comparar_catalogos → comparar_catalogos_historicos, comparar_todos_los_catalogos → comparar_catalogos_historicos",
    51: "cabecera de app.py",
    52: "METRICAS_V2 / constantes de app.py",
    53: "detectar_base_dir → _detectar_base_dir",
    54: "clasificar_fechas → rango_fechas, _configuracion_endpoint → post_xm, descargar_metrica → descargar_metrica",
    55: "mode_demo y MODO",
    56: "METRICAS_V2",
    57: "cargar_csv_mas_reciente → buscar_cache, rango_fechas_raw → rango_fechas, filtrar_raw_por_periodo → filtrar_por_periodo",
    58: "guardar_cache",
    59: "columnas_horarias → columnas_horarias, agregar_timestamp → agregar_timestamp, wide_to_long → wide_to_long",
    60: "procesar_todas_las_metricas",
    61: "validar_tablas_analiticas → validar_tablas_analiticas",
    62: "render_datos (bloque 3)",
    63: "_detectar_base_dir",
    64: "preparar_dim_plantas → preparar_dim_plantas",
    65: "render_datos (linaje)",
    66: "render_datos (linaje)",
    67: "sistema_hora_a_dia",
    68: "sistema_hora_a_dia",
    69: "to_date → agregar_timestamp",
    95: "_localizar_script_operativo → cargar_mapa_operativo, _cargar_modulo_operativo → cargar_mapa_operativo",
    96: "enriquecer_generacion_operativa → gen_con_ambito",
    97: "resumir_cobertura_operativa → niveles_disponibles",
    98: "_slug_operativo → _slug_operativo, filtrar_generacion_operativa → filtrar_ambito, graficar_resumen_areas → _fig_scope_perfil",
    99: "graficar_heatmap_operativo → _fig_scope_perfil, graficar_perfiles_operativos → _fig_scope_perfil",
    101: "crear_explorador_operativo → explorar_rio_zona, actualizar_ambitos → _selector_ambito, actualizar_figura → _fig_scope_perfil",
    102: "_localizar_script_catalogo → cargar_mapa_operativo, _cargar_modulo_catalogo → cargar_mapa_operativo",
    103: "auditar_y_exportar_cobertura → niveles_disponibles",
    104: "enriquecer_generacion_geografica → gen_con_ambito",
    105: "filtrar_generacion_geografica → filtrar_ambito, graficar_resumen_regiones → _fig_scope_perfil",
    106: "graficar_heatmap_geografico → _fig_scope_perfil, graficar_perfiles_geograficos → _fig_scope_perfil",
    109: "crear_explorador_geografico → explorar_rio_zona, actualizar_ambitos → _selector_ambito, actualizar_figura → _fig_scope_perfil",
    115: "fig_10_perfiles_solares",
    116: "construir_hallazgos → construir_hallazgos, agregar → construir_hallazgos",
    121: "METRICAS_V3 / constante",
    123: "_sondar_metrica → _sondar_metrica, ventana_efectiva → ventana_efectiva, _silenciar_descarga → sondea_metrica",
    125: "daily_to_long_recurso → daily_to_long_recurso, wide_to_long_recurso_combustible → wide_to_long_combustible",
    127: "_normalizar_tecnologia → normalizar_tecnologia",
    133: "factores_planta",
    165: "tabla_impacto_enso",
    209: "render_datos (descargables)",
}


CELDAS_ETAPA: dict[str, tuple[int, int, str]] = {
    "V1": (7, 20, "§1 Extracción y §2 catálogos: `obtener_generacion`, `cargar_catalogos`, "
                  "`actualizar_catalogos_maestros`"),
    "V2": (21, 119, "§3 ETL y §3.1 integridad, §4 EDA, §5 evolución, §6 cierre y anexos A/B"),
    "V3": (120, 174, "§7 Capacidad/emisiones (fig_v3_01…11) y §8 ENSO (serie larga, ONI, fases)"),
    "V4": (175, 212, "§10 Indisponibilidad/margen/MCOP y §11 ENSO económico (mensual, Δ% por episodio)"),
    "OK": (210, 212, "§9/§12 cierres v3 y v4 (export de tablas → botones de descarga)"),
}


def celdas_texto(clave: str | None) -> str:
    """'celda 91' o 'celdas 112-114' para la clave de figura dada ('' si no hay ancla)."""
    if not clave or clave not in CELDAS_NB:
        return ""
    a, b = CELDAS_NB[clave]
    return f"celda {a}" if a == b else f"celdas {a}-{b}"


def celdas_de_etapa(etapa: str | None) -> str:
    """Rango de celdas del notebook que corresponde a la etapa de carga (V1..V4/OK)."""
    if not etapa or etapa not in CELDAS_ETAPA:
        return ""
    a, b, _q = CELDAS_ETAPA[etapa]
    return f"celdas {a}-{b}"


def version_celda(celda: int | None) -> str:
    """Capa del notebook a la que pertenece una celda absoluta ('v1v2' / 'v3' / 'v4')."""
    if celda is None:
        return ""
    if celda <= 119:
        return "v1v2"
    if celda <= 174:
        return "v3"
    return "v4"


def sello_figura(clave: str | None) -> str:
    """' · v3 · celda 143' para etiquetas y bitácora ('' si la figura no tiene ancla)."""
    txt = celdas_texto(clave)
    if not txt:
        return ""
    return f" · {version_celda(CELDAS_NB[clave][0])} · notebook {txt}"


def version_de_etapa(etapa: str | None) -> str:
    return {"V1": "v1", "V2": "v2", "V3": "v3", "V4": "v4"}.get(str(etapa), "v2")


def tabla_cobertura_nb() -> pd.DataFrame:
    """Expande `COBERTURA_NB` + `CALC_APP_NB` + `CELDAS_NB` en una fila por celda (las 212)."""
    filas: dict[int, dict[str, Any]] = {}
    for estado, (_desc, intervalos_) in COBERTURA_NB.items():
        for a, b in intervalos_:
            for i in range(a, b + 1):
                filas[i] = {"celda": i, "tipo": ("markdown" if estado == "documentación" else "código"),
                            "estado": estado, "en la app": "", "figura(s)": ""}
    for i, dond in CALC_APP_NB.items():
        if i in filas:
            filas[i]["en la app"] = dond
    for clave, (a, b) in CELDAS_NB.items():
        for i in range(a, b + 1):
            if i in filas and filas[i]["estado"] == "figura":
                filas[i]["figura(s)"] = (filas[i]["figura(s)"] + ", " + clave).strip(", ")
                filas[i]["en la app"] = f"FIGURES[{clave!r}]"
    return pd.DataFrame([filas[i] for i in sorted(filas)])


# ==============================================================================
# 8 · APLICACIÓN STREAMLIT
# ==============================================================================
TITULOS_TABS = [
    ("🎯 Resumen ejecutivo", "resumen"),
    ("⚡ Generación", "generacion"),
    ("💧 Hidrología", "hidrologia"),
    ("🌊 El Niño", "nino"),
    ("💰 Costos y emisiones", "costos"),
    ("🛠️ Disponibilidad (v4)", "v4"),
    ("🕐 Perfiles × hora", "matrices"),
    ("🔥 CO₂ y economía ENSO", "co2en"),
    ("📚 Datos y bitácora", "datos"),
]

AYUDA_CONFIG = """
- **Modo de datos.** `Auto` usa la caché disponible en `data/raw` y consulta la API de XM
  solamente cuando hace falta. `Solo caché` funciona sin internet (demo o API caída);
  `Forzar descarga API` re-descarga todo; `Solo referencia` toma lo versionado en
  `data/reference` y arranca en 0 s.
- **Ventana.** El análisis utiliza el último mes cerrado y puede extenderse (14-180 días)
  para observar la evolución. Cada métrica se ajusta sola al rezago de publicación: el
  detalle está en 📚 *Datos y bitácora*.
- **Métricas pesadas.** Actívalas únicamente cuando sean necesarias: `Gene_Recurso`,
  `CapEfecNeta`, `EmisionesCO2`, `ConsCombustibleMBTU`, `DispoCome` y `DemaMaxPot` traen
  miles de filas por día y ensanchan `data/raw`.
- **Sin selectores de tecnología / agente / tipo de recurso.** Se retiraron de esta barra:
  siempre estaban en *todas* y solo generaban la falsa impresión de que las cifras estaban
  segmentadas. El filtrado fino quedó donde tiene sentido: **⚡ Generación → Explorador de planta**
  y **Explorador de recursos y cuencas** (nivel + ámbito). La demanda y el precio del sistema **no**
  se filtran en ninguna parte: son agregados del CNO.
- **🩹 Incluir días provisionales de XM** (apagado por defecto). XM cierra el día *D* en *D+1/D+2* y
  las primeras entregas traen una fracción del día; la app lo detecta comparando el total de cada feed
  volumétrico contra la mediana de sus propios días y **excluye** esos días de todos los agregados para
  que el balance no se infle. Encenderlo sirve solo para inspeccionar el crudo (y aparece un recuadro
  rojo de advertencia). La auditoría se ve en 📚 *Datos y bitácora → Auditoría de completitud*.

**Qué se está cargando en cada etapa** (lo dice la tarjeta de progreso mientras corre):

Cada línea del progreso trae, entre corchetes, la **celda del notebook** que se está ejecutando
(`[nb celdas 7-20]`), con el índice absoluto de celda en `01_ETL_exploracion_v1.json` (0-based,
contando markdown y código; el `In [n]` de Jupyter no coincide porque solo numera las de código):

- **V1** · celdas **7-20** — 14-19 consultas en paralelo → *API REST de XM (JSON)* y, si ya existe,
  el *CSV local* de `data/raw` (`obtener_generacion`, `cargar_catalogos`, `actualizar_catalogos_maestros`).
- **V2** · celdas **21-119** — ETL `wide→long` (c59-60), validación de tablas (c61), unidades, 24 h por
  día, duplicados y NaN → *memoria (pandas)*; aquí entra también la auditoría de días provisionales.
- **V3** · celdas **120-174** — cruce con `dim_plantas`, resúmenes diarios, CEN/margen, factor de planta,
  emisiones y ENSO (c155-159) → *CSV locales* de `ListadoRecursos` / `ListadoAgentes` / `ListadoRios`.
- **V4** · celdas **175-212** — indisponibilidad, margen, costo marginal, serie mensual ENSO-económica
  (c195-199) e impacto por episodio (c203) → *CSV público de NOAA/CPC* + semillas de `data/reference`
  + API de XM.
- **Figuras** · no bajan nada: se dibujan sobre el `ctx`, quedan en caché (6 h) y su encabezado dice
  `· v3 · notebook celda 143`, así puedes abrir el cuaderno en esa celda y comparar.

No hay base de datos SQL ni bucles abiertos: solo API REST con tiempo de espera de 180 s,
4 reintentos con pausa y caché en disco. El Niño toca casi todo lo que se pinta aquí
(aportes, embalses, CEN hidráulica, térmica de respaldo, precio y emisiones), y cada
gráfico tiene una leyenda que dice qué decisión permite tomar.
"""

def _cache_key(dias: int, opciones: dict[str, bool], modo: str, incluir_provisionales: bool = False) -> str:
    return (f"{_hoy():%Y%m%d}|{dias}|"
            + ",".join(f"{k}={int(v)}" for k, v in sorted(opciones.items()))
            + f"|{modo}|prov={'1' if incluir_provisionales else '0'}")


@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=6)
def obtener_contexto_cached(_key: str, dias: int, opciones_json: str, modo: str,
                            incluir_provisionales: bool = False) -> dict[str, Any]:
    """Wrapper con caché de Streamlit sobre `construir_contexto`.

    `_key` no se usa dentro: solo fuerza una entrada distinta por combinación de parámetros.
    """
    opciones = json.loads(opciones_json)
    ctx = construir_contexto(dias, opciones, modo, incluir_provisionales=incluir_provisionales)
    # los DataFrames viajan igual; st.cache_data los serializa (pickle) para la sesión
    return ctx


def sidebar_controles() -> tuple[int, dict[str, bool], str]:
    st.sidebar.title("⚙️ Configuración")
    modo = st.sidebar.radio(
        "Modo de datos", ["auto", "cache", "api", "offline"], index=0,
        format_func=lambda x: {"auto": "🔄 Auto (caché + API)", "cache": "💾 Solo caché (sin red)",
                               "api": "🌐 Forzar descarga API", "offline": "📦 Solo referencia (demo)"}[x],
        help="Auto reutiliza los CSV de data/raw y baja lo que falte; Forzar ignora la caché; "
             "Referencia usa únicamente los archivos versionados de data/reference (arranca en 0 s).")
    dias = st.sidebar.slider("Días de la ventana (el notebook usa 30 = último mes cerrado)", 14, 180,
                            VENTANA_POR_DEFECTO + 1, step=1,
                            help="Con >31 días la app parte cada petición en bloques de 31 (límite de la API).")
    st.sidebar.markdown("**Siempre activas (1 petición por métrica)**")
    opciones: dict[str, bool] = {
        "Gene_Sistema": True, "DemaReal_Sistema": True, "PrecBolsNaci_Sistema": True,
        "PPPrecBolsNaci_Sistema": True, "PorcVoluUtilDiar_Sistema": True, "PorcApor_Sistema": True,
        "AporEner_Sistema": True, "PrecEsca_Sistema": True, "CostMargDesp_Sistema": True,
        "Gene_Recurso": st.sidebar.toggle("Detalle por planta (`Gene_Recurso`)", value=True,
                                          help="Mismo feed que Gene_Sistema: apágalo solo si quieres la "
                                               "carga mínima posible."),
        "DemaMaxPot_Sistema": st.sidebar.toggle("Demanda máxima programada (`DemaMaxPot`)",
                                                value=dias <= 60,
                                                help="XM la publica con semanas de rezago; la app retrocede "
                                                     "la ventana hasta encontrarla."),
        "CapEfecNeta_Recurso": st.sidebar.toggle("CEN por recurso (`CapEfecNeta`)", value=dias <= 45,
                                                 help="≈2 000 recursos/día. Necesaria para CEN, margen de "
                                                      "reserva y factor de planta."),
    }
    st.sidebar.markdown("**Pesadas (enciéndelas bajo demanda)**")
    opciones["EmisionesCO2_RecursoComb"] = st.sidebar.toggle("Emisiones CO₂ (`EmisionesCO2`)", value=False,
                                                            help="Planta × combustible × 24 h: tarda y "
                                                                 "ocupa muchos MB en data/raw.")
    opciones["ConsCombustibleMBTU_Recurso"] = st.sidebar.toggle("Consumo de combustible (`ConsCombustibleMBTU`)",
                                                              value=False)
    opciones["EmisionesCO2Eq_Recurso"] = st.sidebar.toggle("CO₂ equivalente (`EmisionesCO2Eq`)", value=False)
    opciones["factorEmisionCO2e_Sistema"] = st.sidebar.toggle("Factor de emisión (`factorEmisionCO2e`)",
                                                            value=False)
    opciones["DispoCome_Recurso"] = st.sidebar.toggle("Disponibilidad comercial (`DispoCome`)", value=False,
                                                     help="La más pesada del catálogo (todas las plantas × 24 h, "
                                                          "meses de historia). Solo si necesitas la "
                                                          "indisponibilidad exacta en lugar del proxy.")
    st.sidebar.caption("Catálogos maestros (`ListadoRecursos`, `ListadoAgentes`, `ListadoRios`) se "
                       "consultan siempre: miden el tamaño del mercado y no pesan.")
    st.sidebar.markdown("---")
    c1, c2 = st.sidebar.columns(2)
    if c1.button("♻️ Recargar", use_container_width=True,
                 help="Descarta lo cacheado en memoria y vuelve a leer data/raw o la API."):
        st.cache_data.clear()
        st.rerun()
    if c2.button("🧹 Limpiar caché", use_container_width=True,
                 help="Borra los CSV de data/raw (los de data/reference NO se tocan)."):
        borradas = 0
        for f in RAW_DIR.glob("*.csv"):
            try:
                f.unlink()
                borradas += 1
            except OSError:
                pass
        st.cache_data.clear()
        bitacora(f"Caché limpia: {borradas} archivo(s) de data/raw eliminados")
        st.rerun()
    with st.sidebar.expander("Cómo leer esta barra lateral", expanded=False):
        st.markdown(AYUDA_CONFIG)
    return dias, opciones, modo


def banner_el_nino(ctx: dict) -> None:
    estado = resumen_evento_actual(ctx["nino"])
    if not estado or not estado.get("es_el_nino"):
        st.warning(
            "🌡️ **Fase ENSO actual: sin evidencia de El Niño en los datos cargados.** Si cargaste "
            "solo referencia, conecta a la API (modo *Auto*) para traer el ONI fresco de NOAA.")
        return
    mes_fmt = _mes_es(estado["mes_ultimo"])
    n12 = estado.get("nino1_2", float("nan"))
    con = (f"Niño1+2 (costa) **{n12:+.2f} °C** en el último mes publicado"
           if np.isfinite(n12) else "Niño1+2 sin serie mensual")
    st.markdown(
        f"""<div style="border:1px solid {ROJO};border-left:8px solid {ROJO};
        background:linear-gradient(90deg, #fff1f0 0%, #fff8f6 60%, #ffffff 100%);
        border-radius:10px;padding:16px 18px;margin:6px 0 14px 0">
        <div style="font-size:1.05rem;font-weight:700;color:{ROJO}">
        ⚠️ EL NIÑO ESTÁ ACTIVO E INTENSIFICÁNDOSE — AGOSTO DE 2026</div>
        <div style="color:#333;margin-top:6px">
        <b>Lo que dicen los datos del tablero:</b> el <b>índice Niño-3.4 suavizado a 3 meses (ONI)</b>
        cruzó el umbral de +0,5 °C de forma sostenida en la estación <b>{estado['inicio_oficial']}</b> y llega a
        <b>{_coma(estado['oni_ultimo'], 2)} °C</b> en {mes_fmt} ({estado['meses_activos']} mes(es) consecutivos
        en fase El Niño; fuerza estimada:
        <b>{estado['fuerza']}</b>). {con} — la zona costera, que es la que gobierna la lluvia de Colombia,
        está más caliente que el Pacífico central: escenario de déficit hídrico severo.<br>
        <b>Lo que dicen las agencias:</b> NOAA/CPC emitió <i>El Niño Advisory</i> el <b>13 de agosto de 2026</b>
        (probabilidad &gt; 90 % de un evento <i>very strong</i> en OND 2026-27). La cifra de referencia del
        boletín es el <b>índice Niño-3.4 de julio de 2026: +1,4 °C</b> (anomalía mensual del Niño1+2 de ese
        mismo mes: +2,9 °C) e IRI (19-ago-2026) reporta Niño3.4 semanal de +2,7 °C centrado el 12-ago y
        100 % de probabilidad de El Niño entre ago-2026 y feb-2027. NOAA aún no publica el ONI de la
        estación JAS 2026 (sale en septiembre): por eso <b>agosto aparece sin ONI oficial</b> en las series
        y el tablero lo marca explícitamente en lugar de inventarlo.</div>
        <div style="margin-top:8px;font-size:.86rem;color:#555">
        <b>Qué hacer con esto:</b> revisar las pestañas 💧 Hidrología (aportes/embalses) y 💰 Costos
        (precio y emisiones) — las leyendas de cada figura indican la decisión asociada.
        </div></div>""", unsafe_allow_html=True)


def filtros_globales(ctx: dict) -> dict[str, Any]:
    """Diccionario de filtros globales: **los selectores se retiraron a pedido del autor.**

    Tecnología / Agente / Tipo de recurso siempre venían en "todas", así que solo generaban
    confusión (y la falsa impresión de que las cifras estaban segmentadas). Se conserva la
    estructura `{"tec","agente","rectype"}` vacía = sin filtro, porque `aplicar_filtros` y las
    pestañas la consumen; el filtrado fino sigue donde sí tiene sentido: el **explorador de
    planta** y el **explorador de ámbito operativo/geográfico**.
    """
    f: dict[str, Any] = {"tec": [], "agente": [], "rectype": []}
    ag = ctx.get("catalogo_agentes", pd.DataFrame())
    if "Values_Code" in ag and "Values_Name" in ag:
        pares = (ag[["Values_Code", "Values_Name"]].dropna().drop_duplicates("Values_Code")
                 .astype(str))
        _AGENTES_LOOKUP.clear()
        _AGENTES_LOOKUP.update(dict(zip(pares["Values_Code"], pares["Values_Name"])))
        ag_all = sorted({f"{c} — {n[:28]}" for c, n in _AGENTES_LOOKUP.items()})
    return f


_AGENTES_LOOKUP: dict[str, str] = {}


def ctx_agentes_lookup() -> dict[str, str]:
    """Código de agente → nombre (se rellena al construir el contexto)."""
    return _AGENTES_LOOKUP


def aplicar_filtros(df: pd.DataFrame, filtros: dict[str, Any], dim: pd.DataFrame) -> pd.DataFrame:
    """Filtro por tecnología / agente / tipo de recurso sobre tablas que tengan `Codigo_Planta`."""
    if df is None or df.empty or "Codigo_Planta" not in df.columns:
        return df if df is not None else pd.DataFrame()
    if not any(filtros.get(k) for k in ("tec", "agente", "rectype")) or dim is None or dim.empty:
        return df
    d = dim.drop_duplicates(subset=["Codigo_Planta"])
    if filtros.get("tec") and "Tecnologia" in d:
        d = d[d["Tecnologia"].isin(filtros["tec"])]
    if filtros.get("rectype") and "Tipo_Recurso" in d:
        d = d[d["Tipo_Recurso"].isin(filtros["rectype"])]
    if filtros.get("agente"):
        # el multiselect muestra "CÓDIGO — Nombre"; dim_plantas guarda el código del agente
        ag = ctx_agentes_lookup()
        codigos = {str(a).split(" — ")[0].strip() for a in filtros["agente"]}
        codes_por_agente = {c for c, n in ag.items() if n in set(filtros["agente"]) or c in codigos}
        if "Codigo_Agente" in d:
            if codes_por_agente:
                d = d[d["Codigo_Agente"].astype(str).isin(codes_por_agente)]
            else:
                d = d[d["Codigo_Agente"].astype(str).isin(codigos)]
    codes = set(d["Codigo_Planta"].astype(str))
    return df[df["Codigo_Planta"].astype(str).isin(codes)] if codes else df


def render_resultado(res: dict | None, titulo: str, *, msg_extra: str = "",
                     clave: str = "") -> bool:
    """Pinta `{"fig","leyenda"}` y devuelve True si hubo figura (patrón de las pestañas nuevas)."""
    if not res or res.get("fig") is None:
        extra = f" {msg_extra}" if msg_extra else ""
        st.info(f"Sin datos suficientes para *{titulo}* en la ventana/modo actual.{extra} "
                "Puedes activar métricas pesadas en la barra lateral, ampliar la ventana o pasar "
                "al modo *Auto*.")
        return False
    st.plotly_chart(res["fig"], use_container_width=True, config={"displaylogo": False},
                    key=_clave_fig(clave or titulo))
    if res.get("leyenda"):
        st.caption(res["leyenda"])
    return True


def render_figuras(ctx: dict, tab_key: str, filtros: dict[str, Any]) -> None:
    claves = [k for k, (_f, t, _ti) in FIGURES.items() if t == tab_key]
    if not claves:
        return
    for i, clave in enumerate(claves):
        fn, _tab, titulo = FIGURES[clave]
        sello = sello_figura(clave)
        with st.expander(f"📊 {titulo}{sello}", expanded=(i < 3)):
            try:
                res = figura_cacheada(f"{tab_key}:{clave}", fn, ctx)
            except Exception as exc:                              # noqa: BLE001
                st.error(f"No se pudo construir *{titulo}*: `{type(exc).__name__}: {str(exc)[:200]}`")
                bitacora(f"figura {titulo}: {exc}", "warn")
                continue
            if not res or res.get("fig") is None:
                st.info(f"Sin datos suficientes para *{titulo}* en la ventana/modo actual. "
                        f"Prueba activar métricas pesadas en la barra lateral o usar el modo *Auto*.")
                res = res or {}
            if res.get("fig") is not None:
                st.plotly_chart(res["fig"], use_container_width=True,
                                config={"displaylogo": False}, key=_clave_fig(titulo))
            if res.get("leyenda"):
                st.caption(res["leyenda"])
            if sello:
                _fn = getattr(FIGURES[clave][0], "__name__", "lambda (figura compuesta)")
                st.caption(f"▸ **{sello.lstrip(' ·').capitalize()}** del notebook. Acá se reproduce en "
                           f"`app.py::{_fn}()`; el original (v1-v4 completo, celda por celda) está en "
                           f"[github.com/srriverar/sin-el-nino-dashboard](https://github.com/srriverar/"
                           f"sin-el-nino-dashboard).")


def render_datos(ctx: dict) -> None:
    st.subheader("1 · Linaje de la extracción (qué se pidió, qué se obtuvo)")
    lin = ctx["linaje"].copy()
    for c in ("métrica", "filas", "origen"):
        if c in lin:
            lin = lin.rename(columns={c: c.replace("é", "e")})
    st.dataframe(lin, use_container_width=True, hide_index=True)
    st.caption("Si una métrica aparece con 0 filas: normalmente es rezago de publicación "
               "(DemaMaxPot: 2-6 semanas; CapEfecNeta/EmisionesCO2: D-1/D-2) o que la desactivaste "
               "en la barra lateral.")
    st.subheader("2 · Auditoría de completitud (días que XM aún no cierra)")
    prov = ctx.get("dias_provisionales", pd.DataFrame())
    if isinstance(prov, pd.DataFrame) and not prov.empty:
        st.dataframe(prov, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Descargar día_a_día.csv (auditoría)", prov.to_csv(index=False).encode(),
                           "dia_a_dia_auditoria.csv", "text/csv", key="dl-auditoria")
        st.caption(f"Regla: para cada feed volumétrico el total del día se compara con la mediana de "
                   f"sus propios días (excluyendo los 4 últimos). Bajo {UMBRAL_DIA_PRELIMINAR:.0%} de esa "
                   f"mediana y siendo uno de los últimos días ⇒ preliminar. Umbral configurable con "
                   f"`APP_MANUEL_UMBRAL_DIA`; feeds evaluados: {', '.join(FEEDS_SENSIBLES)}. Tratamiento "
                   f"actual: **{'incluidos (aviso rojo activo en Resumen)' if ctx.get('incluir_provisionales') else 'excluidos de todos los agregados'}**. "
                   f"Último día con dato cerrado: **{ctx.get('fin_efectiva', ctx['fin'])}** "
                   f"(la ventana pedía hasta {ctx['fin']}).")
    else:
        st.caption(f"Sin días preliminares en esta ventana: todos los días de los feeds volumétricos "
                   f"están dentro de {UMBRAL_DIA_PRELIMINAR:.0%} de su mediana y el dato cerrado llega "
                   f"hasta {ctx.get('fin_efectiva', ctx['fin'])} (hoy "
                   f"{pd.Timestamp.now():%Y-%m-%d}); el rezago de publicación de XM es de 1-2 días para "
                   f"el mercado y de 2-6 semanas para `DemaMaxPot`.")
    st.subheader("3 · Validación de las tablas analíticas (celda 61 del notebook)")
    cal = ctx.get("calidad", pd.DataFrame())
    if isinstance(cal, pd.DataFrame) and not cal.empty:
        st.dataframe(cal, use_container_width=True, hide_index=True)
        st.caption("Reglas del notebook, aplicadas tal cual: la columna de valor no puede ser negativa "
                   "(ni pasar de 100 % en embalses/aportes), no debe tener nulos y el grano "
                   "planta × fecha × hora no puede repetirse. `horas_vistas = 24` es la señal de que el "
                   "día está cerrado; si un día aparece con menos horas, la app lo marca en la auditoría "
                   "de completitud de arriba. **No se oculta ninguna observación**: se reportan los "
                   "contadores y se decide con eso.")
    else:
        st.caption("Sin tablas que validar en este modo (no llegó datos de la API ni caché).")
    st.subheader("4 · Tablas analíticas (descargables)")
    nombres_tablas = [
        ("resumen_diario_v2", "resumen", "Resumen diario con balance, precio, embalses, aportes y escasez"),
        ("sistema_horario_v2", "sistema", "Sistema horario (demanda + costo marginal + embalses + generación por tecnología)"),
        ("generacion_enriquecida_v2", "gen_enr", "Generación por planta × hora con dim_plantas aplicada"),
        ("dim_plantas", "dim_plantas", "Catálogo de plantas (ListadoRecursos) normalizado"),
        ("embalses_diario", "embalses", "% de volumen útil diario (nacional)"),
        ("aportes_diario", "aportes", "Aportes diarios en mm³ y mm equivalentes"),
        ("escasez_diaria", "escasez", "Precio de escasez diario"),
        ("cen_diario_v3", "cen_diario", "CEN por tecnología y margen de reserva"),
        ("cen_por_recurso_v3", "cen_recurso", "CEN diario por planta"),
        ("factores_planta_v3", "fp", "Factor de planta mensual por planta"),
        ("emisiones_diarias_v3", "emisiones_dia", "tCO₂ e intensidad diarios"),
        ("emisiones_horarias_v3", "emisiones", "tCO₂ por planta × combustible × hora"),
        ("indisponibilidad_diaria_v4", "indisp", "Indisponibilidad y reserva operativa (v4)"),
        ("cruce_diario_v4", "cruce_v4", "Cruce disponibilidad × precio × demanda (v4)"),
        ("nino_mensual_completo", "nino", "Serie mensual 2015→ con ONI, fase, rezagos y Niño1+2"),
        ("eventos_enso", "nino_eventos", "Eventos El Niño / La Niña detectados (≥5 meses)"),
        ("tabla_impacto_enso", "impacto", "Impacto medio por fase y correlación con ONI"),
        ("v4_mensual", "v4_serie", "Serie mensual de demanda, DemaMax, CEN y costo marginal (v4)"),
        ("correlaciones_diarias", "correlaciones", "Matriz de correlaciones de la ventana"),
    ]
    for nombre_archivo, clave, desc in nombres_tablas:
        df = ctx.get(clave, pd.DataFrame())
        if clave == "nino_eventos":
            df = ctx.get("nino_eventos", pd.DataFrame())
        if isinstance(df, pd.DataFrame) and not df.empty:
            c1, c2 = st.columns([2.4, 1])
            with c1:
                st.markdown(f"**`{nombre_archivo}.csv`** — {desc}  ·  {df.shape[0]:,}×{df.shape[1]}")
                st.dataframe(df.head(250), use_container_width=True, hide_index=True)
            with c2:
                st.download_button("⬇️ CSV", data=df.to_csv(index=False).encode("utf-8-sig"),
                                   file_name=f"{nombre_archivo}.csv", mime="text/csv",
                                   use_container_width=True, key=f"dl_{nombre_archivo}")
        else:
            st.caption(f"`{nombre_archivo}.csv` — vacío en esta ventana/modo ({desc}).")
    comparar_catalogos_historicos(ctx)
    st.subheader("5 · Rendimiento de la carga (medido, no prometido)")
    seg = ctx.get("_carga_seg")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Última carga", f"{seg:,.1f} s" if isinstance(seg, (int, float)) else "—",
              ("hilo aparte (UI libre)" if ctx.get("_carga_hilo") else "en serie (bare/pruebas)"))
    c2.metric("Hitos V1→V4", int(ctx.get("_carga_hits") or 0), "los que ve la tarjeta de progreso")
    c3.metric("Figuras cacheadas", len(_FIG_CACHE), "reutilizadas en el próximo rerun")
    c4.metric("Entradas del caché", len(_FIG_CACHE) + 1, "ctx + figuras, TTL 6 h")
    st.markdown(
        """
**Cómo se reparte el tiempo (medido sobre la API real de XM, 14-17 feeds):**

| Fase | Qué hace | Dato que lee | Costo típico |
|---|---|---|---|
| V1 | 14-19 consultas **en paralelo** (5 hilos) | API REST de XM (JSON) + CSV de `data/raw` | 6,7 s en frío · ~0,3 s con caché |
| V2 | ETL: `wide→long`, unidades, 24 h/día, duplicados, NaN | memoria (pandas sobre los CSV) | 1-2 s |
| V3 | cruce con `dim_plantas`, resúmenes diarios, linaje | CSV locales de catálogos XM | < 1 s |
| V4 | ONI + fases + eventos + rezagos + CEN/emisiones + v4 | CSV público de NOAA/CPC + `data/reference` + XM | 1-3 s (1 llamada a NOAA) |
| — | 44 figuras de 9 pestañas | solo memoria (`figura_cacheada`) | 4,2 s la 1.ª vez · **0,0 s** después |

**Qué se hizo para que no se congele** (y por qué ya no verás el spinner eterno):

1. **Descargas en paralelo con `ThreadPoolExecutor`.** Seriales tomaban 20,8 s; con 5 hilos,
   6,7 s (−68 %, medido en la API de XM). Con 8 hilos XM empieza a saturar (9,8 s): por eso el
   valor por defecto es 5 y se puede cambiar con `APP_MANUEL_OBREROS` (poner `1` = serie).
2. **El pipeline corre en un hilo aparte** (`cargar_contexto_con_progreso`). El script de la UI
   termina su pasada en ~0,4 s y se refresca solo, así que el estado *Running* del navegador no
   queda pegado minutos, los widgets siguen respondiendo y al cerrar se lanza `st.toast` +
   `st.success` con el tiempo total. Si prefieres el comportamiento clásico (todo en serie,
   spinner durante toda la carga), define `APPMANUEL_SIN_HILO=1`.
3. **Dos niveles de caché.** `st.cache_data(ttl=6 h, max_entries=4)` sobre `construir_contexto`
   (la llave es ventana + métricas + modo) y `figura_cacheada` sobre cada figura, indexada por la
   *firma* de los datos (`ctx["_firma"]`): si cambia una métrica o la ventana, la firma cambia y
   nada se reutiliza por error. En disco, `data/raw/{prefijo}_{ini}_{fin}.csv` sobrevive reinicios.
4. **Sin hilos colgados ni `while True`:** los `requests` llevan `timeout=180 s`, 4 reintentos con
   pausa y respaldo serial; la tarjeta de progreso corta a los `APP_MANUEL_LIMITE_CARGA` s (600) y
   avisa en vez de esperar indefinidamente.
5. **Calienta la caché sin abrir el navegador** (útil antes de una demo o de un deploy):
   `set APPMANUEL_BARE=1 && python app.py` descarga la ventana y deja los CSV en `data/raw`;
   la siguiente apertura de `streamlit run app.py` entra directa por disco.
6. **Memoria/RAM:** si el Administrador de Tareas muestra presión, baja los días de la ventana o
   apaga `DispoCome`/`EmisionesCO2`; cada figura y cada tabla viven en el proceso de Streamlit, y
   `max_entries=4` limita cuántas ventanas se recuerdan.
        """)
    st.caption("Fuentes de estos números: `python tools/smoke_test.py` (pipeline + las 44 figuras), "
               "`python tools/test_app.py` (render real con AppTest) y el banco de la capa de datos "
               "(serial vs 5/8 hilos sobre la API de XM).")
    st.subheader("6 · Cobertura del notebook, celda por celda")
    try:
        cob = tabla_cobertura_nb()
    except Exception as exc:                                      # noqa: BLE001
        cob = pd.DataFrame()
        st.warning(f"No se pudo armar la tabla de cobertura: `{type(exc).__name__}: {exc}`")
    if not cob.empty:
        tot = len(cob)
        con_logica = int((cob["estado"].isin(["figura", "cálculo portado"])).sum())
        st.markdown(
            f"**{con_logica} de {tot} celdas** traen lógica ejecutada por la app "
            f"({100 * con_logica / tot:.0f} %); las {tot - con_logica} restantes son markdown "
            "(documentación del cuaderno), `print`/`.head()` de consola o `import`/`%pip`. "
            f"Las {len(CELDAS_NB)} figuras de la app cubren las "
            f"{sum(b - a + 1 for a, b in COBERTURA_NB['figura'][1])} celdas que dibujaban una figura en "
            "el notebook, sin huérfanas.")
        filtro = st.multiselect("Filtrar por estado", sorted(cob["estado"].unique()),
                                default=sorted(cob["estado"].unique()), key="cob-est")
        most = cob[cob["estado"].isin(filtro)] if filtro else cob
        st.dataframe(most, use_container_width=True, hide_index=True, height=300)
        st.download_button("⬇️ Descargar cobertura_celda_por_celda.csv", cob.to_csv(index=False).encode(),
                           "cobertura_celda_por_celda.csv", "text/csv", key="dl-cobertura")
        st.caption("Verificación reproducida con `python tools/verificar_celdas.py` (sale con código 1 si "
                   "alguna `graficar_*` del notebook queda sin espejo o si `FIGURES` y el mapa de celdas "
                   "divergen; hoy sale en verde). Los números de celda son el **índice absoluto dentro de "
                   "`cells` del JSON, 0-based** — el `In [n]` que muestra Jupyter cuenta solo las celdas de "
                   "código, así que no coincide. El código v1-v4 del notebook se lee en "
                   "[github.com/srriverar/sin-el-nino-dashboard](https://github.com/srriverar/"
                   "sin-el-nino-dashboard).")
    st.subheader("7 · Bitácora de la ejecución")
    st.dataframe(historial(), use_container_width=True, hide_index=True)
    st.caption("Reflejo del `bitacora()` del notebook: pide, intenta, guarda, avisa. "
               "Si algo falta, aquí está la razón.")


def cabecera(ctx: dict | None = None) -> None:
    st.markdown(
        f"""<style>
        .block-container {{padding-top: 1.6rem; padding-bottom: 3rem;}}
        div[data-testid="stMetricValue"] {{font-size: 1.55rem;}}
        .legenda {{background:#f4f7fb;border-left:4px solid {AZUL};padding:10px 14px;
                   border-radius:6px;margin:2px 0 18px 0;font-size:.9rem;line-height:1.5;}}
        .nota-v5 {{background:#fffbe6;border:1px solid #f0d875;border-radius:8px;
                   padding:12px 16px;margin:14px 0;font-size:.92rem}}
        .cred {{background:#f6f8fa;border:1px solid #e2e7f0;border-radius:10px;padding:14px 18px;
                margin:10px 0;font-size:.9rem;line-height:1.55;color:#2f3440}}
        .cred b {{color:#3b2366}}
        .cred .perfil {{color:#33383f}}
        .cred .contacto {{color:#4b3a8c;font-weight:600}}
        .cred .nota {{color:#4c5560;font-size:.82rem}}
        .autoria {{background:#eef3fb;border-left:4px solid {AZUL};border-radius:6px;padding:10px 14px;
                   margin:8px 0 14px 0;font-size:.92rem;line-height:1.55;color:#253044}}
        </style>""", unsafe_allow_html=True)
    st.title("🌊 Agua, precio y El Niño — el SIN colombiano bajo sequía")
    st.caption("**Observatorio operativo del mercado eléctrico de Colombia** · construido con la "
               "información operativa pública de XM (API Bienda) **y** los datos climáticos de NOAA/CPC "
               "(ONI / Niño-3.4) · última ventana publicada, día a día y hora a hora, con la lectura de "
               "riesgo para hidrología, despacho y costos. _Prototipo académico independiente, sin "
               "vínculo oficial con XM._")
    if ctx is None:
        st.markdown("**Extracción · ETL · análisis ENOS dentro del navegador** — ejecuta la lógica de "
                    "las 212 celdas del notebook `01_ETL_exploracion_v1.ipynb` (v1 · v2 · v3 · v4) y "
                    "añade el motor El Niño con el índice Niño-3.4 (ONI) de NOAA/CPC. Fuentes: API "
                    "pública de XM (`pydataxm.pydatasimem`-compatible) + CSV de NOAA/CPC. Prototipo "
                    "académico independiente, no una herramienta oficial de XM.")
        st.caption(NOTA_REPO)
        return
    ini, fin = ctx["ini"], ctx["fin"]
    nino = ctx.get("nino", pd.DataFrame())
    estado = resumen_evento_actual(nino)
    fase = ("🔴 El Niño" if estado.get("es_el_nino") else "⚪ Neutral") if estado else "— ENSO sin datos"
    col1, col2, col3, col4, col5 = st.columns([1.5, 1, 1, 1, 1])
    with col1:
        _fin_ef = ctx.get("fin_efectiva")
        _prov = ctx.get("dias_provisionales", pd.DataFrame())
        _np = len(_prov) if isinstance(_prov, pd.DataFrame) else 0
        _estado_prov = ("preliminar(es) INCLUIDOS (sesgan el balance)" if ctx.get("incluir_provisionales")
                        else "preliminar(es) excluidos")
        st.metric("Ventana analizada", f"{ini:%d-%b-%Y} → {fin:%d-%b-%Y}",
                  (f"{ctx['dias']} días · modo {ctx['modo']} · cerrado hasta "
                   f"{pd.to_datetime(str(_fin_ef)):%d-%b-%Y}"
                   + (f" · {_np} día(s) {_estado_prov}" if _np else "")))
    with col2:
        r = ctx["resumen"]
        st.metric("Embalses (cierre)", f"{r['Embalses_Pct'].iloc[-1]:.1f} %" if "Embalses_Pct" in r and not r.empty else "—",
                  (f"{r['Embalses_Pct'].iloc[-1] - r['Embalses_Pct'].iloc[0]:+.1f} pp en la ventana"
                   if "Embalses_Pct" in r and len(r) > 1 else None))
    with col3:
        if "Precio_Ponderado_COP_kWh" in r and len(r):
            st.metric("Precio medio", f"{r['Precio_Ponderado_COP_kWh'].mean():,.0f} COP/kWh",
                      f"máx {r['Precio_Ponderado_COP_kWh'].max():,.0f}")
        else:
            st.metric("Precio medio", "—")
    with col4:
        st.metric("Fase ENSO (mes en curso)", fase,
                  (f"índice Niño-3.4 (ONI) de {_mes_es(estado['mes_ultimo'])}: "
                   f"{_coma(estado['oni_ultimo'])} °C · {estado['meses_activos']} meses de evento"
                   if estado else "requiere NOAA/serie de referencia"),
                  delta_color="inverse" if estado and estado.get("es_el_nino") else "off")
    with col5:
        tot = int(ctx["linaje"]["filas"].sum()) if "filas" in ctx["linaje"] else 0
        st.metric("Filas procesadas", f"{tot:,}", f"{len(ctx['linaje'])} consultas (catálogos + métricas)")
    st.caption(NOTA_REPO + " Cada figura de este tablero cita la celda que reproduce "
               "(`· v3 · notebook celda 143`), y la verificación completa, celda por celda, está en "
               "📚 *Datos y bitácora → Cobertura del notebook*.")


def bloque_hallazgos(ctx: dict) -> None:
    hall = ctx.get("hallazgos") or []
    v3 = construir_hallazgos_v3(ctx)
    st.subheader("🧭 Hallazgos automáticos de esta ejecución")
    st.caption("Salen del mismo algoritmo que las celdas `construir_hallazgos` (v2) y "
               "`construir_hallazgos_v3` (v3): leen las tablas ya calculadas, no los supuestos del autor.")
    if not hall and not v3:
        st.info("Todavía no hay hallazgos: activa más métricas o cambia a modo *Auto*.")
        return
    cols = st.columns(2)
    for i, h in enumerate(hall + v3):
        icono = {"riesgo": "🔴", "contexto": "🔎", "tendencia": "📈", "embalses": "💧",
                 "generacion": "⚡", "correlacion": "🔗", "precio": "💰"}.get(h.get("tipo", ""), "•")
        texto = f"{icono} **{h.get('titulo','')}**\n\n{h.get('detalle','')}"
        with cols[i % 2]:
            st.markdown(texto)
            st.caption(f"tipo: `{h.get('tipo','')}`")


def construir_hallazgos_v3(ctx: dict) -> list[dict[str, Any]]:
    """Versión v3 de los hallazgos (CEN/margen, emisiones, ENSO) con guardas de columnas."""
    R: list[dict[str, Any]] = []
    c = ctx.get("cen_diario", pd.DataFrame())
    if not c.empty and "Margen_pct" in c:
        m = c["Margen_pct"].dropna()
        if len(m):
            R.append({"tipo": "riesgo" if float(m.min()) < 15 else "contexto",
                      "titulo": f"Margen de reserva medio {float(m.mean()):.1f} % "
                                f"(mínimo {float(m.min()):.1f} %)",
                      "detalle": "CEN por recurso (CapEfecNeta) contra la demanda máxima programada. "
                                 "Debajo de 15 % el sistema entra en operación ajustada y cualquier "
                                 "falla se paga con precio de escasez.",
                      "valor": float(m.mean())})
    e = ctx.get("emisiones_dia", pd.DataFrame())
    if not e.empty and "Intensidad_tCO2_MWh" in e:
        I = e["Intensidad_tCO2_MWh"].dropna()
        if len(I):
            R.append({"tipo": "contexto", "titulo": f"Intensidad de carbono media {float(I.mean()):.2f} tCO₂/MWh",
                      "detalle": f"Banda predominante: {bandas_emision(float(I.mean()))}. Sube cuando la "
                                 "térmica sustituye a la hidro: es el costo oculto de un episodio El Niño.",
                      "valor": float(I.mean())})
    n = ctx.get("nino", pd.DataFrame())
    est = resumen_evento_actual(n)
    if est:
        R.append({"tipo": "riesgo" if est.get("es_el_nino") else "contexto",
                  "titulo": (f"ENOS: El Niño activo desde {est['inicio_oficial']} "
                             f"({est['meses_activos']} meses, pico del índice Niño-3.4 suavizado (ONI) "
                             f"{_coma(est['pico_oni'])} °C)")
                  if est.get("es_el_nino") else f"ENOS: fase {est.get('mes_ultimo','')} sin El Niño",
                  "detalle": "Umbral oficial |ONI| ≥ 0.5 °C (3 meses). Para Colombia el indicador "
                             "anticipado es Niño1+2: valores altos con Niño3.4 menor implican más "
                             "déficit de lluvia del que sugiere el ONI.",
                  "valor": est.get("oni_ultimo")})
    fp = ctx.get("fp", pd.DataFrame())
    if not fp.empty and "FP_pct" in fp and "Tecnologia" in fp:
        g = fp.groupby("Tecnologia")["FP_pct"].mean()
        if not g.empty:
            R.append({"tipo": "contexto", "titulo": f"Factor de planta: {g.idxmax()} {g.max():.1f} % · "
                      f"{g.idxmin()} {g.min():.1f} %",
                      "detalle": "FP = kWh generados ÷ (kW de CEN × horas del mes). Un FP hidro bajo con "
                                 "embalses altos apunta a restricción o mantenimiento mal programado.",
                      "valor": None})
    return R


def pie_credito() -> None:
    st.markdown("---")
    st.markdown(f"""<div class="autoria">
    <b>Autoría y alcance.</b> La aplicación se desarrolló a partir del notebook analítico creado por
    <b>Manuel Fajardo</b> —versiones v1–v2, secciones 0–6 y anexos— y fue ampliada por el profesor
    <b>Sergio Rivera</b> en las versiones v3–v4 con nuevos indicadores y su implementación como
    tablero interactivo. Los datos combinan información operativa pública de XM con datos climáticos
    de NOAA/CPC; la app es un prototipo académico independiente, no una herramienta oficial de XM.
    <br><b>Código v1-v4:</b> el notebook de 212 celdas y esta app viven en
    <a href="{REPO_NOTEBOOK}">{REPO_NOTEBOOK.replace('https://', '')}</a> — cada figura del tablero cita
    la celda del notebook que reproduce (índice absoluto 0-based de <code>cells</code> en el JSON).
    </div>""", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""<div class="cred">
        <b>👤 {AUTOR_APP[0]['nombre']}</b> · {AUTOR_APP[0]['cargo']}<br>
        <span class="perfil">{AUTOR_APP[0]['perfil']}</span><br>
        <span class="contacto">{AUTOR_APP[0]['contacto']}</span><br>
        <span class="nota">{AUTOR_APP[0]['nota']}</span></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="cred">
        <b>👤 {AUTOR_V3[0]['nombre']}</b> · {AUTOR_V3[0]['cargo']}<br>
        <span class="perfil">{AUTOR_V3[0]['perfil']}</span><br>
        <span class="contacto">{AUTOR_V3[0]['contacto']}</span><br>
        <span class="nota">{AUTOR_V3[0]['nota']}</span></div>""", unsafe_allow_html=True)
    st.markdown(f"""<div class="nota-v5">
    <b>🗺️ Nota de versionado — lo que viene en v5.</b> Esta v1 del tablero está deliberadamente
    atada a la lógica del notebook: la ventana es <b>{VENTANA_POR_DEFECTO} días móvil terminada anteayer</b>
    (el último mes con datos publicados por XM, que en la práctica queda en anteayer o antes porque XM
    cierra el día D en D+1/D+2) y las fechas se calculan con <code>pd.Timestamp.now()</code>.
    <b>Una versión posterior permitirá pedir periodos arbitrarios</b> (cualquier <code>fecha_inicio</code> y
    <code>fecha_fin</code>, incluso históricos, con comparativa entre dos ventanas y exportación del
    informe). La capa de datos ya está preparada para eso: <code>bloques()</code> parte cualquier rango en
    ventanas ≤ {PERIODO_MAX_API} días (límite duro de <code>servapibi.xm.com.co</code>), el caché en
    <code>data/raw</code> reutiliza lo ya descargado y las dimensiones (<code>dim_plantas</code>, ríos) se
    reconstruyen para el periodo elegido. Lo único que cambiará en la UI serán dos
    <code>st.date_input</code> en lugar del selector de días.</div>""", unsafe_allow_html=True)
    st.caption(fuente_nota())


# ==============================================================================
# 8b · CARGA EN HILO, PANEL DE ETAPAS Y AVISO DE CIERRE
# ==============================================================================
_LIMITE_ESPERA = float(os.environ.get("APP_MANUEL_LIMITE_CARGA", "600"))
_EJECUTOR_CARGA: Any = None


def _panel_de_carga(prog: "Progreso", activo: bool) -> None:
    """Tarjeta que se redibuja en cada refresco: etapa V1-V4, barra, y últimos eventos."""
    frac, etapa, lineas, t0, tf, ticks, _fin = prog.instantanea()
    seg = (tf or time.time()) - t0
    rotulo = (f"⠙ **Procesando** · {seg:,.0f} s transcurridos · {ticks} eventos" if activo
              else f"✅ **Proceso terminado** en {seg:,.1f} s · {ticks} eventos")
    st.progress(min(0.995, float(frac)), text=f"{rotulo} — **{etapa}**")
    _mapa = " · ".join(f"{k} {celdas_de_etapa(k)}" for k in ("V1", "V2", "V3", "V4") if k in ETAPAS)
    st.caption(f"Mapa del notebook `01_ETL_exploracion_v1.json` (212 celdas, índice 0-based): {_mapa}. "
               "El número entre corchetes de cada línea es la celda que se está ejecutando en este "
               "instante.")
    if lineas:
        for ts, _eta, msg in reversed(lineas[-8:]):
            st.caption(f"`{ts}` · {msg}")
    if activo:
        st.caption("No cierres la pestaña. La **página sí responde** (filtros, toggles y menú funcionan) "
                   "porque el cálculo pesado corre en un hilo aparte: el cuadrado de *Running* solo "
                   "desaparece cuando este ciclo de refresco termina, y ese ciclo dura ~0,4 s.")


def _trabajo_de_carga(clave: str, dias: int, opciones: dict[str, bool], modo: str,
                      prog: "Progreso", incluir_provisionales: bool = False) -> dict[str, Any]:
    """Cuerpo que corre en el hilo secundario (no toca widgets: solo datos)."""
    _PROGRESO_ACTIVO[0] = prog
    try:
        return obtener_contexto_cached(clave, dias, json.dumps(opciones), modo, incluir_provisionales)
    finally:
        _PROGRESO_ACTIVO[0] = None


def cargar_contexto_con_progreso(clave: str, dias: int, opciones: dict[str, bool], modo: str,
                                 historial_completo: bool = False,
                                 incluir_provisionales: bool = False) -> dict[str, Any]:
    """Ejecuta el pipeline sin congelar la interfaz y avisa cuando termina.

    - El trabajo pesado (`construir_contexto`) va a un `ThreadPoolExecutor`.
    - Cada pasada del script pinta el estado y se auto-refresca (`st.rerun`), así que el
      script nunca queda bloqueado minutos: entre refresco y refresco el menú de arriba
      vuelve a su estado normal y el spinner del navegador sigue animando.
    - Al terminar se marca `listo` en el estado de sesión: se lanza `st.toast` + un
      `st.success` que solo aparece en la primera pasada posterior al cierre.
    - Con `APPMANUEL_SIN_HILO=1` (o sin sesión, p. ej. `python app.py`) corre en serie,
      que es lo que usan las pruebas.
    """
    global _EJECUTOR_CARGA
    try:
        sesiones = st.session_state
        sesiones["_cargas"] = sesiones.get("_cargas", {})
    except Exception:                                             # noqa: BLE001 (bare mode)
        sesiones = None
    if sesiones is None or os.environ.get("APPMANUEL_SIN_HILO", "").strip().lower() in ("1", "true", "si"):
        prog = Progreso()
        _PROGRESO_ACTIVO[0] = prog
        try:
            ctx = dict(obtener_contexto_cached(clave, dias, json.dumps(opciones), modo,
                                            incluir_provisionales))
        finally:
            _PROGRESO_ACTIVO[0] = None
        prog.cerrar()
        fr, _e, _l, t0, tf, ticks, _f = prog.instantanea()
        ctx["_carga_seg"] = round((tf or time.time()) - t0, 1)
        ctx["_carga_hits"] = ticks
        ctx["_carga_hilo"] = False
        ctx["historial_completo"] = bool(historial_completo)
        return ctx

    faena = sesiones["_cargas"].get(clave)
    if faena is None:
        if _EJECUTOR_CARGA is None:
            _EJECUTOR_CARGA = _fut.ThreadPoolExecutor(max_workers=2, thread_name_prefix="carga")
        prog = Progreso()
        t0 = time.time()
        faena = {"fut": _EJECUTOR_CARGA.submit(_trabajo_de_carga, clave, dias, opciones, modo, prog,
                                                bool(incluir_provisionales)),
                 "prog": prog, "ctx": None, "err": None, "t0": t0, "listo": False, "avisado": False,
                 "refrescos": 0}
        for k_vieja in [k for k, v in list(sesiones["_cargas"].items()) if k != clave and v["fut"].done()][:-6]:
            sesiones["_cargas"].pop(k_vieja, None)
        sesiones["_cargas"][clave] = faena

    if not faena["listo"]:
        if not faena["fut"].done():
            faena["refrescos"] += 1
            _panel_de_carga(faena["prog"], activo=True)
            if time.time() - faena["t0"] > _LIMITE_ESPERA:
                st.error(f"La carga lleva {time.time() - faena['t0']:,.0f} s sin cerrar (límite "
                         f"{_LIMITE_ESPERA:,.0f} s). XM puede estar devolviendo 503: prueba el modo "
                         "💾 *Solo caché*, o baja los días de la ventana y vuelve a recargar.")
                st.stop()
            # pausa corta al principio (para ver los hitos) y más larga si el paso es lento
            time.sleep(0.35 if faena["refrescos"] < 60 else 1.0)
            st.rerun()
        try:
            faena["ctx"] = dict(faena["fut"].result())
        except Exception as exc:                                  # noqa: BLE001
            faena["err"] = f"{type(exc).__name__}: {str(exc)[:600]}"
            bitacora(f"carga en hilo: {faena['err']}", "error")
        faena["prog"].cerrar()
        faena["tfin"] = time.time()
        faena["listo"] = True

    if faena["err"]:
        _panel_de_carga(faena["prog"], activo=False)
        st.error(f"No se pudo completar la extracción: `{faena['err']}`\n\n"
                 "Si estás en modo *Auto* y la API respondió 503, vuelve a intentarlo o pasa a "
                 "*Solo caché*. El **📚 Datos y bitácora** guarda el detalle de cada consulta.")
        st.stop()

    ctx = dict(faena["ctx"])
    ctx["_carga_seg"] = round(faena["tfin"] - faena["t0"], 1)
    ctx["_carga_hits"] = faena["prog"].instantanea()[5]
    ctx["_carga_hilo"] = True
    if not faena["avisado"]:
        faena["avisado"] = True
        seg = faena["tfin"] - faena["t0"]
        st.toast(f"✅ Datos listos y transformados en {seg:,.1f} s", icon="✅")
        st.success(f"✅ **Procesamiento terminado en {seg:,.1f} s** ({faena['prog'].instantanea()[5]} "
                   f"hitos V1→V4). El estado *Running* ya pasó a normal: el icono que verás arriba a la "
                   f"derecha es el de **fork/GitHub**, no el de stop. Todo lo que sigue (44 figuras de 9 "
                   f"pestañas) se dibuja con estos datos y queda en caché, así que cambiar de pestaña o de "
                   f"filtro no vuelve a bajar de XM.")
    ctx["historial_completo"] = bool(historial_completo)
    return ctx


def main() -> None:
    st.set_page_config(page_title="Agua, precio y El Niño · SIN Colombia (XM+NOAA)", page_icon="🌊", layout="wide",
                       initial_sidebar_state="expanded")
    cabecera()
    dias, opciones, modo = sidebar_controles()
    with st.sidebar:
        incluir_prov = st.toggle(
            "🩹 Incluir días provisionales de XM", value=False,
            help="XM publica el día D en D+1/D+2 y las primeras entregas traen solo una fracción del "
                 "día (la demanda del 27-28/08/2026 llegó al 24 % de su mediana). Por defecto la app "
                 "los detecta y los EXCLUYE de los agregados para que el balance no se infle. "
                 "Actívelo solo para inspeccionar el crudo.")
        historial_completo = st.toggle(
            "🔭 Ejes con todo el histórico", value=False,
            help="Por defecto los gráficos recortan el eje X a la ventana evaluada (y los índices "
                 "ENSO a los últimos 4-7 años) para que se lea el presente. Actívalo para ver las "
                 "series completas: ONI desde 1950, panel ENSO y 'El Niño en dinero' desde 2015.")
    if mode_demo() and modo == "auto":
        st.info("Entorno sin acceso a la API (demo): la app usará automáticamente la caché y los "
                "archivos de `data/reference`. En tu equipo verás la descarga real.")
        modo = "cache"
    st.markdown("🛰️ **Extracción → ETL → análisis** (las 212 celdas del notebook, en 4 etapas: "
                "V1 datos de XM · V2 ETL · V3 cruces/KPIs · V4 ENSO y capa v4). La tarjeta de progreso "
                "dirá en cuál vas y qué se está leyendo en cada momento.")
    ctx = cargar_contexto_con_progreso(_cache_key(dias, opciones, modo, bool(incluir_prov)), dias,
                                       opciones, modo, bool(historial_completo), bool(incluir_prov))
    cabecera(ctx)
    if ctx["resumen"].empty and ctx["gen_enr"].empty:
        if not ctx["nino"].empty:
            st.warning(
                f"Modo **{ctx['modo']}**: no hay crudos del mercado en `data/raw` para la ventana "
                f"{ctx['ini']} → {ctx['fin']}, así que las pestañas de generación/hidrología/costos "
                "quedan vacías. **La pestaña 🌊 El Niño sí funciona** con la serie mensual de "
                "`data/reference` (2015 → hoy) y el ONI de NOAA. Cambie a *Auto* o *Forzar descarga API* "
                "en la barra lateral para el tablero completo (la API de XM publica con 1-2 días de "
                "rezago; `DemaMaxPot`, con 2-6 semanas).")
        else:
            st.error("Ninguna métrica devolvió filas en esta ventana y no hay serie de referencia. "
                     "Revisa la pestaña **📚 Datos y bitácora** (linaje) y prueba: (a) modo *Forzar "
                     "descarga API*, (b) activar métricas pesadas, (c) ampliar días. Si está detrás de "
                     "un proxy corporativo, copie el bundle CA en `certs/upme_bundle.pem` "
                     "(se usa para TLS intermediado, no para XM).")
    aviso_dias_parciales(ctx)
    filtros = filtros_globales(ctx)
    st.session_state["filtros"] = filtros
    tabs = st.tabs([t for t, _k in TITULOS_TABS])
    for (titulo, clave), tab in zip(TITULOS_TABS, tabs):
        with tab:
            if clave == "datos":
                render_datos(ctx)
            elif clave == "resumen":
                render_tab_resumen(ctx, filtros)
            elif clave == "nino":
                render_tab_nino(ctx)
            elif clave == "hidrologia":
                render_tab_hidrologia(ctx, filtros)
            elif clave == "generacion":
                render_tab_generacion(ctx, filtros)
            elif clave == "costos":
                render_tab_costos(ctx, filtros)
            elif clave == "v4":
                render_tab_v4(ctx, filtros)
            elif clave == "matrices":
                render_tab_matrices(ctx, filtros)
            elif clave == "co2en":
                render_tab_co2en(ctx, filtros)
    pie_credito()


def aviso_dias_parciales(ctx: dict) -> None:
    """Panel explícito de por qué la serie corta antes de hoy y qué días se excluyeron."""
    prov = ctx.get("dias_provisionales", pd.DataFrame())
    if not isinstance(prov, pd.DataFrame) or prov.empty:
        return
    fef = ctx.get("fin_efectiva") or ctx.get("fin")
    dias_txt = " y ".join(pd.to_datetime(pd.Series(prov["Fecha"]).astype(str)).dt.strftime("%d/%m/%Y"))
    if ctx.get("incluir_provisionales"):
        st.error(f"🚨 **Está incluyendo días preliminares de XM** ({dias_txt}). Los agregados diarios "
                 "(demanda, balance, precio ponderado, correlaciones y Δ por fase ENSO) quedan "
                 "sesgados: demanda a la baja y balance a la alta. Úselo solo para inspección del "
                 "crudo, no para leer el mercado.", icon="🚨")
        return
    st.warning(
        f"⚠️ **La serie corta el {_fecha_es(fef)}, no el día de hoy ({_fecha_es(_hoy())})**. XM publica "
        f"con rezago —el día D se cierra en D+1/D+2— y los días finales todavía llegan *preliminares*. "
        f"Días excluidos de todos los agregados: **{dias_txt}** (la ventana pedía hasta "
        f"{pd.to_datetime(str(ctx.get('fin'))):%d/%m/%Y}).\n\n"
        "El detector es numérico, no una regla de calendario: el total diario de cada feed volumétrico "
        "(`DemaReal_Sistema`, `Gene_Sistema`, `Gene_Recurso`, `DemaMaxPot_Sistema`) se compara con la "
        f"mediana de sus propios días y el día se marca si cae bajo "
        f"{UMBRAL_DIA_PRELIMINAR * 100:.0f} % de esa mediana. **No es una caída real de demanda**: son "
        "horas y agentes que aún no reportan. Dejarlos dentro producía exactamente el síntoma observado: "
        "demanda 4-5 veces menor y balance (generación − demanda) inflado ~+209 GWh, porque la "
        "generación sí llega completa ese día. Detalle en 📚 *Datos y bitácora → Auditoría de "
        "completitud*. Para incluirlos, active **Incluir días provisionales de XM** en la barra lateral.",
        icon="⚠️")


def render_tab_resumen(ctx: dict, filtros: dict) -> None:
    st.markdown("#### 🎯 Lo que un operador o un analista de mercado miraría primero")
    st.caption("Una sola pantalla: cuánta agua hay, cuánto cuesta la energía y cuánto margen queda. "
               "Todo lo demás es el detalle de estas tres preguntas.")
    render_figuras(ctx, "resumen", filtros)
    r = ctx["resumen"]
    if not r.empty:
        st.markdown("**Tabla diaria usada por todas las figuras de esta pestaña**")
        st.dataframe(r, use_container_width=True, hide_index=True, height=260)
    st.divider()
    banner_el_nino(ctx)
    bloque_hallazgos(ctx)
    st.caption("⬆️ El semáforo El Niño y los hallazgos se muestran aquí, al final del resumen, "
               "después de la tabla diaria en la que se apoyan (a pedido del autor del tablero).")


def _selector_ambito(ctx: dict, clave_widget: str) -> tuple[str, str] | None:
    """Dos selectores (nivel, ámbito) como el `crear_explorador_operativo` del notebook."""
    gen = gen_con_ambito(ctx)
    if gen.empty:
        st.info("Sin `Gene/Recurso` en esta ventana: no hay generación por planta que poder "
                "agrupar por ámbito. Actívala en la barra lateral o usa el modo *Auto*.")
        return None
    niveles = niveles_disponibles(gen)
    mapa = cargar_mapa_operativo()
    if mapa.empty and not any("SIMEM" in k for k in niveles):
        st.caption("Las opciones **Área/Subárea operativa (SIMEM)** se activan colocando "
                   "`data/reference/mapa_operativo.csv` (columnas `Codigo_Planta`, "
                   "`Area_Operativa`, `Subarea_Operativa`); sin él, el notebook tampoco tenía "
                   "ámbito geográfico: se agrupa por las dimensiones que XM sí publica "
                   "(tecnología, recurso, agente, estado). Formato en "
                   "`data/reference/LEEME_mapa_operativo.txt`.")
    c1, c2 = st.columns([1, 1.4])
    nivel = c1.selectbox("Nivel de agregación", list(niveles), key=f"nivel_{clave_widget}",
                         help="Equivalente a NIVELES_OPERATIVOS del notebook (celda v2 c31).")
    col = niveles.get(nivel, "")
    opciones = ["Nacional"]
    if col and col in gen:
        vals = sorted({str(v) for v in gen[col].dropna().unique()})
        opciones = opciones + vals[:400]
    ambito = c2.selectbox("Ámbito (país completo o valor del nivel)", opciones,
                          index=min(1, len(opciones) - 1), key=f"ambito_{clave_widget}",
                          help="'Nacional' = todas las plantas, como en el notebook.")
    return nivel, ambito


def _render_fig_segura(fn: Any, titulo: str, *args: Any, **kw: Any) -> None:
    try:
        res = figura_cacheada(f"segura:{titulo}", fn, *args, **kw)
    except Exception as exc:                                      # noqa: BLE001
        st.error(f"No se pudo construir *{titulo}*: `{type(exc).__name__}: {str(exc)[:200]}`")
        bitacora(f"figura {titulo}: {exc}", "warn")
        return
    render_resultado(res, titulo)


def render_tab_matrices(ctx: dict, filtros: dict) -> None:
    st.markdown("#### 🕐 Perfiles horarios, matrices y paneles — los cálculos del notebook, uno por uno")
    st.caption("Heatmaps tecnología × hora (08), pequeños múltiples (08b), precio día × hora (09), "
               "costo marginal v4 (02/03), panel ENSO (v3 c21) y climatología por fase (v3 c24). Cada "
               "figura repite la fórmula del notebook sobre las tablas ya descargadas, así que "
               "compara igual contra el PNG que generaba la celda.")
    render_figuras(ctx, "matrices", filtros)
    st.markdown("###### 🔍 Ámbito operativo / geográfico (figuras 08d · 08e · 08g · 08h)")
    ambito_sel = _selector_ambito(ctx, "matrices")
    if ambito_sel:
        nivel, ambito = ambito_sel
        sub = filtrar_ambito(gen_con_ambito(ctx), nivel, ambito)
        n_filas = 0 if sub is None or sub.empty else len(sub)
        st.caption(f"Filtro activo: **{nivel} = {ambito}** · {n_filas:,} filas horario-planta · "
                   f"identificador de archivo del notebook: `fig_v2_08d_{_slug_operativo(nivel)}_"
                   f"{_slug_operativo(ambito)}_heatmap_*.png`.")
        with st.expander("08d · Heatmap tecnología × hora del ámbito", expanded=True):
            _render_fig_segura(fig_v2_08d_scope_heatmap, "Heatmap del ámbito", ctx, nivel, ambito)
        with st.expander("08e · Perfiles por tecnología del ámbito", expanded=True):
            _render_fig_segura(fig_v2_08e_scope_perfiles, "Perfiles del ámbito", ctx, nivel, ambito)
        with st.expander("08g/08h · Misma lectura con paleta geográfica (YlGnBu)"):
            _render_fig_segura(fig_v2_08g_geo_heatmap, "Heatmap geográfico del ámbito", ctx, nivel, ambito)
            _render_fig_segura(fig_v2_08h_geo_perfiles, "Perfiles geográficos del ámbito", ctx, nivel, ambito)
    st.markdown("###### 📋 Tabla del perfil tecnología × hora (la matriz de la figura 08)")
    perf = perfil_tecnologia_hora(gen_con_ambito(ctx))
    if perf.empty:
        st.info("Sin perfil por tecnología para exportar (falta `Gene/Recurso` en esta ventana).")
        return
    piv = _pivote_tec_hora(perf).round(2)
    piv.index = [str(i).title() for i in piv.index]
    piv.columns = [f"H{int(c):02d}" for c in piv.columns]
    st.dataframe(piv, use_container_width=True, height=min(430, 34 * len(piv) + 60))
    st.caption("Valores en GWh/h promedio por hora-día (columna `Generacion_GWh` de "
               "`preparar_perfil_tecnologia`). Descarga:")
    st.download_button("⬇️ perfil_tecnologia_hora.csv", perf.to_csv(index=False).encode("utf-8"),
                       file_name=f"perfil_tecnologia_hora_{ctx['ini']}_{ctx['fin']}.csv",
                       mime="text/csv", use_container_width=True)


def render_tab_co2en(ctx: dict, filtros: dict) -> None:
    st.markdown("#### 🔥 CO₂ del despacho (v3) y economía del ENSO (v4)")
    st.caption("Cuatro figuras de emisiones con las fórmulas exactas del bloque v3 (celdas 143-149 del "
               "notebook) y las dos del bloque v4 que miden cuánto margen y cuánto precio mueve el ONI "
               "(celdas 199 y 207). Las dos vistas que estaban aquí en desplegable —*dispersión ONI + "
               "rezagos 0-12 m* (fig_v4_06) y *Δ% por episodio ENSO* (gráfico de la c203)— se retiraron a "
               "pedido del autor por redundantes; el Δ% por episodio **sigue calculándose** y se ve abajo "
               "como tabla, que es como se contrata.")
    render_figuras(ctx, "co2en", filtros)
    tabla = ctx.get("_v4_tabla_impacto")
    if isinstance(tabla, pd.DataFrame) and not tabla.empty:
        st.markdown("###### 🧾 Tabla de impacto por evento ENSO (celda 203 del notebook, Δ% vs régimen neutro)")
        st.dataframe(tabla.round(1), use_container_width=True, hide_index=True, height=260)
        st.download_button("⬇️ Descargar impacto_por_evento_ENSO.csv", tabla.round(2).to_csv(index=False).encode(),
                           "impacto_por_evento_ENSO.csv", "text/csv", key="dl-impacto-enso")
        st.caption("**Cómo se leyó cada Δ:** promedio mensual de la variable dentro del intervalo "
                   "[Inicio, Fin] del episodio, menos el promedio de los meses Neutral del mismo periodo "
                   "base (2015-01 → último mes cerrado de la ventana), dividido por ese promedio neutral "
                   "y multiplicado por 100. Los grupos salen de `clasificar_fase(ONI)` con umbral "
                   "±0,5 °C y los episodios de `detectar_eventos_enso` (≥5 meses consecutivos). Costo "
                   "marginal y margen vienen de la capa v4 (CEN por recurso + demanda máxima), aportes "
                   "de `PorcApor`/`AporEner` mensuales; por eso un episodio antiguo puede tener Δ de "
                   "margen vacío si ese mes no tiene CEN en la base.")


def render_tab_generacion(ctx: dict, filtros: dict) -> None:
    st.markdown("#### ⚡ Matriz de generación (quién produce, a qué hora, con qué aprovechamiento)")
    gen = aplicar_filtros(ctx["gen_enr"], filtros, ctx["dim_plantas"])
    if gen is not None and not gen.empty and "Tecnologia" in gen:
        mix = (gen.groupby("Tecnologia")["Generacion_kWh"].sum().sort_values(ascending=False) / 1e6)
        mix_df = pd.DataFrame({"GWh": mix.round(1), "% del total": (100 * mix / mix.sum()).round(1)})
        c1, c2 = st.columns([1, 1.4])
        with c1:
            st.markdown("**Mix de la ventana** (los filtros de arriba sí aplican aquí)")
            st.dataframe(mix_df, use_container_width=True)
        with c2:
            fig = _fig(ctx, 340)
            fig.add_trace(go.Bar(x=mix_df.index, y=mix_df["GWh"], marker_color=AZUL, name="GWh"))
            fig.update_layout(yaxis_title="GWh", xaxis_tickangle=-25)
            st.plotly_chart(fig, use_container_width=True,
                           config={"displaylogo": False}, key=_clave_fig("mix-ventana"))
            st.caption("**📖 Mix de la ventana — qué muestra y para qué sirve**\n\n"
                       "- **Qué muestra:** GWh por tecnología en la ventana seleccionada, con el mercado completo "
                       "los selectores de tecnología / agente / tipo de recurso se retiraron porque "
                       "siempre estaban en 'todas'; el filtrado fino vive en los exploradores de "
                       "planta y de ámbito.\n"
                       "- **Decisión / conclusión:** donde está tu exposición. Si Hídrica + Térmica "
                       "suman &gt; 90 %, cualquier golpe de sequía se traslada directo al precio.\n"
                       "- **Lente El Niño:** el % de térmica es la métrica que se mueve primero "
                       "(sube) cuando el Niño se intensifica; el % solar es el amortiguador.")
    st.markdown("---")
    st.markdown("#### 🔍 Explorador de planta")
    explorar_planta(ctx)
    st.markdown("#### 🗺️ Explorador de recursos y cuencas")
    explorar_rio_zona(ctx)
    render_figuras(ctx, "generacion", filtros)


def render_tab_hidrologia(ctx: dict, filtros: dict) -> None:
    st.markdown("#### 💧 Hidrología: el canal físico por el que El Niño llega al mercado")
    e = ctx["embalses"]
    if not e.empty:
        c1, c2 = st.columns([1.2, 1])
        with c1:
            fig = _fig(ctx, 300)
            fig.add_trace(go.Scatter(x=e["Fecha"], y=e["Volumen_Pct"], mode="lines+markers",
                                     name="% volumen útil", line=dict(color=AZUL, width=2.4),
                                     fill="tozeroy", fillcolor="rgba(31,119,180,.12)"))
            for u, col in ((55, AMBAR), (45, NARANJA), (35, ROJO)):
                fig.add_hline(y=u, line=dict(color=col, dash="dot"), annotation_text=f"{u} %",
                              annotation_font_size=9)
            fig.update_layout(yaxis_title="%", xaxis_title="Día", height=300)
            st.plotly_chart(fig, use_container_width=True,
                           config={"displaylogo": False}, key=_clave_fig("embalses-tab"))
        with c2:
            dias_bajos = int((e["Volumen_Pct"] < 45).sum())
            st.markdown(f"""**Lectura rápida**
            - Nivel inicial → final: `{e['Volumen_Pct'].iloc[0]:.1f} % → {e['Volumen_Pct'].iloc[-1]:.1f} %`
            - Días bajo 45 %: **{dias_bajos}** de {len(e)}
            - Tendencia 7 días: **{e['Volumen_Pct'].diff(7).iloc[-1]:+.1f} pp**
            - **Decisión:** con tendencia negativa y aportes &lt; 80 % de la media, el plan de
              mantenimiento térmico debe cerrarse ya; en El Niño la hidro no respalda las noches.""")
    render_figuras(ctx, "hidrologia", filtros)
    if ctx["aportes"].empty:
        st.info("Sin serie de aportes (`PPPrecBolsNaci/Sistema`) en esta ejecución: la figura de "
                "aportes vs media histórica necesita la serie mensual de referencia o el modo *Auto*.")


def render_tab_nino(ctx: dict) -> None:
    st.markdown("#### 🌊 El Niño–La Niña: diagnóstico, historia y transmisión al mercado")
    n = ctx["nino"]
    if n is not None and not n.empty:
        est = resumen_evento_actual(n)
        ev = ctx.get("nino_eventos", pd.DataFrame())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Índice Niño-3.4 (ONI)", f"{_coma(est.get('oni_ultimo', float('nan')))} °C",
                  f"estación oficial más reciente: {_mes_es(est.get('mes_ultimo', ''))}")
        c2.metric("Pico del evento", f"{est.get('pico_oni', float('nan')):+.2f} °C", est.get("fuerza", "—"))
        c3.metric("Meses activos", est.get("meses_activos", 0), f"inicio {est.get('inicio_oficial','—')}")
        c4.metric("Niño1+2 (jun-2026)", f"{est.get('nino1_2', float('nan')):+.2f} °C",
                  f"histórico máx {est.get('nino1_2_record', float('nan')):+.2f}")
        if not ev.empty:
            st.dataframe(ev, use_container_width=True, hide_index=True, height=210)
            st.caption("Cada fila es un evento de ≥5 meses consecutivos con |ONI| ≥ 0.5 °C "
                       "(detección del notebook: `detectar_eventos_enso`). Útil para elegir "
                       "años de comparación y para calibrar tu 'peor caso' con el evento análogo.")
        tabla = tabla_impacto_enso(n, [v for v in ("Embalses_Pct", "Aportes_Pct", "Precio_Ponderado_COP",
                                                    "Nino1_2") if v in n.columns])
        if not tabla.empty:
            st.markdown("**Impacto medio por fase (cuánto vale un mes de El Niño en cada variable)**")
            st.dataframe(tabla, use_container_width=True, hide_index=True)
            st.caption("`delta_El_Nino_vs_Neutral` es la resta de promedios mensuales y `corr_ONI` la "
                       "correlación lineal con el índice: ambas juntas separan una señal útil de un "
                       "artefacto de pocos meses de muestra (`n_El_Nino`). **Periodo y grupos usados:** "
                       "meses completos de la base ENSO (2015-01 → el último mes cerrado de la ventana), "
                       "agrupados por la fase oficial del ONI con umbral ±0,5 °C; la media se toma sobre "
                       "los meses de cada grupo sin emparejar por calendario, `delta_pct` = 100 · "
                       "(media_Niño − media_Neutral) / media_Neutral, y `corr_ONI` es Pearson entre la "
                       "variable y el ONI del mismo mes (solo meses con ambos valores). Se marca "
                       "`relevante` cuando el grupo El Niño tiene ≥ 3 meses; por debajo de eso la "
                       "comparación es ilustrativa, no una estimación del efecto.")
    render_figuras(ctx, "nino", {})
    st.caption("Las figuras de distribución por fase (boxplots con la ventana actual marcada ★) y los "
               "rezagos ONI → variable viven ahora en **🕐 Perfiles × hora** y **🔥 CO₂ y economía ENSO**, "
               "que es donde se puede uno sentarse a leerlas; aquí se eliminaron por pedido explícito.")
    st.caption("🔭 Los ejes de ONI, Niño1+2 y el panel ENSO vienen recortados a los últimos años para que "
               "el inicio del evento (ago-2026) se lea sin hacer zoom. Con **Ejes con todo el histórico** "
               "en la barra lateral se verán de nuevo desde 1950; los datos no se filtran, solo cambia la "
               "vista.")


def render_tab_costos(ctx: dict, filtros: dict) -> None:
    st.markdown("#### 💰 Costos, escasez y emisiones (donde el clima se convierte en pesos y en CO₂)")
    if ctx["costo_marginal"].empty and ctx["emisiones"].empty:
        st.warning("Activa en la barra lateral `CostMargDesp` (ya viene encendida) y las métricas de "
                   "emisiones para ver este tab completo. Emisiones/combustible son las más pesadas.")
    render_figuras(ctx, "costos", filtros)


def render_tab_v4(ctx: dict, filtros: dict) -> None:
    st.markdown("#### 🛠️ Disponibilidad, reservas y riesgo operativo (capa v4)")
    if ctx["indisp"].empty:
        st.info("La serie de indisponibilidad necesita `CapEfecNeta` (CEN por recurso) y "
                "`DispoCome` **o** `DemaMaxPot`. Enciéndelas en la barra lateral y recarga: el proxy "
                "del notebook (100 % − DemaMax/CEN) ya está implementado y no requiere `DispoCome`.")
    render_figuras(ctx, "v4", filtros)


def mode_demo() -> bool:
    """True si la API no es alcanzable (red restringida): la app degrada a caché/reference."""
    if "APPMANUEL_FORCE_DEMO" in os.environ:
        return True
    if "red" not in st.session_state:
        try:
            post_xm("daily", "PorcApor", "Sistema", _hoy() - dt.timedelta(days=3), _hoy(),
                    reintentos=1, pausa=0.1, timeout=6)
            st.session_state["red"] = True
        except Exception:                                         # noqa: BLE001
            st.session_state["red"] = False
    return not st.session_state["red"]




# ==============================================================================
# 9 · EXPLORADORES INTERACTIVOS (sustituyen los ipywidgets del notebook)
# ==============================================================================
def explorar_planta(ctx: dict) -> None:
    """Explorador de planta (reemplazo de `crear_explorador_operativo` con ipywidgets)."""
    dim = ctx["dim_plantas"]
    gen = ctx["gen_enr"]
    if dim is None or dim.empty or gen is None or gen.empty:
        st.info("Explorador de plantas: necesita `Gene_Recurso` + el catálogo `ListadoRecursos`.")
        return
    base = gen.groupby("Codigo_Planta", as_index=False).agg(GWh=("Generacion_kWh", lambda x: x.sum() / 1e6),
                                                            Horas=("Hora", "nunique"))
    base = base.merge(dim[["Codigo_Planta", "Nombre_Planta", "Tecnologia", "Fuente_Energia",
                          "Tipo_Recurso", "Tipo_Despacho"]].drop_duplicates("Codigo_Planta"),
                      on="Codigo_Planta", how="left")
    base = base.sort_values("GWh", ascending=False)
    c1, c2 = st.columns([2, 1])
    etiquetas = {f"{row.Codigo_Planta} · {str(row.Nombre_Planta)[:34]} ({row.Tecnologia})": row.Codigo_Planta
                 for row in base.itertuples()}
    elegida = c1.selectbox("Planta (ordenadas por energía generada en la ventana)",
                           list(etiquetas), index=0 if etiquetas else None)
    cod = etiquetas.get(elegida)
    if not cod:
        return
    sub = gen[gen["Codigo_Planta"].astype(str) == str(cod)]
    perf = sub.groupby("Hora")["Generacion_kWh"].mean() / 1e3      # kWh/hora → MW medio
    dia = sub.groupby(sub["Fecha"])["Generacion_kWh"].sum() / 1e6  # kWh/día → GWh
    with c2:
        fp = ctx["fp"]
        fp_pl = (fp[fp["Codigo_Planta"].astype(str) == str(cod)] if not fp.empty and "Codigo_Planta" in fp
                 else pd.DataFrame())
        st.metric("Energía en la ventana", f"{float(base.loc[base['Codigo_Planta'].astype(str) == str(cod), 'GWh'].iloc[0]):,.1f} GWh")
        if not fp_pl.empty and "FP_pct" in fp_pl:
            st.metric("Factor de planta", f"{float(fp_pl['FP_pct'].mean()):.1f} %",
                      f"{len(fp_pl)} mes(es) con CEN")
    a, b = st.columns(2)
    fa = _fig(ctx, 280)
    fa.add_trace(go.Bar(x=[f"{h:02d}h" for h in perf.index], y=perf.values, marker_color=AZUL,
                        name="perfil medio"))
    fa.update_layout(title="Perfil horario medio (MW)", xaxis_title=None, yaxis_title="MW", height=280,
                     margin=dict(l=44, r=10, t=42, b=28))
    with a:
        st.plotly_chart(fa, use_container_width=True, config={"displaylogo": False},
                        key=_clave_fig("perfil-planta"))
    fb = _fig(ctx, 280)
    fb.add_trace(go.Scatter(x=list(dia.index), y=list(dia.values), mode="lines+markers",
                            line=dict(color=VERDE, width=2), name="GWh/día"))
    fb.update_layout(title="Energía diaria", xaxis_title=None, yaxis_title="GWh", height=280,
                     margin=dict(l=44, r=10, t=42, b=28))
    with b:
        st.plotly_chart(fb, use_container_width=True, config={"displaylogo": False},
                        key=_clave_fig("energia-planta"))
    st.caption(f"**📖 Explorador de planta — qué muestra y para qué sirve**\n\n"
               f"- **Qué muestra:** el perfil horario medio y la energía diaria de `{cod}` "
               f"({str(base.loc[base['Codigo_Planta'].astype(str) == str(cod), 'Nombre_Planta'].iloc[0])}), "
               f"con su factor de planta cuando hay CEN de la misma planta.\n"
               f"- **Decisión / conclusión:** permite pasar del agregado del mercado a la unidad: si la "
               f"planta corre plana en las horas caras es despacho inflexible (útil); si solo corre en el "
               f"pico, es unidad de precio (su renta depende de que haya sequía).\n"
               f"- **Lente El Niño:** las unidades que suben su producción cuando caen los aportes son las "
               f"que se benefician del episodio; revíselas antes de negociar un contrato de capacidad.")


def explorar_rio_zona(ctx: dict) -> None:
    """Vista por recurso/cuenca (reemplazo del explorador geográfico; sin ipywidgets ni UPME)."""
    dim = ctx["dim_plantas"]
    if dim is None or dim.empty:
        return
    col_group = "Tecnologia" if "Tecnologia" in dim.columns else dim.columns[0]
    grupos = sorted(dim[col_group].dropna().astype(str).unique().tolist())
    c1, c2 = st.columns([1, 2])
    g = c1.selectbox("Agrupar recursos por", [col_group] + [c for c in ("Fuente_Energia", "Tipo_Recurso",
                                                                        "Tipo_Despacho", "Estado")
                                                             if c in dim.columns])
    resumen_g = (dim.groupby(g)[["Codigo_Planta"]].count().rename(columns={"Codigo_Planta": "Recursos"})
                 .sort_values("Recursos", ascending=False).reset_index())
    gen = ctx["gen_enr"]
    if gen is not None and not gen.empty and "Codigo_Planta" in gen:
        tot = gen.groupby("Codigo_Planta")["Generacion_kWh"].sum() / 1e6
        mapa = dim[["Codigo_Planta", g]].drop_duplicates("Codigo_Planta") if g != col_group else \
            dim[[col_group, "Codigo_Planta"]].rename(columns={col_group: g}).drop_duplicates("Codigo_Planta")
        mapa["GWh"] = mapa["Codigo_Planta"].astype(str).map(tot)
        resumen_g = mapa.groupby(g, as_index=False).agg(Recursos=("Codigo_Planta", "nunique"),
                                                        GWh=("GWh", "sum")).sort_values("GWh", ascending=False)
    with c2:
        fig = _fig(ctx, 300)
        fig.add_trace(go.Bar(x=resumen_g[g].astype(str), y=resumen_g["GWh" if "GWh" in resumen_g else "Recursos"],
                             marker_color=CELESTE, name="GWh"))
        fig.update_layout(title="Energía generada por categoría en la ventana", height=300,
                          margin=dict(l=44, r=10, t=42, b=48), yaxis_title="GWh",
                          xaxis_tickangle=-25)
        st.plotly_chart(fig, use_container_width=True,
                           config={"displaylogo": False}, key=_clave_fig("rio-zona"))
        st.dataframe(resumen_g, use_container_width=True, hide_index=True)
    rios = ctx.get("rios", pd.DataFrame())
    if isinstance(rios, pd.DataFrame) and not rios.empty:
        with c1:
            st.markdown("**Ríos / cuencas del catálogo**")
            st.dataframe(rios.filter(like="Code").head(44) if "Code" in rios else rios.head(44),
                         use_container_width=True, hide_index=True, height=220)
            st.caption("`ListadoRios` es solo dimensional (44 filas): sirve para saber qué cuencas "
                       "existen en el modelo de XM. La asignación planta↔río vive en `ListadoRecursos` "
                       "y en el módulo geográfico del notebook (UPME), que requiere `certs/"
                       "upme_bundle.pem` y no forma parte de esta app.")


def comparar_catalogos_historicos(ctx: dict) -> None:
    """Versión Streamlit de `comparar_todos_los_catalogos`: qué cambió entre snapshots."""
    archivos = sorted(RAW_DIR.glob("dim_plantas_*.csv"))
    if len(archivos) < 2:
        st.caption("Aún hay un solo snapshot de `ListadoRecursos` en `data/raw`: la comparación de "
                   "catálogos (altas/bajas de plantas) se activa cuando existan dos fechas distintas.")
        return
    actual = ctx["dim_plantas"]
    filas = []
    for ruta in archivos[:-1]:
        try:
            viejo = preparar_dim_plantas(pd.read_csv(ruta))
        except Exception:                                         # noqa: BLE001
            continue
        a, b = set(actual["Codigo_Planta"].astype(str)), set(viejo["Codigo_Planta"].astype(str))
        filas.append({"snapshot anterior": ruta.stem.replace("dim_plantas_", ""),
                      "plantas anterior": len(b), "plantas hoy": len(a),
                      "altas": len(a - b), "bajas": len(b - a),
                      "códigos nuevos": ", ".join(sorted(a - b)[:8]) + ("…" if len(a - b) > 8 else ""),
                      "desaparecidos": ", ".join(sorted(b - a)[:8]) + ("…" if len(b - a) > 8 else "")})
    if filas:
        st.markdown("**Comparación de catálogos (`ListadoRecursos` en distintas fechas)**")
        st.dataframe(pd.DataFrame(filas), use_container_width=True, hide_index=True)
        st.caption("Sirve para detectar cambios de padrón (plantas nuevas o retiradas) entre una "
                   "ejecución y otra: si aparece una solar grande, el riesgo de precio en el pico de "
                   "la tarde baja marginalmente.")


# ==============================================================================
# Arranque. `APPMANUEL_NO_MAIN=1` permite importar el módulo para pruebas.
# ==============================================================================
if os.environ.get("APPMANUEL_NO_MAIN", "") != "1":
    main()
