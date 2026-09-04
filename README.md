# 🌊 Sin el Niño · tablero operativo del mercado eléctrico colombiano

Aplicación **Streamlit autocontenida** que ejecuta, en vivo y desde cero, todo el pipeline del notebook
`01_ETL_exploracion_v1.ipynb` (212 celdas, v1 → v4) sobre la API pública de **XM Bienda**
(`https://servapibi.xm.com.co`) y el índice **ONI de NOAA/CPC**: extracción → ETL → modelo analítico →
31 figuras Plotly, **cada una con su leyenda** (qué muestra, qué decisión permite y qué significa bajo
El Niño).

| Capa | Contenido | Autor del notebook |
|---|---|---|
| v1 | Catálogos maestros (`ListadoRecursos/Agentes/Rios`), `dim_plantas`, EDA por tecnología | Manuel Fernando Fajardo Rodríguez |
| v2 | `fact_*`, `gen_enriquecida`, `sistema_h`, `resumen_diario`, balance/precio/perfiles/matrices | Manuel Fernando Fajardo Rodríguez |
| v3 | CEN, margen de reserva, factor de planta, emisiones/intensidad, **análisis ENSO** (ONI, eventos, lag, boxplots) | Prof. Sergio Rivera, PhD |
| v4 | Indisponibilidad, reservas, costo marginal y ENSO económico | Prof. Sergio Rivera, PhD |
| v4.2 | Pestaña Precios Nodales | Libardo Acero Garcia, MSc, MSc, MSc |

## 1 · Estructura del proyecto

```
C:\AppManuel\
├── app.py                    ← todo el tablero (datos + ETL + figuras + UI)
├── Iniciar_Dashboard.bat     ← doble clic para arrancar en Windows (activa .venv + streamlit run)
├── requirements.txt
├── .streamlit\config.toml    ← tema y puerto
├── certs\                    ← (opcional) upme_bundle.pem para TLS intermediado / UPME
├── data\
│   ├── raw\                  ← caché de las descargas de XM (CSV por métrica y ventana)
│   ├── processed\            ← exportaciones y figuras
│   └── reference\            ← serie ONI, Niño1+2/3.4, nino_mensual y v4_mensual (versionadas)
├── src\                      ← (opcional) módulos propios; el notebook los tenía aquí
└── tools\
    ├── build_seeds.py        ← regenera data\reference cuando se desactualice (1 comando)
    ├── smoke_test.py         ← ejecuta el pipeline + las 31 figuras y reporta fallos
    ├── test_app.py           ← renderiza la app con streamlit.testing (AppTest)
    ├── probe_units.py / probe_emisiones.py / probe_cen.py   ← chequeos de unidades
```

No hay que crear nada a mano: si `data\*` no existe, `app.py` lo crea al arrancar
(en Streamlit Cloud, donde el disco es de solo lectura, la app degrada con aviso y usa la memoria).

## 2 · Arranque local (Windows, `cmd`)

```bat
cd /d C:\AppManuel
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

> **⚠️ No uses `python app.py`.** Ese comando ejecuta el archivo "en crudo" (*bare mode*): no hay
> servidor ni sesión, los widgets no responden y la consola se llena de avisos
> `missing ScriptRunContext`. El comando de Streamlit es **`streamlit run app.py`** (la app ahora
> te lo recuerda y se detiene sola si te equivocas). Si quieres doble clic en vez de `cmd`,
> usa el archivo **`Iniciar_Dashboard.bat`** de esta carpeta: activa el `.venv` y ejecuta lo correcto.

```bat
start "" http://localhost:8501
```

Abre <http://localhost:8501>. Primera carga: ~20-60 s (14 consultas de la ventana + la siembra
del Niño si `data\reference` está vacío). Después, la caché de `data\raw` hace que arranque en segundos.

**No necesitas `data\reference` para arrancar.** La app funciona con solo `app.py`: si faltan las
series de referencia, siembra los últimos 4 meses de `PorcApor`, `PorcVoluUtilDiar` y
`PPPrecBolsNaci` desde la API y los deja cacheados. Con `tools\build_seeds.py nino` (o `all`)
obtienes la historia completa 2015→ y el arranque es instantáneo.

### Verificar antes de publicar

```bat
python tools\smoke_test.py                 :: pipeline + 31 figuras (usa la API real)
set APPMANUEL_SMOKE_MODE=cache&& python tools\smoke_test.py   :: igual, sin red (solo caché)
python tools\test_app.py                   :: renderiza la app con AppTest (sin navegador)
```

### Regenerar las series de referencia (se recomienda 1 vez al mes)

```bat
python tools\build_seeds.py all
```

Tarda unos minutos (140 meses × 3 métricas, en paralelo). Deja `data\reference\*.csv` al día:
`oni_noaa.csv` (NOAA), `nino34_mensual.csv` (Niño1+2/3/4/3.4), `nino_mensual.csv` (2015→) y
`v4_mensual.csv` (demanda, DemaMax, CEN y costo marginal 2016→).

### Variables de entorno útiles

| Variable | Efecto |
|---|---|
| `APP_MANUEL_HOME` | raíz de datos alternativa (por defecto: carpeta de `app.py`, o `C:\AppManuel`) |
| `APPMANUEL_NO_MAIN=1` | importa `app.py` como librería sin levantar la UI (para pruebas) |
| `APPMANUEL_BARE=1` | permite `python app.py` como *refresco de datos* sin interfaz (sin UI, sin widgets) |
| `APP_MANUEL_NINO_MESES` | meses que se bajan para sembrar la serie del Niño si falta la semilla (1-24, por defecto 4) |
| `APPMANUEL_FORCE_DEMO=1` | fuerza el modo sin red (usa solo caché/referencia) |
| `SSL_CERT_FILE` | bundle CA si tu red hace inspección TLS (corp/VPN) |
| `SEED_V4_START` / `SEED_HISTORIC_START` / `SEED_WORKERS` | ventana y paralelismo de `tools\build_seeds.py` |

### Si algo falla, mira esta tabla

| Lo que ves en la consola | Qué significa / qué hacer |
|---|---|
| `missing ScriptRunContext` (muchos) y `Warning: to view this Streamlit app on a browser` | Ejecutaste `python app.py`. Usa `streamlit run app.py`. |
| `No se pudo completar la extracción: HTTPError 503` | La API de XM está saturada. Reintenta en 1-2 min o pon **💾 Solo caché**. |
| `Sin semilla offline` / pestañas vacías en modo 📦 | Faltan los CSV de `data\reference`. Ejecuta `python tools\build_seeds.py all` o usa **🔄 Auto**. |
| `SSLCertVerificationError` / `unable to get local issuer certificate` | Tu red inspecciona TLS: coloca `certs\upme_bundle.pem` o define `SSL_CERT_FILE`. |
| `'python' no se reconoce` | Usa `py` en lugar de `python`, o revisa que el `.venv` esté activado (debe verse `(.venv)` en el prompt). |
| `NameError` / `AttributeError` en el arranque | Copiaste un `app.py` viejo: vuelve a copiar el actual (estos tres bugs están corregidos aquí). |
| Arranque lento la primera vez | Normal: 14 consultas + siembra ENSO. La segunda vez usa `data\raw` y tarda segundos. |

## 3 · Publicar en GitHub (`cmd`)

```bat
cd /d C:\AppManuel
git init
git add .gitignore app.py requirements.txt README.md .streamlit data\reference tools
git status                      :: revisa que NO entren data\raw\*.csv ni certs\*.pem
git commit -m "Tablero Sin el Niño (Streamlit): XM + ETL + ENSO, v1-v4 del notebook"
git branch -M main
git remote add origin https://github.com/<tu-usuario>/sin-el-nino-dashboard.git
git push -u origin main
```

Si aún no existe el repo en GitHub: **New repository** → nombre `sin-el-nino-dashboard`, **privado o
público** (público si vas a usar Streamlit Cloud con el plan gratis), **sin README** → copia la URL y
úsala en `git remote add`. Para una app pública, deja el repo público para
que Streamlit Cloud pueda leerlo.

## 4 · Desplegar en la web (Streamlit Cloud, gratis)

1. Entra a <https://share.streamlit.io> → **Add new app** → **Blank app** → conecta tu repo y la rama `main`.
2. **App entry point**: `app.py`. **Python version**: `3.11` o superior.
3. En *Advanced settings* deja que instale `requirements.txt` (no añadas nada más).
4. **Deploy**. Log → debe terminar en `You can now view your Streamlit app`. La app detecta que el
   disco es de solo lectura: funciona con lo que hay en `data\reference` y, si la plataforma permite
   salida a internet (Sí en Community Cloud), descarga de XM en cada arranque y cachea en memoria.
5. Si prefieres otro proveedor (Render/Fly), el comando de arranque es:
   `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`

### Si la app no carga datos en la nube

* La API de XM **no** requiere token, pero sí salida HTTPS saliente a `servapibi.xm.com.co:443`.
* Cambia el selector lateral **Modo de datos** a `Solo referencia` para una demo instantánea con la
  serie ENSO versionada en el repo (las pestañas de mercado quedarán vacías, con aviso explícito).
* Para forzar datos frescos: `Forzar descarga API` + botón **♻️ Recargar**.

## 5 · Qué hace exactamente la app en cada arranque

1. Fija la ventana **último mes cerrado** (`D-1` hacia atrás 31 días por defecto) y **sondea** cada
   métrica: si XM aún no publicó la ventana, retrocede mes a mes (hasta 14) hasta encontrar datos —
   así conviven `Gene` (D-2) con `DemaMaxPot` (2-6 semanas de rezago) sin huecos falsos.
2. Descarga en **bloques ≤ 31 días** (límite duro de la API) con 4 reintentos exponenciales por
   bloque, y guarda cada resultado en `data\raw\{metrica}_{inicio}_{fin}.csv`.
3. Transforma el formato ancho (`Values_Hour01…24`) al modelo dimensional: `fact_generacion`,
   `dim_plantas`, `gen_enriquecida`, `sistema_h` (único por Timestamp, con verificación de integridad),
   `resumen_diario` (balance, participación térmica, precio ponderado/banda, embalses, escasez).
4. v3/v4: CEN por tecnología y planta, margen de reserva (banda crítica 15 %), factor de planta,
   emisiones e intensidad (con `factorEmisionCO2e` de XM), indisponibilidad y matriz de cruce.
5. ENSO: ONI + Niño1+2/3.4 de NOAA, fase por mes, detección de eventos (≥5 meses), rezagos 0-12 meses,
   tabla de impacto por fase y **semáforo del episodio activo** (hoy: El Niño iniciado en la primavera
   de 2026 y en fortalecimiento en **agosto de 2026**, con el aviso NOAA/CPC del 13-ago-2026 citado).
6. Exporta todas las tablas a CSV (botones de descarga en 📚 Datos) y deja la **bitácora** de la
   ejecución visible, como el `bitacora()` del notebook.

## 6 · Autoría y créditos

* **Manuel Fernando Fajardo Rodríguez** — Senior Electrical Engineer, Power Systems & Data Science;
  Maestría en Ingeniería Eléctrica, Universidad Nacional de Colombia. Autor de las celdas **v1 y v2**
  (Secciones 0-6 y Anexos), originadas en
  [`mffajardor/solar-generation-colombia-dash`](https://github.com/mffajardor/solar-generation-colombia-dash).
* **Prof. Sergio Rivera, PhD, SMIEEE** — Profesor Titular y ex-Director del Departamento de Ingeniería
  Eléctrica y Electrónica, UNAL. Ing. Eléctrico UNAL (2001), Especialista en Distribución (2004),
  PhD (Instituto de Energía Eléctrica, UNSJ, 2011); Postdoc Associate en MIT (2013-14), Postdoctoral
  Fellow en Masdar Institute (2014), Fulbright Visiting Scholar en la Universidad de Florida y Gambrinus
  Fellow en TU Dortmund. Autor de las celdas **v3 y v4** (Secciones 7-12): capacidad, factor de planta,
  emisiones, fenómeno El Niño/La Niña, indisponibilidad, margen y costo marginal.
* **Libardo Acero García** —Desarrollador de la Parte de Precios Nodales (pestaña 🕸️) · Doctorando, UNAL
Ingeniero eléctrico, docente y especialista en regulación energética en Colombia. Se desempeña como asesor de la Comisión de Regulación de Energía y Gas (CREG) y cursa el doctorado en la Universidad Nacional de Colombia (UNAL).
Formación: Maestría en Ciencias Económicas · Maestría en Ingeniería - Ingeniería Eléctrica · Magíster en Finanzas.
Autor del módulo de precios nodales: red y oferta calibradas con datos de XM, LMP por nodo con pérdidas y congestión, las cuatro reglas de liquidación, capa estocástica de recurso y demanda con desconexión voluntaria, almacenamiento y su EMS, coberturas (VaR-GARCH y varianza mínima) y el juego de agentes que aprende por refuerzo.
* **v5 (previsto):** ventana arbitraria (`fecha_inicio`/`fecha_fin`), comparación entre dos periodos y
  informe exportable. La capa de datos ya está preparada (bloques ≤31 d, caché y dimensiones
  reconstruidas por periodo); solo falta cambiar el selector de días por dos `st.date_input`.

**Fuentes:** XM S.A. E.S.P. — API pública de Bienda · NOAA CPC (`oni.ascii.txt`,
`ersst5.nino.mth.91-20.ascii`) · avisos ENSO de CPC (13-ago-2026) e IRI (19-ago-2026).
