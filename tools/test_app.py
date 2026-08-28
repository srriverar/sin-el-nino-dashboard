"""Prueba de renderizado real de la app con streamlit.testing (AppTest)."""
import os
import sys
import traceback

os.environ.setdefault("APPMANUEL_SMOKE", "1")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")

at = AppTest.from_file(APP, default_timeout=int(os.environ.get("APPMANUEL_TEST_TIMEOUT", "900")))
at.run()

fallos = []
print("excepciones del script:", len(at.exception))
for e in at.exception:
    fallos.append(str(e.value)[:400])
    print("---- EXCEPCIÓN ----")
    print(str(e.value)[:2500])

for lbl, seq in (("error", at.error), ("warning", at.warning), ("info", at.info),
                 ("success", at.success)):
    for x in seq:
        print(f"[{lbl}] {str(x.value)[:500]}")
print(f"\nwidgets: títulos={len(at.title)} markdown={len(at.markdown)} métricas={len(at.metric)} "
      f"tabs={len(at.tabs)} figuras(plotly)={len(at.get('plotly_chart')) if hasattr(at,'get') else '·'} "
      f"botones={len(at.button)} selectores={len(at.selectbox)}")
print("título:", at.title[0].value if at.title else "—")
for m in at.metric[:8]:
    print(f"  métrica: {m.label} = {m.value} ({m.delta or '·'})")
textos = "\n".join(str(m.value) for m in at.markdown)
for buscado in ("EL NIÑO ESTÁ ACTIVO", "AGOSTO", "v5", "Manuel Fernando Fajardo", "Sergio Rivera",
                "Hallazgos automáticos", "NOAA"):
    print(f"  contiene {buscado!r}: {buscado in textos}")
if not at.title:
    fallos.append("la app no renderizó título")
if "Manuel Fernando Fajardo" not in textos:
    fallos.append("falta el crédito de Manuel Fajardo")
if "Sergio Rivera" not in textos:
    fallos.append("falta el crédito del Prof. Sergio Rivera")

print("\n" + ("❌ HAY FALLOS" if fallos else "✅ APP RENDERIZA SIN EXCEPCIONES"))
sys.exit(1 if fallos else 0)
