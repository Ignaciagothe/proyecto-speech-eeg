"""Paso 8. Tiempo de reacción al fragmento de prueba: normal menos invertida, por idioma (mediana por participante).

    python scripts/08_tiempos_de_reaccion.py   -> results/exploratorio/tiempos_de_reaccion.csv
"""
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
T = pd.read_csv(ROOT / "derived" / "trials.csv")
T = T[T.rt_ms.notna()]
rows = []
for name, q in [("fragmento presente", T[T.present == 1]), ("fragmento ausente", T[T.present == 0])]:
    m = q.groupby(["subject", "cond"]).rt_ms.median().unstack()
    d = {lg: m[lg + "fw"] - m[lg + "bw"] for lg in ["it", "sp", "ja"]}
    d["it_menos_ja"] = d["it"] - d["ja"]
    d["it_menos_sp"] = d["it"] - d["sp"]
    for k, v in d.items():
        t, p = stats.ttest_1samp(v, 0)
        rows.append({"ensayos": name, "contraste": k, "n": len(v), "dif_ms": v.mean(), "t": t, "p": p,
                     "dz": v.mean() / v.std(ddof=1)})
    for c in m.columns:
        rows.append({"ensayos": name, "contraste": f"media {c}", "n": len(m), "dif_ms": m[c].mean()})
R = pd.DataFrame(rows)
R.to_csv(ROOT / "results" / "exploratorio" / "tiempos_de_reaccion.csv", index=False)
print(R.round(3).to_string())
