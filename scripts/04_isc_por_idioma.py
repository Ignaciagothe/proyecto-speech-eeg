"""Paso 4. Hipótesis categórica: ¿la frase normal sincroniza más que la invertida, y en qué idiomas?

    python scripts/04_isc_por_idioma.py             # el análisis                              -> results/principal/
    python scripts/04_isc_por_idioma.py --blind     # ensayo en seco con las medidas barajadas -> results/ensayo_en_seco/

Modelo lineal mixto sobre los ensayos (eeg_habla/modelo_mixto.py) y pruebas por participante, según
docs/plan_de_analisis.md. Escribe en results/principal/: modelo_mixto_isc.csv (medias por condición y
contrastes de la ISC y la ISC residual, Tabla 1 y Figura 6), modelo_mixto_variantes.csv (las variantes del
análisis), modelo_mixto_envolvente.csv (reconstrucción de la envolvente), pruebas_por_participante.csv,
pruebas_por_frase.csv, medias_por_participante.csv, tabla_de_frases.csv e info_de_la_corrida.json (commit de
git con que se corrió).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eeg_habla import modelo_mixto as lmm  # noqa: E402
from eeg_habla.config import RESULTS, ROOT, SEED  # noqa: E402
from eeg_habla.datos import load_trials  # noqa: E402

BLIND = "--blind" in sys.argv
OUT = RESULTS / ("ensayo_en_seco" if BLIND else "principal")
OUT.mkdir(parents=True, exist_ok=True)
PLAN1_TERMS = ["participant", "participant:direction", "sentence"]          # términos de error del modelo alternativo
rng = np.random.default_rng(SEED + 5)

# ------------------------------------------------------------------------------------------------ tabla
S = pd.read_csv(RESULTS / "medidas_por_ensayo.csv")
T = load_trials()
T = T[T.kept == 1]
D = T[["subject", "trial", "cond", "lg", "rev", "rt_ms", "speaker"]].merge(S, on=["subject", "trial"],
                                                                         validate="one_to_one")
stim = pd.read_csv(RESULTS / "medidas_por_frase.csv")
D = D.merge(stim[["stem", "dur", "asym"]], on="stem")
D["language"], D["direction"] = D.lg, np.where(D.rev == 1, "bw", "fw")
D["log_rt"] = np.where(D.rt_ms.between(150, 5000), np.log(D.rt_ms.clip(lower=1)), np.nan)
for c in [c for c in D.columns if c.startswith("r_")]:                     # puntajes del decodificador de la envolvente a z de Fisher
    D["z" + c[1:]] = np.arctanh(D[c])
D["z_gen_diff"] = D.z_gen_delta - D.z_gen_theta

score_cols = [c for c in D.columns if c not in ("subject", "trial", "cond", "lg", "rev", "rt_ms", "speaker", "stem",
                                                "sid", "fold", "dur", "asym", "language", "direction", "n_others")]
if BLIND:                    # cada bloque de medidas pasa a un ensayo al azar del mismo participante
    for _, idx in D.groupby("subject").groups.items():
        D.loc[idx, score_cols] = D.loc[rng.permutation(idx), score_cols].values
    print("BLIND: all scores permuted across trials within each participant. Nothing below is a result.")
else:
    print("UNBLINDED: this is the planned analysis.")

git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=ROOT).stdout.strip()
info = {"blind": BLIND, "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
        "n_trials": int(len(D)), "n_participants": int(D.subject.nunique())}
pooled = lambda col: float(D.groupby("subject")[col].mean().mean())
info["pooled"] = {c: pooled(c) for c in ["isc", "isc_res_pos", "isc_res_ac", "enc_pos", "enc_ac", "gain_ac",
                                         "z_gen_delta", "z_gen_theta"]}
info["sesoi"] = {"A_isc": 0.5 * info["pooled"]["isc"], "B_isc_res_ac": 0.5 * info["pooled"]["isc_res_ac"]}


# ------------------------------------------------------------------------------------- auxiliares para las tablas
def run(jobs):
    """jobs: lista de (etiqueta del análisis, columna, argumentos para lmm.fit). Devuelve todos los contrastes de todos los ajustes."""
    parts = []
    for label, column, kw in jobs:
        table = kw.pop("table", D)
        parts.append(lmm.fit(table, column, analysis=label, **kw))
        print("  fitted", label, column, flush=True)
    return pd.concat(parts, ignore_index=True)


def participant_rows(measures, names):
    rows = []
    for m in measures:
        for name in names:
            x = lmm.participant_contrast(D, m, lmm.CONTRASTS[name])
            rows.append({"measure": m, "contrast": name, **lmm.participant_test(x, rng)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 1. análisis confirmatorio
MAIN = ["isc", "isc_res_pos", "isc_res_ac", "enc_ac", "gain_ac"]
print("main measures")
main = run([("main", m, {}) for m in MAIN])
main.to_csv(OUT / "modelo_mixto_isc.csv", index=False)

print("plan-1 hypotheses (H1-H3): model of plan 1 and model of plan 2")
PLAN1 = ["z_gen_delta", "z_gen_theta", "z_gen_diff", "z_dir_delta", "z_dir_theta", "z_fix_delta", "z_fix_theta",
         "z_fwd_delta", "z_fwd_theta"]
p1 = run([("plan-1 model", m, {"terms": PLAN1_TERMS}) for m in PLAN1[:3]]
         + [("plan-2 model", m, {}) for m in PLAN1])
p1.to_csv(OUT / "modelo_mixto_envolvente.csv", index=False)

# ------------------------------------------------------------------------------------- 2. sensibilidad
print("sensitivity analyses of the two confirmatory tests")
core = D[~D.subject.isin(["s02", "s17", "s20"])]
sens = []
for m in ("isc", "isc_res_ac"):
    fix = {"isc": "isc_fix", "isc_res_ac": "isc_res_ac_fix"}[m]
    pair = {"isc": "isc_pair", "isc_res_ac": "isc_res_ac_pair"}[m]
    sens += [(f"{m} | 1 fixed window 0.5-2.0 s", fix, {}),
             (f"{m} | 2 without s02, s17, s20", m, {"table": core}),
             (f"{m} | 3 mean pairwise ISC", pair, {}),
             (f"{m} | 4 number of other listeners as covariate", m, {"covariates": ("dur", "n_others")}),
             (f"{m} | 5 pre-stimulus alpha and log RT as covariates", m,
              {"covariates": ("dur", "prestim_alpha", "log_rt")}),
             (f"{m} | 6 envelope edge asymmetry as covariate", m, {"covariates": ("dur", "asym")}),
             (f"{m} | 7 error terms of plan 1", m, {"terms": PLAN1_TERMS})]
    stem = "isc" if m == "isc" else "isc_res_ac"
    sens += [(f"{m} | 8 component {d} only", f"{stem}_c{d}", {}) for d in (1, 2, 3)]
sens = run(sens)
sens.to_csv(OUT / "modelo_mixto_variantes.csv", index=False)

# --------------------------------------------------------------------- 3. pruebas por participante
print("participant-level tests")
names = ["delta_it", "delta_sp", "delta_ja", "it_minus_ja", "sp_minus_ja", "it_minus_sp", "direction_main",
         "grand_mean"]
measures = MAIN + PLAN1[:3]
part = participant_rows(measures, names)
part.to_csv(OUT / "pruebas_por_participante.csv", index=False)
cells = pd.concat([lmm.cell_means(D, m).assign(measure=m) for m in measures])
cells.reset_index().to_csv(OUT / "medias_por_participante.csv", index=False)

# parte de la ventaja de la frase normal que sobrevive al quitar la predicción de cada modelo (bootstrap sobre participantes)
def share(measure_total, measure_res, contrast, n_boot=5000):
    a = lmm.participant_contrast(D, measure_total, lmm.CONTRASTS[contrast])
    b = lmm.participant_contrast(D, measure_res, lmm.CONTRASTS[contrast]).reindex(a.index)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    boot = 1 - b.values[idx].mean(1) / a.values[idx].mean(1)
    return {"total": float(a.mean()), "residual": float(b.mean()), "share_explained": float(1 - b.mean() / a.mean()),
            "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5))}


info["share"] = {c: share("isc_res_pos", "isc_res_ac", c) for c in ("delta_ja", "delta_it", "delta_sp", "direction_main")}

# ------------------------------------------------------------------------------ 4. por frase (estímulos)
design = T.drop_duplicates("stem")[["stem", "sid", "lg", "rev", "cond"]]
stim = stim.merge(design, on="stem")
if BLIND:
    num = [c for c in stim.columns if c.startswith(("grp_", "pred_sd"))]
    stim[num] = stim[num].values[rng.permutation(len(stim))]
wide = stim.pivot(index="sid", columns="rev", values=["pred_sd_ac", "grp_ac", "grp_pos", "asym"])
items = []
for lg in ("it", "sp", "ja"):
    ids = design[(design.lg == lg)].sid.unique()
    for col in ("pred_sd_ac", "grp_ac", "asym"):
        d = (wide[col][0] - wide[col][1]).loc[ids]
        t, p = stats.ttest_1samp(d, 0)
        items.append({"language": lg, "measure": col, "fw_mean": float(wide[col][0].loc[ids].mean()),
                      "bw_mean": float(wide[col][1].loc[ids].mean()), "diff": float(d.mean()),
                      "d_z": float(d.mean() / d.std(ddof=1)), "t": float(t), "p": float(p), "n_sentences": len(d)})
pd.DataFrame(items).to_csv(OUT / "pruebas_por_frase.csv", index=False)
stim.to_csv(OUT / "tabla_de_frases.csv", index=False)

(OUT / "info_de_la_corrida.json").write_text(json.dumps(info, indent=1))

# --------------------------------------------------------------------------------------------- resumen
show = lambda t, m, cs: t[(t.measure == m) & t.contrast.isin(cs)][["measure", "contrast", "estimate", "se", "t", "p",
                                                                   "lo", "hi"]].round(4).to_string(index=False)
print("\nCONFIRMATORY A: forward - backward ISC in Japanese")
print(show(main, "isc", ["delta_ja"]))
print("CONFIRMATORY B: (Italian - Japanese) forward advantage of the residual ISC")
print(show(main, "isc_res_ac", ["it_minus_ja"]))
print("smallest effects of interest:", {k: round(v, 4) for k, v in info["sesoi"].items()})
print("written to", OUT)
