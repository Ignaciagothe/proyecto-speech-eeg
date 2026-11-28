"""Pruebas del modelo mixto con datos simulados de parámetros conocidos (no se usa ninguna medida real).

    python tests/test_modelo_mixto.py [N_RECUPERACION [N_NULA]]

Primero, recuperación: se simulan datos sobre la estructura real de ensayos (19 participantes x 216 estímulos,
con los ensayos perdidos reales), con componentes de varianza conocidos y una interacción idioma x dirección
de 0,020. El modelo debería devolver cerca de 0,020, su intervalo de confianza debería cubrirla con la
frecuencia nominal y los componentes de varianza deberían recuperarse.

Segundo, falsos positivos: con variabilidad por participante de la interacción y sin efecto real, el modelo
completo debería rechazar cerca del 5 %. Al lado se muestra el modelo sin el término participante por
condición.

Tercero, el factor de Bayes se compara con un cálculo independiente (integrando la verosimilitud t no central
sobre una previa de Cauchy para el tamaño del efecto).
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eeg_habla import modelo_mixto as lmm  # noqa: E402
from eeg_habla.datos import load_trials  # noqa: E402

T = load_trials()
T = T[T.kept == 1].copy()
T["language"], T["direction"] = T.lg, np.where(T.rev == 1, "bw", "fw")
T["dur"] = 2.8 + 0.1 * np.random.default_rng(0).standard_normal(len(T))
KEYS = {"participant": T.subject, "participant:language": T.subject + ":" + T.language,
        "participant:direction": T.subject + ":" + T.direction, "participant:cell": T.subject + ":" + T.cond,
        "sentence": T.sid, "stimulus": T.sid + ":" + T.direction}
TRUE_SD = {"participant": .02, "participant:language": .01, "participant:direction": .015,
           "participant:cell": .012, "sentence": .01, "stimulus": .02}
RESID = 0.15


def simulate(rng, means):
    y = T.cond.map(means).values + RESID * rng.standard_normal(len(T))
    for k, s in TRUE_SD.items():
        levels = KEYS[k].unique()
        y = y + KEYS[k].map(dict(zip(levels, s * rng.standard_normal(len(levels))))).values
    return y


if __name__ == "__main__":
    n_rec = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    n_null = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    rng = np.random.default_rng(42)

    planted = {"itfw": .06, "itbw": .03, "spfw": .05, "spbw": .03, "jafw": .04, "jabw": .03}
    est, cover, sds, t0 = [], [], [], time.time()
    for _ in range(n_rec):
        T["y"] = simulate(rng, planted)
        res = lmm.fit(T, "y").set_index("contrast")
        r = res.loc["it_minus_ja"]
        est.append(r.estimate)
        cover.append(r.lo <= 0.02 <= r.hi)
        sds.append([res.iloc[0][f"sd_{k}"] for k in TRUE_SD] + [res.iloc[0].sd_residual])
    print(f"1. recovery ({n_rec} simulations, {(time.time() - t0) / n_rec:.1f} s per fit)")
    print(f"   planted contrast 0.0200 | mean estimate {np.mean(est):.4f} | SD of estimates {np.std(est):.4f} "
          f"| mean model SE {r.se:.4f} | 95% CI covers {sum(cover)}/{n_rec}")
    print("   true SDs     ", list(TRUE_SD.values()) + [RESID])
    print("   estimated SDs", np.round(np.mean(sds, 0), 4).tolist())

    flat = {c: .04 for c in lmm.CELLS}
    full, simple = [], []
    for _ in range(n_null):
        T["y"] = simulate(rng, flat)
        full.append(lmm.fit(T, "y").set_index("contrast").loc["it_minus_ja", "p"] < .05)
        simple.append(lmm.fit(T, "y", terms=["participant", "participant:direction", "sentence"])
                      .set_index("contrast").loc["it_minus_ja", "p"] < .05)
    print(f"2. false positives at alpha = .05 over {n_null} null simulations: full model {np.mean(full):.3f}, "
          f"model without participant-by-condition and stimulus terms {np.mean(simple):.3f}")

    from scipy import integrate, stats
    n, r0 = 19, np.sqrt(2) / 2
    for t in (0.0, 1.5, 3.0):
        direct = integrate.quad(lambda d: stats.nct.pdf(t, n - 1, d * np.sqrt(n)) * stats.cauchy.pdf(d, 0, r0),
                                -np.inf, np.inf)[0] / stats.t.pdf(t, n - 1)
        print(f"3. JZS Bayes factor, n = 19, t = {t}: {lmm.jzs_bf10(t, n):.4f} (independent integral {direct:.4f})")
