#!/usr/bin/env bash
# Reproduce todos los resultados y figuras del informe a partir de los datos crudos.
#
#   PYTHON=.venv/bin/python ./reproducir.sh                 # corre los nueve pasos y los tres cuadernos
#   PYTHON=.venv/bin/python ./reproducir.sh --desde-cero    # antes borra derived/, results/cache y figures/
#
# Requisitos: los datos del curso en data/ (ver data/README.md) y el entorno de requirements.lock.txt.
# Cada paso lee lo que dejó el anterior, por eso el orden importa. Toma unos 20 minutos.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}

if [[ "${1:-}" == "--desde-cero" ]]; then
  # Solo se borra lo que git ignora y este script vuelve a crear. Las tablas versionadas de results/ se
  # sobrescriben al correr, así que `git status` muestra al final si alguna cifra cambió.
  rm -rf derived figures results/cache results/ensayo_en_seco results/exploratorio/lmm
  rm -f results/envolvente_por_ensayo.csv results/medidas_por_ensayo.csv results/medidas_por_frase.csv results/exploratorio/dir_s*.csv \
        results/exploratorio/audio_window.csv results/exploratorio/isc_sym.csv
fi

paso() { echo; echo "=== $(date +%H:%M:%S)  $* ==="; }

# Los scripts dibujan sin abrir ventanas (Agg); los cuadernos no, para que guarden sus gráficos dentro del archivo.
export MPLBACKEND=Agg
# Los cuadernos se ejecutan con el mismo Python que los scripts y no con otro kernel registrado en la cuenta.
export JUPYTER_PREFER_ENV_PATH=1
cuaderno() {
  paso "cuaderno $1"
  env -u MPLBACKEND "$PY" -m nbconvert --to notebook --execute --inplace "notebooks/$1.ipynb"
}

paso "01 preparar datos";          "$PY" scripts/01_preparar_datos.py
paso "02 validación previa";       "$PY" scripts/02_validacion_previa.py
paso "03 medidas por ensayo";      "$PY" scripts/03_medidas_por_ensayo.py
paso "04 ISC por idioma";          "$PY" scripts/04_isc_por_idioma.py
paso "05 ventana y envolvente";    "$PY" scripts/05_ventana_y_envolvente.py
paso "06 ISC en el tiempo";        "$PY" scripts/06_isc_en_el_tiempo.py
cuaderno 01_revision_de_datos      # figuras 2 y 3; deja derived/notebooks/, que usan el paso 07 y los otros cuadernos
paso "07 mapas y componentes";     "$PY" scripts/07_mapas_y_componentes.py
paso "08 tiempos de reacción";     "$PY" scripts/08_tiempos_de_reaccion.py
paso "09 figuras";                 "$PY" scripts/09_figuras.py
cuaderno 02_exploracion_de_medidas # figura 4b
cuaderno 03_topografias            # figuras 4a y 9

paso "listo: tablas en results/, figuras en figures/"
