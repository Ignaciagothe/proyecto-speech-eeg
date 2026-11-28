# Sincronía entre oyentes ante habla normal e invertida

Código y resultados del informe «Sincronía cerebral entre oyentes ante habla normal e invertida en el idioma
nativo y en idiomas desconocidos», de María Ignacia Gothe. Es el informe final del proyecto del curso IIC3800
(Pontificia Universidad Católica de Chile, profesores Marcela Peña y Mircea Petrache), entregado el 27 de
noviembre de 2026. El PDF está en [`informe/`](informe/mgothe_informe_eeg_speech.pdf).

Diecinueve adultos nativos de italiano escucharon frases en italiano, español y japonés, cada una en versión
normal e invertida, mientras se registraba su EEG. Medimos cuánto se parecen las respuestas de distintos
oyentes a una misma frase (sincronía entre oyentes, ISC). La frase normal sincroniza a los oyentes casi el
doble que la invertida, pero solo en italiano, y un modelo del sonido no lo explica.

## Qué hay aquí

```
informe/        el PDF entregado, su fuente en LaTeX y las diez figuras
scripts/        el análisis, en nueve pasos numerados
notebooks/      tres cuadernos de revisión de los datos y el cuaderno del avance
eeg_habla/      funciones que comparten scripts y cuadernos
results/        tablas de resultados
docs/           el plan de análisis
tests/          una prueba del modelo mixto con datos simulados
data/           vacía; explica cómo conseguir los datos
reproducir.sh   corre todo en orden
```

Los datos no están en el repositorio. Son registros de personas y se entregaron solo para el curso, así que
tampoco se incluye nada calculado por ensayo o por participante: `results/` trae únicamente tablas de
estadísticos. Lo demás se genera al correr el código, en `derived/` y `figures/`.

## Cómo correrlo

Hace falta Python 3.14. Con [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.14 .venv
```

```bash
uv pip install --python .venv/bin/python -r requirements.lock.txt
```

Después hay que poner el EEG en `data/eeg_original/` y los audios en `data/audio_raw/`
(ver [`data/README.md`](data/README.md)) y correr:

```bash
PYTHON=.venv/bin/python ./reproducir.sh
```

Tarda unos 20 minutos. Los pasos también se pueden correr uno por uno, en orden, por ejemplo
`.venv/bin/python scripts/04_isc_por_idioma.py`. Varios guardan cálculos largos y los reutilizan la vez
siguiente; `./reproducir.sh --desde-cero` los borra antes de empezar.

El informe se compila con `latexmk -pdf mgothe_informe_eeg_speech.tex` dentro de `informe/`.

## Qué hace cada paso

| Paso | Qué hace | Dónde aparece en el informe |
|---|---|---|
| `01_preparar_datos.py` | Lee el EEG y los audios y deja la tabla de ensayos, las épocas y los rasgos acústicos | Métodos |
| `02_validacion_previa.py` | Elige los parámetros con todas las condiciones juntas | ISC media (0,052) |
| `03_medidas_por_ensayo.py` | ISC, ISC residual y reconstrucción de la envolvente de cada ensayo | Métodos |
| `04_isc_por_idioma.py` | Modelo mixto: frase normal contra invertida en cada idioma | Tabla 1 |
| `05_ventana_y_envolvente.py` | Lo mismo con una ventana simétrica y con la envolvente | Comprobaciones de la hipótesis categórica |
| `06_isc_en_el_tiempo.py` | ISC en ventanas de 1 s a lo largo de la frase | Hipótesis temporal |
| `07_mapas_y_componentes.py` | Mapas de potenciales evocados e ISC por combinación de electrodos | Hipótesis espacial, figura 8 |
| `08_tiempos_de_reaccion.py` | Tiempos de reacción por idioma | Revisión de los datos |
| `09_figuras.py` | Dibuja las figuras 1, 5, 6 y 7 | |

Las otras figuras salen de los cuadernos: la 2 y la 3 de `01_revision_de_datos`, la 4b de
`02_exploracion_de_medidas`, y la 4a y la 9 de `03_topografias`. En `informe/figuras/` están todas con su
número. Las tres que vienen de cuadernos como PNG están recortadas, porque traían un título que en el informe
va en el pie de figura.

`reproducir.sh` ejecuta el cuaderno 01 antes del paso 07, que usa las épocas que ese cuaderno guarda.

## Resultados

`results/principal/` tiene el análisis planificado: `modelo_mixto_isc.csv` son las medias y contrastes de la
tabla 1, `modelo_mixto_variantes.csv` las diez variantes y `modelo_mixto_envolvente.csv` la reconstrucción de
la envolvente. `results/exploratorio/` tiene lo que se agregó después: ventana simétrica, curso temporal,
mapas, componentes y tiempos de reacción. Las cifras del texto del informe se copiaron a mano de estas tablas.

## El avance

La sección «Punto de partida» del informe resume el avance que se entregó el 23 de noviembre. Su cuaderno está
en `notebooks/avance/`, ya ejecutado, con las tablas que produjo. No forma parte de `reproducir.sh`: está
hecho para Google Colab, lee otro archivo de datos (`datos_proyecto.npz`) y necesita `scikit-learn` y `torch`.
De ahí solo se toma `tabla_ejes.csv` para dibujar la figura 5.

## Cómo se comprobó

El informe se entregó con el código repartido en 21 scripts. Para este repositorio los agrupamos en nueve y
cambiamos nombres de archivos, sin tocar los cálculos. Después corrimos todo desde los datos crudos y
comparamos con los resultados originales: las tablas coinciden (la mayor diferencia es 1,25 × 10⁻⁶, en el
modelo mixto del paso 05) y las figuras 1, 2, 3, 4, 6 y 9 salen idénticas píxel a píxel. Las figuras 5, 7 y 8
tienen los mismos datos con otra tipografía, porque las originales se dibujaron en otro computador. El `.tex`
compila con el mismo texto del PDF entregado.

`results/principal/info_de_la_corrida.json` guarda el commit con que se corrió el paso 04.

## Notas

El plan de análisis, escrito antes de comparar condiciones, está en [`docs/plan_de_analisis.md`](docs/plan_de_analisis.md).
Ahí se explica qué parte del informe estaba planificada y qué parte es exploratoria.

Quedaron fuera del repositorio algunos análisis que no entraron al informe: una réplica con datos públicos y
uno de la banda alfa.

Como dice el anexo del informe, se usó un asistente de inteligencia artificial (Claude, de Anthropic) como
apoyo en la programación, las figuras y la redacción. La autora revisó los resultados y el texto y es
responsable de su contenido.
