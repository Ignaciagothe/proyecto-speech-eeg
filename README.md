## Sincronía entre oyentes ante habla normal e invertida

Código y resultados del proyecto final del curso IIC3800.
27 de noviembre de 2026. El informe está en [`informe/`](informe/mgothe_informe_eeg_speech.pdf).

Diecinueve adultos nativos de italiano escucharon frases en italiano, español y japonés, cada una en versión
normal e invertida, mientras se registraba su EEG. Medimos cuánto se parecen las respuestas de distintos
oyentes a una misma frase (sincronía entre oyentes, ISC). La frase normal sincroniza a los oyentes casi el
doble que la invertida, pero solo en italiano, y un modelo del sonido no lo explica.

### contenido 

```
informe/        el PDF entregado, su fuente en LaTeX y las diez figuras
scripts/        el análisis, en nueve pasos numerados
notebooks/      tres cuadernos de revisión de los datos y el cuaderno del avance
eeg_habla/      funciones que comparten scripts y cuadernos
results/        tablas de resultados
tests/          una prueba del modelo mixto con datos simulados
data/           vacía; explica cómo conseguir los datos
reproducir.sh   corre todo en orden
```

Los datos no están en el repositorio. Son registros de personas y se entregaron solo para el curso, así que
tampoco se incluye nada calculado por ensayo o por participante: `results/` trae únicamente tablas de
estadísticos. Lo demás se genera al correr el código, en `derived/` y `figures/`.

### ejecución

usar python 3.14. Con [uv](https://docs.astral.sh/uv/):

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

tiempo en correr: aprox  20 minutos.



`results/principal/` tiene el análisis planificado: `modelo_mixto_isc.csv` son las medias y contrastes de la
tabla 1, `modelo_mixto_variantes.csv` las diez variantes y `modelo_mixto_envolvente.csv` la reconstrucción de
la envolvente. `results/exploratorio/` tiene lo que se agregó después: ventana simétrica, curso temporal,
mapas, componentes y tiempos de reacción. Las cifras del texto del informe se copiaron a mano de estas tablas.

