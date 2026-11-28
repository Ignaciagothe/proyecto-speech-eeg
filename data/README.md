# Datos

Esta carpeta va vacía en el repositorio. Los registros de EEG y los audios son de personas y se entregaron
solo para el curso IIC3800, sin permiso para redistribuirlos.

Para correr el código tienen que quedar así:

```
data/
├── eeg_original/     una carpeta por condición, con un par .set + .fdt por participante
│   ├── itfw/         italiano normal
│   ├── itbw/         italiano invertido
│   ├── spfw/         español normal
│   ├── spbw/         español invertido
│   ├── jafw/         japonés normal
│   └── jabw/         japonés invertido
└── audio_raw/        las 216 frases en .wav
```

El EEG son los seis `.zip` de la carpeta de OneDrive del curso (el enlace está en Canvas), de unos 1,3 GB cada
uno; se descomprimen dentro de `eeg_original/`. Con `SHA256SUMS.txt` se puede revisar que bajaron completos:

```bash
shasum -a 256 -c SHA256SUMS.txt
```

Los audios vienen en `Frases.zip`, del mismo material. Se descomprimen en `audio_raw/` y da lo mismo en qué
subcarpetas queden, porque el código busca los `.wav` en todas.

El cuaderno del avance (`notebooks/avance/`) usa otro archivo, `datos_proyecto.npz`, que es el que se entregó
para esa etapa.

## Qué son

Son 19 adultos nativos de italiano, con códigos `s01` a `s20`. Falta `s07`, que fue retirado del conjunto, y
`s12` no tiene italiano normal. El registro es de 129 canales (red EGI HydroCel) a 500 Hz, cortado en épocas
de −1,5 a 3,5 s respecto del inicio de cada frase y con referencia promedio.

Cada participante escuchó 216 estímulos: 108 frases, 36 por idioma, dichas por tres hablantes nativas de cada
idioma, cada frase en versión normal e invertida. Los datos ya venían limpios de artefactos; quedan 3 836
ensayos.
