# Plan de análisis

Este es el plan que escribimos el 27 de noviembre de 2026, antes de comparar condiciones. Originalmente eran
tres notas en inglés, hechas a medida que el plan fue cambiando ese día; aquí está lo que importa de ellas, en
un solo lugar. Al final se indica qué parte del informe sigue el plan y qué parte se agregó después.

## La pregunta

La frase invertida se usa como control del habla normal porque conserva la voz, la duración y la energía, pero
no se entiende. El problema es que invertir una grabación también cambia cómo suena. Queríamos saber si la
frase normal produce una respuesta cerebral distinta de la invertida y si esa diferencia depende de que el
oyente conozca el idioma o se explica solo por el sonido.

## Qué se compara

Cada idioma tiene sus propias hablantes, así que comparar idiomas directamente mezcla idioma con voz. Lo único
que se interpreta es la diferencia normal − invertida dentro de cada idioma, y cómo cambia esa diferencia de
un idioma a otro. El japonés hace de control: no se entiende en ninguna de las dos versiones, de modo que lo
que cambie ahí se debe al sonido.

## Las medidas

Todo se calcula por ensayo y sin usar la condición.

- EEG filtrado entre 1 y 8 Hz y remuestreado a 50 Hz. Se mide desde 0,5 s después del inicio hasta el final
  de la frase.
- Sincronía entre oyentes (ISC): correlación entre la señal de un participante y el promedio de los demás que
  oyeron la misma frase, sobre tres combinaciones de electrodos aprendidas con análisis de componentes
  correlacionados. Las combinaciones se aprenden con frases distintas de las que se evalúan (12 grupos de
  validación cruzada; las dos versiones de una frase van siempre en el mismo grupo).
- ISC residual: la ISC que queda después de restar lo que predice un modelo acústico (espectrograma de 8
  bandas, sus subidas y sus bajadas, más regresores de posición dentro de la frase).

El número de combinaciones (tres) y la regularización (0,3) se eligieron con los ensayos de todas las
condiciones juntos. Con los datos agrupados la ISC media era 0,052 (t(18) = 16,0) y la cuarta combinación ya
no aportaba (t < 2,1). Eso es lo que recalcula `scripts/02_validacion_previa.py`.

## El modelo estadístico

Modelo lineal mixto sobre los ensayos, con las seis medias de condición y la duración de la frase como efectos
fijos. Como efectos aleatorios lleva participante, participante por idioma, participante por dirección,
participante por idioma y dirección, frase y estímulo. Las pruebas son de Wald con 18 grados de libertad. Cada
contraste se repite con una prueba de permutación por participante (10 000 cambios de signo).

Antes de usarlo lo probamos con datos simulados sobre la estructura real de ensayos: recupera un efecto
plantado y rechaza una hipótesis nula verdadera cerca del 5 % de las veces (`tests/test_modelo_mixto.py`).

## Las dos pruebas principales

1. En japonés, ¿la ISC de la frase normal difiere de la de la invertida? Si difiere, la inversión no es un
   control limpio.
2. ¿La ventaja de la frase normal en la ISC residual es mayor en italiano que en japonés? Si lo es, hay algo
   propio del idioma nativo que la acústica no explica.

Se fijó de antemano repetirlas con diez variantes: ventana fija de 0,5 a 2 s, sin los tres participantes de
mayor amplitud, ISC por pares, número de oyentes como covariable, alfa previa y tiempo de reacción como
covariables, asimetría de la envolvente como covariable, los términos de error del primer plan y cada
combinación de electrodos por separado.

## Lo que cambió durante el día

La primera versión del plan usaba otra medida: reconstruir la envolvente del habla a partir del EEG con un
decodificador lineal, en delta y en theta. Antes de mirar resultados hicimos un ensayo en seco, con las medidas
barajadas dentro de cada participante, para ver qué tamaño de efecto podía detectar cada prueba. Con la
envolvente, la diferencia entre italiano y japonés tenía que ser mayor que el valor medio de la propia medida
para detectarse; con la ISC bastaba con unos dos tercios. Por eso la ISC pasó a ser el análisis principal y la
envolvente quedó como comparación.

También consideramos explicar la respuesta con las capas de un modelo de habla (wav2vec 2.0). Lo descartamos
antes de ver resultados: unos 100 s de habla por condición son muy pocos para modelos con cientos de rasgos.

## Qué sigue el plan y qué no

Los pasos 02 a 04 del repositorio son el plan. Lo demás se agregó después de ver los resultados y es
exploratorio: la ventana simétrica (paso 05), el curso temporal (06), los mapas y las combinaciones de
electrodos por separado (07) y los tiempos de reacción por idioma (08). El informe los presenta como tres
hipótesis, pero solo la primera estaba planteada de antemano.

## Límites que ya sabíamos

- Con 19 participantes y unos 100 s de habla por condición, un efecto menor que dos tercios del valor medio se
  puede escapar.
- La comprensión no se midió; se supone a partir del idioma nativo. Un italiano puede entender algo de español.
- La ISC sube con la atención, y no podemos separarla del todo de la comprensión.
