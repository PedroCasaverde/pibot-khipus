# PiBot: comparador de khipus

Desarrollado por el equipo PiBot (Pedro Casaverde y Gianina Alvarez) para la Hackatón Global del Quipu 2026.

**PiBot en la web:** https://dzf7fotck94wx.cloudfront.net (en línea durante la hackatón) · **Láminas:** https://drive.google.com/file/d/1uTutc2Uz_IUCINJHGXqmYZ470e8-03FQ/view · **Repositorio:** https://github.com/PedroCasaverde/pibot-khipus

## PiBot: la herramienta

**Lo que entregamos es un software: PiBot, un comparador de khipus para arqueólogos.** Ingresas un khipu y PiBot busca los más parecidos entre los 448 khipus del reto, dice por qué se parecen y si ese parecido es más que suerte. Así respondemos el Nivel 2 (qué khipus del corpus son del mismo género que el modelo de Huánuco), con el Nivel 3 de respaldo. **El quipu guarda. PiBot cuenta. El arqueólogo decide.**

**Cómo se usa, en 4 pasos:**

1. **Elige la entrada:** el modelo de Huánuco (la ficha QU1001 de Alejo Rojas, por defecto), un khipu del corpus (por código o alias) o «Pegar mi khipu» (sus valores y, si quieres, sus grupos; o un CSV con `valor`, `grupo` y `color`).
2. **Pulsa «Buscar parecidos»:** PiBot compara la entrada, en tu navegador, con los 448 khipus del reto y muestra primero la respuesta del reto (los 5 candidatos y una mención, con su porqué); «Explorar por parecido» ordena el resto del más al menos parecido. Con otro khipu, todo va del más al menos parecido. «Afinar la búsqueda» filtra por parte del modelo (lo estatal o lo local), región y tamaño.
3. **Abre un resultado** para ver los dos khipus de frente.
4. **Amplía o cambia la entrada:** «+ 71 khipus del Khipu Field Guide» suma a la lista khipus que el reto no trae, y «Buscar parecidos a este khipu» usa cualquier resultado como entrada nueva.

**Qué muestra:**

- **Parecido, de 0 a 100:** el promedio de hasta tres comparaciones: sumas en orden, proporciones de los grupos y tamaño de los grupos (PiBot dice cuántas entraron). Desde 75 se lee «posible variante», nunca «el mismo khipu».
- **Probabilidad de que el azar lo iguale:** cuando la entrada es el modelo completo, el valor p del puntaje combinado (las tres pruebas de la sección 3), calculado en Python con miles de barajadas y dicho como «1 en N»; del candidato 1, «0,18 % · 1 en 570». A 15 khipus del reto el azar los iguala menos de 1 vez en 100, y PiBot dice qué prueba los hace raros.
- **Por qué se parecen,** en el orden que pidió Rojas: primero la posición (grupos y espacios), después los valores (qué sumas coinciden, casi coinciden o coincidirían si una cuerda sin nudos valiera lo justo) y al final el color, como patrón. ▶ «Ver por qué se parecen» lo cuenta en una animación corta.
- **Lado a lado:** las cuerdas de los dos khipus, una columna por suma, con «coincide», «casi», «podría» o «no aparece».
- **Fotos** de la pieza en su museo, cuando hay una con licencia abierta (126 khipus), siempre con su crédito, su licencia y el enlace a la ficha del museo.
- **Los 71 khipus externos** del Khipu Field Guide, con la etiqueta «externo»: no entran al ranking.
- **La red de parecidos:** los 519 khipus (los 448 y los 71) unidos por su parecido, en familias.

**La base técnica.** No es aprendizaje automático entrenado: con 600 khipus y la necesidad de explicar cada resultado, usamos búsqueda y estadística.

- **Búsqueda de la cadena de sumas** con programación dinámica: los bloques en orden, con cuerdas ajenas entre ellos y las cuerdas sin nudos como un intervalo (0 a un tope), nunca como cero.
- **Similitud:** tres comparaciones: sumas en orden (cantidades absolutas), proporciones sin escala (log-cocientes de los totales de grupo, la idea de VF-01 y VF-02; es la única de las tres que no cambia con la escala) y tamaño de los grupos.
- **¿Es más que suerte?:** pruebas de permutación en Python. Cada khipu se compara con miles de barajadas de sí mismo, con parada temprana de Besag–Clifford, y las tres pruebas se combinan con el método de Cauchy. Para probar cientos a la vez, Benjamini–Hochberg usa esos p, y el maxT de Westfall–Young, una corrida aparte de 2000 barajadas fijas. PiBot muestra esa probabilidad como «el azar lo iguala 1 vez en N».
- **Validación con khipus plantados:** escondimos el modelo con 20 % de daño. Antes de mirar el corpus, con la regla de la validación, quedó entre los 5 primeros 63 de cada 100 veces compitiendo con khipus barajados. Después (revisión estadística del 28-nov), con la regla que se aplicó al corpus: 71 de cada 100 contra khipus barajados y 39 contra los khipus reales. Las reglas del método y de la validación quedaron escritas con fecha antes de mirar el corpus; el criterio que elige el top 5 se escribió después de ver el orden por valor p y antes de saber qué cinco daría.
- **Ingeniería:** el motor estadístico en Python con numba. La búsqueda de cadenas en el navegador concuerda con Python en los 223 casos de prueba y en las 448 fichas; la inferencia (barajadas y p) se ejecuta en Python, y la web solo la consulta. Una web estática en AWS (S3 + CloudFront).

**Lo que PiBot no hace:**

- **No decide el género.** Ordena piezas para revisar; la atribución sigue abierta y la decide el especialista, mirando la pieza en el museo.
- **No calcula el valor p de un khipu pegado.** Solo el modelo de Huánuco tiene la prueba de barajado; con otra entrada, la probabilidad dice «—». El parecido solo no prueba nada: en khipus largos con números redondos, las sumas aparecen a menudo por azar.
- **La red es exploratoria.** Sus familias mezclan lugares y no cambian el ranking ni el top 5.

**Cómo abrirlo.** En la web: https://dzf7fotck94wx.cloudfront.net (en línea durante la hackatón). En tu computadora: genera los datos con los scripts de exportación (sección 4, «Los datos de PiBot») y abre `demo/index.html` con doble clic; no necesita servidor. La página «Documentación» (`demo/documentacion.html`, en el encabezado de PiBot) explica, en español y en inglés, qué mide cada número y de dónde salen los datos.

## El resultado: cinco quipus candidatos a llevar la cuenta del modelo de Huánuco

> **Respuesta (Nivel 2).** Proponemos cinco quipus del corpus como candidatos a llevar una cuenta con la forma de la del modelo de Huánuco: tramos de cuerdas que suman cifras redondas, uno tras otro (800, 700 y 500 para el Estado; 800, 580 y 500 para la comunidad). Están en la tabla de la sección 2. Cada uno trae su evidencia y la lista de cuerdas que un curador tendría que mirar para confirmarlo o descartarlo.
>
> **Lo más concreto que encontramos.** En el candidato 1 hay tres tramos de cuerdas, en este orden, que suman 800, 700 y 501: el tramo del Estado del modelo es 800, 700 y 500. Seguimos barajando sus cuerdas hasta que 10 barajadas lo igualaran o superaran: hicieron falta 17 051 (unas 6 de cada 10 000). Además, 4 tramos con valores registrados suman 699, 807, 581 y 505 donde el modelo pone 700, 800, 580 y 500; otros 2 bloques solo cerrarían si cuerdas sin nudos valieran 414 y 459.
>
> **Lo que todavía no se puede afirmar.** Que alguno sea «el quipu de 1549», ni que el parecido sea solo con Huánuco: con 50 listas inventadas de la misma forma y otras cifras, el parecido es igual de bueno. Por eso ninguno llega a evidencia fuerte y los cinco quedan «a revisar», con las cuerdas exactas que hay que revisar en cada uno.

> **Versión sin códigos.** Los candidatos se nombran «candidato 1 a 5». Sus códigos, museos y las cuerdas que hay que revisar están en PiBot, en las hojas de evidencia y en el «Uso del corpus» entregado al jurado.

> **Summary in English.** PiBot is a khipu comparison tool for archaeologists: you enter a khipu (the Huánuco model, one from the corpus or your own) and it finds the most similar khipus among the 448 of the challenge (and, on request, 71 external khipus from the Khipu Field Guide), shows why they are similar and, for the model, how often chance matches the similarity. With it we propose five khipus of the 2026 corpus (Open Khipu Repository 2.1.0 selection) as candidates for keeping the same kind of account as the Huánuco model (QU1001, reconstructed by Alejo Rojas from the 1549 Chupaychu testimony): runs of cords that add up to round totals (800, 700, 800, 580, 500, 500). Each candidate comes with its evidence and the cords a curator should inspect to confirm or reject it. Knotless cords are treated as unknown values, every khipu is compared with 2,000 shuffles of itself, the search is corrected for testing 448 records, and specificity is checked against 50 fake templates with the same shape. The five most model-like khipus of the corpus add up to more signal than the five best of 2,000 shuffled corpora (p = 0.0005), and 15 khipus have p ≤ 0.01 where shuffled corpora never had more than 8. None reaches strong evidence: the score depends almost entirely on the khipu (72% of its variation) and almost not at all on the exact template (0.05%), so the candidates resemble the *shape* of the account (ordered chains of sums), not the exact 1549 figures. A planted model with 20% damage lands in the top 5 in 63–72 of 100 trials against shuffled khipus under the pre-registered validation rule; with the rule applied to the corpus (a later check), in 71–72 against shuffled khipus and in 39–54 against the real khipus of the corpus. A comparison with six real colonial lists, run after the five were chosen, is consistent with the genre but does not prove it: khipus equally close to the model behave the same way.

## 1. La respuesta, paso a paso

**Pregunta principal: Nivel 2** (los cinco quipus que mejor representan el género del modelo y qué evidencia los sustenta). La respaldamos con el **Nivel 3** (demostrar que no es casualidad).

1. **Cinco candidatos «a revisar», cada uno con su lista de cuerdas para el museo.** Ninguno llega a evidencia fuerte. Cada hoja de evidencia dice qué lo acerca al modelo, qué lo hace frágil y qué hay que mirar en la pieza.
2. **El candidato 1 tiene 4 bloques que cuadran con valores registrados y 2 que dependen de cuerdas sin nudos.** Repetir los seis bloques de la cadena no es raro: 129 quipus del corpus lo logran (casi todos largos), y en las barajadas de este quipu cerca de 1 de cada 10 se parece a la cadena larga tanto o más que el real. Lo raro es su cadena corta (los tres bloques del Estado). Por eso decimos que **repite en parte la cuenta del modelo**, nunca que es «el quipu de 1549».
3. **Los 5 quipus más parecidos del corpus suman más señal que los 5 mejores de corpus barajados** (p = 0,0005: ninguna de 2000 barajadas del corpus llega; es el mínimo que se puede medir). De nuestros cinco, los candidatos 1, 2 y 3 están entre esos cinco; los otros dos son los puestos 1 y 4 por valor p, que no entran al top 5 final. Y en todo el corpus hay más quipus con señal de los que da el azar: 15 tienen p ≤ 0,01, cuando en 2000 corpus barajados nunca hubo más de 8 (cuenta posterior, sección 3). **Pero el parecido no es exclusivo de Huánuco:** comparados con 50 listas falsas que tienen la misma forma que el modelo (dos cadenas de bloques que suman números redondos) y otras cifras, los candidatos se parecen a esa forma tanto como al modelo. El puntaje depende casi todo del quipu (72 % de lo que varía) y casi nada de la lista exacta (0,05 %). **Por eso los candidatos representan la forma de la cuenta** (cadenas de sumas en orden), no los números exactos de Huánuco. Si esa forma es propia de las listas de servicios de trabajo, el género del modelo, no lo pudimos comprobar (punto 4).
4. **Comparación con listas coloniales reales (hecha después de elegir el top 5, y declarada así).** Pasamos seis listas de *Textos andinos* a cadenas de sumas con una receta fija y puntuamos a cada candidato con el mismo puntaje y las mismas barajadas. **Cuatro de los cinco se parecen más al modelo que a las seis listas** (en el corpus, solo el 11,4 % de los quipus lo hace), y **los cinco se parecen más a la declaración de 1549 sobre lo que se daba al Inca que a la lista que los mismos señores dieron al encomendero** (en el corpus, el 49 %). **Es coherente con el género, pero no lo prueba:** los quipus del corpus que se parecen al modelo tanto como cada candidato hacen lo mismo (de ellos se esperaban 2,5 de 5 que ganaran a las seis listas; p = 0,18), y con la cadena larga sola solo el candidato 1 prefiere el modelo a las seis listas. Detalle en el «Uso del corpus», §4.5.
5. **El método encuentra Huánucos escondidos, aunque no siempre:** en quipus que no se usaron para elegir el método, con un 20 % de cuerdas estropeadas, pone el quipu plantado entre los 5 primeros en 63 (con el modelo) a 72 (con el texto de 1549) de cada 100 pruebas cuando compite con quipus barajados (regla de la validación preregistrada). Con la regla que se aplicó al corpus (cuenta posterior; sección 3): 71 a 72 contra quipus barajados y 39 a 54 contra los quipus reales del corpus, que tienen más orden propio. La meta era 80: no llega, y lo decimos.
6. **Tres decisiones mueven la lista, y las mostramos:** si no se cuentan los bloques que dependen de cuerdas sin nudos, se mantienen los candidatos 1, 2 y 4; salen los candidatos 3 y 5 y entran los puestos 4 y 6 por valor p, y queda igual si además se quitan los bloques que solo «se acercan» (sección 2); si una prueba que no informa (todas sus barajadas dan lo mismo) se deja sin dato en vez de contarla con p = 1, se mantienen los candidatos 1, 2 y 3 y entran los puestos 16 y 14 por valor p (sección 2); y si cada cuerda sin nudos valiera cero, el top 5 sería otro («Uso del corpus», §4.4). **Los candidatos 1 y 2 se mantienen con las dos primeras decisiones y son los que más aguantan al cambiar el análisis (77 % y 80 % de 35 análisis); del 3 al 5 salen con alguna de las dos.**

**Lo que no decimos.**

- Que algún quipu «es» el de 1549, ni que el valor p o el q son la probabilidad de serlo.
- Que no ganar a las listas falsas prueba que no es de Huánuco. Esa prueba casi no distingue una lista de otra: el puntaje depende casi todo del quipu (72 % de lo que varía) y casi nada de la lista (0,05 %). Solo 1 quipu del corpus prefiere el modelo a las 50 listas falsas; cada lista falsa, puesta en el lugar del modelo, gana entre 1 y 28 quipus (lo normal son 7). El modelo queda en la parte baja de ese rango, no fuera de él.
- Que ganarles a las listas coloniales reales prueba el género: cualquier quipu igual de parecido al modelo también les gana.
- Que Hyland respalda «un tramo de color = una categoría». En su modelo de Anchucaya el color marca quién aportó y la posición marca la tarea. La regla del color en Huánuco es de Rojas (2026), y **los colores son parte de la reconstrucción oficial: el documento de 1549 no los registra**.
- Que Hyland trae sumas por bloque como las de Huánuco: no las trae (las cuentas se hacían fuera del quipu).
- Que las primeras cuerdas indican el género. En Hyland (2020) lo marca el *kayte*, un atado al inicio del cordón principal, que las columnas del reto no registran y el modelo no tiene.

Más límites en las secciones 2 y 3 y en el «Uso del corpus».

| Término | Qué quiere decir aquí |
|---|---|
| **El modelo** | El quipu QU1001 (antes QU10001), la ficha que Alejo Rojas reconstruyó a partir de la declaración de los señores chupaychu de Huánuco en 1549. El quipu original no existe |
| **Quipu o registro** | Cada registro KH del corpus. Algunas unidades del inventario tienen dos registros, y cada uno se trata aparte |
| **Hoja de evidencia** | La página de cada candidato, con su dibujo, sus números y qué revisar en el museo |
| **Quipu que lleva la misma cuenta** | Uno con los mismos bloques de cuerdas que suman lo mismo, en el mismo orden que el modelo (en la literatura, «homólogo») |
| **Género** | El tipo de registro. El del modelo es una **lista numérica de contenido prehispánico, sin moneda, que reparte a la población en servicios de trabajo**. En el TextosBook del Khipu Field Guide, que usa la tipología de Medrano (2021), es del tipo «Pnum», de antes de la conquista |
| **Barajada** | El mismo quipu con sus valores cambiados de cuerda al azar. Las cuerdas sin nudos, los colores y los grupos quedan en su sitio. Si el quipu real se parece al modelo más que casi todas sus barajadas, el parecido no viene de su tamaño ni de su redondez |
| **Valor p** | De las barajadas de un quipu, qué fracción se parece al modelo tanto o más que el quipu real. Chico = raro por azar. **No es la probabilidad de que sea el quipu de Huánuco** |
| **Valor q** | El valor p ajustado por haber probado 448 quipus a la vez (método de Benjamini–Hochberg). q < 0,20 es nuestro filtro para ser candidato: entre los 10 quipus que lo pasan, se espera que hasta 2 sean falsas alarmas |
| **p global** | Qué tan seguido el mejor quipu de un corpus barajado llega a ese puntaje. Es más estricto que el q. Un p global alto (por ejemplo 0,48) quiere decir que, a escala de todo el corpus, el quipu no destaca |
| **Listas falsas** | 50 listas inventadas con la misma forma que el modelo (dos cadenas de dos bloques más un 500) y números igual de redondos. Si un quipu se parece a ellas tanto como al modelo, su parecido no es propio de Huánuco: es de la forma |
| **Puntaje combinado** | Junta en un número tres pruebas (sección 3); en el código se llama CB-01. «Puesto por valor p» es el orden que da |
| **Prueba de los cinco mejores** | Suma el puntaje de los 5 quipus más parecidos del corpus y lo compara con lo mismo en 2000 corpus barajados (en el código, TC-04) |
| **Preregistro** | Las reglas escritas con fecha antes de mirar los resultados (`especificaciones/preregistro.yaml`). Lo que se escribió después de mirar algo está marcado como posterior |

## 2. Los cinco candidatos

| Candidato | En palabras | Puesto por valor p | q | p global | Bloques de la cadena (cuadran / se acercan / con cuerdas sin nudos) | Le gana a X de 50 listas falsas | Entre los 5 primeros por valor p (con ruido · en 35 análisis) | Sigue en el top 5 final (con ruido · en 35 análisis) | Clase |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 4 bloques cuadran con valores registrados y 2 dependen de cuerdas sin nudos | 9 | 0,087 | 0,10 | 4 / 0 / 2 | 40 | 22 % · 17 % | 100 % · 77 % | a revisar |
| 2 | 1 bloque se acerca; los cortes caen en espacios entre grupos; firme al cambiar la manera de hacer el análisis | 2 | 0,024 | 0,011 | 0 / 1 / 0 | 31 | 36 % · 86 % | 100 % · 80 % | a revisar |
| 3 | 1 bloque se acerca y 3 dependen de cuerdas sin nudos; no destaca en todo el corpus (p global 0,21) | 7 | 0,026 | 0,21 | 0 / 1 / 3 | 46 | 24 % · 31 % | 100 % · 57 % | a revisar |
| 4 | no repite bloques: entra por lo raro del orden de sus valores; con un poco de ruido de lectura cae a los puestos 205 a 237 por valor p; no destaca en todo el corpus (p global 0,24); el 60 % de sus cuerdas repite la anterior | 8 | 0,026 | 0,24 | 0 / 0 / 0 | 47 | 0 % · 6 % | 75 % · 54 % | a revisar |
| 5 | 1 depende de cuerdas sin nudos; los cortes caen en espacios entre grupos; no destaca en todo el corpus (p global 0,48) | 10 | 0,12 | 0,48 | 0 / 0 / 1 | 21 | 49 % · 11 % | 64 % · 20 % | a revisar |

Cómo se leen las columnas:

- **En palabras:** lo que hay que saber del candidato en una línea.
- **Bloques de la cadena:** de los 6 bloques del modelo (800, 700, 800, 580, 500 y 500, en el orden de las cuerdas y en los dos sentidos), cuántos aparecen. «Cuadran»: las cuerdas tienen valor registrado y la suma queda a 2 % o menos de la del modelo. «Se acercan»: valores registrados, con la suma a entre 2 % y 10 %. «Con cuerdas sin nudos»: el bloque solo cierra si una cuerda sin nudos tuviera cierto valor (eso es lo que hay que ir a mirar); el detector le cobra 5 % de error por cada una.
- **Le gana a X de 50 listas falsas:** cuántas de las 50 listas falsas se parecen al quipu menos que el modelo. 50 de 50 sería un parecido propio de Huánuco; ninguno llega.
- **Entre los 5 primeros por valor p (con ruido · en 35 análisis):** mide el orden por valor p, **no** el top 5 final. «Con ruido»: en cuántas de 300 repeticiones del análisis, cambiando un poco las lecturas (5 % de las cuerdas con un nudo más o menos y 5 % pasadas a sin nudos, como si otra persona hubiera contado los nudos), el quipu queda entre los 5 primeros. Cada repetición usó 200 barajadas, así que subestima algo la estabilidad. «En 35 análisis»: lo mismo en 35 maneras razonables de hacer el análisis (otra tolerancia, otra comparación con el azar, otro modelo, otros pesos, otra lectura de las cuerdas sin nudos), con 5000 barajadas. Eran 44: 7 dan el mismo orden que otra y 2 cambian la lectura de los datos y se reportan aparte.
- **Sigue en el top 5 final (con ruido · en 35 análisis):** lo mismo, pero con el criterio que elige el top 5 final, recalculado en cada repetición y en cada análisis (`herramientas/estabilidad_criterio.py`). Es una medida parcial: cambian la parte de señal del criterio y el filtro; la de listas falsas, la de bloques y la de grupos o color quedan en su valor principal, porque esas corridas no las recalculan. Con ruido, el filtro se deja fijo (los 10 quipus que lo pasan en el análisis principal).
- **Clase:** ninguno cumple las condiciones de «fuerte» ni de «moderada» (tabla de abajo), por eso los cinco quedan **a revisar**.

| Umbral | Qué pedía | Quién lo cumple |
|---|---|---|
| Filtro para ser candidato | q < 0,20 | 10 quipus |
| Clase «fuerte» | q < 0,05 o p global < 0,05; entre los 5 primeros en al menos 80 % de las repeticiones con ruido; ganar a las 50 listas falsas; aguantar con el texto de 1549; lista histórica de al menos 14 de 20 | ninguno |
| Clase «moderada» | q < 0,20; al menos 50 % con ruido; ganar a las 50 listas falsas | ninguno (nadie gana a las listas falsas) |
| Meta al cambiar el análisis | entre los 5 primeros en al menos 70 % de los 35 análisis («sólido»: 80 % ahí y 80 % con ruido) | el candidato 2 llega a la meta (86 %), sin ser «sólido» |
| Meta de recuperación | 80 de cada 100 quipus plantados entre los 5 primeros | no se llega: 63 con el modelo y 72 con el texto de 1549 compitiendo con quipus barajados (regla de la validación); con la regla del corpus (posterior), 71 y 72 contra barajados y 39 y 54 contra los quipus reales |

**Cómo se eligieron los cinco.** De los 10 quipus que pasan el filtro (q < 0,20), un criterio promedia cuatro partes de 0 a 1: señal (puesto por valor p), especificidad (listas falsas), bloques de la cadena y espacios entre grupos o cambios de color. Lo escribimos **después de ver el orden por valor p y antes de calcular el orden que produce**; está con fecha en el preregistro. No es el orden por valor p: varios de los primeros por p no repiten ningún bloque del modelo (su señal es el orden de los valores, no la cadena). Los dos órdenes, juntos:

| Puesto por valor p | En el top 5 final | Bloques (cuadran / se acercan / con cuerdas sin nudos) | Criterio: puntaje (puesto) | Sin contar bloques con cuerdas sin nudos: puntaje (puesto) |
|---|---|---|---|---|
| 1 | no | 0 / 0 / 0 | 0,555 (8.º) | 0,555 (7.º) |
| 2 | candidato 2 | 0 / 1 / 0 | 0,698 (2.º) ← top 5 | 0,698 (1.º) ← top 5 |
| 3 | no | 0 / 0 / 0 | 0,549 (9.º) | 0,549 (9.º) |
| 4 | no | 0 / 0 / 0 | 0,641 (6.º) | 0,641 (3.º) ← top 5 |
| 5 | no | 0 / 0 / 0 | 0,494 (10.º) | 0,494 (10.º) |
| 6 | no | 0 / 0 / 0 | 0,606 (7.º) | 0,606 (5.º) ← top 5 |
| 7 | candidato 3 | 0 / 1 / 3 | 0,678 (3.º) ← top 5 | 0,553 (8.º) |
| 8 | candidato 4 | 0 / 0 / 0 | 0,654 (4.º) ← top 5 | 0,654 (2.º) ← top 5 |
| 9 | candidato 1 | 4 / 0 / 2 | 0,724 (1.º) ← top 5 | 0,641 (4.º) ← top 5 |
| 10 | candidato 5 | 0 / 0 / 1 | 0,644 (5.º) ← top 5 | 0,603 (6.º) |

Lo que hay que saber del criterio:

- **Bloques que dependen de cuerdas sin nudos.** El criterio los cuenta como encontrados. Si no se cuentan (última columna), se mantienen los candidatos 1, 2 y 4; salen los candidatos 3 y 5 y entran los puestos 4 y 6 por valor p, y queda igual si además se quitan los bloques que solo «se acercan». El candidato 1 baja al 4.º lugar, casi empatado con el puesto 4 por valor p, y el primero pasa a ser el candidato 2. **El top 5 que presentamos no cambia:** es el que da la regla escrita antes. Esta sensibilidad es posterior (`herramientas/sensibilidad_bloques.py`) y se reporta al lado.
- **Estabilidad del top 5 final.** En las 35 maneras de hacer el análisis, recalculando el filtro y el orden por valor p en cada una, el top 5 final sale idéntico en 6 de 35 y en promedio conserva 2,9 de los 5. Con ruido de lectura (300 repeticiones) el filtro no se puede recalcular: con 200 barajadas por repetición el valor p no baja de 1/201 y ningún quipu lo pasa. Si se dejan fijos los 10 que lo pasan, el top 5 final sale idéntico en el 39 % de las repeticiones. Como las partes de listas falsas, bloques y grupos o color quedan fijas, esto mide solo cuánto mueven el ruido y el análisis la parte de señal: es una medida parcial.
- A los quipus sin dato de espacios entre grupos ni de color, el criterio les da un valor por regla (0,69). Si en lugar de eso se les pone 0, **el top 5 es el mismo**: el candidato 4 baja al 5.º lugar.
- Los tres quipus que más aguantan al cambiar el análisis (puestos 1, 4 y 6 por valor p; entre 57 % y 86 % de los 35 análisis) **no entran al top 5**: no repiten ningún bloque del modelo. El candidato 2 sí es de ese grupo.
- El 5.º y el 6.º del criterio casi empatan (0,644 y 0,641 de 1). Por eso no decimos «estos cinco» como si fueran los únicos; el 6.º y los siguientes se pueden abrir en PiBot, con la misma evidencia que los cinco.
- **Una prueba que no informa (posterior, revisión estadística del 28-nov).** En muchos quipus una de las tres pruebas no puede decir nada: todas sus barajadas dan el mismo puntaje que el quipu real (pasa en 88 quipus con la cadena larga, 16 con la corta y 182 con los espacios entre grupos). La validación con quipus inventados la dejó **sin dato** (`herramientas/combinar_3c.py`); el corpus la contó con **p = 1** (`herramientas/analizar_4.py`), y en la combinación de Cauchy un p = 1 pesa como evidencia fuerte en contra. Así que lo validado no es exactamente lo aplicado. La regla del corpus se fijó antes de correrlo y es la más estricta: **no la cambiamos**, y damos las dos:

|  | Lo aplicado: la prueba cuenta con p = 1 | Lo validado: la prueba queda sin dato |
|---|---|---|
| Quipus que entran a la corrección | 447 | 359 |
| Con q < 0,05 | 8 | 11 |
| Pasan el filtro (q < 0,20) | 10 | 19: los 10 de siempre y los puestos 11, 12, 13, 14, 15, 16, 154, 156 y 158 |
| Con p global < 0,05 (puestos) | 1, 2 y 4 | 4, 6 y 8 |
| Prueba de los cinco mejores | 14,65 contra un máximo de 13,27 (p = 0,0005) | 15,55 contra un máximo de 13,62 (p = 0,0005) |
| Top 5 del criterio (puestos por valor p) | 9, 2, 7, 8 y 10 | 16, 9, 2, 7 y 14 |
| Candidatos del top 5 que se mantienen | los 5 | 1, 2 y 3 |

  Los 8 con q < 0,05 siguen así con la otra regla (se suman 3), y la prueba de los cinco mejores no cambia. Sí dependen el tamaño del filtro, quién tiene p global chico y los candidatos 4 y 5. Como la regla aplicada es la más estricta, **el valor q que publicamos es conservador**, no optimista.
- **Firmeza con pesos al azar (posterior).** El criterio pesa igual sus cuatro partes. Con 20 000 pesos al azar (todas las combinaciones de pesos igual de probables), el top 5 completo se repite en el 22 % de los casos y 4 de los 5 en el 57 %. Los candidatos 4 y 2 están en 9 de cada 10; el 1, el 3 y el 5, en 2 de cada 3; y el puesto 4 por valor p, que no está en la lista, en 3 de cada 4. La parte de señal casi no decide: entre los 10 que pasan el filtro va de 0,980 a 1,000, así que en la práctica deciden la especificidad, los bloques y los grupos. **El candidato 5 es el más frágil:** el candidato 2 lo iguala o lo supera en las cuatro partes, y entra por 0,003 sobre el sexto.
- **Mención fuera de la lista: el puesto 16 por valor p.** Queda fuera del filtro por poco (q = 0,285) y tiene el puntaje del criterio más alto de todo el corpus (0,98; el más alto de los 10 del filtro es 0,72). Sus 6 bloques aparecen: 4 con valores registrados (769, 796, 493 y 484) y 2 con cuerdas sin nudos; 5 de los 6 tienen un cambio de color en el borde, y le gana a 49 de las 50 listas falsas. Con la regla de nulos de la validación su q sería 0,19 y quedaría primero. En contra: con el texto de 1549 cae al puesto 56, y viene del archivo de Inkawasi (Cañete), que se ha estudiado como contabilidad de almacén y tributo (Urton y Chu, 2015, 2019): otro género que el del modelo. Lo dejamos anotado para el museo, **sin meterlo en la lista**: el top 5 lo decide la regla escrita antes.
- **Lo que pidió el autor del modelo (posterior, descriptivo).** En su charla del 28-nov, Alejo Rojas dijo que el quipu «debería tener un espacio que distinga las categorías previas estatales respecto de las locales», y que las 6 categorías locales pueden ser «6 grupos de cuerdas separados». En la cadena que encontró la cadena larga de cada uno, con los grupos físicos del catálogo:

| Quién | Bloques que puso la cadena (Estado · comunidad) y cuántos se encontraron | ¿Espacio entre grupos entre lo estatal y lo local? | Grupos en que cae el tramo local |
|---|---|---|---|
| Candidato 1 | 2 · 2 (4 encontrados) | **Sí** (2 cuerdas entre los tramos, 1 cambio de grupo) | 5 |
| Candidato 2 | 0 · 1 (ninguno encontrado) | No se puede decir: la cadena no puso bloques del tramo estatal | 1 |
| Candidato 3 | 2 · 2 (2 encontrados) | No (los dos tramos van seguidos, sin cambio de grupo) | 4 |
| Candidato 4 | 1 · 1 (ninguno encontrado) | No (1 cuerda entre los tramos, sin cambio de grupo) | 3 |
| Candidato 5 | 2 · 1 (ninguno encontrado) | No (los dos tramos van seguidos, sin cambio de grupo) | 3 |
| Puesto 16 (fuera de la lista) | 2 · 2 (4 encontrados) | **Sí** (2 cuerdas entre los tramos, 1 cambio de grupo) | 2 |

  Para comparar: en la ficha, con los 7 grupos de la web, el tramo estatal y el local están separados por un espacio y el local cae en 2 grupos. Donde los bloques no se encontraron (error de más de 10 %), la cadena los puso donde menos se equivocaba y la respuesta dice poco. No da puntos ni cambia nada: es lo que Rojas pidió mirar, y va en la lista de lo que hay que revisar en la pieza.
- **Variantes del formato (VF-01, exploratorio y posterior).** En la ronda de preguntas del 28-nov, Rojas nos dijo: «no deberíamos pensar en valores absolutos»; lo esperable en el corpus son **variantes del formato**. Por eso buscamos la *forma* de la parte local, sin cifras fijas:
  - seis grupos seguidos, o seis rachas de dos colores alternados, de 4, 2, 1, 4, 1 y 3 cuerdas;
  - con totales en la proporción 360 : 440 : 240 : 180 : 40 : 120, a cualquier escala;
  - con las reglas fijadas antes de correrlo (`especificaciones/preregistro-variantes-formato.yaml`).

  **Funciona.** Con la ficha escondida a ×0,25, ×0,5, ×2 o a una escala al azar, y 20 % de daño, queda entre los 5 primeros de los 448 quipus reales en 82 de cada 100 pruebas (CB-01, en las mismas pruebas: 13). Las falsas alarmas son 2 de cada 1000.

  **Ojo con lo que mide ese 82: el puesto, no la corrección.** Si esa copia dañada estuviera en el corpus, tendría p ≤ 0,01 en 73 de cada 100 pruebas, pero pasaría la corrección por las 448 fichas (q < 0,05) solo en 47. La razón es de resolución: con 10 000 barajadas, el p más chico que se puede medir (0,0001) apenas alcanza para ese umbral. Por eso miramos también los p: en el corpus, ninguna ficha baja de p = 0,059.

  **En el corpus no aparece.** La secuencia de grupos sale en 9 de las 448 fichas, tantas como cuando se baraja el orden de los grupos, y ninguna tiene las proporciones del modelo (q = 1 en todas).

  **Lectura:** el formato ideal de la ficha no está en el corpus, ni siquiera a otra escala. Lo que encontramos, el top 5, son cadenas de sumas en orden, no copias del formato. VF-01 no descarta variantes que cambien el número de cuerdas por categoría o las proporciones. Código: `quipu_lab/detectores/formato.py` y `herramientas/vf01.py`.
- **Variantes con otros largos (VF-02, exploratorio y posterior, no validado).** VF-02 quita el filtro de largos de VF-01:
  - seis grupos seguidos de cualquier tamaño, con las mismas proporciones;
  - una prueba de control más, que baraja el orden de los grupos;
  - con las reglas fijadas antes de correrlo (`especificaciones/preregistro-formato-libre.yaml`).

  **No pasó su validación.** Encontró la variante escondida en 28 de cada 100 pruebas, y pedíamos 50. La causa es de diseño: esa prueba de control no puede rechazar un patrón que está dentro de un solo grupo, separado por colores (0 de 100). Con las categorías en grupos separados, VF-02 encuentra 56 de cada 100 (VF-01, 4; CB-01, 3).

  **En el corpus, nada sale por encima del azar:** 4 fichas con p ≤ 0,05, frente a 3 y 1 en los controles, y q = 1 en todas al corregir por las dos búsquedas. No cambia el top 5. Código: `quipu_lab/detectores/formato_libre.py` y `herramientas/vf02.py`.
- **Cómo leer a los cinco.** El 2 tiene la señal más firme (es el único con p global por debajo de 0,05 y aguanta en 86 % de los análisis). El 1 tiene el parecido más fácil de describir (las sumas de arriba). El 3 y el 5 dependen sobre todo de cuerdas sin nudos. El 4 no repite bloques: lo trae la regla, y con un poco de ruido de lectura cae lejos. En la comparación con listas coloniales reales (sección 1, punto 4), el 3 es el único que no se parece más al modelo que a las seis, y el 4 empata con una de ellas. No cambiamos la regla al ver esto.

## 3. Cómo funciona

![El embudo: de 600 unidades a 5 candidatos](docs/figuras/embudo.png)

1. **Datos** (`quipu_lab/datos.py`). Lee el SQLite oficial y arma una tabla limpia, una fila por cuerda que cuelga del cordón principal. **Una cuerda sin nudos no se lee como cero:** queda como dato que falta, con su estado. Puede ser un cero, una cuenta ya pagada (los quipus se deshacían al terminar de pagar) o un dato perdido (Pärssinen, 2026); la lectura «cero» se reporta aparte como alternativa declarada (en el «Uso del corpus»). Marca, sin borrar, los duplicados, los fragmentos, las lecturas invertidas y dos erratas decimales conocidas.
2. **El modelo** (`quipu_lab/plantillas.py`). La ficha QU1001 tal como la publicó la organización, con los 7 grupos de la web y la cadena de sumas 800 · 700 · 500 (Estado, 2000) y 800 · 580 · 500 (comunidad, 1880). La web lo dice así: «La hipótesis espera dos bloques de 2.000. La ficha no es simétrica: el tramo local suma 580, no 700. Busca estructuras comparables. No fuerces los datos a coincidir». Por eso buscamos la cadena tal como está en la ficha, no dos bloques de 2000. Los colores de la ficha son parte de la reconstrucción oficial; el documento de 1549 no los registra (solo nombra el oficio de «tinturas y colores»). Como variante se usa el texto de 1549, que se reporta al lado.
3. **Tres pruebas** (`quipu_lab/detectores/`), juntas en el **puntaje combinado**:
   - **Cadena larga** (en el código, N3-01): busca los 6 bloques en orden, permite cuerdas sueltas entre ellos y trata cada cuerda sin nudos como un valor desconocido entre 0 y el valor más alto del quipu, sin contar rarezas. Acepta sumas que se acercan, porque las unidades decimales eran aproximadas (en Angaraes, 99 y 82 tributarios formaban cada uno una pachaka de 100; Pärssinen, 2026);
   - **Cadena corta** (N0-02): 3 bloques **en orden**, el del Estado (800, 700 y 500) o el de la comunidad (800, 580 y 500); se queda con el que mejor encaja, y en las barajadas hace lo mismo. «Cuando se tratan tributos o prestaciones de trabajo, este orden es importante» (Pärssinen, 2026). Los candidatos 1, 2 y 3 encajan con el del Estado; el 4 y el 5, con el de la comunidad;
   - **Espacios entre grupos** (N1-24): si los cortes entre bloques caen donde el quipu tiene espacios entre grupos de cuerdas (la «posición», que Alejo Rojas pidió mirar primero).
   Las tres se juntan con la combinación de Cauchy (Liu y Xie, 2020), que junta valores p aunque las pruebas estén relacionadas.
4. **Comparación con el azar** (`quipu_lab/nulos.py`). Cada quipu se compara con 2000 barajadas de sí mismo; donde hace falta, seguimos barajando hasta 20 000 veces (parada temprana de Besag–Clifford). La búsqueda se repite completa en cada barajada, para que el valor p no premie haber buscado mucho.
5. **Ajuste por buscar en todo el corpus.** Valor q sobre los **448 registros con datos suficientes** (al menos 10 cuerdas con valor; **447 tienen puntaje combinado**, porque en uno no se puede evaluar la cadena larga; el preregistro anota 445, que es el número de unidades del inventario de las que salen esos 448 registros). Y p global (maxT de Westfall–Young: el máximo del corpus barajado, barajada por barajada).
6. **Especificidad.** Las mismas pruebas con 50 listas falsas sobre las mismas 200 barajadas: en qué lugar queda el modelo de Huánuco entre las 51 listas.
7. **Robustez** (`quipu_lab/robustez.py`). 44 maneras razonables de hacer el análisis (tolerancia, comparación con el azar, modelo, pesos, cuerdas sin nudos), prueba de ruido (repetimos todo 300 veces cambiando un poco las lecturas, como si otra persona hubiera contado los nudos) y dejar una cuerda o una prueba fuera.
8. **PiBot** (`demo/`). PiBot (`demo/index.html`) hace en el navegador la búsqueda de sumas y el parecido; los valores p, los q y el top 5 los lee ya calculados por Python, sin recalcularlos. Su página «Documentación» (`demo/documentacion.html`) explica cada medida. No ofrece descargar el corpus. Su código está en este repositorio; sus datos no (sección 4, «Los datos de PiBot»).

**Reglas escritas antes de mirar.** El puntaje combinado y los umbrales se fijaron en el preregistro (`especificaciones/preregistro.yaml`) antes de mirar el corpus. El criterio del top 5 se escribió después de ver el orden por valor p y antes de calcular su propio orden. Cada cambio posterior está declarado con fecha en su sección `cambios`, y dice si se escribió antes o después de leer un resultado. El motor se niega a escribir un ranking real si el preregistro tiene cambios sin guardar en git.

**Validación con quipus inventados.** Antes de mirar el corpus, cada idea se probó con Huánucos plantados en quipus barajados (con 0, 10, 20 y 30 % de ruido), **compitiendo con los 448 quipus del corpus barajados una vez**. De 324 ideas del catálogo inicial, 14 pasaron su filtro; **ninguna sola llegó a la meta del detector principal** (encontrar el quipu plantado entre los 5 primeros 80 de cada 100 veces). El puntaje combinado, en quipus que no se usaron para elegirlo, con 20 % de ruido: 63 de cada 100 con el modelo y 72 con el texto de 1549. En ese mismo conjunto, juntando los dos modelos: 100 sin ruido, 90 con 10 % y 61 con 30 %. Si cada bloque plantado cae en su propio grupo de cuerdas, como en los 7 grupos de la web (el caso más favorable, en otra tanda de 200 ensayos por modelo), llega a 78 o 79. La comparación con khipu-null y K-CAT (sección 7) se hizo en las mismas pruebas, así que sigue valiendo como comparación. De cada 100 quipus barajados de los controles, marca por error cerca de 6 con el modelo y 5 con el texto de 1549 (0,058 y 0,048), dentro del margen fijado de 0,024 a 0,080.

**Contra los quipus reales (posterior, revisión estadística del 28-nov).** Un quipu barajado no tiene el orden propio de un quipu real, así que el fondo barajado es un rival más fácil. Ubicamos los mismos plantados en el ranking de los quipus reales del corpus (con las mismas 1000 barajadas en los dos lados y sin contar a su anfitrión). Con 20 % de ruido quedan entre los 5 primeros **39 de cada 100 con el modelo** (intervalo de 95 %: 27 a 53) **y 54 con el texto de 1549** (41 a 66); entre los 20 primeros, 76 y 72. Con la regla de nulos que se aplicó al corpus en los dos lados; contra barajados, con esa misma regla, son 71 y 72 (los 63 y 72 de arriba usan la regla de la validación; ver la sección 2). Detalle en `herramientas/revision_estadistica.py`.

**Solidez estadística.** Cada valor p compara un quipu con entre 2000 y 20 000 copias de sí mismo con los valores cambiados de cuerda al azar, y repite la búsqueda completa en cada copia. Por eso vale para una sola afirmación: «el orden de estas cuerdas se acerca a las sumas del modelo más que el azar». Corregimos por haber probado 447 quipus, y la combinación de las tres pruebas es prudente: en 2000 copias barajadas del propio corpus marca por error 2 de cada 100 quipus donde se admiten 5 (0,022), y 4 de cada 1000 donde se admite 1 de cada 100. Con esa vara, 8 quipus pasan el nivel más exigente (q < 0,05), y en todo el corpus hay más quipus con señal de los que da el azar: 15 con p ≤ 0,01, cuando en los 2000 corpus barajados nunca hubo más de 8 (con 95 % de confianza, al menos 15 quipus tienen un orden que se acerca a estas sumas más que el azar). **Lo que no podemos afirmar es que esa señal sea propia de Huánuco.** Con 50 listas falsas de la misma forma y otras cifras el corpus responde igual que con el modelo (con cinco medidas de todo el corpus, el modelo queda entre el lugar 16 y el 51 de las 51 listas: nunca arriba), y el 72 % de lo que varía el puntaje depende del quipu y casi nada de la lista. Medimos quipus cuyo orden produce sumas de este tamaño, no quipus de un género. El método encuentra un Huánuco plantado con 20 % de daño entre los cinco primeros en 6 a 7 de cada 10 casos cuando compite con quipus barajados, y en 4 a 5 de cada 10 cuando compite con los quipus reales. Los cinco candidatos salen de un criterio escrito después de ver el orden por valor p. Con otros pesos razonables la lista completa se repite 2 de cada 10 veces; los candidatos 1, 2 y 3 se mantienen al cambiar la regla de la prueba que no informa, y el quinto es el más frágil. Ninguno aguanta bien un poco de ruido de lectura. Por eso los presentamos como hipótesis para revisar en el museo, con las cuerdas exactas que las confirmarían o las descartarían. Todo lo de este párrafo que no está en el preregistro es posterior a ver los resultados y está declarado en `cambios`.

**Comprobación posterior con un caso real: Santa.** Los seis quipus de Santa que Medrano y Urton (2018) emparejaron con el padrón de Corongo de 1670 quedan en los puestos 146, 150, 242, 244, 286 y 419 de 447 por valor p, y ninguno pasa el filtro (su valor q más bajo es 1,00). **No es un control positivo superado ni fallido:** ese emparejamiento se basa en grupos de seis cuerdas y en colores, no en las sumas de Huánuco que busca nuestro método. Antes solo comprobamos que nuestros datos coinciden con el artículo (804 cuerdas colgantes, grupos de seis). El método no se ha probado con un caso real de respuesta conocida.

## 4. Cómo reproducirlo

**Los datos del reto no están en este repositorio** y no se pueden redistribuir. Hay que pedirlos a la organización y ponerlos así:

```
recursos/sqlite/quipus_hackathon.sqlite
recursos/huanuco-QU10001.csv
recursos/ficha-QU10001-completa.csv
```

Sellos digitales (SHA-256) de los archivos que usamos (versión 2026-11-22 de los datos):

| Archivo | SHA-256 |
|---|---|
| `recursos/sqlite/quipus_hackathon.sqlite` | `d4bd55e2b070883e100d77360e2f617b40d9f9980c309a9ad2e99394f67fc15e` |
| `recursos/huanuco-QU10001.csv` | `28eb5fc469e33d8e32336c6d8391a7765a64ce2b2ac388037899cb4489576e79` |
| `recursos/ficha-QU10001-completa.csv` | `d97bb51c117aa5550f00c5016a2a6547c644bb13ec59e963f2cfbb03a64d431c` |
| `recursos/quipus_hackathon_sqlite.zip` | `088f9efee467b222ad19e835713654c1e3adf69c67440f80d79381d713cd0a79` |
| `recursos/quipus_hackathon_csv.zip` | `b0fe87e8a8509b4c6e81d6e73392e4c93c1c0faae9ccd097728a251d2f76d93d` |

Pasos con **Python 3.13**. Todos los comandos se corren **desde la raíz del repositorio** y sin la opción `-I` de Python: el motor no se instala como paquete, se importa desde esta carpeta.

**Primeros pasos: entorno, tablas limpias, pruebas y experimento mínimo.**

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt pytest
.venv\Scripts\python.exe -c "from quipu_lab import datos; print(datos.generar_tablas())"   # tablas limpias en salidas\limpios\
.venv\Scripts\python.exe -m pytest -q                                                    # pruebas: empiezan por la ficha QU1001
.venv\Scripts\python.exe -m quipu_lab.ejecutar configs\E1-N0-02-cadena-v1.yaml          # experimento mínimo: 10 quipus, 100 barajadas
.venv\Scripts\python.exe -m quipu_lab.agregar configs\E1-N0-02-cadena-v1.yaml           # junta las partes y calcula el sello
```

Linux o macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt pytest
.venv/bin/python -c "from quipu_lab import datos; print(datos.generar_tablas())"
.venv/bin/python -m pytest -q
.venv/bin/python -m quipu_lab.ejecutar configs/E1-N0-02-cadena-v1.yaml
.venv/bin/python -m quipu_lab.agregar configs/E1-N0-02-cadena-v1.yaml
```

- **Tablas limpias:** el tercer comando imprime, entre otras cifras, `'cuerdas': 37526`, `'quipus_con_cuerdas': 582` y `'fichas': 587`.
- **Pruebas:** son 279. **Sin los datos del reto** pasan 241 y se saltan 38, las que leen esos datos o los de PiBot. **Con los datos puestos** y las tablas limpias del tercer comando pasan 273 y se saltan 6: una necesita `salidas/revision-estadistica/resumen.json`, que sale del último paso de abajo; otra, un dato externo (las listas coloniales ya extraídas, `d1_entradas.parquet`) que no se redistribuye, y cuatro, los datos de la red de parecidos y de las fotos de PiBot, que tampoco van. La prueba que compara `demo/red_pares.js` con `demo/pibot.js` necesita Node (sin Node, se salta). Lo comprobamos en una copia limpia de este repositorio.
- **Experimento mínimo:** `ejecutar` corre la prueba de la cadena corta sobre 10 quipus con 100 barajadas (unos segundos) y `agregar` escribe `salidas/experimentos/E1-N0-02-cadena-v1-minima.json`, cuyo campo `huella_salida` es el sello digital de la salida. Con los datos de la tabla de arriba debe dar `57ea9d81661da0a422184a3d26166f5f07a51156c85cc8bcf61ad5095a99cd85`, y lo mismo si se corre dos veces (comprobado por una persona que no participó, en una copia nueva del repositorio).
- Los dos `.zip` de la tabla son los archivos tal como los entregó la organización; los pasos solo usan el SQLite y los dos CSV.
- **Números que fijan el azar (semillas):** cada configuración lleva la suya (`semilla:` en el YAML; la del resultado final es 20261128). La de cada barajada es SHA-256(semilla, código del quipu, número de barajada): no depende del orden ni del número de procesos.

**De los datos al top 5 final y a las cifras de recuperación.** Este repositorio solo lleva el método final, así que varios scripts se corren con la opción `--solo-cb01`: usan solo las tres pruebas del puntaje combinado y saltan, con un aviso, lo que no va aquí (las ideas que se probaron solas, los controles de otras ideas, la variante con K-CAT, la tabla de los datos de PiBot y los datos externos de museos y lugares). Nada de eso entra al top 5 ni a las cifras de recuperación. En Windows (PowerShell); en Linux o macOS es lo mismo con `export PROCESOS=4`, `py=.venv/bin/python` y `/` en las rutas:

```powershell
$env:PROCESOS = "4"                          # cuántos procesos usa el motor (no cambia ningún resultado)
$py = ".venv\Scripts\python.exe"

# 1. Validación con quipus plantados (cifras de recuperación de la sección 3)
foreach ($c in "E2-N3-01-cadena-con-huecos-v1-calibracion", "E2-N0-02-cadena-ordenada-v1-calibracion",
               "E3-N1-24-bordes-grupo-v2-calibracion") {
    & $py -m quipu_lab.ejecutar "configs\$c.yaml" --tamano completa   # calibración de cada prueba: unas 1,6 horas de CPU las tres
    & $py -m quipu_lab.agregar "configs\$c.yaml" --tamano completa
}
& $py herramientas\combinar_3c.py particion --solo-cb01   # entrenamiento y validación, por anfitrión (segundos)
& $py herramientas\combinar_3c.py buscar --solo-cb01      # combinaciones de las 3 pruebas, solo con entrenamiento
& $py herramientas\combinar_3c.py validar --solo-cb01     # -> salidas\3c\solo-cb01\validacion.csv

# 2. Corpus real
& $py herramientas\configs_4.py --solo-cb01               # rehace las 26 configs\E4-*.yaml de este repositorio (salen iguales)
& $py herramientas\correr_4.py                            # las corre en los tres tamaños: unos 30 minutos con 4 procesos
& $py herramientas\analizar_4.py                          # valor q, p global y listas falsas (vuelve a correr 2000 barajadas: unos 3 minutos)
& $py herramientas\top10_4.py                             # pares de quipus que ocupan un solo puesto, auditorías, familia

# 3. Robustez: unas 2,5 horas con 4 procesos (lo más largo es el multiverso con 5000 barajadas)
& $py herramientas\robustez_5.py multiverso               # 44 maneras de hacer el análisis, 1000 barajadas
& $py herramientas\robustez_5.py bootstrap                # 300 repeticiones con ruido de lectura
& $py herramientas\robustez_5.py ref                      # la referencia sin ruido
& $py herramientas\robustez_5.py fuera                    # quitar una cuerda a la vez
& $py herramientas\robustez_5.py verificar                # comprueba que da los mismos z que la etapa 4 (segundos)
& $py herramientas\analizar_5.py
$env:B_MULTI = "5000"                                     # el multiverso con 5000 barajadas (el de la sección 2)
& $py herramientas\robustez_5.py multiverso
& $py herramientas\analizar_5.py
Remove-Item Env:\B_MULTI

# 4. Criterio del top 5 y ranking final
& $py herramientas\m1_seleccion.py --solo-cb01            # listas falsas sobre las mismas barajadas y criterio (unos minutos)
& $py herramientas\consolidar_6.py --solo-cb01            # -> salidas\etapa6\ranking_final.csv

# 5. Comprobaciones posteriores (secciones 2 y 3)
& $py herramientas\sensibilidad_bloques.py                # bloques que dependen de cuerdas sin nudos (segundos)
& $py herramientas\estabilidad_criterio.py                # estabilidad del top 5 final (segundos)
& $py herramientas\revision_estadistica.py                # revisión estadística posterior (unos minutos)
```

- **Cifras de recuperación:** en `salidas/3c/solo-cb01/validacion.csv`, la fila `cauchy[N3-01+N0-02+N1-24](w=1,1)` (el puntaje combinado) trae `R5_hom20_ficha` = 0,627 y `R5_hom20_papel` = 0,722: los 63 y 72 de cada 100 de la sección 3. Las mismas cifras que con la búsqueda completa del repositorio de trabajo, porque cada combinación se mide solo con sus propias pruebas. Las cifras contra los quipus reales (39 y 54) salen del paso 5 (`salidas/revision-estadistica/`).
- **Top 5 final:** en `salidas/etapa6/ranking_final.csv`, los 10 quipus que pasan el filtro en el orden del criterio (`puesto_final`); los 5 con `en_top5` son los de la sección 2. Lleva códigos de quipu: por eso `salidas/` no va a git.
- **Para ahorrar tiempo**, los pasos de análisis pueden partir de las salidas ya guardadas de las tres corridas largas: las calibraciones del paso 1 (`salidas/ensayos/`, `salidas/nulos/` y `salidas/agregado/` de cada calibración), las corridas E4 del paso 2 (`salidas/experimentos/`, `salidas/agregado/` y `salidas/puntajes/`; `correr_4.py` se salta lo que ya está completo) y las salidas crudas de `robustez_5.py` (`salidas/etapa5/`). Así lo comprobamos en una copia limpia de este repositorio: con las salidas de esas corridas de nuestra laptop y todo lo demás vuelto a calcular, dio el mismo top 5 y las mismas cifras de recuperación. Esas salidas no se publican porque salen de los datos del reto.
- La comparación con las listas coloniales reales (sección 1, punto 4) sale de `herramientas/tx02_genero.py`, que necesita las listas ya extraídas de *Textos andinos* (`d1_entradas.parquet`); no van en este repositorio.
- **Tres tamaños:** cada experimento se corrió primero con 10 quipus y 100 barajadas, luego con 50 y 1000, y solo entonces completo. Cada script dice al principio qué lee y qué escribe.

**Los datos de PiBot.** PiBot lee sus datos de `demo/datos/`, que no va en este repositorio: llevan el corpus del reto y los resultados. Se generan desde el SQLite oficial del reto (que no se redistribuye) y las salidas de los pasos de arriba. Las pruebas de JavaScript usan Node (sin dependencias). En Windows (PowerShell); en Linux o macOS, con `.venv/bin/python` y `/`:

```powershell
.venv\Scripts\python.exe demo\exportar_demo.py       # datos-real.js: el top 5, los valores p y el parecido de Python de las 448 fichas
.venv\Scripts\python.exe demo\exportar_corpus.py     # datos-corpus.js: las cuerdas de las 448 fichas (valor o sin nudos, grupos y color)
node demo\probar_pibot.js                            # el navegador da el mismo parecido que Python en las 448
.venv\Scripts\python.exe demo\fixtures_comparar.py   # los 223 casos de prueba de la búsqueda (la ficha, sus variantes, sintéticos y ficticios)
node demo\probar_comparar.js                         # el JavaScript da lo mismo que Python en los 223, bloque por bloque
```

- `demo/index.html` (PiBot) necesita `datos-corpus.js` y `datos-real.js`, y se abre con doble clic, sin servidor ni internet. Su página «Documentación» (`demo/documentacion.html`) no lee datos. El paquete ficticio `demo/datos/datos-demo.js` (40 khipus inventados, `FIC-01` a `FIC-40`) sí va: de ahí salen 40 de los 223 casos de prueba de la búsqueda.
- **Lo que esta copia no rehace sola.** `exportar_demo.py` lee además tres archivos de las otras ideas, que solo están en el repositorio de trabajo: la calibración de todas las ideas (`salidas/3c/validacion.csv` y `ks_detalle.csv`) y el catálogo de ideas (`especificaciones/tablero-ideas.csv`). Los 71 externos (`demo/exportar_externos.py`, que escribe `datos-externos.js`) salen de `salidas/externos/externos_demo.json`, que arma el repositorio de trabajo con los Excel del Khipu Field Guide 2026. Las fotos (`herramientas/fotos_quipus.py`, que escribe `demo/fotos/` y `datos-fotos.js`) necesitan los metadatos de museos ya descargados y bajan cada imagen de su museo, con su licencia; no se redistribuyen.
- **La red de parecidos:** `node demo\red_pares.js` (el parecido de cada par, con las mismas funciones de `demo/pibot.js`) y después `.venv\Scripts\python.exe herramientas\red_parecidos.py` (familias, mapa y control, con `networkx`; escribe `datos-red.js`). Necesita `datos-corpus.js` y `datos-externos.js`.
- **La letra** es Proxima Nova (Mark Simonson Studio): sus archivos van en `demo/fuentes/` y no se redistribuyen; sin ellos, PiBot usa la del sistema.

## 5. Uso del corpus

Está en [USO-DEL-CORPUS.md](USO-DEL-CORPUS.md): qué quipus se usaron, cómo se filtraron y qué evidencia salió de cada paso.

## 6. Uso de inteligencia artificial

**Ningún resultado numérico sale de una IA.** Todos salen del código de este repositorio y se pueden reproducir (sección 4). **El equipo (Pedro Casaverde y Gianina Alvarez) planteó el enfoque y revisó y decidió cada paso; la IA apoyó en el código y en los textos.**

| Herramienta | Para qué se usó | Cómo se controló |
|---|---|---|
| **Claude** (Anthropic), en Claude Code, con Claude Opus 5.5 y Claude Sonnet 5.5 | Apoyo para escribir y revisar el código, las pruebas y los scripts de análisis, siempre con revisión del equipo; organizar el trabajo por etapas; investigar la literatura; armar el catálogo de ideas; redactar los documentos (este README, el «Uso del corpus», el guion del pitch, las hojas de evidencia, los textos de PiBot y su página «Documentación»). Varias sesiones trabajaron en paralelo, cada una en su copia del repositorio | Cada prueba tiene ensayos con respuestas conocidas (la primera es la ficha QU1001) y se calibró con quipus plantados antes de mirar el corpus. Cada etapa tuvo una **revisión en otra sesión de la IA, que veía solo el código y la descripción de la idea, no los resultados**, y un «jurado simulado» que leía los documentos contra las tablas de origen. Sus hallazgos están corregidos o anotados. Las frases de las hojas de evidencia y de PiBot son plantillas que se llenan con números ya calculados (`herramientas/fichas_6.py`). PiBot trae dos pruebas que comparan lo que calcula en el navegador con Python (`demo/probar_pibot.js` y `demo/probar_comparar.js`) |
| **Codex** (OpenAI) | Auditorías puntuales del método y de los números, y propuestas de diseño para PiBot (la respuesta del reto con la mención, «Revisar un tramo», el panel «Por qué se parecen» y la red) | Cada hallazgo y cada propuesta se comprobó contra el código y los datos antes de aplicarlo. Por su auditoría se quitó de PiBot una cifra que no era una probabilidad válida (100 · (1 − lfdr)) |
| **Claude Haiku 4.5 en Amazon Bedrock** | Ordenar en categorías y cantidades las 72 recitaciones de *Textos andinos* ya extraídas (listas coloniales para comparar) | Salida estructurada, validación automática de las sumas y corrección donde falló; se guardaron las respuestas crudas. **Nunca se usó para puntuar** |
| Claude Haiku 4.5 en Amazon Bedrock (probado y **no adoptado**) | Redactar el texto para arqueólogos de la hoja de evidencia de un candidato | 2 de 2 textos entendían mal la evidencia (por ejemplo, decían que el quipu «supera a 50 listas falsas», cuando es al revés). No se usa |
| **AssemblyAI** | Transcribir las grabaciones del evento (charlas de Alejo Rojas, 27 y 28-nov; de Martti Pärssinen y de Dhavit Prem, 28-nov; y la mentoría del 28-nov) para tomar notas con minutos | Las notas citan el minuto. Las de las charlas de Rojas del 27-nov y de Pärssinen se compararon con las láminas oficiales |

La IA no decidió qué quipu es candidato: lo decide un criterio escrito en el preregistro, y lo que no se pudo comprobar se dice.

### Lo preparado antes del inicio

**Lo hecho antes del inicio.** Antes del inicio (26 y 27 de noviembre) revisamos la literatura, planificamos y preparamos el entorno de trabajo. Consultamos a la organización y nos indicó que hacer pruebas antes estaba permitido, pero no mostrar ni publicar resultados. De lo que está en este repositorio, solo dos archivos son de antes del inicio y los dos son de preparación del entorno: el formato de las configuraciones (`especificaciones/config.md`) y la lista de versiones de librerías (`requirements.txt`). El código del método y todos los resultados se hicieron durante la hackatón, después del inicio del 27 de noviembre a las 18:30. Este repositorio se publica sin el historial de trabajo, con un solo commit.

## 7. Ideas, datos y código de terceros

- **Datos del reto:** Open Khipu Repository 2.1.0 (https://doi.org/10.5281/zenodo.18025748, licencia MIT), en la selección de la organización. No se incluyen.
- **Modelo:** Rojas, A. (2026). Ficha QU1001 y presentación «Quipu Huánuco» (hackatonquipu.com), y la charla del 27 de noviembre de 2026.
- **khipu-null** (Crafter Research, 2026, MIT, commit 292abc3): **se comparó en la validación**, con nuestras pruebas y en los mismos ensayos. Encuentra 2 de cada 100 quipus plantados con ruido; **no se usa en el resultado**. Su prueba «top-k» inspiró cómo contar el top 5 contra las barajadas. **Su código no va en este repositorio**, que solo lleva el método final.
- **K-CAT** (Da Fieno Delucchi, 2025, MIT, commit 84f04a7): **se comparó en la validación**, en los mismos ensayos. Además, su buscador de sumas por ventanas, adaptado y marcado con su autor, se probó como variante exploratoria (puntaje combinado + K-CAT ventanas): no cambió los 10 primeros. No está en el resultado principal y **su código no va en este repositorio**.
- **Idea de usar un documento como modelo para buscar quipus:** es de Brezine, según Medrano (2021, p. 7), y del emparejamiento de Santa y Corongo de Medrano y Urton (2018). No es nuestra.
- **Medrano y Khosla (2024)** (material complementario, MIT, Zenodo 10.5281/zenodo.10472429): su recuento de sumas sirvió de referencia. Su 74 % es un recuento de coincidencias y su propia comparación con el azar produce más sumas: no es prueba de estructura intencional.
- Repositorios sin archivo de licencia (BertCh-khipu, Phuderoso, rdfgiraldez, samgeraci, Fibinachi, Clindaniel_Urton_2017 y openquipu.com): **solo se citan sus ideas; no se copió código**.
- Combinación de Cauchy: Liu, Y., y Xie, J. (2020). *Journal of the American Statistical Association, 115*(529), 393–402.
- **Fotos de museos** (solo en PiBot, para mirar la pieza): Ethnologisches Museum de Berlín y Linden-Museum Stuttgart (vía Deutsche Digitale Bibliothek), Världskulturmuseet de Gotemburgo (vía Europeana) y The Cleveland Museum of Art, cada una con su crédito y su licencia; del Smithsonian, solo el enlace a la ficha. **No van en este repositorio** (detalle en el «Uso del corpus»).
- **Letra Proxima Nova** (Mark Simonson Studio): **no va en este repositorio**.

La tabla completa de cada fuente y cómo se usó está en el **anexo** al final.

### Bibliografía etnohistórica

- Rojas, A. (2026, 27 de noviembre). *Charla del corpus y modelo etnohistórico* [Conferencia]. Hackatón Global del Quipu 2026, Instituto Superior Privado Khipu, Cusco, Perú.
- Pärssinen, M. (2026, 28 de noviembre). *Etnohistoria del Quipu* [Conferencia]. Hackatón Global del Quipu 2026, Cusco, Perú. Citado por tres puntos: el orden importa en tributos y trabajo; las unidades decimales eran aproximadas; una cuerda sin nudos puede ser cero, cuenta pagada o dato perdido. Sus «manojos» al inicio del quipu (con Urton, 2024) indican de qué trata, como el *kayte* de Hyland: tampoco se pueden medir con las columnas del reto. Las citas salen de una transcripción automática de la charla.
- Murra, J. V. (1983). La mit'a al Tawantinsuyu: prestaciones de los grupos étnicos. *Chungará*, (10), 77–94.
- Murra, J. V. (1982). The mit'a obligations of ethnic groups to the Inka state. En G. A. Collier, R. I. Rosaldo y J. D. Wirth (Eds.), *The Inca and Aztec states, 1400–1800*. Academic Press. Extracto: *Report from the general inspection of the Chupaychu*, World History Commons. La ficha de Rojas cambia algunas cifras de Murra: restituye el oro y la plata, y pone cargadores 40 y sal 40. El modelo representa lo que los curacas declararon del tiempo del Inca.
- Hyland, S. (2016). How khipus indicated labour contributions in an Andean village: An explanation of colour banding, seriation and ethnocategories. *Journal of Material Culture, 21*(4), 490–509. https://doi.org/10.1177/1359183516662677 — leído completo. En su modelo de Anchucaya la **posición** del grupo de cuerdas marca la tarea de trabajo (p. 495) y el color marca quién aportó (un ayllu o una persona); no hay sumas por bloque. Lo citamos como antecedente **compatible** con la prueba de los espacios entre grupos, nunca para el color. Alejo Rojas aparece en la p. 498 como quien identificó los quipus de Anchucaya del MNAAHP.
- Hyland, S. (2020). Subject indicators and the decipherment of genre on Andean khipus. *Anthropological Linguistics, 62*(2), 137–158. https://doi.org/10.1353/anl.2020.0004 — leído completo (versión aceptada del autor). El género lo marca el *kayte*, un atado al inicio del cordón principal; advierte que sin entender primero la tipología el análisis computacional no avanza (p. 31 de la versión aceptada del autor).
- Medrano, M. (2021). Khipu transcription typologies: A corpus-based study of the *Textos andinos*. *Ethnohistory, 68*(2), 311–341. https://doi.org/10.1215/00141801-8801912 — artículo no leído (es de pago); la tipología se tomó del TextosBook del Khipu Field Guide, que usa los datos de Medrano.
- Medrano, M. A. (2022). *The promise of Andean khipu transcriptions: A multi-scale investigation* [Tesis de MPhil, University of St Andrews]. https://doi.org/10.17630/sta/667 — no se pudo leer (repositorio caído).
- University of St Andrews. (2021). *Decipherment and history: Recovering Peru's Andean heritage* [Caso de estudio de impacto, REF 2021, UoA 22].
- Medrano, M., y Urton, G. (2018). Toward the decipherment of a set of mid-colonial khipus from the Santa Valley, coastal Peru. *Ethnohistory, 65*(1). Se conoce por FitzPatrick (2024) y Medrano (2020); el artículo es de pago.
- Urton, G., y Chu, A. (2015). Accounting in the King's Storehouse: The Inkawasi Khipu Archive. *Latin American Antiquity, 26*(4), 512–529. De su material complementario (apéndice I, inventario de los quipus de Inkawasi) salen los pares de quipus atados o que coinciden, que no ocupan dos puestos del ranking.
- Urton, G., y Chu, A. (2019). The Invention of Taxation in the Inka Empire. *Latin American Antiquity, 30*(1), 1–16. Citados los dos para decir que el archivo de Inkawasi es contabilidad de almacén y tributo (mención del puesto 16, sección 2).
- Chirinos (2026) y las demás entradas del blog del Khipu Field Guide se citan sin página (no la tienen).
- Glosario: González Holguín (1608), entrada «Curaca»; Guaman Poma (f. 360 [362]).

## 8. Estructura del repositorio

Este repositorio lleva **el código de PiBot** y, del análisis, **solo el método final** (el puntaje combinado), su validación con quipus plantados, los análisis del top 5 y sus pruebas. Las otras ideas que probamos están descritas en el «Uso del corpus», pero su código no va aquí. Los datos de PiBot no van: se generan (sección 4).

| Carpeta o archivo | Qué hay |
|---|---|
| `demo/` | PiBot: la página (`index.html`, `pibot.js`, `pibot.css`), su documentación (`documentacion.html`), la búsqueda de sumas (`comparar.js`), el dibujo de los khipus (`dibujo.js`), la letra (`fuentes.css`), la comparación animada (`pibot-anim.js`) y la vista de la red de parecidos (`pibot-red.js`); los exportadores de sus datos (`exportar_*.py`, `paquete.py`), sus pruebas (`probar_pibot.js`, `probar_comparar.js` con `fixtures_comparar.py`), el parecido de cada par para la red (`red_pares.js`) y el paquete ficticio que usan esas pruebas (`datos/datos-demo.js`) |
| `quipu_lab/` | El motor: datos, modelos, las tres pruebas del puntaje combinado (`quipu_lab/detectores/cadena.py` y `quipu_lab/detectores/bordes.py`), comparación con el azar, métricas, combinación y robustez |
| `configs/` | Un YAML por experimento del método final (prueba, comparación con el azar, modelo, semilla, tamaño) |
| `herramientas/` | Los scripts de cada paso de la sección 4 (validación, corpus, robustez, criterio del top 5, ranking final y revisiones posteriores), y los de PiBot: la red de parecidos (`red_parecidos.py`) y las fotos de museos (`fotos_quipus.py`) |
| `tests/` | Pruebas con pytest |
| `especificaciones/` | Preregistro, formato de las configuraciones y cómo se usó cada fuente externa |
| `docs/figuras/` | Las figuras de este README |
| `requirements.txt`, `pytest.ini` | Versiones fijadas de las bibliotecas y configuración de las pruebas |
| `USO-DEL-CORPUS.md`, `LICENSE` | El «Uso del corpus» (sección 5) y la licencia (sección 9) |

## 9. Licencia

Código bajo licencia **MIT** (archivo `LICENSE`). La licencia cubre nuestro código y nuestros textos. **No cubre los datos del reto**, que no se incluyen y no se redistribuyen, ni el código de terceros, que conserva la suya, ni las fotos de museos ni la letra Proxima Nova, que tampoco se incluyen.

## Anexo: cada fuente externa y cómo se usó

Ningún dato externo cambió el ranking principal: la respuesta sale solo del corpus oficial. La tabla es la de `especificaciones/como-se-uso.csv`; la columna «Afecta» dice si una fuente tocó el ranking, la validación o solo el contexto.

| Fuente | Qué parte | Para qué | Afecta |
|---|---|---|---|
| Open Quipu (open-quipu/quipus, MIT; organización del evento), edición Medium | 52.706 cuerdas de todos los niveles: padre, clasificación del OKR (T cuerda superior, M marcador…), grupo y espaciado real del grupo | Subsidiarias, cuerdas superiores y espacio entre grupos (TX-18); explica la posición repetida de [código]; corpus `oficial_medium` (mismas 37.526 cuerdas del reto con columnas extra) | Solo contexto y columnas nuevas: el ranking principal sigue saliendo de `quipus_limpios` |
| Open Quipu, ediciones Small y Large | Small: se comprobó que sus 37.526 cuerdas son las del reto; Large: niveles de grupo (`CLUSTER_LEVEL`) | Verificar que el corpus oficial no cambió; saber qué grupos cuelgan de una subsidiaria | Solo validación |
| Khipu Field Guide 2026 (Khosla), Excel por quipu y hoja ChangeLog | Los 711 Excel: valores y colores corregidos de 585 fichas del corpus; 126 quipus extra; 8.416 filas de ChangeLog | Corpus ampliado (segunda lectura corregida): corrige las erratas de decimal de [código] y [código] y sirve de lectura alternativa para la robustez de la etapa 5 | Corpus ampliado y robustez; no cambia el ranking principal |
| Khipu Field Guide 2026 (Khosla), Excel por quipu: los quipus que no están en el corpus oficial | De los 126 quipus extra del KFG, 71 externos: salen 10 fragmentos de un quipu del corpus, 3 piezas de una ficha del corpus (por código y alias), 1 gemelo por huellas (detector de duplicados aprobado) y 41 con menos de 10 cuerdas con valor | Comparar el modelo con quipus de fuera del corpus (pedido del mentor): valor p de CB-01 por el mismo camino que el corpus (Besag–Clifford, comprobado contra 20 fichas de la etapa 4), parecido con el modelo, cuerdas que valen la suma de otras y puesto hipotético entre las 447 fichas del corpus con puesto; en PiBot se suman a la lista solo si se pide («+ 71 khipus del Khipu Field Guide»), con la etiqueta «externo» | Solo referencia: no entra al ranking oficial ni al top 5, que no cambian |
| Open Khipu Repository 2.1.0 (Zenodo) | Comparación de `khipu.db` y `AS1-AS9.db` con el SQLite oficial (huellas iguales); niveles de grupo vía Open Quipu Large | Confirmar que es la fuente del corpus oficial | Solo validación |
| Khosla y Medrano (s. f.), KFG TextosBook; Pärssinen y Kiviharju (2004, 2010), *Textos andinos* | Las 72 recitaciones en español, con 3.000+ cantidades extraídas con su cita exacta (m_04, m_05, m_07–m_11, m_14–m_16, m_23, m_55, m_59…) | Segunda versión del modelo (m_04 contra la ficha), plantillas rivales para la especificidad (nivel 2) y calibrar la tolerancia con tres lecturas del mismo tributo (m_14–m_16) | Plantillas y controles; no cambia el ranking principal |
| FitzPatrick (2024), preprint OSF (CC BY 4.0) | Tablas 1 a 6: los seis quipus de Santa ([código]–[código]), 133 grupos de seis cuerdas y los tributarios por pachaca del padrón de Corongo de 1670 | Comprobar que nuestros datos coinciden con el artículo (804 cuerdas colgantes, grupos de seis). El método no se pasó por este caso: el emparejamiento de Santa se basa en grupos y colores, no en sumas por tramos (Medrano y Urton 2018 es de pago) | Solo validación de los datos; no es un control del método |
| Bonilla (2026), Zenodo (CC BY 4.0) | Reporte y notas (sus programas y tablas de padrones no vienen en el paquete): control con padrones coloniales de otras provincias (0 de 18 pruebas) | Control negativo: se tomaron las mismas familias de padrones del TextosBook (Chucuito, Jauja, Huaraz, Huánuco, Canta) como plantillas que el método no debe encontrar | Validación (nivel 3) |
| Murra (1983), «La mit'a al Tawantinsuyu», *Chungara* 10 | Agrupación de las cuerdas en etnocategorías (OCR leído cuerda por cuerda) | Hipótesis principal de las 6 categorías locales (NV-12): tres pares y tres tríos que suman 800 y 580 | Plantilla y contexto etnohistórico |
| Rojas, A. (2026). Charla del 27-nov | Posición como variable n.º 1; anclaje opcional | Decidir qué columnas de Medium se agregan (espaciado de grupo, clasificación) | Solo diseño |
| Open Khipu Repository 1.0.0 (Zenodo 5037552; Open Khipu Repository Team, MIT) | Tablas crudas `cord`, `knot`, `ascher_cord_color` y `cord_cluster` de la versión de 2021, con 17 fichas que la 2.x ya no trae (las «29 registros alternativos» del catálogo son 17 fichas con 1.036 cuerdas en 13 quipus del corpus) | Lectura alternativa `okr100` (578 fichas, mismas columnas que `quipus_limpios`) para la pregunta de robustez «¿el top 5 resiste otra lectura?»; la receta se validó antes sobre el OKR 2.1.0 (reproduce el corpus oficial al 100 % en valor, color, posición y grupo). Las fichas retiradas van aparte (`okr100_retirados`) | Solo robustez (etapa 5); no entra al ranking principal |
| Corpus maestro de dariodemh (Zenodo 24600101, MIT) | `maestro_cuerdas.csv` y `maestro_quipus.csv` (cuerdas colgantes de nivel 0 de 587 fichas del corpus), unidos por el puente de alias de dariodemh | Lectura alternativa `dariodemh` (otra transcripción del mismo corpus: el valor coincide con el oficial en 90,4 % y el color en 72 %, sobre todo porque escribe W:AB donde el OKR escribe AB:W) | Solo robustez (etapa 5): muestra que la regla simétrica de color importa |
| Khipu Field Guide, Excel 2026 (fichas AS), alineadas por contenido | Las 9 fichas del suplemento AS1–AS9 ([código]–[código]), cuyas cuerdas el KFG numera en otro orden que el corpus | Emparejar cada cuerda del corpus con la del KFG de igual valor: 3 fichas conservan el orden exacto ([código], [código], [código]), 2 casi ([código] y [código]) y 4 lo cambian ([código], [código], [código], [código]); el orden importa para las cadenas de suma | Solo robustez y aviso: el corpus `ampliado` usa el orden del KFG en esas 9 fichas |
| OKR 2.1.0 (`khipu_main`), KFG 2026 (fichas y catálogo), van der Meulen y Kraemer (2025), Thompson (2025) | Procedencia, región, museo, número de museo, edad registrada, número de referencias y cambios; tabla de departamento, provincia y distrito por nombre de procedencia; 222 notas de Thompson a los Ascher | Tabla de metadatos por quipu para la lista del arqueólogo: la procedencia del corpus falta en 225 de 600 quipus y estas fuentes completan 35 más; ningún valor se inventa | Solo contexto (lista del arqueólogo, fichas de finalistas); no puntúa |
| Khipu Biblio Cross-Reference v09 (Thompson, Figshare) y catálogo del KFG | 3.095 conexiones literatura-quipu con año y obra | Historial de publicación de cada quipu (número de citas, primer y último año): 3.021 citas resueltas a 646 fichas | Solo contexto (ficha del finalista) |
| Cherkinsky y Urton (2014), Radiocarbon chronology of Andean khipus, Open Journal of Archaeometry 2:5260 | Tabla 1: 33 mediciones de radiocarbono (laboratorio, muestra, d13C, edad 14C) | Previa temporal por quipu: 17 mediciones se unen con un quipu del corpus por número de museo o alias (entre ellas las de los cuatro quipus de Santa, [código], 0325, 0327 y 0328, 316–364 años BP) | Solo contexto (punto «fecha» de la lista del arqueólogo); no puntúa |
| Catálogos de museos en línea: Deutsche Digitale Bibliothek, Europeana, Smithsonian Open Access y Cleveland Museum of Art (APIs abiertas) | 744 registros de objetos «khipu/quipu» con museo, número de inventario, fecha, procedencia y licencia | Unir por número de inventario: 90 registros de Berlín (DDB) corresponden a 78 quipus del corpus; sirven para citar la colección y verificar la procedencia | Solo contexto (ficha del finalista) |
| Chirinos y Cocero (2024), Estudio de la organización territorial indígena en el Perú central del siglo XVI mediante SIG, Espacio, Tiempo y Forma VI.17 (CC BY-NC 4.0) | Tablas 6–8 (tributo de Canta 1553 por parcialidad y por agrupación; población tributaria de 1549) y Tabla 9 (1.901 indios de Conchucos 1543 por pueblo y guaranga) | Escala de los números y de las proporciones de un tributo real (TX-15): las sumas de cada tabla se comprobaron contra los totales que declara el artículo y las tres guarangas de Conchucos dan 425, 687 y 789 | Solo contexto y plantilla de control de proporciones; no es evidencia de Huánuco |
| GeoNames (CC BY 4.0), archivos PE.zip y CL.zip del 27-nov-2026; sustituye al nomenclátor del IGN, que no tiene descarga abierta | Coordenadas de 29 lugares (sitios, localidades, ciudades) a los que se llevó la procedencia de 399 de 600 quipus con una tabla de reglas a mano; referencias: ciudad de Huánuco y La Unión (Dos de Mayo) como sustituto cercano de Huánuco Pampa, que GeoNames no trae | Distancia en línea recta a Huánuco como previa geográfica gruesa (TX-13): mediana 344 km a la ciudad de Huánuco; 201 quipus quedan sin dato y la precisión va escrita en cada fila | Solo contexto y previa gruesa (nunca entra al ranking principal) |
| Urton y Brezine (2014), «Una tipología del khipu», actas Quipu y Tocapu (Qhapaq Ñan), Tabla 1 | Doce archivos de quipus con su número de ejemplares (suman 222 de los 451 de la Khipu Database; 229 sin procedencia) | Tamaño de las colecciones por procedencia como contexto de los candidatos; la suma coincide con el total declarado | Solo contexto |
| Bonilla (2026), notas del paquete de Zenodo (PRERREGISTRO_posteriores.md), cifras del padrón de Atcor de la Visita de Huánuco 1562 | 20 clases de vivos, 5 de muertos y 14 del resumen del visitador (suman 137, 29 y 166); copiadas por Bonilla de la imagen del original, que no tenemos | Plantilla candidata para el control negativo (un padrón real que el método no debe encontrar en ningún quipu); no verificada contra el original | Solo contexto y plantilla de control negativo |
| Medrano y Khosla (2024), material complementario (repositorio de Khosla, MIT; Zenodo 10.5281/zenodo.10472429), carpeta `khipufieldguide-data-science-khipu-article` | Los 7 capítulos de `source/` y los CSV de `data/` (relaciones de suma de Ascher y resumen de 650 quipus) | Tasa base y control; no puntúa: cifras de sumas de Ascher, asimetría derecha/izquierda, cuerdas superiores, tamaños de grupo y su nulo de Monte Carlo (que da 2,5 veces más sumas que el corpus real) | Solo contexto y controles (nunca entra al ranking principal) |
| khipu-null v0.1.2 (Crafter Research 2026; MIT; https://github.com/crafter-research/khipu-null; commit 292abc3eb36571a83dcb529ea91ae9436768b997) | Su código tal cual: `khipu_null.features` (group_size, first_cord_range, value_range) y `khipu_null.rank.score`; no se usan su nulo, su p ni su q ni `corpus.py`/`cli.py`. Cargado desde recursos/externos con importlib, `python -I`, sin red y sin instalar nada, después de leer sus 464 líneas | TV-07: vara externa. Se corre sobre los mismos ensayos fijos de la O1 con un patrón escrito solo con la ficha (grupos de 3, primera cuerda de cada tanda de 6 entre 120 y 400, valores entre 40 y 500) y se compara con N3-01, N4-09 y N3-01+N1-24 | Solo comparación; no entra a ningún ranking ni a la lista del arqueólogo. Se cita en el README (etapa 7) |
| K-CAT, Khipu Computational Analysis Toolkit (Agustín Da Fieno Delucchi 2025; MIT; https://github.com/adafieno/khipu-computational-toolkit; commit 84f04a7ca79d5906622cd1173c3c6f83dd16a24b) | `KFGSummationDetector.detect_pendant_pendant_sum` (sin tocar) y su buscador de ventanas `_find_windows_optimized` (adaptado por nosotros a los objetivos de la ficha); una subclase nuestra solo anula la lectura de su base de datos. Cargado desde recursos/externos con importlib, `python -I`, sin red; leído antes de ejecutar | TV-10 (unida a TV-07): vara externa de sumas y prueba de si su buscador de ventanas exactas suma a N3-01 + N1-24 (3C) | Solo comparación y, si la 3C lo adopta, una señal más de combinación con su autor citado; su tratamiento del vacío como 0 no se adopta |
| Hyland (2016), How khipus indicated labour contributions in an Andean village, Journal of Material Culture 21(4):490–509 | Texto completo (AAM y versión de la editorial, bajados a mano por el equipo; mismo texto, citado con las páginas del número): el modelo de Anchucaya (pp. 493–505), Santa (pp. 503–504) y la nota 17 (p. 507) | Respaldo de la posición, no del color: en su modelo la posición del grupo o de la cuerda marca la tarea de trabajo (p. 495) y el color marca quién aportó (ayllu o persona); banda = dato individual, seriación = dato agregado (p. 505); no hay sumas por bloque. Etnocategorías: pares persona-animal y lista sin orden de importancia (p. 494) | Solo contexto (argumento etnohistórico); no entra al ranking |
| Hyland (2020), Subject indicators and the decipherment of genre on Andean khipus, Anthropological Linguistics 62(2):137–158 | Texto completo (AAM, 43 p., bajado a mano por el equipo; se cita «p. X del AAM»): los kaytes del inicio del cordón principal como indicadores de género (pp. 8–11, nota 2 p. 33), la tipología de Salas (p. 14), los quipus incas de Berlín con kayte (pp. 15–16), Santa con un solo kayte para el conjunto y el lugar como indicador (pp. 30–31), la jerarquía de lectura y la advertencia sobre el análisis computacional (pp. 29, 31) | Definir qué indica el género y decir que no se mide con las columnas del reto (el modelo no tiene kayte); procedencia y conjunto como indicio de género en las fichas de los finalistas; respaldo del control de Santa; frases para el pitch | Solo contexto; no puntúa |
| Medrano (2021), Khipu transcription typologies: A corpus-based study of the Textos andinos, Ethnohistory 68(2):311–341; tipología tomada de la columna «Type» del KFG TextosBook (metadatos de Medrano) | Resumen oficial (Semantic Scholar) y las columnas Type, Pre/Post Conquest y currency de las 72 recitaciones del TextosBook (`recitations/index.md`, `analyses/102_00_TA_Build_Database.md`); el artículo es de pago y no se leyó | Definir el género del modelo (m_04 = Pnum, prehispánico, sin moneda) y agrupar las plantillas rivales: m_23 del mismo tipo; m_05, m_59, m_14–m_16 y m_07–m_11 de la misma forma pero posteriores; Summ (con m_55), Pnar y Elicit como controles negativos | Validación y contexto (orden de plantillas rivales y controles); no cambia el ranking principal |
| FitzPatrick (2024), preprint OSF (CC BY 4.0), texto y bibliografía | Pp. 7, 8, 21, 26–27 y 29 (lo que cita de Hyland 2016, Hyland 2020 y Clindaniel 2019) y la bibliografía (pp. 34–37) | Conocer el contenido de Hyland con página mientras no se tenga su texto; buscar obras que faltan | Solo contexto |
| University of St Andrews (2021), caso de impacto REF 2021 «Decipherment and history: Recovering Peru's Andean heritage» | P. 1: Hyland «descifró los dos patrones de color más comunes» (referencia R3 = Hyland 2016) y la lista de sus obras | Confirmar qué aporta Hyland (2016) y hallar obras suyas que faltan (Khipu historiography, 2020) | Solo contexto |
| Pärssinen, M. (2026, 28 de noviembre). Etnohistoria del Quipu [Conferencia], Hackatón Global del Quipu 2026 | Transcripción automática de la charla (charlas/2026-11-28-charla-1115, fuera de git): Fig. 10 (cuerda sin nudos = 0, ejemplo teórico), quipus deshechos al terminar de pagar (Textos andinos II), «en tributos o prestaciones de trabajo este orden es importante», Angaraes (99 y 82 tributarios = una pachaka) y los «manojos» (Urton 2024) | Respaldar la cadena ordenada (N0-02) y la tolerancia de las sumas; declarar la lectura «cero» de las cuerdas sin nudos como alternativa; nombrar un límite (los manojos, como el kayte, no se miden con las columnas del reto) | Solo contexto (no cambia el ranking) |
| Urton, G., y Chu, A. (2015). Accounting in the King's Storehouse: The Inkawasi Khipu Archive. Latin American Antiquity, 26(4), 512–529. Apéndice I (material complementario), «Inventory of Inkawasi khipus» | Apéndice I, pp. 1–2: inventario de los quipus de Inkawasi, con los 9 pares que están atados o cuyos valores coinciden; el archivo como contabilidad de almacén | Que dos quipus atados o que se copian no ocupen dos puestos del ranking (TD-06, `herramientas/top10_4.py`); y, en el README, decir que el puesto 16 por valor p viene de un archivo estudiado como contabilidad de almacén y tributo, otro género que el del modelo | Solo la regla de pares (TD-06): 7 quipus, del puesto 47 hacia abajo, no ocupan puesto propio; no toca a los 10 que pasan el filtro ni al top 5 |
| Urton, G., y Chu, A. (2019). The Invention of Taxation in the Inka Empire. Latin American Antiquity, 30(1), 1–16 | Que el archivo de Inkawasi se ha estudiado como registro de tributo (no se usó ningún dato del artículo) | Decir, junto con Urton y Chu (2015), que el puesto 16 por valor p viene de un archivo de otro género que el del modelo, y por eso se deja fuera de la lista | Solo contexto (no cambia el ranking) |
| Fotos de museos con licencia abierta: Ethnologisches Museum (Staatliche Museen zu Berlin) y Linden-Museum Stuttgart, vía Deutsche Digitale Bibliothek; Världskulturmuseet (Gotemburgo), vía Europeana; The Cleveland Museum of Art Open Access; Smithsonian Open Access (NMNH y NMAI: solo el enlace) | 130 fotos de 126 quipus (123 del reto y 3 externos) y 6 enlaces sin foto (el Smithsonian no publica la imagen de esos quipus). Licencias: CC BY-NC-SA 4.0 (115), CC0 1.0 (12), CC BY-NC-SA 3.0 DE (1) y CC BY-NC-ND 4.0 (2). Emparejadas por museo y número de inventario: confianza alta en 101 quipus y media en 25; las de confianza baja no entran | Mostrar la pieza real en la vista de detalle de PiBot («Fotos»), siempre con su crédito, su licencia y el enlace a la ficha del museo; solo reducidas de tamaño (1600 px de lado largo como máximo), sin recortes ni retoques | Solo para mirar: no entran en ningún cálculo ni cambian el ranking ni el top 5 |
| Khipu Field Guide 2026 (Khosla): los 71 externos, junto con las 448 fichas del reto, en la red de parecidos de PiBot (con `networkx` 3.7, licencia BSD, para las familias y el mapa) | 519 quipus y 268 842 comparaciones (el parecido de PiBot en los dos sentidos, promediado); cada quipu unido a sus 5 más parecidos con similitud de al menos 50: 2104 líneas, 13 familias (Louvain) y 1 suelto. Etiquetas del control: región, sitio y museo (de la procedencia y el museo) y quien transcribió (del alias) | Explorar familias de quipus con la misma forma de sus sumas, y probar con 2000 barajadas de las etiquetas si juntan quipus del mismo lugar: las familias mezclan lugares; solo hay una preferencia chica por el mismo sitio y el mismo museo (sobre todo Incahuasi), que no viene de quién los transcribió | Solo exploración: no entra al ranking ni al top 5 |
