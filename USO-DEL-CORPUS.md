# PiBot: comparador de khipus · Uso del corpus

Desarrollado por el equipo PiBot (Pedro Casaverde y Gianina Alvarez) para la Hackatón Global del Quipu 2026.

Entregable 5 de las bases: qué quipus usamos, cómo los filtramos o muestreamos y qué evidencia obtuvimos. **Pregunta principal: Nivel 2**, respaldada por el Nivel 3.

> **Versión sin códigos.** Los candidatos se nombran «candidato 1 a 5». Sus códigos, museos y las cuerdas que hay que revisar están en PiBot, en las hojas de evidencia y en el «Uso del corpus» entregado al jurado.

## Cómo usa PiBot el corpus

**Las 448 fichas del reto.** PiBot compara la entrada con las mismas 448 fichas con datos suficientes del §3 (al menos 10 cuerdas con valor). De cada una usa solo:

- **las cuerdas colgantes,** las que cuelgan del cordón principal, en su orden; las cuerdas atadas a otra cuerda (subsidiarias) no entran en las sumas;
- **el valor de cada cuerda.** Una cuerda sin nudos **nunca vale cero**: queda como dato que falta, y en la búsqueda cuenta como un valor desconocido entre 0 y el valor más alto de la ficha, sin contar rarezas, igual que en Python;
- **los grupos físicos** (los espacios entre grupos de cuerdas) y **el color**, solo como patrón dentro del khipu («color 1, 2, 3…»), nunca por su nombre;
- **el código, el alias, el museo y la procedencia** del SQLite, para buscar y mostrar; de la procedencia sale la región del filtro «Región» (Lima, Ica, otra o sin dato);
- **los resultados ya calculados en Python:** el valor p de cada prueba y del puntaje combinado, el top 5 y el parecido con el modelo. El navegador no recalcula ningún valor p, y su búsqueda da el mismo parecido que Python en las 448 fichas.

**Los 71 externos del Khipu Field Guide 2026.** De los 126 quipus extra del KFG (§1) quedan 71 que no repiten ninguna ficha del corpus: salen 10 fragmentos de un quipu del corpus, 3 piezas de una ficha del corpus, 1 gemelo por huellas y 41 con menos de 10 cuerdas con valor (la misma regla del corpus). Su valor p se calculó por el mismo camino que el del corpus, comprobado antes contra 20 fichas. PiBot los suma a la lista solo si se pide («+ 71 khipus del Khipu Field Guide») y con la etiqueta «externo»: **no entran al ranking ni al top 5.** Se comportan como el corpus: 6 de los 71 tienen p ≤ 0,05 (el 8 %, contra el 7 % del corpus).

**Las fotos de museos.** Son solo para mirar la pieza: no entran en ningún cálculo.

| Fuente | Museo | Licencia de la imagen | Fotos | Khipus |
|---|---|---|---|---|
| Deutsche Digitale Bibliothek | Ethnologisches Museum, Staatliche Museen zu Berlin | CC BY-NC-SA 4.0 (115 fotos) y CC BY-NC-SA 3.0 DE (1) | 116 | 115 |
| Deutsche Digitale Bibliothek | Linden-Museum Stuttgart | CC BY-NC-ND 4.0 | 2 | 2 (externos) |
| Europeana | Världskulturmuseet, Gotemburgo | CC0 1.0 | 8 | 8 |
| Europeana (fotos de archivo de Gotemburgo) | Världskulturmuseet | CC0 1.0 | 2 | 1 (de Berlín, que ya tenía su foto) |
| Cleveland Museum of Art Open Access | The Cleveland Museum of Art | CC0 1.0 | 2 | 1 (externo) |
| Smithsonian Open Access | NMNH y NMAI | El museo no publica la foto de estos khipus | 0 | 6, con solo el enlace a su ficha |
| **Total** | | | **130** | **126 con foto (123 del reto y 3 externos) y 6 con solo el enlace** |

- **Siempre con su crédito,** su licencia y el enlace a la ficha del museo, a la vista junto a la foto. Solo se reducen de tamaño (1400 px de lado largo como máximo, en formato WebP para que carguen rápido), sin recortes ni retoques.
- **El emparejamiento es por número de inventario:** el mismo museo y el mismo número, normalizando solo la escritura (espacios, puntos, ceros a la izquierda). Confianza alta en 101 khipus (el número es de un solo khipu) y media en 25 (el número del museo agrupa varios khipus, y el título de la foto lo avisa). Si solo coincide una parte del número, o el OKR y el KFG dan números distintos para el mismo khipu, la foto no entra.
- Del top 5, solo el candidato 2 tiene foto; del candidato 3 hay solo el enlace a su ficha.
- Las fotos no van en el repositorio: `herramientas/fotos_quipus.py` las baja de cada museo.

**La red de parecidos (exploratoria).** Une los 519 khipus (448 del reto y 71 externos): cada uno, con sus 5 más parecidos que lleguen al menos a 50 en el parecido de PiBot. Salen 2104 líneas y 13 familias. Una prueba con 2000 barajadas de las etiquetas dice que **las familias mezclan lugares**: solo hay una preferencia chica por el mismo sitio y el mismo museo (unas 21 líneas de más entre khipus del mismo sitio, sobre todo de Incahuasi), que no viene de quién los transcribió, y la región sola no alcanza. **No cambia el ranking ni el top 5.**

## 1. Qué corpus

- **Corpus oficial (la respuesta sale solo de aquí):** `quipus_hackathon.sqlite`, versión 2026-11-22, vista `reto_color_valor_posicion`. Es la selección de la organización sobre el Open Khipu Repository 2.1.0: **600 unidades QU**, de las cuales **582 tienen cuerdas** que cuelgan del cordón principal (37 526 cuerdas). Algunas unidades tienen dos registros KH; cada registro se trata como una secuencia aparte, así que son **587 registros**.
- **Modelo:** la ficha QU1001 (antes QU10001) publicada por la organización, con los 7 grupos de la web. Variante: el texto de 1549 (la recitación de los chupaychu en *Textos andinos*), que se reporta al lado, nunca en lugar de la ficha.
- **Corpus ampliado (solo comparación):** 713 registros, con las correcciones de valores y colores del Khipu Field Guide 2026 y 126 quipus que no están en la selección oficial. Con él, los cinco primeros por valor p son los mismos.
- **Lecturas alternativas (solo robustez):** los registros retirados del OKR 1.0.0 y la base de dariodemh. Con la de dariodemh cambia uno de los cinco primeros por valor p.
- **El top 5 final se eligió solo con el corpus oficial.** Lo externo es público, tiene licencia, está citado con cómo se usó (anexo del README) y no entra al ranking.

## 2. Cómo se limpió (sin borrar nada)

| Regla | Por qué |
|---|---|
| Una cuerda sin nudos **no vale cero**: queda como dato que falta, y en las sumas cuenta como un valor desconocido entre 0 y el valor más alto del quipu, sin contar rarezas | Lo pide la organización («una cuerda sin nudos no se interpreta automáticamente como cero») y es lo que más mueve el ranking (ver §4.4) |
| Duplicados, fragmentos y lecturas invertidas se **marcan**, no se borran (8 pares de posibles duplicados, uno de ellos un fragmento; 1 par de lecturas invertidas; 2 erratas decimales) | Para que un mismo quipu no ocupe dos puestos del ranking; se comprobó que ningún gemelo lo hace |
| Cada registro KH es una secuencia aparte | En unidades con varios registros no hay un orden físico único |
| Colores: el código completo (`FULL_COLOR`), sin simplificar; se usan como **patrón** dentro del quipu («color 1, 2, 3…»), no como identidad | Lo pidió Alejo Rojas en la charla (minuto 19:02) |
| Posición: el orden de las cuerdas y los **grupos físicos** (los espacios entre grupos de cuerdas) | Alejo Rojas: «primero es la posición, luego el valor y finalmente el color» |
| Cuerdas atadas a otra cuerda y nudos: no se usan directamente (solo el valor de cada cuerda que cuelga del cordón principal) | Así viene el reto; la ficha tiene dos cuerdas atadas a otra que están fuera de las sumas |

## 3. Cómo se filtró y muestreó

![El embudo](docs/figuras/embudo.png)

| Paso | Cuántos | Criterio |
|---|---|---|
| Unidades del inventario | 600 | Selección oficial |
| Con cuerdas | 582 unidades, 587 registros | Las 18 restantes no tienen cuerdas exportables |
| **Con datos suficientes** | **448 registros** (de 445 unidades; 447 tienen puntaje combinado) | Al menos 10 cuerdas con valor; fijado en el preregistro antes de ver resultados. Es el conjunto de quipus probados sobre el que se ajusta el valor p |
| Pasan el filtro de señal | 10 | Valor q < 0,20 (de ellos, 8 con q < 0,05; 3 con p global < 0,05) |
| **Top 5** | 5 | Criterio escrito en el preregistro después de ver el orden por valor p y antes de calcular el orden que produce; promedia señal, especificidad, bloques y espacios entre grupos o color (README, §2). Si a los quipus sin dato de grupos o color se les pone 0 en vez del valor por regla, el top 5 es el mismo |
| Evidencia fuerte | 0 | Ninguno gana a las listas falsas ni aguanta la prueba de ruido |

**Muestreo para validar el método (antes de mirar el corpus).** Los Huánucos «plantados» se escondieron en versiones barajadas de quipus reales (los «anfitriones»), con una partición fija por anfitrión: 213 para elegir combinaciones y 83 para validarlas, y los controles 481 / 519. Cada plantado compitió con los 448 quipus del corpus **barajados una vez**, no con los quipus reales: con 20 % de ruido quedó entre los 5 primeros en 63 de cada 100 pruebas con el modelo y 72 con el texto de 1549 (regla de la validación). El corpus real solo se miró con la combinación ya fijada en el preregistro. **Después** (revisión estadística del 28-nov) ubicamos los mismos plantados en el ranking de los quipus reales, que tienen más orden propio: con la regla que se aplicó al corpus, quedan entre los 5 primeros en 39 de cada 100 con el modelo y 54 con el texto de 1549 (contra barajados, con esa misma regla, 71 y 72; README, sección 3).

**No se filtró por procedencia, museo ni color.** Un filtro duro de longitud perdía el 26 % de los plantados y no se usó.

## 4. Qué evidencia salió

### 4.1 Los cinco candidatos

| Candidato | En palabras | Puesto por valor p | q | p global | Bloques de la cadena (cuadran / se acercan / con cuerdas sin nudos) | Le gana a X de 50 listas falsas | Entre los 5 primeros por valor p (con ruido · en 35 análisis) | Sigue en el top 5 final (con ruido · en 35 análisis) | Clase |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 4 bloques cuadran con valores registrados y 2 dependen de cuerdas sin nudos | 9 | 0,087 | 0,10 | 4 / 0 / 2 | 40 | 22 % · 17 % | 100 % · 77 % | a revisar |
| 2 | 1 bloque se acerca; los cortes caen en espacios entre grupos; firme al cambiar la manera de hacer el análisis | 2 | 0,024 | 0,011 | 0 / 1 / 0 | 31 | 36 % · 86 % | 100 % · 80 % | a revisar |
| 3 | 1 bloque se acerca y 3 dependen de cuerdas sin nudos; no destaca en todo el corpus (p global 0,21) | 7 | 0,026 | 0,21 | 0 / 1 / 3 | 46 | 24 % · 31 % | 100 % · 57 % | a revisar |
| 4 | no repite bloques: entra por lo raro del orden de sus valores; con un poco de ruido de lectura cae a los puestos 205 a 237 por valor p; no destaca en todo el corpus (p global 0,24); el 60 % de sus cuerdas repite la anterior | 8 | 0,026 | 0,24 | 0 / 0 / 0 | 47 | 0 % · 6 % | 75 % · 54 % | a revisar |
| 5 | 1 depende de cuerdas sin nudos; los cortes caen en espacios entre grupos; no destaca en todo el corpus (p global 0,48) | 10 | 0,12 | 0,48 | 0 / 0 / 1 | 21 | 49 % · 11 % | 64 % · 20 % | a revisar |

Las columnas se leen como en el README (§2).

**Candidato 1.** Frente al modelo: de los 6 bloques de la cadena del modelo, 4 cuadran con valores registrados y 2 dependen de cuerdas sin nudos (solo cierran si esas cuerdas tuvieran el valor que falta).
- **Lo que lo hace frágil:**
  - No supera a las 50 listas falsas (listas inventadas con la misma forma que el modelo): le gana a 40 de las 50, así que 10 listas inventadas se le parecen igual o más. Por eso no puede pasar de «a revisar».
  - Poco estable: entra entre los 5 primeros por valor p en el 22 % de 300 repeticiones con un ruido de medición pequeño (hace falta 50 %) y en el 17 % de 35 maneras razonables de hacer el análisis (meta 70 %; puestos 2 a 192).
  - Con el texto de 1549 como modelo (en vez de la ficha de Rojas) queda en el puesto 14 por valor p, fuera del top 5.
  - Sin la prueba de la cadena corta (3 bloques del Estado) cae del puesto 9 al 59: su lugar depende de ella.
  - Quitar una sola cuerda lo saca del top 10 en 15 de sus 148 cuerdas.
  - 2 de sus 6 bloques solo cierran si una cuerda sin nudos registrados tuviera cierto valor (ver «qué revisar»).
- **Qué revisar en el museo:** las cuerdas sin nudos que deciden si un bloque cierra y los espacios entre grupos o cambios de color en los extremos de cada bloque (detalle cuerda por cuerda en su hoja de evidencia).

**Candidato 2.** Frente al modelo: de los 6 bloques de la cadena del modelo, 1 se acerca (la suma se aleja hasta 9 % de la del modelo).
- **Lo que lo hace frágil:**
  - No supera a las 50 listas falsas (listas inventadas con la misma forma que el modelo): le gana a 31 de las 50, así que 19 listas inventadas se le parecen igual o más. Por eso no puede pasar de «a revisar».
  - Estable al cambiar la manera de hacer el análisis (entre los 5 primeros por valor p en el 86 % de 35 maneras razonables de hacer el análisis; meta 70 %; puestos 1 a 242), pero no ante el ruido de lectura: entra entre los 5 primeros por valor p en el 36 % de 300 repeticiones (hace falta 50 %).
  - Quitar una sola cuerda lo saca del top 10 en 6 de sus 30 cuerdas.
- **Qué revisar en el museo:** las cuerdas sin nudos que deciden si un bloque cierra y los espacios entre grupos o cambios de color en los extremos de cada bloque (detalle cuerda por cuerda en su hoja de evidencia).

**Candidato 3.** Frente al modelo: de los 6 bloques de la cadena del modelo, 1 se acerca (la suma se aleja hasta 4 % de la del modelo) y 3 dependen de cuerdas sin nudos (solo cierran si esas cuerdas tuvieran el valor que falta).
- **Lo que lo hace frágil:**
  - No supera a las 50 listas falsas (listas inventadas con la misma forma que el modelo): le gana a 46 de las 50, así que 4 listas inventadas se le parecen igual o más. Por eso no puede pasar de «a revisar».
  - Poco estable: entra entre los 5 primeros por valor p en el 24 % de 300 repeticiones con un ruido de medición pequeño (hace falta 50 %) y en el 31 % de 35 maneras razonables de hacer el análisis (meta 70 %; puestos 3 a 132).
  - Con el texto de 1549 como modelo (en vez de la ficha de Rojas) queda en el puesto 11 por valor p, fuera del top 5.
  - Sin la prueba de la cadena corta (3 bloques del Estado) cae del puesto 7 al 154: su lugar depende de ella.
  - Quitar una sola cuerda lo saca del top 10 en 16 de sus 108 cuerdas.
  - 3 de sus 4 bloques solo cierran si una cuerda sin nudos registrados tuviera cierto valor (ver «qué revisar»).
- **Qué revisar en el museo:** las cuerdas sin nudos que deciden si un bloque cierra y los espacios entre grupos o cambios de color en los extremos de cada bloque (detalle cuerda por cuerda en su hoja de evidencia).

**Candidato 4.** Frente al modelo: no repite ningún bloque de la cadena de 6 del modelo.
- **Lo que lo hace frágil:**
  - No supera a las 50 listas falsas (listas inventadas con la misma forma que el modelo): le gana a 47 de las 50, así que 3 listas inventadas se le parecen igual o más. Por eso no puede pasar de «a revisar».
  - Poco estable: entra entre los 5 primeros por valor p en el 0 % de 300 repeticiones con un ruido de medición pequeño (hace falta 50 %) y en el 6 % de 35 maneras razonables de hacer el análisis (meta 70 %; puestos 4 a 430).
  - Con el texto de 1549 como modelo (en vez de la ficha de Rojas) queda en el puesto 8 por valor p, fuera del top 5.
  - Sin la prueba de la cadena larga (6 bloques) cae del puesto 8 al 222: su lugar depende de ella.
  - Nota en contra: el 60 % de sus cuerdas repite el valor de la cuerda que está 1 lugar antes; un patrón que se repite puede parecer una suma sin serlo.
  - Los detectores de grupos y de color no tienen evidencia en este quipu (sin dato o todas sus barajadas dan lo mismo); aun así el criterio del top 5 le da 0,69 en «grupos o color» por regla.
- **Qué revisar en el museo:** las cuerdas sin nudos que deciden si un bloque cierra y los espacios entre grupos o cambios de color en los extremos de cada bloque (detalle cuerda por cuerda en su hoja de evidencia).

**Candidato 5.** Frente al modelo: de los 6 bloques de la cadena del modelo, 1 depende de cuerdas sin nudos (solo cierra si esas cuerdas tuvieran el valor que falta).
- **Lo que lo hace frágil:**
  - No supera a las 50 listas falsas (listas inventadas con la misma forma que el modelo): le gana a 21 de las 50, así que 29 listas inventadas se le parecen igual o más. Por eso no puede pasar de «a revisar».
  - Poco estable: entra entre los 5 primeros por valor p en el 49 % de 300 repeticiones con un ruido de medición pequeño (hace falta 50 %) y en el 11 % de 35 maneras razonables de hacer el análisis (meta 70 %; puestos 3 a 241).
  - Quitar una sola cuerda lo saca del top 10 en 12 de sus 59 cuerdas.
  - Su único bloque solo cierra si una cuerda sin nudos registrados tuviera cierto valor (ver «qué revisar»).
- **Qué revisar en el museo:** las cuerdas sin nudos que deciden si un bloque cierra y los espacios entre grupos o cambios de color en los extremos de cada bloque (detalle cuerda por cuerda en su hoja de evidencia).

### 4.2 La prueba de los cinco mejores

Los 5 quipus más parecidos del corpus suman más señal que los 5 mejores de corpus barajados: la suma real es 14,6, y ninguna de 2000 versiones barajadas del corpus llega (la mayor, 13,3; p = 0,0005, el mínimo que se puede medir con 2000). De nuestros cinco, los candidatos 1, 2 y 3 están entre esos cinco; los otros dos son los puestos 1 y 4 por valor p, que no entran al top 5 final. Una cuenta posterior sobre **todos** los quipus dice lo mismo: 15 tienen p ≤ 0,01, cuando en las 2000 versiones barajadas del corpus nunca hubo más de 8 (el 95 % no pasa de 4); con 95 % de confianza, al menos 15 quipus tienen un orden que se acerca a estas sumas más que el azar. Higher Criticism, otra prueba sobre todos los valores p, da lo mismo (6,91 contra un máximo de 2,85). Esto dice que el orden de las cuerdas importa para estas sumas; no dice que el parecido sea con Huánuco. **Ningún quipu se parece al modelo de forma exclusiva:** comparados con 50 listas falsas que tienen la misma forma que el modelo (dos cadenas de bloques que suman números redondos) y otras cifras, los candidatos se parecen a esa forma tanto como al modelo. Comparten la forma de la cuenta (tramos que suman cifras redondas); si esa forma es propia de las listas de servicios de trabajo, lo trata el §4.5.

### 4.3 Qué tan específico es el parecido

- **Ninguno de los 10 quipus con señal le gana a las 50 listas falsas**, con ninguna de las cuatro formas de medirlo.
- Esto **no prueba que no sean de Huánuco**, porque esta prueba casi no distingue una lista de otra (revisión estadística posterior, `herramientas/revision_estadistica.py`). Armamos la tabla de 447 quipus por 51 listas (el modelo y las 50 falsas) con el mismo puntaje:
  - **El puntaje depende casi todo del quipu y casi nada de la lista:** el 72 % de lo que varía es del quipu, el 0,05 % es de la lista y el resto es la mezcla de los dos y el azar. Dos listas cualesquiera ordenan a los quipus casi igual (correlación media de 0,72).
  - **En cuántos quipus gana cada lista:** el modelo gana en 1; cada lista falsa, puesta en su lugar, gana entre 1 y 28 (lo normal son 7). Las dos que más ganan (28 y 22) son las de cifras más chicas: sus cuatro bloques suman 1760 y 1940, y los del modelo, 2880. El modelo queda en la parte baja de ese rango, no fuera de él.
  - **Con medidas de todo el corpus el modelo es una lista más:** percentil medio 0,497 (las falsas, de 0,472 a 0,532), suma de los 5 mayores 16,2 (de 10,7 a 18,5) y 3 quipus con z ≥ 3 (de 0 a 4). Su lugar entre las 51 va del 16 al 30 en estas tres.
  - **Lectura:** los candidatos representan la **forma** de la cuenta (cadenas de sumas en orden), no los números exactos de Huánuco. Esto cuadra con la comparación con listas coloniales (§4.5).
- 129 quipus repiten los 6 bloques de la cadena contando los que dependen de cuerdas sin nudos (casi siempre quipus largos, donde las barajadas también los logran); sin contar esos, solo 18. Repetir la cadena no basta: hace falta que sea más raro que en sus barajadas.

### 4.4 Qué tan firme es el orden

- **44 maneras razonables de hacer el análisis:** lo que más mueve los cinco primeros por valor p es cómo se tratan las cuerdas sin nudos, la combinación de pruebas, la tolerancia, la comparación con el azar y el modelo. Los pesos y los parámetros de las pruebas casi no lo mueven.
- **La lectura «cero», como alternativa declarada.** Si cada cuerda sin nudos valiera 0, el top 5 sería otro: comparte 0 de 5 con nuestro top 5 y 1 con el top 5 por valor p. Las dos lecturas tienen apoyo: en un ejemplo teórico de Pärssinen (2026, Fig. 10) una cuerda sin nudos vale 0, pero él mismo mostró que los quipus se deshacían al terminar de pagar (*Textos andinos* II), así que una cuerda sin nudos puede ser un cero, una cuenta ya pagada o un dato perdido. Se lo preguntamos en la charla y respondió que ese cero es teórico: solo tiene sentido cuando las cuerdas siguen un orden fijo, y «se podría verificar si hay estos tipos de quipus en realidad» (Pärssinen, 2026, ronda de preguntas). No dio una señal en la cuerda que distinga un cero de una cuenta pagada. La organización pide no leerla automáticamente como cero; por eso la lectura principal la deja como dato que falta y la de cero se reporta aparte. Es la primera pregunta para el museo.
- **Bloques que dependen de cuerdas sin nudos (sensibilidad posterior).** El criterio del top 5 los cuenta. Sin contarlos, se mantienen los candidatos 1, 2 y 4; salen los candidatos 3 y 5 y entran los puestos 4 y 6 por valor p, y queda igual si además se quitan los bloques que solo «se acercan». El top 5 que presentamos no cambia; la tabla de los 10 quipus con los dos órdenes está en el README (§2).
- **Estabilidad del top 5 final (posterior).** En las 35 maneras de hacer el análisis, recalculando el filtro y el orden por valor p en cada una, el top 5 final sale idéntico en 6 de 35 y en promedio conserva 2,9 de los 5. Con ruido de lectura (300 repeticiones) el filtro no se puede recalcular: con 200 barajadas por repetición el valor p no baja de 1/201 y ningún quipu lo pasa. Si se dejan fijos los 10 que lo pasan, el top 5 final sale idéntico en el 39 % de las repeticiones. Solo cambian la parte de señal y el filtro; las partes de listas falsas, bloques y grupos o color quedan fijas, así que es una medida parcial.
- **Una prueba que no informa (posterior).** Si todas las barajadas de una prueba dan el mismo puntaje que el quipu real, la validación la dejó sin dato y el corpus la contó con p = 1, que en la combinación de Cauchy pesa en contra. La regla del corpus se fijó antes y es la más estricta; no la cambiamos y damos las dos:

|  | Lo aplicado: la prueba cuenta con p = 1 | Lo validado: la prueba queda sin dato |
|---|---|---|
| Quipus que entran a la corrección | 447 | 359 |
| Con q < 0,05 | 8 | 11 |
| Pasan el filtro (q < 0,20) | 10 | 19: los 10 de siempre y los puestos 11, 12, 13, 14, 15, 16, 154, 156 y 158 |
| Con p global < 0,05 (puestos) | 1, 2 y 4 | 4, 6 y 8 |
| Prueba de los cinco mejores | 14,65 contra un máximo de 13,27 (p = 0,0005) | 15,55 contra un máximo de 13,62 (p = 0,0005) |
| Top 5 del criterio (puestos por valor p) | 9, 2, 7, 8 y 10 | 16, 9, 2, 7 y 14 |
| Candidatos del top 5 que se mantienen | los 5 | 1, 2 y 3 |

  Como la regla aplicada es la más estricta, el valor q publicado es conservador. Los candidatos 1, 2 y 3 se mantienen con las dos reglas; el 4 y el 5 dependen de esta decisión.
- **Firmeza del top 5 con pesos al azar (posterior).** Con 20 000 pesos al azar entre las cuatro partes del criterio, el top 5 completo se repite en el 22 % de los casos. Los candidatos 4 y 2 están en 9 de cada 10; el 1, el 3 y el 5, en 2 de cada 3. La parte de señal casi no decide (entre los 10 del filtro va de 0,980 a 1,000). El candidato 5 es el más frágil: el 2 lo iguala o lo supera en todo.
- **Mención fuera de la lista: el puesto 16 por valor p.** q = 0,285, el puntaje del criterio más alto del corpus (0,98), 6 de 6 bloques (4 con valores registrados) y le gana a 49 de las 50 listas falsas. Con el texto de 1549 cae al puesto 56, y es del archivo de Inkawasi, que es contabilidad de almacén y tributo (otro género). Queda anotado para el museo; no entra a la lista.
- **Lo que pidió el autor del modelo (posterior, descriptivo).** Alejo Rojas (charla del 28-nov) pidió buscar un espacio entre grupos de cuerdas entre la parte estatal y la local, y las 6 categorías locales como grupos separados. En la cadena que encontró la cadena larga:

| Quién | Bloques que puso la cadena (Estado · comunidad) y cuántos se encontraron | ¿Espacio entre grupos entre lo estatal y lo local? | Grupos en que cae el tramo local |
|---|---|---|---|
| Candidato 1 | 2 · 2 (4 encontrados) | **Sí** (2 cuerdas entre los tramos, 1 cambio de grupo) | 5 |
| Candidato 2 | 0 · 1 (ninguno encontrado) | No se puede decir: la cadena no puso bloques del tramo estatal | 1 |
| Candidato 3 | 2 · 2 (2 encontrados) | No (los dos tramos van seguidos, sin cambio de grupo) | 4 |
| Candidato 4 | 1 · 1 (ninguno encontrado) | No (1 cuerda entre los tramos, sin cambio de grupo) | 3 |
| Candidato 5 | 2 · 1 (ninguno encontrado) | No (los dos tramos van seguidos, sin cambio de grupo) | 3 |
| Puesto 16 (fuera de la lista) | 2 · 2 (4 encontrados) | **Sí** (2 cuerdas entre los tramos, 1 cambio de grupo) | 2 |

  No da puntos. Donde los bloques no se encontraron, la respuesta dice poco.
- **Prueba de ruido** (300 repeticiones del análisis con lecturas un poco cambiadas): el que más veces queda entre los 5 primeros por valor p llega a 49 %; para «moderada» pedíamos 50 %. Cada repetición usó 200 barajadas, así que subestima algo la estabilidad.
- **Texto de 1549** como modelo: empeora a casi todos (la ficha de Rojas y el texto difieren en la sal, los cargadores y el oro y la plata).
- **El 5.º y el 6.º no se separan.**
- **Comprobación con un caso real (Santa, posterior).** Los seis quipus de Santa que Medrano y Urton (2018) emparejaron con el padrón de Corongo de 1670 quedan en los puestos 146, 150, 242, 244, 286 y 419 de 447 por valor p, y ninguno pasa el filtro (su valor q más bajo es 1,00). No es un control positivo del método: ese emparejamiento se basa en grupos de seis cuerdas y colores, no en las sumas de Huánuco.

### 4.5 Qué tiene sentido histórico

- El **género** del modelo es una lista numérica de contenido prehispánico, sin moneda, de servicios de trabajo (tipo «Pnum» de antes de la conquista en el TextosBook del Khipu Field Guide, que usa la tipología de Medrano, 2021).
- **Comparación con listas coloniales reales (hecha después de elegir el top 5, y declarada así en el preregistro).** La prueba que más convencería es «se parece más al modelo que a una lista colonial real».
  - **Las listas:** seis de *Textos andinos*. Cinco son del mismo tipo que el texto de 1549: Chucuito; los mismos señores chupaychu al encomendero (1549); Canta; Sacaca, y el valle del Mantaro. Una es de otro tipo: León de Huánuco.
  - **Cómo se compararon:** cada lista se pasó a una cadena de sumas con una receta fija: cuatro tramos de suma parecida y las dos últimas cantidades aparte. Aplicada al texto de 1549, la receta da 800 · 850 · 820 · 798 · 500 · 500, cerca de la ficha. Cada candidato se puntuó con el mismo puntaje combinado y las mismas 200 barajadas.
  - **Resultado:** cuatro de los cinco candidatos (1, 2, 4 y 5) se parecen más al modelo que a las seis listas (en el corpus, el 11,4 % de los quipus), y los cinco se parecen más a la declaración sobre el Inca que a la lista del encomendero (en el corpus, el 49 %). El 4 empata con la lista de Chucuito, y el 3 pierde con cinco de las seis.
  - **Es coherente con el género, pero no lo prueba.** Los quipus del corpus que se parecen al modelo tanto como los candidatos también les ganan a las listas coloniales: de ellos se esperaban 2,5 de 5 que ganaran a las seis (p = 0,18), y casi todos prefieren la declaración sobre el Inca a la lista del encomendero (4,4 de 5 esperados). El resultado sale del parecido con el modelo, no de algo propio de Huánuco. Con la cadena larga sola, solo el candidato 1 les gana a las seis.
  - **Límites:** la prueba solo ve la escala de las sumas, no lo que cuentan; y dos de las listas (Canta y León de Huánuco) el método casi no las reconoce ni en su copia exacta, así que ganarles dice poco.
- Las **6 categorías locales** de Alejo Rojas son tramos de un solo color (presentación oficial del 28-nov). El color **ordena y explica** a los candidatos que ya tienen señal, pero no prueba por sí solo: los colores son parte de la reconstrucción oficial (el documento de 1549 no los registra) y, solos, no dan ningún q < 0,20. Hyland (2016) no respalda esa regla: en los quipus de trabajo comunal de Anchucaya, el color marca quién aportó y **la posición del grupo marca la tarea** (p. 495). Esa convención (grupo = tarea) es un antecedente **compatible** con mirar primero la posición, como pidió Rojas, y con nuestra prueba de los espacios entre grupos; no lo confirma.
- **Límite que no podemos medir:** en Hyland (2020) el género lo marca el *kayte*, un atado al inicio del cordón principal; las columnas del reto no lo registran y el modelo no lo tiene. Por eso fijamos el género con el documento de 1549 y la tipología de Medrano (2021) **antes** de buscar, como pide Hyland (2020, p. 31 de la versión aceptada del autor): sin entender primero la tipología, el análisis computacional no avanza.
- **Procedencia:** ninguno de los cinco viene de la región de Huánuco. Los cuatro con procedencia registrada son de la costa central y sur, a entre 255 y 495 km de Huánuco; uno no tiene dato. Un quipu del mismo **género** (lista de servicios de trabajo) no tiene por qué venir de Huánuco, pero uno que lleve la cuenta exacta de 1549 sí debería: es otra razón para presentarlos como candidatos al género y no como «el quipu de 1549».
- La **lista histórica** de cada candidato (procedencia, distancia a Huánuco, fecha del registro del museo, museo compartido con otros candidatos) está en las hojas de evidencia, con casillas que completa una persona de humanidades.
- **Variantes del formato (VF-01, exploratorio y posterior).** Lo hicimos porque Alejo Rojas nos dijo el 28-nov que hay que buscar variantes del formato, no valores absolutos. Usó las mismas 448 fichas elegibles: sus grupos físicos (bordes de grupo), sus rachas de color (bordes de color) y sus valores. Las cuerdas sin nudos quedaron como dato que falta, nunca como cero. Los anfitriones de los plantados y los controles salen de las mismas fichas, barajadas, y la procedencia solo se usó para describir el top 10.
  - **Validación:** encuentra la parte local de la ficha escondida a otra escala entre los 5 primeros de los 448 quipus reales en 82 de cada 100 pruebas, con 20 % de daño.
  - **En el corpus:** ninguna ficha muestra ese formato más de lo que daría el azar (q = 1 en todas).
- **Variantes con otros largos (VF-02, exploratorio y posterior).** Usó las mismas 448 fichas que VF-01: sus grupos físicos, sus rachas de color y sus valores. Las cuerdas sin nudos quedaron como dato que falta, nunca como cero. No pasó su validación, así que su corrida en el corpus solo se describe: nada sale por encima del azar.

## 5. Qué habría que mirar en el museo

Para cada candidato, las hojas de evidencia dicen qué cuerdas sin nudos deciden si un bloque cierra y qué espacios entre grupos o cambios de color hay que confirmar en la pieza. Esa es la forma de pasar de «a revisar» a «confirmado» o «descartado», y no depende de más cómputo.

## 6. Lo que no se usó para elegir

Ningún dato externo cambió el ranking principal. Cada fuente y cómo se usó está en el anexo del README, que se genera desde `especificaciones/como-se-uso.csv`.
