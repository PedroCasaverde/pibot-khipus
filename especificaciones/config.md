# Formato de configuración de un experimento (YAML)

Etapa 0, tarea 5. Cada prueba es un archivo YAML en `configs/`. **YAML** es un formato de texto para configuraciones: clave, dos puntos y valor, con sangría para lo que va anidado. El motor (`quipu_lab/ejecutar.py`) lee un solo archivo, valida todos sus campos y se niega a correr si falta uno obligatorio o si sobra uno que no conoce. Así una errata no se convierte en un experimento distinto sin que nadie lo note.

Las configuraciones de cada idea registrada las genera `quipu_lab/registro.py` a partir de esta plantilla. A mano solo se escriben las de prueba y las del corpus.

## Campos

| Campo | Obligatorio | Valores | Qué hace |
|---|---|---|---|
| `experimento` | sí | texto sin espacios | Nombre base. El motor le agrega el tamaño: `<experimento>-<tamano>` es el `id_experimento` |
| `tipo` | sí | `detector`, `nulo`, `combinador`, `plantados`, `corpus` o `robustez` | Qué tablas escribe y qué compuerta se aplica |
| `ideas` | sí | lista de IDs del catálogo o del tablero | Ideas que cubre la corrida. Se copian al tablero |
| `detector.nombre` | sí (salvo en `tipo: nulo`) | nombre registrado | El plugin que puntúa |
| `detector.parametros` | no | mapa | Parámetros propios del detector. El plugin los valida y rechaza los que no conoce. En `cadena_ordenada`: `cadenas` (si está, reemplaza las cadenas de **cada** plantilla; mejor omitirlo y dejar que cada plantilla traiga las suyas), `exigir_borde_color`, `exigir_borde_grupo`, `max_cuerdas_por_bloque`, `hueco_max`, `costo_vacio`, `escalas`, `min_cuerdas_con_valor` y `umbral_encontrado` |
| `combinador` | solo en `tipo: combinador` (y opcional en `tipo: corpus`) | `{nombre, entradas, parametros}` | Con `tipo: combinador`, `entradas` es la lista de `id_experimento` cuyos puntajes ya están guardados; no se recalcula nada. Con `tipo: corpus`, `entradas` es la lista de **configuraciones de detectores** (`configs/….yaml`) que se recalculan sobre el corpus real (por eso `detector` también es obligatorio) |
| `plantillas` | sí | lista: `ficha_QU10001`, `papel_1549`, `senuelos` | Se corre cada una por separado. `senuelos` agrega las 50 plantillas señuelo del diseño §2bis |
| `direccion` | sí | `directa` o `ambas` | `ambas` también lee el quipu al revés |
| `tolerancia` | sí | `exacta`, `intervalo` o `relativa` | Cómo se comparan las sumas con los objetivos. `exacta`: solo tramos sin vacíos. `intervalo`: usa `valor_min` y `valor_max`, y cada vacío dentro del bloque cuesta `costo_vacio`. `relativa`: como `intervalo`, pero se perdona `tolerancia_pct` del objetivo. En las tres el error del bloque es continuo (fracción del objetivo) |
| `tolerancia_pct` | solo con `relativa` | decimal entre 0 y 1 | Por ejemplo 0.05 |
| `nulo.nombre` | sí | nombre registrado | Cómo se baraja. Por ejemplo `barajar_valores_vacios_fijos`, `barajar_por_grupo`, `barajar_bloques` |
| `nulo.modo` | sí | `fijas` o `besag_clifford` | Barajadas comunes con B fijo, o con parada temprana (diseño §2bis.3) |
| `nulo.B` | sí | entero | Barajadas (con `fijas`) o máximo de barajadas (con `besag_clifford`) |
| `nulo.h` | solo con `besag_clifford` | entero (por defecto 10) | Excedencias para parar |
| `semilla` | sí | entero | Semilla raíz |
| `corpus` | sí | `oficial` o `ampliado` | `ampliado` solo existe si la etapa 2B lo creó |
| `quipus.seleccion` | sí | `elegibles`, `todos`, `lista`, `primeros_n` o `ninguno` | Qué quipus reales se puntúan. `ninguno` solo deja los plantados |
| `quipus.n` / `quipus.lista` | según la selección | entero o lista de `codigo_qu` | — |
| `plantados` | no | mapa (ver abajo) | Si está, se generan ensayos con Huánucos plantados |
| `plantados.tipos` | — | lista: `copia`, `homologo`, `escalado`, `parcial`, `gemelo` | — |
| `plantados.niveles_ruido` | — | lista: 0, 0.1, 0.2, 0.3 | — |
| `plantados.ensayos` | — | entero | Ensayos por cada combinación de tipo, nivel y plantilla |
| `plantados.por_ensayo` | — | 1 o 5 | Plantados por ensayo (1 para R@5 y MRR; 5 para P@5 y AP) |
| `plantados.escalas` | — | lista (por defecto `[0.5, 2]`) | Para el tipo `escalado`: se alternan de un ensayo a otro |
| `plantados.semilla_ensayos` | — | entero (por defecto 20261127) | Semilla de los ensayos. Es la misma para todas las ideas, así todas puntúan los mismos plantados |
| `plantados.p_borde`, `plantados.p_grupo` | — | 0 a 1 (0,8 y 0,5) | Supuestos de color y de grupo (§2bis.1). Variante sin señal: 0,5 y 0 |
| `plantados.plantillas_origen` | — | lista | Plantillas de las que se plantan (por defecto las de `plantillas`, sin `senuelos`) |
| `plantados.senuelos_origen` | — | `{n, por_senuelo, ruido}` | Plantados hechos con plantillas señuelo (deben puntuar bajo) |
| `plantados.fondo`, `plantados.controles` | — | bool y entero | Opciones de la corrida: quipus barajados de fondo (el ranking) y barajados de control (FPR y KS) |
| `plantados.senuelos_hacia` | — | `{n, ruido, ensayos}` | Puntúa también los plantados `homologo` con `n` plantillas señuelo (especificidad) |
| `plantados.subconjunto` | — | mapa | Recorta lo que corre (tipos, niveles, plantillas, ensayos). No cambia los ensayos guardados |
| `linea_base` | no | nombre de experimento (sin el tamaño) | Solo con `tipo: plantados`: la línea base contra la que se mide ΔR@5, pareado por ensayo |
| `tamano` | sí | `minima`, `mediana` o `completa` | Recorta la corrida (ver abajo) |
| `particion.unidades_por_parte` | sí | entero | Cuántas unidades procesa cada trabajo del arreglo. El motor calcula `n_partes` |
| `ejecucion.donde` | sí | `local`, `ec2` o `fargate` | `local` escribe en `salidas/`; las otras dos, en S3 |
| `ejecucion.procesos` | no | entero o `auto` | `auto` lee la variable `PROCESOS` del trabajo (4 en EC2, 2 en Fargate; 1 en local si no está) |
| `ejecucion.timeout_s` | no | entero (≤ 3600) | Tiempo máximo por parte |
| `metricas` | sí | lista de nombres de `metricas` | Lo que calcula el agregador |
| `compuerta` | sí | `principal`, `auxiliar`, `nulo`, `combinador` o `ninguna` | Qué fila de §2bis.4 se aplica |
| `preregistro` | **sí con cualquier `quipus.seleccion` distinta de `ninguno` sobre el corpus real** (`elegibles`, `todos`, `lista` y también `primeros_n`) | ruta | El motor comprueba que el archivo exista, esté en git y no tenga cambios sin guardar, y guarda su huella. Sin él, no escribe el ranking real |
| `prueba_tecnica` | no | `true` | **Única excepción al candado**, para la corrida mínima de la etapa 2 y las que genera `registro.py` con `minima`. Solo vale con `tamano: minima`, `compuerta: ninguna`, `primeros_n` con n ≤ 10 y métricas de tiempo (`segundos_por_unidad`, `frac_evaluables`). Mide tiempos y reproducibilidad; **no se lee su ranking** y el tablero la ignora. Se pidió así porque la corrida mínima (10 quipus reales) tiene que poder correr antes de que exista el preregistro |
| `notas` | no | texto | — |

### Qué hace `tamano`

REGLAS.md, sección 3, pide escalar siempre en tres tamaños:

| Tamaño | Quipus reales | Barajadas (B) | Ensayos plantados |
|---|---|---|---|
| `minima` | 10 (los primeros 10 elegibles por `codigo_qu`) | mín(B, 100) | 10 por combinación |
| `mediana` | 50 | mín(B, 1000) | 50 por combinación |
| `completa` | lo que diga `quipus` | lo que diga `nulo.B` | lo que diga `plantados.ensayos` |

El motor solo deja correr `mediana` si existe la `minima` del mismo experimento en estado `completo`, y lo mismo entre `mediana` y `completa` (`salidas/experimentos/<id>.json`, que escribe `agregar.py`). Con la `minima` mide `segundos_cpu` por unidad y escribe la estimación de costo de la `completa` antes de lanzarla. La `completa` no corre con cambios sin guardar en git.

El motor ejecuta `tipo: detector` y `tipo: corpus` sobre quipus reales y `tipo: plantados` (calibración de nivel A, desde la O1: `quipu_lab/plantados.py`, `quipu_lab/evaluacion.py`). Los tipos `combinador` y `robustez` los agrega la oleada que los necesita; mientras tanto, el motor se niega a correrlos con un mensaje claro. La `tolerancia: binaria` (con `tolerancia_pct` como umbral) da puntaje de «acierta o no» (variante de N0-05).

### Cómo se parte el trabajo y qué se escribe

- Las unidades son las fichas KH del corpus, ordenadas por `codigo_qu` y `codigo_kh`. La parte `i` procesa las unidades `i·U … (i+1)·U − 1` (U = `particion.unidades_por_parte`). Con `AWS_BATCH_JOB_ARRAY_INDEX` corre solo esa parte; en local, todas (o `--parte N`).
- Cada parte escribe `puntajes`, `nulos` y (con `modo: fijas`) `maximos_nulos`, más `partes_meta/…/parte-<i>.json` con el tiempo y la versión, siempre con nombre fijo.
- La semilla de la barajada b del quipu es SHA-256(`semilla`, `codigo_qu`, b), de 64 bits. El barajado usa SplitMix64 propio (`quipu_lab/aleatorio.py`) y no `numpy.random`, para que dé lo mismo en cualquier máquina.

---

## Ejemplo 1 — prueba mínima en la laptop

Sirve para comprobar que el detector de cadena y su nulo corren y dan la misma huella dos veces. Es la corrida mínima de la etapa 2.

```yaml
experimento: E1-N0-02-cadena-v1
tipo: detector
ideas: [N0-01, N0-02, N0-03, N0-04, N0-05]
detector:
  nombre: cadena_ordenada
  parametros:                      # las cadenas salen de la plantilla (estado: 800·700·|500; comunidad: 800·580·|500)
    exigir_borde_color: false      # en la v1 el color no se exige; se prueba en la v2
    max_cuerdas_por_bloque: 12
    hueco_max: 20                  # provisional: se fija en el preregistro antes de mirar el corpus
    costo_vacio: 0.05
plantillas: [ficha_QU10001]
direccion: ambas
tolerancia: intervalo
nulo:
  nombre: barajar_valores_vacios_fijos
  modo: fijas
  B: 100
semilla: 20261127
corpus: oficial
quipus:
  seleccion: primeros_n
  n: 10
tamano: minima
particion:
  unidades_por_parte: 10
ejecucion:
  donde: local
  procesos: 1
metricas: [segundos_por_unidad, frac_evaluables]
compuerta: ninguna
prueba_tecnica: true               # exime del preregistro: solo mide tiempos y reproducibilidad
notas: "Corrida mínima de la etapa 2. Se repite en AWS en la etapa 1 y se compara la huella."
```

## Ejemplo 2 — calibración (nivel A) en AWS Batch

Es la compuerta E2 de un detector principal. Usa los dos modelos, los cuatro tipos de plantado y los cuatro niveles de ruido. La primera vez se corre con `tamano: minima`, después `mediana` y al final `completa`.

```yaml
experimento: E2-N0-02-cadena-v2-calibracion
tipo: plantados
ideas: [N0-01, N0-02, N0-03, N0-04, N0-21]
detector:
  nombre: cadena_ordenada
  parametros:                    # sin `cadenas`: cada plantilla (ficha, papel de 1549, señuelos) trae las suyas
    exigir_borde_color: true
    max_cuerdas_por_bloque: 12
plantillas: [ficha_QU10001, papel_1549, senuelos]
direccion: ambas
tolerancia: intervalo
nulo:
  nombre: barajar_valores_vacios_fijos
  modo: fijas
  B: 1000
semilla: 20261128
corpus: oficial
quipus:
  seleccion: ninguno             # solo anfitriones barajados más los plantados: nunca se mira el ranking real
plantados:
  tipos: [copia, homologo, escalado, parcial]
  niveles_ruido: [0, 0.1, 0.2, 0.3]
  ensayos: 200
  por_ensayo: 1
  escalas: [0.5, 1, 2]
tamano: completa
particion:
  unidades_por_parte: 25
ejecucion:
  donde: ec2
  procesos: auto
  timeout_s: 3000
metricas: [R@5, MRR, AUC, FPR@0.01, FPR@0.05, FPR@0.10, KS_D, delta_R@5_base, especificidad, curva_recuperacion]
compuerta: principal
notas: "La línea base N0-21 se corre con los mismos ensayos (misma semilla) para el ΔR@5 pareado."
```

Para los ensayos de 5 plantados (P@5 y AP) se copia este archivo con `por_ensayo: 5` y otro `experimento`.

## Ejemplo 3 — corpus real (nivel B)

Solo corre si el combinador aprobó la etapa 3C y el preregistro está en git. Calcula los p de Besag–Clifford (para el valor q) y, en otro archivo igual con `modo: fijas` y `B: 2000`, el maxT.

```yaml
experimento: E3-combinado-v1-corpus-bc
tipo: corpus
ideas: [CB-01]
combinador:
  nombre: fusion_rangos_ponderada
  entradas:                      # con tipo corpus: configuraciones de detectores que se recalculan sobre el corpus real
    - configs/E2-N0-02-cadena-v2-calibracion.yaml
    - configs/E2-N1-24-bordes-grupo-v1-calibracion.yaml
  parametros:
    pesos_desde: especificaciones/preregistro.yaml   # los pesos se fijaron con plantados en la 3C, nunca con el corpus
detector:
  nombre: cadena_ordenada        # el detector principal; los demás salen de `entradas`
  parametros:
    exigir_borde_color: true
    max_cuerdas_por_bloque: 12
plantillas: [ficha_QU10001, papel_1549, senuelos]
direccion: ambas
tolerancia: intervalo
nulo:
  nombre: barajar_valores_vacios_fijos
  modo: besag_clifford
  B: 20000
  h: 10
semilla: 20261128
corpus: oficial
quipus:
  seleccion: elegibles           # los 445 del filtro preregistrado
tamano: completa
particion:
  unidades_por_parte: 5           # los candidatos pueden llegar a 20.000 barajadas: partes chicas
ejecucion:
  donde: ec2
  procesos: auto
  timeout_s: 3600
metricas: [p_valor, q_bh, z, especificidad, LR]
compuerta: ninguna
preregistro: especificaciones/preregistro.yaml
notas: "El maxT va en E3-combinado-v1-corpus-maxt (modo fijas, B 2000, mismas entradas). Con tipo corpus,
         combinador.entradas son configuraciones (configs/….yaml), no id_experimento."
```
