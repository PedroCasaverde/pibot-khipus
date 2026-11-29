/* Red de parecidos, fase 1 (solo cálculo): el parecido de PiBot entre cada par de los 519 khipus (los 448 del reto de
   datos-corpus.js y los 71 externos del KFG de datos-externos.js), en los dos sentidos.

   Qué hace, con las MISMAS funciones de PiBot (pibot.js, sin cambiarlo) y por el mismo camino que la interfaz cuando
   eliges un khipu del corpus como entrada (buscar() en pibot.js): para cada khipu A arma su perfil con perfilEntrada(A)
   y lo compara con cada otro khipu B con compararKhipu(perfil de A, B). El resultado es el parecido de PiBot, de 0 a 100:
   el promedio de las comparaciones que cuentan (sumas en orden, proporciones de los grupos y tamaño de los grupos).
   - total[A][B] = parecido con A como entrada y B como candidato (null en la diagonal o si el perfil de A no permite
     ninguna comparación: un solo grupo y ningún grupo completo; la interfaz tampoco deja buscar con él).
   - La similitud del par es el promedio de los dos sentidos que existen (similitudPar): si los dos existen, su promedio;
     si solo existe uno, ese; si ninguno, null. Es la misma regla con que PiBot promedia «las que cuentan».
   Antes de guardar, repite 300 pares al azar con objetos recién cargados (sin lo que compararKhipu deja guardado en
   cada khipu) y exige el mismo número.

   Salida (fuera de git: lleva códigos): salidas/red/pares.json, con los nodos, las cuatro matrices dirigidas aplanadas
   (fila = entrada, columna = candidato: total, sumas, prop y grup) y el tiempo. La lee herramientas/red_parecidos.py.

   Uso (desde la raíz):  node demo/red_pares.js [--salida salidas/red/pares.json]   (sin dependencias) */
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const crypto = require('crypto');
const Y = require('./pibot.js');

const RAIZ = path.resolve(__dirname, '..');

// Las cuatro matrices dirigidas (N × N aplanadas: [a * N + b]) para una lista de khipus con la forma de PiBot
function matrizDirigida(khipus) {
  const N = khipus.length, perfiles = khipus.map(k => Y.perfilEntrada(k));
  const total = new Array(N * N).fill(null), sumas = new Array(N * N).fill(null);
  const prop = new Array(N * N).fill(null), grup = new Array(N * N).fill(null);
  for (let a = 0; a < N; a++) {
    const pa = perfiles[a];
    for (let b = 0; b < N; b++) {
      if (a === b) continue;
      const c = Y.compararKhipu(pa, khipus[b]), i = a * N + b;
      total[i] = c.total;
      sumas[i] = c.sumas ? c.sumas.puntos : null;
      prop[i] = c.prop;
      grup[i] = c.grup;
    }
  }
  return { N, perfiles, total, sumas, prop, grup };
}

// La similitud del par: el promedio de los sentidos que existen (null si ninguno)
function similitudPar(tab, tba) {
  const v = [tab, tba].filter(x => x != null && !Number.isNaN(x));
  return v.length ? v.reduce((s, x) => s + x, 0) / v.length : null;
}

// Qué comparaciones permite el perfil de un khipu como entrada (las mismas condiciones de compararKhipu)
function puedeComparar(p) {
  return { sumas: !!(p.modelo || p.plan), prop: p.totales.length >= 4, grup: p.tamanos.length >= 2,
    K: p.plan ? p.plan.objetivos.length : 0 };
}

function cargar(nombre) {
  const ruta = path.join(__dirname, 'datos', nombre);
  if (!fs.existsSync(ruta)) return null;
  const caja = { window: {} };
  vm.runInNewContext(fs.readFileSync(ruta, 'utf8'), caja);
  return caja.window;
}
function todosLosKhipus() {
  const DC = (cargar('datos-corpus.js') || {}).DATOS_CORPUS, DD = (cargar('datos-real.js') || {}).DEMO_DATOS;
  const DX = (cargar('datos-externos.js') || {}).DEMO_EXTERNOS;
  if (!DC || !DX) throw new Error('Faltan demo/datos/datos-corpus.js o datos-externos.js (exportar_corpus.py y exportar_externos.py)');
  return Y.khipusCorpus(DC, DD).concat(Y.khipusExternos(DX));
}
const huella = texto => crypto.createHash('sha256').update(texto).digest('hex');
function huellaArchivo(rel) { const r = path.join(RAIZ, rel); return fs.existsSync(r) ? huella(fs.readFileSync(r)) : null; }
// Huella solo del núcleo de pibot.js (las funciones de parecido), para saber qué versión se usó aunque cambie la interfaz
function huellaNucleo() {
  const t = fs.readFileSync(path.join(__dirname, 'pibot.js'), 'utf8');
  const a = t.indexOf('1. Núcleo'), b = t.indexOf('2. Interfaz');
  return a >= 0 && b > a ? huella(t.slice(a, b)) : null;
}
const red = (x, d) => (x == null || Number.isNaN(x) ? null : Math.round(x * 10 ** d) / 10 ** d);

function main() {
  const args = process.argv.slice(2), iSal = args.indexOf('--salida');
  const salida = path.resolve(RAIZ, iSal >= 0 ? args[iSal + 1] : path.join('salidas', 'red', 'pares.json'));
  const khipus = todosLosKhipus();
  const N = khipus.length;
  if (new Set(khipus.map(k => k.id)).size !== N) throw new Error('hay ids repetidos');

  const t0 = process.hrtime.bigint();
  const M = matrizDirigida(khipus);
  const ms = Number(process.hrtime.bigint() - t0) / 1e6;
  const pares = N * (N - 1);

  // Repetición con objetos nuevos: el mismo parecido, sin depender de lo que compararKhipu guarda en cada khipu
  const frescos = todosLosKhipus();
  let semilla = 20261128 >>> 0, distintos = 0;
  const azar = () => {  // mulberry32: entero de 32 bits, exacto en JavaScript
    semilla = (semilla + 0x6D2B79F5) >>> 0;
    let t = Math.imul(semilla ^ (semilla >>> 15), 1 | semilla);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  for (let r = 0; r < 300; r++) {
    const a = Math.floor(azar() * N), b = Math.floor(azar() * N);
    if (a === b) continue;
    const c = Y.compararKhipu(Y.perfilEntrada(frescos[a]), frescos[b]);
    if ((c.total ?? null) !== M.total[a * N + b]) distintos++;
  }
  if (distintos) throw new Error(`la repetición con objetos nuevos dio ${distintos} pares distintos`);

  // Resumen de lo que salió
  let conDos = 0, conUno = 0, sinNada = 0, asim = 0, asimMax = 0;
  for (let a = 0; a < N; a++) for (let b = a + 1; b < N; b++) {
    const x = M.total[a * N + b], y = M.total[b * N + a];
    if (x != null && y != null) { conDos++; const d = Math.abs(x - y); asim += d; if (d > asimMax) asimMax = d; }
    else if (x != null || y != null) conUno++; else sinNada++;
  }
  const entradas = M.perfiles.map(puedeComparar);
  const nodos = khipus.map((k, i) => ({ id: k.id, codigo: k.codigo, alias: k.alias ?? null, museo: k.museo ?? null,
    procedencia: k.procedencia ?? null, externo: !!k.externo, n_cuerdas: k.valores.length, top5: k.top5 ?? null,
    entrada: entradas[i] }));
  const sinEntrada = entradas.filter(e => !e.sumas && !e.prop && !e.grup).length;
  const meta = {
    generado_utc: new Date().toISOString().replace(/\.\d+Z$/, 'Z'), node: process.version,
    n: N, n_reto: khipus.filter(k => !k.externo).length, n_externos: khipus.filter(k => k.externo).length,
    pares_dirigidos: pares, tiempo_ms: Math.round(ms), us_por_par: Math.round(1000 * ms / pares),
    repeticion_con_objetos_nuevos: { pares: 300, distintos },
    pares_no_dirigidos: { con_los_dos_sentidos: conDos, con_un_sentido: conUno, sin_ninguno: sinNada,
      diferencia_media_entre_sentidos: red(asim / Math.max(1, conDos), 3), diferencia_maxima_entre_sentidos: red(asimMax, 3) },
    khipus_sin_ninguna_comparacion_como_entrada: sinEntrada,
    definicion: 'total[a*N+b] = compararKhipu(perfilEntrada(khipu a), khipu b).total de demo/pibot.js (0 a 100); ' +
      'similitud del par = promedio de los sentidos que existen. sumas, prop y grup: cada comparación (null si no cuenta).',
    huellas_sha256: { 'demo/pibot.js': huellaArchivo('demo/pibot.js'), 'demo/pibot.js (núcleo)': huellaNucleo(),
      'demo/comparar.js': huellaArchivo('demo/comparar.js'), 'demo/datos/datos-corpus.js': huellaArchivo('demo/datos/datos-corpus.js'),
      'demo/datos/datos-externos.js': huellaArchivo('demo/datos/datos-externos.js'), 'demo/datos/datos-real.js': huellaArchivo('demo/datos/datos-real.js') }
  };
  fs.mkdirSync(path.dirname(salida), { recursive: true });
  fs.writeFileSync(salida, JSON.stringify({ meta, nodos, total: M.total.map(x => red(x, 4)), sumas: M.sumas.map(x => red(x, 2)),
    prop: M.prop.map(x => red(x, 3)), grup: M.grup.map(x => red(x, 3)) }));
  console.log(`${N} khipus (${meta.n_reto} del reto y ${meta.n_externos} externos): ${pares} comparaciones dirigidas en ` +
    `${(ms / 1000).toFixed(1)} s (${meta.us_por_par} µs por comparación).`);
  console.log(`Pares: ${conDos} con los dos sentidos, ${conUno} con uno solo, ${sinNada} sin ninguno; diferencia media entre ` +
    `sentidos ${meta.pares_no_dirigidos.diferencia_media_entre_sentidos} (máxima ${meta.pares_no_dirigidos.diferencia_maxima_entre_sentidos}).`);
  console.log(`Khipus que no permiten ninguna comparación como entrada: ${sinEntrada}. Repetición con objetos nuevos: 300 pares, ${distintos} distintos.`);
  console.log(`Guardado en ${path.relative(RAIZ, salida)}`);
}

module.exports = { matrizDirigida, similitudPar, puedeComparar };
if (require.main === module) main();
