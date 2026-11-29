/* Prueba de «Compara tu quipu»: ¿la búsqueda de demo/comparar.js responde lo mismo que el detector de Python?

   Lee demo/datos/comparar-fixtures.json (lo escribe demo/fixtures_comparar.py con el detector cadena_con_huecos de
   verdad) y, quipu por quipu, compara las dos lecturas (directa e invertida): el puntaje, y en cada bloque desde, hasta,
   objetivo, suma, n_vacios, error y encontrado; además el tope U, la lectura elegida y el «parecido».
   Los números tienen que ser idénticos (mismas operaciones en el mismo orden, en doble precisión); se informa aparte
   si alguna diferencia es solo de redondeo (menos de 1e-12).

   Uso:  node demo/probar_comparar.js          (sin dependencias; termina con código 1 si algo no coincide) */
'use strict';
const fs = require('fs');
const path = require('path');
const C = require('./comparar.js');

const ruta = path.join(__dirname, 'datos', 'comparar-fixtures.json');
const { meta, casos } = JSON.parse(fs.readFileSync(ruta, 'utf8'));

// los parámetros del JS son los del detector de Python
const pp = meta.parametros;
const params = [
  ['max_cuerdas_por_bloque', pp.max_cuerdas_por_bloque, C.PARAM.L],
  ['hueco_entre_bloques', pp.hueco_entre_bloques, C.PARAM.huecos[1]],
  ['hueco_max', pp.hueco_max, C.PARAM.huecos[4]],
  ['costo_vacio', pp.costo_vacio, C.PARAM.costoVacio],
  ['umbral_encontrado', pp.umbral_encontrado, C.PARAM.umbral],
  ['min_cuerdas_con_valor', pp.min_cuerdas_con_valor, C.PARAM.minConValor],
  ['tolerancia', meta.tolerancia, 'intervalo']
];
let malParam = 0;
for (const [n, py, js] of params) if (py !== js) { console.log(`PARÁMETRO DISTINTO ${n}: Python ${py}, JS ${js}`); malParam++; }

let iguales = 0, soloRedondeo = 0;
const malos = [];
function compara(a, b, donde, dif) {
  if (a === b) return;
  if (typeof a === 'number' && typeof b === 'number' && Math.abs(a - b) < 1e-12) { dif.redondeo.push(`${donde}: ${a} vs ${b}`); return; }
  dif.fallas.push(`${donde}: Python ${JSON.stringify(a)}, JS ${JSON.stringify(b)}`);
}
const CAMPOS = ['bloque', 'desde', 'hasta', 'objetivo', 'suma', 'n_vacios', 'error', 'encontrado'];

for (const c of casos) {
  const esp = c.esperado, js = C.comparar(c.valores, c.grupos || null), dif = { fallas: [], redondeo: [] };
  compara(esp.U, js.U, 'U', dif);
  compara(esp.evaluable, js.evaluable, 'evaluable', dif);
  compara(esp.mejor, js.mejor, 'lectura elegida', dif);
  for (const d of ['directa', 'invertida']) {
    const a = esp[d], b = js[d];
    compara(a.puntaje, b.puntaje, `${d}.puntaje`, dif);
    compara(a.evidencia.length, b.evidencia.length, `${d}.número de bloques`, dif);
    a.evidencia.forEach((ba, k) => {
      const bb = b.evidencia[k] || {};
      for (const f of CAMPOS) compara(ba[f], bb[f], `${d}.bloque ${ba.bloque}.${f}`, dif);
    });
  }
  const pa = esp.parecido, pb = js.parecido;
  for (const f of new Set([...Object.keys(pa), ...Object.keys(pb)])) compara(pa[f], pb[f], `parecido.${f}`, dif);
  if (dif.fallas.length) malos.push({ nombre: c.nombre, fallas: dif.fallas });
  else { iguales++; if (dif.redondeo.length) soloRedondeo++; }
}

console.log(`${casos.length} quipus: ${iguales} iguales a Python (${iguales - soloRedondeo} idénticos al último decimal, ` +
  `${soloRedondeo} con diferencias de redondeo < 1e-12), ${malos.length} distintos.`);
for (const m of malos.slice(0, 20)) console.log(`  ✗ ${m.nombre}\n      ${m.fallas.slice(0, 6).join('\n      ')}`);

// Lectura de lo que escribe el usuario (no depende de Python)
const lect = [
  [C.leerValores('400, 400, -, 150'), [400, 400, null, 150]],
  [C.leerValores('400\n\n150\n'), [400, null, 150]],
  [C.leerValores(' 1;2\t3 '), [1, 2, 3]],
  [C.leerCSV('valor;grupo;color\n400;1;W\n-;1;\n150;2;KB\n').valores, [400, null, 150]]
];
let malLect = 0;
for (const [a, b] of lect) { const v = a.valores || a; if (JSON.stringify(v) !== JSON.stringify(b)) { console.log(`  ✗ lectura: ${JSON.stringify(v)} ≠ ${JSON.stringify(b)}`); malLect++; } }
if (!C.leerValores('400, abc').error) { console.log('  ✗ «abc» debería dar error'); malLect++; }
if (!C.leerCSV('numero,grupo\n1,2').error) { console.log('  ✗ un CSV sin columna «valor» debería dar error'); malLect++; }
console.log(malLect ? `lectura de la entrada: ${malLect} fallas` : 'lectura de la entrada: bien (6 casos)');

process.exit(malos.length || malParam || malLect ? 1 : 0);
