/* Prueba de PiBot (demo/index.html, pibot.js): ¿lo que calcula el navegador es lo mismo que Python?

   1. El modelo de Huánuco contra las 448 fichas del corpus (datos-corpus.js): la búsqueda de comparar.js, con los datos tal
      como los usa PiBot, tiene que dar el MISMO parecido que quipu_lab/parecido.py (DEMO_DATOS.parecido.fichas de
      datos-real.js): evaluable, sentido de lectura, bloques encontrados, firmes, %, error medio y bordes de grupo.
   2. Lo mismo con los 71 externos del KFG (datos-externos.js trae el parecido de Python de cada uno).
   3. «Cuerdas que valen la suma de otras» (N0-20): la cuenta del navegador = la de Python, en las 448 y los 71.
   4. Las comparaciones nuevas: un khipu contra sí mismo da 100 en proporciones y en grupos y K de K sumas; una copia con
      la mitad de cada valor da 100 en proporciones y menos sumas.
   5. «Parte del modelo»: con «Solo lo estatal» los objetivos son los del Estado (800 · 700 · 500) y con «Solo lo local»
      los de la comunidad (800 · 580 · 500); y en cada ficha la cadena corta que ganó en Python (N0-02) encuentra en el
      navegador los mismos bloques que en Python (`ce` de datos-corpus.js).
   6. «Por qué no parece casualidad»: en los 15 con p ≤ 0,01 (y en el candidato 2, con nombre) la línea sale de la
      prueba con el p más chico de las tres, y dice «aparece» solo si su cadena aparece entera.
   7. El color como patrón: el modelo contra sí mismo da el mismo patrón; los filtros de región y tamaño.
   Además informa el tiempo de buscar con el modelo en los 448 (lo que hace el botón «Buscar parecidos»).

   Uso:  node demo/probar_pibot.js   (sin dependencias; termina con código 1 si algo no coincide) */
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const C = require('./comparar.js');
const Y = require('./pibot.js');

function cargar(nombre) {
  const ruta = path.join(__dirname, 'datos', nombre);
  if (!fs.existsSync(ruta)) return null;
  const caja = { window: {} };
  vm.runInNewContext(fs.readFileSync(ruta, 'utf8'), caja);
  return caja.window;
}
const DC = (cargar('datos-corpus.js') || {}).DATOS_CORPUS, DD = (cargar('datos-real.js') || {}).DEMO_DATOS;
const DX = (cargar('datos-externos.js') || {}).DEMO_EXTERNOS;
if (!DC || !DD) { console.log('Faltan demo/datos/datos-corpus.js o datos-real.js: corre exportar_corpus.py y exportar_demo.py'); process.exit(1); }

let fallas = 0;
const mal = (m) => { fallas++; if (fallas <= 15) console.log('  DISTINTO ' + m); };
const r6 = x => Math.round(x * 1e6) / 1e6;  // el paquete guarda los decimales con 6 cifras (paquete._limpio)
function comparaParecido(nombre, js, py, dir) {
  const campos = ['bloques_encontrados', 'con_valores_registrados', 'parecido_pct', 'cortes_en_borde_de_grupo', 'bordes_considerados'];
  let ok = true;
  if (!!py.evaluable !== !!js.evaluable) { mal(`${nombre}: evaluable Python ${py.evaluable}, JS ${js.evaluable}`); return false; }
  if (!py.evaluable) return true;
  if (py.direccion !== dir) { mal(`${nombre}: sentido Python ${py.direccion}, JS ${dir}`); ok = false; }
  for (const c of campos) if ((py[c] ?? null) !== (js[c] ?? null)) { mal(`${nombre}: ${c} Python ${py[c]}, JS ${js[c]}`); ok = false; }
  if (Math.abs(r6(js.error_medio_pct) - py.error_medio_pct) > 1.5e-6) { mal(`${nombre}: error_medio_pct Python ${py.error_medio_pct}, JS ${js.error_medio_pct}`); ok = false; }
  return ok;
}

// 1. El modelo contra las 448 (el mismo camino que el botón: khipusCorpus → compararKhipu con el perfil del modelo)
const corpus = Y.khipusCorpus(DC, DD), perfilModelo = Y.perfilEntrada(Y.entradaModelo());
const fichas = Object.fromEntries(DD.parecido.fichas.map(f => [f.unidad_id, f]));
let iguales = 0, seis = 0;
const t0 = process.hrtime.bigint();
const resultados = corpus.map(k => ({ k, c: Y.compararKhipu(perfilModelo, k) }));
const ms = Number(process.hrtime.bigint() - t0) / 1e6;
for (const { k, c } of resultados) {
  const py = fichas[k.id];
  if (!py) { mal(`${k.codigo}: no está en parecido.fichas`); continue; }
  if (comparaParecido(k.codigo, c.sumas.res.parecido, py, c.sumas.res.evaluable ? c.sumas.res.mejor : null)) iguales++;
  if (c.sumas.enc === 6) seis++;
}
console.log(`1. Modelo contra el corpus: ${iguales} de ${corpus.length} fichas con el parecido igual a Python (de ${DD.parecido.fichas.length} en el paquete). ` +
  `Con las 6 sumas: ${seis}. Tiempo de las tres comparaciones en los ${corpus.length}: ${ms.toFixed(0)} ms.`);
if (corpus.length !== DD.parecido.fichas.length) mal(`hay ${corpus.length} fichas en datos-corpus.js y ${DD.parecido.fichas.length} en el paquete`);

// 2. Los externos
let igExt = 0;
const externos = Y.khipusExternos(DX);
for (const k of externos) {
  const c = Y.compararKhipu(perfilModelo, k), py = k.parecidoPy;
  if (py && comparaParecido(k.codigo, c.sumas.res.parecido, py, c.sumas.res.evaluable ? c.sumas.res.mejor : null)) igExt++;
}
console.log(`2. Modelo contra los externos: ${igExt} de ${externos.length} iguales a Python.`);
if (DX && igExt !== externos.length) mal(`externos: ${externos.length - igExt} distintos`);

// 3. Cuerdas que valen la suma de otras
let igOtras = 0;
for (const k of corpus) if (Y.sumasDeOtras(k.valores, k.grupos).length === k.n_sumas_otras) igOtras++; else mal(`${k.codigo}: sumas de otras Python ${k.n_sumas_otras}, JS ${Y.sumasDeOtras(k.valores, k.grupos).length}`);
let igOtrasX = 0;
for (const k of externos) if (Y.sumasDeOtras(k.valores, k.grupos).length === k.n_sumas_otras) igOtrasX++; else mal(`${k.codigo}: sumas de otras Python ${k.n_sumas_otras}, JS ${Y.sumasDeOtras(k.valores, k.grupos).length}`);
const ficha = Y.sumasDeOtras(C.FICHA.valores, C.FICHA.grupos);
console.log(`3. Cuerdas que valen la suma de otras: ${igOtras} de ${corpus.length} y ${igOtrasX} de ${externos.length} iguales a Python; en la ficha: ${ficha.map(s => 'cuerda ' + (s.cuerda + 1)).join(', ')}.`);
if (!(ficha.length === 1 && ficha[0].cuerda === 10)) mal('la ficha debería tener solo la cuerda 11 (400 = resto de su grupo)');

// 4. Las comparaciones nuevas
let probados = 0, menosSumas = 0;
const conGrupos = corpus.filter(k => { const p = Y.perfilEntrada(k); return p.plan && p.totales.length >= 4 && p.tamanos.length >= 2; });
for (const k of conGrupos) {
  const perfil = Y.perfilEntrada(k), c = Y.compararKhipu(perfil, k);
  if (Math.abs(c.prop - 100) > 1e-9) mal(`${k.codigo} contra sí mismo: proporciones ${c.prop}`);
  if (Math.abs(c.grup - 100) > 1e-9) mal(`${k.codigo} contra sí mismo: grupos ${c.grup}`);
  if (c.sumas.enc !== c.sumas.K) mal(`${k.codigo} contra sí mismo: ${c.sumas.enc} de ${c.sumas.K} sumas`);
  const mitad = Object.assign({}, k, { valores: k.valores.map(v => v == null ? null : v / 2), info: null, totComp: null, tamanos: null, rango: null });
  const cm = Y.compararKhipu(perfil, mitad);
  if (Math.abs(cm.prop - 100) > 1e-9) mal(`${k.codigo} contra su mitad: proporciones ${cm.prop}`);
  if (Math.abs(cm.escala - 0.5) > 1e-9) mal(`${k.codigo} contra su mitad: escala ${cm.escala}`);
  // Las sumas de la mitad casi siempre bajan, pero no siempre: un bloque puede juntar más cuerdas (hasta 15, o las del
  // grupo más largo) y alcanzar el total. Se informa cuántas bajan; la prueba dura es la ficha (abajo).
  if (cm.sumas.enc < cm.sumas.K) menosSumas++;
  probados++;
}
const pf = Y.perfilEntrada(Object.assign({ id: 'pegado' }, { valores: C.FICHA.valores, grupos: C.FICHA.grupos }));
const cf = Y.compararKhipu(pf, { valores: C.FICHA.valores, grupos: C.FICHA.grupos });
const cfm = Y.compararKhipu(pf, { valores: C.FICHA.valores.map(v => v / 2), grupos: C.FICHA.grupos });
console.log(`4. Contra sí mismo: ${probados} de ${probados} khipus del corpus con 4 o más grupos completos dan 100 en proporciones, 100 en grupos y todas sus sumas. ` +
  `Contra su mitad: proporciones 100 y escala 0,5 en los ${probados}; menos sumas en ${menosSumas} (en los otros ${probados - menosSumas} un bloque junta más cuerdas y llega al total).`);
console.log(`   La ficha pegada contra sí misma: ${cf.sumas.enc} de ${cf.sumas.K} sumas, proporciones ${cf.prop.toFixed(0)}, grupos ${cf.grup.toFixed(0)}. ` +
  `Contra su mitad: ${cfm.sumas.enc} de ${cfm.sumas.K} sumas, proporciones ${cfm.prop.toFixed(0)}, grupos ${cfm.grup.toFixed(0)}.`);
if (!(cf.sumas.enc === cf.sumas.K && Math.abs(cf.prop - 100) < 1e-9 && Math.abs(cf.grup - 100) < 1e-9)) mal('la ficha pegada contra sí misma no da todo');
if (!(cfm.sumas.enc < cfm.sumas.K && Math.abs(cfm.prop - 100) < 1e-9)) mal('la ficha contra su mitad debería dar 100 en proporciones y menos sumas');

// Cómo quedan los números con el modelo (umbrales fijos de las marcas ✓ ≈ ✗: 75 y 50)
const cuenta = { muy: 0, algo: 0, poco: 0 };
resultados.forEach(r => { cuenta[r.c.palabra]++; });
console.log(`   Con el modelo: ${cuenta.muy} con parecido de 75 o más, ${cuenta.algo} de 50 a 74, ${cuenta.poco} por debajo de 50.`);

// 5. Parte del modelo
const ent = Y.entradaModelo(), pE = Y.perfilEntrada(ent, 'estado'), pC = Y.perfilEntrada(ent, 'comunidad'), pT = Y.perfilEntrada(ent, 'todo');
const igual = (a, b) => JSON.stringify(a) === JSON.stringify(b);
if (!igual(pE.plan && pE.plan.objetivos, [800, 700, 500]) || pE.K !== 3 || !pE.bloques.every(b => b.lado === 'estado')) mal(`«Solo lo estatal» usa ${JSON.stringify(pE.plan)}`);
if (!igual(pC.plan && pC.plan.objetivos, [800, 580, 500]) || pC.K !== 3 || !pC.bloques.every(b => b.lado === 'comunidad')) mal(`«Solo lo local» usa ${JSON.stringify(pC.plan)}`);
if (pT.plan !== null || pT.K !== 6) mal('«Todo» tiene que ser la cadena larga N3-01 (plan null, 6 sumas)');
// los objetivos que se usan de verdad en la búsqueda: los de la evidencia de cada ficha
const objUsados = new Set();
let igN0 = 0, conCC = 0;
for (const k of corpus) {
  const sE = Y.sumasEnOrden(pE, k);
  if (sE.res.evaluable) sE.res[sE.res.mejor].evidencia.forEach(b => objUsados.add(b.objetivo));
  if (!k.cc) continue;
  conCC++;
  const s = Y.sumasEnOrden(k.cc === 'estado' ? pE : pC, k);
  if (s.enc === k.ce) igN0++; else mal(`${k.codigo}: cadena ${k.cc}, bloques Python ${k.ce}, JS ${s.enc}`);
}
if (!igual([...objUsados].sort((a, b) => a - b), [500, 700, 800])) mal(`«Solo lo estatal» buscó los objetivos ${[...objUsados]}`);
console.log(`5. Parte del modelo: «Solo lo estatal» busca ${pE.plan.objetivos.join(' · ')} (en la búsqueda: ${[...objUsados].sort((a, b) => b - a).join(', ')}), ` +
  `«Solo lo local» ${pC.plan.objetivos.join(' · ')}. La cadena corta de Python (N0-02) = la del navegador en ${igN0} de ${conCC} fichas.`);
if (igN0 !== conCC || conCC < 440) mal(`cadena corta: ${igN0} de ${conCC}`);

// 6. «Por qué no parece casualidad»
const menor = k => { let j = -1; k.pp.forEach((p, i) => { if (p != null && (j < 0 || p < k.pp[j])) j = i; }); return Y.PRUEBAS[j]; };
const claveDe = { 'N3-01': ['r_n3', 'r_n3_cerca'], 'N0-02': ['r_n0_estado', 'r_n0_comunidad', 'r_n0_cerca_estado', 'r_n0_cerca_comunidad'], 'N1-24': ['r_n1'] };
let igRazon = 0;
const casuales = resultados.filter(r => r.k.p != null && r.k.p <= Y.CASUAL);
for (const r of casuales) {
  const rz = Y.razonCasual(r.k, r.c.sumas.enc);
  const ok = rz && rz.prueba === menor(r.k) && claveDe[rz.prueba].includes(rz.clave)
    && (rz.prueba !== 'N3-01' || rz.entera === (r.c.sumas.enc === 6)) && (rz.prueba !== 'N0-02' || rz.entera === (r.k.ce === 3));
  if (ok) igRazon++; else mal(`${r.k.codigo}: razón ${JSON.stringify(rz)}, prueba de menor p ${menor(r.k)} (${r.k.pp})`);
}
const c2 = resultados.find(r => r.k.top5 === 2), rz2 = c2 && Y.razonCasual(c2.k, c2.c.sumas.enc);
console.log(`6. «Por qué no parece casualidad»: ${igRazon} de ${casuales.length} salen de su prueba de menor p. ` +
  `Candidato 2: p de las pruebas ${c2 ? c2.k.pp.join(' · ') : '—'} → ${rz2 ? rz2.prueba + ' («' + rz2.clave + '»)' : '—'}; ` +
  `probabilidad de que el azar lo iguale ${c2 ? Y.porcentajeAzar(c2.k.p, 'es') : '—'} (p de CB-01 = ${c2 ? c2.k.p : '—'}).`);
if (!c2 || !rz2 || rz2.prueba !== menor(c2.k)) mal('el candidato 2 no sale de su prueba de menor p');
if (casuales.length !== 15) mal(`con p ≤ 0,01 hay ${casuales.length}, no 15`);
// «Probabilidad de que el azar lo iguale» = el p de CB-01 del paquete (nunca el lfdr de Efron, que ya no está en los datos)
if (DC.quipus.some(q => 'lf' in q)) mal('datos-corpus.js todavía trae el lfdr de Efron (lf)');
const formatos = [[0.001761, 'es', '0,18 %'], [0.00005, 'es', '< 0,01 %'], [0.00012, 'es', '0,012 %'], [0.0001, 'es', '0,010 %'],
  [0.000996, 'es', '0,10 %'], [0.0996, 'en', '10%'], [0.5, 'en', '50%'], [0.998509, 'es', '100 %']];
for (const [p, l, e] of formatos) if (Y.porcentajeAzar(p, l) !== e) mal(`porcentajeAzar(${p}, ${l}) = ${Y.porcentajeAzar(p, l)}, no ${e}`);
const conP = corpus.filter(k => k.p != null && Math.abs(k.p - fichas[k.id].p_valor) < 1e-12).length;
if (conP !== 447) mal(`el p que se muestra es el de CB-01 en ${conP} fichas, no en 447`);
console.log(`   «Probabilidad de que el azar lo iguale» = el p de CB-01 en ${conP} de ${corpus.length} fichas (la que falta no tiene prueba); ` +
  `formato: ${formatos.map(([p, l]) => Y.porcentajeAzar(p, l)).join(' · ')}.`);

// 7. El color como patrón y los filtros
const modeloK = Object.assign(Y.entradaModelo(), { id: 'copia', modelo: false });
const cM = Y.compararKhipu(pT, modeloK), pcM = Y.patronColor(pT, ent, modeloK, cM.sumas);
if (!pcM || pcM.v !== 100 || !igual(pcM.a, pcM.b)) mal(`el modelo contra sí mismo: patrón de color ${JSON.stringify(pcM)}`);
let conPatron = 0;
for (const r of resultados) if (Y.patronColor(pT, ent, r.k, r.c.sumas)) conPatron++;
const lima = corpus.filter(k => Y.pasaFiltros(k, ent, { region: 'Lima' })), tam = corpus.filter(k => Y.pasaFiltros(k, ent, { tamano: 'parecido' }));
if (!lima.every(k => k.region === 'Lima') || !tam.every(k => k.valores.length >= 13 && k.valores.length <= 39)) mal('los filtros de región o tamaño dejan pasar de más');
console.log(`7. Color: el modelo contra sí mismo, patrón ${pcM ? pcM.a.join(' · ') : '—'} = ${pcM ? pcM.b.join(' · ') : '—'}; se puede comparar en ${conPatron} de ${resultados.length}. ` +
  `Filtros: ${lima.length} de Lima, ${tam.length} de 13 a 39 cuerdas (±50 % de las 26 del modelo).`);

if (fallas) { console.log(`HAY ${fallas} DIFERENCIAS`); process.exit(1); }
console.log('Todo igual.');
