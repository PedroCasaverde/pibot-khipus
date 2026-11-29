/* PiBot · «Revisar un tramo» y la comparación animada, sobre el dibujo «Lado a lado» de la vista de detalle.
   «Revisar un tramo» (propuesta §5 de PROPUESTAS_CODEX_PIBOT.md, maqueta propuestas/codex/perillas.html) es el control
   principal: «Tramo 1 de K» con ‹ › recorre las sumas a mano. El tramo elegido queda resaltado en los dos khipus (su
   columna de «Lado a lado» y su lugar en la tira del khipu elegido) y, debajo de las columnas, en el flujo de la página,
   se lee: las cuerdas de cada khipu con sus números de catálogo y sus valores, dónde cambia el grupo, el estado con
   números y, si hay cuerdas sin nudos, «¿Y si…?»: cuánto haría falta, solo si cabe en el rango que comparar.js admite para
   esas cuerdas. Al final, el «Orden de las cuerdas»: los dos khipus enteros, con sus grupos (sin escala) y el tramo
   marcado. Se recuerda el tramo de cada pareja (entrada, khipu) entre repintados; los botones
   [data-accion="tramo"][data-b="N"] de pibot.js (cuerdas a revisar) eligen el tramo N. Sin flechas del teclado: pibot.js
   las usa para pasar de un khipu a otro. Para capturas: &tramo=3 (el tramo 3) y &ysi=1 («¿Y si…?» abierto).
   La animación ▶ queda como un botón pequeño al lado del navegador y va 1,5 veces más lenta que antes (LENTO).
   Guion de la animación: las notas internas del equipo, §4. Cuatro escenas en el orden de Alejo Rojas (posición → valores → color) y el cierre:
   1. Posición: los dos khipus entran de frente, sus grupos se separan con su espacio y los tramos que coinciden se
      deslizan a sus columnas: el tuyo arriba y el otro abajo (desde su tramo, que queda debajo).
   2. Valores (el corazón): bloque por bloque, las cuerdas de abajo se encienden una a una y la suma cuenta en vivo junto
      al número de arriba; una línea vertical fina une los dos tramos (están en columnas: nunca se cruzan) y aparece la
      palabra: «coincide», «casi», «podría» o «no aparece».
   3. Cuerdas sin nudos: laten con un contorno punteado y un «?»: «si esta cuerda valiera X, cerraría en T».
   4. Color: los colores pasan a patrón (1, 2, 3… por orden de aparición; nunca por su nombre).
   Cierre: una tarjeta con el veredicto de la herramienta (parecido, sumas y casualidad), y queda la vista estática.
   Todos los números salen de la evidencia que ya calculó pibot.js con comparar.js: aquí no se inventa ni se recalcula
   ninguno (las sumas que cuentan son sumas parciales de las mismas cuerdas y terminan en el número de la evidencia).
   Una sola línea de texto por escena (en la escena 2, una por bloque). Se puede pausar (espacio o clic en el dibujo),
   saltar escenas (← →), volver a ver (↺) y cerrar (Esc). Con prefers-reduced-motion, todo aparece sin movimiento.
   Técnica: SVG + requestAnimationFrame, sin librerías ni internet. Cada cuadro es función del tiempo t (ms): pausar,
   saltar o congelar es solo fijar t. Las posiciones finales se miden en la vista estática (las mismas cuerdas de
   «Lado a lado»), así que al terminar la animación se funde con ella.
   Para capturas: ?…&buscar=1&ver=1&anim=2 (escena 2 congelada a la mitad; 2.25 = al 25 %; 5 = la tarjeta),
   &animt=4300 (congelada en ese ms) y &anim=play (empieza sola).
   pibot.js la llama con un solo gancho en pintar(): PiBotAnim.montar(app, datos). También hace dos cosas pequeñas de la
   misma idea: al pasar el cursor por un tramo se encienden su par en el otro khipu y su suma, y al abrir un resultado la
   vista de detalle entra con una transición suave. */
(function (raiz) {
  'use strict';
  if (!raiz || typeof document === 'undefined') return;
  const Dib = raiz.Dibujo || {};
  const esc = Dib.esc || (s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])));
  // El color como patrón (escena 4) sin colores nuevos: la tinta en cuatro tonos, y su número debajo de cada cuerda
  const PAT = ['#1B1B1B', '#7a7a7a', '#b9b9b9', '#dadada'];
  const LARGO = 86;                                         // largo de una cuerda en las celdas (celda() de pibot.js)
  const pasoCelda = m => Math.max(7, Math.min(16, 118 / m));  // el paso de celda() en pibot.js

  const TX = {
    es: {
      ver: '▶ Ver animación', ver_t: 'Ver la comparación animada (posición, valores, cuerdas sin nudos y color)',
      // «Revisar un tramo»
      nav: 'Revisar un tramo', tramo_de: 'Tramo {i} de {K}', t_ant: 'Tramo anterior', t_sig: 'Tramo siguiente', lect: 'Lectura del tramo',
      e_modelo: 'Modelo de Huánuco', e_tu: 'Tu khipu', y: ' y ',
      c1: 'cuerda {a}', c2: 'cuerdas {a} y {b}', cn: 'cuerdas {a} a {b}',
      g1: 'El grupo cambia entre las cuerdas {a} y {b}.', gn: 'El grupo cambia {n} veces: entre las cuerdas {l}.',
      gmuchos: 'El grupo cambia {n} veces dentro del tramo.', g0: 'Todo el tramo está en un mismo grupo.', gsin: 'La ficha no trae grupos.',
      est_coincide: '<b>Coincide</b>: los dos suman {o}.', est_casi: '<b>Casi</b>: {s} frente a {o}, diferencia de {d}.',
      est_podria1: '<b>Podría</b>: {s} registrados y la cuerda {c} sin nudos.',
      est_podrian: '<b>Podría</b>: {s} registrados y {n} cuerdas sin nudos ({c}).',
      est_no: '<b>Sin coincidencia</b> dentro del margen (±{m} %).',
      ysi1: '¿Y si la cuerda {c} valiera lo justo?', ysin: '¿Y si las cuerdas {c} valieran lo justo?',
      h1: 'Hay {s} registrados. Con {x} en la cuerda {c}, el tramo sumaría {o}.',
      hn: 'Hay {s} registrados. Si las cuerdas {c} sumaran {x} entre todas, el tramo sumaría {o}.',
      hnota1: 'Es una hipótesis de lectura: la ficha registra esa cuerda sin nudos.',
      hnotan: 'Es una hipótesis de lectura: la ficha registra esas cuerdas sin nudos.',
      hfuera1: 'Hay {s} registrados. Para sumar {o} harían falta {x} en la cuerda {c}, fuera del rango que PiBot admite para esa cuerda (de {a} a {b}).',
      hfueran: 'Hay {s} registrados. Para sumar {o} harían falta {x} entre las cuerdas {c}, fuera del rango que PiBot admite para ellas (de {a} a {b} entre todas).',
      l3mas_n: 'Sin estas cuerdas ya suma {s}: cerraría cerca de {o} solo si no sumaran nada',
      sin_grupos_ent: 'Tu khipu no trae grupos: PiBot compara la suma de toda la secuencia registrada.',
      esq: 'Orden de las cuerdas', esq_n: 'Grupos dibujados sin escala', esq_inv: 'leído al revés',
      esq_aria: '{q}: {c} de {n}, en el tramo elegido', esq_no: '{q}: el tramo elegido no aparece',
      nombres: ['Posición', 'Valores', 'Cuerdas sin nudos', 'Color', 'Veredicto'],
      controles: 'Controles de la animación', pausa: 'Pausa', seguir: 'Seguir', ant: 'Escena anterior', sig: 'Escena siguiente',
      otra: 'Volver a ver', cerrar: 'Cerrar', espacio: 'espacio',
      l1: 'Primero la posición: estos tramos van en el mismo orden',
      l2: 'Estas {m} cuerdas suman {s}; {en}, {o}', l2u: 'Esta cuerda vale {s}; {en}, {o}', l2no: '{En}, {o}; en este khipu, en ese orden',
      en_m: 'en el modelo', en_t: 'en tu khipu', En_m: 'En el modelo', En_t: 'En tu khipu',
      l3u: 'Si esta cuerda valiera {x}, cerraría en {o}', l3n: 'Si estas {n} cuerdas sumaran {x}, cerraría en {o}',
      l3mas: 'Sin esta cuerda ya suma {s}: cerraría cerca de {o} solo si no sumara nada', l3no: 'Ninguna suma depende de cuerdas sin nudos',
      l4: 'El color, como patrón: arriba {a}; abajo {b}', l4no: 'El color no se puede comparar: faltan tramos con color en los dos khipus',
      f1: '1 suma coincide', fn: '{n} sumas coinciden', f0: 'ninguna suma coincide', p1: '1 podría', pn: '{n} podrían',
      n1: '1 no aparece', nn: '{n} no aparecen', barajadas: 'en las barajadas, un parecido así sale 1 vez en {n}'
    },
    en: {
      ver: '▶ Watch animation', ver_t: 'Watch the animated comparison (position, values, knotless cords and colour)',
      nav: 'Review a stretch', tramo_de: 'Stretch {i} of {K}', t_ant: 'Previous stretch', t_sig: 'Next stretch', lect: 'Reading of the stretch',
      e_modelo: 'Huánuco model', e_tu: 'Your khipu', y: ' and ',
      c1: 'cord {a}', c2: 'cords {a} and {b}', cn: 'cords {a} to {b}',
      g1: 'The group changes between cords {a} and {b}.', gn: 'The group changes {n} times: between cords {l}.',
      gmuchos: 'The group changes {n} times within the stretch.', g0: 'The whole stretch is in one group.', gsin: 'The record has no groups.',
      est_coincide: '<b>Matches</b>: both add up to {o}.', est_casi: '<b>Close</b>: {s} against {o}, a difference of {d}.',
      est_podria1: '<b>Could</b>: {s} recorded and cord {c} without knots.',
      est_podrian: '<b>Could</b>: {s} recorded and {n} cords without knots ({c}).',
      est_no: '<b>No match</b> within the margin (±{m}%).',
      ysi1: 'What if cord {c} had the right value?', ysin: 'What if cords {c} had the right value?',
      h1: 'There are {s} recorded. With {x} on cord {c}, the stretch would add up to {o}.',
      hn: 'There are {s} recorded. If cords {c} added up to {x} together, the stretch would add up to {o}.',
      hnota1: 'It is a reading hypothesis: the record lists that cord without knots.',
      hnotan: 'It is a reading hypothesis: the record lists those cords without knots.',
      hfuera1: 'There are {s} recorded. To add up to {o}, cord {c} would need {x}, outside the range PiBot allows for that cord ({a} to {b}).',
      hfueran: 'There are {s} recorded. To add up to {o}, cords {c} would need {x} together, outside the range PiBot allows for them ({a} to {b} together).',
      l3mas_n: 'Without these cords it already adds up to {s}: it would close near {o} only if they added nothing',
      sin_grupos_ent: 'Your khipu has no groups: PiBot compares the sum of the whole recorded sequence.',
      esq: 'Order of the cords', esq_n: 'Groups drawn without scale', esq_inv: 'read backwards',
      esq_aria: '{q}: {c} of {n}, in the chosen stretch', esq_no: '{q}: the chosen stretch is not found',
      nombres: ['Position', 'Values', 'Knotless cords', 'Colour', 'Verdict'],
      controles: 'Animation controls', pausa: 'Pause', seguir: 'Play', ant: 'Previous scene', sig: 'Next scene',
      otra: 'Watch again', cerrar: 'Close', espacio: 'space',
      l1: 'Position first: these stretches come in the same order',
      l2: 'These {m} cords add up to {s}; {en}, {o}', l2u: 'This cord is worth {s}; {en}, {o}', l2no: '{En}, {o}; in this khipu, in that order',
      en_m: 'in the model', en_t: 'in your khipu', En_m: 'In the model', En_t: 'In your khipu',
      l3u: 'If this cord were worth {x}, it would close at {o}', l3n: 'If these {n} cords added up to {x}, it would close at {o}',
      l3mas: 'Without this cord it already adds up to {s}: it would close near {o} only if it added nothing', l3no: 'No sum depends on knotless cords',
      l4: 'Colour as a pattern: top {a}; bottom {b}', l4no: 'Colour cannot be compared: stretches with colour in both khipus are missing',
      f1: '1 sum matches', fn: '{n} sums match', f0: 'no sum matches', p1: '1 could', pn: '{n} could',
      n1: '1 not found', nn: '{n} not found', barajadas: 'in the shuffles, a match like this comes up once in {n}'
    }
  };

  /* ---------- utilidades ---------- */
  const cl = (x, a, b) => Math.max(a, Math.min(b, x));
  const lerp = (a, b, p) => a + (b - a) * p;
  const pr = (t, a, b) => (b <= a ? (t >= a ? 1 : 0) : cl((t - a) / (b - a), 0, 1));
  const suave = p => (p < .5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2);   // entra y sale despacio
  const sale = p => 1 - Math.pow(1 - p, 3);                                        // sale despacio
  const n2 = x => (Math.round(x * 100) / 100).toString();
  const llenar = (s, v) => String(s).replace(/\{(\w+)\}/g, (m, k) => (v[k] != null ? v[k] : m));
  const mediana = xs => { if (!xs.length) return 0; const s = xs.slice().sort((a, b) => a - b); return s[Math.floor(s.length / 2)]; };
  const quieto = () => !!(raiz.matchMedia && raiz.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const claveColor = c => (c == null ? null : String(c).split(/[:\-%|]/)[0]);
  // El color de un tramo: el más frecuente de sus cuerdas; con empate, el que llega primero (como dom() de patronColor)
  function domColor(cols) {
    const n = {}; let mejor = null;
    cols.forEach(c0 => { const c = claveColor(c0); if (c == null) return; n[c] = (n[c] || 0) + 1; if (mejor == null || n[c] > n[mejor]) mejor = c; });
    return mejor;
  }
  // Escribe un atributo solo si cambió (cada cuadro toca cientos de elementos)
  function pon(el, a, v) { if (!el) return; const c = el._ya || (el._ya = {}); if (c[a] !== v) { c[a] = v; el.setAttribute(a, v); } }
  function estilo(el, p, v) { if (!el) return; const c = el._ye || (el._ye = {}); if (c[p] !== v) { c[p] = v; el.style[p] = v; } }
  function texto(el, v) { if (el && el._yt !== v) { el._yt = v; el.innerHTML = v; } }

  /* ======================================================================================================
     1. Los datos: lo mismo que pinta ladoALado() de pibot.js (la evidencia de comparar.js), sin recalcular nada
     ====================================================================================================== */
  function armar(d) {
    const r = d.r, k = r.k, perfil = d.perfil, s = r.c.sumas, res = s.res, tx = TX[d.lang] || TX.es;
    const inv = res.mejor === 'invertida';
    let csK = d.cuerdasDe(k); const n = csK.length;
    let ev = res.evaluable ? res[res.mejor].evidencia : [];
    if (inv) { csK = csK.slice().reverse(); ev = ev.map(b => Object.assign({}, b, { desde: n - 1 - b.hasta, hasta: n - 1 - b.desde })); }
    const csE = d.cuerdasDe(d.ent);
    const lado = i => (perfil.modelo ? (perfil.bloques[i] && perfil.bloques[i].lado) || (d.lado && d.lado[i + 1]) || 'neutro' : 'neutro');
    const bloques = perfil.bloques.map((pb, i) => {
      const b = ev.find(x => x.bloque === i + 1) || null;
      const e = !b || !b.encontrado ? 'no' : b.n_vacios ? 'podria' : b.suma === b.objetivo ? 'coincide' : 'casi';
      const abajo = [];  // las cuerdas del tramo de abajo, en el orden en que se dibujan, con la suma parcial
      if (e !== 'no') { let acc = 0, vac = 0; for (let j = b.desde; j <= b.hasta; j++) { const v = csK[j].valor; if (v == null) vac++; else acc += v; abajo.push({ j, valor: v, acc, vac }); } }
      return { i, e, lado: lado(i), obj: pb.objetivo, desde: pb.desde, hasta: pb.hasta, b, abajo, dec: b && b.suma % 1 ? 1 : 0 };
    });
    // El tramo del otro khipu que se ve debajo (el mismo de la vista estática)
    const enc = ev.filter(b => b.encontrado), usa = enc.length ? enc : ev;
    let tramo = null;
    if (usa.length) {
      const a0 = Math.max(0, Math.min(...usa.map(b => b.desde)) - 3), b0 = Math.min(n - 1, Math.max(...usa.map(b => b.hasta)) + 3);
      tramo = { a0, b0, subs: usa.map(b => ({ bi: b.bloque - 1, desde: b.desde, hasta: b.hasta, lado: lado(b.bloque - 1), tenue: !b.encontrado })) };
    }
    // Tu khipu entero (o el tramo con sus sumas) para la escena 1
    const eA = Math.max(0, Math.min(...perfil.bloques.map(b => b.desde)) - 2), eB = Math.min(csE.length - 1, Math.max(...perfil.bloques.map(b => b.hasta)) + 2);
    /* El color como patrón, con las reglas de patronColor() de pibot.js (lo que dice «Por qué se parecen»): el color de
       cada tramo que coincide es el más frecuente de sus cuerdas (sin la «mancha» tras «:»; con empate, el que llega
       primero en el orden del khipu); los colores se numeran por orden de aparición (1, 2, 1…) y solo cuentan los tramos
       con color en los dos khipus. Las demás cuerdas siguen la misma numeración, con números nuevos para otros colores. */
    const ev0 = res.evaluable ? res[res.mejor].evidencia : [], colE = d.ent.colores || [], colK = k.colores || [];
    const mapaE = {}, mapaK = {}, alta = (mapa, c) => { if (!(c in mapa)) mapa[c] = Object.keys(mapa).length; return mapa[c]; };
    bloques.forEach(B => {
      const b0 = B.e === 'no' ? null : ev0.find(x => x.bloque === B.i + 1);
      const de = domColor(colE.slice(B.desde, B.hasta + 1)), dk = b0 ? domColor(colK.slice(b0.desde, b0.hasta + 1)) : null;
      B.par = de != null && dk != null ? [alta(mapaE, de), alta(mapaK, dk)] : null;
    });
    const nPares = bloques.filter(B => B.par).length;
    const numerar = (mapa, cs) => cs.map(c => { const cc = claveColor(c.color); return cc == null ? -1 : alta(mapa, cc); });
    const pa = numerar(mapaE, bloques.flatMap(B => csE.slice(B.desde, B.hasta + 1)));
    let x = 0; bloques.forEach(B => { const m = B.hasta - B.desde + 1; B.patA = pa.slice(x, x + m); x += m; });
    if (tramo) {
      tramo.pat = numerar(mapaK, csK.slice(tramo.a0, tramo.b0 + 1));
      bloques.forEach(B => { B.patB = B.abajo.map(c => tramo.pat[c.j - tramo.a0]); });
    } else bloques.forEach(B => { B.patB = []; });
    const sec = j => bloques.map(B => (B.par ? B.par[j] + 1 : '–')).join(' · ');
    const patA = sec(0), patB = sec(1);
    // El veredicto, con las mismas cifras de la herramienta: parecido (0 a 100), sumas y casualidad
    const firmes = s.firmes, pod = s.enc - s.firmes, no = s.K - s.enc;
    const sumas = [firmes === 0 ? tx.f0 : firmes === 1 ? tx.f1 : llenar(tx.fn, { n: firmes })];
    if (pod) sumas.push(pod === 1 ? tx.p1 : llenar(tx.pn, { n: pod }));
    if (no) sumas.push(no === 1 ? tx.n1 : llenar(tx.nn, { n: no }));
    const par = `${esc(d.t('c_par'))} <b>${r.c.total == null ? '—' : d.fmt(r.c.total)}</b>`;
    // La casualidad, igual que el panel «Por qué se parecen»: el p de CB-01 de Python (nunca calculado aquí), solo con el
    // modelo completo, en % con porcentajeAzar() de pibot.js y como «1 en N»
    let cas = '';
    if (perfil.modelo && (perfil.parte == null || perfil.parte === 'todo') && k.p != null) {
      const Y = raiz.PiBot, unoEn = esc(d.t('uno_en', { n: d.unoEn(k.p) }));
      cas = Y && Y.porcentajeAzar ? `${esc(d.t('c_cas'))}: <b>${Y.porcentajeAzar(k.p, d.lang)}</b> · ${unoEn}` : llenar(tx.barajadas, { n: `<b>${d.unoEn(k.p)}</b>` });
      cas = cas.charAt(0).toUpperCase() + cas.slice(1);
    }
    // inv, n y U: para «Revisar un tramo» (el índice original de una cuerda del tramo y su rango, de 0 a U en comparar.js)
    const M = { K: perfil.K, modelo: perfil.modelo, k, csK, csE, bloques, tramo, eA, eB, patA, patB, nPares, tx, inv, n, U: res.U,
      cierre: [par, sumas.join(' · '), cas].filter(Boolean).join(' · '), tarjeta: { par, sumas: sumas.join(' · '), cas } };
    M.tl = cronograma(bloques);
    return M;
  }

  /* El cronograma (ms de la «velocidad base»). Escena 2: unos 0,7 s por bloque más 45 ms por cuerda (el primero, más lento,
     para enseñar cómo se lee); escena 3: un turno por cada suma que «podría». El reloj de bucle() avanza LENTO veces más
     despacio: toda la animación (también la escena 1 y los latidos) dura 1,5 veces lo de este cronograma. Las direcciones
     de captura (&anim=, &animt=) siguen en ms de la velocidad base. */
  const LENTO = 1.5;
  function cronograma(bloques) {
    const e = []; let t = 2200;
    e.push({ a: 0, b: t });
    const a2 = t; t += 300; let primero = true;
    bloques.forEach(B => {
      const m = B.abajo.length, D = B.e === 'no' ? 800 : (primero ? 1250 : 700) + 45 * m;
      if (B.e !== 'no') primero = false;
      B.t2 = [t, t + D];
      B.tLin = [t, t + (B.e === 'no' ? .4 : .3) * D];
      B.luz = B.abajo.map((c, j) => t + D * (.12 + .43 * j / m));
      B.tPal = t + (B.e === 'no' ? .45 : .75) * D;
      t += D;
    });
    t += 250; e.push({ a: a2, b: t });
    const a3 = t, pod = bloques.filter(B => B.e === 'podria');
    if (pod.length) pod.forEach((B, j) => { const D = j === 0 ? 1400 : pod.length > 3 ? 850 : 1150; B.t3 = [t, t + D]; t += D; });
    else t += 1400;
    t += 200; e.push({ a: a3, b: t });
    const a4 = t; t += 2000; e.push({ a: a4, b: t });
    const a5 = t; t += 3800; e.push({ a: a5, b: t });
    return { e, fin: t, pod };
  }

  /* ======================================================================================================
     2. Dónde va cada cosa: se mide la vista estática («Lado a lado») y, si no se puede, se calcula como ella
     ====================================================================================================== */
  // Las cuerdas de una celda: sus posiciones exactas (las líneas cp-borde de cuerdasPapel) o la cuenta de celda()
  function cuerdasEnCelda(el, caja, cs, R0) {
    const m = cs.length; if (!m) return [];
    const svg = el && el.querySelector('svg'), vb = svg && svg.viewBox && svg.viewBox.baseVal;
    if (vb && vb.width) {
      const ls = svg.querySelectorAll('line.cp-borde'), rs = svg.getBoundingClientRect(), s = rs.width / vb.width;
      if (ls.length === m && s > 0) {
        const xs = Array.from(ls, l => rs.left - R0.left + l.x1.baseVal.value * s);
        let p = pasoCelda(m) * s; for (let j = 1; j < m; j++) p = Math.min(p, xs[j] - xs[j - 1]);
        return Array.from(ls, (l, j) => ({ x: xs[j], y: rs.top - R0.top + (l.y1.baseVal.value - 1) * s, s, p }));
      }
    }
    const paso = pasoCelda(m), xs = []; let x = 4 + paso / 2;
    for (let j = 0; j < m; j++) { if (j > 0 && cs[j].grupo !== cs[j - 1].grupo) x += paso * .9; xs.push(x); x += paso; }
    const Wn = x + 4, s = Math.min(1, caja.w / Wn), ox = caja.x + (caja.w - Wn * s) / 2, oy = caja.y + caja.h - 118 * s;
    return xs.map(xx => ({ x: ox + xx * s, y: oy + 10 * s, s, p: paso * s }));
  }
  // Una fila de cuerdas seguidas con sus grupos: índice y número de grupo de cada una (para abrir los espacios)
  function fila(cs) {
    let g = 0; return cs.map((c, j) => { if (j > 0 && c.grupo !== cs[j - 1].grupo) g++; return { idx: j, gi: g }; });
  }
  function disponer(escena) {
    const M = A.M, K = M.K, R0 = escena.getBoundingClientRect(), W = R0.width, H = R0.height;
    const rel = el => { const r = el.getBoundingClientRect(); return { x: r.left - R0.left, y: r.top - R0.top, w: r.width, h: r.height }; };
    const grid = A.lado.querySelector('.yp-grid'), ok = !!(grid && grid.children.length === 4 * (K + 1));
    const celda = (f, c) => grid.children[f * (K + 1) + c];
    const cw = Math.max(30, (W - 32 - 84 - 8 * K) / K), ys = [0, 124, 194, 318], hs = [120, 66, 120, 52];
    const caja = (f, i) => (ok ? rel(celda(f, i + 1)) : { x: 16 + 92 + i * (cw + 8), y: ys[f], w: cw, h: hs[f] });
    const G = { W, H, cols: [] };
    M.bloques.forEach((B, i) => {
      const arr = caja(0, i), med = caja(1, i), aba = caja(2, i), pie = caja(3, i);
      const cA = cuerdasEnCelda(ok ? celda(0, i + 1) : null, arr, M.csE.slice(B.desde, B.hasta + 1), R0);
      const cB = B.e === 'no' ? [] : cuerdasEnCelda(ok ? celda(2, i + 1) : null, aba, B.abajo.map(c => M.csK[c.j]), R0);
      G.cols.push({ arr, med, aba, pie, cA, cB, cx: arr.x + arr.w / 2 });
    });
    G.et = ok ? [rel(celda(0, 0)), rel(celda(2, 0))] : [{ x: 16, y: 0, w: 84, h: 120 }, { x: 16, y: 194, w: 84, h: 120 }];
    G.etTxt = ok ? [celda(0, 0).textContent, celda(2, 0).textContent] : [M.modelo ? A.d.t('abajo_modelo') : A.d.t('abajo_tu'), M.k.codigo];
    const todas = G.cols.flatMap(c => c.cA), sC = mediana(todas.map(c => c.s)) || 1, yC = mediana(todas.map(c => c.y));
    // Escena 1, arriba: tu khipu entero (o el tramo con sus sumas), a lo ancho de las columnas
    const csE = M.csE.slice(M.eA, M.eB + 1), fE = fila(csE), gE = fE.length ? fE[fE.length - 1].gi : 0;
    const x0 = G.cols[0].arr.x, x1 = G.cols[K - 1].arr.x + G.cols[K - 1].arr.w;
    const pF = Math.min(26 * sC, (x1 - x0) / (csE.length + .9 * gE));
    G.arriba = { fila: fE, n: csE.length, g: gE, paso: pF, s: Math.min(sC, pF / 8), y: yC, x0, x1 };
    // Debajo: el tramo del otro khipu, entero a lo ancho (donde está el tramo de la vista estática)
    if (M.tramo) {
      const cab = A.lado.querySelector('.yp-tramo-cab'), sc = cab && cab.nextElementSibling, tsvg = sc && sc.querySelector('svg');
      let caja2;
      if (sc && tsvg) { const a = rel(sc), b = rel(tsvg); caja2 = { x: a.x, w: a.w, y: b.y, h: b.h }; }
      else { const y = Math.max(...G.cols.map(c => c.pie.y + c.pie.h)) + 36; caja2 = { x: 16, w: W - 32, y, h: Math.max(110, Math.min(190, H - y - 6)) }; }
      G.tcab = cab ? { r: rel(cab), txt: (cab.querySelector('span') || cab).textContent } : null;
      const cs = M.csK.slice(M.tramo.a0, M.tramo.b0 + 1), fT = fila(cs), gT = fT.length ? fT[fT.length - 1].gi : 0;
      const paso = Math.max(2.5, Math.min(26, (caja2.w - 12) / (cs.length + .9 * gT)));
      const top = caja2.y + 10, L = Math.max(40, caja2.h - 10 - 62);
      G.tramo = { fila: fT, n: cs.length, g: gT, paso, top, L, k: Math.max(1.4, Math.min(4.3, paso * .3)), x0: caja2.x, x1: caja2.x + caja2.w,
        ySub: top + L + 10, yNum: top + L + 25, yEt: top + L + 42 };
    }
    return G;
  }
  // Posición de una cuerda en una fila seguida (arriba o el tramo), con el espacio entre grupos `gf` (de .15 a .9 pasos)
  function enFila(F, j, gf) {
    const ancho = F.paso * (F.n + gf * F.g), x = F.x0 + (F.x1 - F.x0 - ancho) / 2 + F.paso / 2 + (F.fila[j].idx + gf * F.fila[j].gi) * F.paso;
    return x;
  }

  /* ======================================================================================================
     3. El dibujo: cada cuerda es un grupo SVG en su propia escala (se mueve con transform), con su capa de patrón
     ====================================================================================================== */
  function cuerdaSVG(c, L, k, op) {
    const d = A.d, col = Dib.colorDe(c, d.rgb, 'real'), vac = c.valor == null, relleno = d.rgb[claveColor(c.color)] || '#d3d3d3';
    const linea = (stroke, extra) => `<line x1="0" y1="1" x2="0" y2="${L}" stroke="${stroke}" class="ya-cu"${extra || ''}/>`;
    let s = '<g class="ya-c" opacity="0">';
    if (op.brillo) s += `<line class="ya-glow" x1="0" y1="2" x2="0" y2="${L - 1}" stroke="${op.brillo}" opacity="0"/>`;
    if (op.duda && vac) s += `<rect class="ya-duda" x="-6.5" y="-4" width="13" height="${L + 8}" rx="6.5" opacity="0"/>`;
    s += `<path class="ya-pr" d="M-5 0H5"/><line class="ya-bo" x1="0" y1="1" x2="0" y2="${L}"/>`;
    s += `<g class="ya-real">${linea(col.a, vac ? ' stroke-dasharray="3 3"' : '')}${col.b && !vac ? linea(col.b, ' stroke-dasharray="3 3"') : ''}${vac ? '' : Dib.nudos(0, 0, L, c.valor, k, relleno)}</g>`;
    if (op.pat != null && op.pat >= 0) {
      const pc = PAT[Math.min(op.pat, 3)];
      s += `<g class="ya-pat" opacity="0">${linea(pc, vac ? ' stroke-dasharray="3 3"' : '')}${vac ? '' : Dib.nudos(0, 0, L, c.valor, k, pc)}</g>`;
    }
    if (op.num) s += `<text class="ya-pn" x="0" y="${L + 15}" text-anchor="middle" opacity="0">${op.pat >= 0 ? op.pat + 1 : '–'}</text>`;
    if (op.duda && vac) s += `<text class="ya-q" x="0" y="-9" text-anchor="middle" opacity="0">?</text>`;
    if (op.et != null && vac) s += `<text class="ya-etc" x="0" y="${op.et}" text-anchor="middle" opacity="0">${esc(c.etiqueta)}</text>`;
    return s + '</g>';
  }
  const colorLado = l => (l === 'estado' ? 'var(--estado)' : l === 'comunidad' ? 'var(--comunidad)' : 'var(--tinta)');

  function dibujar(escena) {
    const M = A.M, G = A.G, d = A.d, X = { arriba: [], abajo: [], tramo: [], subsT: [] };
    let fondo = '', lineas = '', tramo = '', arriba = '', abajo = '';
    M.bloques.forEach((B, i) => {
      const c = G.cols[i], yB = c.aba.y + c.aba.h;
      fondo += `<rect class="ya-col" x="${n2(c.arr.x - 5)}" y="${n2(c.arr.y - 4)}" width="${n2(c.arr.w + 10)}" height="${n2(c.pie.y + c.pie.h - c.arr.y + 6)}" rx="7" opacity="0"/>`;
      fondo += `<path class="ya-sub ${B.lado}" d="M${n2(c.arr.x)} ${n2(c.arr.y + c.arr.h - 1.5)}H${n2(c.arr.x + c.arr.w)}" opacity="0"/>`;
      fondo += `<path class="ya-base${B.e === 'no' ? ' no' : ''}" d="M${n2(c.aba.x)} ${n2(yB - .5)}H${n2(c.aba.x + c.aba.w)}" opacity="0"/>`;
      if (B.e === 'no') fondo += `<path class="ya-vacia" d="M${n2(c.cx)} ${n2(yB - 60)}V${n2(yB)}" opacity="0"/>`;
      // la línea vertical fina que une el tramo de arriba con el de abajo (pasa por detrás del número)
      const y1 = c.arr.y + c.arr.h + 3, y2 = B.e === 'no' ? yB - 64 : Math.min(...c.cB.map(x => x.y)) - 6;
      c.une = [y1, y2];
      lineas += `<g class="ya-une ${B.e === 'no' ? 'no' : B.lado}" opacity="0"><line x1="${n2(c.cx)}" y1="${n2(y1)}" x2="${n2(c.cx)}" y2="${n2(y1)}"/>
        <circle cx="${n2(c.cx)}" cy="${n2(y1)}" r="2.6"/><circle class="fin" cx="${n2(c.cx)}" cy="${n2(y2)}" r="3.2" opacity="0"/></g>`;
    });
    // Cuerdas de arriba (tu khipu): en las celdas, las de cada suma; fuera de las sumas, solo en la escena 1
    const deBloque = {};
    M.bloques.forEach((B, i) => { for (let e = B.desde; e <= B.hasta; e++) deBloque[e] = [i, e - B.desde]; });
    for (let e = M.eA; e <= M.eB; e++) {
      const c = M.csE[e], [bi, j] = deBloque[e] || [-1, -1], B = bi >= 0 ? M.bloques[bi] : null;
      arriba += cuerdaSVG(c, LARGO, 3.1, { pat: B ? B.patA[j] : null, num: !!B });
      X.arriba.push({ jf: e - M.eA, bi, C: B ? G.cols[bi].cA[j] : null });
    }
    // El tramo del otro khipu, debajo
    if (M.tramo && G.tramo) {
      const T = M.tramo, GT = G.tramo, enB = {};
      M.bloques.forEach((B, i) => B.abajo.forEach(c => { enB[c.j] = i; }));
      for (let j = T.a0; j <= T.b0; j++) {
        const bi = enB[j] != null ? enB[j] : -1;
        tramo += cuerdaSVG(M.csK[j], GT.L, GT.k, { pat: T.pat[j - T.a0], duda: true, et: GT.yEt - GT.top });
        X.tramo.push({ jt: j - T.a0, bi });
      }
      T.subs.forEach(u => {
        tramo += `<path class="ya-sub ${u.lado}${u.tenue ? ' tenue' : ''}" d="M0 0" opacity="0"/><text class="ya-num" text-anchor="middle" y="${n2(GT.yNum)}" opacity="0">${u.bi + 1}</text>`;
        X.subsT.push({ ja: u.desde - T.a0, jb: u.hasta - T.a0, bi: u.bi, tenue: u.tenue });
      });
    }
    // Las copias que suben del tramo a las celdas de abajo
    M.bloques.forEach((B, i) => B.abajo.forEach((c, j) => {
      abajo += cuerdaSVG(M.csK[c.j], LARGO, 3.1, { brillo: colorLado(B.lado), pat: B.patB[j], num: true, duda: true });
      X.abajo.push({ bi: i, j, jt: M.tramo ? c.j - M.tramo.a0 : 0, C: G.cols[i].cB[j], luz: B.luz[j] });
    }));
    const svg = `<svg class="ya-svg" width="${n2(G.W)}" height="${n2(G.H)}" viewBox="0 0 ${n2(G.W)} ${n2(G.H)}" aria-hidden="true">
      <g class="ya-fondo">${fondo}</g><g class="ya-lineas">${lineas}</g><g class="ya-tramo">${tramo}</g><g class="ya-arriba">${arriba}</g><g class="ya-abajo">${abajo}</g></svg>`;
    // Los textos (HTML encima del dibujo): etiquetas, números de arriba, sumas que cuentan y palabras
    const caja = (r, cls, html) => `<div class="${cls}" style="left:${n2(r.x)}px;top:${n2(r.y)}px;width:${n2(r.w)}px;height:${n2(r.h)}px">${html}</div>`;
    let txt = caja(G.et[0], 'ya-et', esc(G.etTxt[0])) + caja(G.et[1], 'ya-et', esc(G.etTxt[1]));
    if (G.tcab) txt += caja(G.tcab.r, 'ya-tcab', esc(G.tcab.txt));
    M.bloques.forEach((B, i) => {
      const c = G.cols[i];
      txt += caja(c.med, 'ya-obj', `<b>${d.fmt(B.obj)}</b>${M.modelo && B.lado !== 'neutro' ? `<span>${esc(d.t('lado_' + B.lado))}</span>` : ''}`);
      txt += caja(c.pie, 'ya-pie', `<span class="ya-suma"></span><span class="ya-pal ${B.e}">${esc(d.t('s_' + B.e))}</span>`);
    });
    const T = M.tarjeta;
    const tarjeta = `<div class="ya-tarjeta" role="status"><p class="ya-tk">${esc(M.tx.nombres[4])}</p><p class="ya-tw">${T.par} ${cordon(M)}</p>
      <p class="ya-tl">${T.sumas}</p>${T.cas ? `<p class="ya-tc">${T.cas}</p>` : ''}</div>`;
    escena.innerHTML = svg + `<div class="ya-txt">${txt}</div>` + tarjeta;
    // referencias
    const gs = escena.querySelectorAll('g.ya-c');
    let n = 0;
    const ref = o => { const el = gs[n++]; Object.assign(o, { el, pr: el.querySelector('.ya-pr'), pat: el.querySelector('.ya-pat'), pn: el.querySelector('.ya-pn'),
      glow: el.querySelector('.ya-glow'), duda: el.querySelector('.ya-duda'), q: el.querySelector('.ya-q'), etc: el.querySelector('.ya-etc') }); };
    X.tramo.forEach(ref); X.arriba.forEach(ref); X.abajo.forEach(ref);
    const subs = escena.querySelectorAll('.ya-tramo .ya-sub'), nums = escena.querySelectorAll('.ya-tramo .ya-num');
    X.subsT.forEach((u, i) => { u.el = subs[i]; u.num = nums[i]; });
    X.cols = escena.querySelectorAll('.ya-col'); X.subs = escena.querySelectorAll('.ya-fondo .ya-sub'); X.bases = escena.querySelectorAll('.ya-base');
    X.vacias = escena.querySelectorAll('.ya-vacia'); X.unes = escena.querySelectorAll('.ya-une');
    X.obj = escena.querySelectorAll('.ya-obj'); X.suma = escena.querySelectorAll('.ya-suma'); X.pal = escena.querySelectorAll('.ya-pal');
    X.et = escena.querySelectorAll('.ya-et'); X.tcab = escena.querySelector('.ya-tcab');
    X.svg = escena.querySelector('.ya-svg'); X.txt = escena.querySelector('.ya-txt'); X.tarjeta = escena.querySelector('.ya-tarjeta');
    A.X = X;
  }
  // El cordón del veredicto: un nudo por suma (lleno = coincide, hueco = podría, marca = no aparece), como en pibot.js
  function cordon(M) {
    const K = M.K, r = 6, paso = 19, W = 2 * r + 6 + paso * (K - 1), H = 2 * r + 6;
    let s = `<svg class="ya-cordon" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true"><line x1="0" y1="${H / 2}" x2="${W}" y2="${H / 2}" class="c-linea"/>`;
    M.bloques.forEach((B, k) => {
      const x = r + 3 + k * paso, col = M.modelo && B.lado !== 'neutro' ? `var(--${B.lado})` : 'var(--texto)';
      if (B.e === 'coincide' || B.e === 'casi') s += `<circle cx="${x}" cy="${H / 2}" r="${r}" fill="${col}"/>`;
      else if (B.e === 'podria') s += `<circle cx="${x}" cy="${H / 2}" r="${r - .8}" fill="var(--panel)" stroke="${col}" stroke-width="1.6"/>`;
      else s += `<line x1="${x}" y1="${H / 2 - r * .6}" x2="${x}" y2="${H / 2 + r * .6}" class="c-marca"/>`;
    });
    return s + '</svg>';
  }

  /* ======================================================================================================
     4. Un cuadro: el estado de cada elemento en el tiempo t
     ====================================================================================================== */
  function cuadro() {
    const t = A.t, M = A.M, G = A.G, X = A.X, d = A.d, q = A.quieto, [, e2, e3, e4, e5] = M.tl.e;
    const F = p => (q ? (p > 0 ? 1 : 0) : suave(p)), FO = p => (q ? (p > 0 ? 1 : 0) : sale(p));
    // Escena 1: entran (0–0,5 s), se abren los espacios entre grupos, se subrayan las sumas y se deslizan a sus columnas
    const pIn = F(pr(t, 0, 500)), gf = lerp(.15, .9, F(pr(t, 350, 950))), pU = F(pr(t, 500, 950)), pN = F(pr(t, 1650, 2150));
    const sp = Math.min(70, 360 / Math.max(1, M.K)), morf = i => F(pr(t, 950 + i * sp, 1750 + i * sp));
    // Escena 2: las columnas que faltan se apagan; la activa se enciende
    // (la activa entra mientras sale la anterior: un fundido cruzado, sin apagón entre una suma y otra)
    const dim2 = F(pr(t, e2.a, e2.a + 300)) * (1 - F(pr(t, e2.b - 250, e2.b)));
    const act2 = B => F(pr(t, B.t2[0] - 90, B.t2[0] + 110)) * (1 - F(pr(t, B.t2[1] - 90, B.t2[1] + 110)));
    const ya2 = B => F(pr(t, B.t2[0] - 90, B.t2[0] + 110));
    // Escena 3: solo las sumas que «podrían»; sus «?» se ven toda la escena y el que toca late
    const dim3 = M.tl.pod.length ? F(pr(t, e3.a, e3.a + 250)) * (1 - F(pr(t, e3.b - 250, e3.b))) : 0;
    const act3 = B => (B.t3 ? F(pr(t, B.t3[0] - 90, B.t3[0] + 110)) * (1 - F(pr(t, B.t3[1] - 90, B.t3[1] + 110))) : 0);
    const vis3 = F(pr(t, e3.a, e3.a + 250)) * (1 - F(pr(t, e4.a, e4.a + 300)));
    const enf = B => (1 - .58 * dim2 * (1 - ya2(B))) * (1 - .5 * dim3 * (1 - act3(B)));
    const enf3 = B => 1 - .5 * dim3 * (1 - act3(B));
    // Escena 4 y cierre
    const pPat = F(pr(t, e4.a, e4.a + 600)), pNum = F(pr(t, e4.a + 250, e4.a + 850)), pFin = F(pr(t, e5.a, e5.a + 450));
    const pulso = B => (q ? 1 : .55 + .45 * Math.cos(2 * Math.PI * (t - B.t3[0]) / 650));
    const mueve = (c, x, y, s, p, o) => {
      pon(c.el, 'transform', `translate(${n2(x)} ${n2(y)}) scale(${n2(s)})`);
      pon(c.el, 'opacity', n2(cl(o, 0, 1)));
      const h = n2(p / s / 2); pon(c.pr, 'd', `M-${h} 0H${h}`);
    };

    // tu khipu, arriba
    const GA = G.arriba;
    X.arriba.forEach(c => {
      let x = enFila(GA, c.jf, gf), y = GA.y, s = GA.s, p = GA.paso, o = pIn;
      if (c.C) { const m = morf(c.bi); x = lerp(x, c.C.x, m); y = lerp(y, c.C.y, m); s = lerp(s, c.C.s, m); p = lerp(p, c.C.p, m); o *= enf(M.bloques[c.bi]); }
      else o *= 1 - F(pr(t, 950, 1450));
      mueve(c, x, y - (1 - pIn) * 16, s, p, o);
      pon(c.pat, 'opacity', n2(pPat)); pon(c.pn, 'opacity', n2(pNum));
    });
    // el tramo del otro khipu, debajo
    const GT = G.tramo, pT = F(pr(t, 100, 600));
    if (GT) X.tramo.forEach(c => {
      const B = c.bi >= 0 ? M.bloques[c.bi] : null;
      let o = pT * (B ? 1 : .75);
      o *= 1 - .5 * dim2 * (1 - (B ? act2(B) : 0));
      o *= 1 - .45 * dim3 * (1 - (B ? act3(B) : 0));
      mueve(c, enFila(GT, c.jt, gf), GT.top + (1 - pT) * 16, 1, GT.paso, o);
      pon(c.pat, 'opacity', n2(pPat));
      if (c.duda) {
        const a = B ? act3(B) : 0, hay = B && B.t3 ? .4 * vis3 : 0;
        pon(c.duda, 'opacity', n2(a ? a * pulso(B) : 0)); pon(c.etc, 'opacity', n2(Math.max(a, hay)));
      }
    });
    if (GT) X.subsT.forEach(u => {
      const B = M.bloques[u.bi], xa = enFila(GT, u.ja, gf) - GT.paso * .4, xb = enFila(GT, u.jb, gf) + GT.paso * .4, dy = (1 - pT) * 16;
      pon(u.el, 'd', `M${n2(xa)} ${n2(GT.ySub + dy)}H${n2(lerp(xa, xb, pU))}`);
      pon(u.el, 'opacity', n2(pT * (u.tenue ? .4 : 1) * (1 - .5 * dim2 * (1 - act2(B)))));
      pon(u.el, 'stroke-width', n2(3 + 2.5 * act2(B)));
      pon(u.num, 'x', n2((xa + xb) / 2)); pon(u.num, 'y', n2(GT.yNum + dy)); pon(u.num, 'opacity', n2(pU * (1 - .5 * dim2 * (1 - act2(B)))));
    });
    // las cuerdas de abajo: suben del tramo a su columna, se apagan y se encienden una a una al contar
    X.abajo.forEach(c => {
      const B = M.bloques[c.bi], m = FO(pr(t, 950 + c.bi * sp, 1750 + c.bi * sp));  // salen rápido del tramo y se posan
      const x0 = GT ? enFila(GT, c.jt, .9) : c.C.x, y0 = GT ? GT.top : c.C.y + 40, s0 = GT ? GT.L / LARGO : c.C.s, p0 = GT ? GT.paso : c.C.p;
      let o = FO(pr(t, 950 + c.bi * sp, 1200 + c.bi * sp));
      if (t >= e2.a) { const base = 1 - .8 * dim2, luz = FO(pr(t, c.luz, c.luz + 200)); o = base + (1 - base) * luz; }
      mueve(c, lerp(x0, c.C.x, m), lerp(y0, c.C.y, m), lerp(s0, c.C.s, m), lerp(p0, c.C.p, m), o * enf3(B));
      const g = pr(t, c.luz, c.luz + 520);
      pon(c.glow, 'opacity', n2(q || g <= 0 || g >= 1 ? 0 : Math.sin(Math.PI * g) * .5));
      if (c.duda) {
        const a = act3(B), hay = B.t3 ? .4 * vis3 : 0;
        pon(c.duda, 'opacity', n2(a ? a * pulso(B) : 0)); pon(c.q, 'opacity', n2(Math.max(a, hay)));
      }
      pon(c.pat, 'opacity', n2(pPat)); pon(c.pn, 'opacity', n2(pNum));
    });
    // columnas: fondo de la activa, subrayados, líneas que unen, números, sumas que cuentan y palabras
    M.bloques.forEach((B, i) => {
      const c = G.cols[i];
      pon(X.cols[i], 'opacity', n2(.9 * Math.max(act2(B), act3(B))));
      pon(X.subs[i], 'opacity', n2(pN * enf(B))); pon(X.bases[i], 'opacity', n2(pN));
      const une = X.unes[i], pl = F(pr(t, B.tLin[0], B.tLin[1]));
      pon(une, 'opacity', n2(pl > 0 ? enf3(B) : 0));
      pon(une.firstElementChild, 'y2', n2(lerp(c.une[0], c.une[1], pl)));
      pon(une.querySelector('.fin'), 'opacity', n2(F(pr(t, B.tLin[1], B.tLin[1] + 150))));
      estilo(X.obj[i], 'opacity', n2(pN * enf(B)));
      // la suma cuenta en vivo: cada cuerda suma su valor (sumas parciales de la evidencia; la última es la de la evidencia)
      let j = -1; for (let x = 0; x < B.luz.length; x++) if (t >= B.luz[x]) j = x;
      let sTxt = '';
      if (j >= 0) {
        const cj = B.abajo[j], prev = j > 0 ? B.abajo[j - 1].acc : 0, dur = 170, fin = j === B.abajo.length - 1 && (q || t >= B.luz[j] + dur);
        const v = fin ? B.b.suma : q ? cj.acc : lerp(prev, cj.acc, sale(pr(t, B.luz[j], B.luz[j] + dur)));
        sTxt = 'Σ ' + d.fmt(v, B.dec) + (cj.vac ? ' + ?' : '');
      }
      texto(X.suma[i], sTxt);
      estilo(X.suma[i], 'opacity', n2(enf3(B)));
      const pW = FO(pr(t, B.tPal, B.tPal + 240));
      estilo(X.pal[i], 'opacity', n2(pW * enf3(B)));
      estilo(X.pal[i], 'transform', `scale(${n2(.8 + .2 * pW)})`);
    });
    X.vacias.forEach(v => pon(v, 'opacity', n2(pN)));
    estilo(X.et[0], 'opacity', n2(pIn)); estilo(X.et[1], 'opacity', n2(pN));
    if (X.tcab) estilo(X.tcab, 'opacity', n2(pT));
    // el cierre: el dibujo se aparta y entra la tarjeta
    pon(X.svg, 'opacity', n2(1 - .72 * pFin)); estilo(X.txt, 'opacity', n2(1 - .72 * pFin));
    estilo(X.tarjeta, 'opacity', n2(pFin)); estilo(X.tarjeta, 'transform', `translate(-50%, calc(-50% + ${n2((1 - pFin) * 12)}px))`);
    estilo(X.tarjeta, 'visibility', pFin > 0 ? 'visible' : 'hidden');
    barraCuadro();
  }

  // La línea de la escena (una sola), su nombre, el avance y el botón de pausa
  function frase() {
    const t = A.t, M = A.M, tx = M.tx, d = A.d, [, e2, e3, e4, e5] = M.tl.e;
    const b = x => `<b>${x}</b>`, en = M.modelo ? tx.en_m : tx.en_t, En = M.modelo ? tx.En_m : tx.En_t;
    if (t < e2.a) return [1, tx.l1];
    if (t < e3.a) {
      let B = M.bloques[0]; M.bloques.forEach(x => { if (t >= x.t2[0]) B = x; });
      const o = b(d.fmt(B.obj)), pal = t >= B.tPal ? ': ' + b(esc(d.t('s_' + B.e))) : '';
      if (B.e === 'no') return [2, llenar(tx.l2no, { En, o }) + pal];
      const s = b(d.fmt(B.b.suma, B.dec) + (B.b.n_vacios ? ' + ?' : ''));
      return [2, (B.abajo.length === 1 ? llenar(tx.l2u, { s, en, o }) : llenar(tx.l2, { m: b(B.abajo.length), s, en, o })) + pal];
    }
    if (t < e4.a) {
      if (!M.tl.pod.length) return [3, tx.l3no];
      let B = M.tl.pod[0]; M.tl.pod.forEach(x => { if (t >= x.t3[0]) B = x; });
      const falta = B.obj - B.b.suma, o = b(d.fmt(B.obj)), nv = B.b.n_vacios;
      if (falta < 0) return [3, llenar(tx.l3mas, { s: b(d.fmt(B.b.suma, B.dec)), o })];
      const x = b(d.fmt(falta, falta % 1 ? 1 : 0));
      return [3, nv === 1 ? llenar(tx.l3u, { x, o }) : llenar(tx.l3n, { n: b(nv), x, o })];
    }
    if (t < e5.a) return [4, M.nPares >= 2 ? llenar(tx.l4, { a: b(M.patA), b: b(M.patB) }) : tx.l4no];
    return [5, M.cierre];
  }
  function barraCuadro() {
    const [n, html] = frase(), tx = A.M.tx, B = A.B;
    if (B.linea._yt !== html) { texto(B.linea, html); if (B.el.offsetHeight !== A.altoBarra) remedir(); }  // la línea cambió de alto
    texto(B.ojo, (n <= 4 ? n + ' · ' : '') + esc(tx.nombres[n - 1]));
    A.M.tl.e.forEach((e, i) => estilo(B.pasos[i].firstElementChild, 'width', (100 * pr(A.t, e.a, e.b)).toFixed(1) + '%'));
    const jugando = A.jugando && A.t < A.M.tl.fin;
    texto(B.pp, jugando ? '❚❚' : '▶');
    pon(B.pp, 'aria-label', jugando ? tx.pausa : tx.seguir); pon(B.pp, 'title', `${jugando ? tx.pausa : tx.seguir} (${tx.espacio})`);
  }

  /* ======================================================================================================
     5. Montar, reproducir, pausar, saltar y terminar
     ====================================================================================================== */
  let A = null, memoria = null, ultimaK = null, usado = false;

  /* La barra, arriba del papel. Sin animación: el navegador «Tramo 1 de K» ‹ › (el control principal) y, a su lado, el ▶
     pequeño de la animación. Con la animación: la línea de la escena, sus controles y el avance, en el mismo alto. */
  function barra() {
    const tx = A.M.tx, b = document.createElement('div');
    b.className = 'ya-barra';
    const boton = (acc, txt, et, tecla) => `<button type="button" class="ya-b" data-ya="${acc}" aria-label="${et}" title="${et}${tecla ? ` (${tecla})` : ''}">${txt}</button>`;
    const paso = (acc, txt, et) => `<button type="button" class="ya-t" data-ya="${acc}" aria-label="${et}" title="${et}">${txt}</button>`;
    b.innerHTML = `<div class="ya-nav" role="group" aria-label="${tx.nav}"><span class="ya-tr"></span>${paso('t-ant', '‹', tx.t_ant)}${paso('t-sig', '›', tx.t_sig)}</div>
      <button type="button" class="ya-ver" data-ya="ver" title="${tx.ver_t}">${tx.ver}</button>
      <div class="ya-izq"><p class="ya-ojo"></p><p class="ya-linea" aria-live="polite"></p></div>
      <div class="ya-der"><span class="ya-ctrl" role="group" aria-label="${tx.controles}">${boton('ant', '‹', tx.ant, '←')}${boton('pausa', '❚❚', tx.pausa, tx.espacio)}${boton('sig', '›', tx.sig, '→')}${boton('otra', '↺', tx.otra)}${boton('cerrar', '✕', tx.cerrar, 'Esc')}</span></div>
      <div class="ya-pasos">${A.M.tl.e.map((e, i) => `<button type="button" class="ya-paso" data-ya="ir" data-e="${i}" aria-label="${(i < 4 ? i + 1 + ' · ' : '') + tx.nombres[i]}" title="${(i < 4 ? i + 1 + ' · ' : '') + tx.nombres[i]}"><i></i></button>`).join('')}</div>`;
    A.lado.insertBefore(b, A.lado.firstChild);
    A.B = { el: b, linea: b.querySelector('.ya-linea'), ojo: b.querySelector('.ya-ojo'), pp: b.querySelector('[data-ya="pausa"]'), pasos: b.querySelectorAll('.ya-paso'),
      tr: b.querySelector('.ya-tr'), tAnt: b.querySelector('[data-ya="t-ant"]'), tSig: b.querySelector('[data-ya="t-sig"]') };
    b.addEventListener('click', ev => {
      const el = ev.target.closest('[data-ya]'); if (!el || !A) return;
      const a = el.dataset.ya;
      if (a === 't-ant' || a === 't-sig') { if (A.sel != null) elegir(A.sel + (a === 't-sig' ? 1 : -1), { suave: true }); }
      else if (a === 'ver') { iniciar(0, true); const pp = A.B.pp; if (pp) pp.focus(); }
      else if (a === 'pausa') alternar();
      else if (a === 'ant') saltar(-1);
      else if (a === 'sig') saltar(1);
      else if (a === 'otra') { A.t = 0; if (!A.jugando) { A.jugando = true; bucle(); } recordar(); cuadro(); }
      else if (a === 'cerrar') terminar();
      else if (a === 'ir') { A.t = A.M.tl.e[Number(el.dataset.e)].a; recordar(); cuadro(); }
    });
  }

  function iniciar(t0, jugar) {
    if (!A) return;
    A.quieto = quieto();
    A.activa = true;
    A.lado.classList.remove('ya-vuelve');
    A.lado.classList.add('ya-activa');
    A.B.el.classList.add('activa');
    construir();
    A.t = cl(t0, 0, A.M.tl.fin);
    A.jugando = !!jugar;
    recordar();
    cuadro();
    if (A.jugando) bucle();
  }
  function construir() {
    if (A.escena) A.escena.remove();
    const escena = document.createElement('div');
    escena.className = 'ya-escena';
    const primero = A.B.el.nextElementSibling;
    escena.style.top = (primero ? primero.offsetTop : A.B.el.offsetTop + A.B.el.offsetHeight) + 'px';
    A.lado.appendChild(escena);
    A.escena = escena;
    A.altoBarra = A.B.el.offsetHeight;
    A.G = disponer(escena);
    dibujar(escena);
    escena.addEventListener('click', alternar);
  }
  function bucle() {
    cancelAnimationFrame(A.raf);
    let antes = performance.now();
    const yo = A;
    const paso = ahora => {
      if (A !== yo || !yo.jugando || !yo.activa) return;
      yo.t += Math.min(100, Math.max(0, ahora - antes)) / LENTO; antes = ahora;  // 1,5 veces más lenta (ver cronograma)
      if (yo.t >= yo.M.tl.fin) { yo.t = yo.M.tl.fin; cuadro(); terminar(); return; }
      recordar();
      cuadro();
      yo.raf = requestAnimationFrame(paso);
    };
    yo.raf = requestAnimationFrame(paso);
  }
  function alternar() {
    if (!A || !A.activa) return;
    if (A.t >= A.M.tl.fin) A.t = 0;
    A.jugando = !A.jugando;
    recordar(); cuadro();
    if (A.jugando) bucle(); else cancelAnimationFrame(A.raf);
  }
  function escenaDe(t) { const e = A.M.tl.e; let i = 0; e.forEach((x, j) => { if (t >= x.a) i = j; }); return i; }
  function saltar(dir) {
    if (!A || !A.activa) return;
    const e = A.M.tl.e, i = escenaDe(A.t);
    if (dir > 0) { if (i >= e.length - 1) { terminar(); return; } A.t = e[i + 1].a; }
    else A.t = A.t - e[i].a > 700 || i === 0 ? e[i].a : e[i - 1].a;
    recordar(); cuadro();
  }
  // Al terminar (o con ✕ / Esc) el dibujo animado se funde con la vista estática, que queda lista para explorar
  function terminar() {
    if (!A || !A.activa) return;
    cancelAnimationFrame(A.raf);
    const yo = A, escena = yo.escena;
    yo.activa = false; yo.jugando = false; yo.escena = null; memoria = null;
    yo.lado.classList.remove('ya-activa'); yo.B.el.classList.remove('activa');
    if (!escena) return;
    if (yo.quieto) { escena.remove(); return; }
    yo.lado.classList.add('ya-vuelve'); escena.classList.add('sale');
    setTimeout(() => { escena.remove(); yo.lado.classList.remove('ya-vuelve'); }, 520);
    const ver = yo.B.el.querySelector('.ya-ver'); if (ver && yo.B.el.contains(document.activeElement)) ver.focus();
  }
  function recordar() { if (A && A.activa) memoria = { clave: A.clave, t: A.t, jugando: A.jugando }; }

  /* Lo llama pibot.js cada vez que pinta la vista de detalle. `app`: el contenedor de PiBot. `d`: { r (el resultado), ent,
     perfil, lang, cuerdasDe, rgb, lado (LADO), t, fmt, unoEn }. */
  function montar(app, d) {
    if (A) cancelAnimationFrame(A.raf);
    A = null;
    if (!app || !d || !d.r || !d.r.k) return;
    const det = app.querySelector('.yp-det'), claveK = String(d.ent && d.ent.id) + '|' + d.r.k.id;
    if (det && ultimaK !== claveK && !quieto()) det.classList.add('ya-entra');  // transición suave al abrir un resultado
    ultimaK = claveK;
    if (memoria && memoria.clave !== claveK) memoria = null;  // otro khipu: la animación del anterior no se retoma
    const lado = app.querySelector('.yp-lado');
    if (!lado || !d.r.c || !d.r.c.sumas || !Dib.nudos) { memoria = null; return; }
    let M;
    try { M = armar(d); } catch (e) { memoria = null; return; }  // sin datos para animar: la vista estática sigue igual
    A = { app, lado, d, M, clave: claveK, t: 0, jugando: false, activa: false, raf: 0, sel: null };
    escucharTramos(app);
    barra();
    A.P = parear(lado, M);
    revisar();
    if (memoria && memoria.clave === claveK) { iniciar(memoria.t, memoria.jugando); return; }  // tras un repintado
    if (!usado) {
      usado = true;
      const q = new URLSearchParams(location.search), qa = q.get('anim'), qt = q.get('animt');
      if (qa === 'play') iniciar(0, true);
      else if (qt != null && qt !== '' && !isNaN(+qt)) iniciar(+qt, false);
      else if (qa != null && qa !== '' && !isNaN(+qa)) {
        const nE = cl(Math.floor(+qa), 1, 5), f = +qa - Math.floor(+qa) || .5, e = M.tl.e[nE - 1];
        iniciar(e.a + f * (e.b - e.a), false);
      }
    }
  }

  /* En la vista estática, el tramo elegido queda resaltado (fijo) en su columna de «Lado a lado» y en la tira del khipu
     elegido; las otras columnas se apagan un poco. Al pasar el cursor por otro tramo (arriba, abajo o en la tira) se
     enciende también ese, más suave, y al hacer clic se elige. Devuelve { fijar(i) } o null si no hay columnas. */
  function parear(lado, M) {
    const grid = lado.querySelector('.yp-grid'), K = M.K;
    if (!grid || grid.children.length !== 4 * (K + 1)) return null;
    const celdas = Array.from(grid.children), subs = {};
    lado.querySelectorAll('.yp-tramo-cab + .yp-scroll text.cp-blq').forEach(tx => {
      const p = tx.previousElementSibling; if (p && p.classList.contains('cp-sub')) subs[Number(tx.textContent) - 1] = [p, tx];
    });
    let fijo = -1, encima = -1;
    const pintar = () => {
      grid.classList.toggle('ya-hover', fijo >= 0 || encima >= 0);
      celdas.forEach((c, x) => {
        const col = x % (K + 1) - 1;
        c.classList.toggle('ya-sel', col >= 0 && col === fijo);
        c.classList.toggle('ya-par', col >= 0 && col === encima && col !== fijo);
      });
      Object.keys(subs).forEach(b => subs[b].forEach(el => {
        el.classList.toggle('ya-sel', Number(b) === fijo);
        el.classList.toggle('ya-par', Number(b) === encima && Number(b) !== fijo);
      }));
    };
    const marcar = i => { if (i === encima) return; encima = i; pintar(); };
    const colDe = el => { const c = el && el.closest && el.closest('.yp-grid > *'); const x = c ? celdas.indexOf(c) % (K + 1) : 0; return x > 0 ? x - 1 : -1; };
    const libre = () => !lado.classList.contains('ya-activa');
    grid.classList.add('ya-elige');
    grid.addEventListener('mouseover', ev => { if (libre()) marcar(colDe(ev.target)); });
    grid.addEventListener('mouseleave', () => marcar(-1));
    grid.addEventListener('click', ev => { const i = colDe(ev.target); if (i >= 0 && libre()) elegir(i, { suave: true }); });
    const tsvg = lado.querySelector('.yp-tramo-cab + .yp-scroll svg');
    if (tsvg) {
      const tocado = ev => {
        let hit = -1;
        Object.keys(subs).forEach(b => { const r = subs[b][0].getBoundingClientRect(); if (ev.clientX >= r.left - 4 && ev.clientX <= r.right + 4) hit = Number(b); });
        return hit;
      };
      tsvg.addEventListener('mousemove', ev => marcar(tocado(ev)));
      tsvg.addEventListener('mouseleave', () => marcar(-1));
      tsvg.addEventListener('click', ev => { const i = tocado(ev); if (i >= 0 && libre()) elegir(i, { suave: true }); });
      if (Object.keys(subs).length) tsvg.classList.add('ya-elige');
    }
    return { fijar: i => { fijo = i; pintar(); } };
  }

  /* ======================================================================================================
     6. «Revisar un tramo»: el navegador manual, el tramo resaltado en los dos khipus y su lectura
     ====================================================================================================== */
  // El tramo elegido de cada pareja (entrada|khipu), para no perderlo entre repintados: { i: 0…K−1, ysi: «¿Y si…?» abierto }
  const elegidos = new Map();
  let usadoT = false, appEscuchada = null;
  const estadoDe = clave => { if (!elegidos.has(clave)) elegidos.set(clave, { i: null, ysi: false }); return elegidos.get(clave); };
  // Decimales de un valor del catálogo (0, 1 o 2, sin redondear lo que trae la ficha)
  const decDe = v => (v % 1 === 0 ? 0 : Math.abs(v * 10 - Math.round(v * 10)) < 1e-9 ? 1 : 2);

  /* Los botones de pibot.js con [data-accion="tramo"][data-b="N"] (las cuerdas a revisar): eligen el tramo N y llevan la
     vista al navegador. Un solo escuchador en `app` (montar() se llama en cada repintado; `app` es siempre el mismo). Va
     después del de pibot.js: si ese repinta, A ya es el nuevo. */
  function escucharTramos(app) {
    if (appEscuchada === app) return;
    appEscuchada = app;
    app.addEventListener('click', ev => {
      const el = ev.target && ev.target.closest ? ev.target.closest('[data-accion="tramo"]') : null;
      if (!el || !A || A.sel == null) return;
      const b = Number(el.dataset.b);
      if (!(b >= 1 && b <= A.M.K)) return;
      if (A.activa) terminar();
      elegir(b - 1, { suave: true });
      A.lado.scrollIntoView({ behavior: quieto() ? 'auto' : 'smooth', block: 'start' });
    });
  }

  // Arma la lectura (debajo de las columnas de «Lado a lado», antes de la tira) y elige el tramo guardado
  function revisar() {
    const M = A.M, est = estadoDe(A.clave);
    if (!usadoT) {  // direcciones para capturas: &tramo=3 y &ysi=1 (solo la primera vez)
      usadoT = true;
      const q = new URLSearchParams(location.search), qt = Number(q.get('tramo'));
      if (qt >= 1) est.i = qt - 1;
      if (q.get('ysi')) est.ysi = true;
    }
    if (est.i == null) { const f = M.bloques.find(B => B.e !== 'no'); est.i = f ? f.i : 0; }  // el primero que aparece
    const sec = document.createElement('section');
    sec.className = 'ya-lectura';
    sec.setAttribute('aria-label', M.tx.lect);
    sec.innerHTML = '<div class="ya-lee" aria-live="polite"></div><div class="ya-ysi-c"></div><div class="ya-esq"></div>';
    const grid = A.lado.querySelector('.yp-grid');
    if (grid) grid.insertAdjacentElement('afterend', sec); else A.lado.appendChild(sec);
    A.L = { sec, lee: sec.firstElementChild, ysi: sec.children[1], esq: sec.children[2] };
    sec.addEventListener('toggle', ev => { if (ev.target.classList && ev.target.classList.contains('ya-ysi')) est.ysi = ev.target.open; }, true);
    elegir(est.i);
  }

  // Elige el tramo i (0…K−1): el navegador, el resaltado en los dos khipus, la lectura y el esquema
  function elegir(i, op) {
    if (!A || !A.L) return;
    const M = A.M, tx = M.tx;
    i = cl(Math.round(i), 0, M.K - 1);
    A.sel = i; estadoDe(A.clave).i = i;
    const B = A.B;
    texto(B.tr, esc(llenar(tx.tramo_de, { i: i + 1, K: M.K })));
    pon(B.tAnt, 'aria-disabled', String(i === 0)); pon(B.tSig, 'aria-disabled', String(i === M.K - 1));
    if (A.P) A.P.fijar(i);
    marcarTira(i, op && op.suave);
    lectura(i);
    esquema(i);
  }

  // Las cuerdas en palabras: «cuerda 25», «cuerdas 1 y 2», «cuerdas 128 a 124» (números del catálogo, en el sentido de lectura)
  function nombrarCuerdas(cs) {
    const tx = A.M.tx, a = cs.length ? esc(String(cs[0].etiqueta)) : '', b = cs.length ? esc(String(cs[cs.length - 1].etiqueta)) : '';
    return cs.length === 1 ? llenar(tx.c1, { a }) : cs.length === 2 ? llenar(tx.c2, { a, b }) : llenar(tx.cn, { a, b });
  }
  const listaY = xs => (xs.length <= 1 ? String(xs[0] == null ? '' : xs[0]) : xs.slice(0, -1).join(', ') + A.M.tx.y + xs[xs.length - 1]);

  /* La lectura del tramo i. Todas las cifras salen de la evidencia de comparar.js (la misma de «Lado a lado») y de los
     valores de la ficha: el objetivo, la suma registrada (b.suma), las cuerdas sin nudos (b.n_vacios) y su rango (k.rango
     o, sin él, de 0 a U, como en comparar.js). Nada cambia las cifras oficiales: el «?» sigue en el dibujo. */
  function lectura(i) {
    const M = A.M, d = A.d, tx = M.tx, B = M.bloques[i], L = A.L, est = estadoDe(A.clave);
    const num = v => d.fmt(v, decDe(v)), b = x => `<b>${x}</b>`;
    const umbral = (raiz.Comparar && raiz.Comparar.PARAM && raiz.Comparar.PARAM.umbral) || 0.1;
    // tu khipu (o el modelo): las cuerdas de esa suma, que suman el objetivo
    const csE = M.csE.slice(B.desde, B.hasta + 1);
    const nomE = M.modelo ? tx.e_modelo : d.ent && d.ent.id !== 'pegado' && d.ent.codigo ? d.ent.codigo : tx.e_tu;
    const ecE = csE.length === 1 ? b(num(B.obj)) : csE.map(c => (c.valor == null ? '?' : num(c.valor))).join(' + ') + ' = ' + b(num(B.obj));
    const fila = (q, cs, ec) => `<div class="ya-fila"><b class="ya-q">${esc(q)}</b><span class="ya-cs">${cs}</span><span class="ya-ec">${ec}</span></div>`;
    let filas = fila(nomE, nombrarCuerdas(csE), ecE), obs = '', estado;
    // el khipu elegido: sus cuerdas en el sentido de lectura (B.abajo ya viene así), con la suma de la evidencia
    const csK = B.abajo.map(c => M.csK[c.j]);
    if (B.e === 'no' || !csK.length) {
      filas += fila(M.k.codigo, '—', '');
      estado = llenar(tx.est_no, { m: num(umbral * 100) });
    } else {
      const nv = B.b.n_vacios, tot = (csK.length > nv ? num(B.b.suma) : '') + (nv ? (csK.length > nv ? ' + ?' : '?') : '');
      const ecK = csK.length === 1 ? b(tot) : csK.map(c => (c.valor == null ? '?' : num(c.valor))).join(' + ') + ' = ' + b(tot);
      filas += fila(M.k.codigo, nombrarCuerdas(csK), ecK);
      // dónde cambia el grupo, dentro del tramo
      if (!M.k.grupos) obs = tx.gsin;
      else {
        const pares = [];
        for (let j = 1; j < csK.length; j++) if (String(csK[j].grupo) !== String(csK[j - 1].grupo)) pares.push([csK[j - 1].etiqueta, csK[j].etiqueta]);
        const par = p => esc(String(p[0])) + tx.y + esc(String(p[1]));
        obs = !pares.length ? tx.g0 : pares.length === 1 ? llenar(tx.g1, { a: esc(String(pares[0][0])), b: esc(String(pares[0][1])) })
          : pares.length <= 3 ? llenar(tx.gn, { n: pares.length, l: pares.map(par).join('; ') }) : llenar(tx.gmuchos, { n: pares.length });
      }
      const vac = csK.filter(c => c.valor == null).map(c => esc(String(c.etiqueta)));
      if (B.e === 'coincide') estado = llenar(tx.est_coincide, { o: num(B.obj) });
      else if (B.e === 'casi') estado = llenar(tx.est_casi, { s: num(B.b.suma), o: num(B.obj), d: num(Math.abs(B.b.suma - B.obj)) });
      else estado = vac.length === 1 ? llenar(tx.est_podria1, { s: num(B.b.suma), c: vac[0] }) : llenar(tx.est_podrian, { s: num(B.b.suma), n: vac.length, c: listaY(vac) });
    }
    let notas = '';
    if (!M.modelo && d.ent && !d.ent.grupos) notas = `<p class="ya-nota">${tx.sin_grupos_ent}</p>`;
    L.lee.innerHTML = `<div class="ya-filas">${filas}</div>${obs ? `<p class="ya-obs">${obs}</p>` : ''}<p class="ya-est">${estado}</p>${notas}`;
    // «¿Y si…?»: solo en un tramo que aparece con cuerdas sin nudos
    let ysi = '';
    if (B.e !== 'no' && B.b && B.b.n_vacios && csK.length) {
      const sin = B.abajo.filter(c => c.valor == null), uno = sin.length === 1;
      const et = sin.map(c => esc(String(M.csK[c.j].etiqueta)));
      // el rango de cada una, como en comparar.js: k.rango (índice original) o, sin él, de 0 a U
      const rangos = sin.map(c => { const o = M.inv ? M.n - 1 - c.j : c.j, r = M.k.rango && M.k.rango[o]; return r || [0, M.U]; });
      const lo = rangos.reduce((s, r) => s + r[0], 0), hi = rangos.reduce((s, r) => s + r[1], 0);
      const falta = B.obj - B.b.suma;   // lo que falta para el objetivo (como en la escena 3 de la animación)
      const v = { s: b(num(B.b.suma)), o: b(num(B.obj)), x: b(num(falta)), c: uno ? et[0] : listaY(et), a: num(lo), b: num(hi) };
      let txt;
      if (falta <= 0) txt = llenar(uno ? tx.l3mas : tx.l3mas_n, v) + '.';
      else if (falta < lo || falta > hi) txt = llenar(uno ? tx.hfuera1 : tx.hfueran, v);
      else txt = `${llenar(uno ? tx.h1 : tx.hn, v)} <span class="ya-hip">${uno ? tx.hnota1 : tx.hnotan}</span>`;
      ysi = `<details class="ya-ysi"${est.ysi ? ' open' : ''}><summary>${llenar(uno ? tx.ysi1 : tx.ysin, { c: v.c })}</summary><p>${txt}</p></details>`;
    }
    L.ysi.innerHTML = ysi;
  }

  /* El tramo elegido en la tira del khipu elegido (la de debajo de «Lado a lado»): un fondo detrás de sus cuerdas (además
     de su raya y su número más gruesos, en parear) y la tira se corre de lado para que se vea, sin mover la página. */
  function marcarTira(i, suave) {
    const M = A.M, B = M.bloques[i], sc = A.lado.querySelector('.yp-tramo-cab + .yp-scroll'), svg = sc && sc.querySelector('svg');
    if (!svg) return;
    const viejo = svg.querySelector('.ya-marca-t'); if (viejo) viejo.remove();
    if (!B || B.e === 'no' || !B.abajo.length || !M.tramo) return;
    const ls = svg.querySelectorAll('line.cp-borde');
    // la tira es el tramo a0…b0 o, con «Ver el khipu completo», el khipu entero
    const off = ls.length === M.csK.length ? 0 : ls.length === M.tramo.b0 - M.tramo.a0 + 1 ? M.tramo.a0 : null;
    if (off == null) return;
    const la = ls[B.abajo[0].j - off], lb = ls[B.abajo[B.abajo.length - 1].j - off];
    if (!la || !lb) return;
    let paso = Infinity;
    for (let j = 1; j < ls.length; j++) { const dx = ls[j].x1.baseVal.value - ls[j - 1].x1.baseVal.value; if (dx > 0) paso = Math.min(paso, dx); }
    if (!isFinite(paso)) paso = 12;
    const xa = la.x1.baseVal.value - paso / 2, xb = lb.x1.baseVal.value + paso / 2, y2 = Math.max(la.y2.baseVal.value, lb.y2.baseVal.value);
    const r = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    [['class', 'ya-marca-t'], ['x', n2(xa)], ['y', '2'], ['width', n2(xb - xa)], ['height', n2(y2 + 4)], ['rx', '3']].forEach(([a, v]) => r.setAttribute(a, v));
    const base = svg.querySelector('rect.cp-marca');
    svg.insertBefore(r, base ? base.nextSibling : svg.firstChild);
    const rs = sc.getBoundingClientRect(), rr = r.getBoundingClientRect();
    if (rs.width && (rr.left < rs.left + 12 || rr.right > rs.right - 12)) {
      const x = Math.max(0, sc.scrollLeft + (rr.left + rr.width / 2) - (rs.left + rs.width / 2));
      if (sc.scrollTo) sc.scrollTo({ left: x, behavior: suave && !quieto() ? 'smooth' : 'auto' }); else sc.scrollLeft = x;
    }
  }

  /* «Orden de las cuerdas · Grupos dibujados sin escala»: los dos khipus enteros, una línea cada uno (el khipu elegido en
     el mismo sentido de lectura que «Lado a lado»), con un espacio entre grupos y el tramo elegido marcado debajo. */
  function esquema(i) {
    const M = A.M, d = A.d, tx = M.tx, B = M.bloques[i], L = A.L;
    const nomE = M.modelo ? tx.e_modelo : d.ent && d.ent.id !== 'pegado' && d.ent.codigo ? d.ent.codigo : tx.e_tu;
    const linea = (cs, a, z, lado, nombre, sub) => {
      let x = 2; const xs = [];
      cs.forEach((c, j) => { if (j > 0 && String(c.grupo) !== String(cs[j - 1].grupo)) x += 1.8; xs.push(x); x += 1; });
      const W = x + 1, dentro = j => a != null && j >= a && j <= z;
      let s = '', ini = 0;
      for (let j = 1; j <= cs.length; j++) if (j === cs.length || String(cs[j].grupo) !== String(cs[j - 1].grupo)) { s += `<path d="M${n2(xs[ini] - .45)} 3H${n2(xs[j - 1] + .45)}" class="es-pr"/>`; ini = j; }
      cs.forEach((c, j) => { s += `<path d="M${n2(xs[j])} 3.5V${dentro(j) ? 24 : 17}" class="es-c${dentro(j) ? ' sel' : ''}${c.valor == null ? ' vac' : ''}"/>`; });
      // la marca del tramo (fondo y raya en el color de su lado), en HTML para que tenga un ancho mínimo en khipus largos
      const marca = a == null ? '' : (() => {
        const c = 100 * ((xs[a] + xs[z]) / 2) / W, w = 100 * (xs[z] - xs[a] + 1) / W, st = `left:${n2(c)}%;width:${n2(w)}%`;
        return `<i class="es-fondo" style="${st}"></i><i class="es-sub ${lado}" style="${st}"></i>`;
      })();
      const aria = a != null ? llenar(tx.esq_aria, { q: nombre, c: nombrarCuerdas(cs.slice(a, z + 1)), n: cs.length }) : llenar(tx.esq_no, { q: nombre });
      return `<figure class="es-l"><figcaption><b>${esc(nombre)}</b>${sub ? `<span>${esc(sub)}</span>` : ''}</figcaption>
        <div class="es-dib">${marca}<svg viewBox="0 0 ${n2(W)} 27" preserveAspectRatio="none" role="img" aria-label="${esc(aria)}">${s}</svg></div></figure>`;
    };
    const hay = B.e !== 'no' && B.abajo.length;
    const e = linea(M.csE, B.desde, B.hasta, B.lado, nomE, '');
    const k = linea(M.csK, hay ? B.abajo[0].j : null, hay ? B.abajo[B.abajo.length - 1].j : null, B.lado, M.k.codigo, M.inv ? tx.esq_inv : '');
    L.esq.innerHTML = `<p class="es-t"><b>${tx.esq}</b> · ${tx.esq_n}</p>${e}${k}`;
  }

  // Teclas mientras la animación está abierta: espacio, ← →, Esc (antes que las de pibot.js, que cambian de khipu)
  raiz.addEventListener('keydown', ev => {
    if (!A || !A.activa || ev.altKey || ev.ctrlKey || ev.metaKey) return;
    const tag = (ev.target && ev.target.tagName) || '';
    if (/input|textarea|select/i.test(tag)) return;
    const k = ev.key;
    if (k === 'ArrowRight') saltar(1);
    else if (k === 'ArrowLeft') saltar(-1);
    else if (k === 'Escape') terminar();
    else if (k === ' ' || k === 'Spacebar') { if (/button/i.test(tag) && A.B.el.contains(ev.target)) return; alternar(); }
    else return;
    ev.preventDefault(); ev.stopImmediatePropagation();
  }, true);
  // Si cambia el tamaño (o llegan las fuentes), se vuelve a medir la vista estática y se sigue en el mismo t
  let pendiente = 0;
  const remedir = () => { if (!A || !A.activa || pendiente) return; pendiente = requestAnimationFrame(() => { pendiente = 0; if (A && A.activa) { construir(); cuadro(); } }); };
  raiz.addEventListener('resize', remedir);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(remedir);
  raiz.addEventListener('hashchange', () => { if (!/^#\/quipu\//.test(location.hash)) { ultimaK = null; memoria = null; } });

  raiz.PiBotAnim = { montar };
})(typeof window !== 'undefined' ? window : null);
