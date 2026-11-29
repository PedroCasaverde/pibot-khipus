/* PiBot · Red de parecidos (la vista). Usa la red que arma herramientas/red_parecidos.py (demo/datos/datos-red.js:
   posiciones ya calculadas, familias de Louvain y el control; esa red, sin dirección, usa el promedio de los dos
   sentidos) y, al abrirla desde una ficha, los 8 «Khipus parecidos» de esa pieza, calculados en el navegador con las
   mismas funciones de PiBot (perfilEntrada + compararKhipu) y con la pieza como entrada (un solo sentido).

   - En los resultados, el interruptor [Lista | Red] encima de la lista (la Lista sigue por defecto). La Red es un mapa
     SVG: tamaño = cuerdas, color y número = familia, tu khipu con un anillo, los 5 candidatos en un disco claro con su
     número y los externos con borde punteado. Con el ratón, pasar encima enciende a los vecinos y muestra una ficha
     chica, y un clic abre el detalle; con el dedo, tocar muestra la ficha (con su botón para abrir), arrastrar mueve y
     pellizcar acerca. Rueda o botones + y −: zoom. Región, sitio y museo encienden y apagan, nunca colorean. Al lado
     (debajo en el celular), la familia con su composición en números y [Ver la familia], que deja en la lista solo a
     esa familia. En pantallas angostas el mapa va vertical (el dibujo tal cual); en las anchas, girado 90°.
   - [⤢ Pantalla completa]: el mismo mapa ocupa la ventana, con su propio encuadre (el de la lista no cambia). Arriba,
     «‹ Volver» (o Esc) y un buscador de código o alias, con hasta 8 sugerencias: el mapa se acerca al elegido y lo
     centra. Tocar o hacer clic en un khipu lo elige, y su ficha va al lado (debajo en el celular): [Abrir y comparar]
     (o doble clic), [Usar como entrada] (el pivote de pibot.js), «Vecinos: 1 · 2 · 3» (enciende los que quedan a 1, 2
     o 3 saltos por las líneas del mapa) y la lista de los unidos por una línea. Arrastrar un khipu lo mueve, y sus
     vecinos a 1 salto lo siguen con resortes; arrastrar el fondo mueve el mapa.
   - En la ficha de detalle, al pie de «Khipus parecidos», [Ver piezas relacionadas] abre la pantalla completa centrada
     en esa pieza, elegida y con sus vecinos a 1 salto. Ahí sus 8 «Khipus parecidos» (medidos desde la pieza) se ven
     junto a los unidos en el mapa (promedio de los dos sentidos), que no siempre son los mismos. Nada de eso se calcula
     hasta que se abre.

   Colores de las familias: los 8 tonos oscuros de la skill dataviz, validados sobre el fondo de PiBot (#0E151C), uno por
   familia para las 8 más grandes; las demás, en gris («otras»), como pide la skill. En un mapa cualquier par puede
   quedar junto y no todos se distinguen (naranja y rojo, por ejemplo): se reparten para que queden juntos lo menos
   posible, y el número escrito en el mapa nombra a cada familia. Se engancha con una sola llamada al final de pintar()
   en pibot.js (como pibot-anim.js). */
(function (raiz) {
  'use strict';
  // Tonos oscuros de la skill dataviz (orden de la skill) y los pares que no pasan con todos los pares (validate_palette.js)
  const TONOS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'];
  const CHOCAN = [[0, 6], [1, 3], [1, 4], [1, 5], [1, 7], [2, 4], [2, 5], [2, 7], [3, 5], [3, 7], [4, 7], [5, 7]];
  const SIN_FAMILIA = '#81878C';
  const N_LOCAL = 8, UMBRAL_LOCAL = 75, ANGOSTO = 640;
  /* Arrastrar un khipu en la pantalla completa: resortes con freno, sin librerías y solo para sus vecinos a 1 salto.
     FISICA = false lo apaga del todo; FISICA_TACTIL = false, solo en las pantallas táctiles (ahí arrastrar movería el
     mapa, como en la lista). K_LINEA: resorte hacia el khipu arrastrado (largo = la distancia de antes); K_ANCLA:
     resorte hacia donde estaba cada vecino; AMORT: la velocidad que queda en cada paso (el freno). Quietos, los
     vecinos recorren K_LINEA / (K_LINEA + K_ANCLA) = 86 % de lo que se movió el khipu. */
  const FISICA = true, FISICA_TACTIL = true, K_LINEA = 0.05, K_ANCLA = 0.008, AMORT = 0.9;

  /* Reparte los tonos (regla de la skill: nunca más de 8; el resto, «otras», en gris y con su número): las 8 familias
     más grandes reciben los 8 tonos, uno cada una, en el orden que deja menos líneas entre dos familias con un par que
     se confunde (se prueban las 8! = 40 320 formas; con empate, la primera). familias: [{id, n}]; paresDeFamilias: la
     familia de cada punta de cada línea. Devuelve {color: {id: índice de TONOS}, costo}. */
  function colorear(familias, paresDeFamilias) {
    const grandes = familias.slice().sort((a, b) => b.n - a.n || a.id - b.id).slice(0, TONOS.length).map(f => f.id);
    const pos = new Map(grandes.map((id, i) => [id, i])), m = grandes.length;
    const w = Array.from({ length: m }, () => new Array(m).fill(0));
    for (const [f, g] of paresDeFamilias) {
      const a = pos.get(f), b = pos.get(g);
      if (a != null && b != null && a !== b) { w[a][b]++; w[b][a]++; }
    }
    const malo = new Set();
    CHOCAN.forEach(([a, b]) => { malo.add(a * 8 + b); malo.add(b * 8 + a); });
    const p = TONOS.map((_, i) => i), c = new Array(p.length).fill(0);
    let mejor = p.slice(), costoMin = Infinity;
    const medir = () => {
      let s = 0;
      for (let i = 0; i < m; i++) for (let j = i + 1; j < m; j++) if (w[i][j] && malo.has(p[i] * 8 + p[j])) s += w[i][j];
      if (s < costoMin) { costoMin = s; mejor = p.slice(); }
    };
    medir();
    for (let i = 0; i < p.length;) {  // algoritmo de Heap: todas las permutaciones, sin repetir
      if (c[i] < i) { const j = i % 2 ? c[i] : 0; [p[j], p[i]] = [p[i], p[j]]; medir(); c[i]++; i = 0; } else { c[i] = 0; i++; }
    }
    const color = {};
    grandes.forEach((id, i) => { color[id] = mejor[i]; });
    return { color, costo: costoMin };
  }

  // El parecido del par: promedio de los dos sentidos que existen (la misma regla que demo/red_pares.js)
  function parecidoPar(x, y) {
    const v = [x, y].filter(z => z != null && !Number.isNaN(z));
    return v.length ? v.reduce((s, z) => s + z, 0) / v.length : null;
  }
  // El perfil de un khipu como entrada, guardado en `perfiles` (Map id → perfilEntrada) para no repetirlo
  function perfilDe(o, Y, perfiles) {
    if (!perfiles.has(o.id)) perfiles.set(o.id, Y.perfilEntrada(o));
    return perfiles.get(o.id);
  }
  /* Los n primeros desde un khipu, con el khipu como ENTRADA (un solo sentido): el mismo orden y el mismo desempate
     (por p y por código) que «Khipus parecidos» y que el botón «Buscar parecidos a este khipu» de pibot.js
     (parecidosA). Y = núcleo de pibot.js. */
  function vecinosDesde(k, lista, Y, perfiles, n = N_LOCAL) {
    const pk = perfilDe(k, Y, perfiles);
    const porP = (a, b) => (a.k.p ?? 2) - (b.k.p ?? 2) || String(a.k.codigo).localeCompare(String(b.k.codigo));
    return lista.filter(o => o.id !== k.id)
      .map(o => ({ k: o, s: Y.compararKhipu(pk, o).total }))
      .sort((a, b) => (b.s ?? -1) - (a.s ?? -1) || porP(a, b))
      .slice(0, n);
  }
  /* La red local de un khipu: sus N primeros (vecinosDesde, con el mismo número que en «Khipus parecidos») y, entre
     ellos, una línea si el promedio de sus dos sentidos llega a `umbral` (una línea entre dos vecinos no tiene
     dirección). */
  function redLocal(k, lista, Y, perfiles, n = N_LOCAL, umbral = UMBRAL_LOCAL) {
    const vecinos = vecinosDesde(k, lista, Y, perfiles, n), lineas = [];
    for (let i = 0; i < vecinos.length; i++) for (let j = i + 1; j < vecinos.length; j++) {
      const a = vecinos[i].k, b = vecinos[j].k;
      const s = parecidoPar(Y.compararKhipu(perfilDe(a, Y, perfiles), b).total, Y.compararKhipu(perfilDe(b, Y, perfiles), a).total);
      if (s != null && s >= umbral) lineas.push([i, j, s]);
    }
    return { vecinos, lineas };
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = { TONOS, CHOCAN, colorear, parecidoPar, vecinosDesde, redLocal };
  if (!raiz || typeof document === 'undefined') return;

  /* ======================================================================================================
     La vista (solo en el navegador)
     ====================================================================================================== */
  const DR = raiz.DATOS_RED, Dib = raiz.Dibujo;
  const esc = s => (Dib ? Dib.esc(s == null ? '' : s) : String(s == null ? '' : s));
  const Q = new URLSearchParams(location.search);
  const ST = { modo: Q.get('red') ? 'red' : 'lista', fam: Q.get('familia') ? Number(Q.get('familia')) : null, famUrl: !!Q.get('familia'),
    entId: undefined, f: { region: '', sitio: '', museo: '' }, vb: null, vertical: null, ayuda: false, ayudaLey: false, famFiltro: null,
    ordCompleto: null, ordFiltrado: null, perfiles: new Map(), interceptor: false, todos: null, app: null };
  // La pantalla completa: su encuadre (cam), lo elegido, la búsqueda y las posiciones que mueve la física
  const PC = { abierta: false };
  let X = null;  // lo que manda pibot.js en cada pintar(): {E, det, TODOS, cuerdasDe, rgb, irA, pintar, fmt}
  const quieto = () => !!(raiz.matchMedia && raiz.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const tactil = () => !!(raiz.matchMedia && raiz.matchMedia('(pointer: coarse)').matches);

  // Íconos dibujados (no dependen de la fuente): pantalla completa, ver todo (la casa = el encuadre inicial) y red
  const ICONO = {
    completa: '<svg class="yr-ico" viewBox="0 0 16 16" aria-hidden="true"><path d="M9.5 2.5h4v4M13.5 2.5 9 7M6.5 13.5h-4v-4M2.5 13.5 7 9"/></svg>',
    todo: '<svg class="yr-ico" viewBox="0 0 16 16" aria-hidden="true"><path d="M2.5 7.6 8 2.8l5.5 4.8M4.3 6.2v7.3h7.4V6.2"/></svg>',
    red: '<svg class="yr-ico" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 4 3.5 12M8 4l4.5 8M3.5 12h9"/><circle cx="8" cy="4" r="2.3"/><circle cx="3.5" cy="12" r="2.3"/><circle cx="12.5" cy="12" r="2.3"/></svg>'
  };

  const TX = {
    es: {
      lista: 'Lista', red: 'Red', vista: 'Vista',
      region: 'Región', sitio: 'Sitio', museo: 'Museo', todas: 'todas', todos: 'todos', otra: 'otra', sin_dato: 'sin dato',
      mas: 'Acercar', menos: 'Alejar', todo: 'Ver todo',
      lv_t: 'Cómo leer el mapa', lv_fam: 'color y número: familia de khipus parecidos', lv_gris: 'gris: familias chicas',
      lv_cerca: 'cerca: más parecidos', lv_linea: 'línea: se parecen (50 o más)', lv_tam: 'más grande: más cuerdas',
      lv_anillo: 'anillo: tu khipu o el elegido', lv_cand: 'candidato del top 5', lv_ext: 'borde punteado: externo',
      a_ley: 'Cada punto es un khipu: más grande, más cuerdas. El color y el número grande son su familia, un grupo de khipus con muchas líneas entre sí (método de Louvain); de la 9 a la 13 van en gris. Una línea une a cada khipu con sus 5 más parecidos, si el promedio de los dos sentidos llega a 50. El mapa acerca a los khipus unidos por líneas fuertes: cerca quiere decir más parecidos, aunque la distancia es aproximada. El disco claro con un número es un candidato del top 5; el borde punteado, un khipu externo del Khipu Field Guide.',
      familias: 'Familias', familia: 'Familia {n}', elige: 'Toca una familia o su número en el mapa.',
      fam_n: '{n} khipus', fam_reg: '{p} de {r}', fam_sit: '{n} de {s}', fam_con: 'con procedencia: {c} de {n}',
      fam_ext: '{n} externos', fam_ext1: '1 externo', fam_cand: 'candidato {c}', fam_cands: 'candidatos {c}', y: ' y ',
      ver_fam: 'Ver la familia', a_fam: 'Las familias juntan khipus por la forma de sus sumas; el lugar pesa poco (mismo museo: {o} de las líneas frente a {a} por azar).',
      chip: 'Familia {n} · {m} khipus de esta búsqueda', quitar: 'quitar',
      tu: 'tu khipu', par_tu: 'Parecido con tu khipu: {v}', par_modelo: 'Parecido con el modelo: {v}', es_tu: 'Tu khipu',
      fuera: 'No está en esta búsqueda', externo: 'externo', cand: 'candidato {n}', abrir: 'Ver el detalle ▸', cuerdas: 'cuerdas',
      sin_datos: 'Faltan los datos de la red (demo/datos/datos-red.js).',
      completa: 'Pantalla completa', red_t: 'Red de parecidos', volver: 'Volver', volver_a: 'a {c}',
      ph_red: 'Busca un código o un alias', nada: 'Ninguno con ese código o alias.',
      abrir_cmp: 'Abrir y comparar', usar: 'Usar como entrada', ampliar: 'Sumar los {x} externos a la búsqueda',
      vecinos: 'Vecinos', a_salto: 'a 1 salto', a_saltos: 'a {n} saltos o menos',
      n_vec1: '{n} unidos a él', n_vec1_1: '1 unido a él', n_vec: '{n} a {s} saltos o menos',
      pista_t: 'Toca un khipu o búscalo por su código.', pista_m: 'Haz clic en un khipu o búscalo por su código. Doble clic: abrir y comparar.',
      unidos: 'Unidos en el mapa', unidos_ley: 'Cada línea: el parecido promedio de los dos sentidos.',
      ocho: 'Sus 8 khipus parecidos', ocho_ley: 'Medidos desde esta pieza, como en su ficha. — = también unido en el mapa.', en_mapa: 'también unido en el mapa',
      relacionadas: 'Ver piezas relacionadas', rel_ley: 'En la red, cada línea promedia los dos sentidos; esta lista mide desde esta pieza.',
      quitar_sel: 'Quitar la selección', mapa_ay: 'Mapa: flechas para moverlo, + y − para acercar'
    },
    en: {
      lista: 'List', red: 'Network', vista: 'View',
      region: 'Region', sitio: 'Site', museo: 'Museum', todas: 'all', todos: 'all', otra: 'other', sin_dato: 'no data',
      mas: 'Zoom in', menos: 'Zoom out', todo: 'Fit',
      lv_t: 'How to read the map', lv_fam: 'colour and number: family of similar khipus', lv_gris: 'grey: small families',
      lv_cerca: 'close: more similar', lv_linea: 'line: similar (50 or more)', lv_tam: 'bigger: more cords',
      lv_anillo: 'ring: your khipu or the selected one', lv_cand: 'top-5 candidate', lv_ext: 'dotted border: external',
      a_ley: 'Each dot is a khipu: bigger, more cords. The colour and the large number are its family, a group of khipus with many lines among them (Louvain method); 9 to 13 are grey. A line joins each khipu to its 5 most similar, if the average of both directions reaches 50. The map pulls together khipus joined by strong lines: close means more similar, although distance is approximate. The light disc with a number is a top-5 candidate; the dotted border, an external khipu from the Khipu Field Guide.',
      familias: 'Families', familia: 'Family {n}', elige: 'Tap a family or its number on the map.',
      fam_n: '{n} khipus', fam_reg: '{p} from {r}', fam_sit: '{n} from {s}', fam_con: 'with provenance: {c} of {n}',
      fam_ext: '{n} external', fam_ext1: '1 external', fam_cand: 'candidate {c}', fam_cands: 'candidates {c}', y: ' and ',
      ver_fam: 'Show the family', a_fam: 'Families group khipus by the shape of their sums; place weighs little (same museum: {o} of the lines versus {a} by chance).',
      chip: 'Family {n} · {m} khipus in this search', quitar: 'remove',
      tu: 'your khipu', par_tu: 'Similarity with your khipu: {v}', par_modelo: 'Similarity with the model: {v}', es_tu: 'Your khipu',
      fuera: 'Not in this search', externo: 'external', cand: 'candidate {n}', abrir: 'Open ▸', cuerdas: 'cords',
      sin_datos: 'Network data missing (demo/datos/datos-red.js).',
      completa: 'Full screen', red_t: 'Similarity network', volver: 'Back', volver_a: 'to {c}',
      ph_red: 'Find a code or an alias', nada: 'No khipu with that code or alias.',
      abrir_cmp: 'Open and compare', usar: 'Use as input', ampliar: 'Add the {x} external khipus to the search',
      vecinos: 'Neighbours', a_salto: '1 step away', a_saltos: '{n} steps away or fewer',
      n_vec1: '{n} linked to it', n_vec1_1: '1 linked to it', n_vec: '{n} at {s} steps or fewer',
      pista_t: 'Tap a khipu or find it by its code.', pista_m: 'Click a khipu or find it by its code. Double-click: open and compare.',
      unidos: 'Linked on the map', unidos_ley: 'Each line: the average similarity of both directions.',
      ocho: 'Its 8 similar khipus', ocho_ley: 'Measured from this piece, as in its record. — = also linked on the map.', en_mapa: 'also linked on the map',
      relacionadas: 'See related pieces', rel_ley: 'On the network, each line averages both directions; this list measures from this piece.',
      quitar_sel: 'Clear the selection', mapa_ay: 'Map: arrow keys to move it, + and − to zoom'
    }
  };
  const lang = () => (X && X.E && TX[X.E.lang] ? X.E.lang : 'es');
  function t(clave, vars) {
    const s = TX[lang()][clave] ?? clave;
    return String(s).replace(/\{(\w+)\}/g, (m, k) => (vars && vars[k] != null ? vars[k] : m));
  }
  const num = (v, d = 0) => (X && X.fmt ? X.fmt(v, d) : String(Math.round(v)));
  const pct = f => Math.round(100 * f) + (lang() === 'es' ? ' %' : '%');
  const nombreRegion = r => r === 'otra' ? t('otra') : r == null ? t('sin_dato') : r;

  /* ---------- los datos, preparados una vez ---------- */
  let D = null;
  function preparar() {
    if (D || !DR) return D;
    const nodos = DR.nodos, porId = new Map(nodos.map((n, i) => [n.id, i]));
    const aristas = DR.aristas.map(e => [porId.get(e.a), porId.get(e.b), e.s]).filter(e => e[0] != null && e[1] != null);
    const ady = nodos.map(() => []);
    aristas.forEach(([a, b], j) => { ady[a].push(j); ady[b].push(j); });
    const radio = nodos.map(n => 4.5 + 10.5 * Math.sqrt(Math.min(1650, n.n_cuerdas || 1) / 1650));
    const familias = DR.familias.slice().sort((a, b) => a.id - b.id);
    const { color } = colorear(familias, aristas.map(([a, b]) => [nodos[a].familia, nodos[b].familia]));
    const opciones = clave => {
      const c = new Map();
      nodos.forEach(n => { if (n[clave] != null) c.set(n[clave], (c.get(n[clave]) || 0) + 1); });
      return [...c.entries()].sort((a, b) => b[1] - a[1] || String(a[0]).localeCompare(String(b[0])));
    };
    const h = (DR.control && DR.control.homofilia && DR.control.homofilia.museo) || null;
    D = { nodos, porId, aristas, ady, radio, familias, famPorId: new Map(familias.map(f => [f.id, f])), color, geo: {},
      ops: { region: opciones('region'), sitio: opciones('sitio'), museo: opciones('museo') },
      museo: h ? { o: h.observada, a: h.azar_media } : null, nExt: nodos.filter(n => n.externo).length };
    return D;
  }
  const colorFam = f => (D && f != null && D.color[f] != null ? TONOS[D.color[f]] : SIN_FAMILIA);  // 9 a 13 y el suelto: gris
  /* La geometría del mapa: apaisada en pantallas anchas y vertical en las angostas (el celular). El encuadre sale de los
     khipus con líneas: spring_layout deja lejos al khipu suelto, que va a una esquina. Si la forma del dibujo no es la
     de la pantalla, se gira 90° (girar no cambia ninguna distancia). */
  function geometria(vertical) {
    const k = vertical ? 'v' : 'h';
    if (D.geo[k]) return D.geo[k];
    const suelto = D.ady.map(a => !a.length), con = D.nodos.map((n, i) => i).filter(i => !suelto[i]);
    const rango = c => { const v = con.map(i => D.nodos[i][c]); return Math.max(...v) - Math.min(...v); };
    const girar = vertical === (rango('x') >= rango('y'));
    const xs = D.nodos.map(n => 1000 * (girar ? n.y : n.x)), ys = D.nodos.map(n => 1000 * (girar ? n.x : n.y));
    const mx = con.map(i => xs[i]), my = con.map(i => ys[i]);
    const x0 = Math.min(...mx) - 40, y0 = Math.min(...my) - 40, x1 = Math.max(...mx) + 40, y1 = Math.max(...my) + 40;
    let s = 0;
    D.nodos.forEach((n, i) => { if (suelto[i]) { xs[i] = x1 - 24; ys[i] = y1 - 24 - 28 * s++; } });
    const centro = {};
    D.familias.forEach(f => {
      const m = D.nodos.map((n, i) => i).filter(i => D.nodos[i].familia === f.id);
      centro[f.id] = [m.reduce((a, i) => a + xs[i], 0) / m.length, m.reduce((a, i) => a + ys[i], 0) / m.length];
    });
    return (D.geo[k] = { vertical, girar, px: xs, py: ys, centro, vb0: [x0, y0, x1 - x0, y1 - y0] });
  }
  // Los vecinos de un khipu en el mapa (a 1 salto): [otro khipu, índice de su línea]
  const vecinosDe = i => D.ady[i].map(j => [D.aristas[j][0] === i ? D.aristas[j][1] : D.aristas[j][0], j]);
  // A cuántos saltos (por las líneas del mapa) queda cada khipu de i, hasta n; los demás, Infinity
  function saltosDesde(i, n) {
    const d = new Array(D.nodos.length).fill(Infinity);
    d[i] = 0;
    let frente = [i];
    for (let s = 1; s <= n && frente.length; s++) {
      const nuevo = [];
      frente.forEach(u => vecinosDe(u).forEach(([v]) => { if (d[v] === Infinity) { d[v] = s; nuevo.push(v); } }));
      frente = nuevo;
    }
    return d;
  }
  const kDe = i => (ST.todos && i >= 0 ? ST.todos.get(D.nodos[i].id) : null);

  /* ---------- montar: lo llama pibot.js al final de cada pintar() ---------- */
  function montar(app, ctx) {
    X = ctx; ST.app = app;
    const E = ctx.E;
    if (!ST.interceptor) { app.addEventListener('click', interceptar, true); ST.interceptor = true; }
    // Si pibot.js volvió a ordenar (otra búsqueda, otro orden, ampliar), el filtro de familia ya no vale
    if (ST.famFiltro != null && E.ord !== ST.ordFiltrado) { ST.famFiltro = null; ST.ordCompleto = ST.ordFiltrado = null; }
    if (!ST.todos && ctx.TODOS) ST.todos = new Map(ctx.TODOS.map(k => [k.id, k]));
    // Otra entrada: la familia elegida pasa a ser la de tu khipu, si está en la red (la de ?familia= vale la primera vez)
    if (E.ent && E.ent.id !== ST.entId) {
      const d = preparar(), suya = d && d.porId.has(E.ent.id) ? d.nodos[d.porId.get(E.ent.id)].familia : null;
      if (ST.famUrl) ST.famUrl = false; else ST.fam = suya;
      ST.entId = E.ent.id;
    }
    /* La pantalla completa sigue abierta tras un repintado de la misma vista con la misma entrada (por ejemplo, al sumar
       los externos desde su ficha); si cambió la vista o la entrada (otra dirección, «Usar como entrada»), se cierra. */
    if (PC.abierta) {
      const r = ctx.det && E.ord && E.ord[E.actual];
      const misma = E.ent === PC.ent && (PC.origen === 'det' ? !!r && r.k.id === PC.detId : !ctx.det);
      if (!misma) cerrarCompleta(false);
    }
    if (ctx.det) montarDetalle(app);
    else if (E.fase === 'listo' && E.res && E.res.length) montarResultados(app);
    if (PC.abierta) montarCompleta(app);
  }

  /* ---------- en los resultados: el interruptor, la Red y el aviso del filtro de familia ---------- */
  const zoomHtml = () => `<button type="button" data-yr="z" data-v="mas" aria-label="${t('mas')}" title="${t('mas')}">+</button><button type="button" data-yr="z" data-v="menos" aria-label="${t('menos')}" title="${t('menos')}">−</button><button type="button" data-yr="z" data-v="todo" aria-label="${t('todo')}" title="${t('todo')}">${ICONO.todo}</button>`;
  function montarResultados(app) {
    const res = app.querySelector('#resultados');
    if (!res) return;
    /* Lo que la Red esconde: el orden de la lista (si pibot.js lo muestra), la tabla y «Ver más». El interruptor va antes
       del primero de ellos, aunque pibot.js los envuelva en otra caja. */
    const ocultar = [...res.querySelectorAll('.yp-orden, .yp-tabla, .yp-mas')].filter(el => !el.closest('.yr-modo, .yr-red'));
    if (!ocultar.length) return;
    let ancla = ocultar[0];
    while (ancla.parentElement && ancla.parentElement !== res) ancla = ancla.parentElement;
    const sw = document.createElement('div');
    sw.className = 'yp-orden yr-modo';
    sw.setAttribute('role', 'group');
    sw.setAttribute('aria-label', t('vista'));
    sw.innerHTML = ['lista', 'red'].map(v => `<button type="button" data-yr="modo" data-v="${v}" aria-pressed="${ST.modo === v}">${t(v)}</button>`).join('');
    ancla.before(sw);
    sw.addEventListener('click', ev => {
      const b = ev.target.closest('[data-yr="modo"]'); if (!b || ST.modo === b.dataset.v) return;
      ST.modo = b.dataset.v; X.pintar();
    });
    if (ST.modo !== 'red') {
      if (ST.famFiltro != null) sw.after(chipFamilia());
      return;
    }
    ocultar.forEach(el => { el.style.display = 'none'; });  // `hidden` no gana al display de pibot.css
    const cont = document.createElement('div');
    cont.className = 'yr-red';
    if (!preparar()) { cont.innerHTML = `<p class="yp-nota">${t('sin_datos')}</p>`; sw.after(cont); return; }
    const G = geometria(raiz.innerWidth < ANGOSTO);
    if (ST.vertical !== G.vertical) { ST.vb = null; ST.vertical = G.vertical; }  // otra forma: el zoom vuelve a todo
    cont.innerHTML = filtrosHtml() + `<div class="yr-cuerpo"><div class="yr-caja">${mapaHtml(G)}
      <button type="button" class="yp-sec yr-completa" data-yr="completa">${ICONO.completa}<span>${t('completa')}</span></button>
      <span class="yr-zoom">${zoomHtml()}</span>
      <div class="yr-ficha" hidden></div></div><aside class="yp-panel yr-panel">${panelHtml()}</aside></div><div class="yr-ley-caja">${leyendaHtml()}</div>`;
    sw.after(cont);
    engancharMapa(cont, G);
    aplicarFiltros(cont);
    // Solo para las capturas sin ventana (no pueden mover el cursor): ?foco=cand1 enciende a ese khipu como el cursor
    const foco = Q.get('foco'), m = foco && /^cand(\d)$/.exec(foco);
    const i = m ? D.nodos.findIndex(n => n.top5 === Number(m[1])) : foco ? D.porId.get(foco) : -1;
    if (i != null && i >= 0) {
      const el = cont.querySelectorAll('.yr-n')[i], b = el.getBoundingClientRect();
      el.dispatchEvent(new PointerEvent('pointermove', { bubbles: true, pointerType: 'mouse', clientX: b.left + b.width / 2, clientY: b.top + b.height / 2 }));
    }
  }

  function chipFamilia() {
    const p = document.createElement('p');
    p.className = 'yr-chip';
    p.innerHTML = `<i style="background:${colorFam(ST.famFiltro)}"></i>${t('chip', { n: ST.famFiltro, m: num(X.E.ord.length) })} <button type="button" class="yp-link" data-yr="quitar">${t('quitar')}</button>`;
    p.querySelector('button').addEventListener('click', () => { quitarFiltro(); X.pintar(); });
    return p;
  }
  function quitarFiltro() {
    if (ST.famFiltro != null && X.E.ord === ST.ordFiltrado && ST.ordCompleto) X.E.ord = ST.ordCompleto;
    ST.famFiltro = null; ST.ordCompleto = ST.ordFiltrado = null;
  }
  // [Ver la familia]: la lista queda con los khipus de esa familia (la búsqueda y su orden no cambian)
  function verFamilia(f) {
    quitarFiltro();
    const ids = new Set(D.nodos.filter(n => n.familia === f).map(n => n.id));
    const filtrado = X.E.ord.filter(r => ids.has(r.k.id));
    ST.famFiltro = f; ST.ordCompleto = X.E.ord; ST.ordFiltrado = filtrado;
    X.E.ord = filtrado; X.E.filas = 10; ST.modo = 'lista';
    X.pintar();
  }
  // Abrir el detalle de un khipu por su id (si el filtro de familia lo esconde, se quita el filtro)
  function abrirPorId(id) {
    let j = X.E.ord.findIndex(r => r.k.id === id);
    if (j < 0 && ST.famFiltro != null) { quitarFiltro(); j = X.E.ord.findIndex(r => r.k.id === id); }
    if (j >= 0) X.irA(j);
  }
  // ¿Se puede abrir su detalle? Si está en esta búsqueda (con el filtro de familia, abrirPorId lo quita)
  function sePuedeAbrir(k) {
    const E = X.E;
    return !!(k && E.ord && (E.ord.some(o => o.k.id === k.id) || (ST.famFiltro != null && E.porId && E.porId[k.id])));
  }
  // Con el filtro de familia, «Khipus parecidos» puede apuntar a uno fuera de la familia (data-i = −1): se quita el filtro
  function interceptar(ev) {
    if (ST.famFiltro == null || !X) return;
    const el = ev.target.closest('[data-accion="ir"], [data-accion="ir-id"]'); if (!el) return;
    let id = el.dataset.id;
    if (el.dataset.accion === 'ir') {
      if (Number(el.dataset.i) >= 0) return;
      const li = el.closest('li'), p = li && li.querySelector('[data-id]'); id = p && p.dataset.id;
    } else if (X.E.ord.some(r => r.k.id === id)) return;
    if (!id) return;
    ev.preventDefault(); ev.stopPropagation();
    abrirPorId(id);
  }

  /* ---------- el mapa ---------- */
  function filtrosHtml() {
    const sel = clave => `<label>${t(clave)} <select data-yr="f" data-f="${clave}"><option value="">${t(clave === 'region' ? 'todas' : 'todos')}</option>${D.ops[clave].map(([v, n]) =>
      `<option value="${esc(v)}"${ST.f[clave] === v ? ' selected' : ''}>${esc(clave === 'region' ? nombreRegion(v) : v)} (${n})</option>`).join('')}</select></label>`;
    return `<div class="yr-filtros">${sel('region')}${sel('sitio')}${sel('museo')}</div>`;
  }
  // Las líneas y los khipus del mapa (en la lista y en la pantalla completa), en las posiciones px, py
  function baseHtml(px, py) {
    const { nodos, aristas, radio } = D, f = v => v.toFixed(1);
    return '<g class="yr-es">' + aristas.map(([a, b]) => `<line class="yr-e" x1="${f(px[a])}" y1="${f(py[a])}" x2="${f(px[b])}" y2="${f(py[b])}"/>`).join('') + '</g>' +
      '<g class="yr-ns">' + nodos.map((n, i) => `<circle class="yr-n${n.externo ? ' ext' : ''}" data-i="${i}" cx="${f(px[i])}" cy="${f(py[i])}" r="${f(radio[i])}" fill="${colorFam(n.familia)}"/>`).join('') + '</g>';
  }
  function mapaHtml(G) {
    const { nodos, radio } = D, { px, py, vb0 } = G, E = X.E, f = v => v.toFixed(1);
    const vb = ST.vb || vb0;
    let s = baseHtml(px, py);
    const ie = E.ent ? D.porId.get(E.ent.id) : undefined;
    if (ie != null) s += `<circle class="yr-anillo" data-i="${ie}" cx="${f(px[ie])}" cy="${f(py[ie])}" r="${f(radio[ie] + 6)}"/><text class="yr-tu" data-i="${ie}" x="${f(px[ie])}" y="${f(py[ie] - radio[ie] - 11)}" text-anchor="middle">${t('tu')}</text>`;
    // Los candidatos: un disco claro con su número, al lado del khipu (los números sueltos y grandes son las familias)
    nodos.forEach((n, i) => {
      if (n.top5 == null) return;
      const bx = px[i] + radio[i] + 7, by = py[i] - radio[i] - 5;
      s += `<g class="yr-num" data-i="${i}"><circle cx="${f(bx)}" cy="${f(by)}" r="9"/><text x="${f(bx)}" y="${f(by)}" text-anchor="middle" dominant-baseline="central">${n.top5}</text></g>`;
    });
    D.familias.forEach(fa => { const [cx, cy] = G.centro[fa.id]; s += `<text class="yr-fl" data-f="${fa.id}" x="${f(cx)}" y="${f(cy)}" text-anchor="middle" dominant-baseline="central">${fa.id}</text>`; });
    return `<svg class="yr-mapa" viewBox="${vb.map(f).join(' ')}" style="aspect-ratio:${f(vb0[2])} / ${f(vb0[3])}" role="img" aria-label="${esc(t('red'))}">${s}</svg>`;
  }
  /* La leyenda dibujada: cada símbolo como se ve en el mapa y unas pocas palabras. Va debajo del mapa en la lista y, en la
     pantalla completa, encima del mapa y siempre a la vista, también con un khipu elegido (antes se iba al elegir uno y
     no decía qué es estar cerca ni qué es el gris). La explicación larga sigue en su «?». */
  const LV = ['lv_fam', 'lv_gris', 'lv_cerca', 'lv_linea', 'lv_tam', 'lv_anillo', 'lv_cand', 'lv_ext'];
  function simbolo(k) {
    const sv = (w, s) => `<svg class="yr-lv-s" viewBox="0 0 ${w} 18" width="${w}" height="18" aria-hidden="true">${s}</svg>`;
    const p = (x, r, c, mas = '') => `<circle cx="${x}" cy="9" r="${r}" fill="${c}"${mas}/>`;
    const g = SIN_FAMILIA;
    switch (k) {
      case 'lv_fam': return sv(44, [0, 1, 2, 4].map((c, j) => p(5 + j * 11, 4.5, TONOS[c])).join(''));
      case 'lv_gris': return sv(44, p(5, 4.5, g) + p(16, 4.5, g));
      case 'lv_cerca': return sv(44, p(5, 4.5, TONOS[0]) + p(15, 4.5, TONOS[0]) + p(38, 4.5, TONOS[1], ' opacity=".45"'));
      case 'lv_linea': return sv(44, '<line x1="5" y1="9" x2="38" y2="9" stroke="currentColor" stroke-width="1.5"/>' + p(5, 4, g) + p(38, 4, g));
      case 'lv_tam': return sv(44, p(5, 2.5, g) + p(22, 7.5, g));
      case 'lv_anillo': return sv(44, p(9, 4.5, g) + '<circle cx="9" cy="9" r="7.8" fill="none" stroke="currentColor" stroke-width="1.6"/>');
      case 'lv_cand': return sv(44, '<circle cx="9" cy="9" r="7.5" fill="currentColor"/><text class="yr-lv-n" x="9" y="9.5" text-anchor="middle" dominant-baseline="central">1</text>');
      case 'lv_ext': return sv(44, p(9, 6, g, ' stroke="currentColor" stroke-width="1.3" stroke-dasharray="2.2 1.8"'));
      default: return '';
    }
  }
  const leyendaItems = () => LV.map(k => `<span class="yr-lv-i">${simbolo(k)}<span>${t(k)}</span></span>`).join('');
  function leyendaHtml() {
    return `<div class="yr-ley yr-lv">${leyendaItems()}<button type="button" class="yp-q" data-yr="ayuda-ley" aria-expanded="${ST.ayudaLey}" aria-label="?">?</button></div>` +
      (ST.ayudaLey ? `<p class="yp-ayuda">${t('a_ley')}</p>` : '');
  }
  /* Qué khipus quedan encendidos (color pleno): los de la familia elegida y los que pasan región, sitio y museo; el
     resto queda atenuado, sin desaparecer. `sel` en el mapa: hay algo elegido (el cursor ya no apaga lo elegido). */
  function aplicarFiltros(cont) {
    const svg = cont.querySelector('.yr-mapa'), ns = svg.querySelectorAll('.yr-n'), es = svg.querySelectorAll('.yr-e');
    const pasa = D.nodos.map(n => (ST.fam == null || n.familia === ST.fam) && ['region', 'sitio', 'museo'].every(c => !ST.f[c] || n[c] === ST.f[c]));
    svg.classList.toggle('sel', ST.fam != null || ['region', 'sitio', 'museo'].some(c => ST.f[c]));
    ns.forEach((el, i) => el.classList.toggle('tenue', !pasa[i]));
    es.forEach((el, j) => {
      const [a, b] = D.aristas[j];
      el.classList.toggle('tenue', !(pasa[a] && pasa[b]));
      el.classList.toggle('fam', ST.fam != null && pasa[a] && pasa[b]);
    });
    svg.querySelectorAll('.yr-fl').forEach(el => el.classList.toggle('tenue', ST.fam != null && Number(el.dataset.f) !== ST.fam));
    svg.querySelectorAll('.yr-num, .yr-tu, .yr-anillo').forEach(el => el.classList.toggle('tenue', !pasa[Number(el.dataset.i)]));
  }
  function panelHtml() {
    const chips = D.familias.map(fa => `<button type="button" data-yr="fam" data-f="${fa.id}" aria-pressed="${ST.fam === fa.id}"><i style="background:${colorFam(fa.id)}"></i>${fa.id}<small>${fa.n}</small></button>`).join('');
    const ayuda = D.museo ? `<button type="button" class="yp-q" data-yr="ayuda" aria-expanded="${ST.ayuda}" aria-label="?">?</button>` : '';
    const txt = ST.ayuda && D.museo ? `<p class="yp-ayuda">${t('a_fam', { o: pct(D.museo.o), a: pct(D.museo.a) })}</p>` : '';
    return `<h3>${t('familias')} ${ayuda}</h3>${txt}<div class="yr-fams">${chips}</div>${fichaFamilia(ST.fam)}`;
  }
  function fichaFamilia(id) {
    const fa = id != null && D.famPorId.get(id);
    if (!fa) return `<p class="yp-nota">${t('elige')}</p>`;
    const partes = [t('fam_n', { n: num(fa.n) })];
    if (fa.region_top) partes.push(t('fam_reg', { p: pct(fa.region_frac), r: esc(nombreRegion(fa.region_top)) }));
    if (fa.sitio_top) partes.push(t('fam_sit', { n: num(Math.round(fa.sitio_frac * fa.n_con_sitio)), s: esc(fa.sitio_top) }));
    const extra = [t('fam_con', { c: num(fa.n_con_region), n: num(fa.n) })];
    if (fa.externos) extra.push(fa.externos === 1 ? t('fam_ext1') : t('fam_ext', { n: num(fa.externos) }));
    if (fa.top5 && fa.top5.length) extra.push(t(fa.top5.length === 1 ? 'fam_cand' : 'fam_cands', { c: fa.top5.join(t('y')) }));
    return `<div class="yr-fam"><p class="yr-fam-t"><i style="background:${colorFam(fa.id)}"></i>${t('familia', { n: fa.id })}</p>
      <p class="yr-fam-n">${partes.join(' · ')}</p><p class="yp-nota">${extra.join(' · ')}</p>
      <button type="button" class="yp-sec" data-yr="ver-fam" data-f="${fa.id}">${t('ver_fam')}</button></div>`;
  }

  /* Ratón, dedo y lápiz con los mismos eventos de puntero: ratón encima = encender y ficha; clic = abrir el detalle.
     Tocar (dedo o lápiz) = encender y ficha con su botón para abrir (tocar otra vez el mismo khipu también abre);
     arrastrar = mover; dos dedos = pellizcar para acercar o alejar. El puntero se captura solo cuando empieza un
     arrastre, para que un clic o un toque sigan llegando al khipu. */
  function engancharMapa(cont, G) {
    const svg = cont.querySelector('.yr-mapa'), caja = cont.querySelector('.yr-caja'), ficha = cont.querySelector('.yr-ficha');
    const ns = svg.querySelectorAll('.yr-n'), es = svg.querySelectorAll('.yr-e');
    const vb = () => svg.viewBox.baseVal;
    const ponerVb = (x, y, w, h) => {
      const [x0, y0, w0, h0] = G.vb0;
      w = Math.max(w0 / 12, Math.min(w0, w)); h = w * h0 / w0;
      x = Math.max(x0 - w * 0.2, Math.min(x0 + w0 - w * 0.8, x)); y = Math.max(y0 - h * 0.2, Math.min(y0 + h0 - h * 0.8, y));
      svg.setAttribute('viewBox', `${x} ${y} ${w} ${h}`); ST.vb = [x, y, w, h];
    };
    const zoom = (factor, fx = 0.5, fy = 0.5) => { const v = vb(); const w = v.width * factor, h = v.height * factor; ponerVb(v.x + (v.width - w) * fx, v.y + (v.height - h) * fy, w, h); };
    let foco = -1;
    const apagar = () => { if (foco < 0) return; svg.classList.remove('foco'); svg.querySelectorAll('.on').forEach(el => el.classList.remove('on')); ficha.hidden = true; foco = -1; };
    const moverFicha = ev => {
      const r = caja.getBoundingClientRect(), w = ficha.offsetWidth, h = ficha.offsetHeight;
      let x = ev.clientX - r.left + 16, y = ev.clientY - r.top + 16;
      if (x + w > r.width - 6) x = ev.clientX - r.left - w - 16;
      if (y + h > r.height - 6) y = Math.max(6, r.height - h - 6);
      ficha.style.left = Math.max(6, Math.min(r.width - w - 6, x)) + 'px'; ficha.style.top = Math.max(6, y) + 'px';
    };
    const encender = (i, ev, tactil) => {
      if (foco === i && !tactil) { moverFicha(ev); return; }
      apagar(); foco = i; svg.classList.add('foco'); ns[i].classList.add('on');
      D.ady[i].forEach(j => { es[j].classList.add('on'); const [a, b] = D.aristas[j]; ns[a === i ? b : a].classList.add('on'); });
      ficha.innerHTML = fichaKhipu(i, tactil); ficha.classList.toggle('tactil', !!tactil); ficha.hidden = false; moverFicha(ev);
    };
    const punteros = new Map();
    let arrastre = null, pinza = null, movio = false, tipo = 'mouse';
    svg.addEventListener('pointerdown', ev => {
      tipo = ev.pointerType || 'mouse';
      if (tipo === 'mouse' && ev.button !== 0) return;
      punteros.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
      if (punteros.size === 2) {  // dos dedos: pellizco
        const [a, b] = [...punteros.values()], r = svg.getBoundingClientRect(), v = vb();
        pinza = { d: Math.hypot(a.x - b.x, a.y - b.y) || 1, v: [v.x, v.y, v.width, v.height],
          fx: ((a.x + b.x) / 2 - r.left) / r.width, fy: ((a.y + b.y) / 2 - r.top) / r.height };
        arrastre = null; movio = true; apagar();
        return;
      }
      arrastre = { x: ev.clientX, y: ev.clientY, v: [vb().x, vb().y] }; movio = false;
    });
    svg.addEventListener('pointermove', ev => {
      if (punteros.has(ev.pointerId)) punteros.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
      if (pinza && punteros.size >= 2) {
        const [a, b] = [...punteros.values()], d = Math.hypot(a.x - b.x, a.y - b.y) || 1;
        const w = pinza.v[2] * pinza.d / d, h = w * pinza.v[3] / pinza.v[2];
        ponerVb(pinza.v[0] + (pinza.v[2] - w) * pinza.fx, pinza.v[1] + (pinza.v[3] - h) * pinza.fy, w, h);
        return;
      }
      if (arrastre) {
        const dx = ev.clientX - arrastre.x, dy = ev.clientY - arrastre.y;
        if (!movio && Math.hypot(dx, dy) < 6) return;
        if (!movio) { movio = true; apagar(); svg.classList.add('mueve'); try { svg.setPointerCapture(ev.pointerId); } catch (e) { /* sin captura */ } }
        const r = svg.getBoundingClientRect(), v = vb();
        ponerVb(arrastre.v[0] - dx * v.width / r.width, arrastre.v[1] - dy * v.height / r.height, v.width, v.height);
        return;
      }
      if ((ev.pointerType || 'mouse') !== 'mouse') return;  // sin cursor no hay «pasar encima»
      const el = ev.target.closest('.yr-n');
      if (el) encender(Number(el.dataset.i), ev, false); else apagar();
    });
    const soltar = ev => {
      punteros.delete(ev.pointerId);
      if (punteros.size < 2) pinza = null;
      if (!punteros.size) { arrastre = null; svg.classList.remove('mueve'); }
    };
    svg.addEventListener('pointerup', soltar);
    svg.addEventListener('pointercancel', soltar);
    svg.addEventListener('pointerleave', ev => { if ((ev.pointerType || 'mouse') === 'mouse' && !arrastre) apagar(); });
    svg.addEventListener('click', ev => {
      if (movio) { movio = false; return; }
      const n = ev.target.closest('.yr-n'), fl = ev.target.closest('.yr-fl');
      const tactil = tipo !== 'mouse';
      if (n) {
        const i = Number(n.dataset.i);
        if (tactil && foco !== i) encender(i, ev, true); else abrirPorId(D.nodos[i].id);
      } else if (fl) elegirFamilia(cont, Number(fl.dataset.f));
      else if (tactil) apagar();
    });
    ficha.addEventListener('click', ev => { const b = ev.target.closest('[data-abrir]'); if (b) abrirPorId(b.dataset.abrir); });
    svg.addEventListener('wheel', ev => {
      ev.preventDefault();
      const r = svg.getBoundingClientRect();
      zoom(Math.exp(Math.max(-1, Math.min(1, ev.deltaY / 300))), (ev.clientX - r.left) / r.width, (ev.clientY - r.top) / r.height);
    }, { passive: false });
    cont.addEventListener('click', ev => {
      const b = ev.target.closest('[data-yr]'); if (!b) return;
      const a = b.dataset.yr;
      if (a === 'z') { if (b.dataset.v === 'todo') { ST.vb = null; svg.setAttribute('viewBox', G.vb0.join(' ')); } else zoom(b.dataset.v === 'mas' ? 0.7 : 1 / 0.7); }
      else if (a === 'completa') abrirCompleta('res', null);
      else if (a === 'fam') elegirFamilia(cont, Number(b.dataset.f));
      else if (a === 'ver-fam') verFamilia(Number(b.dataset.f));
      else if (a === 'ayuda') { ST.ayuda = !ST.ayuda; cont.querySelector('.yr-panel').innerHTML = panelHtml(); }
      else if (a === 'ayuda-ley') { ST.ayudaLey = !ST.ayudaLey; cont.querySelector('.yr-ley-caja').innerHTML = leyendaHtml(); }
    });
    cont.addEventListener('change', ev => {
      const s = ev.target.closest('select[data-yr="f"]'); if (!s) return;
      ST.f[s.dataset.f] = s.value; aplicarFiltros(cont);
    });
  }
  function elegirFamilia(cont, f) {
    ST.fam = ST.fam === f ? null : f;
    cont.querySelector('.yr-panel').innerHTML = panelHtml();
    aplicarFiltros(cont);
  }

  // El parecido de un khipu con la entrada actual, en palabras («Parecido con el modelo: 86», «Tu khipu»…)
  function parecidoTxt(k) {
    const E = X.E, r = E.porId && E.porId[k.id];
    if (E.ent && E.ent.id === k.id) return t('es_tu');
    if (r && r.c.total != null) return t(E.perfil && E.perfil.modelo ? 'par_modelo' : 'par_tu', { v: `<b>${num(r.c.total)}</b>` });
    return t('fuera');
  }
  const etiquetasK = n => [n.top5 != null ? `<span class="yp-tag top">${t('cand', { n: n.top5 })}</span>` : '', n.externo ? `<span class="yp-tag">${t('externo')}</span>` : ''].join('');
  // La ficha chica: código, museo, procedencia, mini khipu y el parecido con tu khipu (al tocar, con su botón para abrir)
  function fichaKhipu(i, tactil) {
    const n = D.nodos[i], k = ST.todos && ST.todos.get(n.id);
    if (!k) return '';
    const abre = sePuedeAbrir(k);
    return `<p class="yr-f-c"><b>${esc(k.codigo)}</b>${k.alias ? ' · ' + esc(k.alias) : ''}${etiquetasK(n)}</p>
      <p class="yr-f-m">${esc((k.museo || '—').split(',')[0])}</p><p class="yr-f-m">${esc(k.procedencia || '—')}</p>
      <span class="yr-mini">${miniKhipu(k)}</span>
      <p class="yr-f-p">${parecidoTxt(k)}</p><p class="yr-f-m"><i style="background:${colorFam(n.familia)}"></i>${n.familia != null ? t('familia', { n: n.familia }) : '—'} · ${num(k.valores.length)} ${t('cuerdas')}</p>
      ${tactil && abre ? `<button type="button" class="yp-sec yr-abrir" data-abrir="${esc(k.id)}">${t('abrir')}</button>` : ''}`;
  }
  // El mini khipu (como la tira del detalle): hasta 48 cuerdas, con un punto por cada posición decimal con nudos
  function miniKhipu(k) {
    const cs = X.cuerdasDe(k), m = Math.min(cs.length, 48), W = 210, H = 40, top = 5, L = 24;
    if (!m) return '';
    let cambios = 0; for (let i = 1; i < m; i++) if (cs[i].grupo !== cs[i - 1].grupo) cambios++;
    const paso = Math.min(7, (W - 8) / (m + 0.8 * cambios)), xs = [];
    let x = 4 + paso / 2;
    for (let i = 0; i < m; i++) { if (i > 0 && cs[i].grupo !== cs[i - 1].grupo) x += paso * 0.8; xs.push(x); x += paso; }
    const f = v => v.toFixed(1);
    let s = `<path d="M${f(xs[0] - paso / 2)} ${top}H${f(xs[m - 1] + paso / 2)}" class="mn-principal"/>`;
    for (let i = 0; i < m; i++) {
      const c = cs[i], col = Dib.colorDe(c, X.rgb || {}, 'real');
      s += `<line x1="${f(xs[i])}" y1="${top + 1}" x2="${f(xs[i])}" y2="${top + L}" class="mn-borde"/><line x1="${f(xs[i])}" y1="${top + 1}" x2="${f(xs[i])}" y2="${top + L}" stroke="${col.a}" class="mn-cuerda"${c.valor == null ? ' stroke-dasharray="2 2"' : ''}/>`;
      if (c.valor != null) [[100, .3], [10, .58], [1, .86]].forEach(([d, y]) => {
        if (Math.floor(c.valor / d) % 10 || (d === 100 && c.valor >= 1000)) s += `<circle cx="${f(xs[i])}" cy="${f(top + y * L)}" r="1.3" fill="${col.a}" class="mn-nudo"/>`;
      });
    }
    return `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true">${s}</svg>`;
  }

  /* ---------- en el detalle: una sola entrada a la red, al pie de «Khipus parecidos» ---------- */
  function montarDetalle(app) {
    const E = X.E, r = E.ord && E.ord[E.actual], aside = app.querySelector('.yp-parec');
    if (!r || !aside || !preparar() || !D.porId.has(r.k.id)) return;
    const div = document.createElement('div');
    div.className = 'yr-rel';
    div.innerHTML = `<button type="button" class="yp-sec yr-rel-b" data-yr="relacionadas">${ICONO.red}<span>${t('relacionadas')}</span></button><p class="yp-nota">${t('rel_ley')}</p>`;
    aside.append(div);
    div.querySelector('button').addEventListener('click', () => abrirCompleta('det', r.k.id));
  }

  /* ======================================================================================================
     La pantalla completa
     ====================================================================================================== */
  /* Abrir: desde la Red de los resultados (origen 'res', sin nada elegido) o desde una ficha de detalle (origen 'det',
     con esa pieza elegida, sus vecinos a 1 salto y sus 8 «Khipus parecidos», que se calculan recién aquí). Se guarda
     el desplazamiento de la página y quién la abrió, para devolverlos al cerrar. */
  function abrirCompleta(origen, id) {
    if (!preparar() || !X || !ST.app) return;
    const i = id != null && D.porId.has(id) ? D.porId.get(id) : -1;
    Object.assign(PC, { abierta: true, origen, ent: X.E.ent, detId: origen === 'det' ? id : null, scroll: raiz.scrollY || 0,
      abridor: origen === 'det' ? '[data-yr="relacionadas"]' : '[data-yr="completa"]', sel: i, saltos: 1,
      texto: '', lista: [], act: -1, G: null, pos: null, cam: null, centrar: i >= 0, hover: -1, ocho: null, nuevo: true, vuelo: 0 });
    const k = i >= 0 && ST.todos && ST.todos.get(id);
    if (origen === 'det' && k && raiz.PiBot && X.E.lista) PC.ocho = vecinosDesde(k, X.E.lista, raiz.PiBot, ST.perfiles);
    montarCompleta(ST.app);
  }
  /* Cerrar. volver = true («‹ Volver» o Esc): se quita, y vuelven el desplazamiento de la página y el foco. Con false
     (abrir un detalle, «Usar como entrada» u otra dirección), la quita el repintado de pibot.js: así su manejador de
     clics todavía encuentra el botón dentro de #app. Si el repintado no llega, se quita sola. */
  function cerrarCompleta(volver) {
    if (!PC.abierta) return;
    PC.abierta = false;
    pararFisica(); pararVuelo(); clearTimeout(PC.vueloPend);
    if (PC.rafCam) { cancelAnimationFrame(PC.rafCam); PC.rafCam = 0; }
    if (PC.ro) { PC.ro.disconnect(); PC.ro = null; }
    document.documentElement.classList.remove('yr-pc-on');
    inerte(false);
    const el = PC.el;
    if (volver) {
      if (el) el.remove();
      raiz.scrollTo(0, PC.scroll);
      const b = ST.app && ST.app.querySelector(PC.abridor);
      if (b) b.focus({ preventScroll: true });
    } else if (el) setTimeout(() => { if (!PC.abierta && el.isConnected) el.remove(); }, 800);
  }
  // Lo de debajo no se puede tocar ni recorrer con el teclado mientras está abierta (y se devuelve tal cual al cerrar)
  function inerte(si) {
    if (si) {
      const app = ST.app, pie = document.getElementById('pibot-pie');
      PC.inertes = [...(app ? app.children : []), pie].filter(el => el && el !== PC.el && !el.hasAttribute('inert'));
      PC.inertes.forEach(el => el.setAttribute('inert', ''));
    } else { (PC.inertes || []).forEach(el => el.removeAttribute('inert')); PC.inertes = []; }
  }

  // La pantalla completa en el DOM (al abrirla y tras cada repintado de pibot.js mientras sigue abierta)
  function montarCompleta(app) {
    const previo = app.querySelector(':scope > .yr-pc');
    if (previo) previo.remove();
    if (PC.ro) { PC.ro.disconnect(); PC.ro = null; }
    inerte(false);
    const nuevo = PC.nuevo, kd = PC.detId && ST.todos && ST.todos.get(PC.detId);
    const ov = document.createElement('div');
    ov.className = 'yr-pc' + (nuevo && !quieto() ? ' entra' : '');
    ov.setAttribute('role', 'dialog');
    ov.setAttribute('aria-modal', 'true');
    ov.setAttribute('aria-label', t('red_t'));
    ov.innerHTML = `<div class="yr-pc-barra">
        <button type="button" class="yp-sec yr-pc-volver" data-yr="cerrar">‹ ${t('volver')}${kd ? `<span class="yr-pc-a"> ${esc(t('volver_a', { c: kd.codigo }))}</span>` : ''}</button>
        <div class="yr-pc-busca" role="search"><input type="search" class="yr-pc-q" role="combobox" aria-expanded="false" aria-controls="yr-pc-sug"
          aria-autocomplete="list" autocomplete="off" spellcheck="false" placeholder="${esc(t('ph_red'))}" aria-label="${esc(t('ph_red'))}" value="${esc(PC.texto)}">
          <ul class="yr-pc-sug" id="yr-pc-sug" role="listbox" hidden></ul></div></div>
      <div class="yr-pc-cuerpo"><div class="yr-pc-caja" tabindex="0" aria-label="${esc(t('mapa_ay'))}"><span class="yr-zoom">${zoomHtml()}</span><div class="yr-pc-et" hidden></div>
        <details class="yr-pc-lv"${(PC.lvAbierta == null ? raiz.innerWidth >= 700 : PC.lvAbierta) ? ' open' : ''}><summary>${t('lv_t')}</summary><div class="yr-lv">${leyendaItems()}</div></details></div>
        <aside class="yr-pc-ficha" tabindex="-1" aria-live="polite"></aside></div>`;
    app.append(ov);
    Object.assign(PC, { el: ov, nuevo: false, caja: ov.querySelector('.yr-pc-caja'), ficha: ov.querySelector('.yr-pc-ficha'),
      input: ov.querySelector('.yr-pc-q'), sug: ov.querySelector('.yr-pc-sug'), et: ov.querySelector('.yr-pc-et'), hover: -1 });
    const lv = ov.querySelector('.yr-pc-lv');  // abierta o cerrada, se mantiene en los repintados
    lv.addEventListener('toggle', () => { PC.lvAbierta = lv.open; });
    document.documentElement.classList.add('yr-pc-on');
    inerte(true);
    pintarFicha();  // primero la ficha: en el celular su alto decide el del mapa
    construirMapa();
    engancharCompleta(ov);
    if ('ResizeObserver' in raiz) { PC.ro = new ResizeObserver(alCambiarTamano); PC.ro.observe(PC.caja); }
    // El foco entra: al buscador con teclado y ratón; a la ficha con el dedo (para no abrir el teclado del celular)
    if (nuevo) (tactil() ? PC.ficha : PC.input).focus({ preventScroll: true });
    else if (!ov.contains(document.activeElement)) PC.ficha.focus({ preventScroll: true });
  }
  // El mapa de la pantalla completa: vertical si la ventana es más alta que ancha (celular de pie); si no, apaisado
  const verticalPc = () => raiz.innerHeight > raiz.innerWidth && raiz.innerWidth < 900;
  function construirMapa() {
    const G = geometria(verticalPc());
    if (PC.G !== G) { pararFisica(); PC.G = G; PC.pos = { x: G.px.slice(), y: G.py.slice() }; PC.cam = null; }
    const viejo = PC.caja.querySelector('.yr-mapa');
    if (viejo) viejo.remove();
    PC.caja.insertAdjacentHTML('afterbegin', `<svg class="yr-mapa" role="img" aria-label="${esc(t('red_t'))}">${baseHtml(PC.pos.x, PC.pos.y)}<g class="yr-deco"></g></svg>`);
    PC.svg = PC.caja.querySelector('.yr-mapa');
    PC.ns = PC.svg.querySelectorAll('.yr-n'); PC.es = PC.svg.querySelectorAll('.yr-e');
    PC.fr = 1;  // los radios recién dibujados son los del mapa entero
    medir();
    if (!PC.cam) PC.cam = PC.centrar && PC.sel >= 0 ? camSobre(PC.sel) : camTodo();
    PC.centrar = false;
    resaltar();
    aplicarCam();
  }
  /* El tamaño de la caja del mapa en píxeles de diseño (sin transformaciones; el SVG la llena entera) y dónde está en la
     ventana: la pantalla completa está fija, así que solo cambia cuando cambia de tamaño (lo avisa el ResizeObserver). */
  function medir() { PC.W = PC.caja.clientWidth || 1; PC.H = PC.caja.clientHeight || 1; PC.rect = PC.caja.getBoundingClientRect(); }
  /* Si la caja cambió de tamaño, el encuadre la sigue: a lo ancho queda quieto el centro; a lo alto, el borde de arriba
     (en el celular la ficha crece desde abajo y tapa, sin que el mapa salte). */
  function remedir() {
    const w = PC.W, h = PC.H;
    medir();
    if (w === PC.W && h === PC.H) return;
    if (PC.cam) PC.cam.cy += (PC.H - h) / 2 * PC.cam.u;
    aplicarCam();
  }
  function alCambiarTamano() {
    if (!PC.abierta || !PC.svg) return;
    if (verticalPc() !== PC.G.vertical) { PC.centrar = PC.sel >= 0; construirMapa(); return; }  // giró la pantalla
    remedir();
  }

  /* El encuadre: centro (cx, cy) en unidades del dibujo y u = unidades por píxel. El viewBox tiene siempre la forma de
     la caja, así que un píxel del puntero vale u unidades en los dos ejes. */
  const uTodo = () => Math.max(PC.G.vb0[2] / PC.W, PC.G.vb0[3] / PC.H) * 1.02;
  function camTodo() { const [x0, y0, w0, h0] = PC.G.vb0; return { cx: x0 + w0 / 2, cy: y0 + h0 / 2, u: uTodo() }; }
  /* El radio de cada khipu en el dibujo: al acercarse, los khipus crecen como la raíz del zoom (4 veces más cerca = el
     doble de grandes), para que los grandes no tapen a sus vecinos ni a los códigos. */
  const rad = i => D.radio[i] * (PC.fr || 1);
  // Acercarse a un khipu: centrado, con sus vecinos a 1 salto en el 80 % de la caja (entre 1,3 y 6 veces más cerca)
  function camSobre(i) {
    const { x, y } = PC.pos;
    let ex = D.radio[i], ey = D.radio[i];
    vecinosDe(i).forEach(([o]) => { ex = Math.max(ex, Math.abs(x[o] - x[i]) + D.radio[o]); ey = Math.max(ey, Math.abs(y[o] - y[i]) + D.radio[o]); });
    const u0 = uTodo();
    return { cx: x[i], cy: y[i], u: Math.min(u0 / 1.3, Math.max(u0 / 6, 2 * ex / (0.8 * PC.W), 2 * ey / (0.8 * PC.H))) };
  }
  // El encuadre para «Vecinos: n»: con 1, el de camSobre; con 2 o 3, todos los encendidos en el 90 % de la caja
  function camVecindario(i, n) {
    if (n <= 1) return camSobre(i);
    const d = saltosDesde(i, n), { x, y } = PC.pos;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    d.forEach((s, o) => { if (s <= n) { x0 = Math.min(x0, x[o] - D.radio[o]); x1 = Math.max(x1, x[o] + D.radio[o]); y0 = Math.min(y0, y[o] - D.radio[o]); y1 = Math.max(y1, y[o] + D.radio[o]); } });
    const u0 = uTodo();
    return { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, u: Math.min(u0, Math.max(u0 / 6, (x1 - x0) / (0.9 * PC.W), (y1 - y0) / (0.9 * PC.H))) };
  }
  const limitarU = () => { const u0 = uTodo(); PC.cam.u = Math.max(u0 / 14, Math.min(u0 * 1.25, PC.cam.u)); };
  function aplicarCam() {
    if (!PC.svg || !PC.cam) return;
    limitarU();
    const c = PC.cam, [x0, y0, w0, h0] = PC.G.vb0;
    c.cx = Math.max(x0, Math.min(x0 + w0, c.cx)); c.cy = Math.max(y0, Math.min(y0 + h0, c.cy));
    const w = PC.W * c.u, h = PC.H * c.u;
    PC.svg.setAttribute('viewBox', `${(c.cx - w / 2).toFixed(2)} ${(c.cy - h / 2).toFixed(2)} ${w.toFixed(2)} ${h.toFixed(2)}`);
    const fr = Math.min(1, Math.sqrt(c.u / uTodo()));
    if (Math.abs(fr - PC.fr) > 0.01) { PC.fr = fr; PC.ns.forEach((el, i) => el.setAttribute('r', (D.radio[i] * fr).toFixed(2))); }
    decorar();
  }
  /* Del puntero (píxeles de la ventana) al dibujo, con el rectángulo guardado en medir() (leerlo en cada movimiento,
     después de escribir en el SVG, obligaría al navegador a recalcularlo todo) */
  function aDibujo(px, py) {
    const r = PC.rect, c = PC.cam;
    return [c.cx + (px - r.left - PC.W / 2) * c.u, c.cy + (py - r.top - PC.H / 2) * c.u];
  }
  // El encuadre nuevo se dibuja una sola vez por cuadro, aunque lleguen más movimientos del puntero
  function pintarCam() { if (!PC.rafCam) PC.rafCam = requestAnimationFrame(() => { PC.rafCam = 0; if (PC.abierta) aplicarCam(); }); }
  // Acercar o alejar dejando quieto el punto del puntero (sin puntero, el centro)
  function zoomEn(factor, px, py) {
    const r = PC.rect;
    if (px == null) { px = r.left + PC.W / 2; py = r.top + PC.H / 2; }
    const [ux, uy] = aDibujo(px, py);
    PC.cam.u *= factor; limitarU();
    PC.cam.cx = ux - (px - r.left - PC.W / 2) * PC.cam.u; PC.cam.cy = uy - (py - r.top - PC.H / 2) * PC.cam.u;
    pintarCam();
  }
  // Viajar a otro encuadre (0,45 s; sin animación con prefers-reduced-motion)
  function volarA(dest) {
    pararVuelo();
    if (quieto()) { PC.cam = dest; aplicarCam(); return; }
    const ini = Object.assign({}, PC.cam), t0 = performance.now(), T = 450;
    const paso = ahora => {
      const p = Math.min(1, (ahora - t0) / T), e = p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2;
      PC.cam = { cx: ini.cx + (dest.cx - ini.cx) * e, cy: ini.cy + (dest.cy - ini.cy) * e, u: ini.u * Math.pow(dest.u / ini.u, e) };
      aplicarCam();
      PC.vuelo = p < 1 && PC.abierta ? requestAnimationFrame(paso) : 0;
    };
    PC.vuelo = requestAnimationFrame(paso);
  }
  function pararVuelo() { if (PC.vuelo) cancelAnimationFrame(PC.vuelo); PC.vuelo = 0; }
  /* El khipu que señala el puntero: entre los que tienen el borde a `margen` píxeles o menos (para el dedo, más
     margen), el de centro más cercano (así uno chico no queda tapado por uno grande que se le superpone). −1: ninguno. */
  function cercano(px, py, margen) {
    const [ux, uy] = aDibujo(px, py), { x, y } = PC.pos, u = PC.cam.u;
    let mejor = -1, dMin = Infinity;
    for (let i = 0; i < x.length; i++) {
      const d = Math.hypot(x[i] - ux, y[i] - uy) / u;  // al centro, en píxeles
      if (d - rad(i) / u <= margen && d < dMin) { dMin = d; mejor = i; }
    }
    return mejor;
  }

  /* Lo que se dibuja encima y no crece con el zoom: los números de las familias, «tu khipu», los discos de los
     candidatos, el anillo de lo elegido y los códigos de lo elegido y sus vecinos a 1 salto. Con algo elegido, lo de
     fuera de su vecindario va tenue. Se rehace con cada cambio de encuadre, de elección o de posición (unos 60
     elementos). */
  function decorar() {
    const g = PC.svg && PC.svg.querySelector('.yr-deco');
    if (!g || !PC.cam) return;
    const u = PC.cam.u, { x, y } = PC.pos, E = X.E, f = v => v.toFixed(1);
    const lejos = i => (PC.dist && PC.dist[i] > PC.saltos ? ' lejos' : '');
    const txt = (cls, cx, cy, tam, halo, cont, extra) => `<text class="${cls}" x="${f(cx)}" y="${f(cy)}" style="font-size:${f(tam * u)}px;stroke-width:${f(halo * u)}px"${extra || ''}>${cont}</text>`;
    let s = '';
    D.familias.forEach(fa => { const [cx, cy] = PC.G.centro[fa.id]; s += txt('yr-fl', cx, cy, 18, 5, fa.id, ' text-anchor="middle" dominant-baseline="central"'); });
    const ie = E.ent ? D.porId.get(E.ent.id) : undefined;
    if (ie != null) s += `<circle class="yr-anillo${lejos(ie)}" cx="${f(x[ie])}" cy="${f(y[ie])}" r="${f(rad(ie) + 5 * u)}"/>` + txt('yr-tu' + lejos(ie), x[ie], y[ie] - rad(ie) - 10 * u, 13, 4, esc(t('tu')), ' text-anchor="middle"');
    D.nodos.forEach((n, i) => {
      if (n.top5 == null) return;
      const bx = x[i] + rad(i) + 7 * u, by = y[i] - rad(i) - 5 * u;
      s += `<g class="yr-num${lejos(i)}"><circle cx="${f(bx)}" cy="${f(by)}" r="${f(8 * u)}"/>${txt('', bx, by, 11, 0, n.top5, ' text-anchor="middle" dominant-baseline="central"')}</g>`;
    });
    if (PC.sel >= 0) {
      /* Los códigos, uno por uno: primero el elegido y después sus vecinos, del más parecido al menos. Cada uno va a la
         derecha de su khipu; si choca con uno ya puesto, a la izquierda; si tampoco cabe, se omite hasta acercarse. */
      const i = PC.sel, puestas = [];
      const choca = b => puestas.some(c => b[0] < c[2] && b[2] > c[0] && b[1] < c[3] && b[3] > c[1]);
      s += `<circle class="yr-sel" cx="${f(x[i])}" cy="${f(y[i])}" r="${f(rad(i) + 4 * u)}"/>`;
      [i, ...vecinosDe(i).sort((a, b) => D.aristas[b[1]][2] - D.aristas[a[1]][2]).map(([o]) => o)].forEach(o => {
        const k = kDe(o);
        if (!k) return;
        const yo = o === i, tam = (yo ? 15 : 12) * u, ancho = String(k.codigo).length * tam * (yo ? 0.66 : 0.62), alto = tam * 1.15;
        const dx = rad(o) + (yo ? 7 : 4) * u, y0 = y[o] - alto / 2, y1 = y[o] + alto / 2;
        let caja = [x[o] + dx, y0, x[o] + dx + ancho, y1], ancla = 'start';
        if (!yo && choca(caja)) { caja = [x[o] - dx - ancho, y0, x[o] - dx, y1]; ancla = 'end'; if (choca(caja)) return; }
        puestas.push(caja);
        s += txt(yo ? 'yr-et yo' : 'yr-et', ancla === 'start' ? x[o] + dx : x[o] - dx, y[o], yo ? 15 : 12, 3.5, esc(k.codigo), ` dominant-baseline="central" text-anchor="${ancla}"`);
      });
    }
    g.innerHTML = s;
  }
  // Lo elegido y lo que queda a 1, 2 o 3 saltos (s1, s2, s3); las líneas entre ellos (dentro) y las suyas (dir)
  function resaltar() {
    const svg = PC.svg, sel = PC.sel, hay = sel >= 0;
    svg.classList.toggle('elegido', hay); svg.classList.toggle('sel', hay);
    if (hay) svg.classList.remove('foco');
    const d = hay ? saltosDesde(sel, PC.saltos) : null, n = PC.saltos;
    PC.dist = d;
    PC.ns.forEach((el, i) => {
      const s = d ? d[i] : Infinity;
      el.classList.toggle('s1', s <= 1); el.classList.toggle('s2', s === 2); el.classList.toggle('s3', s === 3);
    });
    PC.es.forEach((el, j) => {
      const [a, b] = D.aristas[j];
      el.classList.toggle('dentro', hay && d[a] <= n && d[b] <= n);
      el.classList.toggle('dir', hay && (a === sel || b === sel));
    });
  }
  // Pasar el cursor (o arrastrar un khipu): él y sus vecinos a 1 salto se encienden, con una etiqueta junto al cursor
  function pasar(i, ev) {
    if (i !== PC.hover) {
      PC.svg.querySelectorAll('.on').forEach(el => el.classList.remove('on'));
      PC.hover = i;
      PC.svg.classList.toggle('foco', i >= 0 && PC.sel < 0);
      if (i >= 0) { PC.ns[i].classList.add('on'); vecinosDe(i).forEach(([o, j]) => { PC.ns[o].classList.add('on'); PC.es[j].classList.add('on'); }); }
    }
    const et = PC.et;
    if (i < 0 || !ev) { et.hidden = true; return; }
    if (PC.etI !== i || et.hidden) {  // el texto y su tamaño, solo cuando cambia el khipu señalado
      const k = kDe(i);
      if (!k) { et.hidden = true; return; }
      et.innerHTML = `<b>${esc(k.codigo)}</b>${k.alias ? ' · ' + esc(k.alias) : ''}<br><span>${parecidoTxt(k)}</span>`;
      et.hidden = false;
      PC.etI = i; PC.etTam = [et.offsetWidth, et.offsetHeight];
    }
    const r = PC.rect, [w, h] = PC.etTam;
    let ex = ev.clientX - r.left + 14, ey = ev.clientY - r.top + 14;
    if (ex + w > r.width - 6) ex = ev.clientX - r.left - w - 14;
    if (ey + h > r.height - 6) ey = ev.clientY - r.top - h - 14;
    et.style.left = Math.max(6, ex) + 'px'; et.style.top = Math.max(6, ey) + 'px';
  }
  // ¿Se ve el khipu i (con 24 px de margen) en el encuadre de ahora?
  function aLaVista(i) {
    const c = PC.cam, m = 24 * c.u;
    return Math.abs(PC.pos.x[i] - c.cx) <= PC.W / 2 * c.u - m && Math.abs(PC.pos.y[i] - c.cy) <= PC.H / 2 * c.u - m;
  }
  /* Elegir un khipu (−1: ninguno). centrar = true (buscador, listas): el mapa se acerca a él y lo centra. Con un toque o
     un clic, se acerca solo si los vecinos quedan demasiado chicos para leer sus códigos, o se corre si no se ve.
     demora: con el ratón se espera al posible doble clic antes de mover el mapa. */
  function elegir(i, centrar, demora) {
    if (i !== PC.sel) {
      PC.sel = i;
      resaltar(); pintarFicha();
      remedir(); decorar();
    }
    clearTimeout(PC.vueloPend);
    if (i < 0) return;
    const cerca = camSobre(i);
    const dest = centrar || PC.cam.u > cerca.u * 1.25 ? cerca : !aLaVista(i) ? { cx: PC.pos.x[i], cy: PC.pos.y[i], u: PC.cam.u } : null;
    if (!dest) return;
    if (demora) PC.vueloPend = setTimeout(() => { if (PC.abierta && PC.sel === i) volarA(dest); }, demora);
    else volarA(dest);
  }
  // «Abrir y comparar» (o doble clic): la ficha de detalle de ese khipu, con la entrada actual
  function abrirComparar(i) {
    const k = kDe(i);
    if (!k) return;
    if (PC.origen === 'det' && k.id === PC.detId) { cerrarCompleta(true); return; }  // ya es la ficha abierta
    if ((X.E.ent && X.E.ent.id === k.id) || !sePuedeAbrir(k)) return;
    cerrarCompleta(false);
    abrirPorId(k.id);
  }

  // La ficha del khipu elegido (sin elección: cómo se usa y la leyenda)
  function pintarFicha() {
    const a = PC.ficha;
    if (!a) return;
    if (PC.sel < 0) {
      a.innerHTML = `<h3>${t('red_t')}</h3><p class="yr-pc-pista">${t(tactil() ? 'pista_t' : 'pista_m')}</p>`;  // la leyenda va sobre el mapa
      return;
    }
    const i = PC.sel, n = D.nodos[i], k = kDe(i), E = X.E;
    if (!k) { a.innerHTML = ''; return; }
    const esEnt = !!(E.ent && E.ent.id === k.id), abre = !esEnt && sePuedeAbrir(k);
    const sumar = !esEnt && !abre && k.externo && PC.origen === 'res' && !E.ampliado && E.fase === 'listo';
    const botones = (abre ? `<button type="button" class="yp-prim" data-yr="abrir" data-id="${esc(k.id)}">${t('abrir_cmp')}</button>` : '') +
      (sumar ? `<button type="button" class="yp-sec" data-accion="ampliar">${t('ampliar', { x: num(D.nExt) })}</button>` : '') +
      (esEnt ? '' : `<button type="button" class="yp-sec" data-accion="pivote" data-id="${esc(k.id)}">${t('usar')}</button>`);
    const etq = v => t(v === 1 ? 'a_salto' : 'a_saltos', { n: v });
    const cuenta = saltosDesde(i, PC.saltos).filter(s => s > 0 && s <= PC.saltos).length;  // los encendidos, sin él
    const saltos = `<div class="yr-saltos"><span>${t('vecinos')}</span><div class="yp-orden" role="group" aria-label="${esc(t('vecinos'))}">${[1, 2, 3].map(v =>
      `<button type="button" data-yr="saltos" data-v="${v}" aria-pressed="${PC.saltos === v}" title="${esc(etq(v))}" aria-label="${esc(etq(v))}">${v}</button>`).join('')}</div>
      <span class="yr-cuenta">${PC.saltos > 1 ? t('n_vec', { n: num(cuenta), s: PC.saltos }) : cuenta === 1 ? t('n_vec1_1') : t('n_vec1', { n: num(cuenta) })}</span></div>`;
    const fila = (o, s, antes, despues) => {
      const ko = kDe(o);
      return ko ? `<li><button type="button" data-yr="nodo" data-i="${o}">${antes || ''}<i style="background:${colorFam(D.nodos[o].familia)}"></i><b>${esc(ko.codigo)}</b>${despues || ''}<span class="s">${s == null ? '—' : num(s)}</span></button></li>` : '';
    };
    const unidos = vecinosDe(i).map(([o, j]) => [o, D.aristas[j][2]]).sort((p, q) => q[1] - p[1] || String(kDe(p[0]) && kDe(p[0]).codigo).localeCompare(String(kDe(q[0]) && kDe(q[0]).codigo)));
    let listas = unidos.length ? `<h3>${t('unidos')} · ${unidos.length}</h3><p class="yp-nota">${t('unidos_ley')}</p><ol class="yr-pc-lista">${unidos.map(([o, s]) => fila(o, s)).join('')}</ol>` : '';
    if (PC.ocho && k.id === PC.detId) {
      const ligados = new Set(unidos.map(([o]) => o));
      listas += `<h3>${t('ocho')}</h3><p class="yp-nota">${t('ocho_ley')}</p><ol class="yr-pc-lista">${PC.ocho.map((v, j) => {
        const o = D.porId.get(v.k.id);
        return o == null ? '' : fila(o, v.s, `<span class="yr-rango">${j + 1}</span>`, ligados.has(o) ? `<span class="yr-ligado" title="${esc(t('en_mapa'))}" aria-label="${esc(t('en_mapa'))}">—</span>` : '');
      }).join('')}</ol>`;
    }
    a.innerHTML = `<div class="yr-pc-cab"><p class="yr-pc-c"><b>${esc(k.codigo)}</b>${k.alias ? ' · ' + esc(k.alias) : ''}</p>
        <button type="button" class="yr-pc-x" data-yr="soltar" aria-label="${esc(t('quitar_sel'))}" title="${esc(t('quitar_sel'))}">×</button></div>
      ${n.top5 != null || n.externo ? `<p class="yr-pc-tags">${etiquetasK(n)}</p>` : ''}
      <p class="yr-f-m">${esc((k.museo || '—').split(',')[0])}</p><p class="yr-f-m">${esc(k.procedencia || '—')}</p>
      <span class="yr-mini">${miniKhipu(k)}</span>
      <p class="yr-f-p">${parecidoTxt(k)}</p>
      <p class="yr-f-m"><i style="background:${colorFam(n.familia)}"></i>${n.familia != null ? t('familia', { n: n.familia }) : '—'} · ${num(k.valores.length)} ${t('cuerdas')}</p>
      ${botones ? `<div class="yr-pc-acc">${botones}</div>` : ''}${saltos}${listas}`;
  }

  /* ---------- el buscador: código o alias, hasta 8 sugerencias (primero los que empiezan así) ---------- */
  function buscarNodos(q) {
    q = q.trim().toLowerCase();
    if (!q) return [];
    const r = [];
    D.nodos.forEach((n, i) => {
      const k = kDe(i); if (!k) return;
      const c = String(k.codigo || '').toLowerCase(), a = String(k.alias || '').toLowerCase();
      const p = c.startsWith(q) ? 0 : a.startsWith(q) ? 1 : c.includes(q) ? 2 : a.includes(q) ? 3 : -1;
      if (p >= 0) r.push([p, String(k.codigo), i]);
    });
    return r.sort((x, y) => x[0] - y[0] || x[1].localeCompare(y[1])).slice(0, 8).map(x => x[2]);
  }
  function sugerir() {
    const ul = PC.sug, inp = PC.input, q = PC.texto.trim();
    PC.lista = buscarNodos(q);
    if (PC.act >= PC.lista.length) PC.act = -1;
    if (!q) { ul.hidden = true; inp.setAttribute('aria-expanded', 'false'); inp.removeAttribute('aria-activedescendant'); return; }
    ul.innerHTML = PC.lista.length ? PC.lista.map((i, j) => {
      const k = kDe(i);
      return `<li role="option" id="yr-op-${j}" data-i="${i}" aria-selected="${j === PC.act}"><i style="background:${colorFam(D.nodos[i].familia)}"></i><b>${esc(k.codigo)}</b>${k.alias ? ' · ' + esc(k.alias) : ''} <span>${esc((k.museo || '').split(',')[0])}${k.externo ? ' · ' + t('externo') : ''}</span></li>`;
    }).join('') : `<li class="nada" role="presentation">${t('nada')}</li>`;
    ul.hidden = false;
    inp.setAttribute('aria-expanded', 'true');
    if (PC.act >= 0) inp.setAttribute('aria-activedescendant', 'yr-op-' + PC.act); else inp.removeAttribute('aria-activedescendant');
  }
  function cerrarSug() { PC.sug.hidden = true; PC.act = -1; PC.input.setAttribute('aria-expanded', 'false'); PC.input.removeAttribute('aria-activedescendant'); }
  function escoger(i) {
    const k = kDe(i);
    PC.texto = k ? String(k.codigo) : ''; PC.input.value = PC.texto;
    cerrarSug();
    if (tactil()) PC.input.blur();  // en el celular se esconde el teclado y se ve la ficha
    elegir(i, true);
  }

  /* ---------- los gestos de la pantalla completa ----------
     Clic o toque en un khipu = elegirlo (en el fondo = quitar la elección); doble clic = abrir y comparar; arrastrar el
     fondo = mover el mapa; arrastrar un khipu = moverlo, con física; dos dedos = pellizcar; rueda o + y − = zoom. Para
     elegir con el dedo vale tocar cerca (16 px); para arrastrar un khipu hay que tomarlo encima, y así casi todo el
     mapa sigue sirviendo para moverlo. */
  function engancharCompleta(ov) {
    const caja = PC.caja, punteros = new Map();
    let g = null, ultimo = 'mouse';  // el gesto en curso y el último tipo de puntero (el doble clic vale con ratón)
    caja.addEventListener('pointerdown', ev => {
      if (ev.target.closest('.yr-zoom, .yr-pc-lv')) return;  // los botones y la leyenda no mueven el mapa
      const tipo = ultimo = ev.pointerType || 'mouse';
      if (tipo === 'mouse' && ev.button !== 0) return;
      pararVuelo();
      punteros.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
      if (punteros.size === 2) {  // dos dedos: pellizco (si se arrastraba un khipu, se suelta)
        if (g && g.tipo === 'nodo') soltarNodo();
        const [a, b] = [...punteros.values()];
        g = { tipo: 'pinza', d: Math.hypot(a.x - b.x, a.y - b.y) || 1, u: PC.cam.u, c: aDibujo((a.x + b.x) / 2, (a.y + b.y) / 2) };
        pasar(-1);
        return;
      }
      if (punteros.size > 2) return;
      const fino = tipo === 'mouse', i = fisicaSi(tipo) ? cercano(ev.clientX, ev.clientY, fino ? 2 : 4) : -1;
      g = { tipo: i >= 0 ? 'nodo?' : 'fondo?', i, x: ev.clientX, y: ev.clientY, cx: PC.cam.cx, cy: PC.cam.cy, id: ev.pointerId, fino };
    });
    caja.addEventListener('pointermove', ev => {
      if (punteros.has(ev.pointerId)) punteros.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
      if (g && g.tipo === 'pinza') {
        if (punteros.size < 2) return;
        const [a, b] = [...punteros.values()], d = Math.hypot(a.x - b.x, a.y - b.y) || 1, r = PC.rect;
        PC.cam.u = g.u * g.d / d; limitarU();
        PC.cam.cx = g.c[0] - ((a.x + b.x) / 2 - r.left - PC.W / 2) * PC.cam.u;
        PC.cam.cy = g.c[1] - ((a.y + b.y) / 2 - r.top - PC.H / 2) * PC.cam.u;
        pintarCam();
        return;
      }
      if (g && ev.pointerId === g.id) {
        const dx = ev.clientX - g.x, dy = ev.clientY - g.y;
        if (g.tipo.endsWith('?')) {
          if (Math.hypot(dx, dy) < 6) return;
          try { caja.setPointerCapture(ev.pointerId); } catch (e) { /* sin captura */ }
          if (g.tipo === 'nodo?') { g.tipo = 'nodo'; tomarNodo(g.i, g.x, g.y); } else { g.tipo = 'fondo'; caja.classList.add('mueve'); pasar(-1); }
        }
        if (g.tipo === 'fondo') { PC.cam.cx = g.cx - dx * PC.cam.u; PC.cam.cy = g.cy - dy * PC.cam.u; pintarCam(); }
        else if (g.tipo === 'nodo') moverNodo(ev);
        return;
      }
      if ((ev.pointerType || 'mouse') === 'mouse' && !punteros.size) pasar(ev.target.closest('.yr-pc-lv') ? -1 : cercano(ev.clientX, ev.clientY, 6), ev);
    });
    const soltar = ev => {
      if (!punteros.has(ev.pointerId)) return;
      punteros.delete(ev.pointerId);
      if (g && g.tipo === 'pinza') { if (!punteros.size) g = null; return; }  // el dedo que queda no mueve hasta soltarlo
      if (!g || ev.pointerId !== g.id) return;
      if (g.tipo.endsWith('?') && ev.type === 'pointerup') {  // un toque o un clic, sin arrastre
        const i = cercano(ev.clientX, ev.clientY, g.fino ? 6 : 16);
        PC.toque = { i, t: performance.now() };
        if (i >= 0) elegir(i, false, g.fino ? 300 : 0); else if (PC.sel >= 0) elegir(-1, false);
      } else if (g.tipo === 'nodo') soltarNodo();
      caja.classList.remove('mueve');
      g = null;
    };
    caja.addEventListener('pointerup', soltar);
    caja.addEventListener('pointercancel', soltar);
    caja.addEventListener('pointerleave', ev => { if ((ev.pointerType || 'mouse') === 'mouse' && !punteros.size) pasar(-1); });
    caja.addEventListener('dblclick', ev => {
      if (ultimo !== 'mouse' || ev.target.closest('.yr-zoom, .yr-pc-lv')) return;
      clearTimeout(PC.vueloPend);  // el mapa no se mueve: se abre la comparación
      const i = PC.toque && performance.now() - PC.toque.t < 700 ? PC.toque.i : cercano(ev.clientX, ev.clientY, 6);
      if (i >= 0) abrirComparar(i);
    });
    caja.addEventListener('wheel', ev => {
      if (ev.target.closest('.yr-pc-lv')) return;  // sobre la leyenda, la rueda la desplaza a ella
      ev.preventDefault(); pararVuelo();
      zoomEn(Math.exp(Math.max(-1, Math.min(1, ev.deltaY / 300))), ev.clientX, ev.clientY);
    }, { passive: false });
    // Los botones (de la barra, del zoom y de la ficha). «Usar como entrada» y «Sumar los externos» los atiende pibot.js
    ov.addEventListener('click', ev => {
      const b = ev.target.closest('[data-yr], [data-accion]');
      if (!b || b.disabled) return;
      if (b.dataset.accion === 'pivote') { cerrarCompleta(false); return; }
      if (b.dataset.accion) return;
      const a = b.dataset.yr, v = b.dataset.v;
      if (a === 'cerrar') cerrarCompleta(true);
      else if (a === 'z') { pararVuelo(); if (v === 'todo') volarA(camTodo()); else zoomEn(v === 'mas' ? 0.7 : 1 / 0.7); }
      else if (a === 'abrir') abrirComparar(D.porId.get(b.dataset.id));
      else if (a === 'soltar') { elegir(-1, false); PC.ficha.focus({ preventScroll: true }); }
      else if (a === 'nodo') elegir(Number(b.dataset.i), true);
      else if (a === 'saltos') {  // más saltos, más vecinos encendidos: el mapa se aleja hasta mostrarlos todos
        PC.saltos = Number(v); resaltar(); pintarFicha(); remedir(); decorar();
        if (PC.sel >= 0) volarA(camVecindario(PC.sel, PC.saltos));
        const nb = PC.ficha.querySelector(`[data-yr="saltos"][data-v="${v}"]`); if (nb) nb.focus({ preventScroll: true });
      }
    });
    // Pasar por una fila de las listas enciende a ese khipu en el mapa
    PC.ficha.addEventListener('pointerover', ev => { const b = ev.target.closest('[data-yr="nodo"]'); if (b) pasar(Number(b.dataset.i)); });
    PC.ficha.addEventListener('pointerout', ev => { const b = ev.target.closest('[data-yr="nodo"]'); if (b && !b.contains(ev.relatedTarget)) pasar(-1); });
    // El buscador
    const inp = PC.input;
    inp.addEventListener('input', () => { PC.texto = inp.value; PC.act = -1; sugerir(); });
    inp.addEventListener('focus', () => { if (PC.texto.trim()) sugerir(); });
    inp.addEventListener('blur', () => setTimeout(() => { if (PC.abierta && document.activeElement !== inp) cerrarSug(); }, 150));
    PC.sug.addEventListener('pointerdown', ev => ev.preventDefault());  // el foco se queda en el buscador
    PC.sug.addEventListener('click', ev => { const li = ev.target.closest('li[data-i]'); if (li) escoger(Number(li.dataset.i)); });
  }

  // Teclado con la pantalla completa abierta: Esc cierra (antes, borra lo escrito); en el mapa, flechas mueven y + − acercan.
  // Va antes que las teclas de pibot.js, que debajo cambiarían de khipu.
  raiz.addEventListener('keydown', ev => {
    if (!PC.abierta || !PC.el || !PC.el.isConnected || ev.altKey || ev.ctrlKey || ev.metaKey) return;
    const k = ev.key, enInput = ev.target === PC.input;
    if (enInput && (k === 'ArrowDown' || k === 'ArrowUp' || k === 'Enter')) {
      const n = PC.lista.length;
      ev.preventDefault();
      if (k === 'Enter') { if (n) escoger(PC.lista[Math.max(0, PC.act)]); }
      else if (n) { PC.act = k === 'ArrowDown' ? (PC.act + 1) % n : (PC.act - 1 + n) % n; sugerir(); }
      return;
    }
    if (k === 'Escape') {
      ev.preventDefault(); ev.stopImmediatePropagation();
      if (enInput && (PC.input.value || !PC.sug.hidden)) { PC.input.value = ''; PC.texto = ''; sugerir(); return; }
      cerrarCompleta(true);
      return;
    }
    if (enInput) return;
    const flecha = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[k];
    if (flecha) ev.stopImmediatePropagation();
    if (ev.target !== PC.caja) return;
    if (flecha) { ev.preventDefault(); pararVuelo(); PC.cam.cx += flecha[0] * 80 * PC.cam.u; PC.cam.cy += flecha[1] * 80 * PC.cam.u; aplicarCam(); }
    else if (k === '+' || k === '=') { ev.preventDefault(); zoomEn(0.8); }
    else if (k === '-' || k === '_') { ev.preventDefault(); zoomEn(1.25); }
  }, true);

  /* ---------- la física: arrastrar un khipu y que sus vecinos a 1 salto lo sigan ----------
     El khipu va donde va el puntero. Cada vecino tiene dos resortes: uno hacia el khipu arrastrado, con el largo que
     tenía la línea al empezar, y otro, más débil, hacia donde estaba; más un freno. Al soltar, siguen hasta quedarse
     quietos (o 5 s como mucho) y ahí se para todo. Los demás khipus no se mueven. Con prefers-reduced-motion, los
     vecinos se corren con él sin animación. Las posiciones movidas valen mientras la pantalla completa esté abierta. */
  const fisicaSi = tipo => FISICA && (tipo === 'mouse' || FISICA_TACTIL);
  const F = { raf: 0, i: -1, grupo: [], suelto: true };
  // (x0, y0): donde bajó el puntero, para que el khipu no salte al empezar
  function tomarNodo(i, x0, y0) {
    pararFisica();
    const P = PC.pos, grupo = vecinosDe(i).map(([o]) => o), [ux, uy] = aDibujo(x0, y0);
    Object.assign(F, { i, grupo, suelto: false, t: performance.now(), off: [P.x[i] - ux, P.y[i] - uy], ini: [P.x[i], P.y[i]],
      S: grupo.map(o => [P.x[o], P.y[o]]), L: grupo.map(o => Math.max(D.radio[o] + D.radio[i] + 8, Math.hypot(P.x[o] - P.x[i], P.y[o] - P.y[i]))),
      vx: grupo.map(() => 0), vy: grupo.map(() => 0) });
    PC.caja.classList.add('arrastra');
    pasar(i);
  }
  function moverNodo(ev) {
    const P = PC.pos, i = F.i, [ux, uy] = aDibujo(ev.clientX, ev.clientY);
    P.x[i] = ux + F.off[0]; P.y[i] = uy + F.off[1];
    if (quieto()) {  // sin animación: los vecinos se corren con él lo que les tocaría ya quietos
      const dx = P.x[i] - F.ini[0], dy = P.y[i] - F.ini[1], w = K_LINEA / (K_LINEA + K_ANCLA);
      F.grupo.forEach((o, j) => { P.x[o] = F.S[j][0] + w * dx; P.y[o] = F.S[j][1] + w * dy; });
      redibujar([i, ...F.grupo]);
      return;
    }
    if (!F.raf) F.raf = requestAnimationFrame(pasoFisica);  // lo dibuja el cuadro siguiente, una vez
  }
  function pasoFisica() {
    F.raf = 0;
    if (!PC.abierta || !PC.svg) return;
    const P = PC.pos, i = F.i;
    let vmax = 0;
    for (let n = 0; n < 2; n++) {  // dos pasos por cuadro
      F.grupo.forEach((o, j) => {
        const dx = P.x[i] - P.x[o], dy = P.y[i] - P.y[o], d = Math.hypot(dx, dy) || 1, e = (d - F.L[j]) / d;
        F.vx[j] = (F.vx[j] + K_LINEA * e * dx + K_ANCLA * (F.S[j][0] - P.x[o])) * AMORT;
        F.vy[j] = (F.vy[j] + K_LINEA * e * dy + K_ANCLA * (F.S[j][1] - P.y[o])) * AMORT;
      });
      F.grupo.forEach((o, j) => { P.x[o] += F.vx[j]; P.y[o] += F.vy[j]; vmax = Math.max(vmax, Math.abs(F.vx[j]), Math.abs(F.vy[j])); });
    }
    redibujar([i, ...F.grupo]);
    if (vmax < 0.02 || (F.suelto && performance.now() - F.t > 5000)) return;  // quietos: se para (al moverlo, vuelve)
    F.raf = requestAnimationFrame(pasoFisica);
  }
  function soltarNodo() {
    F.suelto = true; F.t = performance.now();
    PC.caja.classList.remove('arrastra');
    pasar(-1);
    if (!F.raf && !quieto() && F.grupo.length) F.raf = requestAnimationFrame(pasoFisica);
  }
  function pararFisica() { if (F.raf) cancelAnimationFrame(F.raf); F.raf = 0; F.suelto = true; }
  // Mueve en el SVG los khipus de la lista y sus líneas (y lo de encima: códigos, anillos, discos)
  function redibujar(lista) {
    const P = PC.pos, f = v => v.toFixed(1), hechas = new Set();
    lista.forEach(m => {
      PC.ns[m].setAttribute('cx', f(P.x[m])); PC.ns[m].setAttribute('cy', f(P.y[m]));
      D.ady[m].forEach(j => {
        if (hechas.has(j)) return;
        hechas.add(j);
        const [a, b] = D.aristas[j], el = PC.es[j];
        el.setAttribute('x1', f(P.x[a])); el.setAttribute('y1', f(P.y[a])); el.setAttribute('x2', f(P.x[b])); el.setAttribute('y2', f(P.y[b]));
      });
    });
    decorar();
  }

  raiz.PiBotRed = { montar };
})(typeof window !== 'undefined' ? window : null);
