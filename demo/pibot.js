/* PiBot: comparador de khipus (demo/index.html). Ingresas un khipu (por defecto, el modelo de Huánuco de Alejo Rojas),
   PiBot lo compara en el navegador con los 448 del reto y los 71 externos del KFG, y deja la decisión al especialista.

   Tres comparaciones, siempre las tres (definiciones fijas; también en el «?» y en demo/README.md):
   - Sumas en orden: con el modelo, EXACTAMENTE la cadena larga N3-01 de siempre (comparar.js, igual a Python: lo prueba
     demo/probar_pibot.js en las 448 fichas). Con otro khipu, los objetivos son las sumas de sus grupos completos (todas
     sus cuerdas con nudos y total > 0), en orden, hasta 8 seguidos (si hay más, el tramo de 8 con mayor total), con la
     misma búsqueda: error ≤ 10 %, cuerdas sin nudos como intervalo [0, U], hasta 2 cuerdas ajenas entre un bloque y el
     siguiente (o las que haya en la entrada entre esos grupos) y bloques de hasta 15 cuerdas (o las del grupo más largo).
     Puntos: 100 · encontradas / K.
   - Proporciones (sin escala, la idea de VF-02): los totales de esos mismos grupos completos (al menos 4) contra la mejor
     ventana de grupos completos seguidos del otro khipu, con la misma cantidad, en los dos sentidos. D = desviación típica
     (n − 1) de los log-cocientes, como quipu_lab/detectores/formato.py; puntos = 100 · exp(−D).
   - Grupos (estructura): los tamaños de hasta 8 grupos seguidos de la entrada (el tramo con más cuerdas) contra la mejor
     ventana del otro, en los dos sentidos; puntos = 100 · exp(−media |ln((L + 1) / (M + 1))|).
   Si al otro khipu le faltan grupos para una comparación, esa vale 0. Si la entrada no permite una comparación (menos de
   4 grupos completos, o menos de 2 grupos), esa no cuenta. Parecido = promedio de las que cuentan: un número de 0 a 100
   con su barra, sin palabras (75 o más se explica como «posible variante», nunca «el mismo khipu»).
   - Color (solo en «Por qué se parecen», regla 7 de las notas internas del equipo, §3): el color de cada tramo que coincide como
     patrón (color 1, 2, 1…), nunca por su nombre: de cada par de tramos, ¿los dos khipus coinciden en si son del mismo
     color o no? Puntos = 100 · pares que coinciden / pares. No entra al parecido.
   Con otra entrada, junto al número va de cuántas comparaciones es el promedio («de 2 comparaciones»).
   «Probabilidad de que el azar lo iguale» solo con el modelo completo: el p de CB-01 del paquete de Python (miles de
   barajadas; las 3 pruebas combinadas con el método de Cauchy), nunca calculado aquí, en % («0,18 %») y como «1 en 570».
   Los externos muestran su p del KFG (la misma prueba; no entran al ranking). No se usa el lfdr de Efron: con p ≥ 0,9 daba
   más «probabilidad» que con p entre 0,5 y 0,9 (auditoría). «Por qué no parece casualidad» (si p ≤ 0,01): la prueba de
   las tres de CB-01 con el p más chico (N3-01, N0-02 o N1-24), dicha en palabras; si su cadena no aparece entera, se dice
   «se acercan … más que barajadas» (lo que mide el p).
   «Afinar la búsqueda»: parte del modelo (todo = N3-01; solo lo estatal o solo lo local = la cadena corta de N0-02, como
   cadena_ordenada de Python), región (region() de herramientas/vf01.py, en los datos) y tamaño (±50 % de cuerdas).
   El tiempo que se muestra es el real, desde el clic hasta el último resultado (las tandas y el «ampliar» se suman). */
(function (raiz) {
  'use strict';
  const C = (raiz && raiz.Comparar) || (typeof require === 'function' ? require('./comparar.js') : null);

  /* ======================================================================================================
     1. Núcleo (también en Node, para demo/probar_pibot.js)
     ====================================================================================================== */
  const MAX_GRUPOS = 8, L_BASE = 15, HUECO = 2, MIN_PROP = 4;
  const UMBRAL = { muy: 75, algo: 50 };
  const CASUAL = 0.01;
  /* La «Respuesta del reto» (entrega/README.plantilla.md, sección 2): los 5 candidatos y la mención. MENCION_PUESTO: la
     ficha del reto con ese puesto por p («Mención fuera de la lista: el puesto 16 por valor p»). Q_FILTRO: el filtro
     para ser candidato (la tabla de términos del README: «q < 0,20 es nuestro filtro para ser candidato»). */
  const MENCION_PUESTO = 16, Q_FILTRO = 0.20;
  const LADO = { 1: 'estado', 2: 'estado', 3: 'comunidad', 4: 'comunidad', 5: 'estado', 6: 'comunidad' };
  /* «Parte del modelo»: con «todo», la cadena larga N3-01 (plan null). Con «solo lo estatal» o «solo lo local», la cadena
     corta de N0-02 tal como `cadena_ordenada` de Python (quipu_lab/detectores/cadena.py): 800 · 700 · {500 aparte} o
     800 · 580 · {500 aparte}, bloques de hasta 12 cuerdas, los dos primeros seguidos y hasta 20 cuerdas libres antes del
     500. `bloques`: los de la ficha (C.FICHA.bloques) que forman esa cadena. */
  const PARTES = {
    estado: { objetivos: [800, 700, 500], huecos: [0, 0, 20], L: 12, bloques: [0, 1, 4] },
    comunidad: { objetivos: [800, 580, 500], huecos: [0, 0, 20], L: 12, bloques: [2, 3, 5] }
  };
  const PRUEBAS = ['N3-01', 'N0-02', 'N1-24'];  // las tres entradas de CB-01, en el orden de `pp` (exportar_corpus.py)

  function expandirTramos(largos) { const g = []; largos.forEach((n, k) => { for (let i = 0; i < n; i++) g.push(k); }); return g; }
  function rangoDe(r) { if (!r) return null; const o = {}; for (const k in r) o[Number(k)] = r[k]; return o; }

  // Tramos de grupo: cuerdas seguidas con el mismo grupo (sin grupos, todo el khipu es un tramo)
  function gruposInfo(valores, grupos) {
    const n = valores.length, out = [];
    for (let i = 0; i < n; i++) {
      if (i === 0 || (grupos && String(grupos[i]) !== String(grupos[i - 1]))) out.push({ desde: i, hasta: i });
      else out[out.length - 1].hasta = i;
    }
    out.forEach(g => {
      let t = 0, vac = 0;
      for (let i = g.desde; i <= g.hasta; i++) { if (valores[i] == null) vac++; else t += valores[i]; }
      g.n = g.hasta - g.desde + 1; g.total = t; g.completo = vac === 0 && t > 0;
    });
    return out;
  }
  // El tramo de m elementos seguidos con mayor suma de `clave` (si hay m o menos, todos)
  function tramoMayor(lista, m, clave) {
    if (lista.length <= m) return lista.slice();
    let mejor = -Infinity, ini = 0;
    for (let i = 0; i + m <= lista.length; i++) {
      let s = 0; for (let j = i; j < i + m; j++) s += clave(lista[j]);
      if (s > mejor) { mejor = s; ini = i; }
    }
    return lista.slice(ini, ini + m);
  }

  /* Lo que se busca: el «perfil» de la entrada. Con el modelo completo, el plan es null (= la cadena N3-01 de
     comparar.js); con una parte del modelo (`parte` = «estado» o «comunidad»), la cadena corta de PARTES. */
  function perfilEntrada(ent, parte) {
    const info = gruposInfo(ent.valores, ent.grupos);
    const comp = tramoMayor(info.filter(g => g.completo), MAX_GRUPOS, g => g.total);
    const pt = ent.modelo && PARTES[parte] ? PARTES[parte] : null;
    let plan = null, bloques;
    if (pt) {
      plan = { objetivos: pt.objetivos.slice(), huecos: pt.huecos.slice(), L: pt.L };
      bloques = pt.bloques.map((j, k) => ({ desde: C.FICHA.bloques[j][0], hasta: C.FICHA.bloques[j][1], objetivo: pt.objetivos[k], lado: parte }));
    } else if (ent.modelo) {
      bloques = C.FICHA.bloques.map(([d, h], k) => ({ desde: d, hasta: h, objetivo: C.PARAM.objetivos[k], lado: LADO[k + 1] }));
    } else {
      bloques = comp.map(g => ({ desde: g.desde, hasta: g.hasta, objetivo: g.total, lado: 'neutro' }));
      if (comp.length) plan = {
        objetivos: comp.map(g => g.total),
        huecos: comp.map((g, k) => k === 0 ? 0 : Math.max(HUECO, g.desde - comp[k - 1].hasta - 1)),
        L: Math.max(L_BASE, ...comp.map(g => g.n))
      };
    }
    const tam = tramoMayor(info, MAX_GRUPOS, g => g.n).map(g => g.n);
    return { modelo: !!ent.modelo, parte: pt ? parte : 'todo', plan, bloques, K: bloques.length,
      totales: comp.map(g => g.total), tamanos: tam, info };
  }
  // Lo que hace falta del otro khipu para proporciones y grupos (una sola vez por khipu)
  function prepararKhipu(k) {
    if (!k.info) k.info = gruposInfo(k.valores, k.grupos);
    if (!k.totComp) k.totComp = k.info.filter(g => g.completo).map(g => g.total);
    if (!k.tamanos) k.tamanos = k.info.map(g => g.n);
    return k;
  }
  function desviacion(x) {
    const n = x.length, me = x.reduce((a, b) => a + b, 0) / n;
    let s = 0; for (const v of x) s += (v - me) * (v - me);
    return Math.sqrt(s / (n - 1));
  }
  // Devuelve {v, escala}: los puntos y la escala de la mejor ventana (exp de la media de los log-cocientes: 0,5 = a la mitad)
  function proporcionesDet(T, M) {
    const m = T.length;
    if (m < MIN_PROP) return null;
    if (M.length < m) return { v: 0, escala: null };
    let mejor = Infinity, escala = null;
    for (const s of [M, M.slice().reverse()]) for (let j = 0; j + m <= s.length; j++) {
      const d = new Array(m);
      for (let i = 0; i < m; i++) d[i] = Math.log(Math.max(s[j + i], 0.5)) - Math.log(T[i]);
      const D = desviacion(d);
      if (D < mejor) { mejor = D; escala = Math.exp(d.reduce((a, b) => a + b, 0) / m); }
    }
    return { v: 100 * Math.exp(-mejor), escala };
  }
  function proporciones(T, M) { const r = proporcionesDet(T, M); return r ? r.v : null; }
  function estructura(S, Z) {
    const m = S.length;
    if (m < 2) return null;
    if (Z.length < m) return 0;
    let mejor = Infinity;
    for (const s of [Z, Z.slice().reverse()]) for (let j = 0; j + m <= s.length; j++) {
      let a = 0; for (let i = 0; i < m; i++) a += Math.abs(Math.log((S[i] + 1) / (s[j + i] + 1)));
      if (a / m < mejor) mejor = a / m;
    }
    return 100 * Math.exp(-mejor);
  }
  // Las sumas: nudo por objetivo, «firme» (cuerdas con nudos), «posible» (depende de cuerdas sin nudos) o null
  function sumasEnOrden(perfil, k) {
    if (!perfil.modelo && !perfil.plan) return null;
    const res = C.comparar(k.valores, k.grupos, k.rango, perfil.plan || undefined);
    const ev = res.evaluable ? res[res.mejor].evidencia : [];
    const nudos = [];
    for (let b = 1; b <= perfil.K; b++) {
      const x = ev.find(e => e.bloque === b);
      nudos.push(x && x.encontrado ? (x.n_vacios ? 'posible' : 'firme') : null);
    }
    const enc = nudos.filter(Boolean).length;
    return { res, nudos, K: perfil.K, enc, firmes: nudos.filter(x => x === 'firme').length, puntos: 100 * enc / perfil.K };
  }
  function palabra(v) { return v == null ? null : v >= UMBRAL.muy ? 'muy' : v >= UMBRAL.algo ? 'algo' : 'poco'; }
  function compararKhipu(perfil, k) {
    prepararKhipu(k);
    const sumas = sumasEnOrden(perfil, k);
    const pr = proporcionesDet(perfil.totales, k.totComp), prop = pr ? pr.v : null, grup = estructura(perfil.tamanos, k.tamanos);
    const cuentan = [sumas ? sumas.puntos : null, prop, grup].filter(v => v != null);
    const total = cuentan.length ? cuentan.reduce((a, b) => a + b, 0) / cuentan.length : null;
    return { sumas, prop, escala: pr ? pr.escala : null, grup, total, n: cuentan.length, palabra: palabra(total) };
  }

  /* «Por qué no parece casualidad» (solo con el modelo completo): la prueba de CB-01 con el p más chico (con empate, en el
     orden N3-01, N0-02, N1-24) y si su cadena aparece entera. `enc3`: las sumas encontradas de las 6 de N3-01 (las del
     navegador, iguales a Python); para N0-02, `ce` = los bloques encontrados de su cadena corta (Estado o comunidad).
     Devuelve la clave del texto largo (detalle) y la del corto (lista). */
  function razonCasual(k, enc3) {
    if (!k || !k.pp) return null;
    let j = -1;
    k.pp.forEach((p, i) => { if (p != null && (j < 0 || p < k.pp[j])) j = i; });
    if (j < 0) return null;
    const r = { prueba: PRUEBAS[j], p: k.pp[j], cadena: j === 1 ? k.cc || null : null };
    if (j === 0) { r.entera = enc3 === C.PARAM.objetivos.length; r.clave = r.entera ? 'r_n3' : 'r_n3_cerca'; r.corta = 'rc_n3'; }
    else if (j === 1) {
      r.entera = k.ce === 3;
      r.clave = r.cadena ? (r.entera ? 'r_n0_' : 'r_n0_cerca_') + r.cadena : 'r_n0_x';
      r.corta = r.cadena ? 'rc_n0_' + r.cadena : 'rc_n0_x';
    } else { r.entera = null; r.clave = 'r_n1'; r.corta = 'rc_n1'; }
    return r;
  }
  /* «Probabilidad de que el azar lo iguale»: el p de CB-01 (las 3 pruebas combinadas con el método de Cauchy, miles de
     barajadas en Python) en %, con 2 cifras significativas; por debajo de 0,01 %, «< 0,01 %». */
  function porcentajeAzar(p, lang) {
    if (p == null) return null;
    const es = lang !== 'en', v = 100 * p, signo = es ? ' %' : '%';
    if (v < 0.01) return (es ? '< 0,01' : '< 0.01') + signo;
    const r = v >= 10 ? Math.round(v) : Number(v.toPrecision(2));
    const s = r.toFixed(r >= 10 ? 0 : Math.max(0, 1 - Math.floor(Math.log10(r))));
    return (es ? s.replace('.', ',') : s) + signo;
  }

  /* El color como patrón (regla 7): el color de cada tramo que coincide (el más frecuente de sus cuerdas, sin el color
     de las «manchas» tras «:»; con empate, el que llega primero), numerado por orden de aparición (1, 2, 1…). Se compara
     de a pares: ¿los dos khipus coinciden en si dos tramos son del mismo color o no? Hacen falta 2 tramos con color en
     los dos. Devuelve { v: 0 a 100, a: patrón de la entrada, b: patrón del otro, n: tramos } o null. */
  function patronColor(perfil, ent, k, sumas) {
    if (!sumas || !ent.colores || !k.colores || !sumas.res.evaluable) return null;
    const ev = sumas.res[sumas.res.mejor].evidencia.filter(b => b.encontrado);
    const dom = (cols, a, b) => {
      const n = {}; let mejor = null;
      for (let i = a; i <= b; i++) {
        if (cols[i] == null) continue;
        const c = String(cols[i]).split(/[:\-%|]/)[0];
        n[c] = (n[c] || 0) + 1;
        if (mejor == null || n[c] > n[mejor]) mejor = c;
      }
      return mejor;
    };
    const pares = ev.map(b => { const pb = perfil.bloques[b.bloque - 1]; return pb ? [dom(ent.colores, pb.desde, pb.hasta), dom(k.colores, b.desde, b.hasta)] : [null, null]; })
      .filter(([x, y]) => x != null && y != null);
    if (pares.length < 2) return null;
    let iguales = 0, total = 0;
    for (let i = 0; i < pares.length; i++) for (let j = i + 1; j < pares.length; j++) {
      total++; if ((pares[i][0] === pares[j][0]) === (pares[i][1] === pares[j][1])) iguales++;
    }
    const patron = xs => { const v = {}; return xs.map(x => (v[x] = v[x] || Object.keys(v).length + 1)); };
    return { v: 100 * iguales / total, a: patron(pares.map(p => p[0])), b: patron(pares.map(p => p[1])), n: pares.length };
  }

  // «Afinar la búsqueda»: región (region() de herramientas/vf01.py, ya en los datos) y tamaño (±50 % de las cuerdas)
  function pasaFiltros(k, ent, F) {
    if (F.region && F.region !== 'todas' && (k.region || 'sin dato') !== F.region) return false;
    if (F.tamano === 'parecido') { const n = ent.valores.length, m = k.valores.length; if (m < 0.5 * n || m > 1.5 * n) return false; }
    return true;
  }

  /* N0-20 (quipu_lab/parecido.py, sumas_de_otras): una cuerda con valor > 0 igual a la suma de un grupo completo de 2 o
     más cuerdas con valor (al menos 2 distintas de 0): el resto de su propio grupo o un grupo vecino. */
  function sumasDeOtras(valores, grupos) {
    const gr = gruposInfo(valores, grupos), de = new Array(valores.length);
    gr.forEach((g, i) => { for (let j = g.desde; j <= g.hasta; j++) de[j] = i; });
    const completo = idx => idx.length >= 2 && idx.every(i => valores[i] != null) && idx.filter(i => valores[i] > 0).length >= 2;
    const suma = idx => idx.reduce((a, i) => a + valores[i], 0);
    const rango = (a, b) => { const o = []; for (let i = a; i <= b; i++) o.push(i); return o; };
    const out = [];
    valores.forEach((v, k) => {
      if (v == null || v <= 0) return;
      const g = de[k], propios = rango(gr[g].desde, gr[g].hasta).filter(i => i !== k);
      if (completo(propios) && Math.abs(suma(propios) - v) < 1e-9) out.push({ cuerda: k, valor: v, tipo: 'mismo_grupo', sumandos: propios });
      for (const h of [g - 1, g + 1]) {
        if (h < 0 || h >= gr.length) continue;
        const idx = rango(gr[h].desde, gr[h].hasta);
        if (completo(idx) && Math.abs(suma(idx) - v) < 1e-9) out.push({ cuerda: k, valor: v, tipo: 'grupo_vecino', sumandos: idx });
      }
    });
    return out;
  }

  // Los khipus donde se busca: los 448 del reto (datos-corpus.js + p y top 5 de datos-real.js) y los 71 externos
  function khipusCorpus(DC, DD) {
    if (!DC) return [];
    const fichas = {};
    ((DD && DD.parecido && DD.parecido.fichas) || []).forEach(f => { fichas[f.unidad_id] = f; });
    return DC.quipus.map(q => {
      const f = fichas[q.u] || {};
      return { id: q.u, codigo: q.qu, alias: q.al, museo: q.mu, procedencia: q.pr, region: q.rg || null, externo: false,
        valores: q.v, grupos: expandirTramos(q.g), colores: q.c.map(i => i < 0 ? null : DC.colores[i]), rango: rangoDe(q.r),
        etiquetas: q.p || null, p: f.p_valor ?? null, top5: f.puesto_final != null && f.puesto_final <= 5 ? f.puesto_final : null,
        pp: q.pp || null, cc: q.cc || null, ce: q.ce ?? null,
        n_sumas_otras: f.n_sumas_de_otras ?? null, ficha: f };
    });
  }
  function khipusExternos(DX) {
    if (!DX) return [];
    const ix = Object.fromEntries(DX.columnas_cuerda.map((c, i) => [c, i]));
    return DX.externos.map(e => {
      const cs = e.cuerdas, valores = cs.map(f => f[ix.valor] == null ? null : f[ix.valor]);
      let g = -1; const grupos = cs.map((f, i) => { if (i === 0 || f[ix.borde_grupo]) g++; return g; });
      const U = C.topeU(valores), rango = {}; let hay = false;
      cs.forEach((f, i) => {
        if (valores[i] != null) return;
        const lo = f[ix.valor_min] ?? 0, hi = f[ix.valor_max] ?? U;
        if (lo !== 0 || hi !== U) { rango[i] = [lo, hi]; hay = true; }
      });
      return { id: e.unidad_id, codigo: e.codigo_kfg, alias: e.alias, museo: e.museo, procedencia: e.procedencia, region: e.region || null, externo: true,
        valores, grupos, colores: cs.map(f => f[ix.color]), rango: hay ? rango : null, etiquetas: cs.map(f => f[ix.posicion]),
        p: e.p_valor ?? null, top5: null, n_sumas_otras: (e.sumas_de_otras || []).length, parecidoPy: e.parecido };
    });
  }
  function entradaModelo() {
    const F = C.FICHA;
    return { modelo: true, id: 'modelo', codigo: 'QU10001', valores: F.valores.slice(), grupos: F.grupos.slice(), colores: F.colores.slice(), rango: null, etiquetas: null };
  }

  const nucleo = { MAX_GRUPOS, UMBRAL, CASUAL, PARTES, PRUEBAS, expandirTramos, rangoDe, gruposInfo, tramoMayor, perfilEntrada, prepararKhipu,
    proporciones, proporcionesDet, estructura, sumasEnOrden, compararKhipu, palabra, razonCasual, porcentajeAzar, patronColor, pasaFiltros,
    sumasDeOtras, khipusCorpus, khipusExternos, entradaModelo };
  if (typeof module !== 'undefined' && module.exports) module.exports = nucleo;
  if (!raiz || typeof document === 'undefined') return;
  raiz.PiBot = nucleo;

  /* ======================================================================================================
     2. Interfaz (solo en el navegador)
     ====================================================================================================== */
  const Dib = raiz.Dibujo, esc = Dib.esc;
  const DC = raiz.DATOS_CORPUS, DD = raiz.DEMO_DATOS, DX = raiz.DEMO_EXTERNOS;
  const FOTOS = raiz.DATOS_FOTOS || {}, ENLACES = raiz.DATOS_FOTOS_ENLACES || {};
  const RGB = Object.assign({}, (DX && DX.colores_rgb) || {}, (DD && DD.colores_rgb) || {}, (DC && DC.rgb) || {});
  const TODOS = khipusCorpus(DC, DD).concat(khipusExternos(DX));
  const N_RETO = TODOS.filter(k => !k.externo).length, N_EXT = TODOS.length - N_RETO;
  const Q = new URLSearchParams(location.search);
  const guardar = (k, v) => { try { localStorage.setItem('pibot-' + k, v); } catch (e) { /* sin almacenamiento */ } };
  const leer = (k, d) => { try { return localStorage.getItem('pibot-' + k) || d; } catch (e) { return d; } };

  const TX = {
    es: {
      sub: 'comparador de khipus', docs: 'Documentación', tu: 'Tu khipu',
      e_modelo: 'Modelo de Huánuco', e_modelo_s: 'Alejo Rojas · 1549',
      e_corpus: 'Elegir un khipu del corpus', e_corpus_s: '{r} del reto · {x} externos',
      e_pegar: 'Pegar mi khipu', e_pegar_s: 'valores o CSV',
      buscar: '▶ Buscar parecidos', otra: 'Buscar de nuevo',
      pie_modelo: 'Modelo de Alejo Rojas (Huánuco, 1549) · {n} cuerdas · {k} sumas',
      pie_k: '{c} · {n} cuerdas · {k} sumas de grupos',
      a_modelo: 'Alejo Rojas convirtió en khipu la cuenta que los señores chupaychu declararon en 1549: Estado 800 · 700 · 500 y comunidad 800 · 580 · 500. PiBot busca esas sumas, en ese orden, en otros khipus.',
      a_otro: 'PiBot busca, en orden, las sumas de los grupos completos de tu khipu (todas sus cuerdas con nudos), hasta 8 grupos.',
      ph_buscar: 'Escribe un código o un alias', nada: 'Ninguno con ese código o alias.', cambiar: 'cambiar',
      l_valores: 'Valores de las cuerdas, en orden', ph_valores: '400, 400, 150, -, 200 …', ay_valores: 'vacío o «-» = cuerda sin nudos',
      l_grupos: 'Grupos (opcional)', ph_grupos: '1, 1, 2, 2, 2 …', b_csv: 'Cargar CSV', b_ficha: 'Probar con la ficha de Huánuco',
      tu_pegado: 'Tu khipu', csv_de: 'CSV: {f}',
      err_valor: 'No entiendo «{token}» (cuerda {pos}).', err_grupos: 'Hay {n} grupos para {m} cuerdas.',
      err_csv_col: 'El CSV necesita una columna «valor».', err_csv_vacio: 'El CSV está vacío.',
      sin_sumas: 'Hace falta al menos un grupo con todas sus cuerdas con nudos.', pocas: 'Hacen falta al menos 3 cuerdas con nudos.',
      contando: '{h} / {t} khipus', listo: '{t} khipus comparados en tu navegador, en {s}', listo_sin: '{t} khipus comparados en tu navegador', menos_s: 'menos de {s} s',
      ley: 'cada cuerda es un khipu · más larga, más parecida', ley_n: '· número = top 5', kk_abrir: 'ver ▾', kk_cerrar: 'plegar ▴',
      ext: 'externos',
      t_seis: 'del reto tienen las {K} sumas', t_seis_e: 'del reto tienen las 3 sumas del Estado', t_seis_c: 'del reto tienen las 3 sumas de la comunidad', t_seis_x: '+ {x} externos',
      t_casual: 'del reto: el azar los iguala menos de 1 vez en 100', t_museo: 'para revisar en el museo',
      t_muy: 'con parecido de 75 o más', t_todas: 'con todas las sumas de tu khipu', t_total: 'khipus comparados',
      a_resumen: 'Las 6 sumas: 800 · 700 · 800 · 580 · 500 · 500, en orden, como en el modelo (cálculo en tu navegador). «Menos de 1 vez en 100»: el programa de Python barajó miles de veces las cuerdas de cada khipu; entre 448 algunos salen así por azar, así que ninguno es prueba fuerte.',
      a_resumen_k: 'Parecido = promedio de tres comparaciones con tu khipu: sumas en orden, proporciones entre los totales de los grupos y tamaño de los grupos.',
      respuesta: 'Respuesta del reto', mencion: 'Mención', por_m: 'Por qué es una mención', explorar: 'Explorar por parecido',
      los_demas: 'Los demás, ordenados por parecido', por_parecido: 'Ordenados por parecido', externo_kfg: 'externo · KFG',
      m_1: '{v} de parecido · {n} cuerdas · {e} tramos, {f} con valores registrados.', m_2: 'Puesto {u} por p (p = {p}).',
      m_3: 'Su q de {q} no pasa el filtro de {c} que se usó para elegir a los candidatos.',
      m_4: 'En un khipu largo caben más tramos: de las {n} fichas del reto que reúnen las {K} sumas (mediana de {m} cuerdas), solo {b} tienen p ≤ {c}.',
      m_4_1: 'En un khipu largo caben más tramos: de las {n} fichas del reto que reúnen las {K} sumas (mediana de {m} cuerdas), solo 1 tiene p ≤ {c}.',
      m_5: 'Viene de Inkawasi, un archivo estudiado como contabilidad de almacén (Urton y Chu, 2015).',
      c_khipu: 'Khipu', c_par: 'Parecido', c_cas: 'Probabilidad de que el azar lo iguale', de_comp: 'de {n} comparaciones',
      a_par: 'Promedio de tres comparaciones (sumas en orden, proporciones de los grupos, tamaño de los grupos), de 0 a 100. 75 o más es una posible variante, nunca «el mismo khipu». Cada nudo del cordón es una suma: lleno, coincide; hueco, coincidiría si las cuerdas sin nudos valieran lo justo.',
      a_cas: 'Si barajamos sus cuerdas miles de veces, un parecido así o mayor sale 1 de cada N veces («1 en N»). Mientras más chico, menos probable que sea casualidad. Lo calcula el motor de Python (prueba de barajado; las 3 pruebas combinadas con el método de Cauchy).',
      a_cas_k: 'Si barajamos sus cuerdas miles de veces, un parecido así o mayor sale 1 de cada {n} veces ({pc}). Mientras más chico, menos probable que sea casualidad. Lo calcula el motor de Python (prueba de barajado; las 3 pruebas combinadas con el método de Cauchy).',
      a_cas_ext: 'Externo del Khipu Field Guide: la misma prueba, pero no entra al ranking.',
      a_cas_otro: 'Sin prueba de azar: solo el modelo de Huánuco tiene la prueba de barajado.',
      a_cas_sin: 'Este khipu no tiene prueba de barajado (muy pocas cuerdas con nudos).',
      a_cas_parte: 'La prueba de barajado es del modelo completo (las 6 sumas, la cadena corta y la posición): con solo una parte del modelo no vale.',
      porque_cas: 'Por qué no parece casualidad', a_razon: 'Es la prueba con el p más chico de las tres del cálculo de casualidad ({prueba}: p = {p}). Compara el khipu tal como está con miles de barajadas de sus mismas cuerdas.',
      r_n3: 'sus 6 sumas aparecen en orden', r_n3_cerca: 'en su orden, sus cuerdas se acercan a las 6 sumas más que barajadas',
      r_n0_estado: 'su cadena del Estado (800 · 700 · 500) aparece en orden', r_n0_comunidad: 'su cadena de la comunidad (800 · 580 · 500) aparece en orden',
      r_n0_cerca_estado: 'en su orden, sus cuerdas se acercan a la cadena del Estado (800 · 700 · 500) más que barajadas',
      r_n0_cerca_comunidad: 'en su orden, sus cuerdas se acercan a la cadena de la comunidad (800 · 580 · 500) más que barajadas',
      r_n0_x: 'en su orden, sus cuerdas se acercan a una cadena corta del modelo más que barajadas',
      r_n1: 'sus cortes caen justo donde el khipu tiene espacios entre grupos (la posición)',
      rc_n3: 'por cómo se acercan sus sumas a las del modelo', rc_n0_estado: 'por la cadena del Estado', rc_n0_comunidad: 'por la cadena de la comunidad', rc_n0_x: 'por una cadena corta', rc_n1: 'por la posición de sus cortes',
      pivote: 'Buscar parecidos a este khipu', pivote_c: 'buscar parecidos',
      afinar: 'Afinar la búsqueda', f_parte: 'Parte del modelo', f_todo: 'Todo', f_estado: 'Solo lo estatal', f_comunidad: 'Solo lo local',
      f_region: 'Región', f_todas: 'Todas', f_Lima: 'Costa central (Lima)', f_Ica: 'Costa sur (Ica)', f_otra: 'Otras', 'f_sin dato': 'Sin dato',
      f_tamano: 'Tamaño', f_todos: 'Todos', f_parecido: 'Parecido al mío (±50 % de cuerdas)',
      f_costa: 'En la costa, Rojas recomienda mirar solo lo local', f_aplicar: 'Mirar solo lo local', f_ninguno: 'Ningún khipu pasa los filtros.',
      p_color: 'Colores: mismo patrón', p_color_casi: 'Colores: patrón parecido', p_color_poco: 'Colores: otro patrón',
      p_color_no: 'Colores: sin datos', a_color: 'Compara el color de cada tramo que coincide como patrón (color 1, 2, 1…), nunca por su nombre: los colores de la ficha los asignó Rojas. {e}: {a}; este khipu: {b}.',
      a_color_no: 'Hacen falta 2 tramos que coincidan, con color registrado en los dos khipus.',
      uno_en: '1 en {n}',
      top5: 'top 5', externo: 'externo', ver: 'Ver ▸', mas: 'Ver más ▾',
      volver: '‹ Volver a resultados', info: 'Información del khipu', parecidos: 'Khipus parecidos',
      i_museo: 'Museo', i_proc: 'Procedencia', i_cuerdas: 'Cuerdas', i_par: 'Parecido', i_sumas: 'Sumas en orden', i_prop: 'Proporciones de los grupos',
      i_grup: 'Tamaño de los grupos', i_cas: '¿Casualidad?', i_otras: 'Cuerdas que valen la suma de otras', i_top5: 'Top 5 oficial',
      v_muy: 'muy parecidas', v_algo: 'parecidas', v_poco: 'distintas', v_no: 'no se puede comparar',
      a_sumas: 'Cada nudo es una suma de tu khipu, en orden. Lleno: coincide con cuerdas con nudos. Hueco: coincidiría si las cuerdas sin nudos valieran lo justo. Error permitido: 10 %.',
      a_prop: 'Compara las proporciones entre los totales de los grupos, sin importar la escala: {v} de 100 (D = {d}).',
      a_grup: 'Compara cuántas cuerdas tiene cada grupo: {v} de 100.',
      a_no: 'Hacen falta al menos 4 grupos completos (para proporciones) o 2 grupos (para tamaños).',
      a_otras: 'Una cuerda que vale la suma de un grupo entero, el vecino o el resto del suyo, como un total.',
      a_top5: 'Los 5 que el programa de Python eligió entre los 448 del reto, con tres búsquedas. Ninguno es prueba fuerte.',
      a_cas_p: 'p = {p}, de miles de barajadas del programa de Python ({fuente}).', fuente_reto: 'CB-01', fuente_ext: 'KFG, mismo camino; no entra al ranking',
      cand: 'Candidato {n}', no_ranking: 'externo · no entra al ranking', ninguna: 'ninguna', otras_n: '{n}: cuerda {c} = {s}',
      k_modelo: 'Coinciden {k} de las {K} sumas del modelo', k_otro: 'Coinciden {k} de las {K} sumas de tu khipu',
      k_pos1: '1 más coincidiría si las cuerdas sin nudos valieran lo justo', k_pos: '{n} más coincidirían si las cuerdas sin nudos valieran lo justo',
      k_mirar: 'Qué mirar en el museo: cuerdas {a}', k_mirar1: 'Qué mirar en el museo: cuerda {a}', k_donde: 'Las sumas están en las cuerdas {a} a {b}', k_0: 'No coincide ninguna suma',
      foto: 'Foto', lectura: 'Lectura de PiBot', sin_foto: 'sin foto abierta', ver_museo: 'ver en el museo ↗', fuente: 'fuente ↗',
      tu_arriba: 'este khipu', abajo_modelo: 'modelo de Huánuco', abajo_tu: 'tu khipu', espejado: '(leído al revés)',
      anterior: 'Anterior', siguiente: 'Siguiente', sin_datos: 'Faltan los datos (demo/datos/datos-corpus.js).',
      lado_estado: 'Estado', lado_comunidad: 'Comunidad', s_coincide: 'coincide', s_casi: 'casi', s_podria: 'podría', s_no: 'no aparece',
      completo_k: 'Ver el khipu completo', solo_tramo: 'Ver solo el tramo', tramo: '{c} · cuerdas {a} a {b}',
      lado: 'Lado a lado', fotos: 'Fotos', sin_fotos: 'sin foto abierta de estos khipus',
      ampliar_q: '¿Quieres ampliar la comparación?', ampliar_b: '+ {x} khipus del Khipu Field Guide',
      porque: 'Por qué se parecen', cand_top: 'Candidato {n} · Top 5',
      p_sumas: '{n} de {K} sumas, en orden', p_sumas0: 'Ninguna suma en orden',
      p_pos1: '+1 suma posible', p_pos: '+{n} sumas posibles',
      a_pos1: '1 suma más coincidiría si las cuerdas sin nudos valieran lo justo.', a_posn: '{n} sumas más coincidirían si las cuerdas sin nudos valieran lo justo.',
      p_prop: 'Proporción parecida', p_prop_poco: 'Proporción distinta', p_prop_no: 'Proporción: sin datos',
      d_escala: 'Escala de los totales', ec_igual: 'misma escala', a_prop_e: 'Los totales de los grupos guardan la proporción, {e}.',
      e_igual: 'a la misma escala', e_mitad: 'a la mitad de escala (×0,5)', e_doble: 'al doble de escala (×2)', e_otra: 'a otra escala (×{x})',
      p_grup: 'Grupos parecidos', p_grup_poco: 'Grupos distintos', p_grup_no: 'Grupos: sin datos',
      p_otras1: '1 suma de otras', p_otras: '{n} sumas de otras', p_otras0: 'Ninguna suma de otras',
      a_otras1: 'La cuerda {c} vale la suma de otras.', a_otrasn: '{n} cuerdas valen la suma de otras; la primera es la cuerda {c}.',
      a_pos: 'Las cuerdas sin nudos pueden ser un dato que se perdió: en el museo se puede mirar si tienen nudos.',
      st_si: 'sí', st_firme: 'firme', st_medias: 'a medias', st_posible: 'posible', st_no: 'no coincide', st_nohay: 'no hay', st_sd: 'sin datos',
      datos: 'Datos de la comparación', d_par: 'El parecido ({v}) es el promedio de:', d_sumas: 'Sumas en orden ({n} de {K})',
      d_cortes: 'Cortes de la cadena donde cambia el grupo', d_de: '{a} de {b}'
    },
    en: {
      sub: 'khipu comparator', docs: 'Documentation', tu: 'Your khipu',
      e_modelo: 'Huánuco model', e_modelo_s: 'Alejo Rojas · 1549',
      e_corpus: 'Pick a khipu from the corpus', e_corpus_s: '{r} challenge · {x} external',
      e_pegar: 'Paste my khipu', e_pegar_s: 'values or CSV',
      buscar: '▶ Find similar khipus', otra: 'Search again',
      pie_modelo: 'Model by Alejo Rojas (Huánuco, 1549) · {n} cords · {k} sums',
      pie_k: '{c} · {n} cords · {k} group sums',
      a_modelo: 'Alejo Rojas turned into a khipu the account the Chupaychu lords declared in 1549: State 800 · 700 · 500 and community 800 · 580 · 500. PiBot looks for those sums, in that order, in other khipus.',
      a_otro: 'PiBot looks, in order, for the sums of the complete groups of your khipu (all cords with knots), up to 8 groups.',
      ph_buscar: 'Type a code or an alias', nada: 'No khipu with that code or alias.', cambiar: 'change',
      l_valores: 'Cord values, in order', ph_valores: '400, 400, 150, -, 200 …', ay_valores: 'empty or "-" = cord without knots',
      l_grupos: 'Groups (optional)', ph_grupos: '1, 1, 2, 2, 2 …', b_csv: 'Load CSV', b_ficha: 'Try the Huánuco record',
      tu_pegado: 'Your khipu', csv_de: 'CSV: {f}',
      err_valor: 'I cannot read "{token}" (cord {pos}).', err_grupos: 'There are {n} groups for {m} cords.',
      err_csv_col: 'The CSV needs a "value" column.', err_csv_vacio: 'The CSV is empty.',
      sin_sumas: 'At least one group with knots on all its cords is needed.', pocas: 'At least 3 cords with knots are needed.',
      contando: '{h} / {t} khipus', listo: '{t} khipus compared in your browser, in {s}', listo_sin: '{t} khipus compared in your browser', menos_s: 'less than {s} s',
      ley: 'each cord is a khipu · longer = more similar', ley_n: '· number = top 5', kk_abrir: 'show ▾', kk_cerrar: 'fold ▴',
      ext: 'external',
      t_seis: 'challenge khipus have the {K} sums', t_seis_e: 'challenge khipus have the 3 State sums', t_seis_c: 'challenge khipus have the 3 community sums', t_seis_x: '+ {x} external',
      t_casual: 'challenge khipus: chance matches them less than once in 100', t_museo: 'to check at the museum',
      t_muy: 'with similarity of 75 or more', t_todas: 'with all the sums of your khipu', t_total: 'khipus compared',
      a_resumen: 'The 6 sums: 800 · 700 · 800 · 580 · 500 · 500, in order, as in the model (computed in your browser). "Less than once in 100": the Python program shuffled the cords of each khipu thousands of times; among 448 some look like this by chance, so none is strong evidence.',
      a_resumen_k: 'Similarity = average of three comparisons with your khipu: sums in order, proportions between group totals and group sizes.',
      respuesta: 'Answer to the challenge', mencion: 'Mention', por_m: 'Why it is a mention', explorar: 'Explore by similarity',
      los_demas: 'The others, sorted by similarity', por_parecido: 'Sorted by similarity', externo_kfg: 'external · KFG',
      m_1: '{v} similarity · {n} cords · {e} stretches, {f} with recorded values.', m_2: 'Rank {u} by p (p = {p}).',
      m_3: 'Its q of {q} does not pass the {c} filter used to choose the candidates.',
      m_4: 'A long khipu has room for more stretches: of the {n} challenge records that hold the {K} sums (median {m} cords), only {b} have p ≤ {c}.',
      m_4_1: 'A long khipu has room for more stretches: of the {n} challenge records that hold the {K} sums (median {m} cords), only 1 has p ≤ {c}.',
      m_5: 'It comes from Inkawasi, an archive studied as storehouse accounting (Urton and Chu, 2015).',
      c_khipu: 'Khipu', c_par: 'Similarity', c_cas: 'Probability that chance matches it', de_comp: 'of {n} comparisons',
      a_par: 'Average of three comparisons (sums in order, group proportions, group sizes), from 0 to 100. 75 or more is a possible variant, never "the same khipu". Each knot of the cord is a sum: filled, it matches; hollow, it would match if the knotless cords had the right value.',
      a_cas: 'If we shuffle its cords thousands of times, a match like this or bigger comes up once every N times ("1 in N"). The smaller it is, the less likely it is chance. Computed by the Python engine (shuffle test; the 3 tests combined with the Cauchy method).',
      a_cas_k: 'If we shuffle its cords thousands of times, a match like this or bigger comes up once every {n} times ({pc}). The smaller it is, the less likely it is chance. Computed by the Python engine (shuffle test; the 3 tests combined with the Cauchy method).',
      a_cas_ext: 'External khipu from the Khipu Field Guide: the same test, but it is not in the ranking.',
      a_cas_otro: 'No chance test: only the Huánuco model has the shuffle test.',
      a_cas_sin: 'This khipu has no shuffle test (too few cords with knots).',
      a_cas_parte: 'The shuffle test belongs to the whole model (the 6 sums, the short chain and the position): with only one part of the model it does not apply.',
      porque_cas: 'Why it does not look like chance', a_razon: 'It is the test with the smallest p of the three in the chance computation ({prueba}: p = {p}). It compares the khipu as it is with thousands of shuffles of its own cords.',
      r_n3: 'its 6 sums appear in order', r_n3_cerca: 'in their order, its cords come closer to the 6 sums than when shuffled',
      r_n0_estado: 'its State chain (800 · 700 · 500) appears in order', r_n0_comunidad: 'its community chain (800 · 580 · 500) appears in order',
      r_n0_cerca_estado: 'in their order, its cords come closer to the State chain (800 · 700 · 500) than when shuffled',
      r_n0_cerca_comunidad: 'in their order, its cords come closer to the community chain (800 · 580 · 500) than when shuffled',
      r_n0_x: 'in their order, its cords come closer to a short chain of the model than when shuffled',
      r_n1: 'its cuts fall right where the khipu has spaces between groups (position)',
      rc_n3: 'because of how close its sums come to the model’s', rc_n0_estado: 'because of the State chain', rc_n0_comunidad: 'because of the community chain', rc_n0_x: 'because of a short chain', rc_n1: 'because of the position of its cuts',
      pivote: 'Find khipus similar to this one', pivote_c: 'find similar',
      afinar: 'Refine the search', f_parte: 'Part of the model', f_todo: 'All', f_estado: 'State only', f_comunidad: 'Local only',
      f_region: 'Region', f_todas: 'All', f_Lima: 'Central coast (Lima)', f_Ica: 'South coast (Ica)', f_otra: 'Others', 'f_sin dato': 'No data',
      f_tamano: 'Size', f_todos: 'All', f_parecido: 'Like mine (±50% of cords)',
      f_costa: 'On the coast, Rojas recommends looking only at the local part', f_aplicar: 'Local only', f_ninguno: 'No khipu passes the filters.',
      p_color: 'Colours: same pattern', p_color_casi: 'Colours: similar pattern', p_color_poco: 'Colours: different pattern',
      p_color_no: 'Colours: no data', a_color: 'Compares the colour of each matching stretch as a pattern (colour 1, 2, 1…), never by its name: the colours of the record were assigned by Rojas. {e}: {a}; this khipu: {b}.',
      a_color_no: 'It needs 2 matching stretches, with colours recorded in both khipus.',
      uno_en: '1 in {n}',
      top5: 'top 5', externo: 'external', ver: 'View ▸', mas: 'Show more ▾',
      volver: '‹ Back to results', info: 'Khipu information', parecidos: 'Similar khipus',
      i_museo: 'Museum', i_proc: 'Provenance', i_cuerdas: 'Cords', i_par: 'Similarity', i_sumas: 'Sums in order', i_prop: 'Group proportions',
      i_grup: 'Group sizes', i_cas: 'Chance?', i_otras: 'Cords worth the sum of others', i_top5: 'Official top 5',
      v_muy: 'very similar', v_algo: 'similar', v_poco: 'different', v_no: 'cannot be compared',
      a_sumas: 'Each knot is one sum of your khipu, in order. Filled: matches with knotted cords. Hollow: would match if the knotless cords had the right value. Allowed error: 10%.',
      a_prop: 'Compares the proportions between group totals, whatever the scale: {v} out of 100 (D = {d}).',
      a_grup: 'Compares how many cords each group has: {v} out of 100.',
      a_no: 'It needs at least 4 complete groups (proportions) or 2 groups (sizes).',
      a_otras: 'A cord worth the sum of a whole group, the neighbouring one or the rest of its own, like a total.',
      a_top5: 'The 5 chosen by the Python program among the 448 challenge khipus, with three searches. None is strong evidence.',
      a_cas_p: 'p = {p}, from thousands of shuffles by the Python program ({fuente}).', fuente_reto: 'CB-01', fuente_ext: 'KFG, same path; not in the ranking',
      cand: 'Candidate {n}', no_ranking: 'external · not in the ranking', ninguna: 'none', otras_n: '{n}: cord {c} = {s}',
      k_modelo: '{k} of the {K} sums of the model match', k_otro: '{k} of the {K} sums of your khipu match',
      k_pos1: '1 more would match if the knotless cords had the right value', k_pos: '{n} more would match if the knotless cords had the right value',
      k_mirar: 'What to check at the museum: cords {a}', k_mirar1: 'What to check at the museum: cord {a}', k_donde: 'The sums are in cords {a} to {b}', k_0: 'No sum matches',
      foto: 'Photo', lectura: 'PiBot reading', sin_foto: 'no open photo', ver_museo: 'see at the museum ↗', fuente: 'source ↗',
      tu_arriba: 'this khipu', abajo_modelo: 'Huánuco model', abajo_tu: 'your khipu', espejado: '(read backwards)',
      anterior: 'Previous', siguiente: 'Next', sin_datos: 'Data missing (demo/datos/datos-corpus.js).',
      lado_estado: 'State', lado_comunidad: 'Community', s_coincide: 'matches', s_casi: 'close', s_podria: 'could', s_no: 'not found',
      completo_k: 'See the whole khipu', solo_tramo: 'See only the stretch', tramo: '{c} · cords {a} to {b}',
      lado: 'Side by side', fotos: 'Photos', sin_fotos: 'no open photo of these khipus',
      ampliar_q: 'Do you want to widen the comparison?', ampliar_b: '+ {x} khipus from the Khipu Field Guide',
      porque: 'Why they are alike', cand_top: 'Candidate {n} · Top 5',
      p_sumas: '{n} of {K} sums, in order', p_sumas0: 'No sum in order',
      p_pos1: '+1 possible sum', p_pos: '+{n} possible sums',
      a_pos1: '1 more sum would match if the knotless cords had the right value.', a_posn: '{n} more sums would match if the knotless cords had the right value.',
      p_prop: 'Similar proportions', p_prop_poco: 'Different proportions', p_prop_no: 'Proportions: no data',
      d_escala: 'Scale of the totals', ec_igual: 'same scale', a_prop_e: 'Group totals keep the proportion, {e}.',
      e_igual: 'at the same scale', e_mitad: 'at half scale (×0.5)', e_doble: 'at double scale (×2)', e_otra: 'at another scale (×{x})',
      p_grup: 'Groups of similar size', p_grup_poco: 'Groups of different size', p_grup_no: 'Groups: no data',
      p_otras1: '1 sum of others', p_otras: '{n} sums of others', p_otras0: 'No sum of others',
      a_otras1: 'Cord {c} is worth the sum of others.', a_otrasn: '{n} cords are worth the sum of others; the first is cord {c}.',
      a_pos: 'Knotless cords may be lost data: at the museum one can check whether they have knots.',
      st_si: 'yes', st_firme: 'firm', st_medias: 'partly', st_posible: 'possible', st_no: 'does not match', st_nohay: 'none', st_sd: 'no data',
      datos: 'Comparison data', d_par: 'The similarity ({v}) is the average of:', d_sumas: 'Sums in order ({n} of {K})',
      d_cortes: 'Chain cuts where the group changes', d_de: '{a} of {b}'
    }
  };

  const E = {
    lang: Q.get('lang') || leer('lang', 'es'), tipo: 'modelo', elegido: null, busca: '',
    pegar: { valores: '', grupos: '', colores: null, origen: null },
    fase: 'inicio', res: [], hechos: 0, ms: 0, orden: null, filas: 10, ayuda: {}, vista: 'lista', actual: 0, imagen: null, parec: {},
    filtros: { parte: 'todo', region: 'todas', tamano: 'todos' }, afinar: false, kkAbierto: false, rastro: [], primera: true
  };
  ['parte', 'region', 'tamano'].forEach(f => { if (Q.get(f)) E.filtros[f] = Q.get(f); });  // también para las capturas
  if (Q.get('afinar')) E.afinar = true;
  if (!TX[E.lang]) E.lang = 'es';
  function t(clave, vars) {
    let s = TX[E.lang][clave]; if (s == null) s = clave;
    return String(s).replace(/\{(\w+)\}/g, (m, k) => (vars && vars[k] != null ? vars[k] : m));
  }
  function fmt(x, dec = 0) {
    if (x == null || Number.isNaN(x)) return '—';
    let [ent, fr] = Math.abs(x).toFixed(dec).split('.');
    if (ent.length > 3) ent = ent.replace(/\B(?=(\d{3})+(?!\d))/g, E.lang === 'es' ? ' ' : ',');
    return (x < 0 ? '−' : '') + ent + (fr ? (E.lang === 'es' ? ',' : '.') + fr : '');
  }
  // «1 en 570»: con dos cifras significativas; p con dos cifras significativas
  function unoEn(p) { if (p == null || p <= 0) return '—'; const n = 1 / p, e = 10 ** Math.max(0, Math.floor(Math.log10(n)) - 1); return fmt(Math.round(n / e) * e); }
  function pSig(p) { if (p == null) return '—'; if (p >= 0.995) return fmt(p, 2); return fmt(p, Math.max(2, -Math.floor(Math.log10(p)) + 1)); }
  // El tiempo, bien redondeado: «0,2 s», «1,3 s»; por debajo de 0,1 s, «menos de 0,1 s»
  const duracion = ms => ms < 95 ? t('menos_s', { s: fmt(0.1, 1) }) : fmt(ms / 1000, ms < 9950 ? 1 : 0) + ' s';
  // Lado de un bloque (1…K) para el color: Estado o comunidad con el modelo; neutro con otra entrada
  const ladoB = (perfil, b) => perfil.modelo && perfil.bloques[b - 1] ? perfil.bloques[b - 1].lado : 'neutro';

  /* ---------- la entrada ---------- */
  function entradaActual() {
    if (E.tipo === 'modelo') return entradaModelo();
    if (E.tipo === 'corpus') return E.elegido ? TODOS.find(k => k.id === E.elegido) || null : null;
    const lv = C.leerValores(E.pegar.valores);
    if (lv.error) return { error: lv.error };
    if (!lv.valores.length) return null;
    const grupos = C.leerGrupos(E.pegar.grupos);
    if (grupos && grupos.length !== lv.valores.length) return { error: { clave: 'err_grupos', n: grupos.length, m: lv.valores.length } };
    if (lv.valores.filter(v => v != null).length < C.PARAM.minConValor) return { error: { clave: 'pocas' } };
    const colores = E.pegar.colores && E.pegar.colores.length === lv.valores.length ? E.pegar.colores : null;
    return { id: 'pegado', codigo: t('tu_pegado'), valores: lv.valores, grupos, colores, rango: null, etiquetas: null };
  }
  const textoError = e => t(e.clave, { pos: e.pos, token: esc(e.token || ''), n: e.n, m: e.m });

  /* ---------- dibujos ---------- */
  function canonDe(colores) {
    const visto = {};
    return (colores || []).map(c => { if (c == null) return -1; const k = String(c).split(/[:\-%|]/)[0]; if (!(k in visto)) visto[k] = Object.keys(visto).length; return visto[k]; });
  }
  function cuerdasDe(k) {
    const n = k.valores.length, col = k.colores || new Array(n).fill(null), can = canonDe(col);
    return k.valores.map((v, i) => ({ valor: v, color: col[i], canon: can[i], grupo: k.grupos ? k.grupos[i] : 0, etiqueta: k.etiquetas ? k.etiquetas[i] : i + 1 }));
  }
  const etiqueta = (k, i) => (k.etiquetas ? k.etiquetas[i] : i + 1);
  // Bloques de la entrada (sus sumas) para el dibujo
  function bloquesEntrada(perfil, conEstado) {
    return perfil.bloques.map((b, k) => {
      const hay = !conEstado || conEstado[k];
      return { desde: b.desde, hasta: b.hasta, lado: b.lado, clave: 'b' + (k + 1), estado: hay ? 'ok' : 'falta', tenue: false,
        texto: `${hay ? 'Σ ' : '? · '}${fmt(b.objetivo)}` };
    });
  }
  /* Cuerdas finas sobre papel (borde fino para que se vean las blancas), con los nudos de dibujo.js.
     cs: [{valor, color, grupo, etiqueta}]; op: paso (px por cuerda), alto, k (radio del nudo), etiquetas, cada (número cada
     tantas cuerdas), bloques [{desde, hasta, lado, texto, tenue}] subrayados debajo, marca [a, b] (tramo resaltado). */
  function cuerdasPapel(cs, op) {
    const paso = op.paso, n = cs.length, xs = [];
    let x = 4 + paso / 2;
    for (let i = 0; i < n; i++) { if (i > 0 && cs[i].grupo !== cs[i - 1].grupo) x += paso * 0.9; xs.push(x); x += paso; }
    const W = Math.ceil(x + 4), top = 10, conB = op.bloques && op.bloques.length, pie = (op.etiquetas ? 16 : 4) + (conB ? 30 : 6);
    const H = op.alto, L = H - top - pie, k = op.k || Math.max(2.2, Math.min(4.3, paso * 0.3));
    let s = '';
    if (op.marca) { const [a, b] = op.marca; s += `<rect x="${xs[a] - paso / 2}" y="2" width="${xs[b] - xs[a] + paso}" height="${L + top + 4}" rx="3" class="cp-marca"/>`; }
    let ini = 0;
    for (let i = 1; i <= n; i++) if (i === n || cs[i].grupo !== cs[i - 1].grupo) { s += `<path d="M${xs[ini] - paso * .45} ${top}H${xs[i - 1] + paso * .45}" class="cp-principal"/>`; ini = i; }
    const gap = Math.ceil(22 / paso); let ultimo = -99;
    cs.forEach((c, i) => {
      const col = Dib.colorDe(c, RGB, 'real'), xi = xs[i], vacio = c.valor == null, y1 = top + 1, y2 = top + L;
      s += `<line x1="${xi}" y1="${y1}" x2="${xi}" y2="${y2}" class="cp-borde"/><line x1="${xi}" y1="${y1}" x2="${xi}" y2="${y2}" stroke="${col.a}" class="cp-cuerda"${vacio ? ' stroke-dasharray="3 3"' : ''}/>`;
      if (col.b && !vacio) s += `<line x1="${xi}" y1="${y1}" x2="${xi}" y2="${y2}" stroke="${col.b}" class="cp-cuerda" stroke-dasharray="3 3"/>`;
      if (!vacio) s += Dib.nudos(xi, top, L, c.valor, k, RGB[String(c.color).split(/[:\-%|]/)[0]] || '#d3d3d3');
      const quiere = !op.cada || op.cada <= 1 || i === 0 || i === n - 1 || Number(c.etiqueta) % op.cada === 0;
      if (op.etiquetas && quiere && (i - ultimo >= gap || (i === n - 1 && i - ultimo >= gap))) { ultimo = i; s += `<text x="${xi}" y="${top + L + 12}" text-anchor="middle" class="cp-num">${esc(c.etiqueta)}</text>`; }
    });
    (op.bloques || []).forEach(b => {
      const xa = xs[b.desde] - paso * .4, xb = xs[b.hasta] + paso * .4, y = top + L + (op.etiquetas ? 19 : 7);
      s += `<path d="M${xa} ${y}H${xb}" class="cp-sub ${b.lado}${b.tenue ? ' tenue' : ''}"/>`;
      if (b.texto) s += `<text x="${(xa + xb) / 2}" y="${y + 15}" text-anchor="middle" class="cp-blq">${esc(b.texto)}</text>`;
    });
    return `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" class="cp" role="img" aria-label="${esc(op.aria || '')}">${s}</svg>`;
  }
  function dibujoEntrada(ent, perfil) {
    const n = ent.valores.length, cambios = ent.grupos ? ent.grupos.filter((g, i) => i > 0 && String(g) !== String(ent.grupos[i - 1])).length : 0;
    const paso = Math.max(5, Math.min(34, 1010 / (n + 0.9 * cambios + 0.6)));
    const bl = perfil.bloques.map(b => ({ desde: b.desde, hasta: b.hasta, lado: perfil.modelo ? b.lado : 'neutro', texto: 'Σ ' + fmt(b.objetivo) }));
    return `<div class="yp-scroll">${cuerdasPapel(cuerdasDe(ent), { paso, alto: 230, etiquetas: true, cada: n > 60 ? 10 : 1, bloques: bl, aria: ent.codigo || '' })}</div>`;
  }
  /* «Lado a lado»: los 2 khipus de frente. Una columna por suma, en el orden de la entrada: arriba las cuerdas de tu khipu
     que forman esa suma, al medio el número, abajo las cuerdas del khipu elegido que la forman (o «no aparece»). Debajo,
     el tramo del khipu elegido donde están las coincidencias, con cada suma subrayada y numerada. Sin arcos. */
  function celda(cs, a, b) {
    const m = b - a + 1;
    return cuerdasPapel(cs.slice(a, b + 1), { paso: Math.max(7, Math.min(16, 118 / m)), alto: 118, k: 3.1, etiquetas: true, cada: m > 8 ? 5 : 1 });
  }
  function ladoALado(r) {
    const perfil = E.perfil, k = r.k, s = r.c.sumas, ent = E.ent, csE = cuerdasDe(ent);
    const res = s ? s.res : null, inv = !!(res && res.mejor === 'invertida');
    let csK = cuerdasDe(k); const n = csK.length;
    let ev = res && res.evaluable ? res[res.mejor].evidencia : [];
    if (inv) { csK = csK.slice().reverse(); ev = ev.map(b => Object.assign({}, b, { desde: n - 1 - b.hasta, hasta: n - 1 - b.desde })); }
    const lado = b => ladoB(perfil, b);
    const fila = (cls, et, celdas) => `<div class="yp-gr-et ${cls}">${et}</div>` + celdas.join('');
    const estados = perfil.bloques.map((pb, i) => {
      const b = ev.find(e => e.bloque === i + 1);
      return { pb, b, e: !b || !b.encontrado ? 'no' : b.n_vacios ? 'podria' : b.suma === b.objetivo ? 'coincide' : 'casi' };
    });
    const arriba = estados.map(({ pb }, i) => `<div class="yp-gr-c dib ${lado(i + 1)}">${celda(csE, pb.desde, pb.hasta)}</div>`);
    const medio = estados.map(({ pb, e }) => `<div class="yp-gr-c medio ${e}"><b>${fmt(pb.objetivo)}</b>${perfil.modelo ? `<span class="lado ${pb.lado}">${t('lado_' + pb.lado)}</span>` : ''}</div>`);
    const abajo = estados.map(({ b, e }) => `<div class="yp-gr-c dib ${e}">${e === 'no' ? '<span class="yp-col-vacia"></span>' : celda(csK, b.desde, b.hasta)}</div>`);
    const pie = estados.map(({ b, e }) => `<div class="yp-gr-c pie ${e}"><span class="suma">${e === 'no' ? '' : `Σ ${fmt(b.suma, b.suma % 1 ? 1 : 0)}${b.n_vacios ? ' + ?' : ''}`}</span><span class="pal">${t('s_' + e)}</span></div>`);
    const grid = `<div class="yp-grid" style="--k:${perfil.K}">${fila('', esc(perfil.modelo ? t('abajo_modelo') : t('abajo_tu')), arriba)}${fila('', '', medio)}${fila('', esc(k.codigo), abajo)}${fila('', '', pie)}</div>`;
    const enc = ev.filter(b => b.encontrado), usa = enc.length ? enc : ev;
    let tramo = '';
    if (usa.length) {
      const a0 = Math.max(0, Math.min(...usa.map(b => b.desde)) - 3), b0 = Math.min(n - 1, Math.max(...usa.map(b => b.hasta)) + 3);
      const bl = (d) => usa.map(b => ({ desde: b.desde - d, hasta: b.hasta - d, lado: lado(b.bloque), tenue: !b.encontrado, texto: String(b.bloque) }));
      let svg;
      if (E.completo) svg = cuerdasPapel(csK, { paso: Math.max(5, Math.min(16, 880 / n)), alto: 170, etiquetas: true, cada: n > 40 ? 10 : 1, marca: [a0, b0], bloques: bl(0), aria: k.codigo });
      else {
        const m = b0 - a0 + 1;
        svg = cuerdasPapel(csK.slice(a0, b0 + 1), { paso: m > 60 ? 15 : Math.max(15, Math.min(28, 880 / (m * 1.1))), alto: 190, etiquetas: true, cada: m > 40 ? 5 : 1, bloques: bl(a0), aria: k.codigo });
      }
      const ea = csK[a0].etiqueta, eb = csK[b0].etiqueta;
      tramo = `<div class="yp-tramo-cab"><span>${t('tramo', { c: esc(k.codigo), a: ea, b: eb })}${inv ? ' ' + t('espejado') : ''}</span>
        <button type="button" class="yp-link" data-accion="completo">${t(E.completo ? 'solo_tramo' : 'completo_k')}</button></div><div class="yp-scroll">${svg}</div>`;
    }
    return grid + tramo;
  }
  // El cordón: una cuerda corta con un nudo por suma (lleno = firme, hueco = posible, marca sola = no coincide)
  function cordon(nudos, perfil, op = {}) {
    if (!nudos) return '<span class="yp-cordon-no">—</span>';
    const K = nudos.length, r = op.r || 4, paso = op.paso || 13, W = 2 * r + 6 + paso * (K - 1), H = 2 * r + 6;
    let s = `<svg class="yp-cordon" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true"><line x1="0" y1="${H / 2}" x2="${W}" y2="${H / 2}" class="c-linea"/>`;
    nudos.forEach((e, k) => {
      const x = r + 3 + k * paso, col = perfil.modelo ? `var(--${ladoB(perfil, k + 1)})` : 'var(--nudo)';
      if (e === 'firme') s += `<circle cx="${x}" cy="${H / 2}" r="${r}" fill="${col}"/>`;
      else if (e === 'posible') s += `<circle cx="${x}" cy="${H / 2}" r="${r - 0.8}" fill="var(--fondo-nudo)" stroke="${col}" stroke-width="1.6"/>`;
      else s += `<line x1="${x}" y1="${H / 2 - r * .6}" x2="${x}" y2="${H / 2 + r * .6}" class="c-marca"/>`;
    });
    return s + '</svg>';
  }
  /* El khipu de khipus: una cuerda fina por khipu, más larga cuanto más se parece (sin nudos: nada de campo de puntos);
     el top 5 en claro y con su número, los externos en un grupo aparte. Abierto: dos filas (unos 90 px); plegado: una
     sola línea baja. */
  function khipuDeKhipus(abierto) {
    const lista = E.lista, W = 1100, filas = abierto && lista.length > 60 ? 2 : 1, porFila = Math.ceil(lista.length / filas) || 1;
    const alto = abierto ? 28 : 14, top = abierto ? 13 : 9, sep = 16, hueco = 2;
    const H = top + filas * alto + (filas - 1) * sep + 3;
    let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(t('contando', { h: E.hechos, t: lista.length }))}">`;
    for (let f = 0; f < filas; f++) {
      const ini = f * porFila, fin = Math.min(lista.length, ini + porFila), y0 = top + f * (alto + sep);
      const n = fin - ini, paso = (W - 20 - Math.ceil(n / 10) * hueco - 8) / porFila;
      let x = 10;
      const xs = [];
      for (let i = ini; i < fin; i++) { if (i > ini && (i - ini) % 10 === 0) x += hueco; if (i > ini && lista[i].externo && !lista[i - 1].externo) x += 8; xs.push(x + paso / 2); x += paso; }
      s += `<path d="M6 ${y0}H${Math.min(W - 6, x + 4)}" class="kk-principal"/>`;
      for (let i = ini; i < fin; i++) {
        const r = E.porId[lista[i].id], cx = xs[i - ini];
        if (abierto && lista[i].externo && (i === 0 || !lista[i - 1].externo)) s += `<text x="${cx - 2}" y="${y0 - 4}" class="kk-et">${t('ext')}</text>`;
        if (!r) continue;
        const k = r.k, alta = k.top5 != null, largo = 2 + (alto - 3) * Math.max(0, Math.min(100, r.c.total || 0)) / 100;
        s += `<g class="kk-c${alta ? ' alta' : ''}" data-accion="ir-id" data-id="${esc(k.id)}"><title>${esc(k.codigo)}${r.c.total != null ? ' · ' + fmt(r.c.total) : ''}</title><rect x="${cx - paso / 2}" y="${y0}" width="${paso}" height="${alto}" fill="transparent"/>`;
        s += `<line x1="${cx}" y1="${y0}" x2="${cx}" y2="${(y0 + largo).toFixed(1)}"/>`;
        if (alta && abierto) s += `<text x="${cx}" y="${y0 - 3}" text-anchor="middle" class="kk-top">${k.top5}</text>`;
        s += '</g>';
      }
    }
    return s + '</svg>';
  }
  function bloqueKK() {
    const listo = E.fase === 'listo', abierto = !listo || E.kkAbierto;
    const boton = listo ? `<button type="button" class="yp-link" data-accion="kk">${t(abierto ? 'kk_cerrar' : 'kk_abrir')}</button>` : '';
    const top = E.perfil && E.perfil.modelo && abierto ? ' ' + t('ley_n') : '';
    return `<div class="yp-kk${abierto ? '' : ' plegado'}" id="yp-kk"><div class="yp-kk-dib">${khipuDeKhipus(abierto)}</div><p class="yp-ley">${t('ley')}${top} ${boton}</p></div>`;
  }

  /* ---------- buscar (de verdad, en tandas, para que el khipu de khipus se llene a la vista) ---------- */
  function buscar(sinMover) {
    const t0 = performance.now();  // el tiempo que se muestra va desde el clic hasta el último resultado
    const ent = entradaActual();
    if (!ent || ent.error) return;
    const perfil = perfilEntrada(ent, E.filtros.parte);
    if (!perfil.modelo && !perfil.plan && perfil.totales.length < 4 && perfil.tamanos.length < 2) { E.avisoEntrada = 'sin_sumas'; pintar(); return; }
    E.ent = ent; E.perfil = perfil; E.parec = {}; E.ampliado = false; E.completo = false;
    E.lista = TODOS.filter(k => !k.externo && k.id !== ent.id && pasaFiltros(k, ent, E.filtros));  // primero solo los 448 del reto
    E.res = []; E.porId = {}; E.hechos = 0; E.ms = 0; E.fase = 'buscando'; E.filas = 10; E.kkAbierto = false;
    // La «Respuesta del reto» (candidatos y mención) solo con el modelo completo; si no, o con ?orden=parecido, todo va
    // por parecido desde el principio. Al terminar se ven solo las filas de la respuesta (6) o, sin ella, 10.
    E.orden = conP() && Q.get('orden') !== 'parecido' ? 'reto' : 'parecido';
    pintar();
    procesar(t0, () => { E.fase = 'listo'; ordenar(); E.filas = nRespuesta() || 10; pintar(); despuesDeBuscar(); });
    const r = document.getElementById('resultados'); if (r && r.scrollIntoView && !Q.get('buscar') && !sinMover) r.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
  /* Procesa de verdad lo que falta de E.lista (desde E.hechos), en tandas de unos 12 ms de cálculo, y deja pintar entre
     una y otra para que el khipu de khipus se llene a la vista. Al final suma a E.ms el tiempo real desde t0 (el clic):
     cálculo, tandas y dibujo. */
  function procesar(t0, alFinal) {
    const paso = () => {
      const corte = performance.now() + 12;
      do {
        const k = E.lista[E.hechos];
        if (!k) break;
        const r = { k, c: compararKhipu(E.perfil, k) };
        E.res.push(r); E.porId[k.id] = r; E.hechos++;
      } while (E.hechos < E.lista.length && performance.now() < corte);
      if (E.hechos < E.lista.length) { pintarProgreso(); setTimeout(paso, 0); }
      else { E.ms += performance.now() - t0; alFinal(); }
    };
    setTimeout(paso, 0);
  }
  // «¿Quieres ampliar la comparación?»: se suman los 71 externos del KFG a la misma lista (y su tiempo, al de la búsqueda)
  function ampliar() {
    const t0 = performance.now();
    if (E.ampliado || E.fase !== 'listo') return;
    E.ampliado = true; E.parec = {}; E.fase = 'buscando';
    E.lista = E.lista.concat(TODOS.filter(k => k.externo && k.id !== E.ent.id && pasaFiltros(k, E.ent, E.filtros)));
    pintar();
    // los externos van a la parte «por parecido», con su etiqueta del KFG: la exploración se abre para que se vean
    procesar(t0, () => { E.fase = 'listo'; ordenar(); E.filas = Math.max(E.filas, nRespuesta() + 10); pintar(); });
  }
  const porP = (a, b) => (a.k.p ?? 2) - (b.k.p ?? 2) || a.k.codigo.localeCompare(b.k.codigo);
  const porParecido = (a, b) => (b.c.total ?? -1) - (a.c.total ?? -1) || ((b.c.sumas || {}).enc || 0) - ((a.c.sumas || {}).enc || 0) || porP(a, b);
  const esMencion = k => !k.externo && k.top5 == null && !!k.ficha && k.ficha.puesto === MENCION_PUESTO;
  /* El orden de E.ord (propuesta 3 de Codex, PROPUESTAS_CODEX_PIBOT.md). Con el modelo completo (E.orden «reto»), primero
     la «Respuesta del reto» (los 5 candidatos por su número y la mención) y después todos los demás por parecido; si no,
     todo por parecido. Siempre UNA sola lista con todos los khipus: la tira, las flechas, el teclado y la red
     (abrirPorId de pibot-red.js) la recorren entera, aunque en la tabla se vea solo una parte. */
  function ordenar() {
    const todos = E.res.slice().sort(porParecido);
    if (E.orden !== 'reto') { E.ord = todos; return; }
    const cand = todos.filter(r => r.k.top5 != null).sort((a, b) => a.k.top5 - b.k.top5), men = todos.filter(r => esMencion(r.k));
    E.ord = cand.concat(men, todos.filter(r => r.k.top5 == null && !esMencion(r.k)));
  }
  // Cuántas filas del principio de E.ord son de la «Respuesta del reto» (con el filtro de familia de la red, pueden ser menos)
  function nRespuesta() {
    if (E.orden !== 'reto' || !E.ord) return 0;
    let n = 0;
    while (n < E.ord.length && (E.ord[n].k.top5 != null || esMencion(E.ord[n].k))) n++;
    return n;
  }

  /* ---------- pantallas ---------- */
  const ayudaBtn = (clave, etiq) => `<button type="button" class="yp-q" data-accion="ayuda" data-v="${clave}" aria-expanded="${E.ayuda[clave] ? 'true' : 'false'}" aria-label="${esc(etiq || '?')}">?</button>`;
  const ayudaTxt = (clave, texto) => E.ayuda[clave] ? `<p class="yp-ayuda">${texto}</p>` : '';
  /* El parecido: un número de 0 a 100 con su barra fina (sin palabras). `c`: el resultado de compararKhipu; con una
     entrada que no es el modelo, en letra chica, de cuántas comparaciones es el promedio. */
  const numPar = (v, c, perfil) => v == null ? '<span class="yp-cas-no">—</span>'
    : `<span class="yp-par"><b>${fmt(v)}</b><span class="yp-barra"><i style="width:${Math.round(Math.max(0, Math.min(100, v)))}%"></i></span>${c && perfil && !perfil.modelo ? `<small class="yp-de">${t('de_comp', { n: c.n })}</small>` : ''}</span>`;
  // «Probabilidad de que el azar lo iguale»: el p de CB-01 (o el del KFG, en un externo), solo con el modelo completo
  const conP = () => !!(E.perfil && E.perfil.modelo && E.perfil.parte === 'todo');
  const ayudaProb = () => !E.perfil || !E.perfil.modelo ? 'a_cas_otro' : E.perfil.parte !== 'todo' ? 'a_cas_parte' : 'a_cas';
  const valorAzar = p => `<b class="yp-prob">${porcentajeAzar(p, E.lang)}</b> <span class="yp-unoen">· ${t('uno_en', { n: unoEn(p) })}</span>`;
  // «Por qué no parece casualidad», solo si el p de CB-01 es ≤ 0,01 (el azar lo iguala menos de 1 vez en 100)
  function razonDe(r) {
    if (!conP() || r.k.p == null || r.k.p > CASUAL) return null;
    return razonCasual(r.k, r.c.sumas ? r.c.sumas.enc : null);
  }
  function celdaProb(r) {
    const p = conP() ? r.k.p : null;
    if (p == null) return '<span class="yp-cas-no">—</span>';
    const rz = razonDe(r), nota = rz ? t(rz.corta) : r.k.externo ? t('no_ranking') : '';
    return valorAzar(p) + (nota ? `<span class="yp-razon-c">${nota}</span>` : '');
  }

  function cabecera() {
    return `<header class="yp-cab">
      <a class="yp-marca" href="index.html"><b>PIBOT</b><span>${t('sub')}</span></a>
      <nav class="yp-nav"><span class="yp-idioma"><button type="button" data-accion="lang" data-v="es" aria-pressed="${E.lang === 'es'}">ES</button><button type="button" data-accion="lang" data-v="en" aria-pressed="${E.lang === 'en'}">EN</button></span>
      <a href="documentacion.html${E.lang === 'en' ? '?lang=en' : ''}" class="yp-enlace">${t('docs')}</a></nav></header>`;
  }

  function pantallaEntrada() {
    const ent = entradaActual(), b = (v, tit, sub) => `<button type="button" class="yp-ent" data-accion="tipo" data-v="${v}" aria-pressed="${E.tipo === v}"><b>${tit}</b><span>${sub}</span></button>`;
    let extra = '';
    if (E.tipo === 'corpus') {
      if (E.elegido && ent) extra = `<p class="yp-elegido"><b>${esc(ent.codigo)}</b>${ent.alias ? ' · ' + esc(ent.alias) : ''}${ent.museo ? ' · ' + esc(ent.museo.split(',')[0]) : ''}${ent.externo ? ` <span class="yp-tag">${t('externo')}</span>` : ''} <button type="button" class="yp-link" data-accion="cambiar">${t('cambiar')}</button></p>`;
      else {
        const q = E.busca.trim().toLowerCase();
        const m = q ? TODOS.filter(k => (k.codigo || '').toLowerCase().includes(q) || (k.alias || '').toLowerCase().includes(q)).slice(0, 8) : [];
        extra = `<div class="yp-buscador"><input id="yp-busca" type="search" autocomplete="off" spellcheck="false" placeholder="${esc(t('ph_buscar'))}" value="${esc(E.busca)}">
          ${q ? (m.length ? `<ul class="yp-opciones">${m.map(k => `<li><button type="button" data-accion="elegir" data-id="${esc(k.id)}"><b>${esc(k.codigo)}</b>${k.alias ? ' · ' + esc(k.alias) : ''} <span>${esc((k.museo || '').split(',')[0])}${k.externo ? ' · ' + t('externo') : ''}</span></button></li>`).join('')}</ul>` : `<p class="yp-nota">${t('nada')}</p>`) : ''}</div>`;
      }
    } else if (E.tipo === 'pegar') {
      extra = `<div class="yp-pegar">
        <label>${t('l_valores')}<textarea id="yp-valores" spellcheck="false" placeholder="${esc(t('ph_valores'))}">${esc(E.pegar.valores)}</textarea><span class="yp-nota">${t('ay_valores')}</span></label>
        <label>${t('l_grupos')}<textarea id="yp-grupos" spellcheck="false" placeholder="${esc(t('ph_grupos'))}">${esc(E.pegar.grupos)}</textarea></label>
        <div class="yp-pegar-b"><label class="yp-sec" tabindex="0" id="yp-csv-l">${t('b_csv')}<input type="file" id="yp-csv" accept=".csv,.tsv,.txt,text/csv" hidden></label>
        <button type="button" class="yp-sec" data-accion="ficha">${t('b_ficha')}</button>${E.pegar.origen ? `<span class="yp-nota">${esc(E.pegar.origen)}</span>` : ''}</div></div>`;
    }
    let dib = '', pie = '';
    if (ent && ent.error) dib = `<p class="yp-error">${textoError(ent.error)}</p>`;
    else if (ent) {
      const perfil = perfilEntrada(ent, E.filtros.parte);
      dib = `<figure class="yp-papel yp-entrada">${dibujoEntrada(ent, perfil)}</figure>`;
      pie = ent.modelo
        ? `<p class="yp-pie"><span class="sw estado"></span>${E.lang === 'es' ? 'Estado' : 'State'} 800 · 700 · 500 <span class="sw comunidad"></span>${E.lang === 'es' ? 'Comunidad' : 'Community'} 800 · 580 · 500 <span class="yp-sep">·</span> ${t('pie_modelo', { n: ent.valores.length, k: perfil.K })} ${ayudaBtn('modelo')}</p>${ayudaTxt('modelo', t('a_modelo'))}`
        : `<p class="yp-pie">${t('pie_k', { c: esc(ent.codigo), n: fmt(ent.valores.length), k: perfil.K })} ${ayudaBtn('otro')}</p>${ayudaTxt('otro', t('a_otro'))}`;
      if (!perfil.modelo && !perfil.plan) pie += `<p class="yp-error">${t('sin_sumas')}</p>`;
    }
    const listo = E.fase !== 'inicio';
    return `<section class="yp-paso" aria-labelledby="yp-tu">${rastro()}<h2 id="yp-tu" class="yp-et">${t('tu')}</h2>
      <div class="yp-entradas">${b('modelo', t('e_modelo'), t('e_modelo_s'))}${b('corpus', t('e_corpus'), t('e_corpus_s', { r: N_RETO, x: N_EXT }))}${b('pegar', t('e_pegar'), t('e_pegar_s'))}</div>
      ${extra}${dib}${pie}
      <div class="yp-accion"><button type="button" class="${listo ? 'yp-sec' : 'yp-prim'}" data-accion="buscar" ${ent && !ent.error ? '' : 'disabled'}>${listo ? t('otra') : t('buscar')}</button>${botonAfinar(ent)}</div>
      ${filaFiltros(ent)}</section>`;
  }
  // El rastro de las búsquedas anteriores («‹ Modelo de Huánuco › <código>»), para volver después de «Buscar parecidos a este»
  function rastro() {
    if (!E.rastro.length) return '';
    return `<nav class="yp-rastro">${E.rastro.map((r, j) => `<button type="button" class="yp-link" data-accion="rastro" data-j="${j}">${j === 0 ? '‹ ' : ''}${esc(r.nombre)}</button>`).join('<i>›</i>')}</nav>`;
  }
  /* «Afinar la búsqueda ▾»: un solo botón que despliega una fila con los 3 filtros. Por defecto, todo (lo que dijo Rojas).
     «Parte del modelo» solo con el modelo; si la región es la costa, una línea sugiere mirar solo lo local (regla 5). */
  const nFiltros = ent => (ent && ent.modelo && E.filtros.parte !== 'todo' ? 1 : 0) + (E.filtros.region !== 'todas' ? 1 : 0) + (E.filtros.tamano !== 'todos' ? 1 : 0);
  function botonAfinar(ent) {
    const n = nFiltros(ent);
    return `<button type="button" class="yp-link yp-afinar" data-accion="afinar" aria-expanded="${E.afinar}">${t('afinar')}${n ? ` (${n})` : ''} ${E.afinar ? '▴' : '▾'}</button>`;
  }
  function filaFiltros(ent) {
    if (!E.afinar) return '';
    const F = E.filtros;
    const grupo = (nombre, clave, ops) => `<div class="yp-filtro"><span class="et">${t(nombre)}</span><div class="yp-orden" role="group" aria-label="${esc(t(nombre))}">${ops.map(o =>
      `<button type="button" data-accion="filtro" data-f="${clave}" data-v="${o}" aria-pressed="${F[clave] === o}">${t('f_' + o)}</button>`).join('')}</div></div>`;
    let s = `<div class="yp-filtros">${ent && ent.modelo ? grupo('f_parte', 'parte', ['todo', 'estado', 'comunidad']) : ''}${grupo('f_region', 'region', ['todas', 'Lima', 'Ica', 'otra', 'sin dato'])}${grupo('f_tamano', 'tamano', ['todos', 'parecido'])}</div>`;
    if (ent && ent.modelo && (F.region === 'Lima' || F.region === 'Ica') && F.parte !== 'comunidad')
      s += `<p class="yp-sugiere">${t('f_costa')} <button type="button" class="yp-sec" data-accion="filtro" data-f="parte" data-v="comunidad">${t('f_aplicar')}</button></p>`;
    return s;
  }

  function resumen() {
    const reto = E.res.filter(r => !r.k.externo), ext = E.res.filter(r => r.k.externo);
    if (!E.res.length) return `<p class="yp-nota">${t('f_ninguno')}</p>`;
    if (E.perfil.modelo) {
      const seis = rs => rs.filter(r => r.c.sumas && r.c.sumas.enc === r.c.sumas.K).length;
      const casual = reto.filter(r => r.k.p != null && r.k.p <= CASUAL).length, museo = reto.filter(r => r.k.top5 != null).length;
      const tSeis = E.perfil.parte === 'estado' ? t('t_seis_e') : E.perfil.parte === 'comunidad' ? t('t_seis_c') : t('t_seis', { K: E.perfil.K });
      return `<div class="yp-cifras"><div><b>${fmt(seis(reto))}</b><span>${tSeis}${ext.length ? ` <i>${t('t_seis_x', { x: seis(ext) })}</i>` : ''}</span></div>
        ${conP() ? `<div><b>${fmt(casual)}</b><span>${t('t_casual')}</span></div>` : ''}<div><b>${fmt(museo)}</b><span>${t('t_museo')}</span></div>${ayudaBtn('resumen')}</div>${ayudaTxt('resumen', t('a_resumen'))}`;
    }
    const muy = E.res.filter(r => r.c.palabra === 'muy').length, todas = E.res.filter(r => r.c.sumas && r.c.sumas.enc === r.c.sumas.K).length;
    return `<div class="yp-cifras"><div><b>${fmt(muy)}</b><span>${t('t_muy')}</span></div><div><b>${fmt(todas)}</b><span>${t('t_todas')}</span></div>
      <div><b>${fmt(E.res.length)}</b><span>${t('t_total')}</span></div>${ayudaBtn('resumen')}</div>${ayudaTxt('resumen', t('a_resumen_k'))}`;
  }

  /* Las cifras de «Por qué es una mención», calculadas en el momento sobre los 448 del reto con el modelo completo (no
     sobre la búsqueda actual, que puede llevar filtros): cuántas fichas reúnen las K sumas, la mediana de sus cuerdas y
     cuántas de ellas tienen p ≤ 0,01. Una sola vez (unos 80 ms). */
  let cifrasReto = null;
  function cifrasDelReto() {
    if (cifrasReto) return cifrasReto;
    const perfil = perfilEntrada(entradaModelo(), 'todo');
    const todas = TODOS.filter(k => { if (k.externo) return false; const s = compararKhipu(perfil, k).sumas; return !!s && s.enc === s.K; });
    const ns = todas.map(k => k.valores.length).sort((a, b) => a - b), m = ns.length;
    const mediana = m ? (m % 2 ? ns[(m - 1) / 2] : (ns[m / 2 - 1] + ns[m / 2]) / 2) : 0;
    return (cifrasReto = { n: m, K: perfil.K, mediana, bajo: todas.filter(k => k.p != null && k.p <= CASUAL).length });
  }
  // «Por qué es una mención»: todo sale de los datos; lo único fijo es el corte de 0,20 del README (Q_FILTRO)
  function textoMencion(r) {
    const k = r.k, c = r.c, s = c.sumas, f = k.ficha || {}, cr = cifrasDelReto();
    const p3 = p => fmt(p, Math.max(2, -Math.floor(Math.log10(p)) + 2));  // tres cifras significativas: «0,0102»
    let x = t('m_1', { v: fmt(c.total), n: fmt(k.valores.length), e: s ? s.enc : 0, f: s ? s.firmes : 0 });
    if (f.puesto != null && k.p != null) x += ' ' + t('m_2', { u: f.puesto, p: p3(k.p) });
    if (f.q_bh != null && f.q_bh >= Q_FILTRO) x += ' ' + t('m_3', { q: fmt(f.q_bh, 3), c: fmt(Q_FILTRO, 2) });
    x += ' ' + t(cr.bajo === 1 ? 'm_4_1' : 'm_4', { n: fmt(cr.n), K: cr.K, m: fmt(cr.mediana, cr.mediana % 1 ? 1 : 0), b: cr.bajo, c: fmt(CASUAL, 2) });
    if (/inkawasi|incahuasi/i.test((k.museo || '') + ' ' + (k.procedencia || ''))) x += ' ' + t('m_5');
    return x;
  }
  /* La tabla de resultados (propuesta 3 de Codex: «¿por qué hay khipus que se parecen 86 y están más abajo?»). Con el
     modelo completo abre con la «Respuesta del reto»: los 5 candidatos y la mención, con «Por qué es una mención»;
     debajo, un solo botón, «Explorar por parecido», que muestra los demás ordenados por parecido, de 10 en 10 y sin
     número (al lado del parecido, el número parecía un puesto). Con otra entrada, todo va por parecido desde el
     principio. El título y el separador son filas de la tabla: la vista Red de pibot-red.js esconde .yp-tabla y .yp-mas. */
  function tabla() {
    const nR = nRespuesta(), vis = E.ord.slice(0, Math.max(E.filas, nR));
    const fila = (r, i) => {
      const k = r.k, s = r.c.sumas, resp = i < nR, men = resp && esMencion(k), abierta = men && !!E.ayuda.mencion;
      const lab = resp ? (men ? t('mencion') : t('cand', { n: k.top5 })) : '';
      const tag = resp ? '' : k.top5 != null ? `<span class="yp-tag top">${t('top5')}</span>` : k.externo ? `<span class="yp-tag">${t('externo_kfg')}</span>` : '';
      const por = men ? `<button type="button" class="yp-link yp-por-m" data-accion="ayuda" data-v="mencion" aria-expanded="${abierta}">${t('por_m')} ${abierta ? '▴' : '▾'}</button>` : '';
      return `<tr class="${resp ? 'yp-r' : 'yp-e'}${men ? ' yp-men' : ''}${abierta ? ' abierta' : ''}" data-accion="ver" data-i="${i}"><td class="n">${lab}</td>
        <td class="k"><b>${esc(k.codigo)}</b> ${tag}<span class="mus">${esc((k.museo || '').split(',')[0])}</span>${por}</td>
        <td class="par">${cordon(s ? s.nudos : null, E.perfil)}${numPar(r.c.total, r.c, E.perfil)}</td>
        <td class="cas">${celdaProb(r)}</td>
        <td class="ir"><button type="button" class="yp-ver" data-accion="ver" data-i="${i}">${t('ver')}</button></td></tr>`
        + (abierta ? `<tr class="yp-men-ay"><td class="n"></td><td colspan="4"><p class="yp-ayuda">${textoMencion(r)}</p></td></tr>` : '');
    };
    const tit = txt => `<tr class="yp-tit"><th colspan="5" scope="colgroup">${txt}</th></tr>`;
    const demas = vis.slice(nR);
    const cuerpo = (nR ? `<tbody>${tit(t('respuesta'))}${vis.slice(0, nR).map(fila).join('')}</tbody>` : '')
      + (demas.length ? `<tbody>${tit(t(nR ? 'los_demas' : 'por_parecido'))}${demas.map((r, j) => fila(r, nR + j)).join('')}</tbody>` : '');
    const ayudas = (E.ayuda.par ? `<tr class="yp-ayuda-fila"><td colspan="5"><p class="yp-ayuda">${t('a_par')}</p></td></tr>` : '') +
      (E.ayuda.cas ? `<tr class="yp-ayuda-fila"><td colspan="5"><p class="yp-ayuda">${t(ayudaProb())}</p></td></tr>` : '');
    // un solo botón: «Explorar por parecido» mientras se ve solo la respuesta; después, el «Ver más» de siempre
    const boton = nR && !demas.length && E.ord.length > nR ? `<button type="button" class="yp-sec" data-accion="explorar">${t('explorar')}</button>`
      : vis.length < E.ord.length ? `<button type="button" class="yp-sec" data-accion="mas">${t('mas')}</button>` : '';
    return `<table class="yp-tabla"><thead><tr><th class="n"></th><th>${t('c_khipu')}</th><th>${t('c_par')} ${ayudaBtn('par')}</th><th>${t('c_cas')} ${ayudaBtn('cas')}</th><th></th></tr>${ayudas}</thead>
      ${cuerpo}</table>${boton ? `<div class="yp-mas">${boton}</div>` : ''}`;
  }

  function pantallaResultados() {
    if (E.fase === 'inicio') return '';
    const listo = E.fase === 'listo';
    return `<section class="yp-res" id="resultados" aria-live="polite">
      ${bloqueKK()}
      <p class="yp-cont" id="yp-cont">${listo ? t(E.ms > 0 ? 'listo' : 'listo_sin', { t: fmt(E.lista.length), s: duracion(E.ms) }) : t('contando', { h: E.hechos, t: E.lista.length })}</p>
      ${listo ? resumen() + (E.res.length ? tabla() : '') : ''}
      ${listo && !E.ampliado && N_EXT ? `<p class="yp-ampliar">${t('ampliar_q')} <button type="button" class="yp-sec" data-accion="ampliar">${t('ampliar_b', { x: N_EXT })}</button></p>` : ''}</section>`;
  }
  function pintarProgreso() {
    const kk = document.querySelector('#yp-kk .yp-kk-dib'), c = document.getElementById('yp-cont');
    if (kk) kk.innerHTML = khipuDeKhipus(true);
    if (c) c.textContent = t('contando', { h: E.hechos, t: E.lista.length });
  }

  /* ---------- la vista de detalle (estilo Codex Atlanticus) ---------- */
  function fotoDe(k) { const f = FOTOS[k.id]; return f && f.length ? f[0] : null; }
  function claveArqueologo(r) {
    const s = r.c.sumas, k = r.k;
    if (!s) return '';
    if (!s.enc) return `<p class="yp-clave">${t('k_0')}</p>`;
    const partes = [t(E.perfil.modelo ? 'k_modelo' : 'k_otro', { k: s.firmes, K: s.K })];
    const pos = s.enc - s.firmes;
    if (pos) partes.push(t(pos === 1 ? 'k_pos1' : 'k_pos', { n: pos }));
    const ev = s.res[s.res.mejor].evidencia.filter(b => b.encontrado);
    const tramos = [];
    ev.filter(b => b.n_vacios).sort((x, y) => x.desde - y.desde).forEach(b => {
      const v = []; for (let i = b.desde; i <= b.hasta; i++) if (k.valores[i] == null) v.push(i);
      const a = etiqueta(k, Math.min(...v)), z = etiqueta(k, Math.max(...v));
      tramos.push({ txt: a === z ? String(a) : `${a}–${z}`, b: b.bloque });
    });
    if (tramos.length) {
      /* Cada cuerda (o tramo de cuerdas) sin nudos que hay que mirar es un botón: lleva la vista a «Lado a lado».
         data-b = el bloque de la evidencia (1…K), para el navegador de tramos. */
      const bot = tramos.map(x => `<button type="button" class="yp-link yp-cuerda" data-accion="tramo" data-b="${x.b}">${esc(x.txt)}</button>`);
      const lista = bot.length > 1 ? bot.slice(0, -1).join(', ') + (E.lang === 'es' ? ' y ' : ' and ') + bot[bot.length - 1] : bot[0];
      partes.push(t(tramos.length === 1 && !tramos[0].txt.includes('–') ? 'k_mirar1' : 'k_mirar', { a: lista }));
    } else {
      partes.push(t('k_donde', { a: etiqueta(k, Math.min(...ev.map(b => b.desde))), b: etiqueta(k, Math.max(...ev.map(b => b.hasta))) }));
    }
    return `<p class="yp-clave">${partes.map(x => `<span>${x}</span>`).join('<i>·</i>')}</p>`;
  }
  // La escala de las proporciones, en palabras («a la mitad de escala (×0,5)») o, en la línea del panel, corta («×0,5»)
  function escalaTxt(e, corta) {
    if (e == null) return '';
    if (Math.abs(Math.log(e)) < 0.05) return t(corta ? 'ec_igual' : 'e_igual');
    if (Math.abs(e - 0.5) < 0.03) return corta ? '×' + fmt(0.5, 1) : t('e_mitad');
    if (Math.abs(e - 2) < 0.1) return corta ? '×2' : t('e_doble');
    return corta ? '×' + fmt(e, e < 10 ? 2 : 0) : t('e_otra', { x: fmt(e, e < 10 ? 2 : 0) });
  }
  /* Los pictogramas de los rasgos (SVG en línea de 20 px, dibujados aquí: sin imágenes ni fuentes de íconos). Trazo en el
     color del texto; el de color, con tres colores de pibot.css. */
  const PICTO = {
    grup: '<path d="M1.5 3.5H18.5M2.5 3.5V16.5M6 3.5V16.5M14 3.5V16.5M17.5 3.5V16.5"/>',  // cuerdas en 2 grupos, con un espacio
    sumas: '<path d="M4.5 2V8.5M10 2V8.5M15.5 2V8.5"/><path d="M2.5 11Q2.5 13 4.5 13H8Q10 13 10 15.8Q10 13 12 13H15.5Q17.5 13 17.5 11"/>',  // una llave bajo varias cuerdas
    pos: '<path d="M4.5 3.5H15.5"/><path d="M10 3.5V18" stroke-linecap="butt" stroke-dasharray="2.2 2.2"/>',  // una cuerda punteada: sin nudos
    prop: '<path d="M2.5 17.5V13.5M5.1 17.5V9.5M7.7 17.5V11.5M11.2 17.5V10.5M15 17.5V3.5M18.8 17.5V7"/>',  // la misma forma a dos tamaños (×1,75)
    otras: '<path d="M3.5 3L10 10.5M10 3V10.5M16.5 3L10 10.5"/><path d="M10 10.5V18" stroke-width="2.4"/>',  // una cuerda que reúne a otras
    color: '<path d="M2 3.5H18"/><path d="M5 3.5V16.5" stroke="var(--estado)" stroke-width="2.4"/><path d="M10 3.5V16.5" stroke="var(--comunidad)" stroke-width="2.4"/><path d="M15 3.5V16.5" stroke="var(--papel)" stroke-width="2.4"/>'
  };
  const pictograma = cl => `<svg class="yp-ico" viewBox="0 0 20 20" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">${PICTO[cl]}</svg>`;
  /* El estado de un rasgo con el código del cordón (cordon()): nudo lleno = firme o sí, hueco = posible o a medias, raya
     corta = no coincide, «–» = sin datos. `pal`: la palabra del estado, para el lector de pantalla. */
  function nudoEstado(e, pal) {
    if (e === 'sd') return `<span class="yp-est sd" role="img" aria-label="${esc(pal)}">–</span>`;
    const n = e === 'lleno' ? '<circle cx="8" cy="7" r="4.5" class="n-lleno"/>' : e === 'hueco' ? '<circle cx="8" cy="7" r="3.7" class="n-hueco"/>' : '<path d="M8 2.5V11.5" class="n-raya"/>';
    return `<span class="yp-est" role="img" aria-label="${esc(pal)}"><svg viewBox="0 0 16 14" width="16" height="14" aria-hidden="true" focusable="false"><path d="M1 7H15" class="n-cuerda"/>${n}</svg></span>`;
  }
  /* Panel izquierdo «Por qué se parecen» (queja del usuario del 28-nov: «no veo bien distribuidas las letras y los
     íconos»). De arriba abajo, también en el celular: la identificación del khipu; el parecido con su cordón y una línea
     por rasgo, en dos columnas (pictograma y nudo del estado | texto corto; la explicación larga, en su «?»); la
     probabilidad de que el azar lo iguale, con «Por qué no parece casualidad»; y un solo desplegable, «Datos de la
     comparación». Lo que se mide y las cifras son las mismas de antes; solo cambia cómo se dicen. */
  function panelPorque(r) {
    const k = r.k, c = r.c, s = c.sumas, filas = [];
    const est = v => { const w = palabra(v); return w === 'muy' ? 'lleno' : w === 'algo' ? 'hueco' : 'raya'; };
    const palDe = { lleno: 'st_si', hueco: 'st_medias', raya: 'st_no', sd: 'st_sd' };
    // [rasgo (pictograma y «?»), estado, palabra del estado (null = la de siempre), texto corto, explicación larga], en el
    // orden que pidió Alejo Rojas (las notas internas del equipo, §3): 1. posición (grupos), 2. valores (sumas), 3. color, como
    // patrón (al final). Umbrales de siempre: 75 o más, lleno; de 50 a 74, hueco; menos de 50, raya.
    if (c.grup == null) filas.push(['grup', 'sd', null, t('p_grup_no'), t('a_no')]);
    else filas.push(['grup', est(c.grup), null, palabra(c.grup) === 'poco' ? t('p_grup_poco') : t('p_grup'), t('a_grup', { v: fmt(c.grup) })]);
    if (s) {
      const e = s.firmes === s.K ? 'lleno' : s.firmes ? 'hueco' : 'raya';
      filas.push(['sumas', e, e === 'lleno' ? 'st_firme' : null, s.firmes ? t('p_sumas', { n: s.firmes, K: s.K }) : t('p_sumas0'), t('a_sumas')]);
      const pos = s.enc - s.firmes;
      if (pos) filas.push(['pos', 'hueco', 'st_posible', t(pos === 1 ? 'p_pos1' : 'p_pos', { n: pos }), t(pos === 1 ? 'a_pos1' : 'a_posn', { n: pos }) + ' ' + t('a_pos')]);
    }
    if (c.prop == null) filas.push(['prop', 'sd', null, t('p_prop_no'), t('a_no')]);
    else {
      const poco = palabra(c.prop) === 'poco', ay = t('a_prop', { v: fmt(c.prop), d: c.prop > 0 ? fmt(-Math.log(c.prop / 100), 2) : '—' });
      filas.push(['prop', est(c.prop), null, poco ? t('p_prop_poco') : t('p_prop'),
        poco || c.escala == null ? ay : t('a_prop_e', { e: escalaTxt(c.escala) }) + ' ' + ay]);
    }
    const otras = sumasDeOtras(k.valores, k.grupos), c0 = otras.length ? etiqueta(k, otras[0].cuerda) : null;
    filas.push(['otras', otras.length ? 'lleno' : 'raya', otras.length ? null : 'st_nohay',
      otras.length === 1 ? t('p_otras1') : otras.length ? t('p_otras', { n: otras.length }) : t('p_otras0'),
      (otras.length === 1 ? t('a_otras1', { c: c0 }) + ' ' : otras.length ? t('a_otrasn', { n: otras.length, c: c0 }) + ' ' : '') + t('a_otras')]);
    const pc = patronColor(E.perfil, E.ent, k, s), num = xs => xs.join(' · ');
    if (!pc) filas.push(['color', 'sd', null, t('p_color_no'), t('a_color_no')]);
    else filas.push(['color', pc.v === 100 ? 'lleno' : pc.v >= 50 ? 'hueco' : 'raya', null,
      pc.v === 100 ? t('p_color') : pc.v >= 50 ? t('p_color_casi') : t('p_color_poco'),
      t('a_color', { e: E.perfil.modelo ? t('abajo_modelo') : t('abajo_tu'), a: num(pc.a), b: num(pc.b) })]);
    const lis = filas.map(([cl, e, pal, txt, ay]) => `<li class="e-${e}"><span class="yp-ri">${pictograma(cl)}${nudoEstado(e, t(pal || palDe[e]))}</span><span class="txt">${txt} ${ayudaBtn(cl)}</span>${ayudaTxt(cl, ay)}</li>`).join('');
    // La identificación, arriba: código · alias, «Candidato n · Top 5» o «externo», museo, procedencia y cuerdas
    const tag = k.top5 != null ? `<span class="yp-tag top">${t('cand_top', { n: k.top5 })}</span>` : k.externo ? `<span class="yp-tag">${t('no_ranking')}</span>`
      : conP() && esMencion(k) ? `<span class="yp-tag">${t('mencion')}</span>` : '';
    const ficha = `<dl class="yp-ficha"><dt><b>${esc(k.codigo)}</b>${k.alias ? `<span> · ${esc(k.alias)}</span>` : ''}</dt>${tag ? `<dd>${tag}</dd>` : ''}
      <dd>${esc(k.museo || '—')}</dd><dd>${k.procedencia ? esc(k.procedencia) + ' · ' : ''}<span class="nw">${fmt(k.valores.length)} ${t('i_cuerdas').toLowerCase()}</span></dd></dl>`;
    // La probabilidad de que el azar lo iguale (el p de CB-01) y, si es menos de 1 vez en 100, por qué (la prueba de menor p)
    const p = conP() ? k.p : null, rz = razonDe(r);
    let cas = `<div class="yp-porque-cas"><p><span class="et">${t('c_cas')}</span> ${p == null ? '<span class="yp-cas-no">—</span>' : valorAzar(p)} ${ayudaBtn('casd')}</p>`
      + ayudaTxt('casd', p == null ? t(conP() ? 'a_cas_sin' : ayudaProb())
        : t('a_cas_k', { n: unoEn(p), pc: porcentajeAzar(p, E.lang) }) + (k.externo ? ' ' + t('a_cas_ext') : ''));
    if (rz) cas += `<p class="yp-razon"><span class="et">${t('porque_cas')}</span> ${t(rz.clave)} ${ayudaBtn('razon')}</p>${ayudaTxt('razon', t('a_razon', { prueba: rz.prueba, p: pSig(rz.p) }))}`;
    cas += '</div>';
    /* «Datos de la comparación» (un solo desplegable, cerrado al empezar): de qué sale el parecido (las comparaciones que
       cuentan, las mismas de compararKhipu) y, solo si el dato existe, cuántos cortes de la cadena caen donde cambia el
       grupo (comparar.js, igual a Python: cortes_en_borde_de_grupo de bordes_considerados; lo prueba probar_pibot.js). */
    const comp = [[s ? t('d_sumas', { n: s.enc, K: s.K }) : '', s ? s.puntos : null], [t('i_prop'), c.prop], [t('i_grup'), c.grup]].filter(x => x[1] != null);
    const pz = s && s.res && s.res.parecido;
    const cortes = pz && pz.cortes_en_borde_de_grupo != null && pz.bordes_considerados > 0 ? t('d_de', { a: pz.cortes_en_borde_de_grupo, b: pz.bordes_considerados }) : null;
    // la escala de las proporciones, solo si guardan la proporción (con otra ventana, la escala no dice nada)
    const escala = c.prop != null && palabra(c.prop) !== 'poco' && c.escala != null ? escalaTxt(c.escala, true) : null;
    const otros = [[t('d_escala'), escala], [t('d_cortes'), cortes]].filter(x => x[1] != null);
    let datos = '';
    if ((c.total != null && comp.length) || otros.length) {
      const abierto = !!E.ayuda.datos;
      const cuerpo = (c.total != null && comp.length ? `<p>${t('d_par', { v: fmt(c.total) })}</p><dl class="yp-datos-l">${comp.map(([et, v]) => `<dt>${et}</dt><dd>${fmt(v)}</dd>`).join('')}</dl>` : '')
        + (otros.length ? `<dl class="yp-datos-l">${otros.map(([et, v]) => `<dt>${et}</dt><dd>${v}</dd>`).join('')}</dl>` : '');
      datos = `<div class="yp-datos"><button type="button" class="yp-datos-b" data-accion="ayuda" data-v="datos" aria-expanded="${abierto}">${t('datos')}<span aria-hidden="true">${abierto ? '▴' : '▾'}</span></button>${abierto ? `<div class="yp-datos-c">${cuerpo}</div>` : ''}</div>`;
    }
    return `<aside class="yp-panel yp-porque">${ficha}<h3>${t('porque')}</h3><p class="yp-porque-w"><span class="et">${t('c_par')}</span>${numPar(c.total, c, E.perfil)} ${cordon(s ? s.nudos : null, E.perfil, { r: 6, paso: 19 })}</p>
      <ul class="yp-marcas">${lis}</ul>${cas}${datos}</aside>`;
  }
  function centro(r, i) {
    const k = r.k, fk = fotoDe(k), fe = E.ent && E.ent.id ? fotoDe(E.ent) : null, hayFoto = !!(fk || fe), enlace = ENLACES[k.id];
    const modo = hayFoto && E.imagen === 'fotos' ? 'fotos' : 'lado';
    const unaFoto = (f, quien) => `<figure class="yp-papel yp-foto"><p class="yp-credito">${esc(quien)} · © ${esc(f.credito || '')}${f.licencia ? ' · ' + esc(f.licencia) : ''}${f.fuente_url ? ` · <a href="${esc(f.fuente_url)}" target="_blank" rel="noopener">${t('fuente')}</a>` : ''}</p>
        <img src="${esc(f.archivo)}" alt="${esc(f.titulo || quien)}"${f.ancho ? ` width="${f.ancho}" height="${f.alto}"` : ''}></figure>`;
    const img = modo === 'fotos'
      ? `<div class="yp-fotos">${fe ? unaFoto(fe, E.ent.codigo) : ''}${fk ? unaFoto(fk, k.codigo) : ''}</div>`
      : `<div class="yp-papel yp-lado">${ladoALado(r)}</div>`;
    const n = E.ord.length;
    return `<main class="yp-centro">${claveArqueologo(r)}
      <div class="yp-visor"><button type="button" class="yp-flecha" data-accion="ir" data-i="${(i - 1 + n) % n}" aria-label="${t('anterior')}">‹</button>${img}<button type="button" class="yp-flecha" data-accion="ir" data-i="${(i + 1) % n}" aria-label="${t('siguiente')}">›</button></div>
      <div class="yp-caras" role="group"><button type="button" data-accion="imagen" data-v="lado" aria-pressed="${modo === 'lado'}">${t('lado')}</button><button type="button" data-accion="imagen" data-v="fotos" aria-pressed="${modo === 'fotos'}" ${hayFoto ? '' : 'disabled'}>${t('fotos')}</button></div>
      ${hayFoto ? '' : `<p class="yp-nota yp-sinfoto">${t('sin_fotos')}${enlace ? ` · <a href="${esc(enlace)}" target="_blank" rel="noopener">${t('ver_museo')}</a>` : ''}</p>`}</main>`;
  }
  // Khipus parecidos al actual: la misma similitud, con el khipu actual como entrada
  function parecidosA(r) {
    if (E.parec[r.k.id]) return E.parec[r.k.id];
    const perfil = perfilEntrada(r.k);
    const otros = E.lista.filter(k => k.id !== r.k.id).map(k => ({ k, c: compararKhipu(perfil, k) }));
    otros.sort((a, b) => (b.c.total ?? -1) - (a.c.total ?? -1) || porP(a, b));
    return (E.parec[r.k.id] = otros.slice(0, 8));   // los mismos 8 de la mini red (pibot-red.js)
  }
  function panelParecidos(r) {
    const lista = parecidosA(r);
    return `<aside class="yp-panel yp-parec"><h3>${t('parecidos')}</h3><ol>${lista.map(o => {
      const j = E.ord.findIndex(x => x.k.id === o.k.id);
      return `<li><button type="button" data-accion="ir" data-i="${j}"><b>${esc(o.k.codigo)}</b>${o.k.externo ? ` <span class="yp-tag">${t('externo')}</span>` : ''}<span class="mus">${esc((o.k.museo || '').split(',')[0])}</span>
        ${numPar(o.c.total, o.c, { modelo: false })}</button><button type="button" class="yp-link yp-piv" data-accion="pivote" data-id="${esc(o.k.id)}">${t('pivote_c')}</button></li>`;
    }).join('')}</ol></aside>`;
  }
  // La tira: arriba de cada miniatura, el número del candidato (1 a 5), «M» para la mención y nada en los demás
  function tira(i) {
    const nR = nRespuesta();
    return `<div class="yp-tira" id="yp-tira">${E.ord.slice(0, Math.max(E.filas, i + 1)).map((r, j) => {
      const et = j >= nR ? '&nbsp;' : esMencion(r.k) ? `<abbr title="${esc(t('mencion'))}">M</abbr>` : r.k.top5;
      return `<button type="button" class="yp-mini${j === i ? ' actual' : ''}" data-accion="ir" data-i="${j}" ${j === i ? 'aria-current="true"' : ''}>
      <span class="n">${et}</span><span class="img" data-j="${j}"></span><span class="c">${esc(r.k.codigo)}</span></button>`;
    }).join('')}</div>`;
  }
  /* Miniatura de la tira (siempre el dibujo: una foto solo va con su crédito, en «Fotos»): el tramo donde están las sumas
     que coinciden (hasta 18 cuerdas), sobre papel claro como el dibujo grande, cuerdas finas con un punto por cada
     posición decimal con nudos (centenas, decenas, unidades) y cada tramo que coincide marcado y subrayado en su color
     (Estado o comunidad). Sin sumas que coincidan, las primeras cuerdas. */
  function miniDe(j) {
    const r = E.ord[j], k = r.k, cs = cuerdasDe(k), n = cs.length, W = 104, H = 40, top = 5, L = 23, MAX = 18;
    const ev = r.c.sumas && r.c.sumas.res.evaluable ? r.c.sumas.res[r.c.sumas.res.mejor].evidencia.filter(b => b.encontrado) : [];
    let a0 = 0, b0 = Math.min(n - 1, MAX - 1);
    if (ev.length) { a0 = Math.max(0, Math.min(...ev.map(b => b.desde)) - 2); b0 = Math.min(n - 1, Math.max(...ev.map(b => b.hasta)) + 2); }
    if (b0 - a0 + 1 > MAX) { const c = Math.round((a0 + b0) / 2); a0 = Math.max(0, Math.min(n - MAX, c - MAX / 2)); b0 = a0 + MAX - 1; }
    const m = b0 - a0 + 1, paso = Math.min(8, (W - 8) / m), x = i => (W - paso * m) / 2 + paso / 2 + (i - a0) * paso, f = v => v.toFixed(1);
    const dentro = ev.map(b => [Math.max(a0, b.desde), Math.min(b0, b.hasta), b.bloque]).filter(([a, z]) => a <= z);
    let s = dentro.map(([a, z]) => `<rect x="${f(x(a) - paso / 2)}" y="${top}" width="${f((z - a + 1) * paso)}" height="${L + 1}" class="mn-marca"/>`).join('');
    s += `<path d="M${f(x(a0) - paso / 2)} ${top}H${f(x(b0) + paso / 2)}" class="mn-principal"/>`;
    for (let i = a0; i <= b0; i++) {
      const c = cs[i], col = Dib.colorDe(c, RGB, 'real');
      s += `<line x1="${f(x(i))}" y1="${top + 1}" x2="${f(x(i))}" y2="${top + L}" class="mn-borde"/><line x1="${f(x(i))}" y1="${top + 1}" x2="${f(x(i))}" y2="${top + L}" stroke="${col.a}" class="mn-cuerda"${c.valor == null ? ' stroke-dasharray="2 2"' : ''}/>`;
      if (c.valor != null) [[100, .3], [10, .58], [1, .86]].forEach(([d, y]) => {
        if (Math.floor(c.valor / d) % 10 || (d === 100 && c.valor >= 1000)) s += `<circle cx="${f(x(i))}" cy="${f(top + y * L)}" r="1.3" fill="${col.a}" class="mn-nudo"/>`;
      });
    }
    s += dentro.map(([a, z, bq]) => `<path d="M${f(x(a) - paso * .4)} ${top + L + 6}H${f(x(z) + paso * .4)}" class="mn-sub ${ladoB(E.perfil, bq)}"/>`).join('');
    return `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(k.codigo)}">${s}</svg>`;
  }
  function llenarTira(i) {
    const cont = document.getElementById('yp-tira'); if (!cont) return;
    const poner = el => { const j = Number(el.dataset.j); if (!el.dataset.ok) { el.innerHTML = miniDe(j); el.dataset.ok = '1'; } };
    cont.querySelectorAll('.img').forEach(el => { if (Math.abs(Number(el.dataset.j) - i) <= 12) poner(el); });
    if ('IntersectionObserver' in raiz) {
      const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { poner(e.target); io.unobserve(e.target); } }), { root: cont, rootMargin: '0px 300px' });
      cont.querySelectorAll('.img:not([data-ok])').forEach(el => io.observe(el));
    }
    const act = cont.querySelector('.actual');
    if (act) cont.scrollLeft = Math.max(0, act.offsetLeft - cont.clientWidth / 2 + act.clientWidth / 2);
  }
  function pantallaDetalle(i) {
    const r = E.ord[i];
    return `<div class="yp-det"><div class="yp-det-cab"><a href="#/" class="yp-volver" data-accion="volver">${t('volver')}</a>
      <button type="button" class="yp-sec yp-pivote" data-accion="pivote" data-id="${esc(r.k.id)}">${t('pivote')}</button></div>
      ${tira(i)}<div class="yp-tres">${panelPorque(r)}${centro(r, i)}${panelParecidos(r)}</div></div>`;
  }

  /* ---------- pintar y eventos ---------- */
  const app = document.getElementById('app');
  function pintar() {
    document.documentElement.lang = E.lang;
    document.title = 'PiBot · ' + t('sub');
    const det = E.vista === 'quipu' && E.fase === 'listo' && E.ord && E.ord[E.actual];
    if (!TODOS.length) { app.innerHTML = cabecera() + `<p class="yp-error">${t('sin_datos')}</p>`; return; }
    app.innerHTML = cabecera() + (det ? pantallaDetalle(E.actual) : `<div class="yp-col">${pantallaEntrada()}${pantallaResultados()}</div>`);
    if (det) llenarTira(E.actual);
    // ▶ «Ver por qué se parecen» (demo/pibot-anim.js): la comparación animada sobre «Lado a lado», con esta misma evidencia
    if (det && raiz.PiBotAnim) raiz.PiBotAnim.montar(app, { r: E.ord[E.actual], ent: E.ent, perfil: E.perfil, lang: E.lang, cuerdasDe, rgb: RGB, lado: LADO, t, fmt, unoEn });
    // Red de parecidos (demo/pibot-red.js): [Lista | Red] en los resultados y la red local en el detalle
    if (raiz.PiBotRed) raiz.PiBotRed.montar(app, { E, det: !!det, TODOS, cuerdasDe, rgb: RGB, irA, pintar, fmt });
    enganchar();
  }
  function irA(i) {
    if (!E.ord || i < 0 || i >= E.ord.length) return;
    const h = `#/quipu/${i + 1}`;
    if (location.hash !== h) location.hash = h; else { E.vista = 'quipu'; E.actual = i; pintar(); }
  }
  function leerHash() {
    const m = /^#\/quipu\/(\d+)$/.exec(location.hash);
    if (m && E.fase === 'listo') { E.vista = 'quipu'; E.actual = Math.min(E.ord.length, Math.max(1, Number(m[1]))) - 1; }
    else E.vista = 'lista';
    pintar();
    if (E.vista === 'quipu') raiz.scrollTo(0, 0);
  }
  // «Buscar parecidos a este khipu»: lo pone como entrada y busca; la entrada anterior queda en el rastro para volver
  function descEntrada() {
    const ent = E.ent || entradaActual();
    return { tipo: E.tipo, elegido: E.elegido, pegar: Object.assign({}, E.pegar), filtros: Object.assign({}, E.filtros),
      nombre: E.tipo === 'modelo' ? t('e_modelo') : E.tipo === 'pegar' ? t('tu_pegado') : (ent && ent.codigo) || '?' };
  }
  function irLista() { E.vista = 'lista'; if (/^#\/quipu\//.test(location.hash)) location.hash = '#/'; }
  function pivotar(id) {
    const k = TODOS.find(x => x.id === id); if (!k) return;
    E.rastro.push(descEntrada());
    E.tipo = 'corpus'; E.elegido = k.id; E.busca = ''; E.avisoEntrada = null;
    irLista(); buscar(true); raiz.scrollTo(0, 0);
  }
  function volverRastro(j) {
    const r = E.rastro[j]; if (!r) return;
    E.rastro = E.rastro.slice(0, j);
    E.tipo = r.tipo; E.elegido = r.elegido; E.pegar = r.pegar; E.filtros = r.filtros;
    irLista(); buscar(true); raiz.scrollTo(0, 0);
  }
  function despuesDeBuscar() {
    if (!E.primera) return;  // las direcciones (?ver=, ?ampliar=) solo valen para la primera búsqueda
    E.primera = false;
    const m = /^#\/quipu\/(\d+)$/.exec(location.hash);
    if (Q.get('ampliar') && !E.ampliado) { const ver = Q.get('ver'); ampliarYLuego(() => { if (ver) irA(Number(ver) - 1); }); return; }
    if (m) leerHash();
    else if (Q.get('ver')) irA(Number(Q.get('ver')) - 1);
  }
  function ampliarYLuego(f) { ampliar(); const espera = () => (E.fase === 'listo' ? f() : setTimeout(espera, 50)); setTimeout(espera, 50); }
  function enganchar() {
    const busca = document.getElementById('yp-busca');
    if (busca) {
      busca.addEventListener('input', () => { E.busca = busca.value; const pos = busca.selectionStart; pintar(); const b2 = document.getElementById('yp-busca'); if (b2) { b2.focus(); b2.setSelectionRange(pos, pos); } });
    }
    const tv = document.getElementById('yp-valores'), tg = document.getElementById('yp-grupos');
    if (tv) {
      tv.addEventListener('change', () => { E.pegar.valores = tv.value; E.pegar.colores = null; E.pegar.origen = null; E.fase = 'inicio'; pintar(); });
      tg.addEventListener('change', () => { E.pegar.grupos = tg.value; E.fase = 'inicio'; pintar(); });
      const fi = document.getElementById('yp-csv'), fl = document.getElementById('yp-csv-l');
      fl.addEventListener('keydown', ev => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); fi.click(); } });
      fi.addEventListener('change', () => {
        const f = fi.files && fi.files[0]; if (!f) return;
        const lector = new FileReader();
        lector.onload = () => {
          const r = C.leerCSV(lector.result);
          if (r.error) { E.pegar.valores = ''; E.pegar.origen = textoError(r.error); pintar(); return; }
          E.pegar.valores = r.valores.map(v => v == null ? '-' : String(v)).join(', ');
          E.pegar.grupos = r.grupos ? r.grupos.join(', ') : ''; E.pegar.colores = r.colores; E.pegar.origen = t('csv_de', { f: f.name }); E.fase = 'inicio';
          pintar();
        };
        lector.readAsText(f);
      });
    }
  }
  function cargarFicha() {
    const F = C.FICHA;
    E.pegar = { valores: F.valores.join(', '), grupos: F.grupos.join(', '), colores: F.colores.slice(), origen: null };
  }
  app.addEventListener('click', ev => {
    const el = ev.target.closest('[data-accion]'); if (!el || !app.contains(el) || el.disabled) return;
    const a = el.dataset.accion, v = el.dataset.v;
    if (a === 'lang') { E.lang = v; guardar('lang', v); pintar(); }
    else if (a === 'tipo') { if (E.tipo !== v) { E.tipo = v; E.fase = 'inicio'; E.avisoEntrada = null; E.rastro = []; } pintar(); if (v === 'corpus') { const b = document.getElementById('yp-busca'); if (b) b.focus(); } }
    else if (a === 'elegir') { E.elegido = el.dataset.id; E.fase = 'inicio'; E.rastro = []; pintar(); }
    else if (a === 'cambiar') { E.elegido = null; E.busca = ''; E.fase = 'inicio'; E.rastro = []; pintar(); const b = document.getElementById('yp-busca'); if (b) b.focus(); }
    else if (a === 'afinar') { E.afinar = !E.afinar; pintar(); }
    else if (a === 'filtro') { E.filtros[el.dataset.f] = v; if (E.fase === 'listo') buscar(true); else pintar(); }
    else if (a === 'kk') { E.kkAbierto = !E.kkAbierto; pintar(); }
    else if (a === 'pivote') { ev.preventDefault(); pivotar(el.dataset.id); }
    else if (a === 'rastro') volverRastro(Number(el.dataset.j));
    else if (a === 'ficha') { cargarFicha(); E.fase = 'inicio'; pintar(); }
    else if (a === 'buscar') { const tv = document.getElementById('yp-valores'); if (tv) { E.pegar.valores = tv.value; E.pegar.grupos = document.getElementById('yp-grupos').value; } buscar(); }
    else if (a === 'ayuda') { E.ayuda[v] = !E.ayuda[v]; pintar(); }
    else if (a === 'explorar') { E.filas = Math.max(E.filas, nRespuesta()) + 10; pintar(); }
    else if (a === 'mas') { E.filas += 10; pintar(); }
    else if (a === 'ver' || a === 'ir') { ev.preventDefault(); irA(Number(el.dataset.i)); }
    else if (a === 'ir-id') { const j = E.ord ? E.ord.findIndex(x => x.k.id === el.dataset.id) : -1; if (j >= 0) irA(j); }
    else if (a === 'imagen') { E.imagen = v; pintar(); }
    else if (a === 'completo') { E.completo = !E.completo; pintar(); }
    else if (a === 'tramo') {
      /* Una cuerda sin nudos de «Qué mirar en el museo» (data-b: su bloque, 1…K): lleva la vista, con suavidad, al dibujo
         «Lado a lado» (si se estaban viendo las fotos, primero vuelve al dibujo). */
      if (!app.querySelector('.yp-lado') && E.imagen === 'fotos') { E.imagen = 'lado'; pintar(); }
      const lado = app.querySelector('.yp-lado'), quieto = raiz.matchMedia && raiz.matchMedia('(prefers-reduced-motion: reduce)').matches;
      if (lado) lado.scrollIntoView({ behavior: quieto ? 'auto' : 'smooth', block: 'start' });
    }
    else if (a === 'ampliar') ampliar();
    else if (a === 'volver') { ev.preventDefault(); location.hash = '#/'; }
  });
  document.addEventListener('keydown', ev => {
    if (E.vista !== 'quipu' || /input|textarea/i.test((ev.target || {}).tagName || '')) return;
    if (ev.key === 'ArrowLeft') irA((E.actual - 1 + E.ord.length) % E.ord.length);
    else if (ev.key === 'ArrowRight') irA((E.actual + 1) % E.ord.length);
    else if (ev.key === 'Escape') location.hash = '#/';
  });
  raiz.addEventListener('hashchange', leerHash);

  // Direcciones para enlazar y capturar: ?entrada=modelo|cand1|pegar&ficha=1&buscar=1&ver=1&orden=parecido&imagen=lectura&lang=en
  const qe = Q.get('entrada');
  if (qe === 'pegar') { E.tipo = 'pegar'; if (Q.get('ficha')) cargarFicha(); else if (Q.get('cmpv')) E.pegar = { valores: Q.get('cmpv'), grupos: Q.get('cmpg') || '', colores: null, origen: null }; }
  else if (qe && qe !== 'modelo') {
    const m = /^cand(\d)$/.exec(qe), k = m ? TODOS.find(x => x.top5 === Number(m[1])) : TODOS.find(x => [x.codigo, x.alias, x.id].some(c => c && c.toLowerCase() === qe.toLowerCase()));
    if (k) { E.tipo = 'corpus'; E.elegido = k.id; }
  }
  if (Q.get('imagen')) E.imagen = Q.get('imagen');
  pintar();
  if (Q.get('buscar') || /^#\/quipu\/\d+$/.test(location.hash) || Q.get('ver')) buscar();
})(typeof window !== 'undefined' ? window : null);
