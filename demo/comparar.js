/* La búsqueda de khipus: el usuario ingresa un khipu y se compara con el modelo
   de Huánuco. PiBot (demo/index.html, pibot.js) usa la misma búsqueda, también con objetivos propios (`plan`).

   Qué hace: repite en JavaScript, paso por paso, la búsqueda de la cadena larga N3-01 del proyecto
   (quipu_lab/detectores/cadena.py, clase CadenaConHuecos, con el núcleo de quipu_lab/nucleo.py, mejor_cadena_nb):
   - busca en orden seis bloques de cuerdas vecinas que sumen 800 · 700 · 800 · 580 y después dos 500 «aparte»
     (la ficha QU10001 entera: Estado 1–2 y 3–6, comunidad 7–12 y 13–21, y las cuerdas 25 y 26);
   - entre un bloque y el siguiente puede haber hasta 2 cuerdas ajenas, y hasta 20 antes de cada 500;
   - un bloque tiene hasta 15 cuerdas; el error de un bloque es cuánto le falta o le sobra, como fracción del objetivo;
   - una cuerda sin nudos no es 0: es un valor desconocido entre 0 y U (U = percentil 99 de los valores del quipu), y
     cada una que entra en un bloque le suma 0,05 de error (tolerancia «intervalo»);
   - lee el quipu en los dos sentidos y se queda con el mejor (si empatan, gana la lectura al revés, como en Python).
   Es una herramienta descriptiva: mide cuánto se parece, no si el parecido es más que suerte (eso necesita las barajadas
   del programa de Python). No calcula ningún valor p.

   Funciona en el navegador (window.Comparar) y en Node (module.exports), para la prueba demo/probar_comparar.js, que
   compara cada bloque con lo que responde el detector de Python (demo/fixtures_comparar.py). */
(function () {
  'use strict';

  /* ======================================================================================================
     1. La búsqueda (traducción fiel de nucleo.py y detectores/cadena.py)
     ====================================================================================================== */

  // Parámetros por defecto de CadenaConHuecos con la plantilla ficha_QU10001 (cadena_completa) y tolerancia «intervalo»
  const PARAM = {
    objetivos: [800, 700, 800, 580, 500, 500],   // estatal-1, estatal-2, local-1, local-2, estatal-aparte, local-aparte
    huecos: [0, 2, 2, 2, 20, 20],                // hueco_entre_bloques = 2; hueco_max = 20 para los dos 500 aparte
    L: 15,                                       // max_cuerdas_por_bloque
    costoVacio: 0.05,                            // costo_vacio
    umbral: 0.1,                                 // umbral_encontrado
    minConValor: 3                               // min_cuerdas_con_valor
  };
  const INF = 1e18;
  const N_BLOQUES = PARAM.objetivos.length;

  /* U de quipu_lab/datos.py (limpiar): percentil 99 de los valores registrados con el método «higher» de numpy
     (el valor ordenado en la posición techo de 0,99 · (m − 1)), redondeado hacia arriba. Sin valores, 0. */
  function topeU(valores) {
    const v = valores.filter(x => x != null).slice().sort((a, b) => a - b);
    if (!v.length) return 0;
    return Math.ceil(v[Math.ceil(0.99 * (v.length - 1))]);
  }

  // prefijos_nb: sumas acumuladas del mínimo, del máximo y del número de vacíos (n + 1 posiciones)
  function prefijos(xmin, xmax, vacio) {
    const n = xmin.length, pmin = new Float64Array(n + 1), pmax = new Float64Array(n + 1), pn = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) {
      pmin[i + 1] = pmin[i] + xmin[i];
      pmax[i + 1] = pmax[i] + xmax[i];
      pn[i + 1] = pn[i] + (vacio[i] ? 1.0 : 0.0);
    }
    return { pmin, pmax, pn };
  }

  /* error_bloque_nb con modo 1 («intervalo») y todas las fronteras permitidas (el detector no exige bordes de color ni
     de grupo): 0 si el objetivo cae dentro de [Smin, Smax]; si no, la distancia / t; más costoVacio por cada vacío.
     Un bloque hecho solo de vacíos vale 1. Nunca pasa de 1. */
  function errorBloque(P, i, j, t, cvac) {
    const smin = P.pmin[j + 1] - P.pmin[i];
    const smax = P.pmax[j + 1] - P.pmax[i];
    const m = P.pn[j + 1] - P.pn[i];
    if (m >= (j - i + 1)) return 1.0;
    let d;
    if (smin > t) d = smin - t;
    else if (smax < t) d = t - smax;
    else d = 0.0;
    const e = d / t + cvac * m;
    if (e > 1.0) return 1.0;
    return e;
  }

  /* mejor_cadena_nb con reconstruir = True: programación dinámica de atrás hacia adelante. Devuelve el puntaje
     T = −(suma de los errores) y, por bloque, desde/hasta (índices 0-basados en el sentido de lectura; −1 si falta) y
     su error. Los empates se resuelven a favor del bloque con menos cuerdas (1e-9 por cuerda, solo para elegir). */
  function mejorCadena(P, obj, hueco, L, cvac) {
    const eps = 1e-9;
    const n = P.pmin.length - 1, K = obj.length;
    const F = [], E = [], W = [];
    for (let k = 0; k < K; k++) { F.push(new Float64Array(n + 1)); E.push(new Int32Array(n + 1)); W.push(new Int32Array(n + 1)); }
    const G = new Float64Array(n + 1);  // mejor resultado de los bloques k…K−1 si el bloque k empieza entre p y p + hueco[k]
    for (let k = K - 1; k >= 0; k--) {
      F[k][n] = (K - k) * 1.0;
      for (let s = 0; s < n; s++) {
        let mejor = INF, mejorE = -1;
        let emax = s + L - 1;
        if (emax > n - 1) emax = n - 1;
        for (let e = s; e <= emax; e++) {
          let c = errorBloque(P, s, e, obj[k], cvac) + eps * (e - s + 1);
          if (k < K - 1) c += G[e + 1];
          if (c < mejor) { mejor = c; mejorE = e; }
        }
        let falta = 1.0;  // el bloque k puede faltar sin ocupar cuerdas
        if (k < K - 1) falta += G[s];
        if (falta < mejor) { mejor = falta; mejorE = -1; }
        F[k][s] = mejor;
        E[k][s] = mejorE;
      }
      if (k > 0) {  // ventana para el bloque anterior: el bloque k empieza entre p y p + hueco[k]
        const h = hueco[k];
        for (let p = 0; p <= n; p++) {
          let top = p + h;
          if (top > n) top = n;
          let mj = INF, ms = -1;
          for (let s2 = p; s2 <= top; s2++) if (F[k][s2] < mj) { mj = F[k][s2]; ms = s2; }
          G[p] = mj;
          W[k][p] = ms;
        }
      }
    }
    let mejor = INF, s0 = -1;
    for (let s = 0; s <= n; s++) if (F[0][s] < mejor) { mejor = F[0][s]; s0 = s; }
    const desde = new Array(K).fill(-1), hasta = new Array(K).fill(-1), errb = new Array(K).fill(1.0);
    let s = s0;
    for (let k = 0; k < K; k++) {
      desde[k] = -1; hasta[k] = -1; errb[k] = 1.0;
      if (s >= n) continue;
      const e = E[k][s];
      if (e < 0) { if (k < K - 1) s = W[k + 1][s]; continue; }
      const c = errorBloque(P, s, e, obj[k], cvac);
      errb[k] = c;
      if (c < 1.0) { desde[k] = s; hasta[k] = e; }
      if (k < K - 1) s = W[k + 1][e + 1];
    }
    let total = 0.0;
    for (let k = 0; k < K; k++) total += errb[k];
    return { T: -total, desde, hasta, errb };
  }

  /* CadenaOrdenada.puntuar: una lectura («directa» o «invertida»). `valores`: números o null (cuerda sin nudos).
     La evidencia viene en el orden de la cadena (bloque 1 a 6), con desde/hasta en el orden ORIGINAL del quipu.
     `rango` (opcional): {índice original: [mín, máx]} de las cuerdas sin nudos cuyo rango no es [0, U] (las del corpus
     con nudos parciales, `valor_min`/`valor_max` de Python; PiBot lo trae en datos-corpus.js). Sin él, [0, U]. */
  function puntuar(valores, direccion, U, rango, plan) {
    const pl = plan || PARAM;  // `plan` (opcional, PiBot): objetivos, huecos y L propios; sin él, la cadena de la ficha
    const n = valores.length;
    const conValor = valores.filter(x => x != null).length;
    if (conValor < PARAM.minConValor) return { puntaje: null, evidencia: [], evaluable: false, direccion };
    if (U == null) U = topeU(valores);
    const rev = direccion === 'invertida';
    const v = rev ? valores.slice().reverse() : valores;
    const xmin = new Float64Array(n), xmax = new Float64Array(n), vacio = new Array(n);
    for (let i = 0; i < n; i++) {
      vacio[i] = v[i] == null;
      const r = vacio[i] && rango ? rango[rev ? n - 1 - i : i] : null;
      xmin[i] = vacio[i] ? (r ? r[0] : 0.0) : v[i];
      xmax[i] = vacio[i] ? (r ? r[1] : U) : v[i];
    }
    const P = prefijos(xmin, xmax, vacio);
    const r = mejorCadena(P, pl.objetivos, pl.huecos, pl.L, PARAM.costoVacio);
    const evidencia = [];
    for (let k = 0; k < pl.objetivos.length; k++) {
      if (r.desde[k] < 0) continue;
      const a = rev ? n - 1 - r.hasta[k] : r.desde[k], b = rev ? n - 1 - r.desde[k] : r.hasta[k];
      let suma = 0, nv = 0;
      for (let i = a; i <= b; i++) { if (valores[i] == null) nv++; else suma += valores[i]; }
      evidencia.push({ bloque: k + 1, desde: a, hasta: b, objetivo: pl.objetivos[k], suma, n_vacios: nv,
        error: r.errb[k], encontrado: r.errb[k] <= PARAM.umbral });
    }
    return { puntaje: r.T, evidencia, evaluable: true, direccion, errores: r.errb };
  }

  // fronteras de grupo: f[k] (k = 0…n) es verdadero si cambia el grupo entre la cuerda k−1 y la k; los extremos siempre
  function fronterasDe(grupos, n) {
    const f = new Array(n + 1).fill(false);
    f[0] = true; f[n] = true;
    if (grupos) for (let k = 1; k < n; k++) f[k] = String(grupos[k]) !== String(grupos[k - 1]);
    return f;
  }

  /* El «parecido» (la misma definición que demo/fixtures_comparar.py y el resumen de las fichas del corpus):
     bloques encontrados (error ≤ 10 %) de 6, cuántos de ellos sin cuerdas sin nudos, el porcentaje redondeado, el error
     medio de los 6 bloques (un bloque ausente cuenta 1, o sea 100 · (−T) / 6) y, con grupos, cuántos de los bordes
     (inicio de cada bloque y fin del último, en el sentido de lectura; sin los extremos del quipu) caen en un cambio de
     grupo. */
  function parecido(lectura, n, grupos, K) {
    if (lectura.puntaje == null) return { evaluable: false };
    const NB = K || N_BLOQUES;  // K: cuántos objetivos tiene el plan de PiBot (sin plan, los 6 de la ficha)
    const ev = lectura.evidencia, enc = ev.filter(b => b.encontrado);
    const out = {
      evaluable: true,
      bloques_encontrados: enc.length,
      con_valores_registrados: enc.filter(b => b.n_vacios === 0).length,
      parecido_pct: Math.floor(100 * enc.length / NB + 0.5),
      error_medio_pct: 100 * (-lectura.puntaje) / NB
    };
    if (grupos && ev.length) {
      const fg = fronterasDe(grupos, n);
      const bordes = lectura.direccion === 'invertida'
        ? ev.map(b => b.hasta + 1).concat([ev[ev.length - 1].desde])
        : ev.map(b => b.desde).concat([ev[ev.length - 1].hasta + 1]);
      const interiores = bordes.filter(i => i > 0 && i < n);
      out.cortes_en_borde_de_grupo = interiores.filter(i => fg[i]).length;
      out.bordes_considerados = interiores.length;
    }
    return out;
  }

  /* Todo junto: las dos lecturas, la mejor (mayor puntaje; si empatan, «invertida», como max() de tuplas en
     quipu_lab/ejecutar.py) y su parecido. `grupos` y `rango` son opcionales (ver puntuar). */
  function comparar(valores, grupos, rango, plan) {
    const U = topeU(valores);
    const directa = puntuar(valores, 'directa', U, rango, plan), invertida = puntuar(valores, 'invertida', U, rango, plan);
    let mejor = 'directa';
    if (directa.puntaje != null && invertida.puntaje != null) mejor = invertida.puntaje >= directa.puntaje ? 'invertida' : 'directa';
    else if (invertida.puntaje != null) mejor = 'invertida';
    const res = { U, evaluable: directa.evaluable, mejor, directa, invertida };
    res.parecido = parecido(res[mejor], valores.length, grupos || null, plan ? plan.objetivos.length : null);
    return res;
  }

  /* ======================================================================================================
     2. Lectura de lo que ingresa el usuario
     ====================================================================================================== */

  const VACIOS = new Set(['', '-', '–', '—', '?', 'x', 'X']);

  // «400, 400, 150» o uno por línea. Devuelve { valores, error } (error = { clave, pos, token }).
  function leerValores(texto) {
    const t = String(texto || '').replace(/^\s+|\s+$/g, '');
    if (!t) return { valores: [] };
    const tokens = t.split(/\r?\n|,|;|\t/);
    const valores = [];
    for (let i = 0; i < tokens.length; i++) {
      const s = tokens[i].trim();
      if (VACIOS.has(s)) { valores.push(null); continue; }
      if (!/^\d+(\.\d+)?$/.test(s)) return { valores, error: { clave: 'err_valor', pos: i + 1, token: s } };
      valores.push(Number(s));
    }
    return { valores };
  }
  function leerGrupos(texto) {
    const t = String(texto || '').replace(/^\s+|\s+$/g, '');
    if (!t) return null;
    return t.split(/\r?\n|,|;|\t/).map(s => s.trim());
  }

  // CSV con columnas «valor» (obligatoria), «grupo» y «color» (opcionales). Separador: coma, punto y coma o tabulador.
  function leerCSV(texto) {
    const lineas = String(texto || '').replace(/^﻿/, '').split(/\r?\n/).filter(l => l.trim() !== '');
    if (!lineas.length) return { error: { clave: 'err_csv_vacio' } };
    const cab = lineas[0];
    const sep = cab.includes('\t') ? '\t' : cab.includes(';') ? ';' : ',';
    const cols = cab.split(sep).map(c => c.trim().toLowerCase().replace(/^"|"$/g, ''));
    const iv = cols.indexOf('valor') >= 0 ? cols.indexOf('valor') : cols.indexOf('value');
    const ig = cols.indexOf('grupo') >= 0 ? cols.indexOf('grupo') : cols.indexOf('group');
    const ic = cols.indexOf('color') >= 0 ? cols.indexOf('color') : cols.indexOf('colour');
    if (iv < 0) return { error: { clave: 'err_csv_col' } };
    const valores = [], grupos = [], colores = [];
    for (let i = 1; i < lineas.length; i++) {
      const f = lineas[i].split(sep).map(c => c.trim().replace(/^"|"$/g, ''));
      const s = (f[iv] || '').trim();
      if (VACIOS.has(s)) valores.push(null);
      else if (/^\d+(\.\d+)?$/.test(s)) valores.push(Number(s));
      else return { error: { clave: 'err_valor', pos: i, token: s } };
      grupos.push(ig >= 0 ? (f[ig] || '') : '');
      colores.push(ic >= 0 && f[ic] ? f[ic] : null);
    }
    return { valores, grupos: ig >= 0 ? grupos : null, colores: ic >= 0 ? colores : null };
  }

  /* ======================================================================================================
     3. El modelo: las 26 cuerdas principales de la ficha QU10001 (públicas; quipu_lab/plantillas.py)
     ====================================================================================================== */

  // valor, color de Ascher y grupo físico de la web oficial (1–2 | 3–6 | 7–12 | 13–21 | 22–24 | 25 | 26)
  const FICHA = {
    valores: [400, 400, 150, 150, 200, 200, 120, 60, 120, 60, 400, 40, 240, 40, 40, 40, 60, 40, 40, 40, 40, 68, 40, 40, 500, 500],
    colores: ['W', 'W:KB', 'KB', 'KB', 'W', 'W', 'AB', 'AB', 'AB', 'AB', 'W', 'W', 'AB', 'W', 'W', 'W', 'W', 'AB', 'W', 'W', 'W', 'BL', 'GG', 'GG', 'W', 'W:KB'],
    grupos: [1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 6, 7],
    // los 6 bloques en el orden de la cadena: índices 0-basados de sus cuerdas en la ficha
    bloques: [[0, 1], [2, 5], [6, 11], [12, 20], [24, 24], [25, 25]]
  };
  // bloque de la cadena (1–6) → lado y número dentro del lado
  const LADO = { 1: ['estado', 1], 2: ['estado', 2], 3: ['comunidad', 1], 4: ['comunidad', 2], 5: ['estado', 3], 6: ['comunidad', 3] };

  /* ======================================================================================================
     4. Una pantalla propia (solo en el navegador; PiBot no la usa). Se llama con sus herramientas: t, fmt, Dib, rgb, modo, lang.
     ====================================================================================================== */

  const S = { valores: '', grupos: '', colores: null, origen: null, res: null, error: null, entrada: null };

  function canonDe(colores) {
    const visto = {};
    return colores.map(c => { if (c == null) return -1; const k = String(c).split(/[:\-%|]/)[0]; if (!(k in visto)) visto[k] = Object.keys(visto).length; return visto[k]; });
  }

  function textoError(X, e) {
    if (!e) return '';
    return X.t('cmp.' + e.clave, { pos: e.pos, token: X.esc(e.token || ''), n: e.n, m: e.m });
  }

  function calcular() {
    S.error = null; S.res = null; S.entrada = null;
    const lv = leerValores(S.valores);
    if (lv.error) { S.error = lv.error; return; }
    if (!lv.valores.length) return;
    let grupos = leerGrupos(S.grupos);
    if (grupos && grupos.length !== lv.valores.length) { S.error = { clave: 'err_grupos', n: grupos.length, m: lv.valores.length }; return; }
    const colores = S.colores && S.colores.length === lv.valores.length ? S.colores : null;
    S.entrada = { valores: lv.valores, grupos, colores };
    S.res = comparar(lv.valores, grupos);
  }

  function bloquesDibujo(X, res) {
    const ev = res.evaluable ? res[res.mejor].evidencia : [];
    const cand = ev.map(b => {
      const [lado, num] = LADO[b.bloque];
      const texto = !b.encontrado ? `✗ Σ ${X.fmt(b.suma)} ≠ ${X.fmt(b.objetivo)}`
        : b.n_vacios > 0 ? `Σ ${X.fmt(b.suma)} + ? → ${X.fmt(b.objetivo)}`
          : b.suma === b.objetivo ? `Σ ${X.fmt(b.suma)} ✓` : `Σ ${X.fmt(b.suma)} → ${X.fmt(b.objetivo)}`;
      return { desde: b.desde, hasta: b.hasta, lado, clave: lado + '-' + num, estado: b.encontrado ? 'ok' : 'lejos',
        tenue: !b.encontrado, sinArco: !b.encontrado, dudoso: b.encontrado && b.n_vacios > 0, texto };
    });
    const modelo = FICHA.bloques.map(([d, h], k) => {
      const [lado, num] = LADO[k + 1], hay = ev.some(b => b.bloque === k + 1 && b.encontrado);
      return { desde: d, hasta: h, lado, clave: lado + '-' + num, estado: hay ? 'ok' : 'falta', texto: `${hay ? 'Σ ' : '? · '}${X.fmt(PARAM.objetivos[k])}` };
    });
    return { cand, modelo };
  }

  function dibujo(X, res) {
    const e = S.entrada, n = e.valores.length;
    const colores = e.colores || new Array(n).fill(null), canon = canonDe(colores);
    let cuerdas = e.valores.map((v, i) => ({ valor: v, color: colores[i], canon: canon[i], grupo: e.grupos ? e.grupos[i] : 0, etiqueta: i + 1 }));
    const canonF = canonDe(FICHA.colores);
    const cuerdasF = FICHA.valores.map((v, i) => ({ valor: v, color: FICHA.colores[i], canon: canonF[i], grupo: FICHA.grupos[i], etiqueta: i + 1 }));
    const b = bloquesDibujo(X, res);
    // Si la mejor lectura es al revés, el quipu se dibuja espejado (con sus números de cuerda de siempre) para que los
    // bloques queden en el mismo orden que en la ficha y los arcos no se crucen.
    if (res.mejor === 'invertida') {
      cuerdas = cuerdas.slice().reverse();
      b.cand.forEach(x => { const d = x.desde; x.desde = n - 1 - x.hasta; x.hasta = n - 1 - d; });
    }
    return X.Dib.comparacion({ cuerdas, bloques: b.cand }, { cuerdas: cuerdasF, bloques: b.modelo },
      { ancho: 1000, altoCand: 250, altoModelo: 230, espacio: 70, modo: X.modo, rgb: X.rgb || {}, etiquetas: true, etiquetaAria: X.t('cmp.aria') });
  }

  function tabla(X, res) {
    const ev = res[res.mejor].evidencia, pc = v => X.fmt(v * 100, 1) + (X.lang === 'es' ? ' %' : '%');
    const filas = PARAM.objetivos.map((obj, k) => {
      const [lado, num] = LADO[k + 1], b = ev.find(x => x.bloque === k + 1);
      const nombre = `<b>${k + 1}</b> · ${X.esc(X.t('cmp.lado_' + lado))} ${num}`;
      const [fa, fb] = FICHA.bloques[k], ficha = fa === fb ? X.t('cmp.ficha_cuerda', { a: fa + 1 }) : X.t('cmp.ficha_cuerdas', { a: fa + 1, b: fb + 1 });
      if (!b) return `<tr><td>${nombre}<br><span class="chico">${ficha}</span></td><td class="num">${X.fmt(obj)}</td><td class="num">—</td><td class="num">${pc(1)}</td><td>—</td><td>—</td><td>${X.t('cmp.no_hay')}</td></tr>`;
      const vac = b.n_vacios ? X.t('cmp.si_vacias', { v: b.n_vacios }) : X.t('cmp.no');
      const cuerdas = b.desde === b.hasta ? X.t('cmp.cuerda_n', { a: b.desde + 1 }) : X.t('cmp.cuerdas_n', { a: b.desde + 1, b: b.hasta + 1 });
      const estado = b.encontrado ? `✓ ${X.t('cmp.encontrado')}` : `✗ ${X.t('cmp.lejos')}`;
      return `<tr${b.encontrado ? '' : ' class="cmp-lejos"'}><td>${nombre}<br><span class="chico">${ficha}</span></td><td class="num">${X.fmt(obj)}</td><td class="num">${X.fmt(b.suma, b.suma % 1 ? 1 : 0)}${b.n_vacios ? ' + ?' : ''}</td><td class="num">${pc(b.error)}</td><td>${vac}</td><td>${cuerdas}</td><td>${estado}</td></tr>`;
    }).join('');
    return `<div class="tabla"><table class="cmp-tabla"><thead><tr><th>${X.t('cmp.col_bloque')}</th><th class="num">${X.t('cmp.col_objetivo')}</th><th class="num">${X.t('cmp.col_suma')}</th><th class="num">${X.t('cmp.col_error')}</th><th>${X.t('cmp.col_vacias')}</th><th>${X.t('cmp.col_cuerdas')}</th><th>${X.t('cmp.col_estado')}</th></tr></thead><tbody>${filas}</tbody></table></div>`;
  }

  function resultado(X) {
    const res = S.res, e = S.entrada;
    if (!res) return '';
    if (!res.evaluable) return `<p class="aviso">${X.t('cmp.no_evaluable', { n: PARAM.minConValor })}</p>`;
    const p = res.parecido, pc = v => X.fmt(v, 1) + (X.lang === 'es' ? ' %' : '%');
    const titulo = p.bloques_encontrados === 0 ? X.t('cmp.r_0') : X.t('cmp.r_k', { k: p.bloques_encontrados });
    const lectura = res.mejor === 'invertida' ? X.t('cmp.lectura_inv') : X.t('cmp.lectura_dir');
    const tiles = [
      [X.t('cmp.t_parecido'), `${p.parecido_pct}${X.lang === 'es' ? ' %' : '%'}`, X.t('cmp.t_parecido_n', { k: p.bloques_encontrados })],
      [X.t('cmp.t_firmes'), `${p.con_valores_registrados} / ${p.bloques_encontrados}`, X.t('cmp.t_firmes_n')],
      [X.t('cmp.t_error'), pc(p.error_medio_pct), X.t('cmp.t_error_n')],
      p.cortes_en_borde_de_grupo != null
        ? [X.t('cmp.t_grupos'), `${p.cortes_en_borde_de_grupo} / ${p.bordes_considerados}`, X.t('cmp.t_grupos_n')]
        : [X.t('cmp.t_grupos'), '—', X.t('cmp.t_grupos_sin')]
    ].map(([a, b, c]) => `<div class="tile"><span class="chico">${a}</span><span class="cifra">${b}</span><span class="chico">${c}</span></div>`).join('');
    const vacias = e.valores.filter(v => v == null).length;
    return `<h2 class="cmp-titulo">${titulo}</h2>
      <p class="sub">${lectura}${vacias ? ' ' + X.t(vacias === 1 ? 'cmp.u_txt_1' : 'cmp.u_txt', { v: vacias, u: X.fmt(res.U) }) : ''}</p>
      <div class="tiles">${tiles}</div>
      <p class="aviso cmp-ojo"><b>${X.t('cmp.ojo_t')}</b> ${X.t('cmp.ojo')}</p>
      <div class="leyenda"><span><b>${X.t('cmp.tu_quipu')}</b> ↑${res.mejor === 'invertida' ? ' ' + X.t('cmp.espejado') : ''}</span><span><span class="sw estado"></span>${X.t('cmp.lado_estado')}</span><span><span class="sw comunidad"></span>${X.t('cmp.lado_comunidad')}</span><span>↓ <b>${X.t('cmp.modelo')}</b></span></div>
      <div class="dibujo" id="cmp-dib">${dibujo(X, res)}</div>
      <h2>${X.t('cmp.tabla_t')}</h2>${tabla(X, res)}
      <p class="chico">${X.t('cmp.tabla_nota')}</p>`;
  }

  const CSS = `
    .cmp-form { display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 1fr); gap: 12px 20px; margin: 14px 0 6px; }
    .cmp-form label { display: block; font-weight: 700; margin-bottom: 4px; }
    .cmp-form textarea { width: 100%; box-sizing: border-box; min-height: 8.5em; font: inherit; font-size: .95rem; font-variant-numeric: tabular-nums;
      padding: 8px 10px; border: 1px solid var(--linea); border-radius: 8px; background: var(--fondo); color: var(--tinta); resize: vertical; }
    .cmp-form textarea:focus-visible { outline: 3px solid var(--resalte); outline-offset: 2px; }
    .cmp-botones { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 8px 0 4px; }
    .cmp-botones .btn.prim { background: var(--tinta); color: var(--fondo); border-color: var(--tinta); font-weight: 700; }
    .cmp-archivo { position: absolute; width: 1px; height: 1px; opacity: 0; pointer-events: none; }
    .cmp-error { border-left-color: var(--estado); }
    .cmp-ojo { border-left-color: var(--tinta); max-width: 100ch; }
    .cmp-tabla td, .cmp-tabla th { padding: 6px 10px; }
    .cmp-tabla tr.cmp-lejos td { color: var(--tinta-2); }
    .cmp-titulo { font-size: 1.8rem; }
    @media (max-width: 980px) { .cmp-form { grid-template-columns: minmax(0, 1fr); } }`;
  function ponerEstilo() {
    if (typeof document === 'undefined' || document.getElementById('estilo-comparar')) return;
    const st = document.createElement('style'); st.id = 'estilo-comparar'; st.textContent = CSS; document.head.appendChild(st);
  }

  /* Una sola vez, al abrir: «?cmpv=400,400,-,150&cmpg=1,1,2,2» carga un quipu
     (para compartir un enlace o para las capturas sin ventana, que no pueden hacer clic). */
  let desdeDireccion = false;
  function cargarDesdeDireccion() {
    if (desdeDireccion || typeof location === 'undefined') return;
    desdeDireccion = true;
    const q = new URLSearchParams(location.search);
    if (/^#8\/ficha$/.test(location.hash)) {
      S.valores = FICHA.valores.join(', '); S.grupos = FICHA.grupos.join(', '); S.colores = FICHA.colores.slice(); S.origen = { tipo: 'ficha' };
      calcular();
    } else if (q.get('cmpv')) {
      S.valores = q.get('cmpv'); S.grupos = q.get('cmpg') || ''; S.origen = { tipo: 'texto' };
      calcular();
    }
  }

  function pantalla(X) {
    ponerEstilo();
    cargarDesdeDireccion();
    const origen = S.origen && S.origen.tipo !== 'texto' ? `<p class="chico">${X.t('cmp.origen_' + S.origen.tipo, { f: X.esc(S.origen.nombre || '') })}</p>` : '';
    return `<h1>${X.t('cmp.titulo')}</h1>
      <p class="sub">${X.t('cmp.sub')}</p>
      <div class="cmp-form no-imprimir">
        <div><label for="cmp-valores">${X.t('cmp.l_valores')}</label><textarea id="cmp-valores" spellcheck="false" placeholder="${X.esc(X.t('cmp.ph_valores'))}">${X.esc(S.valores)}</textarea>
          <span class="chico">${X.t('cmp.ayuda_valores')}</span></div>
        <div><label for="cmp-grupos">${X.t('cmp.l_grupos')}</label><textarea id="cmp-grupos" spellcheck="false" placeholder="${X.esc(X.t('cmp.ph_grupos'))}">${X.esc(S.grupos)}</textarea>
          <span class="chico">${X.t('cmp.ayuda_grupos')}</span></div>
      </div>
      <div class="cmp-botones no-imprimir">
        <button type="button" class="btn prim" id="cmp-ir">${X.t('cmp.b_comparar')}</button>
        <button type="button" class="btn" id="cmp-ficha">${X.t('cmp.b_ficha')}</button>
        <label class="btn" for="cmp-csv" id="cmp-csv-l" tabindex="0">${X.t('cmp.b_csv')}</label><input type="file" id="cmp-csv" class="cmp-archivo" accept=".csv,.tsv,.txt,text/csv">
        <button type="button" class="btn" id="cmp-borrar">${X.t('cmp.b_borrar')}</button>
      </div>
      <p class="chico">${X.t('cmp.ayuda_csv')}</p>
      ${origen}
      ${S.error ? `<p class="aviso cmp-error">⚠ ${textoError(X, S.error)}</p>` : ''}
      ${resultado(X)}
      <p class="chico">${X.t('cmp.como')}</p>`;
  }

  // Los eventos de esa pantalla: se llama a enganchar después de pintar
  function enganchar(raiz, X) {
    const $ = s => raiz.querySelector(s);
    const tv = $('#cmp-valores'), tg = $('#cmp-grupos');
    if (!tv) return;
    tv.addEventListener('input', () => { S.valores = tv.value; if (S.colores) { S.colores = null; } if (S.origen && S.origen.tipo !== 'texto') S.origen = { tipo: 'texto' }; });
    tg.addEventListener('input', () => { S.grupos = tg.value; });
    $('#cmp-ir').onclick = () => { S.valores = tv.value; S.grupos = tg.value; if (!S.origen) S.origen = { tipo: 'texto' }; calcular(); X.repintar(); };
    $('#cmp-ficha').onclick = () => {
      S.valores = FICHA.valores.join(', '); S.grupos = FICHA.grupos.join(', '); S.colores = FICHA.colores.slice();
      S.origen = { tipo: 'ficha' }; calcular(); X.repintar();
    };
    $('#cmp-borrar').onclick = () => { S.valores = ''; S.grupos = ''; S.colores = null; S.origen = null; S.res = null; S.error = null; S.entrada = null; X.repintar(); };
    const fi = $('#cmp-csv'), fl = $('#cmp-csv-l');
    fl.addEventListener('keydown', ev => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); fi.click(); } });
    fi.addEventListener('change', () => {
      const f = fi.files && fi.files[0]; if (!f) return;
      const lector = new FileReader();
      lector.onload = () => {
        const r = leerCSV(lector.result);
        if (r.error) { S.error = r.error; S.res = null; X.repintar(); return; }
        S.valores = r.valores.map(v => v == null ? '-' : String(v)).join('\n');
        S.grupos = r.grupos ? r.grupos.join('\n') : '';
        S.colores = r.colores; S.origen = { tipo: 'csv', nombre: f.name };
        calcular(); X.repintar();
      };
      lector.readAsText(f);
    });
  }

  const api = { PARAM, FICHA, topeU, prefijos, errorBloque, mejorCadena, puntuar, comparar, parecido, fronterasDe,
    leerValores, leerGrupos, leerCSV, pantalla, enganchar };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (typeof window !== 'undefined') window.Comparar = api;
})();
