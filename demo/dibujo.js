/* Dibujo de quipus en SVG para PiBot (demo/index.html), que usa `nudos`.
   El dibujo de cuerdas y nudos viene de la guía visual del proyecto (ux/referencias/guia-visual/index.html):
   centenas y decenas como nudos simples, unidades como nudo largo (o en ocho si es 1). Se agregó:
   - los grupos físicos como huecos en la cuerda principal (la posición es la variable n.º 1);
   - la barra «Σ» encima o debajo de cada bloque (idea del Khipu Field Guide) y los arcos de suma (idea de K-CAT);
   - el modo «patrón de color» (color 1, 2, 3 por orden de aparición) y las cuerdas vacías punteadas. */
(function () {
  'use strict';
  const PATRON = ['var(--patron-1)', 'var(--patron-2)', 'var(--patron-3)'];

  function esc(s) { return String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }

  function digitos(v) { v = Math.max(0, Math.min(9999, Math.round(v))); return { m: Math.floor(v / 1000), h: Math.floor(v / 100) % 10, t: Math.floor(v / 10) % 10, u: v % 10 }; }

  /* Color de una cuerda: en modo real, el RGB del código de Ascher; en modo patrón, el patrón 1–3 o gris. */
  function colorDe(cuerda, rgb, modo) {
    if (cuerda.color == null) return { a: 'var(--sin-color)', b: null, rayas: true };
    if (modo === 'patron') {
      const k = cuerda.canon;
      return { a: k >= 0 && k < 3 ? PATRON[k] : 'var(--patron-otro)', b: null, num: k >= 0 ? k + 1 : null };
    }
    const partes = String(cuerda.color).split(/[:\-%|]/);
    return { a: rgb[partes[0]] || 'var(--sin-color)', b: partes[1] ? (rgb[partes[1]] || null) : null };
  }

  function nudos(x, y0, L, v, k, relleno) {
    const d = digitos(v); let o = '';
    const zona = (n, a, b) => {
      if (!n) return; const zh = (b - a) * L, g = Math.min(k * 1.9, zh / n), st = y0 + a * L + (zh - g * (n - 1)) / 2;
      for (let j = 0; j < n; j++) o += `<ellipse cx="${x}" cy="${st + g * j}" rx="${k}" ry="${k * .68}" fill="${relleno}" stroke="rgba(0,0,0,.55)" stroke-width="1"/>`;
    };
    zona(d.m, .06, .2); zona(d.h, .24, .46); zona(d.t, .5, .7);
    if (d.u === 1) { const cy = y0 + .85 * L; o += `<ellipse cx="${x}" cy="${cy - k * .7}" rx="${k * .8}" ry="${k * .7}" fill="${relleno}" stroke="rgba(0,0,0,.55)"/><ellipse cx="${x}" cy="${cy + k * .7}" rx="${k * .8}" ry="${k * .7}" fill="${relleno}" stroke="rgba(0,0,0,.55)"/>`; }
    else if (d.u > 1) { const h = Math.min(d.u * k * .95, .2 * L), cy = y0 + .855 * L; o += `<rect x="${x - k}" y="${cy - h / 2}" width="${2 * k}" height="${h}" rx="${k * .9}" fill="${relleno}" stroke="rgba(0,0,0,.55)"/>`; for (let j = 1; j < d.u; j++) o += `<path d="M${x - k * .8} ${cy - h / 2 + h * j / d.u}h${k * 1.6}" stroke="rgba(0,0,0,.35)"/>`; }
    return o;
  }

  function cuerdaSVG(x, y1, y2, col, w, vacio) {
    const halo = `<line x1="${x}" y1="${y1}" x2="${x}" y2="${y2}" stroke="var(--halo)" stroke-width="${w + 2.5}" stroke-linecap="round"/>`;
    const dash = vacio ? ` stroke-dasharray="${w * 1.6} ${w * 1.4}"` : '';
    let o = halo + `<line x1="${x}" y1="${y1}" x2="${x}" y2="${y2}" stroke="${col.a}" stroke-width="${w}" stroke-linecap="round"${dash}/>`;
    if (col.b && !vacio) o += `<line x1="${x}" y1="${y1}" x2="${x}" y2="${y2}" stroke="${col.b}" stroke-width="${w}" stroke-dasharray="${w * 1.4} ${w * 1.4}"/>`;
    if (col.rayas) o += `<line x1="${x}" y1="${y1}" x2="${x}" y2="${y2}" stroke="var(--tela)" stroke-width="${w * .45}" stroke-dasharray="2 3"/>`;
    return o;
  }

  /* Posiciones horizontales: un paso por cuerda y un hueco extra entre grupos físicos. */
  function posiciones(cuerdas, ancho, margen, extraHueco) {
    let huecos = 0;
    for (let i = 1; i < cuerdas.length; i++) if (cuerdas[i].grupo !== cuerdas[i - 1].grupo) huecos += extraHueco(i);
    const paso = (ancho - 2 * margen) / Math.max(1, cuerdas.length + huecos);
    const xs = []; let x = margen + paso / 2;
    for (let i = 0; i < cuerdas.length; i++) {
      if (i > 0 && cuerdas[i].grupo !== cuerdas[i - 1].grupo) x += paso * extraHueco(i);
      xs.push(x); x += paso;
    }
    return { xs, paso };
  }

  /* Dibuja un quipu. `cuerdas`: [{valor, color, canon, grupo, etiqueta}], `bloques`: [{desde, hasta, lado, texto, estado}]
     opciones: ancho, alto, modo ('real'|'patron'), rgb, mini, sel (índice), barras ('arriba'|'abajo'), id, huecoDe(i) */
  function quipu(cuerdas, bloques, op) {
    const W = op.ancho, H = op.alto, mini = !!op.mini, m = mini ? 4 : 14;
    const extra = op.huecoDe || (() => 1.2);
    const { xs, paso } = posiciones(cuerdas, W, m, extra);
    const barrasArriba = op.barras !== 'abajo';
    const yTop = mini ? 6 : (barrasArriba ? 72 : 16), espacioAbajo = mini ? 14 : (barrasArriba ? 34 : 84);
    const y0 = yTop, L = H - yTop - espacioAbajo;
    const w = Math.max(mini ? 1.5 : 2, Math.min(mini ? 3 : 6, paso * .32)), k = Math.max(2.4, Math.min(6, paso * .3));
    let o = `<rect x="0" y="0" width="${W}" height="${H}" rx="${mini ? 4 : 10}" fill="var(--tela)"/>`;
    // cuerda principal, cortada en cada grupo para que se vean los huecos
    let ini = 0;
    for (let i = 1; i <= cuerdas.length; i++) {
      if (i === cuerdas.length || cuerdas[i].grupo !== cuerdas[i - 1].grupo) {
        const xa = xs[ini] - paso * .55, xb = xs[i - 1] + paso * .55;
        o += `<path d="M${xa} ${y0}H${xb}" stroke="var(--principal)" stroke-width="${mini ? 3 : 6}" stroke-linecap="round"/>`;
        ini = i;
      }
    }
    // bloques: franja detrás de las cuerdas
    (bloques || []).forEach(b => {
      const xa = xs[b.desde] - paso * .48, xb = xs[b.hasta] + paso * .48;
      // en modo patrón la franja va en gris, para no confundir sus colores con los de las cuerdas
      const fill = op.modo === 'patron' ? 'var(--neutro)' : b.lado === 'estado' ? 'var(--estado)' : b.lado === 'comunidad' ? 'url(#rayas-com)' : 'var(--neutro)';
      if (b.estado !== 'falta') o += `<rect x="${xa}" y="${y0 + 3}" width="${xb - xa}" height="${L}" fill="${fill}" opacity="${b.tenue ? .08 : .3}"/>`;
      if (mini && b.estado !== 'falta') o += `<rect x="${xa}" y="${H - 11}" width="${Math.max(3, xb - xa)}" height="8" rx="2" fill="${fill}" opacity="${b.tenue ? .45 : 1}"/>`;
    });
    // cuerdas
    cuerdas.forEach((c, i) => {
      const col = colorDe(c, op.rgb || {}, op.modo);
      const x = xs[i], vacio = c.valor == null;
      if (op.sel === i) o += `<line x1="${x}" y1="${y0}" x2="${x}" y2="${y0 + L}" stroke="var(--resalte)" stroke-width="${w + 9}" stroke-linecap="round" opacity=".55"/>`;
      o += cuerdaSVG(x, y0 + 2, y0 + L, col, w, vacio);
      if (!mini && !vacio) o += nudos(x, y0, L, c.valor, k, col.a.startsWith('var(--patron') ? col.a : (op.rgb[String(c.color).split(/[:\-%|]/)[0]] || '#999'));
      if (!mini && op.modo === 'patron' && col.num && paso >= 11) o += `<text x="${x}" y="${y0 + L + 15}" text-anchor="middle" class="t-chico" fill="var(--tinta-tela)">${col.num}</text>`;
      else if (!mini && op.etiquetas && (paso >= 16 || i === 0 || Number(c.etiqueta) % 5 === 0)) o += `<text x="${x}" y="${y0 + L + 15}" text-anchor="middle" class="t-chico" fill="var(--tinta-tela)">${esc(c.etiqueta)}</text>`;
      if (!mini) o += `<rect class="golpe" data-i="${i}" x="${x - paso / 2}" y="${y0 - 6}" width="${paso}" height="${L + 12}" fill="transparent"/>`;
    });
    // barras Σ; las etiquetas se escalonan en filas para que no se encimen
    const ocupado = [];
    if (!mini) (bloques || []).forEach(b => {
      const xa = xs[b.desde] - paso * .45, xb = xs[b.hasta] + paso * .45, cx = (xa + xb) / 2;
      const color = b.lado === 'estado' ? 'var(--estado)' : b.lado === 'comunidad' ? 'var(--comunidad)' : 'var(--tinta-tela-2)';
      const dash = b.estado === 'falta' || b.estado === 'lejos' ? ' stroke-dasharray="5 4"' : '';  // punteado = no encontrado
      const yb = barrasArriba ? y0 - 14 : y0 + L + 24, d = barrasArriba ? 7 : -7;
      o += `<path d="M${xa} ${yb + d}V${yb}H${xb}V${yb + d}" stroke="${color}" stroke-width="${b.tenue ? 2 : 3.5}" fill="none"${dash} opacity="${b.tenue ? .55 : 1}"/>`;
      b._ylab = yb;
      if (b.texto) {
        const mitad = String(b.texto).length * 5.2 + 6, tx = Math.max(m + mitad, Math.min(W - m - mitad, cx));
        let fila = 0;
        while (ocupado.some(r => r.fila === fila && tx - mitad < r.b && tx + mitad > r.a)) fila++;
        ocupado.push({ a: tx - mitad, b: tx + mitad, fila });
        const ty = barrasArriba ? yb - 8 - fila * 19 : yb + 22 + fila * 19;
        b._ylab = barrasArriba ? ty - 14 : ty + 6;
        o += `<text x="${tx}" y="${ty}" text-anchor="middle" class="t-sigma" fill="var(--tinta-tela)" opacity="${b.tenue ? .6 : 1}">${esc(b.texto)}</text>`;
      }
      b._cx = cx; b._y = yb;
    });
    const defs = `<defs><pattern id="rayas-com" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="8" height="8" fill="var(--comunidad)" opacity=".5"/><rect width="4" height="8" fill="var(--comunidad)"/></pattern></defs>`;
    return { svg: `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(op.etiquetaAria || '')}" ${op.id ? `id="${op.id}"` : ''}>${defs}${o}</svg>`, xs, paso, y0, L };
  }

  /* Candidato encima del modelo, con un arco por bloque. Devuelve el SVG combinado. */
  function comparacion(cand, modelo, op) {
    const W = op.ancho, H1 = op.altoCand, H2 = op.altoModelo, gap = op.espacio || 90;
    const a = quipu(cand.cuerdas, cand.bloques, { ...op, alto: H1, barras: 'abajo', id: null });
    const b = quipu(modelo.cuerdas, modelo.bloques, { ...op, alto: H2, barras: 'arriba', sel: null, etiquetas: true, id: null });
    let arcos = '';
    cand.bloques.forEach(bc => {
      const bm = modelo.bloques.find(x => x.clave === bc.clave);
      if (!bm || bc.sinArco || bc._cx == null || bm._cx == null) return;  // solo se unen los bloques encontrados (U2)
      const y1 = bc._ylab + 4, y2 = H1 + gap + bm._ylab - 4;
      const color = bc.lado === 'estado' ? 'var(--estado)' : 'var(--comunidad)';
      const dash = bc.lado === 'comunidad' ? ' stroke-dasharray="10 5"' : '';
      arcos += `<path d="M${bc._cx} ${y1} C ${bc._cx} ${(y1 + y2) / 2}, ${bm._cx} ${(y1 + y2) / 2}, ${bm._cx} ${y2}" stroke="${color}" stroke-width="${bc.dudoso ? 2 : 3.5}" opacity="${bc.dudoso ? .55 : 1}" fill="none"${dash}/>`;  // dudoso = cierra solo si las vacías valen lo justo
      arcos += `<circle cx="${bc._cx}" cy="${y1}" r="5" fill="${color}"/><circle cx="${bm._cx}" cy="${y2}" r="6" fill="none" stroke="${color}" stroke-width="3"/>`;
    });
    const inner = s => s.replace(/^<svg[^>]*>/, '').replace(/<\/svg>$/, '');
    const total = H1 + gap + H2;
    return `<svg viewBox="0 0 ${W} ${total}" width="100%" role="img" aria-label="${esc(op.etiquetaAria || '')}"><g class="cand">${inner(a.svg)}</g><g transform="translate(0 ${H1 + gap})" class="modelo">${inner(b.svg)}</g>${arcos}</svg>`;
  }

  // `nudos` también lo usa PiBot (demo/index.html, pibot.js) para sus cuerdas finas sobre papel; `quipu` y `comparacion`
  // quedan por compatibilidad.
  window.Dibujo = { quipu, comparacion, colorDe, esc, nudos };
})();
