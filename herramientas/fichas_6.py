"""Etapa 6, tarea 3: ficha de evidencia de cada candidato del top 5 (una página cada una) y lista histórica para completar.

Uso:  python -I herramientas/fichas_6.py   (después de consolidar_6.py y graficos_6.py)

Todo el texto sale de números ya calculados (etapas 3C, 4 y 5, M1 y `salidas/etapa6/`): aquí no se calcula nada nuevo,
solo se redacta con plantillas. Escribe `salidas/etapa6/fichas/fichas_top5.tex` y `.pdf` (cómo leer + 5 fichas) y
`salidas/etapa6/fichas/lista_historica.tex` y `.pdf`. Privado (lleva códigos de quipu): fuera de git.
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
SAL = RAIZ / "salidas"
D6 = SAL / "etapa6"
DF = D6 / "fichas"
ID_EXP = "E4-CB-01-oficial-completa"
NOMBRE = {"N3-01": "cadena completa de 6 bloques", "N0-02": "cadena corta de 3 bloques", "N1-24": "bordes de grupo"}


def esc(t) -> str:
    t = "" if t is None or (isinstance(t, float) and math.isnan(t)) else str(t)
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"),
                 ("{", "\\{"), ("}", "\\}"), ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}"), ("−", "\\textminus{}")):
        t = t.replace(a, b)
    return t


def n(x, d=2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "sin dato"
    s = f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", "\\,")
    return s.replace("-", "\\textminus{}")


def p_(p) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "sin dato"
    if p >= 0.01:
        return n(p, 2 if p >= 0.1 else 3)
    return n(p, int(math.ceil(-math.log10(p))) + 1)


def pct(x) -> str:
    return f"{round(100 * x)}\\,\\%"


def plural(k: int, uno: str, varios: str) -> str:
    return uno if k == 1 else varios


def clasificar_bloques(bloques: list) -> dict:
    """Bloques encontrados por N3-01, separados por lo que pide cada uno: cuadran con los valores registrados (sin cuerdas
    vacías y error ≤ 2 %), se acercan (sin vacías, error mayor) o solo cierran si una cuerda vacía tuviera cierto valor."""
    cuadran = [b for b in bloques if b.get("n_vacios", 0) == 0 and b["error"] <= 0.02]
    cerca = [b for b in bloques if b.get("n_vacios", 0) == 0 and b["error"] > 0.02]
    vacias = [b for b in bloques if b.get("n_vacios", 0) > 0]
    return {"cuadran": cuadran, "cerca": cerca, "vacias": vacias}


def frase_bloques(cb: dict) -> str:
    k = sum(len(v) for v in cb.values())
    if k == 0:
        return "no repite ningún bloque de la cadena de 6"
    partes = []
    if cb["cuadran"]:
        partes.append(f"{len(cb['cuadran'])} {plural(len(cb['cuadran']), 'cuadra', 'cuadran')} con los valores registrados")
    if cb["cerca"]:
        e = max(b["error"] for b in cb["cerca"])
        partes.append(f"{len(cb['cerca'])} se {plural(len(cb['cerca']), 'acerca', 'acercan')} (error de hasta {round(100 * e)}\\,\\%)")
    if cb["vacias"]:
        partes.append(f"{len(cb['vacias'])} solo {plural(len(cb['vacias']), 'cierra', 'cierran')} si cuerdas sin nudos "
                      "registrados tuvieran el valor que falta")
    return (f"repite {k} de los 6 bloques de la cadena: " + ", ".join(partes[:-1]) + (" y " if len(partes) > 1 else "")
            + partes[-1])


def z_(z) -> str:
    if z is None or (isinstance(z, float) and math.isnan(z)):
        return "sin dato"
    if not math.isfinite(z) or abs(z) > 8:
        return "$>$ 8*"
    return n(z)


def fragilidad(r, cb, vecinos) -> list[str]:
    f = []
    gana = round(r.percentil_senuelos * 51 - 1)
    f.append(f"No supera a las 50 listas falsas (fichas inventadas con la misma forma que QU1001): le gana a {gana} de las 50, "
             f"así que {50 - gana} {plural(50 - gana, 'lista inventada se le parece', 'listas inventadas se le parecen')} igual o más. "
             "Por eso no puede pasar de «a revisar».")
    rango = f"puestos {int(r.puesto_min_multiverso)} a {int(r.puesto_max_multiverso)}"
    if r.pct_top5_multiverso_B5000 >= 0.7:   # 7A (jurado simulado): no llamar «poco estable» a quien cumple la meta del multiverso
        f.append(f"Estable en el multiverso (top 5 en el {pct(r.pct_top5_multiverso_B5000)} de 35 configuraciones razonables; "
                 f"meta 70\\,\\%; {rango}), pero no ante el ruido de lectura: entra al top 5 en el {pct(r.frec_top5_bootstrap)} "
                 "de 300 réplicas (hace falta 50\\,\\%). El bootstrap usó 200 barajadas, así que subestima algo la estabilidad.")
    else:
        f.append(f"Poco estable: entra al top 5 en el {pct(r.frec_top5_bootstrap)} de 300 réplicas con un ruido de medición "
                 f"pequeño (hace falta 50\\,\\%) y en el {pct(r.pct_top5_multiverso_B5000)} de 35 configuraciones razonables "
                 f"(meta 70\\,\\%; {rango}). El bootstrap usó 200 barajadas, así que subestima algo la estabilidad.")
    if not r.aguanta_papel_1549:
        f.append(f"Con el papel de 1549 como plantilla (en vez de la ficha) queda en el puesto {int(r.puesto_papel)} de CB-01 "
                 "(etapa 4), fuera del top 5.")
    for e in ("N3-01", "N0-02", "N1-24"):
        pu = r[f"puesto_sin_{e}"]
        if pd.notna(pu) and pu >= 20 and pu >= r.puesto_cb01 + 10:
            f.append(f"Sin la entrada {e} ({NOMBRE[e]}) cae del puesto {r.puesto_cb01} al {int(pu)}: su lugar depende de ella.")
    if r.quitar_cuerda_saca_top10 > 0:
        f.append(f"Quitar una sola cuerda lo saca del top 10 en {r.quitar_cuerda_saca_top10} de sus {r.cuerdas} cuerdas.")
    if cb["vacias"]:
        k = sum(len(v) for v in cb.values())
        quien = ("Su único bloque solo cierra" if k == 1 else
                 f"{len(cb['vacias'])} de sus {k} bloques solo {plural(len(cb['vacias']), 'cierra', 'cierran')}")
        f.append(f"{quien} si una cuerda sin nudos registrados tuviera cierto valor (ver «qué revisar»).")
    if r.rep_frac >= 0.3:
        f.append(f"Nota en contra (TE-15): el {pct(r.rep_frac)} de sus cuerdas repite el valor de la cuerda que está "
                 f"{r.rep_lag} {plural(r.rep_lag, 'lugar', 'lugares')} antes; un patrón que se repite puede parecer una suma sin serlo.")
    if all(pd.isna(r[c]) or r[c] == 0 for c in ("zB_N1-23", "zB_N3-04", "zB_N1-24")):
        f.append("Los detectores de grupos y de color no tienen evidencia en este quipu (sin dato o todas sus barajadas dan "
                 "lo mismo); aun así el criterio del top 5 le da 0,69 en «grupos/color» por regla (debilidad anotada por la M1).")
    for v in vecinos:
        f.append(f"Comparte museo y procedencia con {esc(v[0])} (puesto {v[1]} de CB-01; números de museo vecinos): "
                 "pueden no ser independientes.")
    return f


def revisar(r, bloques, rev) -> list[str]:
    obj = {b["bloque"]: b for b in bloques}
    out = []
    for x in rev:
        b = obj.get(x.get("bloque"), {})
        if x["tipo"] == "vacio":
            out.append(f"Cuerda {x['posicion']}: está registrada sin nudos. Si tuviera {n(x['valor_que_cierra'], 0)}, el bloque "
                       f"de {n(b.get('objetivo', float('nan')), 0)} cerraría exacto. ¿Tiene nudos que no se leyeron?")
        elif x["tipo"] == "vacios":
            out.append(f"Cuerdas {', '.join(str(p) for p in x['posiciones'])}: sin nudos registrados dentro del bloque de "
                       f"{n(b.get('objetivo', float('nan')), 0)}; entre todas tendrían que sumar {n(x['valor_que_cierra'], 0)}.")
        elif x["tipo"] == "cuerda_de_total":
            out.append(f"Cuerda {x['posicion']}: vale la suma de las demás de su bloque; puede ser una cuerda de total (suma "
                       "doble) y no parte del bloque.")
    bordes = {d["bloque"]: d for d in json.loads(r.bordes_bloques)}
    coinciden = [(b, bordes[b["bloque"]]) for b in bloques if b["bloque"] in bordes and
                 any(bordes[b["bloque"]][k] for k in ("inicio_grupo", "fin_grupo", "inicio_color", "fin_color"))]
    for b, d in coinciden:
        que = []
        if d["inicio_grupo"] or d["fin_grupo"]:
            que.append("un espacio entre grupos")
        if d["inicio_color"] or d["fin_color"]:
            que.append("un cambio de color")
        out.append(f"El bloque de {n(b['objetivo'], 0)} (cuerdas {r_pos(r, b['desde'])}–{r_pos(r, b['hasta'])}) empieza o termina "
                   f"en {' y '.join(que)} según el catálogo: confirmarlo en la pieza.")
    ya = {b["bloque"] for b, _ in coinciden}
    bc = [x for x in rev if x["tipo"] == "borde_color" and x["bloque"] not in ya]
    bg = [x for x in rev if x["tipo"] == "borde_grupo" and x["bloque"] not in ya]
    if bg:
        tramos = "; ".join(f"{x['posiciones'][0]}–{x['posiciones'][1]}" for x in bg[:6])
        out.append(f"Espacios entre grupos: ¿los otros bloques empiezan o terminan donde hay un espacio físico? Cuerdas {tramos}.")
    if bc:
        tramos = "; ".join(f"{x['posiciones'][0]}–{x['posiciones'][1]}" for x in bc[:6])
        out.append(f"Colores: ¿cambia el color en sus extremos? Cuerdas {tramos}.")
    if not bloques:
        out.append("Como no repite ningún bloque, lo útil es confirmar los valores de las cuerdas y las cuerdas sin nudos "
                   "registrados (las × del dibujo): un valor mal leído puede abrir o cerrar una suma.")
    out.append("Para la lista histórica: estilo, fecha y procedencia del objeto (hoja aparte).")
    return out


_POS: dict = {}


def r_pos(r, orden: int) -> int:
    return int(_POS[r.unidad_id][orden])


def ficha_tex(r, fam_r, rev, vecinos) -> str:
    b3 = [b for b in json.loads(fam_r["evid__N3-01"] or "[]") if b.get("encontrado")]
    cb = clasificar_bloques(b3)
    p3, p2, p24 = (float(fam_r[f"p_valor__{e}"]) for e in ("N3-01", "N0-02", "N1-24"))
    lineas = []
    A = lineas.append
    A(f"\\section*{{Candidato {r.puesto_final}: {esc(r.codigo_qu)} ({esc(r.unidad_id.split('/')[1])})"
      f"\\hfill\\colorbox{{gris}}{{\\small\\textbf{{A revisar}}}}}}")
    A(f"{{\\small {esc(r.museo)}. Procedencia: {esc(r.procedencia) or 'sin dato'}"
      + (f" ({n(r.km_a_huanuco, 0)} km de Huánuco)" if pd.notna(r.km_a_huanuco) else "")
      + f". {r.n_cuerdas} cuerdas, {pct(r.frac_con_valor)} con valor. Puesto {r.puesto_cb01} en el ranking de CB-01.}}\\par")
    k_ok = len(cb["cuadran"])
    if k_ok == 6:
        nivel = "Es un posible \\emph{quipu homólogo} (un quipu que lleva la misma cuenta que la ficha)"
    elif k_ok >= 3:
        nivel = "Es un posible \\emph{quipu homólogo} parcial (homólogo: un quipu que lleva la misma cuenta que la ficha)"
    elif sum(len(v) for v in cb.values()) > 0:
        nivel = "Su parecido con la cadena de la ficha es débil"
    else:
        nivel = "Por ahora no es un quipu homólogo"
    dice = f"{nivel}. Frente a la ficha QU1001 (antes QU10001), {frase_bloques(cb)}. "
    con_art = {"N3-01": "la cadena completa de 6 bloques", "N0-02": "la cadena corta de 3 bloques",
               "N1-24": "cómo caen los cortes en los bordes de grupo"}
    rara = [con_art[e] for e, p in (("N3-01", p3), ("N0-02", p2), ("N1-24", p24)) if p < 0.05]
    if p3 >= 0.05:
        dice += (f"Ojo: sus barajadas también logran ese parecido con la cadena de 6 (p = {p_(p3)}); "
                 + (f"lo raro en él es {' y '.join(rara)}. " if rara else ""))
    elif rara and sum(len(v) for v in cb.values()) == 0:
        dice += (f"Aun así, sus tramos se acercan a las sumas de {' y de '.join(rara)} más que los de sus barajadas, "
                 "sin llegar a cerrar ningún bloque. ")
    elif rara:
        dice += f"Lo raro frente a sus barajadas es {' y '.join(rara)}. "
    A("\\smallskip\\noindent\\textbf{Lo que se puede decir.} " + dice
      + "Es, a lo sumo, \\emph{compatible en parte} con el modelo, no «el quipu de 1549»: listas inventadas encajan igual o mejor.\\par")
    gana = round(r.percentil_senuelos * 51 - 1)
    A(f"\\smallskip\\noindent\\textbf{{Por qué es «a revisar».}} Pasa el filtro de señal del corpus (q = {p_(r.q_bh)}; p global "
      f"= {p_(r.p_maxt)}), pero le gana solo a {gana} de las 50 listas falsas (haría falta ganarle a las 50) y entra al top 5 "
      f"en el {pct(r.frec_top5_bootstrap)} del bootstrap (hace falta 50\\,\\% para «moderada» y 80\\,\\% para «fuerte»).\\par")
    A("\\smallskip\\noindent\\includegraphics{fig/quipu_%d}\\par" % r.puesto_final)
    A("\\noindent\\includegraphics{fig/barajadas_%d}\\par" % r.puesto_final)
    sin_g = all(pd.isna(r[c]) or r[c] == 0 for c in ("zB_N1-23", "zB_N3-04", "zB_N1-24"))
    A("\\smallskip\\noindent\\begin{minipage}[t]{0.49\\textwidth}\\small\\textbf{Puntaje por partes}\\\\[2pt]")
    A("\\begin{tabular}{@{}lrr@{}}\\toprule Entrada de CB-01 & z & p \\\\ \\midrule")
    for e in ("N3-01", "N0-02", "N1-24"):
        pe = float(fam_r[f"p_valor__{e}"])
        A(f"{e} ({NOMBRE[e]}) & {z_(r[f'z_{e}'])} & {p_(pe) if pd.notna(r[f'z_{e}']) else 'sin evidencia'} \\\\")
    A("\\midrule \\multicolumn{3}{@{}l}{Criterio del top 5 (M1): P = " + n(r.P, 3) + "} \\\\")
    A(f"\\multicolumn{{3}}{{@{{}}l}}{{\\quad señal {n(r.S)} · especificidad {n(r.E)} · bloques {n(r.K)} · "
      f"grupos/color {n(r.G)}{' (sin dato: valor por regla)' if sin_g else ''}}} \\\\")
    A("\\bottomrule\\end{tabular}\\\\[2pt]")
    A("{\\footnotesize z: cuántas desviaciones está el real por encima del promedio de sus barajadas. "
      "*: casi todas las barajadas dan lo mismo, el z se dispara y no se lee como fuerza; vale el p. "
      "p con parada temprana (hasta 20\\,000 barajadas): en los p grandes para pronto y es aproximado, por eso no cuadra "
      "exacto con «llegan» del histograma (2000 fijas).}\\end{minipage}\\hfill")
    A("\\begin{minipage}[t]{0.49\\textwidth}\\small\\textbf{¿Es casualidad?}\\\\[2pt]")
    A("\\begin{tabular}{@{}lr@{}}\\toprule")
    A(f"Valor p de la combinación & {p_(r.p_comb)} \\\\")
    A(f"Valor q (corregido por 447 quipus) & {p_(r.q_bh)} \\\\")
    A(f"p global (el mejor del corpus barajado) & {p_(r.p_maxt)} \\\\")
    A(f"Listas falsas a las que gana & {gana} de 50 \\\\")
    A(f"En el top 5: bootstrap / configuraciones & {pct(r.frec_top5_bootstrap)} / {pct(r.pct_top5_multiverso_B5000)} \\\\")
    A(f"Rango de puesto (bootstrap, 95\\,\\%) & {int(r.rango_boot_bajo)}--{int(round(r.rango_boot_alto))} \\\\")
    A("\\bottomrule\\end{tabular}\\\\[2pt]")
    if r.LR_escala == "> máximo medible":
        lr = ("Escala verbal: la razón de verosimilitud cae más allá de lo calibrado con quipus plantados, así que no se "
              "traduce a palabras.")
    else:
        lr = (f"Escala verbal: la razón de verosimilitud da «{esc(r.LR_escala)}», pero se calibró con 1000 barajadas y "
              "plantados de puntaje bajo, así que en el corpus informa poco.")
    A("{\\footnotesize " + lr + " La clase del diseño es la que vale.}\\end{minipage}\\par")
    A("\\smallskip\\noindent\\begin{minipage}[t]{0.49\\textwidth}\\footnotesize\\textbf{Qué lo hace frágil}\\begin{itemize}")
    for x in fragilidad(r, cb, vecinos):
        A(f"\\item {x}")
    A("\\end{itemize}\\end{minipage}\\hfill")
    A("\\begin{minipage}[t]{0.49\\textwidth}\\footnotesize\\textbf{Qué tendría que revisar un arqueólogo en el museo}\\begin{itemize}")
    for x in revisar(r, b3, rev):
        A(f"\\item {x}")
    A("\\end{itemize}\\end{minipage}")
    A("\\newpage")
    return "\n".join(lineas)


PREAMBULO = r"""\documentclass[9pt]{extarticle}
\usepackage[a4paper,margin=1.4cm,top=1.2cm,bottom=1.2cm]{geometry}
\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage[utf8]{inputenc}
\usepackage[spanish,es-noshorthands]{babel}
\usepackage{graphicx,booktabs,xcolor,enumitem,tabularx}
\definecolor{gris}{HTML}{E6E6E6}\definecolor{acento}{HTML}{00799E}
\setlist[itemize]{leftmargin=1.1em,itemsep=1pt,topsep=2pt,parsep=0pt}
\setlength{\parindent}{0pt}\pagestyle{empty}
\begin{document}
"""

COMO_LEER = r"""\section*{Fichas de evidencia del top 5 --- cómo leerlas}
Buscamos en el corpus oficial quipus \emph{compatibles} con el modelo de Huánuco: la ficha QU1001 (antes QU10001), una reproducción
moderna del papel de 1549. La web del reto lo pide así: «La hipótesis espera dos bloques de 2.000. La ficha no es simétrica: el tramo
local suma 580, no 700. Busca estructuras comparables. No fuerces los datos a coincidir». Por eso no buscamos dos bloques iguales, sino
la \textbf{cadena} de la ficha: tramos de cuerdas seguidas que sumen, en el orden de las cuerdas, 800, 700, 800, 580, 500 y 500,
leyendo el quipu en los dos sentidos. Un \emph{quipu homólogo} sería otro quipu que lleva la misma cuenta.

\begin{itemize}
\item \textbf{CB-01}, la respuesta principal, junta tres detectores: la cadena completa de 6 bloques (N3-01), una cadena corta de 3
bloques que suman 800, 700 y 500 (N0-02) y si los cortes de los bloques caen en los espacios entre grupos de cuerdas (N1-24).
\item \textbf{Dibujo del quipu:} cada barra es una cuerda, con altura según su valor (escala logarítmica); en el acento, las
cuerdas de los bloques que repite de la cadena de 6; $\times$ = cuerda sin nudos registrados. Arriba de cada bloque: suma encontrada /
suma de la ficha (+? = con alguna cuerda vacía); en azul claro, los bloques de la cadena corta. La franja de abajo es el color de cada
cuerda y las líneas grises, los límites entre grupos. Debajo, tres histogramas: en gris, el puntaje de 2000 barajadas del mismo quipu,
y la línea, el quipu real, para cada detector.
\item \textbf{Barajadas:} el mismo quipu con sus cuerdas en otro orden. Si el quipu real se acerca a las sumas de la ficha más que
casi todas sus barajadas, el parecido no viene solo de sus números.
\item \textbf{Valor p:} la fracción de barajadas que se acercan tanto o más que el real. \textbf{Valor q:} lo mismo, corregido
porque probamos 447 quipus (si no, alguno saldría bajo por suerte). \textbf{p global:} con qué frecuencia el \emph{mejor} quipu de un
corpus barajado entero llega a ese valor (un control más estricto que el q). Ninguno es la probabilidad de que sea «el quipu de 1549».
\item \textbf{Listas falsas (señuelos):} 50 fichas inventadas con la misma forma que QU1001. Un candidato \emph{específico} de
Huánuco tendría que acercarse más a la ficha que a todas ellas. Ninguno lo logra, y eso no prueba que no sea Huánuco: el puntaje
depende casi todo del quipu (72\,\% de lo que varía) y casi nada de la lista (0,05\,\%); cada lista falsa, puesta en el lugar de la
ficha, gana entre 1 y 28 quipus del corpus, y la ficha gana 1 (revisión estadística posterior). Dice que el parecido es con la
\emph{forma} de la cuenta, no exclusivo de Huánuco.
\item \textbf{Bootstrap y configuraciones:} cuántas veces el candidato sigue en el top 5 si se mide con un poco de ruido o con otras
decisiones razonables (tolerancia, nulo, plantilla, cuerdas sin nudos).
\item \textbf{Clase} (regla fijada antes de ver los resultados): \emph{fuerte} pide q $<$ 0,05 o p global $<$ 0,05, $\geq$ 80\,\% en
el bootstrap, ganar a las listas falsas, aguantar con el papel de 1549 y 14 de 20 en la lista histórica; \emph{moderada}, q $<$ 0,20,
$\geq$ 50\,\% y ganar a las listas falsas; si no, \emph{a revisar}. Los cinco quedan \textbf{a revisar}.
\item \textbf{Cómo se eligió el top 5:} entre las 10 fichas con q $<$ 0,20, con un puntaje fijado antes de calcularlo (aunque después
de ver el ranking de la etapa 4) que suma, con el mismo peso, señal, especificidad, bloques repetidos y grupos o color. De los cuatro
más firmes ante cambios de configuración (puestos 1, 2, 4 y 6 de CB-01) solo entra el candidato 2: los otros tres no repiten ningún
bloque.
\end{itemize}

\textbf{El mensaje honesto:} en conjunto, el corpus tiene más orden de este tipo que sus barajadas (ninguna de 2000 versiones
barajadas del corpus llega al valor real: p = 0,0005, el mínimo que se puede medir con 2000), pero las listas falsas muestran que ese
orden no es propio de Huánuco: ningún quipu solo se parece a la ficha de forma exclusiva. Estas fichas dicen qué mirar en el museo para
salir de la duda.
\newpage
"""


def lista_historica_tex(lh, rk) -> str:
    out = [PREAMBULO.replace("\\pagestyle{empty}", "\\pagestyle{empty}\\usepackage{pdflscape}")]
    out.append(r"""\section*{Lista histórica del top 5 (para la persona de humanidades)}
Diez puntos por candidato (diseño, nivel D). Cada punto se califica 0 (no), 1 (dudoso) o 2 (sí), con una razón corta. La columna
«dato» trae lo que se pudo llenar solo (museo, procedencia, número de cuerdas y lo que dicen los detectores); \textbf{las casillas
vacías las llena la persona de humanidades}. La clase «fuerte» pide 14 de 20. Se devuelve en \texttt{salidas/etapa6/lista\_historica.csv}
(columnas \texttt{puntaje\_0a2} y \texttt{razon}).
""")
    for u, g in lh.groupby("puesto_final", sort=True):
        r = rk[rk["puesto_final"] == u].iloc[0]
        out.append(f"\\subsection*{{{u}. {esc(r.codigo_qu)} --- {esc(r.museo)}}}")
        out.append("\\begin{tabularx}{\\textwidth}{@{}p{3.2cm}Xp{1.1cm}p{3.6cm}@{}}\\toprule Punto & Dato & 0--2 & Razón \\\\ \\midrule")
        for _, x in g.iterrows():
            out.append(f"{esc(x.nombre)} & {esc(x.dato_automatico)} & \\fbox{{\\rule{{0pt}}{{6pt}}\\hspace{{12pt}}}} & \\\\[3pt]")
        out.append("\\bottomrule\\end{tabularx}")
    out.append("\\end{document}")
    return "\n".join(out)


def compilar(tex: Path):
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=tex.parent,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(r.stdout[-3000:])
        raise SystemExit(f"pdflatex falló en {tex.name}")
    print(f"   {tex.with_suffix('.pdf')}")


def main() -> int:
    rk = pd.read_csv(D6 / "ranking_final.csv")
    lh = pd.read_csv(D6 / "lista_historica.csv")
    fam = pd.read_parquet(SAL / "m1" / "familia_m1.parquet").set_index("unidad_id")
    cand = pd.read_parquet(SAL / "candidatos" / ID_EXP / "parte-0.parquet").set_index("unidad_id")
    top = rk[rk["en_top5"]].sort_values("puesto_final")
    lim = pd.read_parquet(SAL / "limpios" / "quipus_limpios.parquet", columns=["codigo_qu", "codigo_kh", "orden", "posicion"])
    lim["unidad_id"] = lim["codigo_qu"] + "/" + lim["codigo_kh"]
    for u, g in lim[lim["unidad_id"].isin(top["unidad_id"])].groupby("unidad_id"):
        _POS[u] = g.sort_values("orden")["posicion"].to_numpy()
    partes = [PREAMBULO, COMO_LEER]
    for _, r in top.iterrows():
        vv = rk[(rk["unidad_id"] != r.unidad_id) & (rk["museo"] == r.museo) & (rk["procedencia"] == r.procedencia)
                & rk["procedencia"].notna()]
        vecinos = list(zip(vv["codigo_qu"], vv["puesto_cb01"]))
        partes.append(ficha_tex(r, fam.loc[r.unidad_id], json.loads(cand.loc[r.unidad_id, "revisar_json"]), vecinos))
    partes.append("\\end{document}")
    DF.mkdir(parents=True, exist_ok=True)
    (DF / "fichas_top5.tex").write_text("\n".join(partes), encoding="utf-8")
    (DF / "lista_historica.tex").write_text(lista_historica_tex(lh, rk), encoding="utf-8")
    compilar(DF / "fichas_top5.tex")
    compilar(DF / "lista_historica.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
