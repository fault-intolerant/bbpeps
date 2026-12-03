"""TikZ figures in the style of the figures of the paper: the tree, the tensor and a code symmetry.

``figure(tensor)`` returns a standalone LaTeX document; compile it with pdflatex.
Colours follow the figures of the paper: a qubits green (qubitA), b qubits purple (qubitB),
horizontal tree edges blue and vertical ones orange (darker toward the first edge),
a virtual leg in the colour of its edge, and red for the X's of a virtual symmetry.
"""
from __future__ import annotations

PREAMBLE = r"""\documentclass[tikz,border=2pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb,bm}
\usetikzlibrary{arrows.meta}
\definecolor{tensorblue}{RGB}{38,84,150}
\definecolor{errororange}{RGB}{214,110,30}
\definecolor{stringred}{RGB}{186,40,48}
\definecolor{treeone}{RGB}{38,84,150}
\definecolor{qubitA}{RGB}{0,128,110}
\definecolor{qubitB}{RGB}{128,58,168}
"""


def _tex_poly(P):
    return ' + '.join(_tex_mono(t) for t in P)


def _tex_mono(t):
    s = ''.join(f'{v}^{{{e}}}' if e != 1 else v for v, e in (('x', t[0]), ('y', t[1])) if e)
    return s or '1'


def _alpha(t):
    return rf'\alpha_{{{t[0]}{t[1]}}}' if min(t) >= 0 and max(t) <= 9 else rf'\alpha_{{({t[0]},{t[1]})}}'


def _edge_colours(tensor):
    """Colour name of every edge, and the \\colorlet lines that define them."""
    names, defs = {}, []
    for kind, edges, base in (('h', tensor.horizontal, 'treeone'), ('v', tensor.vertical, 'errororange')):
        for k, e in enumerate(edges):
            name = f'{kind}{"abcdefghijklmnop"[k]}'
            mix = [f'{base}!55!black', f'{base}!88', f'{base}!60', f'{base}!40!black', f'{base}!45'][k % 5]
            defs.append(rf'\colorlet{{{name}}}{{{mix}}}')
            names[e] = name
    return names, defs


def _dot(tensor, t, p, r):
    """A bit: green if read by the a qubit, purple if by b, split if by both, open circle if by none."""
    x, y = p
    a, b = t in tensor.f, t in tensor.g
    if a and b:
        return (rf'\fill[qubitA] ({x:.3f},{y:.3f}) ++(0,{r}pt) arc (90:270:{r}pt) -- cycle;'
                rf' \fill[qubitB] ({x:.3f},{y:.3f}) ++(0,-{r}pt) arc (-90:90:{r}pt) -- cycle;')
    if a or b:
        return rf'\fill[{"qubitA" if a else "qubitB"}] ({x:.3f},{y:.3f}) circle ({r}pt);'
    return (rf'\fill[white] ({x:.3f},{y:.3f}) circle ({r + 0.4}pt);'
            rf' \draw[black,line width=0.8pt] ({x:.3f},{y:.3f}) circle ({r + 0.4}pt);')


def tree_panel(tensor, scale=0.68):
    """The supports of f and g on the lattice, joined by the tree (as in Figs. 2(b) and 4(a) of the paper)."""
    col, _ = _edge_colours(tensor)
    V = tensor.vertices
    x0, x1 = min(v[0] for v in V), max(v[0] for v in V)
    y0, y1 = min(v[1] for v in V), max(v[1] for v in V)
    out = [rf'\begin{{scope}}[scale={scale}]',
           rf'\draw[gray!35] ({x0 - 0.45},{y0 - 0.45}) grid[step=1] ({x1 + 0.45},{y1 + 0.45});']
    for (a, b) in reversed(tensor.horizontal + tensor.vertical):
        out.append(rf'\draw[{col[(a, b)]},line width=1.3pt] ({a[0]},{a[1]})--({b[0]},{b[1]});')
    for t in V:
        out.append(_dot(tensor, t, t, 2.8))
        tag = ('a' if t in tensor.f else '') + ('b' if t in tensor.g else '')
        if tag:
            colour = 'qubitA' if tag == 'a' else 'qubitB' if tag == 'b' else 'black'
            out.append(rf'\node[{colour},font=\scriptsize,above right=-1pt] at ({t[0]},{t[1]}) {{${tag}$}};')
    out.append(r'\end{scope}')
    out.append(rf'\node[anchor=north west,align=left,font=\scriptsize] at ({(x0 - 0.6) * scale:.2f},{(y0 - 0.6) * scale:.2f}) '
               rf'{{$f={_tex_poly(tensor.f)}$\\ $g={_tex_poly(tensor.g)}$\\ $(n_x,n_y)=({tensor.n_x},{tensor.n_y})$}};')
    return '\n'.join(out)


def _layout(tensor, unit=1.0):
    """Orthogonal layout of the tensor: every bit has a row and a column of its own.

    Columns are ordered by (t_x, t_y) and rows by (t_y, t_x), so the picture is the tree, sheared.
    One row in the middle is left free for the two parity nodes.
    Returns the bit positions, the width and height of the box, the unit and the free row.
    """
    V = tensor.vertices
    mid = len(V) // 2
    cx = {t: n for n, t in enumerate(sorted(V))}
    cy = {t: n + (n >= mid) for n, t in enumerate(sorted(V, key=lambda t: (t[1], t[0])))}
    pos = {t: ((1.5 + cx[t]) * unit, (1 + cy[t]) * unit) for t in V}
    return pos, (len(V) + 2) * unit, (len(V) + 2) * unit, unit, (1 + mid) * unit


def tensor_panel(tensor, symmetry=None, scale=0.38):
    """The wiring of the tensor (as in Figs. 3(b) and 4(b) of the paper): bits, virtual legs, parities.

    A horizontal leg runs along the row of its bit and a vertical leg along its column, so legs
    only cross at right angles.  symmetry = output of ``symmetry.virtual_symmetry``: the virtual qubits
    with an X are drawn red and marked with a cross, and the flipped bits get a red ring.
    """
    col, _ = _edge_colours(tensor)
    pos, W, H, u, ymid = _layout(tensor)
    lit = (lambda n, k: bool(symmetry and symmetry[n][k]))
    out = [rf'\begin{{scope}}[scale={scale}]',
           rf'\draw[tensorblue,thick,rounded corners=3pt,fill=tensorblue!5] (0,0) rectangle ({W:.2f},{H:.2f});']
    pa, pb = (0.6 * u, ymid), (W - 0.6 * u, ymid)
    out.append(r'\begin{scope}[line width=0.55pt]')
    for P, q, c in ((tensor.f, pa, 'qubitA'), (tensor.g, pb, 'qubitB')):
        out.append(rf'\draw[{c}] ' + ' '.join(f'({pos[t][0]:.3f},{pos[t][1]:.3f})--({q[0]:.3f},{q[1]:.3f})' for t in P) + ';')
    out.append(r'\end{scope}')
    e = 0.75 * u       # how far a leg sticks out of the box
    legs = []          # (leg name, index, colour, bit position, outer end, label position, letter)
    for k, (a, b) in enumerate(tensor.horizontal):            # the order of tensor.legs
        legs.append(('R', k, col[(a, b)], pos[a], (W + e, pos[a][1]), 'right', 'r'))
        legs.append(('L', k, col[(a, b)], pos[b], (-e, pos[b][1]), 'left', 'l'))
    for k, (a, b) in enumerate(tensor.vertical):
        legs.append(('U', k, col[(a, b)], pos[a], (pos[a][0], H + e), 'above', 'u'))
        legs.append(('D', k, col[(a, b)], pos[b], (pos[b][0], -e), 'below', 'd'))
    for name, k, colour, p, end, where, letter in legs:
        c = 'stringred' if lit(name, k) else colour
        label = letter if len(tensor.legs[name]) == 1 else f'{letter}_{{{k + 1}}}'
        out.append(rf'\draw[{c},line width=1.0pt] ({p[0]:.3f},{p[1]:.3f})--({end[0]:.3f},{end[1]:.3f});')
        out.append(rf'\node[{c},font=\scriptsize,{where}=-1pt] at ({end[0]:.3f},{end[1]:.3f}) {{${label}$}};')
        if lit(name, k):
            g = 0.45 * e
            x = {'R': (W + g, p[1]), 'L': (-g, p[1]), 'U': (p[0], H + g), 'D': (p[0], -g)}[name]
            out.append(rf'\node[stringred,font=\tiny\bfseries,fill=white,inner sep=0.2pt] at ({x[0]:.3f},{x[1]:.3f}) {{$X$}};')
    out.append(rf'\draw[qubitA,line width=1.1pt,-{{Stealth[length=4pt]}}] ({pa[0]:.3f},{pa[1]:.3f})--({-e:.3f},{pa[1]:.3f});')
    out.append(rf'\draw[qubitB,line width=1.1pt,-{{Stealth[length=4pt]}}] ({pb[0]:.3f},{pb[1]:.3f})--({W + e:.3f},{pb[1]:.3f});')
    out.append(rf'\node[fill=tensorblue!5,circle,inner sep=0pt,text=qubitA] at ({pa[0]:.3f},{pa[1]:.3f}) {{$\bm\oplus$}};')
    out.append(rf'\node[fill=tensorblue!5,circle,inner sep=0pt,text=qubitB] at ({pb[0]:.3f},{pb[1]:.3f}) {{$\bm\oplus$}};')
    out.append(rf'\node[qubitA,font=\footnotesize,left=-1pt] at ({-e:.3f},{pa[1]:.3f}) {{$a$}};')
    out.append(rf'\node[qubitB,font=\footnotesize,right=-1pt] at ({W + e:.3f},{pb[1]:.3f}) {{$b$}};')
    for t in tensor.vertices:
        out.append(_dot(tensor, t, pos[t], 2.4))
        if symmetry and symmetry['bits'][t]:
            out.append(rf'\draw[stringred,line width=0.9pt] ({pos[t][0]:.3f},{pos[t][1]:.3f}) circle (4.2pt);')
        out.append(rf'\node[font=\tiny,anchor=south west,inner sep=2.2pt] at ({pos[t][0]:.3f},{pos[t][1]:.3f}) {{${_alpha(t)}$}};')
    out.append(r'\end{scope}')
    return '\n'.join(out)


def code_symmetry_panel(module, m, xs, ys, scale=0.32):
    """The code symmetry lambda of the label m on a window of cells: selected checks are red squares."""
    f = module.code_symmetry(m, xs, ys)
    out = [rf'\begin{{scope}}[scale={scale}]']
    for i in range(len(xs)):
        for j in range(len(ys)):
            fill = 'stringred!80' if f[i, j] else 'white'
            out.append(rf'\filldraw[draw=gray!45,fill={fill}] ({i},{j}) rectangle ({i + 1},{j + 1});')
    out.append(rf'\draw[->,gray!60!black] (0,-0.5)--(2.2,-0.5) node[right,font=\tiny] {{$x$}};')
    out.append(rf'\draw[->,gray!60!black] (-0.5,0)--(-0.5,2.2) node[above,font=\tiny] {{$y$}};')
    out.append(r'\end{scope}')
    return '\n'.join(out)


def figure(tensor, module=None, label=None, window=12):
    """Standalone document: (a) the tree, (b) the tensor; with a label m also (c) its code symmetry.

    With ``module`` and ``label`` the tensor panel shows the virtual symmetry of the tensor at the origin.
    """
    from .anyons import virtual_symmetry
    symmetry = virtual_symmetry(tensor, module, label) if module is not None and label is not None else None
    _, defs = _edge_colours(tensor)
    V = tensor.vertices
    wa = 0.68 * (max(v[0] for v in V) - min(v[0] for v in V)) + 2.6
    wb = 0.38 * _layout(tensor)[1] + 2.6
    x0, y0 = min(v[0] for v in V), min(v[1] for v in V)
    body = [PREAMBLE, r'\begin{document}', r'\begin{tikzpicture}[font=\footnotesize,>=Stealth]', *defs,
            rf'\begin{{scope}}[shift={{({0.5 - 0.68 * x0:.2f},{0.3 - 0.68 * y0:.2f})}}]', tree_panel(tensor), r'\end{scope}',
            rf'\begin{{scope}}[xshift={wa + 0.9:.2f}cm]', tensor_panel(tensor, symmetry), r'\end{scope}']
    if symmetry is not None:
        body += [rf'\begin{{scope}}[xshift={wa + wb + 0.6:.2f}cm]', code_symmetry_panel(module, label, range(window), range(window)),
                 r'\end{scope}']
    body += [r'\end{tikzpicture}', r'\end{document}', '']
    return '\n'.join(body)
