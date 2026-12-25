"""Draw the swimming orca and its streaklines as two looping SVGs, one per GitHub theme.

GitHub shows images but runs no scripts, so the motion has to live inside the SVG: every
line is stored at 20 moments of the beat and the browser blends from one to the next.
Straight blending would flatten the vortices, so in the wake the nodes of a line ride with
the water. Lines are quadratic B-splines written with the "t" command, two numbers per node.
"""
import sys

import numpy as np
from scipy.linalg import solve_banded
from scipy.spatial import cKDTree

import orca
from trace import Flow

W, H = 1692, 560                          # drawing size; GitHub shows it at about half
BODY, NOSE, AXIS = 560., 230., 302.       # orca: length, x of the nose, y of the body axis
GAP, FIRST = 19., 24.                     # distance between lines, and of the first from the axis
EDGE = 26.                                # no lines closer than this to the top and bottom edges
BEAT = 4.8                                # seconds per tail beat
KEYS = 20                                 # stored moments per beat, for the lines
FINE = 6                                  # path units per drawing unit
STROKE = 1.7

THEMES = dict(
    dark=dict(line='#dcebf5', near='#8fb8de', body='#040608', rim='#dcebf5', rim_op=.5, white='#f2f7fa',
              saddle='#66727d', fin='#dcebf5', fin_op=.5),
    light=dict(line='#0b0f14', near='#2f74ab', body='#0b0f14', rim='#0b0f14', rim_op=1, white='#ffffff',
               saddle='#7f8b96', fin='#ffffff', fin_op=1))


# --- where a line is ---------------------------------------------------------------------
def at(line, m, age, rate):
    """Points of a line at data frame m, `age` beats after their release."""
    phase, pos = line; tau = m/rate - age
    lap = np.ceil(-tau - 1e-12).astype(int); out = np.empty((len(tau), 2))
    for k in np.unique(lap):
        i = lap == k; now = pos[:, min(m + k*rate, pos.shape[1] - 1)]
        out[i] = np.c_[np.interp(tau[i] + k, phase, now[:, 0]), np.interp(tau[i] + k, phase, now[:, 1])]
    return out


def curvature(p):
    d = np.gradient(p, axis=0); dd = np.gradient(d, axis=0); step = np.hypot(*d.T) + 1e-9
    return np.abs(d[:, 0]*dd[:, 1] - d[:, 1]*dd[:, 0])/step**3, step


def demand(k):
    """Nodes per unit length: by sagitta on gentle bends, by turning angle on tight ones."""
    k = np.minimum(k, 1/9); return .4*np.maximum(np.sqrt(k) + .010, 5*k)


def share(density, x):
    """Nodes at equal steps of the integral of a density."""
    c = np.r_[0, np.cumsum((density[1:] + density[:-1])/2*np.diff(x))]
    return np.interp(np.linspace(0, c[-1], max(3, int(np.ceil(c[-1]))) + 1), c, x)


def smooth(v, w):
    k = np.hanning(2*w + 1); return np.convolve(np.pad(v, w, 'edge'), k/k.sum(), 'valid')


# --- nodes -------------------------------------------------------------------------------
def nodes(flow, line, riding, detail):
    """Node positions at KEYS + 1 moments of the beat (the last repeats the first)."""
    phase, pos = line; rate, laps = flow.rate, flow.beats; moments = range(0, rate + 1, rate//KEYS)
    gone = pos[..., 0] > W + 50
    end = min((np.where(gone.any(1), gone.argmax(1), pos.shape[1] - 1)/rate - phase).max(), laps - 1.2)
    age = np.linspace(0, end, 1500); da = age[1]; need, bend, tail = np.zeros(1500), np.zeros(1500), []
    for m in range(0, rate, 4):
        p = at(line, m, age, rate); k, step = curvature(p); seen = (p[:, 0] > -20) & (p[:, 0] < W + 10)
        need = np.maximum(need, demand(k)*step*seen/da); bend = np.maximum(bend, k)
        tail.append(np.interp(NOSE + .93*BODY, np.maximum.accumulate(p[:, 0]), age))
    if not riding:                                                 # nodes at a fixed age
        a = share(detail*need, age)
        return np.stack([at(line, m, a, rate) for m in moments])

    # In the wake, nodes ride with the water. Upstream the line barely bends, so they may run
    # ahead of it and fewer are needed; the limit is how far a straight step cuts a bend.
    tail = min(tail); stream = flow.beat*BODY/KEYS; w = int(.10/da)
    fast = np.clip(np.sqrt(8*.35/np.maximum(bend, 1e-5))/stream, .8, 4)
    fast = smooth(np.array([fast[max(0, i - w):i + w + 1].min() for i in range(1500)]), w)
    r = np.clip((tail - age)/.35, 0, 1); fast = 1 + (fast - 1)*r*r*(3 - 2*r)
    clock = np.r_[0, np.cumsum((1/fast[1:] + 1/fast[:-1])/2*da)]; clock += tail - np.interp(tail, age, clock)

    phi = np.linspace(0, 1, 2401); need = np.full(2401, 22*.4)
    for m in range(0, rate*(laps - 1), 3):
        p = np.c_[np.interp(phi, phase, pos[:, m, 0]), np.interp(phi, phase, pos[:, m, 1])]
        i = np.where((m/rate - phi > tail - .25) & (p[:, 0] < .97*W))[0]
        if len(i) < 9: continue
        i = np.arange(i[0], i[-1] + 1); k, step = curvature(p[i])
        need[i] = np.maximum(need[i], demand(k)*step*np.clip((W - p[i, 0])/(.2*W), .35, 1)*2400)
    need = np.maximum(smooth(np.r_[need[-31:-1], need, need[1:31]], 15)[30:-30], 22*.4)
    ride = share(detail*need, phi)[:-1]
    t0 = np.concatenate([lap - ride[::-1] for lap in range(int(end) + 3)])
    t0 = t0[(t0 > clock[0] - 1) & (t0 < end + .02)]
    where = lambda t: np.where(t > age[-1], t, np.interp(t, clock, age))
    return np.stack([at(line, m, np.minimum(where(t0 + m/rate), laps - 1.05), rate) for m in moments])


def controls(q):
    """Control points of the uniform quadratic B-spline that goes through the nodes."""
    n = len(q); band = np.full((3, n), 1/8); band[1] = 6/8
    band[1, 0] = band[1, -1] = 1; band[0, 1] = band[2, -2] = 0
    return solve_banded((1, 1), band, q)


def points(c, k=6):
    """Points along that spline."""
    m = (c[1:] + c[:-1])/2; m[0], m[-1] = c[0], c[-1]; u = np.arange(k)[:, None]/k
    return np.concatenate([(1-u)**2*m[i] + 2*u*(1-u)*c[i+1] + u*u*m[i+1] for i in range(len(c) - 2)] + [m[-1:]])


def distance(a, b):
    """From points a to the polyline b."""
    d = np.diff(b, axis=0); _, i = cKDTree(np.concatenate([b[:-1] + d*u for u in (0, .25, .5, .75)])).query(a, k=6)
    i %= len(d); u = np.clip(((a[:, None] - b[i])*d[i]).sum(2)/((d[i]**2).sum(2) + 1e-12), 0, 1)
    return np.hypot(*(a[:, None] - b[i] - u[..., None]*d[i]).transpose(2, 0, 1)).min(1)


def error(flow, line, c):
    """Largest distance between what the browser shows and the traced line, also between moments."""
    phase, pos = line; rate = flow.rate; d = rate//KEYS; worst = 0
    for k in range(0, KEYS, 3):
        for r in (0, d//2):
            m = k*d + r; tau = np.sort(np.concatenate([phase[:-1] - lap for lap in range(flow.beats)]))
            tau = tau[(tau <= m/rate) & (tau > m/rate - flow.beats + 1.3)]
            true = at(line, m, m/rate - tau, rate); true = true[true[:, 0] < W + 40]
            shown = points(c[k] + (c[k+1] - c[k])*r/d); inside = lambda p, a, b: p[(p[:, 0] > a) & (p[:, 0] < b)]
            worst = max(worst, distance(inside(shown, 0, .9*W), true).max(),
                        np.percentile(distance(inside(true, 5, .88*W), shown), 99.5))
    return worst


def lines(flow):
    """Every line as KEYS + 1 lists of control points, with as few nodes as the tolerance allows."""
    up, down = np.arange(FIRST, AXIS - EDGE, GAP), np.arange(FIRST, H - AXIS - EDGE, GAP)
    for y in np.r_[-up[::-1], down]:
        line, best = flow.line(y), None
        for riding in ((False, True) if abs(y) > 110 else (True,)):
            for detail in (.62, .75, .9, 1.1, 1.35):
                c = np.stack([controls(q) for q in nodes(flow, line, riding, detail)]); e = error(flow, line, c)
                if best is None or e < .8*best[0]: best = e, c
                if e < 1.25: break
            if best[0] < 1.25: break
        print(f'line {y:7.1f}: {best[1].shape[1]:3d} nodes, off by {best[0]:.2f} at most', flush=True)
        yield y, best[1]


# --- svg ---------------------------------------------------------------------------------
def join(v):
    return ''.join(str(x) if i == 0 or x < 0 else f' {x}' for i, x in enumerate(v))


def curve(c):
    """Integer path. "t" mirrors the last handle, so each rounding error is fed into the next node."""
    c = c*FINE; pen, handle = np.rint(c[0]).astype(int), np.rint(c[1]).astype(int)
    start, out = pen, []
    for k in range(1, len(c) - 1):
        end = np.rint((handle + c[k+1])/2 if k < len(c) - 2 else c[-1]).astype(int)
        out += [*(handle - pen), *(end - pen)] if k == 1 else [*(end - pen)]
        pen, handle = end, 2*end - handle
    return f'M{start[0]} {start[1]}q{join(out[:4])}t{join(out[4:])}'


def outline(path, scale=8):
    p = np.array([q for seg in path for q in (seg if isinstance(seg[0], tuple) else (seg,))])
    p = np.rint((p*BODY/1000 + (NOSE, AXIS))*scale).astype(int); pen, out = p[0], []
    for i in range(1, len(p), 3): out += list((p[i:i+3] - pen).ravel()); pen = p[i+2]
    return f'M{p[0][0]} {p[0][1]}c{join(out)}z'


def svg(theme, water):
    t = THEMES[theme]; phases = np.arange(33)/32
    shapes = [(orca.silhouette, 'class="b"')] + [
        (lambda ph, path=path: orca.pose(path, ph), look) for path, look in (
            (orca.SADDLE, f'fill="{t["saddle"]}"'), (orca.WHITE, f'fill="{t["white"]}"'),
            (orca.EYE_PATCH, f'fill="{t["white"]}"'), (orca.FLIPPER, 'class="f"'))]
    body = [([outline(f(ph)) for ph in phases], look) for f, look in shapes]
    strokes = []
    for near in (False, True):                                     # lines that touch the wake go on top
        for y, d in water:
            if (abs(y) < FIRST + 1.5*GAP) != near: continue
            fade = 1 - (abs(y)/(AXIS if y < 0 else H - AXIS))**2
            strokes.append((d, f'stroke="url(#{"n" if near else "l"})" opacity="{.95 if near else .76*fade:.2f}"'))

    def group(cls, moving):
        def path(d, look):
            tag = f'<path {look} d="{d[0]}"'
            return tag + (f'><animate attributeName="d" dur="{BEAT}s" repeatCount="indefinite" values="{";".join(d)}"/></path>' if moving else '/>')
        return (f'<g class="{cls}"><g fill="none" stroke-width="{STROKE*FINE:.3g}" stroke-linecap="round" stroke-linejoin="round" '
                f'transform="scale({1/FINE:.5f})">{"".join(path(*s) for s in strokes)}</g>'
                f'<g transform="scale(.125)">{"".join(path(*s) for s in body)}</g></g>')

    def gradient(name, color):
        stops = ''.join(f'<stop offset="{o}" stop-color="{color}" stop-opacity="{a}"/>' for o, a in ((0, 0), (.1, 1), (.8, 1), (1, 0)))
        return f'<linearGradient id="{name}" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="{W*FINE}" y2="0">{stops}</linearGradient>'

    style = (f'.b,.f{{fill:{t["body"]};stroke-width:{STROKE*8:.3g};stroke-linejoin:round}}'
             f'.b{{stroke:{t["rim"]};stroke-opacity:{t["rim_op"]}}}.f{{stroke:{t["fin"]};stroke-opacity:{t["fin_op"]}}}'
             '.still{display:none}@media(prefers-reduced-motion:reduce){.moving{display:none}.still{display:inline}}')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t">'
            f'<title id="t">An orca swimming, and the water it moves</title><style>{style}</style>'
            f'<defs>{gradient("l", t["line"])}{gradient("n", t["near"])}</defs>{group("moving", True)}{group("still", False)}</svg>\n')


if __name__ == '__main__':
    data, out = (sys.argv[1:] + ['beat.bin', '../assets'][len(sys.argv) - 1:])[:2]
    water = [(y, [curve(k) for k in c]) for y, c in lines(Flow(data, BODY, NOSE, AXIS, W))]
    for theme in THEMES:
        with open(f'{out}/orca-{theme}.svg', 'w') as f: f.write(svg(theme, water))
