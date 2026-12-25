"""Streaklines: where dye would be if it were released upstream, always from the same points.

The solver leaves one tail beat of velocity fields that repeats. Particles are marched
through it with fourth order Runge-Kutta. Between two neighbours that drift apart a new
one is released, until every line is resolved, however much the wake stretches it.
"""
import numba as nb
import numpy as np


@nb.njit(fastmath=True)
def velocity(F, x, y, phase):
    """Linear interpolation in time and space."""
    n, h, w = F.shape[:3]
    t = phase*n; k = int(np.floor(t)); r = t - k
    x = min(max(x, 0.), w - 1.001); y = min(max(y, 0.), h - 1.001)
    i, j = int(x), int(y); a, b = x - i, y - j
    u = v = 0.
    for kk, wt in ((k % n, 1 - r), ((k + 1) % n, r)):
        for jj, wy in ((j, 1 - b), (j + 1, b)):
            for ii, wx in ((i, 1 - a), (i + 1, a)):
                c = wt*wy*wx; u += c*F[kk, jj, ii, 0]; v += c*F[kk, jj, ii, 1]
    return u, v


@nb.njit(parallel=True, fastmath=True)
def march(F, x0, y0, phases, cells_per_beat, rate, frames, edge):
    """Positions, `rate` times per beat, of particles released at (x0, y0) at the given phases."""
    out = np.full((len(phases), frames, 2), np.nan)
    for p in nb.prange(len(phases)):
        x, y, t = x0, y0, phases[p]
        for m in range(int(np.ceil(t*rate - 1e-9)), frames):
            steps = int(np.ceil((m/rate - t)*rate*8 - 1e-9)); h = (m/rate - t)/max(steps, 1)
            for _ in range(steps):
                d = h*cells_per_beat
                if x > edge: x += d                                # left the data: carried by the stream
                else:
                    u1, v1 = velocity(F, x, y, t % 1.)
                    u2, v2 = velocity(F, x + d/2*u1, y + d/2*v1, (t + h/2) % 1.)
                    u3, v3 = velocity(F, x + d/2*u2, y + d/2*v2, (t + h/2) % 1.)
                    u4, v4 = velocity(F, x + d*u3, y + d*v3, (t + h) % 1.)
                    x += d*(u1 + 2*u2 + 2*u3 + u4)/6; y += d*(v1 + 2*v2 + 2*v3 + v4)/6
                t += h
            out[p, m] = x, y
    return out


def widest_gaps(pos, edge):
    """For each pair of neighbours, the furthest apart they ever get while in view."""
    a, b = pos[:-1], pos[1:]
    d = np.hypot(*(a - b).transpose(2, 0, 1))
    d[~((a[..., 0] < edge) | (b[..., 0] < edge)) | np.isnan(d)] = 0
    return d.max(1)


class Flow:
    """One periodic beat of the simulated flow, seen through a window of the drawing."""

    def __init__(s, file, body, nose, axis, width, beats=9):
        head = np.fromfile(file, np.int32, 8); w, h, s.rate, s.L, s.x0, s.y0, steps = map(int, head[:7])
        speed = float(np.fromfile(file, np.float32, 1, offset=32)[0])
        v = np.memmap(file, np.float32, 'r', offset=36).reshape(2, s.rate, h, w, 2)
        t = np.arange(s.rate)/s.rate; t = (t*t*(3 - 2*t))[:, None, None, None].astype(np.float32)
        s.v = v[1]*(1 - t) + v[0]*t                                # closes the loop exactly
        s.beat = steps*speed/s.L                                   # in body lengths of stream
        s.k, s.nose, s.axis, s.beats, s.edge = body/s.L, nose, axis, beats, w - 3.
        s.right = s.x0 + (width + 60 - nose)/s.k; s.start = -40.   # release point, left of the view

    def line(s, y, tol=1.2):
        """All particles of one line: release phases, and positions in the drawing."""
        x0, y0 = s.x0 + (s.start - s.nose)/s.k, s.y0 + y/s.k; stream = s.beat*s.L
        go = lambda ph: march(s.v, x0, y0, ph, stream, s.rate, (s.beats + 1)*s.rate + 1, s.edge)
        ph = np.linspace(0, 1, 97); pos = go(ph)
        while len(ph) < 8000:
            bad = np.where((widest_gaps(pos, s.right) > tol) & (np.diff(ph) > 2e-6))[0]
            if not len(bad): break
            new = (ph[bad] + ph[bad + 1])/2
            ph, pos = np.r_[ph, new], np.concatenate([pos, go(new)]); o = np.argsort(ph); ph, pos = ph[o], pos[o]
        # not released yet: still further upstream, in the undisturbed stream
        ahead = ph[:, None] - np.arange(pos.shape[1])/s.rate; early = np.isnan(pos[..., 0])
        pos[early] = np.c_[x0 - ahead[early]*stream, np.full(early.sum(), y0)]
        return ph, np.stack([(pos[..., 0] - s.x0)*s.k + s.nose, (pos[..., 1] - s.y0)*s.k + s.axis], -1)
