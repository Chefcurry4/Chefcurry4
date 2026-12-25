"""An orca in side view, facing left, and how it swims.

Units: the body is 1000 long, y points down, the body axis is y = 0.
Outlines are cubic Bezier curves: [start, (handle, handle, end), ...].
"""
import sys

import numpy as np

# --- outline, neutral pose ---------------------------------------------------------------
HEAD = [(0, 6), ((1, -10), (16, -26), (42, -42)), ((78, -64), (130, -85), (190, -98))]
FIN = [((240, -109), (296, -117), (346, -118.5)), ((404, -120), (446, -186), (486, -298)),
       ((492, -315), (508, -317), (510, -300)), ((511, -240), (524, -112), (600, -99.5)),
       ((668, -86), (736, -63), (800, -44))]                       # the back, over the dorsal fin
BACK = [((250, -110), (320, -118), (390, -120)), ((450, -122), (510, -117), (570, -105)),
        ((650, -89), (730, -64), (800, -44)), ((850, -30), (890, -20), (925, -15))]  # without it
BELLY = [(925, 13), ((890, 17), (850, 26), (800, 40)), ((730, 60), (650, 83), (570, 98)),
         ((500, 110), (430, 115), (360, 114)), ((280, 112), (200, 99), (130, 77)),
         ((80, 61), (30, 39), (8, 21)), ((2, 16), (0, 11), (0, 6))]

FLIPPER = [(208, 82), ((222, 128), (258, 184), (302, 222)), ((322, 238), (348, 234), (347, 208)),
           ((346, 164), (322, 118), (286, 90)), ((260, 80), (232, 76), (208, 82))]
EYE_PATCH = [(106, -36), ((113, -55), (158, -73), (190, -72)), ((213, -71), (214, -53), (196, -43)),
             ((166, -28), (118, -20), (106, -36))]
SADDLE = [(575, -99), ((618, -90), (668, -77), (716, -62)), ((690, -52), (654, -50), (626, -61)),
          ((604, -70), (586, -84), (575, -99))]
WHITE = [(6, 20), ((30, 27), (64, 32), (98, 34)), ((122, 38), (150, 60), (204, 87)),
         ((250, 103), (330, 107), (410, 105)), ((474, 102), (516, 72), (570, 41)),
         ((616, 15), (676, 3), (716, 5)), ((738, 6), (740, 18), (724, 25)),
         ((694, 38), (664, 58), (640, 78)), ((622, 84), (598, 89), (570, 94)),
         ((500, 106), (430, 111), (360, 110)), ((280, 108), (200, 95), (131, 73)),
         ((82, 57), (32, 36), (6, 20))]                            # chin, belly, flank


# --- motion ------------------------------------------------------------------------------
def amplitude(x):
    """Half the vertical swing: a little at the nose, almost none at the chest, most at the tail."""
    s = np.asarray(x, float)/1000
    return 1000*np.where(s < .3, .004 + .008*((.3 - s)/.3)**2, .004 + .088*(np.clip(s - .3, 0, None)/.7)**2)


def swing(x, phase):
    """Vertical displacement of the body axis. Whales beat up and down, not side to side."""
    return amplitude(x)*np.sin(2*np.pi*(np.asarray(x, float)/1000 - phase))


def pose(path, phase):
    """Bend a path. Handles follow the slope of the motion at their own knot, so joints stay smooth."""
    def carry(knot, p):
        slope = float(swing(knot[0] + .5, phase) - swing(knot[0] - .5, phase))
        return p[0], p[1] + float(swing(knot[0], phase)) + slope*(p[0] - knot[0])
    knots = [path[0]] + [seg[2] for seg in path[1:]]
    return [carry(knots[0], knots[0])] + [
        (carry(knots[i], a), carry(knots[i+1], b), carry(e, e)) for i, (a, b, e) in enumerate(path[1:])]


def silhouette(phase, near=.27, far=.19, lag=13):
    """Trunk, dorsal fin and flukes in one line. The flukes lie flat and are seen from slightly
    above, so their span is squashed; their tips trail behind the stroke."""
    v = np.cos(2*np.pi*(.99 - phase))
    F = lambda x, z: (x, far*z + lag*v*(z/128)**2)                 # far lobe, z < 0
    N = lambda x, z: (x, near*z + lag*v*(z/128)**2)                # near lobe, z > 0
    tail = [((848, -31), (880, -21), (908, -16)), ((940, -11), F(974, -70), F(1008, -120)),
            (F(1016, -130), F(1022, -120), F(1016, -106)), (F(1004, -66), (996, -14), (988, 0)),
            ((996, 14), N(1008, 70), N(1018, 110)), (N(1024, 126), N(1018, 136), N(1008, 128)),
            (N(972, 80), (940, 11), (908, 14)), ((880, 17), (850, 26), (800, 40))]
    return pose(HEAD + FIN + tail + BELLY[2:], phase)


# --- what the solver needs ---------------------------------------------------------------
def sample(path, n=200):
    out = [np.array(path[0], float)]
    for a, b, e in path[1:]:
        p, t = out[-1], np.linspace(0, 1, n + 1)[1:, None]
        out.extend((1-t)**3*p + 3*(1-t)**2*t*np.array(a) + 3*(1-t)*t*t*np.array(b) + t**3*np.array(e))
    return np.array(out)


if __name__ == '__main__':
    x = np.arange(1001.)
    top, bottom = sample(HEAD + BACK), sample(BELLY)[::-1]
    top, bottom = np.interp(x, *top.T), np.interp(x, *bottom.T)
    # Fin and flippers are thin plates along the stream: they would not block it, so they are left
    # out. The flukes are edge on: a plate that closes at the trailing edge.
    u = np.clip((x - 925)/60, 0, 1); tail = x > 925
    top[tail], bottom[tail] = (-15 + 10.5*u)[tail], (13 - 8.5*u)[tail]
    np.savetxt(sys.stdout, np.c_[top, bottom, amplitude(x)], fmt='%.4f')
