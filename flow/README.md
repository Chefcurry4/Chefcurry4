# The orca in the header

The orca is a drawing. The water is a flow simulation in two dimensions, and each line is a streakline: where dye would be if it were released upstream, always from the same point.

**The swimmer** ([`orca.py`](orca.py)). The body bends in a wave that grows from the chest to the tail. It beats about 1.5 times for every body length it travels, and the tail sweeps 0.18 body lengths. [Rohr and Fish (2004)](https://doi.org/10.1242/jeb.00948) filmed six species of trained toothed whales, orcas included, and found mostly 1 to 2 beats per length and a sweep of 0.15 to 0.25.

**The flow** ([`flow.c`](flow.c)). A lattice Boltzmann solver on 1.2 million cells. The orca is imposed by pulling the water inside its outline to the speed of the body. After nine beats the wake repeats itself, and the velocity field is saved.

**The lines** ([`trace.py`](trace.py)). Particles are marched through the saved field. Where two neighbours drift apart, a new one is released between them, so a line stays resolved however much the wake winds it up.

**The picture** ([`draw.py`](draw.py)). GitHub runs no scripts inside images, so the motion is stored in the SVG: every line at 20 moments of the beat, blended by the browser. In the wake the nodes of a line ride with the water, because blending fixed points would flatten the vortices. At the size GitHub shows it, what you see stays within two thirds of a pixel of the computed line.

**What is not real.** The Reynolds number is 3,000. A real orca swims at more than ten million, and its wake would be too turbulent to draw. In two dimensions the water cannot pass beside the body either, so this wake is stronger than a real one. The dorsal fin and the flippers are drawn but not simulated.

To rebuild both images, with `gcc` and Python (`numpy`, `scipy`, `numba`):

```
make
```
