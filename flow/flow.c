/* Water around a swimming orca, in two dimensions.
 *
 * Lattice Boltzmann method on a D2Q9 lattice with two relaxation times. The orca
 * swims in place in an oncoming stream; its outline comes from body.txt and is
 * imposed by pulling the fluid inside it to the body's own velocity at every step
 * (implicit volume penalisation, Guo forcing). Once the wake repeats from one tail
 * beat to the next, the velocity field of two beats is written to disk.
 *
 *   ./flow [cells per body length] [Re] [St] [beats to wait] [frames per beat] [out]
 */
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#define U 0.07f                         /* stream speed, cells per step */
#define TAIL 0.184                      /* tail excursion, peak to peak, in body lengths */

static const int CX[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
static const float W[9] = {4.f/9, 1.f/9, 1.f/9, 1.f/9, 1.f/9, 1.f/36, 1.f/36, 1.f/36, 1.f/36};

static float stream(int q) { float c = 3*CX[q]*U; return W[q]*(1 + c + .5f*c*c - 1.5f*U*U); }
static float *cells(size_t n) { float *p = aligned_alloc(64, (n*4 + 63)/64*64); for (size_t i = 0; i < n; i++) p[i] = 0; return p; }

/* one pair of opposite directions: relax the even and odd parts, add the body force */
#define PAIR(ga, gb, fa, fb, w, cx, cy) {                                     \
  float cu = 3*((cx)*u + (cy)*v), cf = (cx)*fx + (cy)*fy;                     \
  float p = .5f*(fa + fb), m = .5f*(fa - fb);                                 \
  p += -wp*(p - (w)*rho*(1 + .5f*cu*cu - uu)) + (1 - .5f*wp)*(w)*3*(cu*cf - uf); \
  m += -wm*(m - (w)*rho*cu) + (1 - .5f*wm)*(w)*3*cf;                          \
  ga = p + m; gb = p - m; }

int main(int argc, char **argv) {
  int    L    = argc > 1 ? atoi(argv[1]) : 320;
  double Re   = argc > 2 ? atof(argv[2]) : 3000;
  double St   = argc > 3 ? atof(argv[3]) : 0.27;
  int    wait = argc > 4 ? atoi(argv[4]) : 9;
  int    NF   = argc > 5 ? atoi(argv[5]) : 40;
  const char *out = argc > 6 ? argv[6] : "beat.bin";

  int NX = (int)(4.8*L)/16*16, NY = (int)(2.4*L)/2*2;
  int X0 = (int)(1.1*L), Y0 = NY/2;                               /* nose, body axis */
  int beat = (int)(TAIL*L/(St*U)/NF + .5)*NF;                     /* steps per tail beat */
  double om = 2*M_PI/beat;
  float tau = 3*U*L/Re + .5;
  size_t N = (size_t)NX*NY;
  printf("grid %d x %d, %d steps per beat\n", NX, NY, beat);

  float *f[9], *g[9], *ux = cells(N), *uy = cells(N), *solid = cells(N), *vs = cells(NX);
  for (int q = 0; q < 9; q++) { f[q] = cells(N); g[q] = cells(N); for (size_t k = 0; k < N; k++) f[q][k] = g[q][k] = stream(q); }

  /* thicker fluid towards the edges of the box, so that nothing is reflected */
  float *sx = cells(NX), *sy = cells(NY);
  for (int i = 0; i < NX; i++) { double a = fmax(1 - i/(.18*L), 1 - (NX-1-i)/(.40*L)); sx[i] = a > 0 ? .35*a*a : 0; }
  for (int j = 0; j < NY; j++) { double a = fmax(1 - j/(.18*L), 1 - (NY-1-j)/(.18*L)); sy[j] = a > 0 ? .35*a*a : 0; }

  /* back and belly lines of the trunk, and how far each station swings (see orca.py) */
  static double T[1001], B[1001], A[1001];
  FILE *in = fopen("body.txt", "r");
  if (!in) { fprintf(stderr, "body.txt is missing: python orca.py > body.txt\n"); return 1; }
  for (int i = 0; i <= 1000; i++) if (fscanf(in, "%lf %lf %lf", &T[i], &B[i], &A[i]) != 3) return 1;
  fclose(in);
  int LB = (int)ceil(.985*L);
  double *top = malloc((LB+1)*8), *bot = malloc((LB+1)*8), *amp = malloc((LB+1)*8);
  for (int i = 0; i <= LB; i++) {
    double s = 1000.*i/L; int a = s < 999 ? (int)s : 999; double r = s - a, k = L/1000.;
    top[i] = k*(T[a] + r*(T[a+1]-T[a])); bot[i] = k*(B[a] + r*(B[a+1]-B[a])); amp[i] = k*(A[a] + r*(A[a+1]-A[a]));
  }

  /* window that is saved, in cells */
  int x0 = X0 - (int)(.80*L), y0 = Y0 - (int)(.62*L), WX = (int)(3.60*L), WY = (int)(1.24*L);
  float *buf = malloc((size_t)WX*WY*8);
  FILE *fo = fopen(out, "wb");
  int head[8] = {WX, WY, NF, L, X0 - x0, Y0 - y0, beat, 0};
  float speed = U; fwrite(head, 4, 8, fo); fwrite(&speed, 4, 1, fo);

  for (long n = 0; n < (long)(wait + 2)*beat; n++) {
    /* body: fraction of each cell it covers, and its vertical speed */
    double start = n < beat ? .5 - .5*cos(M_PI*n/beat) : 1, dstart = n < beat ? .5*M_PI/beat*sin(M_PI*n/beat) : 0;
    #pragma omp parallel for
    for (int i = 0; i <= LB; i++) {
      #define Y(i) (start*amp[i]*sin(2*M_PI*(i)/L - om*n))
      int l = i ? i-1 : 0, r = i < LB ? i+1 : LB;
      double y = Y0 + Y(i), bend = Y(r) - Y(l);
      double ct = 1/hypot(1, (top[r]-top[l] + bend)/(r-l)), cb = 1/hypot(1, (bot[r]-bot[l] + bend)/(r-l));
      vs[X0+i] = amp[i]*(dstart*sin(2*M_PI*i/L - om*n) - start*om*cos(2*M_PI*i/L - om*n));
      for (int j = Y0 - 3*L/10; j <= Y0 + 3*L/10; j++) {
        double d = .5 + fmin((j - y - top[i])*ct, (y + bot[i] - j)*cb)/1.4;
        solid[(size_t)j*NX + X0 + i] = d < 0 ? 0 : d > 1 ? 1 : d;
      }
    }
    /* stream and collide */
    #pragma omp parallel for
    for (int j = 1; j < NY-1; j++) {
      size_t o = (size_t)j*NX;
      const float *a0 = f[0]+o, *a1 = f[1]+o-1, *a2 = f[2]+o-NX, *a3 = f[3]+o+1, *a4 = f[4]+o+NX,
                  *a5 = f[5]+o-NX-1, *a6 = f[6]+o-NX+1, *a7 = f[7]+o+NX+1, *a8 = f[8]+o+NX-1, *e = solid+o;
      float *g0 = g[0]+o, *g1 = g[1]+o, *g2 = g[2]+o, *g3 = g[3]+o, *g4 = g[4]+o, *g5 = g[5]+o, *g6 = g[6]+o, *g7 = g[7]+o, *g8 = g[8]+o;
      float *pu = ux+o, *pv = uy+o;
      #pragma omp simd
      for (int i = 1; i < NX-1; i++) {
        float rho = a0[i]+a1[i]+a2[i]+a3[i]+a4[i]+a5[i]+a6[i]+a7[i]+a8[i];
        float u = (a1[i]-a3[i]+a5[i]-a6[i]-a7[i]+a8[i])/rho, v = (a2[i]-a4[i]+a5[i]+a6[i]-a7[i]-a8[i])/rho;
        float fx = -2*rho*e[i]*u, fy = 2*rho*e[i]*(vs[i] - v);
        u -= e[i]*u; v += e[i]*(vs[i] - v); pu[i] = u; pv[i] = v;
        float t = tau + (sx[i] > sy[j] ? sx[i] : sy[j]), wp = 1/t, wm = 1/(.5f + .25f/(t - .5f));
        float uu = 1.5f*(u*u + v*v), uf = u*fx + v*fy;
        g0[i] = a0[i] - wp*(a0[i] - W[0]*rho*(1 - uu)) - (1 - .5f*wp)*W[0]*3*uf;
        PAIR(g1[i], g3[i], a1[i], a3[i], 1.f/9, 1, 0)
        PAIR(g2[i], g4[i], a2[i], a4[i], 1.f/9, 0, 1)
        PAIR(g5[i], g7[i], a5[i], a7[i], 1.f/36, 1, 1)
        PAIR(g6[i], g8[i], a6[i], a8[i], 1.f/36, -1, 1)
      }
    }
    /* undisturbed stream on three sides, free outlet on the right */
    for (int q = 0; q < 9; q++) {
      float s = stream(q), *t = f[q];
      for (int i = 0; i < NX; i++) g[q][i] = g[q][(size_t)(NY-1)*NX + i] = s;
      for (int j = 0; j < NY; j++) { size_t o = (size_t)j*NX; g[q][o] = s; g[q][o+NX-1] = g[q][o+NX-2]; }
      f[q] = g[q]; g[q] = t;
    }
    if (n >= (long)wait*beat && n % (beat/NF) == 0) {
      for (int j = 0; j < WY; j++) for (int i = 0; i < WX; i++) {
        size_t k = (size_t)(j + y0)*NX + i + x0, b = 2*((size_t)j*WX + i);
        buf[b] = ux[k]/U; buf[b+1] = uy[k]/U;
      }
      fwrite(buf, 8, (size_t)WX*WY, fo);
    }
    if (n % beat == beat-1) { printf("beat %ld of %d\n", n/beat + 1, wait + 2); fflush(stdout); }
  }
  fclose(fo);
  return 0;
}
