/* redraw: the frame path of the tracked redraw in C (plan, section 11, gate 5), called from Python
 * (src/image_enhance_vectors/native.py) through ctypes. Written for this repository; nothing vendored.
 *
 * Each function has a twin in Python that stays the reference (redraw.warp_to_lines, ...), and the tests hold the
 * two together. One thread; built without -ffast-math and without fused multiply-add, so the numbers are the same
 * on every machine with IEEE floats.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PEAK 2.2408445351690323f /* exp(1.5) / 2: the displacement's slope at the edge for strength 1 */

static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* The four weights of cubic convolution (a = -0.75, as OpenCV's INTER_CUBIC) at fraction f. */
static inline void cubic(float f, float *w)
{
    const float a = -0.75f;
    float g = 1.0f - f;
    w[0] = ((a * (f + 1) - 5 * a) * (f + 1) + 8 * a) * (f + 1) - 4 * a;
    w[1] = ((a + 2) * f - (a + 3)) * f * f + 1;
    w[2] = ((a + 2) * g - (a + 3)) * g * g + 1;
    w[3] = 1.0f - w[0] - w[1] - w[2];
}

/* img (h x w x ch, uint8) warped toward line segments, into out (same shape).
 *
 * Segment j runs from (ax[j], ay[j]) to (bx[j], by[j]) in picture coordinates (pixel (i, j) centred at
 * (j + 0.5, i + 0.5)) and pulls with weight v[j] in (0, 1]. For every pixel within 3 sigma of a segment the
 * nearest point on any segment is found (of equally near ones, the earlier segment's), and the pixel takes the
 * picture's value (cubic, border repeated) at
 *     pixel + (pixel - nearest point) * strength * PEAK * v * exp(-d^2 / (2 sigma^2)),
 * which is redraw.displacement along the direction away from the line. All other pixels are copied.
 *
 * best: h * w floats, all +inf on entry and on return (the caller keeps it between calls);
 * ux, uy, pull: h * w floats, no longer used; who: h * w ints, contents irrelevant.
 * Returns the number of pixels moved, or -1 if there is no memory.
 *
 * The first pass keeps, per pixel, only the least squared distance and which segment gave it, with no branch in
 * the inner loop, so the compiler can do it several pixels at a time; the second pass works the nearest point out
 * again from that segment with the same arithmetic. The output is the same as when the first pass stored it. */
int redraw_warp_to_lines(const uint8_t *img, int h, int w, int ch, const float *ax, const float *ay, const float *bx,
                         const float *by, const float *v, int nseg, float sigma, float strength, uint8_t *out,
                         float *best, float *ux, float *uy, float *pull, int *who)
{
    (void)ux, (void)uy, (void)pull;
    const float reach = 3.0f * sigma, reach2 = reach * reach;
    int n = 0;
    int *span = malloc((size_t)h * 2 * sizeof(int));        /* per row: the first and last column any segment reached */
    if (!span)
        return -1;
    for (int i = 0; i < h; i++)
        span[2 * i] = w, span[2 * i + 1] = -1;
    memcpy(out, img, (size_t)h * w * ch);
    for (int s = 0; s < nseg; s++) {
        if (!(v[s] > 0))
            continue;
        const float x0 = ax[s], y0 = ay[s], ex = bx[s] - x0, ey = by[s] - y0;
        const float inv = 1.0f / fmaxf(ex * ex + ey * ey, 1e-12f);
        /* pixel centres are at index + 0.5 */
        const int j0 = clampi((int)floorf(fminf(x0, bx[s]) - reach - 0.5f), 0, w - 1);
        const int j1 = clampi((int)ceilf(fmaxf(x0, bx[s]) + reach - 0.5f), 0, w - 1);
        const int i0 = clampi((int)floorf(fminf(y0, by[s]) - reach - 0.5f), 0, h - 1);
        const int i1 = clampi((int)ceilf(fmaxf(y0, by[s]) + reach - 0.5f), 0, h - 1);
        for (int i = i0; i <= i1; i++) {
            const float py = i + 0.5f - y0;
            float *restrict bp = best + (size_t)i * w;
            int *restrict wp = who + (size_t)i * w;
            if (j0 < span[2 * i])
                span[2 * i] = j0;
            if (j1 > span[2 * i + 1])
                span[2 * i + 1] = j1;
            for (int j = j0; j <= j1; j++) {
                /* written so that gcc turns it into vector code on ARM too: the clamp by fmin and fmax, both
                 * arrays read first and always written */
                const float px = (float)j + 0.5f - x0;
                const float t = fminf(fmaxf((px * ex + py * ey) * inv, 0.0f), 1.0f);
                const float dx = px - t * ex, dy = py - t * ey, d2 = dx * dx + dy * dy;
                const float old = bp[j];
                const int was = wp[j];
                const int take = (d2 <= reach2) & (d2 < old);
                bp[j] = take ? d2 : old;
                wp[j] = take ? s : was;
            }
        }
    }
    const float k = strength * PEAK, over = -1.0f / (2.0f * sigma * sigma);
    for (int i = 0; i < h; i++)
      for (int j = span[2 * i]; j <= span[2 * i + 1]; j++) {
        const int p = i * w + j;
        if (isinf(best[p]))
            continue;
        n++;
        const int s = who[p];
        const float x0 = ax[s], y0 = ay[s], ex = bx[s] - x0, ey = by[s] - y0;
        const float inv = 1.0f / fmaxf(ex * ex + ey * ey, 1e-12f);
        const float px = j + 0.5f - x0, py = i + 0.5f - y0;
        float t = (px * ex + py * ey) * inv;
        t = t < 0 ? 0 : (t > 1 ? 1 : t);
        const float dx = px - t * ex, dy = py - t * ey;
        const float g = k * v[s] * expf(best[p] * over);
        const float mx = j + dx * g, my = i + dy * g;
        best[p] = INFINITY;
        const int jx = (int)floorf(mx), iy = (int)floorf(my);
        float wx[4], wy[4];
        cubic(mx - jx, wx);
        cubic(my - iy, wy);
        int cols[4], rows[4];
        for (int a = 0; a < 4; a++) {
            cols[a] = clampi(jx - 1 + a, 0, w - 1) * ch;
            rows[a] = clampi(iy - 1 + a, 0, h - 1) * w * ch;
        }
        for (int c = 0; c < ch; c++) {
            float sum = 0;
            for (int a = 0; a < 4; a++) {
                const uint8_t *row = img + rows[a] + c;
                sum += wy[a] * (wx[0] * row[cols[0]] + wx[1] * row[cols[1]] + wx[2] * row[cols[2]] + wx[3] * row[cols[3]]);
            }
            const int r = (int)lrintf(sum);
            out[(size_t)p * ch + c] = (uint8_t)(r < 0 ? 0 : (r > 255 ? 255 : r));
        }
      }
    free(span);
    return n;
}

/* ---- measurement under the tracked lines (steady.measure_all) ---- */

#include <stdlib.h>

/* gray at (x, y) in pixel indices, bilinear, the border repeated: what cv2.remap(INTER_LINEAR, BORDER_REPLICATE)
 * of OpenCV 5 gives (positions not rounded; checked 2027-01-01 against 5.1.0), which the Python twin uses. */
static inline float bilinear(const float *gray, int h, int w, float x, float y)
{
    const float xf = floorf(x), yf = floorf(y);
    const int j = (int)xf, i = (int)yf;
    const float a = x - xf, b = y - yf;
    const int j0 = clampi(j, 0, w - 1), j1 = clampi(j + 1, 0, w - 1), i0 = clampi(i, 0, h - 1), i1 = clampi(i + 1, 0, h - 1);
    return gray[i0 * w + j0] * ((1 - a) * (1 - b)) + gray[i0 * w + j1] * (a * (1 - b))
         + gray[i1 * w + j0] * ((1 - a) * b) + gray[i1 * w + j1] * (a * b);
}

/* A Gaussian of `sigma` points along one line of m values `stride` apart, the end values repeated beyond the ends
 * (scipy.ndimage.gaussian_filter1d, mode "nearest": reach int(4 sigma + 0.5)). */
static void gauss_line(const double *in, double *out, int m, int stride, double sigma)
{
    double k[33], sum = 0;
    const int r = (int)(4 * sigma + 0.5);
    for (int i = 0; i <= r; i++) {
        k[i] = exp(-0.5 * i * i / (sigma * sigma));
        sum += i ? 2 * k[i] : k[i];
    }
    for (int p = 0; p < m; p++) {
        double acc = k[0] / sum * in[p * stride];
        for (int i = 1; i <= r; i++)
            acc += k[i] / sum * (in[clampi(p - i, 0, m - 1) * stride] + in[clampi(p + i, 0, m - 1) * stride]);
        out[p * stride] = acc;
    }
}

/* The mean over `size` neighbouring values along each line (lens[l] values in line l, laid end to end), the end
 * values repeated beyond a line's ends; a line shorter than `size` takes its own length as the size. This is
 * scipy.ndimage.uniform_filter1d(line, min(size, len), mode="nearest"), in the same order of additions (a running
 * sum), so the numbers are scipy's to the last bit. */
void redraw_mean_along(const double *in, const int *lens, int nlines, int size, double *out)
{
    for (int l = 0; l < nlines; in += lens[l], out += lens[l], l++) {
        const int m = lens[l], f = size < m ? size : m, left = f / 2;
        double sum = 0;
        for (int i = 0; i < f; i++)
            sum += in[clampi(i - left, 0, m - 1)];
        out[0] = sum / (double)f;
        for (int i = 1; i < m; i++) {
            sum += in[clampi(i - left + f - 1, 0, m - 1)] - in[clampi(i - left - 1, 0, m - 1)];
            out[i] = sum / (double)f;
        }
    }
}

/* steady.measure for many lines at once: for each point, the offset along the normal to the steepest slope of the
 * brightness profile across the line, the weight of the step there, and the unit normal.
 *
 * gray: h x w floats. xy: the lines' points end to end, (x, y) pairs; lens[l] points in line l. A line shorter
 * than `along` has its profiles averaged over its own length; one of fewer than 3 points takes its direction from
 * its two ends and is not smoothed along (as steady.measure does). Profiles are read from -reach to +reach in steps of half a pixel (at most 64 samples).
 * offset, weight: one double per point; normals: two per point. Returns 0, or -1 if memory or the sample count
 * fails. The steps and their order are those of steady.measure / steady._step_under. */
int redraw_measure(const float *gray, int h, int w, const double *xy, const int *lens, int nlines, double reach,
                   double band, int along, double h_min, double h_full, double w_sharp, double w_ramp, double *offset,
                   double *weight, double *normals)
{
    const int nt = (int)floor((2 * reach + 0.01) / 0.5) + 1;
    if (nt < 4 || nt > 64)
        return -1;
    int longest = 0;
    for (int l = 0; l < nlines; l++)
        if (lens[l] > longest)
            longest = lens[l];
    float *prof = malloc((size_t)(2 * longest) * nt * sizeof(float));
    double *tmp = malloc((size_t)longest * 4 * sizeof(double));
    if (!prof || !tmp) {
        free(prof), free(tmp);
        return -1;
    }
    float *raw = prof + (size_t)longest * nt;
    double t[64];
    for (int q = 0; q < nt; q++)
        t[q] = -reach + 0.5 * q;
    int start = 0;
    for (int l = 0; l < nlines; start += lens[l], l++) {
        const int m = lens[l];
        const double *p = xy + 2 * (size_t)start;
        double *n = normals + 2 * (size_t)start, *off = offset + start, *wt = weight + start;
        double *g = tmp, *rawoff = tmp + 2 * (size_t)m, *rawwt = tmp + 3 * (size_t)m;
        /* normals: the tangent of the line smoothed by a Gaussian of 1.5 points, turned a quarter */
        if (m >= 3) {
            gauss_line(p, g, m, 2, 1.5);
            gauss_line(p + 1, g + 1, m, 2, 1.5);
        }
        for (int i = 0; i < m; i++) {
            const int a = i > 0 ? i - 1 : 0, b = i < m - 1 ? i + 1 : m - 1;
            double tx, ty;
            if (m >= 3)
                tx = (g[2 * b] - g[2 * a]) / (b - a), ty = (g[2 * b + 1] - g[2 * a + 1]) / (b - a);
            else
                tx = p[2 * (m - 1)] - p[0], ty = p[2 * (m - 1) + 1] - p[1];
            const double len = fmax(hypot(tx, ty), 1e-9);
            tx /= len, ty /= len;
            n[2 * i] = -ty, n[2 * i + 1] = tx;
        }
        /* profiles across the line, then averaged over `along` neighbouring points */
        for (int i = 0; i < m; i++)
            for (int q = 0; q < nt; q++)
                raw[(size_t)i * nt + q] = bilinear(gray, h, w, (float)(p[2 * i] + n[2 * i] * t[q] - 0.5),
                                                     (float)(p[2 * i + 1] + n[2 * i + 1] * t[q] - 0.5));
        const int f = m < 3 ? 1 : (along < m ? along : m), left = f / 2;
        for (int i = 0; i < m; i++)
            for (int q = 0; q < nt; q++) {
                double acc = 0;
                for (int d = -left; d < f - left; d++)
                    acc += raw[(size_t)clampi(i + d, 0, m - 1) * nt + q];
                prof[(size_t)i * nt + q] = (float)(acc / f);
            }
        /* the step under each point */
        for (int i = 0; i < m; i++) {
            const float *pr = prof + (size_t)i * nt;
            float hi = 0, lo = 0, mx = pr[0], mn = pr[0];
            int nhi = 0, nlo = 0;
            for (int q = 0; q < nt; q++) {
                if (t[q] >= reach - 1.5)
                    hi += pr[q], nhi++;
                if (t[q] <= -reach + 1.5)
                    lo += pr[q], nlo++;
                if (pr[q] > mx)
                    mx = pr[q];
                if (pr[q] < mn)
                    mn = pr[q];
            }
            const float height = hi / nhi - lo / nlo, span = fmaxf(mx - mn, 1e-6f);
            const float sign = height > 0 ? 1.0f : (height < 0 ? -1.0f : 0.0f);
            float slope[64];
            int k = -1;
            for (int q = 0; q < nt - 1; q++) {      /* slope q is between samples q and q + 1, at mid = t[q] + 0.25 */
                slope[q] = fabs(t[q] + 0.25) > band ? -INFINITY : (pr[q + 1] - pr[q]) * sign;
                if (k < 0 || slope[q] > slope[k])
                    k = q;
            }
            k = clampi(k, 1, nt - 3);
            const float a = slope[k - 1], b = slope[k], c = slope[k + 1];
            const int ok = isfinite(a) && isfinite(c) && (a - 2 * b + c < 0);
            float frac = ok ? 0.5f * (a - c) / (a - 2 * b + c) : 0.0f;
            frac = frac < -0.5f ? -0.5f : (frac > 0.5f ? 0.5f : frac);
            rawoff[i] = (t[k] + 0.25) + (double)frac * 0.5;
            const float ah = fabsf(height);
            float wgt = (float)((ah - h_min) / (h_full - h_min));
            wgt = wgt < 0 ? 0 : (wgt > 1 ? 1 : wgt);
            float part = 2 * ah / span;
            wgt *= part < 0 ? 0 : (part > 1 ? 1 : part);
            const float width = ah / fmaxf(b, 1e-6f) * 0.5f;           /* slope is per half pixel */
            float ramp = (float)((w_ramp - width) / (w_ramp - w_sharp));
            wgt *= ramp < 0 ? 0 : (ramp > 1 ? 1 : ramp);
            rawwt[i] = wgt;
        }
        /* smoothed along the line; the offset counts only where the smoothed weight is above 0 */
        if (m < 3) {
            for (int i = 0; i < m; i++)
                wt[i] = rawwt[i], off[i] = rawoff[i];
            continue;
        }
        gauss_line(rawwt, wt, m, 1, 2.0);
        for (int i = 0; i < m; i++) {
            wt[i] = (double)(float)wt[i];
            if (!(wt[i] > 0))
                rawoff[i] = 0;
        }
        gauss_line(rawoff, off, m, 1, 2.0);
    }
    free(prof), free(tmp);
    return 0;
}

/* steady.resample: points `spacing` apart along the polyline p (m points, (x, y) pairs). Returns how many points
 * that is; they are written to out only if there are at most `cap`. s: room for m doubles. The arithmetic is
 * numpy's (hypot, cumsum, linspace, interp) in numpy's order, so the numbers are the same to the last bit. */
static int resample_line(const double *p, int m, double spacing, double *s, double *out, int cap)
{
    if (m < 1)
        return 0;
    s[0] = 0;
    for (int i = 1; i < m; i++)
        s[i] = s[i - 1] + hypot(p[2 * i] - p[2 * i - 2], p[2 * i + 1] - p[2 * i - 1]);
    const double total = s[m - 1];
    if (total < spacing) {
        if (cap >= 1)
            out[0] = p[0], out[1] = p[1];
        return 1;
    }
    int n = (int)rint(total / spacing) + 1;
    if (n < 2)
        n = 2;
    if (n > cap)
        return n;
    const double step = total / (n - 1);
    int j = 0;
    for (int i = 0; i < n; i++) {
        const double x = i == n - 1 ? total : (double)i * step;
        while (j + 1 < m && s[j + 1] <= x)
            j++;
        for (int c = 0; c < 2; c++) {
            if (j == m - 1 || s[j] == x)
                out[2 * i + c] = p[2 * j + c];
            else {
                const double slope = (p[2 * j + 2 + c] - p[2 * j + c]) / (s[j + 1] - s[j]);
                out[2 * i + c] = slope * (x - s[j]) + p[2 * j + c];
            }
        }
    }
    return n;
}

/* Segments of lines sorted into square cells, for "is this point within `near` of a line". Each segment is listed
 * in every cell its bounding box, widened by `near`, touches, so a point need only look in its own cell. */
#define CELL 8.0
typedef struct {
    int cw, ch, nseg;
    int *start, *item;          /* cell c's segments are item[start[c] .. start[c + 1]) */
    double *seg;                /* ax, ay, bx, by */
    double near2;
} Grid;

static int cell_of(double v, int n)
{
    return clampi((int)floor(v / CELL), 0, n - 1);
}

static void grid_free(Grid *g)
{
    free(g->start), free(g->item), free(g->seg);
}

/* xy: lines end to end, lens[l] points each (a line of one point has no segment). Returns 0, or -1: no memory. */
static int grid_build(Grid *g, const double *xy, const int *lens, int nlines, double near, int w, int h)
{
    int total = 0;
    for (int l = 0; l < nlines; l++)
        total += lens[l] > 1 ? lens[l] - 1 : 0;
    g->cw = (int)ceil(w / CELL), g->ch = (int)ceil(h / CELL), g->nseg = total, g->near2 = near * near;
    if (g->cw < 1) g->cw = 1;
    if (g->ch < 1) g->ch = 1;
    const int cells = g->cw * g->ch;
    g->start = calloc((size_t)cells + 2, sizeof(int)), g->seg = malloc(((size_t)total + 1) * 4 * sizeof(double));
    g->item = NULL;
    if (!g->start || !g->seg) {
        grid_free(g);
        return -1;
    }
    double *sg = g->seg;
    for (int l = 0; l < nlines; xy += 2 * (size_t)lens[l], l++)
        for (int i = 0; i + 1 < lens[l]; i++, sg += 4)
            sg[0] = xy[2 * i], sg[1] = xy[2 * i + 1], sg[2] = xy[2 * i + 2], sg[3] = xy[2 * i + 3];
    for (int pass = 0; pass < 2; pass++) {          /* count, then fill */
        for (int k = 0; k < total; k++) {
            const double *q = g->seg + 4 * (size_t)k;
            const int x0 = cell_of(fmin(q[0], q[2]) - near, g->cw), x1 = cell_of(fmax(q[0], q[2]) + near, g->cw);
            const int y0 = cell_of(fmin(q[1], q[3]) - near, g->ch), y1 = cell_of(fmax(q[1], q[3]) + near, g->ch);
            for (int y = y0; y <= y1; y++)
                for (int x = x0; x <= x1; x++) {
                    if (pass == 0)
                        g->start[y * g->cw + x + 2]++;
                    else
                        g->item[g->start[y * g->cw + x + 1]++] = k;
                }
        }
        if (pass == 0) {
            for (int c2 = 0; c2 < cells; c2++)
                g->start[c2 + 2] += g->start[c2 + 1];
            g->item = malloc(((size_t)g->start[cells + 1] + 1) * sizeof(int));
            if (!g->item) {
                grid_free(g);
                return -1;
            }
        }
    }
    return 0;
}

/* Is (px, py) within `near` of a segment? The arithmetic and its order are steady.near_lines' ("python"). */
static int grid_near(const Grid *g, double px, double py)
{
    const int c = cell_of(py, g->ch) * g->cw + cell_of(px, g->cw);
    for (int k = g->start[c]; k < g->start[c + 1]; k++) {
        const double *q = g->seg + 4 * (size_t)g->item[k];
        const double abx = q[2] - q[0], aby = q[3] - q[1], den = abx * abx + aby * aby;
        double t = den > 0 ? ((px - q[0]) * abx + (py - q[1]) * aby) / den : 0;
        t = t < 0 ? 0 : (t > 1 ? 1 : t);
        const double dx = px - (q[0] + t * abx), dy = py - (q[1] + t * aby);
        if (dx * dx + dy * dy <= g->near2)
            return 1;
    }
    return 0;
}

/* out[i] = 1 where point i (pts: (x, y) pairs) lies within `near` of one of the lines (xy end to end, lens[l]
 * points each), 0 elsewhere; w, h: the picture, for the cells only. Returns 0, or -1: no memory. */
int redraw_near_points(const double *pts, int npts, const double *xy, const int *lens, int nlines, double near, int w,
                       int h, unsigned char *out)
{
    Grid g;
    if (grid_build(&g, xy, lens, nlines, near, w, h) != 0)
        return -1;
    for (int i = 0; i < npts; i++)
        out[i] = (unsigned char)grid_near(&g, pts[2 * i], pts[2 * i + 1]);
    grid_free(&g);
    return 0;
}

static int is_free(const double *p, const float *near_map, const Grid *g, int h, int w, double near)
{
    if (g)
        return !grid_near(g, p[0], p[1]);
    const int j = clampi((int)floor(p[0]), 0, w - 1), i = clampi((int)floor(p[1]), 0, h - 1);
    return near_map[(size_t)i * w + j] > (float)near;
}

/* The stretches of detected lines that no tracked line covers (steady, a detector frame): each line (lens[l]
 * points of xy, end to end) is resampled to points a pixel apart; the runs of those farther than `near` from a
 * tracked line (near_map: h x w, the distance to the nearest; or, with g, by the tracked lines' segments) are
 * resampled `spacing` apart, and those of two points or more are written end to end to out, their point counts to
 * out_lens.
 * Returns the number of stretches and sets *n_points to their points; if either is more than the room given
 * (cap_lines, cap_points) the output is incomplete and the caller asks again with more. -1: no memory. */
static int free_stretches(const double *xy, const int *lens, int nlines, const float *near_map, const Grid *g, int h,
                          int w, double near, double spacing, double *out, int cap_points, int *out_lens,
                          int cap_lines, int *n_points)
{
    int room = 0, nl = 0, np = 0, fail = 0;
    double *pts = NULL, *s = NULL;
    for (int l = 0; l < nlines && !fail; xy += 2 * (size_t)lens[l], l++) {
        const int m = lens[l];
        if (m < 1)
            continue;
        if (m > room) {
            double *s2 = realloc(s, (size_t)m * sizeof(double));
            if (!s2) { fail = 1; break; }
            s = s2;
        }
        int n1 = resample_line(xy, m, 1.0, s, NULL, 0);
        const int need = n1 > m ? n1 : m;
        if (need > room) {
            double *s2 = realloc(s, (size_t)need * sizeof(double)), *p2 = realloc(pts, (size_t)need * 2 * sizeof(double));
            if (s2) s = s2;
            if (p2) pts = p2;
            if (!s2 || !p2) { fail = 1; break; }
            room = need;
        }
        n1 = resample_line(xy, m, 1.0, s, pts, room);
        for (int a = 0; a < n1;) {
            if (!is_free(pts + 2 * a, near_map, g, h, w, near)) {
                a++;
                continue;
            }
            int b = a + 1;
            while (b < n1 && is_free(pts + 2 * b, near_map, g, h, w, near))
                b++;
            const int left = nl < cap_lines ? cap_points - np : 0;
            const int n = resample_line(pts + 2 * a, b - a, spacing, s, out + 2 * (size_t)(left > 0 ? np : 0),
                                        left > 0 ? left : 0);
            if (n >= 2) {
                if (nl < cap_lines)
                    out_lens[nl] = n;
                nl++, np += n;
            }
            a = b;
        }
    }
    free(pts), free(s);
    *n_points = np;
    return fail ? -1 : nl;
}

int redraw_free_stretches(const double *xy, const int *lens, int nlines, const float *near_map, int h, int w,
                          double near, double spacing, double *out, int cap_points, int *out_lens, int cap_lines,
                          int *n_points)
{
    return free_stretches(xy, lens, nlines, near_map, NULL, h, w, near, spacing, out, cap_points, out_lens, cap_lines,
                          n_points);
}

/* The same with "near a tracked line" by geometry: txy, tlens, ntracked are the tracked lines end to end. */
int redraw_free_stretches_geo(const double *xy, const int *lens, int nlines, const double *txy, const int *tlens,
                              int ntracked, int h, int w, double near, double spacing, double *out, int cap_points,
                              int *out_lens, int cap_lines, int *n_points)
{
    Grid g;
    if (grid_build(&g, txy, tlens, ntracked, near, w, h) != 0)
        return -1;
    const int n = free_stretches(xy, lens, nlines, NULL, &g, h, w, near, spacing, out, cap_points, out_lens, cap_lines,
                                 n_points);
    grid_free(&g);
    return n;
}

static void note_end(const double *head, const double *tail, double *tip, double *dir)
{
    /* a line's two ends (first point, last point) and the unit directions pointing out of them */
    const double *t[2] = {head, tail + 4}, *inner[2] = {head + 4, tail};
    for (int e = 0; e < 2; e++) {
        const double ox = t[e][0] - inner[e][0], oy = t[e][1] - inner[e][1], len = hypot(ox, oy) + 1e-9;
        tip[2 * e] = t[e][0], tip[2 * e + 1] = t[e][1];
        dir[2 * e] = ox / len, dir[2 * e + 1] = oy / len;
    }
}

/* steady.Steady._attach for the new stretches of a detector frame, in order: each joins the end of a tracked line
 * it continues (of the ends within `reach` whose direction it keeps to within cos >= cosmin, the nearest; on a tie
 * the first in the order line, first point before last, the stretch as given before turned round), or becomes a
 * new line if it has min_points points, or is dropped. Lines joined or born earlier in the list are there for the
 * later stretches.
 *
 * head, tail: each line's first three and last three points in order (3 x 2 doubles a line), with room for
 * ntracks + nstretch lines; every line has three points or more and min_points is at least 3. sxy, slens: the
 * stretches end to end (two points or more each). which[i]: the line stretch i joined or became (new lines are
 * numbered on from ntracks), -1: dropped. flags[i]: 1 turned round, 2 joined at the line's last point (else before
 * its first), 4 a new line. Returns the number of lines, -1: no memory. The arithmetic and its order are numpy's
 * in _attach, so the choices are the same. */
int redraw_join(double *head, double *tail, int ntracks, const double *sxy, const int *slens, int nstretch,
                double reach, double cosmin, int min_points, int *which, int *flags)
{
    int n = ntracks;
    double *tip = malloc((size_t)(ntracks + nstretch + 1) * 8 * sizeof(double));
    if (!tip)
        return -1;
    double *dir = tip + (size_t)(ntracks + nstretch + 1) * 4;
    for (int k = 0; k < n; k++)
        note_end(head + 6 * (size_t)k, tail + 6 * (size_t)k, tip + 4 * (size_t)k, dir + 4 * (size_t)k);
    for (int i = 0; i < nstretch; sxy += 2 * (size_t)slens[i], i++) {
        const int len = slens[i], step = len - 1 < 2 ? len - 1 : 2;
        const double *q = sxy;
        double start[2][2] = {{q[0], q[1]}, {q[2 * len - 2], q[2 * len - 1]}};
        double along[2][2] = {{q[2 * step] - q[0], q[2 * step + 1] - q[1]},
                              {q[2 * (len - 1 - step)] - q[2 * len - 2], q[2 * (len - 1 - step) + 1] - q[2 * len - 1]}};
        for (int f = 0; f < 2; f++) {
            const double d = hypot(along[f][0], along[f][1]) + 1e-9;
            along[f][0] /= d, along[f][1] /= d;
        }
        double best = INFINITY;
        int bk = -1, be = 0, bf = 0;
        for (int k = 0; k < n; k++)
            for (int e = 0; e < 2; e++)
                for (int f = 0; f < 2; f++) {
                    const double *t = tip + 4 * (size_t)k + 2 * e, *o = dir + 4 * (size_t)k + 2 * e;
                    const double gap = hypot(start[f][0] - t[0], start[f][1] - t[1]);
                    const double cs = o[0] * along[f][0] + o[1] * along[f][1];
                    if (gap <= reach && cs >= cosmin && gap < best)
                        best = gap, bk = k, be = e, bf = f;
                }
        if (bk < 0) {
            if (len < min_points) {
                which[i] = -1, flags[i] = 0;
                continue;
            }
            for (int c = 0; c < 6; c++)
                head[6 * (size_t)n + c] = q[c], tail[6 * (size_t)n + c] = q[2 * (len - 3) + c];
            note_end(head + 6 * (size_t)n, tail + 6 * (size_t)n, tip + 4 * (size_t)n, dir + 4 * (size_t)n);
            which[i] = n++, flags[i] = 4;
            continue;
        }
        /* the stretch in the order it takes in the line: added after the last point as given (turned round if bf),
         * before the first point the other way about */
        const int rev = be ? bf : !bf, take = len < 3 ? len : 3;
        double six[12], *old = (be ? tail : head) + 6 * (size_t)bk;
#define ADDED(j, c) q[2 * (rev ? len - 1 - (j) : (j)) + (c)]
        if (be) {                                    /* old last three, then the stretch's last `take`: keep the last three */
            for (int c = 0; c < 6; c++)
                six[c] = old[c];
            for (int j = 0; j < take; j++)
                six[6 + 2 * j] = ADDED(len - take + j, 0), six[6 + 2 * j + 1] = ADDED(len - take + j, 1);
            for (int c = 0; c < 6; c++)
                old[c] = six[2 * take + c];
        } else {                                     /* the stretch's first `take`, then the old first three: keep the first three */
            for (int j = 0; j < take; j++)
                six[2 * j] = ADDED(j, 0), six[2 * j + 1] = ADDED(j, 1);
            for (int c = 0; c < 6; c++)
                six[2 * take + c] = old[c];
            for (int c = 0; c < 6; c++)
                old[c] = six[c];
        }
#undef ADDED
        note_end(head + 6 * (size_t)bk, tail + 6 * (size_t)bk, tip + 4 * (size_t)bk, dir + 4 * (size_t)bk);
        which[i] = bk, flags[i] = (bf ? 1 : 0) | (be ? 2 : 0);
    }
    free(tip);
    return n;
}
