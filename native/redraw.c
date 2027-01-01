/* redraw: the frame path of the tracked redraw in C (plan, section 11, gate 5), called from Python
 * (src/image_enhance_vectors/native.py) through ctypes. Written for this repository; nothing vendored.
 *
 * Each function has a twin in Python that stays the reference (redraw.warp_to_lines, ...), and the tests hold the
 * two together. One thread; built without -ffast-math and without fused multiply-add, so the numbers are the same
 * on every machine with IEEE floats.
 */
#include <math.h>
#include <stdint.h>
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
 * ux, uy, pull: h * w floats, touched: h * w ints, contents irrelevant.
 * Returns the number of pixels moved. */
int redraw_warp_to_lines(const uint8_t *img, int h, int w, int ch, const float *ax, const float *ay, const float *bx,
                         const float *by, const float *v, int nseg, float sigma, float strength, uint8_t *out,
                         float *best, float *ux, float *uy, float *pull, int *touched)
{
    const float reach = 3.0f * sigma, reach2 = reach * reach;
    int n = 0;
    memcpy(out, img, (size_t)h * w * ch);
    for (int s = 0; s < nseg; s++) {
        if (!(v[s] > 0))
            continue;
        const float x0 = ax[s], y0 = ay[s], ex = bx[s] - x0, ey = by[s] - y0;
        const float inv = 1.0f / fmaxf(ex * ex + ey * ey, 1e-12f);
        /* pixel centres are at index + 0.5 */
        int j0 = clampi((int)floorf(fminf(x0, bx[s]) - reach - 0.5f), 0, w - 1);
        int j1 = clampi((int)ceilf(fmaxf(x0, bx[s]) + reach - 0.5f), 0, w - 1);
        int i0 = clampi((int)floorf(fminf(y0, by[s]) - reach - 0.5f), 0, h - 1);
        int i1 = clampi((int)ceilf(fmaxf(y0, by[s]) + reach - 0.5f), 0, h - 1);
        for (int i = i0; i <= i1; i++) {
            const float py = i + 0.5f - y0;
            for (int j = j0; j <= j1; j++) {
                const float px = j + 0.5f - x0;
                float t = (px * ex + py * ey) * inv;
                t = t < 0 ? 0 : (t > 1 ? 1 : t);
                const float dx = px - t * ex, dy = py - t * ey, d2 = dx * dx + dy * dy;
                const int p = i * w + j;
                if (d2 <= reach2 && d2 < best[p]) {
                    if (isinf(best[p]))
                        touched[n++] = p;
                    best[p] = d2, ux[p] = dx, uy[p] = dy, pull[p] = v[s];
                }
            }
        }
    }
    const float k = strength * PEAK, over = -1.0f / (2.0f * sigma * sigma);
    for (int q = 0; q < n; q++) {
        const int p = touched[q], i = p / w, j = p % w;
        const float g = k * pull[p] * expf(best[p] * over);
        const float mx = j + ux[p] * g, my = i + uy[p] * g;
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
 * gray: h x w floats. xy: the lines' points end to end, (x, y) pairs; lens[l] points in line l, each at least
 * `along` and at least 3. Profiles are read from -reach to +reach in steps of half a pixel (at most 64 samples).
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
    const int half = along / 2;
    int start = 0;
    for (int l = 0; l < nlines; start += lens[l], l++) {
        const int m = lens[l];
        const double *p = xy + 2 * (size_t)start;
        double *n = normals + 2 * (size_t)start, *off = offset + start, *wt = weight + start;
        double *g = tmp, *rawoff = tmp + 2 * (size_t)m, *rawwt = tmp + 3 * (size_t)m;
        /* normals: the tangent of the line smoothed by a Gaussian of 1.5 points, turned a quarter */
        gauss_line(p, g, m, 2, 1.5);
        gauss_line(p + 1, g + 1, m, 2, 1.5);
        for (int i = 0; i < m; i++) {
            const int a = i > 0 ? i - 1 : 0, b = i < m - 1 ? i + 1 : m - 1;
            double tx = (g[2 * b] - g[2 * a]) / (b - a), ty = (g[2 * b + 1] - g[2 * a + 1]) / (b - a);
            const double len = fmax(hypot(tx, ty), 1e-9);
            tx /= len, ty /= len;
            n[2 * i] = -ty, n[2 * i + 1] = tx;
        }
        /* profiles across the line, then averaged over `along` neighbouring points */
        for (int i = 0; i < m; i++)
            for (int q = 0; q < nt; q++)
                raw[(size_t)i * nt + q] = bilinear(gray, h, w, (float)(p[2 * i] + n[2 * i] * t[q] - 0.5),
                                                     (float)(p[2 * i + 1] + n[2 * i + 1] * t[q] - 0.5));
        for (int i = 0; i < m; i++)
            for (int q = 0; q < nt; q++) {
                double acc = 0;
                for (int d = -half; d <= half; d++)
                    acc += raw[(size_t)clampi(i + d, 0, m - 1) * nt + q];
                prof[(size_t)i * nt + q] = (float)(acc / along);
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
