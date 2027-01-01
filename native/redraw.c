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
