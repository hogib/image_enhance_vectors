// libeeye.so: eeye's visibility correction for one frame at a time, called from the Python package's frame path
// (correct.Corrector). The same two calls as ee_vis.c times (img_stats_compute on the raw planes, then
// auto_vis_apply), on the vendored electric-eye sources (vendor/electric-eye/PROVENANCE.md).
#include "auto_vis.h"
#include "img_stats.h"
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

void *eeye_create(void) { return auto_vis_create(); }

void eeye_destroy(void *av) { auto_vis_destroy(av); }

// in, out: one frame each, planar full-range YUV 4:2:2 (w*h of Y, then w/2*h of U, then of V); they must not
// overlap. capture_ns: the frame's capture time (not 0). threads: OpenMP threads for this call (below 1: as set).
// Returns 1, or 0 if the correction could not allocate (out is then a copy of in).
int eeye_correct(void *av, const uint8_t *in, uint8_t *out, uint32_t w, uint32_t h, uint64_t capture_ns, int threads)
{
#ifdef _OPENMP
  if (threads >= 1)
    omp_set_num_threads(threads);
#else
  (void)threads;
#endif
  const size_t ysz = (size_t)w * h, csz = (size_t)(w / 2) * h;
  const size_t stride[3] = {w, w / 2, w / 2};
  const uint8_t *src[3] = {in, in + ysz, in + ysz + csz};
  uint8_t *const dst[3] = {out, out + ysz, out + ysz + csz};
  ImgStats stats;
  img_stats_compute(src, w, h, stride, &stats);
  return auto_vis_apply((AutoVis *)av, &stats, src, dst, w, h, stride, capture_ns) ? 1 : 0;
}
