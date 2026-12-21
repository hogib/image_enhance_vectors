// ee_vis: eeye's visibility correction, timed.
//
// Adapted from electric-eye's bench/ee_run.c (see vendor/electric-eye/
// PROVENANCE.md). The timed region is exactly what eeye runs for the
// correction: img_stats_compute on the raw planes, then auto_vis_apply. The
// rest of eeye's effect chain is not linked.
//
//   ee_vis -s WxH [-r fps] [--still] [--warmup N] [--frames N | --seconds S]
//          [--warmup-s S] [--log-every N] [--csv per_frame.csv] in.yuv [out.yuv]
//
// in.yuv: planar YUV 4:2:2, full range, 8 bits (ffmpeg's yuvj422p), the
// format eeye holds a frame in. All its whole frames are loaded into memory
// and cycled through, so file reads are never timed.
//
// -r        capture rate the frames stand for (default 30). The correction
//           smooths over capture time; each timed iteration advances capture
//           time by one period, so cycling stays one continuous video.
// --still   a fresh correction state per iteration: every frame is its own
//           picture, with no smoothing over time. This is the "without the
//           filter" variant. Creating the state is not timed.
// --warmup  untimed iterations first (default 20).
// --warmup-s  and at least this many seconds of them (default 0), so that
//           a governor such as ondemand has raised the clock first.
// --frames  timed iterations (default: one pass over the loaded frames).
// --seconds time-bound run instead: iterate until S seconds of timed work.
// out.yuv   the corrected frames of the first pass, in input order. Needs
//           --warmup 0, so that what is written is what a fresh run produces.
//
// Progress lines go to stderr every --log-every iterations (default 100)
// and at least every 5 s. The summary is one JSON object on stdout. Its
// "firmware" field holds the Pi firmware's actual ARM clock and throttle
// word (vcgencmd), read right after warm-up and right after the timed loop,
// outside the timed region; null where vcgencmd is absent.
#define _POSIX_C_SOURCE 200809L
#include "auto_vis.h"
#include "img_stats.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static double cpu_s(void) {
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  return (double)ru.ru_utime.tv_sec + (double)ru.ru_utime.tv_usec / 1e6 +
         (double)ru.ru_stime.tv_sec + (double)ru.ru_stime.tv_usec / 1e6;
}

// The Pi firmware's view, through vcgencmd: the ARM clock actually running
// (MHz) and the throttle word. Queried outside the timed region only, right
// after warm-up and right after the timed loop. -1 where vcgencmd is absent.
static double vc_arm_mhz(void) {
  FILE *p = popen("vcgencmd measure_clock arm 2>/dev/null", "r");
  double hz = -1;
  if (p) {
    char buf[128];
    if (fgets(buf, sizeof buf, p)) {
      const char *eq = strchr(buf, '=');
      if (eq)
        hz = atof(eq + 1);
    }
    pclose(p);
  }
  return hz > 0 ? hz / 1e6 : -1;
}

static long vc_throttled(void) {
  FILE *p = popen("vcgencmd get_throttled 2>/dev/null", "r");
  long v = -1;
  if (p) {
    char buf[128];
    if (fgets(buf, sizeof buf, p)) {
      const char *eq = strchr(buf, '=');
      if (eq)
        v = strtol(eq + 1, NULL, 16);
    }
    pclose(p);
  }
  return v;
}

static void json_num(const char *key, double v, int digits) {
  if (v < 0)
    printf("\"%s\": null", key);
  else
    printf("\"%s\": %.*f", key, digits, v);
}

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

// Nearest-rank percentile of a sorted array.
static double percentile(const double *sorted, size_t n, double f) {
  size_t i = (size_t)(f * (double)(n - 1) + 0.5);
  return sorted[i < n ? i : n - 1];
}

static int usage(void) {
  fprintf(stderr,
          "usage: ee_vis -s WxH [-r fps] [--still] [--warmup N] "
          "[--warmup-s S] [--frames N | --seconds S] [--log-every N] [--csv FILE] "
          "in.yuv [out.yuv]\n");
  return 2;
}

int main(int argc, char **argv) {
  const char *in_path = NULL, *out_path = NULL, *csv_path = NULL;
  unsigned w = 0, h = 0;
  long warmup = 20, frames_arg = -1, log_every = 100;
  double fps = 30, seconds = 0, warmup_s = 0;
  bool still = false;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-s") && i + 1 < argc) {
      if (sscanf(argv[++i], "%ux%u", &w, &h) != 2)
        return usage();
    } else if (!strcmp(argv[i], "-r") && i + 1 < argc)
      fps = atof(argv[++i]);
    else if (!strcmp(argv[i], "--still"))
      still = true;
    else if (!strcmp(argv[i], "--warmup-s") && i + 1 < argc)
      warmup_s = atof(argv[++i]);
    else if (!strcmp(argv[i], "--warmup") && i + 1 < argc)
      warmup = atol(argv[++i]);
    else if (!strcmp(argv[i], "--frames") && i + 1 < argc)
      frames_arg = atol(argv[++i]);
    else if (!strcmp(argv[i], "--seconds") && i + 1 < argc)
      seconds = atof(argv[++i]);
    else if (!strcmp(argv[i], "--log-every") && i + 1 < argc)
      log_every = atol(argv[++i]);
    else if (!strcmp(argv[i], "--csv") && i + 1 < argc)
      csv_path = argv[++i];
    else if (argv[i][0] == '-' && argv[i][1] == '-')
      return usage();
    else if (!in_path)
      in_path = argv[i];
    else if (!out_path)
      out_path = argv[i];
    else
      return usage();
  }
  if (!in_path || !w || !h || (w & 1) || fps <= 0 || warmup < 0 ||
      log_every < 1 || seconds < 0 || (seconds > 0 && frames_arg >= 0) ||
      warmup_s < 0 || (out_path && (warmup != 0 || warmup_s != 0)))
    return usage();

  // Load every whole frame.
  const size_t ysz = (size_t)w * h, csz = (size_t)(w / 2) * h;
  const size_t fsz = ysz + 2 * csz;
  FILE *in = fopen(in_path, "rb");
  if (!in) {
    fprintf(stderr, "ee_vis: cannot open %s: %s\n", in_path, strerror(errno));
    return 1;
  }
  size_t cap = 16, nf = 0;
  uint8_t **fr = malloc(cap * sizeof *fr);
  for (;;) {
    uint8_t *buf = malloc(fsz);
    if (!fr || !buf) {
      fprintf(stderr, "ee_vis: out of memory after %zu frames\n", nf);
      return 1;
    }
    if (fread(buf, 1, fsz, in) != fsz) {
      free(buf);
      break;
    }
    if (nf == cap) {
      cap *= 2;
      fr = realloc(fr, cap * sizeof *fr);
      if (!fr)
        return 1;
    }
    fr[nf++] = buf;
  }
  fclose(in);
  if (nf == 0) {
    fprintf(stderr, "ee_vis: %s holds no whole %ux%u frame\n", in_path, w, h);
    return 1;
  }

  const long timed = seconds > 0 ? -1 : (frames_arg >= 0 ? frames_arg : (long)nf);
  if (timed == 0)
    return usage();
  uint8_t *dst = malloc(fsz);
  size_t mcap = timed > 0 ? (size_t)timed : 4096, nm = 0;
  double *ms = malloc(mcap * sizeof *ms);
  double *ts = malloc(mcap * sizeof *ts);
  size_t *fi = malloc(mcap * sizeof *fi);
  AutoVis *av = auto_vis_create();
  FILE *out = out_path ? fopen(out_path, "wb") : NULL;
  FILE *csv = csv_path ? fopen(csv_path, "w") : NULL;
  if (!dst || !ms || !ts || !fi || !av || (out_path && !out) ||
      (csv_path && !csv)) {
    fprintf(stderr, "ee_vis: cannot allocate or open outputs\n");
    return 1;
  }
  if (csv)
    fprintf(csv, "iter,frame,ms,t_s\n");

  const size_t stride[3] = {w, w / 2, w / 2};
  const uint64_t period_ns = (uint64_t)(1e9 / fps);
  uint64_t capture_ns = 1000000000ull; // any start but 0 ("unknown")
  double t_start = 0, cpu_start = 0, last_log = 0;
  double arm_start = -1;
  long thr_start = -1;
  // Warm-up lasts at least `warmup` calls and at least `warmup_s` seconds:
  // a call count alone can be over in milliseconds, before a governor such
  // as ondemand has raised the clock.
  bool warming = warmup > 0 || warmup_s > 0, started = false;
  long n_warm = 0, it = 0;
  const double warm_start = now_s();

  for (;;) {
    if (warming && n_warm >= warmup && now_s() - warm_start >= warmup_s)
      warming = false;
    if (!warming && !started) {
      started = true;
      arm_start = vc_arm_mhz();
      thr_start = vc_throttled();
      t_start = now_s();
      cpu_start = cpu_s();
      last_log = t_start;
    }
    if (!warming) {
      if (timed > 0 && it >= timed)
        break;
      if (seconds > 0 && now_s() - t_start >= seconds)
        break;
    }
    const size_t k = (size_t)((warming ? n_warm : it) % (long)nf);
    const uint8_t *src[3] = {fr[k], fr[k] + ysz, fr[k] + ysz + csz};
    uint8_t *const dp[3] = {dst, dst + ysz, dst + ysz + csz};
    if (still) {
      auto_vis_destroy(av);
      av = auto_vis_create();
      if (!av)
        return 1;
    }

    const double t0 = now_s();
    ImgStats stats;
    img_stats_compute(src, w, h, stride, &stats);
    bool ok = auto_vis_apply(av, &stats, src, dp, w, h, stride, capture_ns);
    const double t1 = now_s();
    capture_ns += period_ns;
    if (!ok) {
      fprintf(stderr, "ee_vis: auto_vis_apply could not allocate\n");
      return 1;
    }
    if (warming) {
      n_warm++;
      continue;
    }

    if (nm == mcap) {
      mcap *= 2;
      ms = realloc(ms, mcap * sizeof *ms);
      ts = realloc(ts, mcap * sizeof *ts);
      fi = realloc(fi, mcap * sizeof *fi);
      if (!ms || !ts || !fi)
        return 1;
    }
    ms[nm] = (t1 - t0) * 1e3;
    ts[nm] = t1 - t_start;
    fi[nm] = k;
    if (csv)
      fprintf(csv, "%ld,%zu,%.4f,%.4f\n", it, k, ms[nm], ts[nm]);
    nm++;
    if (out && (size_t)it < nf && fwrite(dst, 1, fsz, out) != fsz) {
      fprintf(stderr, "ee_vis: cannot write %s\n", out_path);
      return 1;
    }

    if ((long)nm % log_every == 0 || t1 - last_log >= 5.0) {
      const double el = t1 - t_start;
      const double rate = (double)nm / el;
      const double eta = seconds > 0 ? seconds - el
                                     : (double)(timed - (long)nm) / rate;
      fprintf(stderr,
              "ee_vis: iter %zu%s%ld  last %.3f ms  %.1f fps  elapsed %.1f s"
              "  eta %.1f s\n",
              nm, timed > 0 ? "/" : "", timed > 0 ? timed : 0L, ms[nm - 1],
              rate, el, eta > 0 ? eta : 0);
      last_log = t1;
    }
    it++;
  }
  const double wall = now_s() - t_start, cpu = cpu_s() - cpu_start;
  const double arm_end = vc_arm_mhz();
  const long thr_end = vc_throttled();
  if (out && fclose(out) != 0) {
    fprintf(stderr, "ee_vis: cannot write %s\n", out_path);
    return 1;
  }
  if (csv && fclose(csv) != 0) {
    fprintf(stderr, "ee_vis: cannot write %s\n", csv_path);
    return 1;
  }
  if (nm == 0) {
    fprintf(stderr, "ee_vis: no timed iteration ran\n");
    return 1;
  }

  double sum = 0;
  for (size_t i = 0; i < nm; i++)
    sum += ms[i];
  qsort(ms, nm, sizeof *ms, cmp_double);
  int threads = 1;
#ifdef _OPENMP
  threads = omp_get_max_threads();
#endif
  printf("{\"method\": \"%s\", \"frames_loaded\": %zu, \"iterations\": %zu, "
         "\"warmup_calls\": %ld, \"warmup_min_s\": %.3f, \"width\": %u, "
         "\"height\": %u, \"threads\": %d, "
         "\"still\": %s, \"wall_s\": %.4f, \"cpu_s\": %.4f, "
         "\"cpu_s_per_frame\": %.6f, \"fps\": %.3f, \"ms_mean\": %.4f, "
         "\"ms_p50\": %.4f, \"ms_p95\": %.4f, \"ms_p99\": %.4f, "
         "\"ms_max\": %.4f, ",
         still ? "eeye-still" : "eeye", nf, nm, n_warm, warmup_s, w, h,
         threads,
         still ? "true" : "false", wall, cpu, cpu / (double)nm,
         (double)nm / wall, sum / (double)nm, percentile(ms, nm, 0.50),
         percentile(ms, nm, 0.95), percentile(ms, nm, 0.99), ms[nm - 1]);
  // Firmware readings around the timed loop (null without vcgencmd).
  printf("\"firmware\": {\"start\": {");
  json_num("arm_mhz", arm_start, 1);
  printf(", ");
  json_num("throttled", (double)thr_start, 0);
  printf("}, \"end\": {");
  json_num("arm_mhz", arm_end, 1);
  printf(", ");
  json_num("throttled", (double)thr_end, 0);
  printf("}}}\n");
  auto_vis_destroy(av);
  for (size_t i = 0; i < nf; i++)
    free(fr[i]);
  free(fr);
  free(dst);
  free(ms);
  free(ts);
  free(fi);
  return 0;
}
