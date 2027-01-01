# ee_vis: eeye's visibility correction, timed (see ee_vis.c).
# libredraw.so: the frame path of the tracked redraw (see redraw.c), loaded by the Python package.
# libeeye.so: the same correction as ee_vis, one frame a call (see eeye_lib.c), loaded by the Python package.
#
#   make -C native              build/ee_vis and build/libredraw.so for this machine (build them
#                               on the Pi itself so the timing is of the Pi's own compiler output)
#   make -C native clean
#
# The compiler and flags are recorded next to the binary in build/BUILD, because an
# effect's timing depends on them. electric-eye's release flags are -O3 -fopenmp.
CC ?= gcc
CFLAGS ?= -O3
FLAGS := -std=gnu99 -Wall -Wextra -pedantic -fopenmp -Ivendor/electric-eye
SRC := ee_vis.c vendor/electric-eye/auto_vis.c vendor/electric-eye/img_stats.c
OUT := build

.PHONY: all clean
all: $(OUT)/ee_vis $(OUT)/libredraw.so $(OUT)/libeeye.so

$(OUT)/ee_vis: $(SRC) vendor/electric-eye/auto_vis.h vendor/electric-eye/img_stats.h
	@mkdir -p $(OUT)
	$(CC) $(FLAGS) $(CFLAGS) -o $@ $(SRC) -lm
	@{ $(CC) --version | head -1; echo "flags: $(FLAGS) $(CFLAGS)"; uname -srm; } > $(OUT)/BUILD
	@cat $(OUT)/BUILD

# no -fopenmp (one thread: the frame path keeps one core); no -ffast-math and no fused multiply-add (the same
# numbers on every machine)
$(OUT)/libredraw.so: redraw.c
	@mkdir -p $(OUT)
	$(CC) -std=gnu99 -Wall -Wextra -pedantic -fPIC -shared -ffp-contract=off $(CFLAGS) -o $@ redraw.c -lm
	@{ $(CC) --version | head -1; echo "flags: -std=gnu99 -fPIC -shared -ffp-contract=off $(CFLAGS)"; uname -srm; } > $(OUT)/BUILD.libredraw
	@cat $(OUT)/BUILD.libredraw

LIBSRC := eeye_lib.c vendor/electric-eye/auto_vis.c vendor/electric-eye/img_stats.c
$(OUT)/libeeye.so: $(LIBSRC) vendor/electric-eye/auto_vis.h vendor/electric-eye/img_stats.h
	@mkdir -p $(OUT)
	$(CC) $(FLAGS) -fPIC -shared $(CFLAGS) -o $@ $(LIBSRC) -lm
	@{ $(CC) --version | head -1; echo "flags: $(FLAGS) -fPIC -shared $(CFLAGS)"; uname -srm; } > $(OUT)/BUILD.libeeye

clean:
	rm -rf $(OUT)
