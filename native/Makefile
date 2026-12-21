# ee_vis: eeye's visibility correction, timed (see ee_vis.c).
#
#   make -C native              build/ee_vis for this machine (build it on the Pi itself
#                               so the timing is of the Pi's own compiler output)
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
all: $(OUT)/ee_vis

$(OUT)/ee_vis: $(SRC) vendor/electric-eye/auto_vis.h vendor/electric-eye/img_stats.h
	@mkdir -p $(OUT)
	$(CC) $(FLAGS) $(CFLAGS) -o $@ $(SRC) -lm
	@{ $(CC) --version | head -1; echo "flags: $(FLAGS) $(CFLAGS)"; uname -srm; } > $(OUT)/BUILD
	@cat $(OUT)/BUILD

clean:
	rm -rf $(OUT)
