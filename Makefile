CC ?= cc
PYTHON ?= python3
BUILD := build
WARN := -std=c99 -Wall -Wextra -Werror
INC := -Iinclude -Isrc
# Size everywhere (GCC >= 12 for -Oz), with link-time optimisation and section GC;
# speed only in the FFT, where the work is per bin. Fat LTO objects, so that
# libcode_vad.a also links without GCC's LTO plugin.
LTO := -fno-plt -flto -ffat-lto-objects -ffunction-sections -fdata-sections
OPT = -Oz -fno-inline-functions-called-once -fno-tree-pre -fno-tree-ter \
      -fno-guess-branch-probability $(LTO)
REL = $(WARN) $(OPT) -fno-math-errno -fPIC -fno-asynchronous-unwind-tables $(INC)
SAN := $(WARN) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
       -fno-omit-frame-pointer $(INC)

SRCS := $(wildcard src/l*/*.c)
HDRS := $(wildcard include/*.h src/l*/*.h tests/*.h)
OBJS := $(SRCS:src/%.c=$(BUILD)/rel/%.o)
LIB_A := $(BUILD)/libcode_vad.a
LIB_SO := $(BUILD)/libcode_vad.so

.PHONY: all lib check check-dsm check-dsm-negative test-invariants \
        test-regressions size try-model bench-rtf dump-cues check-eval pre-audit clean

all: lib
lib: $(LIB_A) $(LIB_SO)

$(BUILD)/rel/l0/fft.o: OPT = -O2 $(LTO)
$(BUILD)/rel/%.o: src/%.c $(HDRS) Makefile
	@mkdir -p $(@D)
	$(CC) $(REL) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(LIB_A): $(OBJS)
	rm -f $@
	$(AR) rcs $@ $^

# Only code_vad_* is exported; one R+X load segment instead of a padded R, RX and R.
# No start files: nothing here runs at load or unload, and crtbeginS/crtendS cost
# about 1 KiB of the segment (_init/_fini, TM clones, four weak imports).
SO_LINK = -shared -nostartfiles -Wl,--version-script=tools/code_vad.vers \
          -Wl,-z,noseparate-code -Wl,--gc-sections -flto
$(LIB_SO): $(OBJS) tools/code_vad.vers
	$(CC) $(SO_LINK) -o $@ $(OBJS) -lm

check: test-invariants test-regressions

# The DSM check preprocesses with the release compile's CC and flags. DSM_ROOT
# points it at a scratch copy for the negative controls.
DSM_ROOT :=
check-dsm check-dsm-negative: export CC := $(CC)
check-dsm check-dsm-negative: export DSM_FLAGS = $(REL) $(CPPFLAGS) $(CFLAGS)

check-dsm:
	$(PYTHON) tools/check_dsm.py $(DSM_ROOT)

# Negative controls: each form of an l2 -> l2 include, alone in a scratch copy,
# must be rejected. Plain, line-spliced, angle-bracket, a digraph only the
# compiler pass sees, and a disabled branch only the text pass sees.
# (Each case is a printf format, so %% stands for %.)
check-dsm-negative:
	@rm -rf $(BUILD)/dsm_neg && mkdir -p $(BUILD)/dsm_neg && cp -r src include $(BUILD)/dsm_neg/
	@for inc in '#include "l2/pitch.h"' '#inc\\\nlude "l2/pitch.h"' '#include <l2/pitch.h>' \
	   '%%:include "l2/pitch.h"' '#if 0\n#include "l2/pitch.h"\n#endif'; do \
	  printf "$$inc\n" > $(BUILD)/dsm_neg/src/l2/zz_coupled.c; \
	  out=$$($(PYTHON) tools/check_dsm.py $(BUILD)/dsm_neg); rc=$$?; echo "$$out"; \
	  test $$rc -eq 1 && echo "$$out" | grep -q 'zz_coupled.c: l2 must not include l2' || exit 1; \
	  printf 'PASS 5 DSM checker rejects l2 -> l2 (exit %s): %s\n' $$rc "$$inc"; \
	done
	@# Build flags: each tree passes without the flag and fails with it.
	@mkdir -p $(BUILD)/dsm_neg/extra
	@echo '#include "l2/pitch.h"' > $(BUILD)/dsm_neg/extra/zz_extra.h
	@neg() { printf "$$3\n" > $(BUILD)/dsm_neg/src/l2/zz_coupled.c; \
	  $(MAKE) -s --no-print-directory check-dsm DSM_ROOT=$(BUILD)/dsm_neg CPPFLAGS= CFLAGS= \
	    >/dev/null || return 1; \
	  out=$$($(MAKE) -s --no-print-directory check-dsm DSM_ROOT=$(BUILD)/dsm_neg CPPFLAGS= CFLAGS= \
	    "$$1=$$2" 2>/dev/null) && return 1; \
	  echo "$$out" | grep -q 'zz_coupled.c: l2 must not include l2' && \
	  echo "PASS 5 DSM checker honours $$1='$$2'"; }; \
	neg CFLAGS -DDSM_NEG '#ifdef DSM_NEG\n%%:include "l2/pitch.h"\n#endif' && \
	neg CFLAGS -Iextra '#if __has_include(<zz_extra.h>)\n#include <zz_extra.h>\n#endif' && \
	neg CFLAGS '-include l2/pitch.h' 'typedef int zz;' && \
	neg CPPFLAGS -DDSM_NEG '#ifdef DSM_NEG\n%%:include "l2/pitch.h"\n#endif'
	@rm -rf $(BUILD)/dsm_neg

$(BUILD)/test_invariants_san: tests/test_invariants.c $(SRCS) $(HDRS)
	@mkdir -p $(@D)
	$(CC) $(SAN) tests/test_invariants.c $(SRCS) -o $@ -lm

# Links the shipped objects, without ASan, so malloc can be interposed.
$(BUILD)/test_invariants_alloc: tests/test_invariants.c $(LIB_A) $(HDRS)
	$(CC) $(WARN) -O3 -fno-builtin -DCV_ALLOC_CHECK $(INC) $< $(LIB_A) -o $@ -lm

test-invariants: check-dsm check-dsm-negative $(BUILD)/test_invariants_san $(BUILD)/test_invariants_alloc
	$(BUILD)/test_invariants_san
	$(BUILD)/test_invariants_alloc
	@$(MAKE) --no-print-directory size

$(BUILD)/test_regressions_san: tests/test_regressions.c $(SRCS) $(HDRS)
	@mkdir -p $(@D)
	$(CC) $(SAN) tests/test_regressions.c $(SRCS) -o $@ -lm

test-regressions: $(BUILD)/test_regressions_san
	$(BUILD)/test_regressions_san

# Under LTO the objects hold no machine code, so this measures the linked library.
LINKED_BYTES = size -A $(LIB_SO) | awk '$$1 ~ /^\.(text|rodata)/ {n += $$2} END {print n}'
size: lib
	@echo "release linked sections of libcode_vad.so (bytes):"
	@size -A $(LIB_SO) | awk '$$1 ~ /^\.(text|rodata|data|bss)/ {printf "  %-14s %5d\n", $$1, $$2; \
	  if ($$1 ~ /^\.(text|rodata)/) t += $$2} END {printf "  .text+.rodata  %5d (%.2f KiB)\n", t, t / 1024}'
	@strip -o $(BUILD)/libcode_vad.stripped.so $(LIB_SO)
	@stat -c 'libcode_vad.so stripped file: %s bytes' $(BUILD)/libcode_vad.stripped.so
	@readelf -lW $(BUILD)/libcode_vad.stripped.so | awk '$$1 == "LOAD" {print $$2, $$5}' | \
	  { read _ rx; read rw _; echo "R+X segment ends at $$rx, RW segment at $$rw:" \
	    "$$((rw - rx)) bytes before the file grows by a 4 KiB page"; }

# A candidate head in about 2 s: its tables into src/l0, the release .so and its
# size, and the regression tests on the release objects, without sanitizers (run
# make check before a commit). Regenerate from the shipped JSON, or check out
# src/l0/model.h and src/l0/model.c, to go back.
#   make try-model MODEL=exported_model.json
$(BUILD)/test_regressions_fast: tests/test_regressions.c $(LIB_A) $(HDRS)
	$(CC) $(WARN) -O2 $(INC) $< $(LIB_A) -o $@ -lm

try-model:
	@test -n '$(MODEL)' || { echo 'usage: make try-model MODEL=exported_model.json' >&2; exit 2; }
	$(PYTHON) tools/gen_model_c.py '$(MODEL)'
	@$(MAKE) --no-print-directory -j$(JOBS) size $(BUILD)/test_regressions_fast
	$(BUILD)/test_regressions_fast

# Pure-C RTF. BENCH_ARGS takes WAV files or directories (default: synthetic).
$(BUILD)/bench_rtf: tools/bench_rtf.c $(LIB_A) $(LIB_SO) $(HDRS)
	$(CC) $(WARN) -O3 -Iinclude $(CFLAGS) -DCV_CODE_RODATA_BYTES=$$($(LINKED_BYTES)) \
	  $< $(LIB_A) -o $@ -lm

bench-rtf: $(BUILD)/bench_rtf
	$(BUILD)/bench_rtf $(BENCH_ARGS)

# Per-frame cues of the shipped detector, for eval/m2/fit.py.
$(BUILD)/dump_cues: tools/dump_cues.c $(SRCS) $(HDRS)
	@mkdir -p $(@D)
	$(CC) $(REL) $(CFLAGS) $< $(filter-out src/l6/%,$(SRCS)) -o $@ -lm

dump-cues: $(BUILD)/dump_cues

# Frame loop of eval/cv_dev.py, which runs this target itself. Renamed into
# place, so a concurrent run never loads half a file.
$(BUILD)/libbatch_score.so: tools/batch_score.c include/code_vad.h
	@mkdir -p $(@D)
	$(CC) $(WARN) -O3 -fPIC -Iinclude $(CFLAGS) -shared $< -o $@.$$$$ && mv -f $@.$$$$ $@

# Eval harness regression tests. Needs .venv; uses a throwaway synthetic fixture.
check-eval: size $(BUILD)/bench_rtf
	.venv/bin/python tests/test_eval.py

# The gate before an audit; tools/pre_audit.py says what it checks.
BASE_REF ?= main
ALLOW_BUSY_LOAD ?= 0
JOBS ?= 2
pre-audit:
	ORT_DISABLE_TELEMETRY=1 .venv/bin/python tools/pre_audit.py --base-ref '$(BASE_REF)' \
	  --allow-busy-load '$(ALLOW_BUSY_LOAD)' --jobs '$(JOBS)'

clean:
	rm -rf $(BUILD)
