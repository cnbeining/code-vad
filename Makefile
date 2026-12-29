CC ?= cc
PYTHON ?= python3
BUILD := build
WARN := -std=c99 -Wall -Wextra -Werror
INC := -Iinclude -Isrc
REL := $(WARN) -O3 -fPIC $(INC)
SAN := $(WARN) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
       -fno-omit-frame-pointer $(INC)

SRCS := $(wildcard src/l*/*.c)
HDRS := $(wildcard include/*.h src/l*/*.h)
OBJS := $(SRCS:src/%.c=$(BUILD)/rel/%.o)
LIB_A := $(BUILD)/libcode_vad.a
LIB_SO := $(BUILD)/libcode_vad.so

.PHONY: all lib check check-dsm check-dsm-negative test-invariants size bench-rtf clean

all: lib
lib: $(LIB_A) $(LIB_SO)

$(BUILD)/rel/%.o: src/%.c $(HDRS)
	@mkdir -p $(@D)
	$(CC) $(REL) $(CFLAGS) -c $< -o $@

$(LIB_A): $(OBJS)
	rm -f $@
	$(AR) rcs $@ $^

$(LIB_SO): $(OBJS)
	$(CC) -shared -o $@ $^ -lm

check: test-invariants

check-dsm:
	$(PYTHON) tools/check_dsm.py

# Negative control: an l2 -> l2 include in a scratch copy must be rejected.
check-dsm-negative:
	@rm -rf $(BUILD)/dsm_neg && mkdir -p $(BUILD)/dsm_neg && cp -r src include $(BUILD)/dsm_neg/
	@echo '#include "l2/energy.h"' > $(BUILD)/dsm_neg/src/l2/zz_coupled.c
	@out=$$($(PYTHON) tools/check_dsm.py $(BUILD)/dsm_neg); rc=$$?; echo "$$out"; \
	 test $$rc -eq 1 && echo "$$out" | grep -q 'l2 must not include l2' && \
	 echo "PASS 5 DSM checker rejects l2 -> l2 (exit $$rc)"
	@rm -rf $(BUILD)/dsm_neg

$(BUILD)/test_invariants_san: tests/test_invariants.c $(SRCS) $(HDRS)
	@mkdir -p $(@D)
	$(CC) $(SAN) tests/test_invariants.c $(SRCS) -o $@ -lm

# Links the shipped -O3 objects, without ASan, so malloc can be interposed.
$(BUILD)/test_invariants_alloc: tests/test_invariants.c $(LIB_A) $(HDRS)
	$(CC) $(WARN) -O3 -fno-builtin -DCV_ALLOC_CHECK $(INC) $< $(LIB_A) -o $@ -lm

test-invariants: check-dsm check-dsm-negative $(BUILD)/test_invariants_san $(BUILD)/test_invariants_alloc
	$(BUILD)/test_invariants_san
	$(BUILD)/test_invariants_alloc
	@$(MAKE) --no-print-directory size

size: lib
	@echo "release -O3 .text+.rodata (bytes):"
	@size -A $(LIB_A) | awk '/\(ex / {obj = $$1} $$1 ~ /^\.(text|rodata)/ {n += $$2} \
	  $$1 == "Total" {printf "  %-14s %5d\n", obj, n; t += n; n = 0} \
	  END {printf "  libcode_vad.a  %5d (%.2f KiB)\n", t, t / 1024}'
	@strip -o $(BUILD)/libcode_vad.stripped.so $(LIB_SO)
	@stat -c 'libcode_vad.so stripped file: %s bytes' $(BUILD)/libcode_vad.stripped.so

# Pure-C RTF. BENCH_ARGS takes WAV files or directories (default: synthetic).
$(BUILD)/bench_rtf: tools/bench_rtf.c $(LIB_A) $(HDRS)
	$(CC) $(WARN) -O3 -Iinclude $(CFLAGS) \
	  -DCV_CODE_RODATA_BYTES=$$(size -A $(LIB_A) | awk '$$1 ~ /^\.(text|rodata)/ {n += $$2} END {print n}') \
	  $< $(LIB_A) -o $@ -lm

bench-rtf: $(BUILD)/bench_rtf
	$(BUILD)/bench_rtf $(BENCH_ARGS)

clean:
	rm -rf $(BUILD)
