SPEC   := data/olmoe_small.json
# The full model, for real text (the dev config's vocabulary is 32k).
SPEC_FULL   := data/olmoe_full.json
WEIGHT_FULL := data/weights_full.bin
COMMIT_FULL := data/commit_full.bin
CONFIG := olmoe/config_small.json
QUESTIONS ?= /tmp/questions.txt
REQ_DIR   ?= data/req
WEIGHTS ?= data/weights.bin
PROMPT ?= "1 2 3"
WINDOW ?= 64

commit:
	/usr/bin/time -l target/release/cp_commit --weights $(WEIGHTS) --out data/commit.bin

# Per-role requant calibration: writes data/shifts.json and the spec.
calibrate:
	.venv/bin/python python/calibrate.py --config $(CONFIG) --weights $(WEIGHTS) \
		--prompt $(PROMPT) --window $(WINDOW) \
		--out-spec $(SPEC) --out-shifts data/shifts.json

trace:
	.venv/bin/python python/run_real.py --spec $(SPEC) --weights $(WEIGHTS) \
		--prompt $(PROMPT) --window $(WINDOW) --out data/trace.bin

prove:
	/usr/bin/time -l target/release/cp_prove --spec $(SPEC) --weights $(WEIGHTS) \
		--trace data/trace.bin --prompt data/prompt.json --output data/output.json \
		--fill data/fill.json --out data/proof.bin

verify:
	/usr/bin/time -l target/release/cp_verify --spec $(SPEC) --weights $(WEIGHTS) \
		--commit data/commit.bin --proof data/proof.bin

# Same, with the field-width guard and the GPU kernels on.
prove-check:
	FLASHPROVE_GPU=1 FLASHPROVE_CHECK_BITS=31 $(MAKE) prove

full-run:
	cargo build --release --bin cp_commit --bin cp_prove --bin cp_verify
	.venv/bin/python python/load_weights.py --dir olmoe --spec $(SPEC) --out $(WEIGHTS)
	$(MAKE) calibrate
	$(MAKE) trace
	$(MAKE) commit
	$(MAKE) prove
	$(MAKE) verify

# --- yes/no questions, one proof per request -------------------------------
# `python/ask.py` turns a list of questions into per-request window files; each
# question is its own window (and so its own proof).
ask:
	.venv/bin/python python/ask.py --spec $(SPEC_FULL) --weights $(WEIGHT_FULL) \
		--questions $(QUESTIONS) --out-dir $(REQ_DIR)

commit-full:
	/usr/bin/time -l target/release/cp_commit --weights $(WEIGHT_FULL) --out $(COMMIT_FULL)

ask-prove:
	@for d in $(REQ_DIR)/*/; do \
		echo "== $$d"; \
		/usr/bin/time -l target/release/cp_prove --spec $(SPEC_FULL) \
			--weights $(WEIGHT_FULL) --trace $$d/trace.bin \
			--prompt $$d/prompt.json --output $$d/output.json --fill $$d/fill.json \
			--out $$d/proof.bin || exit 1; \
		target/release/cp_verify --spec $(SPEC_FULL) --weights $(WEIGHT_FULL) \
			--commit $(COMMIT_FULL) --proof $$d/proof.bin || exit 1; \
	done
