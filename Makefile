# make            build, check the stored results, draw tables and figures (under a minute)
# make verify     also recompute six instances from scratch (about 3 minutes)
# make test       second implementation, brute force, lower-bound tests (about 6 minutes)
# make rerun      recompute everything into rerun/ (about five hours with make -j2 rerun)
PY ?= python3
CFLAGS ?= -O3 -march=native -ffast-math
export OMP_NUM_THREADS = 1
LIBS = src/resetgraph.so src/foresight.so src/randomdemand.so src/orderedslots.so
PARTS = 0 1 2 3 4 5 6 7
.PHONY: all build verify test tables figures rerun clean
all: build
	$(PY) src/verify.py
	$(PY) src/tables.py > results/tables.md
	$(PY) src/figures.py
build: $(LIBS)
src/%.so: src/%.c
	$(CC) $(CFLAGS) -shared -fPIC -o $@ $< -lm
verify: build
	$(PY) src/verify.py solve
test: build
	$(PY) src/check_independent.py 0
	$(PY) src/check_independent.py 0.3
	$(PY) src/check_bound.py 0
	$(PY) src/check_bound.py 0.3
	$(PY) src/check_demand.py
	$(PY) src/check_near.py
figures: ; $(PY) src/figures.py
tables: ; $(PY) src/tables.py
rerun/raw/main%.jsonl: $(LIBS)
	mkdir -p rerun/raw; rm -f $@.tmp; $(PY) src/experiments.py $* 8 $@.tmp && mv $@.tmp $@
rerun/raw/noshow%.jsonl: $(LIBS)
	mkdir -p rerun/raw; rm -f $@.tmp; $(PY) src/noshow.py $* 8 $@.tmp && mv $@.tmp $@
rerun/sensitivity.txt: $(LIBS) ; mkdir -p rerun; $(PY) src/sensitivity.py 0.02 0.05 0.10 > $@
rerun/ablation.txt: $(LIBS) ; mkdir -p rerun; $(PY) src/ablation.py > $@
rerun/tianjin.txt: $(LIBS) ; mkdir -p rerun; $(PY) src/tianjin.py > $@
rerun/bayport.txt: $(LIBS) ; mkdir -p rerun; $(PY) src/bayport.py > $@
rerun/certificates.jsonl: $(LIBS)
	mkdir -p rerun; rm -f $@.tmp; $(PY) src/certificates.py 0 1 $@.tmp && mv $@.tmp $@
rerun/accuracy_wide.jsonl: rerun/certificates.jsonl ; RESULTS=rerun $(PY) src/accuracy_wide.py $@.tmp && mv $@.tmp $@
rerun/accuracy.csv: rerun/certificates.jsonl ; RESULTS=rerun $(PY) src/accuracy.py $@
rerun/figure3_plans.csv: $(LIBS) ; mkdir -p rerun; $(PY) src/figure_data.py $@
ROBUST = rescaled misestimated whole_boxes uncertain benchmark benchmark_rounds
$(ROBUST:%=rerun/%.jsonl): rerun/%.jsonl: $(LIBS)
	mkdir -p rerun; rm -f $@.tmp; RESULTS=rerun $(PY) src/$*.py 0 1 $@.tmp && mv $@.tmp $@
rerun/benchmark_rounds.jsonl: rerun/benchmark.jsonl
CHECKS = response intervals serviceorder foresight_samples choices
$(CHECKS:%=rerun/%.jsonl): rerun/%.jsonl: rerun/certificates.jsonl
	rm -f $@.tmp; RESULTS=rerun $(PY) src/$*.py 0 1 $@.tmp && mv $@.tmp $@
rerun/foresight.jsonl: rerun/foresight_samples.jsonl ; cp $< $@
rerun/collected: $(PARTS:%=rerun/raw/main%.jsonl) $(PARTS:%=rerun/raw/noshow%.jsonl) ; $(PY) src/collect.py rerun/raw rerun && touch $@
rerun/neediest_first_rounds.jsonl: rerun/collected ; RESULTS=rerun $(PY) src/refine_nf.py 0 1 $@.tmp && mv $@.tmp $@
rerun/general_instances.jsonl: $(LIBS) ; mkdir -p rerun; rm -f $@.tmp; $(PY) src/benchmark_library.py 0 1 $@.tmp && mv $@.tmp $@
rerun/scaling.json: $(LIBS) ; mkdir -p rerun; $(PY) src/scaling.py $@
rerun: $(CHECKS:%=rerun/%.jsonl) rerun/foresight.jsonl rerun/scaling.json rerun/neediest_first_rounds.jsonl rerun/general_instances.jsonl $(ROBUST:%=rerun/%.jsonl) $(PARTS:%=rerun/raw/main%.jsonl) $(PARTS:%=rerun/raw/noshow%.jsonl) rerun/sensitivity.txt rerun/ablation.txt rerun/tianjin.txt rerun/bayport.txt rerun/accuracy.csv rerun/accuracy_wide.jsonl rerun/figure3_plans.csv
	$(PY) src/apply_certificates.py rerun
	RESULTS=rerun $(PY) src/tables.py > rerun/tables.md
	$(PY) src/compare_tables.py results/tables.md rerun/tables.md
clean: ; rm -rf src/*.so src/__pycache__ rerun
