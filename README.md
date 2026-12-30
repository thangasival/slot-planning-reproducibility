# Slot planning under first-come booking, no-shows and gate closures

Code, data and results for: S. Thangavel, "Container terminal truck appointment quotas under no-shows and gate closures: A multistage stochastic optimization approach".

## Quick start

Needs Linux or macOS, a C compiler, make and Python 3.11 or later.

    pip install -r requirements.txt
    make            # build, check the stored results, redraw tables and figures (under a minute)
    make verify     # also recompute six of the 300 instances from scratch (about 1 to 3 minutes)
    make test       # second implementation, brute force, lower-bound tests (a few minutes)
    make -j4 rerun  # recompute everything into rerun/ and compare the tables (about five hours on two cores)

`make rerun` splits the instances into parts, so a run that stops can be started again. Results are deterministic (fixed seeds). A different compiler, processor or solver version can change late digits; if `make verify` fails for that reason, try `make clean` and `make CFLAGS="-O2" verify`.

## Which script makes what

| In the article | Script | Stored result |
|---|---|---|
| Table 5 | src/ports.py (each input marked DATA or ASSUMED, with its source) | |
| Tables 2 to 4, 6, 7, B.1 to B.3 | src/tables.py | results/tables.md |
| Instances without no-shows | src/experiments.py, then src/collect.py | results/main_100_instances.csv |
| Instances with no-shows | src/noshow.py, then src/collect.py | results/noshow_200_instances.csv |
| Neediest-first program, every round | src/refine_nf.py | results/neediest_first_rounds.jsonl |
| Cuts and run time (Table 4, Section 6.4) | src/ablation.py | results/ablation.txt |
| Sensitivity (Table B.2) | src/sensitivity.py | results/sensitivity.txt |
| Accuracy of merging rules (Figure 2, Section 6.4) | src/accuracy_wide.py | results/accuracy_wide.jsonl |
| Accuracy, one instance in detail | src/accuracy.py | results/accuracy.csv |
| Truck arrivals and ship calls (Section 7.6) | src/tianjin.py, src/bayport.py | results/tianjin.txt, results/bayport.txt |
| Level or placement (Section 7.3, Table B.3) | src/rescaled.py | results/rescaled.jsonl |
| Wrong inputs (Section 7.7, Table B.3) | src/misestimated.py | results/misestimated.jsonl |
| Whole boxes (Section 7.7, Table B.3) | src/whole_boxes.py | results/whole_boxes.jsonl |
| Summary of these three | src/robustness.py | |
| General benchmark (Section 6.2, Table 2) | src/benchmark.py, src/benchmark_rounds.py | results/benchmark.jsonl, results/benchmark_rounds.jsonl |
| The 60 general instances with plans, costs and lower bounds | src/benchmark_library.py | data/general_instances.jsonl |
| Growth of the work (Section 6.3, Table 3) | src/scaling.py | results/scaling.json |
| Uncertain demand (Section 7.5, Table 7) | src/uncertain.py | results/uncertain.jsonl |
| Tables 2, 3 and 7 and the numbers quoted with them | src/study.py | |
| Figures 1 to 4 | src/figures.py (Figure 4 data: src/figure_data.py) | figures/ |
| Numbers quoted in the text | src/verify.py | |
| Second implementations and tests of the bound (Section 6.4) | src/check_independent.py, src/check_bound.py, src/check_demand.py, src/check_near.py | |
| Computed choices against the exact equilibrium (Section 6.4) | src/response.py | results/response.jsonl |
| Reliability of the simulated gaps, reach of Theorems 1(b) and 2(b), all gate histories (Sections 4.3 and 6.4) | src/intervals.py | results/intervals.jsonl |
| Why the neediest-first program loses, partly ordered booking (Section 6.2) | src/serviceorder.py, src/orderedslots.c | results/serviceorder.jsonl |
| Other choice rules and end charges (Section 7.6) | src/choices.py, src/orderedslots.c | results/choices.jsonl |
| Calendar known, 400 and 4,000 samples (Section 7.3) | src/foresight_samples.py | results/foresight.jsonl |
| Comparison of rerun tables with the stored ones | src/compare_tables.py | |
| Gaps of all 440 plans to the lower bound (Theorem 3(b)) | src/certificates.py, then src/apply_certificates.py | results/certificates.jsonl |

## The method in the code

| Part | File |
|---|---|
| Booking equilibrium on the merge graph (Algorithm 1), error bounds (Theorem 1), slot search | src/resetgraph.c, src/slots.py |
| The same with random demand (all of Sections 3 to 5) | src/randomdemand.c, src/demand.py |
| Lower bound (Theorem 3) | src/lowerbound.py |
| Planner (Algorithm 2) and the methods it is compared with | src/planners.py, src/foresight.c |

Run a single case from the src folder:

    from planners import *; from ports import generate
    I = generate('Sydney', (.02, .5625), seed=1, nu=.05)   # closure chance, stays closed; nu = no-show chance
    p = plan(I); E = judge(I, p['x']); print(E.real)       # cost
    from demand import certificate; print(certificate(I, p))   # gap to the lower bound

In the code `nu` is the no-show chance, written as mu in the article.

## Data

| File | Content and origin |
|---|---|
| data/bayport_calls.csv | 39 container ship calls read from Port Houston's Bayport vessel schedule, printed 28 December 2026, 15:40. Most dates are forecasts; lay-berth calls left out |
| data/tianjin_daily_arrivals_2024.csv | Trucks per day, 1 April to 30 June 2024, summed from Table S2 of Ma et al. (2025), J. Mar. Sci. Eng. 13, 405, https://doi.org/10.3390/jmse13030405 (open access, CC BY) |
| data/general_instances.jsonl | 60 random instances, one per line, with our plan, its cost and a lower bound; made by src/benchmark_library.py |
| data/closures.csv | Gate closures found in public notices and news, one source per row; not a complete record |

Column names in results: cost (USD over 28 days), gap (estimated gap to the lower bound, Theorem 3(b)), plain_gap (distance to the bound of Theorem 3(a)), gain (bound on what owners could gain by deviating); need_first, ignore, buffer, two_stage, skip_noshows and scaled are the extra costs of the compared methods; columns ending in _slots are slots per ready box. Values are fractions, so 0.034 is 3.4%. The need_first columns in the stored tables come from src/refine_nf.py. need_first_best_round exists only there.

## License

Code: MIT (LICENSE). The files in data/ hold facts from the sources above; cite those sources when you reuse them.
