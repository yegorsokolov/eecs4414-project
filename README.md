# Conflict Cascades in Reddit Communities

Investigating recurring patterns of negative interactions between Reddit communities using the SNAP Reddit Hyperlink Network.

EECS 4414 Information Networks, Team 01: Yegor Sokolov, Nurjahan Ahmed Shiah, Justin Valle Amaya, Aina Yoann Andriamiandrisoa.

## Setup

Requires Python 3.10 or newer. Role A (`prepare_network.py`, `verify_network.py`),
`reddit_summary.py`, `pattern_counts.py` and the two null models use the standard
library only. The RQ1 and RQ3 scripts and the figures need these packages:

```powershell
python -m pip install --user pandas numpy scipy scikit-learn matplotlib networkx
python src/reddit_summary.py data/example.tsv
python -m unittest discover -s tests -v
```

`python -m unittest discover -s tests -v` runs every test (59), including the RQ1,
RQ2 and RQ3 tests. `python -m pytest tests` also works. Run all commands from the
repository root, not from `src/`.

`data/example.tsv` is a synthetic test fixture with four events, three negative
labels, and two distinct directed negative edges.

## Dataset

The [SNAP Reddit Hyperlink Network](https://snap.stanford.edu/data/soc-RedditHyperlinks.html)
contains directed, timestamped links between subreddits. The title hyperlink file
is included as `data/soc-redditHyperlinks-title.tsv.gz`. The body file was downloaded
locally on October 29, 2026 and verified against SNAP's published MD5.
Download details and checksums are in [data/DOWNLOAD_INFO.md](data/DOWNLOAD_INFO.md).

Extract the archive and run the summary:

```powershell
python -c "import gzip, shutil; shutil.copyfileobj(gzip.open('data/soc-redditHyperlinks-title.tsv.gz', 'rb'), open('data/soc-redditHyperlinks-title.tsv', 'wb'))"
python src/reddit_summary.py data/soc-redditHyperlinks-title.tsv
```

The archive is tracked in Git; extracted TSVs are ignored.

## Current analysis

The summary command reports event counts, the fraction of negative events,
communities participating in negative links, distinct directed negative edges,
self-edges, and the time range of negative events.

Input is tab-separated with `SOURCE_SUBREDDIT`, `TARGET_SUBREDDIT`, `TIMESTAMP`,
and `LINK_SENTIMENT` (or `POST_LABEL`). If both label columns exist,
`LINK_SENTIMENT` takes precedence. Labels are -1 for negative and 1 for neutral
or positive. Timestamps use `YYYY-MM-DD HH:MM:SS`; no timezone is assigned.

Repeated events and self-links are retained. Distinct edges are counted by
ordered source-target pairs. The reader streams input and keeps distinct nodes
and edges in memory. Malformed rows produce an error with the input line number.

## Status (final report, December 2026)

| Part | Script | Status |
|---|---|---|
| A: cleaned network, monthly layers | `prepare_network.py`, `verify_network.py` | done |
| B: RQ1 concentration, reciprocity, degree distribution | `concentration.py` | done |
| B: most hostile communities (network figure) | `hostile_network.py` | done |
| C: RQ2 pattern counts on the real network | `pattern_counts.py`, `make_pattern_outputs.py` | done |
| C: RQ2 null models (time and sign shuffles) | `time_shuffle.py`, `sign_shuffle.py` | done |
| D: RQ3 cut-offs, candidates, labels, split | `prediction_setup.py` | done |
| D: RQ3 features, baselines, logistic regression | `prediction_model.py` | done |

## Main results

- **RQ1 (concentration):** the top 1% of communities (672) touch 78.3% of all links but
  90.9% of negative links, so R_1 = 1.16 (R_5 = 1.04, R_10 = 1.02). Only 11.6% of negative
  links are reciprocated; a few commentary communities (led by subredditdrama, 10.9% of all
  negative links) send to large general-interest ones.
- **RQ2 (patterns):** outward, converging, chain and repeated follow-ups are far above
  both null models at three and seven days. Strike-backs (reciprocal) are rare and barely
  exceed the sign shuffle; one-day repeated follow-ups fall below the time shuffle.
- **RQ3 (prediction):** the full model reaches test AUPRC 0.131 (38x random) and
  Precision@100 0.31, but pattern features add only 0.0009 AUPRC (95% interval includes
  zero). The signal comes from activity and past negative links between the same pair.

## Reproduce all results and figures

From the repository root, after the setup above:

```powershell
# RQ1 (Role B): Table 3 numbers and Figure 1a-c
python src/concentration.py data/processed/edges.csv --outdir figures

# RQ2 (Role C): Table 4 counts and Figure 3 (distinct follow-ups, as in the report)
python src/pattern_counts.py data/processed/edges.csv --csv data/processed/patterns.csv
python src/make_pattern_outputs.py data/processed/patterns.csv --outdir figures --metric distinct_followups

# RQ1: network of the most hostile communities (Figure 2)
python src/hostile_network.py data/processed/edges.csv --out figures/fig_hostile_network.pdf

# RQ2 null models (Table 5): 100 randomized networks each
python src/time_shuffle.py data/processed/edges.csv --csv figures/time_shuffle.csv --trials 100 --seed 0
python src/sign_shuffle.py data/processed/edges.csv --csv figures/sign_shuffle.csv --trials 100 --seed 0

# RQ3 (Role D): Table 6 candidate and label statistics
python src/prediction_setup.py data/processed/edges.csv --out data/processed/rq3_summary.csv

# RQ3 (Role D): Table 7 and Figure 5 (about 41 minutes for the saved run; see runtime_seconds in figures/rq3_results.json)
python src/prediction_model.py data/processed/edges.csv --outdir figures
# RQ3 robustness, Table 8 (about 5 and 2 minutes; 200 bootstrap resamples instead of 500)
python src/prediction_model.py data/processed/edges.csv --outdir figures/rq3_title --provenance title --bootstrap 200
python src/prediction_model.py data/processed/edges.csv --outdir figures/rq3_body --provenance body --bootstrap 200

# Figures 4 and 6 from the saved results (seconds)
python src/make_final_figures.py --figures figures
```

### Where each report table and figure comes from

| Report item | File | Script |
|---|---|---|
| Table 2 (dataset summary) | `data/processed/dataset_statistics.csv` | `prepare_network.py` |
| Table 3, Figure 1a-c (RQ1) | `figures/rq1_concentration.csv`, `rq1_robustness.json`, `fig_degree_dist.pdf`, `fig_concentration.pdf`, `fig_monthly.pdf` | `concentration.py` |
| Figure 2 (hostile communities) | `figures/fig_hostile_network.pdf`, `.json` | `hostile_network.py` |
| Table 4, Figure 3 (pattern counts) | `figures/pattern_table_*.tex`, `pattern_counts.pdf` | `pattern_counts.py`, `make_pattern_outputs.py` |
| Table 5, Figure 4 (null models) | `figures/time_shuffle.csv`, `sign_shuffle.csv`, `fig_null_z.pdf` | `time_shuffle.py`, `sign_shuffle.py`, `make_final_figures.py` |
| Table 6 (candidates and labels) | `data/processed/rq3_summary.csv` | `prediction_setup.py` |
| Table 7, Figures 5-6 (prediction) | `figures/rq3_results.json`, `fig_pr_curves.pdf`, `fig_coefficients.pdf` | `prediction_model.py`, `make_final_figures.py` |
| Table 8 (robustness) | `figures/rq3_title/`, `figures/rq3_body/` | `prediction_model.py --provenance` |

Outputs:

- `figures/fig_degree_dist.pdf`, `fig_concentration.pdf`, `fig_monthly.pdf`: Figure 1a-c.
- `figures/rq1_summary.json`, `rq1_concentration.csv`, `rq1_table.tex`: R_k, reciprocity,
  power-law fits; `rq1_degrees.csv` and `rq1_monthly.csv`: per-node and per-month tables.
- `figures/pattern_counts.pdf` and `pattern_table_*.tex`: Figure 3 and Table 4.
- `data/processed/patterns.csv`: pairs and distinct follow-ups per pattern and window.
- `data/processed/rq3_summary.csv`: weeks, candidates, positives, positive rate and
  coverage per split.
- `figures/fig_hostile_network.pdf` and `.json`: Figure 2 and its node and pair counts.
- `figures/time_shuffle.csv`, `sign_shuffle.csv`: null-model means, SDs and z-scores.
- `figures/rq3_results.json`: AUPRC and Precision@100 per model and baseline, chosen
  penalties, coefficients, bootstrap intervals and runtime; `figures/fig_pr_curves.pdf`: Figure 5.
- `figures/fig_null_z.pdf`: Figure 4; `figures/fig_coefficients.pdf`: Figure 6.
- `figures/rq3_title/`, `figures/rq3_body/`: the same RQ3 results on title-only and
  body-only links.

## Role A: cleaned network and monthly layers

The new pipeline is separate from `reddit_summary.py`, whose raw-data behavior is
unchanged. Both use the Python standard library only.

```powershell
python src/verify_network.py data/processed
python src/prepare_network.py --title data/soc-redditHyperlinks-title.tsv.gz --body data/soc-redditHyperlinks-body.tsv --output data/processed_rerun
python -m unittest discover -s tests -v
```

The verified cleaned dataset is included in `data/processed/`, ready for the
concentration, temporal-pattern and prediction scripts. It contains the complete
858,488-event table, 82 monthly sign layers, pair counts, statistics, a 10,000-event
development sample and the checksum manifest. Dataset bytes are preserved by
`.gitattributes`, so checksum verification is independent of checkout platform.

The preparation command above regenerates the dataset into a separate directory;
its output directory must not already exist. Inputs can also be `.tsv.gz`.
Raw extracted TSVs and additional `data/processed*` reruns remain ignored by Git.

- `edges.csv`: time-ordered directed events, retaining `post_id`, sign and provenance.
- `snapshots/YYYY-MM_negative.csv` and `..._nonnegative.csv`: disjoint monthly sign layers.
- `pair_counts.csv`: directed pair event counts, with the two signs separate.
- `monthly_statistics.csv` and `dataset_statistics.csv`: measured summary tables.
- `sample_10000.csv`: earliest retained events for development, not a random sample.
- `manifest.json`: policy, raw counts, hashes and output checksums.

The identity key is `(source, target, post_id, timestamp)`. Duplicate event records
with the same sign collapse and union title/body provenance. Conflicting signs
fail validation. Properties unused by the analysis do not enter this key. Distinct
posts/timestamps preserve parallel edges. Self-links are removed. Timestamps retain
the release's unspecified timezone; sort ties must not be treated as earlier/later
events. Monthly windows are half-open. Temporal motifs must use the full event
table to include sequences spanning month boundaries.

The full run retained **858,488 events**, including **82,210 negative events
(9.58%)**, across **67,180 endpoint communities** and **339,643 directed pairs**.
There were no self-links, duplicate event keys, sign conflicts or title/body event
overlaps in these files. There are **41 calendar months and 82 sign-layer CSVs**.
December 2013 is a partial boundary month with 34 events. These are file-level
measurements, which differ from SNAP's landing-page headline totals; the mismatch
has not been resolved by altering the data.

The report folder, report content, and generated data handoff archive are local
artifacts excluded from version control.

## Role B: RQ1 concentration (`src/concentration.py`)

Total degree counts parallel events (in + out). Nodes are ranked by total degree with
ties broken by name, and the top `ceil(kN/100)` nodes form the top k% for k = 1, 5, 10.
`R_k` is the share of negative events touching the top k% divided by the share of all
events touching it; because activity is concentrated too, `R_k` cannot exceed
`1 / (share of all events)`. Reciprocity is the fraction of negative events u->v
for which a negative v->u exists anywhere in the data. The power-law exponent uses
the discrete maximum-likelihood approximation with `k_min` chosen by
Kolmogorov-Smirnov distance. The monthly figure omits months with fewer than 1,000
events (the partial December 2013).

Results: R_1 = 1.16, R_5 = 1.04, R_10 = 1.02 (top 1% = 672 communities touching
78.3% of all and 90.9% of negative events); 11.6% of negative events and 6.7% of
distinct negative pairs are reciprocated. Power-law exponents: 2.22 for all links
(k_min = 476) and 1.76 for negative links (k_min = 5).

## Role C: RQ2 pattern counts (`src/pattern_counts.py`)

Reads a raw SNAP `.tsv`/`.tsv.gz` file or `data/processed/edges.csv` (same results;
tested). For each negative event, binary search over per-community time-ordered lists
finds follow-ups in `(t1, t1 + delta]`; events with equal timestamps are never
follow-ups of each other (about 16% of negative events share a timestamp). Both pair
counts and distinct follow-up events are reported; the report uses distinct follow-ups
for Figure 3 because bursts inflate pair counts. Counting all three windows over the
82,210 negative events takes about 13 seconds (12.8 s measured).

## Role D: RQ3 prediction setup (`src/prediction_setup.py`)

- Weekly cut-offs `T` start 90 days after the first event and advance by 7 days while
  the label window `[T, T+7d)` fits in the data.
- Candidates at `T`: ordered pairs `(u, v)` with an event between `u` and `v`, in either
  direction, in `[T-90d, T)`.
- Label: 1 if a negative event `u -> v` occurs in `[T, T+7d)`.
- Split by cut-off: train 2014-2015, validation 2016, test January-April 2017. A week
  whose label window crosses a split boundary is dropped, so labels never leak.
- Coverage is the share of distinct negative pairs in the label window that were
  candidates: the highest recall any model on this candidate set can reach.

| Split | Weeks | Candidates | Positives | Positive rate | Coverage |
|---|---:|---:|---:|---:|---:|
| Train (2014-15) | 91 | 6,013,642 | 21,885 | 0.36% | 57.5% |
| Val (2016) | 51 | 4,309,944 | 14,956 | 0.35% | 56.9% |
| Test (Jan-Apr 2017) | 16 | 1,493,324 | 5,126 | 0.34% | 55.6% |

## Role D: RQ3 prediction model (`src/prediction_model.py`)

For every candidate `(u, v)` at cut-off `T`, all 52 features use events before `T` only:

- Activity (24): for `u` and `v`, links sent and received, total and negative, over the
  last 7, 30 and 90 days.
- Structure (8): past events and past negative events `u -> v` and `v -> u`; common
  neighbours, Jaccard, Adamic-Adar and preferential attachment on the undirected simple
  graph of the last 90 days.
- Patterns (20): for `u` and `v`, the number of negative links in the last 7 days that
  completed each of the five patterns (window 7 days), as sender or receiver. Their
  totals over all events equal the distinct follow-up counts `D_P(7)` exactly (tested).

Counts are log1p-transformed and standardized. A logistic regression (L2) is trained in
three nested steps (activity; + structure; + patterns), with `C` in
`{1e-4, ..., 10}` chosen by validation AUPRC (chosen: 1e-4 for activity, 0.1 for both
structure models). All training positives and 10% of training negatives are kept;
validation and test use every candidate. Gains are compared with a 95% interval from
resampling the 16 test weeks (500 resamples; 200 for the title-only and body-only runs).

| Ranking (test, Jan-Apr 2017) | AUPRC | Precision@100 |
|---|---:|---:|
| Random | 0.0034 | 0.003 |
| Past negative links u -> v | 0.101 | 0.306 |
| Common neighbours / Adamic-Adar | 0.024 / 0.024 | 0.080 / 0.076 |
| LR: activity | 0.074 | 0.229 |
| LR: + structure | 0.130 | 0.299 |
| LR: + structure + patterns | 0.131 | 0.307 |

Structure adds 0.055 AUPRC (95% interval 0.051 to 0.060). Patterns add 0.0009
(interval -0.00003 to 0.0019, which includes zero), and the same holds on title-only
and body-only links. `src/hostile_network.py` draws Figure 2;
`src/make_final_figures.py` draws Figures 4 and 6 from the saved CSV and JSON results.

## Temporal patterns: timestamp-shuffle baseline

```powershell
python src/time_shuffle.py data/processed/edges.csv --csv figures/time_shuffle.csv --trials 100 --seed 0
```

Each trial permutes timestamps across negative events while preserving directed
pairs, their multiplicities, and the complete timestamp distribution. The CSV
compares observed pair counts and distinct follow-up counts with the null mean,
sample standard deviation, and z-score for each pattern and window. A blank
z-score indicates zero variation across trials. For a quick check, pass
`--trials 2 --deltas 1`.

## Sign-shuffle baseline

```powershell
python src/sign_shuffle.py data/processed/edges.csv --csv figures/sign_shuffle.csv --trials 100 --seed 0
```

The input must be the cleaned CSV containing both signs. Each trial assigns the
original number of negative signs uniformly across all event positions, retaining
the full network's directed endpoints, timestamps, and event multiplicities.
Negative degree and the negative timestamp distribution may change. Sampling
positions without replacement implements the same null distribution as permuting
binary signs. The output schema and undefined-z-score policy match the timestamp
baseline. Both commands accept explicit trial counts, windows, and seeds.

The CSVs in `figures/` contain 100-trial results for seed 0 and all three windows.
All observed counts match `data/processed/patterns.csv`. One-day repeated pairs
fall below the timestamp null (z = -22.78), while three- and seven-day repeated
pairs exceed it (z = 5.84 and 28.22). Seven-day reciprocal pairs have z = 13.76
under the timestamp null and 2.65 under the sign null. Under the sign null, outward,
converging, chain and repeated follow-ups exceed the null mean in every window.
Z-scores describe deviation from the sampled null distributions and do not by
themselves supply tail probabilities.

## Acknowledgment

Generative AI assisted with the initial code, tests, and documentation.
Team member(s) reviewed and approved the AI-generated code. The project team
remains responsible for the correctness of submitted code, analyses, and conclusions.
