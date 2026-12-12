# VerbatimRAG with online clustering

[View the project results site](https://czotterbenedek.github.io/verbatim-rag-onlineclustering/)

## Project results site

The report results are published as an MkDocs site. Preview it locally with:

```bash
python -m pip install -r docs/requirements.txt
python -m mkdocs serve
```

The GitHub Actions workflow in `.github/workflows/pages.yml` builds and deploys
the site on pushes to `main` (or through manual workflow dispatch). In the
repository settings, set **Pages → Build and deployment → Source** to **GitHub
Actions**.

## Environment Setup

Create and activate the conda environment:

```bash
conda env create -f environment.yml
conda activate verbatim-rag-onlineclustering
```

For the notebook, start Ollama and use a local model like `llama3.2:3b`.
The full-chat experiment can also use Gemini. Copy `.env.example` to `.env`,
set `GEMINI_API_KEY`, and set `full_chat.provider` to `gemini` in
`configs/config.yaml`. The API key is read from the environment and is never
stored in the experiment configuration.

## Reproducible pipeline

Set `experiment_mode` at the top of `configs/config.yaml` to choose the
experiment protocol. The default `static` mode preserves the original
benchmark. Use `online_growth` for the staged growing-corpus experiment.
The `full_chat` protocol is opt-in and leaves the existing retrieval
experiments unchanged.

The experiment is split into independently runnable stages. All generated data is
stored under `data/`; evaluation output is stored under `results/`.

```bash
conda activate verbatim-rag-onlineclustering
python scripts/prepare_data.py --config configs/config.yaml
python scripts/create_embeddings.py --config configs/config.yaml
python scripts/run_evaluation.py --config configs/config.yaml

# or provide a readable experiment name
python scripts/run_evaluation.py --config configs/config.yaml --name k100_validation

# run the protocol selected by experiment_mode
python scripts/run_experiment.py --config configs/config.yaml
```

To benchmark the complete retrieval-plus-generation path, start Ollama with
the configured model (the default is `llama3.2:3b`) and run:

```bash
ollama serve
ollama pull llama3.2:3b
python scripts/run_experiment.py --config configs/config.yaml \
  --mode full_chat --name full_chat
```

`full_chat` evaluates the configured baseline, random, offline-K-Means, and
online-K-Means systems, then sends each system's retrieved context to the
configured Ollama or Gemini generator. Set `full_chat.provider` to `ollama` or
`gemini`; Ollama uses `full_chat.model` and `full_chat.endpoint`, while Gemini
uses `full_chat.gemini_model`, `full_chat.gemini_endpoint`, and the environment
variable named by `full_chat.api_key_env`.
It evaluates 100 unique questions by default because generation dominates the
runtime; use `--max-questions N` to change that scope, or set
`full_chat.max_questions` in the config. Each experiment directory contains
`chat_predictions.jsonl` and `chat_metrics.json` per system. The metrics
report generation latency, full pipeline latency, retrieval latency, and
speed-up against the baseline. Since the same generator is used for every
system, the full-pipeline speed-up shows whether retrieval clustering matters
after generation overhead is included. The experiment also writes
`plots/full_pipeline_latency_by_system.png`, a stacked bar chart of average
retrieval and generation latency with the measured average full-pipeline time
annotated for each system.

For `experiment_mode: online_growth`, prepare data and embeddings once, then
run the growth protocol with the same command:

```bash
python scripts/prepare_data.py --config configs/config.yaml
python scripts/create_embeddings.py --config configs/config.yaml
python scripts/run_experiment.py --config configs/config.yaml --name online_growth
```

To compare Online K-Means new-cluster and merge thresholds without running the
baseline or offline-K-Means systems, use the dedicated grid-search runner:

```bash
python scripts/grid_search_online_merge.py \
  --config configs/config.yaml \
  --new-cluster-thresholds 0.05,0.10,0.20 \
  --merge-thresholds 0.01,0.02,0.05,0.10 \
  --output experiments/online_threshold_grid
```

The script rebuilds a fresh Online K-Means index for every pair of thresholds
and evaluates it at every configured growth stage. Dynamic cluster creation is
enabled for these runs, regardless of the value of
`clustering.dynamic_creation` in the main configuration; `max_clusters` still
limits the number of clusters. It prints and saves Hit@1,
Hit@5, Hit@10, routing recall, candidate fraction, retrieval latency, total
evaluation latency, and Online K-Means update time in `grid_results.csv` and
`grid_results.json`. It also creates a `plots/` directory with stage-by-stage
plots for Hit@10, routing recall, retrieval latency, update time, and cluster
count, plus a final-stage comparison of those metrics for every threshold pair.
Thresholds use cosine-distance semantics: larger `new_cluster_threshold`
values create fewer new clusters, while larger `merge_threshold` values merge
more nearby clusters. Splitting must remain disabled for this search.

To select the K-Means cluster count, run the separate elbow search:

```bash
python scripts/grid_search_k.py \
  --config configs/config.yaml \
  --k-values 10,25,50,75,100,150,200,300
```

The script fits each requested `k`, writes `elbow_results.csv` and
`elbow_results.json`, and creates `plots/elbow_plot.png`. By default, results
are written to a timestamped directory under `experiments/`. Choose the value
of `k` at the
visible bend in the objective curve, then update `clustering.n_clusters` in
`configs/config.yaml`. The default sweep uses offline K-Means; use
`--algorithm online_kmeans` to inspect the online implementation instead.

The growth runner reveals the precomputed corpus at the configured checkpoints
(`online_growth.stages`), updates Online K-Means with only newly visible
embeddings, refreshes assignments for the visible corpus, and evaluates only
questions whose gold paper is currently available. At each checkpoint it
compares full-corpus baseline retrieval, an offline K-Means refit trained from
scratch on the visible corpus, and cumulative Online K-Means. Update timings,
including offline refit time, are written to `updates.jsonl`; stage predictions
and metrics are written under `stages/`.

Growth runs also write a `plots/` directory containing longitudinal charts for:

- Hit@10 versus visible corpus size
- candidate fraction versus visible corpus size
- retrieval latency versus visible corpus size
- routing recall versus visible corpus size
- retrieval speed-up versus the baseline
- Online K-Means update time versus offline refit time
- Online K-Means update throughput
- centroid drift after updates
- evaluated question coverage

## End-to-end pipeline

The following diagram shows how source data becomes evaluated retrieval results.
The baseline, random, offline K-Means, and online K-Means systems all share the
same final Verbatim-RAG scoring path; clustering only changes how candidate
chunks are selected before retrieval.

```mermaid
flowchart TD
	PREP["Data preparation: load corpus, questions, chunks, and embeddings"]
	STRATEGIES{"Retrieval strategies"}
	BASELINE["Full-corpus baseline"]
	RANDOM["Random candidate selection"]
	OFFLINE["Offline K-Means"]
	ONLINE["Online K-Means"]
	RETRIEVAL["Retrieve with Verbatim-RAG using selected candidates"]
	EVALUATION["Evaluation: compare results with gold evidence"]
	OUTPUT["Quality, recall, candidate reduction, latency, overlap, and speed-up"]

	PREP --> STRATEGIES
	STRATEGIES --> BASELINE
	STRATEGIES --> RANDOM
	STRATEGIES --> OFFLINE
	STRATEGIES --> ONLINE
	BASELINE --> RETRIEVAL
	RANDOM --> RETRIEVAL
	OFFLINE --> RETRIEVAL
	ONLINE --> RETRIEVAL
	RETRIEVAL --> EVALUATION --> OUTPUT
```

The online-growth experiment repeats evaluation as the visible corpus expands:

```mermaid
flowchart TD
	PREPARE["Prepare corpus and create all embeddings"]
	STAGE["Reveal next corpus stage"]
	UPDATE["Update Online K-Means with new embeddings"]
	REFIT["Refit offline K-Means for comparison"]
	EVALUATE["Evaluate baseline, offline, and online retrieval"]
	OUTPUT["Save metrics, update timings, and plots"]

	PREPARE --> STAGE --> UPDATE
	STAGE --> REFIT
	UPDATE --> EVALUATE
	REFIT --> EVALUATE
	EVALUATE --> OUTPUT
	OUTPUT --> STAGE
```

The full-chat experiment extends the same retrieval comparison with answer
generation. It uses the same Ollama model for every system so the
full-pipeline latency comparison includes generation cost while measuring the
effect of candidate selection:

```mermaid
flowchart TD
    PREPARE["Reuse prepared chunks, embeddings, and evaluation questions"]
    SCOPE["Select up to configured question limit"]
    STRATEGIES{"Retrieval strategies"}
    BASELINE["Full-corpus baseline"]
    RANDOM["Random candidate selection"]
    OFFLINE["Offline K-Means"]
    ONLINE["Online K-Means"]
    RETRIEVAL["Verbatim-RAG retrieval"]
    CONTEXT["Build context from retrieved chunks"]
    GENERATION["Generate answer with local Ollama model"]
    MEASURE["Measure retrieval, generation, and full-pipeline latency"]
    OUTPUT["Save chat predictions and chat metrics per system"]

    PREPARE --> SCOPE --> STRATEGIES
    STRATEGIES --> BASELINE
    STRATEGIES --> RANDOM
    STRATEGIES --> OFFLINE
    STRATEGIES --> ONLINE
    BASELINE --> RETRIEVAL
    RANDOM --> RETRIEVAL
    OFFLINE --> RETRIEVAL
    ONLINE --> RETRIEVAL
    RETRIEVAL --> CONTEXT --> GENERATION --> MEASURE --> OUTPUT
```

`prepare_data.py` downloads the configured ACL corpus and evaluation split,
chunks documents, and writes `data/processed/chunks.jsonl` and
`data/processed/evaluation.jsonl`. `create_embeddings.py` writes chunk and
query vectors under `data/embeddings/`. The evaluation runner first executes
full-corpus retrieval through `verbatim_rag.VerbatimIndex`, then routes queries
through fixed Online K-Means before invoking the same Verbatim-RAG query path
with a candidate filter. Each evaluation writes predictions and metrics as JSON
under a new timestamped experiment directory.

The preparation step uses the ACL `anthology_id` field and the same
`MarkdownChunkerProvider(min_chunk_size=500, max_chunk_size=5000)` settings used
by ACL-Verbatim. For validation development runs,
`data.include_evaluation_papers: true` ensures the selected corpus contains the
validation gold papers. Do not enable this for the held-out `test` split; use
the full corpus or an independently selected corpus for the final test.

Whenever `chunks.jsonl` is regenerated, embeddings must be regenerated before
evaluation. The runner checks that the number of embedding rows equals the
number of prepared chunks and stops with an actionable error otherwise.

The experiment uses an in-memory `verbatim-rag` vector store so persisted
embeddings can be reused without a separate Milvus database. Verbatim-RAG is
responsible for final query scoring; Online K-Means only supplies candidate IDs.

Each evaluation creates a new directory under `experiments/`, named with the
configured name and a UTC timestamp:

```text
experiments/k100_validation_YYYYMMDDTHHMMSSZ/
	config.yaml
	metadata.json
	baseline/{predictions.jsonl,metrics.json}
	random/{predictions.jsonl,metrics.json}
	offline_kmeans/{predictions.jsonl,metrics.json}
	online_kmeans/{predictions.jsonl,metrics.json}
	plots/*.png
```

The system matrix is controlled by `experiment.systems` in
`configs/config.yaml`. Available systems are `baseline`, `random`,
`offline_kmeans`, and `online_kmeans`. Metrics include Hit@1/3/5/10, routing
recall, candidate fraction/reduction, baseline overlap, mean/median/p95 total
and retrieval latency, plus the separate embedding, routing, candidate
construction, and retrieval timings. The generated plots cover quality and
latency versus candidate fraction, routing recall versus clusters searched,
baseline preservation, candidate reduction, cluster count by system, and
Verbatim-RAG retrieval speed-up versus the full-corpus baseline. Speed-up is
reported as `baseline latency / system latency`; values above `1.0` are faster
than baseline. Metrics also include mean latency saved in milliseconds and
median/p95 speed-up.

## Plot interpretation

All charts compare the configured systems: `baseline`, `random`,
`offline_kmeans`, and `online_kmeans`.

| Plot | What it shows | How to interpret it |
|---|---|---|
| `quality_vs_candidate_fraction.png` | Gold Hit@10 versus searched-corpus fraction | Prefer high Hit@10 with a low candidate fraction. |
| `latency_vs_candidate_fraction.png` | Verbatim-RAG retrieval latency after candidate selection | Lower bars indicate faster final retrieval. |
| `routing_recall_vs_clusters_searched.png` | Fraction of gold chunks whose cluster was selected | Higher bars mean the router is less likely to discard relevant evidence. `baseline` and `random` are not applicable. |
| `baseline_overlap_vs_candidate_fraction.png` | Overlap with the full-corpus baseline results | Higher overlap means the routed system preserves more of the original Verbatim-RAG behavior. |
| `candidate_reduction_by_system.png` | Percentage of the corpus excluded before final retrieval | Higher bars mean greater search-space reduction, but this must be read together with Hit@10. |
| `cluster_count_by_system.png` | Configured number of clusters | This is an experiment setting, not a quality score. |
| `retrieval_speedup_by_system.png` | Final Verbatim-RAG speed-up relative to baseline | `1.0x` is equal to baseline; values above `1.0x` are faster. |

The strongest result is not the system with the highest reduction alone. The
research trade-off is the combination of high gold recall, high baseline
overlap, meaningful candidate reduction, and speed-up. `routing_recall` should
be checked before `gold_hit_at_10`: low routing recall means the cluster router
discarded the evidence, while high routing recall with lower Hit@10 points to a
downstream Verbatim-RAG retrieval issue.



