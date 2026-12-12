# Growing corpus results

This experiment reveals the corpus in five stages. At each stage, the baseline
searches all currently visible chunks, offline K-Means is refitted from
scratch, and Online K-Means is updated using newly revealed embeddings.

## Retrieval quality and latency

| Visible chunks | Baseline Hit@10 | Offline K-Means Hit@10 | Online K-Means Hit@10 | Baseline latency (ms) | Offline latency (ms) | Online latency (ms) | Offline routing recall | Online routing recall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 34,000 | **42.9%** | 42.9% | 35.7% | 20.01 | **1.02** | 5.89 | 57.1% | **71.4%** |
| 86,000 | **41.7%** | 29.2% | 25.0% | 38.49 | **3.47** | 14.60 | 50.0% | **66.7%** |
| 171,000 | **46.9%** | 34.7% | 38.8% | 107.90 | **5.70** | 23.85 | 49.0% | **65.3%** |
| 257,000 | **51.1%** | 40.0% | 43.3% | 153.46 | **7.00** | 41.32 | 48.9% | **67.8%** |
| 342,000 | **44.8%** | 33.4% | 36.2% | 188.63 | **9.30** | 55.38 | 50.4% | **65.0%** |

The baseline has the highest Hit@10 at each stage. Online K-Means remains
faster than the baseline at every stage and generally exceeds offline K-Means
in Hit@10 at larger corpus sizes. Its routing recall stays between 65.0% and
71.4%, above offline K-Means' approximately 49–57%.

## Cumulative clustering update cost

| Visible chunks | Online K-Means cumulative update (ms) | Offline K-Means cumulative refit (ms) |
|---:|---:|---:|
| 34,000 | 499.3 | 85,803.6 |
| 86,000 | 796.8 | 372,862.7 |
| 171,000 | 2,047.2 | 810,900.7 |
| 257,000 | 2,856.2 | 1,203,441.0 |
| 342,000 | 3,543.9 | 1,751,447.9 |

![Cumulative Online K-Means update and offline refit costs](../assets/growing-corpus-update-cost.png)

At the largest stage, cumulative Online K-Means indexing takes about **3.54
seconds**, compared with about **1,751 seconds** for repeatedly refitting
offline K-Means. Online updates process newly added embeddings instead of
rebuilding the clustering model from the full visible corpus at every stage.

## Interpretation

As the corpus expands, full-corpus retrieval becomes slower, reaching 188.63 ms
at 342,000 chunks. Online K-Means retrieval also takes longer as its index
grows, but is still faster at 55.38 ms at the final stage. Offline K-Means has
the shortest retrieval latency because it searches a small routed candidate
set, but this excludes the substantial repeated clustering cost needed to
maintain that index as the corpus grows.

The growth experiment highlights the main advantage of Online K-Means:
incremental indexing makes changing corpora much cheaper to maintain while
retaining stronger routing recall than offline K-Means.
