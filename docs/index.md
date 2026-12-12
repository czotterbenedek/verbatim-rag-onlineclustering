# Online clustering for Verbatim-RAG

**Project Laboratory Report · Budapest University of Technology and Economics · 2026/2027**

This project evaluates whether Online K-Means can make Verbatim-RAG retrieval
more efficient while retaining relevant evidence as a document collection
grows. The experiments compare full-corpus retrieval with random selection,
offline K-Means, and incremental Online K-Means.

## Results at a glance

| Finding | Result |
|---|---:|
| Static retrieval speed-up with Online K-Means | **5.31×** |
| Static Hit@10 with Online K-Means | **37.2%** (baseline: 44.8%) |
| Online routing recall in the static experiment | **66.6%** |
| Corpus size at the final growth stage | **342,000 chunks** |
| Cumulative online indexing time at the final stage | **3.54 s** |
| Cumulative offline refitting time at the final stage | **1,751.45 s** |

> **Main takeaway:** Online K-Means is a practical compromise for a changing
> corpus. It is not the top scorer on every static metric, but it routes more
> reliably than offline K-Means and avoids the cost of repeatedly reclustering
> all previously indexed chunks. In full-pipeline tests, language-model
> generation dominates response time, limiting the end-to-end benefit of faster
> retrieval.

## Explore the experiments

- [Static corpus results](results/static.md) — retrieval quality, latency,
  routing, baseline overlap, and full-pipeline generation latency.
- [Growing corpus results](results/growing-corpus.md) — five corpus stages,
  retrieval performance, routing recall, and cumulative index-update cost.
- [Method and references](method.md) — dataset, retrieval strategies, metrics,
  experiment flow, and the sources cited in the report.

The figures and tables on this site reproduce the results reported in the
project report. The plots are included in the repository so the published site
does not depend on ignored experiment output directories.
