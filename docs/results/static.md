# Static corpus results

The static experiment compares four systems on the same prepared corpus and
evaluation questions. Clustered systems select candidate chunks first, then
use the same Verbatim-RAG retrieval procedure as the full-corpus baseline.

## Retrieval results

| System | Retrieval latency (ms) | Hit@10 | Retrieval speed-up | Routing recall | Baseline overlap@k | Full-pipeline latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 210.39 | **44.8%** | 1.00× | N/A | 100.0% | 25,434.8 |
| Offline K-Means | **9.23** | 33.8% | **23.65×** | 50.9% | 76.4% | 24,751.8 |
| Online K-Means | 54.23 | 37.2% | 5.31× | **66.6%** | **84.3%** | 24,066.4 |
| Random | 60.31 | 11.0% | 4.57× | N/A | 16.1% | **24,036.6** |

![Hit@10 by retrieval system](../assets/static-hit-at-10.png)

*Hit@10: whether the gold evidence is found among the ten retrieved chunks.*

![Retrieval speed-up by system](../assets/static-retrieval-speedup.png)

### What the retrieval results show

- The full-corpus baseline has the highest Hit@10 at 44.8%.
- Offline K-Means has the lowest retrieval latency (9.23 ms), a 23.65×
  speed-up, but lower Hit@10 (33.8%) and routing recall (50.9%).
- Online K-Means reaches 37.2% Hit@10 and 66.6% routing recall. It preserves
  84.3% of the baseline's results, the highest overlap of the routed methods.
- Random candidate selection is faster than the baseline but has the lowest
  Hit@10 (11.0%) and baseline overlap (16.1%). Semantic clustering is more
  effective than reducing the candidate set without semantic routing.

## Full retrieval-and-generation pipeline

The full-chat extension passes retrieved context to the same locally running
`llama3.2:3b` model for each system. The average full-pipeline times are close
because generation dominates the total latency.

| System | Full-pipeline latency (ms) |
|---|---:|
| Baseline | 25,434.8 |
| Offline K-Means | 24,751.8 |
| Online K-Means | 24,066.4 |
| Random | 24,036.6 |

![Average full-pipeline latency by system](../assets/full-pipeline-latency.png)

The retrieval-stage speed-ups therefore do not translate into equally large
end-to-end gains. Random selection has the lowest full-pipeline latency in
this run, but its retrieval quality is substantially worse. Choosing a strategy
based only on total latency would miss that quality trade-off.

## Interpretation

Offline K-Means is the fastest static retrieval option. Online K-Means is
slower at query time, but has better Hit@10, routing recall, and baseline
overlap than offline K-Means, and supports incremental updates. It therefore
offers the stronger overall compromise when the corpus may change. The
full-pipeline measurements also show that optimizing retrieval alone has
limited impact when model generation is the main bottleneck.
