# Method and references

## Dataset and preparation

The experiments use the ACL Anthology Markdown corpus and the canonical
validation split of ACL-Verbatim. Documents are split into Verbatim-RAG chunks
of 500–5,000 characters, with identifiers and paper metadata retained so
retrieved chunks can be compared with the gold evidence.

Chunk and question embeddings are generated with
`sentence-transformers/all-MiniLM-L6-v2`, normalized, and compared using cosine
similarity. The final corpus contains approximately 342,000 chunks. The same
prepared chunks, embeddings, and evaluation questions are reused across
retrieval strategies.

## Retrieval strategies

1. **Full-corpus baseline** — searches every visible chunk; serves as the
   quality and latency reference.
2. **Random candidate selection** — selects a subset without semantic routing.
3. **Offline K-Means** — clusters the available corpus in a batch, then routes
   a query to its nearest clusters.
4. **Online K-Means** — incrementally updates centroids as new embeddings
   arrive, then routes queries to selected clusters.

For all methods, the final Verbatim-RAG retrieval step ranks the available
candidate chunks by dense cosine similarity. In the static full-chat experiment
the retrieved context is also sent to the same local `llama3.2:3b` generator
for every method.

```mermaid
flowchart TD
    PREP["Prepare chunks, embeddings, and evaluation questions"]
    ROUTE{"Select candidate strategy"}
    BASE["Full-corpus baseline"]
    RANDOM["Random candidates"]
    OFFLINE["Offline K-Means"]
    ONLINE["Online K-Means"]
    RETRIEVE["Verbatim-RAG retrieval"]
    EVAL["Compare with gold evidence"]
    METRICS["Hit@10, routing recall, candidate fraction, overlap, and latency"]

    PREP --> ROUTE
    ROUTE --> BASE
    ROUTE --> RANDOM
    ROUTE --> OFFLINE
    ROUTE --> ONLINE
    BASE --> RETRIEVE
    RANDOM --> RETRIEVE
    OFFLINE --> RETRIEVE
    ONLINE --> RETRIEVE
    RETRIEVE --> EVAL --> METRICS
```

In the growing-corpus protocol, the baseline searches all visible chunks at
each stage. Offline K-Means is refitted on all visible embeddings, while Online
K-Means receives only the newly revealed embeddings.

```mermaid
flowchart TD
    PREP["Prepare corpus and embeddings"]
    STAGE["Reveal next corpus stage"]
    UPDATE["Update Online K-Means with new embeddings"]
    REFIT["Refit offline K-Means on visible corpus"]
    EVALUATE["Evaluate baseline, offline, and online retrieval"]
    SAVE["Save metrics and update timings"]

    PREP --> STAGE
    STAGE --> UPDATE
    STAGE --> REFIT
    UPDATE --> EVALUATE
    REFIT --> EVALUATE
    EVALUATE --> SAVE --> STAGE
```

## Metrics

| Metric | Meaning |
|---|---|
| Hit@10 | Whether gold evidence appears among the ten retrieved chunks. |
| Retrieval latency | Time to retrieve the result after candidate selection. |
| Retrieval speed-up | Baseline retrieval latency divided by the method's retrieval latency. |
| Routing recall | Whether the cluster containing the relevant evidence was selected. |
| Baseline overlap@k | Proportion of retrieved results shared with the full-corpus baseline. |
| Candidate fraction | Share of the full corpus examined by a routed system. |
| Full-pipeline latency | Retrieval plus answer-generation time in the full-chat experiment. |
| Indexing/update time | Time spent updating Online K-Means or refitting offline K-Means. |

## References

1. G. Recski, S. Tóth, N. Verdha, I. Boros, and Á. Kovács, “ACL-Verbatim:
   Hallucination-Free Question Answering for Research,” *Proceedings of the
   4th Workshop on Artificial Intelligence for Scientific Publications*,
   2026, pp. 23–33. [ACL Anthology](https://aclanthology.org/2026.wasp-1.4/).
2. G. Recski, “ACL-Verbatim: Hallucination-Free Question Answering for NLP
   Researchers,” KRLabs, June 11, 2026.
   [Article](https://krlabs.eu/research/blog/acl-verbatim-blogpost/).
3. P. Lewis et al., “Retrieval-Augmented Generation for Knowledge-Intensive
   NLP Tasks,” *NeurIPS*, vol. 33, 2020.
   [arXiv:2005.11401](https://arxiv.org/abs/2005.11401).
4. N. Reimers and I. Gurevych, “Sentence-BERT: Sentence Embeddings using
   Siamese BERT-Networks,” *EMNLP*, 2019.
   [arXiv:1908.10084](https://arxiv.org/abs/1908.10084).
5. B. Warner et al., “Smarter, Better, Faster, Longer: A Modern Bidirectional
   Encoder for Fast, Memory Efficient, and Long Context Finetuning and
   Inference,” 2024. [arXiv:2412.13663](https://arxiv.org/abs/2412.13663).
6. Sentence Transformers, “all-MiniLM-L6-v2.”
   [Hugging Face model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
7. Meta AI, “Llama 3.2 3B.”
   [Hugging Face model card](https://huggingface.co/meta-llama/Llama-3.2-3B).
8. KRLabsOrg, “ACL Anthology Markdown Corpus.”
   [Hugging Face dataset](https://huggingface.co/datasets/KRLabsOrg/acl-anthology-md).
