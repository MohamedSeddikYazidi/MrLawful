# Architecture

## Big picture

```mermaid
flowchart LR
    A[data/corpus/articles.jsonl<br/>1,039 articles x AR/FR] --> B[src/ingest.py<br/>clean + chunk 200w/40 overlap]
    B --> C[(FAISS index<br/>e5 embeddings)]
    B --> D[(BM25<br/>keywords)]
    Q[Question<br/>FR / AR / Derja / Arabizi] --> G[src/graph.py<br/>LangGraph]
    G <--> C
    G <--> D
    G <--> R[cross-encoder<br/>reranker]
    G <--> L[src/llm.py<br/>free hosted LLM]
    G --> ANS[Answer + citations<br/>+ graph path]
    subgraph online [Kaggle / Colab GPU]
      P[training/make_pairs.py] --> F[training/finetune_embedder.py] --> E[src/eval_retrieval.py]
    end
    F --> HF[(Hugging Face Hub<br/>fine-tuned e5)]
    HF --> C
```

## The LangGraph workflow

Generated from the compiled graph by `python -m src.graph`:

<!-- graph:start -->
```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	rewrite_query(rewrite_query)
	retrieve(retrieve)
	rerank(rerank)
	grade_documents(grade_documents)
	generate(generate)
	check_grounding(check_grounding)
	give_up(give_up)
	__end__([<p>__end__</p>]):::last
	__start__ --> rewrite_query;
	check_grounding -.-> __end__;
	check_grounding -.-> generate;
	check_grounding -.-> give_up;
	generate --> check_grounding;
	grade_documents -.-> generate;
	grade_documents -.-> give_up;
	grade_documents -.-> rewrite_query;
	rerank --> grade_documents;
	retrieve --> rerank;
	rewrite_query --> retrieve;
	give_up --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
<!-- graph:end -->

| node | what it does | why it exists |
|---|---|---|
| `rewrite_query` | LLM turns the question into formal French + Arabic legal terms | citizens write Derja / Arabizi, the law is written in formal Arabic and French |
| `retrieve` | BM25 top 30 + dense top 30, fused with Reciprocal Rank Fusion | keywords catch exact terms, embeddings catch paraphrases and the other language |
| `rerank` | cross-encoder re-scores the 20 best candidates, keeps 5 articles | reads question and article together: more precise than either retriever |
| `grade_documents` | is the best reranker score >= `relevance_threshold`? | do not answer from irrelevant articles; try other words instead (max 2 loops) |
| `generate` | LLM answers using only the 5 articles, citing each claim `[law, art. N]` | citations make every claim checkable |
| `check_grounding` | citations must be retrieved articles, then an LLM checks support | catches hallucinations; one retry with the reason, then "insufficient evidence" |
| `give_up` | fixed "not found in the documents" / "insufficient evidence" message | an honest refusal beats a confident wrong legal answer |

The state (`RAGState` in `src/graph.py`) is a typed dict; every node returns only the keys it
changes and appends its name to `path`. Run `python -m src.ask "..." --verbose` to see each node's output.
