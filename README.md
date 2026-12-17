# MrLawful - a legal question-answering assistant for Tunisian law

Ask a question about Tunisian law in **French, Arabic, Tunisian Derja or Arabizi**
(`nejem nekhdem bla contrat?`). MrLawful finds the relevant articles in five official texts
and answers in simple words, **citing every claim** as `[code_travail, art. 14]`, or says
**"not found in the documents"** when the evidence is weak.

> **Disclaimer.** Information only, not legal advice. Always check the official text (JORT) or consult a lawyer.

The project shows four techniques end to end, each in a few small files:

| technique | where |
|---|---|
| **Advanced RAG**: overlapping chunks, hybrid BM25 + dense search with RRF, LLM query rewriting, cross-encoder reranking, cited answers | `src/ingest.py`, `src/retrieval.py`, `src/generate.py` |
| **LangGraph orchestration**: rewrite -> retrieve -> rerank -> grade -> generate -> check grounding, with loops | `src/graph.py` |
| **Evaluation** of retrieval (Hit@k, Recall@k, MRR) and generation (LLM judge + ROUGE-L) | `src/eval_retrieval.py`, `src/eval_generation.py`, [docs/EVALUATION.md](docs/EVALUATION.md) |
| **Fine-tuning** of the embedding model (no generative model is trained) | `training/`, `notebooks/`, [docs/ONLINE_RUN.md](docs/ONLINE_RUN.md) |

## Architecture

```mermaid
flowchart LR
    Q[question] --> RW[rewrite_query] --> RT[retrieve<br/>BM25 + e5, RRF] --> RR[rerank<br/>cross-encoder] --> GD{grade_documents}
    GD -- not relevant, max 2x --> RW
    GD -- still not relevant --> NF[give_up:<br/>not found]
    GD -- relevant --> GN[generate<br/>with citations] --> CG{check_grounding}
    CG -- not grounded, once --> GN
    CG -- not grounded twice --> NF
    CG -- grounded --> A[answer + citations + path]
```

Details and the graph generated from the code: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Data

`data/corpus/articles.jsonl`: 1,039 articles of five Tunisian legal texts, each in Arabic
(authentic) and French (informative translation): the 2014 and 2022 constitutions, the Code du
travail, the Code du statut personnel and the 2004-63 personal-data law. Sources and notes per
text are in `data/corpus/laws.json`; see [data/README.md](data/README.md) for licenses.
The documents are French + Arabic, so the embedder is the multilingual `intfloat/multilingual-e5-small`.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate                 # Linux/Mac: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only torch (smaller)
pip install -r requirements.txt
copy .env.example .env                 # then put your free LLM key in .env (Gemini by default)
```

| stage | command | where it runs |
|---|---|---|
| tests | `pytest` | local CPU, seconds, no key |
| ingest | `python -m src.ingest --limit 100` (sample) / `python -m src.ingest` (all, ~5 min CPU) | local |
| ingest with the fine-tuned model | `python -m src.ingest --which finetuned` (downloads it from the HF Hub) | local |
| ask | `python -m src.ask "Combien de jours de congé payé par an ?"` | local + LLM API |
| build pairs | `python -m training.make_pairs` | local CPU (or in the notebook) |
| fine-tune + retrieval eval | `python -m training.run_online kaggle` | **Kaggle GPU** (Colab fallback) |
| gold set | `python -m src.build_gold` | LLM API, once |
| generation eval | `python -m src.eval_generation` | local + LLM API |
| graph diagram | `python -m src.graph` | local |

`python -m src.ask` prints the answer, the cited articles with their source URL, and the path
through the graph. Add `--verbose` to log every node's output. All settings, including the
on/off switch of each technique and the LLM provider (`gemini`, `groq`, `openrouter`,
`huggingface`), are in [config.yaml](config.yaml).

## Web app (for everyone)

Double-click **`start_mrlawful.bat`** (Windows), or run `python -m app.server`, then open
http://localhost:7860. The page is in French with an English switch:

- **Poser une question / Ask**: type a question in French, Arabic, Derja or Arabizi. The answer shows
  clickable cited articles (official Arabic text + French translation, with source links) and, in plain
  words, the steps MrLawful took (the LangGraph path). The example questions are already cached, so a
  demo works without using any API quota.
- **Comment ça marche / How it works**: the pipeline explained for non-technical readers.
- **Résultats / Results**: the evaluation in plain words, with all the numbers for technical readers.
- **À propos / About**: the laws covered, the team, links and the PDF report.

It needs the indexes in `data/index/` (from the Kaggle run or `python -m src.ingest`) and a free LLM key in
`.env` for new questions. Handy demo links: `http://localhost:7860/?q=your+question` asks on load,
`/#results` opens a tab, `?lang=en` switches the language.

## Why each component exists

- **Chunking with overlap**: most articles are short and stay whole; long ones are cut in 200-word
  windows sharing 40 words, so no sentence is lost at a border. Every chunk keeps its law and article number for citations.
- **BM25**: exact legal words and numbers ("article 14", "préavis").
- **Dense embeddings (e5)**: meaning, paraphrases, and French <-> Arabic matches.
- **Reciprocal Rank Fusion**: merges the two rankings by rank only, no score calibration needed.
- **Query rewriting**: citizens write Derja/Arabizi; the LLM adds the formal French and Arabic legal terms.
- **Cross-encoder reranking**: reads question + article together; more precise, used on 20 candidates only.
- **Document grading**: if even the best article is a poor match, rewrite and search again instead of answering from noise.
- **Grounding check**: citations must point to retrieved articles and an LLM checks that the claims are supported; otherwise regenerate once, then refuse.
- **Fine-tuned embedder**: teaches e5 how citizens phrase questions about these laws (incl. Derja), trained on synthetic question -> article pairs.
- **One LLM wrapper** (`src/llm.py`): any free OpenAI-compatible provider, with pacing, retries and a disk cache.

## Results

Retrieval on 60 hand-written test questions (21 French, 8 Arabic, 31 Derja/Arabizi), article level:

| setup | Hit@1 | Hit@5 | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|
| BM25 only | 0.183 | 0.300 | 0.378 | 0.246 |
| dense, base e5 | 0.300 | 0.550 | 0.536 | 0.410 |
| dense, fine-tuned e5 | 0.383 | 0.583 | 0.619 | 0.481 |
| hybrid + rerank, base | 0.333 | 0.533 | 0.544 | 0.421 |
| hybrid + fine-tuned + rerank | 0.367 | 0.600 | 0.619 | 0.471 |
| **+ LLM query rewrite (full pipeline)** | 0.367 | **0.817** | **0.869** | **0.566** |

Generation, 66 questions, LLM judge (1-5) + computed metrics:

| system | correctness | faithfulness | citation_ok | cites gold article | abstains when not in corpus |
|---|---:|---:|---:|---:|---:|
| LLM alone (no RAG) | 2.97 | n/a | 0.17 | 0% | 0/6 |
| RAG, base embedder | 3.20 | 5.00 | 0.97 | 53% | 6/6 |
| RAG, fine-tuned embedder | **3.37** | 5.00 | **1.00** | **57%** | 6/6 |

When RAG answers, it is right (correctness 4.9/5); its weakness is refusing too many Derja questions.

Fine-tuned model: [Achrefbouka/mrlawful-e5-small-legal](https://huggingface.co/Achrefbouka/mrlawful-e5-small-legal)
(trained in 1.2 min on a Kaggle T4). Full tables, per-language results and honest caveats:
[docs/EVALUATION.md](docs/EVALUATION.md).

## Project layout

```
config.yaml            all settings          src/ingest.py         load, clean, chunk, embed, index
data/corpus/           the law articles      src/retrieval.py      BM25, dense, RRF, rerank
data/eval/             gold questions        src/generate.py       prompts, citations, grounding
data/finetune/         synthetic questions   src/graph.py          LangGraph workflow
data/llm_cache.json    cached LLM answers    src/llm.py            the free-API wrapper
results/               metrics, loss curve   src/ask.py            CLI
training/              pairs, fine-tuning,   src/eval_*.py         evaluations
                       Kaggle automation     notebooks/            Kaggle + Colab notebooks
```

Previous version of the project (FastAPI + React app, MCP server, PDF parsing, Arabizi
transliterator): git tag [`v1-original`](../../tree/v1-original).

## Authors

- [Mohamed Seddik Yazidi](https://github.com/MohamedSeddikYazidi)
- [Achref Bouka](https://github.com/achrefbooka)
- [Siwar Zalfeni](https://github.com/SiwarZalfeni01)
