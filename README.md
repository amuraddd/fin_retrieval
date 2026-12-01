# fin_retrieval

Repo for work related to RAG implementations on FinanceBench and FinDER

# setup

Start with the contextual RAG set up described in this paper: /Users/makhan/Desktop/projects/research_projects/fin_retrieval/papers/Rethinking_Retrieval_A_Hybrid_Contextual_Pipeline_for_Open-Domain_QA_with_LLMs.pdf

## FinanceBench

Run from the repository root with uv, Python 3.12 or newer, and curl:

```sh
uv run python -m fin_retrieval.financebench
```

The command downloads the 150 public FinanceBench evaluation questions and the
84 source PDFs referenced by those questions. It reuses verified files on
subsequent runs. Add `--questions-only` to fetch just the annotations or
`--data-dir PATH` to choose a different download location.

- `data/financebench/financebench_merged.jsonl` stores questions, gold answers,
  evidence, and document metadata from the [Hugging Face release](https://huggingface.co/datasets/PatronusAI/financebench).
- `data/financebench/pdfs/<doc_name>.pdf` stores the corresponding filings from
  the [publisher's PDF collection](https://github.com/patronus-ai/financebench/tree/main/pdfs).

Use `fin_retrieval.financebench.load_questions()` to read the annotations.
The Hugging Face viewer calls its single split `train`. The project uses these
150 public examples for evaluation. Use the PDFs as retrieval input and reserve
the gold answers and evidence for scoring. Evidence page indices are zero-based.
The dataset card lists the annotations under CC BY-NC 4.0.

## FinDER

Download the annotations and 10-K corpus from the repository root:

```sh
uv run python -m fin_retrieval.finder
```

The command verifies both files against the SHA-256 hashes from the pinned
[kmsk99/FinDER release](https://huggingface.co/datasets/kmsk99/FinDER/tree/c235f64c61f62401a46de2e2b4fc24a480f32a27).
Use `--questions-only` for annotations alone or `--data-dir PATH` to set the
download location.

- `data/finder/data/train-00000-of-00001.parquet` contains the release's 5,703
  records. The single upstream split is named `train`.
- `data/finder/10-k.zip` contains the HTML filings under `10k/`. Read the
  filing entries directly with Python's `zipfile`.

To read the annotations as Python records with PyArrow:

```sh
uv run --with pyarrow python -c 'from fin_retrieval.finder import load_questions; print(len(load_questions()))'
```

The dataset card lists CC BY-NC 4.0 and requests attribution to the original
authors. [FinDER paper](https://arxiv.org/abs/2504.15800)

## Parse local filings

Run either utility with one or more source files. Each prints one JSON record
per page to standard output.

```sh
uv run python -m fin_retrieval.utils.financebench_parser data/financebench/pdfs/NETFLIX_2017_10K.pdf
uv run python -m fin_retrieval.utils.finder_parser data/finder/10k/META.html
```

If the FinDER corpus is still in `10-k.zip`, extract it under `data/finder`
first. Python callers can iterate over the same records with
`parse_financebench_pdf(path)` or `parse_finder_html(path)` from the respective
modules.

Each record contains `text`, `table`, `page_number`, `document_name`, and
`dataset_name`. Page numbers start at zero, and document names omit the file
extension. The `table` dictionary contains entries such as
`{"1": {"rows": [["Revenue", "2024"], ["Total", "123"]]}}` and is empty for
pages without detected tables. FinDER page numbers use the filing's explicit
HTML page breaks.

## Load parsed filings into PostgreSQL

With the `rag` schema available in the target database, run:

```sh
uv run python -m fin_retrieval.load_raw_filings --dbname dev
```

The command reads the local PDFs and extracted HTML corpus and loads
`rag.financebench_finder_raw` in one transaction. It updates rows with the
same dataset, document, and page number on subsequent runs. Use
`--data-dir` to point to another corpus and `--workers` to set parsing
parallelism. Connection options use standard libpq settings such as
`PGHOST`, `PGPORT`, `PGUSER`, and `PGDATABASE`.

## Local inference

Install the optional inference dependencies with `uv sync --extra inference`.
Models load offline from the Git-ignored `model_weights/` directory. If you
need to repopulate it, download the same snapshots from Hugging Face:

```sh
uv run --extra inference hf download opencerebral/Boris-2-Think --revision 4342d623a1c00fa62fbe86ced96cf384c2b4c876 --local-dir model_weights/Boris-2-Think
uv run --extra inference hf download AxiomicLabs/GPT-X3-150M --revision 541bdc160e37de749378df2cf7de4023c8991fad --local-dir model_weights/GPT-X3-150M
uv run --extra inference hf download google/embeddinggemma-300m --revision 57c266a740f537b4dc058e1b0cda161fd15afa75 --local-dir model_weights/embeddinggemma-300m
uv run --extra inference hf download Minibase/NER-Standard --revision a695c3e71331a95e6ba78c31a137681dc6247995 --local-dir model_weights/NER-Standard
```

For EmbeddingGemma, accept the terms on its Hugging Face model card and
authenticate the CLI with that account before downloading. The two
summarization checkpoints load their bundled model architecture code.

```python
from fin_retrieval.src.models import BORIS, EmbeddingGemma, QuestionSummarizer

question = "What was the company's revenue in fiscal 2024?"
chunks = ["Revenue in fiscal 2024 was $120 million."]

summary = QuestionSummarizer(BORIS).summarize(question, chunks)
embedder = EmbeddingGemma()
query_vectors = embedder.embed_queries(question)
chunk_vectors = embedder.embed_documents(chunks)
```

Pass `GPT_X3` to `QuestionSummarizer` to use the other checkpoint. Its inputs
and generation budget must fit within 2,048 tokens, as with Boris.

Run NER-Standard locally to get entity names grouped by type as JSON.

```sh
uv run --extra inference python -m fin_retrieval.utils.rag_utils.ner "Microsoft Corporation announced that Satya Nadella will visit London."
```

For repeated calls in Python, reuse a
`fin_retrieval.utils.rag_utils.ner.NamedEntityRecognizer` and call
`extract_entities(text)` on each chunk. The prompt and output token budget
must fit within 2,048 tokens.

## Build contextual chunk embeddings

After downloading EmbeddingGemma and GPT-X3 and loading the raw pages, run the
preprocessor in a database with pgvector installed in `public`:

```sh
uv run --extra inference python -m fin_retrieval.utils.rag_utils.chunking --dbname dev
```

The command writes one row per chunk to `rag.chunk_embeddings`. Each page is
split into 800-token chunks with 100-token overlap. EmbeddingGemma embeds the
chunk text alone. GPT-X3 and Boris each create one summary per filing, and the
model IDs and summaries are stored together in `small_contextual_summary`
as JSONB. Every chunk has a stable UUID in `embedding_chunk_id`.

Optional `--dataset-name` and `--document-name` filters support rebuilding
individual filings. Use `--resume` to skip filings with committed chunks.
The loader can create the updated table on a fresh run.

## Run contextual RAG

With the populated chunk index and local model weights, run the baseline with
Boris-2-Think and EmbeddingGemma.

```sh
uv run --extra inference python -m fin_retrieval.src.methods.contextual_rag \
  --dbname dev --dataset financebench --top-k 4 \
  "Why did PepsiCo raise its full-year guidance after the first quarter of 2023?"
```

The JSON output contains the answer, three expanded queries, and ranked chunks
with UUIDs, scores, and zero-based source pages. Omit `--dataset` to search
both corpora. In Python, reuse a `ContextualRAG` instance across questions
and call `run(question, k=4, dataset="financebench")`.

Contextual RAG also returns per-step timings and the same evaluation scores as
the graph methods. Use `--reference-answer` and set `OPENAI_API_KEY` for
GPT-4o answer correctness. Repeat `--evidence-page DOCUMENT PAGE` for
zero-based FinanceBench gold pages or `--reference-passage TEXT` for FinDER
gold passages. Use the default `--top-k 20` for both retrieval cutoffs. Scores
without the corresponding annotations are null.

## Build the filing graphs

Start a [Neo4j Community server](https://neo4j.com/docs/operations-manual/5/installation/requirements/),
install the inference extra, and set `NEO4J_PASSWORD` for your server account.
The commands default to `bolt://localhost:7687`, user `neo4j`, and database
`neo4j`. Set `NEO4J_URI`, `NEO4J_USER`, or `NEO4J_DATABASE` to override them.

```sh
uv run --extra inference python -m fin_retrieval.src.methods.graph_rag \
  --dbname dev --dataset financebench --document PEPSICO_2023_8K_dated-2023-05-05

uv run --extra inference python -m fin_retrieval.src.methods.knowledge_anchor_graph_rag \
  --dbname dev --dataset financebench --document PEPSICO_2023_8K_dated-2023-05-05
```

Both commands print one result per filing. Omit `--document` to build every
filing in the selected dataset. The knowledge-anchor graph stores a clamped
cosine similarity edge for every distinct pair of chunks in a filing, so its
edge count grows quadratically with filing size.

To build both graphs for every indexed filing with one NER pass per filing,
omit the dataset and document filters and run the shared builder.

```sh
uv run --extra inference python -m fin_retrieval.utils.rag_utils.graphing \
  --dbname dev --resume --continue-on-error
```

With a Metal-enabled llama.cpp installation, add `--gpu-layers -1` to
offload NER. Resume skips each graph whose root has the same chunk count
as the current index, including when its companion graph is pending. Omit
it to rebuild after changing chunk
contents or embeddings in place. With `--continue-on-error`, NER failures are
logged by filing and give the command a nonzero exit status after the run.
For separate CPU-only runs, pass `--gpu-layers 0 --cpu-threads 1` to each
method entry point and start them in separate processes.

To build both graphs with four concurrent filing workers, pass `--workers 4`.
On a Metal-enabled installation, add `--metal-workers 1` to assign one of
those workers to Metal and the other three to CPU.

```sh
uv run --extra inference python -m fin_retrieval.utils.rag_utils.graphing \
  --dbname dev --workers 4 --metal-workers 1 --cpu-threads 1 \
  --resume --continue-on-error
```

Query the saved anchor links as a table in Neo4j.

```cypher
MATCH (f:RAGFilingGraph {kind: 'knowledge_anchor'})-[:HAS_MEMBER]->(e:RAGEntity)
MATCH (e)-[:ANCHORS]->(c:RAGChunk)
RETURN f.dataset_name, f.document_name, e.label, e.name,
       c.id AS embedding_chunk_id, c.page_number, c.chunk_index
ORDER BY f.dataset_name, f.document_name, c.page_number, c.chunk_index, e.name
```

# Methods

1. Use contextual RAG as a baseline (query expansion and contextual retrieval)
2. Implement custom RAG approach combining graphs, contextual retrieval, and query expansion

- For graph construction extract entities from the PDFs and the relationships between the entities should be the reference to the context that links them. For example revenue and income statement are entities and the dollar amount of revenue is the relationship linking them.

# Experiments

1. Use vanilla contextual RAG as a baseline for comparison
2. Graph + Semantic RAG
3. Contextual + Graph + Semantic

# Metrics:

1. Recall @ K
2. Precision @ K
3. F1 @ K

## Run GraphRAG inference

Build the entity graph for the target filing and set the Neo4j connection
variables described above. With the PostgreSQL chunk index and local model
weights available, run a filing-scoped question.

```sh
uv run --extra inference python -m fin_retrieval.src.methods.graph_rag query \
  --dbname dev --dataset financebench --document PEPSICO_2023_8K_dated-2023-05-05 \
  "Why did PepsiCo raise its full-year guidance after the first quarter of 2023?"
```

The output includes the answer, original question, filing and dataset, ranked
chunks and graph entities, scores, and elapsed seconds per step. Set
`OPENAI_API_KEY` and pass `--reference-answer` to grade answer correctness with
GPT-4o. This sends the question, generated answer, and reference answer to
the OpenAI API. For retrieval scoring, repeat `--evidence-page` with zero-based
FinanceBench page indices or `--reference-passage` with FinDER gold passages.
Scores without annotations and unparseable judge verdicts are JSON null. For
both retrieval cutoffs, use the default `--top-k 20`.

In Python, reuse a `GraphRAG` instance across questions and call
`run(question, filing_name=..., dataset=...)`. Supply `evidence_pages` as
`(document_name, page_number)` pairs or `reference_passages` as strings.
Call `close()` when finished to release NER resources.

## Run vanilla RAG

```sh
uv run --extra inference python -m fin_retrieval.src.methods.vanilla_rag \
  --dbname dev --dataset financebench --document PEPSICO_2023_8K_dated-2023-05-05 \
  "Why did PepsiCo raise its full-year guidance after the first quarter of 2023?"
```

Vanilla RAG searches with the original question embedding over raw chunks.
It accepts the same annotation flags as contextual RAG. Both baselines
support `--document` for comparisons within the same filing as the graph
methods. All four CLI results include `answer`, `question`, `filing_name`,
`dataset`, `retrieved_chunks`, `retrieved_entities`, `metrics`, and `timings`.

## Run the benchmark matrix

With the datasets downloaded, chunk index populated, both filing graphs
built, and local model weights installed, set `NEO4J_PASSWORD` and
`OPENAI_API_KEY` in the environment.

```sh
uv run --extra inference python main.py --dbname dev
```

The default runs all four methods with Boris-2-Think and GPT-X3-150M on
both datasets, once with 10 chunks and once with 20 per configuration.
Each selected pipeline runs in its own process with one CPU compute thread
and processes one question at a time. Linux pins workers to separate logical
CPUs when enough are available. On macOS, the scheduler places the workers.
For graph pipelines targeting `localhost:7687` or `127.0.0.1:7687`, the driver
starts the existing Neo4j installation under `data/neo4j/runtime/` when the
Bolt port is down.
Use `--top-k 10` or `--top-k 20` to select a single chunk limit.
Use `--limit 1` for a one-question-per-dataset smoke run.
`--dataset`, `--pipeline`, and `--model` can select smaller subsets.
FinanceBench uses its annotated filing. FinDER has no filing IDs, so the
driver uses the filing of the top dense match to the original question for
every method and model. FinDER reference passages are used for evaluation.

Each successful result commits immediately to `rag.results`. On startup,
the driver reads saved results and launches workers only for pipelines
with pending question configurations. Use `--rerun` to replace saved results.
GPT-4o grades each generated answer against its reference via the OpenAI API.

Each method selects up to k ranked chunks without a minimum retrieval score.
Contextual RAG fuses its dense and BM25 rankings. Knowledge-anchor GraphRAG
ranks neighboring chunks using affinity weights. To recompute previously
saved rows under this retrieval policy, run `python -m main --rerun`.
