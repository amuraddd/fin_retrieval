# Architecture

## FinanceBench benchmark inputs

The setup module pins the upstream Hugging Face JSONL and the publisher's PDF
repository to specific revisions. It preserves the upstream question IDs,
annotations, and document metadata. The local corpus contains the union of the
documents named by the questions and their evidence records, with one PDF per
`doc_name`. This fixes the corpus scope at the 84 documents referenced by the
public evaluation set.

Page-level retrieval evaluation can join ranked results to the gold evidence on
`(doc_name, evidence_page_num)`, using the zero-based physical PDF page index.
Use document text extracted from the PDFs to build indexes and graphs. Keep
annotated evidence and reference answers in the evaluation data.

## FinDER benchmark inputs

The setup command stores the original Parquet annotations and ZIP of HTML 10-K
filings from a pinned Hugging Face release. It checks the release checksums
before promoting new files or reusing cached files. Both benchmark commands use
the same download helper, which validates each staged file before moving it into
place.

FinDER preserves the upstream `_id`, `text`, `references`, and `answer` fields
along with the category and reasoning metadata. Build the retrieval index from
the HTML filings in the archive's `10k/` directory. The `references` field
contains gold evidence text, so retrieval scoring will need to align those
passages with the indexed text.

## Page parsing

Both utilities yield one JSON-serializable record per page, with zero-based
`page_number` and the file stem as `document_name`. The `table` dictionary
uses one-based string keys in page order. Each table has a `rows` matrix of
cell text. A page without detected tables has an empty dictionary.

FinanceBench uses PyMuPDF on physical PDF pages. It detects tables from drawn
lines and uses aligned text with repeated numeric columns for unruled tables.
The parser excludes words inside accepted table regions from page text. PDF
table detection is heuristic, and the parser reads the embedded text layer.

FinDER reads the HTML document body and uses explicit inline CSS page breaks
as page boundaries. Empty sections between breaks are skipped. Filings without
page breaks produce a single record. The parser skips hidden inline XBRL and
non-content markup, keeps visible inline XBRL text, and extracts data tables
from the HTML structure. HTML table dictionaries preserve captions and span
attributes when present.

## Raw filing storage

The corpus loader parses one document per worker task and writes page records
to PostgreSQL using a single transaction. The target is
`rag.financebench_finder_raw`. The primary key is
`(dataset_name, document_name, page_number)`. Page text uses PostgreSQL
`text` and the table dictionary uses `jsonb` in the column named `"table"`.
Reruns update matching pages. Failed imports roll back the writes, including
table creation if the table is new. Connection defaults come from libpq.

## Local model inference

`QuestionSummarizer` reuses a loaded causal model across calls. Boris-2-Think
uses its chat template and strips its generated reasoning markup. GPT-X3-150M
uses a continuation prompt ending in a summary label. Both use greedy decoding
and enforce the documented 2,048-token context budget, including generated
tokens. Callers can shorten the supplied chunks or adjust the output budget.

`EmbeddingGemma` uses the checkpoint's Sentence Transformers query and
document prompts and returns L2-normalized 768-dimensional vectors. Inference
loads local snapshots from `model_weights/` with optional dependencies under
the `inference` extra.

`NamedEntityRecognizer` loads the pinned Minibase/NER-Standard GGUF from
`model_weights/NER-Standard/` with llama-cpp-python. It reuses the model
across sequential calls and uses the publisher's benchmark prompt with
greedy decoding. The result maps `PER`, `ORG`, `LOC`, and `MISC` labels to
lists of names. The utility validates the JSON and checks that prompt tokens
plus the requested output budget fit the model's 2,048-token context.

## Contextual chunk index

The offline preprocessor reads raw pages in filing order and uses LangChain
token windows within each page, with a size of 800 and overlap of 100 measured
by the GPT-X3 tokenizer. It considers chunks throughout each filing and
selects representative excerpts within the models' context limits. GPT-X3
and Boris each generate one filing summary. If a generation is short, the
utility supplements it with source text.

`rag.chunk_embeddings` stores one row per chunk. The normalized
768-dimensional pgvector vector is computed from the chunk text alone.
`small_contextual_summary` is a JSONB object keyed by the two model IDs.
All chunks from a filing share that object, and reruns reuse existing
summaries. `embedding_chunk_id` is a deterministic UUID derived from the
dataset, filing, page, and chunk index. Each filing is replaced atomically.

Parallel workers can select disjoint filing sets using a stable PostgreSQL
hash of dataset and document names. Use the same shard count for each worker
and a distinct zero-based shard index.

## Contextual RAG at query time

Boris-2-Think proposes three reformulations. When its output supplies fewer
distinct numbered queries, filing-specific qualifiers fill the remaining slots.
The baseline searches with the original question and all three expansions.
EmbeddingGemma encodes them in one batch. Within a read-only PostgreSQL
snapshot, cosine search uses the existing raw chunk vectors, while BM25
scores chunk text, filing names, and the chosen model's stored filing summaries.
BM25 streams the scoped corpus once per question and retains postings only
for terms in the four queries.

For each query, each dense or BM25 rank contributes `1 / (60 + rank)` to
the chunk UUID. Summing those contributions across the queries produces a
deduplicated top-k ranking with UUID tie-breaking. Generation receives the
original question and numbered source excerpts, with the highest-ranked
excerpts closest to the question. Excerpts are shortened to fit the
generation model's context, and the lowest-ranked sources are dropped from
the prompt if even their minimum excerpts cannot fit.

## Filing graphs

Both builders read indexed chunk text from PostgreSQL and reuse one
NER-Standard instance per run. NER retries malformed or incomplete output
with a JSON grammar. The graph builder splits long chunks on whitespace
when a retry still fails, keeping the original chunk UUID for every mention.
An unrecoverable extraction error reports the chunk UUID before the filing
is written. Entity identity combines the NER label with the Unicode-normalized,
case-folded name and collapsed whitespace. Each graph is scoped by dataset
and filing.

The entity graph has one directed storage edge per unordered pair of
entities found in the same chunk. Each `CO_OCCURS_WITH` edge carries the
source chunk UUID for evidence lookup. Co-occurrence is the relationship
heuristic. The knowledge-anchor graph stores one `ANCHORS` link per
entity–chunk pair and one `AFFINITY` edge per unordered pair of distinct
chunks. Its edge weight is the dot product of the L2-normalized embeddings,
clamped to `[0, 1]`. A zero embedding has zero affinity with every chunk.
Traverse these relationships without a direction for symmetric lookup.

Neo4j Community stores each filing and graph kind under a unique
`RAGFilingGraph` node. Each rebuild replaces that root's members in one
managed transaction, so the entity and anchor graphs can be rebuilt
independently. Chunk UUIDs identify the authoritative text, vectors, and
tables in PostgreSQL.

The combined builder shares one extraction pass and commits both graphs in
the same filing transaction. It records the source chunk count on each graph
root for resume checks. A resumed run preserves each graph whose root
matches the indexed chunk count and writes only the missing or changed graphs.

The parallel combined builder assigns each filing to one worker from a shared
queue of pending filings. CPU and Metal processes reuse their own NER model
across filings. A worker reads the filing, extracts entities once, and writes
the pending graphs in one Neo4j transaction. The next available worker takes the
next filing, so faster workers can process more of the corpus.

## GraphRAG at query time

NER-Standard extracts query entity names. BM25 ranks entity names from the
selected Neo4j filing graph. Each ranked entity carries its incident directed
co-occurrence triples and their PostgreSQL source chunk UUIDs. EmbeddingGemma
independently embeds the original question, and PostgreSQL ranks the same
filing's chunks by cosine similarity. The answer prompt includes ranked entity
names, dense excerpts and their tables, and graph links joined to dense
excerpts on source UUID. The prompt truncates excerpts and graph links and can
drop lower-ranked sources to fit the generation model's context. The result
retains the full retrieved rankings for evaluation.

Answer accuracy uses a binary correctness rubric. GPT-4o judges the candidate
against the question and gold answer in one OpenAI API call when a reference
answer is supplied. The rubric accepts equivalent wording and financial values, checks
required claims and units, and penalizes material contradictions. An
unparseable verdict yields a missing accuracy score. FinanceBench judges each chunk
by its filing and physical PDF page. FinDER aligns reference text to a chunk
or its page tables using a shared normalized contiguous token span of up to
12 tokens. This heuristic accommodates split passages and can match boilerplate.
At cutoffs 10 and 20, recall is a per-question hit indicator, precision divides
relevant chunks by the number returned up to the cutoff, and F1 is their
harmonic mean. Averaging the recall indicators yields the fraction of questions
with a hit. Step times are wall-clock seconds, with minimum, maximum and mean
available across runs through the shared metrics module.

## Knowledge-anchor GraphRAG at query time

Query NER and BM25 select entity nodes in the named filing's knowledge-anchor
graph. Each direct `ANCHORS` link contributes `1 / (60 + entity rank)` to
its chunk. The top anchored chunks expand through undirected `AFFINITY`
edges to their one-hop neighbors.
A neighbor receives the source anchor's support multiplied by edge weight.
The graph query retains the maximum score per chunk UUID, prefers direct
anchors on score ties, and limits the deduplicated ranking. PostgreSQL
supplies the corresponding text and tables. Query embedding and dense chunk
retrieval inside this pipeline are temporarily disabled.

The generator receives the original question and ranked excerpts. Evaluation
uses the shared metrics and serializes answer correctness as a binary integer
when scored. The existing build command and the `query` subcommand are available.

## Shared retrieval evaluation

Contextual RAG, GraphRAG, and knowledge-anchor GraphRAG all use the same
answer correctness and retrieval evaluator in `metrics.py`. Contextual RAG
scores its final fused chunk ranking at 10 and 20 and records wall-clock
seconds for query expansion, retrieval, generation, and evaluation. When a
contextual search spans both corpora, chunks outside the annotated corpus
count as nonrelevant at their original ranks.

## Vanilla RAG baseline

Vanilla RAG embeds the original question once and ranks raw indexed chunks
by cosine similarity. The shared excerpt prompt uses the retrieved text and
tables. The result follows the graph pipelines' answer, question, scope,
evidence, metrics, and timing fields. Contextual RAG exposes the same fields
and keeps its existing expanded queries and legacy `chunks` field. Both
baselines accept an optional filing filter for matched-scope comparisons.

## Benchmark driver and results

The driver loads both pinned annotation releases and runs each selected
model and method over the questions at chunk limits of 10 and 20 by default.
The parent initializes the results schema and reads completed configurations
before starting Neo4j or spawning one single-threaded worker per pipeline
with pending work. Each worker owns its database connections and models
and handles one question at a time. Linux assigns workers distinct logical
CPUs when available.
For graph runs on the project-local Bolt endpoint, the parent starts the
existing Neo4j instance as needed and waits for the Bolt port before
spawning workers.

The benchmark uses the annotated FinanceBench filing and routes FinDER to
a filing with the original question embedding and top raw cosine match.
Each worker caches these routes across its models and chunk limits. Contextual RAG selects
the filing summary keyed by the generation checkpoint ID from
`rag.chunk_embeddings.small_contextual_summary` for lexical search and
answer generation.

The PostgreSQL result key comprises dataset, question ID, method, answer
model, judge model, and retrieval limits. A separate unique UUID identifies
each pipeline execution. Recomputing a result replaces its prior execution
UUID. Each successful run commits an
independent upsert with a database-generated timestamp. Ranked chunk IDs,
entities, expansions, metrics, and timings are JSONB. Individual failures
are logged and can be retried by resuming the same matrix.

## Retrieval ranking

The benchmark and standalone query CLIs use top-k ranking without a minimum
retrieval score. PostgreSQL computes
`1 - cosine_distance` and clamps it to `[0, 1]`, matching the knowledge-anchor
affinity normalization. Undefined cosine scores are treated as zero.
Contextual RAG fuses each query's top-k dense and BM25 rankings.
FinDER filing assignment uses the single top dense match.

The GPT-4o judge augments Python's default TLS trust store with certifi's
CA bundle before making HTTPS requests.

