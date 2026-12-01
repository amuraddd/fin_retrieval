# Progress

## 2026-11-26

- Added a FinanceBench setup command and annotation loader.
- Pinned the public Hugging Face release and the publisher's PDF revision.
- Documented benchmark setup, local paths, and page indexing in the README and
  architecture notes. Added the downloaded benchmark directory to Git ignores.
- Downloaded all 150 public questions and 84 referenced PDFs. Verified an offline
  rerun and confirmed that all 189 evidence annotations reference local PDFs.
- Added FinDER's setup command and optional PyArrow annotation loader. The setup
  pins and verifies the Parquet file and 10-K archive. Both benchmark commands
  now share the existing downloader.
- Documented FinDER's corpus format, annotation fields, and download paths in
  the README and architecture notes. Added the downloaded FinDER directory to
  Git ignores.
- Downloaded and verified 5,703 FinDER records with unique IDs and an archive
  containing 497 HTML filings. Both benchmark setup commands passed an offline
  rerun after the downloader refactor.

## 2026-11-27

- Implemented the FinanceBench PDF and FinDER HTML parsers in the existing
  utilities. Both expose page iterators and JSONL command-line output with
  separate text and tables.
- Added and locked PyMuPDF and lxml. Documented the parser commands, output
  schema, and pagination and table extraction methods.
- Verified JSONL records on two local FinanceBench PDFs and two FinDER filings
  (322 pages total). Checked page numbering, table and prose separation, hidden
  XBRL, HTML cell spans, and empty PDF pages with small fixtures.
- Added PostgreSQL connection, read, write, create, and filtered delete
  utilities using Psycopg. Added a parallel corpus loader for
  `rag.financebench_finder_raw` with transactional page upserts.
- Loaded and verified 74,028 rows in the local `dev` database. The table
  contains 12,013 pages from 84 FinanceBench PDFs and 62,015 pages from 497
  FinDER filings. Verified every source document, physical PDF page counts, and
  contiguous page numbers. Tested all five database helpers with a temporary
  PostgreSQL table.
- Added local summarization utilities for Boris-2-Think and GPT-X3-150M and
  separate query and document encoders for EmbeddingGemma. Added the optional
  inference dependencies and ignored the project-local `model_weights/`
  directory. Downloaded both summarization checkpoints. Hugging Face returned
  HTTP 403 for the gated EmbeddingGemma checkpoint.
- Verified offline generation and over-limit input handling with both downloaded
  checkpoints. Verified EmbeddingGemma's batch interface with a mocked encoder
  while gated model access is pending.
- Implemented LangChain token chunking, GPT-X3 contextual summaries, and
  EmbeddingGemma indexing in the chunk preprocessing utility. Created
  `rag.chunk_embeddings` in the local `dev` database. Verified chunk sizes,
  overlap, page table carry-through, vector dimensions, and reruns with mock
  inference and a rolled-back PostgreSQL transaction. Retried the gated
  EmbeddingGemma download, which still returned HTTP 403.
- Ran GPT-X3 contextual generation on a sample and verified the requested
  token range. The sample repeated some claims and omitted reported figures,
  so summary fidelity remains unverified at corpus scale.
- Downloaded the pinned EmbeddingGemma checkpoint into `model_weights/` using
  the project Hugging Face credential. Verified offline query and document
  inference with normalized 768-dimensional vectors.
- Fixed the GPT-X3 generation cache handoff for the installed Transformers
  release. Verified single-token decode steps after prompt processing. Added
  committed-filing progress logs and a resume option to the contextual chunk
  loader.
- Started the production chunk load in `dev`. Verified the first committed
  filing, PepsiCo's 2023-05-05 8-K, with five normalized 768-dimensional
  EmbeddingGemma vectors. Started the remaining corpus with `--resume`.
- Added deterministic filing shards to the chunk loader. Started three
  single-threaded shard workers alongside the original loader and scheduled
  its handoff to the fourth shard after the in-flight filing commits.
- Updated the index to store one row per chunk with a stable UUID and a JSONB
  map of filing-level summaries from GPT-X3 and Boris. Summary generation runs
  once per filing per model and reuses stored summaries on rebuilds.
  EmbeddingGemma receives the raw chunk text only.
- Verified the updated schema and loader with both real summarization models,
  EmbeddingGemma, and temporary PostgreSQL tables. Confirmed one summary call
  per model, summary and UUID reuse on rebuild, and stored vectors matching
  direct embeddings of the raw chunks.

## 2026-11-28

- Downloaded Minibase/NER-Standard at a pinned Hugging Face revision into
  `model_weights/NER-Standard/` and verified the model and configuration
  checksums. Added the offline NER utility and CLI, locked llama-cpp-python in
  the inference extra, and documented usage and output.
- Verified the CLI and repeated Python calls with the downloaded GGUF.
  Checked all four entity labels, text with no entities, blank input, context
  overflow, and the generation limit.
- Implemented contextual RAG with three query expansions, batched query
  embeddings, pgvector and BM25 retrieval, reciprocal rank fusion, and
  local answer generation. Added the Python interface and CLI.
- Verified BM25 on a small fixture and checked live retrieval ordering,
  UUID deduplication, dataset filtering, and empty results in PostgreSQL.
  The end-to-end PepsiCo example used fallback expansions and ranked the
  gold evidence page first. Boris returned an incorrect explanation despite
  retrieving the evidence.
- Implemented the entity co-occurrence and knowledge-anchor graph builders,
  their method entry points, and transactional persistence in Neo4j
  Community. Added typed anchor rows, within-filing dot-product weights, and
  a constrained JSON retry for NER output.
- Ran both builders with NER-Standard, the five PostgreSQL chunks from
  PepsiCo's 2023-05-05 8-K, and a temporary Neo4j Community 5.26 instance.
  Verified three co-occurrence edges with source UUIDs, five anchor links,
  all ten affinity weights, and independent graph replacement.
- Added a combined builder, chunk-count-based resume, and optional GPU
  offload and per-filing NER error reporting for the full-corpus build.
  Started a persistent local Neo4j Community instance under `data/neo4j/`.
- Verified both graph commits for the five-chunk PepsiCo filing with Metal
  offload, then started the unfiltered build as a macOS background job.
  PostgreSQL contained 400 filings and 72,119 chunks at the preflight check.
- Changed knowledge-anchor affinity weights to clamped cosine similarity.
  The builder normalizes embeddings and assigns zero affinity to zero vectors.
- Verified chunking completed successfully with 102,500 chunks across 581
  filings. Deleted the two previous graph roots and their members. Started
  the entity and knowledge-anchor builds as separate single-thread CPU jobs
  against the completed index.

## 2026-11-29

- Added parallel combined graph construction with a shared filing queue and
  configurable CPU and Metal worker counts. Verified that three CPU workers
  and one Metal worker built both graphs for four FinanceBench filings in an
  isolated Neo4j store, skipped them on resume, and shut down cleanly.
- Updated resume to preserve each completed graph independently. Stopped the
  two CPU-only jobs and resumed the persistent build with three CPU workers
  and one Metal worker. The resume plan preserved 61 existing graphs and
  queued 551 filings, including one with only its companion graph pending.

## 2026-11-30

- Implemented filing-scoped GraphRAG inference with query NER, Neo4j entity
  BM25, PostgreSQL cosine retrieval, source-linked evidence, and local answer
  generation. Added the query CLI while preserving the graph-build command.
- Added shared normalized answer accuracy, FinanceBench and FinDER relevance
  matching, ranked retrieval scores, and elapsed-time calculations.
- Reused the existing BM25 implementation for string graph IDs alongside
  chunk UUIDs. Documented the query entry point and evaluation rules.
- Verified both CLI help paths, compilation, and a pipeline fixture with
  mocked databases and models. The fixture covered source-linked triples,
  ranked retrieval scores, FinDER table matching, and empty results. The
  sandbox denied local socket connections, leaving live database inference
  unverified.
- Restored the original pipeline description in the GraphRAG module docstring
  and moved the original `build_entity_graphs` wrapper back above the inference
  definitions.
- Replaced exact-match accuracy with binary, reference-based answer
  correctness judged by the configured generation model.
- Added a GPT-4o API judge utility and wired it into the shared answer
  correctness metric. GraphRAG continues to generate answers locally.
- Implemented knowledge-anchor inference with scoped entity BM25, direct
  anchor lookup, dense search, reciprocal rank fusion, and shared benchmark
  metrics. Added a query subcommand alongside the existing builder.
- Verified the two CLI help paths and a mocked inference fixture covering
  anchor ordering, UUID deduplication, accuracy, and dense-only fallback.
- Added Contextual RAG correctness, recall, precision, F1, and step timings.
  Centralized the evaluation used by all three methods in `metrics.py` and
  added optional benchmark annotation flags to the contextual query command.
- Added the vanilla dense RAG baseline and aligned the baseline result fields
  and optional filing scope with the graph methods. Verified retrieval
  parameters, evaluation, and JSON fields with mocked fixtures.
- Replaced the placeholder driver with the two-dataset, four-method,
  two-model benchmark matrix. Added shared FinDER filing routing and
  immediate JSONB result writes with resume support.
- Temporarily disabled the knowledge-anchor dense branch. The graph branch
  now expands through one-hop affinity edges at a configurable threshold
  (default 0.85) and deduplicates candidates by UUID before the final cutoff.
- Preserved the disabled dense branch as a commented block with its ranking
  merge and stage timings for later reactivation.
- Applied the shared default similarity cutoff of 0.85 to dense chunk
  retrieval in vanilla, contextual, and entity GraphRAG. Documented lexical
  candidate handling and the FinDER filing assignment.
- Added a unique execution UUID to each benchmark result and its log entry.
  The driver backfills existing result rows when it initializes the schema.

## 2026-11-30

- Stopped the combined graph retry job. Verified that 570 of 581 filings
  have both graphs saved. Recorded the 11 failed filings in
  `data/graph_excluded_filings.json` for analysis filters keyed by dataset
  and document name.

- Added the default Neo4j username to the local, Git-ignored environment
  file. The password still requires the server account credential.

- Configured the local environment to use PostgreSQL database `dev` for
  benchmark runs without `--dbname`. Verified that it contains the raw
  filings and chunk embedding tables.

- Added certifi as a direct dependency for the GPT-4o judge to fix TLS
  certificate verification in the local Python environment. Connection
  errors now include the underlying cause.

- Updated Vanilla RAG benchmark retrieval to use the top-k dense chunks
  without a minimum cosine score. A local FinanceBench probe retrieved
  20 chunks after the 0.85 cutoff had excluded every candidate.

- Removed dense similarity cutoffs and the knowledge-anchor affinity
  cutoff from all retrieval pipelines and query CLIs. The benchmark
  now runs top-10 and top-20 as distinct configurations and resumes
  each chunk limit independently.

- Parallelized the benchmark with one process per pipeline. Each worker
  uses one CPU compute thread, owns its connections, and saves and resumes
  its results independently.
- Added automatic startup of the existing local Neo4j instance before
  graph benchmark workers launch.
- Moved Contextual RAG's query expansion fallback message to debug level.
  Retrieval still uses the original question and three expansions.
- Moved the benchmark resume check into the parent process. It reads
  saved results before starting Neo4j or launching workers and dispatches
  only pending question configurations.
