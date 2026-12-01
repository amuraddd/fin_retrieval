"""Construct filing-scoped entity and knowledge-anchor graphs in Neo4j."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import re
import sys
import unicodedata
from collections.abc import Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from itertools import batched, combinations
from multiprocessing.util import Finalize
from typing import Literal

import numpy as np
from neo4j import GraphDatabase
from psycopg.conninfo import make_conninfo

from fin_retrieval.utils import db_utils
from fin_retrieval.utils.rag_utils.ner import NamedEntityRecognizer

GraphKind = Literal["entity", "knowledge_anchor"]
BuildMode = Literal["entity", "knowledge_anchor", "both"]
BATCH_SIZE = 1000
GRAPH_KINDS = ("entity", "knowledge_anchor")


@dataclass(frozen=True)
class FilingChunk:
    chunk_id: str
    page_number: int
    chunk_index: int
    text: str
    embedding: list[float]


@dataclass(frozen=True)
class AnchorRow:
    entity_id: str
    label: str
    name: str
    chunk_id: str


@dataclass(frozen=True)
class GraphBuild:
    kind: GraphKind
    dataset_name: str
    document_name: str
    chunk_count: int
    entity_count: int
    relationship_count: int


def _chunk_mentions(text: str, recognizer: NamedEntityRecognizer) -> Iterator[tuple[str, str]]:
    try:
        mentions = recognizer.extract_entities(text)
    except ValueError:
        # Retry smaller passages under the same source UUID if a chunk exceeds
        # the NER context or a long completion cannot be decoded.
        midpoint = len(text) // 2
        split = re.search(r"\s+", text[midpoint:])
        if split is None:
            raise
        left = text[:midpoint + split.start()]
        right = text[midpoint + split.end():]
        if min(len(left), len(right)) < 128:
            raise
        yield from _chunk_mentions(left, recognizer)
        yield from _chunk_mentions(right, recognizer)
    else:
        for label, values in sorted(mentions.items()):
            for value in values:
                yield label, value


def anchor_rows(
    chunks: Sequence[FilingChunk], recognizer: NamedEntityRecognizer
) -> list[AnchorRow]:
    """Make one row per distinct typed entity and source chunk."""
    names: dict[str, str] = {}
    rows = []
    for chunk in chunks:
        seen = set()
        try:
            for label, value in _chunk_mentions(chunk.text, recognizer):
                name = " ".join(unicodedata.normalize("NFKC", value).split())
                entity_id = f"{label}:{name.casefold()}"
                if entity_id in seen:
                    continue
                seen.add(entity_id)
                rows.append(
                    AnchorRow(entity_id, label, names.setdefault(entity_id, name), chunk.chunk_id)
                )
        except ValueError as exc:
            raise ValueError(f"NER failed for chunk {chunk.chunk_id}: {exc}") from exc
    return rows


def affinity_matrix(chunks: Sequence[FilingChunk]) -> np.ndarray:
    """Return pairwise cosine similarities clamped to [0, 1] in chunk order."""
    if not chunks:
        return np.empty((0, 0), dtype=np.float64)
    vectors = np.asarray([chunk.embedding for chunk in chunks], dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] == 0 or not np.isfinite(vectors).all():
        raise ValueError("Chunk embeddings must be nonempty finite vectors of equal length.")
    # Scale first to keep the norm calculation stable for very large or small values.
    scales = np.max(np.abs(vectors), axis=1, keepdims=True)
    np.divide(vectors, scales, out=vectors, where=scales > 0)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    # Zero embeddings stay zero and contribute zero similarity.
    np.divide(vectors, norms, out=vectors, where=norms > 0)
    similarities = vectors @ vectors.T
    return np.clip(similarities, 0.0, 1.0, out=similarities)


def _entity_edges(anchors: Sequence[AnchorRow]) -> Iterator[dict]:
    by_chunk: dict[str, list[str]] = {}
    for anchor in anchors:
        by_chunk.setdefault(anchor.chunk_id, []).append(anchor.entity_id)
    for chunk_id, entities in by_chunk.items():
        for left, right in combinations(sorted(entities), 2):
            yield {"left": left, "right": right, "chunk_id": chunk_id}


def _affinity_edges(chunks: Sequence[FilingChunk], matrix: np.ndarray) -> Iterator[dict]:
    for left, right in combinations(range(len(chunks)), 2):
        yield {
            "left": chunks[left].chunk_id,
            "right": chunks[right].chunk_id,
            "weight": float(matrix[left, right]),
        }


def _list_filings(connection, dataset, document):
    return db_utils.read(
        connection,
        """
        SELECT dataset_name, document_name, count(*) AS chunk_count
        FROM rag.chunk_embeddings
        WHERE (%s::text IS NULL OR dataset_name = %s)
          AND (%s::text IS NULL OR document_name = %s)
        GROUP BY dataset_name, document_name
        ORDER BY dataset_name, document_name
        """,
        (dataset, dataset, document, document),
    )


def _load_chunks(connection, filing):
    rows = db_utils.read(
        connection,
        """
        SELECT embedding_chunk_id, page_number, chunk_index, chunk_text,
               chunk_embedding::text AS embedding
        FROM rag.chunk_embeddings
        WHERE dataset_name = %s AND document_name = %s
        ORDER BY page_number, chunk_index
        """,
        (filing["dataset_name"], filing["document_name"]),
    )
    return [
        FilingChunk(
            str(row["embedding_chunk_id"]),
            row["page_number"],
            row["chunk_index"],
            row["chunk_text"],
            json.loads(row["embedding"]),
        )
        for row in rows
    ]


def _load_filings(conninfo: str, dataset: str | None, document: str | None):
    with db_utils.connect(conninfo, autocommit=True) as connection:
        for filing in _list_filings(connection, dataset, document):
            filing.pop("chunk_count")
            chunks = _load_chunks(connection, filing)
            if chunks:
                yield filing, chunks


def _write_batches(tx, query: str, key: str, rows) -> int:
    count = 0
    for batch in batched(rows, BATCH_SIZE):
        tx.run(query, key=key, rows=list(batch)).consume()
        count += len(batch)
    return count


def _filing_key(kind, filing) -> str:
    return json.dumps([kind, filing["dataset_name"], filing["document_name"]])


def _replace_filing(tx, kind, filing, chunks, anchors, matrix) -> GraphBuild:
    key = _filing_key(kind, filing)
    tx.run(
        """
        MERGE (f:RAGFilingGraph {key: $key})
        SET f += $filing, f.kind = $kind, f.chunk_count = $chunk_count
        """,
        key=key, filing=filing, kind=kind, chunk_count=len(chunks),
    ).consume()
    tx.run(
        """
        MATCH (:RAGFilingGraph {key: $key})-[:HAS_MEMBER]->(n)
        DETACH DELETE n
        """,
        key=key,
    ).consume()

    entities = {
        row.entity_id: {"id": row.entity_id, "name": row.name, "label": row.label}
        for row in anchors
    }
    _write_batches(tx, """
        MATCH (f:RAGFilingGraph {key: $key})
        UNWIND $rows AS row
        CREATE (f)-[:HAS_MEMBER]->(:RAGEntity {
            graph_key: $key, id: row.id, name: row.name, label: row.label
        })
        """, key, entities.values())

    if kind == "entity":
        relationships = _write_batches(tx, """
            UNWIND $rows AS row
            MATCH (a:RAGEntity {graph_key: $key, id: row.left}),
                  (b:RAGEntity {graph_key: $key, id: row.right})
            CREATE (a)-[:CO_OCCURS_WITH {chunk_id: row.chunk_id}]->(b)
            """, key, _entity_edges(anchors))
    else:
        _write_batches(tx, """
            MATCH (f:RAGFilingGraph {key: $key})
            UNWIND $rows AS row
            CREATE (f)-[:HAS_MEMBER]->(:RAGChunk {
                graph_key: $key, id: row.id,
                page_number: row.page_number, chunk_index: row.chunk_index
            })
            """, key, (
                {"id": chunk.chunk_id, "page_number": chunk.page_number,
                 "chunk_index": chunk.chunk_index}
                for chunk in chunks
            ))
        _write_batches(tx, """
            UNWIND $rows AS row
            MATCH (e:RAGEntity {graph_key: $key, id: row.entity_id}),
                  (c:RAGChunk {graph_key: $key, id: row.chunk_id})
            CREATE (e)-[:ANCHORS]->(c)
            """, key, (asdict(row) for row in anchors))
        relationships = _write_batches(tx, """
            UNWIND $rows AS row
            MATCH (a:RAGChunk {graph_key: $key, id: row.left}),
                  (b:RAGChunk {graph_key: $key, id: row.right})
            CREATE (a)-[:AFFINITY {weight: row.weight}]->(b)
            """, key, _affinity_edges(chunks, matrix)) + len(anchors)

    return GraphBuild(kind=kind, **filing, chunk_count=len(chunks), entity_count=len(entities),
                      relationship_count=relationships)


def _replace_graphs(tx, kinds, filing, chunks, anchors, matrix):
    return [_replace_filing(tx, kind, filing, chunks, anchors, matrix) for kind in kinds]


def _ensure_constraints(session):
    for constraint in (
        "CREATE CONSTRAINT rag_filing_key IF NOT EXISTS "
        "FOR (n:RAGFilingGraph) REQUIRE n.key IS UNIQUE",
        "CREATE CONSTRAINT rag_entity_key IF NOT EXISTS "
        "FOR (n:RAGEntity) REQUIRE (n.graph_key, n.id) IS UNIQUE",
        "CREATE CONSTRAINT rag_chunk_key IF NOT EXISTS "
        "FOR (n:RAGChunk) REQUIRE (n.graph_key, n.id) IS UNIQUE",
    ):
        session.run(constraint).consume()


def _completed_graphs(session):
    return {
        record["key"]: record["chunk_count"]
        for record in session.run(
            "MATCH (f:RAGFilingGraph) RETURN f.key AS key, properties(f).chunk_count AS chunk_count"
        )
    }


def _pending_kinds(kinds, filing, chunk_count, completed):
    return tuple(kind for kind in kinds if completed.get(_filing_key(kind, filing)) != chunk_count)


def build_graphs(
    driver,
    kind: BuildMode,
    *,
    conninfo: str = "",
    database: str = "neo4j",
    dataset: str | None = None,
    document: str | None = None,
    recognizer: NamedEntityRecognizer | None = None,
    n_gpu_layers: int = 0,
    n_threads: int | None = None,
    resume: bool = False,
    continue_on_error: bool = False,
) -> Iterator[GraphBuild]:
    """Build or replace each matching filing graph in its own transaction."""
    if kind not in ("entity", "knowledge_anchor", "both"):
        raise ValueError(f"Unknown graph kind: {kind}")
    kinds = GRAPH_KINDS if kind == "both" else (kind,)
    failures = 0
    matched = False
    with driver.session(database=database) as session:
        _ensure_constraints(session)
        completed = _completed_graphs(session) if resume else {}
        for filing, chunks in _load_filings(conninfo, dataset, document):
            matched = True
            pending_kinds = _pending_kinds(kinds, filing, len(chunks), completed)
            if not pending_kinds:
                continue
            if recognizer is None:
                recognizer = NamedEntityRecognizer(n_gpu_layers=n_gpu_layers, n_threads=n_threads)
            try:
                anchors = anchor_rows(chunks, recognizer)
            except ValueError as exc:
                if not continue_on_error:
                    raise
                failures += 1
                print(json.dumps({**filing, "error": str(exc)}), file=sys.stderr, flush=True)
                continue
            matrix = affinity_matrix(chunks) if "knowledge_anchor" in pending_kinds else None
            yield from session.execute_write(
                _replace_graphs, pending_kinds, filing, chunks, anchors, matrix
            )
    if failures:
        raise RuntimeError(f"NER failed for {failures} filing(s). See the filing errors above.")
    if not matched and resume:
        raise RuntimeError("No indexed filings matched the supplied filters.")


def _initialize_worker(gpu_layers: int, cpu_threads: int) -> None:
    global _worker_recognizer
    _worker_recognizer = NamedEntityRecognizer(n_gpu_layers=gpu_layers, n_threads=cpu_threads)
    Finalize(None, _worker_recognizer.close, exitpriority=10)


def _build_filing_parallel(filing, kinds, conninfo, uri, auth, database, continue_on_error):
    with db_utils.connect(conninfo, autocommit=True) as connection:
        chunks = _load_chunks(connection, filing)
    if not chunks:
        raise RuntimeError(f"Indexed filing disappeared during the build: {filing}")
    try:
        anchors = anchor_rows(chunks, _worker_recognizer)
    except ValueError as exc:
        if not continue_on_error:
            raise
        return [], {**filing, "error": str(exc)}
    matrix = affinity_matrix(chunks) if "knowledge_anchor" in kinds else None
    with GraphDatabase.driver(uri, auth=auth) as driver, driver.session(database=database) as session:
        return session.execute_write(_replace_graphs, kinds, filing, chunks, anchors, matrix), None


def _parallel_build(args, conninfo, auth) -> Iterator[GraphBuild]:
    with db_utils.connect(conninfo, autocommit=True) as connection:
        filings = _list_filings(connection, args.dataset, args.document)
    if not filings:
        raise ValueError("No indexed filings matched the supplied filters.")
    uri, database = args.neo4j_uri, args.neo4j_database
    with GraphDatabase.driver(uri, auth=auth) as driver, driver.session(database=database) as session:
        _ensure_constraints(session)
        completed = _completed_graphs(session) if args.resume else {}

    pending = []
    for row in sorted(filings, key=lambda row: -row["chunk_count"]):
        kinds = _pending_kinds(GRAPH_KINDS, row, row["chunk_count"], completed)
        if kinds:
            pending.append(({key: row[key] for key in ("dataset_name", "document_name")}, kinds))
    tasks = iter(pending)
    failures = 0
    with ExitStack() as stack:
        active = {}

        def submit_next(pool):
            task = next(tasks, None)
            if task is not None:
                filing, kinds = task
                future = pool.submit(
                    _build_filing_parallel, filing, kinds, conninfo, uri, auth, database,
                    args.continue_on_error,
                )
                active[future] = pool

        pools = (
            (args.metal_workers, -1),
            (args.workers - args.metal_workers, args.gpu_layers),
        )
        for size, gpu_layers in pools:
            if size:
                pool = stack.enter_context(ProcessPoolExecutor(
                    max_workers=size, mp_context=multiprocessing.get_context("spawn"),
                    initializer=_initialize_worker, initargs=(gpu_layers, args.cpu_threads or 1),
                ))
                for _ in range(size):
                    submit_next(pool)

        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                pool = active.pop(future)
                results, error = future.result()
                if error:
                    failures += 1
                    print(json.dumps(error), file=sys.stderr, flush=True)
                submit_next(pool)
                yield from results
    if failures:
        raise RuntimeError(f"NER failed for {failures} filing(s). See the filing errors above.")


def graph_cli(kind: BuildMode) -> None:
    parser = argparse.ArgumentParser(description=f"Build the {kind} filing graphs in Neo4j.")
    parser.add_argument("--dbname")
    parser.add_argument("--dataset")
    parser.add_argument("--document")
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int)
    if kind == "both":
        parser.add_argument("--workers", type=int, default=1, help="Total filing workers")
        parser.add_argument("--metal-workers", type=int, default=0, help="Workers with Metal offload")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--neo4j-uri", default=os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    parser.add_argument("--neo4j-user", default=os.getenv("NEO4J_USER", "neo4j"))
    parser.add_argument("--neo4j-database", default=os.getenv("NEO4J_DATABASE", "neo4j"))
    args = parser.parse_args()
    if args.cpu_threads is not None and args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive.")
    if kind == "both":
        if args.workers < 1 or not 0 <= args.metal_workers <= args.workers:
            parser.error("Use at least one worker and between zero and --workers Metal workers.")
        if args.metal_workers and args.gpu_layers != 0:
            parser.error("With --metal-workers, leave --gpu-layers at zero for the CPU workers.")
    password = os.getenv("NEO4J_PASSWORD")
    if not password:
        parser.error("Set NEO4J_PASSWORD for the Neo4j account.")
    conninfo = make_conninfo(dbname=args.dbname) if args.dbname else ""
    if kind == "both" and (args.workers > 1 or args.metal_workers):
        for result in _parallel_build(args, conninfo, (args.neo4j_user, password)):
            print(json.dumps(asdict(result)), flush=True)
        return
    with GraphDatabase.driver(args.neo4j_uri, auth=(args.neo4j_user, password)) as driver:
        found = False
        for result in build_graphs(
            driver, kind, conninfo=conninfo, database=args.neo4j_database,
            dataset=args.dataset, document=args.document,
            n_gpu_layers=args.gpu_layers, n_threads=args.cpu_threads, resume=args.resume,
            continue_on_error=args.continue_on_error,
        ):
            found = True
            print(json.dumps(asdict(result)), flush=True)
        if not found and not args.resume:
            parser.error("No indexed filings matched the supplied filters.")


if __name__ == "__main__":
    graph_cli("both")
