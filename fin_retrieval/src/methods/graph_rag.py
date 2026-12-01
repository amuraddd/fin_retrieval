"""Build the entity co-occurrence graph used by Graph RAG.

The following code is the inference pipeline for the graph RAG. This is based on Resource Description Framework (RDF). Entities and relationship between entities.

Step by step instructions:
1. Run the NER pipeline on the user query and extract named entities.
2. Using lexical BM25 search find relevant entities from the graph supporting the graph-rag pipeline.
3. Embed the original user query/question and retrieve top-k similar chunks using semantic search.
5. Combine the entities from the graph with the chunks retrieved in step 3.
6. Using the original user query, graph entities, and the top-k retrieved chunks from step 5, generate an answer using a given model e.g., Boris-2-Think.
7. Measure metrics as accuracy, recall@10, recall@20, precision@10, and precision@20.
8. Measure time taken by each step in seconds.
9. Return the generated answer, original question, filing_name, dataset, retrieved chunks, retrieved entities, metrics (dictionary), and time taken by each step (dictionary).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from time import perf_counter

from neo4j import GraphDatabase
from psycopg.conninfo import make_conninfo

from fin_retrieval.src import metrics
from fin_retrieval.src.methods.contextual_rag import RetrievedChunk
from fin_retrieval.src.methods.vanilla_rag import retrieve_dense_chunks
from fin_retrieval.src.models import BORIS, GPT_X3, EmbeddingGemma, QuestionSummarizer
from fin_retrieval.utils.rag_utils.graphing import build_graphs, graph_cli
from fin_retrieval.utils.rag_utils.lexical import bm25_rankings
from fin_retrieval.utils.rag_utils.ner import NamedEntityRecognizer


def build_entity_graphs(driver, **options):
    """Build filing-scoped entity graphs using the supplied Neo4j driver."""
    return build_graphs(driver, "entity", **options)


@dataclass(frozen=True)
class RetrievedEntity:
    """A BM25-ranked graph node and directed co-occurrence triples with source chunk IDs."""

    label: str
    name: str
    relationships: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class GraphRAGResult:
    """Answer, ranked evidence, optional benchmark scores, and step timings in seconds."""

    answer: str
    question: str
    filing_name: str
    dataset: str
    retrieved_chunks: tuple[RetrievedChunk, ...]
    retrieved_entities: tuple[RetrievedEntity, ...]
    metrics: dict[str, float | None]
    timings: dict[str, float]


class GraphRAG:
    """Reuse local models and a caller-owned Neo4j driver across filing questions."""

    def __init__(
        self, driver, conninfo: str = "", *, database: str = "neo4j",
        model_id: str = BORIS, device: str = "cpu", n_gpu_layers: int = 0,
        n_threads: int | None = None,
    ) -> None:
        """Load the answer model, query encoder, and NER using their local checkpoints."""
        self.driver = driver
        self.conninfo = conninfo
        self.database = database
        self.generator = QuestionSummarizer(model_id, device=device)
        self.embedder = EmbeddingGemma(device=device)
        self.recognizer = NamedEntityRecognizer(n_gpu_layers=n_gpu_layers, n_threads=n_threads)

    def close(self) -> None:
        """Release the native NER model while leaving the caller's Neo4j driver open."""
        self.recognizer.close()

    def retrieve_entities(
        self, mentions: dict[str, list[str]], *, dataset: str, filing_name: str, k: int,
    ) -> tuple[RetrievedEntity, ...]:
        """BM25-rank filing entities by extracted names and fetch their incident triples."""
        query = " ".join(dict.fromkeys(name for names in mentions.values() for name in names))
        if not query.strip():
            return ()
        with self.driver.session(database=self.database) as session:
            return session.execute_read(self._rank_entities, query, dataset, filing_name, k)

    @staticmethod
    def _rank_entities(
        tx, query: str, dataset: str, filing_name: str, k: int,
    ) -> tuple[RetrievedEntity, ...]:
        """Read names and ranked entities' co-occurrence edges in one Neo4j transaction."""
        root = 'MATCH (:RAGFilingGraph {key: $key})-[:HAS_MEMBER]->(e:RAGEntity)'
        key = json.dumps(["entity", dataset, filing_name])
        nodes = {
            row["id"]: (row["label"], row["name"])
            for row in tx.run(root + " RETURN e.id AS id, e.label AS label, e.name AS name", key=key)
        }
        [ranked] = bm25_rankings(((node, name) for node, (_, name) in nodes.items()), [query], k=k)
        if not ranked:
            return ()
        rows = tx.run(
            root + """
            WHERE e.id IN $ids
            OPTIONAL MATCH (e)-[r:CO_OCCURS_WITH]-(neighbor:RAGEntity)
            WITH e, r, neighbor
            ORDER BY neighbor.id, r.chunk_id
            RETURN e.id AS id, collect(CASE WHEN r IS NOT NULL THEN {
                subject: startNode(r).name, predicate: type(r),
                object: endNode(r).name, chunk_id: r.chunk_id
            } END) AS relationships
            """,
            key=key, ids=ranked,
        )
        edges = {row["id"]: tuple(row["relationships"]) for row in rows}
        return tuple(RetrievedEntity(*nodes[node], edges.get(node, ())) for node in ranked)

    def retrieve_chunks(
        self, vector, *, dataset: str, filing_name: str, k: int,
    ) -> tuple[RetrievedChunk, ...]:
        """Rank filing chunks by cosine similarity to the original question embedding."""
        return retrieve_dense_chunks(
            self.conninfo, vector, dataset=dataset, filing_name=filing_name, k=k,
        )

    @staticmethod
    def combine_evidence(
        chunks: tuple[RetrievedChunk, ...], entities: tuple[RetrievedEntity, ...],
    ) -> tuple[tuple[str, str], ...]:
        """Pair ranked chunks with entity triples backed by the same source UUID."""
        by_chunk: dict[str, dict[tuple[str, str, str], None]] = {}
        for entity in entities:
            for edge in entity.relationships:
                triple = edge["subject"], edge["predicate"], edge["object"]
                by_chunk.setdefault(edge["chunk_id"], {})[triple] = None
        evidence = []
        for index, chunk in enumerate(chunks, 1):
            label = f"[{index}] {chunk.document_name}, page index {chunk.page_number}"
            passage = chunk.chunk_text
            if chunk.table:
                passage += f"\nPage tables: {json.dumps(chunk.table, ensure_ascii=False)}"
            triples = by_chunk.get(str(chunk.embedding_chunk_id), {})
            if triples:
                label += "\nGraph links: " + "; ".join(" ".join(triple) for triple in triples)
            evidence.append((label, passage))
        return tuple(evidence)

    def generate_answer(
        self, question: str, evidence: tuple[tuple[str, str], ...],
        entities: tuple[RetrievedEntity, ...],
    ) -> str:
        """Fit entity names, source-backed links, and ranked excerpts into the answer prompt."""
        if not evidence:
            return "No indexed evidence was retrieved."
        tokenizer = self.generator.tokenizer
        labels = [f"{entity.name} ({entity.label})" for entity in entities]
        sources = [
            (label.split("\n", 1)[0],
             tokenizer.encode(passage, add_special_tokens=False, verbose=False),
             tokenizer.encode(label.partition("\n")[2], add_special_tokens=False, verbose=False))
            for label, passage in evidence
        ]
        continuation = "Answer: "
        reserve = 384

        def prompt(limit: int) -> str:
            """Render capped excerpts and graph links with source labels intact."""
            excerpts = [
                f"{label}\n{tokenizer.decode(tokens[:limit])}\n{tokenizer.decode(links[:limit])}"
                for label, tokens, links in sources
            ]
            names = ", ".join(labels)
            return (
                f"Graph entities: {names}\n\nFiling evidence:\n" + "\n\n".join(excerpts)
                + f"\n\nQuestion: {question}\n"
                "Answer using the filing evidence. Preserve figures and units. "
                "Cite sources in brackets. Say if the evidence is insufficient."
            )

        while len(sources) > 1 and not self.generator.response_fits(prompt(24), continuation, reserve):
            sources.pop()
        while labels and not self.generator.response_fits(prompt(24), continuation, reserve):
            labels.pop()
        if not self.generator.response_fits(prompt(24), continuation, reserve):
            raise ValueError("The question and a source excerpt exceed the answer context budget.")
        lower, upper = 24, max(24, max(max(len(text), len(links)) for _, text, links in sources))
        while lower < upper:
            middle = (lower + upper + 1) // 2
            if self.generator.response_fits(prompt(middle), continuation, reserve):
                lower = middle
            else:
                upper = middle - 1
        answer = self.generator.generate_response(
            prompt(lower), continuation=continuation, max_new_tokens=reserve
        )
        return answer.removeprefix(continuation).strip() or "The model produced no answer."

    def run(
        self, question: str, *, filing_name: str, dataset: str, k: int = 20,
        entity_k: int = 10, reference_answer: str | None = None,
        evidence_pages: Sequence[tuple[str, int]] | None = None,
        reference_passages: Sequence[str] | None = None,
    ) -> GraphRAGResult:
        """Run timed GraphRAG stages and score ranked chunks when annotations are supplied."""
        if not all(value.strip() for value in (question, filing_name, dataset)) or min(k, entity_k) < 1:
            raise ValueError("Provide a question, filing, dataset, and positive retrieval limits.")
        if evidence_pages is not None and dataset != "financebench":
            raise ValueError("Gold evidence pages are supported for FinanceBench.")
        if reference_passages is not None and dataset != "finder":
            raise ValueError("Gold reference passages are supported for FinDER.")

        times = {}
        start = perf_counter()
        mentions = self.recognizer.extract_entities(question)
        times["ner"] = metrics.latency(start, perf_counter())
        start = perf_counter()
        entities = self.retrieve_entities(mentions, dataset=dataset, filing_name=filing_name, k=entity_k)
        times["entity_retrieval"] = metrics.latency(start, perf_counter())
        start = perf_counter()
        [vector] = self.embedder.embed_queries([question])
        times["query_embedding"] = metrics.latency(start, perf_counter())
        start = perf_counter()
        chunks = self.retrieve_chunks(
            vector, dataset=dataset, filing_name=filing_name, k=k,
        )
        times["chunk_retrieval"] = metrics.latency(start, perf_counter())
        start = perf_counter()
        evidence = self.combine_evidence(chunks, entities)
        times["evidence_combination"] = metrics.latency(start, perf_counter())
        start = perf_counter()
        answer = self.generate_answer(question, evidence, entities)
        times["answer_generation"] = metrics.latency(start, perf_counter())
        start = perf_counter()
        scores = self.evaluate(question, answer, chunks, reference_answer, evidence_pages, reference_passages)
        times["evaluation"] = metrics.latency(start, perf_counter())
        return GraphRAGResult(answer, question, filing_name, dataset, chunks, entities, scores, times)

    evaluate = staticmethod(metrics.evaluate_answer_and_retrieval)


def main() -> None:
    """Preserve the graph builder CLI and dispatch the query subcommand to inference."""
    if sys.argv[1:2] != ["query"]:
        graph_cli("entity")
        return
    parser = argparse.ArgumentParser(description="Answer a filing question with GraphRAG.")
    parser.add_argument("question")
    parser.add_argument("--dbname")
    parser.add_argument("--dataset", choices=("financebench", "finder"), required=True)
    parser.add_argument("--document", required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--entity-k", type=int, default=10)
    parser.add_argument("--model", choices=(BORIS, GPT_X3), default=BORIS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--reference-answer")
    parser.add_argument("--evidence-page", type=int, action="append")
    parser.add_argument("--reference-passage", action="append")
    parser.add_argument("--neo4j-uri", default=os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    parser.add_argument("--neo4j-user", default=os.getenv("NEO4J_USER", "neo4j"))
    parser.add_argument("--neo4j-database", default=os.getenv("NEO4J_DATABASE", "neo4j"))
    args = parser.parse_args(sys.argv[2:])
    password = os.getenv("NEO4J_PASSWORD")
    if not password:
        parser.error("Set NEO4J_PASSWORD for the Neo4j account.")
    if args.top_k < 1 or args.entity_k < 1 or (args.cpu_threads is not None and args.cpu_threads < 1):
        parser.error("Retrieval limits and CPU thread count must be positive.")
    if args.evidence_page is not None and (args.dataset != "financebench" or min(args.evidence_page) < 0):
        parser.error("--evidence-page requires FinanceBench and a nonnegative page index.")
    if args.reference_passage is not None and args.dataset != "finder":
        parser.error("--reference-passage requires FinDER.")
    evidence_pages = None
    if args.evidence_page is not None:
        evidence_pages = [(args.document, page) for page in args.evidence_page]
    conninfo = make_conninfo(dbname=args.dbname) if args.dbname else ""
    with GraphDatabase.driver(args.neo4j_uri, auth=(args.neo4j_user, password)) as driver:
        pipeline = GraphRAG(
            driver, conninfo, database=args.neo4j_database, model_id=args.model,
            device=args.device, n_gpu_layers=args.gpu_layers, n_threads=args.cpu_threads,
        )
        try:
            result = pipeline.run(
                args.question, filing_name=args.document, dataset=args.dataset,
                k=args.top_k, entity_k=args.entity_k, reference_answer=args.reference_answer,
                evidence_pages=evidence_pages, reference_passages=args.reference_passage,
            )
        finally:
            pipeline.close()
    print(json.dumps(asdict(result), default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
