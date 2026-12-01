"""Build the knowledge-anchor chunk graph used by Graph RAG."""

import argparse
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from time import perf_counter
from uuid import UUID

from neo4j import GraphDatabase
from psycopg.conninfo import make_conninfo

from fin_retrieval.src.methods.contextual_rag import RetrievedChunk
from fin_retrieval.src.methods.graph_rag import GraphRAG
from fin_retrieval.src.metrics import latency
from fin_retrieval.src.models import BORIS, GPT_X3
from fin_retrieval.utils import db_utils
from fin_retrieval.utils.rag_utils.lexical import bm25_rankings
from fin_retrieval.utils.rag_utils.graphing import build_graphs, graph_cli


def build_knowledge_anchor_graphs(driver, **options):
    """Build filing-scoped anchor and affinity graphs with the supplied Neo4j driver."""
    return build_graphs(driver, "knowledge_anchor", **options)


"""
The following code is the inference pipeline for the knowledge anchor graph RAG.

Step by step instructions. Each question/query corresponds to a specific company and its associated filings either in the financebench or FinDer benchmark datasets:
1. Run the NER pipeline on the user query and extract named entities.
2. Using lexical BM25 search find similar entities from the knowledge anchor graph.
3. Retrieve top-k anchored chunks from the entities identified in step 2 and expand to their one-hop affinity neighbors ranked by affinity-weighted support.
4. Query embedding and semantic search are temporarily disabled.
5. Deduplicate direct and neighboring chunks by UUID and keep the top-k.
6. Using the original user query and the top-k de-duplicated retrieved chunks from step 5, generate an answer using a given model e.g., Boris-2-Think.
7. Measure metrics as accuracy integer (1 (yes) / 0 (No)), recall@10, recall@20, precision@10, and precision@20.
8. Measure time taken by each step in seconds.
9. Return the generated answer, original question, filing_name, dataset, retrieved chunks, retrieved entities, metrics (dictionary), and time taken by each step (dictionary).

Benefits:
- No need for re-ranker.
- improved retrieval quality.
- explicit links between lexical and semantic retrieval through knowledge anchors and chunks.
"""





@dataclass(frozen=True)
class AnchorEntity:
    """One BM25-ranked entity in the selected knowledge-anchor graph."""

    id: str
    label: str
    name: str


@dataclass(frozen=True)
class KnowledgeAnchorGraphRAGResult:
    """Answer, deduplicated graph ranking, matched entities, scores, and step timings."""

    answer: str
    question: str
    filing_name: str
    dataset: str
    retrieved_chunks: tuple[RetrievedChunk, ...]
    retrieved_entities: tuple[AnchorEntity, ...]
    metrics: dict[str, float | int | None]
    timings: dict[str, float]


class KnowledgeAnchorGraphRAG(GraphRAG):
    """Retrieve through entity anchors and one-hop affinity links."""

    def retrieve_anchor_entities(
        self, mentions: dict[str, list[str]], *, graph_key: str, k: int,
    ) -> tuple[AnchorEntity, ...]:
        """BM25-rank the filing's graph entities using the extracted query names."""
        query = " ".join(dict.fromkeys(name for names in mentions.values() for name in names))
        if not query.strip():
            return ()
        with self.driver.session(database=self.database) as session:
            nodes = {
                row["id"]: AnchorEntity(**row.data())
                for row in session.run(
                    """
                    MATCH (:RAGFilingGraph {key: $key})-[:HAS_MEMBER]->(e:RAGEntity)
                    RETURN e.id AS id, e.label AS label, e.name AS name
                    """,
                    key=graph_key,
                )
            }
        [ranked] = bm25_rankings(((node.id, node.name) for node in nodes.values()), [query], k=k)
        return tuple(nodes[node_id] for node_id in ranked)

    def retrieve_anchored_chunks(
        self, entities: tuple[AnchorEntity, ...], *, graph_key: str,
        dataset: str, filing_name: str, k: int,
    ) -> tuple[RetrievedChunk, ...]:
        """Expand anchored chunks through one-hop affinity links and deduplicate by UUID.

        Direct scores sum reciprocal entity ranks. A neighbor inherits the
        anchor's score scaled by affinity. Keep the strongest score per UUID.
        """
        if not entities:
            return ()
        with self.driver.session(database=self.database) as session:
            ranked = [
                (UUID(row["id"]), row["score"])
                for row in session.run(
                    """
                    UNWIND $seeds AS seed
                    MATCH (e:RAGEntity {graph_key: $key, id: seed.id})
                          -[:ANCHORS]->(c:RAGChunk {graph_key: $key})
                    WITH DISTINCT seed, c
                    WITH c, sum(seed.weight) AS support
                    ORDER BY support DESC, c.id
                    LIMIT $k
                    OPTIONAL MATCH (c)-[edge:AFFINITY]-(neighbor:RAGChunk {graph_key: $key})
                    UNWIND [
                        {id: c.id, score: support, direct: 1},
                        {id: neighbor.id, score: support * edge.weight, direct: 0}
                    ] AS candidate
                    WITH candidate WHERE candidate.id IS NOT NULL
                    RETURN candidate.id AS id, max(candidate.score) AS score,
                           max(candidate.direct) AS direct
                    ORDER BY score DESC, direct DESC, id
                    LIMIT $k
                    """,
                    key=graph_key, k=k,
                    seeds=[
                        {"id": entity.id, "weight": 1 / (60 + rank)}
                        for rank, entity in enumerate(entities, 1)
                    ],
                )
            ]
        if not ranked:
            return ()
        with db_utils.connect(self.conninfo) as connection:
            rows = db_utils.read(
                connection,
                """
                SELECT embedding_chunk_id, dataset_name, document_name, page_number,
                       chunk_index, chunk_text, "table", '' AS contextual_summary,
                       0.0::double precision AS score
                FROM rag.chunk_embeddings
                WHERE dataset_name = %s AND document_name = %s
                  AND embedding_chunk_id = ANY(%s)
                """,
                (dataset, filing_name, [chunk_id for chunk_id, _ in ranked]),
            )
        by_id = {row["embedding_chunk_id"]: RetrievedChunk(**row) for row in rows}
        return tuple(
            replace(by_id[chunk_id], score=score)
            for chunk_id, score in ranked if chunk_id in by_id
        )

    def run(
        self, question: str, *, filing_name: str, dataset: str, k: int = 20,
        entity_k: int = 10, reference_answer: str | None = None,
        evidence_pages: Sequence[tuple[str, int]] | None = None,
        reference_passages: Sequence[str] | None = None,
    ) -> KnowledgeAnchorGraphRAGResult:
        """Run timed graph inference and score the deduplicated ranking."""
        if not all(value.strip() for value in (question, filing_name, dataset)) or min(k, entity_k) < 1:
            raise ValueError("Provide a question, filing, dataset, and positive retrieval limits.")
        if evidence_pages is not None and dataset != "financebench":
            raise ValueError("Gold evidence pages are supported for FinanceBench.")
        if reference_passages is not None and dataset != "finder":
            raise ValueError("Gold reference passages are supported for FinDER.")
        graph_key = json.dumps(["knowledge_anchor", dataset, filing_name])
        timings = {}
        start = perf_counter()
        mentions = self.recognizer.extract_entities(question)
        timings["ner"] = latency(start, perf_counter())
        start = perf_counter()
        entities = self.retrieve_anchor_entities(mentions, graph_key=graph_key, k=entity_k)
        timings["entity_retrieval"] = latency(start, perf_counter())
        start = perf_counter()
        chunks = self.retrieve_anchored_chunks(
            entities, graph_key=graph_key, dataset=dataset, filing_name=filing_name, k=k,
        )
        timings["anchor_chunk_retrieval"] = latency(start, perf_counter())
        # The dense branch is temporarily disabled while evaluating graph-only retrieval.
        # Uncomment the full block to combine graph and dense rankings by reciprocal rank.
        # start = perf_counter()
        # [vector] = self.embedder.embed_queries([question])
        # timings["query_embedding"] = latency(start, perf_counter())
        # start = perf_counter()
        # dense = self.retrieve_chunks(vector, dataset=dataset, filing_name=filing_name, k=k)
        # timings["semantic_chunk_retrieval"] = latency(start, perf_counter())
        # start = perf_counter()
        # scores_by_id = {}
        # chunks_by_id = {}
        # for ranking in (chunks, dense):
        #     for rank, chunk in enumerate(ranking, 1):
        #         chunk_id = chunk.embedding_chunk_id
        #         chunks_by_id[chunk_id] = chunk
        #         scores_by_id[chunk_id] = scores_by_id.get(chunk_id, 0.0) + 1 / (60 + rank)
        # ranked_ids = sorted(scores_by_id, key=lambda chunk_id: (-scores_by_id[chunk_id], chunk_id))
        # chunks = tuple(
        #     replace(chunks_by_id[chunk_id], score=scores_by_id[chunk_id])
        #     for chunk_id in ranked_ids[:k]
        # )
        # timings["rank_fusion"] = latency(start, perf_counter())
        start = perf_counter()
        answer = self.generate_answer(question, self.combine_evidence(chunks, ()), ())
        timings["answer_generation"] = latency(start, perf_counter())
        start = perf_counter()
        scores = self.evaluate(question, answer, chunks, reference_answer, evidence_pages, reference_passages)
        accuracy = scores["accuracy"]
        if accuracy is not None:
            scores["accuracy"] = int(accuracy)
        timings["evaluation"] = latency(start, perf_counter())
        return KnowledgeAnchorGraphRAGResult(
            answer, question, filing_name, dataset, chunks, entities, scores, timings,
        )


def query_cli() -> None:
    """Run filing-scoped knowledge-anchor inference and print its JSON result."""
    parser = argparse.ArgumentParser(description="Answer a filing question with knowledge anchors.")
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
    if min(args.top_k, args.entity_k) < 1 or (args.cpu_threads is not None and args.cpu_threads < 1):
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
        pipeline = KnowledgeAnchorGraphRAG(
            driver, conninfo, database=args.neo4j_database, model_id=args.model,
            device=args.device, n_gpu_layers=args.gpu_layers, n_threads=args.cpu_threads,
        )
        try:
            result = pipeline.run(
                args.question, filing_name=args.document, dataset=args.dataset,
                k=args.top_k, entity_k=args.entity_k,
                reference_answer=args.reference_answer,
                evidence_pages=evidence_pages, reference_passages=args.reference_passage,
            )
        finally:
            pipeline.close()
    print(json.dumps(asdict(result), default=str, ensure_ascii=False))


if __name__ == "__main__" and sys.argv[1:2] == ["query"]:
    query_cli()
    raise SystemExit(0)


if __name__ == "__main__":
    graph_cli("knowledge_anchor")
