"""
This script reproduces the methodology described in /Users/makhan/Desktop/projects/research_projects/fin_retrieval/papers/Rethinking_Retrieval_A_Hybrid_Contextual_Pipeline_for_Open-Domain_QA_with_LLMs.pdf.

Given a query/question it should run the following pipeline:
1. Do query expansion on the user query/question using a given model e.g., Bori-2-Think. Create a set of 3 expanded queries.
2. Encode and create embeddings for each query from step 1.
3. Find top k relevant chunks from the rag.chunk_embeddings table in the rag schema of the postgres database.
4. Find top k relevant chunks given the BM25 algorithm.
5. Apply rank fusion to de-duplicate the chunks from step 3 and step 4.
6. Aggregate the chunk similarity scores for each expanded query to produce a final ranking of chunks to get top k relevant chunks.
7. Using the original user question and the retrieved chunks generate a final answer from the given model e.g., Boris-2-Think.
8. Measure time taken by each step in seconds.
9. Return the generated answer, original question, filing_name, dataset, retrieved chunks, retrieved entities (if relevant), metrics (dictionary), and time taken by each step (dictionary).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from time import perf_counter
from uuid import UUID

from psycopg import IsolationLevel

from fin_retrieval.src.metrics import evaluate_answer_and_retrieval, latency
from fin_retrieval.src.models import BORIS, GPT_X3, EmbeddingGemma, QuestionSummarizer
from fin_retrieval.utils import db_utils
from fin_retrieval.utils.rag_utils.lexical import bm25_rankings
from fin_retrieval.utils.rag_utils.similarity import read_similar_chunks

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    embedding_chunk_id: UUID
    dataset_name: str
    document_name: str
    page_number: int
    chunk_index: int
    chunk_text: str
    contextual_summary: str
    table: dict | None
    score: float


@dataclass(frozen=True)
class ContextualRAGResult:
    question: str
    expanded_queries: tuple[str, ...]
    chunks: tuple[RetrievedChunk, ...]
    answer: str
    metrics: dict[str, float | None] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    filing_name: str | None = None
    dataset: str | None = None
    retrieved_entities: tuple[()] = ()

    @property
    def retrieved_chunks(self) -> tuple[RetrievedChunk, ...]:
        """Expose the ranked chunks under the name used by the other methods."""
        return self.chunks


class ContextualRAG:
    """Reuse local models across questions and retrieve from the current chunk index."""

    def __init__(
        self,
        conninfo: str = "",
        *,
        model_id: str = BORIS,
        device: str = "cpu",
    ) -> None:
        self.conninfo = conninfo
        self.generator = QuestionSummarizer(model_id, device=device)
        self.embedder = EmbeddingGemma(device=device)

    def expand_query(self, question: str) -> tuple[str, ...]:
        """Generate three distinct reformulations of the original question."""
        output = self.generator.generate_response(
            "Rewrite the financial question as three distinct filing search queries. "
            "Preserve the company, period and meaning. Return only three numbered lines.\n\n"
            "Example question: How much operating income did Contoso report for fiscal 2020?\n"
            "1. Contoso FY2020 operating income\n"
            "2. What was Contoso's operating profit for fiscal 2020?\n"
            "3. Contoso 2020 annual report income from operations\n\n"
            f"Question: {question}",
            continuation="1. ",
            max_new_tokens=320,
        )
        lines = re.findall(r"(?m)^\s*[123][.)]\s+(.+)$", output)
        variants = {}
        original = " ".join(question.casefold().split()).rstrip("?.")
        for candidate in lines:
            candidate = candidate.strip().strip('"')
            key = " ".join(candidate.casefold().split()).rstrip("?.")
            if key and key != original:
                variants.setdefault(key, candidate)
        if len(variants) < 3:
            logger.debug(
                "Query expansion produced %d distinct numbered rewrites. Filling remaining slots with fallback queries.",
                len(variants),
            )
            subject = question.rstrip("?.")
            for qualifier in ("annual filing", "financial statements", "reported results"):
                candidate = f"{qualifier}: {subject}"
                variants.setdefault(candidate.casefold(), candidate)
        return tuple(list(variants.values())[:3])

    def retrieve(
        self, queries: tuple[str, ...], *, k: int = 20, dataset: str | None = None,
        filing_name: str | None = None,
    ) -> tuple[RetrievedChunk, ...]:
        """Rank chunks with dense cosine search and BM25 under one database snapshot."""
        if k < 1 or not queries or any(not query.strip() for query in queries):
            raise ValueError("Provide nonblank queries and a positive k.")
        vectors = self.embedder.embed_queries(queries)
        where, params = chunk_scope(dataset, filing_name)
        with db_utils.connect(self.conninfo) as connection:
            connection.isolation_level = IsolationLevel.REPEATABLE_READ
            connection.read_only = True
            with connection.cursor(name="contextual_rag_bm25") as cursor:
                cursor.execute(
                    f"""
                    SELECT embedding_chunk_id,
                           concat_ws(E'\\n', small_contextual_summary ->> %s,
                                     document_name, chunk_text)
                    FROM rag.chunk_embeddings {where}
                    """,
                    (self.generator.model_id, *params),
                )
                sparse = bm25_rankings(cursor, queries, k=k)

            scores: dict[UUID, float] = defaultdict(float)
            for vector, lexical_ids in zip(vectors, sparse, strict=True):
                dense = read_similar_chunks(
                    connection, vector, where=where, params=params, k=k,
                )
                # Sum reciprocal rank contributions within each query and across queries.
                for ranking in ([row["embedding_chunk_id"] for row in dense], lexical_ids):
                    for rank, chunk_id in enumerate(ranking, start=1):
                        scores[chunk_id] += 1 / (60 + rank)

            ranked_ids = sorted(scores, key=lambda key: (-scores[key], key))[:k]
            if not ranked_ids:
                return ()
            rows = db_utils.read(
                connection,
                """
                SELECT embedding_chunk_id, dataset_name, document_name, page_number,
                       chunk_index, chunk_text, "table",
                       coalesce(small_contextual_summary ->> %s, '') AS contextual_summary
                FROM rag.chunk_embeddings
                WHERE embedding_chunk_id = ANY(%s)
                """,
                (self.generator.model_id, ranked_ids),
            )
        by_id = {row["embedding_chunk_id"]: row for row in rows}
        return tuple(RetrievedChunk(**by_id[key], score=scores[key]) for key in ranked_ids)

    def run(
        self, question: str, *, k: int = 20, dataset: str | None = None,
        filing_name: str | None = None, reference_answer: str | None = None,
        evidence_pages: Sequence[tuple[str, int]] | None = None,
        reference_passages: Sequence[str] | None = None,
    ) -> ContextualRAGResult:
        """Answer the question and score the timed run against optional benchmark annotations."""
        question = question.strip()
        if not question or k < 1:
            raise ValueError("Provide a nonblank question and a positive k.")
        if evidence_pages is not None and dataset not in (None, "financebench"):
            raise ValueError("Gold evidence pages are supported for FinanceBench.")
        if reference_passages is not None and dataset not in (None, "finder"):
            raise ValueError("Gold reference passages are supported for FinDER.")
        if evidence_pages is not None and reference_passages is not None:
            raise ValueError("Provide one type of gold retrieval evidence per question.")

        timings = {}
        start = perf_counter()
        expansions = self.expand_query(question)
        timings["query_expansion"] = latency(start, perf_counter())
        start = perf_counter()
        chunks = self.retrieve(
            (question, *expansions), k=k, dataset=dataset, filing_name=filing_name,
        )
        timings["chunk_retrieval"] = latency(start, perf_counter())
        start = perf_counter()
        answer = self._answer(question, chunks) if chunks else "No indexed evidence was retrieved."
        timings["answer_generation"] = latency(start, perf_counter())
        start = perf_counter()
        scores = evaluate_answer_and_retrieval(
            question, answer, chunks, reference_answer, evidence_pages, reference_passages,
        )
        timings["evaluation"] = latency(start, perf_counter())
        return ContextualRAGResult(question, expansions, chunks, answer, scores, timings, filing_name, dataset)

    def _answer(self, question: str, chunks: tuple[RetrievedChunk, ...]) -> str:
        """Generate an evidence-grounded answer within the model context budget."""
        return generate_chunk_answer(self.generator, question, chunks)


def chunk_scope(dataset: str | None, filing_name: str | None) -> tuple[str, tuple[str, ...]]:
    """Build parameterized optional dataset and filing filters for chunk searches."""
    filters = [
        (column, value)
        for column, value in (("dataset_name", dataset), ("document_name", filing_name))
        if value is not None
    ]
    where = " WHERE " + " AND ".join(f"{column} = %s" for column, _ in filters) if filters else ""
    return where, tuple(value for _, value in filters)


def generate_chunk_answer(
    generator: QuestionSummarizer, question: str, chunks: tuple[RetrievedChunk, ...],
) -> str:
    """Generate an answer from excerpts and tables that fit the model context."""
    if not chunks:
        return "No indexed evidence was retrieved."
    tokenizer = generator.tokenizer
    evidence = []
    for chunk in chunks:
        passage = chunk.chunk_text
        if chunk.contextual_summary:
            passage += f"\nFiling context: {chunk.contextual_summary}"
        if chunk.table:
            passage += f"\nPage tables: {json.dumps(chunk.table, ensure_ascii=False)}"
        label = f"[{len(evidence) + 1}] {chunk.document_name}, page index {chunk.page_number}"
        tokens = tokenizer.encode(passage, add_special_tokens=False, verbose=False)
        evidence.append((label, tokens))

    def prompt(limit: int) -> str:
        """Format the numbered excerpts with a per-source token limit."""
        passages = [
            f"{label}\n{tokenizer.decode(tokens[:limit])}"
            for label, tokens in reversed(evidence)
        ]
        return (
            "Filing evidence:\n" + "\n\n".join(passages)
            + f"\n\nQuestion: {question}\n"
            "Answer using only the filing evidence. Preserve dates, amounts and units. "
            "Cite source numbers in brackets. Say if the evidence is insufficient."
        )

    continuation = "Answer: "
    reserve = 384
    # Fit ranked source excerpts into the generator context using its exact prompt tokenizer.
    while evidence and not generator.response_fits(prompt(24), continuation, reserve):
        evidence.pop()
    if not evidence:
        raise ValueError("The question and a source excerpt exceed the answer context budget.")
    lower, upper = 24, max(len(tokens) for _, tokens in evidence)
    while lower < upper:
        middle = (lower + upper + 1) // 2
        if generator.response_fits(prompt(middle), continuation, reserve):
            lower = middle
        else:
            upper = middle - 1
    answer = generator.generate_response(
        prompt(lower), continuation=continuation, max_new_tokens=reserve
    )
    return answer.removeprefix(continuation).strip() or "The model produced no answer."


def run_baseline_cli(pipeline_type, description: str) -> None:
    """Parse baseline options, run the selected pipeline, and serialize its result."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("question")
    parser.add_argument("--dbname", default="")
    parser.add_argument("--dataset")
    parser.add_argument("--document")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--model", choices=(BORIS, GPT_X3), default=BORIS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reference-answer")
    parser.add_argument("--evidence-page", action="append", nargs=2, metavar=("DOCUMENT", "PAGE"))
    parser.add_argument("--reference-passage", action="append")
    args = parser.parse_args()

    evidence_pages = None
    if args.evidence_page is not None:
        try:
            evidence_pages = [(document, int(page)) for document, page in args.evidence_page]
        except ValueError:
            parser.error("--evidence-page requires an integer page index.")
        if any(page < 0 for _, page in evidence_pages):
            parser.error("--evidence-page requires a nonnegative page index.")
        if args.dataset not in (None, "financebench") or args.reference_passage is not None:
            parser.error("--evidence-page requires FinanceBench evidence only.")
    if args.reference_passage is not None and args.dataset not in (None, "finder"):
        parser.error("--reference-passage requires FinDER evidence.")

    from psycopg.conninfo import make_conninfo

    conninfo = make_conninfo(dbname=args.dbname) if args.dbname else ""
    pipeline = pipeline_type(conninfo, model_id=args.model, device=args.device)
    result = pipeline.run(
        args.question, k=args.top_k, dataset=args.dataset, filing_name=args.document,
        reference_answer=args.reference_answer, evidence_pages=evidence_pages,
        reference_passages=args.reference_passage,
    )
    payload = asdict(result)
    if "chunks" in payload:
        payload["retrieved_chunks"] = payload["chunks"]
    print(json.dumps(payload, default=str, ensure_ascii=False))


def main() -> None:
    """Run contextual retrieval and optional benchmark evaluation from the CLI."""
    run_baseline_cli(ContextualRAG, "Run the contextual RAG baseline.")


if __name__ == "__main__":
    main()
