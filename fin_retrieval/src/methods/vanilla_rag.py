"""Dense retrieval and grounded generation over the raw financial filing chunks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter

from fin_retrieval.src.methods.contextual_rag import (
    RetrievedChunk,
    chunk_scope,
    generate_chunk_answer,
    run_baseline_cli,
)
from fin_retrieval.src.metrics import evaluate_answer_and_retrieval, latency
from fin_retrieval.src.models import BORIS, EmbeddingGemma, QuestionSummarizer
from fin_retrieval.utils import db_utils
from fin_retrieval.utils.rag_utils.similarity import read_similar_chunks


@dataclass(frozen=True)
class VanillaRAGResult:
    """Answer, ranked evidence, optional benchmark scores, and step timings."""

    answer: str
    question: str
    filing_name: str | None
    dataset: str | None
    retrieved_chunks: tuple[RetrievedChunk, ...]
    retrieved_entities: tuple[()]
    metrics: dict[str, float | None]
    timings: dict[str, float]


class VanillaRAG:
    """Answer the original question using only its dense chunk ranking."""

    def __init__(self, conninfo: str = "", *, model_id: str = BORIS, device: str = "cpu") -> None:
        """Load the shared local answer model and query embedder for repeated runs."""
        self.conninfo = conninfo
        self.generator = QuestionSummarizer(model_id, device=device)
        self.embedder = EmbeddingGemma(device=device)

    def retrieve_chunks(
        self, vector, *, k: int, dataset: str | None, filing_name: str | None,
    ) -> tuple[RetrievedChunk, ...]:
        """Read the top raw chunks by cosine similarity, breaking ties by chunk UUID."""
        return retrieve_dense_chunks(
            self.conninfo, vector, k=k, dataset=dataset, filing_name=filing_name,
        )

    def run(
        self, question: str, *, k: int = 20, dataset: str | None = None,
        filing_name: str | None = None, reference_answer: str | None = None,
        evidence_pages: Sequence[tuple[str, int]] | None = None,
        reference_passages: Sequence[str] | None = None,
    ) -> VanillaRAGResult:
        """Embed, retrieve, generate, and score the answer and ranking when gold data is supplied."""
        if not question.strip() or k < 1:
            raise ValueError("Provide a nonblank question and a positive k.")
        if evidence_pages is not None and dataset not in (None, "financebench"):
            raise ValueError("Gold evidence pages are supported for FinanceBench.")
        if reference_passages is not None and dataset not in (None, "finder"):
            raise ValueError("Gold reference passages are supported for FinDER.")
        if evidence_pages is not None and reference_passages is not None:
            raise ValueError("Provide one type of gold retrieval evidence per question.")

        timings = {}
        start = perf_counter()
        [vector] = self.embedder.embed_queries([question])
        timings["query_embedding"] = latency(start, perf_counter())
        start = perf_counter()
        chunks = self.retrieve_chunks(
            vector, k=k, dataset=dataset, filing_name=filing_name,
        )
        timings["chunk_retrieval"] = latency(start, perf_counter())
        start = perf_counter()
        answer = generate_chunk_answer(self.generator, question, chunks)
        timings["answer_generation"] = latency(start, perf_counter())
        start = perf_counter()
        scores = evaluate_answer_and_retrieval(
            question, answer, chunks, reference_answer, evidence_pages, reference_passages,
        )
        timings["evaluation"] = latency(start, perf_counter())
        return VanillaRAGResult(answer, question, filing_name, dataset, chunks, (), scores, timings)


def retrieve_dense_chunks(
    conninfo: str, vector, *, k: int, dataset: str | None, filing_name: str | None,
) -> tuple[RetrievedChunk, ...]:
    """Run the shared raw cosine lookup used by vanilla RAG and FinDER filing routing."""
    where, params = chunk_scope(dataset, filing_name)
    with db_utils.connect(conninfo) as connection:
        rows = read_similar_chunks(
            connection, vector, where=where, params=params, k=k,
        )
    return tuple(RetrievedChunk(**row) for row in rows)

def main() -> None:
    """Run the dense-only baseline and print the result as JSON."""
    run_baseline_cli(VanillaRAG, "Run the vanilla dense RAG baseline.")


if __name__ == "__main__":
    main()
