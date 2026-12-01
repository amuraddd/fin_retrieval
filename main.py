"""Run the financial RAG benchmark and persist each result in PostgreSQL."""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
import socket
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import urlparse
from uuid import UUID, uuid4

from neo4j import GraphDatabase
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb

from fin_retrieval import financebench, finder
from fin_retrieval.src.methods.contextual_rag import ContextualRAG
from fin_retrieval.src.methods.graph_rag import GraphRAG
from fin_retrieval.src.methods.knowledge_anchor_graph_rag import KnowledgeAnchorGraphRAG
from fin_retrieval.src.methods.vanilla_rag import VanillaRAG, retrieve_dense_chunks
from fin_retrieval.src.models import BORIS, GPT_X3
from fin_retrieval.utils import db_utils
from fin_retrieval.utils.rag_utils.openai_judge import JUDGE_MODEL


from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger(__name__)
PIPELINES = {
    "vanilla_rag": VanillaRAG,
    "contextual_rag": ContextualRAG,
    "graph_rag": GraphRAG,
    "knowledge_anchor_graph_rag": KnowledgeAnchorGraphRAG,
}
GRAPH_PIPELINES = {"graph_rag", "knowledge_anchor_graph_rag"}
LOCAL_NEO4J_RUNTIME = Path(__file__).resolve().parent / "data" / "neo4j" / "runtime"
CREATE_RESULTS = """
CREATE TABLE IF NOT EXISTS rag.results (
    run_id uuid NOT NULL DEFAULT gen_random_uuid(),
    dataset text NOT NULL,
    question_id text NOT NULL,
    pipeline text NOT NULL,
    model text NOT NULL,
    judge_model text NOT NULL,
    top_k integer NOT NULL,
    entity_k integer NOT NULL,
    question text NOT NULL,
    filing_name text NOT NULL,
    answer text NOT NULL,
    chunk_ids jsonb NOT NULL,
    retrieved_entities jsonb NOT NULL,
    expanded_queries jsonb NOT NULL,
    metrics jsonb NOT NULL,
    timings jsonb NOT NULL,
    date_time timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (dataset, question_id, pipeline, model, judge_model, top_k, entity_k)
)
"""
ADD_RUN_ID = """
ALTER TABLE rag.results
ADD COLUMN IF NOT EXISTS run_id uuid NOT NULL DEFAULT gen_random_uuid()
"""
INDEX_RUN_ID = """
CREATE UNIQUE INDEX IF NOT EXISTS results_run_id_idx ON rag.results (run_id)
"""
WRITE_RESULT = """
INSERT INTO rag.results (
    run_id, dataset, question_id, pipeline, model, judge_model, top_k, entity_k,
    question, filing_name, answer, chunk_ids, retrieved_entities, expanded_queries, metrics, timings
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (dataset, question_id, pipeline, model, judge_model, top_k, entity_k)
DO UPDATE SET run_id = EXCLUDED.run_id, question = EXCLUDED.question, filing_name = EXCLUDED.filing_name,
    answer = EXCLUDED.answer, chunk_ids = EXCLUDED.chunk_ids,
    retrieved_entities = EXCLUDED.retrieved_entities, expanded_queries = EXCLUDED.expanded_queries,
    metrics = EXCLUDED.metrics, timings = EXCLUDED.timings, date_time = clock_timestamp()
"""


@dataclass(frozen=True)
class BenchmarkQuestion:
    """A benchmark question and the available filing and gold evidence annotations."""

    dataset: str
    id: str
    text: str
    reference_answer: str
    filing_name: str | None = None
    evidence_pages: tuple[tuple[str, int], ...] | None = None
    reference_passages: tuple[str, ...] | None = None


def load_questions(data_dir: Path, datasets: list[str], limit: int | None) -> list[BenchmarkQuestion]:
    """Load the selected local benchmark releases and preserve their evaluation labels."""
    questions = []
    if "financebench" in datasets:
        rows = financebench.load_questions(data_dir / "financebench" / financebench.QUESTIONS_FILE)
        questions.extend(
            BenchmarkQuestion(
                "financebench", row["financebench_id"], row["question"], row["answer"],
                filing_name=row["doc_name"],
                evidence_pages=tuple(
                    (evidence["doc_name"], evidence["evidence_page_num"])
                    for evidence in row["evidence"]
                ),
            )
            for row in rows[:limit]
        )
    if "finder" in datasets:
        rows = finder.load_questions(data_dir / "finder" / finder.QUESTIONS_FILE)
        questions.extend(
            BenchmarkQuestion(
                "finder", row["_id"], row["text"], row["answer"],
                reference_passages=tuple(row["references"]),
            )
            for row in rows[:limit]
        )
    return questions


def write_result(
    connection, question_id: str, method: str, model: str, top_k: int, entity_k: int, result,
    *, run_id: UUID,
) -> None:
    """Persist one execution UUID with the ranked chunk IDs and JSON benchmark outputs."""
    connection.execute(
        WRITE_RESULT,
        (
            run_id, result.dataset, question_id, method, model, JUDGE_MODEL, top_k, entity_k,
            result.question, result.filing_name, result.answer,
            Jsonb([str(chunk.embedding_chunk_id) for chunk in result.retrieved_chunks]),
            Jsonb([asdict(entity) for entity in result.retrieved_entities]),
            Jsonb(getattr(result, "expanded_queries", ())),
            Jsonb(result.metrics), Jsonb(result.timings),
        ),
    )


PipelineJobs = dict[str, list[tuple[BenchmarkQuestion, int]]]


def plan_pending_runs(args, connection, questions: list[BenchmarkQuestion]) -> dict[str, PipelineJobs]:
    """Read saved results once and build the remaining work for each pipeline."""
    completed = set()
    if questions and not args.rerun:
        completed = {
            (row["pipeline"], row["model"], row["dataset"], row["question_id"], row["top_k"])
            for row in db_utils.read(
                connection,
                """
                SELECT pipeline, model, dataset, question_id, top_k FROM rag.results
                WHERE pipeline = ANY(%s) AND model = ANY(%s) AND judge_model = %s
                  AND dataset = ANY(%s) AND top_k = ANY(%s)
                  AND entity_k = CASE WHEN pipeline = ANY(%s) THEN %s ELSE 0 END
                """,
                (args.pipeline, args.model, JUDGE_MODEL, sorted({q.dataset for q in questions}),
                 args.top_k, sorted(GRAPH_PIPELINES), args.entity_k),
            )
        }

    jobs = {}
    for method in args.pipeline:
        model_jobs = {}
        for model in args.model:
            pending = [
                (question, top_k)
                for question in questions
                for top_k in args.top_k
                if (method, model, question.dataset, question.id, top_k) not in completed
            ]
            if pending:
                model_jobs[model] = pending
        if model_jobs:
            jobs[method] = model_jobs
    return jobs


def run_pipeline(args, connection, driver, method: str, jobs: PipelineJobs) -> int:
    """Run one pipeline serially, reusing its FinDER filing routes across models."""
    failures = 0
    routed_filings = {}
    graph_method = method in GRAPH_PIPELINES
    entity_k = args.entity_k if graph_method else 0
    for model, pending in jobs.items():
        pipeline_type = PIPELINES[method]
        if graph_method:
            pipeline = pipeline_type(
                driver, args.conninfo, database=args.neo4j_database,
                model_id=model, device=args.device, n_gpu_layers=args.gpu_layers, n_threads=1,
            )
        else:
            pipeline = pipeline_type(args.conninfo, model_id=model, device=args.device)

        with closing(pipeline) if graph_method else nullcontext(pipeline):
            for question, top_k in pending:
                run_id = uuid4()
                try:
                    filing = question.filing_name
                    if filing is None:
                        if question.id not in routed_filings:
                            [vector] = pipeline.embedder.embed_queries([question.text])
                            ranked = retrieve_dense_chunks(
                                args.conninfo, vector, k=1, dataset=question.dataset, filing_name=None,
                            )
                            if not ranked:
                                raise ValueError("FinDER filing routing found no indexed chunks.")
                            routed_filings[question.id] = ranked[0].document_name
                        filing = routed_filings[question.id]

                    retrieval_options = {"entity_k": entity_k} if graph_method else {}
                    result = pipeline.run(
                        question.text, dataset=question.dataset, filing_name=filing,
                        k=top_k, reference_answer=question.reference_answer,
                        evidence_pages=question.evidence_pages,
                        reference_passages=question.reference_passages, **retrieval_options,
                    )
                    write_result(
                        connection, question.id, method, model, top_k, entity_k, result,
                        run_id=run_id,
                    )
                    logger.info("Saved %s %s %s %s top_k=%d run_id=%s", method, model, question.dataset, question.id, top_k, run_id)
                except Exception:
                    logger.exception("Failed %s %s %s %s top_k=%d run_id=%s", method, model, question.dataset, question.id, top_k, run_id)
                    failures += 1
        del pipeline
    return failures


def start_local_neo4j(uri: str) -> None:
    """Start the project's existing Neo4j instance if its Bolt port is down."""
    endpoint = urlparse(uri)
    if endpoint.hostname not in {"localhost", "127.0.0.1"} or endpoint.port not in {None, 7687}:
        return

    try:
        with socket.create_connection((endpoint.hostname, 7687), timeout=1):
            return
    except ConnectionRefusedError:
        pass

    server = LOCAL_NEO4J_RUNTIME / "server"
    launcher = server / "bin" / "neo4j"
    if not launcher.is_file():
        raise RuntimeError(f"Local Neo4j is down and its launcher is missing at {launcher}.")

    env = os.environ.copy()
    env.update(NEO4J_HOME=str(server), NEO4J_CONF=str(server / "conf"))
    bundled_java = LOCAL_NEO4J_RUNTIME / "java" / "zulu-21.jdk" / "Contents" / "Home"
    if (bundled_java / "bin" / "java").is_file():
        env["JAVA_HOME"] = str(bundled_java)
    logger.info("Starting local Neo4j from %s", server)
    try:
        subprocess.run([str(launcher), "start"], env=env, check=True, timeout=120)
        deadline = monotonic() + 10
        while True:
            try:
                with socket.create_connection((endpoint.hostname, 7687), timeout=1):
                    return
            except ConnectionRefusedError:
                if monotonic() >= deadline:
                    raise
                sleep(0.25)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Local Neo4j startup failed. Check {server / 'logs' / 'neo4j.log'}.") from exc


def pipeline_worker(args, method: str, jobs: PipelineJobs, cpu: int | None) -> int:
    """Own the models and connections for one pipeline in a fresh process."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(processName)s %(levelname)s %(message)s")
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})

    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    graph_context = (
        GraphDatabase.driver(
            args.neo4j_uri, auth=(args.neo4j_user, os.environ["NEO4J_PASSWORD"]),
        )
        if method in GRAPH_PIPELINES else nullcontext()
    )
    with graph_context as driver, db_utils.connect(args.conninfo, autocommit=True) as connection:
        logger.info("Running %s with one CPU thread", method)
        return run_pipeline(args, connection, driver, method, jobs)


def run_benchmark(args, jobs: dict[str, PipelineJobs]) -> int:
    """Start one process per pipeline with pending work and collect failures."""
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    if len(cpus) < len(jobs):
        cpus = [None] * len(jobs)

    failures = 0
    with ProcessPoolExecutor(
        max_workers=len(jobs),
        mp_context=multiprocessing.get_context("spawn"),
        max_tasks_per_child=1,
    ) as executor:
        workers = {
            executor.submit(pipeline_worker, args, method, model_jobs, cpu): method
            for (method, model_jobs), cpu in zip(jobs.items(), cpus)
        }
        for worker in as_completed(workers):
            try:
                failures += worker.result()
            except Exception:
                failures += 1
                logger.exception("Pipeline worker failed for %s", workers[worker])
    return failures


def main() -> int:
    """Parse experiment options and run the benchmark with per-result commits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dbname")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--dataset", choices=("financebench", "finder"), nargs="+")
    parser.add_argument("--pipeline", choices=tuple(PIPELINES), nargs="+")
    parser.add_argument("--model", choices=(BORIS, GPT_X3), nargs="+")
    parser.add_argument("--limit", type=int, help="Limit questions per selected dataset")
    parser.add_argument("--top-k", type=int, nargs="+", default=[10, 20], help="Chunk limits to benchmark (default: 10 20)")
    parser.add_argument("--entity-k", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--rerun", action="store_true", help="Recompute and update existing results")
    parser.add_argument("--neo4j-uri", default=os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    parser.add_argument("--neo4j-user", default=os.getenv("NEO4J_USER", "neo4j"))
    parser.add_argument("--neo4j-database", default=os.getenv("NEO4J_DATABASE", "neo4j"))
    args = parser.parse_args()
    if min(*args.top_k, args.entity_k) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Retrieval limits and --limit must be positive.")
    args.pipeline = list(dict.fromkeys(args.pipeline or PIPELINES))
    args.model = list(dict.fromkeys(args.model or (BORIS, GPT_X3)))
    args.top_k = list(dict.fromkeys(args.top_k))
    args.conninfo = make_conninfo(dbname=args.dbname) if args.dbname else ""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(processName)s %(levelname)s %(message)s")
    questions = load_questions(args.data_dir, args.dataset or ["financebench", "finder"], args.limit)
    with db_utils.connect(args.conninfo, autocommit=True) as connection:
        with connection.transaction():
            connection.execute(CREATE_RESULTS)
            connection.execute(ADD_RUN_ID)
            connection.execute(INDEX_RUN_ID)
        jobs = plan_pending_runs(args, connection, questions)
    if not jobs:
        logger.info("No pending benchmark runs.")
        return 0

    needs_graph = bool(GRAPH_PIPELINES.intersection(jobs))
    password = os.getenv("NEO4J_PASSWORD")
    if needs_graph and not password:
        parser.error("Set NEO4J_PASSWORD to run the graph pipelines.")
    if not os.getenv("OPENAI_API_KEY", "").strip():
        parser.error("Set OPENAI_API_KEY for GPT-4o answer correctness.")

    if needs_graph:
        try:
            start_local_neo4j(args.neo4j_uri)
        except (OSError, RuntimeError) as exc:
            logger.error("%s", exc)
            return 1
    failures = run_benchmark(args, jobs)
    if failures:
        logger.error("%d failures. Rerun the same command to retry missing results.", failures)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
