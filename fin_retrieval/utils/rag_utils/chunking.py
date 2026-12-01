"""Build the contextual chunk index from parsed FinanceBench and FinDER pages."""

import argparse
import json
import logging
import re
from uuid import NAMESPACE_URL, uuid5

from psycopg.errors import UndefinedColumn, UndefinedFunction
from psycopg.types.json import Jsonb

from fin_retrieval.src.models import BORIS, EMBEDDING_DIMENSION, GPT_X3, EmbeddingGemma, QuestionSummarizer
from fin_retrieval.utils import db_utils

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
SUMMARY_MODELS = (GPT_X3, BORIS)
FILING_TERMS = re.compile(
    r"\b(?:revenue|earnings|income|assets|liabilities|cash flow|operating|"
    r"segment|fiscal|dividend|debt|risk|acquisition)\b|\$\s*\d", re.IGNORECASE
)
logger = logging.getLogger(__name__)

CREATE_TABLE = f"""
CREATE TABLE IF NOT EXISTS rag.chunk_embeddings (
    dataset_name text NOT NULL,
    document_name text NOT NULL,
    page_number integer NOT NULL CHECK (page_number >= 0),
    chunk_index integer NOT NULL CHECK (chunk_index >= 0),
    chunk_text text NOT NULL,
    chunk_embedding public.vector({EMBEDDING_DIMENSION}) NOT NULL,
    small_contextual_summary jsonb NOT NULL CHECK (
        jsonb_typeof(small_contextual_summary) = 'object'
        AND jsonb_typeof(small_contextual_summary -> '{GPT_X3}') IS NOT DISTINCT FROM 'string'
        AND jsonb_typeof(small_contextual_summary -> '{BORIS}') IS NOT DISTINCT FROM 'string'
    ),
    "table" jsonb,
    embedding_chunk_id uuid PRIMARY KEY,
    UNIQUE (dataset_name, document_name, page_number, chunk_index)
)
"""

INSERT_CHUNKS = """
INSERT INTO rag.chunk_embeddings (
    dataset_name, document_name, page_number, chunk_index,
    chunk_text, chunk_embedding, small_contextual_summary, "table", embedding_chunk_id
) VALUES (%s, %s, %s, %s, %s, %s::public.vector, %s, %s, %s)
"""


def create_chunk_table(connection) -> None:
    """Create the target table in the caller's transaction."""
    db_utils.create(connection, CREATE_TABLE)
    try:
        db_utils.read(connection, "SELECT embedding_chunk_id, jsonb_typeof(small_contextual_summary) FROM rag.chunk_embeddings LIMIT 0")
    except (UndefinedColumn, UndefinedFunction) as error:
        raise ValueError("rag.chunk_embeddings still has the old schema; recreate it before loading") from error


def _document_chunks(pages, tokenizer):
    from langchain_text_splitters.base import Tokenizer, split_text_on_tokens

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False, verbose=False)

    def decode(token_ids):
        return tokenizer.decode(token_ids, clean_up_tokenization_spaces=False)

    splitter = Tokenizer(
        chunk_overlap=CHUNK_OVERLAP, tokens_per_chunk=CHUNK_SIZE, encode=encode, decode=decode
    )

    for page in pages:
        chunks = split_text_on_tokens(text=page["text"], tokenizer=splitter)
        for index, chunk in enumerate(chunks):
            if chunk.strip():
                yield page, index, chunk


def _filing_context(chunks, tokenizer) -> str:
    """Consider all chunks and select evidence from throughout the filing."""
    texts = [chunk for _, _, chunk in chunks]
    sections = min(len(texts), 12)
    budget = 1200 // sections
    excerpts = []
    for section in range(sections):
        start = section * len(texts) // sections
        end = (section + 1) * len(texts) // sections
        representative = max(
            texts[start:end],
            key=lambda text: len({match.lower() for match in FILING_TERMS.findall(text)}),
        )
        ids = tokenizer.encode(representative, add_special_tokens=False, verbose=False)
        excerpts.append(tokenizer.decode(ids[:budget]).strip())
    return "\n\n".join(excerpts)


def _embedding_rows(chunks, summaries, embedder, batch_size):
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        vectors = embedder.embed_documents(
            [chunk for _, _, chunk in batch],
            batch_size=batch_size,
        )
        for (page, index, chunk), vector in zip(batch, vectors, strict=True):
            key = (page["dataset_name"], page["document_name"], page["page_number"], index)
            embedding_id = uuid5(NAMESPACE_URL, json.dumps(("fin_retrieval", *key)))
            yield (
                *key, chunk, json.dumps(vector.tolist(), allow_nan=False), Jsonb(summaries),
                Jsonb(page["table"]) if page["table"] else None, embedding_id,
            )


def build_chunk_embeddings(
    conninfo: str = "",
    *,
    dataset_name: str | None = None,
    document_name: str | None = None,
    device: str = "cpu",
    batch_size: int = 32,
    resume: bool = False,
    shard_count: int = 1,
    shard_index: int = 0,
) -> int:
    """Read raw pages, embed contextualized chunks, and save them per filing."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if not 0 <= shard_index < shard_count:
        raise ValueError("shard_index must be between zero and shard_count minus one")

    with db_utils.connect(conninfo, autocommit=True) as connection:
        with connection.transaction():
            db_utils.read(connection, "SELECT pg_advisory_xact_lock(hashtext('rag.chunk_embeddings'))")
            create_chunk_table(connection)
        embedder = EmbeddingGemma(device=device)
        summarizers = {
            model: QuestionSummarizer(model, device=device) for model in SUMMARY_MODELS
        }
        tokenizer = summarizers[GPT_X3].tokenizer
        documents = db_utils.read(
            connection,
            """
            SELECT DISTINCT source.dataset_name, source.document_name
            FROM rag.financebench_finder_raw AS source
            WHERE (%(dataset_name)s::text IS NULL OR source.dataset_name = %(dataset_name)s)
              AND (%(document_name)s::text IS NULL OR source.document_name = %(document_name)s)
              AND mod(
                  hashtextextended(source.dataset_name || ':' || source.document_name, 0)
                      & 9223372036854775807,
                  %(shard_count)s
              ) = %(shard_index)s
              AND (NOT %(resume)s OR NOT EXISTS (
                  SELECT 1 FROM rag.chunk_embeddings AS indexed
                  WHERE indexed.dataset_name = source.dataset_name
                    AND indexed.document_name = source.document_name
              ))
            ORDER BY dataset_name, document_name
            """,
            {
                "dataset_name": dataset_name, "document_name": document_name, "resume": resume,
                "shard_count": shard_count, "shard_index": shard_index,
            },
        )

        count = 0
        for number, document in enumerate(documents, start=1):
            pages = db_utils.read(
                connection,
                """
                SELECT dataset_name, document_name, page_number, text, "table"
                FROM rag.financebench_finder_raw
                WHERE dataset_name = %(dataset_name)s AND document_name = %(document_name)s
                ORDER BY page_number
                """,
                document,
            )
            if not pages:
                continue
            chunks = list(_document_chunks(pages, tokenizer))
            with connection.transaction():
                # Serialize replacement of the same filing if two jobs overlap.
                db_utils.read(
                    connection,
                    """
                    SELECT pg_advisory_xact_lock(
                        hashtextextended('rag.chunk_embeddings:' ||
                            %(dataset_name)s || ':' || %(document_name)s, 0)
                    )
                    """,
                    document,
                )
                existing = db_utils.read(
                    connection,
                    """
                    SELECT small_contextual_summary
                    FROM rag.chunk_embeddings
                    WHERE dataset_name = %(dataset_name)s AND document_name = %(document_name)s
                    ORDER BY page_number, chunk_index
                    LIMIT 1
                    """,
                    document,
                )
                if resume and existing:
                    continue

                summaries = existing[0]["small_contextual_summary"] if existing else {}
                if chunks and not summaries:
                    context = _filing_context(chunks, tokenizer)
                    summaries = {
                        model: summarizer.summarize_document(document["document_name"], context)
                        for model, summarizer in summarizers.items()
                    }

                db_utils.delete(connection, "rag", "chunk_embeddings", document)
                if chunks:
                    db_utils.write(
                        connection, INSERT_CHUNKS,
                        _embedding_rows(
                            chunks, summaries, embedder, batch_size,
                        ),
                    )
            row_count = len(chunks)
            count += row_count
            logger.info(
                "Committed %s/%s %s/%s (%s embedding rows, %s total)",
                number, len(documents), document["dataset_name"], document["document_name"],
                row_count, count,
            )

    return count


def main() -> None:
    from psycopg.conninfo import make_conninfo

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dbname")
    parser.add_argument("--dataset-name", choices=("financebench", "finder"))
    parser.add_argument("--document-name")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--resume", action="store_true", help="Skip filings already indexed")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    conninfo = make_conninfo(dbname=args.dbname) if args.dbname else ""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        count = build_chunk_embeddings(
            conninfo,
            dataset_name=args.dataset_name,
            document_name=args.document_name,
            device=args.device,
            batch_size=args.batch_size,
            resume=args.resume,
            shard_count=args.shard_count,
            shard_index=args.shard_index,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved {count:,} embedding rows to rag.chunk_embeddings")


if __name__ == "__main__":
    main()
