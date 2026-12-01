"""Shared cosine similarity ranking for dense retrieval."""

import json

from fin_retrieval.utils import db_utils

def read_similar_chunks(connection, vector, *, where, params, k):
    """Read top chunks by cosine similarity clamped to [0, 1], with zero for undefined cosine."""
    return db_utils.read(
        connection,
        f"""
        SELECT embedding_chunk_id, dataset_name, document_name, page_number,
               chunk_index, chunk_text, "table", '' AS contextual_summary,
               least(1.0, greatest(0.0, nullif(
                   1.0 - (chunk_embedding OPERATOR(public.<=>) %s::public.vector),
                   'NaN'::double precision
               ))) AS score
        FROM rag.chunk_embeddings {where}
        ORDER BY score DESC, embedding_chunk_id
        LIMIT %s
        """,
        (json.dumps(vector.tolist()), *params, k),
    )
