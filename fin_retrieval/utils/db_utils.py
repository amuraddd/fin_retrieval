"""PostgreSQL helpers using libpq connection settings and caller-owned transactions."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import psycopg
from psycopg import sql
from psycopg.rows import dict_row


def connect(conninfo: str = "", **settings: Any) -> psycopg.Connection:
    """Open a connection using a DSN or standard libpq environment variables."""
    return psycopg.connect(conninfo, **settings)


def read(
    connection: psycopg.Connection,
    query: str | sql.Composable,
    params: Sequence | Mapping | None = None,
) -> list[dict]:
    """Execute a parameterized query and return rows keyed by column name."""
    with connection.cursor(row_factory=dict_row) as cursor:
        cursor.execute(query, params)
        return cursor.fetchall()


def write(
    connection: psycopg.Connection,
    statement: str | sql.Composable,
    rows: Iterable[Sequence | Mapping],
) -> int:
    """Execute a parameterized write for each supplied row."""
    with connection.cursor() as cursor:
        cursor.executemany(statement, rows)
        return cursor.rowcount


def create(connection: psycopg.Connection, ddl: str | sql.Composable) -> None:
    """Execute caller-supplied DDL in the current transaction."""
    with connection.cursor() as cursor:
        cursor.execute(ddl)


def delete(
    connection: psycopg.Connection,
    schema: str,
    table: str,
    filters: Mapping[str, Any],
) -> int:
    """Delete rows matching all supplied column values and return the count."""
    if not filters:
        raise ValueError("At least one filter is required for delete")
    conditions = sql.SQL(" AND ").join(
        sql.SQL("{} IS NOT DISTINCT FROM %s").format(sql.Identifier(column))
        for column in filters
    )
    statement = sql.SQL("DELETE FROM {} WHERE {}").format(
        sql.Identifier(schema, table), conditions
    )
    with connection.cursor() as cursor:
        cursor.execute(statement, tuple(filters.values()))
        return cursor.rowcount
