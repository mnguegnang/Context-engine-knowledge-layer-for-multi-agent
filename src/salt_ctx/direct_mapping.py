"""Direct mapping of the SALT tables to RDF and OWL (blueprint STAGE 2.4.1).

Two sources, used for different layers:

* Instance data (ABox): W3C "A Direct Mapping of Relational Data to RDF" (Arenas et al., 2012),
  Section 3. Every row becomes a node whose IRI is built from its primary key; every non-NULL
  value becomes a literal triple; every foreign key whose columns are all non-NULL becomes a
  reference triple to the referenced row's node. NULL values produce no triple. SALT writes
  missing values as ``''``; with ``empty_string_is_missing`` they are treated as NULL.
* Schema (TBox): Sequeda, Arenas and Miranker (2012), "On directly mapping relational databases
  to RDF and OWL", Section 4.2. Each relation becomes an ``owl:Class``, each attribute an
  ``owl:DatatypeProperty`` with that class as domain, each foreign key an ``owl:ObjectProperty``
  from the referencing class (domain) to the referenced class (range). The IRIs are the W3C ones
  above, so schema and instances share one vocabulary. The ``rdfs:range`` of datatype properties
  is an extension: Sequeda et al. leave datatypes out; ranges follow R2RML Section 10.2.

Values are streamed from DuckDB in batches and written with pyoxigraph's streaming serialiser,
so the full data set (tens of millions of triples) is never held in memory.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Iterator
from pathlib import Path

import duckdb
import pyoxigraph as ox

from salt_ctx.config import OntologyConfig, RelationConfig

RDF_TYPE = ox.NamedNode("http://www.w3.org/1999/02/22-rdf-syntax-ns#type")
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
OWL = "http://www.w3.org/2002/07/owl#"
XSD = "http://www.w3.org/2001/XMLSchema#"
DCTERMS = "http://purl.org/dc/terms/"

RDFS_DOMAIN = ox.NamedNode(RDFS + "domain")
RDFS_RANGE = ox.NamedNode(RDFS + "range")
RDFS_COMMENT = ox.NamedNode(RDFS + "comment")
OWL_CLASS = ox.NamedNode(OWL + "Class")
OWL_ONTOLOGY = ox.NamedNode(OWL + "Ontology")
OWL_DATATYPE_PROPERTY = ox.NamedNode(OWL + "DatatypeProperty")
OWL_OBJECT_PROPERTY = ox.NamedNode(OWL + "ObjectProperty")
DCTERMS_SOURCE = ox.NamedNode(DCTERMS + "source")

XSD_TYPES = {
    "string": ox.NamedNode(XSD + "string"),
    "date": ox.NamedNode(XSD + "date"),
    "time": ox.NamedNode(XSD + "time"),
}

# Columns the relational layer adds for its own bookkeeping; they are not SALT data.
BOOKKEEPING_COLUMNS = frozenset({"source_file", "split"})

SOURCES = (
    "https://www.w3.org/TR/rdb-direct-mapping/",
    "https://arxiv.org/abs/1202.3667",
)


# --- IRIs (W3C Direct Mapping, Section 3) ------------------------------------------------------


def _is_iunreserved(ch: str) -> bool:
    """RFC 3987 ``iunreserved``: ALPHA / DIGIT / "-" / "." / "_" / "~" / ucschar."""
    if ch.isascii():
        return ch.isalnum() or ch in "-._~"
    cp = ord(ch)
    ranges = (
        (0xA0, 0xD7FF),
        (0xF900, 0xFDCF),
        (0xFDF0, 0xFFEF),
        *((0x10000 * k, 0x10000 * k + 0xFFFD) for k in range(1, 15)),
        (0xE1000, 0xEFFFD),
    )
    return any(lo <= cp <= hi for lo, hi in ranges)


def iri_safe(text: str) -> str:
    """Percent-encode every character that is not ``iunreserved`` (R2RML Section 7.3)."""
    return "".join(
        ch if _is_iunreserved(ch) else "".join(f"%{b:02X}" for b in ch.encode("utf-8"))
        for ch in text
    )


def table_iri(base: str, relation: str) -> ox.NamedNode:
    """W3C "table IRI": the percent-encoded table name."""
    return ox.NamedNode(base + iri_safe(relation))


def literal_property_iri(base: str, relation: str, column: str) -> ox.NamedNode:
    """W3C "literal property IRI": table name, "#", column name."""
    return ox.NamedNode(base + iri_safe(relation) + "#" + iri_safe(column))


def reference_property_iri(base: str, relation: str, columns: Iterable[str]) -> ox.NamedNode:
    """W3C "reference property IRI": table name, "#ref-", foreign-key columns joined by ";"."""
    return ox.NamedNode(
        base + iri_safe(relation) + "#ref-" + ";".join(iri_safe(c) for c in columns)
    )


def row_iri(base: str, relation: str, key_columns: Iterable[str], key_values: Iterable[str]) -> str:
    """W3C "row node" for a table with a primary key: ``Table/COL1=v1;COL2=v2``."""
    pairs = (f"{iri_safe(c)}={iri_safe(v)}" for c, v in zip(key_columns, key_values, strict=True))
    return base + iri_safe(relation) + "/" + ";".join(pairs)


# --- literals (R2RML Section 10.2, canonical lexical forms) ------------------------------------


def lexical_form(value: object, xsd_type: str) -> str:
    """Canonical XSD lexical form of a DuckDB value.

    ``date``: the value must be a date, or a timestamp at midnight (SALT stores creation dates as
    timestamps). ``time``: UTC is written ``Z``, other offsets ``+hh:mm``; zero microseconds are
    dropped. Anything else is written as text.

    Raises:
        ValueError: for a timestamp that is not at midnight, or a value of the wrong kind.
    """
    if xsd_type == "date":
        if isinstance(value, dt.datetime):
            if value.time() != dt.time(0):
                raise ValueError(f"timestamp {value} is not a whole date")
            return value.date().isoformat()
        if isinstance(value, dt.date):
            return value.isoformat()
        raise ValueError(f"not a date: {value!r}")
    if xsd_type == "time":
        if not isinstance(value, dt.time):
            raise ValueError(f"not a time: {value!r}")
        text = value.replace(tzinfo=None).isoformat(timespec="seconds")
        if value.microsecond:
            text += f".{value.microsecond:06d}".rstrip("0")
        offset = value.utcoffset()
        if offset is None:
            return text
        if offset == dt.timedelta(0):
            return text + "Z"
        sign = "+" if offset > dt.timedelta(0) else "-"
        minutes = abs(int(offset.total_seconds())) // 60
        return f"{text}{sign}{minutes // 60:02d}:{minutes % 60:02d}"
    return str(value)


# --- the schema layer (Sequeda et al. 2012, Section 4.2) ---------------------------------------


def schema_triples(
    base: str,
    relation: str,
    rel: RelationConfig,
    columns: list[str],
    datatypes: dict[str, str],
) -> list[ox.Triple]:
    """OWL triples for 1 relation: its class, 1 datatype property per column, 1 object property
    per foreign key."""
    cls = table_iri(base, relation)
    triples = [ox.Triple(cls, RDF_TYPE, OWL_CLASS)]
    for col in columns:
        prop = literal_property_iri(base, relation, col)
        triples += [
            ox.Triple(prop, RDF_TYPE, OWL_DATATYPE_PROPERTY),
            ox.Triple(prop, RDFS_DOMAIN, cls),
            ox.Triple(prop, RDFS_RANGE, XSD_TYPES[datatypes.get(col, "string")]),
        ]
    for fk in rel.foreign_keys:
        prop = reference_property_iri(base, relation, fk.columns)
        triples += [
            ox.Triple(prop, RDF_TYPE, OWL_OBJECT_PROPERTY),
            ox.Triple(prop, RDFS_DOMAIN, cls),
            ox.Triple(prop, RDFS_RANGE, table_iri(base, fk.references)),
        ]
    return triples


def is_missing(value: object, cfg: OntologyConfig) -> bool:
    """NULL is always missing; so is ``''`` when ``cfg.empty_string_is_missing`` is set."""
    return value is None or (cfg.empty_string_is_missing and value == "")


def _missing_sql(column: str, text_columns: set[str], cfg: OntologyConfig) -> str:
    """SQL condition that is true when ``column`` holds a missing value (see :func:`is_missing`)."""
    if cfg.empty_string_is_missing and column in text_columns:
        return f"({column} IS NULL OR {column} = '')"
    return f"{column} IS NULL"


def text_columns(con: duckdb.DuckDBPyConnection, table: str) -> set[str]:
    """Columns of ``table`` whose SQL type is text (VARCHAR)."""
    rows = con.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_name = ? AND data_type = 'VARCHAR'",
        [table],
    ).fetchall()
    return {r[0] for r in rows}


def data_columns(con: duckdb.DuckDBPyConnection, table: str) -> list[str]:
    """The SALT columns of a loaded table, in table order, without bookkeeping columns."""
    rows = con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name = ? "
        "ORDER BY ordinal_position",
        [table],
    ).fetchall()
    return [r[0] for r in rows if r[0] not in BOOKKEEPING_COLUMNS]


def tbox_triples(con: duckdb.DuckDBPyConnection, cfg: OntologyConfig) -> list[ox.Triple]:
    """The whole schema layer: an ontology header, then :func:`schema_triples` per relation."""
    onto = ox.NamedNode(cfg.base_iri + "direct")
    triples = [
        ox.Triple(onto, RDF_TYPE, OWL_ONTOLOGY),
        ox.Triple(
            onto,
            RDFS_COMMENT,
            ox.Literal(
                "Direct mapping of the SALT tables. Instance IRIs: W3C Direct Mapping, Section 3. "
                "OWL layer: Sequeda, Arenas and Miranker (2012), Section 4.2; datatype ranges "
                "(R2RML Section 10.2) are an extension."
            ),
        ),
        *(ox.Triple(onto, DCTERMS_SOURCE, ox.NamedNode(s)) for s in SOURCES),
    ]
    for name, rel in cfg.relations.items():
        cols = data_columns(con, rel.table)
        triples += schema_triples(cfg.base_iri, name, rel, cols, dict(cfg.column_datatypes))
    return triples


# --- the instance layer (W3C Direct Mapping, Section 3) ----------------------------------------


def relation_triples(
    con: duckdb.DuckDBPyConnection, cfg: OntologyConfig, name: str, limit: int | None = None
) -> Iterator[ox.Triple]:
    """Stream the row graphs of 1 relation: type, literal and reference triples.

    Rows are read in primary-key order, ``cfg.batch_rows`` at a time. ``limit`` caps the number of
    rows, for dry runs.
    """
    base, rel = cfg.base_iri, cfg.relations[name]
    cols = data_columns(con, rel.table)
    pos = {c: i for i, c in enumerate(cols)}
    key_idx = [pos[c] for c in rel.primary_key]
    cls = table_iri(base, name)
    literal_props = [literal_property_iri(base, name, c) for c in cols]
    types = [cfg.column_datatypes.get(c, "string") for c in cols]
    refs = [
        (
            reference_property_iri(base, name, fk.columns),
            [pos[c] for c in fk.columns],
            fk.references,
            cfg.relations[fk.references].primary_key,
        )
        for fk in rel.foreign_keys
    ]
    order = ", ".join(rel.primary_key)
    sql = f"SELECT {', '.join(cols)} FROM {rel.table} ORDER BY {order}"  # nosec B608
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    cursor = con.execute(sql)
    while batch := cursor.fetchmany(cfg.batch_rows):
        for row in batch:
            subject = ox.NamedNode(row_iri(base, name, rel.primary_key, [row[i] for i in key_idx]))
            yield ox.Triple(subject, RDF_TYPE, cls)
            for value, prop, xsd_type in zip(row, literal_props, types, strict=True):
                if is_missing(value, cfg):
                    continue
                text = lexical_form(value, xsd_type)
                lit = (
                    ox.Literal(text)
                    if xsd_type == "string"
                    else ox.Literal(text, datatype=XSD_TYPES[xsd_type])
                )
                yield ox.Triple(subject, prop, lit)
            for prop, idx, target, target_key in refs:
                values = [row[i] for i in idx]
                if any(is_missing(v, cfg) for v in values):
                    continue
                obj = ox.NamedNode(row_iri(base, target, target_key, values))
                yield ox.Triple(subject, prop, obj)


def abox_triples(
    con: duckdb.DuckDBPyConnection, cfg: OntologyConfig, limit: int | None = None
) -> Iterator[ox.Triple]:
    """All relations' row graphs, 1 relation after the other."""
    for name in cfg.relations:
        yield from relation_triples(con, cfg, name, limit)


# --- counts computed independently, in SQL -----------------------------------------------------


def expected_counts(con: duckdb.DuckDBPyConnection, cfg: OntologyConfig) -> dict[str, int]:
    """Triples the instance layer must contain, counted in SQL rather than by the generator.

    ``emitted``: 1 type triple per row, 1 literal per present value, 1 reference per foreign key
    with no missing column (missing: see :func:`is_missing`). ``distinct``: the same, after RDF's
    set semantics merges identical triples (rows that share a primary key share a subject).
    """
    emitted = distinct = 0
    for rel in cfg.relations.values():
        cols = data_columns(con, rel.table)
        text = text_columns(con, rel.table)
        key = ", ".join(rel.primary_key)
        parts = [("count(*)", f"count(DISTINCT ({key}))")]
        # A row value (key, c) is not NULL even when c is, so missing values are filtered here.
        for c in cols:
            present = f"NOT {_missing_sql(c, text, cfg)}"
            parts.append(
                (
                    f"count(*) FILTER (WHERE {present})",
                    f"count(DISTINCT ({key}, {c})) FILTER (WHERE {present})",
                )
            )
        for fk in rel.foreign_keys:
            not_null = " AND ".join(f"NOT {_missing_sql(c, text, cfg)}" for c in fk.columns)
            fk_cols = ", ".join(fk.columns)
            parts.append(
                (
                    f"count(*) FILTER (WHERE {not_null})",
                    f"count(DISTINCT ({key}, {fk_cols})) FILTER (WHERE {not_null})",
                )
            )
        select = ", ".join(f"{a}, {b}" for a, b in parts)
        row = con.execute(f"SELECT {select} FROM {rel.table}").fetchone()  # nosec B608
        if row is None:  # an aggregate query always returns 1 row
            raise RuntimeError(f"no count returned for {rel.table}")
        emitted += sum(int(v) for v in row[0::2])
        distinct += sum(int(v) for v in row[1::2])
    return {"emitted": emitted, "distinct": distinct}


def dangling_references(con: duckdb.DuckDBPyConnection, cfg: OntologyConfig) -> dict[str, int]:
    """Per foreign key: non-NULL values with no matching row in the referenced table.

    A reference triple points at a row node. If that row does not exist, the triple points at a
    node with no data, so these counts must be 0.
    """
    out: dict[str, int] = {}
    for name, rel in cfg.relations.items():
        for fk in rel.foreign_keys:
            target = cfg.relations[fk.references]
            on = " AND ".join(
                f"s.{c} = t.{k}" for c, k in zip(fk.columns, target.primary_key, strict=True)
            )
            text = text_columns(con, rel.table)
            not_null = " AND ".join(
                f"NOT {_missing_sql('s.' + c, {'s.' + t for t in text}, cfg)}" for c in fk.columns
            )
            row = con.execute(
                f"SELECT count(*) FROM {rel.table} AS s ANTI JOIN {target.table} AS t "  # nosec B608
                f"ON {on} WHERE {not_null}"
            ).fetchone()
            out[f"{name}#ref-{';'.join(fk.columns)}"] = int(row[0]) if row else 0
    return out


# --- files and store ---------------------------------------------------------------------------


PREFIXES = {"owl": OWL, "rdfs": RDFS, "xsd": XSD, "dcterms": DCTERMS}


def write_turtle(triples: Iterable[ox.Triple], path: Path, base_iri: str) -> int:
    """Serialise ``triples`` to Turtle at ``path``, streaming. Returns the number written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    def counted() -> Iterator[ox.Triple]:
        nonlocal count
        for t in triples:
            count += 1
            yield t

    ox.serialize(
        counted(),
        str(path),
        format=ox.RdfFormat.TURTLE,
        prefixes={"salt": base_iri, **PREFIXES},
    )
    return count


def load_store(store_dir: Path, files: Iterable[Path]) -> int:
    """Bulk-load Turtle files into a new on-disk pyoxigraph store. Returns its triple count.

    Raises:
        FileExistsError: if ``store_dir`` already holds a store; delete it first on purpose.
    """
    if store_dir.exists() and any(store_dir.iterdir()):
        raise FileExistsError(f"{store_dir} is not empty; remove it to rebuild the store")
    store = ox.Store(str(store_dir))
    for f in files:
        store.bulk_load(path=str(f), format=ox.RdfFormat.TURTLE)
    store.flush()
    return len(store)


# --- round trip: can each row be read back from the graph? --------------------------------------


def row_from_graph(
    store: ox.Store, cfg: OntologyConfig, name: str, key_values: list[str]
) -> set[tuple[str, str]]:
    """The (column, lexical value) pairs stored for 1 row node, read back with SPARQL."""
    base, rel = cfg.base_iri, cfg.relations[name]
    subject = row_iri(base, name, rel.primary_key, key_values)
    prefix = base + iri_safe(name) + "#"
    out: set[tuple[str, str]] = set()
    solutions = store.query(
        "SELECT ?s ?p ?o WHERE { ?s ?p ?o }",
        substitutions={ox.Variable("s"): ox.NamedNode(subject)},
    )
    if not isinstance(solutions, ox.QuerySolutions):  # a SELECT always returns solutions
        raise TypeError("SELECT query did not return solutions")
    for solution in solutions:
        p, o = solution["p"], solution["o"]
        if isinstance(p, ox.NamedNode) and isinstance(o, ox.Literal) and p.value.startswith(prefix):
            out.add((p.value[len(prefix) :], o.value))
    return out


def row_from_table(
    con: duckdb.DuckDBPyConnection, cfg: OntologyConfig, name: str, key_values: list[str]
) -> set[tuple[str, str]]:
    """The (column, lexical value) pairs of all DuckDB rows with this primary key."""
    rel = cfg.relations[name]
    cols = data_columns(con, rel.table)
    where = " AND ".join(f"{c} = ?" for c in rel.primary_key)
    rows = con.execute(
        f"SELECT {', '.join(cols)} FROM {rel.table} WHERE {where}", key_values  # nosec B608
    ).fetchall()
    return {
        (c, lexical_form(v, cfg.column_datatypes.get(c, "string")))
        for row in rows
        for c, v in zip(cols, row, strict=True)
        if not is_missing(v, cfg)
    }


def round_trip_mismatches(
    con: duckdb.DuckDBPyConnection,
    store: ox.Store,
    cfg: OntologyConfig,
    per_relation: int,
    seed: int,
) -> list[str]:
    """Compare a random sample of rows in DuckDB with what the graph holds for them.

    Information preservation (Sequeda et al. 2012, Theorem 1) says the data can be recovered from
    the graph; this checks it on ``per_relation`` rows of each relation.
    """
    problems: list[str] = []
    for name, rel in cfg.relations.items():
        keys = ", ".join(rel.primary_key)
        sample = con.execute(
            f"SELECT {keys} FROM {rel.table} "  # nosec B608
            f"USING SAMPLE {int(per_relation)} ROWS (reservoir, {int(seed)})"
        ).fetchall()
        for key in sample:
            values = [str(v) for v in key]
            if row_from_graph(store, cfg, name, values) != row_from_table(con, cfg, name, values):
                problems.append(f"{name} {values}: graph and table differ")
    return problems
