import argparse
import json
import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEST_OUTPUT = PROJECT_ROOT / "test-growntruth" / "output" / "test_growntruth_type.txt"
DEFAULT_EVAL_OUTPUT = PROJECT_ROOT / "evaluasi-growntruth" / "evaluasi_growntruth_type.txt"
DEFAULT_GROWNTRUTH_TYPE = PROJECT_ROOT / "test-growntruth" / "growntruth" / "growntruth_type_final.txt"
DB_SQL_PATH = PROJECT_ROOT / "database" / "db.sql"
# python -u "d:\Vann\TA (SKRIPSI)\Project\text2sql-cot\evaluasi-growntruth\evaluasi_growntruth_type.py" --mysql-host 127.0.0.1 --mysql-user root --mysql-database llm_text_to_sql
# python -u "d:\Vann\TA (SKRIPSI)\Project\text2sql-cot\evaluasi-growntruth\evaluasi_growntruth_type.py" --pg-url "postgresql://postgres:4umarbinabdulaziz@localhost:5432/llm_text_to_sql?schema=public"
# python -u "d:\Vann\TA (SKRIPSI)\Project\text2sql-cot\evaluasi-growntruth\evaluasi_growntruth_type.py" --pg-host localhost --pg-port 5432 --pg-user postgres --pg-password 4umarbinabdulaziz --pg-database llm_text_to_sql --pg-schema public



_DB_SCHEMA_CACHE: Optional[Dict[str, Set[str]]] = None


def _load_db_schema_from_sql(db_sql_path: Path = DB_SQL_PATH) -> Dict[str, Set[str]]:
    """Load table->columns map by parsing CREATE TABLE blocks from db.sql.

    This intentionally references the ground-truth schema directly from db.sql.
    """

    global _DB_SCHEMA_CACHE
    if _DB_SCHEMA_CACHE is not None:
        return _DB_SCHEMA_CACHE

    if not db_sql_path.exists():
        _DB_SCHEMA_CACHE = {}
        return _DB_SCHEMA_CACHE

    text = db_sql_path.read_text(encoding="utf-8", errors="ignore")

    create_re = re.compile(
        r"^\s*CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?`(?P<table>\w+)`\s*\(",
        re.IGNORECASE,
    )
    col_re = re.compile(r"^\s*`(?P<col>[^`]+)`\s+", re.IGNORECASE)
    end_re = re.compile(r"^\s*\)\s*ENGINE\b", re.IGNORECASE)

    schema: Dict[str, Set[str]] = {}
    current_table: Optional[str] = None
    in_create = False

    for line in text.splitlines():
        m = create_re.match(line)
        if m:
            current_table = m.group("table")
            in_create = True
            schema.setdefault(current_table.lower(), set())
            continue

        if in_create and end_re.search(line):
            current_table = None
            in_create = False
            continue

        if not in_create or not current_table:
            continue

        cm = col_re.match(line)
        if cm:
            col = cm.group("col").strip()
            if col:
                schema[current_table.lower()].add(col.lower())

    _DB_SCHEMA_CACHE = schema
    return schema


_SQL_KEYWORDS = {
    "select",
    "from",
    "where",
    "join",
    "inner",
    "left",
    "right",
    "full",
    "outer",
    "on",
    "as",
    "group",
    "by",
    "order",
    "limit",
    "distinct",
    "and",
    "or",
    "not",
    "in",
    "is",
    "null",
    "like",
    "between",
    "having",
    "union",
    "all",
    "case",
    "when",
    "then",
    "else",
    "end",
    "asc",
    "desc",
    "count",
    "sum",
    "avg",
    "min",
    "max",
}


def _strip_sql_string_literals(sql: str) -> str:
    # Remove quoted strings to avoid treating values as identifiers.
    sql = re.sub(r"'([^']|'')*'", " ", sql)
    sql = re.sub(r'"([^"]|\\")*"', " ", sql)
    return sql


def _extract_tables_and_aliases(sql: str) -> Tuple[Set[str], Dict[str, str]]:
    """Return (tables, alias->table) best-effort from FROM/JOIN."""

    cleaned = _normalize_sql_text(_clean_sql(sql))
    tables: Set[str] = set()
    alias_map: Dict[str, str] = {}

    for m in re.finditer(
        r"\b(from|join)\s+([A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)?)\s*(?:as\s+)?([A-Za-z_][\w]*)?",
        cleaned,
        flags=re.IGNORECASE,
    ):
        table_raw = (m.group(2) or "").strip()
        alias = (m.group(3) or "").strip()
        if not table_raw:
            continue
        # strip schema prefix if any (db.table)
        table = table_raw.split(".", 1)[-1]
        tables.add(table.lower())
        if alias and alias.lower() != table.lower():
            alias_map[alias.lower()] = table.lower()

    return tables, alias_map


def validate_sql_schema(sql: str, schema: Dict[str, Set[str]]) -> Tuple[bool, List[str]]:
    """Validate SQL against db.sql-derived schema.

    Returns (is_valid, violations).
    """

    violations: List[str] = []
    if not (sql or "").strip():
        return False, ["Empty SQL"]

    cleaned_sql = _normalize_sql_text(_clean_sql(sql))
    if "?" in cleaned_sql:
        violations.append("Found parameter placeholder '?' (parameterized SQL)")

    if re.search(r"\bin\s*\(\s*;", cleaned_sql, flags=re.IGNORECASE):
        violations.append("Found broken IN list 'IN (;' (invalid SQL)")

    referenced_tables, alias_map = _extract_tables_and_aliases(cleaned_sql)
    # Identifiers that are aliases (SELECT ... AS alias, FROM ... AS alias).
    # These should not be treated as column names.
    alias_identifiers: Set[str] = set(alias_map.keys())
    for m in re.finditer(r"\bas\s+([A-Za-z_][\w]*)\b", cleaned_sql, flags=re.IGNORECASE):
        alias_identifiers.add(m.group(1).lower())
    if referenced_tables:
        bad_tables = sorted([t for t in referenced_tables if t not in schema])
        if bad_tables:
            violations.append("Unknown tables: " + ", ".join(bad_tables))

    # Qualified columns: X.Y where X is alias or table
    unknown_qualified: List[str] = []
    for m in re.finditer(r"\b([A-Za-z_][\w]*)\.([A-Za-z_][\w]*|\*)\b", cleaned_sql):
        left = (m.group(1) or "").lower()
        right = (m.group(2) or "").lower()
        if right == "*":
            continue
        table = alias_map.get(left, left)
        if table in schema:
            if right not in schema.get(table, set()):
                unknown_qualified.append(f"{table}.{right}")
        else:
            # If the table itself is referenced (FROM/JOIN) but doesn't exist in schema,
            # still report the qualified column for debugging parity with growntruth report.
            if table in referenced_tables:
                unknown_qualified.append(f"{table}.{right}")

    if unknown_qualified:
        # de-dup preserve order
        seen = set()
        uniq = []
        for c in unknown_qualified:
            if c in seen:
                continue
            seen.add(c)
            uniq.append(c)
        violations.append("Unknown qualified columns: " + ", ".join(uniq))

    # Unqualified columns: best-effort check against union of referenced tables
    union_cols: Set[str] = set()
    for t in referenced_tables:
        union_cols |= schema.get(t, set())

    if union_cols:
        stripped = _strip_sql_string_literals(cleaned_sql)

        # Remove qualified refs to reduce false positives.
        stripped = re.sub(r"\b[A-Za-z_][\w]*\.[A-Za-z_][\w]*\b", " ", stripped)

        # Remove numeric literals
        stripped = re.sub(r"\b\d+(?:\.\d+)?\b", " ", stripped)

        tokens = re.findall(r"\b[A-Za-z_][\w]*\b", stripped)
        unknown_unqualified: List[str] = []
        for tok in tokens:
            tl = tok.lower()
            if tl in _SQL_KEYWORDS:
                continue
            if tl in referenced_tables:
                continue
            if tl in alias_map:
                continue
            if tl in alias_identifiers:
                continue
            # function call like foo(
            if re.search(rf"\b{re.escape(tok)}\s*\(", stripped, flags=re.IGNORECASE):
                continue
            if tl not in union_cols:
                unknown_unqualified.append(tl)

        if unknown_unqualified:
            seen = set()
            uniq = []
            for c in unknown_unqualified:
                if c in seen:
                    continue
                seen.add(c)
                uniq.append(c)
            violations.append("Unknown unqualified columns: " + ", ".join(uniq))

    return (len(violations) == 0), violations


def _safe_lower(s: str) -> str:
    return (s or "").lower()


def _clean_sql(sql_text: str) -> str:
    sql_text = (sql_text or "").strip().strip("`")
    lines = [line.strip() for line in sql_text.splitlines() if line.strip()]

    statement: List[str] = []
    in_statement = False
    for line in lines:
        lowered = line.lower()
        if not in_statement and lowered.startswith("select"):
            in_statement = True
        if in_statement:
            if line.startswith("```"):
                break
            statement.append(line)
            if line.endswith(";"):
                break

    cleaned = " ".join(statement).strip() if statement else sql_text
    if not cleaned:
        return ""

    # First statement only
    if ";" in cleaned:
        cleaned = cleaned.split(";", 1)[0].strip() + ";"
    elif not cleaned.endswith(";"):
        cleaned += ";"
    return cleaned


def _normalize_sql_text(sql: str) -> str:
    # Normalize MySQL quoting/backticks and whitespace for component parsing.
    sql = (sql or "").replace("`", "")
    sql = re.sub(r"\s+", " ", sql).strip()
    return sql


def _strip_trailing_semicolon(sql: str) -> str:
    sql = (sql or "").strip()
    if sql.endswith(";"):
        sql = sql[:-1]
    return sql


def _normalize_row_values(row: Sequence[Any]) -> List[Any]:
    # Make result comparisons more stable across MySQL drivers.
    # Convert driver-specific types to strings where needed.
    normalized: List[Any] = []
    for value in row:
        if value is None:
            normalized.append(None)
        elif isinstance(value, (bytes, bytearray)):
            normalized.append(value.decode("utf-8", errors="replace"))
        else:
            # Dates/Decimals/etc: str() is stable enough for equality checks
            try:
                normalized.append(value if isinstance(value, (int, float, str, bool)) else str(value))
            except Exception:
                normalized.append(str(value))
    return normalized


def _canonicalize_rows(rows: List[Sequence[Any]]) -> List[str]:
    # Represent each row as a canonical JSON string for sorting/comparison.
    return [json.dumps(_normalize_row_values(r), ensure_ascii=False) for r in rows]


def _split_top_level(text: str, sep: str = ",") -> List[str]:
    parts: List[str] = []
    buf: List[str] = []
    depth = 0
    in_single = False
    in_double = False
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif ch == sep and depth == 0:
                parts.append("".join(buf).strip())
                buf = []
                i += 1
                continue
        buf.append(ch)
        i += 1
    last = "".join(buf).strip()
    if last:
        parts.append(last)
    return [p for p in parts if p]


def _find_kw_top_level(sql: str, kw: str, start: int = 0) -> int:
    lowered = sql.lower()
    kw_l = kw.lower()
    depth = 0
    in_single = False
    in_double = False

    i = start
    while i < len(sql):
        ch = sql[i]
        if ch == "'" and not in_double:
            in_single = not in_single
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            i += 1
            continue
        if in_single or in_double:
            i += 1
            continue

        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue

        if depth == 0:
            if lowered.startswith(kw_l, i):
                if kw_l == ";":
                    before_ok = True
                    after_ok = True
                else:
                    before_ok = i == 0 or not lowered[i - 1].isalnum()
                    after_ok = (i + len(kw_l) >= len(sql)) or not lowered[i + len(kw_l)].isalnum()
                if before_ok and after_ok:
                    return i
        i += 1

    return -1


def _extract_clause(sql: str, start_kw: str, end_kws: Sequence[str]) -> str:
    start = _find_kw_top_level(sql, start_kw)
    if start == -1:
        return ""
    start_content = start + len(start_kw)

    ends = [pos for pos in (_find_kw_top_level(sql, kw, start_content) for kw in end_kws) if pos != -1]
    end = min(ends) if ends else len(sql)
    return sql[start_content:end].strip()


def _extract_alias_map(sql: str) -> Dict[str, str]:
    alias_map: Dict[str, str] = {}
    from_part = _extract_clause(sql, "from", ["where", "group by", "order by", "limit", ";"])
    if not from_part:
        return alias_map

    # capture base table and JOIN tables with optional alias
    # e.g., employee_data ed  | employee_data AS ed
    patterns = [
        re.compile(
            r"\bfrom\s+([A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)?)\s+(?:as\s+)?([A-Za-z_][\w]*)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bjoin\s+([A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)?)\s+(?:as\s+)?([A-Za-z_][\w]*)\b",
            re.IGNORECASE,
        ),
    ]
    for pat in patterns:
        for m in pat.finditer(sql):
            table = m.group(1)
            alias = m.group(2)
            if table and "." in table:
                # strip schema prefix for component matching
                table = table.split(".", 1)[1]
            if alias and table and alias.lower() != table.lower():
                alias_map[alias] = table
    return alias_map


def _apply_alias_map(expr: str, alias_map: Dict[str, str]) -> str:
    out = expr
    for alias, table in alias_map.items():
        out = re.sub(rf"\b{re.escape(alias)}\.", f"{table}.", out)
    return out


def _question_requires_order_by(question: str) -> bool:
    """Heuristic: whether the NL question explicitly implies ordering matters."""

    q = _safe_lower(question)
    if not q:
        return False

    # Common cues that imply ordering is part of the intent.
    cues = [
        "order by",
        "sort",
        "sorted",
        "ascending",
        "descending",
        "highest",
        "lowest",
        "top ",
        "bottom ",
        "latest",
        "newest",
        "oldest",
        "most ",
        "least ",
        "rank",
    ]
    return any(cue in q for cue in cues)


def _is_join_query(sql: str) -> bool:
    """Best-effort: classify whether a SQL query uses multiple tables (JOIN/implicit join).

    We base this on the gold SQL intent for reporting purposes.
    """

    sql_norm = _normalize_sql_text(_clean_sql(sql))
    if not sql_norm:
        return False

    from_part = _extract_clause(sql_norm, "from", ["where", "group by", "order by", "limit", ";"])
    if not from_part:
        return False

    lowered = f" {from_part.lower()} "
    if " join " in lowered:
        return True

    # Implicit joins: FROM t1, t2 ...
    parts = _split_top_level(from_part, ",")
    return len(parts) > 1


def _strip_single_table_prefix(expr: str, table: str) -> str:
    if not expr or not table:
        return expr
    # Replace occurrences like "employee_data.col" -> "col" (case-insensitive).
    return re.sub(rf"\b{re.escape(table)}\.", "", expr, flags=re.IGNORECASE)

def _apply_column_alias(clause: str, col_alias_map: Dict[str, str]) -> str:
    """Mengganti alias kolom dengan ekspresi aslinya dalam klausa SQL."""
    if not clause or not col_alias_map:
        return clause
    out = clause
    # Urutkan dari alias terpanjang agar tidak salah mereplace sebagian kata (substring)
    for alias in sorted(col_alias_map.keys(), key=len, reverse=True):
        expr = col_alias_map[alias]
        out = re.sub(rf"\b{re.escape(alias)}\b", expr, out, flags=re.IGNORECASE)
    return out

def extract_components(sql: str, *, ignore_order_by: bool = False) -> Set[str]:
    sql = _normalize_sql_text(_clean_sql(sql))
    if not sql:
        return set()

    alias_map = _extract_alias_map(sql)
    components: Set[str] = set()

    # --- Deteksi Single Table ---
    tables_in_query: List[str] = []
    for m in re.finditer(r"\bfrom\s+([A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)?)\b", sql, flags=re.IGNORECASE):
        t = m.group(1)
        if t:
            tables_in_query.append(t.split(".", 1)[-1])
    for m in re.finditer(r"\bjoin\s+([A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)?)\b", sql, flags=re.IGNORECASE):
        t = m.group(1)
        if t:
            tables_in_query.append(t.split(".", 1)[-1])
    single_table = ""
    if tables_in_query:
        distinct = []
        seen = set()
        for t in tables_in_query:
            tl = t.lower()
            if tl not in seen:
                distinct.append(t)
                seen.add(tl)
        if len(distinct) == 1:
            single_table = distinct[0]

    # --- Komponen TABLE ---
    for m in re.finditer(r"\bfrom\s+([A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)?)\b", sql, flags=re.IGNORECASE):
        table = m.group(1)
        if "." in table:
            table = table.split(".", 1)[1]
        components.add(f"TABLE:{table.lower()}")
    for m in re.finditer(r"\bjoin\s+([A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)?)\b", sql, flags=re.IGNORECASE):
        table = m.group(1)
        if "." in table:
            table = table.split(".", 1)[1]
        components.add(f"TABLE:{table.lower()}")

    # --- Komponen SELECT & Penangkapan Alias Kolom ---
    column_alias_map: Dict[str, str] = {}
    select_part = _extract_clause(sql, "select", ["from"])
    if select_part:
        select_part = _apply_alias_map(select_part, alias_map)
        for item in _split_top_level(select_part, ","):
            item_norm = re.sub(r"\s+", " ", item.strip())
            
            # Tangkap alias "AS nama_alias"
            m_alias = re.search(r"\s+as\s+([A-Za-z_][\w]*)$", item_norm, flags=re.IGNORECASE)
            if m_alias:
                c_alias = m_alias.group(1).lower()
                c_expr = item_norm[:m_alias.start()].strip()
                column_alias_map[c_alias] = c_expr

            # Hapus alias untuk disimpan ke komponen (agar murni rumusnya)
            item_norm = re.sub(r"\s+as\s+[A-Za-z_][\w]*\b", "", item_norm, flags=re.IGNORECASE).strip()
            if single_table:
                item_norm = _strip_single_table_prefix(item_norm, single_table)
            components.add(f"SEL:{item_norm.lower()}")

            # --- Komponen JOIN ON ---
            for m in re.finditer(r"\bon\s+(.+?)(?=\bjoin\b|\bwhere\b|\bgroup\s+by\b|\border\s+by\b|\blimit\b|;|$)", sql, flags=re.IGNORECASE | re.DOTALL):
                on_part = _apply_alias_map(m.group(1), alias_map)
                for cond in re.split(r"\s+and\s+", on_part, flags=re.IGNORECASE):
                    cond_norm = re.sub(r"\s+", " ", cond.strip())
                    if single_table:
                        cond_norm = _strip_single_table_prefix(cond_norm, single_table)
                    if cond_norm:
                        # Membuat urutan kondisi '=' menjadi kebal bolak-balik (A = B sama dengan B = A)
                        if "=" in cond_norm:
                            parts = cond_norm.split("=", 1)
                            left = parts[0].strip()
                            right = parts[1].strip()
                            # Urutkan secara alfabetis agar konsisten saat dibandingkan
                            if left > right:
                                cond_norm = f"{right} = {left}"
                            else:
                                cond_norm = f"{left} = {right}"
                        components.add(f"JOINON:{cond_norm.lower()}")

    # --- Komponen WHERE ---
    where_part = _extract_clause(sql, "where", ["group by", "order by", "limit", ";"])
    if where_part:
        where_part = _apply_alias_map(where_part, alias_map)
        where_part = _apply_column_alias(where_part, column_alias_map) # Terjemahkan alias
        atoms = re.split(r"\s+(?:and|or)\s+", where_part, flags=re.IGNORECASE)
        for atom in atoms:
            atom_norm = re.sub(r"\s+", " ", atom.strip())
            atom_norm = atom_norm.strip("() ")
            if single_table:
                atom_norm = _strip_single_table_prefix(atom_norm, single_table)
            if atom_norm:
                components.add(f"WHERE:{atom_norm.lower()}")

    # --- Komponen GROUP BY ---
    group_part = _extract_clause(sql, "group by", ["order by", "limit", ";"])
    if group_part:
        group_part = _apply_alias_map(group_part, alias_map)
        group_part = _apply_column_alias(group_part, column_alias_map) # Terjemahkan alias
        for col in _split_top_level(group_part, ","):
            col_norm = re.sub(r"\s+", " ", col.strip())
            if single_table:
                col_norm = _strip_single_table_prefix(col_norm, single_table)
            if col_norm:
                components.add(f"GROUP:{col_norm.lower()}")

    # --- Komponen ORDER BY ---
    order_part = _extract_clause(sql, "order by", ["limit", ";"])
    if order_part and not ignore_order_by:
        order_part = _apply_alias_map(order_part, alias_map)
        order_part = _apply_column_alias(order_part, column_alias_map) # Terjemahkan alias
        for col in _split_top_level(order_part, ","):
            col_norm = re.sub(r"\s+", " ", col.strip())
            col_norm = re.sub(r"\s+(asc|desc)\b", "", col_norm, flags=re.IGNORECASE).strip()
            if single_table:
                col_norm = _strip_single_table_prefix(col_norm, single_table)
            if col_norm:
                components.add(f"ORDER:{col_norm.lower()}")

    # --- Komponen LIMIT ---
    limit_part = _extract_clause(sql, "limit", [";"])
    if limit_part:
        m = re.search(r"\b(\d+)\b", limit_part)
        if m:
            components.add(f"LIMIT:{m.group(1)}")

    return components

@dataclass
class PRF1:
    precision: float
    recall: float
    f1: float


def prf1(pred: Set[str], gold: Set[str]) -> Tuple[PRF1, int, int, int]:
    tp = len(pred & gold)
    fp = len(pred - gold)
    fn = len(gold - pred)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return PRF1(precision=precision, recall=recall, f1=f1), tp, fp, fn


def _has_order_by(sql: str) -> bool:
    return " order by " in f" {_safe_lower(sql)} "


def try_execution_accuracy(db_path: Path, pred_sql: str, gold_sql: str) -> Tuple[Optional[bool], Optional[str]]:
    try:
        conn = sqlite3.connect(str(db_path))
    except Exception as exc:
        return None, f"DB open failed: {exc}"

    try:
        def run(sql: str) -> List[Tuple[Any, ...]]:
            sql = _strip_trailing_semicolon(_clean_sql(sql))
            cur = conn.execute(sql)
            rows = cur.fetchall()
            # Normalize rows to tuples (sqlite already returns tuples)
            return [tuple(r) for r in rows]

        gold_rows = run(gold_sql)
        pred_rows = run(pred_sql)

        if not _has_order_by(gold_sql) and not _has_order_by(pred_sql):
            gold_c = sorted(_canonicalize_rows(gold_rows))
            pred_c = sorted(_canonicalize_rows(pred_rows))
        else:
            gold_c = _canonicalize_rows(gold_rows)
            pred_c = _canonicalize_rows(pred_rows)

        return (gold_c == pred_c), None
    except Exception as exc:
        return False, f"SQL execution failed: {exc}"
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _get_mysql_driver():
    # Prefer PyMySQL (pure python), fall back to mysql-connector-python.
    try:
        import pymysql  # type: ignore

        return "pymysql", pymysql
    except Exception:
        pass

    try:
        import mysql.connector  # type: ignore

        return "mysql.connector", mysql.connector
    except Exception:
        pass

    return None, None


def try_execution_accuracy_mysql(
    *,
    host: str,
    port: int,
    user: str,
    password: str,
    database: str,
    pred_sql: str,
    gold_sql: str,
) -> Tuple[Optional[bool], Optional[str]]:
    driver_name, driver = _get_mysql_driver()
    if driver is None:
        return None, "Missing MySQL driver. Install pymysql or mysql-connector-python."

    try:
        if driver_name == "pymysql":
            conn = driver.connect(
                host=host,
                port=port,
                user=user,
                password=password,
                database=database,
                charset="utf8mb4",
                autocommit=True,
            )
            cursor_ctx = conn.cursor()
            close_cursor = cursor_ctx.close
        else:
            conn = driver.connect(
                host=host,
                port=port,
                user=user,
                password=password,
                database=database,
                autocommit=True,
            )
            cursor_ctx = conn.cursor()
            close_cursor = cursor_ctx.close

        def run(sql: str) -> List[Tuple[Any, ...]]:
            sql = _strip_trailing_semicolon(_clean_sql(sql))
            cursor_ctx.execute(sql)
            rows = cursor_ctx.fetchall()
            return [tuple(r) for r in rows]

        gold_rows = run(gold_sql)
        pred_rows = run(pred_sql)

        if not _has_order_by(gold_sql) and not _has_order_by(pred_sql):
            gold_c = sorted(_canonicalize_rows(gold_rows))
            pred_c = sorted(_canonicalize_rows(pred_rows))
        else:
            gold_c = _canonicalize_rows(gold_rows)
            pred_c = _canonicalize_rows(pred_rows)

        return (gold_c == pred_c), None
    except Exception as exc:
        return False, f"MySQL execution failed: {exc}"
    finally:
        try:
            close_cursor()
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass


def try_execution_accuracy_postgres(
    *,
    pg_url: str = "",
    host: str = "",
    port: int = 5432,
    user: str = "",
    password: str = "",
    database: str = "llm_text_to_sql",
    schema: str = "public",
    pred_sql: str,
    gold_sql: str,
) -> Tuple[Optional[bool], Optional[str]]:
    try:
        import psycopg2  # type: ignore
        import urllib.parse
    except ImportError:
        return None, "Missing psycopg2 driver. Install psycopg2 or psycopg2-binary."

    try:
        target_schema = schema or "public"
        if pg_url:
            u = urllib.parse.urlsplit(pg_url)
            host = u.hostname or host or "localhost"
            port = u.port or port or 5432
            user = u.username or user
            password = u.password or password
            if u.path:
                database = u.path.lstrip("/") or database
            if u.query:
                qs = urllib.parse.parse_qs(u.query)
                if "schema" in qs and qs["schema"]:
                    target_schema = qs["schema"][0]

        conn = psycopg2.connect(
            host=host,
            port=port,
            user=user,
            password=password,
            dbname=database,
        )
        conn.autocommit = True
        cursor_ctx = conn.cursor()
        close_cursor = cursor_ctx.close

        try:
            if target_schema:
                cursor_ctx.execute(f"SET search_path = {target_schema}, public;")
        except Exception:
            pass

        def run(sql: str) -> List[Tuple[Any, ...]]:
            sql = _strip_trailing_semicolon(_clean_sql(sql))
            # Remove backticks for PostgreSQL compatibility
            sql = sql.replace("`", "")
            # Convert MySQL-style single quote escape \' to standard SQL ''
            sql = sql.replace("\\'", "''")
            cursor_ctx.execute(sql)
            rows = cursor_ctx.fetchall()
            return [tuple(r) for r in rows]

        gold_rows = run(gold_sql)
        pred_rows = run(pred_sql)

        if not _has_order_by(gold_sql) and not _has_order_by(pred_sql):
            gold_c = sorted(_canonicalize_rows(gold_rows))
            pred_c = sorted(_canonicalize_rows(pred_rows))
        else:
            gold_c = _canonicalize_rows(gold_rows)
            pred_c = _canonicalize_rows(pred_rows)

        return (gold_c == pred_c), None
    except Exception as exc:
        return False, f"PostgreSQL execution failed: {exc}"
    finally:
        try:
            close_cursor()
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass


def iter_test_records(path: Path) -> Iterable[Dict[str, Any]]:
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict) and "test_id" in obj:
            yield obj


def _format_test_id(test_id: Any) -> str:
    """Format test id consistently with growntruth style (e.g., TEST 01)."""

    try:
        return f"{int(test_id):02d}"
    except Exception:
        s = str(test_id).strip()
        return s.zfill(2) if s.isdigit() else s


def _load_growntruth_types(path: Path) -> Dict[str, Tuple[str, str]]:
    mapping: Dict[str, Tuple[str, str]] = {}
    if not path.exists():
        return mapping
    
    current_diff = "Unknown"
    current_test_id = None
    
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        
        m_diff = re.match(r"^===\s*(.+?)\s*===$", line)
        if m_diff:
            current_diff = m_diff.group(1)
            continue
            
        m_test = re.match(r"^TEST\s+(\d+)$", line, re.IGNORECASE)
        if m_test:
            current_test_id = str(int(m_test.group(1)))
            continue
            
        if current_test_id and line.lower().startswith("question:"):
            q_text = line[len("question:"):].strip()
            mapping[current_test_id] = (q_text, current_diff)
            current_test_id = None
            
    return mapping


def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate test_growntruth output")
    parser.add_argument("--in", dest="inp", type=str, default=str(DEFAULT_TEST_OUTPUT), help="Input file (JSON Lines)")
    parser.add_argument("--out", type=str, default=str(DEFAULT_EVAL_OUTPUT), help="Output evaluation report")
    parser.add_argument("--db", type=str, default="", help="Optional SQLite DB file for execution accuracy")
    parser.add_argument("--types", type=str, default=str(DEFAULT_GROWNTRUTH_TYPE), help="File containing question types (Easy/Medium/Hard)")

    # MySQL execution accuracy
    parser.add_argument("--mysql-host", type=str, default="", help="MySQL host (e.g., 127.0.0.1)")
    parser.add_argument("--mysql-port", type=int, default=3306, help="MySQL port")
    parser.add_argument("--mysql-user", type=str, default="", help="MySQL username")
    parser.add_argument(
        "--mysql-password",
        type=str,
        default="",
        help="MySQL password (or set env MYSQL_PASSWORD)",
    )
    parser.add_argument(
        "--mysql-database",
        type=str,
        default="llm_text_to_sql",
        help="MySQL database name (default: llm_text_to_sql)",
    )

    # PostgreSQL execution accuracy
    parser.add_argument(
        "--pg-url",
        "--postgres-url",
        dest="pg_url",
        type=str,
        default="",
        help='PostgreSQL connection URL/URI (e.g., "postgresql://postgres:pass@localhost:5432/llm_text_to_sql?schema=public")',
    )
    parser.add_argument("--pg-host", type=str, default="", help="PostgreSQL host (e.g., 127.0.0.1 or localhost)")
    parser.add_argument("--pg-port", type=int, default=5432, help="PostgreSQL port")
    parser.add_argument("--pg-user", type=str, default="", help="PostgreSQL username")
    parser.add_argument(
        "--pg-password",
        type=str,
        default="",
        help="PostgreSQL password (or set env PG_PASSWORD)",
    )
    parser.add_argument(
        "--pg-database",
        type=str,
        default="llm_text_to_sql",
        help="PostgreSQL database name (default: llm_text_to_sql)",
    )
    parser.add_argument(
        "--pg-schema",
        type=str,
        default="public",
        help="PostgreSQL target schema (default: public)",
    )
    args = parser.parse_args()

    inp_path = Path(args.inp)
    out_path = Path(args.out)
    db_path = Path(args.db) if args.db else None

    records = list(iter_test_records(inp_path))
    if not records:
        raise SystemExit(f"No JSONL records found in {inp_path}")

    db_schema = _load_db_schema_from_sql(DB_SQL_PATH)
    type_mapping = _load_growntruth_types(Path(args.types))

    mysql_password = args.mysql_password or os.environ.get("MYSQL_PASSWORD", "")
    use_mysql_ex = bool(args.mysql_host and args.mysql_user and args.mysql_database)
    pg_password = args.pg_password or os.environ.get("PG_PASSWORD", "")
    use_pg_ex = bool(args.pg_url or (args.pg_host and args.pg_user and args.pg_database))
    sqlite_ex_available = db_path is not None and db_path.exists()
    ex_available = use_pg_ex or use_mysql_ex or sqlite_ex_available

    total_tp = total_fp = total_fn = 0
    runtime_s_total = 0.0
    runtime_s_count = 0

    join_tp = join_fp = join_fn = 0
    nojoin_tp = nojoin_fp = nojoin_fn = 0
    join_n = 0
    nojoin_n = 0
    per_test: List[Dict[str, Any]] = []

    ex_hits = 0
    ex_total = 0
    ex_count_1 = 0
    ex_count_0 = 0
    ex_count_err = 0

    join_ex_hits = 0
    join_ex_total = 0
    join_ex_1 = 0
    join_ex_0 = 0
    join_ex_err = 0
    nojoin_ex_hits = 0
    nojoin_ex_total = 0
    nojoin_ex_1 = 0
    nojoin_ex_0 = 0
    nojoin_ex_err = 0

    from collections import defaultdict
    type_tp = defaultdict(int)
    type_fp = defaultdict(int)
    type_fn = defaultdict(int)
    type_n = defaultdict(int)
    type_ex_hits = defaultdict(int)
    type_ex_total = defaultdict(int)
    type_ex_1 = defaultdict(int)
    type_ex_0 = defaultdict(int)
    type_ex_err = defaultdict(int)
    type_rt_total = defaultdict(float)
    type_rt_count = defaultdict(int)

    schema_valid_hits = 0
    schema_invalid_preview: List[Tuple[str, str]] = []

    for rec in records:
        test_id = rec.get("test_id")
        q_type = rec.get("type", "Unknown")
        question = rec.get("question", "")
        gold_sql = rec.get("gold_sql", "")
        pred_sql = rec.get("pred_sql", "")
        error = rec.get("error")
        runtime_s = rec.get("runtime_s")
        if runtime_s is not None:
            try:
                runtime_s_total += float(runtime_s)
                runtime_s_count += 1
            except ValueError:
                pass

        if test_id is not None:
            try:
                test_id_str = str(int(test_id))
            except ValueError:
                test_id_str = str(test_id).strip()
            
            if test_id_str in type_mapping:
                mapped_q, diff = type_mapping[test_id_str]
                if _one_line(mapped_q).strip(" .").lower() == _one_line(question).strip(" .").lower():
                    q_type = diff

        type_n[q_type] += 1
        
        if runtime_s is not None:
            try:
                type_rt_total[q_type] += float(runtime_s)
                type_rt_count[q_type] += 1
            except ValueError:
                pass

        is_join = _is_join_query(gold_sql)
        if is_join:
            join_n += 1
        else:
            nojoin_n += 1

        ignore_order_by = not _question_requires_order_by(question)
        gold_components = extract_components(gold_sql, ignore_order_by=ignore_order_by)
        pred_components = extract_components(pred_sql, ignore_order_by=ignore_order_by)

        score, tp, fp, fn = prf1(pred_components, gold_components)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        if is_join:
            join_tp += tp
            join_fp += fp
            join_fn += fn
        else:
            nojoin_tp += tp
            nojoin_fp += fp
            nojoin_fn += fn

        type_tp[q_type] += tp
        type_fp[q_type] += fp
        type_fn[q_type] += fn

        ex_value: Optional[bool] = None
        ex_error: Optional[str] = None
        if ex_available and pred_sql and gold_sql and not error:
            if use_pg_ex:
                ex_value, ex_error = try_execution_accuracy_postgres(
                    pg_url=args.pg_url,
                    host=args.pg_host,
                    port=int(args.pg_port),
                    user=args.pg_user,
                    password=pg_password,
                    database=args.pg_database,
                    schema=args.pg_schema,
                    pred_sql=pred_sql,
                    gold_sql=gold_sql,
                )
            elif use_mysql_ex:
                ex_value, ex_error = try_execution_accuracy_mysql(
                    host=args.mysql_host,
                    port=int(args.mysql_port),
                    user=args.mysql_user,
                    password=mysql_password,
                    database=args.mysql_database,
                    pred_sql=pred_sql,
                    gold_sql=gold_sql,
                )
            elif sqlite_ex_available and db_path is not None:
                ex_value, ex_error = try_execution_accuracy(db_path, pred_sql, gold_sql)

            if ex_value is not None:
                ex_total += 1
                if ex_value:
                    ex_hits += 1
                    ex_count_1 += 1
                else:
                    if ex_error:
                        ex_count_err += 1
                    else:
                        ex_count_0 += 1

                if is_join:
                    join_ex_total += 1
                    if ex_value:
                        join_ex_hits += 1
                        join_ex_1 += 1
                    elif ex_error:
                        join_ex_err += 1
                    else:
                        join_ex_0 += 1
                else:
                    nojoin_ex_total += 1
                    if ex_value:
                        nojoin_ex_hits += 1
                        nojoin_ex_1 += 1
                    elif ex_error:
                        nojoin_ex_err += 1
                    else:
                        nojoin_ex_0 += 1

                type_ex_total[q_type] += 1
                if ex_value:
                    type_ex_hits[q_type] += 1
                    type_ex_1[q_type] += 1
                elif ex_error:
                    type_ex_err[q_type] += 1
                else:
                    type_ex_0[q_type] += 1

        schema_valid = 0
        schema_violations: List[str] = []
        if pred_sql:
            ok, viols = validate_sql_schema(pred_sql, db_schema)
            schema_valid = 1 if ok else 0
            schema_violations = viols
        if schema_valid:
            schema_valid_hits += 1
        else:
            if schema_violations:
                schema_invalid_preview.append((_format_test_id(test_id), " | ".join(schema_violations)))

        per_test.append(
            {
                "test_id": test_id,
                "type": q_type,
                "component_f1": round(score.f1, 4),
                "component_precision": round(score.precision, 4),
                "component_recall": round(score.recall, 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "execution_accuracy": ex_value,
                "execution_error": ex_error,
                "runner_error": error,
                "question": question,
                "gold_sql": gold_sql,
                "pred_sql": pred_sql,
                "schema_valid": schema_valid,
                "schema_violations": schema_violations,
            }
        )

    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    micro_f1 = (2 * micro_precision * micro_recall / (micro_precision + micro_recall)) if (micro_precision + micro_recall) else 0.0

    join_precision = join_tp / (join_tp + join_fp) if (join_tp + join_fp) else 0.0
    join_recall = join_tp / (join_tp + join_fn) if (join_tp + join_fn) else 0.0
    join_f1 = (2 * join_precision * join_recall / (join_precision + join_recall)) if (join_precision + join_recall) else 0.0

    nojoin_precision = nojoin_tp / (nojoin_tp + nojoin_fp) if (nojoin_tp + nojoin_fp) else 0.0
    nojoin_recall = nojoin_tp / (nojoin_tp + nojoin_fn) if (nojoin_tp + nojoin_fn) else 0.0
    nojoin_f1 = (2 * nojoin_precision * nojoin_recall / (nojoin_precision + nojoin_recall)) if (nojoin_precision + nojoin_recall) else 0.0

    ex_rate: Optional[float] = None
    if ex_available and ex_total:
        ex_rate = ex_hits / ex_total

    join_ex_rate: Optional[float] = None
    nojoin_ex_rate: Optional[float] = None
    if ex_available and join_ex_total:
        join_ex_rate = join_ex_hits / join_ex_total
    if ex_available and nojoin_ex_total:
        nojoin_ex_rate = nojoin_ex_hits / nojoin_ex_total

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write("Evaluation Report (growntruth)\n")
        f.write("===========================\n\n")
        f.write(f"Records: {len(records)}\n")
        avg_runtime_s = (runtime_s_total / runtime_s_count) if runtime_s_count > 0 else 0.0
        f.write(f"Average Inference Time (s): {avg_runtime_s:.4f}\n")
        f.write(f"Component Matching (micro) Precision: {micro_precision:.4f}\n")
        f.write(f"Component Matching (micro) Recall:    {micro_recall:.4f}\n")
        f.write(f"Component Matching (micro) F1:        {micro_f1:.4f}\n")

        schema_rate = (schema_valid_hits / len(records)) if records else 0.0
        f.write(f"Schema Validity: {schema_rate:.4f}  (valid {schema_valid_hits}/{len(records)})\n")
        f.write("\n")

        f.write("Component Matching Breakdown (by JOIN usage in gold_sql):\n")
        f.write(
            f"- No JOIN:  n={nojoin_n} | P={nojoin_precision:.4f} | R={nojoin_recall:.4f} | F1={nojoin_f1:.4f} "
            f"(TP={nojoin_tp}, FP={nojoin_fp}, FN={nojoin_fn})\n"
        )
        f.write(
            f"- JOIN:     n={join_n} | P={join_precision:.4f} | R={join_recall:.4f} | F1={join_f1:.4f} "
            f"(TP={join_tp}, FP={join_fp}, FN={join_fn})\n"
        )

        f.write("\n")

        f.write("Component Matching Breakdown (by Type):\n")
        for t in sorted(type_n.keys()):
            n = type_n[t]
            t_tp, t_fp, t_fn = type_tp[t], type_fp[t], type_fn[t]
            p = t_tp / (t_tp + t_fp) if (t_tp + t_fp) else 0.0
            r = t_tp / (t_tp + t_fn) if (t_tp + t_fn) else 0.0
            f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
            
            t_rt_avg = (type_rt_total[t] / type_rt_count[t]) if type_rt_count[t] > 0 else 0.0
            
            f.write(
                f"- {t:<10}: n={n:<3} | P={p:.4f} | R={r:.4f} | F1={f1:.4f} | Avg Inf Time={t_rt_avg:.4f}s "
                f"(TP={t_tp}, FP={t_fp}, FN={t_fn})\n"
            )

        f.write("\n")

        if use_mysql_ex:
            f.write("Execution Accuracy Breakdown (MySQL):\n")
        elif sqlite_ex_available:
            f.write("Execution Accuracy Breakdown (SQLite):\n")
        else:
            f.write("Execution Accuracy Breakdown:\n")

        if ex_available:
            if ex_rate is None:
                f.write("- AVG:      N/A (could not evaluate any items)\n")
            else:
                f.write(f"- AVG:      {ex_rate:.4f}  (evaluated {ex_total} items | EX=1: {ex_count_1}, EX=0: {ex_count_0}, Error: {ex_count_err})\n")

            if nojoin_ex_total:
                f.write(
                    f"- No JOIN:  {nojoin_ex_rate:.4f}  (evaluated {nojoin_ex_total} items | "
                    f"EX=1: {nojoin_ex_1}, EX=0: {nojoin_ex_0}, Error: {nojoin_ex_err})\n"
                )
            else:
                f.write("- No JOIN:  N/A (no evaluated items)\n")

            if join_ex_total:
                f.write(
                    f"- JOIN:     {join_ex_rate:.4f}  (evaluated {join_ex_total} items | "
                    f"EX=1: {join_ex_1}, EX=0: {join_ex_0}, Error: {join_ex_err})\n"
                )
            else:
                f.write("- JOIN:     N/A (no evaluated items)\n")

            f.write("\nExecution Accuracy Breakdown (by Type):\n")
            for t in sorted(type_n.keys()):
                t_tot = type_ex_total[t]
                t_hits = type_ex_hits[t]
                t_c1 = type_ex_1[t]
                t_c0 = type_ex_0[t]
                t_cerr = type_ex_err[t]
                if t_tot > 0:
                    t_rate = t_hits / t_tot
                    f.write(
                        f"- {t:<10}: {t_rate:.4f}  (evaluated {t_tot} items | "
                        f"EX=1: {t_c1}, EX=0: {t_c0}, Error: {t_cerr})\n"
                    )
                else:
                    f.write(f"- {t:<10}: N/A (no evaluated items)\n")

            if ex_rate is not None:
                f.write(
                    f"- {'AVG':<10}: {ex_rate:.4f}  (evaluated {ex_total} items | "
                    f"EX=1: {ex_count_1}, EX=0: {ex_count_0}, Error: {ex_count_err})\n"
                )
        else:
            f.write("- N/A (provide MySQL params or --db for SQLite)\n")

        if use_mysql_ex:
            f.write(f"\nMySQL DB: {args.mysql_user}@{args.mysql_host}:{int(args.mysql_port)}/{args.mysql_database}\n")
        elif sqlite_ex_available:
            f.write(f"\nSQLite DB: {db_path}\n")

        f.write("\n")

        f.write("Per-test details:\n\n")
        for row in sorted(per_test, key=lambda x: int(x["test_id"]) if str(x["test_id"]).isdigit() else 10**9):
            test_id_txt = _format_test_id(row.get("test_id"))
            ex_txt = "N/A" if row["execution_accuracy"] is None else ("1" if row["execution_accuracy"] else "0")

            f.write(f"TEST {test_id_txt} [{row.get('type', 'Unknown')}]\n")
            f.write(f"question: {_one_line(row.get('question', ''))}\n")

            f.write(f"schema_valid: {int(row.get('schema_valid') or 0)}\n")
            viols = row.get("schema_violations") or []
            if viols:
                f.write(f"schema_violations: {_one_line(' | '.join([str(v) for v in viols]))}\n")

            gold_sql = _clean_sql(row.get("gold_sql", ""))
            pred_sql = _clean_sql(row.get("pred_sql", ""))
            if gold_sql:
                f.write(f"gold_answer: {_one_line(gold_sql)}\n")
            else:
                f.write("gold_answer: \n")
            if pred_sql:
                f.write(f"pred_answer: {_one_line(pred_sql)}\n")
            else:
                f.write("pred_answer: \n")

            f.write(
                "score: "
                f"EX={ex_txt} | F1={row['component_f1']:.4f} | P={row['component_precision']:.4f} | R={row['component_recall']:.4f} "
                f"(TP={row.get('tp', 0)}, FP={row.get('fp', 0)}, FN={row.get('fn', 0)})\n"
            )
            if row.get("runner_error"):
                f.write(f"runner_error: {_one_line(str(row['runner_error']))}\n")
            if row.get("execution_error"):
                f.write(f"execution_error: {_one_line(str(row['execution_error']))}\n")
            f.write("\n")

        if schema_invalid_preview:
            f.write("Schema-invalid tests (preview):\n")
            for test_id_txt, msg in schema_invalid_preview:
                f.write(f"- TEST {test_id_txt}: {msg}\n")
            f.write("\n")

    print(f"Done. Wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
