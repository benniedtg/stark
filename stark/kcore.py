"""Run iterative k-core SQL with a concrete k substituted in"""
from pathlib import Path

def run_kcore(conn, k: int) -> None:
    sql = Path("sql/kcore.sql").read_text().replace("__K__", str(int(k)))
    with conn.cursor() as cur:
        cur.execute(sql)
        