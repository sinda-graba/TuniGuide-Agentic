"""
sql_db.py
---------
Base relationnelle SQLite de TuniGuide et exécution de requêtes en LECTURE SEULE.

  python src/sql_db.py      # (re)crée data/sql/tuniguide.db depuis schema.sql et seed.sql

Les données sont fictives (démonstration).

Protection en lecture seule, à trois niveaux :
  1. connexion SQLite ouverte avec mode=ro ;
  2. "authorizer" SQLite : seules les opérations de lecture sur les 3 tables sont permises ;
  3. une seule instruction par appel, nombre de lignes et temps d'exécution bornés.
"""

import sqlite3
import time
from pathlib import Path

SQL_DIR = Path(__file__).resolve().parent.parent / "data" / "sql"
DB_PATH = SQL_DIR / "tuniguide.db"

MAX_ROWS = 50
TIMEOUT_S = 3.0
TABLES = {"destinations", "hebergements", "activites"}


def build_database(db_path: Path = DB_PATH) -> Path:
    """Recrée la base à partir des scripts de création et d'alimentation."""
    db_path.unlink(missing_ok=True)
    con = sqlite3.connect(db_path)
    try:
        for script in ("schema.sql", "seed.sql"):
            con.executescript((SQL_DIR / script).read_text(encoding="utf-8"))
        con.commit()
    finally:
        con.close()
    return db_path


def destination_names() -> str:
    return ", ".join(r[0] for r in run_select("SELECT nom FROM destinations ORDER BY id")["rows"])


def schema_description() -> str:
    """Schéma et valeurs possibles, injectés dans le prompt de l'agent."""
    schema = (SQL_DIR / "schema.sql").read_text(encoding="utf-8")
    return (f"{schema}\nValeurs exactes de destinations.nom : {destination_names()}. "
            "Associe les zones des documents à ces noms (ex. « Djerba-Zarzis » → 'Djerba').")


def _authorizer(action, arg1, arg2, db_name, trigger):
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ and arg1 in TABLES:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def run_select(query: str, db_path: Path = DB_PATH) -> dict:
    """
    Exécute une requête SELECT et retourne {"columns", "rows", "truncated"}.
    Lève sqlite3.Error (requête invalide ou interdite).
    """
    if not db_path.exists():
        build_database(db_path)

    con = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        con.set_authorizer(_authorizer)
        deadline = time.monotonic() + TIMEOUT_S
        con.set_progress_handler(lambda: time.monotonic() > deadline, 1000)
        cursor = con.execute(query)          # refuse les instructions multiples
        rows = cursor.fetchmany(MAX_ROWS + 1)
        columns = [d[0] for d in cursor.description or []]
        return {
            "columns": columns,
            "rows": [list(r) for r in rows[:MAX_ROWS]],
            "truncated": len(rows) > MAX_ROWS,
        }
    finally:
        con.close()


if __name__ == "__main__":
    print(f"Base créée : {build_database()}")
