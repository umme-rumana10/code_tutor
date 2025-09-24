import sqlite3
from typing import Any, Dict, List, Optional


def ensure_database_initialized(database_path: str) -> None:
    conn = sqlite3.connect(database_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS submissions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                code TEXT NOT NULL,
                pylint_score REAL,
                errors TEXT,
                feedback TEXT,
                exec_stdout TEXT,
                exec_stderr TEXT,
                success INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


class DatabaseClient:
    def __init__(self, database_path: str) -> None:
        self.database_path = database_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.database_path)
        conn.row_factory = sqlite3.Row
        return conn

    def save_submission(
        self,
        *,
        student_id: str,
        code: str,
        pylint_score: Optional[float],
        errors: Optional[str],
        feedback: Optional[str],
        exec_stdout: Optional[str],
        exec_stderr: Optional[str],
        success: int,
        created_at: str,
    ) -> int:
        conn = self._connect()
        try:
            cur = conn.execute(
                """
                INSERT INTO submissions (
                    student_id, code, pylint_score, errors, feedback,
                    exec_stdout, exec_stderr, success, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    student_id,
                    code,
                    pylint_score,
                    errors,
                    feedback,
                    exec_stdout,
                    exec_stderr,
                    success,
                    created_at,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)
        finally:
            conn.close()

    def get_submissions_by_student(self, student_id: str) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            cur = conn.execute(
                """
                SELECT id, student_id, code, pylint_score, errors, feedback,
                       exec_stdout, exec_stderr, success, created_at
                FROM submissions
                WHERE student_id = ?
                ORDER BY datetime(created_at) ASC, id ASC
                """,
                (student_id,),
            )
            rows = cur.fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()




