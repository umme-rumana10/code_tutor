import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from flask import Flask, jsonify, request, g
import jwt

from database import (
    DatabaseClient,
    ensure_database_initialized,
)
from plagiarism import analyze_plagiarism_against_history
try:
    # Load environment variables from .env if present
    from dotenv import load_dotenv  # type: ignore

    load_dotenv()
except Exception:
    # dotenv is optional; ignore if not available
    pass


# ---------------- In-memory storage (can be swapped with DB later) ----------------
USERS: Dict[int, Dict[str, Any]] = {}
USERS_BY_EMAIL: Dict[str, int] = {}
SUBMISSIONS: Dict[int, List[Dict[str, Any]]] = {}
REVIEWS: List[Dict[str, Any]] = []
ASSIGNMENTS: List[Dict[str, Any]] = []

JWT_SECRET = os.environ.get("JWT_SECRET", "change-me")
JWT_ALG = "HS256"


def _generate_token(user: Dict[str, Any]) -> str:
    payload = {
        "sub": str(user["id"]),  # JWT subject must be string
        "role": user.get("role", "student"),
        "exp": datetime.utcnow() + timedelta(hours=6),
        "iat": datetime.utcnow(),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALG)


def _decode_token(token: str) -> Optional[Dict[str, Any]]:
    try:
        print(f"DEBUG: Decoding token with secret: {JWT_SECRET[:10]}...")
        result = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALG])
        print(f"DEBUG: Token decoded successfully: {result}")
        return result
    except Exception as e:
        print(f"DEBUG: Token decode failed: {e}")
        return None


def require_auth(roles: Optional[List[str]] = None):
    def decorator(fn):
        def wrapper(*args, **kwargs):
            token = request.headers.get("x-access-token", "")
            print(f"DEBUG: x-access-token header: '{token[:20]}...' (length: {len(token)})")
            claims = None
            if token:
                print(f"DEBUG: Token found, attempting decode...")
                claims = _decode_token(token)
            else:
                print(f"DEBUG: No x-access-token header found")
            if not claims:
                print("DEBUG: No valid claims, returning 401")
                return jsonify({"error": "Unauthorized"}), 401
            if roles and claims.get("role") not in roles:
                print(f"DEBUG: Role {claims.get('role')} not in allowed roles {roles}")
                return jsonify({"error": "Forbidden"}), 403
            g.user_id = claims.get("sub")
            g.role = claims.get("role")
            print(f"DEBUG: Auth successful for user {g.user_id} with role {g.role}")
            return fn(*args, **kwargs)
        wrapper.__name__ = fn.__name__
        return wrapper
    return decorator


def _run_python_code_safely(code: str, timeout_seconds: int = 5) -> Dict[str, Any]:
    """Execute Python code in an isolated subprocess with a timeout.

    Uses a temp directory and Python's isolated mode (-I) and without site (-S).
    Captures stdout/stderr and returns execution metadata.
    """
    temp_dir = tempfile.mkdtemp(prefix="student_exec_")
    source_path = os.path.join(temp_dir, "submission.py")
    with open(source_path, "w", encoding="utf-8") as f:
        f.write(code)

    # Command: run Python in isolated mode; no site imports; unbuffered output
    cmd = [sys.executable, "-I", "-S", "-u", source_path]

    try:
        proc = subprocess.run(
            cmd,
            cwd=temp_dir,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env={},  # empty env to minimize access to host settings
        )
        result = {
            "success": proc.returncode == 0,
            "return_code": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except subprocess.TimeoutExpired as e:
        result = {
            "success": False,
            "return_code": None,
            "stdout": e.stdout if isinstance(e.stdout, str) else (e.stdout.decode("utf-8", errors="ignore") if e.stdout else ""),
            "stderr": "Execution timed out",
        }
    except Exception as e:  # noqa: BLE001 - return error out
        result = {
            "success": False,
            "return_code": None,
            "stdout": "",
            "stderr": f"Execution failed: {e}",
        }
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    return result


def _run_pylint_on_code(code: str, timeout_seconds: int = 10) -> Dict[str, Any]:
    """Run pylint on provided code by writing to a temp file and invoking pylint CLI.

    Returns a dict with score (if parsable) and raw output.
    """
    temp_dir = tempfile.mkdtemp(prefix="pylint_")
    source_path = os.path.join(temp_dir, "submission.py")
    with open(source_path, "w", encoding="utf-8") as f:
        f.write(code)

    # Run pylint with a basic set of flags; ensure it does not exit non-zero to simplify handling
    # --score=y to emit the global evaluation
    cmd = [
        sys.executable,
        "-m",
        "pylint",
        "--exit-zero",
        "--score=y",
        source_path,
    ]

    try:
        proc = subprocess.run(
            cmd,
            cwd=temp_dir,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        stdout = proc.stdout
        stderr = proc.stderr

        score: Optional[float] = None
        # Pylint emits a line like: "Your code has been rated at 8.50/10"
        for line in stdout.splitlines():
            if "rated at" in line and "/10" in line:
                try:
                    before_slash = line.split("/10")[0]
                    score_str = before_slash.strip().split(" ")[-1]
                    score = float(score_str)
                except Exception:  # noqa: BLE001
                    score = None
                break

        return {
            "score": score,
            "output": stdout,
            "errors": stderr,
        }
    except subprocess.TimeoutExpired:
        return {"score": None, "output": "", "errors": "pylint timed out"}
    except Exception as e:  # noqa: BLE001
        return {"score": None, "output": "", "errors": f"pylint failed: {e}"}
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _ask_openai_for_feedback(code: str) -> Dict[str, Any]:
    """Ask OpenAI for feedback. If API not configured or fails, return graceful error."""
    try:
        from openai import OpenAI  # type: ignore
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "feedback": None, "error": f"OpenAI SDK not available: {e}"}

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return {"ok": False, "feedback": None, "error": "OPENAI_API_KEY not set"}

    try:
        client = OpenAI(api_key=api_key)
        prompt = (
            "You are a helpful Python tutor. Analyze the student's code for: "
            "1) likely logic errors, 2) missing edge cases, 3) suggestions to improve readability, "
            "and 4) a beginner-friendly explanation of what the code does. Respond concisely.\n\n"
            f"Student code:\n```python\n{code}\n```"
        )

        # Use Chat Completions to stay compatible
        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are an expert Python tutor."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        content = completion.choices[0].message.content if completion and completion.choices else None
        return {"ok": True, "feedback": content, "error": None}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "feedback": None, "error": str(e)}


def create_app(database_path: str = "code_tutor.sqlite3") -> Flask:
    app = Flask(__name__)

    # NOTE: Keeping existing DB initialization for compatibility, but switching
    # the new endpoints to use in-memory stores as requested.
    ensure_database_initialized(database_path)
    db = DatabaseClient(database_path)

    @app.route("/", methods=["GET"])
    def home() -> str:
        return "Backend is running!"

    @app.route("/test", methods=["GET"])
    def test() -> str:
        return """
<!DOCTYPE html>
<html>
<head>
    <title>API Test Console</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        .section { margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }
        button { padding: 10px 15px; margin: 5px; background: #007bff; color: white; border: none; border-radius: 3px; cursor: pointer; }
        button:hover { background: #0056b3; }
        textarea { width: 100%; height: 100px; margin: 10px 0; }
        .response { background: #f8f9fa; padding: 10px; border-radius: 3px; margin-top: 10px; }
        input[type="text"] { width: 100%; padding: 8px; margin: 5px 0; }
    </style>
</head>
<body>
    <h1>API Test Console</h1>
    
    <div class="section">
        <h3>JWT token (x-access-token)</h3>
        <input type="text" id="token" placeholder="Get a token from POST /login. Protected endpoints require this header.">
        <p><code>Invoke-RestMethod http://localhost:5000/profile -Headers @{ "x-access-token" = $token}</code></p>
    </div>
    
    <div class="section">
        <h3>GET Requests</h3>
        <button onclick="testEndpoint('GET', '/profile')">GET /profile</button>
        <button onclick="testEndpoint('GET', '/stats')">GET /stats</button>
        <button onclick="testEndpoint('GET', '/history')">GET /history</button>
    </div>
    
    <div class="section">
        <h3>Code for POST /analyze:</h3>
        <textarea id="code" placeholder="Enter Python code here">print('hello from /analyze')</textarea>
        <button onclick="testAnalyze()">POST /analyze</button>
    </div>
    
    <div class="section">
        <h3>Response:</h3>
        <div id="response" class="response">Ready to test...</div>
    </div>

    <script>
        async function testEndpoint(method, endpoint) {
            const token = document.getElementById('token').value;
            const headers = {};
            if (token) {
                headers['x-access-token'] = token;
                headers['Content-Type'] = 'application/json';
            }
            
            try {
                const response = await fetch(endpoint, {
                    method: method,
                    headers: headers
                });
                const text = await response.text();
                document.getElementById('response').innerHTML = 
                    `<strong>HTTP ${response.status}</strong><br><pre>${text}</pre>`;
            } catch (error) {
                document.getElementById('response').innerHTML = 
                    `<strong>Error:</strong><br><pre>${error.message}</pre>`;
            }
        }
        
        async function testAnalyze() {
            const token = document.getElementById('token').value;
            const code = document.getElementById('code').value;
            
            if (!token) {
                document.getElementById('response').innerHTML = 
                    '<strong>Error:</strong><br><pre>Please provide a JWT token first</pre>';
                return;
            }
            
            try {
                const response = await fetch('/analyze', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                        'x-access-token': token
                    },
                    body: JSON.stringify({
                        code: code
                    })
                });
                const text = await response.text();
                document.getElementById('response').innerHTML = 
                    `<strong>HTTP ${response.status}</strong><br><pre>${text}</pre>`;
            } catch (error) {
                document.getElementById('response').innerHTML = 
                    `<strong>Error:</strong><br><pre>${error.message}</pre>`;
            }
        }
    </script>
</body>
</html>
        """

    @app.route("/analyze", methods=["POST"])
    @require_auth()
    def analyze() -> Tuple[Any, int]:
        try:
            payload = request.get_json(force=True, silent=False)
        except Exception:
            return jsonify({"error": "Invalid JSON"}), 400

        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON payload"}), 400

        student_id = payload.get("student_id") or str(g.user_id)
        code = payload.get("code")

        if not student_id or not isinstance(student_id, str):
            return jsonify({"error": "student_id is required and must be a string"}), 400
        if not code or not isinstance(code, str):
            return jsonify({"error": "code is required and must be a string"}), 400

        # 1) Execute code
        exec_result = _run_python_code_safely(code)

        # 2) Pylint
        pylint_result = _run_pylint_on_code(code)

        # 3) OpenAI feedback
        ai_feedback = _ask_openai_for_feedback(code)

        # 4) Save submission into DB and in-memory store
        created_at = datetime.utcnow().isoformat() + "Z"
        submission_id = db.save_submission(
            student_id=student_id,
            code=code,
            pylint_score=pylint_result.get("score"),
            errors=(exec_result.get("stderr") or ""),
            feedback=(ai_feedback.get("feedback") if ai_feedback.get("ok") else ai_feedback.get("error")),
            exec_stdout=exec_result.get("stdout"),
            exec_stderr=exec_result.get("stderr"),
            success=1 if exec_result.get("success") else 0,
            created_at=created_at,
        )
        # Mirror into in-memory submissions
        try:
            sid_int = int(student_id) if str(student_id).isdigit() else student_id
        except Exception:
            sid_int = student_id
        SUBMISSIONS.setdefault(sid_int, []).append({
            "id": submission_id,
            "student_id": student_id,
            "code": code,
            "pylint_score": pylint_result.get("score"),
            "errors": exec_result.get("stderr") or "",
            "feedback": ai_feedback.get("feedback") if ai_feedback.get("ok") else ai_feedback.get("error"),
            "exec_stdout": exec_result.get("stdout"),
            "exec_stderr": exec_result.get("stderr"),
            "success": 1 if exec_result.get("success") else 0,
            "created_at": created_at,
        })

        # 5) Plagiarism check against past submissions for same student
        history = db.get_submissions_by_student(student_id)
        plagiarism = analyze_plagiarism_against_history(code, history)

        # 6) Build response with progress
        response = {
            "execution": {
                "success": exec_result.get("success"),
                "return_code": exec_result.get("return_code"),
                "stdout": exec_result.get("stdout"),
                "stderr": exec_result.get("stderr"),
            },
            "style": {
                "score": pylint_result.get("score"),
                "raw_output": pylint_result.get("output"),
                "errors": pylint_result.get("errors"),
            },
            "ai_feedback": ai_feedback,
            "plagiarism": plagiarism,
            "progress": history,
            "submission_id": submission_id,
        }
        return jsonify(response), 200

    @app.route("/progress/<student_id>", methods=["GET"])
    @require_auth()
    def progress(student_id: str) -> Tuple[Any, int]:
        if not student_id:
            return jsonify({"error": "student_id required"}), 400
        if g.role == "student" and str(student_id) != str(g.user_id):
            return jsonify({"error": "Forbidden"}), 403
        history = db.get_submissions_by_student(student_id)
        return jsonify({"student_id": student_id, "submissions": history}), 200

    # ---------------- User management ----------------
    @app.route("/register", methods=["POST"])
    def register() -> Tuple[Any, int]:
        data = request.get_json(force=True, silent=True) or {}
        email = (data.get("email") or "").strip().lower()
        password = data.get("password") or ""
        name = (data.get("name") or "").strip()
        if not email or not password or not name:
            return jsonify({"error": "email, password, name are required"}), 400
        if email in USERS_BY_EMAIL:
            return jsonify({"error": "email already registered"}), 409
        new_id = max(USERS.keys() or [0]) + 1
        USERS[new_id] = {
            "id": new_id,
            "email": email,
            "name": name,
            "role": "student",
            # WARNING: For demo only; replace with bcrypt/argon2 hashed password
            "password_hash": f"hash:{password}",
            "created_at": datetime.utcnow().isoformat() + "Z",
        }
        USERS_BY_EMAIL[email] = new_id
        return jsonify({"ok": True, "user": {"id": new_id, "email": email, "name": name, "role": "student"}}), 201

    @app.route("/login", methods=["POST"])
    def login() -> Tuple[Any, int]:
        data = request.get_json(force=True, silent=True) or {}
        email = (data.get("email") or "").strip().lower()
        password = data.get("password") or ""
        uid = USERS_BY_EMAIL.get(email)
        if not uid:
            return jsonify({"error": "invalid credentials"}), 401
        user = USERS.get(uid)
        if not user or user.get("password_hash") != f"hash:{password}":
            return jsonify({"error": "invalid credentials"}), 401
        token = _generate_token(user)
        return jsonify({"ok": True, "access_token": token, "user": {"id": user["id"], "email": user["email"], "name": user["name"], "role": user["role"]}}), 200

    @app.route("/profile", methods=["GET"])
    @require_auth()
    def profile() -> Tuple[Any, int]:
        user = USERS.get(int(g.user_id)) if str(g.user_id).isdigit() else None
        if not user:
            return jsonify({"error": "not found"}), 404
        return jsonify({"id": user["id"], "email": user["email"], "name": user["name"], "role": user["role"], "created_at": user["created_at"]}), 200

    # ---------------- History and stats ----------------
    @app.route("/history", methods=["GET"])
    @require_auth()
    def history() -> Tuple[Any, int]:
        student_id = request.args.get("student_id") or str(g.user_id)
        if g.role == "student" and str(student_id) != str(g.user_id):
            return jsonify({"error": "Forbidden"}), 403
        hist = db.get_submissions_by_student(student_id)
        return jsonify({"student_id": student_id, "submissions": hist}), 200

    @app.route("/stats", methods=["GET"])
    @require_auth()
    def stats() -> Tuple[Any, int]:
        student_id = request.args.get("student_id") or str(g.user_id)
        if g.role == "student" and str(student_id) != str(g.user_id):
            return jsonify({"error": "Forbidden"}), 403
        hist = db.get_submissions_by_student(student_id)
        total = len(hist)
        scores = [h["pylint_score"] for h in hist if h.get("pylint_score") is not None]
        latest_score = scores[-1] if scores else None
        avg_score = sum(scores) / len(scores) if scores else None
        return jsonify({
            "totals": {"submissions": total},
            "latest_score": latest_score,
            "avg_score": avg_score,
            "plagiarism_flags": 0,
        }), 200

    # ---------------- Learning support ----------------
    @app.route("/hint", methods=["POST"])
    @require_auth()
    def hint() -> Tuple[Any, int]:
        data = request.get_json(force=True, silent=True) or {}
        code = data.get("code") or ""
        question = data.get("question") or ""
        if not code or not question:
            return jsonify({"error": "code and question are required"}), 400
        # Placeholder; integrate with lint/runtime and OpenAI
        return jsonify({"hint": "Consider edge cases like empty inputs.", "sources": ["ai"]}), 200

    @app.route("/explanation", methods=["POST"])
    @require_auth()
    def explanation() -> Tuple[Any, int]:
        data = request.get_json(force=True, silent=True) or {}
        code = data.get("code") or ""
        focus = (data.get("focus") or "readability").lower()
        if not code:
            return jsonify({"error": "code is required"}), 400
        return jsonify({"explanation": f"High-level explanation focused on {focus}.", "outline": ["Overview", "Key steps", "Improvements"]}), 200

    # ---------------- Teacher/admin ----------------
    @app.route("/review", methods=["GET"])
    @require_auth(roles=["teacher", "admin"])
    def review_list() -> Tuple[Any, int]:
        status = request.args.get("status")
        if status:
            items = [r for r in REVIEWS if r.get("status") == status]
        else:
            items = list(REVIEWS)
        return jsonify({"reviews": items}), 200

    @app.route("/assignments", methods=["POST"])
    @require_auth(roles=["teacher", "admin"])
    def create_assignment() -> Tuple[Any, int]:
        data = request.get_json(force=True, silent=True) or {}
        title = (data.get("title") or "").strip()
        if not title:
            return jsonify({"error": "title is required"}), 400
        new_id = (ASSIGNMENTS[-1]["id"] + 1) if ASSIGNMENTS else 1
        item = {
            "id": new_id,
            "title": title,
            "description": data.get("description"),
            "starter_code": data.get("starter_code"),
            "due_at": data.get("due_at"),
            "created_by": g.user_id,
            "created_at": datetime.utcnow().isoformat() + "Z",
        }
        ASSIGNMENTS.append(item)
        return jsonify({"ok": True, "assignment": item}), 201

    @app.route("/assignments", methods=["GET"])
    @require_auth()
    def list_assignments() -> Tuple[Any, int]:
        return jsonify({"assignments": list(ASSIGNMENTS)}), 200

    return app


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app = create_app()
    app.run(host="0.0.0.0", port=port, debug=True)


