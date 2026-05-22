import sqlite3
import os
from datetime import datetime

DB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "database")
DB_PATH = os.path.join(DB_DIR, "focustrack.db")
SCREENSHOTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "screenshots")
REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset")
ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")

def init_db():
    """Initializes directories and creates the database schema if they don't exist."""
    # Ensure all required project folders exist
    for directory in [DB_DIR, SCREENSHOTS_DIR, REPORTS_DIR, MODELS_DIR, DATASET_DIR, ASSETS_DIR]:
        os.makedirs(directory, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Enable foreign keys
    cursor.execute("PRAGMA foreign_keys = ON;")

    # 1. Candidates table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS candidates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL,
            roll_number TEXT UNIQUE NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # 2. Sessions table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_id INTEGER NOT NULL,
            start_time TEXT NOT NULL,
            end_time TEXT,
            focus_score REAL DEFAULT 100.0,
            risk_score REAL DEFAULT 0.0,
            status TEXT DEFAULT 'Running',
            report_path TEXT,
            FOREIGN KEY (candidate_id) REFERENCES candidates(id) ON DELETE CASCADE
        )
    """)

    # 3. Violations table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS violations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            type TEXT NOT NULL,
            severity TEXT NOT NULL,
            screenshot_path TEXT,
            FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
        )
    """)

    # 4. Reports table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            pdf_path TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
        )
    """)

    conn.commit()
    conn.close()

def get_connection():
    """Returns a connection to the SQLite database."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

# Candidate Functions
def add_candidate(name, email, roll_number):
    """Adds a new candidate or returns existing if roll number matches."""
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO candidates (name, email, roll_number) VALUES (?, ?, ?)",
            (name, email, roll_number)
        )
        conn.commit()
        candidate_id = cursor.lastrowid
    except sqlite3.IntegrityError:
        # Candidate already exists, fetch ID
        cursor.execute("SELECT id FROM candidates WHERE roll_number = ?", (roll_number,))
        candidate_id = cursor.fetchone()[0]
    finally:
        conn.close()
    return candidate_id

def get_candidate_by_roll_number(roll_number):
    """Fetches candidate details by roll number."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM candidates WHERE roll_number = ?", (roll_number,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def get_candidate(candidate_id):
    """Fetches candidate details by ID."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM candidates WHERE id = ?", (candidate_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

# Session Functions
def start_session(candidate_id):
    """Starts a monitoring session for a candidate."""
    conn = get_connection()
    cursor = conn.cursor()
    start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        "INSERT INTO sessions (candidate_id, start_time, status) VALUES (?, ?, 'Running')",
        (candidate_id, start_time)
    )
    conn.commit()
    session_id = cursor.lastrowid
    conn.close()
    return session_id

def end_session(session_id, focus_score, risk_score, status="Completed", report_path=None):
    """Closes a monitoring session with final statistics."""
    conn = get_connection()
    cursor = conn.cursor()
    end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        """
        UPDATE sessions 
        SET end_time = ?, focus_score = ?, risk_score = ?, status = ?, report_path = ?
        WHERE id = ?
        """,
        (end_time, focus_score, risk_score, status, report_path, session_id)
    )
    conn.commit()
    conn.close()

def get_session(session_id):
    """Gets detailed info about a specific session, including candidate info."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT s.*, c.name as candidate_name, c.email as candidate_email, c.roll_number as candidate_roll
        FROM sessions s
        JOIN candidates c ON s.candidate_id = c.id
        WHERE s.id = ?
    """, (session_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def get_all_sessions():
    """Gets all sessions in the system."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT s.*, c.name as candidate_name, c.roll_number as candidate_roll
        FROM sessions s
        JOIN candidates c ON s.candidate_id = c.id
        ORDER BY s.id DESC
    """)
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

# Violation Functions
def add_violation(session_id, violation_type, severity, screenshot_path=None):
    """Logs a violation event during a session."""
    conn = get_connection()
    cursor = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        """
        INSERT INTO violations (session_id, timestamp, type, severity, screenshot_path)
        VALUES (?, ?, ?, ?, ?)
        """,
        (session_id, timestamp, violation_type, severity, screenshot_path)
    )
    conn.commit()
    violation_id = cursor.lastrowid
    conn.close()
    return violation_id

def get_session_violations(session_id):
    """Retrieves all violations for a given session."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM violations WHERE session_id = ? ORDER BY timestamp ASC",
        (session_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

# Report Functions
def add_report(session_id, pdf_path):
    """Registers a generated PDF report in the database."""
    conn = get_connection()
    cursor = conn.cursor()
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        "INSERT INTO reports (session_id, created_at, pdf_path) VALUES (?, ?, ?)",
        (session_id, created_at, pdf_path)
    )
    # Also update the session record with the report path
    cursor.execute(
        "UPDATE sessions SET report_path = ? WHERE id = ?",
        (pdf_path, session_id)
    )
    conn.commit()
    report_id = cursor.lastrowid
    conn.close()
    return report_id

# Initialize database schema immediately on import to prevent missing tables.
init_db()
