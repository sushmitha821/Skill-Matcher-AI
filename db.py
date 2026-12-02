import sqlite3
import hashlib
import os
import hmac

DB_FILE = "skillmatch.db"   # this file is created automatically


def get_connection():
    return sqlite3.connect(DB_FILE)


def init_db():
    """Create the tables if they do not exist yet."""
    con = get_connection()
    con.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )""")
    con.execute("""
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            overall REAL,
            skill_score REAL,
            similarity REAL,
            matched TEXT,
            missing TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )""")
    con.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            email TEXT,
            message TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )""")
    con.commit()
    con.close()


def _hash(password, salt_bytes):
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode(), salt_bytes, 100_000
    ).hex()


# ---------- users ----------
def create_user(email, password):
    """Returns (True, message) or (False, message)."""
    email = email.strip().lower()
    salt = os.urandom(16)
    con = get_connection()
    try:
        con.execute(
            "INSERT INTO users (email, password_hash, salt) VALUES (?, ?, ?)",
            (email, _hash(password, salt), salt.hex()),
        )
        con.commit()
        return True, "Account created! You can log in now."
    except sqlite3.IntegrityError:
        return False, "This email is already registered."
    finally:
        con.close()


def check_login(email, password):
    """Returns {'id':..., 'email':...} if correct, else None."""
    email = email.strip().lower()
    con = get_connection()
    row = con.execute(
        "SELECT id, password_hash, salt FROM users WHERE email = ?", (email,)
    ).fetchone()
    con.close()
    if row is None:
        return None
    user_id, stored_hash, salt_hex = row
    if hmac.compare_digest(stored_hash, _hash(password, bytes.fromhex(salt_hex))):
        return {"id": user_id, "email": email}
    return None


# ---------- analyses ----------
def save_analysis(user_id, overall, skill_score, similarity, matched, missing):
    con = get_connection()
    con.execute(
        "INSERT INTO analyses (user_id, overall, skill_score, similarity, matched, missing) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (user_id, overall, skill_score, similarity,
         ", ".join(matched), ", ".join(missing)),
    )
    con.commit()
    con.close()


def get_history(user_id):
    con = get_connection()
    rows = con.execute(
        "SELECT created_at, overall, skill_score, similarity, matched, missing "
        "FROM analyses WHERE user_id = ? ORDER BY id DESC",
        (user_id,),
    ).fetchall()
    con.close()
    return rows


# ---------- contact messages ----------
def save_message(name, email, message):
    con = get_connection()
    con.execute(
        "INSERT INTO messages (name, email, message) VALUES (?, ?, ?)",
        (name, email, message),
    )
    con.commit()
    con.close()