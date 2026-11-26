import hashlib
import psycopg
from config import Config

def get_conn():
    return psycopg.connect(Config.POSTGRES_URI, autocommit=True)

def init_users_table():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT NOW()
        );
    """)
    conn.close()

def hash_password(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()

def signup(user_id: str, password: str) -> bool:
    try:
        conn = get_conn()
        cur = conn.cursor()
        cur.execute("INSERT INTO users (user_id, password_hash) VALUES (%s, %s)",
                    (user_id, hash_password(password)))
        conn.close()
        return True
    except Exception:
        return False  # User already exists

def login(user_id: str, password: str) -> bool:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT password_hash FROM users WHERE user_id=%s", (user_id,))
    row = cur.fetchone()
    conn.close()
    if not row:
        return False
    return row[0] == hash_password(password)