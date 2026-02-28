"""
database.py - BridgeMind v3
Complete SQLite schema:
  users            - user profiles
  daily_logs       - multiple entries per day supported
  ai_conversations - full chat history per user
  mood_updates     - quick mood updates (between full check-ins)
  matches          - peer matching suggestions
  invitations      - peer connection invitations with accept/decline
"""
import sqlite3, json
from datetime import datetime, date, timedelta
from pathlib import Path

DB_PATH = "data/bridgemind.db"
Path("data").mkdir(exist_ok=True)

def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_conn()
    c = conn.cursor()

    c.execute("""CREATE TABLE IF NOT EXISTS users (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        username         TEXT UNIQUE NOT NULL,
        age              INTEGER,
        gender           TEXT,
        social_situation TEXT,
        loneliness_base  INTEGER,
        stress_base      INTEGER,
        social_freq      TEXT,
        interests        TEXT,
        created_at       TEXT DEFAULT (datetime('now'))
    )""")

    c.execute("""CREATE TABLE IF NOT EXISTS daily_logs (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id          INTEGER NOT NULL,
        log_date         TEXT NOT NULL,
        entry_num        INTEGER DEFAULT 1,
        timestamp        TEXT DEFAULT (datetime('now')),
        free_text        TEXT,
        energy           INTEGER,
        isolation        INTEGER,
        anxiety          INTEGER,
        mood_tags        TEXT,
        nlp_label        TEXT,
        nlp_confidence   REAL,
        composite_score  REAL,
        status           TEXT,
        FOREIGN KEY (user_id) REFERENCES users(id)
    )""")

    c.execute("""CREATE TABLE IF NOT EXISTS mood_updates (
        id        INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id   INTEGER NOT NULL,
        log_id    INTEGER,
        timestamp TEXT DEFAULT (datetime('now')),
        note      TEXT,
        mood      TEXT,
        FOREIGN KEY (user_id) REFERENCES users(id)
    )""")

    c.execute("""CREATE TABLE IF NOT EXISTS ai_conversations (
        id        INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id   INTEGER NOT NULL,
        log_id    INTEGER,
        timestamp TEXT DEFAULT (datetime('now')),
        role      TEXT NOT NULL,
        message   TEXT NOT NULL,
        context   TEXT,
        FOREIGN KEY (user_id) REFERENCES users(id)
    )""")

    c.execute("""CREATE TABLE IF NOT EXISTS matches (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id_1        INTEGER,
        user_id_2        INTEGER,
        similarity_score REAL,
        match_reason     TEXT,
        created_at       TEXT DEFAULT (datetime('now')),
        status           TEXT DEFAULT 'pending'
    )""")

    # ── NEW: invitations table ─────────────────────────────────────────────
    c.execute("""CREATE TABLE IF NOT EXISTS invitations (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        sender_id    INTEGER NOT NULL,
        receiver_id  INTEGER NOT NULL,
        message      TEXT DEFAULT '',
        status       TEXT DEFAULT 'pending',
        created_at   TEXT DEFAULT (datetime('now')),
        responded_at TEXT,
        FOREIGN KEY (sender_id)   REFERENCES users(id),
        FOREIGN KEY (receiver_id) REFERENCES users(id)
    )""")

    conn.commit()
    conn.close()

# ── USERS ──────────────────────────────────────────────────────────────────────
def create_user(username, age, gender, social_situation,
                loneliness_base, stress_base, social_freq, interests):
    conn = get_conn()
    try:
        conn.execute("""INSERT INTO users
            (username,age,gender,social_situation,loneliness_base,stress_base,social_freq,interests)
            VALUES (?,?,?,?,?,?,?,?)""",
            (username, age, gender, social_situation, loneliness_base, stress_base,
             social_freq, json.dumps(interests)))
        conn.commit()
        row = conn.execute("SELECT id FROM users WHERE username=?", (username,)).fetchone()
        return row["id"]
    except sqlite3.IntegrityError:
        return None
    finally:
        conn.close()

def get_user(username):
    conn = get_conn()
    row = conn.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
    conn.close()
    return dict(row) if row else None

def get_user_by_id(user_id):
    conn = get_conn()
    row = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    conn.close()
    return dict(row) if row else None

def get_all_users():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM users").fetchall()
    conn.close()
    return [dict(r) for r in rows]

def user_exists(username):
    return get_user(username) is not None

# ── DAILY LOGS ─────────────────────────────────────────────────────────────────
def save_daily_log(user_id, free_text, energy, isolation, anxiety,
                   mood_tags, nlp_label, nlp_confidence, composite_score, status):
    conn  = get_conn()
    today = date.today().strftime("%Y-%m-%d")
    now   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row   = conn.execute(
        "SELECT MAX(entry_num) as mx FROM daily_logs WHERE user_id=? AND log_date=?",
        (user_id, today)).fetchone()
    entry_num = (row["mx"] or 0) + 1
    conn.execute("""INSERT INTO daily_logs
        (user_id,log_date,entry_num,timestamp,free_text,energy,isolation,anxiety,
         mood_tags,nlp_label,nlp_confidence,composite_score,status)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (user_id, today, entry_num, now, free_text, energy, isolation, anxiety,
         mood_tags, nlp_label, nlp_confidence, composite_score, status))
    conn.commit()
    log_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()
    return log_id, entry_num

def get_user_logs(user_id, limit=90):
    conn = get_conn()
    rows = conn.execute("""SELECT * FROM daily_logs WHERE user_id=?
        ORDER BY log_date DESC, entry_num DESC LIMIT ?""",
        (user_id, limit)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_today_logs(user_id):
    today = date.today().strftime("%Y-%m-%d")
    conn  = get_conn()
    rows  = conn.execute("""SELECT * FROM daily_logs WHERE user_id=? AND log_date=?
        ORDER BY entry_num ASC""", (user_id, today)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_today_entry_count(user_id):
    today = date.today().strftime("%Y-%m-%d")
    conn  = get_conn()
    row   = conn.execute(
        "SELECT COUNT(*) as cnt FROM daily_logs WHERE user_id=? AND log_date=?",
        (user_id, today)).fetchone()
    conn.close()
    return row["cnt"]

def get_streak(user_id):
    conn = get_conn()
    rows = conn.execute("""SELECT DISTINCT log_date FROM daily_logs
        WHERE user_id=? ORDER BY log_date DESC""", (user_id,)).fetchall()
    conn.close()
    if not rows: return 0
    streak = 0
    today  = date.today()
    for i, r in enumerate(rows):
        if r["log_date"] == (today - timedelta(days=i)).strftime("%Y-%m-%d"):
            streak += 1
        else:
            break
    return streak

def get_weekly_avg(user_id):
    conn = get_conn()
    rows = conn.execute("""SELECT log_date,
        AVG(energy) as e, AVG(isolation) as i, AVG(anxiety) as a,
        AVG(composite_score) as cs, COUNT(*) as cnt,
        GROUP_CONCAT(status) as statuses
        FROM daily_logs WHERE user_id=?
        GROUP BY log_date ORDER BY log_date DESC LIMIT 14""",
        (user_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

# ── MOOD UPDATES ───────────────────────────────────────────────────────────────
def save_mood_update(user_id, note, mood, log_id=None):
    conn = get_conn()
    conn.execute("INSERT INTO mood_updates (user_id,log_id,note,mood) VALUES (?,?,?,?)",
                 (user_id, log_id, note, mood))
    conn.commit()
    conn.close()

def get_mood_updates(user_id, limit=20):
    conn = get_conn()
    rows = conn.execute("""SELECT * FROM mood_updates WHERE user_id=?
        ORDER BY timestamp DESC LIMIT ?""", (user_id, limit)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

# ── AI CONVERSATIONS ───────────────────────────────────────────────────────────
def save_message(user_id, role, message, log_id=None, context=None):
    conn = get_conn()
    conn.execute("""INSERT INTO ai_conversations (user_id,log_id,role,message,context)
        VALUES (?,?,?,?,?)""", (user_id, log_id, role, message, context))
    conn.commit()
    conn.close()

def get_conversation(user_id, limit=80):
    conn = get_conn()
    rows = conn.execute("""SELECT * FROM ai_conversations WHERE user_id=?
        ORDER BY timestamp ASC LIMIT ?""", (user_id, limit)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_last_n_messages(user_id, n=6):
    conn = get_conn()
    rows = conn.execute("""SELECT * FROM ai_conversations WHERE user_id=?
        ORDER BY timestamp DESC LIMIT ?""", (user_id, n)).fetchall()
    conn.close()
    return [dict(r) for r in reversed(rows)]

def clear_conversation(user_id):
    conn = get_conn()
    conn.execute("DELETE FROM ai_conversations WHERE user_id=?", (user_id,))
    conn.commit()
    conn.close()

# ── MATCHES ────────────────────────────────────────────────────────────────────
def save_match(user_id_1, user_id_2, similarity_score, match_reason):
    conn = get_conn()
    conn.execute("""INSERT INTO matches (user_id_1,user_id_2,similarity_score,match_reason)
        VALUES (?,?,?,?)""", (user_id_1, user_id_2, similarity_score, match_reason))
    conn.commit()
    conn.close()

# ── INVITATIONS ────────────────────────────────────────────────────────────────
def send_invitation(sender_id, receiver_id, message=""):
    """Send an anonymous invitation. Returns invitation id or None if duplicate."""
    conn = get_conn()
    # Check if a pending invitation already exists between these two users
    existing = conn.execute("""
        SELECT id FROM invitations
        WHERE sender_id=? AND receiver_id=? AND status='pending'
    """, (sender_id, receiver_id)).fetchone()
    if existing:
        conn.close()
        return None  # already sent
    conn.execute("""INSERT INTO invitations (sender_id, receiver_id, message)
        VALUES (?,?,?)""", (sender_id, receiver_id, message))
    conn.commit()
    inv_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()
    return inv_id

def get_pending_invitations(user_id):
    """Get all pending invitations received by this user."""
    conn = get_conn()
    rows = conn.execute("""
        SELECT i.*, u.age, u.social_situation, u.interests, u.social_freq
        FROM invitations i
        JOIN users u ON u.id = i.sender_id
        WHERE i.receiver_id=? AND i.status='pending'
        ORDER BY i.created_at DESC
    """, (user_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_sent_invitations(user_id):
    """Get all invitations sent by this user."""
    conn = get_conn()
    rows = conn.execute("""
        SELECT i.*, u.age, u.social_situation
        FROM invitations i
        JOIN users u ON u.id = i.receiver_id
        WHERE i.sender_id=? 
        ORDER BY i.created_at DESC
    """, (user_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def respond_invitation(invitation_id, user_id, accept: bool):
    """Accept or decline an invitation. Only the receiver can respond."""
    status = "accepted" if accept else "declined"
    now    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn   = get_conn()
    conn.execute("""
        UPDATE invitations SET status=?, responded_at=?
        WHERE id=? AND receiver_id=?
    """, (status, now, invitation_id, user_id))
    conn.commit()
    affected = conn.execute("SELECT changes()").fetchone()[0]
    conn.close()
    return affected > 0

def get_accepted_connections(user_id):
    """Get all users connected (invitation accepted in either direction)."""
    conn = get_conn()
    rows = conn.execute("""
        SELECT i.id as inv_id, i.sender_id, i.receiver_id, i.created_at, i.responded_at,
               u.age, u.social_situation, u.interests, u.social_freq, u.loneliness_base
        FROM invitations i
        JOIN users u ON u.id = CASE
            WHEN i.sender_id=? THEN i.receiver_id
            ELSE i.sender_id
        END
        WHERE (i.sender_id=? OR i.receiver_id=?) AND i.status='accepted'
        ORDER BY i.responded_at DESC
    """, (user_id, user_id, user_id)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def count_pending_invitations(user_id):
    conn = get_conn()
    row  = conn.execute("""SELECT COUNT(*) as cnt FROM invitations
        WHERE receiver_id=? AND status='pending'""", (user_id,)).fetchone()
    conn.close()
    return row["cnt"]

# ── PEER MESSAGES ──────────────────────────────────────────────────────────────
def _ensure_peer_messages_table(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS peer_messages (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        sender_id   INTEGER NOT NULL,
        receiver_id INTEGER NOT NULL,
        message     TEXT NOT NULL,
        sent_at     TEXT DEFAULT (datetime('now')),
        read_at     TEXT,
        FOREIGN KEY (sender_id)   REFERENCES users(id),
        FOREIGN KEY (receiver_id) REFERENCES users(id)
    )""")

def send_peer_message(sender_id, receiver_id, message):
    """Send a message between two connected users. Returns message id."""
    conn = get_conn()
    _ensure_peer_messages_table(conn)
    conn.execute("""INSERT INTO peer_messages (sender_id, receiver_id, message)
        VALUES (?,?,?)""", (sender_id, receiver_id, message))
    conn.commit()
    msg_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()
    return msg_id

def get_peer_conversation(user_id, other_id, limit=100):
    """Get all messages between two users, oldest first."""
    conn = get_conn()
    _ensure_peer_messages_table(conn)
    rows = conn.execute("""
        SELECT * FROM peer_messages
        WHERE (sender_id=? AND receiver_id=?) OR (sender_id=? AND receiver_id=?)
        ORDER BY sent_at ASC LIMIT ?
    """, (user_id, other_id, other_id, user_id, limit)).fetchall()
    # Mark unread messages as read
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute("""UPDATE peer_messages SET read_at=?
        WHERE receiver_id=? AND sender_id=? AND read_at IS NULL""",
        (now, user_id, other_id))
    conn.commit()
    conn.close()
    return [dict(r) for r in rows]

def count_unread_peer_messages(user_id):
    """Count total unread messages received by this user."""
    conn = get_conn()
    _ensure_peer_messages_table(conn)
    row = conn.execute("""SELECT COUNT(*) as cnt FROM peer_messages
        WHERE receiver_id=? AND read_at IS NULL""", (user_id,)).fetchone()
    conn.close()
    return row["cnt"]

def count_unread_from(user_id, other_id):
    """Count unread messages from a specific user."""
    conn = get_conn()
    _ensure_peer_messages_table(conn)
    row = conn.execute("""SELECT COUNT(*) as cnt FROM peer_messages
        WHERE receiver_id=? AND sender_id=? AND read_at IS NULL""",
        (user_id, other_id)).fetchone()
    conn.close()
    return row["cnt"]

def get_last_peer_message(user_id, other_id):
    """Get the most recent message between two users."""
    conn = get_conn()
    _ensure_peer_messages_table(conn)
    row = conn.execute("""
        SELECT * FROM peer_messages
        WHERE (sender_id=? AND receiver_id=?) OR (sender_id=? AND receiver_id=?)
        ORDER BY sent_at DESC LIMIT 1
    """, (user_id, other_id, other_id, user_id)).fetchone()
    conn.close()
    return dict(row) if row else None


if __name__ == "__main__":
    init_db()
    print("Database initialized.")