import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "bullying_detection.db")


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            filename TEXT NOT NULL,
            transcript TEXT,
            predicted_label TEXT NOT NULL,
            confidence REAL NOT NULL,
            client_ip TEXT,
            device_id TEXT
        )
    """)
    cursor.execute("PRAGMA table_info(detections)")
    existing_cols = [row[1] for row in cursor.fetchall()]
    if "device_id" not in existing_cols:
        cursor.execute("ALTER TABLE detections ADD COLUMN device_id TEXT")
    conn.commit()
    conn.close()


def insert_detection(filename, transcript, predicted_label, confidence, client_ip=None, device_id=None):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO detections (timestamp, filename, transcript, predicted_label, confidence, client_ip, device_id)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(),
        filename,
        transcript,
        predicted_label,
        confidence,
        client_ip,
        device_id
    ))
    conn.commit()
    inserted_id = cursor.lastrowid
    conn.close()
    return inserted_id


def get_history(label=None, start_date=None, end_date=None, min_confidence=None, limit=100):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    query = "SELECT * FROM detections WHERE 1=1"
    params = []

    if label:
        query += " AND predicted_label = ?"
        params.append(label)
    if start_date:
        query += " AND timestamp >= ?"
        params.append(start_date)
    if end_date:
        query += " AND timestamp <= ?"
        params.append(end_date)
    if min_confidence is not None:
        query += " AND confidence >= ?"
        params.append(min_confidence)

    query += " ORDER BY timestamp DESC LIMIT ?"
    params.append(limit)

    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()

    return [dict(row) for row in rows]


def get_stats():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM detections")
    total = cursor.fetchone()[0]

    cursor.execute("SELECT predicted_label, COUNT(*) FROM detections GROUP BY predicted_label")
    per_label = dict(cursor.fetchall())

    conn.close()
    return {"total_detections": total, "per_label": per_label}
