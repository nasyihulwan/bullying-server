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
    if "filtered_reason" not in existing_cols:
        # NULL = prediksi murni dari classifier; terisi = label di-override paksa
        # jadi "Normal" oleh gate no_speech/hallucinated/low_confidence di model_service.py.
        # Transkrip TETAP disimpan apa adanya untuk filtered_reason=hallucinated_transcript
        # /low_confidence (supaya tetap bisa diverifikasi manual). Pengecualian:
        # filtered_reason=no_speech transcript-nya diganti placeholder "noise" (v2026-08-11)
        # karena Whisper sering ngarang teks boilerplate ("Terima kasih...") dari audio
        # senyap yang nol nilai diagnostiknya -- file audio asli tetap tersimpan terpisah
        # buat verifikasi manual, cuma teks halusinasinya yang disembunyikan.
        cursor.execute("ALTER TABLE detections ADD COLUMN filtered_reason TEXT")
    # Tabel baru: students. TIDAK mengubah struktur tabel `detections` yang
    # sudah berjalan di production — relasi dibuat "lunak" (soft relation)
    # lewat pencocokan kolom device_id di kedua tabel, bukan FOREIGN KEY SQL
    # literal. Ini supaya baris `detections` lama yang device_id-nya belum
    # terdaftar di `students` (atau NULL) tetap valid dan tidak ada risiko
    # migrasi/backfill terhadap data production yang sudah ada.
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            kelas TEXT NOT NULL,
            nis TEXT,
            no_absen INTEGER,
            device_id TEXT UNIQUE,
            parent_name TEXT,
            parent_phone TEXT,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def insert_detection(filename, transcript, predicted_label, confidence, client_ip=None,
                      device_id=None, filtered_reason=None):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO detections
            (timestamp, filename, transcript, predicted_label, confidence, client_ip, device_id, filtered_reason)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(),
        filename,
        transcript,
        predicted_label,
        confidence,
        client_ip,
        device_id,
        filtered_reason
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


def get_stats(start_date=None, end_date=None):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    where = " WHERE 1=1"
    params = []
    if start_date:
        where += " AND timestamp >= ?"
        params.append(start_date)
    if end_date:
        where += " AND timestamp <= ?"
        params.append(end_date)

    cursor.execute(f"SELECT COUNT(*) FROM detections{where}", params)
    total = cursor.fetchone()[0]

    cursor.execute(
        f"SELECT predicted_label, COUNT(*) FROM detections{where} GROUP BY predicted_label",
        params
    )
    per_label = dict(cursor.fetchall())

    conn.close()
    return {"total_detections": total, "per_label": per_label}

# ─── Students ──────────────────────────────────────────────────
# Relasi ke `detections` dilakukan lewat pencocokan kolom device_id
# (students.device_id == detections.device_id), bukan foreign key SQL.
# Pastikan device_id yang didaftarkan di sini SAMA PERSIS dengan device_id
# yang dikirim firmware/aplikasi saat memanggil POST /predict, karena
# relasinya murni string matching.

def insert_student(name, kelas, nis=None, no_absen=None, device_id=None,
                    parent_name=None, parent_phone=None):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT INTO students (name, kelas, nis, no_absen, device_id,
                                   parent_name, parent_phone, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            name, kelas, nis, no_absen, device_id,
            parent_name, parent_phone, datetime.now().isoformat()
        ))
        conn.commit()
        inserted_id = cursor.lastrowid
        return inserted_id
    except sqlite3.IntegrityError as e:
        # device_id sudah dipakai siswa lain (kolom UNIQUE)
        raise ValueError(f"device_id '{device_id}' sudah terdaftar untuk siswa lain") from e
    finally:
        conn.close()


def get_students():
    """Daftar semua siswa, dilengkapi ringkasan deteksi (real, hasil JOIN
    ke tabel detections lewat device_id) — bukan angka fiktif."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("""
        SELECT
            s.id, s.name, s.kelas, s.nis, s.no_absen, s.device_id,
            s.parent_name, s.parent_phone, s.created_at,
            COUNT(d.id) AS total_detections,
            MAX(d.timestamp) AS last_detection_at,
            (
                SELECT d2.predicted_label FROM detections d2
                WHERE d2.device_id = s.device_id
                ORDER BY d2.timestamp DESC LIMIT 1
            ) AS last_label
        FROM students s
        LEFT JOIN detections d ON d.device_id = s.device_id
        GROUP BY s.id
        ORDER BY s.id ASC
    """)
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_student(student_id):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("""
        SELECT
            s.id, s.name, s.kelas, s.nis, s.no_absen, s.device_id,
            s.parent_name, s.parent_phone, s.created_at,
            COUNT(d.id) AS total_detections,
            MAX(d.timestamp) AS last_detection_at,
            (
                SELECT d2.predicted_label FROM detections d2
                WHERE d2.device_id = s.device_id
                ORDER BY d2.timestamp DESC LIMIT 1
            ) AS last_label
        FROM students s
        LEFT JOIN detections d ON d.device_id = s.device_id
        WHERE s.id = ?
        GROUP BY s.id
    """, (student_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def update_student(student_id, name=None, kelas=None, nis=None, no_absen=None,
                    device_id=None, parent_name=None, parent_phone=None):
    existing = get_student(student_id)
    if existing is None:
        return None

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute("""
            UPDATE students
            SET name = ?, kelas = ?, nis = ?, no_absen = ?, device_id = ?,
                parent_name = ?, parent_phone = ?
            WHERE id = ?
        """, (
            name if name is not None else existing["name"],
            kelas if kelas is not None else existing["kelas"],
            nis if nis is not None else existing["nis"],
            no_absen if no_absen is not None else existing["no_absen"],
            device_id if device_id is not None else existing["device_id"],
            parent_name if parent_name is not None else existing["parent_name"],
            parent_phone if parent_phone is not None else existing["parent_phone"],
            student_id
        ))
        conn.commit()
        return cursor.rowcount
    except sqlite3.IntegrityError as e:
        raise ValueError(f"device_id '{device_id}' sudah terdaftar untuk siswa lain") from e
    finally:
        conn.close()


def delete_student(student_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM students WHERE id = ?", (student_id,))
    conn.commit()
    deleted = cursor.rowcount
    conn.close()
    return deleted


def get_detections_for_student(student_id, limit=100):
    """Daftar deteksi milik SATU siswa saja, direlasikan lewat device_id.
    Ini yang dipakai untuk tampilan 'Murid diklik -> daftar deteksi dia saja'."""
    student = get_student(student_id)
    if student is None:
        return None, []
    if not student["device_id"]:
        return student, []

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("""
        SELECT * FROM detections
        WHERE device_id = ?
        ORDER BY timestamp DESC
        LIMIT ?
    """, (student["device_id"], limit))
    rows = cursor.fetchall()
    conn.close()
    return student, [dict(row) for row in rows]
