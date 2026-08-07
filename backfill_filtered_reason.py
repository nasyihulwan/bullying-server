"""
Backfill filtered_reason (+ predicted_label) untuk baris `detections` lama yang
dibuat sebelum gate hallucinated_transcript & kolom filtered_reason ada.

Jalan SEKALI, manual, dari root project (folder yang ada audio_received/):
    python backfill_filtered_reason.py [--dry-run] [--limit N]

Untuk tiap baris: cari file audio-nya di audio_received/, jalankan ulang
model_service.predict() (whisper + gate baru), lalu update filtered_reason di
DB. Kalau predict() sekarang bilang baris itu seharusnya kena gate,
predicted_label ikut dikoreksi jadi "Normal" juga — kalau TIDAK kena gate,
predicted_label historis dibiarkan apa adanya (bukan tujuan skrip ini
mengevaluasi ulang akurasi classifier, cuma nerapin gate noise/halusinasi).

Baris yang file audio-nya sudah hilang dari disk (misalnya korban bug
filename-collision sebelum diperbaiki) dilewati dan dicatat di ringkasan akhir
— tidak ada cara mengembalikan audio yang sudah ke-overwrite.
"""
import argparse
import os
import sqlite3

import database
import model_service

SAVE_DIR = os.path.join(os.path.dirname(__file__), "audio_received")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Preview tanpa menulis ke DB")
    parser.add_argument("--limit", type=int, default=None, help="Batasi jumlah baris diproses (buat tes)")
    args = parser.parse_args()

    database.init_db()  # pastikan kolom filtered_reason sudah ada sebelum query
    model_service.load_artifacts()

    conn = sqlite3.connect(database.DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    query = "SELECT id, filename, predicted_label, filtered_reason FROM detections ORDER BY id ASC"
    if args.limit:
        query += f" LIMIT {int(args.limit)}"
    cursor.execute(query)
    rows = cursor.fetchall()

    n_missing = 0
    n_updated = 0
    n_relabeled = 0
    n_unchanged = 0
    n_errors = 0

    for row in rows:
        filepath = os.path.join(SAVE_DIR, row["filename"])
        if not os.path.isfile(filepath):
            print(f"[{row['id']}] SKIP — file tidak ditemukan: {row['filename']}")
            n_missing += 1
            continue

        try:
            result = model_service.predict(filepath)
        except Exception as e:
            print(f"[{row['id']}] ERROR predict: {e}")
            n_errors += 1
            continue

        new_reason = result["filtered_reason"]
        new_label = "Normal" if new_reason else row["predicted_label"]

        changed_reason = new_reason != row["filtered_reason"]
        changed_label = new_label != row["predicted_label"]

        if not changed_reason and not changed_label:
            n_unchanged += 1
            continue

        msg = f"[{row['id']}] {row['filename']}: filtered_reason {row['filtered_reason']!r} -> {new_reason!r}"
        if changed_label:
            msg += f", predicted_label {row['predicted_label']!r} -> {new_label!r}"
        print(msg)

        n_updated += 1
        if changed_label:
            n_relabeled += 1

        if not args.dry_run:
            cursor.execute(
                "UPDATE detections SET filtered_reason = ?, predicted_label = ? WHERE id = ?",
                (new_reason, new_label, row["id"])
            )

    if not args.dry_run:
        conn.commit()
    conn.close()

    print("\n=== Ringkasan ===")
    print(f"Total baris diperiksa : {len(rows)}")
    print(f"Diupdate              : {n_updated} (termasuk {n_relabeled} yang predicted_label ikut berubah)")
    print(f"Tidak berubah         : {n_unchanged}")
    print(f"File audio hilang     : {n_missing}")
    print(f"Error saat predict    : {n_errors}")
    if args.dry_run:
        print("\n(--dry-run aktif, TIDAK ada perubahan ditulis ke DB)")


if __name__ == "__main__":
    main()
