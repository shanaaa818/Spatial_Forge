"""Disk-backed pHash deduplication with exact Hamming-distance verification."""
import sqlite3

from ..core import Reject


def phash(picture):
    """64-bit pHash using a separable DCT (no SciPy/imagehash dependency)."""
    import numpy as np
    from PIL import Image
    pixels = np.asarray(picture.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    positions = np.arange(32)
    cosine = np.cos(np.pi / 32 * np.arange(8)[:, None] * (positions[None, :] + 0.5))
    low = cosine @ pixels @ cosine.T
    bits = (low > np.median(low)).ravel()
    result = 0
    for bit in bits:
        result = (result << 1) | int(bit)
    return result


class Deduplicate:
    def __init__(self, context, options):
        self.threshold = int(options.get("hamming_threshold", context.settings["phash_hamming_threshold"]))
        if not 0 <= self.threshold <= 16:
            raise ValueError("pHash threshold must be between 0 and 16")
        path = context.output_dir / "phash.sqlite"
        # This is a new stage execution; never reuse a partly populated failed index.
        if path.exists():
            path.unlink()
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE hashes (id INTEGER PRIMARY KEY, hash TEXT, record_id TEXT)")
        self.db.execute("CREATE TABLE buckets (part INTEGER, value INTEGER, hash_id INTEGER)")
        self.db.execute("CREATE INDEX bucket_lookup ON buckets(part, value)")
        self.pending = 0

    def parts(self, value):
        n = self.threshold + 1
        for part in range(n):
            lo, hi = part * 64 // n, (part + 1) * 64 // n
            yield part, (value >> lo) & ((1 << (hi-lo))-1)

    def __call__(self, row):
        from PIL import Image
        with Image.open(row["image"]) as picture:
            value = phash(picture)
        parts = list(self.parts(value))
        candidates = set()
        for part, chunk in parts:
            candidates.update(x[0] for x in self.db.execute("SELECT hash_id FROM buckets WHERE part=? AND value=?", (part, chunk)))
        for candidate in candidates:
            old, record_id = self.db.execute("SELECT hash, record_id FROM hashes WHERE id=?", (candidate,)).fetchone()
            if (value ^ int(old, 16)).bit_count() <= self.threshold:
                raise Reject(f"duplicate_image:{record_id}")
        cursor = self.db.execute("INSERT INTO hashes(hash, record_id) VALUES (?,?)", (f"{value:016x}", row["id"]))
        self.db.executemany("INSERT INTO buckets VALUES (?,?,?)", [(i, v, cursor.lastrowid) for i, v in parts])
        self.pending += 1
        if self.pending >= 1000:
            self.db.commit()
            self.pending = 0
        row["phash"] = f"{value:016x}"
        return [row]

    def close(self):
        self.db.commit()
        self.db.close()
