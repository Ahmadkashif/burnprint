"""Fetch a small slice of the MIMII machine-sound set without downloading its 10 GB archive.

What it is: Zenodo answers HTTP range requests ("send me bytes A to B"). A zip
file keeps an index at its end, so we read the index first, pick clips, and
request only their bytes. Each clip is checked against the CRC-32 in the zip,
cut from 8 channels to channel 1, and written as a mono WAV.

Why it exists: a burner tester learns from good units, so we need recordings
of good and faulty machines. MIMII (Hitachi, CC BY-SA 4.0) has fans, pumps,
valves and slide rails; a fan is the nearest public stand-in for a burner's
blower. It is not a burner.

Layout under data/mimii_<type>_6dB/ :
    id_00/good/00000000.wav, id_00/faulty/00000000.wav, ...
    manifest.csv   one row per clip (see MANIFEST_FIELDS)
    SOURCE.txt     URL, licence, citation, what was changed
    parts/         one small JSON per finished block, so a stopped fetch resumes

Deck slides: "Listen and judge", "Two ways to test it".
"""
from __future__ import annotations

import csv
import http.client
import io as bytes_io
import json
import struct
import time
import urllib.error
import urllib.request
import wave
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from p02_features import DATA_DIR

MACHINE_TYPES = ("fan", "pump")
SOURCE_URL = "https://zenodo.org/api/records/3384388/files/6_dB_{kind}.zip/content"
USER_AGENT = "python-range-fetch/1.0"
CONNECTIONS = 4
MAX_TRIES = 8
MAX_WAIT_S = 120.0
TIMEOUT_S = 60             # silence on the line before trying again
PIECE_BYTES = 1 << 16
INDEX_READ_BYTES = 1 << 20
LOCAL_HEADER_BYTES = 30          # fixed part of a zip entry's local header

GOOD_BLOCK_CLIPS = 25            # neighbouring clips stay in one block, and a block stays in one split
FAULTY_BLOCK_CLIPS = 10          # smaller blocks, so 100 clips cover more of the faulty recordings
FOLDERS = {"good": "normal", "faulty": "abnormal"}   # our name -> MIMII's name
MANIFEST_FIELDS = ("clip", "machine_id", "label", "block", "split", "source_name", "source_crc32", "crc32")

SOURCE_NOTE = """MIMII Dataset, public 1.0, 6 dB SNR, machine type: {kind}
Source: https://zenodo.org/records/3384388 (6_dB_{kind}.zip)
Licence: CC BY-SA 4.0, Hitachi, Ltd. (https://creativecommons.org/licenses/by-sa/4.0/)
Citation: H. Purohit et al., "MIMII Dataset: Sound Dataset for Malfunctioning Industrial
Machine Investigation and Inspection", DCASE 2019 Workshop (arXiv:1909.09347).
Changes: a slice of the clips; channel 1 of 8 kept; folders renamed normal -> good, abnormal -> faulty.
"""


@dataclass(frozen=True)
class Entry:
    """One clip inside the remote zip."""
    name: str
    offset: int
    compressed_bytes: int
    crc32: int
    deflated: bool


@dataclass(frozen=True)
class Block:
    """A run of neighbouring clips from one machine, fetched with one request."""
    machine_id: str
    label: str
    number: int
    split: str
    entries: tuple[Entry, ...]

    @property
    def key(self) -> str:
        return f"id_{self.machine_id}_{self.label}_{self.number:02d}"


def machine_dir(kind: str) -> Path:
    return DATA_DIR / f"mimii_{kind}_6dB"


def request_range(url: str, first: int, last: int) -> tuple[bytes, int]:
    """Bytes first..last (inclusive) and the file's total size.

    Zenodo sometimes stalls in the middle of a transfer. After a stall, a 429 or
    a 5xx this waits, longer each time, then asks only for the bytes still missing.
    Tries are counted since the last progress, so a slow server is not a failure.
    """
    received, total, failures = bytearray(), 0, 0
    wanted = last - first + 1
    while failures < MAX_TRIES:
        before, wait_s = len(received), 2.0 ** (failures + 1)
        request = urllib.request.Request(url, headers={"Range": f"bytes={first + before}-{last}",
                                                       "User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                if response.status != 206:
                    raise RuntimeError(f"server ignored the byte range (status {response.status})")
                total = int(response.headers["Content-Range"].split("/")[1])
                while piece := response.read1(PIECE_BYTES):
                    received += piece
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise
            retry_after = error.headers.get("Retry-After", "")
            wait_s = max(wait_s, float(retry_after)) if retry_after.isdigit() else wait_s
        except (OSError, http.client.HTTPException):    # timeouts, resets, short reads
            pass
        if len(received) >= wanted:
            return bytes(received[:wanted]), total
        failures = 0 if len(received) > before else failures + 1
        time.sleep(min(wait_s, MAX_WAIT_S))
    raise RuntimeError(f"gave up on bytes {first}-{last} after {MAX_TRIES} tries; run the command again to resume")


def request_bytes(url: str, first: int, last: int) -> bytes:
    return request_range(url, first, last)[0]


def remote_size(url: str) -> int:
    return request_range(url, 0, 0)[1]


class RangeFile(bytes_io.RawIOBase):
    """A read-only file whose bytes come from a `read_range(first, last)` function.

    `zipfile` only needs seek and read, so it can list a remote archive through this.
    """

    def __init__(self, size: int, read_range):
        self.size, self.read_range, self.position = size, read_range, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = {0: 0, 1: self.position, 2: self.size}[whence] + offset
        return self.position

    def readinto(self, buffer) -> int:
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        buffer[:count] = self.read_range(self.position, self.position + count - 1)
        self.position += count
        return count


# [S1] read the zip's index without the zip
def read_index(size: int, read_range) -> list[Entry]:
    """List every WAV in a zip that we can only read by byte range."""
    remote = bytes_io.BufferedReader(RangeFile(size, read_range), INDEX_READ_BYTES)
    with zipfile.ZipFile(remote) as archive:
        return [Entry(i.filename, i.header_offset, i.compress_size, i.CRC,
                      i.compress_type == zipfile.ZIP_DEFLATED)
                for i in archive.infolist() if i.filename.endswith(".wav")]


def cached_index(folder: Path, url: str) -> tuple[int, list[Entry]]:
    """The archive's size and clip list, kept on disk because reading it remotely is slow."""
    path = folder / "parts" / "index.json"
    if not path.exists():
        size = remote_size(url)
        entries = read_index(size, lambda first, last: request_bytes(url, first, last))
        write_atomically(path, json.dumps([size, [list(vars(e).values()) for e in entries]]).encode())
    size, rows = json.loads(path.read_text())
    return size, [Entry(*row) for row in rows]


def evenly_spaced_blocks(n_items: int, n_wanted: int, block_size: int) -> list[range]:
    """Contiguous blocks of `block_size`, spread evenly over `n_items`, never overlapping."""
    n_blocks = n_wanted // block_size
    if n_blocks * block_size > n_items:
        raise ValueError(f"asked for {n_wanted} clips, the archive has {n_items}")
    starts = np.linspace(0, n_items - block_size, n_blocks).astype(int) if n_blocks > 1 else [0]
    return [range(int(s), int(s) + block_size) for s in starts]


def good_split(block_number: int, n_blocks: int) -> str:
    """First half of the blocks: centroid. Next quarter: threshold. Last quarter: test."""
    position = block_number / n_blocks
    return "centroid" if position < 0.5 else "threshold" if position < 0.75 else "test"


# [S2] choose clips by block, so neighbours never land on both sides of a split
def plan_blocks(entries: list[Entry], good: int, faulty: int) -> list[Block]:
    """Pick the slice. The split is decided here, before any sound is heard."""
    blocks = []
    machine_ids = sorted({e.name.split("/")[1].removeprefix("id_") for e in entries})
    for machine_id in machine_ids:
        for label, wanted, size in (("good", good, GOOD_BLOCK_CLIPS), ("faulty", faulty, FAULTY_BLOCK_CLIPS)):
            folder = f"/id_{machine_id}/{FOLDERS[label]}/"
            clips = sorted((e for e in entries if folder in "/" + e.name), key=lambda e: e.name)
            chosen = evenly_spaced_blocks(len(clips), wanted, size)
            for number, indices in enumerate(chosen):
                split = good_split(number, len(chosen)) if label == "good" else "test"
                blocks.append(Block(machine_id, label, number, split, tuple(clips[i] for i in indices)))
    return blocks


def unpack_entry(entry: Entry, chunk: bytes, chunk_offset: int) -> bytes:
    """Cut one clip out of a downloaded chunk, decompress it, check its CRC-32."""
    start = entry.offset - chunk_offset
    name_bytes, extra_bytes = struct.unpack("<HH", chunk[start + 26:start + LOCAL_HEADER_BYTES])
    start += LOCAL_HEADER_BYTES + name_bytes + extra_bytes
    packed = chunk[start:start + entry.compressed_bytes]
    data = zlib.decompress(packed, wbits=-15) if entry.deflated else packed
    if zlib.crc32(data) != entry.crc32:
        raise ValueError(f"{entry.name}: CRC-32 mismatch, the download is damaged")
    return data


def first_channel(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Channel 1 of a 16-bit multi-channel WAV, plus its sample rate."""
    with wave.open(bytes_io.BytesIO(wav_bytes)) as wav:
        codes = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        return codes.reshape(-1, wav.getnchannels())[:, 0], wav.getframerate()


def write_atomically(path: Path, data: bytes) -> None:
    """Write beside the target, then rename, so a stopped run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_bytes(data)
    partial.rename(path)


def mono_wav_bytes(codes: np.ndarray, sample_rate_hz: int) -> bytes:
    buffer = bytes_io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate_hz)
        wav.writeframes(np.ascontiguousarray(codes).tobytes())
    return buffer.getvalue()


def block_span(block: Block, next_offset: dict[int, int]) -> tuple[int, int]:
    """First and last byte that hold every clip of the block."""
    first = min(e.offset for e in block.entries)
    last_entry = max(block.entries, key=lambda e: e.offset)
    return first, next_offset[last_entry.offset] - 1


def finished_rows(folder: Path, block: Block) -> list[dict] | None:
    """Manifest rows of a block that is already on disk and intact, else None."""
    record = folder / "parts" / f"{block.key}.json"
    if not record.exists():
        return None
    rows = json.loads(record.read_text())
    if [r["source_name"] for r in rows] != [e.name for e in block.entries]:
        return None
    for row in rows:
        path = folder / row["clip"]
        if not path.exists() or zlib.crc32(path.read_bytes()) != int(row["crc32"]):
            return None
        row["split"] = block.split
    return rows


# [S3] one request per block, then check, cut to one channel, save
def fetch_block(folder: Path, block: Block, next_offset: dict[int, int], read_range) -> list[dict]:
    done = finished_rows(folder, block)
    if done is not None:
        return done
    first, last = block_span(block, next_offset)
    chunk = read_range(first, last)
    rows = []
    for entry in block.entries:
        codes, sample_rate_hz = first_channel(unpack_entry(entry, chunk, first))
        data = mono_wav_bytes(codes, sample_rate_hz)
        clip = f"id_{block.machine_id}/{block.label}/{Path(entry.name).name}"
        write_atomically(folder / clip, data)
        rows.append({"clip": clip, "machine_id": block.machine_id, "label": block.label,
                     "block": block.number, "split": block.split, "source_name": entry.name,
                     "source_crc32": entry.crc32, "crc32": zlib.crc32(data)})
    write_atomically(folder / "parts" / f"{block.key}.json", json.dumps(rows).encode())
    return rows


def offsets_after(entries: list[Entry], size: int) -> dict[int, int]:
    """For each entry's offset, where the next entry starts (an upper bound on where it ends)."""
    offsets = sorted(e.offset for e in entries)
    return dict(zip(offsets, offsets[1:] + [size]))


def write_manifest(folder: Path, rows: list[dict]) -> Path:
    path = folder / "manifest.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_manifest(kind: str = "fan", folder: Path | None = None) -> list[dict]:
    folder = folder or machine_dir(kind)
    path = folder / "manifest.csv"
    if not path.exists():
        raise FileNotFoundError(f"no {kind} clips yet; run: ./vl -m p02_features fetch-machine --type {kind}")
    with open(path, newline="") as handle:
        return [dict(row, path=folder / row["clip"], block=int(row["block"])) for row in csv.DictReader(handle)]


def verify_manifest(folder: Path) -> tuple[int, list[str]]:
    """Recompute every stored clip's CRC-32. Returns (clips checked, damaged or missing clips)."""
    rows = read_manifest(folder=folder)
    bad = [r["clip"] for r in rows
           if not r["path"].exists() or zlib.crc32(r["path"].read_bytes()) != int(r["crc32"])]
    return len(rows), bad


def run_fetch(args) -> int:
    """CLI: fetch-machine."""
    from p02_features.console import heading, kv

    folder, url = machine_dir(args.type), SOURCE_URL.format(kind=args.type)
    if args.verify_only:
        checked, bad = verify_manifest(folder)
        kv("clips checked against the manifest CRC-32", checked)
        kv("damaged or missing", len(bad))
        return 1 if bad else 0

    def read_range(first: int, last: int) -> bytes:
        return request_bytes(url, first, last)

    heading(f"MIMII {args.type}, 6 dB SNR (CC BY-SA 4.0, Hitachi)")
    size, entries = cached_index(folder, url)
    blocks = plan_blocks(entries, args.good, args.faulty)
    after = offsets_after(entries, size)
    spans = [block_span(b, after) for b in blocks]
    kv("full archive", size / 1e9, "GB")
    kv("clips in this slice", sum(len(b.entries) for b in blocks))
    kv("bytes to transfer", sum(last - first + 1 for first, last in spans) / 1e9, "GB")
    if args.dry_run:
        return 0
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SOURCE.txt").write_text(SOURCE_NOTE.format(kind=args.type))
    started, rows = time.time(), []
    with ThreadPoolExecutor(CONNECTIONS) as pool:
        jobs = pool.map(lambda b: fetch_block(folder, b, after, read_range), blocks)
        for number, block_rows in enumerate(jobs, 1):
            rows += block_rows
            if number % 4 == 0 or number == len(blocks):
                print(f"  {number:3d} of {len(blocks)} blocks, {time.time() - started:5.0f} s", flush=True)
    write_manifest(folder, rows)
    checked, bad = verify_manifest(folder)
    kv("clips saved and checked (CRC-32)", checked - len(bad))
    kv("size on disk", sum((folder / r["clip"]).stat().st_size for r in rows) / 1e9, "GB")
    return 1 if bad else 0
