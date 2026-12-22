"""The range fetcher, run against a small local zip. No network."""
import io
import json
import wave
import zipfile

import numpy as np
import pytest

from p02_features import mimii


@pytest.fixture
def archive(tmp_path):
    """A tiny MIMII look-alike: 8 channels, channel 1 holds the clip number."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for machine in ("00", "02"):
            for folder, count in (("normal", 110), ("abnormal", 25)):
                for number in range(count):
                    clip = io.BytesIO()
                    with wave.open(clip, "wb") as w:
                        w.setparams((8, 2, 16_000, 0, "NONE", ""))
                        codes = np.full((50, 8), 999, dtype="<i2")
                        codes[:, 0] = number
                        w.writeframes(codes.tobytes())
                    z.writestr(f"fan/id_{machine}/{folder}/{number:08d}.wav", clip.getvalue())
    data = buffer.getvalue()
    calls = []

    def read_range(first, last):
        calls.append((first, last))
        return data[first:last + 1]
    return data, read_range, calls


def fetch(folder, archive):
    data, read_range, _ = archive
    entries = mimii.read_index(len(data), read_range)
    after = mimii.offsets_after(entries, len(data))
    blocks = mimii.plan_blocks(entries, 100, 20)
    return blocks, [row for b in blocks for row in mimii.fetch_block(folder, b, after, read_range)]


def test_slice_is_correct_and_verified(tmp_path, archive):
    _, rows = fetch(tmp_path, archive)
    mimii.write_manifest(tmp_path, rows)
    assert mimii.verify_manifest(tmp_path) == (240, [])
    for row in mimii.read_manifest(folder=tmp_path):
        with wave.open(str(row["path"])) as w:
            assert w.getnchannels() == 1
            assert np.frombuffer(w.readframes(1), "<i2")[0] == int(row["path"].stem)     # channel 1, right clip


def test_second_run_downloads_nothing_and_damage_is_repaired(tmp_path, archive):
    blocks, rows = fetch(tmp_path, archive)
    archive[2].clear()
    _, again = fetch(tmp_path, archive)
    index_reads = len(archive[2])
    assert again == rows
    (tmp_path / rows[0]["clip"]).write_bytes(b"damaged")
    archive[2].clear()
    fetch(tmp_path, archive)
    assert len(archive[2]) == index_reads + 1       # only the damaged block


def test_a_corrupt_download_is_rejected(tmp_path, archive):
    data, read_range, _ = archive
    entries = mimii.read_index(len(data), read_range)
    block = mimii.plan_blocks(entries, 25, 10)[0]

    def flipped(first, last):
        chunk = bytearray(data[first:last + 1])
        chunk[60] ^= 0xFF
        return bytes(chunk)
    with pytest.raises(Exception):
        mimii.fetch_block(tmp_path, block, mimii.offsets_after(entries, len(data)), flipped)
    assert not list(tmp_path.glob("id_*/*/*.wav"))


def test_blocks_are_contiguous_and_split_in_time_order(archive):
    data, read_range, _ = archive
    blocks = mimii.plan_blocks(mimii.read_index(len(data), read_range), 100, 20)
    good = [b for b in blocks if b.machine_id == "00" and b.label == "good"]
    assert [b.split for b in good] == ["centroid", "centroid", "threshold", "test"]
    numbers = [[int(e.name[-12:-4]) for e in b.entries] for b in good]
    assert all(np.all(np.diff(n) == 1) for n in numbers)
    assert all(a[-1] < b[0] for a, b in zip(numbers, numbers[1:]))
    assert {b.split for b in blocks if b.label == "faulty"} == {"test"}


def test_agent_string_names_no_one():
    assert "@" not in mimii.USER_AGENT and json.dumps(mimii.USER_AGENT).isascii()


def test_a_stalled_transfer_continues_where_it_stopped(monkeypatch):
    data, asked = bytes(range(200)), []

    class Response(io.BytesIO):
        status = 206
        headers = {"Content-Range": "bytes 0-0/200"}

    def urlopen(request, timeout):
        first, last = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        asked.append(first)
        if len(asked) == 2:
            raise TimeoutError
        return Response(data[first:min(first + 40, last + 1)])      # never more than 40 bytes at a time
    monkeypatch.setattr(mimii.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(mimii.time, "sleep", lambda seconds: None)
    assert mimii.request_range("https://example.org/x", 10, 109) == (data[10:110], 200)
    assert asked == [10, 50, 50, 90]
