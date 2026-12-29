import io
import json
import random
import struct

import pytest
from conftest import SHAPES, sound, table

import potli
from potli import archive, lzr
from potli.__main__ import main
from potli.bits import crc32


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "things"
    (root / "deep" / "er").mkdir(parents=True)
    (root / "nothing").mkdir()
    (root / "orders.csv").write_bytes(table(3000))
    (root / "tone.raw").write_bytes(sound())
    (root / "deep" / "words.txt").write_bytes(SHAPES["words"])
    (root / "deep" / "er" / "again.txt").write_bytes(b"new start. " + SHAPES["words"])
    (root / "deep" / "noise.bin").write_bytes(SHAPES["random"])
    (root / "empty.txt").write_bytes(b"")
    (root / "हिन्दी.txt").write_bytes(SHAPES["hindi"])
    return root


def same(a, b):
    files = lambda r: {p.relative_to(r).as_posix(): p.read_bytes() if p.is_file() else None for p in r.rglob("*")}
    return files(a) == files(b)


@pytest.mark.parametrize("goal", ["quick", "balanced", "smallest", 2.5e6])
def test_folder_round_trip(folder, tmp_path, goal):
    target = tmp_path / "t.potli"
    report = potli.pack_files([folder], target, goal)
    assert report.packed == target.stat().st_size < report.raw
    assert report.repeated > 10_000  # again.txt is mostly words.txt
    with potli.Archive(target) as a:
        a.extract(tmp_path / "out")
        assert a.test() == []
    assert same(folder, tmp_path / "out" / "things")


def test_one_file_reads_only_its_blocks(tmp_path):
    r = random.Random(1)
    files = [potli.Source(f"{k}.bin", None, r.randbytes(300_000)) for k in range(12)]
    out = io.BytesIO()
    potli.pack(files, out, "quick")
    a = potli.Archive(out)
    assert a.read("7.bin") == files[7].data
    assert a.blocks_read == len(a.blocks_of("7.bin")) < len(a.blocks)


def test_large_file_crosses_blocks():
    data = table(60_000)
    assert len(data) > archive.BLOCK
    out = io.BytesIO()
    potli.pack([potli.Source("big.csv", None, data)], out, "quick")
    a = potli.Archive(out)
    assert len(a.blocks) > 1 and a.read("big.csv") == data


@pytest.mark.parametrize("limit", [150_000, 90_000, 72_000])
def test_fit_stays_under_the_limit(folder, tmp_path, limit):
    target = tmp_path / "fit.potli"
    report = potli.pack_files([folder], target, limit=limit, spare=limit > 100_000)
    assert target.stat().st_size == report.packed <= limit
    with potli.Archive(target) as a:
        a.extract(tmp_path / "out")
    assert same(folder, tmp_path / "out" / "things")


def test_fit_says_when_it_cannot(folder, tmp_path):
    with pytest.raises(potli.TooSmall) as error:
        potli.pack_files([folder], tmp_path / "no.potli", limit=5000)
    assert error.value.best > 5000
    assert not list(tmp_path.glob("no.potli*"))


def test_damage_is_found_and_repaired(folder, tmp_path):
    target = tmp_path / "s.potli"
    potli.pack_files([folder], target, spare=True)
    good = target.read_bytes()
    r = random.Random(2)
    for _ in range(10):
        bad = bytearray(good)
        at = r.randrange(8, 40_000)
        bad[at:at + 200] = r.randbytes(200)
        target.write_bytes(bad)
        with potli.Archive(target) as a:
            assert a.test()
        damaged, fixed = potli.repair(target, target)
        assert damaged == fixed > 0 and target.read_bytes() == good


def test_index_survives_damage_when_spare(folder, tmp_path):
    target = tmp_path / "s.potli"
    potli.pack_files([folder], target, spare=True)
    good = target.read_bytes()
    with potli.Archive(target) as a:
        at = 8 + a.body + a.spare["size"]
    for start, size in ((at, 50), (len(good) - 20, 20)):
        bad = bytearray(good)
        bad[start:start + size] = bytes(size)
        target.write_bytes(bad)
        with potli.Archive(target) as a:
            assert a.read("things/orders.csv") == table(3000)


def test_every_cut_and_flip_is_noticed():
    out = io.BytesIO()
    potli.pack([potli.Source("a.csv", None, table(400))], out)
    good = out.getvalue()
    r = random.Random(3)
    for trial in range(400):
        bad = bytearray(good)
        if trial % 2:
            bad = bad[:r.randrange(len(bad))]
        else:
            at = r.randrange(8, len(bad))
            bad[at] ^= 1 << r.randrange(8)
        with pytest.raises(potli.CorruptData):
            potli.Archive(io.BytesIO(bytes(bad))).read("a.csv")


def forge(name: str, size: int = 5) -> bytes:
    """An archive that no honest program would write."""
    body = b"\0hello"
    index = {"files": {"name": [name], "size": [size], "modified": [0], "sha256": ["0"]}, "parts": [[0, size]],
             "folders": [], "blocks": {"raw": [5], "packed": [6], "crc": [crc32(body)]}, "body": 6}
    plain = json.dumps(index).encode()
    coded = lzr.compress(plain)
    return archive.MAGIC + body + coded + archive.FOOTER.pack(14, len(coded), len(plain), crc32(coded), b"ILTP")


@pytest.mark.parametrize("name", ["../evil", "/etc/evil", "a/../../evil", "C:\\evil", "a\\..\\evil", "", "a//b", "./x"])
def test_names_cannot_escape(tmp_path, name):
    with pytest.raises(potli.CorruptData):
        potli.Archive(io.BytesIO(forge(name))).extract(tmp_path / "out")
    assert not (tmp_path / "evil").exists()


def test_link_inside_target_cannot_escape(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "link").symlink_to(tmp_path)
    with pytest.raises(potli.CorruptData):
        potli.Archive(io.BytesIO(forge("link/evil"))).extract(out)


def test_wrong_sizes_are_refused():
    with pytest.raises(potli.CorruptData):
        potli.Archive(io.BytesIO(forge("a", 500)))
    for junk in (b"", b"PK\3\4", archive.MAGIC, archive.MAGIC + bytes(100), struct.pack("<QIII4s", 1, 2, 3, 4, b"ILTP")):
        with pytest.raises(potli.CorruptData):
            potli.Archive(io.BytesIO(junk))


def test_unpack_limit(folder, tmp_path):
    target = tmp_path / "t.potli"
    potli.pack_files([folder], target)
    with potli.Archive(target) as a, pytest.raises(potli.CorruptData):
        a.extract(tmp_path / "out", limit=1000)


def test_nothing_to_pack(tmp_path):
    out = io.BytesIO()
    potli.pack([], out)
    assert potli.Archive(out).files == []
    with pytest.raises(ValueError):
        potli.pack([potli.Source("a", None, b"1"), potli.Source("a", None, b"2")], out)


def test_command_line(folder, tmp_path, capsys):
    target = str(tmp_path / "c.potli")
    assert main(["pack", str(folder), "-o", target, "--spare", "--why"]) == 0
    assert "on columns" in capsys.readouterr().out
    assert main(["list", target]) == 0 and "orders.csv" in capsys.readouterr().out
    assert main(["test", target]) == 0
    assert main(["unpack", target, "things/orders.csv", "-o", str(tmp_path / "one")]) == 0
    assert (tmp_path / "one" / "things" / "orders.csv").read_bytes() == table(3000)
    blob = bytearray(open(target, "rb").read())
    blob[500:520] = bytes(20)
    open(target, "wb").write(blob)
    assert main(["test", target]) == 1
    assert main(["repair", target]) == 0 and main(["test", target]) == 0
    assert main(["pack", str(folder), "-o", target, "--fit", "1KB"]) == 1
    assert "smallest possible" in capsys.readouterr().err
    assert main(["gzip", str(folder / "orders.csv")]) == 0
    assert main(["unpack", str(tmp_path / "missing.potli")]) == 1
    messages = tmp_path / "m.jsonl"
    messages.write_text("".join(f'{{"event":"login","user":{k},"ok":true}}\n' for k in range(400)))
    assert main(["train", str(messages), "-o", str(tmp_path / "d")]) == 0
