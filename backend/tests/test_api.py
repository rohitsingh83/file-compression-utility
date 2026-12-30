import json
import time
import zipfile
from io import BytesIO

import pytest
from conftest import SHAPES, table
from fastapi.testclient import TestClient

from potli import api

client = TestClient(api.app)


def finish(response) -> tuple[str, dict]:
    assert response.status_code == 200, response.text
    job = response.json()["id"]
    for _ in range(1200):
        state = client.get(f"/api/jobs/{job}").json()
        if state["result"] or state["error"]:
            return job, state
        time.sleep(0.05)
    raise AssertionError("the job did not finish")


def send(files: dict[str, bytes], **form):
    parts = [("files", (name.split("/")[-1], data)) for name, data in files.items()]
    return client.post("/api/pack", files=parts, data={"paths": json.dumps(list(files)), **form})


@pytest.fixture(scope="module")
def packed():
    job, state = finish(send({"f/orders.csv": table(3000), "f/words.txt": SHAPES["words"], "f/copy.txt": SHAPES["words"],
                              "f/empty.txt": b""}, spare="true"))
    assert not state["error"]
    return job, state["result"]


def test_samples():
    info = client.get("/api/info").json()
    assert len(info["samples"]) == 12 and all(s["texture"]["bytes"] for s in info["samples"])
    _, state = finish(client.post("/api/pack", data={"goal": "quick"}))
    assert state["result"]["packed"] < 0.5 * state["result"]["raw"]


def test_stream():
    r = client.post("/api/pack", data={"goal": "quick", "stream": "true"})
    lines = [json.loads(x) for x in r.text.splitlines()]
    assert lines[-1]["result"]["packed"] and not any(x["result"] for x in lines[:-1])
    assert client.get(f"/api/jobs/{lines[-1]['id']}/file").content


def test_result_adds_up(packed):
    _, r = packed
    files = {f["name"]: f for f in r["files"]}
    assert files["f/words.txt"]["packed"] + files["f/copy.txt"]["packed"] < 0.5 * len(SHAPES["words"])
    blocks = sum(b["packed"] for b in r["blocks"])
    assert abs(sum(f["packed"] for f in r["files"]) - blocks) < 10
    assert blocks < r["packed"] < r["zip"]


def test_download_open_and_unpack(packed):
    job, _ = packed
    blob = client.get(f"/api/jobs/{job}/file").content
    a = client.post("/api/open", files={"file": ("f.potli", blob)}).json()
    assert [f["name"] for f in a["files"]] == ["f/copy.txt", "f/empty.txt", "f/orders.csv", "f/words.txt"]
    r = client.get(f"/api/archives/{a['id']}/file", params={"name": "f/orders.csv"})
    assert r.content == table(3000) and int(r.headers["x-blocks-read"]) < int(r.headers["x-blocks"])
    z = zipfile.ZipFile(BytesIO(client.get(f"/api/archives/{a['id']}/zip").content))
    assert z.testzip() is None and z.read("f/copy.txt") == SHAPES["words"]
    assert client.get(f"/api/archives/{a['id']}/file", params={"name": "no"}).status_code == 404


def test_damage_and_repair(packed):
    job, _ = packed
    broken = client.post(f"/api/archives/{job}/damage", json={}).json()
    assert broken["damaged"]
    assert client.get(f"/api/archives/{job}/zip").status_code == 422
    fixed = client.post(f"/api/archives/{job}/repair", json={}).json()
    assert fixed["damaged"] == [] and fixed["fixed"] == fixed["pieces"] > 0


def test_goals():
    files = {"a.csv": table(3000)}
    _, state = finish(send(files, goal="fit", limit="2000"))
    assert state["error"].startswith("These files cannot get that small")
    _, state = finish(send(files, goal="fit", limit="25000"))
    assert state["result"]["packed"] <= 25000
    _, state = finish(send(files, goal="link", megabits="0.1"))
    assert state["result"]


def test_bad_requests():
    assert send({"a": b"1"}, goal="magic").status_code == 422
    assert send({"a": b"1"}, goal="link", megabits="nan").status_code == 422
    assert send({"a": b"1"}, goal="fit", limit="0").status_code == 422
    assert client.post("/api/pack", files=[("files", ("a", b"1"))], data={"paths": "{"}).status_code == 422
    assert client.post("/api/open", files={"file": ("x.potli", b"not one")}).status_code == 422
    assert client.get("/api/jobs/none").status_code == 404


def test_unsafe_and_equal_names():
    job, state = finish(client.post("/api/pack", files=[("files", ("a", b"one")), ("files", ("a", b"two"))],
                                    data={"paths": json.dumps(["../../x", "x"])}))
    names = [f["name"] for f in client.get(f"/api/archives/{job}").json()["files"]]
    assert names == ["x", "x (2)"]


def test_upload_limit(monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD", 100)
    assert send({"a": bytes(200)}).status_code == 413


def test_xray():
    text = "नमस्ते world, नमस्ते world"
    r = client.post("/api/xray", json={"text": text}).json()
    assert len(r["costs"]) == r["bytes"] == len(text.encode())
    half = len(r["costs"]) // 2
    assert sum(r["costs"][half:]) < sum(r["costs"][:half]) / 2  # the repeat is nearly free
    assert r["copies"]


def test_lab():
    r = client.post("/api/lab", json={"text": "banana"}).json()
    assert bytes(r["bwt"]["last"]) == b"annbaa" and r["bwt"]["order"][0] == 6
    assert r["lz"][-1] == {"at": 3, "length": 3, "offset": 2}
    codes = {chr(leaf["id"]): leaf["code"] for leaf in r["huffman"]["leaves"]}
    assert len(codes["a"]) == 1 and r["huffman"]["bits"] == 9
    for text in ("a", "aaaa", "ab", "क"):
        assert client.post("/api/lab", json={"text": text}).status_code == 200
    assert client.post("/api/lab", json={"text": "x" * 81}).status_code == 422


def test_pages_data():
    assert len(client.get("/api/story").json()) == 4
    b = client.get("/api/benchmark").json()
    assert len(b["files"]) == 12 and len(b["methods"]) == 13
