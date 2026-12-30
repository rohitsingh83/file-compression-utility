"""The web server: packs in the background and answers questions about archives."""
import io
import json
import math
import os
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
import zlib
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Annotated
from urllib.parse import quote

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import Archive, CorruptData, Source, TooSmall, collect, pack, repair
from .archive import Report
from .detect import examine
from .engine import METHODS
from .lab import steps, xray
from .warm import warm

ROOT = Path(__file__).parents[2]
SAMPLES = ROOT / "data" / "samples" / "My laptop"
MAX_UPLOAD = int(os.environ.get("POTLI_MAX_UPLOAD", 50_000_000))
MAX_FILES = 2000
MAX_UNPACKED = 10 * MAX_UPLOAD
KEEP_SECONDS = 3600
KEEP_JOBS = 40
TEXTURE = 4096
WORK = Path(tempfile.mkdtemp(prefix="potli-web-"))

app = FastAPI(title="Potli", description="A file compressor with every algorithm written from scratch.")
pool = ThreadPoolExecutor(1)  # one job at a time; each job uses all cores


@dataclass
class Job:
    id: str
    folder: Path
    name: str
    born: float
    stage: str = "waiting"
    done: int = 0
    total: int = 1
    result: dict | None = None
    error: str = ""

    @property
    def file(self) -> Path:
        return self.folder / "packed.potli"


threading.Thread(target=warm, daemon=True).start()  # compile now, not during the first job

jobs: dict[str, Job] = {}
lock = threading.Lock()


def new_job(name: str) -> Job:
    with lock:
        now = time.time()
        finished = sorted((j for j in jobs.values() if j.result or j.error), key=lambda j: j.born)
        excess = len(jobs) - KEEP_JOBS
        for k, old in enumerate(finished):
            if now - old.born > KEEP_SECONDS or k <= excess:
                shutil.rmtree(old.folder, ignore_errors=True)
                del jobs[old.id]
        if len(jobs) > KEEP_JOBS:
            raise HTTPException(429, "Too many files are waiting. Try again in a minute.")
        job = Job(uuid.uuid4().hex, WORK / uuid.uuid4().hex, name, now)
        job.folder.mkdir()
        jobs[job.id] = job
        return job


def find(job_id: str) -> Job:
    if job_id not in jobs:
        raise HTTPException(404, "This archive is no longer here. Files are kept for an hour.")
    return jobs[job_id]


def ready(job_id: str) -> Job:
    job = find(job_id)
    if not job.file.is_file():
        raise HTTPException(409, "This archive is not ready yet.")
    return job


def texture(data: bytes, stride: int = 0) -> dict:
    """A piece of the file's real bytes, which the page weaves into a patch of cloth."""
    start = max(0, (len(data) - TEXTURE) // 2)
    if stride > 1:
        start -= start % stride
    return {"bytes": b64encode(data[start:start + TEXTURE]).decode(), "row": stride if 16 <= stride <= 128 else 64}


def describe(source: Source) -> dict:
    with source.open() as f:
        head = f.read(1 << 18)
        size = f.seek(0, 2)
    facts = examine(head, source.name)
    return {"name": source.name, "size": size, "kind": facts.kind, "entropy": round(facts.entropy, 2),
            "texture": texture(head, facts.stride)}


def explain(sources: list[Source], report: Report) -> dict:
    """What the page shows about a finished archive."""
    blocks = []
    starts = []
    position = 0
    for b in report.blocks:
        starts.append(position)
        position += b.raw
        trials = {}
        for t in b.choice.trials:
            trials[t.plan.label] = {"method": t.plan.label, "size": round(t.size), "seconds": round(t.seconds, 4)}
        blocks.append({"raw": b.raw, "packed": b.packed, "kind": b.choice.facts.kind, "method": b.plan.label,
                       "codec": b.plan.method.codec, "trials": sorted(trials.values(), key=lambda t: t["size"])})
    details = {}
    counted: set[tuple[int, int]] = set()
    for f in report.index["files"]:
        share, used, new = 0.0, [], 0
        for at, n in f["parts"]:
            for k, b in enumerate(report.blocks):
                overlap = min(at + n, starts[k] + b.raw) - max(at, starts[k])
                if overlap > 0:
                    if k not in used:
                        used.append(k)
                    if (at, n) not in counted:  # a repeated part costs nothing the second time
                        share += b.packed * overlap / b.raw
                        new += overlap
            counted.add((at, n))
        details[f["name"]] = {"packed": round(share), "blocks": used, "repeated": f["size"] - new}
    files = [{**describe(s), **details[s.name]} for s in sources]
    plain_zip = 0
    for s in sources:
        with s.open() as f:
            packer = zlib.compressobj(6, zlib.DEFLATED, -15)
            size = sum(len(packer.compress(part)) for part in iter(lambda: f.read(1 << 20), b"")) + len(packer.flush())
        plain_zip += size + 76 + 2 * len(s.name.encode()) + 22 // max(1, len(sources))
    return {"raw": report.raw, "packed": report.packed, "seconds": round(report.seconds, 2), "zip": plain_zip,
            "repeated": report.repeated, "spare": report.spare, "rounds": report.rounds, "files": files,
            "blocks": blocks}


def run(job: Job, sources: list[Source], empty: list[str], goal: str | float, limit: int | None, spare: bool) -> None:
    def tick(stage: str, done: int, total: int) -> None:
        job.stage, job.done, job.total = stage, done, total
    try:
        temporary = job.folder / "work"
        with temporary.open("w+b") as out:
            report = pack(sources, out, goal, limit=limit, spare=spare, empty=empty, tick=tick)
        result = explain(sources, report)
        temporary.replace(job.file)
        job.result = result
    except TooSmall as error:
        job.error = f"These files cannot get that small. The best possible is about {error.best / 1e6:.2f} MB."
    except Exception as error:  # the page must hear about any failure
        job.error = f"Packing failed: {error}"
    finally:
        shutil.rmtree(job.folder / "in", ignore_errors=True)


def clean_name(name: str) -> str:
    parts = [p for p in PurePosixPath(name.replace("\\", "/")).parts if p not in ("/", "..", ".")]
    return "/".join(p.replace(":", "_").replace("\0", "") for p in parts)[:400] or "file"


@app.get("/api/info")
def info() -> dict:
    sources, _ = collect([SAMPLES])
    return {"samples": [describe(s) for s in sources], "max_upload": MAX_UPLOAD, "cores": os.cpu_count(),
            "methods": [{"name": m.name, "pack": m.pack_speed, "unpack": m.unpack_speed} for m in METHODS]}


@app.post("/api/pack")
def start(files: Annotated[list[UploadFile] | None, File()] = None, paths: Annotated[str, Form()] = "[]",
          goal: Annotated[str, Form()] = "balanced", megabits: Annotated[float, Form()] = 0,
          limit: Annotated[int, Form()] = 0, spare: Annotated[bool, Form()] = False,
          stream: Annotated[bool, Form()] = False):
    """Without files, packs the sample folder. `paths` is a JSON list of names, one per file.
    With `stream`, the answer stays open and sends the progress, one JSON per line, until the archive is ready."""
    if goal not in ("quick", "balanced", "smallest", "link", "fit"):
        raise HTTPException(422, "Unknown goal.")
    if goal == "link" and not (math.isfinite(megabits) and 0.01 <= megabits <= 100_000):
        raise HTTPException(422, "The connection speed must be between 0.01 and 100,000 Mbps.")
    if goal == "fit" and limit < 1:
        raise HTTPException(422, "Give a size limit above zero.")
    empty: list[str] = []
    if files:
        if len(files) > MAX_FILES:
            raise HTTPException(413, f"At most {MAX_FILES} files at a time.")
        if sum(f.size or 0 for f in files) > MAX_UPLOAD:
            raise HTTPException(413, f"At most {MAX_UPLOAD // 10**6} MB at a time. The command line has no limit.")
        try:
            names = json.loads(paths)
        except ValueError:
            names = None
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise HTTPException(422, "`paths` must be a JSON list of names.")
        names = names if len(names) == len(files) else [f.filename or "file" for f in files]
        first = clean_name(names[0]).split("/")[0]
        job = new_job(first if len(files) == 1 or "/" in names[0] else "files")
        (job.folder / "in").mkdir()
        sources, taken = [], set()
        for k, (f, name) in enumerate(zip(files, names)):
            base = name = clean_name(name)
            n = 1
            while name in taken:
                n += 1
                name = f"{base} ({n})"
            taken.add(name)
            path = job.folder / "in" / str(k)  # stored by number, so names cannot do harm
            with path.open("wb") as out:
                shutil.copyfileobj(f.file, out)
            sources.append(Source(name, path, None, int(time.time())))
    else:
        sources, empty = collect([SAMPLES])
        job = new_job(SAMPLES.name)
    rate: str | float = megabits * 1e6 / 8 if goal == "link" else "balanced" if goal == "fit" else goal
    pool.submit(run, job, sources, empty, rate, limit if goal == "fit" else None, spare)
    if stream:
        return StreamingResponse(follow(job), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"})
    return {"id": job.id}


def follow(job: Job):
    last = None
    while True:
        over = bool(job.result or job.error)  # read first, so the last line has everything
        now = {"id": job.id, **state(job)}
        if now != last:
            last = now
            yield json.dumps(now) + "\n"
        if over:
            return
        time.sleep(0.1)


def state(job: Job) -> dict:
    return {"stage": job.stage, "done": job.done, "total": job.total, "error": job.error, "result": job.result}


@app.get("/api/jobs/{job_id}")
def progress(job_id: str) -> dict:
    return state(find(job_id))


def attachment(name: str) -> dict:
    return {"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"}


@app.get("/api/jobs/{job_id}/file")
def download(job_id: str) -> FileResponse:
    job = ready(job_id)
    return FileResponse(job.file, media_type="application/octet-stream", headers=attachment(job.name + ".potli"))


def listing(job: Job) -> dict:
    try:
        with Archive(job.file) as a:
            bad = a.test()
            files = [{"name": f["name"], "size": f["size"], "blocks": a.blocks_of(f["name"])} for f in a.files]
            blocks = [{"raw": b["raw"], "packed": b["packed"], "method": "Damaged" if k in bad else a.method_of(k)}
                      for k, b in enumerate(a.blocks)]
            return {"id": job.id, "name": job.name, "size": a.size, "raw": sum(f["size"] for f in files),
                    "files": files, "blocks": blocks, "damaged": bad, "spare": bool(a.spare)}
    except CorruptData as error:
        raise HTTPException(422, f"Cannot open this file: {error}.") from error


@app.post("/api/open")
def open_archive(file: UploadFile) -> dict:
    if (file.size or 0) > MAX_UPLOAD:
        raise HTTPException(413, f"At most {MAX_UPLOAD // 10**6} MB at a time.")
    job = new_job((file.filename or "archive").removesuffix(".potli"))
    with job.file.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    job.result = {"opened": True}
    return listing(job)


@app.get("/api/archives/{job_id}")
def look(job_id: str) -> dict:
    return listing(ready(job_id))


@app.get("/api/archives/{job_id}/file")
def one_file(job_id: str, name: str) -> StreamingResponse:
    """Unpacks one file. Only the blocks that hold it are read."""
    job = ready(job_id)
    try:
        with Archive(job.file) as a:
            if any(f["name"] == name and f["size"] > MAX_UNPACKED for f in a.files):
                raise HTTPException(413, "This file is too large to unpack here.")
            data = a.read(name)
            read = {"X-Blocks-Read": str(a.blocks_read), "X-Blocks": str(len(a.blocks))}
    except KeyError as error:
        raise HTTPException(404, "There is no such file in the archive.") from error
    except CorruptData as error:
        raise HTTPException(422, f"This file cannot be unpacked: {error}.") from error
    return StreamingResponse(io.BytesIO(data), media_type="application/octet-stream",
                             headers=attachment(PurePosixPath(name).name) | read)


@app.get("/api/archives/{job_id}/zip")
def everything(job_id: str) -> FileResponse:
    """All files as an ordinary .zip, for a computer without Potli."""
    job = ready(job_id)
    target = job.folder / f"{uuid.uuid4().hex}.zip"
    try:
        with Archive(job.file) as a, zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as z:
            if sum(f["size"] for f in a.files) > MAX_UNPACKED:
                raise HTTPException(413, "This archive is too large to unpack here.")
            for f in a.files:
                with z.open(f["name"], "w", force_zip64=True) as out:
                    for piece in a.stream(f["name"]):
                        out.write(piece)
    except CorruptData as error:
        target.unlink(missing_ok=True)
        raise HTTPException(422, f"The files cannot be unpacked: {error}.") from error
    return FileResponse(target, media_type="application/zip", headers=attachment(job.name + ".zip"))


@app.post("/api/archives/{job_id}/damage")
def damage(job_id: str) -> dict:
    """Overwrites a random stretch of the packed data, to try out the repair."""
    job = ready(job_id)
    r = np.random.default_rng()
    with lock, Archive(job.file) as a:
        size = min(a.body, max(16, a.body // 200))
        at = 8 + int(r.integers(0, max(1, a.body - size)))
        with job.file.open("r+b") as f:
            f.seek(at)
            f.write(r.bytes(size))
    return {**listing(job), "at": at, "bytes": size}


@app.post("/api/archives/{job_id}/repair")
def fix(job_id: str) -> dict:
    job = ready(job_id)
    try:
        with lock:
            damaged, fixed = repair(job.file, job.file)
    except CorruptData as error:
        raise HTTPException(422, f"Cannot repair: {error}.") from error
    return {**listing(job), "pieces": damaged, "fixed": fixed}


class Text(BaseModel):
    text: str = Field(min_length=1, max_length=40_000)


@app.post("/api/xray")
def show_costs(body: Text) -> dict:
    return xray(body.text)


@app.post("/api/lab")
def show_steps(body: Text) -> dict:
    if len(body.text) > 80:
        raise HTTPException(422, "The Lab takes up to 80 characters.")
    return steps(body.text)


@app.get("/api/story")
def story() -> dict:
    alice = (ROOT / "data" / "samples" / "alice.txt").read_text()
    start = alice.index("Alice was beginning")
    return {"Alice in Wonderland": alice[start:start + 6000],
            "Hindi story": (SAMPLES / "पोटली.txt").read_text(),
            "Table": (SAMPLES / "college" / "orders.csv").read_text()[:4000],
            "Python code": (SAMPLES / "college" / "code" / "bwt.py").read_text()[:5000]}


@app.get("/api/benchmark")
def benchmark() -> dict:
    return json.loads((ROOT / "data" / "benchmark.json").read_text())


web = ROOT / "frontend" / "dist"
if web.is_dir():
    app.mount("/", StaticFiles(directory=web, html=True))
