# Potli पोटली: a file compressor that picks the method for you

**[Try it live](https://potli-file-compressor.vercel.app)** (the first visit after a quiet spell takes a few seconds to start)

Pack a folder and Potli chooses how to shrink each part: text, tables, sound and pictures are all treated differently. Every compression algorithm is written from scratch in Python. A *potli* is the cloth bundle in which Indian grandmothers tie everything up.

![A folder drawn as cloth, tied into a bundle a quarter of the size](docs/screenshots/packed.jpg)

## What it does

**Pack.** Your files become a cloth woven from their real bytes, then shrink into a bundle drawn to the same scale. Choose what matters: quick, balanced, smallest, quickest to send over your connection, or as quick as possible under a size limit. Click a file to see which methods were tried and why one won.

![The sample folder before packing](docs/screenshots/pack.jpg)

**Open.** Look inside, take out one file without unpacking the rest, damage the archive on purpose, and repair it from spare pieces.

![An archive with one damaged block](docs/screenshots/damage.jpg)

**X-ray.** See what every letter costs. Dark letters were a surprise, pale ones could be guessed.

![Alice in Wonderland coloured by the cost of each letter](docs/screenshots/xray.jpg)

**Lab.** Step through LZ77, grow a Huffman tree, and watch the Burrows-Wheeler transform sort your own text.

![LZ77, Huffman and BWT on "banana bandana"](docs/screenshots/lab.jpg)

**Compare.** Size and speed against gzip, bzip2, xz, zstd and brotli.

![Size against speed for every method](docs/screenshots/compare.jpg)

## Algorithms

| Problem | Method | File |
|---|---|---|
| Find repeats | LZ77 with hash chains and lazy matching | `backend/potli/lz77.py` |
| Choose the cheapest set of repeats | Shortest path by dynamic programming | `backend/potli/lz77.py` |
| Short codes for common symbols | Huffman on my own heap, package-merge, canonical codes | `backend/potli/huffman.py` |
| Codes that use fractions of a bit | rANS, four at a time | `backend/potli/rans.py` |
| Files that any gzip program can open | DEFLATE and gzip, both directions | `backend/potli/deflate.py` |
| Very quick packing | LZ4 block format | `backend/potli/lz4.py` |
| Sort all endings of a text in linear time | SA-IS suffix array | `backend/potli/suffix.py` |
| Bring equal letters together | Burrows-Wheeler transform, move-to-front | `backend/potli/bwt.py` |
| Guess the next bit | Context mixing: 8 models, a match model and a mixer that learns | `backend/potli/mix.py` |
| Turn guesses into bits | Binary arithmetic coding | `backend/potli/coder.py` |
| Tables, sound and pictures | Store by column, store differences | `backend/potli/transform.py` |
| Store repeated parts once | Content-defined chunking with a rolling hash | `backend/potli/chunker.py` |
| Meet a size limit in the least time | Multiple-choice knapsack: convex hull and heap | `backend/potli/budget.py` |
| Skip methods that cannot win | Branch and bound on a small sample | `backend/potli/engine.py` |
| Repair damage | XOR parity over interleaved stripes | `backend/potli/parity.py` |
| Short messages | A trained dictionary | `backend/potli/dictionary.py` |

Numba compiles these Python loops to machine code, and NumPy holds the arrays. SHA-256 and BLAKE2 come from Python's `hashlib`. No compression comes from a library.

## Results

Measured by `tools/benchmark.py` on the first 2 MiB of each of the 12 files in the Silesia corpus, a public test set. Size is the share of the original. Speeds are on one core and depend on the computer.

| Method | Size | Pack, MB/s | Unpack, MB/s |
|---|---:|---:|---:|
| **Context mixing** | **29.2%** | 0.33 | 0.32 |
| **BWT** | **32.0%** | 3.81 | 3.51 |
| bzip2 -9 | 33.2% | 11.23 | 22.29 |
| xz -9 | 33.3% | 1.75 | 68.51 |
| brotli -11 | 33.6% | 0.44 | 203.49 |
| zstd -19 | 35.6% | 1.97 | 630.75 |
| **LZ + rANS, best path** | **37.1%** | 0.97 | 165.97 |
| **LZ + rANS** | **38.9%** | 3.77 | 137.23 |
| zstd -3 | 40.7% | 157.54 | 799.69 |
| **Deflate** | **40.8%** | 8.7 | 158.01 |
| gzip -9 | 40.9% | 14.29 | 200.1 |
| **LZ + rANS, quick** | **40.9%** | 10.88 | 173.54 |
| **LZ4** | **56.6%** | 146.91 | 303.63 |

**Potli** methods are in bold. The others are well-known programs written in C or C++.

- Context mixing is 13% smaller than xz. It beat xz and bzip2 on all 12 files, and was the smallest of all on 11. Brotli won on `mozilla`.
- It pays for this with time. It packs about 5 times slower than xz and unpacks about 200 times slower.
- My BWT is 4% smaller than bzip2, and about 3 times slower.
- My Deflate makes files the size of gzip's, at 60% of its speed.

**Whole folder.** All 12 files together on 4 cores. gzip and xz use only one core, so compare those times with care.

| Program | Size | Time to pack |
|---|---:|---:|
| **Potli, quick** | 10.34 MB | 1.0 s |
| **Potli, balanced** | 8.37 MB | 3.1 s |
| **Potli, smallest** | 7.43 MB | 29.7 s |
| tar + gzip -9 | 10.29 MB | 1.7 s |
| tar + xz -9 | 8.37 MB | 13.0 s |
| tar + zstd -19, 4 threads | 8.93 MB | 11.1 s |

**Short messages.** 1,000 made-up payment messages of about 202 bytes each, packed one by one: 159 bytes with zlib, 62 bytes with Potli and a dictionary trained on other messages. Without the dictionary Potli cannot shrink them (204 bytes).

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -n auto
```

536 tests. zlib and the LZ4 library must read Potli's output, and Potli must read theirs. The suffix array is checked against a plain sort, code lengths and the knapsack against every possible choice. Damaged and cut input is fed to every decoder. The same code must give the same bytes with the compiler off. These libraries are referees in the tests only.

## Run it

With Docker:

```bash
docker build -t potli . && docker run -p 8000:8000 potli
```

Or with Python 3.13 and Node 22:

```bash
pip install -r requirements.txt
cd frontend && npm ci && npm run build && cd ..
(cd backend && python -m potli.warm)
uvicorn potli.api:app --app-dir backend --port 8000
```

Then open http://localhost:8000. The API is documented at http://localhost:8000/docs. The first run of any method compiles it, which takes a few seconds. The `potli.warm` line does all of that in advance.

On the command line, after `pip install .`:

```bash
potli pack "My folder" --goal smallest     # or quick, balanced
potli pack video-notes --link 20           # least total time over 20 Mbps
potli pack photos --fit 5MB --spare        # under 5 MB, with repair pieces
potli unpack "My folder.potli"
potli gzip report.txt                      # a normal .gz file
```

From Python:

```python
import potli
potli.pack_files(["My folder"], "folder.potli", goal="balanced")
with potli.Archive("folder.potli") as a:
    a.extract("out")
```

## How it fits together

```
files -> sort by kind -> store repeats once -> cut into blocks -> examine each block
      -> try methods on a 48 KB sample -> choose -> pack on all cores -> index and checksums
```

A goal is a price per byte, in seconds. The method with the lowest `pack time + unpack time + size x price` wins. Every block unpacks on its own, so one file can be read without the others.

## Limits

- Context mixing is slow in both directions and needs about 130 MB of memory for each block it works on.
- A `.potli` file opens only in Potli. Use `potli gzip` for a file anyone can open.
- Sizes are estimated on a sample and run about 30% high on average, so the choice is good but not always the best one.
- JPEG, MP4, ZIP and other packed files hardly shrink. Potli stores them as they are.
- Repair pieces add about 6%. They fix scattered damage, not a file that is half gone.
- There is no encryption.

See [data/README.md](data/README.md) for where the sample files come from.

Tech: Python, Numba, FastAPI, NumPy, React, TypeScript, Docker, GitHub Actions.
