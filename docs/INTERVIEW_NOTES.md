# Interview notes

Read this with the app open. Each answer names the file to look at.

## The project in 30 seconds

"Potli packs a folder and picks the method that suits each part: tables, text, sound and photos are treated differently. I wrote the algorithms from scratch: LZ77, Huffman, DEFLATE, rANS, the Burrows-Wheeler transform and context mixing. On a public test set my strongest method makes files 13% smaller than xz, though it packs about 5 times slower. My gzip files open in any normal program."

## A two-minute demo

1. **Pack:** press Pack. The cloth is the real bytes of the files, and the bundle is drawn to the same scale. Click `orders.csv` to see what was tried and why one method won.
2. **Fit a limit:** set 0.6 MB and pack. It stays under the limit in as little time as it can manage.
3. **Open:** pack once more with spare pieces, press Look inside, Damage it, then Repair.
4. **X-ray:** dark letters were hard to guess. Look at a name the first time and the second time.
5. **Compare:** show where my methods win and where they lose.

## How a pack runs

1. Files are sorted so that similar ones sit together. (`archive.py`)
2. Content-defined chunking finds repeated parts and stores them once. (`chunker.py`)
3. The rest is cut into blocks of 1 MiB. Each is examined. (`detect.py`)
4. Methods are tried on a 48 KB sample, quickest first, and one is chosen. (`engine.py`)
5. Blocks are packed on all cores and written, followed by an index and checksums.

## Questions you should expect

**How does it choose a method?**
A goal is one number: the price of a byte in seconds. The best method has the lowest pack time + unpack time + size × price. For "Send it" the price comes from the connection speed. A method whose running time alone is worse than the best total so far is skipped, which is branch and bound.

**How does "Fit a limit" work?**
It is a multiple-choice knapsack: pick one (time, size) option per block, keep the total size under the limit, and spend the least time. For each block I keep only the convex hull of its options. All blocks start at the quickest one, and a heap gives the step that saves the most bytes per second. The result is at most one step from the optimum, and a test checks that against trying everything. (`budget.py`)

**How does LZ77 find matches?**
A hash of the next 4 bytes leads to a chain of earlier places with the same hash. I walk the chain and keep the longest match. Limiting the walk trades size for speed. (`lz77.py`)

**What is the "best path" version?**
Taking the longest match is greedy, and it is not always cheapest. I treat each byte position as a node. A literal is an edge to the next node and a match is a longer edge, both weighted in bits. The graph is a DAG in left-to-right order, so dynamic programming finds the shortest path in one pass.

**Why does a match copy one byte at a time when unpacking?**
A match may overlap itself. "Go back 1, copy 50" turns one letter into fifty, but only if each new byte can be read by the next step.

**How does Huffman coding work, and what does it cost?**
Join the two rarest nodes until one is left. With a heap that is O(n log n) for n symbols. (`huffman.py`, `heap.py`)

**What are canonical codes and package-merge?**
Canonical codes are given out in order of length and then symbol, so the file needs only the lengths. DEFLATE allows at most 15 bits per code. If the tree is deeper, package-merge finds the best lengths within the limit.

**Why rANS if you have Huffman?**
Huffman spends whole bits. A symbol with probability 0.9 deserves 0.15 bits and Huffman gives it 1. rANS keeps one large number and folds every symbol into it, so it can spend fractions. It works like a stack, so the encoder runs backwards. (`rans.py`)

**What does the Burrows-Wheeler transform do?**
It sorts all endings of the text and writes down the letter before each. Before "he " there is mostly "t", so equal letters meet. Move-to-front turns them into small numbers, mostly 0. The transform only reorders, and it can be undone. (`bwt.py`)

**How do you sort all suffixes quickly?**
With SA-IS, in O(n). A plain sort compares long strings and is very slow on repetitive text. SA-IS sorts a small group of suffixes, called LMS, and derives the order of the rest from them in two sweeps. If it cannot order the group directly, it solves a text at most half as long by the same method. (`suffix.py`)

**What is context mixing?**
Eight models guess the next bit, each from a different context, such as the last byte, the last three bytes or the current word. A mixer weighs their guesses. It is a small neural network with one layer that learns after every bit. An arithmetic coder turns the final guess into bits. (`mix.py`, `coder.py`)

**Why is the model not stored in the file?**
The decoder sees the same past, so it can make the same guesses. That is also why unpacking is as slow as packing.

**Why use integers and not decimals there?**
Both sides must agree on every guess exactly. Rounding of decimals can differ between processors, and one wrong bit ruins the rest.

**Can a compressor shrink every file?**
No. There are fewer short files than long ones, so two inputs would share an output. Random data and JPEGs are stored as they are, at a cost of one byte per block.

**What is entropy, and can you beat it?**
Shannon entropy of single bytes is the limit if every byte is guessed alone. Alice in Wonderland has about 4.5 bits per byte. Context mixing gets it to about 2, because it uses what came before. The true limit depends on the model.

**Why does storing a table by columns help?**
Values in one column look alike. Order numbers that rise by 1 become a column of 1s. (`transform.py`)

**How does removing repeats survive an edit?**
With fixed-size pieces, one inserted byte moves every cut. I cut where a rolling hash of the last 62 bytes matches a pattern, so the cuts move with the content. (`chunker.py`)

**How does repair work?**
The packed data is cut into shards, and every group of up to 16 has a spare that is their XOR. If one shard is lost, the XOR of the rest and the spare brings it back. Neighbours are in different groups, so a long scratch is survivable. Two losses in one group are not. (`parity.py`)

**Can you open one file without unpacking all?**
Yes. The index says which blocks hold it, and a binary search finds them. Only those blocks are read.

**How do you know it is correct?**
536 tests. zlib and the LZ4 library must read my output and I must read theirs. SA-IS is compared with a plain sort, and code lengths with every possible choice. Damaged input is thrown at each decoder. CI runs the suite twice, once with array bounds checks on.

**Why Python, and why is it not too slow?**
Numba compiles the hot loops to machine code. The algorithms are still my own plain Python loops, and a test checks that they give identical bytes with Numba switched off. Compiled code also releases the GIL, so blocks run on several cores.

**The brief uses gzip, bz2, lzma, zstd and brotli. Why not you?**
Calling them would show that I can call a library. I wrote methods from the same families and use those programs only as a yardstick, on the Compare page.

**Did you find problems in the sample code from the brief?**
- Stored files are hard links to the original, so changing the original changes the "archive". They get the ending `.store`, which its `decompress` does not know.
- `decompress` removes the ending and writes over the original file if it is still there.
- One test compares the source file with itself, so that check always passes.
- "Parallel" is only described. `ThreadPoolExecutor` is imported and never used, and `threads=0` means no extra threads in that library.
- gzip, bzip2, xz and brotli files are read whole into memory when unpacking, although the text promises streaming.
- Any file that is 70% plain letters counts as text. Hindi text fails that rule, because its letters lie outside the range it checks.

**Is anything not yours?**
Yes, and say so: SHA-256 and BLAKE2 come from Python's `hashlib`, and NumPy holds the arrays. The ideas belong to their inventors. Context mixing follows Matt Mahoney's PAQ and lpaq, and SA-IS follows Nong, Zhang and Chan.

**What are its limits?**
My Deflate packs at about 60% of gzip's speed, and zstd is far ahead of anything here. Context mixing unpacks about 200 times slower than xz. Context mixing needs about 130 MB of memory per block. There is no encryption. A `.potli` file needs Potli to open it, so the app can also give back a normal .zip.

**What would you improve next?**
Move the hot loops to C or Rust, let blocks share a larger window, and add encryption after compression. The order matters: encrypted data looks random and cannot be compressed.

## Try these before the interview

- In the Lab, type `aaaaaaaaaa`. Explain why one copy is enough, and what "back 1" means.
- In X-ray, paste the same sentence twice. Compare the colours of the two copies.
- In `lz77.py`, change `if length2 <= length` to `if True`. This turns lazy matching off. From the `backend` folder run `python -m potli gzip ../data/samples/alice.txt` before and after. The file grows from 53.5 KB to 55.0 KB.
- In `mix.py`, change `MODELS = 8` to `5` and pack `data/samples/alice.txt` with `--goal smallest`. The file grows from 38.1 KB to 39.4 KB. Which contexts did you remove?
