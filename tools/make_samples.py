"""Writes the sample folder that the app opens with. Everything is made up, except the story
"Alice's Adventures in Wonderland" (public domain), which must be given as a text file.

    python tools/make_samples.py alice29.txt
"""
import datetime
import json
import math
import random
import shutil
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
OUT = ROOT / "data" / "samples" / "My laptop"
r = random.Random(2026)
CITIES = ["Delhi", "Mumbai", "Pune", "Jaipur", "Kochi", "Indore"]


def orders(rows=6000) -> str:
    clock = datetime.datetime(2026, 11, 1, 9)
    out = ["order_id,time,city,item,quantity,price"]
    for k in range(rows):
        clock += datetime.timedelta(seconds=r.randrange(5, 600))
        item, price = r.choice([("Notebook", 60), ("Gel pen", 20), ("Desk lamp", 799), ("Steel bottle", 449)])
        out.append(f"{48210 + k},{clock},{r.choice(CITIES)},{item},{r.randrange(1, 6)},{price}")
    return "\n".join(out) + "\n"


def server_log(rows=5000) -> str:
    clock = datetime.datetime(2026, 12, 20)
    pages = ["/", "/login", "/courses", "/courses/dsa", "/api/progress", "/static/app.js", "/profile"]
    out = []
    for _ in range(rows):
        clock += datetime.timedelta(seconds=r.randrange(1, 40))
        status = r.choices([200, 304, 404, 500], [80, 12, 6, 2])[0]
        out.append(f'10.0.{r.randrange(4)}.{r.randrange(1, 60)} - [{clock:%d/%b/%Y:%H:%M:%S} +0530] '
                   f'"GET {r.choice(pages)} HTTP/1.1" {status} {r.randrange(180, 48000)} {r.randrange(2, 900)}ms')
    return "\n".join(out) + "\n"


def payments(rows=700) -> str:
    return json.dumps([{"id": f"txn_{r.randrange(16**8):08x}", "status": r.choice(["success", "success", "failed"]),
                        "amount": r.randrange(50, 9000), "currency": "INR", "method": r.choice(["upi", "card"]),
                        "city": r.choice(CITIES)} for _ in range(rows)], indent=2)


def sitar(seconds=5, rate=22050) -> bytes:
    """Plucked strings, 16 bits, stereo (Karplus and Strong's method)."""
    n = seconds * rate
    mix = [0.0] * n
    for k, note in enumerate([220, 247.5, 275, 330, 366.7, 330, 440, 412.5, 330, 275]):
        size = int(rate / note)
        ring = [r.uniform(-1, 1) for _ in range(size)]
        start = k * n // 10
        for i in range(start, n):
            j = (i - start) % size
            mix[i] += ring[j] * 6000
            ring[j] = 0.4985 * (ring[j] + ring[(j + 1) % size])
    body = b"".join(struct.pack("<hh", *(max(-32000, min(32000, int(v * g + r.gauss(0, 3)))) for g in (1, 0.8))) for v in mix)
    return b"RIFF" + struct.pack("<I", 36 + len(body)) + b"WAVEfmt " + \
        struct.pack("<IHHIIHH", 16, 1, 2, rate, rate * 4, 4, 16) + b"data" + struct.pack("<I", len(body)) + body


def rangoli(size=360) -> bytes:
    """An uncompressed 24-bit picture."""
    rows = []
    for y in range(size):
        row = bytearray()
        for x in range(size):
            dx, dy = x - size / 2, y - size / 2
            d, a = math.hypot(dx, dy), math.atan2(dy, dx)
            petal = math.sin(8 * a) * 18 + 60
            shade = 1 - d / size
            if abs(d - petal) < 5 or abs(d - 130 - 12 * math.cos(16 * a)) < 4:
                rgb = (250, 250, 240)
            elif d < petal:
                rgb = (int(230 * shade), int(60 * shade), 90)
            elif d < 130 + 12 * math.cos(16 * a):
                rgb = (int(250 * shade), int(170 * shade), 40)
            else:
                rgb = (20, int(120 * shade), int(130 * shade))
            row += bytes(reversed(rgb))
        rows.append(bytes(row) + bytes(-len(row) % 4))
    body = b"".join(reversed(rows))
    return b"BM" + struct.pack("<IHHI", 54 + len(body), 0, 0, 54) + \
        struct.pack("<IiiHHIIiiII", 40, size, size, 1, 24, 0, len(body), 2835, 2835, 0, 0) + body


HINDI = """पोटली

दादी के पास एक पुरानी पोटली थी। नीले कपड़े की, जिस पर पीले फूल बने थे। गाँव से शहर आते समय वे सारा सामान उसी में बाँध लेती थीं।
मैंने पूछा, "दादी, इतनी छोटी पोटली में इतना सामान कैसे आ जाता है?"
दादी हँसीं। "जो चीज़ दो बार हो, उसे एक बार रखो। जो चीज़ बड़ी हो, उसे तह करके रखो। और जो चीज़ सबसे ज़्यादा काम आए, उसे सबसे ऊपर रखो।"
मैंने देखा, वे कपड़ों को एक के ऊपर एक तह करतीं, फिर बर्तन के अंदर बर्तन रखतीं। दाल की थैली डिब्बे के अंदर चली जाती, और डिब्बा चादर के अंदर।
बस में किसी को पता भी नहीं चलता था कि उस छोटी पोटली में पूरा घर बँधा है। घर पहुँचकर वे गाँठ खोलतीं, और हर चीज़ वैसी ही निकलती जैसी रखी थी।
कॉलेज में जब मैंने पहली बार डेटा को छोटा करने के तरीके पढ़े, तो मुझे दादी की पोटली याद आई। दोहराई हुई बात को एक बार लिखो। जो अक्षर ज़्यादा आए, उसे छोटा नाम दो। और खोलने पर सब कुछ वैसा ही मिलना चाहिए, एक अक्षर भी इधर-उधर नहीं।
तब समझ आया कि दादी ने यह सब बिना कंप्यूटर के सीख लिया था।
"""


def report(version: int, story: str) -> str:
    """Two drafts that differ in a few lines, as drafts do."""
    lines = [f"Reading notes, draft {version}", ""] + story.splitlines()[40:1500]
    if version == 2:
        lines[3:3] = ["This draft has a new opening.", "The rest is mostly the same.", ""]
        lines[700] = "One line in the middle was rewritten."
    return "\n".join(lines) + "\n"


def main() -> None:
    story = Path(sys.argv[1]).read_text()
    shutil.rmtree(OUT, ignore_errors=True)
    files = {
        "college/orders.csv": orders(), "college/server.log": server_log(), "college/payments.json": payments(),
        "college/notes draft 1.txt": report(1, story), "college/notes draft 2.txt": report(2, story),
        "college/code/bwt.py": (ROOT / "backend/potli/bwt.py").read_text(),
        "college/code/mix.py": (ROOT / "backend/potli/mix.py").read_text(),
        "college/code/lz77.py": (ROOT / "backend/potli/lz77.py").read_text(),
        "पोटली.txt": HINDI, "music/sitar.wav": sitar(), "photos/rangoli.bmp": rangoli(),
    }
    for name, content in files.items():
        path = OUT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode())
    (ROOT / "data" / "samples" / "alice.txt").write_text(story)
    # A photo that is already compressed. Pillow is needed only here.
    subprocess.run([sys.executable, "-c",
                    "import sys; from PIL import Image, ImageFilter; import random\n"
                    "im = Image.open(sys.argv[1]).resize((900, 900)).convert('RGB')\n"
                    "noise = Image.effect_noise(im.size, 40).convert('RGB')\n"
                    "Image.blend(im, noise, .18).save(sys.argv[2], quality=82)",
                    str(OUT / "photos/rangoli.bmp"), str(OUT / "photos/rangoli.jpg")], check=True)


if __name__ == "__main__":
    main()
