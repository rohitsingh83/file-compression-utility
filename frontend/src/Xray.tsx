import { useEffect, useMemo, useState } from "react";
import { bytes, call, message, Xray } from "./api";

type Letter = { text: string; bits: number; at: number; copy: number };

export default function XrayPage() {
  const [stories, setStories] = useState<Record<string, string>>({});
  const [text, setText] = useState("");
  const [shown, setShown] = useState("");
  const [x, setX] = useState<Xray>();
  const [problem, setProblem] = useState("");
  const [point, setPoint] = useState(-1);
  const [editing, setEditing] = useState(false);

  async function run(t: string) {
    setProblem("");
    setPoint(-1);
    try {
      setX(await call<Xray>("xray", { text: t }));
      setShown(t);
      setEditing(false);
    } catch (e) {
      setProblem(message(e));
    }
  }
  useEffect(() => {
    call<Record<string, string>>("story").then((s) => {
      setStories(s);
      const first = Object.values(s)[0];
      setText(first);
      run(first);
    }, (e) => setProblem(message(e)));
  }, []);

  // A letter on the screen can be several bytes, above all in Hindi. Add up their costs.
  const letters = useMemo(() => {
    if (!x) return [];
    const out: Letter[] = [];
    const encoder = new TextEncoder();
    let at = 0, copy = 0;
    for (const { segment } of new Intl.Segmenter("hi", { granularity: "grapheme" }).segment(shown)) {
      const n = encoder.encode(segment).length;
      let bits = 0;
      for (let k = at; k < at + n; k++) bits += x.costs[k] ?? 0;
      while (copy < x.copies.length && x.copies[copy][0] + x.copies[copy][1] <= at) copy++;
      const inside = copy < x.copies.length && x.copies[copy][0] <= at;
      out.push({ text: segment, bits, at, copy: inside ? copy : -1 });
      at += n;
    }
    return out;
  }, [x, shown]);

  const letter = letters[point];
  const copy = letter && letter.copy >= 0 && x ? x.copies[letter.copy] : undefined;
  const role = (l: Letter) =>
    copy && l.at >= copy[0] && l.at < copy[0] + copy[1] ? " here" : copy && l.at >= copy[0] - copy[2] && l.at < copy[0] - copy[2] + copy[1] ? " there" : "";
  return (
    <>
      <section className="tools">
        <div className="sources">
          {Object.entries(stories).map(([name, s]) => (
            <button key={name} className={"button light" + (shown === s ? " on" : "")} onClick={() => { setText(s); run(s); }}>{name}</button>
          ))}
          <button className="plain" onClick={() => setEditing(!editing)}>{editing ? "Close the editor" : "Use your own text"}</button>
        </div>
        {editing && (
          <div className="own">
            <textarea aria-label="Your text" value={text} maxLength={40000} rows={6} onChange={(e) => setText(e.target.value)} />
            <button className="button" disabled={!text} onClick={() => run(text)}>X-ray this text</button>
          </div>
        )}
      </section>
      {problem && <p className="problem" role="alert">{problem}</p>}
      {x && (
        <div className="xray">
          <section className="sheet">
            <h2>What each letter costs</h2>
            <p>Dark letters were a surprise and cost many bits. Pale ones could be guessed from what came before, so they are nearly free.</p>
            <p className="letters" onMouseLeave={() => setPoint(-1)}
              onMouseOver={(e) => { const i = (e.target as HTMLElement).dataset.i; if (i) setPoint(Number(i)); }}
              onClick={(e) => { const i = (e.target as HTMLElement).dataset.i; if (i) setPoint(Number(i)); }}>
              {letters.map((l, i) => l.text === "\n" || l.text === "\r\n" ? <br key={i} /> : (
                <span key={i} data-i={i} className={"c" + Math.min(6, Math.floor(l.bits)) + role(l)}>{l.text}</span>
              ))}
            </p>
          </section>
          <aside className="sheet">
            <h2>{(x.bits / x.bytes).toFixed(2)} bits per byte</h2>
            <p>Written normally, each byte takes 8. Guessing from letter counts alone would need {x.entropy.toFixed(2)}.</p>
            <p>{bytes(x.bytes)} would pack into about {bytes(x.bits / 8)}.</p>
            <ol className="scale" aria-label="Colour scale in bits per letter">
              {["0 to 1", "1 to 2", "2 to 3", "3 to 4", "4 to 5", "5 to 6", "6 or more"].map((t, i) => <li key={t}><i className={"c" + i} /> {t} bits</li>)}
            </ol>
            <div className="point" aria-live="polite">
              {letter ? (
                <>
                  <p><b>“{letter.text}”</b> cost {letter.bits.toFixed(2)} bits.</p>
                  <p>{copy ? `LZ77 would copy ${copy[1]} bytes from ${copy[2]} bytes earlier. Both places are outlined.` : "LZ77 would write this letter out."}</p>
                </>
              ) : <p>Point at a letter to see its price, and where LZ77 would copy it from.</p>}
            </div>
          </aside>
        </div>
      )}
    </>
  );
}
