import { useEffect, useMemo, useRef, useState } from "react";
import { call, message, Steps } from "./api";

const EXAMPLES = ["banana bandana", "chanda chamke cham cham", "aaaaaaaaaaaaaaaaaaaa", "she sells sea shells"];
const show = (b: number) => (b === 32 ? "␣" : b > 32 && b < 127 ? String.fromCharCode(b) : b.toString(16).padStart(2, "0"));

export default function Lab() {
  const [text, setText] = useState(EXAMPLES[0]);
  const [s, setS] = useState<Steps>();
  const [problem, setProblem] = useState("");
  useEffect(() => {
    if (!text) return setS(undefined);
    let live = true;
    const t = setTimeout(() => call<Steps>("lab", { text }).then(
      (r) => { if (live) { setS(r); setProblem(""); } }, (e) => { if (live) { setS(undefined); setProblem(message(e)); } }), 200);
    return () => { live = false; clearTimeout(t); };
  }, [text]);
  return (
    <>
      <section className="tools">
        <div className="sources">
          <label className="field">Text to pack <input value={text} maxLength={60} onChange={(e) => setText(e.target.value)} /></label>
          {EXAMPLES.map((e) => <button key={e} className="plain" onClick={() => setText(e)}>{e}</button>)}
        </div>
      </section>
      {problem && <p className="problem" role="alert">{problem}</p>}
      {s && <><Copies s={s} /><Tree s={s} /><Sorting s={s} /></>}
    </>
  );
}

function Player({ step, setStep, last, label }: { step: number; setStep: (n: number) => void; last: number; label: string }) {
  const [playing, setPlaying] = useState(false);
  const now = useRef(step);
  now.current = step;
  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => now.current >= last ? setPlaying(false) : setStep(now.current + 1), 650);
    return () => clearInterval(t);
  }, [playing, last]);
  return (
    <div className="player">
      <button className="button" onClick={() => { if (!playing && step >= last) setStep(0); setPlaying(!playing); }}>{playing ? "Pause" : "Play"}</button>
      <input type="range" aria-label={label} min={0} max={last} value={step} onChange={(e) => { setPlaying(false); setStep(Number(e.target.value)); }} />
      <span>Step {step} of {last}</span>
    </div>
  );
}

function Copies({ s }: { s: Steps }) {
  const [step, setStep] = useState(0);
  useEffect(() => setStep(s.lz.length), [s]);
  const k = Math.min(step, s.lz.length);
  const t = s.lz[k - 1];
  const done = t ? t.at + t.length : 0;
  const from = t?.offset ? t.at - t.offset : -1;
  return (
    <section className="sheet">
      <h2>LZ77: copy what you have seen</h2>
      <p>If the next letters appeared before, write “go back, copy this many” in place of the letters.</p>
      <Player step={k} setStep={setStep} last={s.lz.length} label="LZ77 step" />
      <div className="cells">
        {s.bytes.map((b, i) => (
          <span key={i} className={i >= done ? "wait" : t && i >= t.at ? (t.offset ? "copy" : "lit") : from >= 0 && i >= from && i < from + t.length ? "source" : ""}>{show(b)}</span>
        ))}
      </div>
      <p className="tokens">{s.lz.slice(0, k).map((x, i) => x.offset
        ? <span key={i} className="copy">back {x.offset}, copy {x.length}</span> : <span key={i}>{show(s.bytes[x.at])}</span>)}</p>
      <p>{!t ? "Press Play to begin." : t.offset
        ? `Go back ${t.offset}, copy ${t.length}.${t.length > t.offset ? " The copy runs into itself: it reads letters it has just written. That is how one short copy makes a long run." : ""}`
        : `“${show(s.bytes[t.at])}” has no match of 3 letters or more behind it, so it is written out.`}</p>
    </section>
  );
}

function Tree({ s }: { s: Steps }) {
  const { leaves, joins, weight, root, bits } = s.huffman;
  const [step, setStep] = useState(0);
  useEffect(() => setStep(joins.length), [s]);
  const k = Math.min(step, joins.length);
  const place = useMemo(() => {
    const kids = new Map(joins.map(([a, b, n]) => [n, [a, b]]));
    const at = new Map<number, { x: number; y: number }>();
    let x = 0, deep = 0;
    const visit = (n: number, y: number): number => {
      deep = Math.max(deep, y);
      const c = kids.get(n);
      const mine = c ? (visit(c[0], y + 1) + visit(c[1], y + 1)) / 2 : x++;
      at.set(n, { x: mine, y });
      return mine;
    };
    visit(root, 0);
    return { at, width: x, deep };
  }, [s]);
  const X = (n: number) => 30 + place.at.get(n)!.x * 52, Y = (n: number) => 24 + place.at.get(n)!.y * 54;
  const width = 60 + (place.width - 1) * 52, height = 66 + place.deep * 54;
  const now = joins[k - 1];
  return (
    <section className="sheet">
      <h2>Huffman: short names for common letters</h2>
      <p>Join the two rarest nodes, again and again. The path from the top spells the code: left is 0, right is 1.</p>
      <Player step={k} setStep={setStep} last={joins.length} label="Huffman step" />
      <div className="scroll">
        <svg className="tree" viewBox={`0 0 ${width} ${height}`} style={{ width, maxWidth: "none" }} role="img" aria-label="Huffman tree">
          {joins.slice(0, k).map(([a, b, n]) => [a, b].map((c, side) => (
            <g key={c}><line x1={X(n)} y1={Y(n)} x2={X(c)} y2={Y(c)} className={now?.[2] === n ? "now" : ""} />
              <text x={(X(n) + X(c)) / 2 + (side ? 9 : -9)} y={(Y(n) + Y(c)) / 2 + 2} className="edge">{side}</text></g>)))}
          {joins.slice(0, k).map(([, , n]) => <g key={n} className={now?.[2] === n ? "node now" : "node"}><circle cx={X(n)} cy={Y(n)} r="15" /><text x={X(n)} y={Y(n) + 5}>{weight[n]}</text></g>)}
          {leaves.map((l) => <g key={l.id} className="leaf"><rect x={X(l.id) - 17} y={Y(l.id) - 16} width="34" height="32" rx="4" /><text x={X(l.id)} y={Y(l.id) + 5}>{show(l.id)}</text>
            <text className="edge" x={X(l.id)} y={Y(l.id) + 31}>{l.count}</text></g>)}
        </svg>
      </div>
      <p>{k < joins.length ? (now ? `Joined ${weight[now[0]]} and ${weight[now[1]]} into ${weight[now[2]]}.` : "Each box is a letter with its count.") : <>
        Codes: {[...leaves].sort((a, b) => a.code.length - b.code.length || a.id - b.id).map((l) => <span key={l.id} className="code"><b>{show(l.id)}</b> {l.code}</span>)}</>}</p>
      {k === joins.length && <p>{s.bytes.length * 8} bits became {bits}, plus the list of codes.</p>}
    </section>
  );
}

function Sorting({ s }: { s: Steps }) {
  const [sorted, setSorted] = useState(false);
  const { order, last, row, ranks } = s.bwt;
  const n = s.bytes.length;
  const zeros = ranks.filter((r) => r === 0).length;
  const rowHeight = 26;
  return (
    <section className="sheet">
      <h2>BWT: sort the text so that equal letters meet</h2>
      <p>Write down every ending of the text and the letter just before it. Sort the endings. The letters in front now sit beside others with the same surroundings.</p>
      <button className="button" onClick={() => setSorted(!sorted)}>{sorted ? "Back to text order" : "Sort the endings"}</button>
      <div className="scroll">
        <div className="endings" style={{ height: (n + 1) * rowHeight }}>
          {order.map((start, rank) => (
            <div key={start} style={{ transform: `translateY(${(sorted ? rank : start) * rowHeight}px)` }}>
              <b>{start ? show(s.bytes[start - 1]) : "■"}</b><span>{s.bytes.slice(start).map(show).join("")}■</span>
            </div>
          ))}
        </div>
      </div>
      {sorted && <>
        <div className="pair"><span>Letters in front</span><div className="cells">{last.map((b, i) => <span key={i} className={i && last[i - 1] === b ? "copy" : ""}>{show(b)}</span>)}</div></div>
        <div className="pair"><span>Move to front</span><div className="cells">{ranks.map((r, i) => <span key={i} className={r === 0 ? "copy" : ""}>{r}</span>)}</div></div>
        <p>■ marks the end of the text, in row {row + 1}. Move-to-front writes how long ago each letter was last used. {zeros} of {n} are 0, and a run of zeros costs almost nothing. The whole thing can be undone.</p>
      </>}
    </section>
  );
}
