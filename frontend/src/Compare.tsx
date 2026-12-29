import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Benchmark, bytes, call, message, percent } from "./api";

export default function Compare() {
  const [b, setB] = useState<Benchmark>();
  const [problem, setProblem] = useState("");
  useEffect(() => { call<Benchmark>("benchmark").then(setB, (e) => setProblem(message(e))); }, []);
  if (problem) return <p className="problem" role="alert">{problem}</p>;
  if (!b) return null;
  const mix = b.methods.find((m) => m.name === "Context mixing")!, xz = b.methods.find((m) => m.name === "xz -9")!;
  return (
    <>
      <Speed b={b} title={`Context mixing packs ${Math.round(100 * (1 - mix.size / xz.size))}% smaller than xz, and takes ${Math.round(xz.pack / mix.pack)} times as long`} />
      <Files b={b} />
      <section className="sheet">
        <h2>Whole folders</h2>
        <p>All 12 files at once on {b.cores} cores. Potli picks a method for every block.</p>
        <table className="narrow">
          <thead><tr><th>Program</th><th className="n">Size</th><th className="n">Share</th><th className="n">Time to pack</th></tr></thead>
          <tbody>{b.folders.map((f) => <tr key={f.name} className={f.name.startsWith("Potli") ? "own" : ""}><td>{f.name}</td><td className="n">{bytes(f.size)}</td><td className="n">{percent(f.size, b.raw)}</td><td className="n">{f.seconds} s</td></tr>)}</tbody>
        </table>
      </section>
      <section className="sheet">
        <h2>Short messages</h2>
        <p>1,000 made-up payment messages of about {Math.round(b.messages.raw / 1000)} bytes, each packed alone. A dictionary learned from 2,000 other messages gives the first letters something to copy from.</p>
        <table className="narrow">
          <thead><tr><th>Method</th><th className="n">Average message</th></tr></thead>
          <tbody>
            {([["Not packed", b.messages.raw], ["LZ + rANS alone", b.messages.alone], ["zlib", b.messages.gzip], ["LZ + rANS with a trained dictionary", b.messages.dictionary]] as const).map(([n, v]) =>
              <tr key={n}><td>{n}</td><td className="n">{Math.round(v / 1000)} bytes</td></tr>)}
          </tbody>
        </table>
      </section>
    </>
  );
}

function Speed({ b, title }: { b: Benchmark; title: string }) {
  const [way, setWay] = useState<"pack" | "unpack">("pack");
  const [near, setNear] = useState("");
  const box = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(0);
  useLayoutEffect(() => {
    const o = new ResizeObserver(([e]) => setW(e.contentRect.width));
    o.observe(box.current!);
    return () => o.disconnect();
  }, []);
  const h = 400, left = 46, right = 20, top = 16, bottom = 46;
  const share = (m: { size: number }) => (100 * m.size) / b.raw;
  const lo = Math.floor(Math.min(...b.methods.map(share)) / 5) * 5 - 5, hi = Math.ceil(Math.max(...b.methods.map(share)) / 5) * 5;
  const ticksX = [0.1, 1, 10, 100, 1000];
  const x = (v: number) => left + ((Math.log10(v) + 1) / 4.1) * (w - left - right);
  const y = (v: number) => top + ((hi - v) / (hi - lo)) * (h - top - bottom);
  const points = b.methods.map((m) => ({ ...m, x: x(m[way]), y: y(share(m)) }));
  // Give each label the first free place around its point.
  const taken: [number, number, number, number][] = points.map((p) => [p.x - 7, p.y - 7, p.x + 7, p.y + 7]);
  const labels = points.map((p) => {
    const width = p.name.length * 7.3 + 4;
    const options: [number, number][] = [[p.x + 11, p.y + 5], [p.x - width - 9, p.y + 5], [p.x - width / 2, p.y - 13], [p.x - width / 2, p.y + 24], [p.x + 9, p.y - 10], [p.x + 9, p.y + 21], [p.x - width - 6, p.y - 10], [p.x - width - 6, p.y + 21]];
    for (const [a, c] of options) {
      const r: [number, number, number, number] = [a, c - 13, a + width, c + 3];
      if (r[0] < left || r[2] > w - 2 || taken.some((t) => r[0] < t[2] && r[2] > t[0] && r[1] < t[3] && r[3] > t[1])) continue;
      taken.push(r);
      return [a, c] as const;
    }
    return null;
  });
  const on = points.find((p) => p.name === near);
  return (
    <section className="sheet">
      <h2>{title}</h2>
      <p>Each point is one method on one core. Lower is smaller, further right is quicker.</p>
      <div className="chart-tools">
        <div className="switch" role="group" aria-label="Which speed">
          {(["pack", "unpack"] as const).map((k) => <button key={k} aria-pressed={way === k} onClick={() => setWay(k)}>{k === "pack" ? "Packing speed" : "Unpacking speed"}</button>)}
        </div>
        <span className="key"><i className="own" /> Potli, written from scratch</span><span className="key"><i /> Well-known programs, written in C</span>
      </div>
      <div className="chart" ref={box} onMouseLeave={() => setNear("")}>
        {w > 0 && (
          <svg width={w} height={h} role="img" aria-label="Size against speed. The table below has the numbers.">
            {Array.from({ length: (hi - lo) / 5 + 1 }, (_, i) => lo + 5 * i).map((t) => <g key={t}><line className="grid" x1={left} x2={w - right} y1={y(t)} y2={y(t)} /><text x={left - 8} y={y(t) + 4} textAnchor="end">{t}%</text></g>)}
            {ticksX.map((t) => <text key={t} x={x(t)} y={h - bottom + 20} textAnchor="middle">{t.toLocaleString("en-IN")}</text>)}
            <text x={(left + w - right) / 2} y={h - 6} textAnchor="middle">MB per second (each step is 10 times faster)</text>
            {points.map((p, i) => (
              <g key={p.name} className={(p.own ? "dot own" : "dot") + (near === p.name ? " near" : "")} tabIndex={0} onMouseEnter={() => setNear(p.name)} onFocus={() => setNear(p.name)} onBlur={() => setNear("")}>
                <circle cx={p.x} cy={p.y} r="16" fill="transparent" stroke="none" />
                <circle cx={p.x} cy={p.y} r="6" />
                {labels[i] && <text x={labels[i][0]} y={labels[i][1]}>{p.name}</text>}
              </g>))}
          </svg>
        )}
        {on && <div className="tip" style={{ left: Math.min(on.x + 14, w - 190), top: on.y > h / 2 ? on.y - 92 : on.y + 14 }}><b>{on.name}</b><br />{share(on).toFixed(1)}% of the original<br />Packs at {on.pack} MB/s<br />Unpacks at {on.unpack} MB/s</div>}
      </div>
    </section>
  );
}

function Files({ b }: { b: Benchmark }) {
  const names = b.methods.map((m) => m.name);
  return (
    <section className="sheet">
      <h2>File by file</h2>
      <p>Packed size as a share of the original. The smallest in each row is marked. The files are the first 2 MiB of each file in the Silesia corpus, a public test set.</p>
      <div className="scroll">
        <table className="files">
          <thead><tr><th>File</th>{b.methods.map((m) => <th key={m.name} className={"n" + (m.own ? " own" : "")}>{m.name}</th>)}</tr></thead>
          <tbody>
            {Object.entries(b.files).map(([f, row]) => {
              const best = Math.min(...names.map((n) => row[n]));
              return <tr key={f}><td>{f}</td>{names.map((n) => <td key={n} className={"n" + (row[n] === best ? " best" : "")}>{percent(row[n], row.raw)}</td>)}</tr>;
            })}
            <tr className="total"><td>All</td>{b.methods.map((m) => <td key={m.name} className={"n" + (m.size === Math.min(...b.methods.map((x) => x.size)) ? " best" : "")}>{((100 * m.size) / b.raw).toFixed(1)}%</td>)}</tr>
          </tbody>
        </table>
      </div>
    </section>
  );
}
