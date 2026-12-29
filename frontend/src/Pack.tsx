import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { bytes, call, encode64, FileInfo, Info, message, percent, Progress, Result, seconds, trim } from "./api";
import { Box, colours, quilt, weave } from "./cloth";

type Goal = "quick" | "balanced" | "smallest" | "link" | "fit";
const GOALS: [Goal, string, string][] = [
  ["quick", "Quick", "Done in a moment"],
  ["balanced", "Balanced", "Small, without a long wait"],
  ["smallest", "Smallest", "Takes its time"],
  ["link", "Send it", "Least total time over your connection"],
  ["fit", "Fit a limit", "As quickly as possible under a size"],
];
type Mine = { file: File; path: string };

async function look({ file, path }: Mine): Promise<FileInfo> {
  const start = Math.max(0, Math.floor((file.size - 4096) / 2));
  const piece = new Uint8Array(await file.slice(start, start + 4096).arrayBuffer());
  return { name: path, size: file.size, kind: "", texture: { bytes: encode64(piece), row: 64 } };
}

async function walk(entry: FileSystemEntry, into: Mine[]): Promise<void> {
  if (entry.isFile) {
    const file = await new Promise<File>((ok, no) => (entry as FileSystemFileEntry).file(ok, no));
    into.push({ file, path: entry.fullPath.replace(/^\//, "") });
    return;
  }
  const reader = (entry as FileSystemDirectoryEntry).createReader();
  for (;;) { // a folder is handed over in parts
    const part = await new Promise<FileSystemEntry[]>((ok, no) => reader.readEntries(ok, no));
    if (!part.length) return;
    for (const e of part) await walk(e, into);
  }
}

const short = (name: string) => name.split("/").pop()!;

export default function Pack({ info, finished }: { info: Info; finished: (id: string) => void }) {
  const [mine, setMine] = useState<Mine[]>([]);
  const [files, setFiles] = useState<FileInfo[]>(info.samples);
  const [goal, setGoal] = useState<Goal>("balanced");
  const [megabits, setMegabits] = useState("20");
  const [limit, setLimit] = useState("0.6");
  const [spare, setSpare] = useState(false);
  const [job, setJob] = useState<Progress>();
  const [id, setId] = useState("");
  const [problem, setProblem] = useState("");
  const [chosen, setChosen] = useState("");
  const [over, setOver] = useState(false);
  const result = job?.result ?? null;
  const busy = !!job && !result && !job.error;

  const reset = () => { setJob(undefined); setId(""); setChosen(""); setProblem(""); };
  async function take(list: Mine[]) {
    list = list.filter((m) => !/(^|\/)(\.DS_Store|Thumbs\.db)$/.test(m.path));
    if (!list.length) return;
    reset();
    const total = list.reduce((s, m) => s + m.file.size, 0);
    if (total > info.max_upload)
      return setProblem(`These files are ${bytes(total)}. The web page takes up to ${bytes(info.max_upload)}. The command line has no limit.`);
    try {
      setFiles(await Promise.all(list.map(look)));
      setMine(list);
    } catch {
      setProblem("The browser could not read one of these files.");
    }
  }
  const pick = (list: FileList | null) =>
    take([...(list ?? [])].map((file) => ({ file, path: file.webkitRelativePath || file.name })));

  async function pack() {
    reset();
    const form = new FormData();
    mine.forEach((m) => form.append("files", m.file, short(m.path)));
    form.append("paths", JSON.stringify(mine.map((m) => m.path)));
    form.append("goal", goal);
    form.append("megabits", String(Number(megabits) || 0));
    form.append("limit", String(Math.round((Number(limit) || 0) * 1e6)));
    form.append("spare", String(spare));
    setJob({ stage: mine.length ? "sending" : "starting", done: 0, total: 1, error: "", result: null });
    try {
      setId((await call<{ id: string }>("pack", form)).id);
    } catch (e) {
      setJob(undefined);
      setProblem(message(e));
    }
  }

  useEffect(() => {
    if (!id) return;
    let live = true;
    const ask = async () => {
      try {
        const p = await call<Progress>("jobs/" + id);
        if (!live) return;
        setJob(p);
        if (p.error) setProblem(p.error);
        else if (p.result) finished(id);
        else setTimeout(ask, 250);
      } catch (e) {
        if (live) { setJob(undefined); setProblem(message(e)); }
      }
    };
    ask();
    return () => { live = false; };
  }, [id]);

  const raw = files.reduce((s, f) => s + f.size, 0);
  return (
    <div onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
      onDrop={async (e) => {
        e.preventDefault();
        setOver(false);
        const entries = [...e.dataTransfer.items].map((i) => i.webkitGetAsEntry()).filter((x) => x !== null);
        const list: Mine[] = [];
        try { for (const x of entries) await walk(x, list); } catch { return setProblem("The browser could not read that folder."); }
        take(list);
      }}>
      <section className="tools">
        <div className="sources">
          <label className="button light">Choose files<input type="file" multiple onChange={(e) => { pick(e.target.files); e.target.value = ""; }} /></label>
          <label className="button light">Choose a folder
            <input type="file" multiple {...{ webkitdirectory: "" }} onChange={(e) => { pick(e.target.files); e.target.value = ""; }} /></label>
          {mine.length > 0
            ? <button className="plain" onClick={() => { setMine([]); setFiles(info.samples); reset(); }}>Back to the sample folder</button>
            : <span>or drop them here. This is a sample folder.</span>}
        </div>
        <fieldset disabled={busy}>
          <legend>What matters?</legend>
          <div className="goals">
            {GOALS.map(([key, name, about]) => (
              <label key={key} className={goal === key ? "goal on" : "goal"}>
                <input type="radio" name="goal" checked={goal === key} onChange={() => setGoal(key)} />
                <b>{name}</b>
                <span>{about}</span>
              </label>
            ))}
          </div>
          <div className="options">
            {goal === "link" && <label>Upload speed <input type="number" min="0.01" step="any" value={megabits} onChange={(e) => setMegabits(e.target.value)} /> Mbps</label>}
            {goal === "fit" && <label>At most <input type="number" min="0.001" step="any" value={limit} onChange={(e) => setLimit(e.target.value)} /> MB</label>}
            <label><input type="checkbox" checked={spare} onChange={(e) => setSpare(e.target.checked)} /> Add spare pieces that can repair damage</label>
            <button className="button" onClick={pack} disabled={busy}>{busy ? "Packing" : result ? "Pack again" : `Pack ${bytes(raw)}`}</button>
          </div>
        </fieldset>
      </section>
      {problem && <p className="problem" role="alert">{problem}</p>}
      <Cloth files={result?.files ?? files} result={result} chosen={chosen} choose={setChosen} over={over} job={busy ? job : undefined} />
      {result && <Summary result={result} id={id} />}
      <Table files={files} result={result} chosen={chosen} choose={setChosen} />
    </div>
  );
}

function Cloth({ files, result, chosen, choose, over, job }: {
  files: (FileInfo & { packed?: number })[]; result: Result | null; chosen: string; choose: (n: string) => void;
  over: boolean; job?: Progress;
}) {
  const frame = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const f = new ResizeObserver(([e]) => setWidth(e.contentRect.width));
    f.observe(frame.current!);
    return () => f.disconnect();
  }, []);
  const height = width < 640 ? 400 : 430;
  const raw = files.reduce((s, f) => s + f.size, 0) || 1;
  // The archive has the same scale as the cloth: one square pixel is the same number of bytes.
  const share = result ? Math.min(1, result.packed / raw) : 1;
  const side = Math.sqrt((width * height * share) / 0.86); // the rounded shape covers 86% of its box
  const w = Math.min(width * 0.96, side * 1.3), h = ((side * side) / w) || 0;
  const bag: Box = { x: (width - w) / 2, y: height - h, w, h };
  const boxes = result ? quilt(files.map((f) => f.packed || 0), bag) : quilt(files.map((f) => f.size), { x: 0, y: 0, w: width, h: height });
  const knot = Math.max(34, Math.min(120, w * 0.42));
  const fits = !!result && h + knot * 0.62 < height;
  return (
    <div className={"cloth" + (result ? " packed" : "") + (over ? " over" : "")} ref={frame} style={{ height }}>
      {result && <p className="before">The whole box is the {bytes(raw)} you started with. The bundle is {bytes(result.packed)}, to the same scale.</p>}
      <div className="bag" style={result ? { clipPath: `path("${sack(bag)}")` } : undefined}>
        {files.map((f, i) => {
          const b = boxes[i];
          return (
            <button key={f.name} className={"patch" + (chosen === f.name ? " chosen" : "")} title={`${f.name}, ${bytes(f.size)}`}
              tabIndex={-1} aria-hidden onClick={() => choose(chosen === f.name ? "" : f.name)}
              style={{ left: b.x, top: b.y, width: b.w, height: b.h, backgroundImage: `url(${weave(f.texture, f.kind)})`, backgroundColor: colours(f.kind)[0] }}>
              {b.w > 74 && b.h > 34 && !(result && b.w < 96) && <span>{short(f.name)}</span>}
            </button>
          );
        })}
      </div>
      {fits && (
        <svg className="knot" viewBox="0 0 100 62" style={{ width: knot, left: width / 2 - knot / 2, top: bag.y - knot * 0.53 }} aria-hidden>
          <path d="M44 52C24 44 4 22 12 13c8-7 24 8 32 24-5-17-4-33 5-34 10-1 9 18 5 33 8-15 24-27 32-20 8 8-10 30-32 36z" />
          <path className="tie" d="M36 53q14 7 28 0" />
        </svg>
      )}
      {job && (
        <div className="working" role="status">
          <b>{{ sending: "Sending the files", starting: "Starting", waiting: "Waiting for its turn", reading: "Reading files", measuring: "Measuring samples", packing: "Packing blocks" }[job.stage] ?? job.stage}</b>
          <progress value={job.done} max={job.total || 1} />
          <span>{job.done} of {job.total}</span>
        </div>
      )}
    </div>
  );
}

/** A soft sack that touches all four sides of its box. */
function sack({ x, y, w, h }: Box): string {
  const p = (a: number, b: number) => `${(x + a * w).toFixed(1)} ${(y + b * h).toFixed(1)}`;
  return `M${p(0.36, 0)}L${p(0.64, 0)}C${p(0.86, 0.04)} ${p(1, 0.3)} ${p(1, 0.6)}C${p(1, 0.9)} ${p(0.92, 1)} ${p(0.76, 1)}L${p(0.24, 1)}C${p(0.08, 1)} ${p(0, 0.9)} ${p(0, 0.6)}C${p(0, 0.3)} ${p(0.14, 0.04)} ${p(0.36, 0)}Z`;
}

function Summary({ result, id }: { result: Result; id: string }) {
  const { raw, packed, zip } = result;
  return (
    <section className="summary">
      <div>
        <h2>{bytes(raw)} became {bytes(packed)}</h2>
        <p>
          That is {percent(packed, raw)} of the original, in {seconds(result.seconds)}. An ordinary .zip would be {bytes(zip)}
          {zip > packed ? `, ${(zip / packed).toFixed(1)} times as large` : ""}.
          {result.repeated > 0 && ` ${bytes(result.repeated)} appeared more than once and was stored once.`}
          {result.spare > 0 && ` ${bytes(result.spare)} of it is spare pieces.`}
        </p>
      </div>
      <div className="actions">
        <a className="button" href={`/api/jobs/${id}/file`}>Download</a>
        <a className="button light" href="#open">Look inside</a>
      </div>
    </section>
  );
}

function Table({ files, result, chosen, choose }: {
  files: FileInfo[]; result: Result | null; chosen: string; choose: (n: string) => void;
}) {
  const rows = result?.files ?? files;
  const [all, setAll] = useState(false);
  const label = trim(rows.map((r) => r.name));
  const shown = all ? rows : rows.slice(0, 40);
  return (
    <section className="sheet">
      <table>
        <thead><tr><th>File</th><th>What it is</th><th className="n">Before</th>{result && <><th className="n">After</th><th>Packed with</th></>}</tr></thead>
        <tbody>
          {shown.map((f) => {
            const p = result?.files.find((x) => x.name === f.name);
            const open = !!p && chosen === f.name;
            const methods = p && result ? [...new Set(p.blocks.map((b) => result.blocks[b].method))] : [];
            return [
              <tr key={f.name} className={chosen === f.name ? "chosen" : ""}>
                <td><i style={{ background: colours(f.kind)[0] }} />
                  {p ? <button className="plain" aria-expanded={open} onClick={() => choose(open ? "" : f.name)}>{label(f.name)}</button> : label(f.name)}</td>
                <td>{f.kind || "Checked when packing"}</td>
                <td className="n">{bytes(f.size)}</td>
                {p && <><td className="n">{bytes(p.packed)}</td>
                  <td>{!p.blocks.length ? (f.size ? "Already stored" : "Empty file") : methods.join(", ")}{p.repeated > 0 && p.blocks.length > 0 && `, ${bytes(p.repeated)} already stored`}</td></>}
              </tr>,
              open && p.blocks.length > 0 && result && (
                <tr key={f.name + "+"} className="why"><td colSpan={5}><Why result={result} block={p.blocks[0]} many={p.blocks.length} /></td></tr>
              ),
            ];
          })}
        </tbody>
      </table>
      {rows.length > shown.length && <button className="plain" onClick={() => setAll(true)}>Show all {rows.length} files</button>}
    </section>
  );
}

function Why({ result, block, many }: { result: Result; block: number; many: number }) {
  const b = result.blocks[block];
  const max = Math.max(...b.trials.map((t) => t.size));
  const others = result.files.filter((f) => f.blocks.includes(block)).length - 1;
  return (
    <div>
      <p>
        {b.trials.length === 1 ? "The first bytes and the statistics show that this is already compressed. It is stored as it is." : <>
          Potli tried {b.trials.length - 1} ways on a small sample{many > 1 ? " of the first block" : ""} and picked <b>{b.method}</b>. The whole
          block came to {bytes(b.packed)}. Estimates run high, because a small sample has less to copy from.
          {others > 0 && ` ${others === 1 ? "One other file shares" : `${others} other files share`} this block.`}</>}
      </p>
      {b.trials.length > 1 && (
        <table className="trials">
          <thead><tr><th>Method</th><th>Expected size of the block</th><th className="n">Time to pack and unpack</th></tr></thead>
          <tbody>{b.trials.map((t) => (
            <tr key={t.method} className={t.method === b.method ? "picked" : ""}>
              <td>{t.method}</td><td><span className="bar" style={{ width: `${(60 * t.size) / max}%` }} /> {bytes(t.size)}</td><td className="n">{seconds(t.seconds)}</td>
            </tr>))}</tbody>
        </table>
      )}
    </div>
  );
}
