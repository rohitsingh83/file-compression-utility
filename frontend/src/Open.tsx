import { useEffect, useState } from "react";
import { archiveFile, bytes, call, download, hold, Listing, message, onArchive, percent, trim } from "./api";

export default function Open({ id }: { id: string }) {
  const [a, setA] = useState<Listing>();
  const [problem, setProblem] = useState("");
  const [note, setNote] = useState("");
  const [file, setFile] = useState("");
  const [busy, setBusy] = useState(false);

  async function act(job: Promise<Listing>, say: (l: Listing) => string = () => "") {
    setBusy(true);
    setProblem("");
    try {
      const l = await job;
      setA(l);
      setNote(say(l));
    } catch (e) {
      setProblem(message(e));
    }
    setBusy(false);
  }
  useEffect(() => { if (id) { setFile(""); act(onArchive(id, (now) => call<Listing>("archives/" + now))); } }, [id]);

  const upload = (f?: File) => {
    if (!f) return;
    const form = new FormData();
    form.append("file", f);
    setFile("");
    act(call<Listing>("open", form).then(async (l) => { await hold(l.id); return l; }));
  };
  async function save(name: string) {
    setProblem("");
    try {
      const r = await archiveFile(a!.id, `file?name=${encodeURIComponent(name)}`);
      await download(r, name.split("/").pop()!);
      setNote(`Unpacked ${name}. Only ${r.headers.get("X-Blocks-Read")} of ${r.headers.get("X-Blocks")} blocks had to be read.`);
    } catch (e) {
      setProblem(message(e));
    }
  }
  /** Damage and repair change the file, so the page takes a new copy. */
  const alter = (how: "damage" | "repair") => onArchive(a!.id, async (now) => {
    const l = await call<Listing>(`archives/${now}/${how}`, {});
    await hold(now);
    return l;
  });
  const picked = a?.files.find((f) => f.name === file);
  const label = trim(a?.files.map((f) => f.name) ?? []);
  const hurt = (blocks: number[]) => !!a && blocks.some((b) => a.damaged.includes(b));
  return (
    <>
      <section className="tools">
        <div className="sources">
          <label className="button light">Open a .potli file<input type="file" accept=".potli" onChange={(e) => { upload(e.target.files?.[0]); e.target.value = ""; }} /></label>
          {!a && <span>Or pack something first. It will show up here.</span>}
        </div>
      </section>
      {problem && <p className="problem" role="alert">{problem}</p>}
      {a && (
        <>
          <section className="summary">
            <div>
              <h2>{a.name}</h2>
              <p>{a.files.length} files, {bytes(a.raw)} packed into {bytes(a.size)} ({percent(a.size, a.raw)}).</p>
            </div>
            <div className="actions">
              {!a.damaged.length && <button className="button" onClick={() => archiveFile(a.id, "zip").then(download).catch((e) => setProblem(message(e)))}>Unpack everything</button>}
              {a.damaged.length > 0 && a.spare && <button className="button" disabled={busy} onClick={() => act(alter("repair"),
                (l) => l.fixed === l.pieces ? `Repaired ${l.fixed} pieces. Every checksum matches again.` : `Only ${l.fixed} of ${l.pieces} damaged pieces could be repaired.`)}>Repair</button>}
              {a.blocks.length > 0 && <button className="button light" disabled={busy} onClick={() => act(alter("damage"),
                (l) => `Overwrote ${bytes(l.bytes ?? 0)} with noise. ${l.damaged.length === 1 ? "One block is" : `${l.damaged.length} blocks are`} damaged.${l.spare ? "" : " There are no spare pieces here, so it cannot be repaired."}`)}>Damage it</button>}
            </div>
          </section>
          <section className="sheet">
            <h2>Blocks</h2>
            <p>Each block unpacks on its own. Widths show the packed size. Point at a file below to see where it lives.</p>
            <div className="strip" role="img" aria-label={`${a.blocks.length} blocks, ${a.damaged.length} damaged`}>
              {a.blocks.map((b, i) => (
                <span key={i} title={`Block ${i + 1}: ${b.method}, ${bytes(b.raw)} to ${bytes(b.packed)}`}
                  className={(a.damaged.includes(i) ? "damaged" : "") + (picked?.blocks.includes(i) ? " lit" : "")} style={{ flexGrow: b.packed }}>
                  <em>{b.method}</em>
                </span>
              ))}
            </div>
            <p className="note" role="status">{note}</p>
            <table>
              <thead><tr><th>File</th><th className="n">Size</th><th>State</th><th /></tr></thead>
              <tbody>{a.files.map((f) => (
                <tr key={f.name} onMouseEnter={() => setFile(f.name)} onFocus={() => setFile(f.name)} className={file === f.name ? "chosen" : ""}>
                  <td>{label(f.name)}</td><td className="n">{bytes(f.size)}</td><td>{hurt(f.blocks) ? "Damaged" : "Good"}</td>
                  <td className="n"><button className="plain" onClick={() => save(f.name)} aria-label={`Unpack ${f.name}`}>Unpack</button></td>
                </tr>))}</tbody>
            </table>
          </section>
        </>
      )}
    </>
  );
}
