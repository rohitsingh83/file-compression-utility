import { useEffect, useState } from "react";
import { call, Info, message } from "./api";
import Compare from "./Compare";
import Lab from "./Lab";
import Open from "./Open";
import Pack from "./Pack";
import XrayPage from "./Xray";

const TABS = { pack: "Pack", open: "Open", xray: "X-ray", lab: "Lab", compare: "Compare" };
type Tab = keyof typeof TABS;
const fromHash = (): Tab => (location.hash.slice(1) in TABS ? (location.hash.slice(1) as Tab) : "pack");

export default function App() {
  const [tab, setTab] = useState<Tab>(fromHash);
  const [info, setInfo] = useState<Info>();
  const [problem, setProblem] = useState("");
  const [archive, setArchive] = useState("");
  const load = () => call<Info>("info").then((i) => { setInfo(i); setProblem(""); }, (e) => setProblem(message(e)));
  useEffect(() => {
    load();
    const f = () => setTab(fromHash());
    addEventListener("hashchange", f);
    return () => removeEventListener("hashchange", f);
  }, []);
  return (
    <>
      <header className="top">
        <h1>Potli <span lang="hi">पोटली</span></h1>
        <nav aria-label="Pages">
          {Object.entries(TABS).map(([k, name]) => (
            <a key={k} href={"#" + k} aria-current={tab === k ? "page" : undefined}>{name}</a>
          ))}
        </nav>
      </header>
      <main>
        {problem && <p className="problem" role="alert">{problem} <button className="plain" onClick={load}>Try again</button></p>}
        {/* Pack and Open stay mounted, so a result is still there after a look at another page. */}
        <div hidden={tab !== "pack"}>{info && <Pack info={info} finished={setArchive} />}</div>
        <div hidden={tab !== "open"}><Open id={archive} /></div>
        {tab === "xray" && <XrayPage />}
        {tab === "lab" && <Lab />}
        {tab === "compare" && <Compare />}
      </main>
    </>
  );
}
