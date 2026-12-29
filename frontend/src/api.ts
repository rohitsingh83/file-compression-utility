export type Texture = { bytes: string; row: number };
export type FileInfo = { name: string; size: number; kind: string; entropy?: number; texture: Texture };
export type Info = {
  samples: FileInfo[]; max_upload: number; cores: number;
  methods: { name: string; pack: number; unpack: number }[];
};
export type Trial = { method: string; size: number; seconds: number };
export type Block = { raw: number; packed: number; kind: string; method: string; codec: string; trials: Trial[] };
export type PackedFile = FileInfo & { packed: number; blocks: number[]; repeated: number };
export type Result = {
  raw: number; packed: number; seconds: number; zip: number; repeated: number; spare: number; rounds: number;
  files: PackedFile[]; blocks: Block[];
};
export type Progress = { stage: string; done: number; total: number; error: string; result: Result | null };
export type Listing = {
  id: string; name: string; size: number; raw: number; damaged: number[]; spare: boolean;
  files: { name: string; size: number; blocks: number[] }[];
  blocks: { raw: number; packed: number; method: string }[];
  bytes?: number; pieces?: number; fixed?: number;
};
export type Xray = { costs: number[]; copies: [number, number, number][]; bytes: number; bits: number; entropy: number };
export type Steps = {
  bytes: number[];
  huffman: {
    leaves: { id: number; count: number; code: string }[]; joins: [number, number, number][];
    weight: Record<string, number>; root: number; bits: number;
  };
  lz: { at: number; length: number; offset: number }[];
  bwt: { order: number[]; last: number[]; row: number; ranks: number[] };
};
export type Benchmark = {
  cores: number; raw: number;
  methods: { name: string; own: boolean; size: number; pack: number; unpack: number }[];
  files: Record<string, Record<string, number>>;
  folders: { name: string; size: number; seconds: number }[];
  messages: { raw: number; alone: number; gzip: number; dictionary: number };
};

export async function call<T>(path: string, body?: unknown, method = body ? "POST" : "GET"): Promise<T> {
  const form = body instanceof FormData;
  let r: Response;
  try {
    r = await fetch("/api/" + path, {
      method, body: form ? body : body === undefined ? undefined : JSON.stringify(body),
      headers: body === undefined || form ? undefined : { "Content-Type": "application/json" },
    });
  } catch {
    throw new Error("Cannot reach the server. Check that it is running.");
  }
  if (!r.ok) {
    const detail = await r.json().then((j) => j.detail, () => null);
    throw new Error(typeof detail === "string" ? detail : `The server answered with error ${r.status}.`);
  }
  return r.json();
}

export const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

export function bytes(n: number): string {
  if (n < 1000) return `${Math.round(n)} B`;
  if (n < 1e6) return `${n < 1e4 ? (n / 1e3).toFixed(1) : Math.round(n / 1e3)} KB`;
  return `${(n / 1e6).toFixed(n < 1e8 ? 2 : 0)} MB`;
}
export const percent = (part: number, whole: number) =>
  whole ? `${((100 * part) / whole).toFixed(part / whole < 0.1 ? 1 : 0)}%` : "0%";
export function seconds(s: number): string {
  return s < 0.01 ? "under 0.01 s" : s < 1 ? `${s.toFixed(2)} s` : s < 90 ? `${s.toFixed(1)} s` : `${Math.round(s / 60)} min`;
}

/** Leaves out the top folder when every file is inside it. */
export function trim(names: string[]): (name: string) => string {
  const top = names[0]?.includes("/") ? names[0].slice(0, names[0].indexOf("/") + 1) : "";
  return top && names.every((n) => n.startsWith(top)) ? (n) => n.slice(top.length) : (n) => n;
}

export function encode64(data: Uint8Array): string {
  let s = "";
  for (const b of data) s += String.fromCharCode(b);
  return btoa(s);
}
