/* Turns a file's real bytes into a woven patch, and lays patches out as a quilt. */
import { Texture } from "./api";

type Colours = [string, string, string]; // ground, thread, highlight
const CLOTH: Record<string, Colours> = {
  table: ["#00695c", "#4db6a5", "#ffe08a"],
  text: ["#283593", "#7f8bd6", "#ffd1e3"],
  log: ["#6a1b4d", "#c66a9a", "#ffd27a"],
  "source code": ["#4a2c82", "#a68be0", "#ffd27a"],
  JSON: ["#2e6b1f", "#8cc27a", "#fff0b3"],
  "WAV sound": ["#c43e00", "#ff9a5c", "#fff0cf"],
  "BMP picture": ["#b0124f", "#f27aa8", "#fff0cf"],
  markup: ["#00566b", "#5fb3c7", "#ffe08a"],
  packed: ["#5b4636", "#a58d78", "#e8d9c5"],
  other: ["#37474f", "#90a4ae", "#fff0cf"],
};
const PACKED = /picture|sound|video|file|random|Potli/;
export const colours = (kind: string): Colours =>
  CLOTH[kind] ?? (PACKED.test(kind) ? CLOTH.packed : CLOTH.other);

const cache = new Map<string, string>();
const rgb = (hex: string) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

/** One stitch per byte. Its colour depends on the byte, so real patterns in the data show. */
export function weave(texture: Texture, kind: string): string {
  const key = kind + texture.row + texture.bytes;
  const known = cache.get(key);
  if (known) return known;
  const raw = atob(texture.bytes);
  const row = texture.row, rows = Math.max(1, Math.min(64, Math.floor(raw.length / row) || 1));
  const canvas = document.createElement("canvas");
  canvas.width = row;
  canvas.height = rows;
  const g = canvas.getContext("2d")!;
  const image = g.createImageData(row, rows);
  const [ground, thread, light] = colours(kind).map(rgb);
  for (let i = 0; i < row * rows; i++) {
    const b = i < raw.length ? raw.charCodeAt(i) : 0;
    let c: number[];
    if (b === 32 || b === 0) c = ground;
    else if (b === 10 || b === 44 || b === 34) c = light;
    else {
      const t = 0.15 + 0.75 * (((b * 37) & 255) / 255);
      c = ground.map((v, k) => v + (thread[k] - v) * t);
    }
    image.data.set([...c, 255], i * 4);
  }
  g.putImageData(image, 0, 0);
  const url = canvas.toDataURL();
  if (cache.size > 400) cache.clear();
  cache.set(key, url);
  return url;
}

export type Box = { x: number; y: number; w: number; h: number };

/** Squarified treemap: areas in proportion to the values, shapes close to squares. */
export function quilt(values: number[], area: Box): Box[] {
  const order = values.map((v, i) => [Math.max(v, 0), i] as const).filter(([v]) => v > 0).sort((a, b) => b[0] - a[0]);
  const out: Box[] = values.map(() => ({ x: area.x + area.w / 2, y: area.y + area.h / 2, w: 0, h: 0 }));
  const total = order.reduce((s, [v]) => s + v, 0);
  if (!total) return out;
  const scale = (area.w * area.h) / total;
  let { x, y, w, h } = area;
  let k = 0;
  const worst = (sum: number, big: number, small: number, side: number) =>
    Math.max((side * side * big) / (sum * sum), (sum * sum) / (side * side * small));
  while (k < order.length) {
    const side = Math.min(w, h);
    let sum = order[k][0] * scale, end = k + 1;
    const big = sum;
    while (end < order.length) {
      const next = order[end][0] * scale;
      if (worst(sum + next, big, next, side) > worst(sum, big, order[end - 1][0] * scale, side)) break;
      sum += next;
      end++;
    }
    const depth = sum / side;
    let at = 0;
    for (; k < end; k++) {
      const length = (order[k][0] * scale) / depth;
      out[order[k][1]] = w >= h ? { x, y: y + at, w: depth, h: length } : { x: x + at, y, w: length, h: depth };
      at += length;
    }
    if (w >= h) { x += depth; w -= depth; } else { y += depth; h -= depth; }
  }
  return out;
}
