export type TuningRange = { min: number; max: number; points: number };

export type TuningParamSpec = {
  key: string;
  label: string;
  kind: "int" | "float";
  default: TuningRange;
};

export type TuningGridState = {
  params: TuningParamSpec[];
  ranges: Record<string, TuningRange>;
  search_grid: Record<string, (number | string)[]>;
};

export function sampleRange(
  min: number,
  max: number,
  points: number,
  kind: "int" | "float",
): number[] {
  const n = Math.max(1, Math.floor(points));
  const lo = Math.min(min, max);
  const hi = Math.max(min, max);
  if (n === 1) return [kind === "int" ? Math.round(lo) : lo];
  const out: number[] = [];
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1);
    const v = lo + (hi - lo) * t;
    out.push(kind === "int" ? Math.round(v) : Math.round(v * 1e6) / 1e6);
  }
  if (kind === "int") return [...new Set(out)];
  return out;
}

export function rangesToSearchGrid(
  params: TuningParamSpec[],
  ranges: Record<string, TuningRange>,
): Record<string, number[]> {
  const grid: Record<string, number[]> = {};
  for (const spec of params) {
    const row = ranges[spec.key];
    if (!row) continue;
    grid[spec.key] = sampleRange(row.min, row.max, row.points, spec.kind);
  }
  return grid;
}
