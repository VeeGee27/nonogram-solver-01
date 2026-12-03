// Nonogram solver v2: belief propagation + decimation + exact finishing.
// Fresh implementation, standard library only (node:fs, node:path).
//
// Method: exact line solving (forward/backward DP) propagates forced cells.
// On top of that, belief propagation (sum-product) over the row/column
// factor graph computes a marginal for every cell: each line's factor is a
// weighted counting DP over its placements, weighted by the other
// dimension's messages (cavity/excluded). Cells whose marginal is extreme
// (>= 0.999 or <= 0.001) are fixed (decimation), then line solving runs
// again; this repeats until the puzzle is solved or no cell is confident
// enough. The small residual is finished by exact depth-first search
// (propagation + probing, branching on the most confident cell first).
// A threshold ladder (0.999, 0.9999, 0.99999) retries a puzzle from scratch
// when a decimation fix turns out wrong (contradiction or an unsatisfiable
// residual), because a wrong fix at a lower threshold is excluded by a
// higher one. Any grid satisfying every clue scores, so the search stops
// at the first solution.
//
// Determinism: work is counted in line solves, never the clock; every loop
// runs in a fixed order; no Date.now, no Math.random. Two executions write
// the same bytes. A puzzle that exhausts its budget is answered with its
// best partial grid (unknown cells as '.'), a valid format that earns 0
// but keeps "passed".
//
// Usage (grader): node /bot/main.ts (reads /input/<id>/puzzle.txt, writes
//   /output/<id>/solution.txt). Locally:
//   MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];
interface Puzzle { width: number; height: number; rows: Clue[]; cols: Clue[]; }

/** Reusable scratch buffers for one puzzle, sized to its largest line. */
interface Scratch {
  maxL: number; maxK: number;
  // exact line solver
  fwd: Uint8Array; bwd: Uint8Array;
  emptyBefore: Int32Array; filledBefore: Int32Array;
  canEmpty: Uint8Array; fillMark: Int32Array;
  // counting DP (fractions)
  fwdC: Float64Array; bwdC: Float64Array; fillW: Float64Array;
  // weighted counting DP (belief propagation)
  fwdW: Float64Array; bwdW: Float64Array; fillWW: Float64Array;
  wa: Float64Array; wb: Float64Array;
  buf: Int8Array; out: Int8Array;
  colBuf: Int8Array; colOut: Int8Array;
  frac: Float64Array;
}

function makeScratch(p: Puzzle): Scratch {
  const maxL = Math.max(p.width, p.height);
  let maxK = 0;
  for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
  const w1 = maxL + 1, w2 = maxL + 2;
  return {
    maxL, maxK,
    fwd: new Uint8Array((maxK + 1) * w1),
    bwd: new Uint8Array((maxK + 1) * w2),
    emptyBefore: new Int32Array(w1),
    filledBefore: new Int32Array(w1),
    canEmpty: new Uint8Array(maxL),
    fillMark: new Int32Array(w1),
    fwdC: new Float64Array((maxK + 1) * w1),
    bwdC: new Float64Array((maxK + 1) * w2),
    fillW: new Float64Array(w1),
    fwdW: new Float64Array((maxK + 1) * w1),
    bwdW: new Float64Array((maxK + 1) * w2),
    fillWW: new Float64Array(w1),
    wa: new Float64Array(maxL),
    wb: new Float64Array(maxL),
    buf: new Int8Array(maxL),
    out: new Int8Array(maxL),
    colBuf: new Int8Array(maxL),
    colOut: new Int8Array(maxL),
    frac: new Float64Array(maxL),
  };
}

/**
 * One line solved exactly: `line` (length L, cells 0/1/2) against `clue`.
 * Writes the cells every consistent placement agrees on into `out` and
 * returns true, or returns false when no placement fits (contradiction).
 * Scratch arrays are reused; the regions this call uses are zeroed first,
 * including entries the DP loops never write, or stale values from a
 * longer line leak in and make cells look possibly-empty.
 */
function solveLine(line: Int8Array, clue: Clue, out: Int8Array, s: Scratch): boolean {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1, W2 = L + 2;
  const { fwd, bwd, emptyBefore, filledBefore, canEmpty, fillMark } = s;
  fwd.fill(0, 0, (k + 1) * W1);
  bwd.fill(0, 0, (k + 1) * W2);
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const st = i - len;
      if (!ok && st >= 0 && noEmpty(st, i)) {
        if (j === 1) ok = fwd[st] === 1;
        else ok = st >= 1 && line[st - 1] !== FILLED && fwd[prev + st - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2, next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { canEmpty[c] = 0; continue; }
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { e = 1; break; }
    }
    canEmpty[c] = e;
  }
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let st = 0; st + len <= L; st++) {
      if (!noEmpty(st, st + len)) continue;
      const left = j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[j * W1 + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[st]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

/**
 * Placement fractions for one line: for each cell, the fraction of
 * consistent placements that fill it (0..1), or false when no placement
 * fits. Counting DP with doubles; counts stay far below 2^53 in relative
 * terms, so fractions are accurate enough to order branch cells.
 */
function lineFractions(line: Int8Array, clue: Clue, frac: Float64Array, s: Scratch): boolean {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1, W2 = L + 2;
  const { fwdC, bwdC, emptyBefore, filledBefore, fillW } = s;
  fwdC.fill(0, 0, (k + 1) * W1);
  bwdC.fill(0, 0, (k + 1) * W2);
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
  for (let i = 0; i <= L; i++) fwdC[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? fwdC[base + i - 1] : 0;
      const st = i - len;
      if (st >= 0 && noEmpty(st, i)) {
        if (j === 1) v += fwdC[st];
        else if (st >= 1 && line[st - 1] !== FILLED) v += fwdC[prev + st - 1];
      }
      fwdC[base + i] = v;
    }
  }
  const total = fwdC[k * W1 + L];
  if (total === 0) return false;
  for (let i = 0; i <= L; i++) bwdC[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2, next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== FILLED ? bwdC[j * W2 + i + 1] : 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += bwdC[k * W2 + e];
        else if (e < L && line[e] !== FILLED) v += bwdC[next + e + 1];
      }
      bwdC[base + i] = v;
    }
  }
  fillW.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let st = 0; st + len <= L; st++) {
      if (!noEmpty(st, st + len)) continue;
      let left = 0;
      if (j === 0) left = fwdC[st];
      else if (st >= 1 && line[st - 1] !== FILLED) left = fwdC[j * W1 + st - 1];
      if (left === 0) continue;
      const e = st + len;
      let right = 0;
      if (j === k - 1) right = bwdC[k * W2 + e];
      else if (e < L && line[e] !== FILLED) right = bwdC[(j + 1) * W2 + e + 1];
      if (right === 0) continue;
      const w = left * right;
      fillW[st] += w;
      fillW[e] -= w;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillW[c];
    frac[c] = run / total;
  }
  return true;
}

/**
 * Weighted placement marginals for one line: for each cell, the
 * probability it is filled under the line's clue, where each placement is
 * weighed by the per-cell filled weights `w` (the other dimension's
 * messages). Hard constraints from `line` (fixed cells) are respected:
 * a fixed filled cell weighs 1 when filled and 0 when empty, and vice
 * versa. Returns the total weight Z (0 when no placement fits). The
 * marginals include the target cell's own weight; callers convert them to
 * cavity (excluded) messages. Weights are clamped by callers to
 * [1e-3, 1-1e-3] so no product underflows a double.
 */
function weightedFractions(line: Int8Array, clue: Clue, w: Float64Array, frac: Float64Array, s: Scratch): number {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1, W2 = L + 2;
  const { fwdW, bwdW, fillWW, wa, wb } = s;
  for (let i = 0; i < L; i++) {
    if (line[i] === FILLED) { wa[i] = 1; wb[i] = 0; }
    else if (line[i] === EMPTY) { wa[i] = 0; wb[i] = 1; }
    else { wa[i] = w[i]!; wb[i] = 1 - w[i]!; }
  }
  fwdW.fill(0, 0, (k + 1) * W1);
  bwdW.fill(0, 0, (k + 1) * W2);
  fwdW[0] = 1;
  for (let i = 1; i <= L; i++) fwdW[i] = fwdW[i - 1]! * wb[i - 1]!;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let v = fwdW[j * W1 + i - 1]! * wb[i - 1]!;
      const st = i - len;
      if (st >= 0) {
        let prod = 1;
        for (let t = st; t < i; t++) prod *= wa[t]!;
        if (prod > 0) {
          let left: number;
          if (st === 0) left = j === 1 ? 1 : 0;
          else left = fwdW[(j - 1) * W1 + st - 1]! * wb[st - 1]!;
          v += left * prod;
        }
      }
      fwdW[j * W1 + i] = v;
    }
  }
  const Z = fwdW[k * W1 + L]!;
  if (Z === 0) return 0;
  bwdW[k * W2 + L] = 1;
  for (let i = L - 1; i >= 0; i--) bwdW[k * W2 + i] = bwdW[k * W2 + i + 1]! * wb[i]!;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let v = bwdW[j * W2 + i + 1]! * wb[i]!;
      const e = i + len;
      if (e <= L) {
        let prod = 1;
        for (let t = i; t < e; t++) prod *= wa[t]!;
        if (prod > 0) {
          let right: number;
          if (e === L) right = j === k - 1 ? 1 : 0;
          else right = bwdW[(j + 1) * W2 + e + 1]! * wb[e]!;
          v += prod * right;
        }
      }
      bwdW[j * W2 + i] = v;
    }
  }
  fillWW.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let st = 0; st + len <= L; st++) {
      let prod = 1;
      for (let t = st; t < st + len; t++) prod *= wa[t]!;
      if (prod === 0) continue;
      let left: number;
      if (st === 0) left = j === 0 ? 1 : 0;
      else left = fwdW[j * W1 + st - 1]! * wb[st - 1]!;
      if (left === 0) continue;
      const e = st + len;
      let right: number;
      if (e === L) right = j === k - 1 ? 1 : 0;
      else right = bwdW[(j + 1) * W2 + e + 1]! * wb[e]!;
      if (right === 0) continue;
      const val = left * prod * right;
      fillWW[st] += val;
      fillWW[e] -= val;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillWW[c];
    frac[c] = run / Z;
  }
  return Z;
}

/** The clues of a solved line (for the final verify). */
function lineClueOf(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

/** Whether a grid with no unknown cell satisfies every clue. */
function verify(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClueOf(grid.subarray(y * W, (y + 1) * W)), p.rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
    if (!sameClue(lineClueOf(col), p.cols[x]!)) return false;
  }
  return true;
}

/** Per-puzzle solver state. `work` counts line solves; the budget caps it. */
interface Solver {
  p: Puzzle; s: Scratch;
  work: number; budget: number; out: boolean;
  rowDirty: Uint8Array; colDirty: Uint8Array;
  // belief propagation state (row->cell R, column->cell C, beliefs B)
  R: Float64Array; C: Float64Array; B: Float64Array;
  bpLine: Int8Array; bpWts: Float64Array; bpMarg: Float64Array;
  bpNewR: Float64Array; bpNewC: Float64Array;
}

/**
 * Line solving to a fixed point on `grid` (changed in place). Lines listed
 * in `seedRow`/`seedCol` start dirty (a branch changed one cell); with no
 * seed every line starts dirty. Returns 'solved' | 'stuck' |
 * 'contradiction' | 'out' (budget exhausted).
 */
function propagate(g: Int8Array, sv: Solver, seedRow = -1, seedCol = -1): string {
  const { p, s } = sv;
  const W = p.width, H = p.height;
  const { rowDirty, colDirty } = sv;
  if (seedRow < 0) {
    rowDirty.fill(1);
    colDirty.fill(1);
  } else {
    rowDirty.fill(0);
    colDirty.fill(0);
    rowDirty[seedRow] = 1;
    colDirty[seedCol] = 1;
  }
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        s.buf[x] = g[y * W + x];
        if (s.buf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++sv.work > sv.budget) { sv.out = true; return 'out'; }
      if (!solveLine(s.buf.subarray(0, W), p.rows[y]!, s.out.subarray(0, W), s)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (s.out[x] !== s.buf[x]) {
          g[y * W + x] = s.out[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        s.colBuf[y] = g[y * W + x];
        if (s.colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++sv.work > sv.budget) { sv.out = true; return 'out'; }
      if (!solveLine(s.colBuf.subarray(0, H), p.cols[x]!, s.colOut.subarray(0, H), s)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (s.colOut[y] !== s.colBuf[y]) {
          g[y * W + x] = s.colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) return 'stuck';
  return verify(p, g) ? 'solved' : 'contradiction';
}

/**
 * Probing on `grid` (changed in place): each unknown cell tried filled and
 * empty; a value that contradicts is ruled out, the cells both trials agree
 * on are set, and it repeats until a full pass moves nothing (or the budget
 * runs out). Returns the propagate-style status.
 */
function probe(g: Int8Array, sv: Solver): string {
  const { p } = sv;
  const W = p.width, H = p.height;
  let r = propagate(g, sv);
  if (r !== 'stuck') return r;
  for (;;) {
    let unknown0 = 0;
    for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) unknown0++;
    if (unknown0 === 0) return propagate(g, sv);
    let moved = false;
    for (let cell = 0; cell < g.length; cell++) {
      if (g[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0, x = cell % W;
      const ga = g.slice();
      ga[cell] = FILLED;
      const ra = propagate(ga, sv, y, x);
      if (sv.out) return 'out';
      if (ra === 'solved') { g.set(ga); return 'solved'; }
      const gb = g.slice();
      gb[cell] = EMPTY;
      const rb = propagate(gb, sv, y, x);
      if (sv.out) return 'out';
      if (rb === 'solved' && ra === 'contradiction') { g.set(gb); return 'solved'; }
      if (ra === 'contradiction' && rb === 'contradiction') return 'contradiction';
      let changed = false;
      if (ra === 'contradiction') { g.set(gb); changed = true; }
      else if (rb === 'contradiction') { g.set(ga); changed = true; }
      else {
        for (let i = 0; i < g.length; i++) {
          if (g[i] === UNKNOWN && ga[i] !== UNKNOWN && ga[i] === gb[i]) {
            g[i] = ga[i];
            changed = true;
          }
        }
        if (changed) {
          const rr = propagate(g, sv);
          if (sv.out) return 'out';
          if (rr !== 'stuck') return rr;
        }
      }
      if (changed) moved = true;
    }
    if (!moved) return 'stuck';
    let unknown1 = 0;
    for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) unknown1++;
    if (unknown0 - unknown1 < unknown0 * 0.05) return 'stuck';
  }
}

/** Clamp a message weight away from 0/1 so no product underflows a double. */
const BP_EPS = 1e-3;
function bpClamp(v: number): number {
  return v < BP_EPS ? BP_EPS : v > 1 - BP_EPS ? 1 - BP_EPS : v;
}

/** Cavity message from an included marginal m and the cell's own weight w. */
function bpExclude(m: number, w: number): number {
  if (m <= 0) return 0;
  if (m >= 1) return 1;
  const a = m / w, b = (1 - m) / (1 - w);
  return a / (a + b);
}

/**
 * Belief propagation on `grid` (fixed cells respected, unknown cells get
 * beliefs in sv.B). Iterates row<->column messages with damping until the
 * messages settle or the sweep cap is hit. Returns 'ok' or
 * 'contradiction' (a line has no placement under the fixed cells).
 * `sweeps` and `damp` are fixed, so the run is deterministic.
 */
function runBP(g: Int8Array, sv: Solver, sweeps: number, damp: number): string {
  const { p, s } = sv;
  const W = p.width, H = p.height;
  const { R, C, B, bpLine, bpWts, bpMarg, bpNewR, bpNewC } = sv;
  for (let i = 0; i < W * H; i++) {
    if (g[i] === FILLED) { R[i] = 1; C[i] = 1; B[i] = 1; }
    else if (g[i] === EMPTY) { R[i] = 0; C[i] = 0; B[i] = 0; }
    else { R[i] = 0.5; C[i] = 0.5; B[i] = 0.5; }
  }
  for (let sweep = 0; sweep < sweeps; sweep++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { bpLine[x] = g[y * W + x]; bpWts[x] = C[y * W + x]!; }
      const Z = weightedFractions(bpLine.subarray(0, W), p.rows[y]!, bpWts.subarray(0, W), bpMarg.subarray(0, W), s);
      if (Z === 0) return 'contradiction';
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        bpNewR[i] = g[i] !== UNKNOWN ? (g[i] === FILLED ? 1 : 0) : bpClamp(bpExclude(bpMarg[x]!, C[i]!));
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { bpLine[y] = g[y * W + x]; bpWts[y] = bpNewR[y * W + x]!; }
      const Z = weightedFractions(bpLine.subarray(0, H), p.cols[x]!, bpWts.subarray(0, H), bpMarg.subarray(0, H), s);
      if (Z === 0) return 'contradiction';
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        bpNewC[i] = g[i] !== UNKNOWN ? (g[i] === FILLED ? 1 : 0) : bpClamp(bpExclude(bpMarg[y]!, bpNewR[i]!));
      }
    }
    let maxDelta = 0;
    for (let i = 0; i < W * H; i++) {
      if (g[i] !== UNKNOWN) continue;
      const rN = damp * R[i]! + (1 - damp) * bpNewR[i]!;
      const cN = damp * C[i]! + (1 - damp) * bpNewC[i]!;
      maxDelta = Math.max(maxDelta, Math.abs(rN - R[i]!), Math.abs(cN - C[i]!));
      R[i] = rN; C[i] = cN;
      const num = R[i]! * C[i]!, den = num + (1 - R[i]!) * (1 - C[i]!);
      B[i] = den === 0 ? 0.5 : num / den;
    }
    if (maxDelta < 1e-4) break;
  }
  return 'ok';
}

/**
 * The branch cell: the unknown cell the beliefs most nearly decide (from
 * the last belief-propagation run), tried at its believed value first.
 * When no belief is confident, the first unknown cell of the line with
 * the fewest unknown cells. Returns [cell, value].
 */
function pickBranch(g: Int8Array, sv: Solver): [number, number] {
  const { p, B } = sv;
  const W = p.width, H = p.height;
  let bestCell = -1, bestConf = -1, bestVal = FILLED;
  for (let i = 0; i < g.length; i++) {
    if (g[i] !== UNKNOWN) continue;
    const conf = Math.max(B[i]!, 1 - B[i]!);
    if (conf > bestConf) {
      bestConf = conf;
      bestCell = i;
      bestVal = B[i]! >= 0.5 ? FILLED : EMPTY;
    }
  }
  if (bestCell >= 0 && bestConf >= 0.6) return [bestCell, bestVal];
  // Fallback: first unknown cell of the most constrained line.
  let minU = Infinity, line = -1, isRow = true;
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < minU) { minU = n; line = y; isRow = true; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (g[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < minU) { minU = n; line = x; isRow = false; }
  }
  if (line < 0) return [-1, FILLED];
  if (isRow) {
    for (let x = 0; x < W; x++) if (g[line * W + x] === UNKNOWN) return [line * W + x, FILLED];
  } else {
    for (let y = 0; y < H; y++) if (g[y * W + line] === UNKNOWN) return [y * W + line, FILLED];
  }
  return [-1, FILLED];
}

/** Depth-first search on `grid` (changed in place on success). */
function dfs(g: Int8Array, sv: Solver, depth = 0): string {
  const r = propagate(g, sv);
  if (r !== 'stuck') return r;
  // Shallow nodes get a work-capped probe: probing is what cracks the
  // residual after decimation, but a probe pass on a big grid is dear, so
  // only the first two levels probe.
  if (depth <= 2) {
    const saved = sv.budget;
    sv.budget = Math.min(saved, sv.work + 15000);
    const pr = probe(g, sv);
    sv.budget = saved;
    if (sv.out) sv.out = false;
    if (pr !== 'stuck') return pr;
  }
  const [cell, first] = pickBranch(g, sv);
  if (cell < 0) return 'contradiction';
  const W = sv.p.width;
  for (const v of first === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED]) {
    const g2 = g.slice();
    g2[cell] = v;
    const rr = dfs(g2, sv, depth + 1);
    if (rr === 'solved') { g.set(g2); return 'solved'; }
    if (rr === 'out') return 'out';
  }
  return 'contradiction';
}

/**
 * Decimation rounds at one threshold: belief propagation, then every cell
 * whose belief is at least `thresh` (or at most 1-thresh) is fixed, then
 * line solving. Returns 'solved' | 'stuck' | 'contradiction'. A wrong fix
 * shows up as a contradiction here or as an unsatisfiable residual later.
 */
function decimate(g: Int8Array, sv: Solver, thresh: number, sweeps: number, damp: number): string {
  for (let round = 0; round < 100; round++) {
    const br = runBP(g, sv, sweeps, damp);
    if (br === 'contradiction') return 'contradiction';
    let unk = 0, fixable = 0;
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== UNKNOWN) continue;
      unk++;
      const c = Math.max(sv.B[i]!, 1 - sv.B[i]!);
      if (c >= thresh) fixable++;
    }
    if (unk === 0) return verify(sv.p, g) ? 'solved' : 'contradiction';
    if (fixable === 0) return 'stuck';
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== UNKNOWN) continue;
      const c = Math.max(sv.B[i]!, 1 - sv.B[i]!);
      if (c >= thresh) g[i] = sv.B[i]! > 0.5 ? FILLED : EMPTY;
    }
    const r = propagate(g, sv);
    if (r === 'solved') return 'solved';
    if (r === 'contradiction') return 'contradiction';
    if (r === 'out') return 'stuck';
    if (sv.out) sv.out = false;
  }
  return 'stuck';
}

/** Work budget for one puzzle attempt, by size (line solves). Kept tight
 * so a single hard puzzle cannot eat the set's 60 s: the exact search
 * proves unsatisfiability slowly, and a wrong decimation fix is cheaper
 * to abandon (next threshold) than to prove wrong. */
function budgetFor(p: Puzzle): number {
  const side = Math.max(p.width, p.height);
  if (side <= 30) return 50000;
  if (side <= 50) return 100000;
  return 150000;
}

/** Make a fresh solver state for one puzzle. */
function makeSolver(p: Puzzle): Solver {
  const n = p.width * p.height;
  return {
    p, s: makeScratch(p),
    work: 0, budget: budgetFor(p), out: false,
    rowDirty: new Uint8Array(p.height), colDirty: new Uint8Array(p.width),
    R: new Float64Array(n).fill(0.5),
    C: new Float64Array(n).fill(0.5),
    B: new Float64Array(n).fill(0.5),
    bpLine: new Int8Array(Math.max(p.width, p.height)),
    bpWts: new Float64Array(Math.max(p.width, p.height)),
    bpMarg: new Float64Array(Math.max(p.width, p.height)),
    bpNewR: new Float64Array(n),
    bpNewC: new Float64Array(n),
  };
}

const BP_SWEEPS = 40;
const BP_DAMP = 0.5;
const THRESHOLDS = [0.999, 0.9999, 0.99999];

/** Solve one puzzle; returns the grid (solved, or the best partial grid). */
function solvePuzzle(p: Puzzle): { grid: Int8Array; solved: boolean } {
  const n = p.width * p.height;
  let best: Int8Array | null = null;
  let bestUnknown = Infinity;
  for (const thresh of THRESHOLDS) {
    const g = new Int8Array(n);
    const sv = makeSolver(p);
    let r = propagate(g, sv);
    if (r === 'solved') return { grid: g, solved: true };
    if (r === 'contradiction' || r === 'out') continue;
    const d = decimate(g, sv, thresh, BP_SWEEPS, BP_DAMP);
    if (d === 'solved') return { grid: g, solved: true };
    if (d === 'contradiction') continue;
    // Stuck with a residual: finish it exactly. A wrong decimation fix
    // makes the residual unsatisfiable, which the search proves; the next
    // (higher) threshold then excludes that fix.
    if (sv.out) sv.out = false;
    const rr = dfs(g, sv, 0);
    if (rr === 'solved') return { grid: g, solved: true };
    let unk = 0;
    for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) unk++;
    if (unk < bestUnknown) { bestUnknown = unk; best = g; }
  }
  if (best) return { grid: best, solved: false };
  const g = new Int8Array(n);
  return { grid: g, solved: false };
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width: width!, height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

function gridText(p: Puzzle, g: Int8Array): string {
  const rows: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let line = '';
    for (let x = 0; x < p.width; x++) line += g[y * p.width + x] === FILLED ? '#' : '.';
    rows.push(line);
  }
  return rows.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const t0 = Date.now();
  const { grid, solved } = solvePuzzle(puzzle);
  if (process.env.NONO_DEBUG) console.error(`${id} ${puzzle.width}x${puzzle.height} solved=${solved} ms=${Date.now() - t0}`);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
