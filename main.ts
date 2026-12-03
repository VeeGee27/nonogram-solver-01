// Nonogram solver: one program answers a whole set of planted nonograms.
// Fresh implementation, standard library only (node:fs, node:path).
//
// Method: exact line solving by forward/backward DP, propagation to a fixed
// point, adaptive single-cell probing, then depth-first search whose branch
// cell and value order come from a placement-counting DP (the cell the clues
// most nearly decide, tried at its majority value first). Any grid that
// satisfies every clue scores, so the search stops at the first solution.
//
// Determinism: the work budget is counted in line solves, never the clock,
// and every loop runs in a fixed order, so two executions write the same
// bytes. A puzzle that exhausts its budget is answered with its best partial
// grid (unknown cells as '.'), which is a valid answer in the stated format.
//
// Usage (grader): node /bot/main.ts  (reads /input/<id>/puzzle.txt, writes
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
  fwd: Uint8Array; bwd: Uint8Array;
  emptyBefore: Int32Array; filledBefore: Int32Array;
  canEmpty: Uint8Array; fillMark: Int32Array;
  fwdC: Float64Array; bwdC: Float64Array; fillW: Float64Array;
  buf: Int8Array; out: Int8Array;
  colBuf: Int8Array; colOut: Int8Array;
}

function makeScratch(p: Puzzle): Scratch {
  let maxL = Math.max(p.width, p.height);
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
    buf: new Int8Array(maxL),
    out: new Int8Array(maxL),
    colBuf: new Int8Array(maxL),
    colOut: new Int8Array(maxL),
  };
}

/**
 * One line solved exactly: `line` (length L, cells 0/1/2) against `clue`.
 * Writes the cells every consistent placement agrees on into `out` and
 * returns true, or returns false when no placement fits (contradiction).
 * Scratch arrays are reused; only their first (k+1)*(L+1) entries are used.
 */
function solveLine(line: Int8Array, clue: Clue, out: Int8Array, s: Scratch): boolean {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1, W2 = L + 2;
  const { fwd, bwd, emptyBefore, filledBefore, canEmpty, fillMark } = s;
  // The scratch arrays are reused across calls: zero the regions this call
  // uses, including entries the DP loops never write (fwd[j][0] for j >= 1,
  // bwd[j][L] for j < k, and the prefix sums at index 0), or stale values
  // from a longer line leak in and make cells look possibly-empty.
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
  // Forward: fwd[j*(L+1)+i] = blocks 0..j-1 fit in [0, i).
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
  // Backward: bwd[j*(L+2)+i] = blocks j..k-1 fit in [i, L).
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
  // canEmpty[c]: some placement leaves c empty (j blocks before c, rest after).
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { canEmpty[c] = 0; continue; }
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { e = 1; break; }
    }
    canEmpty[c] = e;
  }
  // fillMark: difference array over the cells some valid block placement covers.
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
 * Placement counts for one line: for each cell, the fraction of consistent
 * placements that fill it (0..1), or -1 when no placement fits. Counting DP
 * with doubles; counts stay far below 2^53 in relative terms, so fractions
 * are accurate enough to order branch cells.
 */
function lineFractions(line: Int8Array, clue: Clue, frac: Float64Array, s: Scratch): boolean {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1, W2 = L + 2;
  const { fwdC, bwdC, emptyBefore, filledBefore, fillW } = s;
  // Same scratch-reuse rule as solveLine: zero what the loops never write.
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

/** Per-puzzle solver state. `work` counts line solves; the budget caps it. */
interface Solver {
  p: Puzzle; s: Scratch;
  work: number; budget: number; out: boolean;
  rowDirty: Uint8Array; colDirty: Uint8Array;
}

/**
 * Line solving to a fixed point on `grid` (changed in place). Lines listed in
 * `seedRow`/`seedCol` start dirty (a branch changed one cell); with no seed
 * every line starts dirty. Returns 'solved' | 'stuck' | 'contradiction' |
 * 'out' (budget exhausted).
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
  // No unknown cell left: verify every line (a full line was skipped above).
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClueOf(g.subarray(y * W, (y + 1) * W)), p.rows[y]!)) return 'contradiction';
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = g[y * W + x]!;
    if (!sameClue(lineClueOf(col), p.cols[x]!)) return 'contradiction';
  }
  return 'solved';
}

/**
 * Probing on `grid` (changed in place): each unknown cell tried filled and
 * empty; a value that contradicts is ruled out, the cells both trials agree
 * on are set, and it repeats until a full pass moves nothing (or too little,
 * or the budget runs out). Returns the propagate-style status.
 */
function probe(g: Int8Array, sv: Solver): string {
  const { p, s } = sv;
  const W = p.width, H = p.height;
  let r = propagate(g, sv);
  if (r !== 'stuck') return r;
  const frac = new Float64Array(Math.max(W, H));
  void frac;
  for (;;) {
    let unknown0 = 0;
    for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) unknown0++;
    if (unknown0 === 0) return propagate(g, sv);
    let moved = false;
    for (let cell = 0; cell < g.length; cell++) {
      if (g[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0, x = cell % W;
      // Trial FILLED.
      const ga = g.slice();
      ga[cell] = FILLED;
      const ra = propagate(ga, sv, y, x);
      if (sv.out) return 'out';
      if (ra === 'solved') { g.set(ga); return 'solved'; }
      // Trial EMPTY.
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
    // Adaptive stop: a pass that settles under 5% of what was unknown is poor
    // value on the big puzzles, where probing barely moves; save the work.
    let unknown1 = 0;
    for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) unknown1++;
    if (unknown0 - unknown1 < unknown0 * 0.05) return 'stuck';
  }
}

/**
 * The branch cell: the unknown cell the clues most nearly decide, by the
 * placement-counting fractions of its row and column. Only the most
 * constrained lines are weighed (unknown count within 5 of the minimum,
 * at most 12 lines): weighing every line at every node costs more than the
 * propagation it guides. Returns [cell, value] with value the majority
 * value of the line that decides it most. Each fraction computation counts
 * as one line solve of work, so the budget caps branching overhead too.
 */
function pickBranch(g: Int8Array, sv: Solver): [number, number] {
  const { p, s } = sv;
  const W = p.width, H = p.height;
  const frac = new Float64Array(Math.max(W, H));
  const rowU = new Int32Array(H), colU = new Int32Array(W);
  let minU = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) n++;
    rowU[y] = n;
    if (n > 0 && n < minU) minU = n;
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (g[y * W + x] === UNKNOWN) n++;
    colU[x] = n;
    if (n > 0 && n < minU) minU = n;
  }
  if (minU === Infinity) return [-1, FILLED];
  let bestCell = -1, bestDet = -1, bestVal = FILLED;
  let weighed = 0;
  const consider = (f: number, cell: number): void => {
    const det = Math.max(f, 1 - f);
    if (det > bestDet) {
      bestDet = det;
      bestCell = cell;
      bestVal = f >= 0.5 ? FILLED : EMPTY;
    }
  };
  // Rows, most constrained first (ties: lowest index, so the order is fixed).
  const rowOrder = [...Array(H).keys()]
    .filter((y) => rowU[y]! > 0 && rowU[y]! <= minU + 5)
    .sort((a, b) => rowU[a]! - rowU[b]! || a - b);
  for (const y of rowOrder) {
    if (weighed >= 12 || sv.work > sv.budget) break;
    for (let x = 0; x < W; x++) s.buf[x] = g[y * W + x]!;
    if (!lineFractions(s.buf.subarray(0, W), p.rows[y]!, frac.subarray(0, W), s)) continue;
    sv.work++;
    weighed++;
    for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) consider(frac[x]!, y * W + x);
  }
  // Columns, same rule.
  const colOrder = [...Array(W).keys()]
    .filter((x) => colU[x]! > 0 && colU[x]! <= minU + 5)
    .sort((a, b) => colU[a]! - colU[b]! || a - b);
  for (const x of colOrder) {
    if (weighed >= 12 || sv.work > sv.budget) break;
    for (let y = 0; y < H; y++) s.colBuf[y] = g[y * W + x]!;
    if (!lineFractions(s.colBuf.subarray(0, H), p.cols[x]!, frac.subarray(0, H), s)) continue;
    sv.work++;
    weighed++;
    for (let y = 0; y < H; y++) if (g[y * W + x] === UNKNOWN) consider(frac[y]!, y * W + x);
  }
  if (bestCell < 0) {
    // No fraction available: first unknown cell of the most constrained line.
    for (let y = 0; y < H; y++) {
      if (rowU[y] === minU) {
        for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) return [y * W + x, FILLED];
      }
    }
    for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) return [i, FILLED];
    return [-1, FILLED];
  }
  return [bestCell, bestVal];
}

/** Depth-first search on `grid` (changed in place on success). */
function dfs(g: Int8Array, sv: Solver, seedRow = -1, seedCol = -1, depth = 0): string {
  const r = propagate(g, sv, seedRow, seedCol);
  if (r !== 'stuck') return r;
  // Shallow nodes of small/medium puzzles get a work-capped probe: probing
  // is what cracks the medium tier (a complete root probe nearly solves
  // i005), but a probe pass on a 60x70 grid costs ~40k work and settles
  // ~1 cell, so the big tier never gets node probes. Tiers key on side
  // length (small <= 30, medium <= 50, large > 50), not area: a 49x50
  // medium puzzle has area 2450 and must not fall into the large tier.
  if (depth <= 2 && Math.max(sv.p.width, sv.p.height) <= 50) {
    const saved = sv.budget;
    sv.budget = Math.min(saved, sv.work + 20000);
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
    const rr = dfs(g2, sv, (cell / W) | 0, cell % W, depth + 1);
    if (rr === 'solved') { g.set(g2); return 'solved'; }
    if (rr === 'out') return 'out';
  }
  return 'contradiction';
}

/** Work budget for one puzzle, by size (line solves). Tiers key on the
 * longest side: small <= 30, medium <= 50, large > 50 (the competition's
 * tiers are side ranges, so a 49x50 medium puzzle must get the medium
 * budget even though its area exceeds 2000). */
function budgetFor(p: Puzzle): { probe: number; total: number } {
  const side = Math.max(p.width, p.height);
  if (side <= 30) return { probe: 5000, total: 150000 };
  // Medium: the root probe needs room to complete (~75k on i005) — that is
  // what nearly solves the puzzle, so the probe budget is raised to 100k.
  if (side <= 50) return { probe: 100000, total: 300000 };
  // Large: unsolvable by this method at any budget the 60s limit allows
  // (the kit's own probing search fails at 5M work), so cap it low and
  // spend the time budget on the winnable tiers instead.
  return { probe: 5000, total: 80000 };
}

/** Solve one puzzle; returns the grid (solved, or the best partial grid). */
function solvePuzzle(p: Puzzle): { grid: Int8Array; work: number; solved: boolean } {
  const n = p.width * p.height;
  const g = new Int8Array(n);
  const s = makeScratch(p);
  const b = budgetFor(p);
  const sv: Solver = {
    p, s, work: 0, budget: b.total, out: false,
    rowDirty: new Uint8Array(p.height), colDirty: new Uint8Array(p.width),
  };
  // Phase 1: line solving to a fixed point.
  let r = propagate(g, sv);
  if (process.env.NONO_DEBUG) {
    let unk = 0;
    for (const v of g) if (v === UNKNOWN) unk++;
    console.error(`  phase1 ${p.width}x${p.height}: ${r} work=${sv.work} unknown=${unk}`);
  }
  if (r === 'solved') return { grid: g, work: sv.work, solved: true };
  if (r !== 'stuck') return { grid: g, work: sv.work, solved: false };
  // Phase 2: probing, within its own work budget.
  const probeBudget = sv.work + b.probe;
  const savedBudget = sv.budget;
  sv.budget = Math.min(savedBudget, probeBudget);
  r = probe(g, sv);
  sv.budget = savedBudget;
  if (process.env.NONO_DEBUG) {
    let unk = 0;
    for (const v of g) if (v === UNKNOWN) unk++;
    console.error(`  phase2 ${p.width}x${p.height}: ${r} work=${sv.work} unknown=${unk}`);
  }
  if (r === 'solved') return { grid: g, work: sv.work, solved: true };
  if (sv.out) sv.out = false;
  if (r === 'contradiction') return { grid: g, work: sv.work, solved: false };
  // Phase 3: depth-first search with fraction-guided branching.
  r = dfs(g, sv);
  const solved = r === 'solved';
  if (process.env.NONO_DEBUG) {
    let unk = 0;
    for (const v of g) if (v === UNKNOWN) unk++;
    console.error(`solve ${p.width}x${p.height}: ${solved ? 'SOLVED' : 'unsolved'} work=${sv.work} unknown=${unk}`);
  }
  return { grid: g, work: sv.work, solved };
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
  const { grid } = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
