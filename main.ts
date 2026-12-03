// Nonogram solver, two phases. Phase 1: exact line DP (forward/backward placement
// counting) propagated to a fixed point, which settles the small puzzles almost
// outright. Phase 2: a row-by-row depth-first search. Each row's placements are
// enumerated cell by cell against a per-line finite automaton (blocks placed /
// open run) with a backward feasibility table, so every cell assignment is
// checked in O(1) against the rest of its row and its column; every completed
// row is then run through the phase-1 line DP again, which forces cells in the
// rows below and kills doomed placements early. Deterministic by construction:
// no clock, no randomness, no environment reads beyond the input/output
// directory variables the harness sets. Work is budgeted in counted steps (a
// pure function of the puzzle), never by time, so two executions of the same
// set write byte-identical outputs.
//
// Input:  <input>/<id>/puzzle.txt  "<width> <height>", then height row clues,
//         then width column clues, one clue a line, block lengths
//         space-separated, "0" for an empty line.
// Output: <output>/<id>/solution.txt, one row a line of '#' (filled) and '.'
//         (empty).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;
const CAP = 1e15; // placement counts are capped; only zero/non-zero and rough ratios matter

function mulCap(a, b) {
  if (a === 0 || b === 0) return 0;
  const v = a * b;
  return v >= CAP ? CAP : v;
}
function addCap(a, b) {
  const v = a + b;
  return v >= CAP ? CAP : v;
}

class BudgetError extends Error {}

// ---------------------------------------------------------------------------
// One line: cells (Int8Array of UNKNOWN/EMPTY/FILLED), clue = block lengths.
// Forward/backward DP over placements. Returns null when no placement fits
// the known cells (contradiction); otherwise { total, fillWays, emptyWays }
// where fillWays[p] / emptyWays[p] count (capped) the placements with cell p
// filled / empty. A cell with fillWays 0 is forced empty, with emptyWays 0
// forced filled. All scratch space is shared and reused across calls.
// ---------------------------------------------------------------------------
const MAXN = 70;
const MAXK = 36;
const lineScratch = {
  F: new Float64Array((MAXN + 1) * (MAXK + 1)),
  B: new Float64Array((MAXN + 1) * (MAXK + 1)),
  noFill: new Int32Array(MAXN + 1),
  noEmpty: new Int32Array(MAXN + 1),
  fillWays: new Float64Array(MAXN),
  emptyWays: new Float64Array(MAXN),
  diff: new Float64Array(MAXN + 1),
};

function solveLine(cells, clue) {
  const n = cells.length;
  const k = clue.length;
  const { F, B, noFill, noEmpty, fillWays, emptyWays, diff } = lineScratch;
  const W = k + 1;

  noFill[0] = 0;
  noEmpty[0] = 0;
  for (let i = 0; i < n; i++) {
    noFill[i + 1] = noFill[i] + (cells[i] === EMPTY ? 1 : 0);
    noEmpty[i + 1] = noEmpty[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const canFillAt = (s, e) => noFill[e] - noFill[s] === 0; // all of [s, e) may be filled
  const canEmptyAt = (p) => cells[p] !== FILLED;

  // F[i][j]: ways to tile prefix [0, i) with blocks [0, j).
  // B[i][j]: ways to tile suffix [i, n) with blocks [j, k).
  F[0] = 1;
  for (let j = 1; j <= k; j++) F[j] = 0;
  for (let i = 1; i <= n; i++) {
    const base = i * W;
    const prev = (i - 1) * W;
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (canEmptyAt(i - 1)) v = addCap(v, F[prev + j]);
      if (j > 0) {
        const L = clue[j - 1];
        const s = i - L;
        if (s >= 0 && canFillAt(s, i)) {
          if (s === 0) v = addCap(v, F[j - 1]);
          else if (canEmptyAt(s - 1)) v = addCap(v, F[(s - 1) * W + (j - 1)]);
        }
      }
      F[base + j] = v;
    }
  }
  B[n * W + k] = 1;
  for (let j = 0; j < k; j++) B[n * W + j] = 0;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * W;
    const next = (i + 1) * W;
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (canEmptyAt(i)) v = addCap(v, B[next + j]);
      if (j < k) {
        const L = clue[j];
        const e = i + L;
        if (e <= n && canFillAt(i, e)) {
          if (e === n) v = addCap(v, B[n * W + (j + 1)]);
          else if (canEmptyAt(e)) v = addCap(v, B[(e + 1) * W + (j + 1)]);
        }
      }
      B[base + j] = v;
    }
  }

  const total = F[n * W + k];
  if (total === 0) return null;

  // Placements with cell p empty: split the line at p.
  for (let p = 0; p < n; p++) {
    if (!canEmptyAt(p)) {
      emptyWays[p] = 0;
      continue;
    }
    let v = 0;
    const base = p * W;
    const next = (p + 1) * W;
    for (let j = 0; j <= k; j++) v = addCap(v, mulCap(F[base + j], B[next + j]));
    emptyWays[p] = v;
  }
  // Placements with cell p filled: sum over block placements covering p (diff array).
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    for (let s = 0; s + L <= n; s++) {
      if (!canFillAt(s, s + L)) continue;
      // Left: prefix [0, s) tiled by blocks [0, j), with cell s-1 empty (or s == 0).
      let left;
      if (s === 0) left = j === 0 ? 1 : 0;
      else left = canEmptyAt(s - 1) ? F[(s - 1) * W + j] : 0;
      if (left === 0) continue;
      // Right: suffix after the block and its separator cell, blocks [j+1, k).
      const e = s + L;
      let right;
      if (e === n) right = B[n * W + (j + 1)];
      else right = canEmptyAt(e) ? B[(e + 1) * W + (j + 1)] : 0;
      const ways = mulCap(left, right);
      if (ways === 0) continue;
      diff[s] = addCap(diff[s], ways);
      diff[e] -= ways;
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    fillWays[p] = run >= CAP ? CAP : run;
  }
  return { total, fillWays, emptyWays };
}

// ---------------------------------------------------------------------------
// Puzzle state and line-DP propagation. Lines are indexed 0..height-1 (rows)
// then height..height+width-1 (columns). propagate() runs the line DP to a
// fixed point starting from a seed set of lines (all of them by default),
// setting every forced cell. Returns 'solved' | 'stuck' | 'contradiction'.
// Throws BudgetError when the counted-work cap is spent.
// ---------------------------------------------------------------------------
function makeState(width, height, rowClues, colClues, workCap) {
  return {
    width,
    height,
    rowClues,
    colClues,
    work: 0,
    workCap,
    nodes: 0,
    nodeCap: 200000 + 150 * width * height,
  };
}

function propagate(st, grid, seedLines) {
  const { width, height } = st;
  const nLines = height + width;
  const maxN = Math.max(width, height);
  const scratch = new Int8Array(maxN);
  const inQueue = new Uint8Array(nLines);
  const queue = [];
  if (seedLines) {
    for (const li of seedLines) {
      if (!inQueue[li]) {
        queue.push(li);
        inQueue[li] = 1;
      }
    }
  } else {
    for (let li = 0; li < nLines; li++) {
      queue.push(li);
      inQueue[li] = 1;
    }
  }
  let head = 0;
  let unknowns = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns++;

  while (head < queue.length) {
    const li = queue[head++];
    inQueue[li] = 0;
    let len;
    let clue;
    if (li < height) {
      len = width;
      clue = st.rowClues[li];
      const base = li * width;
      for (let x = 0; x < width; x++) scratch[x] = grid[base + x];
    } else {
      len = height;
      clue = st.colClues[li - height];
      const x = li - height;
      for (let y = 0; y < height; y++) scratch[y] = grid[y * width + x];
    }
    const res = solveLine(scratch.subarray(0, len), clue);
    st.work++;
    if (st.work > st.workCap) throw new BudgetError();
    if (res === null) return 'contradiction';
    for (let p = 0; p < len; p++) {
      const idx = li < height ? li * width + p : p * width + (li - height);
      if (grid[idx] !== UNKNOWN) continue;
      let v = UNKNOWN;
      if (res.fillWays[p] === 0) v = EMPTY;
      else if (res.emptyWays[p] === 0) v = FILLED;
      if (v !== UNKNOWN) {
        grid[idx] = v;
        unknowns--;
        const cross = li < height ? height + p : p;
        if (!inQueue[cross]) {
          queue.push(cross);
          inQueue[cross] = 1;
        }
      }
    }
  }
  return unknowns === 0 ? 'solved' : 'stuck';
}

// ---------------------------------------------------------------------------
// Line automaton for the search phase: a line's state is (j, r) = j blocks
// fully placed and closed, plus an open run of r cells of block j. For every
// position and state a backward DP marks whether the rest of the line can
// still be completed, which makes every cell assignment an O(1) feasibility
// check in both its row and its column.
// ---------------------------------------------------------------------------
function buildAutomaton(clue, n) {
  const k = clue.length;
  const maxL = k ? Math.max(...clue) : 0;
  const stride = maxL + 1;
  const S = (k + 1) * stride;
  const transF = new Int32Array(S).fill(-1);
  const transE = new Int32Array(S).fill(-1);
  for (let j = 0; j <= k; j++) {
    for (let r = 0; r <= maxL; r++) {
      if (r > 0 && (j >= k || r > clue[j])) continue; // unreachable state
      const s = j * stride + r;
      if (r === 0) transE[s] = s;
      else if (r === clue[j]) transE[s] = (j + 1) * stride;
      if (j < k && r + 1 <= clue[j]) transF[s] = j * stride + r + 1;
    }
  }
  const feas = new Uint8Array((n + 1) * S);
  for (let s = 0; s < S; s++) {
    const j = (s / stride) | 0;
    const r = s % stride;
    feas[n * S + s] = (r === 0 && j === k) || (r > 0 && j === k - 1 && r === clue[j]) ? 1 : 0;
  }
  for (let pos = n - 1; pos >= 0; pos--) {
    const cur = pos * S;
    const nxt = (pos + 1) * S;
    for (let s = 0; s < S; s++) {
      const te = transE[s];
      if (te >= 0 && feas[nxt + te]) {
        feas[cur + s] = 1;
        continue;
      }
      const tf = transF[s];
      if (tf >= 0 && feas[nxt + tf]) feas[cur + s] = 1;
    }
  }
  const suf = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suf[j] = suf[j + 1] + clue[j];
  return { clue, k, stride, S, feas, transF, transE, suf };
}

// Cells of filled runs the line still needs from state s.
function fillNeed(a, s) {
  const j = (s / a.stride) | 0;
  const r = s % a.stride;
  return r > 0 ? a.clue[j] - r + a.suf[j + 1] : a.suf[j];
}

// ---------------------------------------------------------------------------
// Row-by-row search. rowPlacements() is a generator: an explicit-stack cell
// search over one row that applies each complete placement to grid and
// ctx.colState in turn and undoes it as it advances, so the caller can run
// propagation on a copy after every placement. solveRows() recurses over rows
// (depth <= height), driving the generator.
// ---------------------------------------------------------------------------
function* rowPlacements(ctx, y, grid) {
  const { st, rowAuto, colAuto } = ctx;
  const W = st.width;
  const H = st.height;
  const colState = ctx.colState;
  const base = y * W;

  function attempt(x, ra, ca, rowState, cs, v) {
    const nrs = v === FILLED ? ra.transF[rowState] : ra.transE[rowState];
    if (nrs < 0 || ra.feas[(x + 1) * ra.S + nrs] === 0) return null;
    const ncs = v === FILLED ? ca.transF[cs] : ca.transE[cs];
    if (ncs < 0 || ca.feas[(y + 1) * ca.S + ncs] === 0) return null;
    return { nrs, ncs };
  }

  const stack = [];
  function pushFrame(x, rowState) {
    stack.push({
      x,
      rowState,
      csBefore: colState[x],
      stage: 0,
      preset: grid[base + x] !== UNKNOWN,
      first: EMPTY,
    });
  }
  pushFrame(0, 0);
  while (stack.length > 0) {
    const f = stack[stack.length - 1];
    if (f.x === W) {
      // A complete placement is applied: hand it to the caller, then resume
      // the search for the next one.
      yield;
      stack.pop();
      continue;
    }
    if (++st.nodes > st.nodeCap) throw new BudgetError();
    const ra = rowAuto[y];
    const ca = colAuto[f.x];
    if (f.stage === 0) {
      let v;
      if (f.preset) {
        v = grid[base + f.x];
      } else {
        const density =
          fillNeed(ra, f.rowState) / (W - f.x) + fillNeed(ca, f.csBefore) / (H - y);
        v = density >= 1 ? FILLED : EMPTY;
      }
      f.first = v;
      const r = attempt(f.x, ra, ca, f.rowState, f.csBefore, v);
      f.stage = 1;
      if (r === null) {
        // First value infeasible at this cell: a preset cell is exhausted; a
        // branch cell still has its second value (stage 1, whose undo is a
        // no-op here: nothing was applied).
        if (f.preset) stack.pop();
        continue;
      }
      if (!f.preset) grid[base + f.x] = v;
      colState[f.x] = r.ncs;
      pushFrame(f.x + 1, r.nrs);
    } else if (f.stage === 1 && !f.preset) {
      colState[f.x] = f.csBefore;
      grid[base + f.x] = UNKNOWN;
      const v = f.first === FILLED ? EMPTY : FILLED;
      const r = attempt(f.x, ra, ca, f.rowState, f.csBefore, v);
      f.stage = 2;
      if (r === null) {
        stack.pop();
        continue;
      }
      grid[base + f.x] = v;
      colState[f.x] = r.ncs;
      pushFrame(f.x + 1, r.nrs);
    } else {
      colState[f.x] = f.csBefore;
      if (!f.preset) grid[base + f.x] = UNKNOWN;
      stack.pop();
    }
  }
}

function solveRows(ctx, y, grid) {
  const { st } = ctx;
  if (y === st.height) return grid;
  // Lines a completed row y can change: the row itself and every column.
  const seed = [y];
  for (let x = 0; x < st.width; x++) seed.push(st.height + x);
  for (const _ of rowPlacements(ctx, y, grid)) {
    const g2 = grid.slice();
    const status = propagate(st, g2, seed);
    if (status === 'contradiction') continue;
    if (status === 'solved') return g2;
    const found = solveRows(ctx, y + 1, g2);
    if (found !== null) return found;
  }
  return null;
}

function searchAll(st, grid) {
  const ctx = {
    st,
    rowAuto: st.rowClues.map((c) => buildAutomaton(c, st.width)),
    colAuto: st.colClues.map((c) => buildAutomaton(c, st.height)),
    colState: new Int32Array(st.width),
  };
  return solveRows(ctx, 0, grid);
}

// Solve one puzzle. Always returns a complete grid (unknowns as EMPTY) so the
// answer file is well formed even if the work budget runs out mid-search.
function solvePuzzle(width, height, rowClues, colClues) {
  const cells = width * height;
  // Counted-work caps: pure functions of the puzzle's size, sized so the whole
  // set stays far inside the wall even on a slow machine.
  const workCap = 10000 + 5 * cells;
  const st = makeState(width, height, rowClues, colClues, workCap);
  const root = new Int8Array(cells).fill(UNKNOWN);
  let fallback = null;
  try {
    const status = propagate(st, root);
    fallback = root.slice();
    if (status === 'solved') return root;
    if (status === 'contradiction') return fallback; // cannot happen: puzzles have a solution
    const found = searchAll(st, root);
    if (found !== null) return found;
    return fallback;
  } catch (err) {
    if (err instanceof BudgetError) {
      if (fallback !== null) return fallback;
      // The budget ran out during root propagation itself: one more pass with
      // a small fixed budget, keeping whatever partial grid it reaches.
      const st2 = makeState(width, height, rowClues, colClues, 30000 + 40 * cells);
      const g = new Int8Array(cells).fill(UNKNOWN);
      try {
        propagate(st2, g);
      } catch {
        /* keep the partial grid */
      }
      return g;
    }
    throw err;
  }
}

// ---------------------------------------------------------------------------
// Driver: every instance directory under the input dir, in sorted order.
// ---------------------------------------------------------------------------
function parseClue(line) {
  const t = line.trim();
  if (t === '' || t === '0') return [];
  return t.split(/\s+/).map(Number);
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  let ids;
  try {
    ids = readdirSync(inputDir, { withFileTypes: true })
      .filter((d) => d.isDirectory())
      .map((d) => d.name)
      .sort();
  } catch {
    return;
  }
  for (const id of ids) {
    let width = 0;
    let height = 0;
    let grid = null;
    try {
      const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
      const lines = text.split('\n');
      const dims = lines[0].trim().split(/\s+/).map(Number);
      width = dims[0];
      height = dims[1];
      const rowClues = [];
      for (let y = 0; y < height; y++) rowClues.push(parseClue(lines[1 + y] ?? '0'));
      const colClues = [];
      for (let x = 0; x < width; x++) colClues.push(parseClue(lines[1 + height + x] ?? '0'));
      grid = solvePuzzle(width, height, rowClues, colClues);
    } catch {
      grid = null;
    }
    if (grid === null || !(width > 0) || !(height > 0)) continue;
    const rows = [];
    for (let y = 0; y < height; y++) {
      let s = '';
      for (let x = 0; x < width; x++) s += grid[y * width + x] === FILLED ? '#' : '.';
      rows.push(s);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

main();
