// Rubik's Cube 3x3 solver — my own implementation of Kociemba's two-phase method,
// written from scratch for the make.fun rubiks-cube-solver-01 contest.
//
// Reads /input/<id>/cube.txt (54 facelets, Kociemba order U,R,F,D,L,B) for every
// instance directory and writes /output/<id>/solution.txt (moves separated by
// spaces, half-turn metric, at most 1024 bytes).
//
// Method: phase 1 drives the cube into the subgroup G1 (all corners/edges
// oriented, UD-slice edges in their slice) using the twist / flip+slice
// coordinates with BFS pruning tables; phase 2 finishes inside G1 using the
// corner-permutation / edge-permutation+slice coordinates, again with BFS
// pruning tables. An iterative-deepening search over the total length looks
// for the shortest solution it can find inside a fixed node budget.
//
// DETERMINISM: every search limit is a node count. No wall clock, no
// randomness, no environment-dependent variation. Two runs on the same input
// write byte-identical output.
//
// Node 22, standard library only, no dependencies.
import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FACES = 'URFDLB';

// ---------------------------------------------------------------------------
// The cube model. The six quarter-turns as cubie permutations and orientation
// deltas — this is the task's own move definition (faces U,R,F,D,L,B; corners
// URF,UFL,ULB,UBR,DFR,DLF,DBL,DRB; edges UR,UF,UL,UB,DR,DF,DL,DB,FR,FL,BL,BR).
// A move number is face*3+power: power 0 = quarter turn, 1 = half, 2 = counter.
// ---------------------------------------------------------------------------
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

// Facelet layout (Kociemba order): faces U,R,F,D,L,B, nine facelets each.
const fidx = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [fidx('U', 9), fidx('R', 1), fidx('F', 3)], [fidx('U', 7), fidx('F', 1), fidx('L', 3)],
  [fidx('U', 1), fidx('L', 1), fidx('B', 3)], [fidx('U', 3), fidx('B', 1), fidx('R', 3)],
  [fidx('D', 3), fidx('F', 9), fidx('R', 7)], [fidx('D', 1), fidx('L', 9), fidx('F', 7)],
  [fidx('D', 7), fidx('B', 9), fidx('L', 7)], [fidx('D', 9), fidx('R', 9), fidx('B', 7)],
];
const EDGE_FACELET = [
  [fidx('U', 6), fidx('R', 2)], [fidx('U', 8), fidx('F', 2)], [fidx('U', 4), fidx('L', 2)], [fidx('U', 2), fidx('B', 2)],
  [fidx('D', 6), fidx('R', 8)], [fidx('D', 2), fidx('F', 8)], [fidx('D', 4), fidx('L', 8)], [fidx('D', 8), fidx('B', 8)],
  [fidx('F', 6), fidx('R', 4)], [fidx('F', 4), fidx('L', 6)], [fidx('B', 6), fidx('L', 4)], [fidx('B', 4), fidx('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function newCube() {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}

// Apply move m to a whole cube object (used for table building and checks).
function applyMoveCube(c, m) {
  const f = BASIC[(m / 3) | 0];
  const times = (m % 3) + 1;
  for (let k = 0; k < times; k++) {
    const ncp = new Array(8); const nco = new Array(8);
    for (let to = 0; to < 8; to++) { const from = f.cp[to]; ncp[to] = c.cp[from]; nco[to] = (c.co[from] + f.co[to]) % 3; }
    const nep = new Array(12); const neo = new Array(12);
    for (let to = 0; to < 12; to++) { const from = f.ep[to]; nep[to] = c.ep[from]; neo[to] = (c.eo[from] + f.eo[to]) % 2; }
    c.cp = ncp; c.co = nco; c.ep = nep; c.eo = neo;
  }
}

function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = newCube();
  const seenC = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j; c.co[i] = ori;
  }
  const seenE = new Set();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j; c.eo[i] = o;
  }
  if (toFacelets(c) !== s) return null;
  return c;
}

function toFacelets(c) {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
  for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
  return out.join('');
}

function isSolvedCube(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// ---------------------------------------------------------------------------
// Coordinates. twist: corner orientation, base 3 over the first 7 corners
// (2187). flip: edge orientation, base 2 over the first 11 edges (2048).
// slice: combination index of the 4 UD-slice edges among the 12 slots (495).
// cp: corner permutation, Lehmer code (40320). epUD: permutation of the 8
// U/D edges (40320). sp: permutation of the 4 slice edges (24).
// ---------------------------------------------------------------------------
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const BINOM = [];
for (let n = 0; n <= 12; n++) {
  BINOM.push([]);
  for (let k = 0; k <= 12; k++) BINOM[n][k] = k === 0 ? 1 : n < k ? 0 : (n === k ? 1 : BINOM[n - 1][k - 1] + BINOM[n - 1][k]);
}

function twistOf(co) { let t = 0; let m = 1; for (let i = 0; i < 7; i++) { t += co[i] * m; m *= 3; } return t; }
function flipOf(eo) { let v = 0; let m = 1; for (let i = 0; i < 11; i++) { v += eo[i] * m; m *= 2; } return v; }
function sliceOf(ep) {
  // Combination rank of the 4 UD-slice edges, mirrored so the solved cube is 0.
  let idx = 0; let k = 0;
  for (let pos = 0; pos < 12; pos++) if (ep[pos] >= 8) { idx += BINOM[11 - pos][4 - k]; k++; }
  return idx;
}
function cpOf(cp) {
  let idx = 0;
  for (let i = 0; i < 8; i++) { let cnt = 0; for (let j = i + 1; j < 8; j++) if (cp[j] < cp[i]) cnt++; idx += cnt * FACT[7 - i]; }
  return idx;
}
function epUDOf(ep) {
  let idx = 0;
  for (let i = 0; i < 8; i++) { let cnt = 0; for (let j = i + 1; j < 8; j++) if (ep[j] < ep[i]) cnt++; idx += cnt * FACT[7 - i]; }
  return idx;
}
function spOf(ep) {
  let idx = 0;
  for (let i = 0; i < 4; i++) { let cnt = 0; for (let j = i + 1; j < 4; j++) if (ep[8 + j] < ep[8 + i]) cnt++; idx += cnt * FACT[3 - i]; }
  return idx;
}

function unrankTwist(t, co) {
  let s = 0;
  for (let i = 0; i < 7; i++) { co[i] = t % 3; s += co[i]; t = (t / 3) | 0; }
  co[7] = (3 - (s % 3)) % 3;
}
function unrankFlip(v, eo) {
  let s = 0;
  for (let i = 0; i < 11; i++) { eo[i] = v % 2; s += eo[i]; v = (v / 2) | 0; }
  eo[11] = s % 2;
}
function unrankSlice(s, ep) {
  let r = s;
  const q = [0, 0, 0, 0];
  for (let k = 4; k >= 1; k--) { let p = k - 1; while (BINOM[p + 1][k] <= r) p++; q[k - 1] = p; r -= BINOM[p][k]; }
  const isSlice = new Array(12).fill(false);
  for (let i = 0; i < 4; i++) isSlice[11 - q[3 - i]] = true;
  let u = 0; let sl = 8;
  for (let i = 0; i < 12; i++) ep[i] = isSlice[i] ? sl++ : u++;
}
function unrankPerm(idx, n, arr) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) { const f = FACT[n - 1 - i]; const q = (idx / f) | 0; idx -= q * f; arr[i] = avail.splice(q, 1)[0]; }
}

// ---------------------------------------------------------------------------
// Move tables. Each table maps (coordinate, move) -> coordinate after the move.
// Built once at startup from representative cubes; fully deterministic.
// ---------------------------------------------------------------------------
const TWIST_N = 2187; const FLIP_N = 2048; const SLICE_N = 495;
const CP_N = 40320; const EP_N = 40320; const SP_N = 24;

// The 10 moves inside G1 (quarter turns of U/D, half turns of R/L/F/B).
const G1 = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];

const _co = new Array(8); const _eo = new Array(12); const _cp = new Array(8); const _ep = new Array(12);
const _nco = new Array(8); const _neo = new Array(12); const _ncp = new Array(8); const _nep = new Array(12);

function applyCoOnly(co, m) {
  const f = BASIC[(m / 3) | 0]; const times = (m % 3) + 1;
  for (let k = 0; k < times; k++) {
    for (let to = 0; to < 8; to++) { const from = f.cp[to]; _nco[to] = (co[from] + f.co[to]) % 3; }
    for (let to = 0; to < 8; to++) co[to] = _nco[to];
  }
}
function applyEoOnly(eo, m) {
  const f = BASIC[(m / 3) | 0]; const times = (m % 3) + 1;
  for (let k = 0; k < times; k++) {
    for (let to = 0; to < 12; to++) { const from = f.ep[to]; _neo[to] = (eo[from] + f.eo[to]) % 2; }
    for (let to = 0; to < 12; to++) eo[to] = _neo[to];
  }
}
function applyCpOnly(cp, m) {
  const f = BASIC[(m / 3) | 0]; const times = (m % 3) + 1;
  for (let k = 0; k < times; k++) {
    for (let to = 0; to < 8; to++) _ncp[to] = cp[f.cp[to]];
    for (let to = 0; to < 8; to++) cp[to] = _ncp[to];
  }
}
function applyEpOnly(ep, m) {
  const f = BASIC[(m / 3) | 0]; const times = (m % 3) + 1;
  for (let k = 0; k < times; k++) {
    for (let to = 0; to < 12; to++) _nep[to] = ep[f.ep[to]];
    for (let to = 0; to < 12; to++) ep[to] = _nep[to];
  }
}

function buildMoveTables() {
  const twistMove = new Uint16Array(TWIST_N * 18);
  const flipMove = new Uint16Array(FLIP_N * 18);
  const sliceMove = new Uint16Array(SLICE_N * 18);
  const cpMove = new Uint16Array(CP_N * 10);
  const epMove = new Uint16Array(EP_N * 10);
  const spMove = new Uint16Array(SP_N * 10);

  for (let t = 0; t < TWIST_N; t++) {
    unrankTwist(t, _co);
    for (let m = 0; m < 18; m++) {
      const co = _co.slice(); applyCoOnly(co, m);
      twistMove[t * 18 + m] = twistOf(co);
    }
  }
  for (let v = 0; v < FLIP_N; v++) {
    unrankFlip(v, _eo);
    for (let m = 0; m < 18; m++) {
      const eo = _eo.slice(); applyEoOnly(eo, m);
      flipMove[v * 18 + m] = flipOf(eo);
    }
  }
  for (let s = 0; s < SLICE_N; s++) {
    unrankSlice(s, _ep);
    for (let m = 0; m < 18; m++) {
      const ep = _ep.slice(); applyEpOnly(ep, m);
      sliceMove[s * 18 + m] = sliceOf(ep);
    }
  }
  for (let c = 0; c < CP_N; c++) {
    unrankPerm(c, 8, _cp);
    for (let mi = 0; mi < 10; mi++) {
      const cp = _cp.slice(); applyCpOnly(cp, G1[mi]);
      cpMove[c * 10 + mi] = cpOf(cp);
    }
  }
  for (let e = 0; e < EP_N; e++) {
    unrankPerm(e, 8, _ep);
    for (let i = 8; i < 12; i++) _ep[i] = i;
    for (let mi = 0; mi < 10; mi++) {
      const ep = _ep.slice(); applyEpOnly(ep, G1[mi]);
      epMove[e * 10 + mi] = epUDOf(ep);
    }
  }
  for (let s = 0; s < SP_N; s++) {
    const tmp = [0, 0, 0, 0];
    unrankPerm(s, 4, tmp);
    for (let i = 0; i < 8; i++) _ep[i] = i;
    for (let i = 0; i < 4; i++) _ep[8 + i] = 8 + tmp[i];
    for (let mi = 0; mi < 10; mi++) {
      const ep = _ep.slice(); applyEpOnly(ep, G1[mi]);
      spMove[s * 10 + mi] = spOf(ep);
    }
  }
  return { twistMove, flipMove, sliceMove, cpMove, epMove, spMove };
}

// Per-move cubie permutations for the search (cp/ep only), plus inverses.
function buildPerms() {
  const CP_PERM = []; const EP_PERM = [];
  for (let m = 0; m < 18; m++) {
    const c = newCube(); applyMoveCube(c, m);
    CP_PERM.push(c.cp.slice()); EP_PERM.push(c.ep.slice());
  }
  return { CP_PERM, EP_PERM };
}

// ---------------------------------------------------------------------------
// Pruning tables by BFS from the solved state. Values are lower bounds on the
// moves still needed: phase 1 uses max(twist, flip+slice); phase 2 uses
// max(corner-perm, edge-perm+slice).
// ---------------------------------------------------------------------------
function bfsPrune(n, moves, next) {
  const pr = new Int8Array(n).fill(-1);
  const q = new Int32Array(n);
  pr[0] = 0; q[0] = 0;
  let head = 0; let tail = 1;
  while (head < tail) {
    const s = q[head++]; const d = pr[s] + 1;
    for (let m = 0; m < moves; m++) {
      const ns = next(s, m);
      if (pr[ns] < 0) { pr[ns] = d; q[tail++] = ns; }
    }
  }
  return pr;
}

function buildPruning(t) {
  const twistPrune = bfsPrune(TWIST_N, 18, (s, m) => t.twistMove[s * 18 + m]);
  const flipSlicePrune = (() => {
    const n = FLIP_N * SLICE_N;
    const pr = new Int8Array(n).fill(-1);
    const q = new Int32Array(n);
    pr[0] = 0; q[0] = 0;
    let head = 0; let tail = 1;
    while (head < tail) {
      const s = q[head++]; const d = pr[s] + 1;
      const fl = (s / SLICE_N) | 0; const sl = s % SLICE_N;
      for (let m = 0; m < 18; m++) {
        const ns = t.flipMove[fl * 18 + m] * SLICE_N + t.sliceMove[sl * 18 + m];
        if (pr[ns] < 0) { pr[ns] = d; q[tail++] = ns; }
      }
    }
    return pr;
  })();
  const cpPrune = bfsPrune(CP_N, 10, (s, m) => t.cpMove[s * 10 + m]);
  // Two more pairwise phase-1 tables: (twist, slice) and (flip, twist).
  // The phase-1 heuristic is the max over the three pairwise projections,
  // which is much tighter than any single coordinate.
  const twistSlicePrune = (() => {
    const n = TWIST_N * SLICE_N;
    const pr = new Int8Array(n).fill(-1);
    const q = new Int32Array(n);
    pr[0] = 0; q[0] = 0;
    let head = 0; let tail = 1;
    while (head < tail) {
      const s = q[head++]; const d = pr[s] + 1;
      const tw = (s / SLICE_N) | 0; const sl = s % SLICE_N;
      for (let m = 0; m < 18; m++) {
        const ns = t.twistMove[tw * 18 + m] * SLICE_N + t.sliceMove[sl * 18 + m];
        if (pr[ns] < 0) { pr[ns] = d; q[tail++] = ns; }
      }
    }
    return pr;
  })();
  const flipTwistPrune = (() => {
    const n = FLIP_N * TWIST_N;
    const pr = new Int8Array(n).fill(-1);
    const q = new Int32Array(n);
    pr[0] = 0; q[0] = 0;
    let head = 0; let tail = 1;
    while (head < tail) {
      const s = q[head++]; const d = pr[s] + 1;
      const fl = (s / TWIST_N) | 0; const tw = s % TWIST_N;
      for (let m = 0; m < 18; m++) {
        const ns = t.flipMove[fl * 18 + m] * TWIST_N + t.twistMove[tw * 18 + m];
        if (pr[ns] < 0) { pr[ns] = d; q[tail++] = ns; }
      }
    }
    return pr;
  })();
  const epSlicePrune = (() => {
    const n = EP_N * SP_N;
    const pr = new Int8Array(n).fill(-1);
    const q = new Int32Array(n);
    pr[0] = 0; q[0] = 0;
    let head = 0; let tail = 1;
    while (head < tail) {
      const s = q[head++]; const d = pr[s] + 1;
      const ep = (s / SP_N) | 0; const sp = s % SP_N;
      for (let m = 0; m < 10; m++) {
        const ns = t.epMove[ep * 10 + m] * SP_N + t.spMove[sp * 10 + m];
        if (pr[ns] < 0) { pr[ns] = d; q[tail++] = ns; }
      }
    }
    return pr;
  })();
  return { twistPrune, flipSlicePrune, twistSlicePrune, flipTwistPrune, cpPrune, epSlicePrune };
}

const TABLES = buildMoveTables();
const PERMS = buildPerms();
const PRUNE = buildPruning(TABLES);

// ---------------------------------------------------------------------------
// Search. All limits are node counts, so the search is fully deterministic.
// Move pruning: never repeat a face, and for opposite faces only one order
// (the smaller face first) — commuting moves need only be tried once.
// ---------------------------------------------------------------------------
const isOpposite = (a, b) => a !== b && (a % 3) === (b % 3);
const invMove = (m) => ((m / 3) | 0) * 3 + (2 - (m % 3));

let nodes = 0;
let nodeLimit = 0;
let aborted = false;
const path = [];
const cpS = new Array(8);
const epS = new Array(12);
const tmpCp = new Array(8);
const tmpEp = new Array(12);

function applySearchMove(m) {
  const cpP = PERMS.CP_PERM[m]; const epP = PERMS.EP_PERM[m];
  for (let i = 0; i < 8; i++) tmpCp[i] = cpS[cpP[i]];
  for (let i = 0; i < 8; i++) cpS[i] = tmpCp[i];
  for (let i = 0; i < 12; i++) tmpEp[i] = epS[epP[i]];
  for (let i = 0; i < 12; i++) epS[i] = tmpEp[i];
}

function dfs2(cp, ep, sp, depth, maxD2, lastFace) {
  if (++nodes > nodeLimit) { aborted = true; return false; }
  if (cp === 0 && ep === 0 && sp === 0) return true;
  const h = Math.max(PRUNE.cpPrune[cp], PRUNE.epSlicePrune[ep * SP_N + sp]);
  if (depth + h > maxD2) return false;
  for (let mi = 0; mi < 10; mi++) {
    const m = G1[mi];
    const face = (m / 3) | 0;
    if (face === lastFace) continue;
    if (lastFace >= 0 && isOpposite(face, lastFace) && face > lastFace) continue;
    path.push(m);
    if (dfs2(TABLES.cpMove[cp * 10 + mi], TABLES.epMove[ep * 10 + mi], TABLES.spMove[sp * 10 + mi], depth + 1, maxD2, face)) return true;
    path.pop();
    if (aborted) return false;
  }
  return false;
}

function dfs1(twist, flip, slice, depth, maxD1, maxDepth, lastFace) {
  if (++nodes > nodeLimit) { aborted = true; return false; }
  if (twist === 0 && flip === 0 && slice === 0) {
    // In G1: try to finish inside G1 with the moves left. If that fails, keep
    // searching phase 1 deeper from here: a solution's phase-1 prefix may
    // pass through G1, leave it again and re-enter it, so cutting the branch
    // here would lose solutions.
    const cp = cpOf(cpS); const ep = epUDOf(epS); const sp = spOf(epS);
    if (depth + Math.max(PRUNE.cpPrune[cp], PRUNE.epSlicePrune[ep * SP_N + sp]) <= maxDepth) {
      if (dfs2(cp, ep, sp, 0, maxDepth - depth, lastFace)) return true;
    }
  }
  if (depth === maxD1) return false;
  const h = Math.max(
    PRUNE.flipSlicePrune[flip * SLICE_N + slice],
    PRUNE.twistSlicePrune[twist * SLICE_N + slice],
    PRUNE.flipTwistPrune[flip * TWIST_N + twist],
  );
  if (depth + h > maxD1) return false;
  for (let m = 0; m < 18; m++) {
    const face = (m / 3) | 0;
    if (face === lastFace) continue;
    if (lastFace >= 0 && isOpposite(face, lastFace) && face > lastFace) continue;
    const nt = TABLES.twistMove[twist * 18 + m];
    const nf = TABLES.flipMove[flip * 18 + m];
    const ns = TABLES.sliceMove[slice * 18 + m];
    applySearchMove(m);
    path.push(m);
    if (dfs1(nt, nf, ns, depth + 1, maxD1, maxDepth, face)) return true;
    path.pop();
    applySearchMove(invMove(m));
    if (aborted) return false;
  }
  return false;
}

// One bounded attempt: find a solution of length <= maxDepth, or null.
// maxD1 caps the phase-1 depth (12 normally; 13 sometimes reaches a G1
// state whose first entry is one move deeper).
function attempt(cube, maxDepth, budget, maxD1) {
  nodes = 0; nodeLimit = budget; aborted = false; path.length = 0;
  for (let i = 0; i < 8; i++) cpS[i] = cube.cp[i];
  for (let i = 0; i < 12; i++) epS[i] = cube.ep[i];
  if (dfs1(twistOf(cube.co), flipOf(cube.eo), sliceOf(cube.ep), 0, Math.min(maxD1, maxDepth), maxDepth, -1)) return path.slice();
  return null;
}

function solveCube(cube) {
  // Node budget per cube (deterministic): 8M nodes worst case.
  let spent = 0;
  const run = (maxDepth, cap, maxD1) => { const s = attempt(cube, maxDepth, cap, maxD1); spent += nodes; return s; };
  // Pass 1: guarantee a solution. A 21-move search succeeds for any cube
  // within a few million nodes; fall back to wider searches if needed.
  let best = run(21, 2000000, 12);
  if (!best) best = run(22, 2000000, 12);
  if (!best) best = run(24, 4000000, 12);
  if (!best) return [];
  // Pass 2: try to shorten, one length at a time, until a length fails or
  // the per-cube node budget is spent. For the step from 21 to 20, a failed
  // cap-12 attempt gets one retry with phase-1 depth 13, which reaches G1
  // states whose first entry is one move deeper.
  let d = best.length - 1;
  while (d >= 18 && spent < 8000000) {
    let s = run(d, Math.min(4500000, 8000000 - spent), 12);
    if (!s && d === 20 && best.length === 21 && spent < 8000000) {
      s = run(d, Math.min(2500000, 8000000 - spent), 13);
    }
    if (!s) break;
    best = s;
    d = best.length - 1;
  }
  return best;
}

function verifySolved(cube, moves) {
  const c = { cp: cube.cp.slice(), co: cube.co.slice(), ep: cube.ep.slice(), eo: cube.eo.slice() };
  for (const m of moves) applyMoveCube(c, m);
  return isSolvedCube(c);
}

// ---------------------------------------------------------------------------
// Entry point.
// ---------------------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  let text = '';
  try {
    if (!statSync(join(I, id)).isDirectory()) continue;
    const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
    const cube = fromFacelets(facelets);
    if (cube) {
      let moves = solveCube(cube);
      if (!verifySolved(cube, moves)) {
        const retry = attempt(cube, 24, 5000000, 12);
        if (retry && verifySolved(cube, retry)) moves = retry;
        else moves = [];
      }
      text = moves.map(moveName).join(' ');
    }
  } catch {
    text = '';
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), text === '' ? '\n' : text + '\n');
}
