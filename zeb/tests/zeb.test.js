// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: MIT

// The package through its WebAssembly: bit-identical to the Python referee
// on the fixtures, deterministic, and refusing bad requests in plain words.
// Run with `npm test` (which builds pkg/ first).
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { analyze, forecast, initSync, netId, play, version } from '../index.js';

const read = (path) => readFileSync(new URL(path, import.meta.url));
initSync({ module: read('../pkg/zeb_bg.wasm') });

const fixtures = JSON.parse(read('./fixtures/parity.json'));
const HAND = [27, 26, 25, 20, 19, 14, 9]; // 6-6 6-5 6-4 5-5 5-4 4-4 3-3

/** The fixture's request as a caller passes it: seeds past 2^53 as bigints. */
function request({ seed, ...rest }) {
  const big = BigInt(seed);
  return { ...rest, seed: big <= Number.MAX_SAFE_INTEGER ? Number(big) : big };
}

test('every position answers as the Python referee does, to the bit', () => {
  assert.equal(fixtures.net, netId(), 'the fixtures were made with another net');
  for (const [i, { request: r, referee }] of fixtures.positions.entries()) {
    const { tile, forced } = referee;
    const q = referee.q ?? [];
    assert.deepEqual(play(request(r)), { tile, forced, q }, `position ${i}: play`);
    assert.deepEqual(analyze(request(r)), { tile, forced, q, pmake: referee.pmake ?? [] }, `position ${i}: analyze`);
    if (referee.forecast) {
      const { hand, decl, worlds, seed } = r;
      const got = forecast(request({ hand, declarations: [decl], worlds, seed }));
      assert.deepEqual(got, [referee.forecast], `position ${i}: forecast`);
    }
  }
});

test('the fixtures cover the ground', () => {
  const cases = fixtures.positions;
  const decls = new Set(cases.map((c) => c.request.decl));
  for (const d of [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) assert.ok(decls.has(d), `declaration ${d}`);
  assert.ok(cases.filter((c) => c.referee.forecast).length >= 11, 'an opening per declaration');
  assert.ok(cases.some((c) => c.referee.forced), 'a forced move');
  assert.ok(cases.some((c) => c.request.seat % 2 !== c.request.bidder % 2), 'a defender');
  assert.ok(cases.some((c) => BigInt(c.request.seed) > BigInt(Number.MAX_SAFE_INTEGER)), 'a bigint seed');
  assert.ok(cases.some((c) => c.request.reading === false && c.request.plays.length > 0), 'reading off');
});

test('reading is on by default, reads only plays, and only under a pip trump', () => {
  const pos = { decl: 6, bidder: 1, bid: 34, seat: 0, hand: HAND, plays: [[1, 0], [2, 1], [3, 2]], worlds: 48 };
  assert.deepEqual(analyze(pos), analyze({ ...pos, reading: true }), 'the default is on');
  assert.notDeepEqual(analyze(pos), analyze({ ...pos, reading: false }), 'the plays move the plan');
  assert.deepEqual(analyze({ ...pos, decl: 9 }), analyze({ ...pos, decl: 9, reading: false }), 'no-trump is not read');
  assert.throws(() => play({ ...pos, reading: 'yes' }), /reading must be true or false/);
  assert.throws(() => forecast({ hand: HAND, reading: false }), /unknown field "reading"/);
});

test('the same request gives the same answer; another seed, another sample', () => {
  const ask = { hand: HAND, declarations: [6, 9], worlds: 48, seed: 5 };
  assert.deepEqual(forecast(ask), forecast(ask));
  assert.notDeepEqual(forecast(ask), forecast({ ...ask, seed: 6 }));
  assert.deepEqual(forecast({ ...ask, seed: 5n }), forecast(ask), 'a number and a bigint seed agree');
  const pos = { decl: 6, bidder: 1, bid: 34, seat: 0, hand: HAND, plays: [[1, 0], [2, 1], [3, 2]] };
  assert.deepEqual(play(pos), play({ ...pos }));
  assert.deepEqual(analyze(pos), analyze({ ...pos, worlds: 160, seed: 0 }), 'the defaults are 160 worlds, seed 0');
});

test('follow-me with the doubles a suit (declaration 8) is forecast and played like no-trump', () => {
  // 6-6 6-1 5-3 4-3 4-0 2-2 1-0: a middling hand, not a laydown under either rule.
  const [eight, nine] = forecast({ hand: [27, 22, 18, 13, 10, 5, 1], declarations: [8, 9], worlds: 16, seed: 3 });
  assert.equal(eight.decl, 8);
  assert.ok(eight.pmake.every((p, i) => i === 0 || p <= eight.pmake[i - 1]), 'a tail never rises');
  assert.notDeepEqual(eight.pmake, nine.pmake, 'the doubles as a suit change the hand');
  // Seat 3 led 6-0: under 9 the 6-6 follows; under 8 it is a double, not a six, so only 6-5 and 6-4 may.
  const pos = { bidder: 3, bid: 30, seat: 0, hand: HAND, plays: [[3, 21]], worlds: 16, seed: 3 };
  assert.deepEqual(analyze({ ...pos, decl: 9 }).q.map(([t]) => t), [25, 26, 27]);
  assert.deepEqual(analyze({ ...pos, decl: 8 }).q.map(([t]) => t), [25, 26]);
  assert.deepEqual(analyze({ ...pos, decl: 8 }), analyze({ ...pos, decl: 8, reading: false }), 'declaration 8 is not read');
});

/**
 * The family game's suit algebra for its two follow-me table rules, translated from Shaker's
 * engine (plunge-next src/engine/suits.ts): "doubles a suit" is called = doubles with no power
 * and the 6-6 on top; "doubles low" is called = none with each double below its suit's pip
 * sums. The wasm's legal sets and trick winners are held to this independent reading.
 */
const pips = (t) => {
  const hi = Math.floor((Math.sqrt(8 * t + 1) - 1) / 2);
  return [hi, t - (hi * (hi + 1)) / 2];
};
const algebra = (calledDoubles, doublesLow) => {
  const a = {
    isCalled: (t) => { const [h, l] = pips(t); return calledDoubles && h === l; },
    ledSuit: (t) => (a.isCalled(t) ? 7 : pips(t)[0]),
    follows: (t, led) => (led === 7 ? a.isCalled(t) : pips(t).includes(led) && !a.isCalled(t)),
    rank: (t) => { const [h, l] = pips(t); return h === l ? (calledDoubles ? h : doublesLow ? -1 : 100) : h + l; },
    legal: (hand, lead) => {
      if (lead === null) return [...hand];
      const led = a.ledSuit(lead), f = hand.filter((t) => a.follows(t, led));
      return f.length ? f : [...hand];
    },
    winner: (trick) => {
      const led = a.ledSuit(trick[0][1]);
      let best = 0;
      for (let i = 1; i < 4; i++) {
        const t = trick[i][1];
        if (a.follows(t, led) && (!a.follows(trick[best][1], led) || a.rank(t) > a.rank(trick[best][1]))) best = i;
      }
      return trick[best][0];
    },
  };
  return a;
};

for (const [decl, name, doublesSuit] of [[8, 'doubles a suit', algebra(true, false)], [10, 'doubles low', algebra(false, true)]])
test(`whole hands under declaration ${decl} follow the family game's algebra for ${name}`, () => {
  for (let d = 0; d < 4; d++) {
    let s = BigInt(100 + d);
    const rand = () => Number((s = (s * 6364136223846793005n + 1442695040888963407n) % 2n ** 64n) >> 33n);
    const tiles = [...Array(28).keys()];
    for (let i = 27; i > 0; i--) { const j = rand() % (i + 1); [tiles[i], tiles[j]] = [tiles[j], tiles[i]]; }
    const dealt = [0, 1, 2, 3].map((seat) => tiles.slice(7 * seat, 7 * seat + 7));
    const hands = dealt.map((h) => [...h]);
    const plays = [];
    let leader = d % 4, trick = [];
    for (let n = 0; n < 28; n++) {
      const seat = (leader + trick.length) % 4;
      const m = play({ decl, bidder: d % 4, bid: 30 + d, seat, hand: dealt[seat], plays: [...plays], worlds: 8, seed: d });
      const legal = doublesSuit.legal(hands[seat], trick.length ? trick[0][1] : null).sort((a, b) => a - b);
      if (m.forced) assert.deepEqual(legal, [m.tile], `deal ${d} play ${n}: the forced tile`);
      else assert.deepEqual(m.q.map(([t]) => t), legal, `deal ${d} play ${n}: the legal set`);
      assert.ok(legal.includes(m.tile));
      hands[seat] = hands[seat].filter((t) => t !== m.tile);
      plays.push([seat, m.tile]);
      trick.push([seat, m.tile]);
      if (trick.length === 4) { leader = doublesSuit.winner(trick); trick = []; }
    }
    // The wasm replayed every play (leaders included) without a refusal, so its trick winners agree too.
    assert.equal(plays.length, 28);
  }
});

test('a forecast defaults to the nine straight declarations', () => {
  const all = forecast({ hand: HAND, worlds: 8 });
  assert.deepEqual(all.map((f) => f.decl), [0, 1, 2, 3, 4, 5, 6, 7, 9]);
  for (const f of all) {
    assert.equal(f.pmake.length, 13);
    assert.ok(f.pmake.every((p, i) => p >= 0 && p <= 1 && (i === 0 || p <= f.pmake[i - 1])), 'a tail');
  }
  assert.deepEqual(forecast({ hand: HAND, declarations: [] }), []);
});

test('version and netId are the receipts', () => {
  assert.equal(version(), JSON.parse(read('../package.json')).version);
  const digest = createHash('sha256').update(read('../net/margin_d250k_h128x64.fnet')).digest('hex');
  assert.equal(netId(), digest);
});

test('bad requests are refused in plain words', () => {
  const pos = { decl: 6, bidder: 0, bid: 30, seat: 0, hand: HAND, plays: [] };
  const refused = [
    [() => forecast(null), /a request is an object/],
    [() => forecast([HAND]), /a request is an object/],
    [() => forecast({ hand: HAND, world: 8 }), /unknown field "world"/],
    [() => forecast({ get hand() { throw new Error('no'); } }), /reading hand threw/],
    [() => forecast({}), /hand is required/],
    [() => forecast({ hand: HAND.slice(1) }), /a hand is 7 tiles, not 6/],
    [() => forecast({ hand: [27, 27, 25, 20, 19, 14, 9] }), /tile 27 appears twice/],
    [() => forecast({ hand: [28, 26, 25, 20, 19, 14, 9] }), /hand\[0\] must be an integer from 0 to 27/],
    [() => forecast({ hand: [-1, 26, 25, 20, 19, 14, 9] }), /hand\[0\] must be an integer from 0 to 27/],
    [() => forecast({ hand: [1.5, 26, 25, 20, 19, 14, 9] }), /hand\[0\] must be an integer/],
    [() => forecast({ hand: 'sixes' }), /hand must be an array/],
    [() => forecast({ hand: HAND, declarations: [11] }), /declarations\[0\] must be an integer from 0 to 10/],
    [() => forecast({ hand: HAND, declarations: [6, 6] }), /declaration 6 is listed twice/],
    [() => forecast({ hand: HAND, worlds: 0 }), /worlds must be an integer from 1 to 1024/],
    [() => forecast({ hand: HAND, worlds: 1025 }), /worlds must be an integer from 1 to 1024/],
    [() => forecast({ hand: HAND, worlds: 2.5 }), /worlds must be an integer/],
    [() => forecast({ hand: HAND, seed: -1 }), /seed must be a non-negative integer/],
    [() => forecast({ hand: HAND, seed: -1n }), /seed must be a non-negative integer/],
    [() => forecast({ hand: HAND, seed: 2n ** 64n }), /seed must be a non-negative integer/],
    [() => forecast({ hand: HAND, seed: 2 ** 60 }), /seed must be .* a number up to 2\^53/],
    [() => play({ ...pos, decl: undefined }), /decl is required/],
    [() => play({ ...pos, bid: 29 }), /bid must be an integer from 30 to 42/],
    [() => play({ ...pos, bidder: 4 }), /bidder must be an integer from 0 to 3/],
    [() => play({ ...pos, seat: 1 }), /it is seat 0's turn, not seat 1's/],
    [() => play({ ...pos, plays: [[0]] }), /plays\[0\] must be a \[seat, tile\] pair/],
    [() => play({ ...pos, plays: [[0, 0]] }), /play 0: seat 0 does not hold tile 0/],
    [() => play({ ...pos, plays: [[1, 0]] }), /play 0: it is seat 0's turn, not seat 1's/],
    [() => play({ ...pos, plays: [[0, 27], [1, 26]] }), /play 1: tile 26 was dealt to seat 0, not seat 1/],
    [() => play({ ...pos, plays: [[0, 27], [1, 27]] }), /play 1: tile 27 was already played/],
    [() => play({ ...pos, bidder: 3, plays: [[3, 21], [0, 9]] }), /play 1: seat 0 must follow suit/],
    [() => play({ ...pos, plays: [[0, 27], [1, 0], [2, 1], [3, 2]] }), /no deal of the unseen tiles fits/],
    [
      () => play({ ...pos, plays: [[0, 27], [1, 0], [2, 21], [3, 22], [0, 26], [1, 23]] }),
      /play 5: seat 1 already failed to follow this suit/,
    ],
  ];
  for (const [call, message] of refused) assert.throws(call, message);
  // A refusal leaves the module working.
  assert.equal(play(pos).forced, false);
});
