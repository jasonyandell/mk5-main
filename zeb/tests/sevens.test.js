// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: MIT

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { chooseBid, initSync, sevens, sevensForecast } from '../index.js';

initSync({ module: readFileSync(new URL('../pkg/zeb_bg.wasm', import.meta.url)) });

test('Sevens is marks only and wins every tie on lead', () => {
  const hand = [13, 17, 22, 9, 12, 16, 21];
  const entry = sevensForecast(hand);
  assert.deepEqual(entry.pmake, [...Array(12).fill(0), 1]);
  assert.deepEqual(chooseBid([entry], { need: 30 }), { bid: 42, decl: 11, pmake: 1 });
  assert.throws(() => sevens(hand.slice(1)), /7 tiles/);
  assert.throws(() => sevens([...hand.slice(1), 17]), /twice/);
  assert.throws(() => sevens([...hand.slice(1), 256]), /27/);
});
