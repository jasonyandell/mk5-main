#!/usr/bin/env tsx

import { spawnSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';

import { Room } from '../src/server/Room';
import { createExecutionContext } from '../src/game/types/execution';
import type { Domino, GameAction, GameState, LedSuit, Play, TrumpSelection } from '../src/game/types';
import type { GameConfig } from '../src/game/types/config';
import type { GameView, ValidAction } from '../src/multiplayer/types';
import { buildCapabilities } from '../src/multiplayer/capabilities';
import { createDominoes, getDominoPoints } from '../src/game/core/dominoes';
import { getTrumpDisplay, getSuitName } from '../src/game/game-terms';

type Seat = 'P0' | 'P1' | 'P2' | 'P3';

interface SessionFile {
  version: 1;
  createdAt: string;
  updatedAt: string;
  goal: string;
  bid: {
    player: 0;
    type: 'points';
    value: number;
  };
  trump: TrumpSelection;
  config: GameConfig;
  actions: GameAction[];
  notes: string[];
}

const DEFAULT_PATH = 'scratch/42-table/session.json';
const SEATS: Seat[] = ['P0', 'P1', 'P2', 'P3'];
const Q_VALUES = Array.from({ length: 85 }, (_value, index) => index - 42);
const BURL_DOMINOES = Array.from({ length: 28 }, (_value, id) => {
  let remaining = id;
  for (let high = 0; high <= 6; high += 1) {
    if (remaining <= high) {
      return { id, high, low: remaining, label: `${high}-${remaining}` };
    }
    remaining -= high + 1;
  }
  throw new Error(`Invalid Burl domino id ${id}`);
});
const BURL_ID_BY_LABEL = new Map(BURL_DOMINOES.map((domino) => [domino.label, domino.id]));

function usage(): never {
  console.error(`Usage:
  npx tsx scripts/fair-42-table.ts new [--path PATH] [--seed N] [--bid N] [--trump fives]
  npx tsx scripts/fair-42-table.ts packet --seat P1 [--path PATH]
  npx tsx scripts/fair-42-table.ts tool --seat P1 --name legal_plays [--args JSON] [--path PATH]
  npx tsx scripts/fair-42-table.ts play --seat P1 --domino 6-4 [--reason TEXT] [--path PATH]
  npx tsx scripts/fair-42-table.ts play --seat P1 --domino 25 [--reason TEXT] [--path PATH]
  npx tsx scripts/fair-42-table.ts agree --seat P0 --kind trick [--path PATH]
  npx tsx scripts/fair-42-table.ts summary [--path PATH]

Seats P1/P2/P3 receive filtered Room views. P0 is the human cheater/referee view.
Dominoes may be referenced as table labels (6-4) or Burl integer ids (25).`);
  process.exit(2);
}

function parseArgs(argv: string[]) {
  const out: Record<string, string | boolean> = {};
  const rest: string[] = [];

  for (let i = 0; i < argv.length; i += 1) {
    const item = argv[i];
    if (!item) continue;

    if (!item.startsWith('--')) {
      rest.push(item);
      continue;
    }

    const key = item.slice(2);
    const next = argv[i + 1];
    if (!next || next.startsWith('--')) {
      out[key] = true;
    } else {
      out[key] = next;
      i += 1;
    }
  }

  return { options: out, rest };
}

function optionString(options: Record<string, string | boolean>, key: string, fallback?: string): string | undefined {
  const value = options[key];
  if (typeof value === 'string') return value;
  return fallback;
}

function optionNumber(options: Record<string, string | boolean>, key: string, fallback: number): number {
  const raw = optionString(options, key);
  if (raw === undefined) return fallback;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed)) {
    throw new Error(`--${key} must be a number`);
  }
  return parsed;
}

function resolvePath(options: Record<string, string | boolean>): string {
  return resolve(optionString(options, 'path', DEFAULT_PATH)!);
}

function parseSeat(value: string | undefined): Seat {
  if (!value || !SEATS.includes(value as Seat)) {
    throw new Error(`--seat must be one of ${SEATS.join(', ')}`);
  }
  return value as Seat;
}

function seatIndex(seat: Seat): 0 | 1 | 2 | 3 {
  return Number(seat.slice(1)) as 0 | 1 | 2 | 3;
}

function playerId(seat: Seat): string {
  return `player-${seatIndex(seat)}`;
}

function partnerOf(seat: Seat): Seat {
  return seat === 'P0' ? 'P2' : seat === 'P2' ? 'P0' : seat === 'P1' ? 'P3' : 'P1';
}

function parseTrump(raw: string): TrumpSelection {
  const normalized = raw.toLowerCase().replace(/_/g, '-');
  const suitMap: Record<string, number> = {
    blanks: 0,
    blank: 0,
    aces: 1,
    ace: 1,
    ones: 1,
    one: 1,
    deuces: 2,
    deuce: 2,
    twos: 2,
    two: 2,
    tres: 3,
    threes: 3,
    three: 3,
    fours: 4,
    four: 4,
    fives: 5,
    five: 5,
    sixes: 6,
    six: 6
  };

  if (normalized === 'doubles') return { type: 'doubles' };
  if (normalized === 'no-trump' || normalized === 'notrump') return { type: 'no-trump' };

  const suit = suitMap[normalized];
  if (suit !== undefined) {
    return { type: 'suit', suit: suit as 0 | 1 | 2 | 3 | 4 | 5 | 6 };
  }

  throw new Error(`Unsupported trump "${raw}" for the first fair-table hand`);
}

function dominoLabel(domino: Domino | undefined): string {
  if (!domino) return 'unknown';
  return `${domino.high}-${domino.low}`;
}

function normalizeDominoLabel(raw: string): string {
  const parts = raw.trim().split('-').map((part) => Number(part));
  if (parts.length !== 2 || parts.some((part) => !Number.isInteger(part) || part < 0 || part > 6)) {
    throw new Error(`Invalid domino label "${raw}"`);
  }
  const [first, second] = parts as [number, number];
  const high = Math.max(first, second);
  const low = Math.min(first, second);
  return `${high}-${low}`;
}

function burlDominoIdFromLabel(label: string): number {
  const normalized = normalizeDominoLabel(label);
  const id = BURL_ID_BY_LABEL.get(normalized);
  if (id === undefined) throw new Error(`No Burl domino id for ${label}`);
  return id;
}

function burlDominoIdFromDomino(domino: Domino): number {
  return burlDominoIdFromLabel(dominoLabel(domino));
}

function labelFromBurlDominoId(id: number): string {
  const domino = BURL_DOMINOES[id];
  if (!domino) throw new Error(`Burl domino id out of range: ${id}`);
  return domino.label;
}

function resolveDominoRef(raw: string | number): { label: string; burlId: number } {
  const text = String(raw).trim();
  if (/^\d+$/.test(text)) {
    const burlId = Number(text);
    return { label: labelFromBurlDominoId(burlId), burlId };
  }

  const label = normalizeDominoLabel(text);
  return { label, burlId: burlDominoIdFromLabel(label) };
}

function dominoSummary(domino: Domino) {
  const label = dominoLabel(domino);
  return {
    label,
    burlId: burlDominoIdFromLabel(label)
  };
}

function dominoSummaryWithPoints(domino: Domino) {
  return {
    ...dominoSummary(domino),
    points: getDominoPoints(domino)
  };
}

function ledSuitDisplay(suit: number | undefined, trump: TrumpSelection): string | undefined {
  if (suit === undefined || suit < 0) return undefined;
  if (suit === 7) return `${getTrumpDisplay(trump, { lowercase: true })} trump`;
  return getSuitName(suit as LedSuit, { lowercase: true });
}

function actionDominoId(action: GameAction): string | undefined {
  return action.type === 'play' ? String(action.dominoId) : undefined;
}

function readSession(path: string): SessionFile {
  return JSON.parse(readFileSync(path, 'utf8')) as SessionFile;
}

function writeSession(path: string, session: SessionFile): void {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, `${JSON.stringify(session, null, 2)}\n`);
}

function configureSessions(room: Room): void {
  for (const seat of SEATS) {
    const index = seatIndex(seat);
    const capabilities = seat === 'P0'
      ? buildCapabilities().actAsPlayer(0).observeHands('all').build()
      : buildCapabilities().actAsPlayer(index).observeHands([index]).build();

    const result = room.joinPlayer({
      playerId: playerId(seat),
      playerIndex: index,
      controlType: seat === 'P0' ? 'human' : 'ai',
      isConnected: true,
      name: seat,
      capabilities
    });

    if (!result.success) {
      throw new Error(result.error);
    }
  }
}

function buildRoom(session: SessionFile): Room {
  const room = new Room(session.config, () => {});
  configureSessions(room);

  for (const action of session.actions) {
    const actor = 'player' in action ? `player-${action.player}` : 'player-0';
    const result = room.executeAction(actor, action);
    if (!result.success) {
      throw new Error(`Could not replay ${JSON.stringify(action)}: ${result.error}`);
    }
  }

  return room;
}

function createStartedSession(seed: number, bid: number, trump: TrumpSelection): SessionFile {
  const config: GameConfig = {
    playerTypes: ['human', 'ai', 'ai', 'ai'],
    shuffleSeed: seed
  };
  const session: SessionFile = {
    version: 1,
    createdAt: new Date().toISOString(),
    updatedAt: new Date().toISOString(),
    goal: 'Play one fair, coherent 42 hand with human P0 and three agent seats.',
    bid: {
      player: 0,
      type: 'points',
      value: bid
    },
    trump,
    config,
    actions: [],
    notes: [
      'Bidding is scripted for the pilot: P0 bids, P1/P2/P3 pass, P0 names trump.'
    ]
  };

  const opening: GameAction[] = [
    { type: 'bid', player: 0, bid: 'points', value: bid },
    { type: 'pass', player: 1 },
    { type: 'pass', player: 2 },
    { type: 'pass', player: 3 },
    { type: 'select-trump', player: 0, trump }
  ];

  const room = new Room(config, () => {});
  configureSessions(room);
  for (const action of opening) {
    const actor = 'player' in action ? `player-${action.player}` : 'player-0';
    const result = room.executeAction(actor, action);
    if (!result.success) {
      throw new Error(`Opening action rejected: ${JSON.stringify(action)}: ${result.error}`);
    }
    session.actions.push(action);
  }

  return session;
}

function publicTrick(trick: Play[]) {
  return trick.map((play) => ({
    seat: `P${play.player}`,
    domino: dominoSummary(play.domino)
  }));
}

function completedTricks(state: GameState) {
  return state.tricks.map((trick, index) => ({
    trick: index + 1,
    winner: trick.winner === undefined ? undefined : `P${trick.winner}`,
    points: trick.points,
    ledSuit: ledSuitDisplay(trick.ledSuit, state.trump),
    plays: publicTrick(trick.plays)
  }));
}

function pendingTrickSummary(state: GameState, config: GameConfig) {
  if (state.currentTrick.length !== 4) return undefined;
  const ctx = createExecutionContext(config);
  const winner = ctx.rules.calculateTrickWinner(state, state.currentTrick);
  const points = state.currentTrick.reduce((sum, play) => sum + getDominoPoints(play.domino), 1);
  return {
    status: 'complete_pending_agree',
    winner: `P${winner}`,
    points,
    awaiting: 'P0 agree-trick'
  };
}

function publicBoard(state: GameState, config: GameConfig) {
  const pendingTrick = pendingTrickSummary(state, config);
  return {
    phase: state.phase,
    currentPlayer: `P${state.currentPlayer}`,
    dealer: `P${state.dealer}`,
    bid: state.currentBid.type === 'points'
      ? `${state.currentBid.value} by P${state.currentBid.player}`
      : state.currentBid.type,
    winningBidder: state.winningBidder < 0 ? undefined : `P${state.winningBidder}`,
    biddingTeam: state.winningBidder < 0 ? undefined : state.players[state.winningBidder]?.teamId,
    trump: getTrumpDisplay(state.trump, { lowercase: true }),
    ledSuit: ledSuitDisplay(state.currentSuit, state.trump),
    currentTrickStatus: pendingTrick
      ? pendingTrick.status
      : state.currentTrick.length === 0 ? 'empty' : 'in_progress',
    currentTrick: publicTrick(state.currentTrick),
    pendingTrick,
    completedTricks: completedTricks(state),
    currentHandPoints: state.teamScores,
    teamMarks: state.teamMarks
  };
}

function visibleHand(view: GameView, seat: Seat) {
  const index = seatIndex(seat);
  const hand = view.state.players[index]?.hand ?? [];
  const legalPlayIds = new Set(
    view.validActions
      .filter((valid) => valid.action.type === 'play')
      .map((valid) => String((valid.action as { dominoId: string }).dominoId))
  );
  return hand.map((domino) => {
    const meta = view.derived.handDominoMeta.find((item) => item.dominoId === String(domino.id));
    return {
      ...dominoSummary(domino),
      ...(meta ? {
        canPlayNow: legalPlayIds.has(String(domino.id)),
        isTrump: meta.isTrump,
        canFollowCurrentSuit: meta.canFollow,
        hint: legalPlayIds.has(String(domino.id)) ? meta.tooltipHint : ''
      } : {})
    };
  });
}

function visiblePlayers(view: GameView) {
  return view.state.players.map((player, index) => ({
    seat: `P${index}`,
    team: player.teamId,
    handCount: player.handCount,
    hand: player.hand.map(dominoSummary)
  }));
}

function playActions(view: GameView) {
  return view.validActions
    .filter((valid) => valid.action.type === 'play')
    .map((valid) => {
      const dominoId = actionDominoId(valid.action)!;
      const playerHand = view.state.players[(valid.action as { player: number }).player]?.hand ?? [];
      const domino = playerHand.find((item) => String(item.id) === dominoId);
      const meta = view.derived.handDominoMeta.find((item) => item.dominoId === dominoId);
      return {
        action: valid.label,
        domino: domino ? dominoSummary(domino) : {
          label: dominoId,
          burlId: undefined
        },
        ...(meta ? {
          isTrump: meta.isTrump,
          canFollow: meta.canFollow,
          hint: meta.tooltipHint
        } : {})
      };
    });
}

function makePacket(session: SessionFile, room: Room, seat: Seat, path = DEFAULT_PATH) {
  const view = room.getView(playerId(seat));
  const state = room.getState().coreState;
  const index = seatIndex(seat);
  const teamRole = state.players[index]?.teamId === state.players[0]?.teamId ? 'offense' : 'defense';
  const legal = playActions(view);
  const hand = visibleHand(view, seat);
  const labelExampleIds = (legal.length > 0
    ? legal.map((play) => play.domino.burlId ?? play.domino.label)
    : hand.map((domino) => domino.burlId)
  ).join(',');
  const p0ValidActions = room.getView(playerId('P0')).validActions;
  const consensusAction = p0ValidActions.find((valid) =>
    valid.action.type === 'agree-trick' || valid.action.type === 'agree-score'
  );
  const consensusGate = consensusAction ? {
    seat: 'P0',
    kind: consensusAction.action.type === 'agree-score' ? 'score' : 'trick',
    action: consensusAction.action.type,
    command: `npx tsx scripts/fair-42-table.ts agree --path ${path} --seat P0 --kind ${consensusAction.action.type === 'agree-score' ? 'score' : 'trick'}`
  } : undefined;

  return {
    kind: 'fair_42_start_or_turn_packet',
    goal: session.goal,
    champagneGate: 'One coherent 7-domino hand played to completion with fair visibility and usable friction traces.',
    seat,
    partner: partnerOf(seat),
    teamRole,
    bid: `P0 bid ${session.bid.value}`,
    trump: getTrumpDisplay(session.trump, { lowercase: true }),
    public: publicBoard(state, session.config),
    consensusGate,
    communicationPolicy: {
      tableTalk: 'public-only, one short off-turn sentence, no tool call, uncertain language, no partner directives',
      privateThoughts: 'seat-private/referee-only thoughts may use your hand and private tool results; never rebroadcast them'
    },
    tableTalkAllowedNow: state.phase === 'playing' && state.currentPlayer !== index,
    visiblePlayers: visiblePlayers(view),
    hand,
    legalPlays: legal,
    validActions: view.validActions.map((valid) => ({
      label: valid.label,
      action: valid.action
    })),
    toolSurface: [
      'legal_plays',
      'state_brief',
      'board_snapshot',
      'play_brief',
      'trick_winner_if',
      'what_beats_what',
      'eq_outcome_distribution',
      'what_would_change_my_mind',
      'contract_progress',
      'count_dominoes_remaining',
      'domino_labels'
    ],
    toolDescriptions: {
      legal_plays: 'Legal moves from your filtered seat view.',
      state_brief: 'Public board, your visible hand, and legal plays.',
      board_snapshot: 'Public-only board state.',
      play_brief: 'Probe one legal play: trick effect and immediate outcome context.',
      trick_winner_if: 'Ask who would be winning/win if you played one legal domino.',
      what_beats_what: 'Rules/rank explanation for one visible domino.',
      eq_outcome_distribution: 'Fair aggregate Q distribution for one legal play, with modes, histogram, and spike drivers.',
      what_would_change_my_mind: 'For one legal play, ranks relative-seat unseen assumptions by how much they shift E[Q]. Use this for threat dominoes and belief targets.',
      contract_progress: 'Bid, points banked, points still needed, and set margin.',
      count_dominoes_remaining: 'Count dominoes marked known-or-played vs unseen from your seat.',
      domino_labels: 'Translate visible Burl ids or labels into compact domino labels.'
    },
    socialProtocol: {
      onEveryMove: 'Return a short table_reaction before acking or moving.',
      publicRule: 'public text must be table-safe: no private hand contents, no covert partner signals, no hidden-state claims.',
      privateRule: 'private_to_referee can include inside thoughts based on your hand, public play, and tool results; the referee does not rebroadcast it.'
    },
    readFirst: [
      'wiki/AGENTS.md',
      'wiki/entities/burl.md',
      'wiki/topics/tool-orchestration.md',
      'wiki/topics/rules-as-tools.md',
      '.agents/skills/forty-two-table-player/SKILL.md'
    ],
    messageExamples: {
      askTool: `python .agents/skills/forty-two-table-player/scripts/send_message.py tool --seat ${seat} --name legal_plays`,
      askEq: `python .agents/skills/forty-two-table-player/scripts/send_message.py eq --seat ${seat} --play BURL_ID_OR_LABEL --samples 10`,
      askMind: `python .agents/skills/forty-two-table-player/scripts/send_message.py mind --seat ${seat} --play BURL_ID_OR_LABEL --samples 5 --top-k 5`,
      askLabels: `python .agents/skills/forty-two-table-player/scripts/send_message.py labels --seat ${seat} --ids ${labelExampleIds || 'VISIBLE_DOMINO_ID'}`,
      talk: `python .agents/skills/forty-two-table-player/scripts/send_message.py --seat ${seat} --to table talk --trigger "after last play" --public-basis "public fact" --text "short uncertain thought"`,
      thought: `python .agents/skills/forty-two-table-player/scripts/send_message.py --seat ${seat} --to self thought --basis "private hand + public board" --text "private reasoning"`,
      move: `python .agents/skills/forty-two-table-player/scripts/send_message.py move --seat ${seat} --domino DOMINO_LABEL_OR_BURL_ID --reason "short reason"`
    }
  };
}

function allowedLabelMap(view: GameView, state: GameState, seat: Seat): Map<string, Domino> {
  const allowed = new Map<string, Domino>();
  const add = (domino: Domino) => {
    allowed.set(String(domino.id), domino);
    allowed.set(dominoLabel(domino), domino);
    allowed.set(String(burlDominoIdFromDomino(domino)), domino);
  };

  for (const domino of view.state.players[seatIndex(seat)]?.hand ?? []) {
    add(domino);
  }
  for (const play of state.currentTrick) {
    add(play.domino);
  }
  for (const trick of state.tricks) {
    for (const play of trick.plays) {
      add(play.domino);
    }
  }
  for (const legal of playActions(view)) {
    const handDomino = view.state.players[seatIndex(seat)]?.hand.find((domino) => dominoLabel(domino) === legal.domino.label);
    if (handDomino) add(handDomino);
  }

  if (seat === 'P0') {
    for (const player of state.players) {
      for (const domino of player.hand) {
        add(domino);
      }
    }
  }

  return allowed;
}

function parseToolArgs(raw: string | undefined): Record<string, unknown> {
  if (!raw) return {};
  const parsed = JSON.parse(raw);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('--args must be a JSON object');
  }
  return parsed as Record<string, unknown>;
}

function argString(args: Record<string, unknown>, names: string[]): string | undefined {
  for (const name of names) {
    const value = args[name];
    if (typeof value === 'string') return value;
    if (typeof value === 'number') return String(value);
  }
  return undefined;
}

function argStringList(args: Record<string, unknown>, names: string[]): string[] {
  for (const name of names) {
    const value = args[name];
    if (Array.isArray(value)) return value.map(String);
    if (typeof value === 'string') return value.split(',').map((part) => part.trim()).filter(Boolean);
  }
  return [];
}

function argNumber(args: Record<string, unknown>, names: string[], fallback: number): number {
  for (const name of names) {
    const value = args[name];
    if (typeof value === 'number' && Number.isFinite(value)) return value;
    if (typeof value === 'string' && value.trim()) {
      const parsed = Number(value);
      if (Number.isFinite(parsed)) return parsed;
    }
  }
  return fallback;
}

function argBoolean(args: Record<string, unknown>, names: string[], fallback: boolean): boolean {
  for (const name of names) {
    const value = args[name];
    if (typeof value === 'boolean') return value;
    if (typeof value === 'string') {
      if (value.toLowerCase() === 'true') return true;
      if (value.toLowerCase() === 'false') return false;
    }
  }
  return fallback;
}

function argEnumerate(args: Record<string, unknown>): 'auto' | boolean {
  const value = args.enumerate;
  if (value === true || value === false || value === 'auto') return value;
  if (typeof value === 'string') {
    if (value.toLowerCase() === 'true') return true;
    if (value.toLowerCase() === 'false') return false;
  }
  return 'auto';
}

function findDominoByRef(state: GameState, ref: string | number): Domino | undefined {
  const resolved = resolveDominoRef(ref);
  const allVisible = [
    ...createDominoes(),
    ...state.players.flatMap((player) => player.hand),
    ...state.currentTrick.map((play) => play.domino),
    ...state.tricks.flatMap((trick) => trick.plays.map((play) => play.domino))
  ];
  return allVisible.find((domino) => dominoLabel(domino) === resolved.label);
}

function declIdForTrump(trump: TrumpSelection): number {
  if (trump.type === 'suit') return trump.suit ?? 0;
  if (trump.type === 'doubles') return 7;
  if (trump.type === 'no-trump') return 9;
  throw new Error(`Burl eq_outcome_distribution does not support trump ${JSON.stringify(trump)}`);
}

function playHistoryBurlIds(actions: GameAction[]): Array<[number, number]> {
  return actions.flatMap((action) => {
    if (action.type !== 'play') return [];
    return [[action.player, burlDominoIdFromLabel(action.dominoId)] as [number, number]];
  });
}

function buildFairBurlHands(state: GameState, seat: Seat): number[][] {
  const me = seatIndex(seat);
  const played = new Set(playHistoryBurlIds(state.actionHistory).map(([, domino]) => domino));
  const myHand = state.players[me]?.hand.map(burlDominoIdFromDomino) ?? [];
  const myHandSet = new Set(myHand);
  const pool = BURL_DOMINOES
    .map((domino) => domino.id)
    .filter((id) => !played.has(id) && !myHandSet.has(id));

  let offset = 0;
  return state.players.map((player, index) => {
    if (index === me) return myHand;
    const count = player.hand.length;
    const placeholders = pool.slice(offset, offset + count);
    offset += count;
    return placeholders;
  });
}

function buildFairBurlState(state: GameState, seat: Seat) {
  const currentTrick = state.currentTrick.map((play) => burlDominoIdFromDomino(play.domino));
  return {
    hands: buildFairBurlHands(state, seat),
    played: playHistoryBurlIds(state.actionHistory).map(([, domino]) => domino),
    play_history: playHistoryBurlIds(state.actionHistory),
    current_trick: currentTrick,
    leader: state.currentTrick[0]?.player ?? state.currentPlayer,
    decl_id: declIdForTrump(state.trump),
    bidder: state.winningBidder >= 0 ? state.winningBidder : 0
  };
}

function outcomeHistogram(pdfBins: number[]) {
  return pdfBins.map((probability, index) => ({
    q: Q_VALUES[index],
    probability
  }));
}

function runEqOutcomeDistribution(state: GameState, seat: Seat, play: number, args: Record<string, unknown>) {
  const payload = {
    state: buildFairBurlState(state, seat),
    play,
    n_samples: argNumber(args, ['n_samples', 'samples'], 10),
    enumerate: argEnumerate(args),
    suggest_counterfactuals: argBoolean(args, ['suggest_counterfactuals', 'suggestCounterfactuals'], true),
    include_spike_drivers: argBoolean(args, ['include_spike_drivers', 'includeSpikeDrivers'], true)
  };

  const result = spawnSync(process.env.PYTHON ?? 'python3', ['scripts/fair_42_eq_bridge.py'], {
    cwd: process.cwd(),
    input: JSON.stringify(payload),
    encoding: 'utf8',
    maxBuffer: 50 * 1024 * 1024
  });

  if (result.error) throw result.error;
  if (result.status !== 0) {
    const stderr = result.stderr.trim();
    const stdout = result.stdout.trim();
    throw new Error(`eq_outcome_distribution bridge failed: ${stderr || stdout || `exit ${result.status}`}`);
  }

  const parsed = JSON.parse(result.stdout) as Record<string, unknown>;
  const pdfBins = Array.isArray(parsed.pdf_bins) ? parsed.pdf_bins.map(Number) : [];
  return {
    ...parsed,
    q_values: Q_VALUES,
    histogram: outcomeHistogram(pdfBins)
  };
}

function runWhatWouldChangeMyMind(state: GameState, seat: Seat, play: number, args: Record<string, unknown>) {
  const payload = {
    tool: 'what_would_change_my_mind',
    state: buildFairBurlState(state, seat),
    play,
    n_samples_per_probe: argNumber(args, ['n_samples_per_probe', 'samples'], 5),
    top_k: argNumber(args, ['top_k', 'topK'], 5)
  };

  const result = spawnSync(process.env.PYTHON ?? 'python3', ['scripts/fair_42_eq_bridge.py'], {
    cwd: process.cwd(),
    input: JSON.stringify(payload),
    encoding: 'utf8',
    maxBuffer: 50 * 1024 * 1024
  });

  if (result.error) throw result.error;
  if (result.status !== 0) {
    const stderr = result.stderr.trim();
    const stdout = result.stdout.trim();
    throw new Error(`what_would_change_my_mind bridge failed: ${stderr || stdout || `exit ${result.status}`}`);
  }

  const parsed = JSON.parse(result.stdout) as Record<string, unknown>;
  const assumptions = Array.isArray(parsed.assumptions) ? parsed.assumptions.map((item) => {
    const assumption = item as Record<string, unknown>;
    const holds = Number(assumption.holds);
    const domino = Number.isFinite(holds)
      ? BURL_DOMINOES.find((entry) => entry.id === holds)
      : undefined;
    return {
      ...assumption,
      domino: domino ? { label: domino.label, burlId: domino.id } : undefined
    };
  }) : [];

  return {
    ...parsed,
    assumptions
  };
}

function toolResult(session: SessionFile, room: Room, seat: Seat, name: string, args: Record<string, unknown>) {
  const view = room.getView(playerId(seat));
  const state = room.getState().coreState;
  const publicState = publicBoard(state, session.config);
  const labels = allowedLabelMap(view, state, seat);

  if (name === 'legal_plays') {
    return { tool: name, seat, legalPlays: playActions(view) };
  }

  if (name === 'state_brief') {
    return {
      tool: name,
      seat,
      brief: {
        public: publicState,
        hand: visibleHand(view, seat),
        legalPlays: playActions(view)
      }
    };
  }

  if (name === 'board_snapshot') {
    return { tool: name, seat, public: publicState };
  }

  if (name === 'domino_labels') {
    const ids = argStringList(args, ['ids', 'domino_ids', 'dominoIds']);
    return {
      tool: name,
      seat,
      labels: ids.map((id) => {
        const domino = labels.get(id);
        return domino
          ? { requested: id, visible: true, ...dominoSummary(domino) }
          : { id, visible: false, note: 'Not visible from this seat packet/tool context.' };
      })
    };
  }

  if (name === 'contract_progress') {
    const bidder = state.winningBidder;
    const biddingTeam = bidder >= 0 ? state.players[bidder]?.teamId : undefined;
    const bidValue = state.currentBid.value ?? session.bid.value;
    const biddingPoints = biddingTeam === undefined ? 0 : state.teamScores[biddingTeam];
    const defenseTeam = biddingTeam === 0 ? 1 : 0;
    return {
      tool: name,
      seat,
      bid: state.currentBid,
      trump: getTrumpDisplay(state.trump, { lowercase: true }),
      biddingTeam,
      biddingPoints,
      pointsNeededByBidder: Math.max(0, bidValue - biddingPoints),
      defensePoints: state.teamScores[defenseTeam],
      pointsNeededByDefenseToSet: Math.max(0, 43 - bidValue - state.teamScores[defenseTeam]),
      completedTricks: state.tricks.length,
      totalHandPointsAccountedFor: state.teamScores[0] + state.teamScores[1]
    };
  }

  if (name === 'count_dominoes_remaining') {
    const knownIds = new Set<string>();
    for (const domino of view.state.players[seatIndex(seat)]?.hand ?? []) knownIds.add(String(domino.id));
    for (const play of state.currentTrick) knownIds.add(String(play.domino.id));
    for (const trick of state.tricks) {
      for (const play of trick.plays) knownIds.add(String(play.domino.id));
    }

    const countDominoes = createDominoes()
      .filter((domino) => getDominoPoints(domino) > 0)
      .map((domino) => ({
        ...dominoSummaryWithPoints(domino),
        locationFromSeat: knownIds.has(String(domino.id)) ? 'known-or-played' : 'unseen'
      }));

    return { tool: name, seat, countDominoes };
  }

  if (name === 'what_beats_what') {
    const dominoId = argString(args, ['domino_id', 'dominoId', 'play']);
    if (!dominoId) throw new Error('what_beats_what requires domino_id');
    const domino = findDominoByRef(state, dominoId);
    if (!domino) throw new Error(`Unknown domino_id ${dominoId}`);
    const ctx = createExecutionContext(session.config);
    const ledSuit = state.currentSuit >= 0 ? state.currentSuit as LedSuit : undefined;
    return {
      tool: name,
      seat,
      domino: dominoSummary(domino),
      trump: getTrumpDisplay(state.trump, { lowercase: true }),
      ledSuit: ledSuitDisplay(ledSuit, state.trump),
      isTrump: ctx.rules.isTrump(state, domino),
      suits: ctx.rules.suitsWithTrump(state, domino).map((suit) => ledSuitDisplay(suit, state.trump)),
      canFollowCurrentSuit: ledSuit === undefined ? undefined : ctx.rules.canFollow(state, ledSuit, domino),
      rankInCurrentTrick: ledSuit === undefined ? undefined : ctx.rules.rankInTrick(state, ledSuit, domino)
    };
  }

  if (name === 'eq_outcome_distribution') {
    const playRef = argString(args, ['play', 'domino_id', 'dominoId']);
    if (!playRef) throw new Error('eq_outcome_distribution requires play or domino_id');
    const resolved = resolveDominoRef(playRef);
    const legal = findLegalPlay(view, resolved.label);
    if (!legal) {
      return {
        tool: name,
        seat,
        play: { requested: playRef, ...resolved },
        legal: false,
        reason: 'That domino is not a legal play from this filtered seat view.'
      };
    }

    const outcome = runEqOutcomeDistribution(state, seat, resolved.burlId, args);
    return {
      tool: name,
      seat,
      play: { ...resolved, tableId: resolved.label },
      legal: true,
      note: 'Fair broker result: aggregate distribution only; no sampled worlds or hidden hands are returned.',
      outcome
    };
  }

  if (name === 'what_would_change_my_mind') {
    const playRef = argString(args, ['play', 'domino_id', 'dominoId']);
    if (!playRef) throw new Error('what_would_change_my_mind requires play or domino_id');
    const resolved = resolveDominoRef(playRef);
    const legal = findLegalPlay(view, resolved.label);
    if (!legal) {
      return {
        tool: name,
        seat,
        play: { requested: playRef, ...resolved },
        legal: false,
        reason: 'That domino is not a legal play from this filtered seat view.'
      };
    }

    return {
      tool: name,
      seat,
      play: { ...resolved, tableId: resolved.label },
      legal: true,
      note: 'Fair broker result: ranks relative-seat unseen assumptions by E[Q] shift; no actual hidden hands are returned.',
      result: runWhatWouldChangeMyMind(state, seat, resolved.burlId, args)
    };
  }

  if (name === 'trick_winner_if' || name === 'play_brief') {
    const dominoId = argString(args, ['domino_id', 'dominoId', 'play']);
    if (!dominoId) throw new Error(`${name} requires domino_id or play`);
    const resolved = resolveDominoRef(dominoId);
    const legal = findLegalPlay(view, resolved.label);
    if (!legal) {
      return {
        tool: name,
        seat,
        domino: { requested: dominoId, ...resolved },
        legal: false,
        reason: 'That domino is not a legal play from this filtered seat view.'
      };
    }

    const beforeTricks = state.tricks.length;
    const probe = buildRoom(session);
    const result = probe.executeAction(playerId(seat), legal.action);
    if (!result.success) throw new Error(result.error);
    const after = probe.getState().coreState;
    const completed = after.tricks.length > beforeTricks;
    const lastTrick = completed ? after.tricks[after.tricks.length - 1] : undefined;
    const ctx = createExecutionContext(session.config);
    const currentWinner = after.currentTrick.length > 0
      ? ctx.rules.calculateTrickWinner(after, after.currentTrick)
      : undefined;
    const domino = findDominoByRef(state, resolved.label);

    return {
      tool: name,
      seat,
      domino: domino ? dominoSummary(domino) : { label: dominoId, burlId: undefined },
      legal: true,
      wouldCompleteTrick: completed,
      trickWinner: completed
        ? (lastTrick?.winner === undefined ? undefined : `P${lastTrick.winner}`)
        : (currentWinner === undefined ? undefined : `P${currentWinner}`),
      trickPoints: completed ? lastTrick?.points : undefined,
      resultingPublic: publicBoard(after, session.config)
    };
  }

  throw new Error(`Unknown tool "${name}"`);
}

function findLegalPlay(view: GameView, dominoRef: string): ValidAction | undefined {
  const { label } = resolveDominoRef(dominoRef);
  return view.validActions.find((valid) =>
    valid.action.type === 'play' && String(valid.action.dominoId) === label
  );
}

function commandNew(options: Record<string, string | boolean>) {
  const path = resolvePath(options);
  const seed = optionNumber(options, 'seed', 424242);
  const bid = optionNumber(options, 'bid', 30);
  const trump = parseTrump(optionString(options, 'trump', 'fives')!);
  const session = createStartedSession(seed, bid, trump);
  writeSession(path, session);
  const room = buildRoom(session);
  console.log(JSON.stringify({
    ok: true,
    path,
    seed,
    bid,
    trump: getTrumpDisplay(trump, { lowercase: true }),
    summary: publicBoard(room.getState().coreState, session.config)
  }, null, 2));
}

function commandPacket(options: Record<string, string | boolean>) {
  const path = resolvePath(options);
  const seat = parseSeat(optionString(options, 'seat'));
  const session = readSession(path);
  const room = buildRoom(session);
  console.log(JSON.stringify(makePacket(session, room, seat, path), null, 2));
}

function commandTool(options: Record<string, string | boolean>) {
  const path = resolvePath(options);
  const seat = parseSeat(optionString(options, 'seat'));
  const name = optionString(options, 'name');
  if (!name) throw new Error('--name is required');
  const args = parseToolArgs(optionString(options, 'args'));
  const session = readSession(path);
  const room = buildRoom(session);
  console.log(JSON.stringify(toolResult(session, room, seat, name, args), null, 2));
}

function commandPlay(options: Record<string, string | boolean>) {
  const path = resolvePath(options);
  const seat = parseSeat(optionString(options, 'seat'));
  const domino = optionString(options, 'domino');
  if (!domino) throw new Error('--domino is required');

  const session = readSession(path);
  const room = buildRoom(session);
  const view = room.getView(playerId(seat));
  const resolved = resolveDominoRef(domino);
  const legal = findLegalPlay(view, domino);
  if (!legal) {
    throw new Error(`${domino} (${resolved.label}, Burl ${resolved.burlId}) is not a legal play for ${seat}`);
  }

  const result = room.executeAction(playerId(seat), legal.action);
  if (!result.success) {
    throw new Error(result.error);
  }

  session.actions.push(legal.action);
  session.updatedAt = new Date().toISOString();
  const reason = optionString(options, 'reason');
  if (reason) {
    session.notes.push(`${seat} played ${domino}: ${reason}`);
  }
  writeSession(path, session);

  const updated = buildRoom(session);
  console.log(JSON.stringify({
    ok: true,
    seat,
    played: resolved.label,
    burlId: resolved.burlId,
    action: legal.action,
    summary: publicBoard(updated.getState().coreState, session.config)
  }, null, 2));
}

function commandAgree(options: Record<string, string | boolean>) {
  const path = resolvePath(options);
  const seat = parseSeat(optionString(options, 'seat'));
  const kind = optionString(options, 'kind', 'trick');
  const actionType = kind === 'score' ? 'agree-score' : 'agree-trick';

  const session = readSession(path);
  const room = buildRoom(session);
  const view = room.getView(playerId(seat));
  const valid = view.validActions.find((candidate) =>
    candidate.action.type === actionType &&
    'player' in candidate.action &&
    candidate.action.player === seatIndex(seat)
  );

  if (!valid) {
    throw new Error(`${seat} has no valid ${actionType} action`);
  }

  const result = room.executeAction(playerId(seat), valid.action);
  if (!result.success) {
    throw new Error(result.error);
  }

  session.actions.push(valid.action);
  session.updatedAt = new Date().toISOString();
  writeSession(path, session);

  const updated = buildRoom(session);
  console.log(JSON.stringify({
    ok: true,
    seat,
    agreed: actionType,
    action: valid.action,
    summary: publicBoard(updated.getState().coreState, session.config)
  }, null, 2));
}

function commandSummary(options: Record<string, string | boolean>) {
  const path = resolvePath(options);
  const session = readSession(path);
  const room = buildRoom(session);
  const state = room.getState().coreState;
  console.log(JSON.stringify({
    path,
    goal: session.goal,
    actionCount: session.actions.length,
    public: publicBoard(state, session.config),
    p0CheaterHands: room.getView('player-0').state.players.map((player, index) => ({
      seat: `P${index}`,
      hand: player.hand.map(dominoSummary)
    }))
  }, null, 2));
}

function main() {
  const [command, ...argv] = process.argv.slice(2);
  if (!command) usage();

  const { options } = parseArgs(argv);

  switch (command) {
    case 'new':
      commandNew(options);
      break;
    case 'packet':
      commandPacket(options);
      break;
    case 'tool':
      commandTool(options);
      break;
    case 'play':
      commandPlay(options);
      break;
    case 'agree':
      commandAgree(options);
      break;
    case 'summary':
      commandSummary(options);
      break;
    default:
      usage();
  }
}

try {
  main();
} catch (error) {
  console.error(JSON.stringify({
    ok: false,
    error: error instanceof Error ? error.message : String(error)
  }, null, 2));
  process.exit(1);
}
