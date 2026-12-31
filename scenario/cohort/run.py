"""One seed of one match. argv: spec A, spec B, base seed, games, out file."""
import json, sys, time
from pathlib import Path
from arena.cli import parse_bidder
from arena.match import ArenaConfig, game_rows, run_match
from arena.walt_play import parse_walt_spec

class Clocked:
    """The player, its own wall time, node count and decisions."""
    def __init__(self, p): self.p, self.s, self.nodes, self.n = p, 0.0, 0, 0
    def __getattr__(self, k): return getattr(self.p, k)
    def __repr__(self): return repr(self.p)
    def choose(self, states, *a, **k):
        t = time.perf_counter(); out = self.p.choose(states, *a, **k)
        self.s += time.perf_counter() - t; self.nodes += self.p.walt.nodes; self.n += len(states)
        return out

sa, sb, seed, games, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
a, b = Clocked(parse_walt_spec(sa)), Clocked(parse_walt_spec(sb))
bid = parse_bidder("bid30", device="cpu", gus_adapter=None)
r = run_match(bid_a=bid, bid_b=bid, play_a=a, play_b=b, n_games=games, cfg=ArenaConfig(base_seed=seed), verbose=False)
out.parent.mkdir(parents=True, exist_ok=True)
cost = {k: dict(seconds=p.s, nodes=p.nodes, decisions=p.n) for k, p in (("a", a), ("b", b))}
out.write_text(json.dumps(dict(a=sa, b=sb, seed=seed, rows=game_rows(r), cost=cost)))
print(cost)
