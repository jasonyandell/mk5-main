"""How often an arm's tile differs from plain Walt's, on positions from plain self-play with
two or more legal tiles, beside the floor: plain Walt reseeded. argv: base seed, games."""
import sys
from arena.cli import parse_bidder
from arena.match import ArenaConfig, run_match
from arena.walt_play import parse_walt_spec

B = "k1,n160,m8"
class Tap:
    def __init__(self, p): self.p, self.seen = p, []
    def __getattr__(self, k): return getattr(self.p, k)
    def choose(self, states, bids, *a, **k):
        self.seen += list(zip(states, bids)); return self.p.choose(states, bids, *a, **k)

tap = Tap(parse_walt_spec(B)); bid = parse_bidder("bid30", device="cpu", gus_adapter=None)
run_match(bid_a=bid, bid_b=bid, play_a=tap, play_b=tap, n_games=int(sys.argv[2]), cfg=ArenaConfig(base_seed=int(sys.argv[1])), verbose=False)
def tiles(spec):
    p = parse_walt_spec(spec); S = [s for s, _ in tap.seen]
    slots = p.choose(S, [b for _, b in tap.seen])
    return [s.hands[(s.trick_leader + len(s.current_trick)) % 4][i] for s, i in zip(S, slots)], p.last_values
base, q0 = tiles(B)
free = [i for i, q in enumerate(q0) if len(q) > 1]
live = [i for i in free if max(q0[i].values()) > min(q0[i].values())]
print("decisions", len(q0), "with a choice", len(free), "where plain values differ", len(live))
for name in ("s=1", "C=1:S", "C=1:F", "C=1:SF"):
    t, q = tiles(B + "," + name.replace("s=1", "s1"))
    diff = sum(t[i] != base[i] for i in free) / len(free)
    dl = sum(t[i] != base[i] for i in live) / len(live)
    shift = sum(sum(q[i].values()) / len(q[i]) - sum(q0[i].values()) / len(q0[i]) for i in free) / len(free)
    gap = lambda q: sum(max(q[i].values()) - min(q[i].values()) for i in free) / len(free)
    print(f"{name:7} tile differs {diff:.3f}  (live {dl:.3f})  mean spread best-worst {gap(q):.3f} (plain {gap(q0):.3f})  mean shift {shift:+.4f}")
