"""Null models (Section 3.4): a random tree and three ways of swapping the destinations of the options."""
import collections
import math
import random

from .measures import compactness_stratum, decision_measures
from .network import contract, nodes_in_loops, reachable

TREES = ("tree", "late", "uniform")
MODELS = TREES + ("degree", "distance", "strict")
# Text that seeds each generator. Changing it changes the random networks, not the method.
_SEED_TEXT = {"tree": "arbol", "late": "late", "uniform": "uniform", "degree": "grados", "distance": "distancia", "strict": "estricto"}


def random_tree(dec, rng):
    """The same decisions, with the same numbers of options, attached in random order at random open ends."""
    sizes = [len(v) for v in dec.values() if v]
    rng.shuffle(sizes)
    tree, open_ends = {0: []}, [0]
    for k in sizes:
        i = rng.randrange(len(open_ends))
        u = open_ends[i]
        open_ends[i] = open_ends[-1]
        open_ends.pop()
        n = len(tree)
        tree[u] = list(range(n, n + k))
        for w in tree[u]:
            tree[w] = []
            open_ends.append(w)
    return tree, 0


def late_tree(dec, first, rng):
    """random_tree that keeps the absence of endings right after the first decision, if the book has none there."""
    decisions = sum(1 for v in dec.values() if v)
    book_has_one = any(not dec[v] for v in dec[first])
    if book_has_one or decisions - 1 < min(len(v) for v in dec.values() if v):
        return random_tree(dec, rng)
    while True:
        tree, root = random_tree(dec, rng)
        if all(tree[v] for v in tree[root]):
            return tree, root


def uniform_tree(dec, rng):
    """One of all the ordered trees with the same numbers of options, each with the same probability (cycle lemma)."""
    sizes = [len(v) for v in dec.values() if v]
    sizes += [0] * (sum(sizes) + 1 - len(sizes))
    rng.shuffle(sizes)
    total = lowest = at = 0
    for i, k in enumerate(sizes):
        total += k - 1
        if total < lowest:
            lowest, at = total, i + 1
    sizes = sizes[at:] + sizes[:at]              # the only rotation that is the preorder of a tree
    tree, pending = {0: []}, []
    for i, k in enumerate(sizes):
        tree[i] = []
        if i:
            parent = pending[-1]
            tree[parent[0]].append(i)
            parent[1] -= 1
            if not parent[1]:
                pending.pop()
        if k:
            pending.append([i, k])
    return tree, 0


def length_class(u, v):
    """Direction and length of a link in pages: 1, 2-3, 4-7, 8-15..."""
    return v > u, int(math.log2(abs(v - u)))


class Rewiring:
    """Swaps destinations between option links of the page network.

    Every page keeps its numbers of incoming and outgoing links, continuations are not touched, every
    page stays reachable, and no more pages than before lose their way to an ending.
    keep_distance: each link keeps its direction and its length class.
    limit_loops: no more pages in loops than in the original.
    """

    def __init__(self, net, start, rng, keep_distance=False, limit_loops=False):
        self.net = {u: set(v) for u, v in net.items()}
        self.start, self.rng, self.keep_distance = start, rng, keep_distance
        self.links = [(u, v) for u in net if len(net[u]) > 1 for v in net[u]]
        self.endings = [u for u in net if not net[u]]
        self.max_loops = nodes_in_loops(net) if limit_loops else None
        self.can_end = self._can_end()
        self.classes = collections.defaultdict(list)
        for i, (u, v) in enumerate(self.links):
            self.classes[length_class(u, v)].append(i)

    def _can_end(self):
        back = collections.defaultdict(list)
        for u in self.net:
            for v in self.net[u]:
                back[v].append(u)
        seen = set(self.endings)
        stack = list(seen)
        while stack:
            for u in back[stack.pop()]:
                if u not in seen:
                    seen.add(u)
                    stack.append(u)
        return len(seen)

    def _valid(self):
        return (len(reachable(self.net, self.start)) == len(self.net) and self._can_end() >= self.can_end
                and (self.max_loops is None or nodes_in_loops(self.net) <= self.max_loops))

    def step(self):
        links, net = self.links, self.net
        i = self.rng.randrange(len(links))
        a, b = links[i]
        if self.keep_distance:
            same = self.classes[length_class(a, b)]
            j = same[self.rng.randrange(len(same))]
        else:
            j = self.rng.randrange(len(links))
        c, d = links[j]
        if a == c or b == d or a == d or c == b or d in net[a] or b in net[c]:
            return
        if self.keep_distance and not length_class(a, d) == length_class(c, b) == length_class(a, b):
            return
        net[a].remove(b); net[a].add(d); net[c].remove(d); net[c].add(b)
        if self._valid():
            links[i], links[j] = (a, d), (c, b)
        else:
            net[a].remove(d); net[a].add(b); net[c].remove(b); net[c].add(d)

    def advance(self, steps):
        for _ in range(steps):
            self.step()
        return {u: sorted(v) for u, v in self.net.items()}


def replicates(net, start, n, name):
    """Measures of n random networks per model: {model: {measure: [n values]}}, and the share of links kept."""
    out = {m: collections.defaultdict(list) for m in MODELS}
    kept = {}

    def add(model, dec, first, pages=None):
        m = decision_measures(dec, first)
        if pages is not None:                    # random trees have decisions but no pages
            m["compactness"], m["stratum"] = compactness_stratum(pages)
        for k, v in m.items():
            out[model][k].append(v)

    dec, first = contract(net, start)
    for model, draw in (("tree", random_tree), ("late", lambda d, r: late_tree(d, first, r)), ("uniform", uniform_tree)):
        rng = random.Random(f"{name}:{_SEED_TEXT[model]}")
        for _ in range(n):
            add(model, *draw(dec, rng))
    for model, keep_distance, limit_loops in (("degree", False, False), ("distance", True, False), ("strict", True, True)):
        chain = Rewiring(net, start, random.Random(f"{name}:{_SEED_TEXT[model]}"), keep_distance, limit_loops)
        size, original, same = len(chain.links), set(chain.links), 0
        chain.advance(40 * size)                 # forget the original network as far as the rules allow
        for _ in range(n):
            g = chain.advance(4 * size)
            same += len(original & set(chain.links)) / size
            add(model, *contract(g, start), pages=g)
        kept[model] = same / n
    return out, kept
