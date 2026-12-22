"""Measures of structure (Section 4.1 of the article)."""
import collections
import itertools
import math
import statistics

import numpy as np

from .network import contract, distances, nodes_in_loops, reachable, strong_components

NAN = float("nan")


# ---------- random reading ----------
def expected_visits(net, start):
    """Expected visits to each node by a reader who picks every option with equal probability.

    Absorbing Markov chain, solved one strong component at a time. Also returns the probability of
    being trapped in a loop without exit.
    """
    visits = collections.defaultdict(float)
    visits[start] = 1.0
    trapped = 0.0
    for comp in strong_components(net)[::-1]:
        if len(comp) == 1:
            u = comp[0]
            for v in net[u]:
                visits[v] += visits[u] / len(net[u])
            continue
        pos = {u: i for i, u in enumerate(comp)}
        P = np.zeros((len(comp), len(comp)))
        has_exit = False
        for u in comp:
            for v in net[u]:
                if v in pos:
                    P[pos[v], pos[u]] = 1 / len(net[u])
                else:
                    has_exit = True
        b = np.array([visits[u] for u in comp])
        if not has_exit:
            trapped += b.sum()
            continue
        solution = np.linalg.solve(np.eye(len(comp)) - P, b)
        for u in comp:
            visits[u] = float(solution[pos[u]])
        for u in comp:
            for v in net[u]:
                if v not in pos:
                    visits[v] += visits[u] / len(net[u])
    return visits, trapped


# ---------- bottlenecks ----------
def crossed_by_every_reading(net, start):
    """Pages where paths meet and that every reading crosses, after the first page with a choice.

    Measured on the page network. In a decision network without loops there can be none: every option of the last
    decisions before such a page leads to it, so contraction removes them one after another.
    """
    before, u = {start}, start
    while len(net[u]) == 1 and net[u][0] not in before:
        u = net[u][0]
        before.add(u)
    n = 0
    for w in net:
        if w in before or not net[w]:
            continue
        without = reachable({a: [v for v in b if v != w] for a, b in net.items()}, start)
        if all(net[a] for a in without) and sum(w in net[a] for a in without) > 1:
            n += 1
    return n


def partial_bottleneck(dec, start):
    """Largest share of endings that can be reached only through one node where paths merge."""
    endings = [u for u in dec if not dec[u]]
    if not endings:
        return NAN
    entries = collections.Counter(v for u in dec for v in dec[u])
    best = 0.0
    for w in dec:
        if w == start or not dec[w] or entries[w] < 2:
            continue
        seen, stack = {start}, [start]
        while stack:
            for v in dec[stack.pop()]:
                if v != w and v not in seen:
                    seen.add(v)
                    stack.append(v)
        best = max(best, sum(e not in seen for e in endings) / len(endings))
    return best


# ---------- compactness and stratum (Botafogo, Rivlin and Shneiderman 1992) ----------
def compactness_stratum(net):
    """Conversion constant K = n. Infinite distances do not add to status or contrastatus."""
    n = len(net)
    if n < 2:
        return NAN, NAN
    status, contrastatus, total, pairs = {}, collections.Counter(), 0, 0
    for u in net:
        dist = distances(net, u)
        status[u] = sum(dist.values())
        total += status[u]
        pairs += len(dist) - 1
        for v, d in dist.items():
            contrastatus[v] += d
    largest, smallest = (n * n - n) * n, n * n - n
    compactness = (largest - (total + (n * n - n - pairs) * n)) / (largest - smallest)
    linear = n ** 3 / 4 if n % 2 == 0 else (n ** 3 - n) / 4
    return compactness, sum(abs(status[u] - contrastatus[u]) for u in net) / linear


# ---------- treeness (Corominas-Murtra, Goñi, Solé and Rodríguez-Caso 2013) ----------
def _forward_backward(net):
    """(Hf - Hb) / max(Hf, Hb) of an acyclic network; 0 if nothing branches."""
    back = {u: [] for u in net}
    for u in net:
        for v in net[u]:
            back[v].append(u)

    def entropy(out, into):
        sources = [u for u in net if not into[u]]
        p = dict.fromkeys(net, 0.0)
        pending = {u: len(into[u]) for u in net}
        h, queue = 0.0, list(sources)
        for u in sources:
            p[u] = 1 / len(sources)
        while queue:
            u = queue.pop()
            if out[u]:
                h += p[u] * math.log2(len(out[u]))
                for v in out[u]:
                    p[v] += p[u] / len(out[u])
                    pending[v] -= 1
                    if not pending[v]:
                        queue.append(v)
        return h

    forward, backward = entropy(net, back), entropy(back, net)
    top = max(forward, backward)
    return (forward - backward) / top if top > 1e-12 else 0.0


def _weak_components(net):
    near = {u: set(v) for u, v in net.items()}
    for u in net:
        for v in net[u]:
            near[v].add(u)
    seen, out = set(), []
    for s in net:
        if s in seen:
            continue
        seen.add(s)
        stack, comp = [s], []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in near[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        out.append(comp)
    return out


def treeness(net):
    """Mean over the condensed network and those left when its layers are peeled from the top and from the bottom.

    As in the original definition, a node left without links counts as 0, so only a tree with all its
    endings at the same depth reaches 1.
    """
    comps = strong_components(net)
    member = {u: i for i, c in enumerate(comps) for u in c}
    dag = {i: set() for i in range(len(comps))}
    for u in net:
        for v in net[u]:
            if member[u] != member[v]:
                dag[member[u]].add(member[v])

    def value(g):
        num = den = 0
        for c in _weak_components(g):
            num += len(c) * (_forward_backward({u: g[u] for u in c}) if len(c) > 1 else 0)
            den += len(c)
        return num / den

    values = [value(dag)] if any(dag.values()) else []
    for from_top in (True, False):
        g = dag
        while True:
            if from_top:
                drop = set(g) - {v for u in g for v in g[u]}
            else:
                drop = {u for u in g if not g[u]}
            g = {u: g[u] - drop for u in g if u not in drop}
            if not any(g.values()):
                break
            values.append(value(g))
    return sum(values) / len(values) if values else 0.0


# ---------- three-node motifs (Milo et al. 2002) ----------
_TRIADS = {
    "021D": "10 12", "021U": "01 21", "021C": "01 12", "111D": "01 10 21", "111U": "01 10 12",
    "030T": "01 02 12", "030C": "01 12 20", "201": "01 10 12 21", "120D": "10 12 02 20",
    "120U": "01 21 02 20", "120C": "01 12 02 20", "210": "01 12 21 02 20", "300": "01 10 12 21 02 20",
}
_CLASS = {
    frozenset((p[int(a[0])], p[int(a[1])]) for a in arcs.split()): name
    for name, arcs in _TRIADS.items() for p in itertools.permutations(range(3))
}


def triads(net):
    """Counts of the 13 connected triads, by their usual names."""
    out = {u: set(v) for u, v in net.items()}
    near = collections.defaultdict(set)
    for u in out:
        for v in out[u]:
            near[u].add(v)
            near[v].add(u)
    seen, count = set(), collections.Counter()
    for centre in near:
        for a, b in itertools.combinations(sorted(near[centre]), 2):
            t = tuple(sorted((a, centre, b)))
            if t not in seen:
                seen.add(t)
                count[_CLASS[frozenset((x, y) for x in range(3) for y in range(3)
                                       if x != y and t[y] in out[t[x]])]] += 1
    return count


# ---------- readings ----------
def pages_to_first_decision(net, start):
    """Pages that every reading crosses before choosing, with the first decision included."""
    n, u, seen = 1, start, {start}
    while len(net[u]) == 1:
        u = net[u][0]
        if u in seen:
            break
        seen.add(u)
        n += 1
    return n


def reading_lengths(net, start, limit=200_000):
    """Length in pages of every reading that repeats no page; None if there are more than `limit`."""
    if not net[start]:
        return [1]
    lengths, path, stack = [], {start}, [(start, iter(net[start]))]
    while stack:
        u, options = stack[-1]
        for v in options:
            if v in path:
                continue
            if not net[v]:
                lengths.append(len(stack) + 1)
                if len(lengths) > limit:
                    return None
            else:
                path.add(v)
                stack.append((v, iter(net[v])))
                break
        else:
            stack.pop()
            path.discard(u)
    return lengths or None


# ---------- all measures ----------
def decision_measures(dec, start):
    """Measures of the decision network; they also apply to the random networks."""
    endings = [u for u in dec if not dec[u]]
    dist = distances(dec, start)
    depth = [dist[u] for u in endings]
    visits, trapped = expected_visits(dec, start)
    p = [visits[u] for u in endings if visits[u] > 0]
    m = {}
    m["depth_first_ending"] = min(depth) if depth else NAN
    m["depth_mean"] = statistics.mean(depth) if depth else NAN
    m["depth_max"] = max(dist.values())
    m["depth_sd"] = statistics.pstdev(depth) if depth else NAN
    m["share_in_loops"] = nodes_in_loops(dec) / len(dec)
    m["decisions_per_reading"] = sum(visits[u] for u in dec if dec[u]) if trapped < 1e-9 else NAN
    m["ending_evenness"] = math.exp(-sum(q * math.log(q) for q in p)) / len(endings) if endings else NAN
    m["likeliest_ending"] = max(p) if p else NAN
    m["compactness_decisions"], m["stratum_decisions"] = compactness_stratum(dec)
    m["treeness"] = treeness(dec)
    m["partial_bottleneck"] = partial_bottleneck(dec, start)
    count = triads(dec)
    m["triads"] = sum(count.values())
    for name in _TRIADS:
        m["triad_" + name] = count[name]
    return m


def book_measures(net, start):
    """Every measure of a book, from its page network."""
    dec, first = contract(net, start)
    endings = sum(not v for v in dec.values())
    decisions = len(dec) - endings
    links = sum(map(len, net.values()))
    choices = [(u, v) for u in net if len(net[u]) > 1 for v in net[u]]
    m = dict(pages=len(net), page_links=links, decisions=decisions, endings=endings, decision_nodes=len(dec))
    m["decision_pages"] = sum(len(v) > 1 for v in net.values())
    m["options"] = len(choices)
    m["options_per_decision"] = sum(map(len, dec.values())) / decisions if decisions else NAN
    m["ending_share"] = endings / len(dec)
    # surplus links per option: 0 if and only if the page network is a tree
    m["reconverging_options"] = (links - (len(net) - 1)) / len(choices) if choices else NAN
    # share of options whose destination is also reached by another link (an option or a continuation)
    entries = collections.Counter(v for u in net for v in net[u])
    m["options_to_shared_pages"] = sum(entries[v] > 1 for _, v in choices) / len(choices) if choices else NAN
    m["crossed_by_every_reading"] = crossed_by_every_reading(net, start)
    m.update(decision_measures(dec, first))
    if not decisions:
        for k in ("ending_share", "ending_evenness", "likeliest_ending", "compactness_decisions",
                  "stratum_decisions", "treeness", "partial_bottleneck"):
            m[k] = NAN
    if endings < 2:
        m["ending_evenness"] = NAN
    m["compactness"], m["stratum"] = compactness_stratum(net)
    visits, trapped = expected_visits(net, start)
    m["pages_per_reading"] = sum(visits.values()) if trapped < 1e-9 else NAN
    m["pages_to_first_decision"] = pages_to_first_decision(net, start)
    lengths = reading_lengths(net, start)
    m["readings"] = len(lengths) if lengths else NAN
    m["shortest_reading"] = min(lengths) if lengths else NAN
    m["longest_reading"] = max(lengths) if lengths else NAN
    m["mean_reading"] = sum(lengths) / len(lengths) if lengths else NAN
    m["forward_links"] = sum(v > u for u, v in choices) / len(choices) if choices else NAN
    m["median_jump"] = statistics.median(abs(v - u) for u, v in choices) if choices else NAN
    return m
