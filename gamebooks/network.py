"""Basic operations on directed networks stored as {node: list of successors}.

Page network: a node is a page, an arc is a printed reference or a continuation.
Decision network: pages with a single exit are contracted, which leaves decisions and endings.
"""
import collections


def reachable(net, start):
    seen = {start}
    stack = [start]
    while stack:
        for v in net.get(stack.pop(), ()):
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return seen


def prune(net, start):
    """Keeps only what can be reached from the start."""
    return {u: sorted(net.get(u, ())) for u in reachable(net, start)}


def contract(net, start):
    """Decision network and its first node. Repeats until no node has exactly one exit."""
    net = {u: set(v) for u, v in net.items()}
    while True:
        target = {}
        for u in net:
            node, path = u, []
            while len(net[node]) == 1 and node not in path:
                path.append(node)
                node = next(iter(net[node]))
            target[u] = node if node not in path else min(path[path.index(node):])   # loop without exit
        new = {u: {target[v] for v in net[u]} if len(net[u]) > 1 else set() for u in set(target.values())}
        start = target[start]
        net = {u: new[u] for u in reachable(new, start)}
        for u in net:
            net[u].discard(u)                    # an option that returns to the same decision leads nowhere new
        if not any(len(v) == 1 for v in net.values()):
            return {u: sorted(v) for u, v in net.items()}, start


def strong_components(net):
    """Tarjan's algorithm without recursion. Components come in reverse topological order."""
    index, low, stack, on_stack, out, n = {}, {}, [], set(), [], 0
    for root in net:
        if root in index:
            continue
        work = [(root, iter(net[root]))]
        index[root] = low[root] = n
        n += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            u, successors = work[-1]
            for v in successors:
                if v not in index:
                    index[v] = low[v] = n
                    n += 1
                    stack.append(v)
                    on_stack.add(v)
                    work.append((v, iter(net[v])))
                    break
                elif v in on_stack:
                    low[u] = min(low[u], index[v])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[u])
                if low[u] == index[u]:
                    component = []
                    while True:
                        w = stack.pop()
                        on_stack.discard(w)
                        component.append(w)
                        if w == u:
                            break
                    out.append(component)
    return out


def nodes_in_loops(net):
    return sum(len(c) for c in strong_components(net) if len(c) > 1)


def distances(net, start):
    dist = {start: 0}
    queue = collections.deque([start])
    while queue:
        u = queue.popleft()
        for v in net[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist
