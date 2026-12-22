"""Small networks whose measures can be worked out by hand. Run with: python -m pytest"""
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gamebooks.measures import book_measures, reading_lengths, triads
from gamebooks.network import contract, nodes_in_loops, prune
from gamebooks.features import Prepare
from gamebooks.null_models import Rewiring, late_tree, length_class, random_tree, uniform_tree

# 1 -> 2 -> {3, 4}; 4 -> {5, 6}: two decisions, three endings, no reunion
TREE = prune({1: [2], 2: [3, 4], 4: [5, 6]}, 1)
# the same book, but page 3 goes on to 4
REUNION = prune({1: [2], 2: [3, 4], 3: [4], 4: [5, 6]}, 1)
# page 4 offers going back to page 2
LOOP = prune({1: [2], 2: [3, 4], 4: [2, 5]}, 1)


def test_tree():
    m = book_measures(TREE, 1)
    assert (m["pages"], m["decisions"], m["endings"]) == (6, 2, 3)
    assert m["reconverging_options"] == 0
    assert (m["depth_first_ending"], m["depth_max"]) == (1, 2)
    assert m["decisions_per_reading"] == pytest.approx(1.5)          # half of the readings stop at page 3
    assert m["pages_per_reading"] == pytest.approx(3.5)
    assert m["likeliest_ending"] == pytest.approx(.5)
    assert m["pages_to_first_decision"] == 2
    assert reading_lengths(TREE, 1) == [3, 4, 4]


def test_reunion():
    m = book_measures(REUNION, 1)
    assert m["reconverging_options"] == pytest.approx(1 / 4)
    assert m["decisions"] == 1                                       # both options of page 2 lead to page 4


def test_loop():
    m = book_measures(LOOP, 1)
    assert m["share_in_loops"] == pytest.approx(2 / 4)
    assert m["decisions_per_reading"] == pytest.approx(2)            # 1 + 1/2 + 1/4 + ...


def test_crossed_by_every_reading():
    pearls = {1: [2, 3], 2: [4], 3: [4], 4: [5, 6], 5: [7], 6: [7], 7: [8, 9]}
    m = book_measures(prune(pearls, 1), 1)
    assert m["crossed_by_every_reading"] == 2                        # pages 4 and 7
    assert m["decisions"] == 1                                       # contraction leaves only the choice of page 7
    m = book_measures(prune(pearls | {3: [4, 10]}, 1), 1)
    assert m["crossed_by_every_reading"] == 0                        # page 10 is an ending
    assert book_measures(prune(pearls | {3: [4], 1: [2]}, 1), 1)["crossed_by_every_reading"] == 1


def test_partial_bottleneck():
    m = book_measures(prune({1: [2, 3], 2: [4, 5], 3: [4, 6], 5: [4, 6], 6: [4, 5], 4: [8, 9]}, 1), 1)
    assert m["partial_bottleneck"] == 1
    m = book_measures(prune({1: [2, 3], 2: [4, 5], 3: [4, 6], 4: [7, 8]}, 1), 1)
    assert m["partial_bottleneck"] == pytest.approx(2 / 4)


def test_triads():
    count = triads({1: [2, 3], 2: [3], 3: []})
    assert count == {"030T": 1}


def test_random_tree_keeps_decisions():
    dec, _ = contract(TREE, 1)
    tree, start = random_tree(dec, random.Random(0))
    assert sorted(len(v) for v in tree.values()) == sorted(len(v) for v in dec.values())
    assert set(prune(tree, start)) == set(tree)


def test_uniform_tree_draws_every_shape():
    # three decisions with two options make five shapes when left and right count, four of them of depth 3
    dec, _ = contract(prune({1: [2, 3], 2: [4, 5], 3: [6, 7]}, 1), 1)
    rng, deep = random.Random(0), 0
    for _ in range(2000):
        tree, start = uniform_tree(dec, rng)
        assert sorted(len(v) for v in tree.values()) == [0, 0, 0, 0, 2, 2, 2]
        deep += book_measures(prune(tree, start), start)["depth_max"] == 3
    assert deep / 2000 == pytest.approx(.8, abs=.03)


def test_late_tree_has_no_ending_after_the_first_decision():
    dec, _ = contract(prune({1: [2, 3], 2: [4, 5], 3: [6, 7]}, 1), 1)
    for i in range(50):
        tree, start = late_tree(dec, 1, random.Random(i))
        assert all(tree[v] for v in tree[start])


def test_prepare_uses_the_training_books_only():
    train = np.array([[0.], [1.], [2.], [np.nan]])
    new = Prepare().fit(train).transform(np.array([[100.], [np.nan]]))
    assert new[0, 0] < 2 and new[1, 0] == 1


def test_rewiring_keeps_degrees():
    rng = random.Random(1)
    net = {i: [2 * i, 2 * i + 1] for i in range(1, 32)} | {i: [] for i in range(32, 64)}
    net[5], net[20] = [10, 11, 21], [40, 3]
    net = prune(net, 1)
    chain = Rewiring(net, 1, rng, keep_distance=True, limit_loops=True)
    new = chain.advance(2000)
    assert chain.links != [(u, v) for u in net if len(net[u]) > 1 for v in net[u]]
    assert {u: len(v) for u, v in new.items()} == {u: len(v) for u, v in net.items()}
    entries = lambda g: sorted(v for w in g.values() for v in w)
    assert entries(new) == entries(net)
    assert nodes_in_loops(new) <= nodes_in_loops(net)
    lengths = lambda g: sorted(length_class(u, v) for u, w in g.items() for v in w)
    assert lengths(new) == lengths(net)
