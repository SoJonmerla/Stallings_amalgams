# -*- coding: utf-8 -*-
"""
Created on Tue Sep  8 15:57:20 2026

@author: jfm1v22
"""

from stallings_amalgams import Graph, get_red_precover,create_D2n,create_Cn,visualize,product_graph, intersection, get_Cayley,semidirect_product
from stallings_amalgams.groups import direct_product, get_Cayley_traced
import copy
import random
import numpy as np
import pytest

def test_empty_graph():
    G = Graph(["a", "b"])

    assert G.n_verts == 1
    assert G.basepoint == 0
    assert G.labels == {"a", "b","a^-1","b^-1"}
    
def test_add_edge():
    G = Graph(["a"])

    G.add_edge(0, 0, "a")

    assert G.mat["a"][0, 0] == 1
    assert G.mat["a^-1"][0, 0] == 1
    
def test_remove_vertex():
    G = Graph(["a"])

    G.add_edge(0, -1, "a")

    G.remove_vertex(1)

    assert G.n_verts == 1
    
def test_read_word():
    G = Graph(["a"])

    G.add_edge(0, -1, "a")

    assert G.read_word(0, ["a"]) == 1
    
def test_read_word_failure():
    G = Graph(["a"])

    assert G.read_word(0, ["a"]) is None
    
def test_read_empty_word():
    G = Graph(["a"])

    assert G.read_word(0, []) == 0
    
def test_D12_relations():
    D = create_D2n(6)

    assert D.read_word(0,["a" for i in range(6)]) == 0
    assert D.read_word(0,["b","b"]) == 0
    assert D.read_word(0,["a^-1"]) == D.read_word(0,["b","a","b"])
    
def test_precover_of_factor():
    """
    Normal core of relative cayley graph of the amalgam by one of the factor 1 must be
    rel cayley graph of factor 1 by factor 1 wedged by relative cayley graph of factor 2 
    by amalgamated subgroup.

    Returns
    -------
    None
    """
    A = {0:0,6: 2}

    H1 = [
        ["a"],
        ["b"]
    ]
    H2 = [
        ["c"]
    ]
    
    
    
    D12 = create_D2n(6)

    C4 = create_Cn(4)


    goal1=Graph.rel_cayley(C4, A.values())
    goal1.add_edge(0, 0, "a")
    goal1.add_edge(0, 0, "b")
    
    goal2 = Graph.rel_cayley(D12, A.keys())
    goal2.add_edge(0, 0, "c")
    assert get_red_precover(D12, C4, A, H1) == goal1
    assert get_red_precover(D12, C4, A, H2) == goal2
    
def test_precover_of_all():
    D24 = create_D2n(12)

    C8 = create_Cn(8)
    
    A = {0:0,12:4}
    
    H = ["a","b","c"]
    
    goal = Graph(labels = ["a","b","c"],G = [[["a","b","c"]]])
    
    assert get_red_precover(D24, C8, A, H) == goal
    
def test_precover_of_triv():
    D24 = create_D2n(12)

    C8 = create_Cn(8)
    
    A = {0:0,12:4}
    
    H = []
    
    goal = Graph(labels = ["a","b","c"])
    
    assert get_red_precover(D24, C8, A, H) == goal


#Check gen set of intersection is in both. No reduction
def test_intersection1():
    D24 = create_D2n(12)

    C8 = create_Cn(8)
        
    A = {0:0,12:4}

    H = [
        ["b"],
        ["a", "b", "a^-1"],
        ["a", "c", "a", "c", "a", "c"],
    ]
    PH = get_red_precover(D24, C8, A, H)

    K = [
    ["b"],
    ["a", "b", "a^-1","c","a"],
    ["a", "c", "a", "c"],
]
    PK = get_red_precover(D24, C8, A, K)
    prod = product_graph(PH,PK)
    R = prod.get_pi1_gen_set()
    assert all(PH.read_word(PH.basepoint,g)==PH.basepoint and PK.read_word(PK.basepoint,g)==PK.basepoint for g in R)


# Check intersection H \cap K with H \le K equals H. No reduction
def test_intersection2():
    A = {0:0,6: 2}

    H = [
        ["b"],
        ["a", "b", "a^-1"],
        ["a", "c", "a", "c", "a", "c"],
    ]
    K = [
        ["b"],
        ["a", "b", "a^-1"],
        ["a", "c", "a", "c", "a", "c"],
        ["a","a","a"]
    ]


    D12 = create_D2n(6) 
    C4 = create_Cn(4)


    PH = get_red_precover(D12, C4, A, H)

    PK = get_red_precover(D12, C4, A, K)

    R = product_graph(PH,PK).get_pi1_gen_set()

    PHK = get_red_precover(D12, C4, A, R)
    assert Graph.isomorphic_cayley_graphs(PH,PHK) == True

def test_intersection_precover():
    A = {0:0,6: 2}

    H = [
        ["b"],
        ["a", "b", "a^-1"],
        ["a", "c", "a", "c", "a", "c"],
    ]
    K = [
        ["b"],
        ["a", "b", "a^-1"],
        ["a", "c", "a", "c", "a", "c"],
        ["a","a","a"]
    ]


    D12 = create_D2n(6) 
    C4 = create_Cn(4)


    PH = get_red_precover(D12, C4, A, H)

    PK = get_red_precover(D12, C4, A, K)

    PHK = intersection(D12, C4, A, H, K)
    assert PHK == PH


# Test presentation


# Test get_cayley

def test_get_cayley():
    P, complete = get_Cayley(["a","b"],[["b^-1","a","b","a^-1","a^-1","a^-1"]
    ,["b","b","b","b"]
    ,["a","a","a","a","a"]], timeout=10)
    assert complete

    C5 = create_Cn(5,"a")
    C4 = create_Cn(4,"b")
    G=semidirect_product(C5,C4,{"b":{"a": ["a","a","a"]}})
    assert Graph.isomorphic_cayley_graphs(P,G)
    G, complete = get_Cayley(["a","b"],[["a^-1","b","a","b^-1","b^-1"],["b^-1","a","b","a^-1","a^-1"]],timeout=20)
    trivial_group = Graph(["a","b"],np.array([[["a","b"]]]))
    assert trivial_group == G and complete == True
        

# ======================================================================
# Helpers shared by the get_Cayley and fold tests
# ======================================================================

def _with_time_budget(build, default_timeout=10):
    """Give a builder a short default timeout so a non-terminating enumeration fails instead of hanging."""
    def wrapped(generators, relators, timeout=default_timeout, **kwargs):
        return build(generators, relators, timeout=timeout, **kwargs)
    wrapped.__name__ = build.__name__
    return wrapped


# Every get_Cayley test runs once per builder in this list. Add
# _with_time_budget(get_Cayley_fast) here once it exists again (phase 2).
CAYLEY_BUILDERS = [_with_time_budget(get_Cayley), _with_time_budget(get_Cayley_traced)]


def commutator(x, y):
    """The relator x y x^-1 y^-1."""
    return [x, y, x + "^-1", y + "^-1"]


def assert_is_cayley_graph(G):
    """
    Check that G looks like a Cayley graph:

    * folded and complete: exactly one edge with every label at every vertex;
    * the same loops can be read at every vertex, i.e. the subgroup of the
      free group represented by the loops at a vertex does not depend on the
      vertex (it is normal). get_pi1_gen_set only depends on the spanning
      tree, which only depends on the order in which labels are read, so in a
      Cayley graph it returns exactly the same list of words at every vertex.
    """
    for v in range(G.n_verts):
        for label in G.labels:
            assert len(G.targets(v, label)) == 1, (v, label, G.targets(v, label))
    loops = G.get_pi1_gen_set(root=G.basepoint)
    for v in range(G.n_verts):
        assert G.get_pi1_gen_set(root=v) == loops, v


def random_graph(rng, labels, n_tree, n_extra):
    """A connected random graph: a random tree plus extra random edges."""
    G = Graph(labels)
    every_label = labels + [label + "^-1" for label in labels]
    for _ in range(n_tree):
        G.add_edge(rng.randrange(G.n_verts), -1, rng.choice(every_label))
    for _ in range(n_extra):
        G.add_edge(rng.randrange(G.n_verts), rng.randrange(G.n_verts), rng.choice(every_label))
    return G


def assert_is_folded(G):
    for v in range(G.n_verts):
        for label in G.labels:
            assert len(G.targets(v, label)) <= 1, (v, label)


# ======================================================================
# The hard-coded groups in groups.py
# ======================================================================

@pytest.mark.parametrize("G", [
    *(create_Cn(n, ["a"]) for n in (1, 2, 5, 8)),
    *(create_D2n(n) for n in (1, 2, 3, 6)),
    direct_product(create_Cn(3, ["a"]), create_Cn(4, ["c"])),
    direct_product(create_D2n(4, ["a", "b"]), create_D2n(3, ["c", "d"])),
    semidirect_product(create_Cn(5, ["a"]), create_Cn(4, ["b"]), {"b": {"a": ["a", "a", "a"]}}),
], ids=["C1", "C2", "C5", "C8", "D2", "D4", "D6", "D12", "C3xC4", "D8xD6", "C5:C4"])
def test_hardcoded_groups_are_cayley_graphs(G):
    assert_is_cayley_graph(G)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 8])
def test_semidirect_product_gives_dihedral(n):
    # C_n x| C_2 with b^-1 a b = a^-1 is the dihedral group of order 2n
    G = semidirect_product(create_Cn(n, ["a"]), create_Cn(2, ["b"]), {"b": {"a": ["a^-1"]}})
    assert G.n_verts == 2 * n
    assert_is_cayley_graph(G)
    assert Graph.isomorphic_cayley_graphs(G, create_D2n(n))


# ======================================================================
# get_Cayley: compared with the groups hard coded in groups.py
# ======================================================================

@pytest.mark.parametrize("build", CAYLEY_BUILDERS)
@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7, 10])
def test_get_cayley_cyclic(build, n):
    G, complete = build(["a"], [["a"] * n])
    assert complete
    assert G.n_verts == n
    assert_is_cayley_graph(G)
    assert Graph.isomorphic_cayley_graphs(G, create_Cn(n, ["a"]))


@pytest.mark.parametrize("build", CAYLEY_BUILDERS)
@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 8])
def test_get_cayley_dihedral(build, n):
    G, complete = build(["a", "b"], [["a"] * n, ["b", "b"], ["a", "b", "a", "b"]])
    assert complete
    assert G.n_verts == 2 * n
    assert_is_cayley_graph(G)
    assert Graph.isomorphic_cayley_graphs(G, create_D2n(n))


@pytest.mark.parametrize("build", CAYLEY_BUILDERS)
@pytest.mark.parametrize("n", [2, 3, 5, 8])
def test_get_cayley_dihedral_as_semidirect(build, n):
    # <a, b | a^n, b^2, b^-1 a b = a^-1>
    G, complete = build(["a", "b"], [["a"] * n, ["b", "b"], ["b^-1", "a", "b", "a"]])
    assert complete
    assert G.n_verts == 2 * n
    assert_is_cayley_graph(G)
    assert Graph.isomorphic_cayley_graphs(G, create_D2n(n))


@pytest.mark.parametrize("build", CAYLEY_BUILDERS)
@pytest.mark.parametrize("n, m", [(2, 2), (2, 3), (3, 4), (4, 6)])
def test_get_cayley_cyclic_times_cyclic(build, n, m):
    G, complete = build(["a", "c"], [["a"] * n, ["c"] * m, commutator("a", "c")])
    expected = direct_product(create_Cn(n, ["a"]), create_Cn(m, ["c"]))
    assert complete
    assert G.n_verts == n * m
    assert_is_cayley_graph(G)
    assert Graph.isomorphic_cayley_graphs(G, expected)


@pytest.mark.parametrize("build", CAYLEY_BUILDERS)
@pytest.mark.parametrize("n, m", [(3, 2), (4, 3), (5, 2)])
def test_get_cayley_dihedral_times_cyclic(build, n, m):
    relators = [
        ["a"] * n, ["b", "b"], ["a", "b", "a", "b"],
        ["c"] * m,
        commutator("a", "c"), commutator("b", "c"),
    ]
    G, complete = build(["a", "b", "c"], relators)
    expected = direct_product(create_D2n(n, ["a", "b"]), create_Cn(m, ["c"]))
    assert complete
    assert G.n_verts == 2 * n * m
    assert_is_cayley_graph(G)
    assert Graph.isomorphic_cayley_graphs(G, expected)


@pytest.mark.parametrize("build", CAYLEY_BUILDERS)
def test_get_cayley_dihedral_times_dihedral(build):
    relators = [
        ["a"] * 4, ["b", "b"], ["a", "b", "a", "b"],
        ["c"] * 3, ["d", "d"], ["c", "d", "c", "d"],
        commutator("a", "c"), commutator("a", "d"),
        commutator("b", "c"), commutator("b", "d"),
    ]
    G, complete = build(["a", "b", "c", "d"], relators)
    expected = direct_product(create_D2n(4, ["a", "b"]), create_D2n(3, ["c", "d"]))
    assert complete
    assert G.n_verts == 48
    assert_is_cayley_graph(G)
    assert Graph.isomorphic_cayley_graphs(G, expected)


@pytest.mark.parametrize("build", CAYLEY_BUILDERS)
def test_get_cayley_semidirect_C7_C3(build):
    # b^-1 a b = a^2, a valid action since 2^3 = 8 = 1 mod 7. Order 21.
    G, complete = build(["a", "b"], [["a"] * 7, ["b"] * 3, ["b^-1", "a", "b", "a^-1", "a^-1"]], timeout=3)
    expected = semidirect_product(create_Cn(7, ["a"]), create_Cn(3, ["b"]), {"b": {"a": ["a", "a"]}})
    assert complete
    assert G.n_verts == 21
    assert_is_cayley_graph(G)
    assert Graph.isomorphic_cayley_graphs(G, expected)


@pytest.mark.parametrize("build", CAYLEY_BUILDERS)
def test_get_cayley_trivial_by_gcd(build):
    # a^5 = a^3 = 1 forces a = 1
    G, complete = build(["a"], [["a"] * 5, ["a"] * 3])
    assert complete
    assert G == Graph(["a"], [[["a"]]])


@pytest.mark.parametrize("build", CAYLEY_BUILDERS)
def test_get_cayley_trivial_single_relator(build):
    # simplify_presentation removes the only generator
    G, complete = build(["a"], [["a"]])
    assert complete
    assert G == Graph(["a"], [[["a"]]])


@pytest.mark.parametrize("build", CAYLEY_BUILDERS)
def test_get_cayley_trivial_all_generators_eliminated(build):
    G, complete = build(["a", "b"], [["a"], ["b"]])
    assert complete
    assert G == Graph(["a", "b"], [[["a", "b"]]])


# ----------------------------------------------------------------------
# Generators removed by simplify_presentation must be put back
# ----------------------------------------------------------------------

def test_simplify_presentation_records_eliminated_generators():
    from stallings_amalgams.presentation import Presentation
    from stallings_amalgams.reidemeister_schreier import simplify_presentation
    # a = c b and b = c^2, so a = c^3: the chain must be resolved
    P = simplify_presentation(Presentation(
        ["a", "b", "c"],
        [["a", "b^-1", "c^-1"], ["b", "c^-1", "c^-1"], ["c"] * 5],
    ))
    assert P.generators == ["c"]
    assert P.eliminated == {"a": ["c"] * 3, "b": ["c"] * 2}


@pytest.mark.parametrize("build", CAYLEY_BUILDERS)
def test_get_cayley_keeps_trivial_generator(build):
    # <a, b | a, b^3>: C_3 generated by b, with a = 1 (a loop at every vertex)
    G, complete = build(["a", "b"], [["a"], ["b"] * 3])
    expected = create_Cn(3, ["b"])
    for v in range(3):
        expected.add_edge(v, v, "a")
    assert complete
    assert G.labels == {"a", "a^-1", "b", "b^-1"}
    assert_is_cayley_graph(G)
    assert Graph.isomorphic_cayley_graphs(G, expected)


@pytest.mark.parametrize("build", CAYLEY_BUILDERS)
def test_get_cayley_keeps_equal_generators(build):
    # <a, b | b a^-1, a^3>: C_3 with a = b, so a and b give the same 3-cycle
    G, complete = build(["a", "b"], [["b", "a^-1"], ["a"] * 3])
    expected = create_Cn(3, ["a"])
    for v in range(3):
        expected.add_edge(v, (v + 1) % 3, "b")
    assert complete
    assert_is_cayley_graph(G)
    assert Graph.isomorphic_cayley_graphs(G, expected)


@pytest.mark.parametrize("build", CAYLEY_BUILDERS)
def test_get_cayley_keeps_chained_eliminations(build):
    # <a, b, c | a = c b, b = c^2, c^5>: C_5 with a = c^3 and b = c^2
    G, complete = build(["a", "b", "c"], [["a", "b^-1", "c^-1"], ["b", "c^-1", "c^-1"], ["c"] * 5])
    expected = create_Cn(5, ["c"])
    for v in range(5):
        expected.add_edge(v, (v + 3) % 5, "a")
        expected.add_edge(v, (v + 2) % 5, "b")
    assert complete
    assert G.n_verts == 5
    assert_is_cayley_graph(G)
    assert Graph.isomorphic_cayley_graphs(G, expected)


@pytest.mark.parametrize("build", CAYLEY_BUILDERS)
def test_get_cayley_timeout_keeps_all_labels(build):
    # F2 written as <a, b, c | c = ab>: infinite, and c is removed by simplification
    G, complete = build(["a", "b", "c"], [["c^-1", "a", "b"]], timeout=0.5)
    assert not complete
    assert G.labels == {"a", "a^-1", "b", "b^-1", "c", "c^-1"}
    assert_is_folded(G)


def test_get_cayley_traced_unreduced_relators():
    # D_8 with b^2 written as b a a^-1 b and a^4 written as a^-1 a^4 a:
    G, complete = get_Cayley_traced(
        ["a", "b"],
        [["a^-1"] + ["a"] * 4 + ["a"], ["b", "a", "a^-1", "b"], ["a", "b", "a", "b"]],
        timeout=10,
    )
    assert complete
    assert G.n_verts == 8
    assert_is_cayley_graph(G)
    assert Graph.isomorphic_cayley_graphs(G, create_D2n(4))


@pytest.mark.parametrize("build", CAYLEY_BUILDERS)
def test_get_cayley_dihedral_with_redundant_generator(build):
    # D_2n with an extra generator c = a b
    n = 5
    G, complete = build(
        ["a", "b", "c"],
        [["a"] * n, ["b", "b"], ["a", "b", "a", "b"], ["c^-1", "a", "b"]],
    )
    expected = create_D2n(n)
    for v in range(expected.n_verts):
        expected.add_edge(v, expected.read_word(v, ["a", "b"]), "c")
    assert complete
    assert G.n_verts == 2 * n
    assert_is_cayley_graph(G)
    assert Graph.isomorphic_cayley_graphs(G, expected)


@pytest.mark.parametrize("build", CAYLEY_BUILDERS)
@pytest.mark.parametrize("relators", [[], [commutator("a", "b")]], ids=["F2", "Z2"])
def test_get_cayley_infinite_times_out(build, relators):
    G, complete = build(["a", "b"], relators, timeout=0.5)
    assert not complete
    assert_is_folded(G)   # the partial graph is still folded


# ======================================================================
# fold
# ======================================================================

def test_fold_two_outgoing_edges():
    G = Graph(["a"])
    G.add_edge(0, -1, "a")
    G.add_edge(0, -1, "a")
    mapping = G.fold()
    assert G.n_verts == 2
    assert G.targets(0, "a") == {1}
    assert mapping == [0, 1, 1]


def test_fold_two_incoming_edges():
    G = Graph(["a"])
    G.add_edge(-1, 0, "a")
    G.add_edge(-1, 0, "a")
    G.fold()
    assert G.n_verts == 2
    assert G.targets(0, "a^-1") == {1}


def test_fold_chain_reaction():
    # Two paths a-b-c from the basepoint fold completely onto one path.
    G = Graph(["a", "b", "c"])
    for _ in range(2):
        G.add_edge(0, -1, "a")
        G.add_edge(G.n_verts - 1, -1, "b")
        G.add_edge(G.n_verts - 1, -1, "c")
    G.fold()
    expected = Graph(["a", "b", "c"], n_verts=4)
    expected.add_edge(0, 1, "a")
    expected.add_edge(1, 2, "b")
    expected.add_edge(2, 3, "c")
    assert G == expected


def test_fold_vertex_merges_with_its_own_target():
    # 0 has an a-loop and an a-edge to 1, so 0 itself gets merged:
    # regression test for the case "v in roots" in fold().
    G = Graph(["a", "b"])
    G.add_edge(0, 0, "a")
    G.add_edge(0, -1, "a")
    G.add_edge(1, -1, "b")
    G.fold()
    expected = Graph(["a", "b"], n_verts=2)
    expected.add_edge(0, 0, "a")
    expected.add_edge(0, 1, "b")
    assert G == expected


def test_fold_stallings_graph_of_cyclic_subgroup():
    # <a^2, a^3> = <a>: the wedge of an a^2-loop and an a^3-loop folds to one a-loop
    G = Graph(["a"])
    for length in (2, 3):
        loop = Graph(["a"])
        for i in range(length - 1):
            loop.add_edge(i, -1, "a")
        loop.add_edge(length - 1, 0, "a")
        G.Wedge(loop, 0, 0)
    G.fold()
    assert G == Graph(["a"], [[["a"]]])
    assert len(G.get_pi1_gen_set()) == 1


def test_fold_subgroup_membership():
    # H = <ab, ba> in F(a, b)
    G = Graph(["a", "b"])
    for word in (["a", "b"], ["b", "a"]):
        loop = Graph(["a", "b"])
        loop.add_edge(0, -1, word[0])
        loop.add_edge(1, 0, word[1])
        G.Wedge(loop, 0, 0)
    G.fold()
    members = [["a", "b"], ["b", "a"], ["a", "b", "b", "a"], ["a", "b", "a^-1", "b^-1"]]
    non_members = [["a"], ["a", "a"], ["a", "b", "a"]]
    for w in members:
        assert G.read_word(G.basepoint, w) == G.basepoint, w
    for w in non_members:
        assert G.read_word(G.basepoint, w) != G.basepoint, w


def test_fold_folded_graph_is_unchanged():
    G = create_D2n(5)
    before = copy.deepcopy(G)
    assert G.fold() is None
    assert G == before


def test_fold_is_idempotent():
    rng = random.Random(1)
    G = random_graph(rng, ["a", "b"], 20, 15)
    G.fold()
    once = copy.deepcopy(G)
    assert G.fold() is None
    assert G == once


@pytest.mark.parametrize("seed", range(30))
def test_fold_mapping(seed):
    """The mapping sends every old edge to an edge and the old basepoint to the new one."""
    rng = random.Random(seed)
    G = random_graph(rng, ["a", "b"], rng.randint(1, 20), rng.randint(1, 20))
    G.basepoint = rng.randrange(G.n_verts)
    old_edges = list(G.edges())
    old_basepoint, old_n = G.basepoint, G.n_verts
    mapping = G.fold()
    assert_is_folded(G)
    if mapping is None:
        assert G.n_verts == old_n
        return
    assert len(mapping) == old_n
    assert set(mapping) == set(range(G.n_verts))
    assert mapping[old_basepoint] == G.basepoint
    for u, v, label in old_edges:
        assert mapping[v] in G.targets(mapping[u], label)


class RecordingObserver:
    def __init__(self):
        self.calls = []

    def before_glue(self, vertices, fold_edges, reason):
        self.calls.append(("before_glue", reason))

    def after_glue(self, vertex_map):
        self.calls.append(("after_glue",))


@pytest.mark.parametrize("seed", range(20))
def test_fold_with_observer_gives_same_result(seed):
    rng = random.Random(seed)
    G = random_graph(rng, ["a", "b"], rng.randint(1, 15), rng.randint(1, 15))
    observed = copy.deepcopy(G)
    observed.observer = RecordingObserver()
    mapping = G.fold()
    observed_mapping = observed.fold()
    assert observed == G
    assert observed_mapping == mapping
    calls = observed.observer.calls
    assert calls.count(("before_glue", "folding")) == calls.count(("after_glue",))
    assert (len(calls) > 0) == (mapping is not None)


@pytest.mark.parametrize("seed", range(20))
def test_fold_to_fold_seeds(seed):
    """After adding one edge to a folded graph, folding from its endpoints is enough."""
    rng = random.Random(seed)
    G = random_graph(rng, ["a", "b"], rng.randint(1, 20), rng.randint(0, 10))
    G.fold()
    u, w = rng.randrange(G.n_verts), rng.randrange(G.n_verts)
    G.add_edge(u, w, rng.choice(["a", "b", "a^-1", "b^-1"]))
    expected = copy.deepcopy(G)
    expected.fold()
    G.fold(to_fold=[u, w])
    assert G == expected


def test_glue_pairs_with_repeated_pairs():
    # Regression: a pair that has become [s, s] must not shift the other pairs.
    G = Graph(["a"])
    for i in range(5):
        G.add_edge(i, -1, "a")
    expected = copy.deepcopy(G)
    expected.glue([3, 5])
    expected.glue([1, 2])
    G.glue_pairs([[3, 5], [1, 2], [1, 2]])
    assert G == expected
