# All hail Stallings Foldings

A Python implementation of the generalized Stallings-folding algorithm for finitely generated subgroups of amalgams of finite groups, together with a set of general-purpose tools to construct Cayley graphs from finite presentations using stallings foldings.

Cool animations done with [Manim](https://www.manim.community/): the package can render a video of the Cayley graph of a presentation being built, edge by edge and fold by fold.

The function get_red_precover (in precover.py) constructs finite labelled graphs called **reduced precovers**, representing finitely generated subgroups of an amalgam. The implementation follows the six-step construction described in Section 8 of:

> L. Markus-Epstein, *Stallings' Foldings and Subgroups of Amalgams of Finite Groups*.

The finite factors are represented by Cayley graphs, following the combinatorial construction in the paper.

The package also provides tools for computing subgroup presentations, simplifying presentations as in Havas's Reidemeister–Schreier program, and other subgroup queries (freeness, index, membership problem...).


## Features

The package provides tools for:

**Graphs**

* constructing and traversing labelled graphs;
* folding graphs;
* cutting hairs and obtaining cores;
* computing cosets and vertex stabilizers;
* building products of graphs;
* visualizing the resulting labelled graphs;
* exporting graph representations for use with TikZ and LaTeX.

**Groups and subgroups**

* constructing Cayley and relative Cayley graphs;
* constructing the Cayley graph of a finitely presented group;
* simplifying presentations using the Havas algorithm.

**For amalgams of finite groups**

* constructing reduced precovers for finitely generated subgroups of amalgams;
* deciding subgroup membership, index, and freeness;
* computing intersections of finitely generated subgroups;
* extracting a presentation of a subgroup from its reduced precover.

**Animations (with Manim)**

* rendering a video of the construction of the Cayley graph of any finite presentation;
* a layout that relaxes continuously (stress majorization);


## Mathematical setting

### Reduced precovers

Let $G_1$ and $G_2$ be finite groups with isomorphic subgroups identified through an amalgamated subgroup $A$. We consider the amalgamated free product

$$
G := G_1 *_A G_2.
$$

Given a finite list of words

$$
\{h_1,\ldots,h_k\},
$$

the algorithm constructs a finite reduced precover representing the subgroup

$$
H := \langle h_1,\ldots,h_k\rangle \leq G_1 *_A G_2.
$$

The factors $G_1$ and $G_2$ are represented by labelled Cayley graphs. Their vertices represent group elements, while directed labelled edges represent multiplication by generators. The reduced precover of a subgroup is unique, and corresponds to the normal core of the relative Cayley graph $\mathrm{Cay}(G,H)$; see Theorem 7.1 in Markus-Epstein's paper.

### Cayley graphs from finite presentations

Let $G = \langle X \mid R \rangle$ be a finitely presented group, so $G = F(X)/N$, where $N$ is the normal closure of $\langle R \rnalge$ in the free group $F(X)$. The Cayley graph of $G$ is the Stallings graph of $N$.

`get_Cayley` builds it from a single vertex (the identity) by repeating, vertex by vertex in breadth-first order:

1. at current vertex $v$, spelling each relator in $R$ (that is, add to the subgroup represented by the graph the conjugate of each relator by the word leading to $v$);
2. fold the graph (Stallings folding);
3. give $v$ an outgoing edge for every generator it is still missing (if any), creating new vertices.

The subgroup of $F(X)$ represented by the graph thus grows inside $N$ towards all of $N$. The construction terminates, with the complete Cayley graph, if and only if $G$ is finite; for an infinite group it runs until the time budget is spent and returns the partial graph. I believe that, for an infinite group, the partial graphs converge to the Cayley graph if and only if $G$ has solvable word problem.

`get_Cayley_traced` produces the same graph, but traces each relator as a walk of single edges and folds after each relator; it is the version used for the animations.

Further improvements of the algorithm are planned (see [Future work](#future-work)).

## Installation

Clone the repository and install the package from the repository root:

```bash
python -m pip install -e .
```

The main dependencies are:

* NumPy
* SciPy
* NetworkX
* Matplotlib

To render the animations, install the optional Manim dependency as well (Manim also needs [FFmpeg](https://ffmpeg.org/)):

```bash
python -m pip install -e ".[manim]"
```

The project requires Python 3.10 or later.

## Example

The following example uses:

* the dihedral group $D_{12}$ of order 12 with Cayley graph:
![Image](docs/D12_example.png "Cayley graph of D12")
* the cyclic group $C_4$ of order 4:
![Image](docs/C4_example.png "Cayley graph of C4")
* an amalgamated subgroup identifying the reflection $b\in D_{12}$ with $c^2\in C_4$.

```python
from stallings_amalgams import get_red_precover
from stallings_amalgams.groups import create_D2n, create_Cn
from stallings_amalgams.visualization import visualize

# create_D2n(n) constructs the dihedral group with 2n elements.
D12 = create_D2n(6)

# Construct the cyclic group of order 4.
C4 = create_Cn(4)


# Identify b in D12 with c^2 in C4.
# Group elements are represented by their Cayley-graph vertices.
A = {6: 2}

# Generators of the subgroup whose reduced precover is required.
H = [
    ["b"],
    ["a", "b", "a^-1"],
    ["a", "c", "a", "c", "a", "c"],
]

P = get_red_precover(D12, C4, A, H)
visualize(P)
```

The resulting graph is the reduced precover associated with the subgroup generated by `H`.

![Image](docs/D12_C4_example.png "Precover corresponding to H")

Images are obtained with TikZ and LaTeX using the `datatotex()` function in `stallings_amalgams/visualization.py`.

## Example: subgroup queries

Once a reduced precover is available, the usual subgroup questions reduce to graph operations:

```python
from stallings_amalgams import (
    is_subgroup_member,
    subgroup_index,
    is_free,
    intersection,
    get_presentation_of_subgroup,
    simplify_presentation,
)

word = ["a", "b", "a^-1"]

is_subgroup_member(D12, C4, A, H, word)     # membership of word in <H>
subgroup_index(D12, C4, A, H)               # index, or None if infinite
is_free(D12, C4, A, H)                      # freeness

K = [["b", "c"]]
intersection(D12, C4, A, H, K)              # Red precover of H \cap K

pres = get_presentation_of_subgroup(D12, C4, A, H) # Presentation of H!
print(simplify_presentation(pres))
```

## Example: Cayley graph of a finitely presented group

For a group given only by a presentation, `get_Cayley` builds its Cayley graph as described in [Cayley graphs from finite presentations](#cayley-graphs-from-finite-presentations).

```python
from stallings_amalgams import get_Cayley

# The infinite cyclic group: < a | >
G, complete = get_Cayley(
    ["a"],
    [],
    timeout=5.0,
)

print(G.n_verts)     # number of vertices of the constructed graph.
print(complete)      # False, because the group is infinite

# The abelian group C2 x C3: < a, b | a^2, b^3, [a,b] >
G, complete = get_Cayley(
    ["a", "b"],
    [["a", "a"], ["b", "b", "b"], ["a", "b", "a^-1", "b^-1"]],
    timeout=5.0,
)

print(G.n_verts)     # number of vertices. In this case 6.
print(complete)      # True since the group is finite and 5 seconds is enough here.
```

`get_Cayley` returns a pair `(graph, complete)`. If the group is finite and the time budget suffices, `complete` is `True` and `graph` is the full Cayley graph. Otherwise, `graph` is the partial construction reached before the timeout.

## Example: animating the construction of a Cayley graph

`render_demo.py` (in the repository root) renders the construction of the Cayley graph of a presentation with `get_Cayley_traced`. 

```python
from render_demo import render_presentation

# C2 x C3 = < a, b | a^2, b^3, a b a b^-1 >
video = render_presentation(
    ["a", "b"],
    [["a", "a"], ["b", "b", "b"], ["a", "b", "a", "b^-1"]],
    name="C2xC3",
    quality="high_quality",
)
print(video)         # path of the rendered video
```

The first seconds of the resulting video (sped up):

![Animation](docs/CayleyTraced1.gif "Construction of the Cayley graph of C2 x C3")

For an infinite group the construction never finishes; `timeout` (in seconds of animation) decides how long it is shown. The free group on two generators, grown for 40 seconds:

```python
render_presentation(["a", "b"], [], name="Free2", quality="high_quality", timeout=40.0)
```

![Animation](docs/CayleyTracedfree.gif "Cayley graph of the free group on a and b")

Running `python render_demo.py` renders both animations and makes these GIFs.

## Example: semidirect products

For a semidirect product $G_1 \rtimes G_2$, specify the action as a table of conjugation relations. For example, $C_5 \rtimes C_4$ with $b^{-1} a b = a^3$:

```python
from stallings_amalgams import create_Cn, semidirect_product, visualize

C5 = create_Cn(5, ["a"])
C4 = create_Cn(4, ["b"])

G = semidirect_product(
    C5,
    C4,
    {"b": {"a": ["a", "a", "a"]}},     # b^-1 a b = a^3
)
visualize(G)
```

Which outputs:

![Image](docs/C5semiC4_example_py.png "Cayley graph of G")

The `action` dictionary must be a genuine homomorphism $G_2 \to \mathrm{Aut}(G_1)$. This is not verified by the function. The same group can also be obtained from a presentation of the semidirect product (though more slowly). The direct product can be obtained with `direct_product(C5, C4)` from `stallings_amalgams.groups`.


## Package structure

```text
Stallings_amalgams/
├── docs/
│   ├── C4_example.png
│   ├── C5semiC4_example.png
│   ├── C5semiC4_example_py.png
│   ├── CayleyTraced1.gif
│   ├── CayleyTracedfree.gif
│   ├── D12_C4_example.png
│   └── D12_example.png
├── examples/
│   └── D12_C4_Example.py
├── stallings_amalgams/
│   ├── __init__.py
│   ├── graph.py
│   ├── words.py
│   ├── groups.py
│   ├── presentation.py
│   ├── precover.py
│   ├── subgroup.py
│   ├── reidemeister_schreier.py
│   ├── visualization.py
│   └── manim_relax.py
├── tests/
│   └── test_all.py
├── render_demo.py
├── .gitignore
├── pyproject.toml
└── Readme.md
```


The main modules are:

* `graph.py`: labelled-graph representation, graph operations (including folding), and product of graphs;
* `words.py`: utilities for words, labels, and tree paths;
* `groups.py`: constructors for finite groups represented by Cayley graphs, and the Cayley graph construction for finitely presented groups;
* `presentation.py`: the `Presentation` dataclass;
* `precover.py`: the six-step reduced-precover construction;
* `subgroup.py`: subgroup queries (membership, index, freeness, intersection, presentation of subgroup);
* `reidemeister_schreier.py`: simplification of subgroup presentations;
* `visualization.py`: NetworkX, Matplotlib, and TikZ visualization tools;
* `manim_relax.py`: the Manim animation engine (continuously relaxing layout, highlights, labels);
* `render_demo.py`: rendering animations of Cayley graph constructions, and making GIFs of them.


## Project status

This is an independent software project accompanying my study and implementation of the algorithm in Markus-Epstein's paper.


## Future work

Planned improvements include:

* improving API and mathematical documentation;
* generalizing to fundamental groups of graphs of finite groups (i.e. any virtually free group!);
* improving `get_Cayley` using lazy updating (Touikan's method).


## Reference

* L. Markus-Epstein, *Stallings' Foldings and Subgroups of Amalgams of Finite Groups*.
* G. Havas, *A Reidemeister–Schreier program*, Lecture Notes in Mathematics 372 (1974), 347–356.
* N. W. M. Touikan, *A fast algorithm for Stallings' folding process*, International Journal of Algebra and Computation 16 (2006), no. 6, 1031–1045.

## Author

**Jon Merladet Uriguen**  
Postgraduate Researcher  
School of Mathematical Sciences  
University of Southampton
