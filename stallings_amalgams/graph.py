from __future__ import annotations
from stallings_amalgams.words import inverse_label, inverse_word, tree_word
from collections import deque
from collections.abc import Iterable, Iterator
from types import MappingProxyType
from typing import Mapping, Protocol
import networkx as nx
import numpy as np
import copy

# ======================================================================================================================

class GraphObserver(Protocol):
    """
    Optional observer for changes to a Graph.

    Graph itself knows nothing about what the observer does.
    A Manim visualizer can implement these hooks to animate changes.
    """

    def before_add_edge(
        self,
        u: int,
        v: int,
        label: str,
    ) -> None:
        """
        Called before an edge is added to the graph. Tells us the initial and terminal vertices (and if one of them is new),
        and the label of the edge.
        """
        ...

    def after_add_edge(
        self,
        u: int,
        v: int,
        label: str,
        new_vertices: tuple[int, ...],
    ) -> None:
        """
        Called after an edge is added to the graph.
        Tells the observer the vertices' index are, in case they changed.
        """
        ...

    def before_glue(
        self,
        vertices: tuple[int, ...],
        fold_edges: tuple[tuple[int, int, str], ...],
        reason: str,
    ) -> None:
        """
        Called before vertices are glued together. Tells the observer which vertices are being glued.
        """
        ...

    def after_glue(
        self,
        vertex_map: dict[int, int],
    ) -> None:
        """
        Called after vertices are glued together. Tells the observer the indices of the glued vertices, in case they changed.?
        """
        ...

    def before_Wedge(
            self,
            other: Graph,
            vertex: int,
            other_vertex: int,
            vertex_map: dict[int, int],
        ) -> None:
            ...

    def after_wedge_expansion(
            self,
            other: Graph,
            vertex: int,
            other_vertex: int,
        ) -> None:
            ...

    def after_Wedge(
            self,
            other: Graph,
            vertex: int,
            other_vertex: int,
            vertex_map: dict[int, int],
        ) -> None:
            ...

    def before_relator(self, vertex: int, word: list[str]) -> None:
        """
        Optional. Called by ``groups.get_Cayley_traced`` before it traces
        the relator ``word`` as a closed walk of edges starting at ``vertex``.
        """
        ...

    def after_relator(self, vertex: int, word: list[str]) -> None:
        """Optional. Called once the walk of ``word`` is closed (before folding)."""
        ...


class Graph:
    """
    A finite directed labelled graph with explicitly stored inverse edges.

    Internal representation
    -----------------------
    The graph is stored sparsely as a list of adjacency dictionaries::

        self._adj[v][label] = set of terminal vertices of the edges
                              labelled ``label`` that start at ``v``

    Vertices are the integers ``0, ..., n_verts - 1``. For every edge
    ``u --x--> v`` the inverse edge ``v --x^-1--> u`` is stored as well,
    so ``self._adj[v]`` describes every edge incident to ``v``. Empty sets
    are never stored.

    The dense adjacency matrices of earlier versions are still available,
    read-only, through the :attr:`mat` property. They are built on demand
    from ``self._adj`` and cached until the graph next changes.
    """

    def __init__(
        self,
        labels: list[str] | set[str],
        G: np.ndarray | None = None,
        basepoint: int = 0,
        observer: GraphObserver | None = None,
        *,
        n_verts: int | None = None,
    ) -> None:
        """
        Initialize a finite directed labelled graph.

        For every supplied positive label, the corresponding inverse
        label is added automatically.

        Parameters
        ----------
        labels : list[str] | set[str]
        Edge labels used in the graph. A corresponding inverse label
        of the form "label^-1" is added automatically when it is
        not already present.


        G : numpy.ndarray, optional
        A predefined labelled incidence matrix. The entry `G[i][j]`
        should contain the labels of the directed edges from vertex
        `i` to vertex `j`.

        If omitted, the graph is initialized with ``n_verts`` vertices
        (one by default) and no edges.

        basepoint : int, default=0
        Index of the distinguished basepoint vertex.

        observer : GraphObserver, optional
        An optional observer that is notified of changes to the graph.

        n_verts : int, optional (keyword only)
        Number of vertices of an edgeless graph. Ignored when ``G`` is
        given.

        Raises
        ------
        ValueError
        If the graph has no vertices, if the basepoint is outside the
        valid vertex range, or if no edge labels are supplied.
        TypeError
        If a label is not a string.

        Notes
        -----
        For each edge labelled ``x`` from vertex ``i`` to vertex ``j``,
        the graph also stores an inverse edge labelled ``x^-1`` from
        vertex ``j`` to vertex ``i``.
        """
        if not labels:
            raise ValueError("At least one edge label must be supplied.")

        if not all(isinstance(label, str) for label in labels):
            raise TypeError("Every edge label must be a string.")

        if G is not None:
            n = len(G)
        elif n_verts is not None:
            n = int(n_verts)
        else:
            n = 1

        if n <= 0:
            raise ValueError("The graph must have at least one vertex.")

        if not 0 <= basepoint < n:
            raise ValueError(
                f"basepoint must be between 0 and {n - 1}"
            )

        self.labels = set(labels)

        self.labels |= {f"{label}^-1" for label in self.labels if label[-3:]!="^-1"}

        # Labels in insertion order (the iteration order of the old `mat`
        # dictionary); used wherever the order of labels is observable,
        # e.g. the order in which folds are animated.
        self._label_order: dict[str, None] = dict.fromkeys(self.labels)

        self._adj: list[dict[str, set[int]]] = [{} for _ in range(n)]

        self._version = 0          # bumped on every structural change
        self._mat_cache = None     # (version, matrices) for the `mat` property

        self.basepoint = basepoint

        self.observer = observer

        if G is not None:  # Matrices already given
            self.predefined(G)

    # ------------------------------------------------------------------
    # Basic bookkeeping
    # ------------------------------------------------------------------

    @property
    def n_verts(self) -> int:
        """Number of vertices of the graph."""
        return len(self._adj)

    def _sync_label_order(self) -> None:
        """Append labels of ``self.labels`` not yet in ``_label_order``."""
        for label in self.labels:
            if label not in self._label_order:
                self._label_order[label] = None

    def _touch(self) -> None:
        """Record that the graph structure changed (invalidates `mat`)."""
        self._version += 1

    def __deepcopy__(self, memo):
        # The cached read-only `mat` view cannot be deep-copied; drop it.
        cls = self.__class__
        new = cls.__new__(cls)
        memo[id(self)] = new
        for key, value in self.__dict__.items():
            if key == "_mat_cache":
                new._mat_cache = None
            else:
                setattr(new, key, copy.deepcopy(value, memo))
        return new

    def _set_adj(self, adj: list[dict[str, set[int]]]) -> None:
        self._adj = adj
        self._touch()

    @property
    def mat(self) -> Mapping[str, np.ndarray]:
        """
        Read-only dense view of the graph: one ``n_verts x n_verts``
        0/1 matrix per label. Entry ``[i, j]`` of ``mat[label]`` is 1
        exactly when there is an edge ``i --label--> j``.

        Kept for backwards compatibility and for code (such as the Manim
        observer) that works with matrices. It is rebuilt only after the
        graph changes, but building it costs O(labels * n_verts^2), so
        algorithms should use :meth:`targets` / :meth:`edges` instead.
        The returned mapping and arrays cannot be modified.
        """
        if self._mat_cache is not None and self._mat_cache[0] == self._version:
            return self._mat_cache[1]

        n = self.n_verts
        self._sync_label_order()
        mats = {label: np.zeros((n, n), dtype=int) for label in self._label_order}
        for u, nbrs in enumerate(self._adj):
            for label, targets in nbrs.items():
                row = mats[label][u]
                for v in targets:
                    row[v] = 1
        for m in mats.values():
            m.setflags(write=False)

        view = MappingProxyType(mats)
        self._mat_cache = (self._version, view)
        return view

    def targets(self, vertex: int, label: str) -> frozenset[int]:
        """
        Return the terminal vertices of the edges labelled ``label``
        that start at ``vertex``.
        """
        return frozenset(self._adj[vertex].get(label, ()))

    def edges(self, positive_only: bool = False) -> Iterator[tuple[int, int, str]]:
        """
        Iterate over the edges ``(u, v, label)`` of the graph.

        With ``positive_only=True`` the inverse-labelled edges are
        skipped, so each geometric edge is reported once.
        """
        for u, nbrs in enumerate(self._adj):
            for label, ts in nbrs.items():
                if positive_only and label.endswith("^-1"):
                    continue
                for v in sorted(ts):
                    yield (u, v, label)

    def degree(self, vertex: int) -> int:
        """Number of stored edges starting at ``vertex`` (inverses included)."""
        return sum(len(ts) for ts in self._adj[vertex].values())

    def is_complete(self) -> bool:
        """True when every label can be read from every vertex."""
        return all(
            nbrs.get(label)
            for nbrs in self._adj
            for label in self.labels
        )

    def make_trivial(self) -> None:
        """Replace the graph by a single vertex with no edges (labels kept)."""
        self.basepoint = 0
        self._set_adj([{}])

    def _relabel(self, mapping: list[int | None], new_n: int) -> None:
        """
        Rebuild the graph through a vertex map, in O(V + E).

        ``mapping[v]`` is the new index of old vertex ``v`` or ``None`` if
        the vertex is deleted (together with all its edges). Several old
        vertices may share a new index, which glues them; parallel edges
        created this way are merged, as with the old ``|=`` on matrices.
        The basepoint must not be deleted.
        """
        new_adj: list[dict[str, set[int]]] = [{} for _ in range(new_n)]
        for v, nbrs in enumerate(self._adj):
            nv = mapping[v]
            if nv is None or nbrs is None:
                continue
            row = new_adj[nv]
            for label, ts in nbrs.items():
                mapped = {mapping[t] for t in ts}
                mapped.discard(None)
                if not mapped:
                    continue
                existing = row.get(label)
                if existing is None:
                    row[label] = mapped
                else:
                    existing |= mapped

        new_basepoint = mapping[self.basepoint]
        if new_basepoint is None:
            raise ValueError("The basepoint vertex cannot be removed.")
        self.basepoint = new_basepoint
        self._set_adj(new_adj)

    def _remove_edge(self, u: int, v: int, label: str) -> None:
        """Remove the edge ``u --label--> v`` and its inverse, if present."""
        for a, b, lab in ((u, v, label), (v, u, inverse_label(label))):
            ts = self._adj[a].get(lab)
            if ts is not None:
                ts.discard(b)
                if not ts:
                    del self._adj[a][lab]
        self._touch()

    def _remove_vertices(self, vertices: Iterable[int]) -> None:
        """
        Remove several vertices and their incident edges at once,
        reindexing the survivors in order. Equivalent to calling
        :meth:`remove_vertex` on them in decreasing order.
        """
        removed = set(vertices)
        if not removed:
            return
        if self.basepoint in removed:
            raise ValueError("The basepoint vertex cannot be removed.")
        mapping: list[int | None] = []
        k = 0
        for v in range(self.n_verts):
            if v in removed:
                mapping.append(None)
            else:
                mapping.append(k)
                k += 1
        self._relabel(mapping, k)

    def _notify(self, method: str, *args, **kwargs) -> None:
        """
        Call an observer hook if an observer is installed and implements it.
        """
        if self.observer is None:
            return

        callback = getattr(self.observer, method, None)

        if callback is not None:
            callback( *args, **kwargs)

    def predefined(self, g):
        """
        Register a predefined graph.

        Parameters
        ----------
        g : list
            An incidence matrix in which each entry is a list containing the
            labels of the directed edges from vertex i to vertex j.
        """
        if isinstance(g, np.ndarray) and g.size == 0:   # no edges at all
            return
        for i, row in enumerate(g):
            for j, cell in enumerate(row):
                for label in cell:
                    self.add_edge(i, j, str(label))


    def __eq__(self, other):
        if not isinstance(other, Graph):
            return NotImplemented

        if self.labels != other.labels:
            return False

        if self.n_verts != other.n_verts:
            return False

        if self.basepoint != other.basepoint:
            return False

        for a, b in zip(self._adj, other._adj):
            if {k: s for k, s in a.items() if s} != {k: s for k, s in b.items() if s}:
                return False

        return True

    __hash__ = None  # mutable, defines __eq__

    def get_cosets(self) -> dict[int, list[str]]:
        """
        Returns elements of the graph self via dict of elements with value a word on self.labels to get there.
        -------
        None.

        """


        elements = {}
        seen = set()

        start = (self.basepoint,[]) # vertex and how to get there from basepoint
        stack = [start]
        seen.add(start[0])

        while stack:
            v = stack.pop()
            elements[v[0]]=v[1]

            for label in self.labels:
                w = self.next_vertex(v[0],label)
                if w is None:
                    continue
                if w not in seen:
                    seen.add(w)
                    stack.append((w,v[1]+[label]))

        return elements

    def add_edge(self,  vert_ini: int,  vert_end: int, label: str) -> None:
        """
        Add a directed edge, together with its inverse, between the specified
        initial and terminal vertices.

        Parameters
        ----------
        vert_ini : int
            Index of the initial vertex. If ``vert_ini == -1``, a new initial
            vertex is created.

        vert_end : int
            Index of the terminal vertex. If ``vert_end == -1``, a new terminal
            vertex is created.

        label : str
            Label assigned to the directed edge. If label not in self.labels,
            adds it to the set of labels.

        Notes
        -----
        If an edge labelled ``x`` is added from ``vert_ini`` to ``vert_end``,
        an inverse edge labelled ``x^-1`` is also added from ``vert_end`` to
        ``vert_ini``. Runs in O(1).
        """
        self._notify(
            "before_add_edge",
            vert_ini,
            vert_end,
            label,
        )
        new_vertices = []
        vert_ini = int(vert_ini)
        vert_end = int(vert_end)

        inverse = inverse_label(label)
        if vert_ini == -1:
            self._adj.append({})
            vert_ini = self.n_verts - 1
            new_vertices.append(vert_ini)
        if vert_end == -1:
            self._adj.append({})
            vert_end = self.n_verts - 1
            new_vertices.append(vert_end)
        if label not in self.labels:
            self.labels |= {label, inverse}
            self._label_order[label] = None
            self._label_order[inverse] = None

        self._adj[vert_ini].setdefault(label, set()).add(vert_end)
        self._adj[vert_end].setdefault(inverse, set()).add(vert_ini)
        self._touch()

        self._notify(
            "after_add_edge",
            vert_ini,
            vert_end,
            label,
            tuple(new_vertices),
        )

    def remove_vertex(self, vertex: int) -> None:
        """
        Remove a vertex and all edges incident to it.

        Vertices with larger indices are subsequently reindexed.

        Parameters
        ----------
        vertex : int
            Index of the vertex to remove.

        Raises
        ------
        IndexError
            If ``vertex`` is not a valid vertex index.

        ValueError
            If ``vertex`` is the graph's basepoint.

        Notes
        -----
        Removing a vertex decreases by one the indices of all vertices that
        originally had indices greater than ``vertex``. The basepoint index
        is adjusted accordingly.
        """
        if not 0 <= vertex < self.n_verts:
            raise IndexError(
                f"vertex must be between 0 and {self.n_verts - 1}"
            )

        if vertex == self.basepoint:
            raise ValueError("The basepoint vertex cannot be removed.")

        self._remove_vertices([vertex])

    def remove_redundant_component(self, C, group, G1, G2):
        """
        Remove a redundant monochromatic component as in
        Definition 6.13 / the construction preceding Lemma 6.17.
        """

        C = set(C)

        # Special case: the whole graph is the component.
        if C == set(range(self.n_verts)):
            self.make_trivial()
            return

        # Bichromatic vertices survive.
        VB = self.bichromatic_vertices(G1, G2, C)

        # These are the vertices that must actually be removed.
        VM = C - VB

        # Remove all edges belonging to C.
        group_labels = set(group.labels)
        for u in C:
            nbrs = self._adj[u]
            for label in list(nbrs):
                if label not in group_labels:
                    continue
                kept = {v for v in nbrs[label] if v not in C}
                if kept:
                    nbrs[label] = kept
                else:
                    del nbrs[label]
        self._touch()

        # Remove monochromatic vertices.
        self._remove_vertices(VM)

    def plot_matrix(self):
        """
        Print incidence matrices in readable way
        """
        result = [[[] for _ in range(self.n_verts)] for _ in range(self.n_verts)]
        self._sync_label_order()
        for label in self._label_order:
            for i, nbrs in enumerate(self._adj):
                for j in sorted(nbrs.get(label, ())):
                    result[i][j].append(label)
        if result==[[[]]]:
            print("The graph only has one vertex: \n")
        output=""
        max_width = max(len(str(cell))  for row in result for cell in row)
        for row in result:
            row_str = ' '.join(str(cell).center(max_width) for cell in row)
            output += f"{row_str}\n\n"

        print(output)


    def _glue_vertex_map(
        self,
        vertices: tuple[int, ...],
    ) -> dict[int, int]:
        """
        Return the old-to-new vertex map for identifying vertices.

        The smallest vertex survives; the other vertices are deleted and
        higher indices shift down. Runs in O(V).
        """
        vertices = set(vertices)

        if not vertices:
            return {
                v: v
                for v in range(self.n_verts)
            }

        survivor = min(vertices)

        vertex_map = {}
        shift = 0

        for v in range(self.n_verts):

            if v in vertices:
                vertex_map[v] = survivor
                if v != survivor:
                    shift += 1

            else:
                vertex_map[v] = v - shift

        return vertex_map

    def glue(self,
        vertices: list[int],
        *,
        fold_edges: tuple[tuple[int, int, str], ...] = (),
        reason : str = "manual"
    ) -> None | dict[int, int]:
        """
        Glue the specified vertices into a single vertex.

        The vertex with the smallest index survives. All other vertices in
        ``vertices`` are deleted, and their incident edges are transferred
        to the surviving vertex. Runs in O(V + E).

        Parameters
        ----------
        vertices : list[int]
            Indices of the vertices to glue.

        Raises
        ------

        IndexError
            If any supplied vertex index is invalid.

        Notes
        -----
        If the basepoint belongs to ``vertices``, the surviving vertex
        becomes the new basepoint. Otherwise, the basepoint index is adjusted
        to account for deleted vertices with smaller indices.
        """
        vertices = sorted({int(v) for v in vertices})

        if len(vertices) <= 1:
            return

        if any(vertex < 0 or vertex >= self.n_verts for vertex in vertices):
            raise IndexError(
                f"Vertex indices must be between 0 and {self.n_verts - 1}."
            )
        vertex_map = self._glue_vertex_map(vertices)

        self._notify(
            "before_glue",
            tuple(vertices),
            fold_edges,
            reason,
        )

        new_n = self.n_verts - (len(vertices) - 1)
        self._relabel([vertex_map[v] for v in range(self.n_verts)], new_n)

        # Notification
        self._notify(
            "after_glue",
            vertex_map,
        )
        return vertex_map

    def glue_pairs(self,pairs: list[list[int,int]]) -> None:
        """
        Glue all pairs of vertices in pairs (indices refer to the graph
        before any gluing). The pairs are consumed from the list.

        Without an observer, all pairs are merged with a union-find
        structure and the graph is rebuilt once, in O(V + E + k).
        With an observer, the pairs are glued one at a time (as before),
        so that every identification can be animated.
        """
        if self.observer is not None:
            while pairs:
                a, b = pairs.pop()
                a, b = int(a), int(b)
                if a == b:
                    continue   # already identified: nothing to glue or reindex
                vertex_map = self._glue_vertex_map((a, b))
                self.glue([a, b])
                for p in pairs:
                    p[0] = vertex_map[int(p[0])]
                    p[1] = vertex_map[int(p[1])]
            return

        parent = list(range(self.n_verts))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        while pairs:
            a, b = pairs.pop()
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

        self._compact(find)

    def _compact(self, find) -> None | list[int]:
        """
        Glue every vertex to its union-find root ``find(v)`` and renumber.

        Each class is represented by its smallest vertex and the classes
        keep the order of their smallest vertices, so the result equals
        what repeated :meth:`glue` calls (smallest survives) would give.
        """
        new_index: dict[int, int] = {} # indices of the roots
        mapping: list[int] = []
        for v in range(self.n_verts):
            r = find(v)
            if r not in new_index:
                new_index[r] = len(new_index) # Here the roots are numbered
            mapping.append(new_index[r])
        if len(new_index) == self.n_verts:
            return None
        self._relabel(mapping, len(new_index))
        return mapping


    def fold(self, 
        to_fold: list|None = None, # Only use if unfolded vertices is known
    ) -> None | list[int]:
        """
        Fold the graph until no further foldings are possible.

        Implements the almost linear folding algorithm of Touikan
        ("A fast algorithm for Stallings' folding process",
        arXiv:0805.2348):

        * the vertices form a disjoint-set (union-find) forest, with union
          by size and path halving;
        * edge endpoints are *not* rewritten when vertices merge; they are
          resolved lazily with ``find`` when read;
        * a worklist holds the vertices that may still be unfolded. After
          a merge only the surviving vertex is re-examined, never the
          whole graph;
        * the edge sets of the merged vertices are combined smaller into
          larger.

        The graph is renumbered once at the end. Each final vertex is the
        class of its smallest original vertex, and the classes keep the
        order of their smallest vertices, so the result is exactly the
        graph the previous (matrix based) implementation produced.

        Total cost is O((V + E) log V) set operations in the worst case,
        and close to linear in practice, instead of the previous
        O(labels * V^3).

        If an observer is attached the folds are instead performed one at
        a time through :meth:`glue`, in the same order as the previous
        implementation, so that every fold can be animated.

        to_fold: list|None = None
        list of known (posibly) unfolded vertices. If inputed wrong, final graph might be unfolded. This 
        function does not check final graph is folded.

        Output: list[int] | None
        mapping[old] = new index of every vertex, or None if the graph is unchanged
        """
        if self.observer is not None:
            return self._fold_observed()
            
        
        n = self.n_verts
        adj: list[dict[str, set[int]] | None] = self._adj
        parent = list(range(n))
        size = [sum(len(ts) for ts in nbrs.values()) + 1 for nbrs in adj]

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> int:
            """Merge the classes of roots a and b; return the new root."""
            if size[a] < size[b]: # adding edges from slammer to bigger so less work is done.
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
            big, small = adj[a], adj[b]
            for label, ts in small.items():
                existing = big.get(label)
                if existing is None:
                    big[label] = ts
                else:
                    existing |= ts
            adj[b] = None
            return a
        
        if to_fold is None:
            to_fold = list(range(n))
        else:
            to_fold = list(to_fold) # Make a copy so we don't modify the input list.
        merged = False

        while to_fold:
            v = find(to_fold.pop())
            for label, ts in adj[v].items():
                if len(ts) <= 1:
                    continue
                roots = {find(t) for t in ts}
                if len(roots) == 1:
                    adj[v][label] = roots      # lazy endpoint update
                    continue
                # Fold: all the targets of `label` at v become one vertex.
                merged = True
                v_merged = v in roots
                r = roots.pop()
                for other in roots:
                    r = union(r, other)    # other must be a root.

                to_fold.append(r)
                if v_merged:
                    break                  # v might have been merged, must do find(v) again

                adj[v][label] = {r}        # safe: union didn't touch adj[v]
                # no break: adj[v] is unchanged, keep scanning v's other 
                # labels, if all labels are done without merging v, then v is folded!

        # adj may contain None for absorbed vertices; _relabel skips them.
        if merged:
            mapping = self._compact(find)            # resolve stale endpoints, drop None rows, renumber
            self._touch()
            return mapping
        return None
    
    def _fold_observed(self) -> None| list[int]:
        """
        Fold one identification at a time, notifying the observer.

        Uses the same search order as the original implementation (for
        each positive label, the first vertex with two outgoing or two
        incoming edges with that label), so animations are unchanged.
        Each glue costs O(V + E) on the sparse representation.
        """
        mapping = list(range(self.n_verts))
        folded_any = False
        while True:
            fold_found = False
            self._sync_label_order()
            for label in list(self._label_order):
                if label.endswith("^-1"):
                    continue
                inverse = inverse_label(label)
                for vertex in range(self.n_verts):
                    R = sorted(self._adj[vertex].get(label, ()))
                    if len(R) > 1:
                        glue_map = self.glue(
                            R,
                            fold_edges=tuple((vertex, x, label) for x in R),
                            reason="folding",
                        )
                        folded_any = True
                        mapping = [glue_map[v] for v in mapping]
                        fold_found = True
                        break

                    R = sorted(self._adj[vertex].get(inverse, ()))
                    if len(R) > 1:
                        glue_map = self.glue(
                            R,
                            fold_edges=tuple((x, vertex, label) for x in R),
                            reason="folding",
                        )
                        folded_any = True
                        mapping = [glue_map[v] for v in mapping]
                        fold_found = True
                        break

            if not fold_found:
                if folded_any:
                    return mapping
                else:
                    return None


    def cut_hairs(self) -> None:
        """
        Remove all hairs from the graph.

        A hair is a non-basepoint vertex of valence at most one. When a hair
        is removed, another vertex may become a hair, so the procedure is
        repeated until no hairs remain.

        The basepoint is never removed.

        Notes
        -----
        The graph stores inverse edges explicitly. Therefore, counting the
        outgoing edges for every label also counts the edges that are
        incoming with respect to the corresponding positive label.

        Hairs are peeled with a queue and all of them are deleted in a
        single rebuild, in O(V + E).

        This method modifies the graph in place.
        """
        valence = [self.degree(v) for v in range(self.n_verts)]
        removed: set[int] = set()
        queue = deque(
            v for v in range(self.n_verts)
            if v != self.basepoint and valence[v] <= 1
        )

        while queue:
            v = queue.popleft()
            if v in removed:
                continue
            removed.add(v)
            for label, ts in self._adj[v].items():
                inverse = inverse_label(label)
                for w in ts:
                    if w in removed or w == v:
                        continue
                    # w loses its edge (w --inverse--> v)
                    valence[w] -= 1
                    if w != self.basepoint and valence[w] <= 1:
                        queue.append(w)

        self._remove_vertices(removed)


    def is_monochromatic_vertex(self, vertex, G1, G2):
        """
        True exactly when every edge incident to `vertex` is labelled
        by a generator from `G1` (or its inverse).

        A vertex with no incident edges is treated as non-monochromatic.
        """
        other_generators = G2.labels

        has_edge = False

        # Inverse edges are stored, so the outgoing edges at `vertex`
        # describe all its incident edges.
        for label, ts in self._adj[vertex].items():
            if not ts:
                continue

            has_edge = True

            # label belongs to the other factor
            if label in other_generators:
                return False

        return has_edge

    def monochromatic_vertices(
        self,
        G1: Graph,
        G2: Graph,
    ) -> set[int]:
        """
        Return the vertices that are monochromatic with respect to ``G1``.

        A vertex is considered ``G1``-monochromatic if every edge incident
        to it is labelled by a generator of ``G1`` or by the inverse of such
        a generator. An isolated vertex is not considered monochromatic.

        Parameters
        ----------
        G1 : Graph
            Cayley graph of the factor whose labels determine whether a
            vertex is monochromatic.

        G2 : Graph
            Cayley graph of the other factor.

        Returns
        -------
        set[int]
            Indices of the vertices that are monochromatic with respect to
            ``G1``.
        """
        return {
            v for v in range(self.n_verts)
            if self.is_monochromatic_vertex(v,  G1, G2)
        }
    def bichromatic_vertices(self,G1,G2,component = None):
        """
        Parameters
        ----------
        G1 : graph
        G2 : graph

        Returns
        -------
        set
            Bichromatic vertices of self contained in component.
            If no component given, assumes component is all graph

        """
        if component is None:
            component = range(self.n_verts)
        return {
            i for i in component
            if not self.is_monochromatic_vertex(i, G1, G2)
            and not self.is_monochromatic_vertex(i, G2, G1)
        }



    def spanning_tree_data(
        self: Graph,
        root: int | None = None,
    ) -> tuple[
        dict[int, int | None],
        dict[int, str],
        list[tuple[int, int, str]],
    ]:
        """
        Construct a rooted spanning tree of a connected labelled graph. Assumes
        folded graph

        Parameters
        ----------
        graph : Graph
            Connected labelled graph.

        root : int or None
            Root of the spanning tree. If ``None``, the graph basepoint is
            used.

        Returns
        -------
        parent : dict[int, int or None]
            Parent of each vertex in the spanning tree. The root has parent
            ``None``.

        parent_label : dict[int, str]
            For each non-root vertex, the label of the tree edge directed
            from its parent to that vertex.

        outside_edges : list[tuple[int, int, str]]
            Edges outside the spanning tree. Each edge is represented once
            as ``(source, target, label)``.
        """
        if root is None:
            root = self.basepoint
        if not 0 <= root < self.n_verts:
            raise ValueError("root must be a vertex of the graph")

        queue = deque([root])
        parent = {root : None}
        parent_label = {}
        outside_edges = []

        while queue:
            v = queue.popleft()
            for label in self.labels:
                if v != root and label == inverse_label(parent_label[v]):
                    continue
                for u in sorted(self._adj[v].get(label, ())):
                    if u in parent:
                        if not label.endswith("^-1"):
                            outside_edges.append((v,u,label))
                        continue
                    parent[u] = v
                    parent_label[u] = label
                    queue.append(u)
        return parent, parent_label, outside_edges

    def _component_of(self, start: int, labels: set[str] | None = None) -> set[int]:
        """Vertices reachable from ``start`` along edges with the given labels."""
        seen = {start}
        stack = [start]
        while stack:
            v = stack.pop()
            for label, ts in self._adj[v].items():
                if labels is not None and label not in labels:
                    continue
                for w in ts:
                    if w not in seen:
                        seen.add(w)
                        stack.append(w)
        return seen

    def basepoint_component(self):
            """
            Return the connected component of the graph containing the basepoint.

            Returns:
                Graph
            """
            component = self._component_of(self.basepoint)
            vertices = sorted(component)
            new_index = {v: i for i, v in enumerate(vertices)}

            base_component = Graph(self.labels, n_verts=len(vertices))
            base_component._set_adj([
                {
                    label: {new_index[w] for w in ts}
                    for label, ts in self._adj[v].items()
                    if ts
                }
                for v in vertices
            ])
            base_component.basepoint = new_index[self.basepoint]
            return base_component


    def monochromatic_components(self, G: Graph) -> list[dict]:
        """
        Return the connected X-components of the graph. Where X is the gens of G.

        generators:
            set/list of positive generators belonging to one factor.

        Returns:
            list of sets of vertices. Components consisting of a single
            isolated vertex are not returned.
        """
        generators = set(G.labels)

        components = []
        seen = set()

        for start in range(self.n_verts):
            if start in seen:
                continue
            if not any(
                ts for label, ts in self._adj[start].items()
                if label in generators
            ):
                continue

            component = self._component_of(start, generators)
            seen |= component
            components.append(component)

        return components

    def is_redundant_component(self, C, G1, G2, A):
        """
        Determine whether the monochromatic component C is redundant
        according to Definition 6.13.

        Returns:
            (True/False, factor, K)
        """

        components1 = self.monochromatic_components(G1)
        components2 = self.monochromatic_components(G2)


        # Determine which factor C belongs to.
        if C in components1:
            group = G1
            A_elements = set(A.keys())
        elif C in components2:
            group = G2
            A_elements = set(A.values())
        else:
            raise ValueError("C is not a monochromatic component.")


        # ------------------------------------------------------------
        # Case 2: at least two monochromatic components.
        # ------------------------------------------------------------

        VB = self.bichromatic_vertices(G1, G2, C)

        # Definition 6.13(2) starts with theta in VB(C).
        if not VB:
            return False, group, None

        theta = next(iter(VB))

        K = self.stabilizer(theta, group)

        # (i) K <= A
        if not K <= A_elements:
            return False, group, K

        # (ii) |VB(C)| = [A : K]
        index = len(A_elements) // len(K)

        if len(VB) != index:
            return False, group, K

        # (iii) basepoint condition
        if self.basepoint not in C:
            return True, group, K

        if self.basepoint in VB and K == {group.basepoint}:
            return True, group, K

        return False, group, K

    def next_vertex(self, vertex: int, label: str) -> int:
        """
        Follow one directed edge labelled `label`.

        Returns None if no such edge exists.
        Raises ValueError if the graph is not well-labelled.
        """
        if label not in self.labels:
            raise ValueError(f"Unknown label: {label}")

        targets = self._adj[vertex].get(label)

        if not targets:
            return None

        if len(targets) > 1:
            raise ValueError(
                f"Graph is not well-labelled: vertex {vertex} "
                f"has multiple outgoing {label}-edges."
                "Consider folding."
            )

        return next(iter(targets))

    def read_word(self, start: int, word: list[str]) -> int | None:
        """
        Read a word from `start`. Word must be a list of gen and inverses.

        Returns:
            terminal vertex, or None if the path is not defined.
        """
        vertex = start

        for label in word:
            vertex = self.next_vertex(vertex, label)

            if vertex is None:
                return None

        return vertex

    def stabilizer(self, vertex: int,group: Graph) -> set:
        """
        Return the subgroup of `group` represented by loops at `vertex` in self.

        Assumes group is a graph object representing its cayley graph'
        Furhthermore, assumes self is already a cover of group!!
        """
        K = set()
        elements = group.get_cosets()

        for g,word in elements.items():
            endpoint = self.read_word(vertex, word)

            if endpoint == vertex:
                K.add(g)

        return K
    @staticmethod
    def rel_cayley(G,H: dict[int]):
        """
        Get rel cayley graph of H in G. H given by subset of elements of G

        Returns
        Graph object corresponding to Cay(G,H)

        This works because cayley graph with identifications is still G-based.
        So G-based + (stabilizer = H) + saturated  implies isomorphic to rel cayley graph.
        G-based comes from the fact that if a path p in the cayley graph after identification
        labels 1, then we can find a path in
        original cayley graph with same label that has to be closed. So folding
        closes the path p.

        """
        D = copy.deepcopy(G)
        H = set(H) | {G.basepoint}
        D.glue(list(H))
        D.fold()
        return D

    def _wedge_vertex_map(
        self,
        other: Graph,
        vertex: int,
        other_vertex: int,
    ) -> dict[int, int]:
        """
        Return the final vertex index of each vertex of `other`
        after attaching it to `self`.

        Keys are vertex indices in `other`.
        Values are indices in the resulting graph.
        """
        n1 = self.n_verts

        vertex_map = {}

        for j in range(other.n_verts):

            if j == other_vertex:
                vertex_map[j] = vertex

            elif j < other_vertex:
                vertex_map[j] = n1 + j

            else:
                vertex_map[j] = n1 + j - 1

        return vertex_map

    def Wedge(self,G2,u,v):
        """
        Does the disjoint union of the two graphs self, G2 and then
        identifies the vertex u of self with the vertex v of G2.
        So basically, the wedge along the vertices u and v of self and
        G2 respectively.  Assumes gens of self and G2 are different

        Without an observer the copy of G2 is written directly into its
        final position, in O(size of G2). With an observer the disjoint
        union is built first and then glued, so it can be animated.

        Param:
        self,G2 Graph: Graph objects
            u int: Index of vertex of self
            v int: Index of vertex of G2
        Output:
            The Graph object corresponding to the mentioned wedge
        """
        u = int(u)
        v = int(v)
        if not 0 <= u < self.n_verts:
            raise IndexError("Invalid attachment vertex in self.")

        if not 0 <= v < G2.n_verts:
            raise IndexError("Invalid attachment vertex in G2.")

        # Snapshot G2 (it may be self).
        other_adj = [
            {label: set(ts) for label, ts in nbrs.items()}
            for nbrs in G2._adj
        ]
        other_labels = set(G2.labels)

        vertex_map = self._wedge_vertex_map(
            G2,
            u,
            v,
        )

        if self.observer is None:
            self._adj.extend({} for _ in range(len(other_adj) - 1))
            for j, nbrs in enumerate(other_adj):
                row = self._adj[vertex_map[j]]
                for label, ts in nbrs.items():
                    row.setdefault(label, set()).update(vertex_map[t] for t in ts)
            self.labels |= other_labels
            self._sync_label_order()
            self._touch()
            return

        self._notify(
            "before_Wedge",
            G2,
            u,
            v,
            vertex_map,
        )

        n1 = self.n_verts
        for nbrs in other_adj:
            self._adj.append({
                label: {n1 + t for t in ts}
                for label, ts in nbrs.items()
            })
        self.labels |= other_labels
        self._sync_label_order()
        # h()

        self._notify(
            "after_wedge_expansion",
            G2,
            u,
            v,
        )

        self.glue([u,n1+v],
            reason="wedge"
        )

        self._notify("after_Wedge", G2, u, v, vertex_map)

    def _to_multidigraph(self, positive_only: bool = False) -> nx.MultiDiGraph:
        H = nx.MultiDiGraph()
        H.add_nodes_from(range(self.n_verts))
        H.add_edges_from(
            (u, v, {"label": label})
            for u, v, label in self.edges(positive_only=positive_only)
        )
        return H

    @staticmethod
    def isomorphic_cayley_graphs(G1, G2):
        """
        Check whether two Cayley graphs are identical up to a renumbering
        of vertices.

        Parameters
        ----------
        G1, G2 : Graph

        Returns
        -------
        bool
        """
        if G1.labels != G2.labels:
            return False

        H1 = G1._to_multidigraph()
        H2 = G2._to_multidigraph()

        edge_match = nx.algorithms.isomorphism.categorical_multiedge_match(
            "label", None
        )

        return nx.is_isomorphic(H1, H2, edge_match=edge_match)

    def get_pi1_gen_set(self: Graph, root = None) -> list[list[str]]:
        """
        Returns the based loops associated with edges outside a spanning tree.

        Each returned word has the form ``p_v x p_u^-1``, where ``v --x--> u``
        is an outside edge and ``p_v``, ``p_u`` are tree paths from the root.

        Parameters
        ----------
        graph : Graph
        Connected folded inverse graph. Each edge is assumed to have an
        explicitly stored inverse edge.

        root : int or None, optional
        Root of the spanning tree. If ``None``, ``graph.basepoint`` is used.

        Returns
        -------
        list[list[str]]



        """
        gen_set = []
        if root is None:
            root = self.basepoint
        parent, parent_label, outside_edges = self.spanning_tree_data(root)
        for (v,u,label) in outside_edges:
            pv = tree_word(v,parent,parent_label)
            pu = tree_word(u,parent,parent_label)
            gen_set.append(pv + [label] + inverse_word(pu))
        return gen_set

    def to_networkx(self):
        # One directed edge for each positive label.
        return self._to_multidigraph(positive_only=True)


def product_graph(G1: Graph, G2: Graph) -> Graph:
    """
    Construct the synchronous labelled product of two graphs.

    The vertices of the product are ordered pairs ``(v1, v2)``, where
    ``v1`` is a vertex of ``G1`` and ``v2`` is a vertex of ``G2``. The
    pair ``(v1, v2)`` is represented internally by the integer

    v1 * G2.n_verts + v2.

    There is an edge

    (v1, v2) --label--> (u1, u2)

    precisely when both coordinate graphs contain the corresponding
    labelled edges

    v1 --label--> u1

    and

    v2 --label--> u2.

    Parameters
    ----------
    G1 : Graph
    First labelled graph.

    G2 : Graph
    Second labelled graph.

    Returns
    -------
    Graph
    The synchronous labelled product of ``G1`` and ``G2``.

    Notes
    -----
    Runs in time proportional to the number of product edges (plus the
    number of product vertices), instead of quadratic in the number of
    product vertices.
    """
    n1 = G1.n_verts
    n2 = G2.n_verts
    N = n1*n2
    common_labels = G1.labels & G2.labels
    prod = Graph(common_labels, n_verts=N)
    adj = prod._adj
    for v1, nbrs1 in enumerate(G1._adj):
        for label, ts1 in nbrs1.items():
            if label not in common_labels:
                continue
            for u1, nbrs2 in enumerate(G2._adj):
                ts2 = nbrs2.get(label)
                if not ts2:
                    continue
                targets = {w1 * n2 + w2 for w1 in ts1 for w2 in ts2}
                adj[v1 * n2 + u1][label] = targets
    prod._touch()
    prod.basepoint = (
    G1.basepoint * n2 + G2.basepoint
    )

    return prod
