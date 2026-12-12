"""Spectral rounding, exact crossing vertex cover and ratio-aware refinement."""

from numbers import Integral, Real
from typing import Hashable

import networkx as nx
import numpy as np
from scipy.sparse.linalg import eigsh


def _prepare_decomposition(
    graph: nx.Graph,
) -> tuple[bool, tuple[set[int], set[int], set[int]] | None]:
    """Validate input and resolve special cases once.

    The flag is True when complete/disconnected handling finishes the search;
    otherwise the caller must optimize this connected, non-complete graph.
    """
    if not isinstance(graph, nx.Graph):
        raise TypeError("graph must be a NetworkX graph.")
    if graph.is_directed() or graph.is_multigraph() or nx.number_of_selfloops(graph):
        raise ValueError("UIG must be a simple undirected graph.")
    n = len(graph)
    if graph.number_of_edges() == n * (n - 1) // 2:
        return True, None
    disconnected = split_by_connected_components_balanced(graph)
    if disconnected is not None:
        A, B = disconnected
        return True, (A, B, set())
    return False, None


def _decomposition_score(partition: tuple[set, set, set]) -> float:
    A, B, C = partition
    return len(C) / min(len(A) + len(C), len(B) + len(C))


def split_by_connected_components_balanced(
    graph: nx.Graph,
) -> tuple[set[int], set[int]] | None:
    """Greedily place largest components on the currently smaller side."""
    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    if len(components) <= 1:
        return None
    left, right = set(), set()
    for component in components:
        if len(left) <= len(right):
            left.update(component)
        else:
            right.update(component)
    return left, right


def _valid_tripartition(
    graph: nx.Graph, A: set[int], B: set[int], C: set[int],
) -> bool:
    """Check nonempty sides, coverage, disjointness and absence of A-B edges."""
    return (
        bool(A) and bool(B) and A.isdisjoint(B)
        and A.isdisjoint(C) and B.isdisjoint(C)
        and (A | B | C) == set(graph)
        and not any(v in B for u in A for v in graph.neighbors(u))
    )

Partition = tuple[set[int], set[int], set[int]]


def _compute_fiedler_vector(
    graph: nx.Graph,
) -> dict[int, float] | None:
    """Solve a connected graph with >=2 nodes; callers resolve special cases."""
    nodes = list(graph)
    laplacian = nx.laplacian_matrix(graph, nodelist=nodes, weight=None).astype(float)
    try:
        if len(nodes) <= 3:
            values, vectors = np.linalg.eigh(laplacian.toarray())
        else:
            values, vectors = eigsh(
                laplacian, k=2, which="SM",
                v0=np.random.default_rng(0).normal(size=len(nodes)),
            )
    except Exception:
        values, vectors = np.linalg.eigh(laplacian.toarray())
    order = np.argsort(values)
    vector = vectors[:, order[1]]
    if (
        not np.all(np.isfinite(values)) or not np.all(np.isfinite(vector))
        or values[order[1]] <= 0
    ):
        return None
    vector = vector - vector.mean()
    if np.linalg.norm(vector) <= np.finfo(float).eps:
        return None
    if vector[np.argmax(np.abs(vector))] < 0:
        vector = -vector
    return dict(zip(nodes, vector))


def _candidate_key(partition: Partition) -> tuple:

    A, B, C = partition
    sides = sorted((tuple(sorted(A)), tuple(sorted(B))))
    return (
        _decomposition_score(partition), max(len(A) + len(C), len(B) + len(C)),
        len(C), *sides, tuple(sorted(C)),
    )


def _generate_spectral_subsets(
    values: dict[int, float], max_candidates: int | None,
) -> list[set[int]]:

    ordered = sorted(values, key=lambda node: (values[node], node))
    limit = len(ordered) // 2
    if max_candidates is None or limit <= max_candidates:
        positions = range(1, limit + 1)
    elif max_candidates == 1:
        positions = [limit]
    else:
        positions = np.linspace(1, limit, max_candidates, dtype=int)
    return [subset for k in positions for subset in (
        set(ordered[:k]), set(ordered[-k:]),
    )]


def _vertex_boundary(graph: nx.Graph, subset: set[int]) -> set[int]:
    return {v for u in subset for v in graph[u] if v not in subset}


def _boundary_ratio(graph: nx.Graph, subset: set[int]) -> float:
    return len(_vertex_boundary(graph, subset)) / len(subset)


def _select_best_spectral_subset(
    graph: nx.Graph, subsets: list[set[int]],
) -> tuple[set[int], float] | None:
    if not subsets:
        return None
    scored = ((_boundary_ratio(graph, subset), subset) for subset in subsets)
    ratio, best = min(scored, key=lambda item: (
        item[0], -len(item[1]), tuple(sorted(item[1])),
    ))
    return best, ratio


def _minimum_crossing_vertex_cover(
    graph: nx.Graph, left: set[int], right: set[int],
) -> set[int]:
    crossing = nx.Graph()
    crossing.add_nodes_from(sorted(left), bipartite=0)
    crossing.add_nodes_from(sorted(right), bipartite=1)
    crossing.add_edges_from(
        (u, v) for u in sorted(left) for v in sorted(graph[u]) if v in right
    )
    matching = nx.bipartite.maximum_matching(crossing, top_nodes=sorted(left))
    return set(nx.bipartite.to_vertex_cover(crossing, matching, top_nodes=sorted(left)))


def _construct_mvc_decomposition(graph: nx.Graph, subset: set[int]) -> Partition:
    complement = set(graph) - subset
    cover = _minimum_crossing_vertex_cover(graph, subset, complement)
    return subset - cover, complement - cover, cover


def _construct_boundary_decomposition(graph: nx.Graph, subset: set[int]) -> Partition:
    boundary = _vertex_boundary(graph, subset)
    return subset.copy(), set(graph) - subset - boundary, boundary


def _select_best_decomposition(
    graph: nx.Graph, candidates: list[Partition],
) -> Partition | None:
    return min(
        (candidate for candidate in candidates if _valid_tripartition(graph, *candidate)),
        key=_candidate_key, default=None,
    )


def _refine_decomposition(
    graph: nx.Graph, partition: Partition, max_iterations: int,
) -> Partition:

    current = tuple(part.copy() for part in partition)
    neighbors = {node: set(graph[node]) for node in graph}
    for _ in range(max_iterations):
        current_score = _decomposition_score(current)
        best = current
        for source, nodes in enumerate(current):
            if source != 2 and len(nodes) == 1:
                continue
            for node in sorted(nodes):
                for destination in ((0, 1) if source == 2 else (2,)):
                    if destination < 2 and neighbors[node] & current[1 - destination]:
                        continue
                    parts = [part.copy() for part in current]
                    parts[source].remove(node)
                    parts[destination].add(node)
                    candidate = parts[0], parts[1], parts[2]
                    if (
                        _decomposition_score(candidate) < current_score
                        and _candidate_key(candidate) < _candidate_key(best)
                    ):
                        best = candidate
        if best is current:
            break
        current = best
    return current


def spectral_vertex_decomposition(
    graph: nx.Graph,
    max_sweep_candidates: int | None = None,
    max_refinement_iterations: int = 30,
    boundary_ratio_threshold: float = 1.0,
) -> tuple[set[Hashable], set[Hashable], set[Hashable]] | None:
    
    if (
        isinstance(boundary_ratio_threshold, bool)
        or not isinstance(boundary_ratio_threshold, Real)
        or not np.isfinite(boundary_ratio_threshold)
        or boundary_ratio_threshold < 0
    ):
        raise ValueError("boundary_ratio_threshold must be finite and nonnegative.")
    for name, value, minimum in (
        ("max_sweep_candidates", max_sweep_candidates, 1),
        ("max_refinement_iterations", max_refinement_iterations, 0),
    ):
        if name == "max_sweep_candidates" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    finished, partition = _prepare_decomposition(graph)
    if finished:
        return partition
    nodes = list(graph)
    n = len(nodes)
    indices = {node: i for i, node in enumerate(nodes)}
    indexed = nx.Graph()
    indexed.add_nodes_from(range(n))
    indexed.add_edges_from(sorted(
        tuple(sorted((indices[u], indices[v]))) for u, v in graph.edges()
    ))
   
    values = _compute_fiedler_vector(indexed)
    if values is None:
        return None
    selected = _select_best_spectral_subset(
        indexed, _generate_spectral_subsets(values, max_sweep_candidates),
    )
    if selected is None:
        return None
    subset, boundary_ratio = selected
    if boundary_ratio > boundary_ratio_threshold:
        return None
    best = _select_best_decomposition(indexed, [
        _construct_mvc_decomposition(indexed, subset),
        _construct_boundary_decomposition(indexed, subset),
    ])
    if best is None:
        return None
    best = _refine_decomposition(indexed, best, max_refinement_iterations)
    return tuple({nodes[i] for i in part} for part in best)
