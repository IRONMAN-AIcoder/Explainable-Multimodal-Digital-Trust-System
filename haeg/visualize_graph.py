"""
visualize_graph.py

Renders a HAEG graph (as produced by EvidenceGraph.to_dict()) to a PNG
image — color-coded by node type and relationship type, laid out
hierarchically (root at top, evidence fanning out below) rather than
with a generic force-directed layout, since that's the most legible
choice for a graph whose entire point is its hierarchy.

Deliberately dependency-light: uses a small custom longest-path-based
hierarchical layout instead of pulling in graphviz/pygraphviz (a common
source of install friction — system-level binary dependency, not just
a pip package), since matplotlib + networkx (already used throughout
this project) are enough to do this well.
"""

import os
import textwrap
from collections import defaultdict
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx

NODE_COLORS = {
    "root": "#4a4a4a",
    "modality_root": "#1f77b4",
    "overall_trust_root": "#d62728",
    "prediction": "#2ca02c",
    "confidence": "#ff7f0e",
    "feature": "#9467bd",
    "aggregate": "#8c564b",
    "sub_evidence": "#17becf",
}

EDGE_COLORS = {
    "belongs_to": "#999999",
    "derived_from": "#4477cc",
    "generated_by": "#9955bb",
    "supports": "#2ca02c",
    "contradicts": "#d62728",
    "correlated_with": "#ff7f0e",
}

# Which relationship types constrain vertical tier, and which direction.
# HAEG's three "structural" relationships each point a specific way
# (confirmed by reading how every builder actually constructs edges,
# not assumed from the relationship name alone):
#   belongs_to(A, B)    : A add_edge(child, container)   -> A renders BELOW B
#   generated_by(A, B)  : A add_edge(output, producer)   -> A renders BELOW B
#   derived_from(A, B)  : A add_edge(summary, raw_input) -> B renders BELOW A
# supports/contradicts/correlated_with are lateral (same-tier) sibling
# relationships and impose no tier constraint.
_BELOW_SOURCE = frozenset({"belongs_to", "generated_by"})
_BELOW_TARGET = frozenset({"derived_from"})

# Curvature per relationship, for nx.draw_networkx_edges' connectionstyle.
# Matters specifically because a pair of modality roots can legitimately
# carry BOTH a supports/contradicts edge AND a correlated_with edge at
# once (see level2_builder.py's own docstring — these are independent
# facts about the same pair, not mutually exclusive). Drawing every
# relationship at the same curvature meant the second one drawn simply
# painted over the first at the exact same arc — visually losing an
# edge that, after the MultiDiGraph fix below, genuinely exists in the
# data. Structural edges (belongs_to/derived_from/generated_by) never
# share a (source, target) pair with another structural edge in how
# the builders construct them, so they're unaffected and keep the
# original curvature; only correlated_with needs to visually separate
# from supports/contradicts.
_EDGE_CURVATURE = {
    "belongs_to": 0.08,
    "derived_from": 0.08,
    "generated_by": 0.08,
    "supports": 0.08,
    "contradicts": 0.08,
    "correlated_with": -0.18,
}


def _compute_tiers(G: nx.MultiDiGraph, root: str) -> Dict[str, int]:
    """
    Assigns every node an integer tier via longest-path relaxation over
    the graph's structural edges, rather than a fixed per-node-type
    table.

    A fixed type->tier table (the original approach) breaks down as
    soon as the SAME node type plays different structural roles in
    different graphs — e.g. Level 3's "modality_root" nodes are
    children of the true root (overall_trust_root), not co-equal roots
    themselves, yet both share node_type "root"-ish semantics. Rather
    than special-case every level, each node's tier is derived from
    its ACTUAL edges: every belongs_to/generated_by edge requires the
    child to render at least one tier below its container/producer;
    every derived_from edge requires the raw node it points at to
    render at least one tier below the summary node deriving from it.
    Confirmed against the real Level 1 (Website) and Level 3 graphs —
    this produces the same tiers as the old table for Level 1's
    simpler chains, and correctly separates Level 3's overall_trust_root
    from the modality roots belonging to it, which the old table could
    not express.

    Root is pinned at tier 0 implicitly: nothing in this codebase ever
    builds a belongs_to/generated_by edge FROM the root, or a
    derived_from edge INTO the root, so no constraint ever pushes it
    below 0.

    Bounded to len(nodes) + 2 relaxation passes — enough to converge
    any DAG this size (standard longest-path bound is one pass fewer
    than the node count); if something unexpected introduced a cycle
    among these three relationship types, this simply stops relaxing
    rather than looping forever, since a mis-rendered diagram is a
    cosmetic issue, not a correctness one worth crashing over.
    """
    tier = {n: 0 for n in G.nodes()}
    constraints = []  # (deeper_node, shallower_node): tier[deeper] >= tier[shallower] + 1
    for u, v, data in G.edges(data=True):
        rel = data.get("relationship")
        if rel in _BELOW_SOURCE:
            constraints.append((u, v))
        elif rel in _BELOW_TARGET:
            constraints.append((v, u))
        # else: lateral relationship (supports/contradicts/correlated_with) — no constraint

    for _ in range(len(tier) + 2):
        changed = False
        for deeper, shallower in constraints:
            required = tier[shallower] + 1
            if tier[deeper] < required:
                tier[deeper] = required
                changed = True
        if not changed:
            break

    return tier


def _hierarchical_layout(G: nx.MultiDiGraph, root: str) -> Tuple[Dict[str, Tuple[float, float]], int]:
    """
    Positions nodes tier-by-tier (root at top, y decreasing per tier),
    spreading each tier's nodes horizontally, centered.

    Every tier is spread across the SAME total horizontal span — the
    widest tier's own natural width — rather than each tier computing
    its width independently from only its own node count. Without
    this, a tier with few nodes (e.g. 4-5 modality roots) renders
    visually crushed into a tiny fraction of the canvas whenever
    ANOTHER tier is much wider (e.g. ~90 leaf features once every
    modality's full Level 1 evidence is merged into Level 3) —
    confirmed as a real, live problem: a genuine Contradicts/
    Correlated-With pair of arcs between two modality roots rendered
    so cramped alongside ~90 other nodes that it was effectively
    invisible, even though the exact same edges, without the feature
    bloat, render perfectly clearly (confirmed directly by re-rendering
    the same modality/confidence combination both ways). Since
    matplotlib's arc curvature is relative to the distance between the
    two points it connects, stretching a narrow tier out to match the
    widest tier's span doesn't just reposition nodes — it makes the
    SAME curvature constants actually produce visible, separated arcs
    again.

    Returns:
        (pos, n_tiers) — pos maps node_id -> (x, y); n_tiers is the
        total number of tiers present, so the caller can size the
        figure to fit however deep this particular graph turns out to
        be (Level 1 and Level 3 graphs have different depths, and even
        two Level 3 graphs can differ once evidence-bearing sub-features
        are involved).
    """
    tier = _compute_tiers(G, root)
    by_tier = defaultdict(list)
    for node_id, t in tier.items():
        by_tier[t].append(node_id)

    max_span = 0.0
    for nodes in by_tier.values():
        n = len(nodes)
        span = (n - 1) * max(2.6, 17.0 / max(n, 1))
        max_span = max(max_span, span)

    pos = {}
    for t, nodes in by_tier.items():
        nodes = sorted(nodes)
        n = len(nodes)
        if n == 1:
            pos[nodes[0]] = (0.0, -t * 3.1)
            continue
        spacing = max_span / (n - 1)
        for i, node in enumerate(nodes):
            x = (i - (n - 1) / 2) * spacing
            y = -t * 3.1
            pos[node] = (x, y)

    n_tiers = (max(tier.values()) + 1) if tier else 1
    return pos, n_tiers


_LABEL_WRAP_WIDTH = 14  # characters per line before wrapping — tuned against real long labels
_LABEL_MAX_LINES = 4    # wrap, don't truncate, up to this many lines; only clip beyond that


def _wrap_label(label: str) -> str:
    """
    Wraps a label to multiple lines instead of truncating it, so long
    node text (feature names, full-precision values, long words pulled
    out of real evidence) stays fully readable rather than being cut
    off with "...". Only clips in the pathological case of a single
    unbroken token/line that's still too long after wrapping (e.g. a
    long URL or base64-looking substring with no natural break point).
    """
    lines = textwrap.wrap(label, width=_LABEL_WRAP_WIDTH, break_long_words=True, break_on_hyphens=True)
    if not lines:
        return label
    if len(lines) > _LABEL_MAX_LINES:
        lines = lines[:_LABEL_MAX_LINES]
        lines[-1] = lines[-1].rstrip() + "…"
    return "\n".join(lines)


def _node_size_for_label(label: str) -> float:
    """
    Scales node circle area to the wrapped label's footprint so text
    stays inside the node instead of overflowing it, rather than every
    node using one fixed size regardless of how much text it holds.
    """
    lines = label.split("\n")
    max_line_len = max((len(line) for line in lines), default=1)
    n_lines = len(lines)
    return max(1500, 130 * max_line_len * n_lines)


def draw_graph(graph_dict: Dict[str, Any], title: str, out_path: str) -> None:
    """
    Render one HAEG graph (Level 1, 2, or 3's to_dict() output) to a PNG.

    Args:
        graph_dict: output of EvidenceGraph.to_dict().
        title: figure title.
        out_path: where to save the PNG.
    """
    # MultiDiGraph, not DiGraph: a plain DiGraph only holds one edge per
    # (source, target) pair, so a pair carrying both a contradicts/
    # supports edge and a correlated_with edge (a real, valid case —
    # see level2_builder.py) would have the second add_edge() call
    # silently overwrite the first, losing a real relationship purely
    # in rendering even after graph_schema.py's own storage was fixed
    # to keep both. Confirmed as a live bug, not a hypothetical one.
    G = nx.MultiDiGraph()
    node_type_by_id = {}
    label_by_id = {}

    for node in graph_dict["nodes"]:
        G.add_node(node["node_id"])
        node_type_by_id[node["node_id"]] = node["node_type"]
        label = node["label"]
        if node["value"] is not None and node["node_type"] in ("feature", "sub_evidence", "aggregate", "confidence"):
            value = node["value"]
            value_str = f"{value:.3f}" if isinstance(value, float) else str(value)
            label = f"{label}\n{value_str}"
        label_by_id[node["node_id"]] = _wrap_label(label)

    for edge in graph_dict["edges"]:
        G.add_edge(edge["source"], edge["target"], relationship=edge["relationship"])

    pos, n_tiers = _hierarchical_layout(G, graph_dict["root_id"])

    n_nodes = len(G.nodes())
    fig_width = max(10, min(55, n_nodes * 1.3))
    fig_height = max(8, n_tiers * 3.0)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    node_colors = [NODE_COLORS.get(node_type_by_id[n], "#cccccc") for n in G.nodes()]
    node_sizes = [_node_size_for_label(label_by_id[n]) for n in G.nodes()]
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, alpha=0.95, ax=ax)
    nx.draw_networkx_labels(G, pos, labels=label_by_id, font_size=7.5, ax=ax)

    for relationship in EDGE_COLORS:
        edge_subset = [(u, v) for u, v, d in G.edges(data=True) if d["relationship"] == relationship]
        if edge_subset:
            nx.draw_networkx_edges(
                G, pos, edgelist=edge_subset, edge_color=EDGE_COLORS[relationship],
                arrows=True, arrowsize=12, width=1.4, node_size=node_sizes,
                connectionstyle=f"arc3,rad={_EDGE_CURVATURE[relationship]}", ax=ax,
            )

    node_legend = [
        mpatches.Patch(color=c, label=t.replace("_", " ").title())
        for t, c in NODE_COLORS.items() if t in node_type_by_id.values()
    ]
    edge_legend = [
        plt.Line2D([0], [0], color=c, lw=2, label=r.replace("_", " ").title())
        for r, c in EDGE_COLORS.items()
        if any(d["relationship"] == r for _, _, d in G.edges(data=True))
    ]
    ax.legend(handles=node_legend + edge_legend, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)

    ax.set_title(title, fontsize=13)
    ax.axis("off")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # Cap total pixel width for very wide, evidence-dense graphs (a
    # 4-modality combo can now legitimately span 50+ inches once every
    # modality's full Level 1 evidence is merged in) — otherwise the
    # file becomes awkward to even open/view. 140 dpi below ~20 inches
    # (matches every earlier, more compact graph exactly as before);
    # scaled down for wider ones so pixel width stays around 7000.
    dpi = 140 if fig_width <= 20 else max(90, min(140, 7000 / fig_width))
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
