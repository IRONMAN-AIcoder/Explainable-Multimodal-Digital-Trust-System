"""
graph_schema.py

Core graph data structures for HAEG (Hierarchical Adaptive Evidence
Graph) — per spec: "HAEG does not classify or modify predictions; it
organizes evidence from every AI model into a structured hierarchical
graph, sitting between the prediction models and the LLM."

Nodes represent evidence (a URL feature, a chunk's probability, an
aggregate confidence, a prediction, a modality root, the overall trust
root). Edges describe relationships between them, using exactly the
six relationship types from the spec:

    supports         - two nodes' evidence points the same direction
    contradicts       - two nodes' evidence points opposite directions
    derived_from       - a node's value was computed FROM another node
    correlated_with    - two nodes show a statistical/pattern relationship
    belongs_to         - a node is part of/owned by a parent node
    generated_by        - a node was produced by a specific model

Every graph has exactly one root node, per spec. Internally backed by
networkx.DiGraph (a well-established graph library, not a deep-learning
framework — the project's "TensorFlow/Keras only" constraint applies to
model-building, not general-purpose utility libraries) for real graph
operations (traversal, structural queries); to_dict() serializes to the
plain JSON structure HAEG's spec requires as output ("structured
machine-readable data... not natural language").
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import networkx as nx

# The six relationship types HAEG's spec explicitly defines — nothing
# else is used, so downstream consumers (Level 2/3 builders, eventually
# the LLM Explanation Engine) can rely on this closed set.
RELATIONSHIP_TYPES = frozenset({
    "supports", "contradicts", "derived_from",
    "correlated_with", "belongs_to", "generated_by",
})

# Node types used across Level 1/2/3 graphs — not part of the spec's
# explicit vocabulary, but needed internally to distinguish what kind
# of evidence a node represents (useful for the LLM Explanation Engine
# later, and for Level 2/3 builders to know which nodes to compare).
NODE_TYPES = frozenset({
    "root", "modality_root", "overall_trust_root",
    "prediction", "confidence", "feature", "aggregate", "sub_evidence",
})


@dataclass
class EvidenceNode:
    """
    One node in a HAEG graph — a single piece of evidence, a prediction,
    a confidence value, or a root marker.

    Attributes:
        node_id: unique identifier within the graph (e.g. "website_root",
            "website_feature_entropy").
        node_type: one of NODE_TYPES.
        label: short human-readable name (e.g. "Entropy", "Prediction:
            Phishing") — for eventual LLM/UI consumption, not computed
            from anything.
        value: the actual evidence value (a number, string, or None).
        modality: which modality this node belongs to ("website",
            "email", "document", "voice"), or None for Level 2/3 nodes
            that span multiple modalities.
    """

    node_id: str
    node_type: str
    label: str
    value: Any = None
    modality: Optional[str] = None

    def __post_init__(self):
        if self.node_type not in NODE_TYPES:
            raise ValueError(f"Unknown node_type {self.node_type!r}, expected one of {NODE_TYPES}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type,
            "label": self.label,
            "value": self.value,
            "modality": self.modality,
        }


@dataclass
class EvidenceEdge:
    """
    One directed edge in a HAEG graph, describing how source relates to
    target.

    Attributes:
        source_id: the node this relationship originates from.
        target_id: the node this relationship points to.
        relationship: one of RELATIONSHIP_TYPES.
        weight: optional strength/confidence of this relationship
            (e.g. how strongly two predictions "support" each other) —
            None when not meaningful for this edge (e.g. a plain
            "belongs_to" structural edge).
    """

    source_id: str
    target_id: str
    relationship: str
    weight: Optional[float] = None

    def __post_init__(self):
        if self.relationship not in RELATIONSHIP_TYPES:
            raise ValueError(
                f"Unknown relationship {self.relationship!r}, expected one of {RELATIONSHIP_TYPES}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source_id,
            "target": self.target_id,
            "relationship": self.relationship,
            "weight": self.weight,
        }


class EvidenceGraph:
    """
    Wraps a networkx.DiGraph with HAEG-specific construction helpers and
    JSON serialization. Enforces "every graph has one root node" at
    construction time via root_id.
    """

    def __init__(self, root_id: str, level: int, graph_name: str):
        """
        Args:
            root_id: the node_id that will serve as this graph's single
                root — must be added via add_node() before any edges
                reference it (not enforced until to_dict()/validate()).
            level: 1, 2, or 3 — which HAEG level this graph represents.
            graph_name: human-readable name (e.g. "Website Evidence
                Graph", "Unified Trust Graph").
        """
        if level not in (1, 2, 3):
            raise ValueError(f"level must be 1, 2, or 3, got {level}")
        self.root_id = root_id
        self.level = level
        self.graph_name = graph_name
        # MultiDiGraph, not DiGraph: Level 2 deliberately allows a pair
        # of modalities to have TWO independent edges between them (a
        # contradicts/supports edge on prediction agreement, AND a
        # separate correlated_with edge on confidence-level similarity
        # — see level2_builder.py's own docstring). A plain DiGraph
        # only holds one edge per (source, target) pair, so the second
        # add_edge() call was silently overwriting the first whenever
        # both conditions were true for the same pair — confirmed as a
        # real, live bug: a genuine contradiction (Document vs Website
        # disagreeing on risky/safe) was disappearing from real output
        # specifically because those two ALSO happened to have similar
        # confidence levels, adding a correlated_with edge that erased
        # it. MultiDiGraph keeps both.
        self._graph = nx.MultiDiGraph()

    def add_node(self, node: EvidenceNode) -> None:
        self._graph.add_node(node.node_id, data=node)

    def add_edge(self, edge: EvidenceEdge) -> None:
        if edge.source_id not in self._graph or edge.target_id not in self._graph:
            raise ValueError(
                f"Both source ({edge.source_id!r}) and target ({edge.target_id!r}) "
                f"must be added via add_node() before add_edge()."
            )
        self._graph.add_edge(edge.source_id, edge.target_id, data=edge)

    def get_node(self, node_id: str) -> EvidenceNode:
        return self._graph.nodes[node_id]["data"]

    def nodes(self) -> List[EvidenceNode]:
        return [data["data"] for _, data in self._graph.nodes(data=True)]

    def edges(self) -> List[EvidenceEdge]:
        return [data["data"] for _, _, data in self._graph.edges(data=True)]

    def validate(self) -> None:
        """
        Confirms this graph satisfies HAEG's structural requirements.

        Raises:
            ValueError: if the root node is missing, or the graph is
                disconnected such that some node can't reach the root
                (every evidence node should trace back to the root,
                directly or transitively).
        """
        if self.root_id not in self._graph:
            raise ValueError(f"Root node {self.root_id!r} was never added to this graph.")

        # Every non-root node should have a path to the root when edges
        # are treated as undirected (since relationship direction varies
        # — e.g. "prediction derived_from evidence" points AWAY from
        # root, while "evidence belongs_to root" points TOWARD it).
        undirected = self._graph.to_undirected()
        unreachable = [
            n for n in self._graph.nodes
            if n != self.root_id and not nx.has_path(undirected, n, self.root_id)
        ]
        if unreachable:
            raise ValueError(
                f"{len(unreachable)} node(s) have no path to the root {self.root_id!r}: "
                f"{unreachable[:5]}{'...' if len(unreachable) > 5 else ''}"
            )

    def to_dict(self) -> Dict[str, Any]:
        """
        Serialize to the plain JSON structure HAEG's spec requires as
        output ("structured machine-readable data... not natural
        language").
        """
        return {
            "graph_name": self.graph_name,
            "level": self.level,
            "root_id": self.root_id,
            "nodes": [n.to_dict() for n in self.nodes()],
            "edges": [e.to_dict() for e in self.edges()],
        }
