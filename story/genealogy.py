"""NetworkX edit-genealogy graph builder and GraphML exporter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx


def build_edit_genealogy(trajectories: list[dict[str, Any]], output_path: Path) -> nx.DiGraph:
    """
    Build a directed causal genealogy graph of checkpoints and edits,
    annotated with decision, target delta, and guardrail status, and export to GraphML.
    """
    g = nx.DiGraph()
    for t in trajectories:
        before = t["before_hash"]
        after = t["after_hash"]
        if before not in g:
            g.add_node(before, role="checkpoint")
        if after not in g:
            g.add_node(after, role="checkpoint")
        g.add_edge(
            before,
            after,
            iteration=int(t["iteration"]),
            decision=str(t["decision"]),
            target_delta=float(t["observed_target_delta"]),
            guardrail_passed=bool(t["guardrail_passed"]),
            l2_norm=float(t["l2_norm"]),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(g, str(output_path))
    return g
