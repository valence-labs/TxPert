"""Graph registry.

Lets a run add custom graph types without modifying core constants::

    from gspp.registry import graph_registry

    graph_registry.register("my_graph", loader_func=my_graph_loader_function)
"""

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union


class GraphRegistry:
    """
    Registry for graph types and their loader functions.

    Allows extensible registration of graph types without modifying graphmodule.py.
    """

    def __init__(self):
        self._graph_types: Dict[str, Callable] = {}

    def register(self, graph_type: str, loader_func: Callable) -> None:
        """
        Register a graph type with its loader function.

        Args:
            graph_type: Unique identifier for the graph type (e.g., "string", "go")
            loader_func: Function that loads/creates the graph
                         Signature: (graph_args: Dict[str, Any]) -> Any
        """
        self._graph_types[graph_type] = loader_func

    def unregister(self, graph_type: str) -> None:
        """Remove a graph type from the registry."""
        self._graph_types.pop(graph_type, None)

    def get(self, graph_type: str) -> Optional[Callable]:
        """Get loader function for a graph type."""
        return self._graph_types.get(graph_type)

    def get_all_types(self) -> List[str]:
        """Get list of all registered graph types."""
        return list(self._graph_types.keys())

    def is_registered(self, graph_type: str) -> bool:
        """Check if a graph type is registered."""
        return graph_type in self._graph_types


# Global registry instances
graph_registry = GraphRegistry()


__all__ = ["graph_registry", "GraphRegistry"]
