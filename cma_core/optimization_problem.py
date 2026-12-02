from abc import ABC, abstractmethod
from typing import Any, List


class OptimizationProblem(ABC):
    """Abstract base class defining the interface for any optimization problem
    (e.g., NAS, TSP, Continuous) to be solved by the CMA algorithm.
    """

    @abstractmethod
    def create_individual(self) -> Any:
        """Generate a random candidate solution (individual)."""
        pass

    @abstractmethod
    def calculate_cost(self, solution: Any) -> float:
        """Evaluate and return the fitness/cost value of a given solution."""
        pass

    @abstractmethod
    def crossover(self, parent1: Any, parent2: Any) -> Any:
        """Combine two parent solutions to produce an offspring (Search Phase)."""
        pass

    @abstractmethod
    def mutate(self, solution: Any, severity_level: str = "low") -> Any:
        """Mutate a solution to escape local optima (Escape Phase).

        Args:
            solution: The candidate solution to mutate.
            severity_level: Mutation intensity, e.g., 'low' or 'high' (double-bridge).
        """
        pass

    @abstractmethod
    def local_search(self, solution: Any) -> Any:
        """Apply local refinement (e.g., 2-Opt, Gradient Descent) if applicable;
        otherwise return the solution unchanged.
        """
        pass

    @abstractmethod
    def update_global_knowledge(self, population: List[Any], costs: List[float]) -> None:
        """Update shared population knowledge (Synchronize Phase), e.g., pheromone updates."""
        pass