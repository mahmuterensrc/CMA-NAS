import numpy as np
import time
import random
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from config import Config

from optimization_problem import OptimizationProblem


class UniversalCMA:
    def __init__(self, problem: OptimizationProblem, pop_size=30, max_iter=1000):
        self.problem = problem
        self.pop_size = pop_size
        self.max_iter = max_iter

        self.best_history_queue = deque(maxlen=4)

        # --- Population roles ---
        self.n_maintainer = int(pop_size * 0.20)  # 20% maintainers.
        self.n_restorer = int(pop_size * 0.55)  # 55% restorers.
        # The remaining 25% are explorers.

        self.population = []
        # Track each individual's age.
        self.ages = np.zeros(pop_size, dtype=int)

        self.best_solution = None
        self.best_cost = float('inf')
        self.sync_interval = 2  # Adjust based on the local-search exploitation rate.

    def evaluate_population_parallel(self, individuals):
        """Popülasyonu paralel olarak değerlendirir"""
        # Limit concurrent GPU jobs.
        with ThreadPoolExecutor(max_workers=5) as executor:
            costs = list(executor.map(self.problem.calculate_cost, individuals))
        return np.array(costs)

    def initialize(self):
        self.population = [self.problem.create_individual() for _ in range(self.pop_size)]
        costs = np.array([self.problem.calculate_cost(ind) for ind in self.population])
        self.ages = np.zeros(self.pop_size, dtype=int)  # Initialize ages.

        min_idx = costs.argmin()
        self.best_cost = costs[min_idx]
        self.best_solution = self.population[min_idx].copy()
        return costs

    def _phase_search(self, current_costs, iteration):
        """
        GÜNCELLENMİŞ AKIŞ (WORST REPLACEMENT):
        1. EĞİTİM (Batch Training) -> Mevcut popülasyonu eğit.
        2. GÜNCELLEME -> Gerçek skorları çek.
        3. EVRİM -> Çocuğu üret ve BÖLGESİNDEKİ EN KÖTÜ bireyle kıyasla.
        """
        
        # --- Step 1: Train current candidates ---
        if hasattr(self.problem, 'evaluate_batch'):
            num_batches = getattr(Config, 'NAS_BATCHES_PER_ITER', 1)
            for _ in range(num_batches):
                self.problem.evaluate_batch(self.population)

            # --- Step 2: Refresh real scores ---
        for i in range(self.pop_size):
            current_costs[i] = self.problem.calculate_cost(self.population[i])

        # --- Step 3: Evolve and replace the weakest candidate ---
        idx_maintainer_end = self.n_maintainer
        idx_restorer_end = self.n_maintainer + self.n_restorer
        
        # Generate a potential child for each individual.
        for i in range(self.pop_size):
            parent1 = self.population[i]
            child = None
            
            # --- Generate by role and select a target group ---
            search_start, search_end = 0, self.pop_size
            
            if i < idx_maintainer_end:  # Maintainer.
                parent2 = self.best_solution if random.random() < 0.5 else self.tournament_selection_range(current_costs, 0, idx_maintainer_end)
                child = self.problem.crossover(parent1, parent2)
                child = self.problem.mutate(child, 'low')
                child = self.problem.local_search(child)
                search_start, search_end = 0, idx_maintainer_end
                
            elif i < idx_restorer_end:  # Restorer.
                parent2 = self.tournament_selection_range(current_costs, idx_maintainer_end, idx_restorer_end)
                child = self.problem.crossover(parent1, parent2)
                child = self.problem.mutate(child, 'low')
                if random.random() < 0.3: child = self.problem.local_search(child)
                search_start, search_end = idx_maintainer_end, idx_restorer_end
                
            else:  # Explorer.
                if random.random() < 0.3: child = self.problem.create_individual()
                else: child = self.problem.mutate(parent1, 'high')
                child = self.problem.local_search(child)
                search_start, search_end = idx_restorer_end, self.pop_size
            
            # --- Step 4: Replace the weakest candidate ---
            if child is not None:
                # Calculate the child's proxy score.
                child_proxy_cost = self.problem.calculate_cost(child) 
                
                # Find the weakest candidate in the target group.
                range_costs = current_costs[search_start:search_end]
                
                # argmax returns the local index of the highest cost.
                worst_local_idx = np.argmax(range_costs)
                worst_global_idx = search_start + worst_local_idx
                worst_cost = current_costs[worst_global_idx]
                
                # Replace the weakest candidate only if the child has a lower cost.
                
                if child_proxy_cost < worst_cost:
                    self.population[worst_global_idx] = child
                    current_costs[worst_global_idx] = child_proxy_cost
                    self.ages[worst_global_idx] = 0  # Reset the new candidate's age.

    def tournament_selection_range(self, current_costs, start_idx, end_idx, k=3):
        available_indices = list(range(start_idx, end_idx))
        if len(available_indices) < k: k = len(available_indices)
        candidates_indices = np.random.choice(available_indices, k, replace=False)
        candidates_costs = current_costs[candidates_indices]
        return self.population[candidates_indices[np.argmin(candidates_costs)]]

    def _phase_escape(self, current_costs, stagnation_level):
        """
        FAZ 2: ESCAPE (YAŞA DAYALI ELEME)
        """
        age_limit = 7

        for i in range(1, self.pop_size):  # Preserve the leader at index 0.
            if self.ages[i] > age_limit:
                mutant = self.problem.mutate(self.population[i], severity_level='high')
                mutant = self.problem.local_search(mutant)
                cost = self.problem.calculate_cost(mutant)  # Evaluate this candidate sequentially.

                self.population[i] = mutant
                current_costs[i] = cost
                self.ages[i] = 0

    def _phase_synchronize(self, current_costs):
        """ FAZ 3: SYNCHRONIZE (ACO) """
        self.problem.update_global_knowledge(self.population, current_costs)
        n_replace = max(1, int(self.pop_size * 0.15))
        start_idx = self.pop_size - n_replace

        for idx in range(start_idx, self.pop_size):
            try:
                smart_candidate = self.problem.construct_from_global_knowledge()
                if smart_candidate is not None:
                    smart_candidate = self.problem.local_search(smart_candidate)
                    cost = self.problem.calculate_cost(smart_candidate)
                    self.population[idx] = smart_candidate
                    current_costs[idx] = cost
                    self.ages[idx] = 0
            except (NotImplementedError, AttributeError):
                pass

    def solve(self):
        print(f">>> CMA started (max iterations: {self.max_iter})")
        start_time = time.time()

        current_costs = self.initialize()
        history = [self.best_cost]
        stagnation_counter = 0
        stagnation_limit = max(self.max_iter * 0.15, 20)

        try:
            for iteration in range(self.max_iter):

                # --- Step 0: Sort and align ages ---
                sort_idx = np.argsort(current_costs)
                self.population = [self.population[i] for i in sort_idx]
                current_costs = current_costs[sort_idx]
                self.ages = self.ages[sort_idx]

                # --- Enforce diversity ---
                for i in range(1, self.pop_size):
                    if abs(current_costs[i] - current_costs[i - 1]) < 1e-6:
                        mutant = self.problem.mutate(self.population[i], severity_level='high')
                        mutant = self.problem.local_search(mutant)
                        self.population[i] = mutant
                        current_costs[i] = self.problem.calculate_cost(mutant)
                        self.ages[i] = 0

                if hasattr(self.problem, 'set_step'):
                    self.problem.set_step(iteration, self.max_iter)

                # --- Phases ---
                self._phase_search(current_costs, iteration)
                self._phase_escape(current_costs, stagnation_counter)

                if iteration % self.sync_interval == 0:
                    self._phase_synchronize(current_costs)

                # --- Update the best candidate ---
                current_best_val = current_costs[0]
                if current_best_val < self.best_cost:
                    self.best_cost = current_best_val
                    self.best_solution = self.population[0].copy()
                    stagnation_counter = 0
                    self.best_history_queue.append(self.best_solution)

                    val_str = f"{self.best_cost:.4f}" if isinstance(self.best_cost, float) else f"{self.best_cost}"
                    print(f"Iter: {iteration+1} -> Improve : {val_str}")
                else:
                    stagnation_counter += 1

                # --- Smart restart ---
                if stagnation_counter > stagnation_limit:
                    print(f"Iteration {iteration}: maximum chaos; restarting.")
                    self.problem.reset_global_knowledge()
                    indices = np.random.choice(self.pop_size, int(self.pop_size * 0.6), replace=False)
                    # Keep restart evaluation sequential for now.
                    for idx in indices:
                        if random.random() < 0.5:
                            mutant = self.problem.create_individual()
                        else:
                            mutant = self.problem.mutate(self.best_solution, severity_level='high')
                            mutant = self.problem.mutate(mutant, severity_level='high')

                        mutant = self.problem.local_search(mutant)

                        self.population[idx] = mutant
                        current_costs[idx] = self.problem.calculate_cost(mutant)
                        self.ages[idx] = 0
                    stagnation_counter = 0

                history.append(self.best_cost)

                if (iteration+1) % 1 == 0:
                    val_str = f"{self.best_cost:.4f}" if isinstance(self.best_cost, float) else f"{self.best_cost}"
                    print(f"Iter: {iteration+1}, Best: {val_str}, Stagnation: {stagnation_counter}")

        except KeyboardInterrupt:
            print("\n>>> Optimization interrupted by the user.")

        end_time = time.time()
        val_str = f"{self.best_cost:.4f}" if isinstance(self.best_cost, float) else f"{self.best_cost}"
        print(f"\nCompleted. Time: {end_time - start_time:.2f}s")
        print(f"Best Cost: {val_str}")

        return self.best_solution, self.best_cost, history, current_costs