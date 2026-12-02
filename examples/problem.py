import numpy as np
import random
from numba import njit
from cma_core.optimization_problem import OptimizationProblem

import os


# ----------------------------------------------------------------
# 1. Crossover operators (Numba optimized)
# ----------------------------------------------------------------

@njit
def crossover_ox_numba(parent1, parent2):
    """ Ordered Crossover (OX1): Sıralamayı korur, zikzakları engeller. """
    size = len(parent1)
    child = np.full(size, -1, dtype=np.int64)
    cp1 = random.randint(0, size - 2)
    cp2 = random.randint(cp1 + 1, size - 1)

    child[cp1:cp2 + 1] = parent1[cp1:cp2 + 1]

    present_in_child = np.zeros(size, dtype=np.bool_)
    for i in range(cp1, cp2 + 1):
        present_in_child[parent1[i]] = True

    current_pos = (cp2 + 1) % size
    p2_pos = (cp2 + 1) % size

    for _ in range(size):
        city = parent2[p2_pos]
        if not present_in_child[city]:
            child[current_pos] = city
            current_pos = (current_pos + 1) % size
        p2_pos = (p2_pos + 1) % size

    return child


@njit
def crossover_pmx_numba(parent1, parent2):
    """ Partially Mapped Crossover (PMX): Konum tabanlı koruma. """
    size = len(parent1)
    child = np.full(size, -1, dtype=np.int64)
    cp1 = random.randint(0, size - 2)
    cp2 = random.randint(cp1 + 1, size - 1)

    child[cp1:cp2 + 1] = parent1[cp1:cp2 + 1]

    for i in range(size):
        if i >= cp1 and i <= cp2: continue
        candidate = parent2[i]
        while True:
            in_segment = False
            for k in range(cp1, cp2 + 1):
                if parent1[k] == candidate:
                    in_segment = True
                    break
            if not in_segment: break

            idx_in_p1 = -1
            for k in range(cp1, cp2 + 1):
                if parent1[k] == candidate:
                    idx_in_p1 = k
                    break
            candidate = parent2[idx_in_p1]
        child[i] = candidate
    return child


# ----------------------------------------------------------------
# 2. Local search (2-opt)
# ----------------------------------------------------------------

@njit
def local_search_numba(distances, solution, step_ratio):
    """ SADECE 2-Opt. Hızlı ütüleme. """
    best_route = solution.copy()
    num_cities = len(best_route)
    improvement = True

    max_passes = 3 + int(12 * step_ratio)
    pass_count = 0

    while improvement and pass_count < max_passes:
        improvement = False
        pass_count += 1

        for i in range(num_cities - 2):
            a, b = best_route[i], best_route[i + 1]
            for j in range(i + 2, num_cities):
                c = best_route[j]
                d = best_route[(j + 1) % num_cities]

                current_dist = distances[a, b] + distances[c, d]
                new_dist = distances[a, c] + distances[b, d]

                if new_dist < current_dist:
                    best_route[i + 1: j + 1] = best_route[i + 1: j + 1][::-1]
                    improvement = True
                    a, b = best_route[i], best_route[i + 1]

    return best_route


# ----------------------------------------------------------------
# 3. Or-opt mutations with reversal
# ----------------------------------------------------------------

@njit
def mutation_full_or_opt_numba(tour, distances):
    """
    FULL SCAN OR-OPT (WITH REVERSAL):
    High Severity durumunda çalışır.
    Hem düz hem de TERS ÇEVİREREK (Flip) yerleştirmeyi dener.
    """
    best_tour = tour.copy()
    num_cities = len(tour)

    # Search blocks of up to 30 nodes.
    for block_len in range(3, 31):
        for i in range(num_cities - block_len):

            # Block boundaries: A -> [start...end] -> B.
            pre_block = best_tour[i - 1]
            start_block = best_tour[i]
            end_block = best_tour[i + block_len - 1]
            post_block = best_tour[i + block_len]

            # Cost change from removing the block.
            removed_edge_cost = distances[pre_block, start_block] + distances[end_block, post_block]
            new_edge_cost = distances[pre_block, post_block]  # A -> B.

            base_gain = new_edge_cost - removed_edge_cost  # Usually a negative gain.

            # Find the best insertion point.
            for j in range(num_cities - 1):
                if j >= i - 1 and j <= i + block_len: continue

                c = best_tour[j]
                d = best_tour[j + 1]

                removed_target_cost = distances[c, d]

                # Scenario 1: Insert the block without reversing it.
                added_normal = distances[c, start_block] + distances[end_block, d]
                delta_normal = base_gain + (added_normal - removed_target_cost)

                # Scenario 2: Insert the reversed block.
                added_rev = distances[c, end_block] + distances[start_block, d]
                delta_rev = base_gain + (added_rev - removed_target_cost)

                # Apply the best move.
                if delta_normal < -1e-5 and delta_normal <= delta_rev:
                    # Apply the forward move.
                    block = best_tour[i: i + block_len].copy()
                    part1 = best_tour[:i]
                    part2 = best_tour[i + block_len:]
                    temp_tour = np.concatenate((part1, part2))

                    insert_idx = j
                    if j > i: insert_idx -= block_len

                    p1 = temp_tour[:insert_idx + 1]
                    p2 = temp_tour[insert_idx + 1:]
                    return np.concatenate((p1, block, p2)), True

                elif delta_rev < -1e-5 and delta_rev < delta_normal:
                    # Apply the reversed move.
                    block = best_tour[i: i + block_len].copy()
                    block = block[::-1]  # Reverse the block.

                    part1 = best_tour[:i]
                    part2 = best_tour[i + block_len:]
                    temp_tour = np.concatenate((part1, part2))

                    insert_idx = j
                    if j > i: insert_idx -= block_len

                    p1 = temp_tour[:insert_idx + 1]
                    p2 = temp_tour[insert_idx + 1:]
                    return np.concatenate((p1, block, p2)), True

    return best_tour, False


@njit
def mutation_random_or_opt_numba(tour, distances, attempts=20):
    """
    RANDOM OR-OPT (WITH REVERSAL):
    Normal mutasyon. Rastgele blok seçer, düz veya ters takmayı dener.
    """
    best_tour = tour.copy()
    num_cities = len(tour)

    for _ in range(attempts):
        block_len = random.randint(3, 25)
        if num_cities <= block_len + 2: continue

        i = random.randint(1, num_cities - block_len - 1)

        pre_block = best_tour[i - 1]
        start_block = best_tour[i]
        end_block = best_tour[i + block_len - 1]
        post_block = best_tour[i + block_len]

        removed = distances[pre_block, start_block] + distances[end_block, post_block]
        added = distances[pre_block, post_block]
        base_gain = added - removed

        best_delta = 0
        best_j = -1
        is_reversed = False

        # Try 50 random nodes for speed, or all nodes.
        for j in range(num_cities - 1):
            if j >= i - 1 and j <= i + block_len: continue

            c = best_tour[j]
            d = best_tour[j + 1]
            removed_target = distances[c, d]

            # Forward move.
            added_normal = distances[c, start_block] + distances[end_block, d]
            delta_normal = base_gain + (added_normal - removed_target)

            # Reversed move.
            added_rev = distances[c, end_block] + distances[start_block, d]
            delta_rev = base_gain + (added_rev - removed_target)

            if delta_normal < best_delta and delta_normal <= delta_rev:
                best_delta = delta_normal
                best_j = j
                is_reversed = False
            elif delta_rev < best_delta and delta_rev < delta_normal:
                best_delta = delta_rev
                best_j = j
                is_reversed = True

        if best_delta < -1e-5:
            block = best_tour[i: i + block_len].copy()
            if is_reversed:
                block = block[::-1]

            part1 = best_tour[:i]
            part2 = best_tour[i + block_len:]
            temp_tour = np.concatenate((part1, part2))

            insert_idx = best_j
            if best_j > i: insert_idx -= block_len

            p1 = temp_tour[:insert_idx + 1]
            p2 = temp_tour[insert_idx + 1:]
            return np.concatenate((p1, block, p2))

    # Fallback: simple swap.
    idx1 = random.randint(0, num_cities - 1)
    idx2 = random.randint(0, num_cities - 1)
    while idx1 == idx2:
        idx2 = random.randint(0, num_cities - 1)
    best_tour[idx1], best_tour[idx2] = best_tour[idx2], best_tour[idx1]
    return best_tour


def mutate_double_bridge(tour):
    """ Kaos (4-Opt Kick) """
    tour = np.array(tour)
    size = len(tour)
    if size < 8: return tour
    pos = sorted(random.sample(range(1, size - 1), 3))
    p1, p2, p3 = pos
    return np.concatenate([tour[:p1], tour[p3:], tour[p2:p3], tour[p1:p2]])


# ----------------------------------------------------------------
# 4. Problem class
# ----------------------------------------------------------------

class TSPProblem(OptimizationProblem):
    def __init__(self, folder_path, file_name):
        self.positions = []
        self.dimension = 280
        try:
            with open(os.path.join(folder_path, file_name)) as f:
                lines = f.readlines()
                for i, line in enumerate(lines):
                    if line.startswith("DIMENSION"):
                        self.dimension = int(line.split(":")[1])
                    if line.startswith("NODE_COORD_SECTION"):
                        start_idx = i + 1
                        break
                for i in range(self.dimension):
                    parts = lines[start_idx + i].split()
                    self.positions.append([float(parts[1]), float(parts[2])])
        except Exception as e:
            print(f"File error: {e}")

        self.num_cities = self.dimension
        coords = np.array(self.positions)
        diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
        self.distances = np.round(np.sqrt(np.sum(diff ** 2, axis=-1))).astype(np.int32)

        self.k_nearest = 40
        self.candidates = np.argsort(self.distances, axis=1)[:, 1:self.k_nearest + 1]

        self.pheromones = np.ones((self.num_cities, self.num_cities)) * 0.1
        self.rho = 0.1
        self.alpha = 1.0
        self.beta = 2.0
        self.visibility = 1.0 / (self.distances + 1e-10)
        self.step_ratio = 0.0

    def create_individual(self):
        return np.random.permutation(self.num_cities)

    def calculate_cost(self, solution):
        return np.sum(self.distances[solution[:-1], solution[1:]]) + self.distances[solution[-1], solution[0]]

    def crossover(self, parent1, parent2):
        if random.random() < 0.30:
            return crossover_ox_numba(parent1, parent2)
        else:
            return crossover_pmx_numba(parent1, parent2)

    def mutate(self, solution, severity_level='low'):
        if severity_level == 'high':
            # 1. Try forward and reversed full-scan Or-opt.
            repaired_sol, changed = mutation_full_or_opt_numba(solution, self.distances)

            if changed:
                return self.local_search(repaired_sol)
            else:
                # 2. Randomize the route if repair fails.
                kicked_sol = mutate_double_bridge(solution)
                return self.local_search(kicked_sol)
        else:
            # Try forward and reversed random Or-opt.
            return mutation_random_or_opt_numba(solution, self.distances, attempts=20)

    def local_search(self, solution):
        if solution is None: return None
        return local_search_numba(self.distances, solution, self.step_ratio)

    def update_global_knowledge(self, population, costs):
        self.pheromones *= (1 - self.rho)
        avg_cost = np.mean(costs)
        for ind, cost in zip(population, costs):
            if cost < avg_cost:
                deposit = 1.0 / cost
                self.pheromones[ind[:-1], ind[1:]] += deposit
                self.pheromones[ind[-1], ind[0]] += deposit

    def construct_from_global_knowledge(self):
        curr = random.randint(0, self.num_cities - 1)
        path = np.zeros(self.num_cities, dtype=int)
        path[0] = curr
        visited = np.zeros(self.num_cities, dtype=bool)
        visited[curr] = True

        for i in range(1, self.num_cities):
            candidates_idxs = self.candidates[curr]
            unvisited_candidates = candidates_idxs[~visited[candidates_idxs]]

            if unvisited_candidates.size == 0:
                remaining = np.where(~visited)[0]
                next_city = remaining[0]
            else:
                taus = self.pheromones[curr, unvisited_candidates] ** self.alpha
                etas = self.visibility[curr, unvisited_candidates] ** self.beta
                probs = taus * etas
                p_sum = probs.sum()
                if p_sum == 0:
                    next_city = np.random.choice(unvisited_candidates)
                else:
                    next_city = np.random.choice(unvisited_candidates, p=probs / p_sum)
            path[i] = next_city
            visited[next_city] = True
            curr = next_city
        return path

    def reset_global_knowledge(self):
        self.pheromones = np.ones((self.num_cities, self.num_cities)) * 0.1

    def set_step(self, current_iter, max_iter):
        self.step_ratio = current_iter / max_iter

