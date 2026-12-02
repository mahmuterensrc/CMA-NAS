import time
from cma_core.CMA import UniversalCMA
from cma_core.optimization_problem import OptimizationProblem
import numpy as np
import random
import hashlib
from builder import NASModelBuilder
import torch
from sklearn.ensemble import RandomForestRegressor
from config import Config
from evaluator import RealEvaluator
from search_evaluator import SearchEvaluator
import os
EVALUATOR_AVAILABLE = True

class NASProblem(OptimizationProblem):
    def __init__(self, num_layers=None, eval_mode='simulation', use_surrogate=True):
        if num_layers is None:
            target_m = Config.TARGET_PARAMS / 1e6
            fixed_overhead = 0.5  # Estimated stem and head cost.
            avg_layer_cost = 0.18  # Estimated average layer cost.

            calculated_layers = int((target_m - fixed_overhead) / avg_layer_cost)

            # Keep the architecture depth within bounds.
            self.num_layers = max(12, min(calculated_layers, 22))
            print(f">>> AUTO-DEPTH: Selected {self.num_layers} layers for a target of {target_m}M parameters.")
        else:
            self.num_layers = num_layers
        self.H, self.W = Config.INPUT_SIZE
        self.C = Config.INPUT_CHANNELS
        self.base_channels = Config.BASE_CHANNELS
        self.max_channels_limit = Config.MAX_CHANNELS
        self.target_flops = Config.TARGET_FLOPS
        self.target_params = Config.TARGET_PARAMS

        self.eval_mode = eval_mode
        self.use_surrogate = use_surrogate

        # Dynamic budget.
        self.eval_budget = 0
        self.num_epoch = 0
        self.proxy_threshold = 0
        self.real_eval_counter = 0
        self.real_eval_queue = []
        self.max_found_accuracy = 0.01  # Track the best accuracy.

        # Surrogate state.
        self.is_surrogate_ready = False

        # Search-space operators.
        self.ops = {
            0: "nor_conv_3x3", 1: "nor_conv_1x1", 2: "sep_conv_3x3",
            3: "mbconv_5x5", 4: "dil_conv_3x3", 5: "max_pool_3x3",
            6: "avg_pool_3x3", 7: "skip_connect"
        }

        self.num_ops = len(self.ops)
        self.knowledge_archive = {}
        self.X_train = []
        self.y_train = []

        # --- ACO pheromone matrices ---
        self.pheromone_ops = np.ones((self.num_layers, self.num_ops))
        self.pheromone_src = [np.ones(k + 1) for k in range(self.num_layers)]
        self.rho = 0.1

        if self.use_surrogate:
            self.surrogate_model = RandomForestRegressor(n_estimators=100, max_depth=15, n_jobs=-1)

        if self.eval_mode == 'real' and EVALUATOR_AVAILABLE:
            print(">>> NAS mode: real training (real training + Prophet projection)")
            self.evaluator = SearchEvaluator(subset_size=50000)
        else:
            print(">>> NAS mode: simulation (mathematical proxy)")

    def create_individual(self):
        ind = np.zeros((self.num_layers, 2), dtype=int)

        for k in range(self.num_layers):
            # Rule 1: The first layer must be a stem convolution.
            if k == 0:
                ind[k, 0] = 0  # nor_conv_3x3.
                ind[k, 1] = -1
                continue

            # Rule 2: Sample from a balanced distribution.
            weights = [0.20, 0.10, 0.15, 0.20, 0.15, 0.05, 0.05, 0.10]
            op = random.choices(range(self.num_ops), weights=weights, k=1)[0]

            # Prefer the previous layer as the source.
            if random.random() < 0.60:
                src = k - 1
            else:
                low = max(0, k - 4)
                high = k - 1
                src = random.randint(low, high) if high >= low else k - 1

            ind[k, 0] = op
            ind[k, 1] = src

        return ind

    def mutate(self, solution, severity_level='low'):
        new_ind = solution.copy()
        k = random.randint(1, self.num_layers - 1)

        # Protect the first two layers from mutation.
        if k <= 1:
            return new_ind

        prev_op = new_ind[k - 1, 0] if k > 0 else -1
        next_op = new_ind[k + 1, 0] if k < self.num_layers - 1 else -1

        valid_ops = list(range(self.num_ops))
        if prev_op in [5, 6] or next_op in [5, 6]:
            valid_ops = [op for op in valid_ops if op not in [5, 6]]

        rnd = random.random()
        if rnd < 0.2:
            new_ind[k, 0] = 7
        elif rnd < 0.5:
            new_ind[k, 0] = random.choice(valid_ops)
        else:
            low = max(0, k - 5)
            new_ind[k, 1] = random.randint(low, k - 1)

        return new_ind

    def encode(self, individual):
        return individual.flatten()

    def get_hash(self, individual):
        return hashlib.md5(individual.tobytes()).hexdigest()

    def crossover(self, p1, p2):
        child = p1.copy()
        mask = np.random.rand(self.num_layers) < 0.5
        child[mask] = p2[mask]

        child[0, 1] = -1
        if child[0, 0] > 4: child[0, 0] = random.choice([0, 2, 3, 4])

        for k in range(1, self.num_layers):
            if child[k, 1] >= k: child[k, 1] = k - 1
            if child[k, 1] < 0: child[k, 1] = 0

        return child

    def compute_synflow_score(self, individual):
        try:
            # Build the model.
            model = NASModelBuilder(individual, num_classes=Config.NUM_CLASSES)
            device = Config.DEVICE
            model.to(device)

            # Initialize weights to 1.0 in real mode.
            for p in model.parameters():
                torch.nn.init.constant_(p, 1.0)

                # Count parameters in millions for the target penalty.
            num_params_m = sum(p.numel() for p in model.parameters()) / 1e6

            # Create a dummy input.
            inputs = torch.ones((1, 3, 32, 32)).to(device)

            # Run forward and backward passes.
            model.zero_grad()
            outputs = model(inputs)
            loss = torch.sum(outputs)
            loss.backward()

            # Calculate the SynFlow score.
            score = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    score += torch.sum(torch.abs(p * p.grad)).item()

            # Clean up.
            del model, inputs, outputs, loss

            # Use a logarithmic scale.
            final_metric = np.log(1 + score)

            return final_metric, num_params_m

        except Exception as e:
            # Return a high parameter count so invalid models are rejected.
            return 0.0, 100.0

    # Proxy evaluations make local search practical, but it can be disabled to reduce search time.
    def local_search(self, solution):
        best_sol = solution.copy()
        best_cost = self._get_simulated_cost(best_sol)

        for _ in range(15):
            neigh = best_sol.copy()
            k = random.randint(1, self.num_layers - 1)

            prev_op = neigh[k - 1, 0]
            next_op = neigh[k + 1, 0] if k < self.num_layers - 1 else -1
            valid_ops = list(range(self.num_ops))
            if prev_op in [5, 6] or next_op in [5, 6]:
                valid_ops = [op for op in valid_ops if op not in [5, 6]]

            if random.random() < 0.5:
                neigh[k, 0] = random.choice(valid_ops)
            else:
                low = max(0, k - 5)
                neigh[k, 1] = random.randint(low, k - 1)

            neigh_cost = self._get_simulated_cost(neigh)
            if neigh_cost < best_cost:
                best_sol = neigh
                best_cost = neigh_cost
        return best_sol

    # ------------------------------------------------------------------
    # 2. Analyze architecture (proxy)
    # ------------------------------------------------------------------
    def analyze_architecture(self, individual):
        # 1. Analyze active layers.
        active_layers = {self.num_layers - 1}
        # Track source usage to detect dead ends.
        layer_usage = np.zeros(self.num_layers)
        layer_usage[self.num_layers - 1] = 1

        for k in range(self.num_layers - 1, -1, -1):
            if k in active_layers:
                src = individual[k, 1]
                if src >= 0:
                    active_layers.add(src)
                    layer_usage[src] += 1

        # Initialize analysis variables.
        flops = 0
        params = 0

        # Track spatial resolution.
        current_h, current_w = Config.INPUT_SIZE
        layer_resolutions = {-1: (current_h, current_w)}

        mbconv_count = 0
        pool_count = 0
        score = 0.0

        # Initialize penalty flags.
        consecutive_pool_error = False
        avg_pool_to_mbconv_error = False
        stem_violation = False
        cheap_op_spam = False

        last_active_op = -99

        # --- Layer loop ---
        for k in range(self.num_layers):
            op = individual[k, 0]
            src = individual[k, 1]

            # Get the source resolution.
            h_in, w_in = layer_resolutions.get(src, (32, 32))

            # Include inactive layers to preserve the chain.
            h_out, w_out = h_in, w_in
            if op in [5, 6]:  # Pooling.
                h_out = max(1, h_in // 2)
                w_out = max(1, w_in // 2)

            layer_resolutions[k] = (h_out, w_out)

            if k not in active_layers: continue

            # --- Rules ---
            if k > 0 and src == -1: stem_violation = True
            if op == 3 and last_active_op == 6: avg_pool_to_mbconv_error = True
            if op in [5, 6] and last_active_op in [5, 6]: consecutive_pool_error = True
            if op == 1 and last_active_op == 1: cheap_op_spam = True

            # Update statistics.
            if op in [5, 6]: pool_count += 1
            if op == 3: mbconv_count += 1

            # Encourage early pooling.
            if k > 5 and h_out == 32:
                score -= 2.0  # Penalize each delayed layer.

            # Penalize architectures that have not reached 8x8 by layer 10.
            if k > 10 and h_out >= 16:
                score -= 3.0

            last_active_op = op

        # --- Final score ---

        # 1. Softly target a final resolution of 4x4 or 8x8.
        final_h = layer_resolutions[self.num_layers - 1][0]
        try:
            log_h = np.log2(max(1, final_h))
            # Target a log2 resolution between 4 and 8.
            res_score = 15.0 * np.exp(-((log_h - 2.5) ** 2) / 0.5)
            score += res_score
        except:
            score -= 5.0

        # 2. Standard penalties.
        if consecutive_pool_error: score -= 30.0
        if stem_violation: score -= 30.0
        if avg_pool_to_mbconv_error: score -= 15.0
        if cheap_op_spam: score -= 20.0
        if mbconv_count < self.num_layers*0.25: score -= 50

        # Limit the number of pooling layers.
        if pool_count > 3: score -= (pool_count - 2) * 40.0
        # Penalize architectures with no pooling.
        if pool_count == 0: score -= 40.0

        # Penalize dead ends.
        dead_ends = 0
        for k in range(1, self.num_layers - 1):
            if layer_usage[k] == 0: dead_ends += 1
        score -= (dead_ends * 5.0)

        # 3. Balance MBConv usage.
        active_layer_count = len(active_layers)
        if active_layer_count > 0:
            mbconv_ratio = mbconv_count / active_layer_count
            score += 5.0 * np.exp(-((mbconv_ratio - 0.4) ** 2) / (2 * 0.15 ** 2))

        return score

    def _get_simulated_cost(self, ind):
        # 1. Heuristic score.
        heuristic_score= self.analyze_architecture(ind)

        # Convert the score to a cost.
        heuristic_cost = 10.0 * np.exp(-heuristic_score / 20.0)

        # 2. SynFlow and parameter penalty.
        synflow_log, real_params_m = self.compute_synflow_score(ind)

        # Higher SynFlow produces lower cost.
        synflow_cost = 0.0
        if synflow_log > 0:
            synflow_cost = max(0.1, 40.0 - synflow_log)
        else:
            synflow_cost = 50.0  # Penalty for SynFlow errors.

        # 3. Adaptive complexity penalty.
        C_target = Config.TARGET_PARAMS / 1e6  # Target parameter count in millions.
        C_max = Config.MAX_PARAMS_LIMIT / 1e6  # Maximum parameter count in millions.
        C_real = real_params_m

        # |complexity - target|
        numerator = abs(C_real - C_target)
        # Normalization factor: |maximum complexity - target|.
        denominator = abs(C_max - C_target)

        # Do not penalize models below the target.
        if C_real <= C_target:
            complexity_penalty = 0.0
        else:
            # Apply a linearly increasing penalty above the target.
            complexity_penalty = numerator / denominator
            # Scale the penalty.
            complexity_penalty *= 10.0

        # 4. Combine scores.
        # alpha: SynFlow weight.
        alpha = 0.4
        # beta: Parameter penalty weight.

        total_cost = (1 - alpha) * heuristic_cost + alpha * synflow_cost + complexity_penalty

        return total_cost

    def _get_trained_cost(self, ind, epochs):
        checkpoint= {
            'epoch': 0,
            'max_epochs': epochs,
            'optimizer': None,
            'scheduler': None,
            'arch_matrix': ind,  # Architecture matrix.
        }
        
        result = self.evaluator.evaluate(checkpoint=checkpoint)

        if isinstance(result, tuple) and len(result) == 3:
            train_acc, val_acc, history = result
            if val_acc > self.max_found_accuracy:
                self.max_found_accuracy = val_acc
                print(f"!!! NEW ACCURACY RECORD: {val_acc:.4f} !!!")
            
            # --- Analysis parameters ---
            start_loss = history[0]
            early_loss = history[int(len(history) * 0.25)]  # First quarter.
            mid_loss   = history[int(len(history) * 0.75)]  # Third quarter.
            end_loss   = history[-1]

            total_drop = start_loss - end_loss
            early_drop = start_loss - early_loss
            late_drop  = mid_loss - end_loss  # Loss drop in the final quarter.

            if total_drop > 0:
                early_ratio = early_drop / total_drop
                # Penalize models that make most progress in the first quarter.
                if early_ratio > 0.90: 
                    print(f" >> [Penalty] Early saturation ( {early_ratio*100:.1f}% of the loss drop occurred early)")
                    val_acc *= 0.25  # Strong penalty.

            if late_drop > 0.02:
                bonus = min(late_drop * 2.0, 0.05)  # Cap the bonus at 5%.
                val_acc += bonus
                print(f" >> [Bonus] Learning progress detected (+{bonus:.4f} accuracy)")

            return 1.0 - val_acc

        return 1.0
        
        
    def _calculate_slope_score(self, history):
        """
        Loss eğrisinin eğimini hesaplar ve TANH ile -3 ila +3 arasına ölçekler.
        """
        if not history or len(history) < 5:
            return 0.0
        
        # Use the final quarter, or at least the last five epochs.
        n_points = max(5, int(len(history) * 0.25))
        recent_data = history[-n_points:]
        
        # 1. Calculate the loss slope with linear regression.
        x = np.arange(len(recent_data))
        slope, _ = np.polyfit(x, recent_data, 1)
        
        # A negative slope is good; a positive slope is bad.
        raw_trend = -slope 
        
        # 2. Scale the slope with tanh.
        
        sensitivity = 60.0  # Slope scaling factor.
        
        scaled_score = 4.0 * np.tanh(raw_trend * sensitivity)
        
        return scaled_score

    # Batch evaluation method for NASProblem.
    def evaluate_batch(self, population):
        if self.real_eval_counter >= self.eval_budget:
            return
        # 1. Find unevaluated candidates.
        candidates = []
        hashes = []
        for ind in population:
            h = self.get_hash(ind)
            if h not in self.knowledge_archive:
                candidates.append(ind)
                hashes.append(h)
        
        if not candidates: return

        # 2. Apply the batch limit.
        batch_limit = getattr(Config, 'NAS_PARALLEL_JOBS', 5)
        batch_candidates = candidates[:batch_limit]
        batch_hashes = hashes[:batch_limit]
        
        print(f">>> [Batch] Sending {len(batch_candidates)} architectures to the GPU...")
        
        try:
            epochs = getattr(Config, 'NAS_EPOCHS', 25)
            
            # The evaluator returns accuracies and histories.
            results_acc, results_hist = self.evaluator.evaluate_population(batch_candidates, epochs=epochs)
            
            # 3. Score and save results.
            for i, real_acc in enumerate(results_acc):
                h = batch_hashes[i]
                ind = batch_candidates[i]
                
                # Proxy cost.
                proxy_cost = self._get_simulated_cost(ind)
                
                # Analyze the loss slope.
                loss_history = results_hist.get(i, [])
                slope_bonus = self._calculate_slope_score(loss_history)
                
                # Final cost = proxy cost - accuracy score - slope bonus.
                
                final_cost = proxy_cost - real_acc - slope_bonus
                
                # Save to the archive.
                self.knowledge_archive[h] = {
                    "cost": final_cost,
                    "acc": real_acc,
                    "slope_bonus": slope_bonus,
                    "raw_history_tail": loss_history[-1] if loss_history else 0
                }
                
                # Log the result.
                slope_label = "high" if slope_bonus > 2.0 else ("positive" if slope_bonus > 0 else "non-positive")
                print(f"   -> M{i} | Acc: {real_acc:.4f} | Slope bonus: {slope_bonus:.4f} ({slope_label})")

                if real_acc > self.max_found_accuracy:
                    self.max_found_accuracy = real_acc
                    print(f"!!! NEW BATCH RECORD: {real_acc:.4f} !!!")
            self.real_eval_counter += len(batch_candidates)
        except KeyboardInterrupt:
            print("Batch complete.")
            self.real_eval_counter += len(batch_candidates)
                    
        except Exception as e:
            print(f"!!! Batch error: {e}")
            import traceback
            traceback.print_exc()

    def calculate_cost(self, individual):
        """
        Bu metot artık EĞİTİM YAPMAZ.
        Sadece Proxy Cost hesaplar veya Cache'den gerçek skoru çeker.
        """
        # 1. Calculate the proxy cost.
        proxy_cost = self._get_simulated_cost(individual)
        
        # 2. Check whether the candidate is in the archive.
        h = self.get_hash(individual)
        if h in self.knowledge_archive:
            # Use the trained cost for archived candidates.
            return self.knowledge_archive[h]["cost"]

        # Otherwise, rank the candidate by its proxy cost.
        return proxy_cost

    def set_step(self, ci, mi):
        if ci / mi < 0.5:
            self.eval_budget = 0
            self.num_epoch = 0
            self.proxy_threshold = 2.0
        else:
            self.eval_budget += 20
            self.num_epoch = 35
            self.proxy_threshold = 4.5


    # ------------------------------------------------------------------
    # 4. Surrogate and ACO functions
    # ------------------------------------------------------------------
    def train_surrogate(self):
        """Vekil Modeli Eğitir"""
        if not self.use_surrogate or len(self.X_train) < 20:
            return

        try:
            self.surrogate_model.fit(self.X_train, self.y_train)
            self.is_surrogate_ready = True
            # print(f" >> Surrogate model updated (samples: {len(self.X_train)})")
        except Exception as e:
            print(f"Surrogate training error: {e}")

    def update_global_knowledge(self, population, costs):
        """ACO: Feromon Güncelleme"""
        self.pheromone_ops *= (1 - self.rho)
        for k in range(self.num_layers):
            self.pheromone_src[k] *= (1 - self.rho)

        n_elite = max(1, int(len(population) * 0.25))
        indices = np.argsort(costs)[:n_elite]

        for idx in indices:
            ind = population[idx]
            deposit_amount = 1.0

            for k in range(self.num_layers):
                op = ind[k, 0]
                src = ind[k, 1]
                self.pheromone_ops[k, op] += deposit_amount
                src_idx = src + 1
                if 0 <= src_idx < len(self.pheromone_src[k]):
                    self.pheromone_src[k][src_idx] += deposit_amount

    def construct_from_global_knowledge(self):
        """ ACO: Feromonlara dayalı yeni çözüm inşası
            Özellikle gradyan akışını düzenlemede önemli rol oynayan bir fonksiyon
            CMA'nın syncronize fazını uyguluyor
        """
        ind = np.zeros((self.num_layers, 2), dtype=int)
        last_op = -1

        for k in range(self.num_layers):
            # 1. Select an operation.
            probs_op = self.pheromone_ops[k].copy()

            if k == 0:
                mask = np.zeros_like(probs_op)
                mask[[0, 2, 3, 4]] = 1
                probs_op *= mask
            else:
                if last_op in [5, 6]:
                    probs_op[5] = 0
                    probs_op[6] = 0

            total_op = probs_op.sum()
            if total_op > 0:
                probs_op /= total_op
            else:
                probs_op = np.ones(self.num_ops) / self.num_ops

            op = np.random.choice(self.num_ops, p=probs_op)

            # 2. Select a source.
            possible_srcs = np.arange(-1, k)
            probs_src = self.pheromone_src[k].copy()
            total_src = probs_src.sum()
            if total_src > 0:
                probs_src /= total_src
            else:
                probs_src = np.ones(len(probs_src)) / len(probs_src)

            src_idx = np.random.choice(len(possible_srcs), p=probs_src)
            src = possible_srcs[src_idx]

            ind[k, 0] = op
            ind[k, 1] = src
            last_op = op

        if ind[-1, 0] > 4:
            ind[-1, 0] = np.random.choice([0, 1, 2, 3, 4])

        return ind

    def reset_global_knowledge(self):
        self.pheromone_ops = np.ones((self.num_layers, self.num_ops))
        self.pheromone_src = [np.ones(k + 1) for k in range(self.num_layers)]


def search(input_layers=None):
    """
    NAS Arama Modülü (DropPath Safe):
    Modeli JIT Trace ETMEZ.
    Mimarinin DNA'sını (arch_matrix) ve ağırlıklarını (state_dict) standart sözlük olarak kaydeder.
    Böylece eğitim sırasında DropPath canlı kalır.
    """
    print("\n>>> Starting NAS search (advanced simulation mode)...")

    # 1. Initialize the search space and algorithm.
    problem = NASProblem(eval_mode='real',num_layers=input_layers)
    optimizer = UniversalCMA(problem, pop_size=20, max_iter=20)

    # 2. Find the best architecture.
    best_arch, min_val, hist, top_5 = optimizer.solve()

    print(f"\nFinal score: {min_val:.4f}")
    print("-" * 30)
    print("BEST DEEP ARCHITECTURE (summary):")
    print("-" * 30)

    conv_count = 0
    mbconv_count = 0
    skip_count = 0

    # Print search statistics.
    for k in range(len(best_arch)):
        op_id = best_arch[k, 0]
        src = best_arch[k, 1]
        op_name = problem.ops.get(op_id, f"Unknown({op_id})")

        if "skip" in op_name: skip_count += 1
        if "conv" in op_name: conv_count += 1
        if "mbconv" in op_name: mbconv_count += 1

        print(f"Layer {k + 1:02d}: {op_name:<15} (input: {src+1})")

    print("-" * 30)
    print('[')
    for line in best_arch:
        print(f'[ {line[0]} , {line[1]}],')
    print(']')

    print("-" * 30)
    print(f"Statistics: {conv_count} convolutions ({mbconv_count} MBConv), {skip_count} skip connections")

    # 3. Build the model for inspection.
    print(">>> Validating model architecture...")
    model = NASModelBuilder(best_arch, num_classes=Config.NUM_CLASSES)
    model.to(Config.DEVICE)
    print(model)  # Uncomment to print the model.
    # 4. Save the architecture and initial weights.

    checkpoint_data = {
        'epoch': 0,
        'max_epochs': Config.FINAL_EPOCHS,
        'optimizer': None,
        'scheduler': None,
        'arch_matrix': best_arch,  # Architecture matrix.
        'state_dict': model.state_dict()  # Initial weights.
    }

    try:
        save_dir = os.path.dirname(Config.ARCH_PATH)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        torch.save(checkpoint_data, Config.ARCH_PATH)
        print(f"SEARCH COMPLETE: '{Config.ARCH_PATH}' (standard checkpoint)")
        print(">>> NOTE: This is not a JIT file. The model will be rebuilt with the builder during training.")
    except Exception as e:
        print(f"!!! SAVE ERROR: {e}")

    return model


def train(checkpoint_path=Config.ARCH_PATH):
    print(f"\n>>> Starting training (checkpoint: {checkpoint_path})...")

    if not os.path.exists(checkpoint_path):
        print(f"ERROR: '{checkpoint_path}' was not found.")
        return

    # --- Load the state dict ---
    checkpoint = None
    try:
        # The checkpoint contains a NumPy architecture matrix.
        checkpoint = torch.load(checkpoint_path, map_location=Config.DEVICE, weights_only=False)
        print(">>> Checkpoint loaded successfully.")

        # Warn if a stale JIT file exists.
        if 'model_jit' in checkpoint:
            print("!!! WARNING: Found 'model_jit' in the checkpoint.")
            print("!!! Ignoring this JIT model to avoid DropPath issues.")
            print("!!! A fresh model will be built from 'arch_matrix'.")

    except Exception as e:
        print(f"Checkpoint loading error: {e}")
        return

    # Check whether training is already complete.
    if checkpoint.get('epoch', 0) >= checkpoint.get('max_epochs', 0):
        print(f">>> Training is already complete (epoch {checkpoint.get('epoch')}).")
        # return
    checkpoint["max_epochs"] = 600

    # Initialize the evaluator.
    problem = NASProblem(num_layers=15)  # The evaluator loads the architecture from the checkpoint.
    problem.evaluator = RealEvaluator(subset_size=50000)

    print(">>> Starting evaluator...")
    start_time = time.time()

    # Start training from the checkpoint.
    accuracy, acc, loss = problem.evaluator.evaluate(checkpoint)

    print(f"\nFinal accuracy (train): {accuracy:.4f}, final accuracy (test): {acc:.4f}")
    end_time = time.time()
    print(f"Training time: {end_time - start_time:.4f} seconds")

if __name__ == "__main__":
    search()
    train()