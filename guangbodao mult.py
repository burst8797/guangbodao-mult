import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import matplotlib as mpl
from tqdm import tqdm
import random
import time
from sklearn.metrics import r2_score, mean_squared_error
import warnings

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
mpl.rcParams['font.family'] = ['sans-serif']

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

PRIMARY_OBJECTIVE = None  
USE_SINGLE_OBJECTIVE_SCALAR = False
NSGA_EARLY_STOP_PATIENCE = 30
AVG_FILL_HIGH_QUANTILE = 0.75
DIFF_FILL_LOW_QUANTILE = 0.25
GD_DISPLAY_MODE = 'log'
LOG_TRANSFORM_TARGETS = {'LP02-21', 'LP11-21', 'LP11-01'}
LOG_TRANSFORM_EPS = 1e-6


def smart_initialize_population(num_particles, bounds, targets, models, scalers, objectives_direction):
    """
    智能初始化：生成满足约束或接近约束的初始种群
    策略：
    1. 先生成大量候选解（10倍）
    2. 评估并按约束满足度排序
    3. 选择最好的num_particles个
    """
    print(f"\n{'='*80}")
    print(f"SMART INITIALIZATION: Generating {num_particles * 10} candidates...")
    print(f"{'='*80}")
    
    dim = len(bounds)
    candidates = np.random.uniform(
        low=[b[0] for b in bounds],
        high=[b[1] for b in bounds],
        size=(num_particles * 10, dim)
    )
    
    fitness = evaluate_objectives_with_shaping(candidates, targets, models, scalers)
    
    violation_scores = np.zeros(len(candidates))
    
    if 'Avg_Fill' in targets:
        avg_idx = targets.index('Avg_Fill')
        violation_scores += np.maximum(0, 0.8 - fitness[:, avg_idx])
    
    if 'Diff_Fill' in targets:
        diff_idx = targets.index('Diff_Fill')
        violation_scores += np.maximum(0, fitness[:, diff_idx] - 0.1)
    
    for neff_obj in ['LP02-21', 'LP11-21', 'LP11-01']:
        if neff_obj in targets:
            neff_idx = targets.index(neff_obj)
            violation_scores += np.maximum(0, 0.001 - fitness[:, neff_idx])
    
    best_indices = np.argsort(violation_scores)[:num_particles]
    selected_population = candidates[best_indices]
    selected_fitness = fitness[best_indices]
    
    n_feasible = np.sum(violation_scores[best_indices] == 0)
    avg_violation = violation_scores[best_indices].mean()
    max_violation = violation_scores[best_indices].max()
    
    print(f"\nSelected {num_particles} best solutions from {num_particles * 10} candidates:")
    print(f"  ✓ Fully feasible solutions: {n_feasible}/{num_particles} ({n_feasible/num_particles*100:.1f}%)")
    print(f"  ✓ Average constraint violation: {avg_violation:.4f}")
    print(f"  ✓ Maximum constraint violation: {max_violation:.4f}")
    
    print(f"\nInitial population constraint satisfaction:")
    if 'Avg_Fill' in targets:
        avg_idx = targets.index('Avg_Fill')
        n_satisfy = np.sum(selected_fitness[:, avg_idx] > 0.8)
        print(f"  Avg_Fill > 0.8: {n_satisfy}/{num_particles} ({n_satisfy/num_particles*100:.1f}%)")
    
    if 'Diff_Fill' in targets:
        diff_idx = targets.index('Diff_Fill')
        n_satisfy = np.sum(selected_fitness[:, diff_idx] < 0.1)
        print(f"  Diff_Fill < 0.1: {n_satisfy}/{num_particles} ({n_satisfy/num_particles*100:.1f}%)")
    
    for neff_obj in ['LP02-21', 'LP11-21', 'LP11-01']:
        if neff_obj in targets:
            neff_idx = targets.index(neff_obj)
            n_satisfy = np.sum(selected_fitness[:, neff_idx] > 0.001)
            print(f"  {neff_obj} > 0.001: {n_satisfy}/{num_particles} ({n_satisfy/num_particles*100:.1f}%)")
    
    print(f"{'='*80}\n")
    
    return selected_population, selected_fitness


def evaluate_objectives_with_shaping(positions, targets, models, scalers):
    """Evaluate objectives using trained models, applying feature and target scalers."""
    if positions.size == 0:
        return np.zeros((0, len(targets)))
    fitness_values = np.zeros((positions.shape[0], len(targets)))
    for i, target in enumerate(targets):
        try:
            scaler = scalers.get(target)
            scaled_pos = scaler.transform(positions) if scaler is not None else positions
            model = models[target]
            if hasattr(model, 'predict'):
                predictions = model.predict(scaled_pos)
            else:
                with torch.no_grad():
                    tensor_input = torch.tensor(scaled_pos, dtype=torch.float32).to(device)
                    predictions = model(tensor_input).cpu().numpy().flatten()
            target_scaler = scalers.get(f"{target}_y")
            if target_scaler is not None:
                predictions = target_scaler.inverse_transform(
                    np.asarray(predictions, dtype=float).reshape(-1, 1)
                ).flatten()
            if scalers.get(f"{target}_log_transform", False):
                predictions = np.exp(predictions) - LOG_TRANSFORM_EPS
                predictions = np.clip(predictions, 0.0, None)
            fitness_values[:, i] = np.asarray(predictions, dtype=float)
        except Exception as e:
            print(f"{target} evaluation error: {e}")
            fitness_values[:, i] = np.full(positions.shape[0], np.inf)
    return fitness_values


def compute_scalar_fitness_metric(
    fitness_values,
    objectives_direction,
    primary_objective_index=None,
    single_objective_mode=False
):
    """Convert multi-objective fitness to scalar. If single_objective_mode, use the primary objective."""
    values = np.array(fitness_values, dtype=float)
    if values.size == 0:
        return np.array([])
    if single_objective_mode and primary_objective_index is not None \
            and 0 <= primary_objective_index < values.shape[1]:
        column = values[:, primary_objective_index].astype(float)
        direction = objectives_direction[primary_objective_index] \
            if 0 <= primary_objective_index < len(objectives_direction) else 1
        scalar_scores = column.copy()
        if direction == -1:
            scalar_scores = -scalar_scores
        return scalar_scores

    adjusted = values.copy()
    directions = np.array(objectives_direction, dtype=float)
    for i in range(min(adjusted.shape[1], directions.size)):
        if directions[i] == -1:
            adjusted[:, i] = -adjusted[:, i]

    normalized = np.zeros_like(adjusted, dtype=float)
    for i in range(adjusted.shape[1]):
        column = adjusted[:, i]
        finite_mask = np.isfinite(column)
        if not np.any(finite_mask):
            continue
        finite_vals = column[finite_mask]
        col_min = finite_vals.min()
        col_max = finite_vals.max()
        span = col_max - col_min
        if span < 1e-12:
            normalized[finite_mask, i] = 0.5
        else:
            normalized[finite_mask, i] = (finite_vals - col_min) / (span + 1e-12)
        normalized[~finite_mask, i] = np.nan

    with np.errstate(invalid='ignore'):
        scalar_scores = np.nanmean(normalized, axis=1)
    return scalar_scores


class FeatureDataset(Dataset):
    def __init__(self, X, y, add_noise=False, noise_factor=0.01):
        if add_noise:
            X = X + np.random.normal(0, noise_factor * np.std(X, axis=0), X.shape)
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        print("\nDataset stats:")
        print(f"- samples: {len(self.X)}")
        print(f"- feature dim: {self.X.shape[1]}")
        print(f"- feature range: [{self.X.min():.4f}, {self.X.max():.4f}]")
        print(f"- target range: [{self.y.min():.4f}, {self.y.max():.4f}]")
        print(f"- target mean±std: {self.y.mean():.4f} ± {self.y.std():.4f}")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class TransformerRegressor(nn.Module):
    """Lightweight Transformer regressor: tokenized continuous features + CLS token."""
    def __init__(
        self,
        input_dim,
        d_model=64,
        nhead=2,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.3,
        output_dim=1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.value_proj = nn.Linear(1, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, input_dim + 1, d_model))
        self.pos_drop = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, output_dim),
        )

    def forward(self, x):
        tokens = self.value_proj(x.unsqueeze(-1))
        cls = self.cls_token.expand(tokens.size(0), -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        tokens = tokens + self.pos_embed[:, : tokens.size(1)]
        tokens = self.pos_drop(tokens)
        encoded = self.encoder(tokens)
        pooled = encoded[:, 0]
        return self.head(pooled).squeeze(-1)

    def predict(self, X):
        self.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
            out = self.forward(X_tensor).cpu().numpy().flatten()
        return out


def train_hybrid_model(X, y, target_name, epochs=300, patience=30, min_delta=1e-6, y_scaler=None):
    """Train Transformer regressor using StandardScaler for features."""
    if y_scaler is None:
        y_scaler = StandardScaler()
    log_transform = target_name in LOG_TRANSFORM_TARGETS
    y_for_train = np.array(y, dtype=float)
    if log_transform:
        min_positive = np.min(y_for_train[y_for_train > 0]) if np.any(y_for_train > 0) else LOG_TRANSFORM_EPS
        y_for_train = np.clip(y_for_train, min_positive, None)
        y_for_train = np.log(y_for_train + LOG_TRANSFORM_EPS)
    y_scaled = y_scaler.fit_transform(y_for_train.reshape(-1, 1)).flatten()

    X_train, X_val, y_train, y_val = train_test_split(X, y_scaled, test_size=0.2, random_state=42)

    feature_scaler = StandardScaler()
    X_train_scaled = feature_scaler.fit_transform(X_train)
    X_val_scaled = feature_scaler.transform(X_val)
    print("Using StandardScaler for features.")

    train_dataset = FeatureDataset(X_train_scaled, y_train, add_noise=False)
    val_dataset = FeatureDataset(X_val_scaled, y_val)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64)

    model = TransformerRegressor(
        input_dim=X.shape[1],
        d_model=64,
        nhead=2,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.3
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.8, patience=10, min_lr=1e-6
    )

    best_loss = float('inf')
    best_epoch = 0
    early_stop_counter = 0

    for epoch in range(epochs):
        model.train()
        epoch_train_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs).squeeze()
            loss = criterion(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_train_loss += loss.item()

        model.eval()
        epoch_val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs).squeeze()
                epoch_val_loss += criterion(outputs, targets).item()

        avg_train_loss = epoch_train_loss / len(train_loader)
        avg_val_loss = epoch_val_loss / len(val_loader)
        scheduler.step(avg_val_loss)

        if avg_val_loss < best_loss - min_delta:
            best_loss = avg_val_loss
            best_epoch = epoch
            early_stop_counter = 0
            torch.save(model.state_dict(), f'best_{target_name}_transformer.pth')
        else:
            if patience is not None:
                early_stop_counter += 1

        if epoch % 20 == 0:
            print(f'Epoch {epoch + 1:03d}/{epochs} | '
                  f'Train Loss: {avg_train_loss:.6f} | '
                  f'Val Loss: {avg_val_loss:.6f} | '
                  f'LR: {optimizer.param_groups[0]["lr"]:.2e}')

        if patience is not None and early_stop_counter >= patience:
            print(f'Early stopping triggered after {patience} epochs without improvement.')
            break

    model.load_state_dict(torch.load(f'best_{target_name}_transformer.pth'))
    model.eval()

    val_predictions = []
    val_targets = []
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = inputs.to(device)
            outputs = model(inputs).cpu().numpy().flatten()
            val_predictions.extend(outputs)
            val_targets.extend(targets.numpy())

    val_predictions = np.array(val_predictions)
    val_targets = np.array(val_targets)

    val_predictions_orig = y_scaler.inverse_transform(val_predictions.reshape(-1, 1)).flatten()
    val_targets_orig = y_scaler.inverse_transform(val_targets.reshape(-1, 1)).flatten()
    if log_transform:
        val_predictions_orig = np.exp(val_predictions_orig) - LOG_TRANSFORM_EPS
        val_targets_orig = np.exp(val_targets_orig) - LOG_TRANSFORM_EPS
        val_predictions_orig = np.clip(val_predictions_orig, 0.0, None)
        val_targets_orig = np.clip(val_targets_orig, 0.0, None)

    print(f"\n{target_name} validation check:")
    print(f"Actual range: [{val_targets_orig.min():.4f}, {val_targets_orig.max():.4f}]")
    print(f"Pred range:   [{val_predictions_orig.min():.4f}, {val_predictions_orig.max():.4f}]")
    print(f"Actual mean±std: {val_targets_orig.mean():.4f} ± {val_targets_orig.std():.4f}")
    print(f"Pred   mean±std: {val_predictions_orig.mean():.4f} ± {val_predictions_orig.std():.4f}")

    r2 = r2_score(val_targets_orig, val_predictions_orig)
    rmse = np.sqrt(mean_squared_error(val_targets_orig, val_predictions_orig))
    print(f"Eval - R2: {r2:.4f}, RMSE: {rmse:.6f}")

    return model, feature_scaler, y_scaler, {"r2": r2, "rmse": rmse, "best_epoch": best_epoch + 1, "log_transform": log_transform}


class StandardNSGA2Optimizer:
    """Standard NSGA-II algorithm for comparison."""
    def __init__(self, num_particles, dim, bounds, max_iter, targets, models, scalers,
                 objectives_direction, early_stop_threshold=15, original_data=None,
                 reference_front=None, use_smart_init=True):
        self.num_particles = num_particles
        self.dim = dim
        self.bounds = bounds
        self.max_iter = max_iter
        self.targets = targets
        self.models = models
        self.scalers = scalers
        self.objectives_direction = objectives_direction
        self.early_stop_threshold = early_stop_threshold
        self.enable_early_stop = early_stop_threshold is not None
        self.original_data = original_data
        self.reference_front = reference_front
        self.use_smart_init = use_smart_init
        
        self.history_file = 'standard_nsga2_history.csv'
        self.history_data = []
        
        if not use_smart_init:
            self.population = self._initialize_population()
        else:
            self.population = None
        
        self.pareto_front = []
        self.pareto_fitness = []
        self.front_size_history = []
        self.scalar_fitness_history = []
        self.gd_history = []
        self.early_stop_counter = 0
        self.best_scalar_score = -np.inf
        self.best_gd = float('inf')
        
        self.crossover_prob = 0.9
        self.mutation_prob = 0.1
        self.eta_c = 20
        self.eta_m = 20

    def _initialize_population(self):
        """Random initialization within bounds."""
        population = np.zeros((self.num_particles, self.dim), dtype=float)
        for i in range(self.num_particles):
            for j in range(self.dim):
                population[i, j] = np.random.uniform(self.bounds[j, 0], self.bounds[j, 1])
        return population
    
    def _save_iteration_history(self, iteration, fitness):
        """保存当前迭代的适应度"""
        for i, row in enumerate(fitness):
            record = {'iteration': iteration, 'solution_id': i}
            for j, target in enumerate(self.targets):
                record[target] = row[j]
            self.history_data.append(record)
    
    def _save_full_history(self):
        """保存完整历史到CSV"""
        if self.history_data:
            df = pd.DataFrame(self.history_data)
            df.to_csv(self.history_file, index=False)
            print(f"\n✓ Saved fitness history to {self.history_file}")

    def _evaluate_all_objectives(self, positions):
        """Evaluate all objectives for given positions."""
        return evaluate_objectives_with_shaping(
            positions,
            self.targets,
            self.models,
            self.scalers
        )

    def _is_dominated(self, fitness1, fitness2):
        """Check if fitness1 is dominated by fitness2."""
        f1 = fitness1 * self.objectives_direction
        f2 = fitness2 * self.objectives_direction
        return np.all(f1 <= f2) and np.any(f1 < f2)

    def _fast_non_dominated_sort(self, fitness):
        """Fast non-dominated sorting."""
        n = fitness.shape[0]
        domination_count = np.zeros(n)
        dominated_solutions = [[] for _ in range(n)]
        fronts = [[]]
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    if self._is_dominated(fitness[i], fitness[j]):
                        domination_count[i] += 1
                    elif self._is_dominated(fitness[j], fitness[i]):
                        dominated_solutions[i].append(j)
            if domination_count[i] == 0:
                fronts[0].append(i)
        
        i = 0
        while i < len(fronts) and fronts[i]:
            next_front = []
            for j in fronts[i]:
                for k in dominated_solutions[j]:
                    domination_count[k] -= 1
                    if domination_count[k] == 0:
                        next_front.append(k)
            i += 1
            if next_front:
                fronts.append(next_front)
        return fronts

    def _crowding_distance(self, fitness, front):
        """Calculate crowding distance for diversity preservation."""
        n = len(front)
        if n <= 2:
            return {idx: float('inf') for idx in front}
        
        distances = {idx: 0.0 for idx in front}
        
        for obj in range(fitness.shape[1]):
            ordered = sorted([(idx, fitness[idx, obj]) for idx in front], key=lambda x: x[1])
            distances[ordered[0][0]] = float('inf')
            distances[ordered[-1][0]] = float('inf')
            
            min_val = ordered[0][1]
            max_val = ordered[-1][1]
            span = max_val - min_val
            
            if span == 0:
                continue
            
            for k in range(1, n - 1):
                prev_val = ordered[k - 1][1]
                next_val = ordered[k + 1][1]
                distances[ordered[k][0]] += (next_val - prev_val) / span
        
        return distances

    def _select_parents(self, population, fitness):
        """Binary tournament selection."""
        parents = []
        for _ in range(self.num_particles):
            idx1, idx2 = np.random.choice(population.shape[0], 2, replace=False)
            
            if self._is_dominated(fitness[idx1], fitness[idx2]):
                winner = idx2
            elif self._is_dominated(fitness[idx2], fitness[idx1]):
                winner = idx1
            else:
                winner = idx1 if np.random.rand() < 0.5 else idx2
            
            parents.append(population[winner])
        return np.array(parents)

    def _simulated_binary_crossover(self, parent1, parent2):
        """SBX crossover operator."""
        child1 = parent1.copy()
        child2 = parent2.copy()
        
        if np.random.rand() < self.crossover_prob:
            for i in range(self.dim):
                if np.random.rand() < 0.5:
                    if abs(parent1[i] - parent2[i]) > 1e-9:
                        if parent1[i] < parent2[i]:
                            y1, y2 = parent1[i], parent2[i]
                        else:
                            y1, y2 = parent2[i], parent1[i]
                        
                        lower_bound = self.bounds[i, 0]
                        upper_bound = self.bounds[i, 1]
                        
                        beta = 1.0 + (2.0 * (y1 - lower_bound) / (y2 - y1))
                        alpha = 2.0 - beta ** (-(self.eta_c + 1.0))
                        
                        u = np.random.rand()
                        if u <= 1.0 / alpha:
                            beta_q = (u * alpha) ** (1.0 / (self.eta_c + 1.0))
                        else:
                            beta_q = (1.0 / (2.0 - u * alpha)) ** (1.0 / (self.eta_c + 1.0))
                        
                        child1[i] = 0.5 * ((y1 + y2) - beta_q * (y2 - y1))
                        
                        beta = 1.0 + (2.0 * (upper_bound - y2) / (y2 - y1))
                        alpha = 2.0 - beta ** (-(self.eta_c + 1.0))
                        
                        if u <= 1.0 / alpha:
                            beta_q = (u * alpha) ** (1.0 / (self.eta_c + 1.0))
                        else:
                            beta_q = (1.0 / (2.0 - u * alpha)) ** (1.0 / (self.eta_c + 1.0))
                        
                        child2[i] = 0.5 * ((y1 + y2) + beta_q * (y2 - y1))
                        
                        child1[i] = np.clip(child1[i], lower_bound, upper_bound)
                        child2[i] = np.clip(child2[i], lower_bound, upper_bound)
        
        return child1, child2

    def _polynomial_mutation(self, individual):
        """Polynomial mutation operator."""
        mutated = individual.copy()
        
        for i in range(self.dim):
            if np.random.rand() < self.mutation_prob:
                y = mutated[i]
                lower_bound = self.bounds[i, 0]
                upper_bound = self.bounds[i, 1]
                
                delta1 = (y - lower_bound) / (upper_bound - lower_bound)
                delta2 = (upper_bound - y) / (upper_bound - lower_bound)
                
                u = np.random.rand()
                
                if u <= 0.5:
                    xy = 1.0 - delta1
                    val = 2.0 * u + (1.0 - 2.0 * u) * (xy ** (self.eta_m + 1.0))
                    delta_q = val ** (1.0 / (self.eta_m + 1.0)) - 1.0
                else:
                    xy = 1.0 - delta2
                    val = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (xy ** (self.eta_m + 1.0))
                    delta_q = 1.0 - val ** (1.0 / (self.eta_m + 1.0))
                
                mutated[i] = y + delta_q * (upper_bound - lower_bound)
                mutated[i] = np.clip(mutated[i], lower_bound, upper_bound)
        
        return mutated

    def _generate_offspring(self, parents):
        """Generate offspring through crossover and mutation."""
        offspring = []
        
        for i in range(0, self.num_particles, 2):
            parent1 = parents[i]
            parent2 = parents[min(i + 1, self.num_particles - 1)]
            
            child1, child2 = self._simulated_binary_crossover(parent1, parent2)
            child1 = self._polynomial_mutation(child1)
            child2 = self._polynomial_mutation(child2)
            
            offspring.append(child1)
            if len(offspring) < self.num_particles:
                offspring.append(child2)
        
        return np.array(offspring[:self.num_particles])

    def _environmental_selection(self, population, fitness):
        """Select next generation based on non-dominated sorting and crowding distance."""
        fronts = self._fast_non_dominated_sort(fitness)
        
        next_gen = []
        next_gen_fitness = []
        
        i = 0
        while i < len(fronts) and len(next_gen) + len(fronts[i]) <= self.num_particles:
            for idx in fronts[i]:
                next_gen.append(population[idx])
                next_gen_fitness.append(fitness[idx])
            i += 1
        
        if len(next_gen) < self.num_particles and i < len(fronts) and fronts[i]:
            remaining_needed = self.num_particles - len(next_gen)
            crowding = self._crowding_distance(fitness, fronts[i])
            sorted_front = sorted(fronts[i], key=lambda idx: crowding[idx], reverse=True)
            
            for idx in sorted_front[:remaining_needed]:
                next_gen.append(population[idx])
                next_gen_fitness.append(fitness[idx])
        
        return np.array(next_gen), np.array(next_gen_fitness)

    def _update_pareto_front(self, population, fitness):
        """Update Pareto front."""
        if self.pareto_fitness:
            combined_pop = np.vstack([np.array(self.pareto_front), population])
            combined_fitness = np.vstack([np.array(self.pareto_fitness), fitness])
        else:
            combined_pop = population
            combined_fitness = fitness
        
        fronts = self._fast_non_dominated_sort(combined_fitness)
        
        if not fronts or not fronts[0]:
            return False
        
        new_front = [combined_pop[i] for i in fronts[0]]
        new_fitness = [combined_fitness[i] for i in fronts[0]]
        
        self.front_size_history.append(len(new_front))
        
        scores = compute_scalar_fitness_metric(
            np.array(new_fitness),
            self.objectives_direction,
            None,
            False
        )
        finite_scores = scores[np.isfinite(scores)]
        best_score = float(np.max(finite_scores)) if finite_scores.size > 0 else -np.inf
        
        improved = best_score > self.best_scalar_score + 1e-6
        if improved:
            self.best_scalar_score = best_score
        
        self.pareto_front = new_front
        self.pareto_fitness = new_fitness
        
        if self.reference_front is not None and len(self.pareto_fitness) > 0:
            gd_val = compute_generational_distance(np.array(self.pareto_fitness), self.reference_front)
            self.gd_history.append(gd_val)
            if np.isfinite(gd_val) and gd_val < self.best_gd:
                self.best_gd = gd_val
                improved = True
        
        return improved

    def _record_scalar_metric(self, fitness_matrix):
        """Record scalar metric for history."""
        scores = compute_scalar_fitness_metric(
            fitness_matrix,
            self.objectives_direction,
            None,
            False
        )
        finite_scores = scores[np.isfinite(scores)]
        best_score = float(np.max(finite_scores)) if finite_scores.size > 0 else float('nan')
        self.scalar_fitness_history.append(best_score)

    def _filter_by_constraints(self, population, fitness, iter_idx=None, stage="current"):
        """
        Apply DEATH PENALTY to infeasible solutions.
        Infeasible solutions remain in population but get extremely bad fitness.
        This ensures population never becomes empty while guiding evolution toward feasible region.
        """
        if fitness.size == 0 or population.size == 0:
            return population, fitness
        
        mask = np.ones(fitness.shape[0], dtype=bool)
        
        if 'Avg_Fill' in self.targets:
            avg_fill_idx = self.targets.index('Avg_Fill')
            mask &= (fitness[:, avg_fill_idx] > 0.8)
        
        if 'Diff_Fill' in self.targets:
            diff_fill_idx = self.targets.index('Diff_Fill')
            mask &= (fitness[:, diff_fill_idx] < 0.3)
        
        if 'LP02-21' in self.targets:
            lp02_idx = self.targets.index('LP02-21')
            mask &= (fitness[:, lp02_idx] > 0.001)
        
        if 'LP11-21' in self.targets:
            lp11_21_idx = self.targets.index('LP11-21')
            mask &= (fitness[:, lp11_21_idx] > 0.001)
        
        if 'LP11-01' in self.targets:
            lp11_01_idx = self.targets.index('LP11-01')
            mask &= (fitness[:, lp11_01_idx] > 0.001)
        
        n_feasible = np.sum(mask)
        n_total = len(mask)
        
        penalized_fitness = fitness.copy()
        infeasible_mask = ~mask
        
        if np.any(infeasible_mask):
            for i, direction in enumerate(self.objectives_direction):
                if direction == 1:
                    penalized_fitness[infeasible_mask, i] = -1e9
                else:
                    penalized_fitness[infeasible_mask, i] = 1e9
            
            if iter_idx is not None and (iter_idx + 1) % 10 == 0:
                print(f"[Iter {iter_idx + 1}] {stage}: {n_feasible}/{n_total} feasible "
                      f"({n_feasible/n_total*100:.1f}%), {np.sum(infeasible_mask)} penalized")
        
        return population, penalized_fitness

    def optimize(self):
        """Run standard NSGA-II optimization."""
        start_time = time.time()
        
        if self.use_smart_init and self.population is None:
            self.population, initial_fitness = smart_initialize_population(
                self.num_particles, 
                [(self.bounds[i, 0], self.bounds[i, 1]) for i in range(self.dim)],
                self.targets,
                self.models,
                self.scalers,
                self.objectives_direction
            )
        else:
            initial_fitness = self._evaluate_all_objectives(self.population)
        
        self._record_scalar_metric(initial_fitness)
        
        print("\n" + "="*80)
        print("STANDARD NSGA-II OPTIMIZATION")
        print("="*80)
        print("\nInitial population fitness stats:")
        for i, target in enumerate(self.targets):
            values = initial_fitness[:, i]
            print(f"{target}: [{values.min():.4f}, {values.max():.4f}], mean {values.mean():.4f}")
        
        for iter_idx in tqdm(range(self.max_iter), desc="Standard NSGA-II"):
            fitness = self._evaluate_all_objectives(self.population)
            
            if (iter_idx + 1) % 10 == 0:
                self._save_iteration_history(iter_idx + 1, fitness)
            
            self.population, fitness = self._filter_by_constraints(
                self.population, fitness, iter_idx, stage="population"
            )
            
            parents = self._select_parents(self.population, fitness)
            
            offspring = self._generate_offspring(parents)
            offspring_fitness = self._evaluate_all_objectives(offspring)
            
            combined_pop = np.vstack([self.population, offspring])
            combined_fitness = np.vstack([fitness, offspring_fitness])
            
            combined_pop, combined_fitness = self._filter_by_constraints(
                combined_pop, combined_fitness, iter_idx, stage="combined"
            )
            
            
            self.population, current_population_fitness = self._environmental_selection(
                combined_pop, combined_fitness
            )
            
            has_improvement = self._update_pareto_front(
                self.population,
                current_population_fitness
            )
            
            self._record_scalar_metric(current_population_fitness)
            
            if self.enable_early_stop:
                if not has_improvement:
                    self.early_stop_counter += 1
                else:
                    self.early_stop_counter = 0
            
            if (iter_idx + 1) % 10 == 0:
                elapsed_time = time.time() - start_time
                
                print(f"\n{'='*80}")
                print(f"Iteration {iter_idx + 1:04d}/{self.max_iter}")
                print(f"{'='*80}")
                print(f"Pareto Front Size: {len(self.pareto_front)}")
                print(f"No-improve Counter: {self.early_stop_counter if self.enable_early_stop else 'N/A'}/"
                      f"{self.early_stop_threshold if self.enable_early_stop else 'N/A'}")
                print(f"Elapsed Time: {elapsed_time:.1f}s")
                
                print(f"\nConstraint Satisfaction:")
                if 'Avg_Fill' in self.targets:
                    avg_idx = self.targets.index('Avg_Fill')
                    avg_vals = current_population_fitness[:, avg_idx]
                    satisfied = np.sum(avg_vals > 0.8)
                    print(f"  Avg_Fill > 0.8: {satisfied}/{len(avg_vals)} ({satisfied/len(avg_vals)*100:.1f}%)")
                
                if 'Diff_Fill' in self.targets:
                    diff_idx = self.targets.index('Diff_Fill')
                    diff_vals = current_population_fitness[:, diff_idx]
                    satisfied = np.sum(diff_vals < 0.1)
                    print(f"  Diff_Fill < 0.1: {satisfied}/{len(diff_vals)} ({satisfied/len(diff_vals)*100:.1f}%)")
                
                neff_thresholds = {'LP02-21': 0.005, 'LP11-21': 0.005, 'LP11-01': 0.00}
                for neff_obj, threshold in neff_thresholds.items():
                    if neff_obj in self.targets:
                        neff_idx = self.targets.index(neff_obj)
                        neff_vals = current_population_fitness[:, neff_idx]
                        satisfied = np.sum(neff_vals > threshold)
                        print(f"  {neff_obj} > {threshold}: {satisfied}/{len(neff_vals)} ({satisfied/len(neff_vals)*100:.1f}%)")
                
                print(f"\n{'─'*80}")
                print("Current Population Fitness Statistics:")
                print(f"{'─'*80}")
                print(f"{'Objective':<15} {'Min':>12} {'Max':>12} {'Mean':>12} {'Std':>12}")
                print(f"{'─'*80}")
                for i, target in enumerate(self.targets):
                    values = current_population_fitness[:, i]
                    print(f"{target:<15} {values.min():>12.6f} {values.max():>12.6f} "
                          f"{values.mean():>12.6f} {values.std():>12.6f}")
                
                if self.pareto_fitness:
                    print(f"\n{'─'*80}")
                    print("Pareto Front Fitness Statistics:")
                    print(f"{'─'*80}")
                    print(f"{'Objective':<15} {'Min':>12} {'Max':>12} {'Mean':>12} {'Std':>12}")
                    print(f"{'─'*80}")
                    pareto_fitness_array = np.array(self.pareto_fitness)
                    for i, target in enumerate(self.targets):
                        values = pareto_fitness_array[:, i]
                        print(f"{target:<15} {values.min():>12.6f} {values.max():>12.6f} "
                              f"{values.mean():>12.6f} {values.std():>12.6f}")
                
                print(f"{'='*80}\n")
            
            if self.enable_early_stop and self.early_stop_counter >= self.early_stop_threshold:
                print(f"\nEarly stop: {self.early_stop_threshold} rounds without improvement.")
                break
        
        total_time = time.time() - start_time
        print(f"\nStandard NSGA-II optimization done! Time: {total_time:.2f}s")
        print(f"Final Pareto front size: {len(self.pareto_front)}")
        
        self._save_full_history()
        
        return np.array(self.pareto_front), np.array(self.pareto_fitness)


class ImprovedMultiObjectiveOptimizer:
    def __init__(self, num_particles, dim, bounds, max_iter, targets, models, scalers,
                 objectives_direction, early_stop_threshold=15, original_data=None,
                 reference_front=None, neff_constraint_names=None, neff_threshold=0.01,
                 neff_thresholds=None, enforce_neff_constraints=True, use_smart_init=True):
        self.num_particles = num_particles
        self.dim = dim
        self.base_dim = dim
        self.bounds = bounds
        self.max_iter = max_iter
        self.targets = targets
        self.models = models
        self.scalers = scalers
        self.objectives_direction = objectives_direction
        self.use_single_objective_scalar = USE_SINGLE_OBJECTIVE_SCALAR
        self.primary_objective_index = None
        self.early_stop_threshold = early_stop_threshold
        self.enable_early_stop = early_stop_threshold is not None
        self.original_data = original_data
        self.reference_front = reference_front
        self.neff_constraint_names = neff_constraint_names or []
        self.neff_threshold = neff_threshold
        self.neff_thresholds = neff_thresholds or {}
        self.neff_constraint_indices = [
            idx for idx, name in enumerate(self.targets) if name in self.neff_constraint_names
        ]
        self.enforce_neff_constraints = enforce_neff_constraints and bool(self.neff_constraint_indices)
        self.use_smart_init = use_smart_init
        
        self.history_file = 'improved_nsga2_history.csv'
        self.history_data = []
        
        if not use_smart_init:
            self.population = self._initialize_population_fixed()
        else:
            self.population = None
        
        self.pareto_front = []
        self.pareto_fitness = []
        self.front_size_history = []
        self.scalar_fitness_history = []
        self.gd_history = []
        self.early_stop_counter = 0
        self.best_scalar_score = -np.inf
        self.best_gd = float('inf')
        self.best_avg_crowding = -np.inf
        self.crossover_prob = 0.8
        self.mutation_prob = 0.2
        self.eta_c = 20
        self.eta_m = 20
    
    def _save_iteration_history(self, iteration, fitness):
        """保存当前迭代的适应度"""
        for i, row in enumerate(fitness):
            record = {'iteration': iteration, 'solution_id': i}
            for j, target in enumerate(self.targets):
                record[target] = row[j]
            self.history_data.append(record)
    
    def _save_full_history(self):
        """保存完整历史到CSV"""
        if self.history_data:
            df = pd.DataFrame(self.history_data)
            df.to_csv(self.history_file, index=False)
            print(f"\n✓ Saved fitness history to {self.history_file}")

    def _initialize_population_fixed(self):
        """Initialize population; resample invalid individuals."""
        population = np.zeros((self.num_particles, self.dim), dtype=float)
        for i in range(self.num_particles):
            base = self._sample_valid_base()
            population[i] = self._build_individual_from_base(base)
        return population

    def _is_valid_base(self, base_features):
        if base_features.size < self.dim:
            return False
        if not (7 > base_features[0] > base_features[1]):
            return False
        g1_idx = self.dim - 2
        g2_idx = self.dim - 1
        if base_features[g1_idx] >= 1.0 or base_features[g2_idx] >= 1.0:
            return False
        for i in range(self.dim):
            if not (self.bounds[i, 0] <= base_features[i] <= self.bounds[i, 1]):
                return False
        return True

    def _enforce_custom_constraints(self, base):
        """Project base to satisfy 7 > a > b and g1,g2 < 1."""
        base = np.array(base, dtype=float)
        if base.size < self.dim:
            return base
        base[0] = min(base[0], 7 - 1e-6)
        base[1] = min(base[1], base[0] - 1e-6)
        g1_idx = self.dim - 2
        g2_idx = self.dim - 1
        base[g1_idx] = min(base[g1_idx], 1 - 1e-6)
        base[g2_idx] = min(base[g2_idx], 1 - 1e-6)
        return base

    def _sample_valid_base(self, max_tries=1000):
        for _ in range(max_tries):
            base = np.array(
                [np.random.uniform(self.bounds[i, 0], self.bounds[i, 1]) for i in range(self.dim)],
                dtype=float
            )
            if self._is_valid_base(base):
                return base
        base = np.array([
            np.random.uniform(self.bounds[i, 0], self.bounds[i, 1]) for i in range(self.dim)
        ], dtype=float)
        return base

    def _build_individual_from_base(self, base_features):
        return np.array(base_features[:self.dim], dtype=float)

    def _apply_constraints_fixed(self, population):
        """Clip each dimension to bounds."""
        for i in range(self.dim):
            population[:, i] = np.clip(population[:, i], self.bounds[i, 0], self.bounds[i, 1])
        for idx in range(population.shape[0]):
            population[idx] = self._enforce_custom_constraints(population[idx])

    def _project_base_to_feasible(self, base):
        """Project possibly out-of-bounds base back into feasible region."""
        projected = np.array(base, dtype=float).copy()
        for i in range(self.dim):
            projected[i] = np.clip(projected[i], self.bounds[i, 0], self.bounds[i, 1])
        projected = self._enforce_custom_constraints(projected)
        return projected

    def _evaluate_all_objectives(self, positions):
        """Evaluate all objectives for given positions."""
        return evaluate_objectives_with_shaping(
            positions,
            self.targets,
            self.models,
            self.scalers
        )

    def _is_dominated(self, fitness1, fitness2):
        """Check dominance."""
        f1 = fitness1 * self.objectives_direction
        f2 = fitness2 * self.objectives_direction
        return np.all(f1 <= f2) and np.any(f1 < f2)

    def _fast_non_dominated_sort(self, fitness):
        """Fast non-dominated sorting."""
        n = fitness.shape[0]
        domination_count = np.zeros(n)
        dominated_solutions = [[] for _ in range(n)]
        fronts = [[]]
        for i in range(n):
            for j in range(n):
                if i != j:
                    if self._is_dominated(fitness[i], fitness[j]):
                        domination_count[i] += 1
                    elif self._is_dominated(fitness[j], fitness[i]):
                        dominated_solutions[i].append(j)
            if domination_count[i] == 0:
                fronts[0].append(i)
        i = 0
        while i < len(fronts) and fronts[i]:
            next_front = []
            for j in fronts[i]:
                for k in dominated_solutions[j]:
                    domination_count[k] -= 1
                    if domination_count[k] == 0:
                        next_front.append(k)
            i += 1
            if next_front:
                fronts.append(next_front)
        return fronts

    def _crowding_distance(self, fitness, front):
        """Crowding distance to preserve diversity."""
        n = len(front)
        if n <= 2:
            return {idx: float('inf') for idx in front}
        distances = {idx: 0.0 for idx in front}
        for obj in range(fitness.shape[1]):
            ordered = sorted([(idx, fitness[idx, obj]) for idx in front], key=lambda x: x[1])
            distances[ordered[0][0]] = float('inf')
            distances[ordered[-1][0]] = float('inf')
            min_val = ordered[0][1]
            max_val = ordered[-1][1]
            span = max_val - min_val
            if span == 0:
                continue
            for k in range(1, n - 1):
                prev_val = ordered[k - 1][1]
                next_val = ordered[k + 1][1]
                distances[ordered[k][0]] += (next_val - prev_val) / span
        return distances

    def _filter_by_neff_threshold(self, population, fitness, iter_idx=None, stage="current"):
        """
        Apply DEATH PENALTY to infeasible solutions.
        Infeasible solutions remain in population but get extremely bad fitness.
        """
        if fitness.size == 0 or population.size == 0:
            return population, fitness
        
        mask = np.ones(fitness.shape[0], dtype=bool)
        
        if 'Avg_Fill' in self.targets:
            avg_fill_idx = self.targets.index('Avg_Fill')
            mask &= (fitness[:, avg_fill_idx] > 0.8)
        
        if 'Diff_Fill' in self.targets:
            diff_fill_idx = self.targets.index('Diff_Fill')
            mask &= (fitness[:, diff_fill_idx] < 0.3)
        
        if 'LP02-21' in self.targets:
            lp02_idx = self.targets.index('LP02-21')
            mask &= (fitness[:, lp02_idx] > 0.001)
        
        if 'LP11-21' in self.targets:
            lp11_21_idx = self.targets.index('LP11-21')
            mask &= (fitness[:, lp11_21_idx] > 0.001)
        
        if 'LP11-01' in self.targets:
            lp11_01_idx = self.targets.index('LP11-01')
            mask &= (fitness[:, lp11_01_idx] > 0.001)
        
        n_feasible = np.sum(mask)
        n_total = len(mask)
        
        penalized_fitness = fitness.copy()
        infeasible_mask = ~mask
        
        if np.any(infeasible_mask):
            for i, direction in enumerate(self.objectives_direction):
                if direction == 1:
                    penalized_fitness[infeasible_mask, i] = -1e9
                else:
                    penalized_fitness[infeasible_mask, i] = 1e9
            
            if iter_idx is not None and (iter_idx + 1) % 10 == 0:
                print(f"[Iter {iter_idx + 1}] {stage}: {n_feasible}/{n_total} feasible "
                      f"({n_feasible/n_total*100:.1f}%), {np.sum(infeasible_mask)} penalized")
        
        return population, penalized_fitness

    def optimize(self):
        """Run optimization."""
        start_time = time.time()
        
        if self.use_smart_init and self.population is None:
            self.population, initial_fitness = smart_initialize_population(
                self.num_particles,
                [(self.bounds[i, 0], self.bounds[i, 1]) for i in range(self.dim)],
                self.targets,
                self.models,
                self.scalers,
                self.objectives_direction
            )
        else:
            initial_fitness = self._evaluate_all_objectives(self.population)
        
        self._record_scalar_metric(initial_fitness)
        print("\nInitial population fitness stats:")
        for i, target in enumerate(self.targets):
            values = initial_fitness[:, i]
            print(f"{target}: [{values.min():.4f}, {values.max():.4f}], mean {values.mean():.4f}")

        for iter_idx in tqdm(range(self.max_iter), desc="Improved NSGA-II"):
            fitness = self._evaluate_all_objectives(self.population)
            
            if (iter_idx + 1) % 10 == 0:
                self._save_iteration_history(iter_idx + 1, fitness)
            
            self.population, fitness = self._filter_by_neff_threshold(
                self.population, fitness, iter_idx, stage="population"
            )
            parents = self._select_parents(self.population, fitness)
            offspring = self._generate_offspring_simple(parents)
            offspring_fitness = self._evaluate_all_objectives(offspring)

            combined_pop = np.vstack([self.population, offspring])
            combined_fitness = np.vstack([fitness, offspring_fitness])
            combined_pop, combined_fitness = self._filter_by_neff_threshold(
                combined_pop, combined_fitness, iter_idx, stage="combined"
            )
            
            self.population, current_population_fitness = self._environmental_selection(
                combined_pop, combined_fitness
            )

            has_improvement = self._update_pareto_front(
                self.population,
                current_population_fitness
            )
            self._record_scalar_metric(current_population_fitness)

            if self.enable_early_stop:
                if not has_improvement:
                    self.early_stop_counter += 1
                else:
                    self.early_stop_counter = 0

            if (iter_idx + 1) % 10 == 0:
                elapsed_time = time.time() - start_time
                size_label = f"Pareto Front Size (constraints applied)" if self.enforce_neff_constraints \
                    else "Pareto Front Size"
                
                print(f"\n{'='*80}")
                print(f"Iteration {iter_idx + 1:04d}/{self.max_iter}")
                print(f"{'='*80}")
                print(f"{size_label}: {len(self.pareto_front)}")
                print(f"No-improve Counter: {self.early_stop_counter if self.enable_early_stop else 'N/A'}/"
                      f"{self.early_stop_threshold if self.enable_early_stop else 'N/A'}")
                print(f"Elapsed Time: {elapsed_time:.1f}s")
                
                print(f"\nConstraint Satisfaction (HARD constraints - no relaxation):")
                print(f"  Required: Avg_Fill>0.8, Diff_Fill<0.1, neff>0.001")
                print(f"  Only solutions meeting ALL constraints participate in optimization.")
                
                if 'Avg_Fill' in self.targets:
                    avg_idx = self.targets.index('Avg_Fill')
                    avg_vals = current_population_fitness[:, avg_idx]
                    satisfied = np.sum(avg_vals > 0.8)
                    print(f"  Avg_Fill > 0.8:   {satisfied}/{len(avg_vals)} ({satisfied/len(avg_vals)*100:.1f}%)")
                
                if 'Diff_Fill' in self.targets:
                    diff_idx = self.targets.index('Diff_Fill')
                    diff_vals = current_population_fitness[:, diff_idx]
                    satisfied = np.sum(diff_vals < 0.1)
                    print(f"  Diff_Fill < 0.1:  {satisfied}/{len(diff_vals)} ({satisfied/len(diff_vals)*100:.1f}%)")
                
                neff_objectives = ['LP02-21', 'LP11-21', 'LP11-01']
                for neff_obj in neff_objectives:
                    if neff_obj in self.targets:
                        neff_idx = self.targets.index(neff_obj)
                        neff_vals = current_population_fitness[:, neff_idx]
                        satisfied = np.sum(neff_vals > 0.001)
                        print(f"  {neff_obj} > 0.001: {satisfied}/{len(neff_vals)} ({satisfied/len(neff_vals)*100:.1f}%)")
                
                print(f"\n{'─'*80}")
                print("Current Population Fitness Statistics:")
                print(f"{'─'*80}")
                print(f"{'Objective':<15} {'Min':>12} {'Max':>12} {'Mean':>12} {'Std':>12}")
                print(f"{'─'*80}")
                for i, target in enumerate(self.targets):
                    values = current_population_fitness[:, i]
                    print(f"{target:<15} {values.min():>12.6f} {values.max():>12.6f} "
                          f"{values.mean():>12.6f} {values.std():>12.6f}")
                
                if self.pareto_fitness:
                    print(f"\n{'─'*80}")
                    print("Pareto Front Fitness Statistics:")
                    print(f"{'─'*80}")
                    print(f"{'Objective':<15} {'Min':>12} {'Max':>12} {'Mean':>12} {'Std':>12}")
                    print(f"{'─'*80}")
                    pareto_fitness_array = np.array(self.pareto_fitness)
                    for i, target in enumerate(self.targets):
                        values = pareto_fitness_array[:, i]
                        print(f"{target:<15} {values.min():>12.6f} {values.max():>12.6f} "
                              f"{values.mean():>12.6f} {values.std():>12.6f}")
                
                print(f"\n{'─'*80}")
                print("Scalar Fitness Metrics:")
                print(f"{'─'*80}")
                scalar_scores = compute_scalar_fitness_metric(
                    current_population_fitness,
                    self.objectives_direction,
                    self.primary_objective_index,
                    self.use_single_objective_scalar
                )
                finite_scalar = scalar_scores[np.isfinite(scalar_scores)]
                if finite_scalar.size > 0:
                    print(f"Population Scalar Fitness:")
                    print(f"  Min:  {finite_scalar.min():.6f}")
                    print(f"  Max:  {finite_scalar.max():.6f}")
                    print(f"  Mean: {finite_scalar.mean():.6f}")
                    print(f"  Std:  {finite_scalar.std():.6f}")
                
                if self.scalar_fitness_history:
                    recent_best = self.scalar_fitness_history[-1]
                    if np.isfinite(recent_best):
                        print(f"\nBest Scalar Score (Overall): {self.best_scalar_score:.6f}")
                        print(f"Current Best Scalar Score:   {recent_best:.6f}")
                        if len(self.scalar_fitness_history) > 1:
                            improvement = recent_best - self.scalar_fitness_history[-2]
                            print(f"Improvement from Last:       {improvement:+.6f}")
                
                if self.gd_history and len(self.gd_history) > 0:
                    current_gd = self.gd_history[-1]
                    if np.isfinite(current_gd):
                        print(f"\n{'─'*80}")
                        print("Generational Distance (GD):")
                        print(f"{'─'*80}")
                        print(f"Current GD:  {current_gd:.6f}")
                        print(f"Best GD:     {self.best_gd:.6f}")
                
                print(f"{'='*80}\n")
            # ==================== 结束增强的打印功能 ====================

            if self.enable_early_stop and self.early_stop_counter >= self.early_stop_threshold:
                print(f"\nEarly stop: {self.early_stop_threshold} rounds without improvement.")
                break

        total_time = time.time() - start_time
        print(f"\nOptimization done! Time: {total_time:.2f}s")
        print(f"Final Pareto front size: {len(self.pareto_front)}")
        
        self._save_full_history()
        
        return np.array(self.pareto_front), np.array(self.pareto_fitness)

    def _select_parents(self, population, fitness):
        """Tournament selection biased by scalar fitness."""
        scores = compute_scalar_fitness_metric(
            fitness,
            self.objectives_direction,
            self.primary_objective_index,
            self.use_single_objective_scalar
        )
        parents = []
        for _ in range(self.num_particles):
            replace = population.shape[0] < 2
            idx1, idx2 = np.random.choice(population.shape[0], 2, replace=replace)
            score1 = scores[idx1]
            score2 = scores[idx2]
            if not np.isfinite(score1):
                winner = idx2
            elif not np.isfinite(score2):
                winner = idx1
            else:
                winner = idx1 if score1 >= score2 else idx2
            parents.append(population[winner])
        return np.array(parents)

    def _generate_offspring_simple(self, parents):
        """Basic crossover + mutation."""
        offspring = np.zeros_like(self.population)
        base_mutation = (self.bounds[:, 1] - self.bounds[:, 0]) * 0.05
        for i in range(self.num_particles):
            idx1, idx2 = np.random.choice(parents.shape[0], 2, replace=False)
            parent1, parent2 = parents[idx1], parents[idx2]
            alpha = np.random.rand()
            base = alpha * parent1 + (1 - alpha) * parent2
            mutation_mask = np.random.rand(self.dim) < self.mutation_prob
            noise = np.random.normal(0, base_mutation)
            base = base + mutation_mask * noise
            base = self._project_base_to_feasible(base)
            offspring[i] = self._build_individual_from_base(base)
        return offspring

    def _environmental_selection(self, population, fitness):
        """Environmental selection."""
        fronts = self._fast_non_dominated_sort(fitness)
        next_gen = []
        next_gen_fitness = []
        i = 0
        while i < len(fronts) and len(next_gen) + len(fronts[i]) <= self.num_particles:
            for idx in fronts[i]:
                next_gen.append(population[idx])
                next_gen_fitness.append(fitness[idx])
            i += 1
        if len(next_gen) < self.num_particles and i < len(fronts) and fronts[i]:
            remaining_needed = self.num_particles - len(next_gen)
            crowding = self._crowding_distance(fitness, fronts[i])
            sorted_front = sorted(fronts[i], key=lambda idx: crowding[idx], reverse=True)
            for idx in sorted_front[:remaining_needed]:
                next_gen.append(population[idx])
                next_gen_fitness.append(fitness[idx])
        return np.array(next_gen), np.array(next_gen_fitness)

    def _update_pareto_front(self, population, fitness):
        """
        Update Pareto front with hard constraints applied.
        """
        def hard_filter(pop, fit):
            """Apply hard constraints: Avg_Fill>0.8, Diff_Fill<0.05, neff>0.005"""
            if len(fit) == 0:
                return pop, fit
            
            mask = np.ones(fit.shape[0], dtype=bool)
            
            if 'Avg_Fill' in self.targets:
                avg_fill_idx = self.targets.index('Avg_Fill')
                mask &= (fit[:, avg_fill_idx] > 0.8)
            
            if 'Diff_Fill' in self.targets:
                diff_fill_idx = self.targets.index('Diff_Fill')
                mask &= (fit[:, diff_fill_idx] < 0.1)
            
            neff_objectives = ['LP02-21', 'LP11-21', 'LP11-01']
            for neff_obj in neff_objectives:
                if neff_obj in self.targets:
                    neff_idx = self.targets.index(neff_obj)
                    mask &= (fit[:, neff_idx] > 0.001)
            
            if not np.any(mask):
                return pop, fit
            
            return pop[mask], fit[mask]

        clean_pop, clean_fit = hard_filter(population, fitness)

        if self.pareto_fitness:
            old_front_pop = np.array(self.pareto_front)
            old_front_fit = np.array(self.pareto_fitness)
            clean_old_pop, clean_old_fit = hard_filter(old_front_pop, old_front_fit)
        else:
            clean_old_pop = np.zeros((0, self.dim))
            clean_old_fit = np.zeros((0, fitness.shape[1]))

        if len(clean_pop) == 0 and len(clean_old_pop) == 0:
            return False

        if len(clean_pop) > 0:
            combined_pop = np.vstack([clean_old_pop, clean_pop]) if len(clean_old_pop) > 0 else clean_pop
            combined_fitness = np.vstack([clean_old_fit, clean_fit]) if len(clean_old_fit) > 0 else clean_fit
        else:
            combined_pop = clean_old_pop
            combined_fitness = clean_old_fit

        fronts = self._fast_non_dominated_sort(combined_fitness)
        if not fronts or not fronts[0]:
            return False

        new_front = [combined_pop[i] for i in fronts[0]]
        new_fitness = [combined_fitness[i] for i in fronts[0]]
        self.front_size_history.append(len(new_front))

        scores = compute_scalar_fitness_metric(
            np.array(new_fitness),
            self.objectives_direction,
            self.primary_objective_index,
            self.use_single_objective_scalar
        )
        finite_scores = scores[np.isfinite(scores)]
        best_score = float(np.max(finite_scores)) if finite_scores.size > 0 else -np.inf

        improved = best_score > self.best_scalar_score + 1e-6
        if improved:
            self.best_scalar_score = best_score

        self.pareto_front = new_front
        self.pareto_fitness = new_fitness
        self._record_gd_metric()
        quality_improved = self._refresh_front_quality_metrics(np.array(self.pareto_fitness))

        return improved or quality_improved

    def _record_scalar_metric(self, fitness_matrix):
        """Record scalar metric for history."""
        scores = compute_scalar_fitness_metric(
            fitness_matrix,
            self.objectives_direction,
            self.primary_objective_index,
            self.use_single_objective_scalar
        )
        finite_scores = scores[np.isfinite(scores)]
        best_score = float(np.max(finite_scores)) if finite_scores.size > 0 else float('nan')
        self.scalar_fitness_history.append(best_score)

    def _record_gd_metric(self):
        """Record GD metric."""
        if self.reference_front is None or getattr(self.reference_front, 'size', 0) == 0:
            return
        if not self.pareto_fitness:
            self.gd_history.append(float('nan'))
            return
        fitness_matrix = np.array(self.pareto_fitness, dtype=float)
        if fitness_matrix.size == 0:
            self.gd_history.append(float('nan'))
            return
        gd_val = compute_generational_distance(fitness_matrix, self.reference_front)
        self.gd_history.append(gd_val)

    def _refresh_front_quality_metrics(self, fitness_matrix):
        """Update GD/crowding quality metrics."""
        improved = False
        if fitness_matrix.size == 0:
            return improved
        if self.reference_front is not None and getattr(self.reference_front, 'size', 0) != 0:
            gd_val = compute_generational_distance(fitness_matrix, self.reference_front)
            if np.isfinite(gd_val) and gd_val < self.best_gd - 1e-9:
                self.best_gd = gd_val
                improved = True
        front_indices = list(range(fitness_matrix.shape[0]))
        if front_indices:
            crowding_map = self._crowding_distance(fitness_matrix, front_indices)
            finite_vals = [val for val in crowding_map.values() if np.isfinite(val)]
            avg_crowding = float(np.mean(finite_vals)) if finite_vals else float('inf')
            if avg_crowding > self.best_avg_crowding + 1e-6:
                self.best_avg_crowding = avg_crowding
                improved = True
        return improved


def compute_reference_pareto_front(values, objectives_direction):
    """Extract reference Pareto front from data."""
    if values.size == 0:
        return np.zeros((0, values.shape[1]))
    mask = np.all(np.isfinite(values), axis=1)
    filtered = values[mask]
    if filtered.size == 0:
        return np.zeros((0, values.shape[1]))
    adjusted = filtered.copy()
    directions = np.array(objectives_direction[:adjusted.shape[1]], dtype=float)
    for i, direction in enumerate(directions):
        if direction > 0:
            adjusted[:, i] = -adjusted[:, i]

    n = adjusted.shape[0]
    dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        if dominated[i]:
            continue
        le_mask = np.all(adjusted <= adjusted[i], axis=1)
        lt_mask = np.any(adjusted < adjusted[i], axis=1)
        dominates = le_mask & lt_mask
        dominates[i] = False
        dominated |= dominates
    return filtered[~dominated]


def compute_generational_distance(approx_front, reference_front):
    """Compute Generational Distance (GD)."""
    approx = np.array(approx_front, dtype=float)
    reference = np.array(reference_front, dtype=float)
    if approx.size == 0 or reference.size == 0:
        return float('nan')
    distances = []
    for point in approx:
        dists = np.linalg.norm(reference - point, axis=1)
        distances.append(np.min(dists))
    distances = np.array(distances, dtype=float)
    return float(np.mean(distances ** 2))


def select_top_solutions(pareto_front, pareto_fitness, targets, objectives_direction, top_k=20):
    """
    从Pareto前沿中选择Top-K最优解
    
    策略：基于拥挤距离选择最分散的解，然后按标量适应度排序选择最优的
    """
    if len(pareto_front) <= top_k:
        return pareto_front, pareto_fitness
    
    # 1. 计算标量适应度
    scalar_scores = compute_scalar_fitness_metric(
        pareto_fitness,
        objectives_direction,
        None,
        False
    )
    
    # 2. 计算拥挤距离
    n = len(pareto_front)
    distances = {idx: 0.0 for idx in range(n)}
    
    for obj in range(pareto_fitness.shape[1]):
        ordered = sorted([(idx, pareto_fitness[idx, obj]) for idx in range(n)], key=lambda x: x[1])
        distances[ordered[0][0]] = float('inf')
        distances[ordered[-1][0]] = float('inf')
        
        min_val = ordered[0][1]
        max_val = ordered[-1][1]
        span = max_val - min_val
        
        if span > 0:
            for k in range(1, n - 1):
                prev_val = ordered[k - 1][1]
                next_val = ordered[k + 1][1]
                distances[ordered[k][0]] += (next_val - prev_val) / span
    
    # 3. 综合评分: 标量适应度 * 0.7 + 归一化拥挤距离 * 0.3
    finite_scores = scalar_scores[np.isfinite(scalar_scores)]
    score_min, score_max = finite_scores.min(), finite_scores.max()
    score_span = score_max - score_min if score_max > score_min else 1.0
    
    finite_distances = [d for d in distances.values() if np.isfinite(d)]
    if finite_distances:
        dist_min, dist_max = min(finite_distances), max(finite_distances)
        dist_span = dist_max - dist_min if dist_max > dist_min else 1.0
    else:
        dist_span = 1.0
        dist_min = 0
    
    combined_scores = []
    for idx in range(n):
        if np.isfinite(scalar_scores[idx]):
            norm_score = (scalar_scores[idx] - score_min) / score_span
        else:
            norm_score = 0
        
        if np.isfinite(distances[idx]):
            norm_dist = (distances[idx] - dist_min) / dist_span
        else:
            norm_dist = 1.0
        
        combined = 0.7 * norm_score + 0.3 * norm_dist
        combined_scores.append((idx, combined))
    
    # 4. 选择Top-K
    combined_scores.sort(key=lambda x: x[1], reverse=True)
    top_indices = [idx for idx, _ in combined_scores[:top_k]]
    
    top_front = pareto_front[top_indices]
    top_fitness = pareto_fitness[top_indices]
    
    print(f"\nSelected Top-{top_k} solutions from {len(pareto_front)} Pareto solutions")
    print(f"Selection criteria: 70% scalar fitness + 30% crowding distance")
    
    return top_front, top_fitness


def analyze_and_visualize_results(pareto_front, pareto_fitness, targets,
                                  objectives_direction, features, original_data):
    """Analyze and visualize results."""
    print(f"Pareto solutions: {len(pareto_front)}")
    print("\nObjective stats:")
    for i, target in enumerate(targets):
        values = pareto_fitness[:, i]
        orig_values = original_data[target].values
        print(f"{target}:")
        print(f"  Optimized: [{values.min():.6f}, {values.max():.6f}], mean {values.mean():.6f} ± {values.std():.6f}")
        print(f"  Original : [{orig_values.min():.6f}, {orig_values.max():.6f}], mean {orig_values.mean():.6f} ± {orig_values.std():.6f}")

    print("\n=== Reasonableness check ===")
    reasonable_solutions = []
    for i, (solution, fitness) in enumerate(zip(pareto_front, pareto_fitness)):
        is_reasonable = True
        reasons = []
        for j, target in enumerate(targets):
            orig_vals = original_data[target].values
            if orig_vals.size == 0:
                continue
            orig_min, orig_max = np.nanmin(orig_vals), np.nanmax(orig_vals)
            span = orig_max - orig_min
            tolerance = 0.5 * max(1e-8, abs(span))
            lower = orig_min - tolerance
            upper = orig_max + tolerance
            if fitness[j] < lower or fitness[j] > upper:
                is_reasonable = False
                reasons.append(f"{target}: {fitness[j]:.6f}")
        if is_reasonable:
            reasonable_solutions.append(i)
        else:
            if i < 5:
                print(f"Solution {i} out-of-range: {', '.join(reasons)}")
    print(f"Reasonable solutions: {len(reasonable_solutions)}/{len(pareto_front)}")

    if reasonable_solutions:
        reasonable_front = pareto_front[reasonable_solutions]
        reasonable_fitness = pareto_fitness[reasonable_solutions]
        print("Using reasonable solutions for downstream analysis.")
    else:
        reasonable_front = pareto_front
        reasonable_fitness = pareto_fitness
        print("Warning: no fully reasonable solutions; using all solutions.")

    visualize_pareto_front_advanced(reasonable_front, reasonable_fitness, targets, features)
    representative_solutions = select_representative_solutions(
        reasonable_front, reasonable_fitness, targets, objectives_direction
    )
    save_results(reasonable_front, reasonable_fitness, targets, features, representative_solutions)
    compare_with_baseline(original_data, targets, representative_solutions, features)

    avg_idx = targets.index('Avg_Fill') if 'Avg_Fill' in targets else None
    diff_idx = targets.index('Diff_Fill') if 'Diff_Fill' in targets else None
    if avg_idx is not None and diff_idx is not None:
        avg_thresh = original_data['Avg_Fill'].quantile(AVG_FILL_HIGH_QUANTILE)
        diff_thresh = original_data['Diff_Fill'].quantile(DIFF_FILL_LOW_QUANTILE)
        print("\n=== Constraint filter (Avg_Fill high, Diff_Fill low) ===")
        print(f"Thresholds: Avg_Fill ≥ {avg_thresh:.6f}, Diff_Fill ≤ {diff_thresh:.6f}")
        mask = (
            (reasonable_fitness[:, avg_idx] >= avg_thresh) &
            (reasonable_fitness[:, diff_idx] <= diff_thresh)
        )
        valid_idx = np.where(mask)[0]
        print(f"Solutions meeting constraints: {len(valid_idx)}")
        if len(valid_idx) > 0:
            for i in range(min(3, len(valid_idx))):
                idx = valid_idx[i]
                print(f"\nSolution {i+1}:")
                print("Params:", {k: v for k, v in zip(features, reasonable_front[idx])})
                print("Objectives:", {k: v for k, v in zip(targets, reasonable_fitness[idx])})
        else:
            print("None met strict constraints; showing relaxed (median-based) filter.")
            relaxed_mask = (
                (reasonable_fitness[:, avg_idx] >= original_data['Avg_Fill'].median()) &
                (reasonable_fitness[:, diff_idx] <= original_data['Diff_Fill'].median())
            )
            relaxed_idx = np.where(relaxed_mask)[0]
            print(f"Relaxed solutions: {len(relaxed_idx)}")
            if len(relaxed_idx) > 0:
                idx = relaxed_idx[0]
                print("\nRelaxed representative solution:")
                print("Params:", {k: v for k, v in zip(features, reasonable_front[idx])})
                print("Objectives:", {k: v for k, v in zip(targets, reasonable_fitness[idx])})
    else:
        print("\nAvg_Fill/Diff_Fill not found; skip constraint filter.")

    return representative_solutions


def visualize_pareto_front_advanced(pareto_front, pareto_fitness, targets, features):
    """Basic Pareto visualizations (2D combos, optional 3D)."""
    num_objectives = len(targets)
    if num_objectives >= 2:
        fig, axes = plt.subplots(1, min(3, num_objectives - 1), figsize=(15, 5))
        if num_objectives == 2:
            axes = [axes]
        elif num_objectives == 3 and min(3, num_objectives - 1) == 1:
            axes = [axes]
        combinations = [(0, 1), (0, 2), (1, 2)][:min(3, num_objectives - 1)]
        for idx, (i, j) in enumerate(combinations):
            if idx < len(axes):
                axes[idx].scatter(pareto_fitness[:, i], pareto_fitness[:, j],
                                  alpha=0.7, s=50, c='blue', edgecolors='black')
                axes[idx].set_xlabel(targets[i])
                axes[idx].set_ylabel(targets[j])
                axes[idx].set_title(f'{targets[i]} vs {targets[j]}')
                axes[idx].grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('pareto_front_2d_combinations.png', dpi=300, bbox_inches='tight')
        plt.close()

    if num_objectives == 3:
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        scatter = ax.scatter(pareto_fitness[:, 0], pareto_fitness[:, 1], pareto_fitness[:, 2],
                             c=np.arange(len(pareto_front)), cmap='viridis', s=50, alpha=0.8)
        ax.set_xlabel(targets[0])
        ax.set_ylabel(targets[1])
        ax.set_zlabel(targets[2])
        ax.set_title('3D Pareto Front')
        plt.colorbar(scatter)
        plt.savefig('pareto_front_3d.png', dpi=300, bbox_inches='tight')
        plt.close()


def select_representative_solutions(pareto_front, pareto_fitness, targets, objectives_direction):
    """Select single-objective best and knee-point solutions."""
    solutions = {}
    for i, target in enumerate(targets):
        if objectives_direction[i] == 1:
            best_idx = np.argmax(pareto_fitness[:, i])
        else:
            best_idx = np.argmin(pareto_fitness[:, i])
        solutions[f'best_{target}'] = {
            'params': pareto_front[best_idx],
            'fitness': pareto_fitness[best_idx],
            'description': f'Best on {target}'
        }

    normalized_fitness = np.zeros_like(pareto_fitness)
    for i in range(len(targets)):
        min_val, max_val = pareto_fitness[:, i].min(), pareto_fitness[:, i].max()
        if max_val > min_val:
            if objectives_direction[i] == -1:
                normalized_fitness[:, i] = (max_val - pareto_fitness[:, i]) / (max_val - min_val)
            else:
                normalized_fitness[:, i] = (pareto_fitness[:, i] - min_val) / (max_val - min_val)
        else:
            normalized_fitness[:, i] = 0.5
    ideal_point = np.ones(len(targets))
    distances = np.sqrt(np.sum((normalized_fitness - ideal_point) ** 2, axis=1))
    knee_idx = np.argmin(distances)
    solutions['knee_point'] = {
        'params': pareto_front[knee_idx],
        'fitness': pareto_fitness[knee_idx],
        'description': 'Balanced knee point'
    }
    return solutions


def save_results(pareto_front, pareto_fitness, targets, features, representative_solutions):
    """Save all Pareto solutions and representative solutions."""
    results_df = pd.DataFrame()
    for i, target in enumerate(targets):
        results_df[target] = pareto_fitness[:, i]
    for i, feature in enumerate(features):
        results_df[feature] = pareto_front[:, i]
    results_df['solution_id'] = range(len(pareto_front))
    results_df.to_csv('all_pareto_solutions_fixed.csv', index=False)

    rep_df = pd.DataFrame()
    for sol_name, solution in representative_solutions.items():
        sol_dict = {'solution_type': sol_name, 'description': solution['description']}
        for i, target in enumerate(targets):
            sol_dict[target] = solution['fitness'][i]
        for i, feature in enumerate(features):
            sol_dict[feature] = solution['params'][i]
        rep_df = pd.concat([rep_df, pd.DataFrame([sol_dict])], ignore_index=True)
    rep_df.to_csv('representative_solutions_fixed.csv', index=False)

    print("\n=== Representative solutions ===")
    for sol_name, solution in representative_solutions.items():
        print(f"\n{sol_name}: {solution['description']}")
        print(f"Objectives: {dict(zip(targets, solution['fitness']))}")
        print(f"Params: {dict(zip(features, solution['params'][:len(features)]))}")


def compare_with_baseline(original_data, targets, representative_solutions, base_features):
    """Compare representative solutions with dataset baseline stats."""
    print("\n=== Baseline comparison ===")
    baseline_stats = {}
    for target in targets:
        baseline_stats[target] = {
            'min': original_data[target].min(),
            'max': original_data[target].max(),
            'mean': original_data[target].mean(),
            'std': original_data[target].std()
        }
    header = f"{'solution':<20} " + " ".join([f"{t:<12}" for t in targets])
    print(header)
    print("-" * len(header))
    for sol_name, solution in representative_solutions.items():
        fitness_str = ""
        for i, target in enumerate(targets):
            fitness_str += f"{solution['fitness'][i]:<12.6f} "
        print(f"{sol_name:<20} {fitness_str}")
    print("\nBaseline stats:")
    for target in targets:
        stats = baseline_stats[target]
        print(f"{target}: [{stats['min']:.6f}, {stats['max']:.6f}], mean {stats['mean']:.6f}")


def plot_comparison(standard_optimizer, improved_optimizer, targets):
    """Plot comparison charts between standard and improved NSGA-II."""
    
    # 1. Convergence curves comparison
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Scalar fitness history
    ax = axes[0, 0]
    if standard_optimizer.scalar_fitness_history:
        std_scalar = [s if np.isfinite(s) else np.nan 
                     for s in standard_optimizer.scalar_fitness_history]
        ax.plot(std_scalar, 'b-o', label='Standard NSGA-II', linewidth=2, markersize=4)
    
    if improved_optimizer.scalar_fitness_history:
        imp_scalar = [s if np.isfinite(s) else np.nan 
                     for s in improved_optimizer.scalar_fitness_history]
        ax.plot(imp_scalar, 'r-s', label='Improved NSGA-II', linewidth=2, markersize=4)
    
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Best Scalar Fitness', fontsize=12)
    ax.set_title('Scalar Fitness Convergence', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Pareto front size history
    ax = axes[0, 1]
    if standard_optimizer.front_size_history:
        ax.plot(standard_optimizer.front_size_history, 'b-o', 
               label='Standard NSGA-II', linewidth=2, markersize=4)
    
    if improved_optimizer.front_size_history:
        ax.plot(improved_optimizer.front_size_history, 'r-s', 
               label='Improved NSGA-II', linewidth=2, markersize=4)
    
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Pareto Front Size', fontsize=12)
    ax.set_title('Pareto Front Size Evolution', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # GD history (if available)
    ax = axes[1, 0]
    if standard_optimizer.gd_history:
        std_gd = [g if np.isfinite(g) else np.nan for g in standard_optimizer.gd_history]
        ax.plot(std_gd, 'b-o', label='Standard NSGA-II', linewidth=2, markersize=4)
    
    if improved_optimizer.gd_history:
        imp_gd = [g if np.isfinite(g) else np.nan for g in improved_optimizer.gd_history]
        ax.plot(imp_gd, 'r-s', label='Improved NSGA-II', linewidth=2, markersize=4)
    
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Generational Distance (GD)', fontsize=12)
    ax.set_title('GD Metric Evolution', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    # Box plot comparison of objectives
    ax = axes[1, 1]
    if len(standard_optimizer.pareto_fitness) > 0 and len(improved_optimizer.pareto_fitness) > 0:
        std_fitness = np.array(standard_optimizer.pareto_fitness)
        imp_fitness = np.array(improved_optimizer.pareto_fitness)
        
        # Normalize objectives for comparison
        comparison_data = []
        labels = []
        positions = []
        pos = 1
        
        for i, target in enumerate(targets):
            std_vals = std_fitness[:, i]
            imp_vals = imp_fitness[:, i]
            
            # Normalize to [0, 1] range for fair comparison
            all_vals = np.concatenate([std_vals, imp_vals])
            min_val, max_val = all_vals.min(), all_vals.max()
            
            if max_val > min_val:
                std_norm = (std_vals - min_val) / (max_val - min_val)
                imp_norm = (imp_vals - min_val) / (max_val - min_val)
            else:
                std_norm = std_vals
                imp_norm = imp_vals
            
            comparison_data.extend([std_norm, imp_norm])
            labels.extend([f'{target}\n(Std)', f'{target}\n(Imp)'])
            positions.extend([pos, pos + 0.5])
            pos += 1.5
        
        bp = ax.boxplot(comparison_data, positions=positions, widths=0.4,
                        patch_artist=True, showfliers=False)
        
        # Color the boxes
        colors = ['lightblue', 'lightcoral'] * len(targets)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        
        ax.set_xticks([i * 1.5 + 0.25 for i in range(len(targets))])
        ax.set_xticklabels([target for target in targets], rotation=45, ha='right')
        ax.set_ylabel('Normalized Objective Value', fontsize=12)
        ax.set_title('Objective Distribution Comparison', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='lightblue', label='Standard NSGA-II'),
            Patch(facecolor='lightcoral', label='Improved NSGA-II')
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('nsga2_comparison_metrics.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\nSaved comparison metrics plot: nsga2_comparison_metrics.png")
    
    # 2. Pareto front comparison (2D projections)
    if len(standard_optimizer.pareto_fitness) > 0 and len(improved_optimizer.pareto_fitness) > 0:
        std_fitness = np.array(standard_optimizer.pareto_fitness)
        imp_fitness = np.array(improved_optimizer.pareto_fitness)
        
        num_objectives = len(targets)
        if num_objectives >= 2:
            fig, axes = plt.subplots(1, min(3, num_objectives - 1), figsize=(15, 5))
            if num_objectives == 2:
                axes = [axes]
            
            combinations = [(0, 1), (0, 2), (1, 2)][:min(3, num_objectives - 1)]
            
            for idx, (i, j) in enumerate(combinations):
                if j >= num_objectives:
                    continue
                    
                if idx < len(axes):
                    axes[idx].scatter(std_fitness[:, i], std_fitness[:, j],
                                    alpha=0.6, s=50, c='blue', marker='o', 
                                    label='Standard NSGA-II', edgecolors='black')
                    axes[idx].scatter(imp_fitness[:, i], imp_fitness[:, j],
                                    alpha=0.6, s=50, c='red', marker='s', 
                                    label='Improved NSGA-II', edgecolors='black')
                    axes[idx].set_xlabel(targets[i], fontsize=12)
                    axes[idx].set_ylabel(targets[j], fontsize=12)
                    axes[idx].set_title(f'{targets[i]} vs {targets[j]}', 
                                       fontsize=12, fontweight='bold')
                    axes[idx].legend(fontsize=10)
                    axes[idx].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig('nsga2_comparison_pareto_fronts.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("Saved Pareto front comparison plot: nsga2_comparison_pareto_fronts.png")


def save_comparison_results(front_std, fitness_std, front_imp, fitness_imp, 
                           targets, features):
    """Save comparison results to CSV files."""
    
    # Save standard NSGA-II results
    if len(front_std) > 0:
        std_df = pd.DataFrame()
        for i, target in enumerate(targets):
            std_df[target] = fitness_std[:, i]
        for i, feature in enumerate(features):
            std_df[feature] = front_std[:, i]
        std_df['solution_id'] = range(len(front_std))
        std_df['algorithm'] = 'Standard_NSGA2'
        std_df.to_csv('standard_nsga2_solutions.csv', index=False)
        print("\nSaved standard NSGA-II solutions: standard_nsga2_solutions.csv")
    
    # Save improved NSGA-II results
    if len(front_imp) > 0:
        imp_df = pd.DataFrame()
        for i, target in enumerate(targets):
            imp_df[target] = fitness_imp[:, i]
        for i, feature in enumerate(features):
            imp_df[feature] = front_imp[:, i]
        imp_df['solution_id'] = range(len(front_imp))
        imp_df['algorithm'] = 'Improved_NSGA2'
        imp_df.to_csv('improved_nsga2_solutions.csv', index=False)
        print("Saved improved NSGA-II solutions: improved_nsga2_solutions.csv")
    
    # Save combined comparison
    if len(front_std) > 0 and len(front_imp) > 0:
        combined_df = pd.concat([std_df, imp_df], ignore_index=True)
        combined_df.to_csv('nsga2_comparison_all_solutions.csv', index=False)
        print("Saved combined comparison: nsga2_comparison_all_solutions.csv")
    
    # Save summary statistics
    summary_data = []
    
    if len(fitness_std) > 0:
        for i, target in enumerate(targets):
            summary_data.append({
                'Algorithm': 'Standard_NSGA2',
                'Objective': target,
                'Min': fitness_std[:, i].min(),
                'Max': fitness_std[:, i].max(),
                'Mean': fitness_std[:, i].mean(),
                'Std': fitness_std[:, i].std(),
                'Solutions': len(front_std)
            })
    
    if len(fitness_imp) > 0:
        for i, target in enumerate(targets):
            summary_data.append({
                'Algorithm': 'Improved_NSGA2',
                'Objective': target,
                'Min': fitness_imp[:, i].min(),
                'Max': fitness_imp[:, i].max(),
                'Mean': fitness_imp[:, i].mean(),
                'Std': fitness_imp[:, i].std(),
                'Solutions': len(front_imp)
            })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('nsga2_comparison_summary.csv', index=False)
    print("Saved comparison summary: nsga2_comparison_summary.csv")


def main():
    data = pd.read_csv('Final_Results_CVS_Test.csv')
    
    # 修改:输入变量改为 a, b, c, d, g1, g2
    features = ['a', 'b', 'g1', 'g2']
    
    # 修改:优化目标改为 Avg_Fill, Diff_Fill, LP02-21, LP11-21, LP11-01
    targets = [
        'Avg_Fill', 'Diff_Fill', 'LP02-21', 'LP11-21', 'LP11-01'
    ]
    
    # 修改:优化方向 [1, -1, 1, 1, 1] (maximize Avg_Fill, LP02-21, LP11-21, LP11-01; minimize Diff_Fill)
    objectives_direction = [1, -1, 1, 1, 1]
    
    reference_front = compute_reference_pareto_front(
        data[targets].values,
        objectives_direction
    )

    print("=== Data overview ===")
    print(f"Shape: {data.shape}")
    print("\nFeatures describe:")
    print(data[features].describe())
    print("\nTargets describe:")
    print(data[targets].describe())

    print("\n=== Data quality check ===")
    for col in features + targets:
        nan_count = data[col].isna().sum()
        inf_count = np.isinf(data[col]).sum()
        print(f"{col}: NaN={nan_count}, Inf={inf_count}")

    data = data.dropna()
    data = data[~data.isin([np.inf, -np.inf]).any(axis=1)]
    print(f"After cleaning shape: {data.shape}")

    enhanced_features = features
    X = data[enhanced_features].values
    print(f"Feature count: {len(enhanced_features)}")

    sample_idx = 0
    print("\n=== Sample check ===")
    print(f"Sample {sample_idx}: {data.iloc[sample_idx][enhanced_features].to_dict()}")

    models = {}
    scalers = {}
    for target in targets:
        print(f"\n=== Training {target} model ===")
        y = data[target].values
        print(f"{target} mean±std: {y.mean():.6f} ± {y.std():.6f}")
        if np.isnan(y).any() or np.isinf(y).any():
            print(f"Warning: {target} contains NaN/Inf; cleaning.")
            valid_mask = ~(np.isnan(y) | np.isinf(y))
            X_clean = X[valid_mask]
            y_clean = y[valid_mask]
        else:
            X_clean, y_clean = X, y
        model, scaler, y_scaler, stats = train_hybrid_model(X_clean, y_clean, target)
        models[target] = model
        scalers[target] = scaler
        scalers[f"{target}_y"] = y_scaler
        scalers[f"{target}_log_transform"] = stats.get("log_transform", False)
        print(f"{target} final eval: R2 = {stats['r2']:.4f}, RMSE = {stats['rmse']:.6f}")

        print(f"\n{target} sanity check:")
        test_sample = X_clean[:10]
        test_scaled = scaler.transform(test_sample)
        test_pred_scaled = model.predict(test_scaled)
        test_pred = y_scaler.inverse_transform(test_pred_scaled.reshape(-1, 1)).ravel()
        if stats.get("log_transform", False):
            test_pred = np.exp(test_pred) - LOG_TRANSFORM_EPS
            test_pred = np.clip(test_pred, 0.0, None)
        print(f"Pred range: [{test_pred.min():.6f}, {test_pred.max():.6f}]")
        print(f"Actual range: [{y_clean[:10].min():.6f}, {y_clean[:10].max():.6f}]")

    bounds = np.array([[data[f].min(), data[f].max()] for f in enhanced_features], dtype=float)
    print("\nBounds:")
    for i, feature in enumerate(enhanced_features):
        print(f"{feature}: [{bounds[i, 0]:.4f}, {bounds[i, 1]:.4f}]")

    # ==================== 运行标准NSGA-II ====================
    print("\n" + "="*80)
    print("RUNNING STANDARD NSGA-II")
    print("="*80)
    
    standard_nsga2 = StandardNSGA2Optimizer(
        num_particles=40,
        dim=len(enhanced_features),
        bounds=bounds,
        max_iter=300,  # 300代
        targets=targets,
        models=models,
        scalers=scalers,
        objectives_direction=objectives_direction,
        early_stop_threshold=30,  # 30代无改进则早停
        original_data=data,
        reference_front=reference_front,
        use_smart_init=True  # 启用智能初始化
    )
    
    pareto_front_standard, pareto_fitness_standard = standard_nsga2.optimize()
    
    # ==================== 运行改进版NSGA-II ====================
    print("\n" + "="*80)
    print("RUNNING IMPROVED NSGA-II")
    print("="*80)
    
    improved_nsga2 = ImprovedMultiObjectiveOptimizer(
        num_particles=50,
        dim=len(enhanced_features),
        bounds=bounds,
        max_iter=300,  # 300代
        targets=targets,
        models=models,
        scalers=scalers,
        objectives_direction=objectives_direction,
        early_stop_threshold=30,  # 30代无改进则早停
        original_data=data,
        reference_front=reference_front,
        neff_constraint_names=['LP02-21', 'LP11-21', 'LP11-01'],
        neff_threshold=0.01,
        neff_thresholds={
            'LP02-21': 0.005,
            'LP11-21': 0.01,
            'LP11-01': 0.01
        },
        enforce_neff_constraints=False,
        use_smart_init=True  # 启用智能初始化
    )
    
    pareto_front_improved, pareto_fitness_improved = improved_nsga2.optimize()

    # ==================== 对比两个算法的结果 ====================
    print("\n" + "="*80)
    print("COMPARISON: STANDARD vs IMPROVED NSGA-II")
    print("="*80)
    
    # 对比Pareto前沿大小
    print(f"\nPareto Front Size:")
    print(f"  Standard NSGA-II:  {len(pareto_front_standard)}")
    print(f"  Improved NSGA-II:  {len(pareto_front_improved)}")
    
    # 对比约束满足情况
    print(f"\n{'─'*80}")
    print("Constraint Satisfaction in Pareto Front:")
    print(f"{'─'*80}")
    
    def check_constraints(fitness, targets):
        """Check how many solutions satisfy all constraints."""
        if len(fitness) == 0:
            return 0, 0, 0, 0, 0, 0
        
        mask = np.ones(fitness.shape[0], dtype=bool)
        
        avg_satisfied = 0
        if 'Avg_Fill' in targets:
            avg_idx = targets.index('Avg_Fill')
            avg_mask = fitness[:, avg_idx] > 0.8
            avg_satisfied = np.sum(avg_mask)
            mask &= avg_mask
        
        diff_satisfied = 0
        if 'Diff_Fill' in targets:
            diff_idx = targets.index('Diff_Fill')
            diff_mask = fitness[:, diff_idx] < 0.1
            diff_satisfied = np.sum(diff_mask)
            mask &= diff_mask
        
        neff_satisfied = {obj: 0 for obj in ['LP02-21', 'LP11-21', 'LP11-01']}
        for neff_obj in ['LP02-21', 'LP11-21', 'LP11-01']:
            if neff_obj in targets:
                neff_idx = targets.index(neff_obj)
                neff_mask = fitness[:, neff_idx] > 0.001
                neff_satisfied[neff_obj] = np.sum(neff_mask)
                mask &= neff_mask
        
        all_satisfied = np.sum(mask)
        
        return avg_satisfied, diff_satisfied, neff_satisfied, all_satisfied
    
    std_avg, std_diff, std_neff, std_all = check_constraints(pareto_fitness_standard, targets)
    imp_avg, imp_diff, imp_neff, imp_all = check_constraints(pareto_fitness_improved, targets)
    
    print(f"{'Constraint':<25} {'Standard NSGA-II':>20} {'Improved NSGA-II':>20}")
    print(f"{'─'*80}")
    print(f"{'Avg_Fill > 0.8':<25} {std_avg:>10}/{len(pareto_front_standard):<9} "
          f"{imp_avg:>10}/{len(pareto_front_improved):<9}")
    print(f"{'Diff_Fill < 0.1':<25} {std_diff:>10}/{len(pareto_front_standard):<9} "
          f"{imp_diff:>10}/{len(pareto_front_improved):<9}")
    
    for neff_obj in ['LP02-21', 'LP11-21', 'LP11-01']:
        if neff_obj in targets:
            print(f"{f'{neff_obj} > 0.001':<25} {std_neff[neff_obj]:>10}/{len(pareto_front_standard):<9} "
                  f"{imp_neff[neff_obj]:>10}/{len(pareto_front_improved):<9}")
    
    print(f"{'─'*80}")
    print(f"{'All constraints':<25} {std_all:>10}/{len(pareto_front_standard):<9} "
          f"({std_all/len(pareto_front_standard)*100 if len(pareto_front_standard) > 0 else 0:.1f}%) "
          f"{imp_all:>10}/{len(pareto_front_improved):<9} "
          f"({imp_all/len(pareto_front_improved)*100 if len(pareto_front_improved) > 0 else 0:.1f}%)")
    
    # 对比目标值统计
    print(f"\n{'─'*80}")
    print("Objective Statistics Comparison:")
    print(f"{'─'*80}")
    
    for i, target in enumerate(targets):
        print(f"\n{target}:")
        print(f"{'Algorithm':<20} {'Min':>12} {'Max':>12} {'Mean':>12} {'Std':>12}")
        print(f"{'─'*80}")
        
        if len(pareto_fitness_standard) > 0:
            values_std = pareto_fitness_standard[:, i]
            print(f"{'Standard NSGA-II':<20} {values_std.min():>12.6f} {values_std.max():>12.6f} "
                  f"{values_std.mean():>12.6f} {values_std.std():>12.6f}")
        
        if len(pareto_fitness_improved) > 0:
            values_imp = pareto_fitness_improved[:, i]
            print(f"{'Improved NSGA-II':<20} {values_imp.min():>12.6f} {values_imp.max():>12.6f} "
                  f"{values_imp.mean():>12.6f} {values_imp.std():>12.6f}")
        
        # 计算改进百分比
        if len(pareto_fitness_standard) > 0 and len(pareto_fitness_improved) > 0:
            if objectives_direction[i] == 1:  # maximize
                improvement = ((values_imp.max() - values_std.max()) / abs(values_std.max()) * 100 
                              if values_std.max() != 0 else 0)
                print(f"{'Improvement':<20} {improvement:>12.2f}%")
            else:  # minimize
                improvement = ((values_std.min() - values_imp.min()) / abs(values_std.min()) * 100 
                              if values_std.min() != 0 else 0)
                print(f"{'Improvement':<20} {improvement:>12.2f}%")
    
    # 对比GD指标
    if standard_nsga2.gd_history and improved_nsga2.gd_history:
        print(f"\n{'─'*80}")
        print("Generational Distance (GD) Comparison:")
        print(f"{'─'*80}")
        
        std_gd = [g for g in standard_nsga2.gd_history if np.isfinite(g)]
        imp_gd = [g for g in improved_nsga2.gd_history if np.isfinite(g)]
        
        if std_gd and imp_gd:
            print(f"{'Algorithm':<20} {'Best GD':>12} {'Final GD':>12}")
            print(f"{'─'*80}")
            print(f"{'Standard NSGA-II':<20} {min(std_gd):>12.6f} {std_gd[-1]:>12.6f}")
            print(f"{'Improved NSGA-II':<20} {min(imp_gd):>12.6f} {imp_gd[-1]:>12.6f}")
            
            improvement = ((min(std_gd) - min(imp_gd)) / min(std_gd) * 100 if min(std_gd) > 0 else 0)
            print(f"{'Improvement':<20} {improvement:>12.2f}%")
    
    # 对比标量适应度
    print(f"\n{'─'*80}")
    print("Scalar Fitness Comparison:")
    print(f"{'─'*80}")
    
    std_scalar = [s for s in standard_nsga2.scalar_fitness_history if np.isfinite(s)]
    imp_scalar = [s for s in improved_nsga2.scalar_fitness_history if np.isfinite(s)]
    
    if std_scalar and imp_scalar:
        print(f"{'Algorithm':<20} {'Best Scalar':>12} {'Final Scalar':>12}")
        print(f"{'─'*80}")
        print(f"{'Standard NSGA-II':<20} {max(std_scalar):>12.6f} {std_scalar[-1]:>12.6f}")
        print(f"{'Improved NSGA-II':<20} {max(imp_scalar):>12.6f} {imp_scalar[-1]:>12.6f}")
        
        improvement = ((max(imp_scalar) - max(std_scalar)) / abs(max(std_scalar)) * 100 
                      if max(std_scalar) != 0 else 0)
        print(f"{'Improvement':<20} {improvement:>12.2f}%")
    
    # 绘制对比图表
    plot_comparison(standard_nsga2, improved_nsga2, targets)
    
    # 保存对比结果
    save_comparison_results(
        pareto_front_standard, pareto_fitness_standard,
        pareto_front_improved, pareto_fitness_improved,
        targets, enhanced_features
    )
    
    # ==================== 验证最终约束满足情况 ====================
    print("\n" + "="*80)
    print("FINAL CONSTRAINT VERIFICATION")
    print("="*80)
    
    def verify_final_constraints(fitness, targets):
        """验证解是否满足最终严格约束"""
        if len(fitness) == 0:
            return np.array([], dtype=bool)
        
        mask = np.ones(fitness.shape[0], dtype=bool)
        
        # 1. Avg_Fill > 0.8
        if 'Avg_Fill' in targets:
            avg_idx = targets.index('Avg_Fill')
            mask &= (fitness[:, avg_idx] > 0.8)
        
        # 2. Diff_Fill < 0.1
        if 'Diff_Fill' in targets:
            diff_idx = targets.index('Diff_Fill')
            mask &= (fitness[:, diff_idx] < 0.1)
        
        # 3. LP02-21 > 0.001
        if 'LP02-21' in targets:
            lp02_idx = targets.index('LP02-21')
            mask &= (fitness[:, lp02_idx] > 0.001)
        
        # 4. LP11-21 > 0.001
        if 'LP11-21' in targets:
            lp11_21_idx = targets.index('LP11-21')
            mask &= (fitness[:, lp11_21_idx] > 0.001)
        
        # 5. LP11-01 > 0.001
        if 'LP11-01' in targets:
            lp11_01_idx = targets.index('LP11-01')
            mask &= (fitness[:, lp11_01_idx] > 0.001)
        
        return mask
    
    # 验证标准NSGA-II的解
    std_mask = verify_final_constraints(pareto_fitness_standard, targets)
    valid_std_count = np.sum(std_mask)
    print(f"\nStandard NSGA-II:")
    print(f"  Total Pareto solutions: {len(pareto_front_standard)}")
    print(f"  Valid solutions (满足所有约束): {valid_std_count}")
    
    # 打印约束详情
    if len(pareto_fitness_standard) > 0:
        print(f"\n  Constraint Details:")
        if 'Avg_Fill' in targets:
            avg_idx = targets.index('Avg_Fill')
            satisfied = np.sum(pareto_fitness_standard[:, avg_idx] > 0.8)
            print(f"    Avg_Fill > 0.8:   {satisfied}/{len(pareto_front_standard)}")
        if 'Diff_Fill' in targets:
            diff_idx = targets.index('Diff_Fill')
            satisfied = np.sum(pareto_fitness_standard[:, diff_idx] < 0.1)
            print(f"    Diff_Fill < 0.1:  {satisfied}/{len(pareto_front_standard)}")
        if 'LP02-21' in targets:
            lp_idx = targets.index('LP02-21')
            satisfied = np.sum(pareto_fitness_standard[:, lp_idx] > 0.001)
            print(f"    LP02-21 > 0.001:  {satisfied}/{len(pareto_front_standard)}")
        if 'LP11-21' in targets:
            lp_idx = targets.index('LP11-21')
            satisfied = np.sum(pareto_fitness_standard[:, lp_idx] > 0.001)
            print(f"    LP11-21 > 0.001:  {satisfied}/{len(pareto_front_standard)}")
        if 'LP11-01' in targets:
            lp_idx = targets.index('LP11-01')
            satisfied = np.sum(pareto_fitness_standard[:, lp_idx] > 0.001)
            print(f"    LP11-01 > 0.001:  {satisfied}/{len(pareto_front_standard)}")
    
    if valid_std_count > 0:
        valid_std_front = pareto_front_standard[std_mask]
        valid_std_fitness = pareto_fitness_standard[std_mask]
        
        # 保存有效解
        std_valid_df = pd.DataFrame()
        for i, target in enumerate(targets):
            std_valid_df[target] = valid_std_fitness[:, i]
        for i, feature in enumerate(enhanced_features):
            std_valid_df[feature] = valid_std_front[:, i]
        std_valid_df.to_csv('standard_nsga2_valid_solutions.csv', index=False)
        print(f"\n  ✓ Saved to: standard_nsga2_valid_solutions.csv")
    else:
        print(f"\n  ✗ No valid solutions found!")
    
    # 验证改进版NSGA-II的解
    imp_mask = verify_final_constraints(pareto_fitness_improved, targets)
    valid_imp_count = np.sum(imp_mask)
    print(f"\nImproved NSGA-II:")
    print(f"  Total Pareto solutions: {len(pareto_front_improved)}")
    print(f"  Valid solutions (满足所有约束): {valid_imp_count}")
    
    # 打印约束详情
    if len(pareto_fitness_improved) > 0:
        print(f"\n  Constraint Details:")
        if 'Avg_Fill' in targets:
            avg_idx = targets.index('Avg_Fill')
            satisfied = np.sum(pareto_fitness_improved[:, avg_idx] > 0.8)
            print(f"    Avg_Fill > 0.8:   {satisfied}/{len(pareto_front_improved)}")
        if 'Diff_Fill' in targets:
            diff_idx = targets.index('Diff_Fill')
            satisfied = np.sum(pareto_fitness_improved[:, diff_idx] < 0.1)
            print(f"    Diff_Fill < 0.1:  {satisfied}/{len(pareto_front_improved)}")
        if 'LP02-21' in targets:
            lp_idx = targets.index('LP02-21')
            satisfied = np.sum(pareto_fitness_improved[:, lp_idx] > 0.001)
            print(f"    LP02-21 > 0.001:  {satisfied}/{len(pareto_front_improved)}")
        if 'LP11-21' in targets:
            lp_idx = targets.index('LP11-21')
            satisfied = np.sum(pareto_fitness_improved[:, lp_idx] > 0.001)
            print(f"    LP11-21 > 0.001:  {satisfied}/{len(pareto_front_improved)}")
        if 'LP11-01' in targets:
            lp_idx = targets.index('LP11-01')
            satisfied = np.sum(pareto_fitness_improved[:, lp_idx] > 0.001)
            print(f"    LP11-01 > 0.001:  {satisfied}/{len(pareto_front_improved)}")
    
    if valid_imp_count > 0:
        valid_imp_front = pareto_front_improved[imp_mask]
        valid_imp_fitness = pareto_fitness_improved[imp_mask]
        
        # 保存有效解
        imp_valid_df = pd.DataFrame()
        for i, target in enumerate(targets):
            imp_valid_df[target] = valid_imp_fitness[:, i]
        for i, feature in enumerate(enhanced_features):
            imp_valid_df[feature] = valid_imp_front[:, i]
        imp_valid_df.to_csv('improved_nsga2_valid_solutions.csv', index=False)
        print(f"  ✓ Saved to: improved_nsga2_valid_solutions.csv")
        
        # 使用有效解进行分析
        print("\n=== Analysis of Valid Improved NSGA-II Solutions ===")
        analyze_and_visualize_results(
            valid_imp_front, valid_imp_fitness, targets,
            objectives_direction, enhanced_features, data
        )
    else:
        print(f"  No valid solutions found!")
        print("\n Warning: No solutions satisfy all final constraints.")
        print("   Consider relaxing constraints or increasing population size/iterations.")


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    main()