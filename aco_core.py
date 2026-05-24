import concurrent.futures

import numba as nb
import numpy as np
import torch
from torch.distributions import Categorical


@nb.njit(nogil=True, fastmath=True)
def _numba_two_opt_single_ant(dist_mat, tour, max_swaps):
    n_nodes = len(tour)
    improved = True
    swap_count = 0
    while improved and swap_count < max_swaps:
        improved = False
        for i in range(1, n_nodes - 2):
            for j in range(i + 1, n_nodes):
                if j - i == 1:
                    continue
                d_old = dist_mat[tour[i - 1], tour[i]] + dist_mat[tour[j - 1], tour[j]]
                d_new = dist_mat[tour[i - 1], tour[j - 1]] + dist_mat[tour[i], tour[j]]
                if d_new < d_old:
                    left = i
                    right = j - 1
                    while left < right:
                        temp = tour[left]
                        tour[left] = tour[right]
                        tour[right] = temp
                        left += 1
                        right -= 1
                    improved = True
                    swap_count += 1
                    break
            if improved:
                break
    return tour


class EliteACOCore:
    def __init__(
        self,
        n_ants=30,
        beta=1.0,
        rho=0.1,
        use_ls=False,
        elite_ratio=0.1,
        use_islands=True,
        use_confidence_scaling=False,
        confidence_strength=0.75,
        random_start=True,
    ):
        self.n_ants = n_ants
        self.beta = beta
        self.rho = rho
        self.use_ls = use_ls
        self.elite_count = max(1, int(n_ants * elite_ratio))
        self.use_islands = use_islands
        self.use_confidence_scaling = use_confidence_scaling
        self.confidence_strength = confidence_strength
        self.random_start = random_start

    def batched_two_opt(self, dist_mat, tours, max_swaps=50):
        batch_size, n_elite, _ = tours.shape
        device = tours.device
        dist_mat_np = dist_mat.detach().cpu().numpy().astype(np.float32)
        tours_np = tours.detach().cpu().numpy().astype(np.int32)
        optimized_tours_np = np.empty_like(tours_np)

        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = []
            for b in range(batch_size):
                for a in range(n_elite):
                    future = executor.submit(
                        _numba_two_opt_single_ant,
                        dist_mat_np[b],
                        tours_np[b, a].copy(),
                        max_swaps,
                    )
                    futures.append((b, a, future))
            for b, a, future in futures:
                optimized_tours_np[b, a] = future.result()
        return torch.tensor(optimized_tours_np, dtype=torch.long, device=device)

    def calculate_lengths(self, dist_mat, tours):
        batch_size, n_ants, n_nodes = tours.shape
        batch_idx = torch.arange(batch_size, device=dist_mat.device).view(-1, 1, 1)
        batch_idx = batch_idx.expand(batch_size, n_ants, n_nodes)
        next_nodes = torch.roll(tours, shifts=-1, dims=2)
        return dist_mat[batch_idx, tours, next_nodes].sum(dim=2)

    def sample_paths_for_rl(self, eta):
        batch_size, n_nodes, _ = eta.shape
        device = eta.device
        tours, log_probs = [], []
        if self.random_start:
            curr_node = torch.randint(0, n_nodes, (batch_size, self.n_ants), device=device)
        else:
            curr_node = torch.zeros(batch_size, self.n_ants, dtype=torch.long, device=device)
        tours.append(curr_node)
        visited = torch.zeros(batch_size, self.n_ants, n_nodes, device=device)
        visited.scatter_(2, curr_node.unsqueeze(-1), 1)

        for _ in range(n_nodes - 1):
            batch_idx = torch.arange(batch_size, device=device).view(-1, 1).expand(-1, self.n_ants)
            logit = eta[batch_idx, curr_node]
            logit = logit.masked_fill(visited.bool(), -1e10)

            dist = Categorical(logits=logit)
            next_node = dist.sample()
            log_probs.append(dist.log_prob(next_node))

            tours.append(next_node)
            visited.scatter_(2, next_node.unsqueeze(-1), 1)
            curr_node = next_node

        return torch.stack(tours, dim=2), torch.stack(log_probs, dim=2).sum(dim=2)

    def _make_ant_profiles(self, device):
        if not self.use_islands:
            alphas = torch.ones(self.n_ants, device=device)
            betas = torch.ones(self.n_ants, device=device) * self.beta
            return alphas.view(1, -1, 1), betas.view(1, -1, 1)

        counts = [self.n_ants // 3] * 3
        for i in range(self.n_ants % 3):
            counts[i] += 1

        # Pheromone island, GNN-prior island, and balanced island.
        alpha_vals = torch.tensor([2.0, 0.5, 1.0], device=device)
        beta_vals = torch.tensor([0.5, 2.0, 1.0], device=device) * self.beta
        repeats = torch.tensor(counts, device=device)
        alphas = torch.repeat_interleave(alpha_vals, repeats)
        betas = torch.repeat_interleave(beta_vals, repeats)
        return alphas.view(1, -1, 1), betas.view(1, -1, 1)

    def _row_confidence(self, eta):
        valid = eta > -1e3
        masked_eta = eta.masked_fill(~valid, -1e20)
        probs = torch.softmax(masked_eta, dim=-1).masked_fill(~valid, 0.0)
        entropy = -(probs * torch.log(probs + 1e-12)).sum(dim=-1)
        degree = valid.sum(dim=-1).clamp_min(2).float()
        confidence = 1.0 - entropy / torch.log(degree)
        return confidence.clamp(0.0, 1.0)

    @torch.no_grad()
    def run(self, eta, dist_mat, n_iterations=20):
        batch_size, n_nodes, _ = eta.shape
        device = eta.device

        pheromone = torch.ones(batch_size, n_nodes, n_nodes, device=device)
        global_best_len = torch.full((batch_size,), float("inf"), device=device)
        alphas, base_betas = self._make_ant_profiles(device)
        row_confidence = self._row_confidence(eta) if self.use_confidence_scaling else None

        for _ in range(n_iterations):
            tours = []
            if self.random_start:
                curr_node = torch.randint(0, n_nodes, (batch_size, self.n_ants), device=device)
            else:
                curr_node = torch.zeros(batch_size, self.n_ants, dtype=torch.long, device=device)
            tours.append(curr_node)
            visited = torch.zeros(batch_size, self.n_ants, n_nodes, device=device)
            visited.scatter_(2, curr_node.unsqueeze(-1), 1)

            log_tau = torch.log(pheromone + 1e-10)

            for _ in range(n_nodes - 1):
                batch_idx = torch.arange(batch_size, device=device).view(-1, 1).expand(-1, self.n_ants)
                betas = base_betas
                if row_confidence is not None:
                    conf = row_confidence[batch_idx, curr_node].unsqueeze(-1)
                    scale = 1.0 + self.confidence_strength * (2.0 * conf - 1.0)
                    betas = base_betas * scale.clamp(0.25, 2.5)

                log_p = alphas * log_tau[batch_idx, curr_node] + betas * eta[batch_idx, curr_node]
                log_p = log_p.masked_fill(visited.bool(), -1e20)

                max_log_p = torch.max(log_p, dim=-1, keepdim=True)[0]
                probs = torch.exp(log_p - max_log_p) + 1e-10

                next_node = torch.multinomial(probs.view(-1, n_nodes), 1).view(batch_size, self.n_ants)
                tours.append(next_node)
                visited.scatter_(2, next_node.unsqueeze(-1), 1)
                curr_node = next_node

            tours = torch.stack(tours, dim=2)
            lengths = self.calculate_lengths(dist_mat, tours)

            val, idx = torch.topk(lengths, k=self.elite_count, largest=False, dim=1)
            elite_tours = torch.stack([tours[b, idx[b]] for b in range(batch_size)])

            if self.use_ls:
                optimized_elite = self.batched_two_opt(dist_mat, elite_tours, max_swaps=50)
                opt_lengths = self.calculate_lengths(dist_mat, optimized_elite)
                current_min, best_elite_idx = opt_lengths.min(dim=1)
                best_tours = optimized_elite[torch.arange(batch_size, device=device), best_elite_idx]
            else:
                current_min = val[:, 0]
                best_tours = elite_tours[:, 0]

            mask = current_min < global_best_len
            global_best_len[mask] = current_min[mask]

            pheromone = (1.0 - self.rho) * pheromone
            for b in range(batch_size):
                best_tour = best_tours[b]
                deposit_val = 1.0 / current_min[b]
                pheromone[b, best_tour[:-1], best_tour[1:]] += deposit_val
                pheromone[b, best_tour[1:], best_tour[:-1]] += deposit_val
                pheromone[b, best_tour[-1], best_tour[0]] += deposit_val
                pheromone[b, best_tour[0], best_tour[-1]] += deposit_val

        return global_best_len
