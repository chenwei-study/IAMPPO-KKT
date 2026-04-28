import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from torch.optim.lr_scheduler import LinearLR

# OpenMP Conflict Resolution
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

from one_shot_env import OneShotDTEnv

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# Academic Plotting Configuration
# ==========================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'font.size': 14,
    'axes.labelsize': 15,
    'axes.titlesize': 16,
    'legend.fontsize': 14,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'lines.linewidth': 2.5,
    'axes.grid': True,
    'grid.alpha': 0.4,
    'grid.linestyle': '--',
    'xtick.direction': 'in',
    'ytick.direction': 'in'
})


class RolloutBuffer:
    def __init__(self):
        self.actions, self.logprobs, self.rewards = [], [], []
        self.states = {"task_nodes": [], "server_nodes": [], "edges": [], "mask": []}

    def clear(self):
        del self.actions[:], self.logprobs[:], self.rewards[:]
        for key in self.states:
            self.states[key].clear()


# =========================================================
# Model 1: Proposed Network with Invalid Action Masking
# =========================================================
class ActorCriticMLP_Masked(nn.Module):
    def __init__(self, M, N, action_dim, hidden_dim=256):
        super(ActorCriticMLP_Masked, self).__init__()
        self.obs_dim = M * 4 + N * 3 + M * N * 1
        self.feature_extractor = nn.Sequential(
            nn.Linear(self.obs_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU()
        )
        self.actor = nn.Sequential(nn.Linear(hidden_dim, action_dim))
        self.critic = nn.Sequential(nn.Linear(hidden_dim, 1))
        self.action_log_std = nn.Parameter(torch.zeros(1, action_dim))
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
            nn.init.constant_(m.bias, 0.0)
        if m == self.actor[-1]:
            nn.init.orthogonal_(m.weight, gain=0.01)

    def forward_network(self, obs_dict):
        batch_size = obs_dict["task_nodes"].size(0)
        flat_obs = torch.cat([
            obs_dict["task_nodes"].view(batch_size, -1),
            obs_dict["server_nodes"].view(batch_size, -1),
            obs_dict["edges"].view(batch_size, -1)
        ], dim=-1)
        features = self.feature_extractor(flat_obs)
        return self.actor(features), self.critic(features)

    def act(self, obs_dict, deterministic=False):
        raw_W, state_val = self.forward_network(obs_dict)
        masked_W = raw_W + obs_dict["mask"]  # Apply Mask

        if deterministic:
            return masked_W.detach(), None, None

        action_std = self.action_log_std.exp().expand_as(masked_W)
        dist = Normal(masked_W, action_std)
        action = dist.sample()
        return action.detach(), dist.log_prob(action).sum(dim=-1).detach(), state_val.detach()

    def evaluate(self, obs_dict, action):
        raw_W, state_values = self.forward_network(obs_dict)
        masked_W = raw_W + obs_dict["mask"]
        dist = Normal(masked_W, self.action_log_std.exp().expand_as(masked_W))
        return dist.log_prob(action).sum(dim=-1), state_values, dist.entropy().sum(dim=-1)


# =========================================================
# Model 2: Baseline Network (Unmasked)
# =========================================================
class ActorCriticMLP_NoMask(ActorCriticMLP_Masked):
    def act(self, obs_dict, deterministic=False):
        raw_W, state_val = self.forward_network(obs_dict)
        # Ignore mask
        if deterministic:
            return raw_W.detach(), None, None
        action_std = self.action_log_std.exp().expand_as(raw_W)
        dist = Normal(raw_W, action_std)
        action = dist.sample()
        return action.detach(), dist.log_prob(action).sum(dim=-1).detach(), state_val.detach()

    def evaluate(self, obs_dict, action):
        raw_W, state_values = self.forward_network(obs_dict)
        dist = Normal(raw_W, self.action_log_std.exp().expand_as(raw_W))
        return dist.log_prob(action).sum(dim=-1), state_values, dist.entropy().sum(dim=-1)


class GIPPOAgent:
    def __init__(self, M, N, action_dim, max_updates, use_mask=True):
        self.buffer = RolloutBuffer()

        if use_mask:
            self.policy = ActorCriticMLP_Masked(M, N, action_dim).to(device)
            self.policy_old = ActorCriticMLP_Masked(M, N, action_dim).to(device)
        else:
            self.policy = ActorCriticMLP_NoMask(M, N, action_dim).to(device)
            self.policy_old = ActorCriticMLP_NoMask(M, N, action_dim).to(device)

        self.policy_old.load_state_dict(self.policy.state_dict())

        self.optimizer = optim.Adam([
            {'params': self.policy.feature_extractor.parameters(), 'lr': 1e-4},
            {'params': self.policy.actor.parameters(), 'lr': 1e-4},
            {'params': [self.policy.action_log_std], 'lr': 1e-4},
            {'params': self.policy.critic.parameters(), 'lr': 1e-3}
        ])
        self.scheduler = LinearLR(self.optimizer, start_factor=1.0, end_factor=0.01, total_iters=max_updates)

        self.K_epochs = 10
        self.eps_clip = 0.2
        self.entropy_coef = 0.01
        self.mini_batch_size = 16

    def select_action(self, state_dict, deterministic=False):
        self.policy_old.eval()
        with torch.no_grad():
            obs_tensor = {k: torch.as_tensor(v, dtype=torch.float32, device=device).unsqueeze(0)
                          for k, v in state_dict.items()}
            action, logprob, _ = self.policy_old.act(obs_tensor, deterministic=deterministic)

        if deterministic:
            return action.cpu().numpy().flatten()

        for k in self.buffer.states:
            self.buffer.states[k].append(obs_tensor[k])
        self.buffer.actions.append(action)
        self.buffer.logprobs.append(logprob)
        return action.cpu().numpy().flatten()

    def update(self):
        self.policy.train()
        old_states = {k: torch.cat(v, dim=0).detach() for k, v in self.buffer.states.items()}
        old_actions = torch.cat(self.buffer.actions, dim=0).detach()
        old_logprobs = torch.cat(self.buffer.logprobs, dim=0).detach()
        rewards = torch.tensor(self.buffer.rewards, dtype=torch.float32, device=device)
        batch_size = old_actions.size(0)

        for _ in range(self.K_epochs):
            b_inds = np.arange(batch_size)
            np.random.shuffle(b_inds)
            for start in range(0, batch_size, self.mini_batch_size):
                end = start + self.mini_batch_size
                mb_inds = b_inds[start:end]
                mb_states = {k: v[mb_inds] for k, v in old_states.items()}

                logprobs, state_values, dist_entropy = self.policy.evaluate(mb_states, old_actions[mb_inds])
                state_values = state_values.squeeze(-1)

                advantages = rewards[mb_inds] - state_values.detach()
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-7)

                ratios = torch.exp(logprobs - old_logprobs[mb_inds])
                surr1 = ratios * advantages
                surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

                loss = -torch.min(surr1, surr2).mean() + 0.5 * nn.MSELoss()(state_values, rewards[
                    mb_inds]) - self.entropy_coef * dist_entropy.mean()

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
                self.optimizer.step()

        self.scheduler.step()
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.buffer.clear()

    def decay_entropy(self, current_episode, total_episodes):
        self.entropy_coef = max(0.005, 0.05 - (0.045 * current_episode / total_episodes))


def evaluate_multiple_cases(agent, env, num_tests=10, base_seed=2024):
    rng_state = np.random.get_state()
    latencies = []
    PENALTY_LATENCY = 800000.0

    for _ in range(num_tests):
        state, _ = env.reset()
        action = agent.select_action(state, deterministic=True)
        _, _, _, _, eval_info = env.step(action)
        if eval_info['total_latency'] != -1 and eval_info['total_latency'] != float('inf'):
            latencies.append(eval_info['total_latency'])
        else:
            latencies.append(PENALTY_LATENCY)

    np.random.set_state(rng_state)
    return sum(latencies) / len(latencies) if len(latencies) > 0 else float('inf')


def run_experiment(env, max_episodes, batch_size, eval_freq, num_tests_per_eval, use_mask=True):
    M, N = env.M, env.N
    np.random.seed(2024)
    torch.manual_seed(2024)

    env.use_heuristic_order = True
    env.fallback_penalty = 0.05

    action_dim = env.action_space.shape[0]
    total_updates = max_episodes // batch_size
    agent = GIPPOAgent(M, N, action_dim, max_updates=total_updates, use_mask=use_mask)

    history_rewards, history_latencies, history_fallbacks = [], [], []
    eval_timesteps, eval_latencies = [], []
    log_reward, log_latency, log_fallback, valid_placements = 0.0, 0.0, 0.0, 0

    mode_str = "MASKED (Proposed)" if use_mask else "UNMASKED (Baseline)"
    print(f"\n🚀 Starting Training on {device} ({mode_str})...")

    for episode in range(1, max_episodes + 1):
        state, _ = env.reset()
        action = agent.select_action(state, deterministic=False)
        _, reward, _, _, info = env.step(action)

        agent.buffer.rewards.append(reward)
        history_rewards.append(reward)
        history_fallbacks.append(info['fallback_count'])
        history_latencies.append(info['total_latency'])

        log_reward += reward
        log_fallback += info['fallback_count']
        if info['total_latency'] != -1:
            log_latency += info['total_latency']
            valid_placements += 1

        if episode % batch_size == 0:
            agent.update()

        agent.decay_entropy(episode, max_episodes)

        if episode % 100 == 0:
            avg_rew = log_reward / 100
            avg_fall = log_fallback / 100
            avg_lat = log_latency / valid_placements if valid_placements > 0 else float('inf')
            print(
                f"[{mode_str}] Ep {episode:5d} | Rew: {avg_rew:6.2f} | Lat: {avg_lat:6.1f} | Fallback: {avg_fall:4.1f}")
            log_reward, log_latency, log_fallback, valid_placements = 0.0, 0.0, 0.0, 0

        if episode % eval_freq == 0:
            avg_test_latency = evaluate_multiple_cases(agent, env, num_tests=num_tests_per_eval)
            eval_timesteps.append(episode)
            eval_latencies.append(avg_test_latency)

    return history_rewards, history_latencies, history_fallbacks, eval_timesteps, eval_latencies


def plot_and_save_comparison(res_masked, res_unmasked, window_size=500):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 11,
        "axes.linewidth": 1.2,
        "xtick.major.width": 1.2, "ytick.major.width": 1.2,
        "xtick.minor.width": 0.8, "ytick.minor.width": 0.8,
        "legend.edgecolor": "black",
    })

    rew_m, _, _, eval_steps, eval_lat_m = res_masked
    rew_u, _, _, _, eval_lat_u = res_unmasked

    fig, ax1 = plt.subplots(figsize=(8, 5.5))
    ax2 = ax1.twinx()

    c_mask, c_unmask, c_lat_m, c_lat_u = '#D55E00', '#0072B2', '#009E73', '#CC79A7'

    def get_smoothed_data(data, window):
        s = pd.Series(data)
        return s.rolling(window=window, min_periods=1).mean(), s.rolling(window=window, min_periods=1).std().fillna(0)

    rew_m_mean, rew_m_std = get_smoothed_data(rew_m, window_size)
    rew_u_mean, rew_u_std = get_smoothed_data(rew_u, window_size)
    steps = np.arange(len(rew_m))

    ax1.fill_between(steps, rew_m_mean - rew_m_std, rew_m_mean + rew_m_std, color=c_mask, alpha=0.15, edgecolor='none',
                     zorder=1)
    ax1.fill_between(steps, rew_u_mean - rew_u_std, rew_u_mean + rew_u_std, color=c_unmask, alpha=0.15,
                     edgecolor='none', zorder=1)
    ax1.plot(steps, rew_m_mean, color=c_mask, linewidth=2.0, label='Masked Reward', zorder=3)
    ax1.plot(steps, rew_u_mean, color=c_unmask, linewidth=2.0, label='Unmasked Reward', zorder=3)

    ax1.set_xlabel('Training Episodes', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Reward', fontsize=12, fontweight='bold')

    ax2.plot(eval_steps, eval_lat_m, color=c_lat_m, linewidth=1, marker='o', markersize=4, alpha=0.85,
             label='Masked Latency', zorder=4)
    ax2.plot(eval_steps, eval_lat_u, color=c_lat_u, linewidth=1, linestyle='--', marker='s', markersize=4, alpha=0.85,
             label='Unmasked Latency', zorder=4)
    ax2.set_ylabel('Evaluation Latency (ms)', fontsize=12, fontweight='bold')

    ax1.xaxis.set_minor_locator(AutoMinorLocator())
    ax1.yaxis.set_minor_locator(AutoMinorLocator())
    ax2.yaxis.set_minor_locator(AutoMinorLocator())

    ax1.tick_params(which='major', labelsize=11, direction='in', length=6)
    ax1.tick_params(which='minor', direction='in', length=3)
    ax2.tick_params(which='major', labelsize=11, direction='in', length=6)
    ax2.tick_params(which='minor', direction='in', length=3)

    ax1.set_xlim(0, len(steps))
    ax1.margins(x=0)

    y1_min, y1_max = ax1.get_ylim()
    ax1.set_ylim(y1_min, y1_max + (y1_max - y1_min) * 0.1)

    y2_min, y2_max = ax2.get_ylim()
    ax2.set_ylim(y2_min, y2_max + (y2_max - y2_min) * 0.1)

    ax1.yaxis.grid(True, linestyle='--', linewidth=0.5, alpha=0.4, zorder=0)
    ax1.set_axisbelow(True)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2,
               fontsize=10, frameon=False, handlelength=2.5, columnspacing=2.0)

    plt.savefig('Mask_Ablation_SCI.pdf', format='pdf', bbox_inches='tight')
    plt.savefig('Mask_Ablation_SCI.png', dpi=600, bbox_inches='tight')
    plt.show()


if __name__ == '__main__':
    M, N = 100, 20
    max_episodes = 20000
    batch_size = 32
    eval_freq = 100
    num_tests_per_eval = 5

    print(f"=== Action Masking Ablation Study (M={M}, N={N}, Episodes={max_episodes}) ===")

    shared_env = OneShotDTEnv(M=M, N=N)

    # Experiment 1: Masked (Proposed)
    results_masked = run_experiment(shared_env, max_episodes, batch_size, eval_freq, num_tests_per_eval, use_mask=True)

    # Experiment 2: Unmasked (Baseline)
    results_unmasked = run_experiment(shared_env, max_episodes, batch_size, eval_freq, num_tests_per_eval,
                                      use_mask=False)

    print("\n>>> Exporting Data to Excel... <<<")
    df_train = pd.DataFrame({
        'Episode': range(1, max_episodes + 1),
        'Reward_Masked': results_masked[0],
        'Reward_Unmasked': results_unmasked[0],
        'Latency_Masked': results_masked[1],
        'Latency_Unmasked': results_unmasked[1],
        'Fallback_Count_Masked': results_masked[2],
        'Fallback_Count_Unmasked': results_unmasked[2]
    })

    df_eval = pd.DataFrame({
        'Eval_Episode': results_masked[3],
        'Test_Latency_Masked': results_masked[4],
        'Test_Latency_Unmasked': results_unmasked[4]
    })

    excel_filename = 'Mask_Ablation_Results.xlsx'
    with pd.ExcelWriter(excel_filename, engine='openpyxl') as writer:
        df_train.to_excel(writer, sheet_name='Training_Data', index=False)
        df_eval.to_excel(writer, sheet_name='Evaluation_Data', index=False)
    print(f"✅ Data successfully saved to: {excel_filename}")

    print("\n>>> Generating High-Quality Plots... <<<")
    plot_and_save_comparison(results_masked, results_unmasked, window_size=500)
    print("✅ Plot saved as 'Mask_Ablation_SCI.pdf/png'!")