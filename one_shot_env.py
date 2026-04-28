import gymnasium as gym
from gymnasium import spaces
import numpy as np


class OneShotDTEnv(gym.Env):
    """
    Digital Twin Placement Environment in Cloud-Fog Automation.
    Simulates a single-step (one-shot) MDP for DT model placement.
    """

    def __init__(self, M=60, N=8):
        super().__init__()
        self.M = M  # Number of DT devices
        self.N = N  # Number of edge servers
        self.feat_req = 4
        self.feat_node = 3  # Excluded node_id for generalized feature representation

        # Action space: Priority scoring matrix of size M * N
        self.action_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.M * self.N,), dtype=np.float32)

        # Observation space: Dict representing the graph structure and mask
        self.observation_space = spaces.Dict({
            "task_nodes": spaces.Box(low=0.0, high=np.inf, shape=(self.M, self.feat_req), dtype=np.float32),
            "server_nodes": spaces.Box(low=0.0, high=np.inf, shape=(self.N, self.feat_node), dtype=np.float32),
            "edges": spaces.Box(low=0.0, high=np.inf, shape=(self.M, self.N), dtype=np.float32),
            "mask": spaces.Box(low=-np.inf, high=0.0, shape=(self.M * self.N,), dtype=np.float32)
        })
        self.fallback_penalty = 0.05

        self._initialize_static_properties()

    def _initialize_static_properties(self):
        """Initialize static physical properties of the environment."""
        while True:
            self.node_P_max = np.random.uniform(100.0, 200.0, self.N)
            self.beta = np.random.choice([1.0, 5.0, 10.0], self.M)
            self.static_R_min = np.zeros(self.M)
            for i in range(self.M):
                if self.beta[i] == 5.0:
                    self.static_R_min[i] = np.random.uniform(1.0, 10.0)
                elif self.beta[i] == 10.0:
                    self.static_R_min[i] = np.random.uniform(10.0, 20.0)
                else:
                    self.static_R_min[i] = np.random.uniform(20.0, 30.0)

            total_capacity = np.sum(self.node_P_max)
            total_demand = np.sum(self.static_R_min)
            if total_capacity >= total_demand:
                break

        self.node_type = np.random.randint(0, 3, self.N)
        self.node_sec = np.random.randint(0, 3, self.N)

        prototype_nodes = np.random.randint(0, self.N, self.M)
        self.type_req = self.node_type[prototype_nodes].copy()
        self.sec_req = self.node_sec[prototype_nodes].copy()

        # Extended physical distances for MAN/WAN topologies (1km - 10km)
        self.l_wn_p = np.random.uniform(1000, 10000, (self.M, self.N))
        self.l_wn_b = self.l_wn_p + np.random.uniform(500, 2000, (self.M, self.N))

        self.s_wn_p = np.random.uniform(0.9, 1.0, (self.M, self.N))
        s_th = 0.95
        self.l_actual = np.where(self.s_wn_p < s_th, self.l_wn_b, self.l_wn_p)

        self.omega = np.random.uniform(1.0, 2.0, self.M)
        self.h_mw = np.random.uniform(8.0, 12.0, self.M)

        self.use_heuristic_order = True
        self.env_params = {}

    def _generate_dynamic_params(self):
        """Generate dynamic parameters for the current episode."""
        noise_l = np.random.uniform(0.5, 1.5, (self.M, self.N))
        current_l_actual = self.l_actual * noise_l

        U_m = np.random.uniform(10.0, 20.0, self.M)
        alpha_m = self.omega * self.beta * U_m
        alpha_mn = np.tile(alpha_m[:, np.newaxis], (1, self.N))
        R_min = self.static_R_min.copy()

        # 1. Realistic Industrial 5G (Small Cells) Model
        B_total = 100e6  # 100MHz bandwidth per cell
        p_m = 0.2  # 23dBm (0.2W) tx power
        N_0_dBm = -104  # Noise PSD (-104 dBm/Hz)
        N_0_W = (10 ** (N_0_dBm / 10)) / 1000

        devices_per_bs = 10
        B_m = B_total / devices_per_bs
        SNR = (p_m * self.h_mw) / (B_m * N_0_W)
        u_mw_mbps = (B_m * np.log2(1 + SNR) / 1e6)
        t_wireless = self.omega * (U_m / u_mw_mbps) * 1000.0

        # 2. Wired Network Delay
        tau_ms = 0.015
        t_wired = self.omega[:, np.newaxis] * (tau_ms * U_m[:, np.newaxis] * current_l_actual)

        return {
            'U_m': U_m, 'R_min': R_min, 'alpha_mn': alpha_mn,
            't_wireless': t_wireless, 't_wired': t_wired,
            'type_req': self.type_req, 'sec_req': self.sec_req,
            'P_max': self.node_P_max,
            'type_node': self.node_type, 'sec_node': self.node_sec
        }

    def _get_obs(self):
        """Construct the normalized observation dictionary."""
        task_nodes = np.stack((
            self.env_params['type_req'] / 2.0,
            self.env_params['sec_req'] / 2.0,
            self.env_params['R_min'] / 50.0,
            self.env_params['U_m'] / 20.0
        ), axis=-1).astype(np.float32)

        server_nodes = np.stack((
            self.node_type / 2.0,
            self.node_sec / 2.0,
            self.env_params['P_max'] / 500.0
        ), axis=-1).astype(np.float32)

        edges = (self.env_params['t_wired'] / 50.0).astype(np.float32)

        return {
            "task_nodes": task_nodes,
            "server_nodes": server_nodes,
            "edges": edges,
            "mask": self._get_mask()
        }

    def _get_mask(self):
        """Generate the invalid action mask matrix."""
        type_mismatch = self.env_params['type_req'][:, None] != self.node_type[None, :]
        sec_mismatch = self.env_params['sec_req'][:, None] != self.node_sec[None, :]
        cap_mismatch = self.env_params['R_min'][:, None] > self.env_params['P_max'][None, :]

        invalid_matrix = type_mismatch | sec_mismatch | cap_mismatch
        mask = np.zeros((self.M, self.N), dtype=np.float32)
        mask[invalid_matrix] = -1e8
        return mask.flatten()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.env_params = self._generate_dynamic_params()
        return self._get_obs(), {"mask": self._get_mask()}

    def step(self, action):
        W = action.reshape((self.M, self.N))
        Y = np.zeros((self.M, self.N), dtype=int)
        P_rem = self.env_params['P_max'].copy()

        fallback_count = 0
        placement_failed = False
        type_errors, sec_errors = 0, 0

        # Check for constraint violations (primarily for unmasked baselines)
        for m in range(self.M):
            top_n = np.argmax(W[m, :])
            if W[m, top_n] > -1e7:
                if self.env_params['type_req'][m] != self.node_type[top_n]:
                    type_errors += 1
                if self.env_params['sec_req'][m] != self.node_sec[top_n]:
                    sec_errors += 1

        total_errors = type_errors + sec_errors

        if total_errors > 0:
            reward = -float(total_errors * 0.01) - 5.0
            info = {
                "total_latency": -1, "t_wireless": 0.0, "t_wired": 0.0, "t_calc": 0.0,
                "fallback_count": 0, "placement_failed": True,
                "type_errors": type_errors, "sec_errors": sec_errors
            }
            return self._get_obs(), float(reward), True, False, info

        dt_order = np.argsort(-self.env_params['R_min']) if self.use_heuristic_order else np.arange(self.M)

        # Decoding placement matrix
        for m in dt_order:
            priorities = W[m, :].copy()
            node_order = np.argsort(-priorities)
            placed = False

            for rank, n in enumerate(node_order):
                if priorities[n] < -1e7:
                    continue
                if P_rem[n] >= self.env_params['R_min'][m]:
                    Y[m, n] = 1
                    P_rem[n] -= self.env_params['R_min'][m]
                    placed = True
                    if rank > 0:
                        fallback_count += 1
                    break

            if not placed:
                placement_failed = True
                break

        if placement_failed:
            reward = -10.0
            total_latency = float('inf')
            t_wl, t_wd, t_c = 0.0, 0.0, 0.0
        else:
            total_latency, t_wl, t_wd, t_c = evaluate_total_cost(Y, self.env_params)
            alpha_scaling = 100000.0
            reward = -(total_latency / alpha_scaling) - (self.fallback_penalty * fallback_count)

        info = {
            "total_latency": total_latency if not placement_failed else -1,
            "t_wireless": t_wl,
            "t_wired": t_wd,
            "t_calc": t_c,
            "fallback_count": fallback_count,
            "placement_failed": placement_failed,
            "Y_matrix": Y
        }

        return self._get_obs(), float(reward), True, False, info


# =====================================================================
# KKT Solver & Evaluation Functions
# =====================================================================
def solve_kkt_bisection(alpha_mn_list, R_min_list, P_n, tol=1e-5, tiny=1e-9):
    """Solve the continuous resource allocation using KKT conditions."""
    if len(alpha_mn_list) == 0:
        return 0.0, []

    alpha_mn = np.array(alpha_mn_list)
    R_min = np.array(R_min_list)

    lambda_lo = tiny
    lambda_hi = np.max(alpha_mn / (R_min ** 2))

    while (lambda_hi - lambda_lo) > tol:
        lambda_mid = 0.5 * (lambda_lo + lambda_hi)
        S = np.sum(np.maximum(R_min, np.sqrt(alpha_mn / lambda_mid)))

        if S > P_n:
            lambda_lo = lambda_mid
        else:
            lambda_hi = lambda_mid

    lambda_star = lambda_hi
    P_mn_star = np.maximum(R_min, np.sqrt(alpha_mn / lambda_star))

    return lambda_star, P_mn_star.tolist()


def evaluate_total_cost(Y_matrix, env_params):
    """Evaluate total latency based on placement and resource allocation."""
    M, N = Y_matrix.shape
    total_wireless = 0.0
    total_wired = 0.0
    total_calc = 0.0

    for m in range(M):
        total_wireless += env_params['t_wireless'][m]

    for n in range(N):
        placed_m_indices = np.where(Y_matrix[:, n] == 1)[0]
        if len(placed_m_indices) == 0:
            continue

        alpha_list = [env_params['alpha_mn'][m, n] for m in placed_m_indices]
        R_min_list = [env_params['R_min'][m] for m in placed_m_indices]
        P_n = env_params['P_max'][n]

        if sum(R_min_list) > P_n:
            return float('inf'), 0.0, 0.0, 0.0

        _, P_mn_star_list = solve_kkt_bisection(alpha_list, R_min_list, P_n)

        for i, m in enumerate(placed_m_indices):
            P_mn_star = P_mn_star_list[i]
            t_wired = env_params['t_wired'][m, n]
            calc_delay = (alpha_list[i] / P_mn_star) * 1000.0

            total_wired += t_wired
            total_calc += calc_delay

    total_cost = total_wireless + total_wired + total_calc
    return total_cost, total_wireless, total_wired, total_calc