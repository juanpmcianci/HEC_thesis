#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ABM Experiment: Time-Based vs Milestone-Based Vesting
IMPROVED VERSION with fixes for learning agents:

1. Contextual Thompson Sampling (Bayesian Linear Regression)
2. Reward Shaping (dense milestone progress rewards)
3. Increased RL training + state normalization
4. Smaller action space option

@author: juanpablomadrigalcianci
"""

import numpy as np
import pandas as pd
from pathlib import Path
import random
from collections import deque

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio

pio.templates.default = "plotly_white"

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

# -----------------------
# Color Palette
# -----------------------

SCENARIO_COLORS = {
    'Time-Based': '#2E86AB',
    'Milestone-Based': '#A23B72',
}

AGENT_COLORS = {
    'Myopic': '#F18F01',
    'Forward': '#C73E1D', 
    'Thompson': '#3B1F2B',
    'RL': '#44AF69',
}

LINE_DASH = {
    'Time-Based': 'solid',
    'Milestone-Based': 'dash',
}

# -----------------------
# Utilities
# -----------------------

def set_seeds(seed: int):
    np.random.seed(seed)
    random.seed(seed)
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)


def effort_function_f(alpha, eta=1.0):
    return alpha ** eta


def effort_function_g(alpha, eta=1.0):
    return alpha ** eta


def expected_pv_path(PV0, mu_pv, sigma_pv, delta_pv, alpha_dev, months, eta_dev=1.0):
    f_alpha = effort_function_f(alpha_dev, eta_dev)
    drift = mu_pv * f_alpha - delta_pv + 0.5 * (sigma_pv ** 2)
    t = np.arange(months)
    return PV0 * np.exp(drift * t)


def calibrate_milestones(params, neutral_alpha=0.5, tranche_pcts=None):
    if tranche_pcts is None:
        tranche_pcts = [0.25, 0.25, 0.25, 0.25]
    
    PV0 = params['initial_pv']
    cliff = params['cliff_months']
    vest_m = params['vesting_months']
    sim_m = params['simulation_months']
    eta_dev = params.get('eta_dev', 1.0)
    
    cum = np.cumsum(tranche_pcts)
    months_targets = [int(round(cliff + v * vest_m)) for v in cum]
    months_targets = [min(m, sim_m - 1) for m in months_targets]
    
    path = expected_pv_path(PV0, params['mu_pv'], params['sigma_pv'], 
                           params['delta_pv'], neutral_alpha, sim_m, eta_dev)
    pv_targets = [float(path[m]) for m in months_targets]
    
    milestones = [{'pv_target': pv, 'unlock_pct': float(tr)} 
                  for pv, tr in zip(pv_targets, tranche_pcts)]
    return milestones, months_targets


# -----------------------
# Environment
# -----------------------

class ProjectEnvironment:
    def __init__(self, params):
        self.params = params
        self.reset()
    
    def reset(self):
        self.project_value = self.params['initial_pv']
        self.market_hype = self.params['initial_mh']
        self._update_base_price()
        return np.array([self.project_value, self.market_hype, self.token_price])
    
    def _update_base_price(self):
        theta_0 = self.params.get('theta_0', 0.0)
        theta_pv = self.params.get('theta_pv', 1.0)
        theta_mh = self.params.get('theta_mh', 0.5)
        X_t = (theta_0 + 
               theta_pv * np.log(max(1e-10, self.project_value)) + 
               theta_mh * np.log(1 + self.market_hype))
        self.token_price = np.exp(X_t)
    
    def _jump_multiplier(self):
        if np.random.rand() < self.params['jump_lambda']:
            Y_t = np.random.normal(self.params['jump_mu'], self.params['jump_sigma'])
            return np.exp(Y_t)
        return 1.0
    
    def update_project_value(self, alpha_dev):
        eta_dev = self.params.get('eta_dev', 1.0)
        f_alpha = effort_function_f(alpha_dev, eta_dev)
        drift = (self.params['mu_pv'] * f_alpha - self.params['delta_pv'])
        diffusion = self.params['sigma_pv'] * np.random.normal(0, 1)
        self.project_value *= np.exp(drift + diffusion)
        self.project_value = max(1e-10, self.project_value)
    
    def update_market_hype(self, alpha_hype):
        kappa = self.params['kappa_mh']
        theta = self.params.get('theta_mh_baseline', 0.0)
        mu_mh = self.params['mu_mh']
        sigma_mh = self.params['sigma_mh']
        eta_hype = self.params.get('eta_hype', 1.0)
        g_alpha = effort_function_g(alpha_hype, eta_hype)
        self.market_hype = ((1 - kappa) * self.market_hype + 
                           kappa * theta + mu_mh * g_alpha + 
                           sigma_mh * np.random.normal(0, 1))
        self.market_hype = max(0.0, self.market_hype)
    
    def update_token_price(self, tokens_sold):
        theta_0 = self.params.get('theta_0', 0.0)
        theta_pv = self.params.get('theta_pv', 1.0)
        theta_mh = self.params.get('theta_mh', 0.5)
        phi_perm = self.params.get('phi_perm', 0.0)
        phi_tmp = self.params.get('phi_tmp', 0.05)
        xi = self.params.get('impact_exponent', 0.5)
        sigma_p = self.params.get('sigma_p', 0.0)
        
        adv = max(1.0, float(self.params['adv_tokens']))
        q = max(0.0, float(tokens_sold) / adv)
        
        X_t = (theta_0 + 
               theta_pv * np.log(max(1e-10, self.project_value)) + 
               theta_mh * np.log(1 + self.market_hype) -
               phi_perm * (q ** xi) +
               sigma_p * np.random.normal(0, 1))
        
        J_t = self._jump_multiplier()
        P_pre = np.exp(X_t) * J_t
        tmp_impact = max(0.0, 1.0 - phi_tmp * (q ** xi))
        P_exec = max(0.01, P_pre * tmp_impact)
        self.token_price = P_exec
        return P_exec
    
    def step(self, agent_action, tokens_sold):
        alpha_dev, _ = agent_action
        alpha_hype = 1.0 - alpha_dev
        self.update_project_value(alpha_dev)
        self.update_market_hype(alpha_hype)
        exec_price = self.update_token_price(tokens_sold)
        return np.array([self.project_value, self.market_hype, self.token_price]), exec_price


# -----------------------
# Base Agent
# -----------------------

class BaseAgent:
    def __init__(self, params):
        self.params = params
        # Reduced action space: 4x4 = 16 actions instead of 6x6 = 36
        self.alphas = np.array([0.0, 0.33, 0.67, 1.0])
        self.sigmas = np.array([0.0, 0.33, 0.67, 1.0])
        self.action_space = [(a, s) for a in self.alphas for s in self.sigmas]
        self.action_dim = len(self.action_space)
        self.reset()
    
    def reset(self):
        self.tokens_locked = self.params['total_founder_tokens']
        self.tokens_held = 0.0
        self.cash_balance = 0.0
        self.intrinsic_motivation = self.params['initial_motivation']
    
    def update_portfolio(self, unlocked, sold, exec_price, alpha_dev, alpha_hype):
        r_f = self.params.get('risk_free_rate', 0.0)
        b_0 = self.params.get('base_cost', 0.0)
        c_dev = self.params.get('cost_dev', 0.0)
        c_hype = self.params.get('cost_hype', 0.0)
        
        self.tokens_locked -= unlocked
        self.tokens_held += unlocked - sold
        operational_cost = b_0 + c_dev * alpha_dev + c_hype * alpha_hype
        self.cash_balance = ((1 + r_f) * self.cash_balance + 
                            sold * exec_price - operational_cost)
    
    def update_intrinsic_motivation(self, alpha_dev, alpha_hype, milestone_hit):
        rho_I = self.params.get('motivation_decay', 0.95)
        eta_ms = self.params.get('motivation_milestone_boost', 20.0)
        psi = self.params.get('motivation_burnout_rate', 0.5)
        rho_h = self.params.get('motivation_hype_weight', 0.5)
        I_max = self.params.get('max_motivation', 100.0)
        
        milestone_reward = eta_ms if milestone_hit else 0.0
        burnout = psi * (alpha_dev + rho_h * alpha_hype)
        self.intrinsic_motivation = (rho_I * self.intrinsic_motivation + 
                                     milestone_reward - burnout)
        self.intrinsic_motivation = np.clip(self.intrinsic_motivation, 0, I_max)
    
    def get_utility(self, price, alpha_dev, alpha_hype, delta=1.0):
        w_1 = self.params.get('w_financial', 0.8)
        w_2 = self.params.get('w_intrinsic', 0.2)
        chi = self.params.get('effort_cost_convexity', 0.1)
        lambda_hype = self.params.get('effort_cost_hype_weight', 1.0)
        
        cash_utility = np.log(1 + max(0, self.cash_balance))
        token_wealth_utility = delta * np.log(1 + self.tokens_held * price)
        financial_utility = w_1 * (cash_utility + token_wealth_utility)
        intrinsic_utility = w_2 * self.intrinsic_motivation
        effort_cost = (chi / 2) * (alpha_dev**2 + lambda_hype * alpha_hype**2)
        
        return financial_utility + intrinsic_utility - effort_cost


# -----------------------
# Myopic Agent
# -----------------------

class MyopicHeuristicAgent(BaseAgent):
    def choose_action(self, env_state, scenario_type, milestone_tracker):
        best_utility = -np.inf
        best_action_idx = 0
        pv_now, mh_now, price_now = env_state
        
        for i, (alpha_dev, sigma_sell) in enumerate(self.action_space):
            alpha_hype = 1.0 - alpha_dev
            tokens_to_sell = sigma_sell * self.tokens_held
            temp_cash = self.cash_balance + tokens_to_sell * price_now
            
            # Myopic: δ = 0, only values immediate cash
            utility = (self.params.get('w_financial', 0.8) * 
                      np.log(1 + max(0, temp_cash)) +
                      self.params.get('w_intrinsic', 0.2) * self.intrinsic_motivation -
                      (self.params.get('effort_cost_convexity', 0.1) / 2) * 
                      (alpha_dev**2 + alpha_hype**2))
            
            if utility > best_utility:
                best_utility = utility
                best_action_idx = i
        
        return best_action_idx


# -----------------------
# Forward-Looking Agent
# -----------------------

class ForwardLookingHeuristicAgent(BaseAgent):
    def choose_action(self, env_state, scenario_type, milestone_tracker):
        best_utility = -np.inf
        best_action_idx = 0
        pv_now, mh_now, price_now = env_state
        delta = self.params.get('discount_factor', 0.95)
        
        for i, (alpha_dev, sigma_sell) in enumerate(self.action_space):
            alpha_hype = 1.0 - alpha_dev
            
            eta_dev = self.params.get('eta_dev', 1.0)
            f_alpha = effort_function_f(alpha_dev, eta_dev)
            expected_pv = pv_now * np.exp(self.params['mu_pv'] * f_alpha - 
                                          self.params['delta_pv'])
            
            theta_pv = self.params.get('theta_pv', 1.0)
            theta_mh = self.params.get('theta_mh', 0.5)
            expected_log_price = (theta_pv * np.log(max(1e-10, expected_pv)) + 
                                 theta_mh * np.log(1 + mh_now))
            expected_price = np.exp(expected_log_price)
            
            tokens_to_sell = sigma_sell * self.tokens_held
            temp_cash = self.cash_balance + tokens_to_sell * price_now
            temp_held = self.tokens_held - tokens_to_sell
            
            utility = self.params.get('w_financial', 0.8) * (
                np.log(1 + max(0, temp_cash)) + 
                delta * np.log(1 + temp_held * expected_price)
            )
            utility += self.params.get('w_intrinsic', 0.2) * self.intrinsic_motivation
            utility -= (self.params.get('effort_cost_convexity', 0.1) / 2) * (
                alpha_dev**2 + alpha_hype**2
            )
            
            # Option value of milestones under MBV
            if scenario_type == 'Milestone-Based':
                milestones = self.params.get('milestones', [])
                if milestone_tracker < len(milestones) and alpha_dev > 0:
                    next_m = milestones[milestone_tracker]
                    if next_m['pv_target'] > pv_now:
                        growth_rate = np.exp(self.params['mu_pv'] * f_alpha - 
                                            self.params['delta_pv'])
                        if growth_rate > 1.0:
                            steps = max(1.0, np.log(next_m['pv_target'] / pv_now) / 
                                        np.log(growth_rate))
                            tranche_tokens = (next_m['unlock_pct'] * 
                                            self.params['total_founder_tokens'])
                            tranche_price = np.exp(
                                theta_pv * np.log(next_m['pv_target']) + 
                                theta_mh * np.log(1 + mh_now)
                            )
                            tranche_value = tranche_tokens * tranche_price
                            utility += np.log(1 + tranche_value * (delta ** steps))
            
            if utility > best_utility:
                best_utility = utility
                best_action_idx = i
        
        return best_action_idx


# -----------------------
# IMPROVED: Contextual Thompson Sampling Agent
# -----------------------

class ContextualThompsonSamplingAgent(BaseAgent):
    """
    Contextual Thompson Sampling using Bayesian Linear Regression.
    
    Instead of learning one mean reward per action (non-contextual),
    we learn: reward ~ N(θ_a^T φ(s), σ²) for each action a.
    
    Features φ(s) capture relevant state information:
    - Normalized PV (log-scaled)
    - Distance to next milestone (for MBV)
    - Tokens held ratio
    - Time remaining ratio
    - Current motivation
    """
    
    def __init__(self, params):
        # Set attributes BEFORE calling super().__init__() since it calls reset()
        self.feature_dim = 8  # Increased for better milestone features
        self.prior_variance = 1.0
        self.noise_variance = 0.5  # Reduced noise variance for faster learning
        self.posteriors = None  # Will be initialized in reset_beliefs
        super().__init__(params)
        self.reset_beliefs()
        
        # For reward shaping
        self.prev_pv = None
        self.prev_milestone_tracker = 0
    
    def reset_beliefs(self):
        """Initialize Bayesian linear regression parameters for each action."""
        # For each action: posterior is N(μ_a, Σ_a)
        # Prior: θ_a ~ N(0, prior_variance * I)
        self.posteriors = []
        for _ in range(self.action_dim):
            self.posteriors.append({
                'mu': np.zeros(self.feature_dim),
                'Sigma': self.prior_variance * np.eye(self.feature_dim),
                'Sigma_inv': (1.0 / self.prior_variance) * np.eye(self.feature_dim)
            })
    
    def reset(self, reset_beliefs=True):
        super().reset()
        if reset_beliefs and self.posteriors is not None:
            self.reset_beliefs()
        # Reset reward shaping variables
        self.prev_pv = None
        self.prev_milestone_tracker = 0
    
    def _get_features(self, env_state, scenario_type, milestone_tracker):
        """Extract contextual features from state."""
        pv, mh, price = env_state
        
        # Normalized log PV
        pv_norm = np.log(max(1, pv)) / 10.0  # Roughly normalize to [-1, 1]
        
        # Distance to next milestone (normalized) - IMPROVED
        milestone_progress = 0.0
        milestone_gap = 0.0  # How far to next milestone (log scale)
        if scenario_type == 'Milestone-Based':
            milestones = self.params.get('milestones', [])
            if milestone_tracker < len(milestones):
                target = milestones[milestone_tracker]['pv_target']
                milestone_progress = min(1.0, pv / target)
                # Log gap to target (negative when close, positive when far)
                milestone_gap = np.log(max(0.1, target / max(1, pv)))
        
        # Tokens held ratio
        total_tokens = self.params['total_founder_tokens']
        held_ratio = self.tokens_held / total_tokens if total_tokens > 0 else 0
        locked_ratio = self.tokens_locked / total_tokens if total_tokens > 0 else 0
        
        # Cash normalized
        cash_norm = np.log(1 + max(0, self.cash_balance)) / 20.0
        
        # Motivation normalized
        motivation_norm = self.intrinsic_motivation / self.params.get('max_motivation', 100)
        
        # Bias term
        bias = 1.0
        
        return np.array([bias, pv_norm, milestone_progress, milestone_gap, 
                        held_ratio, locked_ratio, cash_norm, motivation_norm])
    
    def choose_action(self, env_state, scenario_type, milestone_tracker):
        """Thompson sampling: sample θ from posterior, pick action with highest expected reward."""
        features = self._get_features(env_state, scenario_type, milestone_tracker)
        
        sampled_rewards = []
        for a in range(self.action_dim):
            post = self.posteriors[a]
            # Sample θ_a ~ N(μ_a, Σ_a)
            try:
                theta_sample = np.random.multivariate_normal(post['mu'], post['Sigma'])
            except np.linalg.LinAlgError:
                # Fallback if covariance is singular
                theta_sample = post['mu'] + np.random.randn(self.feature_dim) * 0.1
            
            # Expected reward: θ_a^T φ(s)
            expected_reward = np.dot(theta_sample, features)
            sampled_rewards.append(expected_reward)
        
        return int(np.argmax(sampled_rewards))
    
    def learn(self, env_state, scenario_type, milestone_tracker, action_idx, reward):
        """Bayesian update for the chosen action."""
        features = self._get_features(env_state, scenario_type, milestone_tracker)
        
        post = self.posteriors[action_idx]
        
        # Bayesian linear regression update:
        # Σ_new^{-1} = Σ_old^{-1} + (1/σ²) φ φ^T
        # μ_new = Σ_new (Σ_old^{-1} μ_old + (1/σ²) φ r)
        
        phi = features.reshape(-1, 1)  # Column vector
        
        # Update precision matrix
        post['Sigma_inv'] = post['Sigma_inv'] + (1.0 / self.noise_variance) * np.outer(features, features)
        
        # Update covariance (inverse of precision)
        try:
            post['Sigma'] = np.linalg.inv(post['Sigma_inv'])
        except np.linalg.LinAlgError:
            post['Sigma'] = np.eye(self.feature_dim) * self.prior_variance
        
        # Update mean
        post['mu'] = post['Sigma'] @ (post['Sigma_inv'] @ post['mu'] + 
                                       (1.0 / self.noise_variance) * features * reward)
    
    def compute_shaped_reward(self, base_reward, pv_now, pv_prev, milestone_tracker, 
                              prev_milestone_tracker, scenario_type):
        """
        Add reward shaping for milestone progress (same as RL agent).
        """
        shaped_reward = base_reward
        
        if scenario_type == 'Milestone-Based':
            milestones = self.params.get('milestones', [])
            gamma = 0.99
            
            # Big bonus for hitting milestone
            if milestone_tracker > prev_milestone_tracker:
                shaped_reward += 10.0  # Significant bonus
            
            # Progress shaping toward next milestone
            if milestone_tracker < len(milestones):
                target = milestones[milestone_tracker]['pv_target']
                
                # Current potential
                progress_now = min(1.0, pv_now / target)
                
                # Previous potential (for the same milestone)
                if prev_milestone_tracker == milestone_tracker and pv_prev is not None:
                    progress_prev = min(1.0, pv_prev / target)
                    # Potential-based shaping - reward for progress
                    shaped_reward += 2.0 * (gamma * progress_now - progress_prev)
        
        return shaped_reward


# -----------------------
# IMPROVED: DQN with State Normalization and Reward Shaping
# -----------------------

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=int(capacity))
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        return random.sample(self.buffer, int(batch_size))
    
    def __len__(self):
        return len(self.buffer)


if TORCH_AVAILABLE:
    class DQN(nn.Module):
        def __init__(self, state_dim, action_dim):
            super(DQN, self).__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, action_dim)
            )
        
        def forward(self, x):
            return self.net(x)


class ImprovedRLFounderAgent(BaseAgent):
    """
    Improved DQN agent with:
    1. State normalization
    2. Reward shaping for milestone progress
    3. Better hyperparameters
    """
    
    def __init__(self, params):
        super().__init__(params)
        self.state_dim = 8  # Normalized features
        
        if TORCH_AVAILABLE:
            self.policy_net = DQN(self.state_dim, self.action_dim)
            self.target_net = DQN(self.state_dim, self.action_dim)
            self.target_net.load_state_dict(self.policy_net.state_dict())
            self.target_net.eval()
            
            self.optimizer = optim.Adam(
                self.policy_net.parameters(), 
                lr=params.get('rl_learning_rate', 3e-4)
            )
            self.buffer = ReplayBuffer(params.get('rl_buffer_size', 100_000))
        
        # For reward shaping
        self.prev_pv = None
        self.prev_milestone_tracker = 0
    
    def _normalize_state(self, env_state, milestone_tracker):
        """Normalize state for neural network input."""
        pv, mh, price = env_state
        
        # Log-normalize PV
        pv_norm = np.log(max(1, pv)) / 10.0
        
        # Normalize MH
        mh_norm = mh / 100.0
        
        # Log-normalize price
        price_norm = np.log(max(0.01, price)) / 10.0
        
        # Token ratios
        total = self.params['total_founder_tokens']
        locked_ratio = self.tokens_locked / total
        held_ratio = self.tokens_held / total
        
        # Cash normalized
        cash_norm = np.tanh(self.cash_balance / 1e7)  # Soft normalization
        
        # Motivation normalized
        motivation_norm = self.intrinsic_motivation / self.params.get('max_motivation', 100)
        
        # Milestone progress
        milestone_progress = milestone_tracker / 4.0  # 4 milestones
        
        return np.array([pv_norm, mh_norm, price_norm, locked_ratio, 
                        held_ratio, cash_norm, motivation_norm, milestone_progress])
    
    def _get_full_state(self, env_state, milestone_tracker):
        return self._normalize_state(env_state, milestone_tracker)
    
    def choose_action(self, state, epsilon):
        if not TORCH_AVAILABLE:
            return random.randrange(self.action_dim)
        
        if random.random() > epsilon:
            with torch.no_grad():
                q_values = self.policy_net(torch.FloatTensor(state).unsqueeze(0))
                return q_values.max(1)[1].item()
        else:
            return random.randrange(self.action_dim)
    
    def compute_shaped_reward(self, base_reward, pv_now, pv_prev, milestone_tracker, 
                              prev_milestone_tracker, scenario_type):
        """
        Add reward shaping for milestone progress (potential-based).
        
        Φ(s) = progress toward next milestone
        Shaped reward = R + γΦ(s') - Φ(s)
        """
        shaped_reward = base_reward
        
        if scenario_type == 'Milestone-Based':
            milestones = self.params.get('milestones', [])
            gamma = self.params.get('rl_gamma', 0.99)
            
            # Bonus for hitting milestone
            if milestone_tracker > prev_milestone_tracker:
                shaped_reward += 5.0  # Significant bonus
            
            # Progress shaping
            if milestone_tracker < len(milestones):
                target = milestones[milestone_tracker]['pv_target']
                
                # Current potential
                progress_now = min(1.0, pv_now / target)
                
                # Previous potential (for the same milestone)
                if prev_milestone_tracker == milestone_tracker and pv_prev is not None:
                    progress_prev = min(1.0, pv_prev / target)
                    # Potential-based shaping
                    shaped_reward += gamma * progress_now - progress_prev
        
        return shaped_reward
    
    def learn(self, state, action, reward, next_state, done):
        if not TORCH_AVAILABLE:
            return
        
        self.buffer.push(state, action, reward, next_state, float(done))
        
        batch_size = self.params.get('rl_batch_size', 64)
        if len(self.buffer) < batch_size:
            return
        
        batch = self.buffer.sample(batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones)
        
        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1))
        
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0]
        
        gamma = self.params.get('rl_gamma', 0.99)
        expected_q = rewards + (1 - dones) * gamma * next_q_values
        
        loss = nn.SmoothL1Loss()(q_values.squeeze(), expected_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        
        for param in self.policy_net.parameters():
            if param.grad is not None:
                param.grad.data.clamp_(-1.0, 1.0)
        
        self.optimizer.step()


# -----------------------
# Simulation
# -----------------------

class Simulation:
    def __init__(self, scenario_type, agent_class, params, agent_policy=None):
        self.scenario_type = scenario_type
        self.agent_class = agent_class
        self.params = params
        self.env = ProjectEnvironment(params)
        
        if agent_policy is not None:
            self.agent = agent_policy
        else:
            self.agent = agent_class(params)
        
        self.milestone_tracker = 0
    
    def _calculate_vesting(self, t):
        if self.scenario_type == 'Time-Based':
            cliff = self.params['cliff_months']
            vest_duration = self.params['vesting_months']
            
            if t < cliff:
                return 0.0, False
            
            unlock = self.params['total_founder_tokens'] / vest_duration
            return min(unlock, self.agent.tokens_locked), False
        else:
            milestones = self.params.get('milestones', [])
            
            if self.milestone_tracker < len(milestones):
                current_milestone = milestones[self.milestone_tracker]
                if self.env.project_value >= current_milestone['pv_target']:
                    unlock = (current_milestone['unlock_pct'] * 
                             self.params['total_founder_tokens'])
                    self.milestone_tracker += 1
                    return min(unlock, self.agent.tokens_locked), True
            
            return 0.0, False
    
    def run_episode(self, epsilon=0.1, evaluate=False, seed=None, record_series=False):
        if seed is not None:
            set_seeds(int(seed))
        
        # Reset agent
        if isinstance(self.agent, ContextualThompsonSamplingAgent) and evaluate:
            self.agent.reset(reset_beliefs=False)
        else:
            self.agent.reset()
        
        self.env.reset()
        self.milestone_tracker = 0
        
        # For reward shaping (both RL and Thompson)
        if isinstance(self.agent, (ImprovedRLFounderAgent, ContextualThompsonSamplingAgent)):
            self.agent.prev_pv = self.env.project_value
            self.agent.prev_milestone_tracker = 0
        
        T = self.params['simulation_months']
        series = []
        
        for t in range(T):
            env_state = np.array([
                self.env.project_value, 
                self.env.market_hype, 
                self.env.token_price
            ])
            
            prev_pv = self.env.project_value
            prev_milestone = self.milestone_tracker
            
            # Choose action
            if isinstance(self.agent, ImprovedRLFounderAgent):
                full_state = self.agent._get_full_state(env_state, self.milestone_tracker)
                action_idx = self.agent.choose_action(
                    full_state, epsilon=0.0 if evaluate else epsilon
                )
            elif isinstance(self.agent, ContextualThompsonSamplingAgent):
                action_idx = self.agent.choose_action(
                    env_state, self.scenario_type, self.milestone_tracker
                )
            else:
                action_idx = self.agent.choose_action(
                    env_state, self.scenario_type, self.milestone_tracker
                )
            
            alpha_dev, sigma_sell = self.agent.action_space[action_idx]
            alpha_hype = 1.0 - alpha_dev
            
            # Vesting
            unlocked, milestone_hit = self._calculate_vesting(t)
            available_tokens = self.agent.tokens_held + unlocked
            tokens_to_sell = sigma_sell * available_tokens
            
            # Store state for contextual Thompson learning
            env_state_for_learning = env_state.copy()
            milestone_for_learning = self.milestone_tracker
            
            prev_utility = self.agent.get_utility(self.env.token_price, alpha_dev, alpha_hype)
            
            # Environment step
            next_env_state, exec_price = self.env.step((alpha_dev, sigma_sell), tokens_to_sell)
            
            # Update agent
            self.agent.update_portfolio(unlocked, tokens_to_sell, exec_price, alpha_dev, alpha_hype)
            self.agent.update_intrinsic_motivation(alpha_dev, alpha_hype, milestone_hit)
            
            # Compute reward
            base_reward = self.agent.get_utility(self.env.token_price, alpha_dev, alpha_hype) - prev_utility
            
            # Apply reward shaping for learning agents (RL and Thompson)
            if isinstance(self.agent, ImprovedRLFounderAgent):
                reward = self.agent.compute_shaped_reward(
                    base_reward, self.env.project_value, prev_pv,
                    self.milestone_tracker, prev_milestone, self.scenario_type
                )
                self.agent.prev_pv = self.env.project_value
                self.agent.prev_milestone_tracker = self.milestone_tracker
            elif isinstance(self.agent, ContextualThompsonSamplingAgent):
                reward = self.agent.compute_shaped_reward(
                    base_reward, self.env.project_value, prev_pv,
                    self.milestone_tracker, prev_milestone, self.scenario_type
                )
                self.agent.prev_pv = self.env.project_value
                self.agent.prev_milestone_tracker = self.milestone_tracker
            else:
                reward = base_reward
            
            done = (t == T - 1)
            
            # Learning
            if not evaluate:
                if isinstance(self.agent, ImprovedRLFounderAgent):
                    next_full_state = self.agent._get_full_state(next_env_state, self.milestone_tracker)
                    self.agent.learn(full_state, action_idx, reward, next_full_state, done)
                elif isinstance(self.agent, ContextualThompsonSamplingAgent):
                    self.agent.learn(env_state_for_learning, self.scenario_type, 
                                    milestone_for_learning, action_idx, reward)
            
            if record_series:
                series.append({
                    'time': t,
                    'pv': float(self.env.project_value),
                    'mh': float(self.env.market_hype),
                    'price': float(self.env.token_price),
                    'alpha_dev': float(alpha_dev),
                    'alpha_hype': float(alpha_hype),
                    'tokens_sold': float(tokens_to_sell),
                    'tokens_held': float(self.agent.tokens_held),
                    'tokens_locked': float(self.agent.tokens_locked),
                    'cash': float(self.agent.cash_balance),
                    'motivation': float(self.agent.intrinsic_motivation),
                    'milestone_hit': milestone_hit,
                })
        
        df = pd.DataFrame(series) if record_series else None
        
        if record_series and len(df) > 1:
            prices = df['price'].values
            log_returns = np.diff(np.log(np.maximum(0.01, prices)))
            price_vol = float(np.std(log_returns))
        else:
            price_vol = np.nan
        
        summary = {
            'PV_T': float(self.env.project_value),
            'price_vol': price_vol,
            'alpha_dev_mean': float(df['alpha_dev'].mean()) if record_series else np.nan,
            'sold_fraction': float(df['tokens_sold'].sum() / 
                                  self.params['total_founder_tokens']) if record_series else np.nan,
            'final_cash': float(self.agent.cash_balance),
            'final_motivation': float(self.agent.intrinsic_motivation),
        }
        
        return df, summary


# -----------------------
# Plotting
# -----------------------

def create_box_plot(df, metric, ylabel, title):
    fig = go.Figure()
    agents = sorted(df['agent'].unique().tolist())
    scenarios = ['Time-Based', 'Milestone-Based']
    
    for agent in agents:
        for scenario in scenarios:
            subset = df[(df['agent'] == agent) & (df['scenario'] == scenario)]
            fig.add_trace(go.Box(
                y=subset[metric],
                name=f"{agent}",
                legendgroup=scenario,
                legendgrouptitle_text=scenario,
                marker_color=AGENT_COLORS.get(agent, '#888888'),
                boxmean='sd',
                opacity=0.9 if scenario == 'Time-Based' else 0.6,
                offsetgroup=scenario,
            ))
    
    fig.update_layout(
        title=dict(text=title, font=dict(size=16), x=0.5),
        yaxis_title=ylabel,
        boxmode='group',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        width=900, height=500,
    )
    return fig


def create_time_series_plot(series_df, ycol, ylabel, title, log_scale=False):
    fig = go.Figure()
    agents = sorted(series_df['agent'].unique().tolist())
    
    for agent in agents:
        for scenario in ['Time-Based', 'Milestone-Based']:
            subset = series_df[(series_df['agent'] == agent) & 
                              (series_df['scenario'] == scenario)]
            if len(subset) == 0:
                continue
            
            fig.add_trace(go.Scatter(
                x=subset['time'],
                y=subset[ycol],
                mode='lines',
                name=f"{agent} ({scenario[:4]})",
                line=dict(
                    color=AGENT_COLORS.get(agent, '#888888'),
                    dash=LINE_DASH[scenario],
                    width=2
                ),
            ))
    
    fig.update_layout(
        title=dict(text=title, font=dict(size=16), x=0.5),
        xaxis_title="Month",
        yaxis_title=ylabel,
        legend=dict(x=1.02, y=0.99),
        width=1000, height=450,
    )
    
    if log_scale:
        fig.update_yaxes(type="log")
    
    return fig


def create_comparison_bar_chart(agg_tbl):
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Final Project Value', 'Mean Dev Effort', 
                       'Price Volatility', 'Sold Fraction')
    )
    
    metrics = [('PV_T_median', 1, 1), ('alpha_dev_mean', 1, 2),
               ('price_vol_mean', 2, 1), ('sold_frac_mean', 2, 2)]
    
    agents = sorted(agg_tbl['agent'].unique().tolist())
    
    for metric, row, col in metrics:
        for scenario in ['Time-Based', 'Milestone-Based']:
            subset = agg_tbl[agg_tbl['scenario'] == scenario]
            values = [subset[subset['agent'] == a][metric].values[0] 
                     for a in agents if len(subset[subset['agent'] == a]) > 0]
            
            fig.add_trace(
                go.Bar(x=agents, y=values, name=scenario,
                      marker_color=SCENARIO_COLORS[scenario],
                      showlegend=(row == 1 and col == 1), legendgroup=scenario),
                row=row, col=col
            )
    
    fig.update_layout(
        title=dict(text="Performance Comparison: TBV vs MBV", font=dict(size=16), x=0.5),
        barmode='group',
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5),
        width=1000, height=700,
    )
    return fig


def create_delta_heatmap(piv_tbl):
    agents = piv_tbl.index.tolist()
    metrics = ['PV_T_median_delta', 'alpha_dev_mean_delta', 
               'price_vol_mean_delta', 'sold_frac_mean_delta']
    labels = ['ΔPV_T', 'Δα_dev', 'ΔVolatility', 'ΔSold']
    
    z_data = []
    for metric in metrics:
        row = []
        for a in agents:
            val = piv_tbl.loc[a, metric]
            if hasattr(val, 'iloc'):
                val = val.iloc[0]
            row.append(float(val))
        z_data.append(row)
    
    fig = go.Figure(data=go.Heatmap(
        z=z_data, x=agents, y=labels,
        colorscale='RdBu', zmid=0,
        text=[[f"{v:.3f}" for v in row] for row in z_data],
        texttemplate="%{text}",
        colorbar=dict(title=dict(text="Δ (MBV−TBV)"))
    ))
    
    fig.update_layout(
        title=dict(text="Treatment Effect: MBV vs TBV", font=dict(size=16), x=0.5),
        width=800, height=400,
    )
    return fig


# -----------------------
# Experiment Runner
# -----------------------

def run_experiment():
    MODEL_PARAMS = {
        'simulation_months': 60,
        'num_eval_simulations': 20,
        
        # Project Value dynamics
        'initial_pv': 1000,
        'mu_pv': 0.05,
        'delta_pv': 0.005,
        'sigma_pv': 0.1,
        'eta_dev': 1.0,
        
        # Market Hype dynamics
        'initial_mh': 50,
        'kappa_mh': 0.2,
        'theta_mh_baseline': 0.0,
        'mu_mh': 10,
        'sigma_mh': 5,
        'eta_hype': 0.9,
        
        # Price dynamics
        'theta_0': 0.0,
        'theta_pv': 1.0,
        'theta_mh': 0.5,
        'phi_perm': 0.0,
        'phi_tmp': 0.05,
        'impact_exponent': 0.5,
        'sigma_p': 0.02,
        'adv_tokens': 1_000_000,
        
        # Jumps
        'jump_lambda': 0.05,
        'jump_mu': -0.5,
        'jump_sigma': 0.2,
        
        # Founder
        'total_founder_tokens': 10_000_000,
        'risk_free_rate': 0.0,
        'base_cost': 0.0,
        'cost_dev': 0.0,
        'cost_hype': 0.0,
        
        # Motivation
        'initial_motivation': 50,
        'max_motivation': 100,
        'motivation_decay': 0.95,
        'motivation_milestone_boost': 20,
        'motivation_burnout_rate': 0.5,
        'motivation_hype_weight': 0.5,
        
        # Utility
        'w_financial': 0.8,
        'w_intrinsic': 0.2,
        'discount_factor': 0.95,
        'effort_cost_convexity': 0.1,
        'effort_cost_hype_weight': 1.0,
        
        # Vesting
        'cliff_months': 12,
        'vesting_months': 48,
        
        # RL - INCREASED TRAINING
        'rl_training_episodes': 1000,  # Increased from 200
        'rl_gamma': 0.99,
        'rl_epsilon_start': 1.0,
        'rl_epsilon_end': 0.05,
        'rl_epsilon_decay': 0.997,  # Slower decay
        'rl_buffer_size': 100_000,
        'rl_batch_size': 64,
        'rl_learning_rate': 3e-4,
        'rl_target_update_freq': 10,
    }
    
    milestones, months_targets = calibrate_milestones(
        MODEL_PARAMS, neutral_alpha=0.5, tranche_pcts=[0.25, 0.25, 0.25, 0.25]
    )
    MODEL_PARAMS['milestones'] = milestones
    
    print("Calibrated Milestones (iso-reward):")
    for i, (m, t) in enumerate(zip(milestones, months_targets)):
        print(f"  Milestone {i+1}: PV ≥ {m['pv_target']:.0f} → unlock {m['unlock_pct']*100:.0f}%")
    
    # Use improved agents
    agent_classes = {
        'Myopic': MyopicHeuristicAgent,
        'Forward': ForwardLookingHeuristicAgent,
        'Thompson': ContextualThompsonSamplingAgent,  # IMPROVED
    }
    if TORCH_AVAILABLE:
        agent_classes['RL'] = ImprovedRLFounderAgent  # IMPROVED
    
    trained_agents = {}
    
    print("\nTraining learning agents...")
    for scenario in ['Time-Based', 'Milestone-Based']:
        for name, cls in agent_classes.items():
            if name in ['Thompson', 'RL']:
                print(f"  Training {name} on {scenario}...", end=" ", flush=True)
                sim = Simulation(scenario, cls, MODEL_PARAMS)
                
                epsilon = MODEL_PARAMS['rl_epsilon_start']
                n_episodes = MODEL_PARAMS['rl_training_episodes']
                
                for ep in range(n_episodes):
                    sim.run_episode(epsilon=epsilon, evaluate=False, 
                                   seed=1234 + ep, record_series=False)
                    
                    if (name == 'RL' and TORCH_AVAILABLE and 
                        ep % MODEL_PARAMS['rl_target_update_freq'] == 0):
                        sim.agent.target_net.load_state_dict(
                            sim.agent.policy_net.state_dict()
                        )
                    
                    if name == 'RL':
                        epsilon = max(MODEL_PARAMS['rl_epsilon_end'], 
                                     epsilon * MODEL_PARAMS['rl_epsilon_decay'])
                
                trained_agents[(scenario, name)] = sim.agent
                print("done")
    
    print("\nRunning paired evaluations...")
    eval_rows = []
    series_samples = []
    
    N = MODEL_PARAMS['num_eval_simulations']
    
    for name, cls in agent_classes.items():
        for scenario in ['Time-Based', 'Milestone-Based']:
            for k in range(N):
                seed = 10_000 + k
                agent_policy = trained_agents.get((scenario, name), None)
                
                sim = Simulation(scenario, cls, MODEL_PARAMS, agent_policy=agent_policy)
                df, summary = sim.run_episode(
                    epsilon=0.0, evaluate=True, seed=seed, record_series=True
                )
                
                summary.update({'agent': name, 'scenario': scenario, 'seed': seed})
                eval_rows.append(summary)
                
                if k == 0:
                    df['agent'] = name
                    df['scenario'] = scenario
                    series_samples.append(df)
    
    results = pd.DataFrame(eval_rows)
    series_df = pd.concat(series_samples, ignore_index=True)
    
    return MODEL_PARAMS, milestones, results, series_df


def summarize_results(df):
    agg = df.groupby(['agent', 'scenario']).agg(
        PV_T_median=('PV_T', 'median'),
        PV_T_mean=('PV_T', 'mean'),
        PV_T_std=('PV_T', 'std'),
        alpha_dev_mean=('alpha_dev_mean', 'mean'),
        price_vol_mean=('price_vol', 'mean'),
        sold_frac_mean=('sold_fraction', 'mean'),
        n=('PV_T', 'size')
    ).reset_index()
    
    piv = agg.pivot(
        index='agent', columns='scenario',
        values=['PV_T_median', 'alpha_dev_mean', 'price_vol_mean', 'sold_frac_mean']
    )
    
    piv['PV_T_median_delta'] = (piv[('PV_T_median', 'Milestone-Based')] - 
                                piv[('PV_T_median', 'Time-Based')])
    piv['alpha_dev_mean_delta'] = (piv[('alpha_dev_mean', 'Milestone-Based')] - 
                                   piv[('alpha_dev_mean', 'Time-Based')])
    piv['price_vol_mean_delta'] = (piv[('price_vol_mean', 'Milestone-Based')] - 
                                   piv[('price_vol_mean', 'Time-Based')])
    piv['sold_frac_mean_delta'] = (piv[('sold_frac_mean', 'Milestone-Based')] - 
                                   piv[('sold_frac_mean', 'Time-Based')])
    
    return agg, piv


# -----------------------
# Main
# -----------------------

if __name__ == "__main__":
    out_dir = Path("./output")
    out_dir.mkdir(exist_ok=True)
    
    print("=" * 70)
    print("ABM Experiment: IMPROVED Learning Agents")
    print("- Contextual Thompson Sampling (Bayesian Linear Regression)")
    print("- Improved RL with reward shaping and state normalization")
    print("- Reduced action space (16 vs 36 actions)")
    print("- Increased training (1000 episodes)")
    print("=" * 70)
    
    MODEL_PARAMS, milestones, results, series_df = run_experiment()
    
    agg_tbl, piv_tbl = summarize_results(results)
    
    print("\nSaving results...")
    results.to_csv(out_dir / "abm_results_improved.csv", index=False)
    series_df.to_csv(out_dir / "abm_series_improved.csv", index=False)
    agg_tbl.to_csv(out_dir / "abm_summary_improved.csv", index=False)
    piv_tbl.to_csv(out_dir / "abm_deltas_improved.csv")
    
    print("\n" + "=" * 70)
    print("RESULTS: Treatment Effect (Δ = MBV - TBV)")
    print("=" * 70)
    print(f"\n{'Agent':<12} {'ΔPV_T':>12} {'Δα_dev':>10} {'ΔVol':>10} {'ΔSold':>10}")
    print("-" * 54)
    
    for agent in ['Myopic', 'Forward', 'Thompson', 'RL']:
        if agent in piv_tbl.index:
            row = piv_tbl.loc[agent]
            dpv = row['PV_T_median_delta']
            da = row['alpha_dev_mean_delta']
            dv = row['price_vol_mean_delta']
            ds = row['sold_frac_mean_delta']
            
            if hasattr(dpv, 'iloc'): dpv = dpv.iloc[0]
            if hasattr(da, 'iloc'): da = da.iloc[0]
            if hasattr(dv, 'iloc'): dv = dv.iloc[0]
            if hasattr(ds, 'iloc'): ds = ds.iloc[0]
            
            print(f"{agent:<12} {dpv:>12.1f} {da:>10.3f} {dv:>10.4f} {ds:>10.3f}")
    
    print("\nGenerating plots...")
    
    def save_fig(fig, name):
        fig.write_html(out_dir / f"{name}.html")
        print(f"  Saved {name}.html")
    
    save_fig(create_box_plot(results, 'PV_T', 'Final PV', 
                             'Distribution of Final Project Value'), "fig_box_PV_T")
    save_fig(create_box_plot(results, 'alpha_dev_mean', 'Mean α_dev',
                             'Distribution of Development Effort'), "fig_box_alpha_dev")
    save_fig(create_time_series_plot(series_df, 'pv', 'Project Value',
                                     'Sample PV Trajectories', log_scale=True), "fig_series_pv")
    save_fig(create_time_series_plot(series_df, 'alpha_dev', 'α_dev',
                                     'Development Effort Over Time'), "fig_series_alpha")
    save_fig(create_comparison_bar_chart(agg_tbl), "fig_comparison")
    save_fig(create_delta_heatmap(piv_tbl), "fig_delta_heatmap")
    
    print("\n" + "=" * 70)
    print("Experiment complete!")
    print("=" * 70)
