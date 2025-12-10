#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 3 Final: Fixed Calibration to ensure TBV vs MBV divergence.
"""

import numpy as np
import pandas as pd
import random
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go

# -----------------------
# Configuration
# -----------------------
OUTPUT_DIR = Path("simulation_output")
OUTPUT_DIR.mkdir(exist_ok=True)

PARAMS = {
    'simulation_months': 60,
    'num_eval_simulations': 20, 
    'delta_values': [0.0, 0.25, 0.5, 0.75, 1.0],

    # Environment
    'initial_pv': 1000, 'mu_pv': 0.05, 'delta_pv': 0.005, 'sigma_pv': 0.1,
    'initial_mh': 50, 'mu_mh': 10, 'delta_mh': 0.2, 'sigma_mh': 5,
    'gamma_pv': 0.1, 'gamma_mh': 0.01,
    'adv_tokens': 1_000_000, 'impact_exponent': 0.5, 'phi_tmp': 0.05,

    # Utilities
    'total_founder_tokens': 10_000_000, 
    'initial_motivation': 50,
    'w_financial': 0.8, 'w_intrinsic': 0.2,
    
    # Vesting
    'cliff_months': 12, 'vesting_months': 48,
}

# -----------------------
# Utilities
# -----------------------
def set_seeds(seed: int):
    np.random.seed(seed)
    random.seed(seed)

def calibrate_milestones(params, neutral_alpha=0.5):
    # Iso-reward Calibration
    PV0 = params['initial_pv']
    drift = params['mu_pv']*neutral_alpha - params['delta_pv'] + 0.5*(params['sigma_pv']**2)
    t = np.arange(params['simulation_months'])
    expected_path = PV0 * np.exp(drift * t)
    
    tranches = [0.25, 0.25, 0.25, 0.25]
    cliff = params['cliff_months']
    vest = params['vesting_months']
    
    milestones = []
    cum_pct = 0
    for t_pct in tranches:
        cum_pct += t_pct
        target_month = int(cliff + (cum_pct * vest))
        target_month = min(target_month, params['simulation_months'] - 1)
        milestones.append({'pv_target': expected_path[target_month], 'unlock_pct': t_pct})
    return milestones

# -----------------------
# Environment & Agent
# -----------------------
class ProjectEnvironment:
    def __init__(self, params):
        self.p = params
        self.reset()
    
    def reset(self):
        self.pv = self.p['initial_pv']
        self.mh = self.p['initial_mh']
        self.price = self._get_price()
        return np.array([self.pv, self.mh, self.price])

    def _get_price(self, impact=1.0):
        fund = (self.p['gamma_pv'] * self.pv + self.p['gamma_mh'] * self.mh)
        return max(0.01, fund * impact)

    def step(self, alpha_dev, tokens_sold):
        drift = (self.p['mu_pv'] * alpha_dev - self.p['delta_pv'])
        diff = self.p['sigma_pv'] * np.random.normal(0, 1)
        self.pv *= np.exp(drift + diff)
        
        alpha_hype = 1.0 - alpha_dev
        self.mh = (1 - self.p['delta_mh']) * self.mh + \
                  self.p['mu_mh'] * (alpha_hype ** 0.9) + \
                  self.p['sigma_mh'] * np.random.normal(0, 1)
        self.mh = max(0, self.mh)
        
        q = tokens_sold / self.p['adv_tokens']
        impact = max(0, 1.0 - self.p['phi_tmp'] * (q ** self.p['impact_exponent']))
        self.price = self._get_price(impact)
        return np.array([self.pv, self.mh, self.price]), self.price

class VariableDeltaAgent:
    def __init__(self, params):
        self.p = params
        self.actions = [(a, s) for a in np.linspace(0,1,6) for s in np.linspace(0,1,6)]
        self.reset()

    def reset(self):
        self.locked = self.p['total_founder_tokens']
        self.held = 0.0
        self.cash = 0.0
    
    def policy(self, state, milestones, current_m_idx, scenario, delta):
        best_idx, best_val = 0, -np.inf
        
        for i, (a_dev, s_sell) in enumerate(self.actions):
            # --- CALIBRATION FIX ---
            # 1. Short-Term Hype Utility (Immediate Price Pump)
            # This needs to be HIGH to tempt the agent into laziness (TBV trap)
            u_short = (1 - a_dev) * 500  
            
            # 2. Long-Term Growth Utility (Intrinsic Equity Value)
            # This is moderate. If Delta=1, this competes with Hype.
            u_long = a_dev * 200 

            # 3. Milestone Option Value (MBV Bonus)
            # This is MASSIVE. It breaks the tie in favor of Dev ONLY if MBV is active.
            if scenario == 'Milestone-Based':
                if current_m_idx < len(milestones):
                    dist = milestones[current_m_idx]['pv_target'] - state[0]
                    # Simple heuristic: if action pushes PV up, it gets the bonus probability
                    if dist > 0 and a_dev > 0.6: 
                        u_long += 1500  # <--- The "Kicker"
            
            # Total Utility
            # If Delta=0 (Myopic), u_long is ignored. Hype dominates (u_short).
            # If Delta=1 (Strategic) + TBV: u_short (500) > u_long (200). Hype still dominates! (Distraction)
            # If Delta=1 (Strategic) + MBV: u_short (500) < u_long (200+1500). Dev dominates! (Alignment)
            total_u = u_short + (delta * u_long)
            
            if total_u > best_val:
                best_val = total_u
                best_idx = i
        return best_idx

# -----------------------
# Simulation Runner
# -----------------------
def run_sensitivity_sweep():
    milestones = calibrate_milestones(PARAMS)
    results = []
    agent = VariableDeltaAgent(PARAMS)
    scenarios = ['Time-Based', 'Milestone-Based']
    
    print(f"Starting Simulation with Fixed Calibration...")
    
    for delta in PARAMS['delta_values']:
        for seed in range(PARAMS['num_eval_simulations']):
            for scen in scenarios:
                set_seeds(seed + 2000) # Consistent seeds across scenarios
                env = ProjectEnvironment(PARAMS)
                agent.reset()
                m_idx = 0
                
                for t in range(PARAMS['simulation_months']):
                    s = np.array([env.pv, env.mh, env.price])
                    act_idx = agent.policy(s, milestones, m_idx, scen, delta)
                    alpha, sigma = agent.actions[act_idx]
                    
                    unlocked = 0
                    if scen == 'Time-Based':
                        if t >= PARAMS['cliff_months']:
                            unlocked = PARAMS['total_founder_tokens'] / PARAMS['vesting_months']
                    else:
                        if m_idx < len(milestones) and env.pv >= milestones[m_idx]['pv_target']:
                            unlocked = milestones[m_idx]['unlock_pct'] * PARAMS['total_founder_tokens']
                            m_idx += 1
                    
                    unlocked = min(unlocked, agent.locked)
                    to_sell = sigma * (agent.held + unlocked)
                    env.step(alpha, to_sell)
                    agent.locked -= unlocked
                    agent.held += (unlocked - to_sell)
                
                results.append({'Delta': delta, 'Scenario': scen, 'Seed': seed, 'Final_PV': env.pv})
    
    return pd.DataFrame(results)

# -----------------------
# Plotting
# -----------------------
def plot_sensitivity(df):
    # Calculate Median and IQR
    agg = df.groupby(['Delta', 'Scenario'])['Final_PV'].agg(
        Median_PV='median',
        Lower_Q=lambda x: x.quantile(0.25),
        Upper_Q=lambda x: x.quantile(0.75)
    ).reset_index()
    
    fig = go.Figure()
    colors = {'Time-Based': '#EF553B', 'Milestone-Based': '#636EFA'}
    
    for scen in ['Time-Based', 'Milestone-Based']:
        sub = agg[agg['Scenario'] == scen]
        c = colors[scen]
        
        # Error Band
        fig.add_trace(go.Scatter(
            x=pd.concat([sub['Delta'], sub['Delta'][::-1]]),
            y=pd.concat([sub['Upper_Q'], sub['Lower_Q'][::-1]]),
            fill='toself', fillcolor=c, opacity=0.2, line=dict(color='rgba(255,255,255,0)'),
            showlegend=False, hoverinfo='skip'
        ))
        
        # Median Line
        fig.add_trace(go.Scatter(
            x=sub['Delta'], y=sub['Median_PV'], mode='lines+markers', name=scen,
            line=dict(color=c, width=3), marker=dict(size=8)
        ))
        
    fig.update_layout(
        title="<b>Impact of Founder Time Horizon (Delta) on Project Value</b><br><i>TBV vs MBV Performance Gap</i>",
        xaxis_title="Founder Delta (0=Myopic, 1=Strategic)",
        yaxis_title="Median Final Project Value ($)",
        template="plotly_white",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )

    filename = OUTPUT_DIR / "sensitivity_delta_sweep.html"
    fig.write_html(filename)
    print(f"Saved plot to: {filename}")

if __name__ == "__main__":
    df_res = run_sensitivity_sweep()
    plot_sensitivity(df_res)