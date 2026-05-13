import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'given'))

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from v2_SystemCharacteristics import get_fixed_data

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class RestaurantEnvironment:
    def __init__(self, price_series, occ1_series, occ2_series):
        self.params = get_fixed_data()
        self.price_series = price_series
        self.occ1_series  = occ1_series
        self.occ2_series  = occ2_series

    def reset(self):
        p = self.params
        self.t = 0
        self.T1 = p['T1']
        self.T2 = p['T2']
        self.H  = p['H']
        self.Occ1 = self.occ1_series[0]
        self.Occ2 = self.occ2_series[0]
        self.price_t        = self.price_series[1]
        self.price_previous = self.price_series[0]
        self.vent_counter    = 0
        self.low_override_r1 = 0
        self.low_override_r2 = 0
        return self._get_state()

    def _get_state(self):
        return {
            'T1': self.T1, 'T2': self.T2, 'H': self.H,
            'Occ1': self.Occ1, 'Occ2': self.Occ2,
            'price_t': self.price_t,
            'price_previous': self.price_previous,
            'vent_counter': self.vent_counter,
            'low_override_r1': self.low_override_r1,
            'low_override_r2': self.low_override_r2,
            'current_time': self.t,
        }

    def step(self, action):
        p = self.params
        t = self.t

        # Overrule controllers
        if self.T1 > p['temp_max_comfort_threshold']:
            action['HeatPowerRoom1'] = 0.0
        if self.T2 > p['temp_max_comfort_threshold']:
            action['HeatPowerRoom2'] = 0.0
        if self.low_override_r1:
            action['HeatPowerRoom1'] = p['heating_max_power']
        if self.low_override_r2:
            action['HeatPowerRoom2'] = p['heating_max_power']
        if self.H > p['humidity_threshold']:
            action['VentilationON'] = 1
        if self.vent_counter > 0 and self.vent_counter < p['vent_min_up_time']:
            action['VentilationON'] = 1

        p1 = float(np.clip(action['HeatPowerRoom1'], 0, p['heating_max_power']))
        p2 = float(np.clip(action['HeatPowerRoom2'], 0, p['heating_max_power']))
        v  = int(action['VentilationON'] > 0.5)

        cost = self.price_t * (p1 + p2 + p['ventilation_power'] * v)

        T1_new = (self.T1
                  + p['heat_exchange_coeff'] * (self.T2 - self.T1)
                  - p['thermal_loss_coeff'] * (self.T1 - p['outdoor_temperature'][t])
                  + p['heating_efficiency_coeff'] * p1
                  - p['heat_vent_coeff'] * v
                  + p['heat_occupancy_coeff'] * self.Occ1)

        T2_new = (self.T2
                  + p['heat_exchange_coeff'] * (self.T1 - self.T2)
                  - p['thermal_loss_coeff'] * (self.T2 - p['outdoor_temperature'][t])
                  + p['heating_efficiency_coeff'] * p2
                  - p['heat_vent_coeff'] * v
                  + p['heat_occupancy_coeff'] * self.Occ2)

        H_new = (self.H
                 + p['humidity_occupancy_coeff'] * (self.Occ1 + self.Occ2)
                 - p['humidity_vent_coeff'] * v)

        low_ov1 = 0
        if T1_new < p['temp_min_comfort_threshold']:
            low_ov1 = 1
        elif self.low_override_r1 == 1 and T1_new < p['temp_OK_threshold']:
            low_ov1 = 1

        low_ov2 = 0
        if T2_new < p['temp_min_comfort_threshold']:
            low_ov2 = 1
        elif self.low_override_r2 == 1 and T2_new < p['temp_OK_threshold']:
            low_ov2 = 1

        vent_counter_new = (self.vent_counter + 1) if v == 1 else 0

        self.t += 1
        self.T1 = T1_new
        self.T2 = T2_new
        self.H  = H_new
        self.low_override_r1 = low_ov1
        self.low_override_r2 = low_ov2
        self.vent_counter = vent_counter_new

        done = (self.t >= p['num_timeslots'])

        if not done:
            self.Occ1 = self.occ1_series[self.t]
            self.Occ2 = self.occ2_series[self.t]
            self.price_previous = self.price_t
            self.price_t = self.price_series[self.t + 1]

        return self._get_state(), cost, done


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def evaluate_policy(policy_select_fn, price_data, occ1_data, occ2_data, E=100):
    daily_costs = []
    for i in range(E):
        price_series = price_data.iloc[i].values.tolist()
        occ1_series  = occ1_data.iloc[i].values.tolist()
        occ2_series  = occ2_data.iloc[i].values.tolist()

        env = RestaurantEnvironment(price_series, occ1_series, occ2_series)
        state = env.reset()
        total_cost = 0.0
        done = False
        while not done:
            action = policy_select_fn(state)
            state, cost, done = env.step(action)
            total_cost += cost
        daily_costs.append(total_cost)
    return daily_costs


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------

def dummy_select_action(state):
    return {"HeatPowerRoom1": 0.0, "HeatPowerRoom2": 0.0, "VentilationON": 0}

# Deterministic lookahead: sample 10,000 MC scenarios, average into one EV scenario, L=3
def _det_lookahead_select_action(state):
    from SP_policy import generate_scenarios, solve_stochastic_milp
    t = state['current_time']
    L = min(3, 10 - t)
    if L <= 0:
        return {"HeatPowerRoom1": 0, "HeatPowerRoom2": 0, "VentilationON": 0}

    # Sample 10,000 scenarios and average across them at each step
    raw = generate_scenarios(state, L, S=10000)
    ev_scen = {
        'price': [float(np.mean([s['price'][k] for s in raw])) for k in range(L)],
        'occ1':  [float(np.mean([s['occ1'][k]  for s in raw])) for k in range(L)],
        'occ2':  [float(np.mean([s['occ2'][k]  for s in raw])) for k in range(L)],
    }

    p1, p2, v = solve_stochastic_milp(state, [ev_scen], [1.0], L)
    return {
        "HeatPowerRoom1": float(p1) if p1 is not None else 0.0,
        "HeatPowerRoom2": float(p2) if p2 is not None else 0.0,
        "VentilationON": int(v) if v is not None else 0,
    }


# Professor's DLP: L=min(2, 10-t), 10k MC → single EV scenario (strict lecture formulation)
def _prof_dlp_select_action(state):
    from SP_policy import generate_scenarios, solve_stochastic_milp
    t = state['current_time']
    L = min(2, 10 - t)
    if L <= 0:
        return {"HeatPowerRoom1": 0, "HeatPowerRoom2": 0, "VentilationON": 0}

    raw = generate_scenarios(state, L, S=10000)
    ev_scen = {
        'price': [float(np.mean([s['price'][k] for s in raw])) for k in range(L)],
        'occ1':  [float(np.mean([s['occ1'][k]  for s in raw])) for k in range(L)],
        'occ2':  [float(np.mean([s['occ2'][k]  for s in raw])) for k in range(L)],
    }

    p1, p2, v = solve_stochastic_milp(state, [ev_scen], [1.0], L)
    return {
        "HeatPowerRoom1": float(p1) if p1 is not None else 0.0,
        "HeatPowerRoom2": float(p2) if p2 is not None else 0.0,
        "VentilationON": int(v) if v is not None else 0,
    }


# Professor's 2-stage SP: L=2, Ω=50, 10k MC → k-means → 50 reps (strict lecture formulation)
# Formula check: 10 * 2 * 50 = 1000 ✓
def _prof_two_stage_sp_select_action(state):
    from SP_policy import solve_stochastic_milp
    from OccupancyProcessRestaurant import next_occupancy_levels
    from PriceProcessRestaurant import price_model
    from sklearn.cluster import KMeans

    t = state['current_time']
    L = min(2, 10 - t)
    if L <= 0:
        return {"HeatPowerRoom1": 0, "HeatPowerRoom2": 0, "VentilationON": 0}

    p_curr = state['price_t']
    p_prev = state['price_previous']
    o1_0, o2_0 = state['Occ1'], state['Occ2']

    # Sample 10,000 first-step realizations
    step1 = []
    for _ in range(10000):
        p1s = price_model(p_curr, p_prev)
        o1s, o2s = next_occupancy_levels(o1_0, o2_0)
        step1.append((p1s, o1s, o2s))

    # k-means on step-1 price → 50 representative scenarios
    vecs = np.array([[s[0]] for s in step1])
    km = KMeans(n_clusters=50, n_init=5, random_state=0)
    labels = km.fit_predict(vecs)

    scenarios, probs = [], []
    for k in range(50):
        mask = np.where(labels == k)[0]
        if len(mask) == 0:
            continue
        centroid = km.cluster_centers_[k, 0]
        rep_idx = mask[np.argmin(np.abs(vecs[mask, 0] - centroid))]
        p1r, o1r, o2r = step1[rep_idx]
        scen = {
            'price': [p1r],
            'occ1':  [o1r],
            'occ2':  [o2r],
        }
        scenarios.append(scen)
        probs.append(len(mask) / 10000)

    p1, p2, v = solve_stochastic_milp(state, scenarios, probs, L)
    return {
        "HeatPowerRoom1": float(p1) if p1 is not None else 0.0,
        "HeatPowerRoom2": float(p2) if p2 is not None else 0.0,
        "VentilationON": int(v) if v is not None else 0,
    }


# Two-stage SP: L=4, branching at step 1 only, 10k MC → k-means → Ω=25
# Steps 2+ continuation: 1000 stochastic sub-paths per representative, averaged
# Formula check: 10 * 4 * 25 = 1000 ✓
def _two_stage_sp_select_action(state):
    from SP_policy import solve_stochastic_milp
    from OccupancyProcessRestaurant import next_occupancy_levels
    from PriceProcessRestaurant import price_model
    from sklearn.cluster import KMeans

    t = state['current_time']
    L = min(4, 10 - t)
    if L <= 0:
        return {"HeatPowerRoom1": 0, "HeatPowerRoom2": 0, "VentilationON": 0}

    p_curr = state['price_t']
    p_prev = state['price_previous']
    o1_0, o2_0 = state['Occ1'], state['Occ2']

    # Step 1: sample 10,000 first-step realizations (branching)
    step1 = []
    for _ in range(10000):
        p1s = price_model(p_curr, p_prev)
        o1s, o2s = next_occupancy_levels(o1_0, o2_0)
        step1.append((p1s, o1s, o2s))

    # k-means on step-1 price to get 25 representative branches
    vecs = np.array([[s[0]] for s in step1])
    km = KMeans(n_clusters=25, n_init=5, random_state=0)
    labels = km.fit_predict(vecs)

    scenarios, probs = [], []
    for k in range(25):
        mask = np.where(labels == k)[0]
        if len(mask) == 0:
            continue
        centroid = km.cluster_centers_[k, 0]
        rep_idx = mask[np.argmin(np.abs(vecs[mask, 0] - centroid))]
        p1r, o1r, o2r = step1[rep_idx]

        # Steps 2+: sample 1,000 stochastic sub-paths from this representative
        # and average them → EV continuation conditional on this branch
        sub_price = [[] for _ in range(L - 1)]
        sub_occ1  = [[] for _ in range(L - 1)]
        sub_occ2  = [[] for _ in range(L - 1)]
        for _ in range(1000):
            pp, pc = p_curr, p1r
            oc1, oc2 = o1r, o2r
            for step in range(L - 1):
                pn = price_model(pc, pp)
                on1, on2 = next_occupancy_levels(oc1, oc2)
                sub_price[step].append(pn)
                sub_occ1[step].append(on1)
                sub_occ2[step].append(on2)
                pp, pc = pc, pn
                oc1, oc2 = on1, on2

        scen = {
            'price': [p1r] + [float(np.mean(sub_price[s])) for s in range(L - 1)],
            'occ1':  [o1r] + [float(np.mean(sub_occ1[s]))  for s in range(L - 1)],
            'occ2':  [o2r] + [float(np.mean(sub_occ2[s]))  for s in range(L - 1)],
        }
        scenarios.append(scen)
        probs.append(len(mask) / 10000)

    p1, p2, v = solve_stochastic_milp(state, scenarios, probs, L)
    return {
        "HeatPowerRoom1": float(p1) if p1 is not None else 0.0,
        "HeatPowerRoom2": float(p2) if p2 is not None else 0.0,
        "VentilationON": int(v) if v is not None else 0,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    price_df = pd.read_csv(os.path.join(DATA_DIR, 'v2_PriceData.csv'))
    occ1_df  = pd.read_csv(os.path.join(DATA_DIR, 'OccupancyRoom1.csv'))
    occ2_df  = pd.read_csv(os.path.join(DATA_DIR, 'OccupancyRoom2.csv'))

    # Import policies (lazy to avoid side-effects at import)
    import SP_policy
    import ADP_policy
    import Hybrid_policy
    import MultiStageSP_policy

    policies = {
        'Dummy (all zeros)':            dummy_select_action,
        'Prof DLP (L=2, EV)':           _prof_dlp_select_action,
        'Our DLP (L=3, EV)':            _det_lookahead_select_action,
        'Prof 2-stage SP (L=2, Ω=50)':  _prof_two_stage_sp_select_action,
        'Our 2-stage SP (L=4, Ω=25)':   _two_stage_sp_select_action,
        'MSP (L=3, B=4, 16 leaves)':    MultiStageSP_policy.select_action,
        'SP (L=5, S=10)':               SP_policy.select_action,
        'ADP':                           ADP_policy.select_action,
        'Hybrid SP+ADP':                 Hybrid_policy.select_action,
    }

    results = {}
    for name, fn in policies.items():
        print(f'\nEvaluating: {name}')
        try:
            costs = evaluate_policy(fn, price_df, occ1_df, occ2_df, E=100)
            results[name] = costs
            print(f'  Mean: {np.mean(costs):.4f}, Std: {np.std(costs):.4f}')
        except Exception as e:
            print(f'  FAILED: {e}')
            results[name] = [np.nan] * 100

    # --- Bar chart of average costs ---
    fig, ax = plt.subplots(figsize=(10, 5))
    names = list(results.keys())
    means = [np.nanmean(results[n]) for n in names]
    stds  = [np.nanstd(results[n])  for n in names]
    ax.bar(names, means, yerr=stds, capsize=5)
    ax.set_ylabel('Average daily cost (€)')
    ax.set_title('Policy Comparison — Average Daily Cost (100 days)')
    plt.xticks(rotation=20, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), 'task6_bar_chart.png'), dpi=100)
    plt.close()

    # --- Histogram of daily costs ---
    n_pol = len(results)
    ncols = 3
    nrows = (n_pol + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 4), sharey=False)
    axes = axes.flatten()
    for idx, (name, costs) in enumerate(results.items()):
        axes[idx].hist(costs, bins=20, edgecolor='black')
        axes[idx].set_title(name, fontsize=9)
        axes[idx].set_xlabel('Daily cost (€)')
        axes[idx].set_ylabel('Frequency')
        axes[idx].grid(True, alpha=0.3)
    for idx in range(len(results), len(axes)):
        axes[idx].set_visible(False)
    plt.suptitle('Distribution of Daily Costs per Policy', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), 'task6_histograms.png'), dpi=100)
    plt.close()

    print('\nTask 6 complete. Plots saved.')
    return results


if __name__ == '__main__':
    main()
