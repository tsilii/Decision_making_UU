# HVAC Restaurant Assignment – Full Implementation Guide for Claude Code

## Overview

You are implementing a complete Decision-Making under Uncertainty assignment for a restaurant HVAC system. The restaurant has **2 rooms**, each with an electric heater and a shared ventilation unit. The operation spans **10 hours/day**. You must implement Tasks 1, 3, 4, 5, 6, and 7 (Tasks 2 is a written MDP formulation already done).

All code uses **Python**, **Pyomo** for optimization, and **Gurobi** as solver. Use the files in the project directory as-is.

---

## Project Files (Read-Only – Do Not Modify)

| File | Purpose |
|------|---------|
| `v2_SystemCharacteristics.py` | All system parameters (`get_fixed_data()`) |
| `SystemCharacteristics.py` | Re-exports from `v2_SystemCharacteristics` |
| `OccupancyProcessRestaurant.py` | Stochastic occupancy model (`next_occupancy_levels`) |
| `PriceProcessRestaurant.py` | Stochastic price model (`price_model`) |
| `v2_PriceData.csv` | 100 days × 11 cols (col0=prev price, cols1-10=prices t=0..9) |
| `OccupancyRoom1.csv` | 100 days × 10 cols (occupancy r=1, t=0..9) |
| `OccupancyRoom2.csv` | 100 days × 10 cols (occupancy r=2, t=0..9) |
| `Task7Occupancies.csv` | 2 rows × 10 cols (row0=room1, row1=room2 occupancy for all stores) |
| `v2_Checks.py` | Policy checker (`check_and_sanitize_action`) |
| `Policy_Restaurant.py` | Template for policies (`select_action(state)`) |

---

## System Parameters (from `v2_SystemCharacteristics.py`)

```python
T = 10                          # timeslots
heating_max_power = 3.0         # kW, per room (P_r)
heat_exchange_coeff = 0.6       # ζ^exch
heating_efficiency_coeff = 1.0  # ζ^conv
thermal_loss_coeff = 0.1        # ζ^loss
heat_vent_coeff = 0.7           # ζ^cool
heat_occupancy_coeff = 0.02     # ζ^occ
temp_min_comfort_threshold = 18.0   # T^low
temp_OK_threshold = 22.0            # T^OK
temp_max_comfort_threshold = 26.0   # T^High
vent_min_up_time = 3            # U^vent
humidity_threshold = 70.0       # H^high
ventilation_power = 2.0         # P^vent (kW)
humidity_occupancy_coeff = 0.18 # η^occ
humidity_vent_coeff = 15        # η^vent
outdoor_temperature = [3*sin(2πt/10 - π/2) for t in range(10)]
```

**Initial state** (from `get_fixed_data()`):
- T1=T2=21.0°C, H=40.0%, Occ1~U(25,35), Occ2~U(15,25)
- price_t~U(2,8), price_previous~U(2,8), vent_counter=0
- low_override_r1=0, low_override_r2=0

---

## Temperature & Humidity Dynamics

**Temperature** (applied at each step, given state at t-1):
```
T_{r,t} = T_{r,t-1}
         + 0.6 * (T_{r',t-1} - T_{r,t-1})      # cross-room exchange
         - 0.1 * (T_{r,t-1} - T^out_{t-1})      # thermal loss
         + 1.0 * p_{r,t-1}                       # heater
         - 0.7 * v_{t-1}                         # ventilation cooling
         + 0.02 * κ_{r,t-1}                      # occupancy heat gain
```

**Humidity**:
```
H_t = H_{t-1} + 0.18 * (κ_{1,t-1} + κ_{2,t-1}) - 15 * v_{t-1}
```

---

## Control Logic & Overrule Controllers

### Temperature Overrule Controller
- If `T_{r,t} < T^low (18°C)`: **low_override_r** activates → heater forced to **max power (3 kW)** until `T_{r,t} > T^OK (22°C)`
- If `T_{r,t} > T^High (26°C)`: heater forced to **0** for that hour
- When overrule is active, the policy's heating action is **ignored**

### Humidity Overrule Controller
- If `H_t > H^high (70%)`: ventilation **forced ON**

### Ventilation Inertia
- If ventilation starts at t (was OFF at t-1, ON at t): must remain ON for t, t+1, t+2
- `vent_counter` tracks consecutive ON hours (resets to 0 when OFF)

### State Dictionary (passed to `select_action`)
```python
state = {
    "T1": float,           # Temperature room 1
    "T2": float,           # Temperature room 2
    "H": float,            # Humidity
    "Occ1": float,         # Occupancy room 1
    "Occ2": float,         # Occupancy room 2
    "price_t": float,      # Current price
    "price_previous": float,
    "vent_counter": int,   # Consecutive hours vent has been ON
    "low_override_r1": int, # 0 or 1
    "low_override_r2": int, # 0 or 1
    "current_time": int    # Hour index 0..9
}
```

### Action Dictionary (returned by `select_action`)
```python
{
    "HeatPowerRoom1": float,  # [0, 3.0] kW
    "HeatPowerRoom2": float,  # [0, 3.0] kW
    "VentilationON": int      # 0 or 1
}
```

---

## Data Loading

```python
import pandas as pd
price_data = pd.read_csv('v2_PriceData.csv')
# Row i: col0 = price at t=-1 (previous), cols '1'..'10' = prices at t=0..9

occ1_data = pd.read_csv('OccupancyRoom1.csv')
occ2_data = pd.read_csv('OccupancyRoom2.csv')
# Row i: cols '0'..'9' = occupancy at t=0..9
```

---

## Task 1: Optimal in Hindsight (MILP)

**File:** `task1_milp.py`

Implement the full-horizon MILP with Pyomo + Gurobi. All uncertainties (price, occupancy) are **known in advance**.

### Variables
- `p[r,t]` ∈ [0, 3.0]: heating power, rooms r∈{1,2}, t∈{0..9}
- `T[r,t]`: temperature (continuous)
- `H[t]`: humidity (continuous)
- `v[t]` ∈ {0,1}: ventilation binary
- `s[t]` ∈ {0,1}: ventilation startup binary
- `u[r,t]` ∈ {0,1}: low-temp overrule active
- `yLow[r,t]`, `yOK[r,t]`, `yHigh[r,t]` ∈ {0,1}: threshold detection binaries

### Objective
```
min Σ_t [ λ_t * (P^vent * v[t] + p[1,t] + p[2,t]) ]
```

### Constraints (implement all of these)

**1. Temperature dynamics** (for t ≥ 1, r' = other room):
```
T[r,t] = T[r,t-1] + 0.6*(T[r',t-1] - T[r,t-1]) - 0.1*(T[r,t-1] - T_out[t-1])
        + 1.0*p[r,t-1] - 0.7*v[t-1] + 0.02*κ[r,t-1]
T[r,0] = T_init_r  (fixed initial condition)
```

**2. Humidity dynamics** (for t ≥ 1):
```
H[t] = H[t-1] + 0.18*(κ[1,t-1] + κ[2,t-1]) - 15*v[t-1]
H[0] = 40.0
```

**3. Heating power bounds:**
```
0 ≤ p[r,t] ≤ 3.0,  ∀r,t
```

**4. Detect T > T^High (Big-M, M=50):**
```
T[r,t] >= 26 - 50*(1 - yHigh[r,t])
T[r,t] <= 26 + 50*yHigh[r,t]
```

**5. Force heater OFF when too hot:**
```
p[r,t] <= 3.0*(1 - yHigh[r,t])
```

**6. Detect T < T^low (Big-M, M=50):**
```
T[r,t] <= 18 + 50*(1 - yLow[r,t])
T[r,t] >= 18 - 50*yLow[r,t]
```

**7. Detect T > T^OK:**
```
T[r,t] >= 22 - 50*(1 - yOK[r,t])
T[r,t] <= 22 + 50*yOK[r,t]
```

**8. Trigger overrule if T < T^low:**
```
u[r,t] >= yLow[r,t]
u[r,t] <= u[r,t-1] + yLow[r,t]    (for t > 0)
```

**9. Force heater to max when overrule active:**
```
p[r,t] >= 3.0 * u[r,t]
```

**10. Deactivate overrule when T > T^OK:**
```
u[r,t] >= u[r,t-1] - yOK[r,t]     (for t > 0)
u[r,t] <= 1 - yOK[r,t]            (for t > 0)
```

**11. Ventilation startup detection:**
```
s[t] >= v[t] - v[t-1]             (for t > 0; s[0] = v[0])
s[t] <= v[t]
s[t] <= 1 - v[t-1]               (for t > 0)
```

**12. Minimum up-time (3 hours):**
```
Σ_{τ=t}^{min(t+2, 9)} v[τ] >= min(3, 10-t) * s[t],  ∀t
```

**13. Humidity-forced ventilation (Big-M, M=200):**
```
H[t] <= 70 + 200 * v[t],  ∀t
```

**14. Initial overrule states:**
```
u[r,0] = low_override_r_init  (from params, typically 0)
```

### Implementation Steps
1. Load params from `get_fixed_data()`
2. Load all 100 days from CSVs
3. For each day i: extract `λ[t]` (cols 1-10 of row i), `κ1[t]` (cols 0-9 of row i), `κ2[t]`
4. Build and solve MILP with Pyomo/Gurobi
5. Extract cost = objective value
6. Print average daily cost over 100 days
7. Save results for 2 example days (plots)

### Plot Function (for 2 example days)
Create a figure with subplots for each day showing:
- Temperature room 1 & 2 over time (with threshold lines at 18, 22, 26°C)
- Humidity over time (with line at 70%)
- Heating power room 1 & 2 over time
- Ventilation ON/OFF over time
- Price over time
- Overrule controller status

---

## Task 3: Multi-Stage Stochastic Programming Policy

**File:** `SP_policy.py`

### Concept (from Lecture 05)
At each hour t (rolling horizon), given the current state:
1. Sample S scenarios for the remaining lookahead horizon L
2. Build a scenario tree with non-anticipativity constraints
3. Solve the stochastic MILP
4. Apply only the **here-and-now** (first-stage) decision
5. Move to t+1 with the realized new state

### Policy Design Choices
- **Lookahead horizon L = min(5, T - current_time)** (balance quality vs speed)
- **Scenarios: generate 50, reduce to 10** using fast distance-based reduction
- **Tree structure**: 10 branches at stage 1, each branching to 1 at later stages (2-stage effectively for speed)
- **Scenario generation**: sample from `price_model` and `next_occupancy_levels`

### Scenario Generation
```python
from OccupancyProcessRestaurant import next_occupancy_levels
from PriceProcessRestaurant import price_model

def generate_scenarios(state, L, S=50):
    """Generate S scenarios of length L from current state."""
    scenarios = []
    for _ in range(S):
        scenario = {'price': [], 'occ1': [], 'occ2': []}
        price_curr = state['price_t']
        price_prev = state['price_previous']
        occ1 = state['Occ1']
        occ2 = state['Occ2']
        for _ in range(L):
            price_next = price_model(price_curr, price_prev)
            occ1_next, occ2_next = next_occupancy_levels(occ1, occ2)
            scenario['price'].append(price_next)
            scenario['occ1'].append(occ1_next)
            scenario['occ2'].append(occ2_next)
            price_prev = price_curr
            price_curr = price_next
            occ1, occ2 = occ1_next, occ2_next
        scenarios.append(scenario)
    return scenarios
```

### Scenario Reduction
```python
def reduce_scenarios(scenarios, S_reduced=10):
    """Keep S_reduced scenarios by fast forward selection on Euclidean distance."""
    # Represent each scenario as a flat vector of prices
    # Use simple k-means or greedy distance-based selection
    # Return reduced scenarios and their probabilities (uniform = 1/S_reduced)
    ...
```

### Stochastic MILP (2-stage policy version for speed)
At time t, horizon L, S reduced scenarios with equal prob 1/S:

**First-stage variables** (here-and-now, same across all scenarios):
- `p1_0`, `p2_0`: heating power at t (scalars)
- `v_0`: ventilation at t (binary)

**Second-stage variables** (per scenario s, stages τ=1..L-1):
- `p[r,s,τ]`, `v[s,τ]`, `T[r,s,τ]`, `H[s,τ]`, `u[r,s,τ]`, `yLow[r,s,τ]`, `yOK[r,s,τ]`, `yHigh[r,s,τ]`

**Objective**:
```
min  λ_t*(P^vent*v_0 + p1_0 + p2_0)
   + (1/S) * Σ_s Σ_{τ=1}^{L-1} λ_{s,τ}*(P^vent*v[s,τ] + p[1,s,τ] + p[2,s,τ])
```

**Constraints**: same as Task 1 MILP but:
- Stage τ=0: uses `p1_0, p2_0, v_0` (first stage, shared)
- Stage τ≥1: per-scenario variables
- Temperature/humidity dynamics connect stages using scenario data
- Initial conditions: from current `state` dict
- Respect `vent_counter` and `low_override` from state for feasibility at t=0

### Handling State Constraints at t=0
```python
# Ventilation inertia: if vent_counter >= 1 and < 3, must keep ON
if state['vent_counter'] > 0 and state['vent_counter'] < 3:
    model.v_0.fix(1)
# Overrule: if low_override active, fix heating to max
if state['low_override_r1']:
    model.p1_0.fix(3.0)
if state['low_override_r2']:
    model.p2_0.fix(3.0)
# High temp overrule: if T > 26, fix to 0
if state['T1'] > 26:
    model.p1_0.fix(0.0)
if state['T2'] > 26:
    model.p2_0.fix(0.0)
```

### `select_action(state)` function
```python
def select_action(state):
    t = state['current_time']
    L = min(5, 10 - t)
    if L <= 0:
        return {"HeatPowerRoom1": 0, "HeatPowerRoom2": 0, "VentilationON": 0}
    
    scenarios = generate_scenarios(state, L, S=50)
    scenarios = reduce_scenarios(scenarios, S_reduced=10)
    
    p1, p2, v = solve_stochastic_milp(state, scenarios, L)
    
    return {
        "HeatPowerRoom1": p1,
        "HeatPowerRoom2": p2,
        "VentilationON": v
    }
```

---

## Task 4: Approximate Dynamic Programming Policy

**File:** `ADP_policy.py`

### Concept (from Lectures 07-08)
Use a **linear value function approximation (VFA)**:
```
V̂(s_t) ≈ θ_0 + θ_1*φ_1(s_t) + θ_2*φ_2(s_t) + ... + θ_K*φ_K(s_t)
```

Then at decision time, solve a **1-step lookahead**:
```
a_t* = argmin_a { r(s_t, a) + V̂(s_{t+1}(s_t, a)) }
```

### Training Method: Fitted Value Iteration (offline, using historical data)

**Step 1: Define features φ(s_t)**
```python
def features(state, t):
    """Linear basis functions for VFA."""
    T_avg = (state['T1'] + state['T2']) / 2.0
    T_min = min(state['T1'], state['T2'])
    T_max = max(state['T1'], state['T2'])
    H = state['H']
    price = state['price_t']
    price_trend = state['price_t'] - state['price_previous']
    occ_total = state['Occ1'] + state['Occ2']
    time_remaining = 9 - t  # hours left
    return np.array([
        1.0,              # bias
        T_avg,            # average temperature
        T_min,            # min temperature (penalize cold)
        max(0, 18 - T_min),  # degrees below T^low (overrule risk)
        max(0, T_max - 26),  # degrees above T^High
        H,                # humidity
        max(0, H - 70),  # excess humidity (overrule risk)
        price,            # current price
        price_trend,      # price momentum
        occ_total,        # total occupancy
        time_remaining,   # time remaining
    ])
```

**Step 2: Training via Sampling-based Backward Induction**

```
ALGORITHM: Offline VFA Training
================================
INPUT: N=100 training days from CSV data, I=50 iterations

FOR each iteration i in 1..I:
    FOR each training day d in 1..N:
        Simulate a rollout of the day using current VFA policy
        At each step t=9 down to 0 (backward):
            Compute target value:
              target_t = immediate_cost(s_t, a_t) + V̂(s_{t+1})
            Store (features(s_t, t), target_t) as training sample
    
    Fit new θ by least squares regression:
      θ = argmin Σ_{d,t} (θ·φ(s_{d,t},t) - target_{d,t})²

STORE: θ_t for each t (or a single θ if stationary approximation)
```

**Simpler approach (recommended for this problem):**

Use **per-timestep** value functions θ_t (10 sets of weights), trained via:
1. For t=9: `V̂_9(s) = 0` (terminal, no future cost)
2. For t=8 down to 0:
   - Sample many states (from training data trajectories)
   - For each state, compute: `target = min_a { cost(s,a) + V̂_{t+1}(next_state(s,a)) }`
   - Fit `θ_t` by ridge regression on `(φ(s,t), target)` pairs

**Step 3: Online Policy (at decision time)**

```python
def select_action(state):
    t = state['current_time']
    best_cost = np.inf
    best_action = {"HeatPowerRoom1": 0, "HeatPowerRoom2": 0, "VentilationON": 0}
    
    # Discrete action grid search
    for p1 in [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        for p2 in [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
            for v in [0, 1]:
                action = {"HeatPowerRoom1": p1, "HeatPowerRoom2": p2, "VentilationON": v}
                # Apply overrule logic to get effective action
                eff_action = apply_overrules(state, action)
                # Compute immediate cost
                cost = state['price_t'] * (eff_action['HeatPowerRoom1'] 
                                          + eff_action['HeatPowerRoom2'] 
                                          + 2.0 * eff_action['VentilationON'])
                # Predict next state
                next_s = simulate_one_step(state, eff_action, t)
                # Future value from VFA
                if t < 9:
                    future = theta[t+1] @ features(next_s, t+1)
                else:
                    future = 0.0
                total = cost + future
                if total < best_cost:
                    best_cost = total
                    best_action = eff_action
    
    return best_action
```

### Key Implementation Notes
- Train the VFA **offline** before the `select_action` is ever called
- Store `theta` as a module-level variable (loaded once at import time)
- Use ridge regression (`sklearn.linear_model.Ridge`) for numerical stability
- Save/load trained weights to avoid re-training each call

### File Structure
```python
# ADP_policy.py
import numpy as np
from sklearn.linear_model import Ridge
import pickle, os

# ---- Feature engineering ----
def features(state, t): ...

# ---- One-step simulator (deterministic, uses expected next occupancy/price) ----
def simulate_one_step(state, action, t): ...

# ---- Overrule logic ----
def apply_overrules(state, action): ...

# ---- Training ----
def train_vfa(): 
    """Offline training. Call once, saves theta to 'vfa_weights.pkl'."""
    ...

# ---- Load or train weights at import time ----
WEIGHTS_FILE = os.path.join(os.path.dirname(__file__), 'vfa_weights.pkl')
if os.path.exists(WEIGHTS_FILE):
    with open(WEIGHTS_FILE, 'rb') as f:
        theta = pickle.load(f)
else:
    theta = train_vfa()
    with open(WEIGHTS_FILE, 'wb') as f:
        pickle.dump(theta, f)

# ---- Policy ----
def select_action(state): ...
```

---

## Task 5: Hybrid Policy

**File:** `Hybrid_policy.py`

### Design: SP + ADP Hybrid

Combine the strengths of both:
- Use ADP value function as the **terminal cost** of a short-horizon SP
- This avoids the "myopic horizon" problem of pure SP and the "approximation error" problem of pure ADP

### Algorithm
```
At each hour t with state s_t:
1. Generate S=10 scenarios for lookahead L=3
2. Solve a 3-stage stochastic program, but replace the terminal 
   cost at stage t+L with the ADP value function V̂_{t+L}(s)
3. Apply the here-and-now decision
```

### Modified Objective for Hybrid
```
min  Σ_{τ=0}^{L-1} E[λ_{t+τ} * cost_{t+τ}]
   + (1/S) * Σ_s V̂_{t+L}(s_{t+L}^s)    ← ADP terminal value
```

The terminal value `V̂_{t+L}(s)` is added as a linear term in the MILP using the pre-trained `theta[t+L]` weights and features.

### Key Consideration
- The VFA features must be **linear in the state variables** (T1, T2, H, etc.) for this to stay a MILP
- Use only the linear features (not squared terms) so the terminal cost is a linear expression in the MILP variables

### `select_action(state)`:
```python
def select_action(state):
    t = state['current_time']
    L = min(3, 10 - t)
    
    scenarios = generate_scenarios(state, L, S=20)
    scenarios = reduce_scenarios(scenarios, S_reduced=10)
    
    p1, p2, v = solve_hybrid_milp(state, scenarios, L, theta)
    
    return {"HeatPowerRoom1": p1, "HeatPowerRoom2": p2, "VentilationON": v}
```

---

## Task 6: Simulation Environment

**File:** `task6_simulation.py`

### Environment Class

```python
class RestaurantEnvironment:
    def __init__(self, price_series, occ1_series, occ2_series):
        """
        price_series: list of 11 floats [prev_price, p0, p1, ..., p9]
        occ1_series: list of 10 floats
        occ2_series: list of 10 floats
        """
        self.params = get_fixed_data()
        self.price_series = price_series
        self.occ1_series = occ1_series
        self.occ2_series = occ2_series
    
    def reset(self):
        """Reset to initial state for a new day."""
        p = self.params
        self.t = 0
        self.T1 = p['T1']
        self.T2 = p['T2']
        self.H = p['H']
        self.Occ1 = self.occ1_series[0]
        self.Occ2 = self.occ2_series[0]
        self.price_t = self.price_series[1]   # t=0 price
        self.price_previous = self.price_series[0]
        self.vent_counter = 0
        self.low_override_r1 = 0
        self.low_override_r2 = 0
        return self._get_state()
    
    def _get_state(self):
        return {
            "T1": self.T1, "T2": self.T2, "H": self.H,
            "Occ1": self.Occ1, "Occ2": self.Occ2,
            "price_t": self.price_t,
            "price_previous": self.price_previous,
            "vent_counter": self.vent_counter,
            "low_override_r1": self.low_override_r1,
            "low_override_r2": self.low_override_r2,
            "current_time": self.t
        }
    
    def step(self, action):
        """Apply action, update state, return (next_state, cost, done)."""
        p = self.params
        t = self.t
        
        # --- Apply overrule controllers ---
        # High temp overrule (zero heating)
        if self.T1 > p['temp_max_comfort_threshold']:
            action['HeatPowerRoom1'] = 0.0
        if self.T2 > p['temp_max_comfort_threshold']:
            action['HeatPowerRoom2'] = 0.0
        
        # Low temp overrule (max heating)
        if self.low_override_r1:
            action['HeatPowerRoom1'] = p['heating_max_power']
        if self.low_override_r2:
            action['HeatPowerRoom2'] = p['heating_max_power']
        
        # Humidity overrule
        if self.H > p['humidity_threshold']:
            action['VentilationON'] = 1
        
        # Ventilation inertia
        if self.vent_counter > 0 and self.vent_counter < p['vent_min_up_time']:
            action['VentilationON'] = 1
        
        p1 = float(np.clip(action['HeatPowerRoom1'], 0, p['heating_max_power']))
        p2 = float(np.clip(action['HeatPowerRoom2'], 0, p['heating_max_power']))
        v = int(action['VentilationON'] > 0.5)
        
        # --- Compute cost ---
        cost = self.price_t * (p1 + p2 + p['ventilation_power'] * v)
        
        # --- Update temperatures ---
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
        
        # --- Update humidity ---
        H_new = self.H + p['humidity_occupancy_coeff'] * (self.Occ1 + self.Occ2) - p['humidity_vent_coeff'] * v
        
        # --- Update overrule states ---
        low_override_r1_new = 0
        if T1_new < p['temp_min_comfort_threshold']:
            low_override_r1_new = 1
        elif self.low_override_r1 == 1 and T1_new < p['temp_OK_threshold']:
            low_override_r1_new = 1
        
        low_override_r2_new = 0
        if T2_new < p['temp_min_comfort_threshold']:
            low_override_r2_new = 1
        elif self.low_override_r2 == 1 and T2_new < p['temp_OK_threshold']:
            low_override_r2_new = 1
        
        # --- Update ventilation counter ---
        if v == 1:
            vent_counter_new = self.vent_counter + 1
        else:
            vent_counter_new = 0
        
        # --- Advance time ---
        self.t += 1
        self.T1 = T1_new
        self.T2 = T2_new
        self.H = H_new
        self.low_override_r1 = low_override_r1_new
        self.low_override_r2 = low_override_r2_new
        self.vent_counter = vent_counter_new
        
        done = (self.t >= p['num_timeslots'])
        
        if not done:
            self.Occ1 = self.occ1_series[self.t]
            self.Occ2 = self.occ2_series[self.t]
            self.price_previous = self.price_t
            self.price_t = self.price_series[self.t + 1]  # +1 because col0 is prev price
        
        return self._get_state(), cost, done
```

### Evaluation Function

```python
def evaluate_policy(policy_select_fn, price_data, occ1_data, occ2_data, E=100):
    """
    policy_select_fn: callable select_action(state) -> action
    Returns: list of E daily costs
    """
    daily_costs = []
    for i in range(E):
        price_series = price_data.iloc[i].values.tolist()  # 11 values
        occ1_series = occ1_data.iloc[i].values.tolist()    # 10 values
        occ2_series = occ2_data.iloc[i].values.tolist()    # 10 values
        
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
```

### Policies to Evaluate

```python
# 1. Dummy policy
def dummy_select_action(state):
    return {"HeatPowerRoom1": 0, "HeatPowerRoom2": 0, "VentilationON": 0}

# 2. Optimal in Hindsight (Task 1 - needs full day data, used offline)
# 3. SP policy (Task 3)
# 4. Deterministic lookahead (expected value = single scenario)
# 5. Two-stage SP (special case of Task 3 with L=remaining, S=10, no further branching)
# 6. ADP policy (Task 4)
# 7. Hybrid policy (Task 5)
```

### Plots for Task 6
- **Average daily cost** bar chart comparing all 7 policies
- **Histogram of daily costs** (one histogram per policy, all on same figure or subplots)

---

## Task 7: Distributed Optimization

**File:** `task7_distributed.py`

### Problem Setup
- N=15 stores, each with 2 rooms, 2 heaters
- T=10 hours, no binary variables (ventilation always ON, no overrule controllers)
- Shared constraint: `Σ_n (p_{n,1,t} + p_{n,2,t}) ≤ 45 kW` for each t
- Objective: `min Σ_n Σ_t w_n * ((T_{n,1,t} - 21)² + (T_{n,2,t} - 21)²)` where `w_n = n+1`
- Occupancy: same for all stores, from `Task7Occupancies.csv` (row 0 = room 1, row 1 = room 2)

### Temperature Dynamics (no ventilation binary, v=1 always)
```
T_{n,r,t} = T_{n,r,t-1}
           + 0.6*(T_{n,r',t-1} - T_{n,r,t-1})
           - 0.1*(T_{n,r,t-1} - T_out[t-1])
           + 1.0*p_{n,r,t-1}
           - 0.7*1           ← ventilation always ON
           + 0.02*κ_{r,t-1}
```

### Centralized Problem (for optimal benchmark)
```
min Σ_{n,r,t} w_n * (T_{n,r,t} - 21)²
s.t.
  Temperature dynamics (as above)
  0 ≤ p_{n,r,t} ≤ 3.0  ∀n,r,t
  Σ_n (p_{n,1,t} + p_{n,2,t}) ≤ 45  ∀t
  T_{n,r,0} = 21  ∀n,r
```

Solve with Pyomo + Gurobi to get optimal benchmark value.

### Dual Decomposition Algorithm (from Lecture 11)

**Lagrangian relaxation**: relax the coupling constraint `Σ_n p_{n,t} ≤ 45` with dual variables `λ_t ≥ 0` for each t.

**Lagrangian**:
```
L(p, λ) = Σ_{n,r,t} w_n*(T_{n,r,t}-21)² + Σ_t λ_t*(Σ_n(p_{n,1,t}+p_{n,2,t}) - 45)
```

**Decomposed subproblem per store n** (given λ):
```
min Σ_{r,t} w_n*(T_{n,r,t}-21)² + Σ_t λ_t*(p_{n,1,t} + p_{n,2,t})
s.t. dynamics, 0 ≤ p_{n,r,t} ≤ 3.0
```

**Dual update (subgradient)**:
```
λ_t^{k+1} = max(0, λ_t^k + α * (Σ_n(p_{n,1,t}^k + p_{n,2,t}^k) - 45))
```

### Algorithm Pseudocode
```
ALGORITHM: Dual Decomposition
==============================
INPUT: α (step size), K=100 iterations

Initialize: λ_t = 0 for all t

FOR k = 1..K:
    FOR each store n = 1..15 (in parallel / sequentially):
        Solve subproblem_n(λ^k) → get p_{n,r,t}^k
    
    FOR each t:
        violation_t = Σ_n (p_{n,1,t}^k + p_{n,2,t}^k) - 45
        λ_t^{k+1} = max(0, λ_t^k + α * violation_t)
    
    Compute objective: Σ_{n,r,t} w_n*(T_{n,r,t}^k - 21)²
    Record: objective[k], λ[k], violation[k]

RETURN: objectives, λ history, violation history
```

### Subproblem per store (Pyomo QP)
```python
def solve_store_subproblem(n, lambda_t, params, occ1, occ2):
    """
    Solve store n's QP given current dual variables lambda_t (length T).
    w_n = n + 1 (n is 0-indexed here, so w = n+2 if 1-indexed stores).
    Returns p[r,t] for r in {1,2}, t in {0..9}.
    """
    model = ConcreteModel()
    T_range = range(10)
    R = [1, 2]
    w_n = n + 2  # store 1 has w=2, store 15 has w=16 (1-indexed stores)
    
    model.p = Var(R, T_range, bounds=(0, 3.0))
    model.T_room = Var(R, T_range)
    
    # Temperature dynamics
    # ... (same coefficients as before, v=1 always)
    
    # Objective: weighted squared deviation + dual penalty
    def obj_rule(m):
        return (sum(w_n * (m.T_room[r,t] - 21)**2 for r in R for t in T_range)
                + sum(lambda_t[t] * (m.p[1,t] + m.p[2,t]) for t in T_range))
    model.obj = Objective(rule=obj_rule, sense=minimize)
    
    solver = SolverFactory('gurobi')
    solver.solve(model)
    return {(r,t): value(model.p[r,t]) for r in R for t in T_range}
```

### Step Sizes to Test
```python
alpha_values = [0.001, 0.01, 0.1, 1, 10]
# Adaptive: alpha_k = 5 / (1 + k)
```

### Plots Required
1. **Objective vs iterations** (5 fixed α + 1 adaptive, + horizontal line for optimal)
2. **λ_t evolution** across iterations for each t (10 curves), for each α
3. **Σ_n p_{n,t} - 45 violation** across iterations for each t, for each α

### Notes on Stores Consuming More Energy
- Stores with **higher weight w_n** (higher n) will have **stronger incentive** to maintain temperature → consume more energy
- The dual variables λ_t act as a "price" signal: at optimum, marginal cost equals λ_t for active stores
- Stores with low w_n voluntarily reduce consumption when λ_t rises

---

## General Implementation Notes

### Pyomo + Gurobi Setup
```python
from pyomo.environ import (ConcreteModel, Var, Objective, Constraint, Binary,
                            NonNegativeReals, SolverFactory, value, minimize,
                            ConstraintList, RangeSet)

solver = SolverFactory('gurobi')
solver.options['TimeLimit'] = 10  # seconds
results = solver.solve(model, tee=False)
```

### File Structure to Create
```
task1_milp.py          # Task 1: MILP + evaluation on 100 days
SP_policy.py           # Task 3: Stochastic programming policy
ADP_policy.py          # Task 4: ADP with linear VFA
Hybrid_policy.py       # Task 5: Hybrid SP+ADP
task6_simulation.py    # Task 6: Environment + evaluation of all policies
task7_distributed.py   # Task 7: Distributed optimization
vfa_weights.pkl        # (auto-generated by ADP training)
```

### Policy Execution Time
Each call to `select_action` must complete in **< 15 seconds** (enforced by `v2_Checks.py`). Aim for 5-8 seconds. Tips:
- Reduce scenario count if too slow
- Pre-train VFA offline for ADP
- Use `solver.options['TimeLimit'] = 8`

### Testing Your Policy
```python
from v2_Checks import check_and_sanitize_action

class PolicyWrapper:
    def select_action(self, state):
        return your_select_action(state)

policy = PolicyWrapper()
state = get_fixed_data()  # use as a sample state
state['current_time'] = 0
PowerMax = {1: 3.0, 2: 3.0}
action = check_and_sanitize_action(policy, state, PowerMax)
print(action)
```

---

## Summary Checklist

- [ ] `task1_milp.py`: MILP solved for 100 days, average cost printed, 2-day plots
- [ ] `SP_policy.py`: Multi-stage SP with scenario generation and reduction, `select_action` compliant
- [ ] `ADP_policy.py`: Linear VFA trained offline, 1-step lookahead policy, `select_action` compliant
- [ ] `Hybrid_policy.py`: SP with ADP terminal cost, `select_action` compliant
- [ ] `task6_simulation.py`: Environment + evaluation of all 7 policies + bar chart + histogram
- [ ] `task7_distributed.py`: Centralized benchmark + dual decomposition for 6 step sizes + 3 required plots
- [ ] All policies pass `check_and_sanitize_action` without warnings
