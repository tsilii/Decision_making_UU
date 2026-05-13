import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'given'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyomo.environ import (ConcreteModel, Var, Objective, Constraint,
                            SolverFactory, value, minimize, ConstraintList)
from DataTask7 import fetch_data

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')

N_STORES = 15
T        = 10


def load_task7_occ():
    df = pd.read_csv(os.path.join(DATA_DIR, 'Task7Occupancies.csv'), header=0)
    # Two rows: row 0 = room 1, row 1 = room 2; cols 0-9 plus a label column
    occ1 = df.iloc[0, :10].values.astype(float)
    occ2 = df.iloc[1, :10].values.astype(float)
    return occ1, occ2


def build_store_subproblem(n, lambda_t, params, occ1, occ2):
    """
    QP for store n (0-indexed → w_n = n+2).
    Returns solved Pyomo model.
    """
    T_range = range(T)
    Rs = [1, 2]
    w_n = n + 2
    T_out  = params['outdoor_temperature']
    p_max  = params['heating_max_power']
    zeta_exch = params['heat_exchange_coeff']
    zeta_conv = params['heating_efficiency_coeff']
    zeta_loss = params['thermal_loss_coeff']
    zeta_cool = params['heat_vent_coeff']   # ventilation always ON → v=1
    zeta_occ  = params['heat_occupancy_coeff']
    T_init    = params['initial_temperature']
    kappa = {1: occ1, 2: occ2}

    model = ConcreteModel()
    model.p     = Var(Rs, T_range, bounds=(0, p_max))
    model.T_room = Var(Rs, T_range)

    model.cons = ConstraintList()
    other = {1: 2, 2: 1}

    for r in Rs:
        model.cons.add(model.T_room[r, 0] == T_init)
        for t in range(1, T):
            model.cons.add(
                model.T_room[r, t] ==
                model.T_room[r, t-1]
                + zeta_exch * (model.T_room[other[r], t-1] - model.T_room[r, t-1])
                - zeta_loss * (model.T_room[r, t-1] - T_out[t-1])
                + zeta_conv * model.p[r, t-1]
                - zeta_cool * 1           # ventilation always ON
                + zeta_occ * kappa[r][t-1]
            )

    def obj_rule(m):
        comfort = sum(w_n * (m.T_room[r, t] - 21.0)**2
                      for r in Rs for t in T_range)
        dual_penalty = sum(lambda_t[t] * (m.p[1, t] + m.p[2, t])
                           for t in T_range)
        return comfort + dual_penalty

    model.obj = Objective(rule=obj_rule, sense=minimize)

    solver = SolverFactory('gurobi')
    solver.options['TimeLimit'] = 10
    solver.solve(model, tee=False)

    return {(r, t): value(model.p[r, t]) for r in Rs for t in T_range}


def compute_temperatures(p_vals, n, params, occ1, occ2):
    """Forward-simulate temperatures given p_vals for store n."""
    T_out  = params['outdoor_temperature']
    zeta_exch = params['heat_exchange_coeff']
    zeta_conv = params['heating_efficiency_coeff']
    zeta_loss = params['thermal_loss_coeff']
    zeta_cool = params['heat_vent_coeff']
    zeta_occ  = params['heat_occupancy_coeff']
    T_init    = params['initial_temperature']
    kappa = {1: occ1, 2: occ2}
    other = {1: 2, 2: 1}

    T_room = {(r, 0): T_init for r in [1, 2]}
    for t in range(1, T):
        for r in [1, 2]:
            T_room[r, t] = (
                T_room[r, t-1]
                + zeta_exch * (T_room[other[r], t-1] - T_room[r, t-1])
                - zeta_loss * (T_room[r, t-1] - T_out[t-1])
                + zeta_conv * p_vals[(r, t-1)]
                - zeta_cool * 1
                + zeta_occ  * kappa[r][t-1]
            )
    return T_room


def solve_centralized(params, occ1, occ2):
    """Centralized QP benchmark with coupling constraint."""
    T_range = range(T)
    Rs = [1, 2]
    T_out  = params['outdoor_temperature']
    p_max  = params['heating_max_power']
    zeta_exch = params['heat_exchange_coeff']
    zeta_conv = params['heating_efficiency_coeff']
    zeta_loss = params['thermal_loss_coeff']
    zeta_cool = params['heat_vent_coeff']
    zeta_occ  = params['heat_occupancy_coeff']
    T_init    = params['initial_temperature']
    P_mall    = params['P_mall']
    kappa = {1: occ1, 2: occ2}

    model = ConcreteModel()
    ns = range(N_STORES)
    model.p     = Var(ns, Rs, T_range, bounds=(0, p_max))
    model.T_room = Var(ns, Rs, T_range)

    model.cons = ConstraintList()
    other = {1: 2, 2: 1}

    for n in ns:
        w_n = n + 2
        for r in Rs:
            model.cons.add(model.T_room[n, r, 0] == T_init)
            for t in range(1, T):
                model.cons.add(
                    model.T_room[n, r, t] ==
                    model.T_room[n, r, t-1]
                    + zeta_exch * (model.T_room[n, other[r], t-1] - model.T_room[n, r, t-1])
                    - zeta_loss * (model.T_room[n, r, t-1] - T_out[t-1])
                    + zeta_conv * model.p[n, r, t-1]
                    - zeta_cool * 1
                    + zeta_occ  * kappa[r][t-1]
                )

    # Coupling constraint
    for t in T_range:
        model.cons.add(
            sum(model.p[n, 1, t] + model.p[n, 2, t] for n in ns) <= P_mall
        )

    def obj_rule(m):
        return sum((n + 2) * (m.T_room[n, r, t] - 21.0)**2
                   for n in ns for r in Rs for t in T_range)

    model.obj = Objective(rule=obj_rule, sense=minimize)

    solver = SolverFactory('gurobi')
    solver.options['TimeLimit'] = 60
    results = solver.solve(model, tee=False)
    return value(model.obj)


def dual_decomposition(params, occ1, occ2, alpha, K=100):
    """
    Subgradient dual decomposition.
    Returns: (objectives, lambda_history, violation_history)
    """
    lambda_t = np.zeros(T)
    objectives   = []
    lambda_hist  = []
    violation_hist = []

    for k in range(K):
        # Solve each store subproblem
        all_p = {}
        for n in range(N_STORES):
            all_p[n] = build_store_subproblem(n, lambda_t, params, occ1, occ2)

        # Compute objective and temperatures
        obj_val = 0.0
        for n in range(N_STORES):
            w_n = n + 2
            T_room = compute_temperatures(all_p[n], n, params, occ1, occ2)
            for r in [1, 2]:
                for t in range(T):
                    obj_val += w_n * (T_room[r, t] - 21.0)**2

        # Compute violation
        violation = np.array([
            sum(all_p[n][(1, t)] + all_p[n][(2, t)] for n in range(N_STORES)) - params['P_mall']
            for t in range(T)
        ])

        # Dual update
        lambda_t = np.maximum(0, lambda_t + alpha * violation)

        objectives.append(obj_val)
        lambda_hist.append(lambda_t.copy())
        violation_hist.append(violation.copy())

    return objectives, lambda_hist, violation_hist


def main():
    params = fetch_data()
    occ1, occ2 = load_task7_occ()

    print('Solving centralized benchmark...')
    optimal_obj = solve_centralized(params, occ1, occ2)
    print(f'  Centralized optimal objective: {optimal_obj:.4f}')

    K = 100
    alpha_fixed  = [0.001, 0.01, 0.1, 1.0, 10.0]
    alpha_labels = ['α=0.001', 'α=0.01', 'α=0.1', 'α=1', 'α=10', 'α adaptive']

    all_objectives  = {}
    all_lambda_hist = {}
    all_violation   = {}

    for alpha in alpha_fixed:
        label = f'α={alpha}'
        print(f'Running dual decomposition {label}...')
        objs, lhist, vhist = dual_decomposition(params, occ1, occ2, alpha, K=K)
        all_objectives[label]  = objs
        all_lambda_hist[label] = lhist
        all_violation[label]   = vhist

    # Adaptive step: alpha_k = 5 / (1 + k)
    print('Running dual decomposition α adaptive...')
    T_range = range(T)
    Rs = [1, 2]
    lambda_t = np.zeros(T)
    objs_adapt, lhist_adapt, vhist_adapt = [], [], []
    for k in range(K):
        alpha_k = 5.0 / (1 + k)
        all_p = {}
        for n in range(N_STORES):
            all_p[n] = build_store_subproblem(n, lambda_t, params, occ1, occ2)
        obj_val = 0.0
        for n in range(N_STORES):
            w_n = n + 2
            T_room = compute_temperatures(all_p[n], n, params, occ1, occ2)
            for r in Rs:
                for t in T_range:
                    obj_val += w_n * (T_room[r, t] - 21.0)**2
        violation = np.array([
            sum(all_p[n][(1, t)] + all_p[n][(2, t)] for n in range(N_STORES)) - params['P_mall']
            for t in T_range
        ])
        lambda_t = np.maximum(0, lambda_t + alpha_k * violation)
        objs_adapt.append(obj_val)
        lhist_adapt.append(lambda_t.copy())
        vhist_adapt.append(violation.copy())

    all_objectives['α adaptive']  = objs_adapt
    all_lambda_hist['α adaptive'] = lhist_adapt
    all_violation['α adaptive']   = vhist_adapt

    iters = range(1, K + 1)

    # --- Plot 1: Objective vs iterations ---
    fig, ax = plt.subplots(figsize=(10, 5))
    for label in alpha_labels:
        ax.plot(iters, all_objectives[label], label=label)
    ax.axhline(optimal_obj, color='black', linestyle='--', linewidth=2, label='Centralized optimal')
    ax.set_xlabel('Iteration'); ax.set_ylabel('Objective')
    ax.set_title('Dual Decomposition: Objective vs Iterations')
    ax.legend(); ax.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), 'task7_objectives.png'), dpi=100)
    plt.close()

    # --- Plot 2: λ_t evolution for each α ---
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()
    for idx, label in enumerate(alpha_labels):
        ax = axes[idx]
        lhist = np.array(all_lambda_hist[label])
        for t in range(T):
            ax.plot(iters, lhist[:, t], label=f't={t}', alpha=0.8)
        ax.set_title(f'λ_t evolution ({label})', fontsize=9)
        ax.set_xlabel('Iteration'); ax.set_ylabel('λ_t')
        ax.legend(fontsize=6, ncol=2); ax.grid(True)
    plt.suptitle('Dual Variable Evolution per Step Size', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), 'task7_lambda.png'), dpi=100)
    plt.close()

    # --- Plot 3: Coupling constraint violation ---
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()
    for idx, label in enumerate(alpha_labels):
        ax = axes[idx]
        vhist = np.array(all_violation[label])
        for t in range(T):
            ax.plot(iters, vhist[:, t], label=f't={t}', alpha=0.8)
        ax.axhline(0, color='black', linestyle='--', linewidth=1)
        ax.set_title(f'Violation Σp - 45 ({label})', fontsize=9)
        ax.set_xlabel('Iteration'); ax.set_ylabel('Violation (kW)')
        ax.legend(fontsize=6, ncol=2); ax.grid(True)
    plt.suptitle('Coupling Constraint Violation per Step Size', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), 'task7_violations.png'), dpi=100)
    plt.close()

    print(f'\nTask 7 complete. Centralized optimal: {optimal_obj:.4f}')
    print('Plots saved.')


if __name__ == '__main__':
    main()
