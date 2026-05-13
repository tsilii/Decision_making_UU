import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'given'))

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyomo.environ import (ConcreteModel, Var, Objective, Constraint, Binary,
                            NonNegativeReals, SolverFactory, value, minimize,
                            ConstraintList, RangeSet)
from v2_SystemCharacteristics import get_fixed_data

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')

M = 50   # big-M for temperature constraints
M_H = 200  # big-M for humidity constraint


def build_and_solve_milp(params, lam, kappa1, kappa2, day_idx=None):
    T = params['num_timeslots']
    T_out = params['outdoor_temperature']
    T1_init = params['T1']
    T2_init = params['T2']
    H_init  = params['H']
    p_max   = params['heating_max_power']
    zeta_exch = params['heat_exchange_coeff']
    zeta_conv = params['heating_efficiency_coeff']
    zeta_loss = params['thermal_loss_coeff']
    zeta_cool = params['heat_vent_coeff']
    zeta_occ  = params['heat_occupancy_coeff']
    T_low  = params['temp_min_comfort_threshold']
    T_OK   = params['temp_OK_threshold']
    T_high = params['temp_max_comfort_threshold']
    U_vent = params['vent_min_up_time']
    H_high = params['humidity_threshold']
    P_vent = params['ventilation_power']
    eta_occ  = params['humidity_occupancy_coeff']
    eta_vent = params['humidity_vent_coeff']
    u_r1_init = params['low_override_r1']
    u_r2_init = params['low_override_r2']

    Ts = range(T)
    Rs = [1, 2]

    model = ConcreteModel()

    model.p     = Var(Rs, Ts, bounds=(0, p_max))
    model.T_room = Var(Rs, Ts)
    model.H     = Var(Ts)
    model.v     = Var(Ts, within=Binary)
    model.s     = Var(Ts, within=Binary)
    model.u     = Var(Rs, Ts, within=Binary)
    model.yLow  = Var(Rs, Ts, within=Binary)
    model.yOK   = Var(Rs, Ts, within=Binary)
    model.yHigh = Var(Rs, Ts, within=Binary)

    # Objective
    def obj_rule(m):
        return sum(lam[t] * (P_vent * m.v[t] + m.p[1, t] + m.p[2, t]) for t in Ts)
    model.obj = Objective(rule=obj_rule, sense=minimize)

    model.cons = ConstraintList()

    kappa = {1: kappa1, 2: kappa2}
    T_init = {1: T1_init, 2: T2_init}
    other  = {1: 2, 2: 1}

    for r in Rs:
        # Initial temperature
        model.cons.add(model.T_room[r, 0] == T_init[r])
        # Temperature dynamics t >= 1
        for t in range(1, T):
            model.cons.add(
                model.T_room[r, t] ==
                model.T_room[r, t-1]
                + zeta_exch * (model.T_room[other[r], t-1] - model.T_room[r, t-1])
                - zeta_loss * (model.T_room[r, t-1] - T_out[t-1])
                + zeta_conv * model.p[r, t-1]
                - zeta_cool * model.v[t-1]
                + zeta_occ  * kappa[r][t-1]
            )

    # Humidity initial + dynamics
    model.cons.add(model.H[0] == H_init)
    for t in range(1, T):
        model.cons.add(
            model.H[t] == model.H[t-1]
            + eta_occ * (kappa[1][t-1] + kappa[2][t-1])
            - eta_vent * model.v[t-1]
        )

    for r in Rs:
        for t in Ts:
            # Detect T > T_high
            model.cons.add(model.T_room[r, t] >= T_high - M * (1 - model.yHigh[r, t]))
            model.cons.add(model.T_room[r, t] <= T_high + M * model.yHigh[r, t])
            # Force heater OFF when too hot
            model.cons.add(model.p[r, t] <= p_max * (1 - model.yHigh[r, t]))

            # Detect T < T_low
            model.cons.add(model.T_room[r, t] <= T_low + M * (1 - model.yLow[r, t]))
            model.cons.add(model.T_room[r, t] >= T_low - M * model.yLow[r, t])

            # Detect T > T_OK
            model.cons.add(model.T_room[r, t] >= T_OK - M * (1 - model.yOK[r, t]))
            model.cons.add(model.T_room[r, t] <= T_OK + M * model.yOK[r, t])

            # Trigger overrule if T < T_low
            model.cons.add(model.u[r, t] >= model.yLow[r, t])

            # Force heater to max when overrule active
            model.cons.add(model.p[r, t] >= p_max * model.u[r, t])

        # Initial overrule
        u_init = u_r1_init if r == 1 else u_r2_init
        model.cons.add(model.u[r, 0] == u_init)

        for t in range(1, T):
            # Overrule persistence
            model.cons.add(model.u[r, t] <= model.u[r, t-1] + model.yLow[r, t])
            # Deactivate overrule when T > T_OK
            model.cons.add(model.u[r, t] >= model.u[r, t-1] - model.yOK[r, t])
            model.cons.add(model.u[r, t] <= 1 - model.yOK[r, t])

    # Ventilation startup detection
    model.cons.add(model.s[0] == model.v[0])
    for t in range(1, T):
        model.cons.add(model.s[t] >= model.v[t] - model.v[t-1])
        model.cons.add(model.s[t] <= model.v[t])
        model.cons.add(model.s[t] <= 1 - model.v[t-1])

    # Minimum up-time
    for t in Ts:
        window = min(U_vent, T - t)
        model.cons.add(
            sum(model.v[tau] for tau in range(t, t + window)) >= window * model.s[t]
        )

    # Humidity-forced ventilation
    for t in Ts:
        model.cons.add(model.H[t] <= H_high + M_H * model.v[t])

    solver = SolverFactory('gurobi')
    solver.options['TimeLimit'] = 10
    results = solver.solve(model, tee=False)

    cost = value(model.obj)
    sol = {
        'T1': [value(model.T_room[1, t]) for t in Ts],
        'T2': [value(model.T_room[2, t]) for t in Ts],
        'H':  [value(model.H[t]) for t in Ts],
        'p1': [value(model.p[1, t]) for t in Ts],
        'p2': [value(model.p[2, t]) for t in Ts],
        'v':  [value(model.v[t]) for t in Ts],
        'lam': lam,
        'u1': [value(model.u[1, t]) for t in Ts],
        'u2': [value(model.u[2, t]) for t in Ts],
    }
    return cost, sol


def plot_day(sol, day_idx, title_prefix=''):
    T = len(sol['T1'])
    ts = range(T)
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    fig.suptitle(f'{title_prefix} Day {day_idx}', fontsize=14)

    ax = axes[0, 0]
    ax.plot(ts, sol['T1'], label='Room 1', marker='o')
    ax.plot(ts, sol['T2'], label='Room 2', marker='s')
    ax.axhline(18, color='blue', linestyle='--', alpha=0.5, label='T_low=18')
    ax.axhline(22, color='green', linestyle='--', alpha=0.5, label='T_OK=22')
    ax.axhline(26, color='red', linestyle='--', alpha=0.5, label='T_high=26')
    ax.set_title('Temperature (°C)'); ax.legend(fontsize=7); ax.grid(True)

    ax = axes[0, 1]
    ax.plot(ts, sol['H'], marker='o', color='purple')
    ax.axhline(70, color='red', linestyle='--', alpha=0.5, label='H_high=70')
    ax.set_title('Humidity (%)'); ax.legend(); ax.grid(True)

    ax = axes[1, 0]
    ax.step(ts, sol['p1'], where='post', label='Room 1', marker='o')
    ax.step(ts, sol['p2'], where='post', label='Room 2', marker='s')
    ax.set_ylim(-0.1, 3.2); ax.set_title('Heating Power (kW)'); ax.legend(); ax.grid(True)

    ax = axes[1, 1]
    ax.step(ts, sol['v'], where='post', color='orange')
    ax.set_ylim(-0.1, 1.2); ax.set_title('Ventilation ON/OFF'); ax.grid(True)

    ax = axes[2, 0]
    ax.plot(ts, sol['lam'], marker='o', color='brown')
    ax.set_title('Price (€/kWh)'); ax.grid(True)

    ax = axes[2, 1]
    ax.step(ts, sol['u1'], where='post', label='Room 1', marker='o')
    ax.step(ts, sol['u2'], where='post', label='Room 2', marker='s')
    ax.set_ylim(-0.1, 1.2); ax.set_title('Low Overrule Active'); ax.legend(); ax.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), f'task1_day{day_idx}.png'), dpi=100)
    plt.close()


def main():
    params = get_fixed_data()
    price_df = pd.read_csv(os.path.join(DATA_DIR, 'v2_PriceData.csv'))
    occ1_df  = pd.read_csv(os.path.join(DATA_DIR, 'OccupancyRoom1.csv'))
    occ2_df  = pd.read_csv(os.path.join(DATA_DIR, 'OccupancyRoom2.csv'))

    N = len(price_df)
    daily_costs = []
    example_days = [0, 1]
    example_sols = {}

    for i in range(N):
        price_row = price_df.iloc[i]
        # cols: "Previous price at the first timeslot", "1".."10"
        lam = [price_row[str(t+1)] for t in range(10)]
        kappa1 = [occ1_df.iloc[i][str(t)] for t in range(10)]
        kappa2 = [occ2_df.iloc[i][str(t)] for t in range(10)]

        cost, sol = build_and_solve_milp(params, lam, kappa1, kappa2, day_idx=i)
        daily_costs.append(cost)
        if i in example_days:
            example_sols[i] = sol
        if (i + 1) % 10 == 0:
            print(f'  Day {i+1}/{N}, cost={cost:.2f}')

    avg = np.mean(daily_costs)
    print(f'\nTask 1 — Average daily cost over {N} days: {avg:.4f}')

    for day_idx, sol in example_sols.items():
        plot_day(sol, day_idx, title_prefix='Task1 Optimal-in-Hindsight')

    return avg, daily_costs


if __name__ == '__main__':
    main()
