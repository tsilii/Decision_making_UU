import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'given'))

import matplotlib
matplotlib.use('Agg')

import numpy as np
from pyomo.environ import (ConcreteModel, Var, Objective, Binary,
                            SolverFactory, value, minimize, ConstraintList)
from v2_SystemCharacteristics import get_fixed_data
from SP_policy import generate_scenarios, reduce_scenarios
import ADP_policy as adp

_params = get_fixed_data()
M   = 50
M_H = 200


def solve_hybrid_milp(state, scenarios, probs, L):
    p = _params
    p_max     = p['heating_max_power']
    zeta_exch = p['heat_exchange_coeff']
    zeta_conv = p['heating_efficiency_coeff']
    zeta_loss = p['thermal_loss_coeff']
    zeta_cool = p['heat_vent_coeff']
    zeta_occ  = p['heat_occupancy_coeff']
    T_low  = p['temp_min_comfort_threshold']
    T_OK   = p['temp_OK_threshold']
    T_high = p['temp_max_comfort_threshold']
    U_vent = p['vent_min_up_time']
    H_high = p['humidity_threshold']
    P_vent = p['ventilation_power']
    eta_occ  = p['humidity_occupancy_coeff']
    eta_vent = p['humidity_vent_coeff']

    S     = len(scenarios)
    Rs    = [1, 2]
    t_now = state['current_time']
    lam0  = state['price_t']
    T1_0, T2_0, H_0 = state['T1'], state['T2'], state['H']
    occ1_0, occ2_0  = state['Occ1'], state['Occ2']
    vc    = state['vent_counter']
    lov1  = state['low_override_r1']
    lov2  = state['low_override_r2']

    model = ConcreteModel()
    model.p1_0 = Var(bounds=(0, p_max))
    model.p2_0 = Var(bounds=(0, p_max))
    model.v_0  = Var(within=Binary)

    if vc > 0 and vc < U_vent:
        model.v_0.fix(1)
    if lov1:
        model.p1_0.fix(p_max)
    elif T1_0 > T_high:
        model.p1_0.fix(0.0)
    if lov2:
        model.p2_0.fix(p_max)
    elif T2_0 > T_high:
        model.p2_0.fix(0.0)

    if L <= 1:
        model.obj = Objective(
            expr=lam0 * (P_vent * model.v_0 + model.p1_0 + model.p2_0),
            sense=minimize)
        SolverFactory('gurobi').solve(model, tee=False)
        return value(model.p1_0), value(model.p2_0), int(value(model.v_0) > 0.5)

    stages = range(1, L)

    model.p  = Var(Rs, range(S), stages, bounds=(0, p_max))
    model.v  = Var(range(S), stages, within=Binary)
    model.s  = Var(range(S), stages, within=Binary)
    model.Tr = Var(Rs, range(S), stages)
    model.Hv = Var(range(S), stages)
    model.u  = Var(Rs, range(S), stages, within=Binary)
    model.yL = Var(Rs, range(S), stages, within=Binary)
    model.yO = Var(Rs, range(S), stages, within=Binary)
    model.yH = Var(Rs, range(S), stages, within=Binary)

    model.cons = ConstraintList()
    other    = {1: 2, 2: 1}
    T_init   = {1: T1_0,   2: T2_0}
    occ_init = {1: occ1_0, 2: occ2_0}
    u_init   = {1: lov1,   2: lov2}

    for si in range(S):
        scen = scenarios[si]

        # Tr[r, si, 1] = result of stage-0 action
        T_out_0 = p['outdoor_temperature'][min(t_now, 9)]
        for r in Rs:
            p_r_0 = model.p1_0 if r == 1 else model.p2_0
            model.cons.add(
                model.Tr[r, si, 1] ==
                T_init[r]
                + zeta_exch * (T_init[other[r]] - T_init[r])
                - zeta_loss * (T_init[r] - T_out_0)
                + zeta_conv * p_r_0
                - zeta_cool * model.v_0
                + zeta_occ  * occ_init[r]
            )
        model.cons.add(
            model.Hv[si, 1] ==
            H_0 + eta_occ * (occ1_0 + occ2_0) - eta_vent * model.v_0
        )

        # Tr[r, si, tau] for tau >= 2: result of stage-(tau-1) action
        for tau in range(2, L):
            k1 = scen['occ1'][tau - 2]
            k2 = scen['occ2'][tau - 2]
            t_idx = min(t_now + tau - 1, 9)
            T_out_tau = p['outdoor_temperature'][t_idx]
            for r in Rs:
                occ_r = k1 if r == 1 else k2
                model.cons.add(
                    model.Tr[r, si, tau] ==
                    model.Tr[r, si, tau - 1]
                    + zeta_exch * (model.Tr[other[r], si, tau - 1] - model.Tr[r, si, tau - 1])
                    - zeta_loss * (model.Tr[r, si, tau - 1] - T_out_tau)
                    + zeta_conv * model.p[r, si, tau - 1]
                    - zeta_cool * model.v[si, tau - 1]
                    + zeta_occ  * occ_r
                )
            model.cons.add(
                model.Hv[si, tau] ==
                model.Hv[si, tau - 1]
                + eta_occ * (k1 + k2)
                - eta_vent * model.v[si, tau - 1]
            )

        for tau in stages:
            for r in Rs:
                model.cons.add(model.Tr[r, si, tau] >= T_high - M * (1 - model.yH[r, si, tau]))
                model.cons.add(model.Tr[r, si, tau] <= T_high + M * model.yH[r, si, tau])
                model.cons.add(model.p[r, si, tau] <= p_max * (1 - model.yH[r, si, tau]))

                model.cons.add(model.Tr[r, si, tau] <= T_low + M * (1 - model.yL[r, si, tau]))
                model.cons.add(model.Tr[r, si, tau] >= T_low - M * model.yL[r, si, tau])

                model.cons.add(model.Tr[r, si, tau] >= T_OK - M * (1 - model.yO[r, si, tau]))
                model.cons.add(model.Tr[r, si, tau] <= T_OK + M * model.yO[r, si, tau])

                model.cons.add(model.u[r, si, tau] >= model.yL[r, si, tau])
                model.cons.add(model.p[r, si, tau] >= p_max * model.u[r, si, tau])

                u_prev = u_init[r] if tau == 1 else model.u[r, si, tau - 1]
                model.cons.add(model.u[r, si, tau] <= u_prev + model.yL[r, si, tau])
                model.cons.add(model.u[r, si, tau] >= u_prev - model.yO[r, si, tau])
                model.cons.add(model.u[r, si, tau] <= 1 - model.yO[r, si, tau])

            model.cons.add(model.Hv[si, tau] <= H_high + M_H * model.v[si, tau])

        model.cons.add(model.s[si, 1] >= model.v[si, 1] - model.v_0)
        model.cons.add(model.s[si, 1] <= model.v[si, 1])
        model.cons.add(model.s[si, 1] <= 1 - model.v_0)
        for tau in range(2, L):
            model.cons.add(model.s[si, tau] >= model.v[si, tau] - model.v[si, tau - 1])
            model.cons.add(model.s[si, tau] <= model.v[si, tau])
            model.cons.add(model.s[si, tau] <= 1 - model.v[si, tau - 1])

        for tau in stages:
            window = min(U_vent, L - tau)
            if window > 0:
                vs = [model.v[si, tt] for tt in range(tau, tau + window) if tt < L]
                if vs:
                    model.cons.add(sum(vs) >= window * model.s[si, tau])

        remaining_on = max(0, U_vent - vc) if vc > 0 else 0
        for tau in stages:
            if tau < remaining_on:
                model.v[si, tau].fix(1)

    # ADP terminal value at t_now + L (linear in state vars to keep MILP linear)
    t_terminal = min(t_now + L, 9)
    theta_term = adp.theta[t_terminal]

    def obj_rule(m):
        first = lam0 * (P_vent * m.v_0 + m.p1_0 + m.p2_0)
        second = sum(
            probs[si] * scenarios[si]['price'][tau - 1] * (
                P_vent * m.v[si, tau] + m.p[1, si, tau] + m.p[2, si, tau])
            for si in range(S) for tau in stages
        )
        # Terminal VFA: use only the linear features (T_avg, H, price, occ, time_rem)
        # to keep the objective linear in MILP variables.
        # features = [1, T_avg, T_min, max(0,18-T_min), max(0,T_max-26),
        #             H, max(0,H-70), price, price_trend, occ_total, time_rem]
        t_last = L - 1   # last stage index in the lookahead
        t_rem  = max(0, 9 - t_terminal)
        terminal = 0.0
        for si in range(S):
            scen = scenarios[si]
            T1_last = m.Tr[1, si, t_last] if t_last >= 1 else T1_0
            T2_last = m.Tr[2, si, t_last] if t_last >= 1 else T2_0
            H_last  = m.Hv[si, t_last]    if t_last >= 1 else H_0
            lam_last = scen['price'][t_last - 1] if t_last >= 1 else lam0
            occ_last = ((scen['occ1'][t_last - 1] if t_last >= 1 else occ1_0) +
                        (scen['occ2'][t_last - 1] if t_last >= 1 else occ2_0))
            T_avg_last = (T1_last + T2_last) / 2.0
            lin_val = (theta_term[0]
                       + theta_term[1] * T_avg_last
                       + theta_term[5] * H_last
                       + theta_term[7] * lam_last
                       + theta_term[9] * occ_last
                       + theta_term[10] * t_rem)
            terminal += probs[si] * lin_val
        return first + second + terminal

    model.obj = Objective(rule=obj_rule, sense=minimize)

    solver = SolverFactory('gurobi')
    solver.options['TimeLimit'] = 8
    solver.solve(model, tee=False)

    return value(model.p1_0), value(model.p2_0), int(value(model.v_0) > 0.5)


def select_action(state):
    t = state['current_time']
    L = min(3, 10 - t)
    if L <= 0:
        return {"HeatPowerRoom1": 0, "HeatPowerRoom2": 0, "VentilationON": 0}

    scenarios = generate_scenarios(state, L, S=20)
    scenarios, probs = reduce_scenarios(scenarios, S_reduced=10)
    p1, p2, v = solve_hybrid_milp(state, scenarios, probs, L)

    return {
        "HeatPowerRoom1": float(p1) if p1 is not None else 0.0,
        "HeatPowerRoom2": float(p2) if p2 is not None else 0.0,
        "VentilationON":  int(v)   if v  is not None else 0,
    }
