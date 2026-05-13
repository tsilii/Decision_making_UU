import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'given'))

import matplotlib
matplotlib.use('Agg')

import numpy as np
from sklearn.cluster import KMeans
from pyomo.environ import (ConcreteModel, Var, Objective, Binary,
                            SolverFactory, value, minimize, ConstraintList)
from v2_SystemCharacteristics import get_fixed_data
from OccupancyProcessRestaurant import next_occupancy_levels
from PriceProcessRestaurant import price_model

_params = get_fixed_data()
M   = 50
M_H = 200

# Binary variables per scenario per stage: v, s, u[2], yL[2], yO[2], yH[2] = 10
BINARIES_PER_SCENARIO_PER_STAGE = 10


# ---------------------------------------------------------------------------
# Scenario generation & reduction  (used by Hybrid and Two-stage SP)
# ---------------------------------------------------------------------------

def generate_scenarios(state, L, S=10000):
    """Generate S scenarios via Monte Carlo simulation."""
    scenarios = []
    for _ in range(S):
        scen = {'price': [], 'occ1': [], 'occ2': []}
        p_curr = state['price_t']
        p_prev = state['price_previous']
        o1, o2 = state['Occ1'], state['Occ2']
        for _ in range(L):
            p_next = price_model(p_curr, p_prev)
            o1_next, o2_next = next_occupancy_levels(o1, o2)
            scen['price'].append(p_next)
            scen['occ1'].append(o1_next)
            scen['occ2'].append(o2_next)
            p_prev, p_curr = p_curr, p_next
            o1, o2 = o1_next, o2_next
        scenarios.append(scen)
    return scenarios


def affordable_scenarios(L):
    """Ω = floor(1000 / (binaries_per_stage * L)), capped at a practical minimum."""
    omega = max(2, int(1000 // (BINARIES_PER_SCENARIO_PER_STAGE * L)))
    return omega


def reduce_scenarios(scenarios, S_reduced=None, L=None):
    """
    Reduce to S_reduced representative scenarios using k-means clustering.
    Probabilities are set proportional to cluster sizes.
    If S_reduced is None, derive it from the affordability formula using L.
    """
    if L is not None and S_reduced is None:
        S_reduced = affordable_scenarios(L)

    if len(scenarios) <= S_reduced:
        return scenarios, [1.0 / len(scenarios)] * len(scenarios)

    # Feature matrix: price path for each scenario (main cost driver)
    vecs = np.array([s['price'] for s in scenarios])

    km = KMeans(n_clusters=S_reduced, n_init=5, random_state=0)
    labels = km.fit_predict(vecs)

    # For each cluster pick the scenario closest to the centroid
    rep_scenarios = []
    probs = []
    for k in range(S_reduced):
        mask = np.where(labels == k)[0]
        if len(mask) == 0:
            continue
        centroid = km.cluster_centers_[k]
        dists = np.linalg.norm(vecs[mask] - centroid, axis=1)
        rep_idx = mask[np.argmin(dists)]
        rep_scenarios.append(scenarios[rep_idx])
        probs.append(len(mask) / len(scenarios))

    return rep_scenarios, probs


# ---------------------------------------------------------------------------
# Scenario tree for 3-stage SP
# ---------------------------------------------------------------------------

def generate_scenario_tree(state, L, S1=5, S2=3):
    """
    Returns a list of S1 first-stage branches, each containing S2 second-stage
    continuations.

    tree[s1] = {
        'price1':  price at step 1  (scalar),
        'occ1_1':  occupancy room1 at step 1 (scalar),
        'occ2_1':  occupancy room2 at step 1 (scalar),
        'branches': list of S2 dicts, each {
            'price': [L-1 values for steps 1..L-1],
            'occ1':  [L-1 values],
            'occ2':  [L-1 values],
        }
    }
    Step indices in branches[s2]: index 0 = step 1, index 1 = step 2, ...
    """
    tree = []
    for _ in range(S1):
        p_curr = state['price_t']
        p_prev = state['price_previous']
        o1, o2 = state['Occ1'], state['Occ2']

        # First-stage realisation
        p1     = price_model(p_curr, p_prev)
        o1_1, o2_1 = next_occupancy_levels(o1, o2)

        branches = []
        for _ in range(S2):
            scen = {'price': [p1], 'occ1': [o1_1], 'occ2': [o2_1]}
            p_c, p_p = p1, p_curr
            oc1, oc2 = o1_1, o2_1
            for _ in range(L - 2):   # steps 2 .. L-1
                p_n = price_model(p_c, p_p)
                o1_n, o2_n = next_occupancy_levels(oc1, oc2)
                scen['price'].append(p_n)
                scen['occ1'].append(o1_n)
                scen['occ2'].append(o2_n)
                p_p, p_c = p_c, p_n
                oc1, oc2 = o1_n, o2_n
            branches.append(scen)

        tree.append({
            'price1': p1,
            'occ1_1': o1_1,
            'occ2_1': o2_1,
            'branches': branches,
        })
    return tree


# ---------------------------------------------------------------------------
# 3-stage stochastic MILP
# ---------------------------------------------------------------------------

def solve_multistage_milp(state, tree, S1, S2, L):
    """
    3-stage rolling-horizon MILP.

    Decision stages:
      stage 0  (here-and-now): p1_0, p2_0, v_0          — 1 decision
      stage 1  (per s1):        p1_1[s1], p2_1[s1], v_1[s1]  — S1 decisions
      stage 2+ (per s1,s2):     p[r,s1,s2,tau], v[s1,s2,tau] for tau in 2..L-1

    Temperature variable Tr[r, s1, s2, tau] = temp ENTERING stage tau:
      tau=1: T_init + dynamics(p1_0, v_0, occ_init)        [same for all (s1,s2)]
      tau=2: Tr[r,s1,s2,1] + dynamics(p1_1[s1],v_1[s1], tree[s1].occ_1)
             [same for all s2 under s1]
      tau>=3: Tr[...tau-1] + dynamics(p[r,s1,s2,tau-1], v[s1,s2,tau-1], scen_occ)
    """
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

    Rs    = [1, 2]
    other = {1: 2, 2: 1}
    t_now = state['current_time']
    lam0  = state['price_t']
    T1_0, T2_0, H_0 = state['T1'], state['T2'], state['H']
    occ1_0, occ2_0  = state['Occ1'], state['Occ2']
    vc    = state['vent_counter']
    lov1  = state['low_override_r1']
    lov2  = state['low_override_r2']
    T_init   = {1: T1_0,   2: T2_0}
    occ_init = {1: occ1_0, 2: occ2_0}
    u_init   = {1: lov1,   2: lov2}

    model = ConcreteModel()

    # ---- Stage-0 variables (here-and-now) ----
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

    # ---- Stage-1 variables (per s1, non-anticipative across s2) ----
    model.p1_1 = Var(range(S1), bounds=(0, p_max))
    model.p2_1 = Var(range(S1), bounds=(0, p_max))
    model.v_1  = Var(range(S1), within=Binary)
    model.s_1  = Var(range(S1), within=Binary)   # ventilation startup at stage 1

    # ---- Stage-2+ variables (per (s1,s2), tau=2..L-1) ----
    leaf_stages = range(2, L)   # may be empty if L<=2

    if L > 2:
        model.p2p  = Var(Rs, range(S1), range(S2), leaf_stages, bounds=(0, p_max))
        model.v2p  = Var(range(S1), range(S2), leaf_stages, within=Binary)
        model.s2p  = Var(range(S1), range(S2), leaf_stages, within=Binary)
        model.u2p  = Var(Rs, range(S1), range(S2), leaf_stages, within=Binary)
        model.yL2p = Var(Rs, range(S1), range(S2), leaf_stages, within=Binary)
        model.yO2p = Var(Rs, range(S1), range(S2), leaf_stages, within=Binary)
        model.yH2p = Var(Rs, range(S1), range(S2), leaf_stages, within=Binary)

    # Temperature at tau=1 (result of stage-0 action) — same for all (s1,s2)
    # We use a single Var Tr1[r] for tau=1
    model.Tr1 = Var(Rs)
    # Humidity at tau=1 — same for all (s1,s2)
    model.Hv1 = Var()

    # Temp/humidity at tau=2 (result of stage-1 action) — one per s1
    if L > 2:
        model.Tr2 = Var(Rs, range(S1))
        model.Hv2 = Var(range(S1))

    # Temp/humidity entering stage tau>=3 — one per (s1,s2)
    if L > 3:
        model.Tr3p = Var(Rs, range(S1), range(S2), range(3, L))
        model.Hv3p = Var(range(S1), range(S2), range(3, L))

    # Stage-1 overrule (per s1) at tau=1
    model.u1  = Var(Rs, range(S1), within=Binary)
    model.yL1 = Var(Rs, range(S1), within=Binary)
    model.yO1 = Var(Rs, range(S1), within=Binary)
    model.yH1 = Var(Rs, range(S1), within=Binary)

    model.cons = ConstraintList()

    T_out_0 = p['outdoor_temperature'][min(t_now, 9)]

    # ---- Tr1 = result of stage-0 action ----
    for r in Rs:
        p_r_0 = model.p1_0 if r == 1 else model.p2_0
        model.cons.add(
            model.Tr1[r] ==
            T_init[r]
            + zeta_exch * (T_init[other[r]] - T_init[r])
            - zeta_loss * (T_init[r] - T_out_0)
            + zeta_conv * p_r_0
            - zeta_cool * model.v_0
            + zeta_occ  * occ_init[r]
        )
    model.cons.add(
        model.Hv1 ==
        H_0 + eta_occ * (occ1_0 + occ2_0) - eta_vent * model.v_0
    )

    # ---- Stage-1 overrule constraints (at tau=1) ----
    for s1 in range(S1):
        occ1_s1 = tree[s1]['occ1_1']
        occ2_s1 = tree[s1]['occ2_1']
        T_out_1 = p['outdoor_temperature'][min(t_now + 1, 9)]
        p1_1_var = model.p1_1[s1]
        p2_1_var = model.p2_1[s1]

        for r in Rs:
            # Detect T > T_high at tau=1
            model.cons.add(model.Tr1[r] >= T_high - M * (1 - model.yH1[r, s1]))
            model.cons.add(model.Tr1[r] <= T_high + M * model.yH1[r, s1])
            p_r_1 = p1_1_var if r == 1 else p2_1_var
            model.cons.add(p_r_1 <= p_max * (1 - model.yH1[r, s1]))

            # Detect T < T_low at tau=1
            model.cons.add(model.Tr1[r] <= T_low + M * (1 - model.yL1[r, s1]))
            model.cons.add(model.Tr1[r] >= T_low - M * model.yL1[r, s1])

            # Detect T > T_OK at tau=1
            model.cons.add(model.Tr1[r] >= T_OK - M * (1 - model.yO1[r, s1]))
            model.cons.add(model.Tr1[r] <= T_OK + M * model.yO1[r, s1])

            # Overrule logic
            model.cons.add(model.u1[r, s1] >= model.yL1[r, s1])
            model.cons.add(p_r_1 >= p_max * model.u1[r, s1])
            model.cons.add(model.u1[r, s1] <= u_init[r] + model.yL1[r, s1])
            model.cons.add(model.u1[r, s1] >= u_init[r] - model.yO1[r, s1])
            model.cons.add(model.u1[r, s1] <= 1 - model.yO1[r, s1])

        # Humidity forced ventilation at tau=1
        model.cons.add(model.Hv1 <= H_high + M_H * model.v_1[s1])

        # Ventilation startup at tau=1
        model.cons.add(model.s_1[s1] >= model.v_1[s1] - model.v_0)
        model.cons.add(model.s_1[s1] <= model.v_1[s1])
        model.cons.add(model.s_1[s1] <= 1 - model.v_0)

        # Min up-time for ventilation started at tau=1
        # v_1[s1] must stay ON for U_vent steps; cross-branch enforcement done per (s1,s2) below
        if L > 2:
            for s2 in range(S2):
                window = min(U_vent, L - 1)
                future_vs = [model.v_1[s1]] + [
                    model.v2p[s1, s2, tt] for tt in range(2, 1 + window) if tt < L
                ]
                if future_vs:
                    model.cons.add(sum(future_vs) >= len(future_vs) * model.s_1[s1])

        # Remaining mandatory ON from vent_counter
        remaining_on = max(0, U_vent - vc) if vc > 0 else 0
        if remaining_on >= 1:
            model.v_1[s1].fix(1)

        # ---- Tr2[r, s1] = result of stage-1 action ----
        if L > 2:
            for r in Rs:
                occ_r_1 = occ1_s1 if r == 1 else occ2_s1
                p_r_1 = model.p1_1[s1] if r == 1 else model.p2_1[s1]
                model.cons.add(
                    model.Tr2[r, s1] ==
                    model.Tr1[r]
                    + zeta_exch * (model.Tr1[other[r]] - model.Tr1[r])
                    - zeta_loss * (model.Tr1[r] - T_out_1)
                    + zeta_conv * p_r_1
                    - zeta_cool * model.v_1[s1]
                    + zeta_occ  * occ_r_1
                )
            model.cons.add(
                model.Hv2[s1] ==
                model.Hv1 + eta_occ * (occ1_s1 + occ2_s1) - eta_vent * model.v_1[s1]
            )

        # ---- Stage-2+ per (s1, s2) ----
        if L > 2:
            for s2 in range(S2):
                branch = tree[s1]['branches'][s2]
                # branch['price'][k] = price at step k+1 (k=0 → step 1, k=1 → step 2, ...)
                # branch['occ1'][k], branch['occ2'][k]

                # Ventilation startup at tau=2
                model.cons.add(model.s2p[s1, s2, 2] >= model.v2p[s1, s2, 2] - model.v_1[s1])
                model.cons.add(model.s2p[s1, s2, 2] <= model.v2p[s1, s2, 2])
                model.cons.add(model.s2p[s1, s2, 2] <= 1 - model.v_1[s1])

                # Min up-time at tau=2
                window2 = min(U_vent, L - 2)
                if window2 > 0:
                    vs2 = [model.v2p[s1, s2, tt] for tt in range(2, 2 + window2) if tt < L]
                    if vs2:
                        model.cons.add(sum(vs2) >= len(vs2) * model.s2p[s1, s2, 2])

                # remaining_on for stage-2 (after v_0 and v_1 already fixed)
                if remaining_on >= 2:
                    model.v2p[s1, s2, 2].fix(1)

                # Tr at tau=2 (entering stage 2) comes from Tr2 — just equality
                # Overrule at tau=2 uses u_init from stage-1 overrule
                for r in Rs:
                    u_prev_2 = model.u1[r, s1]

                    # Detect T > T_high at tau=2
                    model.cons.add(model.Tr2[r, s1] >= T_high - M * (1 - model.yH2p[r, s1, s2, 2]))
                    model.cons.add(model.Tr2[r, s1] <= T_high + M * model.yH2p[r, s1, s2, 2])
                    model.cons.add(model.p2p[r, s1, s2, 2] <= p_max * (1 - model.yH2p[r, s1, s2, 2]))

                    # Detect T < T_low at tau=2
                    model.cons.add(model.Tr2[r, s1] <= T_low + M * (1 - model.yL2p[r, s1, s2, 2]))
                    model.cons.add(model.Tr2[r, s1] >= T_low - M * model.yL2p[r, s1, s2, 2])

                    # Detect T > T_OK at tau=2
                    model.cons.add(model.Tr2[r, s1] >= T_OK - M * (1 - model.yO2p[r, s1, s2, 2]))
                    model.cons.add(model.Tr2[r, s1] <= T_OK + M * model.yO2p[r, s1, s2, 2])

                    # Overrule logic at tau=2
                    model.cons.add(model.u2p[r, s1, s2, 2] >= model.yL2p[r, s1, s2, 2])
                    model.cons.add(model.p2p[r, s1, s2, 2] >= p_max * model.u2p[r, s1, s2, 2])
                    model.cons.add(model.u2p[r, s1, s2, 2] <= u_prev_2 + model.yL2p[r, s1, s2, 2])
                    model.cons.add(model.u2p[r, s1, s2, 2] >= u_prev_2 - model.yO2p[r, s1, s2, 2])
                    model.cons.add(model.u2p[r, s1, s2, 2] <= 1 - model.yO2p[r, s1, s2, 2])

                # Humidity forced vent at tau=2
                model.cons.add(model.Hv2[s1] <= H_high + M_H * model.v2p[s1, s2, 2])

                # Dynamics for tau >= 3
                for tau in range(3, L):
                    k = tau - 2   # branch['occ1'][k] = occ during transition tau-1 → tau
                    t_idx = min(t_now + tau - 1, 9)
                    T_out_tau = p['outdoor_temperature'][t_idx]
                    occ1_tau = branch['occ1'][k]
                    occ2_tau = branch['occ2'][k]

                    # Temp entering tau comes from Tr entering tau-1 + dynamics(p[tau-1], v[tau-1])
                    if tau == 3:
                        Tr_prev = {r: model.Tr2[r, s1] for r in Rs}
                        Hv_prev = model.Hv2[s1]
                    else:
                        Tr_prev = {r: model.Tr3p[r, s1, s2, tau - 1] for r in Rs}
                        Hv_prev = model.Hv3p[s1, s2, tau - 1]

                    for r in Rs:
                        occ_r_tau = occ1_tau if r == 1 else occ2_tau
                        model.cons.add(
                            model.Tr3p[r, s1, s2, tau] ==
                            Tr_prev[r]
                            + zeta_exch * (Tr_prev[other[r]] - Tr_prev[r])
                            - zeta_loss * (Tr_prev[r] - T_out_tau)
                            + zeta_conv * model.p2p[r, s1, s2, tau - 1]
                            - zeta_cool * model.v2p[s1, s2, tau - 1]
                            + zeta_occ  * occ_r_tau
                        )
                    model.cons.add(
                        model.Hv3p[s1, s2, tau] ==
                        Hv_prev
                        + eta_occ * (occ1_tau + occ2_tau)
                        - eta_vent * model.v2p[s1, s2, tau - 1]
                    )

                    # Overrule & comfort at tau>=3
                    for r in Rs:
                        u_prev_tau = model.u2p[r, s1, s2, tau - 1]

                        Tr_cur = model.Tr3p[r, s1, s2, tau]
                        model.cons.add(Tr_cur >= T_high - M * (1 - model.yH2p[r, s1, s2, tau]))
                        model.cons.add(Tr_cur <= T_high + M * model.yH2p[r, s1, s2, tau])
                        model.cons.add(model.p2p[r, s1, s2, tau] <= p_max * (1 - model.yH2p[r, s1, s2, tau]))

                        model.cons.add(Tr_cur <= T_low + M * (1 - model.yL2p[r, s1, s2, tau]))
                        model.cons.add(Tr_cur >= T_low - M * model.yL2p[r, s1, s2, tau])

                        model.cons.add(Tr_cur >= T_OK - M * (1 - model.yO2p[r, s1, s2, tau]))
                        model.cons.add(Tr_cur <= T_OK + M * model.yO2p[r, s1, s2, tau])

                        model.cons.add(model.u2p[r, s1, s2, tau] >= model.yL2p[r, s1, s2, tau])
                        model.cons.add(model.p2p[r, s1, s2, tau] >= p_max * model.u2p[r, s1, s2, tau])
                        model.cons.add(model.u2p[r, s1, s2, tau] <= u_prev_tau + model.yL2p[r, s1, s2, tau])
                        model.cons.add(model.u2p[r, s1, s2, tau] >= u_prev_tau - model.yO2p[r, s1, s2, tau])
                        model.cons.add(model.u2p[r, s1, s2, tau] <= 1 - model.yO2p[r, s1, s2, tau])

                    model.cons.add(model.Hv3p[s1, s2, tau] <= H_high + M_H * model.v2p[s1, s2, tau])

                    # Ventilation startup at tau>=3
                    model.cons.add(model.s2p[s1, s2, tau] >= model.v2p[s1, s2, tau] - model.v2p[s1, s2, tau - 1])
                    model.cons.add(model.s2p[s1, s2, tau] <= model.v2p[s1, s2, tau])
                    model.cons.add(model.s2p[s1, s2, tau] <= 1 - model.v2p[s1, s2, tau - 1])

                    window_tau = min(U_vent, L - tau)
                    if window_tau > 0:
                        vs_tau = [model.v2p[s1, s2, tt] for tt in range(tau, tau + window_tau) if tt < L]
                        if vs_tau:
                            model.cons.add(sum(vs_tau) >= len(vs_tau) * model.s2p[s1, s2, tau])

    # ---- Objective ----
    prob_s1 = 1.0 / S1
    prob_s2 = 1.0 / S2

    def obj_rule(m):
        first = lam0 * (P_vent * m.v_0 + m.p1_0 + m.p2_0)

        stage1_cost = 0.0
        for s1 in range(S1):
            lam1 = tree[s1]['price1']
            stage1_cost += prob_s1 * lam1 * (
                P_vent * m.v_1[s1] + m.p1_1[s1] + m.p2_1[s1])

        stage2p_cost = 0.0
        if L > 2:
            for s1 in range(S1):
                for s2 in range(S2):
                    branch = tree[s1]['branches'][s2]
                    w = prob_s1 * prob_s2
                    for tau in range(2, L):
                        lam_tau = branch['price'][tau - 1]
                        stage2p_cost += w * lam_tau * (
                            P_vent * m.v2p[s1, s2, tau]
                            + m.p2p[1, s1, s2, tau]
                            + m.p2p[2, s1, s2, tau])

        return first + stage1_cost + stage2p_cost

    model.obj = Objective(rule=obj_rule, sense=minimize)

    solver = SolverFactory('gurobi')
    solver.options['TimeLimit'] = 10
    solver.solve(model, tee=False)

    return value(model.p1_0), value(model.p2_0), int(value(model.v_0) > 0.5)


# ---------------------------------------------------------------------------
# Stochastic MILP  (kept for Hybrid_policy and Two-stage SP in task6)
# ---------------------------------------------------------------------------

def solve_stochastic_milp(state, scenarios, probs, L):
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
    other = {1: 2, 2: 1}
    T_init  = {1: T1_0,   2: T2_0}
    occ_init = {1: occ1_0, 2: occ2_0}
    u_init   = {1: lov1,   2: lov2}

    for si in range(S):
        scen = scenarios[si]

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

    def obj_rule(m):
        first = lam0 * (P_vent * m.v_0 + m.p1_0 + m.p2_0)
        second = sum(
            probs[si] * scenarios[si]['price'][tau - 1] * (
                P_vent * m.v[si, tau] + m.p[1, si, tau] + m.p[2, si, tau])
            for si in range(S) for tau in stages
        )
        return first + second

    model.obj = Objective(rule=obj_rule, sense=minimize)

    solver = SolverFactory('gurobi')
    solver.options['TimeLimit'] = 8
    solver.solve(model, tee=False)

    return value(model.p1_0), value(model.p2_0), int(value(model.v_0) > 0.5)


# ---------------------------------------------------------------------------
# Policy entry point  — 3-stage multi-stage SP
# ---------------------------------------------------------------------------

def select_action(state):
    t = state['current_time']
    L = min(5, 10 - t)
    if L <= 0:
        return {"HeatPowerRoom1": 0, "HeatPowerRoom2": 0, "VentilationON": 0}

    S1, S2 = 5, 3   # 5 first-stage × 3 second-stage = 15 leaves
    tree = generate_scenario_tree(state, L, S1=S1, S2=S2)
    p1, p2, v = solve_multistage_milp(state, tree, S1, S2, L)

    return {
        "HeatPowerRoom1": float(p1) if p1 is not None else 0.0,
        "HeatPowerRoom2": float(p2) if p2 is not None else 0.0,
        "VentilationON":  int(v)   if v  is not None else 0,
    }
