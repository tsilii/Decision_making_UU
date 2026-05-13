import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'given'))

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

# Budget: V * L * B^(L-1) <= 1000
# With V=10, L=3, B=4: 10*3*16 = 480 <= 1000
L_HORIZON  = 3
B_BRANCHES = 4
S_SAMPLES  = 2000   # MC samples per node for k-means clustering


# ---------------------------------------------------------------------------
# Iterative Branch & Cluster (Lec05 slides)
# ---------------------------------------------------------------------------

def build_scenario_tree(state, L, B, S_samples):
    """
    Build a scenario tree via iterative Branch & Cluster at every stage.

    Returns a list of node dicts:
        idx          : unique integer index (0 = root)
        stage        : 0 .. L-1
        parent_idx   : None for root, integer otherwise
        price        : price realised when arriving at this node
        price_previous: price one step earlier (needed for price_model)
        occ1, occ2   : occupancy realised at this node
        cond_prob    : P(this node | parent)
        prob         : P(reaching this node) = product of cond_probs along path
        children     : list of child node indices
    """
    nodes = [{
        'idx': 0, 'stage': 0, 'parent_idx': None,
        'price': state['price_t'],
        'price_previous': state['price_previous'],
        'occ1': state['Occ1'], 'occ2': state['Occ2'],
        'cond_prob': 1.0, 'prob': 1.0, 'children': [],
    }]

    queue = [0]
    while queue:
        n_idx = queue.pop(0)
        n = nodes[n_idx]
        if n['stage'] >= L - 1:
            continue

        p_curr = n['price']
        p_prev = n['price_previous']
        o1, o2 = n['occ1'], n['occ2']

        samples = []
        for _ in range(S_samples):
            p_next = price_model(p_curr, p_prev)
            o1_n, o2_n = next_occupancy_levels(o1, o2)
            samples.append((p_next, o1_n, o2_n))

        vecs = np.array([[s[0]] for s in samples])
        km = KMeans(n_clusters=min(B, len(samples)), n_init=5, random_state=0)
        labels = km.fit_predict(vecs)

        child_indices = []
        for k in range(km.n_clusters):
            mask = np.where(labels == k)[0]
            if len(mask) == 0:
                continue
            rep = mask[np.argmin(np.abs(vecs[mask, 0] - km.cluster_centers_[k, 0]))]
            p_r, o1_r, o2_r = samples[rep]
            child = {
                'idx': len(nodes),
                'stage': n['stage'] + 1,
                'parent_idx': n_idx,
                'price': p_r,
                'price_previous': p_curr,
                'occ1': o1_r, 'occ2': o2_r,
                'cond_prob': len(mask) / S_samples,
                'prob': n['prob'] * len(mask) / S_samples,
                'children': [],
            }
            nodes.append(child)
            child_indices.append(child['idx'])
            queue.append(child['idx'])

        n['children'] = child_indices

    return nodes


def _descendants_within_depth(nd, start_idx, max_depth):
    """Return all descendant indices at depth 1..max_depth from start_idx."""
    result = []
    current = [start_idx]
    for _ in range(max_depth):
        next_level = []
        for idx in current:
            next_level.extend(nd[idx]['children'])
        result.extend(next_level)
        current = next_level
    return result


# ---------------------------------------------------------------------------
# Node-based multi-stage SP MILP
# Non-anticipativity is automatically satisfied by the tree structure:
# all scenarios that share a node at stage t have identical decisions there.
# ---------------------------------------------------------------------------

def solve_msp_milp(state, nodes, L):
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

    nd       = {n['idx']: n for n in nodes}
    non_root = [n for n in nodes if n['idx'] != 0]
    nids     = [n['idx'] for n in non_root]
    nids_set = set(nids)

    model = ConcreteModel()

    # ---- Here-and-now (root) decisions ----
    model.p1_0 = Var(bounds=(0, p_max))
    model.p2_0 = Var(bounds=(0, p_max))
    model.v_0  = Var(within=Binary)

    remaining_on = max(0, U_vent - vc) if vc > 0 else 0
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

    # ---- Non-root node variables (decision + state + auxiliary) ----
    model.p1 = Var(nids, bounds=(0, p_max))
    model.p2 = Var(nids, bounds=(0, p_max))
    model.v  = Var(nids, within=Binary)
    model.s  = Var(nids, within=Binary)   # ventilation startup indicator
    model.Tr = Var(Rs, nids)              # temperature entering node
    model.Hv = Var(nids)                  # humidity entering node
    model.u  = Var(Rs, nids, within=Binary)
    model.yL = Var(Rs, nids, within=Binary)
    model.yO = Var(Rs, nids, within=Binary)
    model.yH = Var(Rs, nids, within=Binary)

    model.cons = ConstraintList()

    T_init = {1: T1_0, 2: T2_0}
    u_init = {1: lov1, 2: lov2}

    for n in non_root:
        ni    = n['idx']
        stage = n['stage']
        pi    = n['parent_idx']

        # T_out for the transition that leads INTO this node
        T_out = p['outdoor_temperature'][min(t_now + stage - 1, 9)]

        parent = nd[pi]
        occ1_pi = parent['occ1']   # occupancy DURING parent's period → used in dynamics
        occ2_pi = parent['occ2']

        # ---- Temperature / humidity dynamics ----
        if pi == 0:
            for r in Rs:
                p_r_0 = model.p1_0 if r == 1 else model.p2_0
                model.cons.add(
                    model.Tr[r, ni] ==
                    T_init[r]
                    + zeta_exch * (T_init[other[r]] - T_init[r])
                    - zeta_loss * (T_init[r] - T_out)
                    + zeta_conv * p_r_0
                    - zeta_cool * model.v_0
                    + zeta_occ  * (occ1_0 if r == 1 else occ2_0)
                )
            model.cons.add(
                model.Hv[ni] ==
                H_0 + eta_occ * (occ1_0 + occ2_0) - eta_vent * model.v_0
            )
        else:
            for r in Rs:
                p_r_pi = model.p1[pi] if r == 1 else model.p2[pi]
                model.cons.add(
                    model.Tr[r, ni] ==
                    model.Tr[r, pi]
                    + zeta_exch * (model.Tr[other[r], pi] - model.Tr[r, pi])
                    - zeta_loss * (model.Tr[r, pi] - T_out)
                    + zeta_conv * p_r_pi
                    - zeta_cool * model.v[pi]
                    + zeta_occ  * (occ1_pi if r == 1 else occ2_pi)
                )
            model.cons.add(
                model.Hv[ni] ==
                model.Hv[pi]
                + eta_occ * (occ1_pi + occ2_pi)
                - eta_vent * model.v[pi]
            )

        # ---- Overrule logic ----
        u_prev = {r: (u_init[r] if pi == 0 else model.u[r, pi]) for r in Rs}

        for r in Rs:
            p_r = model.p1[ni] if r == 1 else model.p2[ni]

            model.cons.add(model.Tr[r, ni] >= T_high - M * (1 - model.yH[r, ni]))
            model.cons.add(model.Tr[r, ni] <= T_high + M * model.yH[r, ni])
            model.cons.add(p_r <= p_max * (1 - model.yH[r, ni]))

            model.cons.add(model.Tr[r, ni] <= T_low + M * (1 - model.yL[r, ni]))
            model.cons.add(model.Tr[r, ni] >= T_low - M * model.yL[r, ni])

            model.cons.add(model.Tr[r, ni] >= T_OK - M * (1 - model.yO[r, ni]))
            model.cons.add(model.Tr[r, ni] <= T_OK + M * model.yO[r, ni])

            model.cons.add(model.u[r, ni] >= model.yL[r, ni])
            model.cons.add(p_r >= p_max * model.u[r, ni])
            model.cons.add(model.u[r, ni] <= u_prev[r] + model.yL[r, ni])
            model.cons.add(model.u[r, ni] >= u_prev[r] - model.yO[r, ni])
            model.cons.add(model.u[r, ni] <= 1 - model.yO[r, ni])

        # ---- Humidity forced ventilation ----
        model.cons.add(model.Hv[ni] <= H_high + M_H * model.v[ni])

        # ---- Ventilation startup ----
        v_prev = model.v_0 if pi == 0 else model.v[pi]
        model.cons.add(model.s[ni] >= model.v[ni] - v_prev)
        model.cons.add(model.s[ni] <= model.v[ni])
        model.cons.add(model.s[ni] <= 1 - v_prev)

        # Fix ventilation if vent_counter requires remaining on-time
        if stage < remaining_on:
            model.v[ni].fix(1)

    # ---- Min up-time: if s[ni]=1, all descendants within U_vent-1 hops must have v=1 ----
    for n in non_root:
        ni = n['idx']
        for d_idx in _descendants_within_depth(nd, ni, U_vent - 1):
            if d_idx in nids_set:
                model.cons.add(model.v[d_idx] >= model.s[ni])

    # ---- Objective: expected total cost ----
    def obj_rule(m):
        first = lam0 * (P_vent * m.v_0 + m.p1_0 + m.p2_0)
        rest  = sum(
            n['prob'] * n['price'] * (P_vent * m.v[n['idx']] + m.p1[n['idx']] + m.p2[n['idx']])
            for n in non_root
        )
        return first + rest

    model.obj = Objective(rule=obj_rule, sense=minimize)

    solver = SolverFactory('gurobi')
    solver.options['TimeLimit'] = 10
    solver.solve(model, tee=False)

    return value(model.p1_0), value(model.p2_0), int(value(model.v_0) > 0.5)


# ---------------------------------------------------------------------------
# Policy entry point
# ---------------------------------------------------------------------------

def select_action(state):
    t = state['current_time']
    L = min(L_HORIZON, 10 - t)
    if L <= 0:
        return {"HeatPowerRoom1": 0, "HeatPowerRoom2": 0, "VentilationON": 0}

    nodes = build_scenario_tree(state, L, B_BRANCHES, S_SAMPLES)
    p1, p2, v = solve_msp_milp(state, nodes, L)

    return {
        "HeatPowerRoom1": float(p1) if p1 is not None else 0.0,
        "HeatPowerRoom2": float(p2) if p2 is not None else 0.0,
        "VentilationON":  int(v)   if v  is not None else 0,
    }
