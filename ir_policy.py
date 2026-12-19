"""IntelliRetain AI - decision helpers shared by notebooks 07-08 and the Streamlit app.

Constants mirror starter.py / Data_Dictionary.md (notebook 07 asserts they are identical).
starter.py itself must stay unchanged; this module only *calls* starter.simulate.
"""
import numpy as np

ACTIONS = ["wait", "email", "sms", "voucher", "loyalty", "call"]
COST = np.array([0, 10, 25, 500, 750, 1000], dtype=float)
EFFECT = np.array([0, .04, .07, .27, .34, .42])
P_EVENT = np.array([.10, .35, .70])      # baseline adverse-event probability by risk (low/medium/high)
RESP = np.array([.10, .65, 1.0])         # risk responsiveness
VALUE = 4500.0                           # contribution saved when an adverse event is avoided
RISK_CUTS = (0.30, 0.60)                 # p<.30 low, .30<=p<.60 medium, p>=.60 high
RISK_NAMES = ["low", "medium", "high"]
N_STEPS = 6
SMS = 2


def risk_from_prob(p):
    """Initial risk state from predicted churn probability (0/1/2)."""
    return np.digitize(np.asarray(p, dtype=float), RISK_CUTS)


def one_step_gross(risk, action):
    """Dictionary formula: expected one-step incremental contribution = 4500 * P(event) * effect * responsiveness."""
    risk = np.asarray(risk); action = np.asarray(action)
    return VALUE * P_EVENT[risk] * EFFECT[action] * RESP[risk]


def advantage(Q, rem, cf=1.0):
    """Q advantage of each action over waiting, shape (3, 6).

    Cost enters Q only through the immediate reward, so a cost shock of factor cf changes Q(s,a) by
    COST[a]*(1-cf). This keeps the *continuation policy* fixed (a stated approximation).
    """
    adv = Q[:, rem, :] - Q[:, rem, [0]] + COST * (1.0 - cf)
    adv[:, 0] = 0.0
    return adv


def candidate_pairs(Q, rem, cf=1.0, rank_by="ratio"):
    """(score, risk, action, unit_cost) for every action with a positive advantage over waiting, best first."""
    adv = advantage(Q, rem, cf)
    pairs = []
    for g in range(3):
        for a in range(1, 6):
            c = COST[a] * cf
            if adv[g, a] > 0 and c > 0:
                pairs.append((adv[g, a] / c if rank_by == "ratio" else adv[g, a], g, a, c))
    pairs.sort(key=lambda x: -x[0])
    return pairs


def allocate_q(risk, rem, budget, cf, Q, rank_by="ratio"):
    """Budgeted allocation, brief section 07.

    Rank (customer, action) options with positive advantage over waiting by advantage per rupee, then hand out
    actions greedily: at most one affordable action per customer, budget reset every month, waiting otherwise.
    All customers in the same risk state share the same score, so the greedy pass over customers is done in
    fixed ID order inside each (risk, action) block - identical to a customer-level greedy pass.
    """
    risk = np.asarray(risk)
    act = np.zeros(len(risk), dtype=int)
    free = np.ones(len(risk), dtype=bool)
    remaining = float(budget)
    for _, g, a, c in candidate_pairs(Q, rem, cf, rank_by):
        k = int(remaining // c)
        if k <= 0:
            continue
        idx = np.flatnonzero(free & (risk == g))[:k]
        act[idx] = a
        free[idx] = False
        remaining -= len(idx) * c
    return act


def policy_q(risk, rem, budget, cf, Q):
    return allocate_q(risk, rem, budget, cf, Q, "ratio")


def policy_q_by_advantage(risk, rem, budget, cf, Q):
    return allocate_q(risk, rem, budget, cf, Q, "advantage")


def policy_wait(risk, rem, budget, cf, Q=None):
    return np.zeros(len(risk), dtype=int)


def policy_sms_high(risk, rem, budget, cf, Q=None):
    """SMS to high-risk customers (ID order) under the same monthly cap."""
    risk = np.asarray(risk)
    act = np.zeros(len(risk), dtype=int)
    k = int(float(budget) // (COST[SMS] * cf)) if COST[SMS] * cf > 0 else len(risk)
    act[np.flatnonzero(risk == 2)[:k]] = SMS
    return act


POLICIES = {"q_learning": policy_q, "wait": policy_wait, "sms_high_risk": policy_sms_high}


def run_policy(policy_fn, start_risk, budget, cf, seed, Q=None, n_steps=N_STEPS):
    """Simulate n_steps months for all customers with starter.simulate.

    One random draw per customer per month, in fixed customer order, INCLUDING waiting, and the same
    seed for every policy -> paired comparisons. Reward from simulate already has the cost subtracted.
    """
    from starter import simulate
    rng = np.random.default_rng(seed)
    risk = [int(r) for r in start_risk]
    n = len(risk)
    spend = net = 0.0
    cum_spend, cum_net, month_spend, counts = [], [], [], np.zeros((n_steps, 6), dtype=int)
    for m in range(n_steps):
        rem = n_steps - m
        act = policy_fn(np.array(risk), rem, budget, cf, Q)
        a_list = act.tolist()
        s_m = float((COST[act] * cf).sum())
        for i in range(n):
            risk[i], rew = simulate(risk[i], a_list[i], rng, cf)
            net += rew
        spend += s_m
        month_spend.append(s_m)
        counts[m] = np.bincount(act, minlength=6)
        cum_spend.append(spend); cum_net.append(net)
    return dict(spend=spend, net=net, incremental=net + spend,
                roi=(100.0 * net / spend) if spend > 0 else np.nan,
                cum_spend=cum_spend, cum_net=cum_net, month_spend=month_spend, counts=counts,
                end_high_share=float(np.mean(np.array(risk) == 2)))
