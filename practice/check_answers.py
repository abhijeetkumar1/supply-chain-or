"""Recompute every numeric answer in practice/solutions.md.

Run: .venv/bin/python practice/check_answers.py
Don't open this before trying practice/problems.md: it contains the models.
"""
import itertools

import pulp


def solved(model):
    stats = model.solve(pulp.HiGHS(msg=False))
    assert stats.status == pulp.LpSolveStatus.Optimal, stats.status
    return model


# ---------------------------------------------------------------- Problem 1: transport
print("=== Problem 1: transportation ===")
PLANTS, STORES = ["A", "B"], ["X", "Y", "Z"]
supply = {"A": 400, "B": 300}
demand = {"X": 200, "Y": 250, "Z": 150}
cost = {("A", "X"): 4, ("A", "Y"): 5, ("A", "Z"): 9,
        ("B", "X"): 5, ("B", "Y"): 3, ("B", "Z"): 6}

# (a) cheapest route first
left_s, left_d, greedy = dict(supply), dict(demand), 0
for (p, s), c in sorted(cost.items(), key=lambda kv: kv[1]):
    q = min(left_s[p], left_d[s])
    if q > 0:
        left_s[p] -= q
        left_d[s] -= q
        greedy += q * c
        print(f"  greedy: {p}->{s} {q} pairs at ${c}")
print(f"(a) greedy cost: ${greedy:,}")

m1 = pulp.LpProblem("p1", pulp.LpMinimize)
x = {k: m1.add_variable(f"x_{k[0]}_{k[1]}", lowBound=0) for k in cost}
m1 += pulp.lpSum(cost[k] * x[k] for k in cost)
for p in PLANTS:
    m1 += pulp.lpSum(x[p, s] for s in STORES) <= supply[p], f"supply_{p}"
for s in STORES:
    m1 += pulp.lpSum(x[p, s] for p in PLANTS) >= demand[s], f"demand_{s}"
solved(m1)
print(f"(b) optimal cost: ${pulp.value(m1.objective):,.0f}")
print("    plan:", {f"{p}->{s}": round(x[p, s].varValue) for p, s in cost if x[p, s].varValue > 1e-6})
print("(c) shadow prices:", {c.name: round(c.pi, 2) for c in m1.constraints()})
print("(d) reduced costs:", {f"{p}->{s}": round(x[p, s].dj, 2) for p, s in cost})

# ---------------------------------------------------------------- Problem 2: production mix
print("\n=== Problem 2: production mix ===")
m2 = pulp.LpProblem("p2", pulp.LpMaximize)
sn = m2.add_variable("sneakers", lowBound=0)
bt = m2.add_variable("boots", lowBound=0)
m2 += 40 * sn + 60 * bt
m2 += sn + 2 * bt <= 100, "cutting"
m2 += 2 * sn + 2 * bt <= 140, "sewing"
m2 += bt <= 40, "boot_demand"
solved(m2)
print(f"(b) sneakers {sn.varValue:g}, boots {bt.varValue:g}, profit ${pulp.value(m2.objective):,.0f}")
print("(c) shadow prices:", {c.name: round(c.pi, 2) for c in m2.constraints()},
      " slack:", {c.name: round(c.slack, 2) for c in m2.constraints()})
for hours in [101, 105, 110, 111, 120]:
    m = pulp.LpProblem("p2r", pulp.LpMaximize)
    a = m.add_variable("s", lowBound=0)
    b = m.add_variable("b", lowBound=0)
    m += 40 * a + 60 * b
    m += a + 2 * b <= hours
    m += 2 * a + 2 * b <= 140
    m += b <= 40
    solved(m)
    print(f"(d) cutting {hours}: profit ${pulp.value(m.objective):,.0f}  (sneakers {a.varValue:g}, boots {b.varValue:g})")

# ---------------------------------------------------------------- Problem 3: facility location
print("\n=== Problem 3: facility location ===")
SITES, CITIES = ["P", "Q", "R"], ["c1", "c2", "c3", "c4"]
fixed = {"P": 1000, "Q": 900, "R": 1000}
cap = {"P": 500, "Q": 600, "R": 400}
dem = {"c1": 200, "c2": 250, "c3": 150, "c4": 300}
ship = {("P", "c1"): 1, ("P", "c2"): 2, ("P", "c3"): 4, ("P", "c4"): 5,
        ("Q", "c1"): 3, ("Q", "c2"): 1, ("Q", "c3"): 2, ("Q", "c4"): 3,
        ("R", "c1"): 5, ("R", "c2"): 4, ("R", "c3"): 1, ("R", "c4"): 2}


def shipping_only(open_sites):
    if sum(cap[s] for s in open_sites) < sum(dem.values()):
        return None
    m = pulp.LpProblem("ship", pulp.LpMinimize)
    y = {(s, c): m.add_variable(f"y_{s}_{c}", lowBound=0) for s in open_sites for c in CITIES}
    m += pulp.lpSum(ship[k] * y[k] for k in y)
    for c in CITIES:
        m += pulp.lpSum(y[s, c] for s in open_sites) >= dem[c]
    for s in open_sites:
        m += pulp.lpSum(y[s, c] for c in CITIES) <= cap[s]
    solved(m)
    return pulp.value(m.objective)


for k in range(1, 4):
    for combo in itertools.combinations(SITES, k):
        sh = shipping_only(combo)
        if sh is None:
            print(f"(a) {'+'.join(combo):6s} not enough capacity")
        else:
            f = sum(fixed[s] for s in combo)
            print(f"(a) {'+'.join(combo):6s} fixed {f:5,} + shipping {sh:6,.0f} = {f + sh:6,.0f}")


def facility(relax=False, tight=False):
    m = pulp.LpProblem("p3", pulp.LpMinimize)
    o = {s: m.add_variable(f"open_{s}", lowBound=0, upBound=1, cat="Continuous" if relax else "Binary") for s in SITES}
    y = {k: m.add_variable(f"y_{k[0]}_{k[1]}", lowBound=0) for k in ship}
    m += pulp.lpSum(fixed[s] * o[s] for s in SITES) + pulp.lpSum(ship[k] * y[k] for k in ship)
    for c in CITIES:
        m += pulp.lpSum(y[s, c] for s in SITES) >= dem[c]
    for s in SITES:
        m += pulp.lpSum(y[s, c] for c in CITIES) <= cap[s] * o[s]
        if tight:
            for c in CITIES:
                m += y[s, c] <= dem[c] * o[s]
    solved(m)
    return m, o


m3, o3 = facility()
print(f"(c) MIP: open {[s for s in SITES if o3[s].varValue > 0.5]}, cost {pulp.value(m3.objective):,.0f}")
m3r, o3r = facility(relax=True)
print(f"(d) LP relaxation: cost {pulp.value(m3r.objective):,.2f}, open {{{', '.join(f'{s}: {o3r[s].varValue:.3f}' for s in SITES)}}}")
print("    rent per unit of capacity:", {s: round(fixed[s] / cap[s], 3) for s in SITES})
m3t, o3t = facility(relax=True, tight=True)
print(f"(e) tight LP relaxation: cost {pulp.value(m3t.objective):,.2f}, open {{{', '.join(f'{s}: {o3t[s].varValue:.3f}' for s in SITES)}}}")

# ---------------------------------------------------------------- Problem 4: lot sizing + big-M
print("\n=== Problem 4: lot sizing and big-M ===")
W = [1, 2, 3, 4]
d4 = {1: 100, 2: 300, 3: 200, 4: 100}
SETUP, HOLD, CAP = 500, 1, 400


def lot(M, relax=False):
    m = pulp.LpProblem("p4", pulp.LpMinimize)
    r = {t: m.add_variable(f"run_{t}", lowBound=0, upBound=1, cat="Continuous" if relax else "Binary") for t in W}
    mk = {t: m.add_variable(f"make_{t}", lowBound=0) for t in W}
    st = {t: m.add_variable(f"stock_{t}", lowBound=0) for t in W}
    m += pulp.lpSum(SETUP * r[t] + HOLD * st[t] for t in W)
    for t in W:
        m += (st[t - 1] if t > 1 else 0) + mk[t] - d4[t] == st[t]
        m += mk[t] <= M * r[t]
        m += mk[t] <= CAP
    solved(m)
    return m, r, mk, st


m4, r4, mk4, st4 = lot(CAP)
print(f"(a) MIP: cost {pulp.value(m4.objective):,.0f}, make {[round(mk4[t].varValue) for t in W]}, "
      f"stock {[round(st4[t].varValue) for t in W]}")
for M in [CAP, 10_000]:
    m, r, *_ = lot(M, relax=True)
    print(f"(b) LP relaxation, M = {M:,}: cost {pulp.value(m.objective):,.2f}, run {[round(r[t].varValue, 4) for t in W]}")
for M in [250]:
    m, r, mk, st = lot(M)
    print(f"(c) MIP with M = {M}: cost {pulp.value(m.objective):,.0f}, make {[round(mk[t].varValue) for t in W]}")
