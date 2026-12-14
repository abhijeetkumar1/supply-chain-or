# Solutions

Try `problems.md` first. Every number here is recomputed by `check_answers.py` (run `.venv/bin/python practice/check_answers.py`).

---

## Problem 1: Transportation

**a. Cheapest route first: $2,750.**

| Step | Route | Pairs | $ |
|---|---|---:|---:|
| 1 | B → Y at $3 | 250 | 750 |
| 2 | A → X at $4 | 200 | 800 |
| 3 | B → Z at $6 (B has 50 left) | 50 | 300 |
| 4 | A → Z at $9 | 100 | 900 |
| | | | **2,750** |

**b. Best plan: $2,650**, $100 cheaper.

| | X | Y | Z |
|---|---:|---:|---:|
| A | 200 | 100 | 0 |
| B | 0 | 150 | 150 |

Why it wins: B is the only cheap way to reach Z ($6 vs A's $9, a $3 gap), but only a $2 advantage at Y ($3 vs $5). Greedy spent B's capacity on Y. The LP moves 100 of B's pairs from Y to Z: Y costs 100 × $2 more, Z costs 100 × $3 less, net −$100.

**c. Shadow prices**

| Rule | Shadow price | Why |
|---|---:|---|
| supply_A | 0 | A has 100 pairs spare |
| supply_B | −2 | One more B pair goes to Y ($3) and replaces an A → Y pair ($5): saves $2 |
| demand_X | 4 | A has spare: A → X = $4 |
| demand_Y | 5 | A has spare: A → Y = $5 |
| demand_Z | **8** | see below |

demand_Z by hand: Z's cheapest route is B ($6), but B is full. So:
B → Z +1 (+$6), B → Y −1 (−$3), A → Y +1 (+$5). Total **$8**. Not $6 (B's route) and not $9 (A's direct route): the knock-on chain is cheaper than A → Z.

**d. Reduced costs** of unused routes: A → Z **$1**, B → X **$3**. A → Z is closest: it must fall below $8 to be worth using. Check with the formula: reduced cost = route cost − (store's shadow price − |plant's shadow price|) → A → Z: 9 − (8 − 0) = 1; B → X: 5 − (4 − 2) = 3.

---

## Problem 2: Production mix

**a.** Variables `s` (sneakers), `b` (boots) ≥ 0.
Maximize 40s + 60b subject to
cutting: s + 2b ≤ 100, sewing: 2s + 2b ≤ 140, boot demand: b ≤ 40.

**b.** Cutting and sewing both bind: subtract the two rules → s = 40, then b = 30. **40 sneakers, 30 boots, $3,400.** Check every corner of the allowed region:

| Corner (s, b) | Where it sits | Profit |
|---|---|---:|
| (0, 0) | nothing made | $0 |
| (70, 0) | sewing full, no boots | $2,800 |
| **(40, 30)** | **cutting and sewing both full** | **$3,400** |
| (20, 40) | cutting full, boot limit reached | $3,200 |
| (0, 40) | boot limit reached, no sneakers | $2,400 |

**c.** Solve for the hour values u (cutting) and v (sewing) that "price" each product at its profit:
sneakers: 1u + 2v = 40, boots: 2u + 2v = 60 → **u = $20 per cutting hour, v = $10 per sewing hour**. The boot limit has 10 boots of slack (30 of 40), so one more allowed boot is worth **$0**.

**d.** Each extra cutting hour shifts the mix toward boots (+1 boot, −1 sneaker: +$60 − $40 = +$20). That keeps going until boots hit their limit of 40: s = 30, b = 40, cutting = 30 + 80 = **110 hours**. Up to 110 hours, profit rises $20 an hour (101 → $3,420, 110 → $3,600). After 110, profit stays at **$3,600**: the boot limit is now binding and an extra cutting hour has nothing useful to do.

---

## Problem 3: Facility location

**a.** Total demand is 900. No single site has 900 of capacity (500, 600, 400), so **P, Q and R alone can't work**.

| Open | Fixed | Shipping | Total |
|---|---:|---:|---:|
| **Q + R** | 1,900 | 1,650 | **3,550** |
| P + R | 2,000 | 1,600 | 3,600 |
| P + Q | 1,900 | 1,750 | 3,650 |
| P + Q + R | 2,900 | 1,250 | 4,150 |

**b.** `open[s]` binary; `ship[s, c]` ≥ 0 continuous.
Minimize Σ fixed[s] · open[s] + Σ cost[s, c] · ship[s, c]
Demand: Σ_s ship[s, c] ≥ demand[c] for every city.
Linking: Σ_c ship[s, c] ≤ capacity[s] · open[s] for every site. Closed (0): the site ships nothing. Open (1): the usual capacity limit. Without it the solver would set every `open` to 0 and ship anyway.

**c.** MIP: **open Q and R, cost 3,550**. Matches (a).

**d.** Rent per unit of capacity: P 1,000 ÷ 500 = **2.0**, Q 900 ÷ 600 = **1.5**, R 1,000 ÷ 400 = **2.5**. Shipping + that fee:

| | c1 | c2 | c3 | c4 |
|---|---:|---:|---:|---:|
| P | **3.0** | 4.0 | 6.0 | 7.0 |
| Q | 4.5 | **2.5** | **3.5** | **4.5** |
| R | 7.5 | 6.5 | **3.5** | **4.5** |

Prediction: c1 → P, c2 → Q, and c3, c4 tie between Q and R. The relaxation costs **3,100** with **P 0.4, Q 0.5, R 1.0**: P ships 200 (200/500 = 0.4), Q ships 300 (300/600 = 0.5), R ships 400 (full). It opens a slice of P just for c1, which no real plan can do. Gap to the real answer: (3,550 − 3,100) / 3,550 = **12.7%**.

**e.** With the tight rule the bound rises to **3,400** (P 0, Q 1.0, R 0.75). Better (gap 4.2%), but **not** equal to 3,550: R is still fractional, so the solver still has to branch (try R = 0 and R = 1). Tight rules shrink the search; they don't always remove it.

---

## Problem 4: Lot sizing and big-M

**a.** Balance: stock[t−1] + make[t] − demand[t] = stock[t] (stock[0] = 0). Run link: make[t] ≤ M · run[t]. Capacity: make[t] ≤ 400.
Best plan, **$1,400**: run in weeks 1 and 3.

| Week | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| Make | 400 | 0 | 300 | 0 |
| Demand | 100 | 300 | 200 | 100 |
| End stock | 300 | 0 | 100 | 0 |

2 setups × $500 + holding (300 + 0 + 100 + 0) × $1 = 1,000 + 400 = 1,400. (Running every week: 4 × 500 = $2,000. Weeks 1 and 2 only: week 2 would need 500, over capacity.)

**b.** In the relaxation, `run[t]` only needs to be make[t] ÷ M, so each unit made costs $500 ÷ M in setup, and holding stock is never worth it. Total setup = 700 units × $500 ÷ M.
- M = 400: 700 × 1.25 = **$875**, run = 0.25, 0.75, 0.5, 0.25.
- M = 10,000: 700 × 0.05 = **$35**. A lower bound of $35 for a $1,400 answer is useless for pruning.

**c.** M = 250 is **too small**: it says the line can make at most 250 in a week even when it runs, which isn't true. The best plan becomes **$1,750** (make 200, 250, 250, 0). The model is wrong, not just slow. Rule: M must be at least the most you could ever make that week, and no bigger.

---

## Problem 5: Reading a MIP log

**a.** Gap = (3,550 − 3,100) ÷ 3,550 = **12.7%**. Guarantee: no plan can cost less than 3,100, so the plan in hand is at most 12.7% worse than the best possible.

**b.** The **bound (3,100)** comes from LP relaxations. Every real plan is also allowed in the relaxation, so the relaxation's best can only be as low or lower: it's a floor.

**c.** Any two of: tighten the formulation (smaller big-M, rules like ship ≤ demand × open); give the solver a good starting plan (a heuristic or last week's plan); fix decisions you already know (sites that must stay open); break symmetry (identical sites → add an order); accept a looser gap if 2–3% is fine for the business; split the problem (by region).

---

## Problem 6: Rules in words → constraints

a. Σ_s open[s] ≤ 2

b. open[P] ≤ open[Q] (P = 1 forces Q = 1; P = 0 allows anything)

c. Σ_c ship[s, c] ≥ 200 · open[s] for every s (together with the existing capacity link, a closed site ships 0 and an open one ships 200 to capacity)

d. New binary assign[s, c] = 1 if site s serves city c.
Σ_s assign[s, c] = 1 for every city; ship[s, c] = demand[c] · assign[s, c]; assign[s, c] ≤ open[s].
(Single sourcing makes the problem much harder: shipping amounts are no longer free to split.)

e. open[P] + open[R] ≤ 1

---

## Problem 7: Talk it through (points to hit)

**a. Too big to solve.** Check the formulation first (tight big-M, tight linking rules); give a time limit and accept a gap; warm start from a heuristic; reduce size (cluster cities into zones, drop sites that are clearly bad, only allow routes under some distance); decompose (by region, or fix sites then solve shipping); then a commercial solver (Gurobi, CPLEX) if the business case is there.

**b. Infeasible.** Add up the totals first (total capacity vs total demand, as in problem 3a). Then relax rules one group at a time, or add a "slack" variable with a big penalty to each demand rule and see which ones the solver uses. Many solvers can also find a minimal set of conflicting rules (an IIS).

**c. "Why the expensive route?"** Point to shadow prices and reduced costs: the cheap route's source is full (its capacity has a non-zero shadow price), and the knock-on chain makes the expensive route the cheapest *overall* way to get one more unit there (problem 1c). The reduced cost of the cheap unused route says how much it would need to fall to be used.

**d. MIP vs LP.** An LP's best answer is always at a corner, and the simplex method walks corners efficiently. Yes/no variables break that: the best answer can sit between corners, so the solver has to search combinations (2ⁿ in the worst case), using LP relaxations only as bounds to skip most of them. How fast that goes depends on how tight the relaxation is.
