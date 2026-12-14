# Practice problems: LP and MIP from a blank page

New data, no code to copy. Optimization only (LP and MIP, exercises 01–04): each problem checks one thing from those notebooks.

**How to use this**
1. Close the notebooks. Use only paper, a blank Python file, and the PuLP docs.
2. For each problem: write the model in words first (variables, objective, rules), then by hand where asked, then in code.
3. Check yourself against `solutions.md` only after you've written an answer. If you get one wrong, redo it a day later.
4. `check_answers.py` recomputes every number in the solutions. Don't open it before trying: it contains the models.

**Passing bar:** problems 1–5 without help, and problems 6–7 explained out loud in about two minutes each.

---

## Problem 1: Transportation, and why one more unit costs what it costs

Two plants ship to three stores. Costs are $ per pair.

|        | Store X | Store Y | Store Z | Can make |
|--------|--------:|--------:|--------:|---------:|
| Plant A | 4 | 5 | 9 | 400 |
| Plant B | 5 | 3 | 6 | 300 |
| **Needs** | 200 | 250 | 150 | |

a. Solve by hand with "cheapest route first". What does it cost?
b. Write the LP in PuLP and solve it. What's the best cost, and which routes does it use? Explain in one sentence why it beats (a).
c. Give the shadow price of every supply and demand rule. Then **explain demand_Z's shadow price by hand**: if store Z needed one more pair, what exactly changes in the plan?
d. Which unused route is closest to being worth using? How much cheaper would it need to get?

---

## Problem 2: Production mix and the range of a shadow price

A factory makes sneakers ($40 profit a pair) and boots ($60 a pair).

| | Sneakers | Boots | Hours available |
|---|---:|---:|---:|
| Cutting (hours per pair) | 1 | 2 | 100 |
| Sewing (hours per pair) | 2 | 2 | 140 |

At most 40 pairs of boots can be sold.

a. Write the LP: variables, objective, three rules.
b. Solve it **by hand** (it has only two variables: find the corner where the binding rules meet). How many of each, and what profit?
c. What is one extra cutting hour worth? One extra sewing hour? Why is the boot limit worth $0?
d. Up to how many cutting hours does your answer to (c) hold? What happens to profit after that, and why?

---

## Problem 3: Facility location (a MIP)

Three candidate DC sites serve four cities. A site pays its weekly fixed cost only if it's open.

| Site | Fixed cost / week | Capacity |
|---|---:|---:|
| P | 1,000 | 500 |
| Q | 900 | 600 |
| R | 1,000 | 400 |

Shipping cost per unit:

| | c1 | c2 | c3 | c4 |
|---|---:|---:|---:|---:|
| P | 1 | 2 | 4 | 5 |
| Q | 3 | 1 | 2 | 3 |
| R | 5 | 4 | 1 | 2 |
| **Demand** | 200 | 250 | 150 | 300 |

a. There are 7 ways to open at least one site. Which ones can't work at all, and why? For the rest, find the total cost (fixed + shipping; solving the shipping part with a small LP is fine).
b. Write the MIP: which variables are binary, which are continuous, the objective, the demand rule and the **linking rule**. Say in words what the linking rule does when a site is closed and when it's open.
c. Solve the MIP in PuLP. Does it match (a)?
d. Solve the **LP relaxation** (`open` allowed between 0 and 1). **Predict first, by hand:** in the relaxation a site's rent acts like a fee per unit shipped (rent ÷ capacity). For each city, add that fee to each site's shipping cost and pick the cheapest site. Then solve: what's the relaxation's cost, how open is each site, and does your prediction match?
e. Add the rule `ship[s, c] ≤ demand[c] × open[s]` and solve the relaxation again. What happens to the lower bound? Is it now equal to the MIP answer?

---

## Problem 4: Lot sizing and choosing big-M

One product, 4 weeks. Demand: 100, 300, 200, 100. A setup costs $500 in any week the line runs. Holding costs $1 per unit left at the end of a week. The line makes at most 400 a week. Start and end with no stock; no running out.

a. Write the MIP: `run[t]` (binary), `make[t]`, `stock[t]`, the inventory balance and the run link `make[t] ≤ M × run[t]`. Find the best plan (by hand is possible: try a few run patterns).
b. Solve the LP relaxation with M = 400 and with M = 10,000. Predict the relaxation cost for each **before solving**. Hint: in the relaxation, what does one unit made "cost" in setup?
c. What goes wrong if you set M = 250? Solve it and compare with (a).

---

## Problem 5: Reading a MIP log

A solver stops on a time limit and reports: best plan found **3,550**, best bound **3,100**.

a. What is the MIP gap? Say in one sentence what it guarantees.
b. Which of the two numbers comes from LP relaxations, and why is it always on the low side (for a minimizing problem)?
c. Your manager says "just make the solver run longer". Name two other things that would shrink the gap faster.

---

## Problem 6: Turn rules in words into constraints

Use the facility model from problem 3 (`open[s]` binary, `ship[s, c]` continuous). Write each rule as a linear constraint:

a. Open at most 2 sites.
b. If site P is open, site Q must also be open.
c. An open site must handle at least 200 units (closed sites handle 0).
d. Each city must be served by exactly one site (no splitting a city's demand). You'll need a new variable.
e. Sites P and R can't both be open.

---

## Problem 7: Talk it through (no code)

Explain each in about two minutes, out loud:

a. Your facility model has 500 sites and 20,000 cities and doesn't finish in an hour. What do you try, in what order?
b. The solver says "infeasible". How do you find out why?
c. A planner asks why the plan uses an expensive route instead of a cheap one. How do you answer using the solver's output?
d. Why is a MIP so much harder than an LP of the same size?
