# supply-chain-or

Operations research for supply chain decisions, worked from scratch in Python.

Each exercise starts with a small business story, solves it by hand first, then with a solver, and shows why the solver's answer is right. The stories follow a footwear brand that makes shoes, ships them to distribution centers (DCs) and sells them in stores. The methods are the same in retail, consumer goods, e-commerce, food, pharma and logistics.

The inventory exercises use real daily sales from the [M5 forecasting competition](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Walmart). They show how a demand forecast becomes an ordering decision.

## Exercises

### Part 1: Optimization (LP and MIP)

Every number is known. You write the decisions, constraints and costs as a model, and a solver finds the best plan.

| # | Question | Method | Where it's used |
|---|---|---|---|
| 01 | How many of each shoe should the factory make? | Linear programming, slack, shadow prices | Production planning, blending, capacity planning |
| 02 | Which factory should ship to which DC? | Transportation and transshipment LPs, reduced costs | Sourcing, distribution, freight planning |
| 03 | Which DCs should we open? | Facility location MIP, big-M, LP relaxation, branch and bound | Warehouse, store and dark-store network design |
| 03b | Does the modeling tool matter? | The same MIP in PuLP, Pyomo, OR-Tools CP-SAT and SciPy `milp` | Choosing a modeling stack |
| 04 | When should the factory run the line? | Lot-sizing MIP: setup vs. holding cost | Batch production, order quantities with fixed costs |

### Part 2: Inventory under uncertainty

Demand is not known in advance. There's no solver here: you pick a quantile or a safety buffer with a probability formula, then test it against real or simulated demand.

| # | Question | Method | Where it's used |
|---|---|---|---|
| 05 | How much to order before demand is known? | Newsvendor, critical ratio, pinball loss, backtest on 50 M5 items | Seasonal and fashion buys, perishables, capacity booking |
| 06 | When should a store reorder, and how much? | (s, S) policy, safety stock, EOQ, simulation | Store and DC replenishment, spare parts |

Each exercise comes in two forms with the same steps:

- `notebooks/<part>/NN_name.ipynb`: explanation, tables and interactive Plotly charts
- `scripts/<part>/NN_name.py`: the same thing printed to the terminal, with charts written to `outputs/`

where `<part>` is `optimization` (01–04) or `inventory` (05–06).

## Setup

Tested with Python 3.14.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name supply-chain-or   # kernel for the notebooks
.venv/bin/python data/prepare_m5.py                                   # needed for exercises 05 and 06
```

`prepare_m5.py` downloads the M5 data and writes a 50-item subset for store CA_1 to `data/processed/`.

## Running

```bash
.venv/bin/python scripts/optimization/01_production_mix.py
.venv/bin/python scripts/inventory/05_newsvendor.py
```

Or open any notebook in Jupyter or VS Code with the `supply-chain-or` kernel.

## Solvers

All solvers are free and install with pip. PuLP 4 bundles HiGHS. `highspy` is pinned to 1.12.0 to match the HiGHS version inside OR-Tools 9.15: with a newer `highspy`, using PuLP and OR-Tools in the same process can crash.
