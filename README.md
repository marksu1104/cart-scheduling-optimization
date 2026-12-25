# Cart Scheduling Optimization

Pickup-and-delivery scheduling for wafer carts, from the TSMC Smart Manufacturing Workshop (2025).
This repo has the original workshop code, an improved route-based GA + tabu search, exact
solutions, and a scale experiment comparing eight methods.

## The problem

- 40 lots (WIP) and 20 carts on a map of 50 locations. Every cart starts at `LOC1`.
- Each lot must be picked up at its `FROM` location and delivered to its `TO` location by the same cart.
- Each lot has a remaining Q-time. If it is delivered later than that, it is **scrapped**.
- Each cart can take at most N lots in total (N = 2, 4 or 10). Carts do not return to the start.
- Travel time equals the distance in the `XFER_TIME` table.
- **Objective:** minimize `10,000 × scrapped lots + total travel distance`.

The data is in `workshop/data.xlsx` (sheets `CART`, `WIP`, `XFER_TIME`).

## Results on the workshop data

| Lots per cart | Workshop GA + tabu | Improved GA + tabu | Proven optimum (OR-Tools + SCIP) |
| --- | --- | --- | --- |
| 2 | 856 | **851** | 851 |
| 4 | 604 | **547** | 547 |
| 10 | 510 | **447** | too large to enumerate |

No lots are scrapped in any of these schedules. Every schedule is re-checked by
`improved/check_schedule.py`, which reads only the raw data and the output Excel file.

**Why the workshop version fell short (4 lots per cart, 604 vs 547):** the workshop code chose
which lots go on each cart, then ordered the stops with a nearest-neighbor rule. Even with the best
possible grouping, that rule cannot do better than 561 (`improved/greedy_restricted_ortools.py`). So 14 of the gap came from the stop order and
43 from the grouping search. The improved version stores each cart's full stop order and builds
every move on **cheapest insertion**: put a lot's pickup and delivery into the positions of a cart's
route that add the least cost.

## Scale experiment

Generated data with 40, 80 and 160 lots and 2 to 20 lots per cart (`experiments/`). The heuristics had
1, 2 or 5 minutes for 40, 80 or 160 lots; the exact methods had up to 30 minutes. OR-Tools routing was
run with two ways of modelling the Q-time, and the better result is used. Medians over three data sets:

| Setting | Column generation (exact) | Route pool search | Improved GA + tabu | OR-Tools routing |
| --- | --- | --- | --- | --- |
| 80 lots, 4 per cart | **970**, all three proven optimal in 3–61 s | **970** | 971 | 1,033 |
| 160 lots, 4 per cart | **1,727**, one proven, two within 0.5% of the bound | 1,729 | 1,806 | 1,917 |
| 160 lots, 10 per cart | too large (2.4 × 10¹⁵ combinations) | **1,089** | 1,153 | 1,215 |

- **Up to 4 lots per cart, use the exact method** (`experiments/method_g_colgen.py`). Giving every
  combination of lots to SCIP found no feasible solution for 80 lots (1.67 million variables). Column
  generation, reduced-cost fixing and cutting planes first prove that almost all combinations cannot be part
  of a better solution. For 40 and 80 lots, the solver then only sees a few thousand of them or fewer.
- The exact results show how good the GA is with 4 lots per cart: its median is 0% above them for 40 lots,
  0.7% for 80, and about 4% for 160.
- **With 10 or more lots per cart, use the route pool search** (`experiments/method_h_pool.py`). It keeps every
  route seen during the search, uses linear programming to find which routes are missing and to build complete
  solutions, and improves them with the tabu search. It does not use the GA's population or crossover. On four
  new data sets that were not used while developing it, it beat the GA in 14 of 16 runs, by 3.5% on average.
  No optimum is known there, so the real distance from the optimum is unknown.
- Compared at the same running time, the GA beat OR-Tools routing in 191 of 200 runs. With only a quarter of
  the time, OR-Tools was better in most settings with 4 or more lots per cart, because the GA first has to
  build its starting population.

## Repository layout

| Folder | Contents |
| --- | --- |
| [`workshop/`](workshop) | Original workshop notebooks, kept as they were. `GAwithTabu.ipynb` is the final version; `GA.ipynb` is the same code without tabu search; `GA1`, `GA2`, `GA+TS` are earlier drafts; `LP.ipynb` is an early CPLEX model with no saved results; `Compare.ipynb` runs `data2.xlsx`. `outputs/` holds the schedules and plot they produced. |
| [`improved/`](improved) | Route-based GA + tabu search (`ga_tabu_route.py`), exact solution by enumeration + OR-Tools/SCIP, the independent schedule checker, and the nearest-neighbor diagnosis. [Notes (Chinese)](improved/README.md) |
| [`experiments/`](experiments) | Data generator, methods A–H, all logs, per-run schedules, results table and figures. [Notes (Chinese)](experiments/README.md) |

Note: `workshop/data2.xlsx` is the 40 lots copied twice, not 80 independent lots. The scale
experiment uses newly generated data instead.

## How to run

```bash
pip install -r requirements.txt
cd improved
python run1.py ../workshop/data.xlsx 4 0                        # data, lots per cart, seed
python check_schedule.py ../workshop/data.xlsx out/data_cap4_seed0.xlsx 4
python exact_ortools_scip.py ../workshop/data.xlsx 4            # proven optimum, up to 4 lots per cart
```

The workshop notebooks run from inside `workshop/`. `LP.ipynb` also needs `cplex`.
To rerun the whole scale experiment, see [`experiments/README.md`](experiments/README.md).
