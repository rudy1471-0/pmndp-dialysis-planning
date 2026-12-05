# Optimal Dialysis Planning under the PM National Dialysis Programme (Gaya, Bihar)

A mixed-integer linear programming (MILP) model that plans haemodialysis capacity for **Gaya district, Bihar** under the **Pradhan Mantri National Dialysis Programme (PMNDP)**. It decides how many machines to add at each centre, how many to run in each shift, which centre serves each block, and how many patients go onto home peritoneal dialysis (PD), all at minimum annual cost.

> Course project for **HS3102 – Mathematical Economics**, IIT Patna.

## Headline result

| | |
|---|---|
| Minimum annual cost **Z** | **₹7.52 crore** (₹7,51,67,820) |
| New machines | **25** (10 at Gaya Town, 5 each at Sherghati, Tekari, Neem Chak Bathani) |
| Patients on haemodialysis / home PD | **282 / 38** |
| Waiting-list patients left unserved | **0** of 62 |
| LP relaxation bound | ₹7.47 crore (whole numbers cost only 0.62% more) |

Every centre is filled to its RO-plant space limit and all four run three shifts at 99–100% utilisation. With only two shifts the problem is infeasible.

## Repository layout

```
.
├── src/
│   └── pmndp_gaya_solver.py     # model, solver, verification, report, sensitivity
├── data/
│   └── gaya_inputs.json         # all input data (editable; pass with --config)
├── results/
│   ├── base_case_output.txt     # full solver report for the base case
│   ├── sensitivity_output.txt   # one-at-a-time what-if table
│   └── two_shift_infeasible.txt # 2-shift case with infeasibility diagnostic
├── docs/
│   └── PMNDP_Gaya_Presentation.pptx
├── tests/
│   └── test_solver.py           # regression tests (pytest)
└── requirements.txt
```

## Quick start

Requires Python 3.9+.

```bash
git clone https://github.com/<your-username>/pmndp-dialysis-planning.git
cd pmndp-dialysis-planning
pip install -r requirements.txt

python src/pmndp_gaya_solver.py                 # base case (MILP + LP relaxation)
python src/pmndp_gaya_solver.py --sensitivity   # plus the what-if table
```

### Command-line options

| Option | Effect |
|---|---|
| `--lp` | Solve the continuous LP only (fractional machines/patients) |
| `--sensitivity` | Re-solve under one-at-a-time changes (θ, η, f, shifts, space, budget, penalty, ρ, P) |
| `--distance check` | Treat the 50 km rule as soft and only verify it after solving (default `strict`) |
| `--budget-basis upfront` | Compare the budget with the ₹8.5 L purchase price instead of the annualised cost |
| `--shifts N` | Shifts per day at every centre (`--shifts 2` shows the infeasibility diagnostic) |
| `--budget X`, `--theta X`, `--f X` | Quick overrides of the budget, PD share and sessions/week |
| `--export-config FILE` | Write the current inputs to JSON |
| `--config FILE` | Solve with inputs from a JSON file (e.g. `data/gaya_inputs.json`) |
| `--show-all` | Also list non-binding machine-count and PD rows |

To try a different district, copy `data/gaya_inputs.json`, edit the blocks, centres, distances and costs, and run with `--config`. Inputs are validated before solving.

## The model

**Indices:** blocks *i* (24), centres *j* (4), shifts *s* (3).

**Decision variables** (all non-negative integers):
`m_j` new machines at centre *j* · `z_js` machines running in shift *s* · `h_ij` patients from block *i* on haemodialysis at centre *j* · `d_i` patients on home PD · `u_i` waiting-list patients left unserved.

**Objective** (₹ per year):

```
min Z = Σj F·m_j  +  Σi Σj (52·f·ρ + 52·f·λ·δ_ij)·h_ij  +  Σi P·d_i  +  Π·Σi u_i
        capital      PPP sessions + patient travel         home PD     waiting penalty
```

**Constraints**

| # | Constraint | Formulation |
|---|---|---|
| 1 | Coverage | Σj h_ij + d_i + u_i = R_i + W_i, 0 ≤ u_i ≤ W_i |
| 2 | Session capacity | 52·f·Σi h_ij ≤ η·D·Σs z_js |
| 3 | Machine count | z_js ≤ E_j + m_j |
| 4 | Space / RO plant | E_j + m_j ≤ S_j |
| 5 | PD eligibility | d_i ≤ θ·(R_i + W_i) |
| 6 | Distance limit | h_ij = 0 when δ_ij > 50 km |
| 8 | Budget | Σj F·m_j ≤ PIP capital budget |

### Parameters

| Parameter | Value | Basis |
|---|---|---|
| Demand R_i, W_i | 258 registered + 62 waiting = 320 | 2011 population × 1.35 × 180 per million × 30% capture; 80/20 split |
| Sessions f | 2 per week (104 per year) | Standard twice-weekly haemodialysis |
| Capacity per machine-shift | 280.8 sessions/yr | 312 working days × η = 0.9 availability |
| Machine cost F | ₹1,63,260 per year | ₹8.5 L (machine + RO share) annualised over 7 yrs at 8% |
| PPP rate ρ | ₹1,500 per session | |
| PD cost P | ₹2,40,000 per patient-year | 3 bags/day × 365 + consumables |
| Travel cost λ | ₹35 per km | Round trip |
| Existing machines E | 10, 0, 0, 0 | Gaya Town only |
| Space limit S | 20, 5, 5, 5 | 1000 LPH RO at Gaya Town, 500 LPH at the SDHs |
| PD eligibility θ | 20% | |
| PIP capital budget | ₹41,30,000 | Annual allocation |
| Waiting penalty Π | ₹5,00,000 per patient-year | Above the largest marginal cost of serving a patient (≈ ₹4.5 L) |

### Assumptions

- Three shifts are allowed at every centre (night-shift staffing assumed available).
- The technician constraint (7) is dropped because no technician data was available.
- The PIP budget is treated as an annual allocation and compared with the annualised machine cost.
- The 50 km distance rule is enforced as a hard limit by default.

## How it is solved

The script builds the model with named variables and constraints and solves it with **SciPy's HiGHS** interface:

1. **MILP** for the whole-number plan.
2. **LP relaxation** of the same model, which gives the shadow prices and the integrality gap.
3. **Independent verification** re-evaluates every bound, constraint, integrality condition and the objective from the returned solution.
4. If the model is **infeasible**, an elastic version minimises unserved patients to show how far short the capacity falls.

## Key findings

- **Space is the binding resource.** Five more machine slots per centre cut cost by ₹13.9 L a year; two fewer raise it by ₹1.29 crore and leave 47 patients waiting.
- **Three shifts are essential.** With two shifts at least 75 patients cannot be served.
- **Home PD pays off in remote blocks.** Each extra PD-eligible patient in Dumaria saves about ₹2.1 L a year; raising θ to 30% saves ₹12.5 L.
- **The PPP tender rate matters most.** Cutting ρ from ₹1,500 to ₹1,000 saves ₹1.47 crore a year.
- PPP payments are 59% of total cost and patient travel 24%.

Full numbers are in [`results/`](results/) and the slides are in [`docs/`](docs/).

## Tests

```bash
pip install pytest
pytest
```

The tests check that the base case solves to the reported optimum, that the solution passes verification, and that the two-shift case is infeasible.

## Team

| Name | Roll number |
|---|---|
| Ayush Jha | 2403EC01 |
| Rudranshu Mishra | 2403EC02 |
| Sai Nikhil | 2403EC03 |
| Samyuktha Reddy | 2403EC04 |
| Darshan Mahajan | 2403EC05 |

## Copyright

© 2026 Ayush Jha, Rudranshu Mishra, Sai Nikhil, Samyuktha Reddy, Darshan Mahajan. All rights reserved.

This repository is shared for viewing only. No permission is granted to copy, modify, distribute or use the code, data or presentation, in whole or in part, without written permission from the authors.
