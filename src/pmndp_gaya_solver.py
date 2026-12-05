"""
PMNDP Dialysis Planning LPP - Gaya district, Bihar
==================================================

Solves "Problem 11 - PM National Dialysis Programme: machines, shifts and
haemodialysis vs peritoneal dialysis mix by district" with the Gaya data set.

Model (preserved from the problem statement):

  min Z = sum_j F*m_j + sum_{i,j} (52*f*rho + 52*f*lambda*delta_ij)*h_ij + sum_i P*d_i

  s.t. (1) Coverage      sum_j h_ij + d_i = R_i + W_i                       for every block i
       (2) Capacity      52*f*sum_i h_ij <= sum_s z_js * cap_ms             for every centre j
                         cap_ms = sessions per machine-shift per day * working days * eta
       (3) Machines      z_js <= E_j + m_j                                  for every centre j, shift s
                         (night-shift staff/security restriction DROPPED: 3 shifts allowed at every centre)
       (4) Space / RO    E_j + m_j <= S_j                                   for every centre j
       (5) PD clinical   d_i <= theta * (R_i + W_i)                         for every block i
       (6) Distance      h_ij = 0 if delta_ij > 50 km and a nearer centre has spare
                         capacity (enforced as a hard cap by default; --distance check only verifies it)
       (7) Technicians   DROPPED - no technician data available (assumption stated in report)
       (8) Budget        sum_j F_budget * m_j <= PIP capital budget
       (9) All variables >= 0

Solver: SciPy HiGHS. DEFAULT = whole-number plan (MILP) - machines, shifts and patients are
counted in whole units - solved together with its LP relaxation, which supplies the shadow prices
and the "cost of whole numbers". Use --lp for the continuous LP only.

Usage:
  python pmndp_gaya_solver.py                    # MILP, strict 50 km rule, waitlist penalty Rs 5 L
  python pmndp_gaya_solver.py --sensitivity      # + what-if table (theta, eta, shifts, space, budget, penalty ...)
  python pmndp_gaya_solver.py --lp               # continuous LP only (fractional machines/patients)
  python pmndp_gaya_solver.py --distance check   # soft 50 km rule: verify it after solving
  python pmndp_gaya_solver.py --budget-basis upfront   # budget compared with the Rs 8.5 L purchase price
  python pmndp_gaya_solver.py --shifts 2         # original 2-shift assumption (infeasible -> diagnostic)
  python pmndp_gaya_solver.py --export-config my.json  # write data to JSON for editing
  python pmndp_gaya_solver.py --config my.json   # solve with edited data
  python pmndp_gaya_solver.py --shifts 3 --budget 4500000 --theta 0.3   # quick what-if overrides
"""

import argparse
import copy
import json
import os
import sys

import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

TOL = 1e-6

# =============================================================================
# INPUT DATA  (source: PROJECT_DATA.pdf, Gaya district)
# Edit here, or export to JSON with --export-config and pass it back with --config.
# =============================================================================
DEFAULT_DATA = {
    "district": "Gaya, Bihar",
    "blocks": [
        "Amas", "Atri", "Banke Bazar", "Barachatti", "Belaganj", "Bodh Gaya",
        "Dobhi", "Dumaria", "Fatehpur", "Gaya Town", "Guraru", "Gurua",
        "Imamganj", "Khizirsarai", "Konch", "Manpur", "Mohanpur", "Muhra",
        "Neem Chak Bathani", "Paraiya", "Sherghati", "Tan Kuppa", "Tikari", "Wazirganj",
    ],
    # R(i): registered patients, W(i): waiting list (patients)
    "R": [6, 5, 8, 8, 13, 14, 9, 8, 14, 38, 8, 11, 11, 10, 12, 9, 12, 6, 6, 6, 9, 7, 15, 13],
    "W": [2, 1, 2, 2, 3, 3, 2, 2, 3, 9, 2, 3, 3, 3, 3, 2, 3, 1, 1, 1, 2, 2, 4, 3],
    "centres": [
        "DH/ANMMCH Gaya Town", "SDH Sherghati", "SDH Tekari", "SDH Neem Chak Bathani",
    ],
    # delta(i,j): road distance block i -> centre j (km); rows = blocks, cols = centres
    "distance_km": [
        [48, 12, 52, 82], [28, 62, 44, 16], [62, 26, 66, 98], [44, 36, 68, 68],
        [20, 54, 22, 28], [14, 32, 38, 48], [34, 28, 58, 58], [76, 42, 80, 110],
        [36, 66, 60, 42], [2, 34, 26, 36], [24, 28, 18, 56], [30, 18, 32, 64],
        [64, 30, 68, 98], [22, 56, 32, 14], [28, 42, 14, 48], [6, 38, 30, 32],
        [26, 42, 50, 44], [34, 68, 48, 12], [38, 72, 52, 2], [18, 32, 22, 50],
        [34, 2, 38, 68], [28, 52, 52, 38], [26, 38, 2, 44], [24, 56, 48, 24],
    ],
    "existing_machines": [10, 0, 0, 0],          # E_j
    "space_limit_total_machines": [20, 5, 5, 5],  # S_j (RO plant: 1000 LPH -> 20, 500 LPH -> 5)
    # Shifts s at each centre. ASSUMPTION: 3 shifts at every centre (staff/security for the night
    # shift is assumed available everywhere). With 2 shifts the model is infeasible
    # (35 machines x 2 shifts serve only 189 HD patients; 256 need HD after the maximum PD share).
    "shifts_per_day": [3, 3, 3, 3],
    "sessions_per_machine_shift_per_day": 1,
    "working_days_per_year": 312,
    "availability_eta": 0.9,                      # 10% machines down (instructor suggestion)
    "weeks_per_year": 52,
    "f_sessions_per_week": 2,
    "theta_pd_eligible": 0.2,
    "F_annualised_capital_per_machine": 163260,   # Rs/machine/year (8.5 L x CRF 0.19207)
    "F_budget_cost_per_machine": None,            # None -> use F in the budget constraint, as formulated
    "upfront_capital_per_machine": 850000,        # Rs 8.5 L - INFORMATION ONLY (printed note; not a constraint)
    "rho_ppp_rate_per_session": 1500,             # Rs/session
    "P_pd_cost_per_patient_year": 240000,         # Rs/patient/year
    "lambda_travel_cost_per_km": 35,              # Rs/km, round trip already included
    # ASSUMPTION: the PIP capital budget is an ANNUAL allocation, compared with the annualised capital cost.
    "pip_capital_budget": 4130000,                # Rs 41.30 L (text); the screenshot table says 45,00,000
    "distance_limit_km": 50,
    # Waiting-time penalty (instructor suggestion). Waitlisted patients may be left unserved at this cost per
    # patient-year. Rs 5 L exceeds the highest marginal cost of serving one more patient (about Rs 4.5 L,
    # the largest coverage shadow price), so everybody is still served. Use None to force coverage with '='.
    "waitlist_penalty_per_patient": 500000,
}


# =============================================================================
# INPUT HANDLING
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="PMNDP dialysis planning LPP (Gaya)")
    p.add_argument("--config", help="JSON file overriding any input key")
    p.add_argument("--export-config", metavar="FILE", help="write the current inputs to JSON and exit")
    p.add_argument("--lp", action="store_true", help="continuous LP only (default is the whole-number MILP)")
    p.add_argument("--integer", action="store_true", help=argparse.SUPPRESS)   # no-op: integer is already the default
    p.add_argument("--sensitivity", action="store_true", help="print a what-if table (theta, eta, space, penalty)")
    p.add_argument("--distance", choices=["check", "strict"], default="strict",
                   help="'strict' = forbid every assignment beyond the limit (default); "
                        "'check' = only verify the 50 km portability rule after solving")
    p.add_argument("--shifts", type=int, help="shifts per day at every centre (e.g. 3 adds a night shift)")
    p.add_argument("--budget", type=float, help="PIP capital budget (Rs)")
    p.add_argument("--budget-basis", choices=["annualised", "upfront"], default="annualised",
                   help="'annualised' (default, as formulated: sum F x m <= budget) or 'upfront' "
                        "(budget compared with the one-time purchase price per machine)")
    p.add_argument("--theta", type=float, help="PD clinical eligibility share (0-1)")
    p.add_argument("--f", type=float, help="haemodialysis sessions per patient per week")
    p.add_argument("--show-all", action="store_true", help="also print non-binding constraints in full")
    return p.parse_args()


def load_inputs(args):
    data = copy.deepcopy(DEFAULT_DATA)
    if args.config:
        with open(args.config, encoding="utf-8") as fh:
            user = json.load(fh)
        unknown = set(user) - set(DEFAULT_DATA)
        if unknown:
            raise ValueError(f"Unknown keys in {args.config}: {sorted(unknown)}")
        data.update(user)
    if args.shifts is not None:
        data["shifts_per_day"] = [args.shifts] * len(data["centres"])
    if args.budget is not None:
        data["pip_capital_budget"] = args.budget
    if args.budget_basis == "upfront":
        data["F_budget_cost_per_machine"] = data["upfront_capital_per_machine"]
    if args.theta is not None:
        data["theta_pd_eligible"] = args.theta
    if args.f is not None:
        data["f_sessions_per_week"] = args.f
    validate(data)
    return data


def validate(d):
    errs = []
    nI, nJ = len(d["blocks"]), len(d["centres"])
    if nI == 0 or nJ == 0:
        errs.append("need at least one block and one centre")

    def vec(key, n, integer=False, allow_none=False):
        v = d.get(key)
        if v is None:
            if not allow_none:
                errs.append(f"{key} is missing")
            return
        if not isinstance(v, list) or len(v) != n:
            errs.append(f"{key} must be a list of length {n}")
            return
        for k, x in enumerate(v):
            if not isinstance(x, (int, float)) or isinstance(x, bool) or x < 0 or not np.isfinite(x):
                errs.append(f"{key}[{k}] must be a non-negative number (got {x!r})")
            elif integer and x != int(x):
                errs.append(f"{key}[{k}] must be a whole number (got {x})")

    vec("R", nI, integer=True)
    vec("W", nI, integer=True)
    vec("existing_machines", nJ, integer=True)
    vec("space_limit_total_machines", nJ, integer=True)
    vec("shifts_per_day", nJ, integer=True)

    D = d.get("distance_km")
    if not isinstance(D, list) or len(D) != nI or any(not isinstance(r, list) or len(r) != nJ for r in D):
        errs.append(f"distance_km must be a {nI} x {nJ} table")
    elif any(not isinstance(x, (int, float)) or x < 0 for r in D for x in r):
        errs.append("distance_km entries must be non-negative numbers")

    positive = ["sessions_per_machine_shift_per_day", "working_days_per_year", "weeks_per_year",
                "f_sessions_per_week", "availability_eta"]
    nonneg = ["F_annualised_capital_per_machine", "rho_ppp_rate_per_session",
              "P_pd_cost_per_patient_year", "lambda_travel_cost_per_km", "pip_capital_budget",
              "distance_limit_km", "upfront_capital_per_machine"]
    for k in positive + nonneg:
        x = d.get(k)
        if not isinstance(x, (int, float)) or isinstance(x, bool) or not np.isfinite(x):
            errs.append(f"{k} must be a number (got {x!r})")
        elif k in positive and x <= 0:
            errs.append(f"{k} must be > 0")
        elif x < 0:
            errs.append(f"{k} must be >= 0")
    for k in ["F_budget_cost_per_machine", "waitlist_penalty_per_patient"]:
        x = d.get(k)
        if x is not None and (not isinstance(x, (int, float)) or x < 0):
            errs.append(f"{k} must be None or a non-negative number")
    if not errs:
        if not 0 <= d["theta_pd_eligible"] <= 1:
            errs.append("theta_pd_eligible must be between 0 and 1")
        if not 0 < d["availability_eta"] <= 1:
            errs.append("availability_eta must be in (0, 1]")
        for j in range(nJ):
            if d["existing_machines"][j] > d["space_limit_total_machines"][j]:
                errs.append(f"centre {d['centres'][j]}: existing machines exceed the space limit")
    if errs:
        raise ValueError("Input errors:\n  - " + "\n  - ".join(errs))


# =============================================================================
# MODEL CONSTRUCTION
# =============================================================================
class Model:
    """Small named-variable / named-constraint container for SciPy."""

    def __init__(self):
        self.names, self.cost, self.lb, self.ub, self.kind = [], [], [], [], []
        self.idx = {}
        self.cons = []   # dicts: name, group, coef{idx:val}, const, sense, rhs, label

    def var(self, name, cost=0.0, lb=0.0, ub=np.inf, kind="", ):
        self.idx[name] = len(self.names)
        self.names.append(name); self.cost.append(cost)
        self.lb.append(lb); self.ub.append(ub); self.kind.append(kind)
        return self.idx[name]

    def con(self, name, group, coef, sense, rhs, const=0.0, label=""):
        self.cons.append(dict(name=name, group=group, coef=coef, sense=sense,
                              rhs=rhs, const=const, label=label))

    def lhs(self, c, x):
        return c["const"] + sum(v * x[k] for k, v in c["coef"].items())


def derived(d):
    nJ = len(d["centres"])
    sess_per_patient = d["weeks_per_year"] * d["f_sessions_per_week"]
    cap_ms = d["sessions_per_machine_shift_per_day"] * d["working_days_per_year"] * d["availability_eta"]
    F_budget = d["F_budget_cost_per_machine"] if d["F_budget_cost_per_machine"] is not None \
        else d["F_annualised_capital_per_machine"]
    demand = [r + w for r, w in zip(d["R"], d["W"])]
    return dict(nI=len(d["blocks"]), nJ=nJ, sess_per_patient=sess_per_patient,
                cap_ms=cap_ms, F_budget=F_budget, demand=demand)


def build_model(d, distance_mode="check", elastic=False):
    """elastic=True builds the infeasibility diagnostic: add unmet-demand variables
    u_i to the coverage rows and minimise total unmet patients only."""
    g = derived(d)
    nI, nJ = g["nI"], g["nJ"]
    f, rho, lam = d["f_sessions_per_week"], d["rho_ppp_rate_per_session"], d["lambda_travel_cost_per_km"]
    wk, D = d["weeks_per_year"], d["distance_km"]
    M = Model()
    cost = (lambda c: 0.0) if elastic else (lambda c: c)

    m = [M.var(f"m[{j+1}]", cost(d["F_annualised_capital_per_machine"]), kind="m") for j in range(nJ)]
    z = {(j, s): M.var(f"z[{j+1},{s+1}]", 0.0, kind="z")
         for j in range(nJ) for s in range(d["shifts_per_day"][j])}
    h = {(i, j): M.var(f"h[{i+1},{j+1}]", cost(wk * f * rho + wk * f * lam * D[i][j]), kind="h")
         for i in range(nI) for j in range(nJ)}
    dd = [M.var(f"d[{i+1}]", cost(d["P_pd_cost_per_patient_year"]), kind="d") for i in range(nI)]

    pen = d["waitlist_penalty_per_patient"]
    u = {}
    for i in range(nI):
        if elastic:
            u[i] = M.var(f"unmet[{i+1}]", 1.0, kind="u")
        elif pen is not None:   # optional waiting-list penalty (not part of the base model)
            u[i] = M.var(f"wait[{i+1}]", pen, ub=d["W"][i], kind="u")

    for i in range(nI):
        coef = {h[i, j]: 1.0 for j in range(nJ)}
        coef[dd[i]] = 1.0
        if i in u:
            coef[u[i]] = 1.0
        M.con(f"COV[{i+1}]", "1 Coverage", coef, "=", g["demand"][i],
              label=f"{d['blocks'][i]}: HD + PD = R + W")

    for j in range(nJ):
        coef = {h[i, j]: wk * f for i in range(nI)}
        for s in range(d["shifts_per_day"][j]):
            coef[z[j, s]] = -g["cap_ms"]
        M.con(f"CAP[{j+1}]", "2 Session capacity", coef, "<=", 0.0,
              label=f"{d['centres'][j]}: sessions needed - sessions available")

    for (j, s), k in z.items():
        M.con(f"MCH[{j+1},{s+1}]", "3 Machine count", {k: 1.0, m[j]: -1.0}, "<=",
              d["existing_machines"][j], label=f"{d['centres'][j]} shift {s+1}: z - m <= existing")

    for j in range(nJ):
        M.con(f"SPC[{j+1}]", "4 Space / RO", {m[j]: 1.0}, "<=", d["space_limit_total_machines"][j],
              const=d["existing_machines"][j], label=f"{d['centres'][j]}: existing + m <= space limit")

    for i in range(nI):
        M.con(f"PD[{i+1}]", "5 PD eligibility", {dd[i]: 1.0}, "<=",
              d["theta_pd_eligible"] * g["demand"][i], label=f"{d['blocks'][i]}: d <= theta(R+W)")

    if distance_mode == "strict":
        lim = d["distance_limit_km"]
        for i in range(nI):
            any_within = any(D[i][j] <= lim for j in range(nJ))
            nearest = min(D[i])
            for j in range(nJ):
                # hard version of the portability rule; a block with NO centre inside the limit
                # keeps its nearest centre(s) so the rule alone can never make the model infeasible
                if D[i][j] > lim and (any_within or D[i][j] > nearest):
                    M.ub[h[i, j]] = 0.0

    M.con("BUD", "8 Budget", {m[j]: g["F_budget"] for j in range(nJ)}, "<=",
          d["pip_capital_budget"], label="sum F x m <= PIP capital budget")

    M.groups = dict(m=m, z=z, h=h, d=dd, u=u)
    M.derived = g
    return M


# =============================================================================
# OPTIMISATION
# =============================================================================
def solve(M, integer=False):
    n = len(M.names)
    c = np.array(M.cost, float)
    A_ub, b_ub, A_eq, b_eq, ub_rows, eq_rows = [], [], [], [], [], []
    for r, con in enumerate(M.cons):
        row = np.zeros(n)
        for k, v in con["coef"].items():
            row[k] = v
        rhs = con["rhs"] - con["const"]
        if con["sense"] == "=":
            A_eq.append(row); b_eq.append(rhs); eq_rows.append(r)
        elif con["sense"] == "<=":
            A_ub.append(row); b_ub.append(rhs); ub_rows.append((r, 1))
        else:  # ">=" -> multiply by -1
            A_ub.append(-row); b_ub.append(-rhs); ub_rows.append((r, -1))

    out = dict(x=None, status="", ok=False, duals={})
    if integer:
        cons = []
        if A_ub:
            cons.append(LinearConstraint(np.array(A_ub), -np.inf, np.array(b_ub)))
        if A_eq:
            cons.append(LinearConstraint(np.array(A_eq), np.array(b_eq), np.array(b_eq)))
        integrality = np.ones(n)   # every variable counts machines or patients
        res = milp(c, constraints=cons, integrality=integrality,
                   bounds=Bounds(np.array(M.lb), np.array(M.ub)),
                   options={"disp": False, "mip_rel_gap": 1e-9})
        codes = {0: "OPTIMAL", 1: "LIMIT REACHED (not proven optimal)", 2: "INFEASIBLE",
                 3: "UNBOUNDED", 4: "SOLVER FAILURE"}
    else:
        res = linprog(c, A_ub=np.array(A_ub) if A_ub else None, b_ub=b_ub or None,
                      A_eq=np.array(A_eq) if A_eq else None, b_eq=b_eq or None,
                      bounds=list(zip(M.lb, [None if np.isinf(u) else u for u in M.ub])),
                      method="highs")
        codes = {0: "OPTIMAL", 1: "ITERATION LIMIT", 2: "INFEASIBLE", 3: "UNBOUNDED",
                 4: "NUMERICAL DIFFICULTIES"}
    out["status"] = codes.get(res.status, f"UNKNOWN ({res.status})")
    out["message"] = res.message
    if res.status == 0 and res.x is not None:
        out["ok"] = True
        out["x"] = np.where(np.abs(res.x) < 1e-9, 0.0, res.x)
        out["obj"] = float(res.fun)
        if not integer:   # shadow prices (marginal change in Z per unit of RHS)
            if eq_rows:
                for r, val in zip(eq_rows, res.eqlin.marginals):
                    out["duals"][M.cons[r]["name"]] = float(val)
            for (r, sign), val in zip(ub_rows, res.ineqlin.marginals):
                out["duals"][M.cons[r]["name"]] = float(sign * val)
    return out


# =============================================================================
# VERIFICATION
# =============================================================================
def verify(M, x, reported_obj, integer):
    issues = []
    for k, name in enumerate(M.names):
        if x[k] < M.lb[k] - TOL or x[k] > M.ub[k] + TOL:
            issues.append(f"bound violated: {name} = {x[k]:.6g}")
        if integer and abs(x[k] - round(x[k])) > 1e-6:
            issues.append(f"not integer: {name} = {x[k]:.6g}")
    for con in M.cons:
        lhs, rhs = M.lhs(con, x), con["rhs"]
        tol = TOL * max(1.0, abs(rhs))
        bad = (con["sense"] == "<=" and lhs > rhs + tol) or \
              (con["sense"] == ">=" and lhs < rhs - tol) or \
              (con["sense"] == "=" and abs(lhs - rhs) > tol)
        if bad:
            issues.append(f"constraint violated: {con['name']} lhs={lhs:.6g} {con['sense']} {rhs:.6g}")
    recomputed = float(np.dot(M.cost, x))
    if abs(recomputed - reported_obj) > 1e-6 * max(1.0, abs(recomputed)):
        issues.append(f"objective mismatch: solver {reported_obj:.2f} vs recomputed {recomputed:.2f}")
    return issues, recomputed


def check_distance_rule(d, M, x):
    """Rule 6: h_ij > 0 beyond the limit is allowed only if every nearer centre is full."""
    g, D, lim = M.derived, d["distance_km"], d["distance_limit_km"]
    spare = {}
    for j in range(g["nJ"]):
        con = next(c for c in M.cons if c["name"] == f"CAP[{j+1}]")
        spare[j] = -M.lhs(con, x)   # unused sessions at centre j
    findings = []
    for (i, j), k in M.groups["h"].items():
        if x[k] > TOL and D[i][j] > lim:
            nearer_spare = [(jj, spare[jj]) for jj in range(g["nJ"])
                            if D[i][jj] < D[i][j] and spare[jj] > 1e-4]
            findings.append((i, j, x[k], nearer_spare))
    return findings


# =============================================================================
# OUTPUT
# =============================================================================
def inr(v):
    """Indian digit grouping: 12,34,56,789."""
    neg, v = v < 0, abs(round(v))
    s = str(int(v))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:]); head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts + [tail])
    return ("-" if neg else "") + "Rs " + s


def num(v, p=2):
    v = 0.0 if abs(v) < 5e-7 else v
    return f"{v:,.{p}f}".rstrip("0").rstrip(".") if p else f"{v:,.0f}"


def print_inputs(d, g):
    print("=" * 78)
    print(f"PMNDP DIALYSIS PLANNING LPP  -  {d['district']}")
    print("=" * 78)
    print(f"Blocks: {g['nI']}   Centres: {g['nJ']}   Patients (R+W): {sum(g['demand'])} "
          f"(registered {sum(d['R'])}, waiting {sum(d['W'])})")
    print(f"f = {d['f_sessions_per_week']} sessions/week -> {num(g['sess_per_patient'])} sessions/patient/year")
    print(f"Capacity per machine-shift = {d['sessions_per_machine_shift_per_day']} x "
          f"{d['working_days_per_year']} days x eta {d['availability_eta']} = {num(g['cap_ms'])} sessions/year")
    print(f"Shifts per day by centre: {d['shifts_per_day']}   theta = {d['theta_pd_eligible']}")
    print(f"F = {inr(d['F_annualised_capital_per_machine'])}/machine/yr   rho = {inr(d['rho_ppp_rate_per_session'])}/session"
          f"   P = {inr(d['P_pd_cost_per_patient_year'])}/patient/yr   lambda = {inr(d['lambda_travel_cost_per_km'])}/km")
    basis = "annualised cost" if g["F_budget"] == d["F_annualised_capital_per_machine"] else \
        ("one-time purchase price" if g["F_budget"] == d["upfront_capital_per_machine"] else "custom cost")
    print(f"PIP capital budget = {inr(d['pip_capital_budget'])}   (budget row uses {inr(g['F_budget'])} per machine = {basis})"
          f" -> at most {int(d['pip_capital_budget'] // g['F_budget']) if g['F_budget'] > 0 else 'any number of'} new machines")
    print("Assumptions: PIP budget compared as in the problem statement (sum F x m, see basis above); 3 shifts allowed at every")
    print("             centre; technician constraint (7) and night-shift staffing rule dropped (no data).")
    if d["waitlist_penalty_per_patient"] is None:
        print("Waiting-list penalty: not used - every waiting-list patient must be served (coverage is '=')")
    else:
        print(f"Waiting-list penalty: {inr(d['waitlist_penalty_per_patient'])} per waiting patient-year "
              f"(patients may be left waiting only if serving them costs more)")


def report(d, M, sol, integer, distance_mode, show_all=False, lp=None):
    g, x, G = M.derived, sol["x"], M.groups
    duals = lp["duals"] if (integer and lp and lp["ok"]) else sol["duals"]
    nI, nJ = g["nI"], g["nJ"]
    print("\n" + "-" * 78)
    print(f"SOLVER STATUS: {sol['status']}   ({'MILP - whole numbers' if integer else 'LP - continuous, as formulated'})")
    print("-" * 78)

    cap = sum(d["F_annualised_capital_per_machine"] * x[k] for k in G["m"])
    ppp = sum(d["weeks_per_year"] * d["f_sessions_per_week"] * d["rho_ppp_rate_per_session"] * x[k]
              for k in G["h"].values())
    trv = sum(d["weeks_per_year"] * d["f_sessions_per_week"] * d["lambda_travel_cost_per_km"]
              * d["distance_km"][i][j] * x[k] for (i, j), k in G["h"].items())
    pdc = sum(d["P_pd_cost_per_patient_year"] * x[k] for k in G["d"])
    pen = sum(M.cost[k] * x[k] for k in G["u"].values())
    print(f"\nOPTIMAL OBJECTIVE  Z = {inr(sol['obj'])} per year  ({sol['obj']/1e5:,.2f} lakh)")
    print(f"  Capital (F x m)            {inr(cap):>20}")
    print(f"  PPP sessions (state)       {inr(ppp):>20}")
    print(f"  Patient travel burden      {inr(trv):>20}")
    print(f"  Peritoneal dialysis        {inr(pdc):>20}")
    if G["u"]:
        print(f"  Waiting-list penalty       {inr(pen):>20}")
    print(f"  Cost to the state (cap+PPP+PD) = {inr(cap + ppp + pdc)}")
    if integer and lp and lp["ok"]:
        gap = 100 * (sol["obj"] - lp["obj"]) / lp["obj"]
        print(f"  LP relaxation bound = {inr(lp['obj'])}  (cost of whole numbers: {gap:.2f}%)")
    new_m = sum(x[k] for k in G["m"])
    print(f"  New machines = {num(new_m)}; annualised capital {inr(cap)} vs PIP budget {inr(d['pip_capital_budget'])}"
          f"; one-time purchase value of these machines = {inr(new_m * d['upfront_capital_per_machine'])}")
    if G["u"]:
        left = sum(x[k] for k in G["u"].values())
        print(f"  Waiting-list patients left unserved = {num(left)}")
        if left > TOL:
            print("  NOTE: some waiting patients are cheaper to leave waiting than to serve at this penalty, "
                  "or capacity/budget/space runs out first (see binding rows).")

    print("\nDECISION VARIABLES - CENTRES")
    hdr = f"{'Centre':<24}{'m_j new':>8}{'total':>7}{'space':>7}" + \
          "".join(f"{'z(s'+str(s+1)+')':>8}" for s in range(max(d['shifts_per_day']))) + \
          f"{'HD pts':>8}{'sessions':>10}{'capacity':>10}{'util':>7}"
    print(hdr); print("-" * len(hdr))
    for j in range(nJ):
        mj = x[G["m"][j]]
        zs = "".join(f"{num(x[G['z'][j, s]]):>8}" if (j, s) in G["z"] else f"{'-':>8}"
                     for s in range(max(d["shifts_per_day"])))
        hd = sum(x[G["h"][i, j]] for i in range(nI))
        sess = hd * g["sess_per_patient"]
        capj = sum(x[G["z"][j, s]] for s in range(d["shifts_per_day"][j])) * g["cap_ms"]
        util = f"{100*sess/capj:.0f}%" if capj > TOL else "-"
        print(f"{d['centres'][j]:<24}{num(mj):>8}{num(d['existing_machines'][j]+mj):>7}"
              f"{d['space_limit_total_machines'][j]:>7}{zs}{num(hd):>8}{num(sess,0):>10}{num(capj,0):>10}{util:>7}")
    print("  units: m, z = machines; HD pts = patients/year; sessions per year")

    print("\nDECISION VARIABLES - BLOCKS  (patients; h_ij = haemodialysis at centre j, d_i = home PD)")
    hdr = f"{'#':>2} {'Block':<18}{'R+W':>5}" + "".join(f"{'h_i'+str(j+1):>8}" for j in range(nJ)) + \
          f"{'d_i':>7}{'PD max':>8}" + (f"{'unmet':>7}" if G["u"] else "") + "  nearest used km"
    print(hdr); print("-" * len(hdr))
    for i in range(nI):
        hs = [x[G["h"][i, j]] for j in range(nJ)]
        used = [d["distance_km"][i][j] for j in range(nJ) if hs[j] > TOL]
        row = f"{i+1:>2} {d['blocks'][i]:<18}{g['demand'][i]:>5}" + "".join(f"{num(v):>8}" for v in hs) + \
              f"{num(x[G['d'][i]]):>7}{num(d['theta_pd_eligible']*g['demand'][i]):>8}"
        if G["u"]:
            row += f"{num(x[G['u'][i]]):>7}"
        row += f"  {', '.join(str(k) for k in used) or '-'}"
        print(row)
    tot_h = [sum(x[G["h"][i, j]] for i in range(nI)) for j in range(nJ)]
    print("-" * len(hdr))
    print(f"{'':>2} {'TOTAL':<18}{sum(g['demand']):>5}" + "".join(f"{num(v):>8}" for v in tot_h) +
          f"{num(sum(x[k] for k in G['d'])):>7}")

    print("\nCONSTRAINTS  (LHS includes constants; slack = RHS - LHS for <=)")
    hdr = f"{'Name':<10}{'Group':<20}{'LHS':>12} {'sense':^5}{'RHS':>12}{'slack':>12}  status{'':>4}shadow price"
    print(hdr); print("-" * (len(hdr) + 8))
    shown = 0
    for con in M.cons:
        lhs = M.lhs(con, x)
        slack = con["rhs"] - lhs if con["sense"] == "<=" else (lhs - con["rhs"] if con["sense"] == ">=" else 0.0)
        tight = abs(slack) <= 1e-6 * max(1.0, abs(con["rhs"]))
        status = "equality" if con["sense"] == "=" else ("BINDING" if tight else "slack")
        dual = duals.get(con["name"])
        if not show_all and status == "slack" and con["group"].startswith(("3", "5")):
            continue
        shown += 1
        if dual is not None and abs(dual) < 5e-3:
            dual = 0.0
        ds = f"{dual:,.2f}" if dual is not None else "n/a"
        print(f"{con['name']:<10}{con['group']:<20}{num(lhs):>12} {con['sense']:^5}{num(con['rhs']):>12}"
              f"{num(slack):>12}  {status:<10}{ds}")
    hidden = len(M.cons) - shown
    if hidden:
        print(f"  ({hidden} non-binding machine-count / PD rows hidden; use --show-all to list them)")
    print("  shadow price (from the LP relaxation) = change in Z (Rs/yr) per +1 unit of RHS; for PD rows a "
          "negative value is the saving per extra PD-eligible patient")

    findings = check_distance_rule(d, M, x)
    print(f"\nDISTANCE RULE (6), limit {d['distance_limit_km']} km, mode = {distance_mode}")
    if not findings:
        print("  No patient is assigned to a centre beyond the limit.")
    for i, j, val, nearer in findings:
        msg = "OK - every nearer centre is full" if not nearer else \
            "VIOLATION - nearer centre(s) with spare capacity: " + \
            ", ".join(f"{d['centres'][jj]} ({num(sp,0)} sessions)" for jj, sp in nearer)
        print(f"  {d['blocks'][i]} -> {d['centres'][j]} ({d['distance_km'][i][j]} km): {num(val)} patients. {msg}")


def diagnose(d, distance_mode, integer):
    """Infeasible case: find the smallest possible number of unserved patients."""
    E = build_model(d, distance_mode, elastic=True)
    sol = solve(E, integer)
    print("\n" + "-" * 78)
    print("INFEASIBILITY DIAGNOSTIC  (NOT a solution of the model - it measures the gap)")
    print("-" * 78)
    if not sol["ok"]:
        print(f"  Diagnostic model could not be solved: {sol['status']}")
        return
    g, x, G = E.derived, sol["x"], E.groups
    unmet = sol["obj"]
    print(f"  Minimum unserved patients under these inputs: {num(unmet)} of {sum(g['demand'])}")
    max_m = [x[k] for k in G["m"]]
    tot_mach = sum(d["existing_machines"]) + sum(max_m)
    hd_pat = sum(x[k] for k in G["h"].values())
    pd_pat = sum(x[k] for k in G["d"])
    print(f"  Best achievable: {num(tot_mach)} machines in use -> {num(hd_pat)} HD patients, "
          f"plus {num(pd_pat)} on PD (theta cap)")
    hd_needed = sum(g["demand"]) - d["theta_pd_eligible"] * sum(g["demand"])
    per_machine = sum(d["shifts_per_day"]) / g["nJ"] * g["cap_ms"] / g["sess_per_patient"]
    print(f"  Even with the full PD share, {num(hd_needed)} patients need haemodialysis "
          f"= about {num(hd_needed / per_machine, 1)} machines at {num(per_machine,1)} patients/machine.")
    for con in E.cons:
        if con["group"].startswith(("4", "8")):
            lhs = E.lhs(con, x)
            tight = con["rhs"] - lhs <= 1e-6 * max(1.0, con["rhs"])
            print(f"  {con['name']:<8}{con['label']:<55}{'BINDING' if tight else 'slack'}")
    print("  Unserved by block (one of several equally small allocations): " + ", ".join(f"{d['blocks'][i]} {num(x[k])}"
                                              for i, k in G["u"].items() if x[k] > TOL))


# =============================================================================
# SENSITIVITY
# =============================================================================
def run_sensitivity(d, distance_mode, integer):
    """Re-solve the model under one-at-a-time changes of the key assumptions."""
    nJ = len(d["centres"])

    def with_(**kw):
        def f(x):
            x.update(kw)
        return f

    def space_plus(k):
        def f(x):
            x["space_limit_total_machines"] = [v + k for v in x["space_limit_total_machines"]]
        return f

    scen = [
        ("BASE CASE", lambda x: None),
        ("theta = 0 (no PD)", with_(theta_pd_eligible=0.0)),
        ("theta = 0.1", with_(theta_pd_eligible=0.1)),
        ("theta = 0.3", with_(theta_pd_eligible=0.3)),
        ("theta = 0.4", with_(theta_pd_eligible=0.4)),
        ("eta = 0.8 (20% down)", with_(availability_eta=0.8)),
        ("eta = 1.0 (no downtime)", with_(availability_eta=1.0)),
        ("f = 3 sessions/week", with_(f_sessions_per_week=3)),
        ("2 shifts (no night)", with_(shifts_per_day=[2] * nJ)),
        ("space limit +5 each", space_plus(5)),
        ("space limit -2 each", space_plus(-2)),
        ("budget x 0.5", with_(pip_capital_budget=d["pip_capital_budget"] * 0.5)),
        ("budget x 1.5", with_(pip_capital_budget=d["pip_capital_budget"] * 1.5)),
        ("budget = Rs 45 L (table)", with_(pip_capital_budget=4500000)),
        ("waitlist penalty Rs 0", with_(waitlist_penalty_per_patient=0)),
        ("waitlist penalty Rs 2 L", with_(waitlist_penalty_per_patient=200000)),
        ("waitlist penalty Rs 10 L", with_(waitlist_penalty_per_patient=1000000)),
        ("no penalty (force '=')", with_(waitlist_penalty_per_patient=None)),
        ("PPP rate rho = 1,000", with_(rho_ppp_rate_per_session=1000)),
        ("PD cost P = 4,00,000", with_(P_pd_cost_per_patient_year=400000)),
    ]
    print("\n" + "=" * 78)
    print(f"SENSITIVITY / WHAT-IF  ({'MILP' if integer else 'LP'}, distance mode = {distance_mode}; one change at a time)")
    print("=" * 78)
    hdr = f"{'Scenario':<27}{'status':<11}{'Z (Rs lakh)':>12}{'new m':>7}{'PD pts':>8}{'unserved':>9}{'dZ vs base':>12}"
    print(hdr); print("-" * len(hdr))
    base = None
    for label, fn in scen:
        x = copy.deepcopy(d)
        fn(x)
        try:
            validate(x)
            Mx = build_model(x, distance_mode)
            sx = solve(Mx, integer)
        except ValueError as e:
            print(f"{label:<27}{'INPUT ERR':<11}  {e}")
            continue
        if not sx["ok"]:
            print(f"{label:<27}{sx['status'][:10]:<11}{'-':>12}{'-':>7}{'-':>8}{'-':>9}{'-':>12}")
            continue
        G, xs = Mx.groups, sx["x"]
        new_m = sum(xs[k] for k in G["m"])
        pdp = sum(xs[k] for k in G["d"])
        un = sum(xs[k] for k in G["u"].values()) if G["u"] else 0.0
        if base is None:
            base = sx["obj"]
        diff = f"{(sx['obj'] - base) / 1e5:+,.2f} L"
        print(f"{label:<27}{'OPTIMAL':<11}{sx['obj']/1e5:>12,.2f}{num(new_m):>7}{num(pdp):>8}{num(un):>9}{diff:>12}")
    print("  Z includes the waiting-list penalty when one is active. 'unserved' = waiting patients left waiting.")


# =============================================================================
# MAIN
# =============================================================================
def main():
    args = parse_args()
    try:
        data = load_inputs(args)
    except (ValueError, OSError, json.JSONDecodeError) as e:
        print(f"INPUT ERROR: {e}")
        return 2
    if args.export_config:
        os.makedirs(os.path.dirname(os.path.abspath(args.export_config)), exist_ok=True)
        with open(args.export_config, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        print(f"Inputs written to {args.export_config}. Edit it, then run with --config {args.export_config}")
        return 0

    integer = not args.lp                       # whole numbers by default
    M = build_model(data, args.distance)
    print_inputs(data, M.derived)
    print(f"Model size: {len(M.names)} variables, {len(M.cons)} constraints   "
          f"[{'MILP + LP relaxation' if integer else 'LP only'}]")

    sol = solve(M, integer)
    if not sol["ok"]:
        print("\n" + "-" * 78)
        print(f"SOLVER STATUS: {sol['status']}")
        print("-" * 78)
        print(f"  Solver message: {sol['message']}")
        if sol["status"] == "INFEASIBLE":
            print("  No plan satisfies every constraint with these inputs, so no optimum is reported.")
            diagnose(data, args.distance, integer)
        elif sol["status"] == "UNBOUNDED":
            print("  The objective can decrease without limit - check for negative costs.")
        if args.sensitivity:
            run_sensitivity(data, args.distance, integer)
        return 1

    lp = solve(M, False) if integer else sol   # LP relaxation: shadow prices + integrality gap
    report(data, M, sol, integer, args.distance, args.show_all, lp=lp if integer else None)
    issues, recomputed = verify(M, sol["x"], sol["obj"], integer)
    print("\nVERIFICATION (independent re-evaluation of the returned solution)")
    print(f"  Recomputed objective: {inr(recomputed)}")
    rc = 0
    if issues:
        print("  FAILED:")
        for t in issues:
            print("   -", t)
        rc = 1
    else:
        print("  PASSED - bounds, all constraints" + (", integrality" if integer else "") +
              " and objective value check out (tolerance 1e-6).")

    if args.sensitivity:
        run_sensitivity(data, args.distance, integer)
    return rc


if __name__ == "__main__":
    sys.exit(main())
