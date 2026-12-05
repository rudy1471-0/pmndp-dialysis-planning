import copy
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pmndp_gaya_solver as s  # noqa: E402


def _solve(data, integer=True):
    M = s.build_model(data, "strict")
    return M, s.solve(M, integer)


def test_base_case_optimum():
    M, sol = _solve(copy.deepcopy(s.DEFAULT_DATA))
    assert sol["status"] == "OPTIMAL"
    assert sol["obj"] == pytest.approx(75_167_820, rel=1e-6)
    new_machines = [sol["x"][k] for k in M.groups["m"]]
    assert [round(v) for v in new_machines] == [10, 5, 5, 5]
    assert sum(sol["x"][k] for k in M.groups["u"].values()) == pytest.approx(0)


def test_base_case_passes_verification():
    M, sol = _solve(copy.deepcopy(s.DEFAULT_DATA))
    issues, _ = s.verify(M, sol["x"], sol["obj"], integer=True)
    assert issues == []


def test_lp_relaxation_is_lower_bound():
    data = copy.deepcopy(s.DEFAULT_DATA)
    _, milp = _solve(data, integer=True)
    _, lp = _solve(data, integer=False)
    assert lp["obj"] <= milp["obj"] + 1e-6


def test_two_shifts_infeasible():
    data = copy.deepcopy(s.DEFAULT_DATA)
    data["shifts_per_day"] = [2] * len(data["centres"])
    data["waitlist_penalty_per_patient"] = None
    _, sol = _solve(data)
    assert sol["status"] == "INFEASIBLE"


def test_validation_rejects_bad_input():
    data = copy.deepcopy(s.DEFAULT_DATA)
    data["theta_pd_eligible"] = 1.5
    with pytest.raises(ValueError):
        s.validate(data)
