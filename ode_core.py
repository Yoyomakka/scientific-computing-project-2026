"""Small scalar solvers and meshes; no exact solution is used by the pilot."""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Problem:
    name: str

    def rate(self, t):
        """Coefficient a(t) of y'=a(t)y for the two phase-1 problems."""
        t = np.asarray(t)
        return -np.ones_like(t) if self.name == "decay" else -1.0 + 9.0 * t**2

    def rate_derivative(self, t):
        """Analytic a'(t), used only by exact-answer diagnostics/oracles."""
        t = np.asarray(t)
        return np.zeros_like(t) if self.name == "decay" else 18.0 * t

    def exact(self, t):
        """Closed-form evaluation reference, never read by the pilot."""
        t = np.asarray(t)
        return np.exp(-t) if self.name == "decay" else np.exp(-t + 3.0 * t**3)

    def local_coefficient(self, t):
        """Absolute leading Euler defect C=abs((a'+a^2)y)/2."""
        return 0.5 * np.abs(self.rate_derivative(t) + self.rate(t)**2) * self.exact(t)

    def terminal_weight(self, t):
        """Exact scalar propagation from t to 1, for the diagnostic oracle."""
        return self.exact(1.0) / self.exact(t)


class CountedRHS:
    """One scalar RHS evaluation per call, recorded under an explicit role."""
    def __init__(self, problem, ledger, role):
        self.problem, self.ledger, self.role = problem, ledger, role
        self.calls = 0

    def __call__(self, t, y):
        self.calls += 1
        self.ledger[self.role] = self.ledger.get(self.role, 0) + 1
        a = -1.0 if self.problem.name == "decay" else -1.0 + 9.0 * float(t)**2
        return a * y


def euler_step(f, t, y, h):
    """One forward Euler step costing exactly one RHS call."""
    return y + h * f(t, y)


def euler_heun_step(f, t, y, h):
    """Embedded Euler prediction and Heun correction; exactly two RHS calls."""
    k1 = f(t, y)
    predicted = y + h * k1
    corrected = y + 0.5 * h * (k1 + f(t + h, predicted))
    return predicted, corrected


def integrate(f, grid, method):
    """Advance from y(0)=1 on a supplied grid; phase 1 uses only [0,1]."""
    values = np.empty(len(grid), dtype=np.float64)
    values[0] = 1.0
    for i, h in enumerate(np.diff(grid)):
        if method == "euler":
            values[i + 1] = euler_step(f, float(grid[i]), float(values[i]), float(h))
        elif method == "heun":
            values[i + 1] = euler_heun_step(f, float(grid[i]), float(values[i]), float(h))[1]
        else:
            raise ValueError(method)
    return values


def make_pilot(problem, steps, ledger, floor_relative):
    """Heun advances the pilot; its embedded Euler discrepancy estimates C."""
    edges = np.linspace(0.0, 1.0, steps + 1)
    values = np.empty(steps + 1)
    values[0] = 1.0
    coefficients = np.empty(steps)
    f = CountedRHS(problem, ledger, "pilot_rhs")
    for i, h in enumerate(np.diff(edges)):
        pe, ph = euler_heun_step(f, float(edges[i]), float(values[i]), float(h))
        values[i + 1] = ph
        coefficients[i] = abs(ph - pe) / h**2
    floor = max(float(coefficients.max()) * floor_relative, np.finfo(float).tiny)
    density = np.sqrt(np.maximum(coefficients, floor))
    assert f.calls == 2 * steps
    return dict(edges=edges, values=values, coefficients=coefficients,
                density=density, construction_rhs_calls=f.calls)


def mesh_from_density(edges, density, steps):
    """Invert the exact cumulative mass of a positive cellwise-constant field."""
    masses = np.diff(edges) * density
    cumulative = np.r_[0.0, np.cumsum(masses)]
    targets = np.linspace(0.0, cumulative[-1], steps + 1)
    cells = np.minimum(np.searchsorted(cumulative, targets, side="right") - 1, len(density) - 1)
    cells = np.maximum(cells, 0)
    grid = edges[cells] + (targets - cumulative[cells]) / density[cells]
    grid[0], grid[-1] = 0.0, 1.0
    if not np.all(np.diff(grid) > 0):
        raise ValueError("Non-increasing mesh")
    return grid


def oracle_density(problem, cells, terminal=False):
    """Analytic oracle monitor; excluded from deployable work comparisons."""
    edges = np.linspace(0.0, 1.0, cells + 1)
    mids = (edges[:-1] + edges[1:]) / 2.0
    coefficient = problem.local_coefficient(mids)
    if terminal:
        coefficient = coefficient * problem.terminal_weight(mids)
    return edges, np.sqrt(coefficient)


def local_errors(problem, grid, method, ledger):
    """Exact-start one-step errors, measured separately from deployment cost."""
    exact = problem.exact(grid)
    errors = np.empty(len(grid) - 1)
    f = CountedRHS(problem, ledger, "measurement_rhs")
    for i, h in enumerate(np.diff(grid)):
        if method == "euler":
            value = euler_step(f, float(grid[i]), float(exact[i]), float(h))
        else:
            value = euler_heun_step(f, float(grid[i]), float(exact[i]), float(h))[1]
        errors[i] = abs(float(exact[i + 1]) - value)
    return errors, f.calls


def scalar_probe(problem, t, h, ledger):
    """Compare an exact-start embedded discrepancy with true one-step errors."""
    f = CountedRHS(problem, ledger, "estimator_probe_rhs")
    y, target = float(problem.exact(t)), float(problem.exact(t + h))
    pe, ph = euler_heun_step(f, t, y, h)
    delta = abs(ph - pe)
    error_e, error_h = abs(target - pe), abs(target - ph)
    leading = float(problem.local_coefficient(t)) * h**2
    return dict(problem=problem.name, time=t, h=h, discrepancy=delta,
                euler_local_error=error_e, heun_local_error=error_h,
                effectivity=delta / error_e, leading_term=leading,
                rhs_calls=f.calls)
