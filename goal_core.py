"""Deployable scalar pilot monitors and evaluation-only exact problems.

Constructors accept ``Model``, which intentionally exposes neither exact answers
nor true propagation weights. RHS and analytic-Jacobian calls have separate
ledgers; density inversion and scalar exponential algebra are not RHS calls.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Model:
    """Only information available to a numerical algorithm on [0, 1]."""
    family: str
    parameter: float
    initial: float

    def rhs(self, t, y):
        """Return f(t,y), accepting scalars or NumPy arrays."""
        if self.family == "decay":
            return -self.parameter * y
        if self.family == "variable_rate":
            return (-1.0 + self.parameter * t**2) * y
        if self.family == "logistic":
            return self.parameter * y * (1.0 - y)
        raise ValueError(self.family)

    def jacobian(self, t, y):
        """Analytic df/dy, charged separately from RHS evaluations."""
        if self.family == "decay":
            return -self.parameter + np.zeros_like(np.asarray(t))
        if self.family == "variable_rate":
            return -1.0 + self.parameter * np.asarray(t)**2
        if self.family == "logistic":
            return self.parameter * (1.0 - 2.0 * np.asarray(y))
        raise ValueError(self.family)


@dataclass(frozen=True)
class ExactProblem:
    """Evaluation information, kept outside the deployable model API."""
    case_id: str
    model: Model

    def exact(self, t):
        t = np.asarray(t, dtype=float)
        p, y0, family = self.model.parameter, self.model.initial, self.model.family
        if family == "decay":
            return y0 * np.exp(-p * t)
        if family == "variable_rate":
            return y0 * np.exp(-t + p * t**3 / 3.0)
        if family == "logistic":
            return 1.0 / (1.0 + (1.0 / y0 - 1.0) * np.exp(-p * t))
        raise ValueError(family)

    def signed_coefficient(self, t):
        """Exact leading Euler defect coefficient y''(t)/2, for diagnostics."""
        t = np.asarray(t)
        y = self.exact(t)
        if self.model.family == "decay":
            return 0.5 * self.model.parameter**2 * y
        if self.model.family == "variable_rate":
            a = -1.0 + self.model.parameter * t**2
            return 0.5 * (2.0 * self.model.parameter * t + a*a) * y
        r = self.model.parameter
        return 0.5 * r*r * y * (1.0-y) * (1.0-2.0*y)

    def propagation(self, t):
        """Exact d y(1) / d y(t); never supplied to a deployable monitor."""
        t = np.asarray(t)
        if self.model.family == "decay":
            return np.exp(-self.model.parameter * (1.0-t))
        if self.model.family == "variable_rate":
            p = self.model.parameter
            return np.exp(-(1.0-t) + p*(1.0-t**3)/3.0)
        y, terminal = self.exact(t), float(self.exact(1.0))
        return terminal*(1.0-terminal)/(y*(1.0-y))


class Counter:
    """Ledger wrapper; each scalar callback invocation is exactly one call."""
    def __init__(self, callback, ledger, role):
        self.callback, self.ledger, self.role = callback, ledger, role
        self.calls = 0

    def __call__(self, t, y):
        self.calls += 1
        self.ledger[self.role] = self.ledger.get(self.role, 0) + 1
        return self.callback(t, y)


def integrate(model, grid, method, ledger, role="deployment_rhs"):
    """Integrate on a prescribed positive grid; return values and RHS count."""
    f = Counter(model.rhs, ledger, role)
    y = np.empty(len(grid)); y[0] = model.initial
    for i, h in enumerate(np.diff(grid)):
        k1 = f(float(grid[i]), float(y[i]))
        if method == "euler":
            y[i+1] = y[i] + h*k1
        elif method == "heun":
            predicted = y[i] + h*k1
            k2 = f(float(grid[i+1]), float(predicted))
            y[i+1] = y[i] + 0.5*h*(k1+k2)
        else:
            raise ValueError(method)
    return y, f.calls


def make_pilot(model, steps, floor_relative, ledger, with_propagation):
    """Heun pilot, signed defect coefficient and optional adjoint monitor.

    Jacobians at all M+1 pilot nodes yield cellwise trapezoidal integrals.
    Reversed cumulative integrals solve z'=-f_y z, z(1)=1 in log form.
    No exact solution is accessible through ``model``.
    """
    edges = np.linspace(0.0, 1.0, steps+1)
    y = np.empty(steps+1); y[0] = model.initial
    signed = np.empty(steps)
    f = Counter(model.rhs, ledger, "construction_rhs")
    for i, h in enumerate(np.diff(edges)):
        k1 = f(float(edges[i]), float(y[i]))
        predicted = y[i] + h*k1
        k2 = f(float(edges[i+1]), float(predicted))
        y[i+1] = y[i] + 0.5*h*(k1+k2)
        signed[i] = (y[i+1]-predicted)/(h*h)
    coefficient = np.abs(signed)
    floor = max(float(coefficient.max())*floor_relative, np.finfo(float).tiny)
    coefficient = np.maximum(coefficient, floor)
    pilot = dict(edges=edges, values=y, signed_coefficient=signed,
                 local_density=np.sqrt(coefficient), rhs_calls=f.calls,
                 jacobian_calls=0, floor=floor)
    if with_propagation:
        jac = Counter(model.jacobian, ledger, "construction_jacobian")
        j = np.array([jac(float(t), float(v)) for t, v in zip(edges, y)])
        cell_integrals = 0.5*np.diff(edges)*(j[:-1]+j[1:])
        log_z = np.r_[np.cumsum(cell_integrals[::-1])[::-1], 0.0]
        log_z_mid = log_z[1:] + 0.5*cell_integrals
        log_monitor = 0.5*(np.log(coefficient)+log_z_mid)
        # A common scale cancels out of cumulative monitor inversion.
        density = np.exp(log_monitor-float(np.max(log_monitor)))
        pilot.update(jacobian=j, log_z_edges=log_z,
                     propagation_midpoint=np.exp(log_z_mid),
                     goal_density=density, jacobian_calls=jac.calls)
    return pilot


def mesh(edges, density, steps):
    """Exactly invert a positive piecewise-constant monitor's cumulative mass."""
    if steps < 1 or not np.all(np.isfinite(density)) or not np.all(density > 0):
        raise ValueError("Non-positive steps or monitor")
    cumulative = np.r_[0.0, np.cumsum(np.diff(edges)*density)]
    targets = np.linspace(0.0, float(cumulative[-1]), steps+1)
    cells = np.clip(np.searchsorted(cumulative, targets, side="right")-1, 0, len(density)-1)
    grid = edges[cells] + (targets-cumulative[cells])/density[cells]
    grid[0], grid[-1] = 0.0, 1.0
    if not np.all(np.diff(grid) > 0):
        raise ValueError("Non-increasing grid")
    return grid


def predicted_endpoint_defect(pilot, grid):
    """Signed leading sum z(t_{i+1}) C_hat(t_i) h_i^2; diagnostic only."""
    cells = np.clip(np.searchsorted(pilot["edges"], grid[:-1], side="right")-1,
                    0, len(pilot["signed_coefficient"])-1)
    z = np.exp(np.interp(grid[1:], pilot["edges"], pilot["log_z_edges"]))
    terms = z*pilot["signed_coefficient"][cells]*np.diff(grid)**2
    return float(math.fsum(terms)), terms


def oracle_monitor(problem, cells, goal, floor_relative):
    """Evaluation-only oracle using exact coefficients and optional propagation."""
    edges = np.linspace(0.0, 1.0, cells+1)
    mids = 0.5*(edges[:-1]+edges[1:])
    c = np.abs(problem.signed_coefficient(mids))
    if goal:
        c = c*problem.propagation(mids)
    floor = max(float(c.max())*floor_relative, np.finfo(float).tiny)
    return edges, np.sqrt(np.maximum(c, floor))


def evaluate(problem, grid, values):
    """Exact-answer measurements; they are outside deployment work accounting."""
    exact = problem.exact(grid)
    signed = float(exact[-1]-values[-1])
    common = np.linspace(0.0, 1.0, 1001)
    interpolated = np.interp(common, grid, values)
    return dict(signed_endpoint_error=signed, endpoint_error=abs(signed),
                node_max_error=float(np.max(np.abs(exact-values))),
                common_grid_max_error=float(np.max(np.abs(problem.exact(common)-interpolated))),
                finite=bool(np.all(np.isfinite(values))))
