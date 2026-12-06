"""One-expiration simulation of constrained call-price fits. Run from any directory."""
from __future__ import annotations
import argparse
from pathlib import Path
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parent
LOW, HIGH, SPOT, EXPIRY = 80.0, 120.0, 100.0, 0.25
CENTERS = np.arange(76., 125., 2.)
QUOTES = np.linspace(LOW, HIGH, 20)
GRIDS = (5, 9, 17, 33, 65, 129)
RIDGE, PENALTY, TOL = 1e-4, 10.0, 1e-6
SCENARIOS = ((.10, 2.5), (.03, 2.5), (.20, 2.5), (.10, 4.0))
MASTER_SEED = 73021

def midpoints(lo, hi, n):
    return lo + (np.arange(n) + .5) * (hi - lo) / n

def bs(strikes, vol, curvature=False):
    scaled_vol = np.asarray(vol) * np.sqrt(EXPIRY)
    d2 = np.log(SPOT / strikes) / scaled_vol - scaled_vol / 2
    if curvature:
        return np.exp(-.5*d2*d2)/(np.sqrt(2*np.pi)*strikes*scaled_vol)
    return SPOT * ndtr(d2 + scaled_vol) - strikes * ndtr(d2)

def truth(strikes, curvature=False):
    return (bs(strikes, .15, curvature) + bs(strikes, .35, curvature)) / 2

def features(strikes, width, curvature=False):
    offsets = (strikes[:, None] - CENTERS) / width
    value = np.exp(-.5*offsets**2)
    return value * (offsets**2 - 1) / width**2 if curvature else value

def implied_vol(strikes, prices):
    """Vectorized bisection. Mark invalid or unbracketed prices explicitly."""
    left, right = np.full(len(strikes), .0001), np.full(len(strikes), 5.)
    ok = (prices > bs(strikes, left)) & (prices < bs(strikes, right))
    for _ in range(38):
        middle = (left + right) / 2
        too_low = bs(strikes, middle) < prices
        left = np.where(too_low, middle, left)
        right = np.where(too_low, right, middle)
    return np.where(ok, (left+right)/2, np.nan)

class Design:
    def __init__(self, width, audit_n=4096):
        self.width = width
        self.obs = features(QUOTES, width)
        self.prior_obs = bs(QUOTES, .25)
        hessian = self.obs.T @ self.obs / len(QUOTES) + RIDGE * np.eye(len(CENTERS))
        chol = np.linalg.cholesky(hessian)
        self.inv_transpose = solve_triangular(chol.T, np.eye(len(CENTERS)))
        self.readout = np.linalg.solve(hessian, self.obs.T/len(QUOTES))
        self.checkpoints = {}
        for n in GRIDS:
            k = np.linspace(LOW, HIGH, n)
            curvature_basis = features(k, width, True)
            self.checkpoints[n] = (k, bs(k, .25, True), curvature_basis, curvature_basis @ self.inv_transpose)
        self.audit = midpoints(LOW, HIGH, audit_n)
        self.prior_curv = bs(self.audit, .25, True)
        self.curv_basis = features(self.audit, width, True)
        self.price_diff = bs(self.audit, .25) - truth(self.audit)
        self.price_basis = features(self.audit, width)
        self.iv_k = midpoints(LOW, HIGH, 401)
        self.true_iv = implied_vol(self.iv_k, truth(self.iv_k))
        self.iv_prior = bs(self.iv_k, .25)
        self.iv_basis = features(self.iv_k, width)
        self.butterflies = {}
        for half_width in (1.0, 2.5):
            k = midpoints(LOW + half_width, HIGH - half_width, audit_n)
            left, right = k - half_width, k + half_width
            base = bs(left, .25) - 2*bs(k, .25) + bs(right, .25)
            basis = features(left, width) - 2*features(k, width) + features(right, width)
            self.butterflies[half_width] = (k, base, basis)

def hard_projection(A, b):
    # Whiten the quadratic part; z=0 is the unconstrained optimum.
    if np.min(b) >= 0:
        return np.zeros(A.shape[1]), np.zeros(len(b))
    result = minimize(lambda z: .5*z@z, np.zeros(A.shape[1]), jac=lambda z:z,
                      constraints=[dict(type='ineq', fun=lambda z:b+A@z, jac=lambda z:A)],
                      method='SLSQP', options=dict(ftol=1e-12, maxiter=250))
    if not result.success or np.min(b + A@result.x) < -1e-8:
        raise RuntimeError(f"hard feasibility failure: {result.message}")
    multipliers = result.multipliers
    if np.max(abs(result.x - A.T@multipliers)) > 1e-6:
        raise RuntimeError("hard stationarity failure")
    return result.x, multipliers

def soft_projection(A, b, hard_z, multipliers):
    # A linear hinge is exact when a hard optimum has multipliers <= lambda/n.
    cap = PENALTY/len(b)
    if multipliers.max() <= cap:
        return hard_z, True
    # Solve the epigraph QP. Add omitted constraints if their hinge is nonzero.
    active = np.flatnonzero((b < 0) | (multipliers > 1e-10))
    p = A.shape[1]
    z = hard_z
    while True:
        subset = A[active]
        n = len(active)
        jacobian = np.column_stack((subset, np.eye(n)))
        base = b[active]
        start = np.r_[z, np.maximum(0, -(base + subset @ z))]
        grad_tail = np.full(n, cap)
        result = minimize(lambda u:.5*u[:p]@u[:p] + cap*u[p:].sum(), start,
                          jac=lambda u:np.r_[u[:p], grad_tail],
                          constraints=[dict(type='ineq', fun=lambda u:base+jacobian@u, jac=lambda u:jacobian)],
                          bounds=[(None,None)]*p + [(0,None)]*n, method='SLSQP',
                          options=dict(ftol=1e-12, maxiter=300))
        if not result.success:
            raise RuntimeError(f"soft solver failed: {result.message}")
        z = result.x[:p]
        remaining = np.setdiff1d(np.flatnonzero(b + A@z < -1e-9), active)
        if not len(remaining):
            return z, False
        active = np.union1d(active, remaining)

def measure(design, coefs, grid):
    q = design.prior_curv + design.curv_basis@coefs
    invalid = q < -TOL
    price_error = design.price_diff + design.price_basis @ coefs
    iv = implied_vol(design.iv_k, design.iv_prior + design.iv_basis @ coefs)
    valid = np.isfinite(iv)
    m = dict(price_rmse_cents=100*np.sqrt(np.mean(price_error**2)),
             iv_rmse_pp=100*np.sqrt(np.mean((iv[valid]-design.true_iv[valid])**2)) if valid.any() else np.nan,
             iv_invalid=int((~valid).sum()), worst_curvature=max(0., -np.min(q)),
             negative_share=invalid.mean(), offgrid_fail=invalid.any(),
             grid_min=np.nan, grid_pass=np.nan, false_pass=np.nan, hidden_interval=np.nan)
    for half_width, (strikes, base, basis) in design.butterflies.items():
        costs = base + basis @ coefs
        idx = np.argmin(costs)
        key = 'butterfly_credit_cents' if half_width==1. else 'butterfly_2p5_credit_cents'
        m[key] = max(0., -100*costs[idx])
        if half_width==1.:
            m['butterfly_center'] = strikes[idx]
    if grid:
        nodes, base, basis, _ = design.checkpoints[grid]
        node_q = base + basis @ coefs
        endpoints_ok = node_q >= -TOL
        idx = np.searchsorted(nodes, design.audit) - 1
        m.update(grid_min=node_q.min(), grid_pass=bool(endpoints_ok.all()),
                 false_pass=bool(endpoints_ok.all() and invalid.any()),
                 hidden_interval=bool((endpoints_ok[idx] & endpoints_ok[idx+1] & invalid).any()))
    return m

def fit_draw(design, noise, seed):
    rng = np.random.default_rng(MASTER_SEED + seed)
    obs = truth(QUOTES) + noise*rng.standard_normal(len(QUOTES))
    unconstrained = design.readout @ (obs - design.prior_obs)
    fits = [('none',0,unconstrained,False)]
    for grid in GRIDS:
        _, base, basis, A = design.checkpoints[grid]
        b = base + basis@unconstrained
        hard_z, multipliers = hard_projection(A, b)
        soft_z, exact = soft_projection(A, b, hard_z, multipliers)
        fits.extend([('hard',grid,unconstrained + design.inv_transpose@hard_z,True),
                     ('soft',grid,unconstrained + design.inv_transpose@soft_z,exact)])
    return fits

def run(seeds, out):
    out.mkdir(parents=True, exist_ok=True)
    rows, weight_rows = [], []
    for noise, width in SCENARIOS:
        design = Design(width)
        for seed in range(seeds):
            metrics = {}
            for mode, grid, weight, exact in fit_draw(design, noise, seed):
                if mode=='soft' and exact:
                    item = metrics[grid].copy()
                else:
                    item = measure(design, weight, grid)
                metrics[grid] = item
                rows.append(dict(seed=seed,noise=noise,width=width,mode=mode,grid=grid,
                                 spacing=(HIGH-LOW)/(grid-1) if grid else np.nan,soft_equals_hard=exact if mode=='soft' else np.nan,
                                 **item))
                weight_rows.append(dict(seed=seed,noise=noise,width=width,mode=mode,grid=grid,
                                        **{f'w{i:02}':v for i,v in enumerate(weight)}))
        print(f'Completed noise={noise:.2f}, width={width:.1f}, {seeds} draws', flush=True)
    pd.DataFrame(rows).to_csv(out/'runs.csv',index=False)
    pd.DataFrame(weight_rows).to_csv(out/'weights.csv',index=False)
    eps = np.asarray([np.random.default_rng(MASTER_SEED+i).standard_normal(len(QUOTES)) for i in range(seeds)])
    pd.DataFrame(dict(seed=np.repeat(np.arange(seeds),len(QUOTES)), strike=np.tile(QUOTES,seeds),
                      clean_price=np.tile(truth(QUOTES),seeds),standardized_noise=eps.ravel())).to_csv(out/'quotes.csv',index=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seeds',type=int,default=120)
    ap.add_argument('--out',type=Path,default=ROOT/'outputs')
    args=ap.parse_args()
    run(args.seeds,args.out)
