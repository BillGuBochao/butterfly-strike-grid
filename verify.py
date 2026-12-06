"""Independent numerical audit of saved readout coefficients and metrics."""
from pathlib import Path
import argparse
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from scipy.stats import lognorm, norm

CENTERS = np.arange(76., 126., 2.)
TOL = 1e-6


def call(k, vol):
    """Expected call payoff, using first tilted moment and survival probability."""
    sd = vol * .5
    mu = np.log(100.) - .5 * sd**2
    return 100*norm.sf((np.log(k)-mu-sd**2)/sd) - k*norm.sf((np.log(k)-mu)/sd)


def density(k, vol):
    sd = vol*.5
    return lognorm.pdf(k, s=sd, scale=100*np.exp(-.5*sd**2))


def basis(k, width, order=0):
    offsets = k[:,None] - CENTERS[None,:]
    original = np.exp(-offsets**2 / (2*width**2))
    if order == 2:
        return original*(offsets**2/width**4 - 1./width**2)
    return original


def samples(lo, hi, count):
    edges = np.linspace(lo, hi, count+1)
    return .5*(edges[1:]+edges[:-1])


def certificates(data, quotes):
    """Recover dual variables from optimality conditions in ORIGINAL weight space.
    Evaluate an independent primal-dual gap for all fits, including soft violations.
    There is no need to rerun the production primal solver or trust its diagnostics.
    """
    worst_gap = 0.
    largest_hard_violation = 0.
    worst_stationarity = 0.
    for (noise, width, grid), group in data.groupby(['noise','width','grid']):
        strike = quotes[0].strike.to_numpy()
        fquote = basis(strike,width)
        hessian = fquote.T @ fquote / len(strike) + 1e-4*np.eye(len(CENTERS))
        nodes = np.linspace(80,120,grid)
        deriv, prior = basis(nodes,width,2),density(nodes,.25)
        for row in group.itertuples(index=False):
            w = np.array(row[-len(CENTERS):])
            observations = quotes[row.seed]
            y = observations.clean_price.to_numpy() + noise*observations.standardized_noise.to_numpy() - call(strike,.25)
            linear = fquote.T @ y / len(strike)
            residual_grad = hessian@w-linear
            q = prior+deriv@w
            alpha=np.zeros(grid)
            if grid:
                if row.mode=="soft":
                    alpha[q< -1e-8] = 10./grid
                else:
                    largest_hard_violation = max(largest_hard_violation,-q.min())
                active = np.abs(q)<=1e-8
                if np.any(active):
                    cap = 10./grid if row.mode=="soft" else np.inf
                    alpha[active]=lsq_linear(deriv[active].T,residual_grad-deriv.T@alpha,
                                              bounds=(0,cap),method='bvls',tol=1e-13).x
            primal = .5*np.mean((fquote@w-y)**2)+.5e-4*(w@w)
            if row.mode=='soft':
                primal+=10*np.mean(np.maximum(0.,-q))
            shifted=linear+deriv.T@alpha
            dual=.5*np.mean(y*y)-prior@alpha-.5*shifted@np.linalg.solve(hessian,shifted)
            worst_gap=max(worst_gap,abs(primal-dual))
            worst_stationarity=max(worst_stationarity,np.max(np.abs(residual_grad-deriv.T@alpha)))
    return largest_hard_violation,worst_gap,worst_stationarity


def audit_resolution(main, cols):
    results={}
    for count in (4096,32768):
        stride=samples(80,120,count)
        if count>4096:
            stride=np.r_[80.,stride,120.]
        pu=density(stride,.25)
        U=basis(stride,2.5,2)
        k=samples(81,119,count)
        if count>4096:
            k=np.r_[81.,k,119.]
        pb=call(k-1,.25)+call(k+1,.25)-2.*call(k,.25)
        B=basis(k-1,2.5)+basis(k+1,2.5)-2*basis(k,2.5)
        output=[]
        for start in range(0,len(main),12):
            W=main.iloc[start:start+12][cols].to_numpy().T
            curv=pu[:,None]+U@W
            fly=pb[:,None]+B@W
            output.append(np.column_stack((np.maximum(0.,-curv.min(axis=0)),
                                           np.maximum(0.,-100*fly.min(axis=0)))))
        results[count]=np.vstack(output)
    return results


def verify(out):
    weights=pd.read_csv(out/'weights.csv'); runs=pd.read_csv(out/'runs.csv')
    obs=pd.read_csv(out/'quotes.csv')
    cols=[f'w{i:02d}' for i in range(25)]
    combined=runs.merge(weights,validate='1:1',on=['noise','width','mode','grid','seed'])
    quotes={seed:g for seed,g in obs.groupby('seed')}
    k=quotes[0].strike.to_numpy()
    generation_gap=np.max(np.abs((call(k,.15)+call(k,.35))/2 - quotes[0].clean_price.to_numpy()))
    lines=[f"Saved fits: {len(combined)}. Matched noise draws: {len(quotes)} per scenario.",
           f"Independent call-mixture price agreement (max absolute dollars): {generation_gap:.3g}."]
    selected=combined.query('noise == .10 and width == 2.5 and seed == 0 and grid == 5 and mode == "soft"').iloc[0]
    w=selected[cols].to_numpy(float)
    strike=np.linspace(80.,120.,201)
    def fitted(x): return call(x,.25)+basis(x,2.5)@w
    step=.01
    fd=(-fitted(strike+2*step)+16*fitted(strike+step)-30*fitted(strike)+16*fitted(strike-step)-fitted(strike-2*step))/(12*step*step)
    exact=density(strike,.25)+basis(strike,2.5,2)@w
    diff=np.max(np.abs(fd-exact))
    lines.append(f"Five-point price finite difference vs analytic curvature at 201 strikes (one fitted curve), maximum absolute difference: {diff:.3g} per dollar.")
    hard_violation,gap,stationarity=certificates(combined,quotes)
    lines.extend([f"All-fit maximum hard-node feasibility shortfall: {hard_violation:.3g} per dollar.",
                  f"All-fit largest absolute primal-dual objective gap, recovered in original weight space: {gap:.3g}.",
                  f"All-fit maximum absolute stationarity residual: {stationarity:.3g}."])
    main=combined.query('noise == .10 and width == 2.5 and mode != "hard"').reset_index(drop=True)
    audited=audit_resolution(main,cols)
    reference=main[['worst_curvature','butterfly_credit_cents']].to_numpy()
    d=np.max(np.abs(audited[4096]-reference),axis=0)
    e=np.max(np.abs(audited[32768]-audited[4096]),axis=0)
    sign_flips=np.count_nonzero((audited[4096][:,0]>TOL)!=(audited[32768][:,0]>TOL))
    credit_flips=np.count_nonzero((audited[4096][:,1]>=1.)!=(audited[32768][:,1]>=1.))
    lines.extend([f"Primary uncontrolled and soft fits audited: {len(main)}.",
                  f"Recomputed original 4,096-point audit (max abs error): curvature {d[0]:.3g} per dollar, $1-half-width butterfly credit {d[1]:.3g} cents.",
                  f"Increasing audit to 32,768 midpoint strikes plus endpoints (max abs change over fits): curvature {e[0]:.3g} per dollar, $1-half-width butterfly credit {e[1]:.3g} cents.",
                  f"Curvature failure classifications changed: {sign_flips}/{len(main)}. One-cent butterfly credit classifications changed: {credit_flips}/{len(main)}."])
    assert generation_gap<1e-10 and diff<2e-8 and hard_violation<1e-8 and gap<1e-8
    assert d[0]<1e-10 and d[1]<1e-8
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'outputs')
    out=parser.parse_args().out
    report=verify(out)
    print(report,end='')
    (out/'verification.txt').write_text(report)
