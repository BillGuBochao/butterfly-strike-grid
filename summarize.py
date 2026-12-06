"""Summarize paired draws and select the example closest to the median coarse-grid violation."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import experiment as sim

OUT = Path(__file__).resolve().parent / 'outputs'

def summarize(out=OUT):
    data = pd.read_csv(out/'runs.csv')
    keys = ['noise','width','mode','grid']
    out_rows = []
    for key, group in data.groupby(keys):
        row = dict(zip(keys, key))
        row['draws'] = len(group)
        for metric in ('price_rmse_cents', 'iv_rmse_pp', 'worst_curvature','negative_share','butterfly_credit_cents','butterfly_2p5_credit_cents'):
            for label, q in (('median',.5),('q25',.25),('q75',.75),('q95',.95),('max',1.0)):
                row[f'{metric}_{label}'] = group[metric].quantile(q)
        for flag in ('grid_pass','false_pass','hidden_interval','offgrid_fail','soft_equals_hard'):
            row[f'{flag}_count'] = group[flag].dropna().astype(bool).sum() if group[flag].notna().any() else np.nan
        row['butterfly_over_1cent_count'] = (group.butterfly_credit_cents > 1.).sum()
        row['butterfly_over_0p01cent_count'] = (group.butterfly_credit_cents > .01).sum()
        row['iv_invalid_total'] = group.iv_invalid.sum()
        row['grid_min_lowest'] = group.grid_min.min()
        ci = binomtest(int(row['butterfly_over_1cent_count']),len(group)).proportion_ci(.95,method='exact')
        row['over_1cent_ci_lo'],row['over_1cent_ci_hi']=ci.low,ci.high
        out_rows.append(row)
    pd.DataFrame(out_rows).to_csv(out/'summary.csv',index=False)
    comparisons=[]
    for (noise,width),scenario in data.groupby(['noise','width']):
        soft=scenario[(scenario['mode']=='soft') | (scenario['mode']=='none')]
        for first,second in [(0,5),(5,17),(5,65),(17,33),(33,65),(65,129),(0,129)]:
            for metric in ('price_rmse_cents','iv_rmse_pp','worst_curvature','butterfly_credit_cents'):
                wide=soft.pivot(index='seed',columns='grid',values=metric)
                changes=(wide[second]-wide[first]).to_numpy()
                rng=np.random.default_rng(602)
                indices=rng.integers(0,len(changes),size=(5000,len(changes)))
                bootstrap=np.median(changes[indices],axis=1)
                comparisons.append(dict(noise=noise,width=width,first=first,second=second,metric=metric,
                              paired_median=np.median(changes),mean_change=changes.mean(),
                              ci_low=np.quantile(bootstrap,.025),ci_high=np.quantile(bootstrap,.975),
                              decreased=(changes < -1e-10).sum(), pairs=len(changes)))
    pd.DataFrame(comparisons).to_csv(out/'paired.csv',index=False)
    coarse=data.query("noise==.10 and width==2.5 and grid==5 and mode=='hard'").sort_values('seed')
    target=coarse.worst_curvature.median()
    seed=coarse.loc[(coarse.worst_curvature-target).abs().idxmin(),'seed']
    fits=pd.read_csv(out/'weights.csv').query("noise==.10 and width==2.5 and mode=='hard' and seed==@seed")
    strike=np.linspace(sim.LOW,sim.HIGH,2001)
    example=dict(strike=strike,truth_curvature=sim.truth(strike,True))
    nodes=[]
    for grid in (5,17,65):
        w=fits[fits.grid==grid].filter(regex='^w[0-9]').to_numpy()[0]
        example[f'c{grid}']=sim.bs(strike,.25,True)+sim.features(strike,2.5,True)@w
        grid_k=np.linspace(sim.LOW,sim.HIGH,grid)
        grid_q=sim.bs(grid_k,.25,True)+sim.features(grid_k,2.5,True)@w
        nodes.extend(dict(grid=grid,strike=k,curvature=q) for k,q in zip(grid_k,grid_q))
    pd.DataFrame(example).to_csv(out/'example.csv',index=False)
    pd.DataFrame(nodes).to_csv(out/'example_nodes.csv',index=False)
    (out/'example_seed.txt').write_text(f'{seed}\n')
if __name__=='__main__':
    summarize()
