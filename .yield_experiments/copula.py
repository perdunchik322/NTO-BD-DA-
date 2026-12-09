"""Fold-local numerical transformations for the crop tabular experiments."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import t as student
from sklearn.covariance import LedoitWolf
from sklearn.model_selection import KFold
from sklearn.preprocessing import QuantileTransformer
from tabicl import TabICLRegressor
from threadpoolctl import threadpool_limits

CHECKPOINT = Path('/tmp/nto-yield-tabicl-v2.ckpt')
TARGET = 'yield_t_ha'
LOG = ['precip_season_mm', 'precip_critical_mm', 'field_area_ha',
       'fertilizer_n_kg_ha','fertilizer_p_kg_ha','fertilizer_k_kg_ha',
       'organic_kg_ha', 'irrigation_mm','machinery_power_hp','labor_hours_ha','wind_speed_avg']
CONTRASTS = {
 'season_days':('harvest_doy','sowing_doy',1),
 'heat_gap':('gdd_10','heat_days_ge30',70),
 'night_temp_gap':('temp_mean_c','temp_min_mean_c',1),
 'day_temp_gap':('temp_max_mean_c','temp_mean_c',1),
 'moisture_gradient':('soil_moisture_avg_pct','soil_moisture_min_pct',1),
}

def inputs(a,b,mode):
    n=len(a)
    raw=pd.concat([a,b], ignore_index=True).replace([np.inf,-np.inf],np.nan)
    num=raw.select_dtypes('number')
    mask=num.iloc[:n].nunique().gt(8)
    columns=list(mask[mask].index)
    x=num[columns].copy()
    center=x.iloc[:n].median()
    iqr=((x.iloc[:n].quantile(.75)-x.iloc[:n].quantile(.25))/1.349).replace(0,1)
    z=((x-center)/iqr).fillna(0)
    tails=np.log1p((z.abs()-2.5).clip(lower=0))
    missing=num.isna().sum(axis=1)
    sigma=np.sqrt(1+.12*tails.sum(axis=1)+.09*(tails*tails).sum(axis=1)+.28*missing)
    extras={name:num[a]-mult*num[b] for name,(a,b,mult) in CONTRASTS.items()}
    few_phenology=['season_days','heat_gap','night_temp_gap','day_temp_gap','moisture_gradient']
    logs=x[LOG]
    x[LOG]=np.log((logs+.04*center[LOG]).clip(lower=.1))
    transformed_center=x.iloc[:n].median()
    transformed_iqr=((x.iloc[:n].quantile(.75)-x.iloc[:n].quantile(.25))/1.349).replace(0,1)
    normalized=(x-transformed_center)/transformed_iqr
    quantile=QuantileTransformer(n_quantiles=400,output_distribution='uniform',random_state=42).fit(x.iloc[:n])
    percentiles=quantile.transform(x)
    t_values=student.ppf(percentiles.clip(.002,.998),df=5)
    mixed = .50*normalized.clip(-9,9).to_numpy() + .50*t_values
    mixed=pd.DataFrame(mixed,columns=columns)
    if mode=='rank':
        raw[columns]=mixed
    elif mode=='divide':
        raw[columns]=mixed.div(sigma**.65,axis=0)
        extras.update({f'severity_{key}': tails[[c for c in cols if c in tails]].sum(axis=1)
            for key, cols in {
            'weather':list(num.columns[3:14]),
            'soil':list(num.columns[14:23]),
            'farm':list(num.columns[23:])}.items()})
    elif mode=='conditional':
        core=mixed.fillna(0)
        clean=sigma.iloc[:n]<=sigma.iloc[:n].quantile(.72)
        precision=LedoitWolf().fit(core.iloc[:n][clean]).precision_
        conditional = (core @ precision) / precision.diagonal()
        keys=['fertilizer_k_kg_ha','heat_days_ge30','sowing_doy','temp_min_mean_c',
              'soil_ph','machinery_power_hp','soil_moisture_min_pct','precip_critical_mm']
        extras.update({f'conditional_{name}': conditional[core.columns.get_loc(name)] for name in keys})
    else:
        raise ValueError(mode)
    frame=raw.assign(**extras,tail_total=tails.sum(axis=1),tail_peak=tails.max(axis=1),missing=missing)
    return frame, sigma.to_numpy()

def predict(a,b,y,mode):
    d,s=inputs(a,b,mode)
    seed={'divide':314, 'rank':91,'conditional':593}[mode]
    m=TabICLRegressor(model_path=CHECKPOINT, allow_auto_download=False, n_estimators=1,
                      norm_methods='none',outlier_threshold=8.,random_state=seed,
                      n_jobs=4,batch_size=1,device='cpu',use_amp=False)
    n=len(a)
    m.fit(d.iloc[:n],(y-3.6)/s[:n])
    return 3.6+s[n:]*m.predict(d.iloc[n:])

def measure(model, modes, output):
    import os
    d=pd.read_csv('2stage/1task/train.csv')
    y=np.log1p(d.pop(TARGET).to_numpy())
    file=Path(output).with_suffix('.npy')
    o=np.load(file) if file.exists() else np.full((len(modes),len(y)), np.nan)
    splits=list(KFold(5,shuffle=True,random_state=42).split(d))
    ids=list(map(int,os.getenv('YIELD_FOLDS','0,1,2,3,4').split(',')))
    with threadpool_limits(limits=3):
        for k in ids:
            i,j=splits[k]
            for u,mode in enumerate(modes):
                o[u,j]=model(d.iloc[i],d.iloc[j],y[i],mode)
                print(k,mode,np.sqrt(np.mean((o[u,j]-y[j])**2)),flush=True)
            np.save(output,o)

if __name__=='__main__':
    import sys
    modes=sys.argv[1:]
    measure(predict,modes,'.yield_experiments/copula_'+'_'.join(modes))
