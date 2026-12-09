from icl import *
from structured import LOG

def physical_prediction(a,b,ly):
 n=len(a)
 v=pd.concat([a,b], ignore_index=True)
 nums=v.select_dtypes('number').columns
 fs=v[nums].replace([np.inf,-np.inf],np.nan)
 q=fs.iloc[:n].quantile([.001,.25,.5,.75,.999])
 scale=((q.loc[.75]-q.loc[.25])/1.349).replace(0,1)
 max_f=q.loc[.999]
 min_f=q.loc[.001]
 inf_count=fs.isna().sum(axis=1)
 fs = fs.mask(v[nums]==np.inf,max_f+2*scale,axis=1).mask(v[nums]==-np.inf,min_f-2*scale,axis=1)
 z=((fs-q.loc[.5])/scale)
 tail=np.log1p((z.abs()-2.5).clip(lower=0))
 anomaly=tail.sum(axis=1)
 invalid=(fs.temp_mean_c.gt(fs.temp_max_mean_c).astype(int)+fs.temp_mean_c.lt(fs.temp_min_mean_c)
          +fs.soil_moisture_min_pct.gt(fs.soil_moisture_avg_pct)+fs.harvest_doy.le(fs.sowing_doy)
          +fs.precip_critical_mm.lt(0)+fs.gdd_10.lt(0))
 enriched={
  'invalid_relations':invalid,'nonfinite_count':inf_count,'tail_total':anomaly,
  'tail_peak':tail.max(axis=1),'climate_tail':tail.iloc[:,3:14].sum(axis=1),
  'soil_tail':tail.iloc[:,14:23].sum(axis=1),'operations_tail':tail.iloc[:,23:].sum(axis=1),
  'season':fs.harvest_doy-fs.sowing_doy,
  'day_heat_gap':fs.temp_max_mean_c-fs.temp_mean_c,
  'night_heat_gap':fs.temp_mean_c-fs.temp_min_mean_c,
  'min_moisture_gap':fs.soil_moisture_avg_pct-fs.soil_moisture_min_pct,
  'gdd_heat_gap':fs.gdd_10/70-fs.heat_days_ge30,
 }
 v[nums]=fs
 data=v.assign(**enriched)
 weight=(1+.3*anomaly+.10*(tail*tail).sum(axis=1)+.30*invalid+.4*inf_count)**.52
 m=TabICLRegressor(model_path=ckpt,allow_auto_download=False,n_estimators=2,norm_methods=['none','power'],
                    outlier_threshold=7.,random_state=293,n_jobs=4,batch_size=1,device='cpu',use_amp=False)
 m.fit(data.iloc[:n],(ly-3.6)/weight.iloc[:n].to_numpy())
 p=m.predict(data.iloc[n:])
 return 3.6+p*weight.iloc[n:].to_numpy()
if __name__=='__main__':
 o=np.zeros(len(y))
 for k,(i,j) in enumerate(KFold(5,shuffle=True,random_state=42).split(X)):
  o[j]=physical_prediction(X.iloc[i],X.iloc[j],y[i])
  print(k,np.sqrt(np.mean((o[j]-y[j])**2)),flush=True)
  np.save('.yield_experiments/physical_oof',o)
