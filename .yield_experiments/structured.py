from kernel import *
from scipy.special import ndtr
from sklearn.linear_model import Ridge
from scipy.optimize import least_squares
LOG=['precip_season_mm','precip_critical_mm','field_area_ha','fertilizer_n_kg_ha','fertilizer_p_kg_ha','fertilizer_k_kg_ha','organic_kg_ha','irrigation_mm','machinery_power_hp','labor_hours_ha','wind_speed_avg']
def features(a,b):
 v=pd.concat([a,b],ignore_index=True)
 n=len(a)
 num=v.select_dtypes('number').replace([np.inf,-np.inf],np.nan)
 z,q,c,h,s=raw_inputs(a,b)
 log=num[LOG]
 raw=np.log((log+(.04*log.iloc[:n].median())).clip(lower=.1)).fillna(np.log(log.iloc[:n].median()))
 raw=(raw-raw.iloc[:n].median())/((raw.iloc[:n].quantile(.75)-raw.iloc[:n].quantile(.25))/1.349)
 temp=num.copy()
 temp[LOG]=raw
 temp=temp.assign(sowing_days=temp.harvest_doy-temp.sowing_doy, min_gap=temp.temp_mean_c-temp.temp_min_mean_c,
 max_gap=temp.temp_max_mean_c-temp.temp_mean_c, heat_res=temp.gdd_10/70-temp.heat_days_ge30,
 soil_grad=temp.soil_moisture_avg_pct-temp.soil_moisture_min_pct)
 med=temp.iloc[:n].median()
 t=(temp.fillna(med)-med)/((temp.iloc[:n].quantile(.75)-temp.iloc[:n].quantile(.25))/1.349).replace(0,1)
 t=t.to_numpy(np.float32)
 return v,t,z,q,c,h,s, num.isna().sum(axis=1).to_numpy()

def predictions(a,b,y):
 v,t,z,q,c,h,s,miss=features(a,b)
 n=len(a)
 u=np.arcsinh(t)
 r=np.maximum(np.sqrt((t.clip(-10,10)**2).mean(axis=1)),.6)
 z2=np.arcsinh(z)
 pair=np.triu_indices(t.shape[1])
 raw=np.column_stack([u,t.clip(-10,10)*.4,z2*.55,q*.35,c*.75])
 tail=np.column_stack([r,h.max(axis=1),h.sum(axis=1),miss,(abs(t)>3).sum(1)])
 tail=(tail-tail[:n].mean(0))/(.1+tail[:n].std(0))
 p=[]
 for param in (u,t.clip(-8,8),q,z2):
  phi=np.column_stack([raw,tail*.45,
                       np.tanh(param*1.1)*.52,
                       (param**2).clip(0,30)*.36,
                       param*.28*tail[:,0,None],
                       param[:,pair[0]]*param[:,pair[1]]*.37/(1+.3*r[:,None]**2)] if param.shape[1]==38 else [raw,tail*.45,(param**2)*.3])
  for power in [0,1,2]:
   w=s**power
   for alpha in (40,120,350):
    p.append(3.6+w[n:]*Ridge(alpha=alpha).fit(phi[:n],(y-3.6)/w[:n]).predict(phi[n:]))
 return np.array(p)
if __name__=='__main__':
 o=None
 for k,(i,j) in enumerate(KFold(5,shuffle=True,random_state=42).split(X)):
  p=predictions(X.iloc[i],X.iloc[j],y[i])
  if o is None: o=np.zeros((len(p),len(X)))
  o[:,j]=p
  print(k,np.min(np.sqrt(np.mean((p-y[j])**2,axis=1))),flush=True)
 scores=np.sqrt(np.mean((o-y)**2,axis=1))
 for ix in np.argsort(scores)[:12]: print(ix,scores[ix])
 np.save('.yield_experiments/structured_oof',o)
