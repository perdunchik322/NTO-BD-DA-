import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys
import numpy as np,pandas as pd,torch
from torch import nn
from sklearn.preprocessing import OneHotEncoder,QuantileTransformer
from sklearn.model_selection import KFold
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
X=pd.read_csv('2stage/1task/train.csv');y=np.log1p(X.pop('yield_t_ha').to_numpy()).astype('float32'); Y=torch.from_numpy(y-3.6)
cv=list(KFold(5,shuffle=True,random_state=42).split(X))
def preprocess(train,test,kind):
 a=train.select_dtypes('number').replace([np.inf,-np.inf],np.nan)
 b=test[a.columns].replace([np.inf,-np.inf],np.nan)
 cat=train.select_dtypes('str').columns
 enc=OneHotEncoder(sparse_output=False,handle_unknown='ignore')
 ca=enc.fit_transform(train[cat]); cb=enc.transform(test[cat])
 skews=['precip_season_mm','precip_critical_mm','field_area_ha','fertilizer_n_kg_ha','fertilizer_p_kg_ha','fertilizer_k_kg_ha','organic_kg_ha','irrigation_mm','machinery_power_hp','labor_hours_ha','wind_speed_avg']
 def enrich(z):
  extra={
   'season':z.harvest_doy-z.sowing_doy,'day_range':z.temp_max_mean_c-z.temp_mean_c,'night_range':z.temp_mean_c-z.temp_min_mean_c,
   'heat':z.heat_days_ge30-z.gdd_10/70,'heat_temp':z.heat_days_ge30-z.temp_mean_c*.65,
   'gdd_temp':z.gdd_10-z.temp_mean_c*36,
   'moist_diff':z.soil_moisture_avg_pct-z.soil_moisture_min_pct,
  }
  return z.assign(**extra)
 a,b=enrich(a),enrich(b)
 med=a.median()
 scale=((a.quantile(.75)-a.quantile(.25))/1.349).replace(0,1)
 aa=((a-med)/scale).fillna(0).to_numpy(); bb=((b-med)/scale).fillna(0).to_numpy()
 t=QuantileTransformer(n_quantiles=400,output_distribution='normal',random_state=42)
 qa=t.fit_transform(a.fillna(med)).clip(-3.3,3.3); qb=t.transform(b.fillna(med)).clip(-3.3,3.3)
 def process(z,q,raw,cat):
  u=np.arcsinh(z)
  h=np.log1p((abs(z[:,:33])-2.5).clip(0))
  ex=np.column_stack([h.sum(1),h.max(1),(h>0).sum(1),raw.isna().sum(1)])
  q[:,[0,1,2,30-8,30-7]]=0 if False else q[:,[0,1,2,22,23]]
  lt=np.log1p(raw[skews].clip(lower=0).fillna(med).to_numpy())-np.log1p(med[skews].to_numpy())
  if kind=='asinh': cols=[u,ex,cat]
  if kind=='rank': cols=[u,q,lt,ex,cat]
  if kind=='rich': cols=[u,z.clip(-8,8)/2,q,lt,ex,cat]
  return torch.from_numpy(np.column_stack(cols).astype('float32')),torch.from_numpy((1+.22*h.sum(1)).astype('float32'))
 return process(aa,qa,a,ca),process(bb,qb,b,cb)
class Net(nn.Module):
 def __init__(self,n,mode):
  super().__init__()
  self.mode=mode
  self.skip=nn.Linear(n,1)
  self.first=nn.Linear(n,256)
  self.dropout=nn.Dropout(.10)
  self.middle=nn.Linear(256,256)
  self.end=nn.Linear(256,1)
  if mode=='square':
   self.factor=nn.Linear(n,128)
   self.factor_out=nn.Linear(128,1)
 def forward(self,x):
  h=torch.nn.functional.silu(self.first(x))
  h=h+self.dropout(torch.nn.functional.silu(self.middle(h)))
  o=self.skip(x)+self.end(h)
  if self.mode=='square': o=o+self.factor_out(self.factor(x).square())
  return o[:,0]
steps=[12,24,40,65,100,150,225]
kind,mode,power=sys.argv[1:4]; power=float(power)
oof=np.zeros((len(steps),len(y)))
for k,(i,j) in enumerate(cv):
 (a,sa),(b,sb)=preprocess(X.iloc[i],X.iloc[j],kind)
 sa,sb=sa**power,sb**power
 for seed in range(5):
  torch.manual_seed(2027+seed)
  m=Net(a.shape[1],mode); opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.03)
  for e in range(1,steps[-1]+1):
   m.train()
   for idx in torch.randperm(len(a)).split(128):
    p=m(a[idx]); l=(p-Y[i][idx]/sa[idx]).square().mean()
    opt.zero_grad();l.backward();opt.step()
   if e in (65,100,150): opt.param_groups[0]['lr']*=.62
   if e in steps:
    m.eval()
    with torch.no_grad(): oof[steps.index(e),j]+=(3.6+sb*m(b)).numpy()/5
 print(k, np.sqrt(np.mean((oof[:,j]-y[j])**2,axis=1)).round(5),flush=True)
print('agg',np.sqrt(np.mean((oof-y)**2,axis=1)),flush=True)
np.save('.yield_experiments/nn_'+kind+'_'+mode+'_'+str(power),oof)
