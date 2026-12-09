from icl import *
from structured import features,LOG
from sklearn.preprocessing import PowerTransformer
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import PLSRegression
def predict_variants(a,b,ly,kind):
 n=len(a)
 v,t,z,q,c,h,s,miss=features(a,b)
 raw=v.replace([np.inf,-np.inf],np.nan)
 nn=raw.select_dtypes('number').columns
 robust_power = np.sqrt(1+.22*h.sum(1)+.14*(h*h).sum(1)+.70*miss)
 scale=robust_power
 if kind=='power':
  raw=raw.assign(tail_total=h.sum(1),tail_square=(h*h).sum(1),tail_peak=h.max(1),missing=miss)
  methods=['none','power']
 if kind=='log':
  for name in LOG:
   col=raw[name]
   shift=.035*col.iloc[:n].median()
   raw[name]=np.log((col+shift).clip(lower=.1))
  raw=raw.assign(heat_gdd=t[:,36],season=t[:,33],day_range=t[:,35],night_range=t[:,34],tail_total=h.sum(1),tail_peak=h.max(1),missing=miss)
  methods=['none']
 if kind=='aug':
  P=PowerTransformer(standardize=True)
  density=raw[nn].iloc[:n].median()
  safe=raw[nn].fillna(density).clip(raw[nn].iloc[:n].quantile(.001),raw[nn].iloc[:n].quantile(.999),axis=1)
  data=P.fit(safe.iloc[:n]).transform(safe)
  data=np.column_stack([data,c*.65,t[:,33:].clip(-7,7)])
  regular=Ridge(30).fit(data[:n],(ly-3.6)/scale[:n])
  coords=data@regular.coef_
  raw=raw.assign(linear_score=coords,season=t[:,33],day_range=t[:,35],night_range=t[:,34],
                 heat_gdd=t[:,36],tail_total=h.sum(1),tail_square=(h*h).sum(1),missing=miss)
  methods=['none']
 model=TabICLRegressor(model_path=ckpt,allow_auto_download=False,n_estimators=len(methods),
                        norm_methods=methods,outlier_threshold=7.,random_state=735,n_jobs=4,
                        batch_size=1,device='cpu',use_amp=False)
 model.fit(raw.iloc[:n],(ly-3.6)/scale[:n])
 p=model.predict(raw.iloc[n:],output_type=['mean','median'])
 return np.stack([3.6+pn*scale[n:] for pn in p.values()])
if __name__=='__main__':
 import sys
 kinds=sys.argv[1:]
 o=np.zeros((len(kinds),2,len(X)))
 for k,(i,j) in enumerate(KFold(5,shuffle=True,random_state=42).split(X)):
  for jj,kind in enumerate(kinds):
   o[jj][:,j]=predict_variants(X.iloc[i],X.iloc[j],y[i],kind)
   print(k,kind,np.sqrt(np.mean((o[jj][:,j]-y[j])**2,axis=-1)).round(5),flush=True)
  np.save('.yield_experiments/more_'+'_'.join(kinds),o)
 print(np.sqrt(np.mean((o-y)**2,axis=-1)))
