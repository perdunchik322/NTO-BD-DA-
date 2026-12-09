from kernel import *
import torch
from tabpfn import TabPFNRegressor
from structured import features,LOG
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
def predict_pfn(a,b,y,kind):
 v,t,z,q,c,h,s,miss=features(a,b)
 n=len(a)
 v=v.replace([np.inf,-np.inf],np.nan)
 w=np.sqrt(1+.25*h.sum(1)+.14*(h*h).sum(1)+.45*miss)
 if kind=='log':
  for name in LOG:
   col=v[name]
   v[name]=np.log((col+.04*col.iloc[:n].median()).clip(lower=.1))
  v=v.assign(heat_gdd=t[:,36],season=t[:,33],tail_sum=h.sum(1),tail_square=(h*h).sum(1),missing=miss)
 elif kind=='raw':
  v=v.assign(tail_sum=h.sum(1),tail_max=h.max(1),missing=miss)
 m=TabPFNRegressor(model_path='/tmp/nto-yield-tabpfn-v2.ckpt',n_estimators=1,auto_scale_n_estimators=False,
                    categorical_features_indices=list(range(7)),device='cpu',random_state=42,
                    ignore_pretraining_limits=True,n_preprocessing_jobs=1)
 m.fit(v.iloc[:n],(y-3.6)/w[:n])
 p=m.predict(v.iloc[n:])
 return 3.6+w[n:]*p
if __name__=='__main__':
 import sys
 kinds=sys.argv[1:]
 o=np.zeros((len(kinds),len(X)))
 for k,(i,j) in enumerate(KFold(5,shuffle=True,random_state=42).split(X)):
  for jj,kind in enumerate(kinds):
   o[jj,j]=predict_pfn(X.iloc[i],X.iloc[j],y[i],kind)
   print(k,kind,np.sqrt(np.mean((o[jj,j]-y[j])**2)),flush=True)
  np.save('.yield_experiments/pfn_'+'_'.join(kinds),o)
 print(np.sqrt(np.mean((o-y)**2,axis=-1)))
