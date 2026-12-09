from kernel import *
import importlib.util
from pathlib import Path
from tabicl import TabICLRegressor
from sklearn.linear_model import Ridge
from scipy.linalg import solve_triangular
spec=importlib.util.spec_from_file_location('old',Path('2stage/1task/solution/solution.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
ckpt='/tmp/nto-yield-tabicl-v2.ckpt'

def predict(a,b,log_y,kind):
 z,q,c,h,s=raw_inputs(a,b)
 n=len(a)
 A,B=old.tail_inputs(a.replace([np.inf,-np.inf],np.nan),b.replace([np.inf,-np.inf],np.nan))
 inputs=pd.concat([A[0],B[0]],ignore_index=True)
 cols=inputs.select_dtypes('number').columns[:33]
 scale=1.
 u=np.arcsinh(z)
 prior=np.zeros(len(inputs),dtype=np.float32)+3.6
 if kind=='residual':
  w=s**.9
  G=gram(u)
  D=gram(c)
  K=.8*G + 2.8*G**2/(1+.2*G.diagonal()[:,None])/(1+.2*G.diagonal())+.4*D+.7*D*G+.2*gram(h)
  M=K[:n,:n].copy()
  alpha=.24
  M.flat[::n+1]+=alpha
  factor=cho_factor(M,lower=True,check_finite=False)
  wgt=cho_solve(factor,(log_y-3.6)/w[:n],check_finite=False)
  inv=solve_triangular(factor[0],np.eye(n,dtype=np.float32),lower=True,check_finite=False)
  prior[:n]+=.70*(log_y-3.6-w[:n]*wgt/(inv*inv).sum(axis=0))
  prior[n:]+=.70*w[n:]*(K[n:,:n]@wgt)
  scale=w
  inputs=inputs.assign(prior=prior)
 if kind=='asinh':
  inputs[cols]=u[:,:33]
  inputs=inputs.assign(season=u[:,33],day_range=u[:,34],night_range=u[:,35],
                       heat_residual=u[:,36],moisture_gradient=u[:,37])
  scale=s**.95
 if kind=='tail':
  scale=s**1.35
  inputs=inputs.assign(peak_tail=h.max(axis=1),tail_square=(h*h).sum(axis=1))
 method={'asinh':'none','tail':'power','residual':'none','raw':'none'}[kind]
 model=TabICLRegressor(model_path=ckpt,allow_auto_download=False,n_estimators=1,
                        norm_methods=method,outlier_threshold=12.,random_state=42,n_jobs=4,
                        batch_size=1,device='cpu',use_amp=False)
 model.fit(inputs.iloc[:n],(log_y-prior[:n])/(scale if np.ndim(scale)==0 else scale[:n]))
 p=model.predict(inputs.iloc[n:],output_type=['mean','median'])
 return np.stack([prior[n:]+pn*(scale if np.ndim(scale)==0 else scale[n:]) for pn in p.values()])
if __name__=='__main__':
 import sys
 kinds=sys.argv[1:]
 o=np.zeros((len(kinds),2,len(X)))
 for k,(i,j) in enumerate(KFold(5,shuffle=True,random_state=42).split(X)):
  for jj,kind in enumerate(kinds):
   o[jj][:,j]=predict(X.iloc[i],X.iloc[j],y[i],kind)
   print(k,kind,np.sqrt(np.mean((o[jj][:,j]-y[j])**2,axis=-1)).round(5),flush=True)
  np.save('.yield_experiments/icl_'+'_'.join(kinds),o)
 print(np.sqrt(np.mean((o-y)**2,axis=-1)))
