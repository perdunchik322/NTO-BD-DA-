from icl import *
from scipy.special import expit
from scipy.stats import norm
from scipy.integrate import trapezoid

def target_variants(a,b,ly):
 z,q,c,h,s=raw_inputs(a,b)
 n=len(a)
 A,B=old.tail_inputs(a.replace([np.inf,-np.inf],np.nan),b.replace([np.inf,-np.inf],np.nan))
 weights=np.r_[A[1],B[1]]
 raw=pd.concat([A[0],B[0]],ignore_index=True)
 methods=['none','power']
 result=[]
 for power in [.45,-.30]:
  target=np.expm1(power*(ly-3.6)/weights[:n])/power
  model=TabICLRegressor(model_path=ckpt,allow_auto_download=False,n_estimators=2,
                         norm_methods=methods,outlier_threshold=6,random_state=421,n_jobs=4,
                         batch_size=1,device='cpu',use_amp=False)
  model.fit(raw.iloc[:n],target)
  quantiles=[.003,.015,.05,.10,.20,.35,.50,.65,.80,.90,.95,.985,.997]
  pq=np.array(model.predict(raw.iloc[n:],output_type='quantiles',alphas=quantiles))
  if pq.shape[0]!=len(quantiles): pq=pq.T
  decoded=(np.log1p(np.maximum(power*pq, -.95))/power).clip(-2.8,2.8)
  out=trapezoid(np.vstack([decoded[:1],decoded,decoded[-1:]]),x=np.r_[0,quantiles,1],axis=0)
  result.append(3.6+out*weights[n:])
 return np.array(result)
if __name__=='__main__':
 o=np.zeros((2,len(X)))
 for k,(i,j) in enumerate(KFold(5,shuffle=True,random_state=42).split(X)):
  o[:,j]=target_variants(X.iloc[i],X.iloc[j],y[i])
  print(k,np.sqrt(np.mean((o[:,j]-y[j])**2,axis=1)),flush=True)
  np.save('.yield_experiments/targets_oof',o)
