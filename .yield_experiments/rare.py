from icl import *
from structured import features,LOG
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import PowerTransformer

def rare_prediction(a,b,ly):
 n=len(a)
 v,t,z,q,c,h,s,miss=features(a,b)
 raw=v.replace([np.inf,-np.inf],np.nan)
 u=t.clip(-8,8)
 cov=LedoitWolf().fit(u[:n])
 dd=np.sqrt(cov.mahalanobis(u)/u.shape[1])
 log_tail=h.sum(1)
 scale=np.sqrt(1+.40*log_tail+.22*(h*h).sum(1)+.70*miss)
 severity=log_tail+.5*dd+.7*miss
 # Focus the context on rare, highly variable combinations.
 take=np.flatnonzero(severity[:n]>=np.quantile(severity[:n],.38))
 raw=raw.assign(tail_total=log_tail,tail_square=(h*h).sum(1),tail_peak=h.max(1),missing=miss,
                mahalanobis=dd,heat_gdd=t[:,36],season=t[:,33])
 m=TabICLRegressor(model_path=ckpt,allow_auto_download=False,n_estimators=2,norm_methods=['none','power'],
                    outlier_threshold=9.,random_state=371,n_jobs=4,batch_size=1,device='cpu',use_amp=False)
 m.fit(raw.iloc[take],(ly[take]-3.6)/scale[take])
 p=m.predict(raw.iloc[n:],output_type='mean')
 return 3.6+p*scale[n:]
if __name__=='__main__':
 o=np.zeros(len(y))
 for k,(i,j) in enumerate(KFold(5,shuffle=True,random_state=42).split(X)):
  o[j]=rare_prediction(X.iloc[i],X.iloc[j],y[i])
  print(k,np.sqrt(np.mean((o[j]-y[j])**2)),flush=True)
  np.save('.yield_experiments/rare_oof',o)
