from icl import *
from threadpoolctl import threadpool_limits
o=np.zeros(len(y))
with threadpool_limits(limits=3):
 for k,(i,j) in enumerate(KFold(5,shuffle=True,random_state=42).split(X)):
  o[j]=old.tabicl_log_yield(X.iloc[i],X.iloc[j],np.expm1(y[i]),Path(ckpt))
  print(k,np.sqrt(np.mean((o[j]-y[j])**2)),flush=True)
  np.save('.yield_experiments/old_oof',o)
