from kernel import *
from pathlib import Path
from scipy.optimize import minimize
out=Path('.yield_experiments')
o0=np.load(out/'old_oof.npy')
sources={'project':o0}
for filename,names in [
 ('more_power_log_aug',['power','log','linear_aug']),
 ('icl_asinh_residual_tail',['asinh','residual','tail']),
 ('physical_oof',['physical']),('rare_oof',['rare']),
 ('targets_oof',['box_pos','box_neg']),('pfn_raw_log',['pfn_raw','pfn_log']),
 ]:
 if not (out/f'{filename}.npy').is_file(): continue
 p=np.load(out/f'{filename}.npy')
 if p.ndim==1: p=p[None,:]
 if p.ndim==3: p=p.mean(1)
 for name,pi in zip(names,p):
  sources[name]=pi
z,q,c,h,s=(x[:-1] for x in raw_inputs(X,X.iloc[:1]))
label=o0>0
folds=list(KFold(5,shuffle=True,random_state=42).split(X))
def fmt(p):
 rmse=np.sqrt(np.mean((p-y[label])**2))
 return f'{rmse:.6f} {100*(1-np.log1p(rmse)):.5f}'
for name,p in sources.items():
 if (p[label]==0).any(): continue
 p=p[label]
 best=(999,None)
 for w in np.arange(0,.61,.05):
  c=(1-w)*o0[label]+w*p
  sse=np.sum((c-y[label])**2)
  if sse<best[0]: best=(sse,w)
 print(name,fmt(p),f'blend {best[1]:.2f}',fmt((1-best[1])*o0[label]+best[1]*p))
print('rows',label.sum())
eligible=[n for n,p in sources.items() if not (p[label]==0).any() and n not in ['residual']]
ps=np.stack([sources[n][label] for n in eligible],axis=1)
err=ps-y[label,None]
for p in [0,.5,1.]:
 C=(err.T@err)/len(err)+np.eye(err.shape[1])*p*.0005
 w0=np.zeros(err.shape[1]);w0[0]=1
 rr=minimize(lambda w: 1e4*(w@C@w),w0,method='SLSQP',bounds=[(0,1)]*len(w0),
    constraints={'type':'eq','fun':lambda w:w.sum()-1},options={'ftol':1e-10})
 print(dict(zip(eligible,rr.x.round(2))),fmt(ps@rr.x))
