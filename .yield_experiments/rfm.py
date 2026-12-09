from kernel import *
from scipy.spatial.distance import cdist
def rfm_iter(a,b,target,reg=.06,steps=4,shrink=.22,power=.5):
 m=np.eye(a.shape[1],dtype=np.float32)
 results=[]
 for k in range(steps):
  d=cdist(a@m,a@m,'sqeuclidean').astype(np.float32)
  L=np.sqrt(np.median(d))
  K=np.exp(-np.sqrt(d)/L)
  K.flat[::len(K)+1]+=reg
  coeff=cho_solve(cho_factor(K,lower=True,check_finite=False),target,check_finite=False)
  results.append(np.exp(-cdist(b@m,a@m).astype(np.float32)/L)@coeff)
  K/=np.sqrt(d).clip(1e-4)
  np.fill_diagonal(K,0)
  K*=coeff
  grad=((K@a)-K.sum(1)[:,None]*a)@(m@m.T)
  G=grad.T@grad
  S,U=np.linalg.eigh(G)
  S=np.maximum(S,1e-11)**power
  S=S/S.mean()
  m=(U*(shrink+(1-shrink)*S)**.5)@U.T
 return np.array(results)
if __name__=='__main__':
 import sys
 o=np.empty((2,2,4,len(X)))
 for k,(i,j) in enumerate(KFold(5,shuffle=True,random_state=42).split(X)):
  z,q,c,h,s=raw_inputs(X.iloc[i],X.iloc[j])
  for f,z0 in enumerate([np.arcsinh(z),np.column_stack([np.arcsinh(z),q*.7])]):
   a=np.column_stack([z0,c*.55,h*.4,np.log1p(h.sum(1))]).astype(np.float32)
   for g,p in enumerate([0,1.3]):
    w=s**p
    o[f,g][:,j]=3.6+rfm_iter(a[:len(i)],a[len(i):],(y[i]-3.6)/w[:len(i)])*w[len(i):]
  print(k,np.sqrt(np.mean((o[:,:,:,j]-y[j])**2,axis=-1)).round(4),flush=True)
 print(np.sqrt(np.mean((o-y)**2,axis=-1)))
 np.save('.yield_experiments/rfm_oof',o)
