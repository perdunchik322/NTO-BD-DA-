import os
os.environ['OPENBLAS_NUM_THREADS']='4'
import numpy as np,pandas as pd
from scipy.linalg import cho_factor,cho_solve
from sklearn.preprocessing import OneHotEncoder,QuantileTransformer
from sklearn.model_selection import KFold
from sklearn.covariance import MinCovDet
from scipy.spatial.distance import cdist
X=pd.read_csv('2stage/1task/train.csv');y=np.log1p(X.pop('yield_t_ha').to_numpy()).astype('float32')
def raw_inputs(a,b):
 n=a.select_dtypes('number').replace([np.inf,-np.inf],np.nan)
 t=b[n.columns].replace([np.inf,-np.inf],np.nan)
 enc=OneHotEncoder(sparse_output=False,handle_unknown='ignore',dtype=np.float32)
 ca=enc.fit_transform(a.select_dtypes('str'))
 cb=enc.transform(b.select_dtypes('str'))
 cats=np.concatenate([ca,cb]); cats-=ca.mean(0)
 qlo,med,qhi=(n.quantile(q) for q in [.25,.5,.75])
 std=((qhi-qlo)/1.349).replace(0,1)
 v=pd.concat([n,t],ignore_index=True)
 z=((v-med)/std).fillna(0).to_numpy(np.float32)
 c=v.nunique().to_numpy()>8
 qt=QuantileTransformer(n_quantiles=400,output_distribution='normal',random_state=42).fit(n.fillna(med))
 q=qt.transform(v.fillna(med)).astype(np.float32).clip(-3.3,3.3)
 q[:,~c]=z[:,~c]
 h=np.log1p((abs(z[:,c])-2.5).clip(0))
 scale=np.sqrt(1+.25*h.sum(1))
 z=np.column_stack([z,(z[:,34-7] if False else (v.harvest_doy-v.sowing_doy-140).fillna(0)/12).to_numpy(),
 (v.temp_max_mean_c-v.temp_mean_c-7).fillna(0)/1.7,(v.temp_mean_c-v.temp_min_mean_c-8).fillna(0)/1.7,
 (v.heat_days_ge30-v.gdd_10/70).replace([np.inf,-np.inf],np.nan).fillna(0)/3.2,
 (v.soil_moisture_avg_pct-v.soil_moisture_min_pct-36).fillna(0)/7]).astype(np.float32)
 return z,q,cats,h,scale

def gram(x): return x@x.T/x.shape[1]
def cov(z,q,c,h):
 zt=np.arcsinh(z)
 zp=z.clip(-8,8)
 zh=np.sign(z)*np.sqrt(abs(z).clip(0,18))
 cat=gram(c)*4
 pol=[]
 for zz in [zt,zp,zh,q]:
  ZZ=zz/(.05+zz.std(axis=0)).clip(.65,2.4)
  g=gram(ZZ)
  norm=g.diagonal().copy()
  d=np.maximum(norm[:,None]+norm-2*g,0)
  base=(g+.10*cat)
  normn=1+.22*norm
  raw=base + 2.8*base**2/(normn[:,None]*normn) + .75*base**3/(normn[:,None]*normn)**1.5
  pol.append(raw)
  pol.append(base*.55+np.exp(-.4*d)*(1+.18*cat))
 tail=gram(h)+np.log1p(h.sum(1))[:,None]*np.log1p(h.sum(1))[None,:]*.025
 return [(x+cat*.16+tail*.25).astype(np.float32) for x in pol]

if __name__=='__main__':
 cv=KFold(5,shuffle=True,random_state=42)
 results=[]
 for k,(i,j) in enumerate(cv.split(X)):
  z,q,c,h,s=raw_inputs(X.iloc[i],X.iloc[j])
  ks=cov(z,q,c,h)
  variants=[]
  for K in ks+[sum(ks)/len(ks)]:
   for power in [0,1,2]:
    w=s**power
    for alpha in [.04,.15,.50,1.5]:
     n=len(i)
     mat=K[:n,:n].copy()
     mat.flat[::n+1]+=alpha
     beta=cho_solve(cho_factor(mat,lower=True,overwrite_a=True,check_finite=False),(y[i]-3.6)/w[:n],check_finite=False)
     variants.append(3.6+w[n:]*(K[n:,:n]@beta))
  results.append((j,np.array(variants)))
  print(k,flush=True)
 o=np.empty((len(variants),len(X)),dtype='float32')
 for j,p in results:o[:,j]=p
 scores=np.sqrt(np.mean((o-y)**2,axis=1))
 for idx in np.argsort(scores)[:20]:
  print(idx,idx//12,idx//4%3,[.04,.15,.50,1.5][idx%4],scores[idx])
 np.save('.yield_experiments/kernel_oof',o)
