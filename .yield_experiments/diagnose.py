import numpy as np,pandas as pd
from scipy.linalg import eigh
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder,PolynomialFeatures
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr
from itertools import combinations
x=pd.read_csv('2stage/1task/train.csv');y=np.log1p(x.pop('yield_t_ha')).to_numpy(); a=x.select_dtypes('number').replace([np.inf,-np.inf],np.nan)
print(a.corr().abs().where(np.triu(np.ones((33,33)),1).astype(bool)).stack().nlargest(22))
z=((a-a.median())/((a.quantile(.75)-a.quantile(.25)).replace(0,1)/1.349)).fillna(0)
arr=np.column_stack([np.arcsinh(z),OneHotEncoder(sparse_output=False).fit_transform(x.select_dtypes('str'))])
for deg in [1,2]:
 m=PolynomialFeatures(deg,include_bias=False).fit_transform(arr)
 o=np.zeros_like(y)
 for i,j in KFold(5,shuffle=True,random_state=42).split(m):
  o[j]=Ridge(alpha=150).fit(m[i],y[i]).predict(m[j])
 print(deg,np.std(o-y),flush=True)
 if deg==2:
  w=Ridge(alpha=150).fit(m,y).coef_
  w=w[83:] if False else w[arr.shape[1]:]
  n=arr.shape[1]; ix,jx=np.triu_indices(n)
  mat=np.zeros((n,n)); mat[ix,jx]=w/2; mat[jx,ix]=w/2; mat[ix[ix==jx],jx[ix==jx]]=w[ix==jx]
  v,u=eigh(mat[:33,:33])
  print('EV',np.round(v,3))
  for k in np.argsort(abs(v))[-8:][::-1]:
   ii=np.argsort(abs(u[:,k]))[-8:][::-1]
   print(round(v[k],3),list(zip(a.columns[ii],u[ii,k].round(2))))
  r=y-o
  pd.DataFrame({'y':y,'p':o,'r':r,'max':z.abs().max(axis=1)}).to_csv('.yield_experiments/residual.csv',index=False)
