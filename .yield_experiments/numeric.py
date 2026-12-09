from icl import *
def numeric_predictions(a,b,ly):
 n=len(a)
 v=pd.concat([a,b], ignore_index=True).replace([np.inf,-np.inf],np.nan)
 z,q,c,h,s=raw_inputs(a,b)
 a=v.iloc[:n]
 categories=old.CAT_COLUMNS
 # Smoothed univariate category effects from fold training data.
 offsets=[]
 for col in categories:
  aggregate=pd.DataFrame({'value':a[col].to_numpy(),'target':(ly-3.6)/s[:n]}).groupby('value').target.agg(['sum','count'])
  offsets.append(v[col].map(aggregate['sum']/(aggregate['count']+35)).fillna(0).to_numpy())
 offsets=np.array(offsets)
 variants=[]
 for kind in ['numeric','encoded']:
  x=v[old.NUMERIC_COLUMNS].assign(
   tail_sum=h.sum(1),tail_max=h.max(1),heat_diff=z[:,36],season_days=z[:,33],temp_gap=z[:,35],
  )
  if kind=='numeric':
   prior=np.zeros(len(v))
  if kind=='encoded':
   # A single combined category direction limits the input dimension.
   prior=.85*offsets.sum(0)
  model=TabICLRegressor(model_path=ckpt,allow_auto_download=False,n_estimators=2,
                         norm_methods=['none','power'],outlier_threshold=7.,
                         random_state=167,n_jobs=4,batch_size=1,device='cpu',use_amp=False)
  scale=s**.75
  model.fit(x.iloc[:n],(ly-3.6)/scale[:n]-prior[:n])
  p=model.predict(x.iloc[n:])
  variants.append(3.6+scale[n:]*(p+prior[n:]))
 return np.array(variants)
if __name__=='__main__':
 o=np.zeros((2,len(X)))
 for k,(i,j) in enumerate(KFold(5,shuffle=True,random_state=42).split(X)):
  o[:,j]=numeric_predictions(X.iloc[i],X.iloc[j],y[i])
  print(k,np.sqrt(np.mean((o[:,j]-y[j])**2,axis=1)),flush=True)
  np.save('.yield_experiments/numeric_oof',o)
