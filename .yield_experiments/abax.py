from copula import measure
from icl import old, pd, np
from tababax import TabAbaxRegressor
from pathlib import Path
CHECKPOINT=Path('/tmp/nto-yield-tababax.ckpt')

def predict(a,b,y,mode):
    a=a.replace([np.inf,-np.inf],np.nan)
    b=b.replace([np.inf,-np.inf],np.nan)
    model=TabAbaxRegressor(model_path=CHECKPOINT,allow_auto_download=False,
        n_estimators=3 if mode=='multi' else 1,
        norm_methods=['none','power','quantile'] if mode=='multi' else 'power' if mode=='scale' else 'none',
        outlier_threshold=7 if mode=='scale' else 5,random_state=42,batch_size=1,
        device='cpu',use_amp=False,n_jobs=4)
    if mode=='scale':
        (a,s),(b,t)=old.tail_inputs(a,b)
        return 3.6+t*model.fit(a,(y-3.6)/s).predict(b)
    if mode=='pruned':
        columns=['region','seed_variety','tillage_type']
        a=a.drop(columns=columns)
        b=b.drop(columns=columns)
    if mode=='derived':
        columns=old.RAW_COLUMNS+old.TABICL_ENGINEERED_COLUMNS
        a=old.engineer_features(a)[columns].replace([np.inf,-np.inf],np.nan)
        b=old.engineer_features(b)[columns].replace([np.inf,-np.inf],np.nan)
    return model.fit(a,y).predict(b)

if __name__=='__main__':
    import sys
    modes=sys.argv[1:]
    measure(predict,modes,'.yield_experiments/abax_'+'_'.join(modes))
