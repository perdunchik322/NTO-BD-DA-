from copula import measure
from icl import old, pd, np
from tabicl import FinetunedTabICLRegressor
from pathlib import Path
import torch
torch.set_num_threads(4)
torch.set_num_interop_threads(1)

def predict(a,b,y,mode):
    a=a.replace([np.inf,-np.inf],np.nan)
    b=b.replace([np.inf,-np.inf],np.nan)
    scale=mode!='raw'
    if scale:
        (a,s),(b,t)=old.tail_inputs(a,b)
    else:
        s=t=1.
    model=FinetunedTabICLRegressor(epochs=5,learning_rate=3e-5,
          n_estimators_finetune=1,n_estimators_validation=1,n_estimators_inference=2,
          max_data_size=640,finetune_ctx_query_ratio=.35,validation_split_ratio=.14,
          early_stopping=True,patience=3,amp=False,freeze_col=True,freeze_row=True,
          norm_methods=['none','power'],outlier_threshold=7,
          model_path=Path('/tmp/nto-yield-tabicl-v2.ckpt'),allow_auto_download=False,
          device='cpu',random_state=42,verbose=True,
          extra_regressor_kwargs={'n_jobs':4,'use_amp':False,'batch_size':1})
    model.fit(a,(y-3.6)/s)
    return 3.6+t*model.predict(b)

if __name__=='__main__':
    import sys
    modes=sys.argv[1:]
    measure(predict,modes,'.yield_experiments/finetune_'+'_'.join(modes))
