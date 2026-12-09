from copula import measure
from icl import old, pd, np
from ldm_limix import LimiXPredictor
from pathlib import Path
import ldm_limix, json,torch
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
CONFIG=Path(ldm_limix.__file__).parent/'config'/'reg_default_noretrieval.json'
config=json.loads(CONFIG.read_text())

def predict(a,b,y,mode):
    size,form=mode.split('_')
    a=a.replace([np.inf,-np.inf],np.nan)
    b=b.replace([np.inf,-np.inf],np.nan)
    if form=='scale':
        (a,s),(b,t)=old.tail_inputs(a,b)
    else:
        s=t=1.
    model=LimiXPredictor(device=torch.device('cpu'),model_path=f'/tmp/nto-yield-limix-{size}.ckpt',
          inference_config=config[0:1],mix_precision=False,categorical_features_indices=list(range(7)),
          seed=42)
    return 3.6+t*np.asarray(model.predict(a,(y-3.6)/s,b,task_type='Regression')).ravel()

if __name__=='__main__':
    import sys
    modes=sys.argv[1:]
    measure(predict,modes,'.yield_experiments/limix_'+'_'.join(modes))
