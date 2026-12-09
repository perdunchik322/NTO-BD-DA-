from abax import predict
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
import pandas as pd,numpy as np,sys
x=pd.read_csv('2stage/1task/train.csv')
y=np.log1p(x.pop('yield_t_ha').to_numpy())
if sys.argv[1]=='271':
    a,b=train_test_split(np.arange(len(x)),test_size=.2,random_state=271)
    inp,tgt,eval_x,eval_y=x.iloc[a],y[a],x.iloc[b],y[b]
    assert np.array_equal(b,pd.read_csv('.yield_experiments/sensitivity_predictions.csv').row.to_numpy())
else:
    inp,tgt,eval_x,eval_y=x,y,pd.read_csv('2stage/1task/test.csv'),None
paths={}
with threadpool_limits(limits=3):
    for mode in sys.argv[2:]:
        p=predict(inp,eval_x,tgt,mode)
        np.save(f'.yield_experiments/abax_{sys.argv[1]}_{mode}',p)
        print(mode,np.sqrt(np.mean((p-eval_y)**2)) if eval_y is not None else p[:5],flush=True)
