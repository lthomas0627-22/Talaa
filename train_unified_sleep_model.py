"""Train and evaluate ONE joint sleep/optional-feedback PyTorch model.

Run: python train_unified_sleep_model.py
Data: sleep_training_data.csv derived from Vallat et al. 2022 Fig3 supplement.
"""
from pathlib import Path
import copy, json, random
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from unified_sleep_model import UnifiedSleepNet, FEATURES, TARGET, MAX_HISTORY, SleepAlertnessPredictor

ROOT=Path(__file__).resolve().parent
SEED=2026
EPOCHS=75
PATIENCE=13
FEEDBACK_COUNTS=(0,1,3,5)
DEVICE='cpu'


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)


def split_data(df):
    """No participant or family appears in more than one partition."""
    idx=np.arange(len(df))
    fam=df['family_id'].astype(str).to_numpy()
    trainval, test=next(GroupShuffleSplit(n_splits=1,test_size=.20,random_state=42).split(idx,groups=fam))
    tri, vai=next(GroupShuffleSplit(n_splits=1,test_size=.20,random_state=43).split(trainval,groups=fam[trainval]))
    train,val=trainval[tri],trainval[vai]
    return train,val,test


def episode_indices(rows, pids, rng, repetitions=1, fixed=False):
    """Sample disjoint same-person support set and target (without presumed day order).

    fixed=True: one target + up to 5 contexts per repeat, all k use same target.
    fixed=False: for each observation use it as target with randomly sampled context;
                 all 4 k levels are drawn to balance cold start and personalization.
    """
    groups={}
    for i in rows: groups.setdefault(pids[i], []).append(int(i))
    samples=[]
    for pid, members in sorted(groups.items()):
        members=np.array(members,dtype=int)
        if fixed:
            if len(members)<6: continue
            for r in range(repetitions):
                shuffled=rng.permutation(members)
                target=int(shuffled[0]); ctx=shuffled[1:6]
                for k in FEEDBACK_COUNTS:
                    samples.append((target, ctx[:k].copy(),k,pid,r))
        else:
            for target in members:
                available=members[members!=target]
                max_n=min(len(available), MAX_HISTORY)
                for k0 in FEEDBACK_COUNTS:
                    k=min(k0,max_n)
                    sample=rng.choice(available, size=k, replace=False) if k else np.empty(0,dtype=int)
                    samples.append((int(target),sample,k,pid,0))
    return samples


def arrays_for_episodes(samples, X, y, max_history=MAX_HISTORY):
    N=len(samples)
    curr=np.empty((N,3),dtype=np.float32)
    hist=np.zeros((N,max_history,3),dtype=np.float32)
    rated=np.zeros((N,max_history),dtype=np.float32)
    mask=np.zeros((N,max_history),dtype=np.float32)
    target=np.empty(N,dtype=np.float32)
    for j,(t,ctx,k,*_) in enumerate(samples):
        curr[j]=X[t];target[j]=y[t]
        if k:
            hist[j,:k]=X[ctx];rated[j,:k]=y[ctx];mask[j,:k]=1.
    return (torch.from_numpy(curr),torch.from_numpy(hist),torch.from_numpy(rated),
            torch.from_numpy(mask),torch.from_numpy(target))


def predictions(model, arr, y_mean, y_scale, batch=512):
    model.eval()
    out=[]
    with torch.inference_mode():
        for begin in range(0, len(arr[-1]),batch):
            t=[v[begin:begin+batch] for v in arr]
            p=model(t[0],t[1],t[2],t[3]).numpy()*y_scale+y_mean
            out.extend(np.clip(p,0,100))
    return np.asarray(out,dtype=float)


def by_level_metrics(samples, preds, y, method='Unified PyTorch'):
    rows=[]
    true=np.asarray([y[s[0]] for s in samples],dtype=float)
    k=np.asarray([s[2] for s in samples],dtype=int)
    for n in FEEDBACK_COUNTS:
        a=k==n
        rows.append(dict(method=method,ratings=n,MAE=float(mean_absolute_error(true[a],preds[a])),
                         RMSE=float(np.sqrt(mean_squared_error(true[a],preds[a]))),
                         R2=float(r2_score(true[a],preds[a])),
                         episodes=int(a.sum()),people=len(set(s[3] for s in samples if s[2]==n))))
    return rows


def train_experiment(verbose=True):
    set_seed(SEED)
    df=pd.read_csv(ROOT/'sleep_training_data.csv')
    fields=list(FEATURES)+[TARGET,'participant_id','family_id']
    df=df.dropna(subset=fields).reset_index(drop=True)
    x=df[list(FEATURES)].to_numpy(np.float32)
    y=df[TARGET].to_numpy(np.float32)
    assert x.shape[1]==3 and np.isfinite(x).all() and (y>=0).all() and (y<=100).all()
    pids=df['participant_id'].astype(str).to_numpy()
    fam=df['family_id'].astype(str).to_numpy()
    tr,va,te=split_data(df)
    for a,b in ((tr,va),(tr,te),(va,te)):
        assert set(fam[a]).isdisjoint(fam[b]); assert set(pids[a]).isdisjoint(pids[b])
    scaler=StandardScaler().fit(x[tr])
    x_scaled=scaler.transform(x).astype(np.float32)
    y_mean=float(y[tr].mean()); y_scale=float(y[tr].std())
    y_scaled=((y-y_mean)/y_scale).astype(np.float32)
    val_episodes=episode_indices(va,pids,np.random.default_rng(280),repetitions=4,fixed=True)
    test_episodes=episode_indices(te,pids,np.random.default_rng(390),repetitions=5,fixed=True)
    val_tensors=arrays_for_episodes(val_episodes,x_scaled,y_scaled)
    test_tensors=arrays_for_episodes(test_episodes,x_scaled,y_scaled)
    model=UnifiedSleepNet()
    opt=torch.optim.AdamW(model.parameters(),lr=0.002,weight_decay=0.04)
    best_score=float('inf');best_state=None;bad=0
    history=[]
    for epoch in range(1,EPOCHS+1):
        # Fresh support subsets each epoch; no target ever appears in its own context.
        train_episodes=episode_indices(tr,pids,np.random.default_rng(SEED+epoch))
        a=arrays_for_episodes(train_episodes,x_scaled,y_scaled)
        loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*a),batch_size=256,shuffle=True)
        model.train(); loss_sum=0.; num=0
        for xx,hx,hy,hm,yy in loader:
            opt.zero_grad()
            out=model(xx,hx,hy,hm)
            loss=nn.functional.smooth_l1_loss(out,yy,beta=0.8)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),4.0)
            opt.step()
            loss_sum+=loss.detach().item()*len(yy);num+=len(yy)
        vp=predictions(model,val_tensors,y_mean,y_scale)
        val_true=np.array([y[s[0]] for s in val_episodes])
        val_mae=mean_absolute_error(val_true,vp)
        history.append(dict(epoch=epoch,train_loss=loss_sum/num,validation_MAE=val_mae))
        if val_mae<best_score-0.005:
            best_score=val_mae;best_state=copy.deepcopy(model.state_dict()); best_epoch=epoch;bad=0
        else:bad+=1
        if verbose and (epoch==1 or epoch%10==0 or bad>=PATIENCE):
            print(f'Epoch {epoch:3d} | loss={loss_sum/num:.4f} | validation MAE={val_mae:.3f} | best={best_score:.3f}')
        if bad>=PATIENCE: break
    model.load_state_dict(best_state); model.eval()
    checkpoint={
        'model_state':model.state_dict(), 'x_mean':scaler.mean_.astype(np.float32).tolist(),
        'x_scale':scaler.scale_.astype(np.float32).tolist(), 'y_mean':y_mean,
        'y_scale':y_scale, 'max_history':MAX_HISTORY,
    }
    torch.save(checkpoint,ROOT/'unified_sleep.pt')
    test_p=predictions(model,test_tensors,y_mean,y_scale)
    val_p=predictions(model,val_tensors,y_mean,y_scale)
    test_metrics=by_level_metrics(test_episodes,test_p,y)
    val_metrics=by_level_metrics(val_episodes,val_p,y)
    # Transparent diagnostic baseline only. NOT in the deployed inference path.
    mean_predictions=np.full(len(test_p),y_mean)
    baseline_metrics=by_level_metrics(test_episodes,mean_predictions,y,method='Population mean (diagnostic)')
    pd.DataFrame(test_metrics+baseline_metrics).to_csv(ROOT/'benchmark.csv',index=False)
    pd.DataFrame(val_metrics).to_csv(ROOT/'validation_benchmark.csv',index=False)
    pd.DataFrame(history).to_csv(ROOT/'training_curve.csv',index=False)
    split_summary={name:{'rows':len(idx),'participants':int(len(set(pids[idx]))),'families':int(len(set(fam[idx])))} for name,idx in [('train',tr),('validation',va),('test',te)]}
    meta={
        'architecture':'one joint end-to-end PyTorch model with sleep path and pooled feedback context',
        'seed':SEED,'best_epoch':best_epoch,'best_validation_mae':best_score,
        'splits':split_summary,
        'eligible_test_participants':len(set(s[3] for s in test_episodes)),
        'test_episodes_per_level':len(test_episodes)//4,
        'feature_names':list(FEATURES),
        'test_metrics':test_metrics, 'validation_metrics':val_metrics,
        'note':'Contexts are random same-person subsets; no reliable night ordering in published Fig3 source. Paper sleep deltas use full-study person means. Predictions are not validated for real-time use.',
    }
    (ROOT/'training_summary.json').write_text(json.dumps(meta,indent=2))
    if verbose:
        print('SPLITS',split_summary,'best epoch',best_epoch)
        print(pd.DataFrame(test_metrics+baseline_metrics).to_string(index=False,float_format=lambda a:f'{a:.3f}'))
    # Smoke-test inference without any past feedback and with 3 labeled past nights.
    inference=SleepAlertnessPredictor(ROOT/'unified_sleep.pt')
    p0=inference.predict([0.5,1,-0.25])
    p3=inference.predict([0.5,1,-0.25],history=[([0.1,0,0.1],80),([-0.3,1,0.2],82),([0.2,-1,-0.1],78)])
    assert np.isfinite(p0) and np.isfinite(p3)
    return meta


if __name__=='__main__':train_experiment()
