"""MAE_MR sensitivity for 24-step direct forecasts. Adapted from Yang et al.
(2023, doi:10.1007/s13351-023-3001-1, Eq. 10). Training uses the ORIGINAL
station NWP for the mask. Keep station windows, seed, model and early stopping
identical to wind_yang. Only validation data decide alpha.
"""
import os, random, json, hashlib, time
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG']=':16:8'
import numpy as np
import pandas as pd

TR = Path('/kaggle/input/datasets/niaosilius/stations-2324-select-droptrain-08/stations_2324_select_drop(train)_08')
TE = Path('/kaggle/input/datasets/niaosilius/stations-25-train-drop-082')
PILOT = os.getenv('WIND_CPU_SMALL','0')=='1'
OUT = Path('mr_cpu_pilot' if PILOT else '/kaggle/working/wind_mae_mr')
if PILOT:
    root=Path(os.environ['WIND_DATA_ROOT'])
    TR=root/'stations_2324_train_drop_08'
    TE=root/'stations_25_train_drop_08'
OUT.mkdir(parents=True,exist_ok=True)
SEED=2025
ALPHAS=[0.,0.1,0.25,0.5,0.6,0.7,0.8,0.9,1.,1.1,1.2,1.5,2.,3.] if not PILOT else [0.,0.5,1.,2.]
EXPECTED_HASH='99ea92cb75f6b0a884f53afb5e63e13ef2f90724e1cea3baf521583bfc5453b6'
THRESHOLD=10.8

MAX_EPOCH = 2 if PILOT else 50
PATIENCE = 3
BATCH = 32


LEADS = [6,12,18,24]
INDICES = [h-1 for h in LEADS]
assert INDICES==[5,11,17,23]

# 站点资料来自 station_AI_loss_125 的 2023.csv，按 Station_Id_C 去重，取最后一条。
COORDS = {"54456":{"Lat":40.5044,"Lon":120.7964,"Alti":39.0},"54538":{"Lat":39.0836,"Lon":118.4544,"Alti":3.1},"54544":{"Lat":39.5683,"Lon":119.2792,"Alti":5.2},"54552":{"Lat":39.7983,"Lon":120.6117,"Alti":60.0},"54579":{"Lat":39.2719,"Lon":122.5869,"Alti":22.2},"54630":{"Lat":38.9392,"Lon":117.9803,"Alti":38.3},"54646":{"Lat":38.4433,"Lon":118.4131,"Alti":30.3},"54647":{"Lat":39.1681,"Lon":118.8742,"Alti":3.1},"54649":{"Lat":38.0831,"Lon":119.8331,"Alti":40.0},"54655":{"Lat":38.3911,"Lon":120.9131,"Alti":122.3},"54659":{"Lat":38.0292,"Lon":120.9392,"Alti":12.8},"54660":{"Lat":38.8117,"Lon":121.2383,"Alti":66.7},"54661":{"Lat":38.7306,"Lon":121.135,"Alti":50.0},"54741":{"Lat":38.2153,"Lon":118.8125,"Alti":39.4},"54750":{"Lat":37.6836,"Lon":120.2344,"Alti":37.1},"A2662":{"Lat":38.6603,"Lon":117.5219,"Alti":3.0},"A3171":{"Lat":38.9781,"Lon":117.7892,"Alti":2.0},"D0029":{"Lat":37.4978,"Lon":122.2078,"Alti":10.8},"D0046":{"Lat":37.1936,"Lon":122.6217,"Alti":4.9},"D1104":{"Lat":37.5622,"Lon":121.5119,"Alti":37.0},"D2002":{"Lat":37.2511,"Lon":119.1914,"Alti":-0.4},"D3118":{"Lat":37.7589,"Lon":119.1883,"Alti":22.0},"L2207":{"Lat":39.915,"Lon":121.6744,"Alti":24.7},"L2232":{"Lat":39.4881,"Lon":121.7247,"Alti":53.0}}
BINS=np.asarray([1.6,3.4,5.5,8.,10.8,13.9,17.2,20.8,24.5],dtype=np.float32)
W0=np.asarray([1,1,1,1,2,3.4,5.2,6.5,7.8,9],dtype=np.float32)

# ---------- DATA ----------
def resolve(root, marker):
    if (root / marker).exists(): return root
    candidates=[p.parent for p in (root if root.is_dir() else Path('/kaggle/input')).rglob(marker)]
    candidates=[p for p in candidates if ('val' in marker or (p/'nearest_ij_54630.npy').exists())]
    if len(candidates)!=1: raise ValueError(f'请把 TR 或 TE 指向平铺站点 .npy 文件的目录，找到 {candidates}')
    return candidates[0]

def get_data(root,split):
    testing=split=='test'
    prefix='train' if testing else split
    files=sorted(root.glob(prefix+'_labels_*_02.npy'))
    if not files: raise ValueError(f'{root} 下无 {prefix}_labels_*_02.npy')
    xs,ys,hs,locs,st,base,dates,report=[],[],[],[],[],[],[],[]
    for f in files:
        sid=f.stem.split('_')[-2]
        pos=COORDS[sid]
        def arr(name):return np.load(root/name,allow_pickle=False)
        y=arr(f.name).reshape(-1).astype('f4')
        uv=np.stack([arr(f'{prefix}_data_{k}_{sid}_02.npy') for k in ('10u','10v')],axis=1)
        assert uv.shape==(len(y),2,7,7) and len(y)>=48 and np.isfinite(uv).all() and np.isfinite(y).all(),sid
        idx=np.arange(len(y)-47)
        mark='row order; no gap filter'
        if PILOT:
            rng=np.random.default_rng(314+int(hashlib.sha256((sid+split).encode()).hexdigest()[:6],16))
            idx=np.sort(rng.choice(idx,96 if split=='train' else 48,replace=False))
        report.append([split,sid,len(y),len(y)-47,len(idx),mark])
        if not len(idx):raise ValueError(f'{sid} 无可用窗口')
        a=idx[:,None]+np.arange(24)
        hs.append(y[a]);ys.append(y[a+24]);xs.append(uv.astype('f4')[a+24])
        locs.append(np.tile([pos['Lat'],pos['Lon'],pos['Alti']],(len(idx),1)))
        st.append(np.repeat(sid,len(idx)));dates.append(idx+23)
        # 7x7 patches centered on the nearest grid cell, verified for 24 stations.
        i,j=3,3
        if testing or (root/f'nearest_ij_{sid}.npy').exists():
            assert tuple(arr(f'nearest_ij_{sid}.npy').ravel())==(i,j),sid
        base.append(np.hypot(uv[:,0,i,j],uv[:,1,i,j])[a+24])
    audit=pd.DataFrame(report,columns=['split','station','records','raw_windows','kept_windows','time_check'])
    print(split, len(files),'站',audit.kept_windows.sum(),'窗',audit.time_check.value_counts().to_dict())
    audit.to_csv(OUT/f'{split}_windows.csv',index=False,encoding='utf-8-sig')
    cat=np.concatenate
    return dict(hist=cat(hs),x=cat(xs),y=cat(ys),coords=cat(locs).astype('f4'),sid=cat(st),
                origin=cat(dates),base=cat(base))

def basic(y):
    return W0[np.searchsorted(BINS,y,side='left')]

def prep():
    global TR,TE
    TR=resolve(TR,'val_labels_54630_02.npy')
    TE=resolve(TE,'nearest_ij_54630.npy')
    train=get_data(TR,'train');valid=get_data(TR,'val');test=get_data(TE,'test')
    assert set(train['sid'])==set(valid['sid'])==set(COORDS)
    print('训练中存在但检验缺少的站点',sorted(set(COORDS)-set(test['sid'])))
    assert len(set(test['sid']))==22, '预期原 22 站测试集，请检查输入'
    if not PILOT:
        assert [len(ds['y']) for ds in (train, valid, test)]==[284828,70374,132223], '窗口数和旧试验不符，请检查输入'
    y=train['y']
    elev=train['coords'][:,2]
    stats=[float(y.mean()),float(y.std()),float(elev.mean()),float(elev.std())+1e-8]
    for ds in [train,valid,test]:
        lat,lon,z=ds['coords'].T
        la,lo=np.deg2rad(lat),np.deg2rad(lon)
        ds['c']=np.stack([np.sin(la),np.cos(la),np.sin(lo),np.cos(lo),(z-stats[2])/stats[3]],1).astype('f4')
    print('训练均值、标准差、海拔均值、海拔标准差',stats)
    return train,valid,test,stats



# ---------- METRICS ----------
def metrics(y,p):
    y=y.ravel();p=p.ravel()
    e=np.abs(y-p)
    obs=y>=THRESHOLD;fc=p>=THRESHOLD
    h=int((obs&fc).sum());m=int((obs&~fc).sum());f=int((~obs&fc).sum())
    pct=lambda a,b:100*a/b if b else np.nan
    return dict(N=len(e),MAE=e.mean(dtype=float),R=np.corrcoef(y,p)[0,1] if y.std()>0 and p.std()>0 else np.nan,
                FA=(e<=1).mean()*100,H=h,M=m,F=f,POD=pct(h,h+m),FAR=pct(f,h+f))

def report(ds,p):
    rows=[]
    for s in ['all','54630','54646']:
        ix=slice(None) if s=='all' else ds['sid']==s
        y=ds['y'][ix];z=p[ix]
        if not len(y):continue
        for h in range(25):
            j=slice(None) if h==0 else h-1
            t=y[:,j];v=z[:,j]
            r=dict(station=s,lead=h,zero_based_col=h-1 if h else -1,**metrics(t,v))
            for grade,lo,hi in [(4,5.5,8),(5,8,10.8),(6,10.8,np.inf)]:
                mask=(t>=lo)&(t<hi);e=np.abs(t[mask]-v[mask])
                label='6plus' if grade==6 else str(grade)
                r['N'+label]=len(e);r['MAE'+label]=e.mean(dtype=float) if len(e) else np.nan
                r['FA'+label]=100*(e<=1).mean() if len(e) else np.nan
            rows.append(r)
    return pd.DataFrame(rows)

# 模型与训练
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
# model.py
import torch
from torch import nn

class Direct_Conv3D_GRU(nn.Module):
    def __init__(self, in_channels,
                 forecast_hours,
                 coord_dim,
                 hist_input_size,
                 hidden_size,
                 coord_feat_dim,
                 kt):
        super().__init__()
        self.forecast_hours = forecast_hours
        self.kt = kt

        # 历史观测编码器
        self.gru = nn.GRU(
            input_size=hist_input_size,
            hidden_size=hidden_size,
            # num_layers=2,
            # dropout=0.4,
            batch_first=True,
            bidirectional=True
        )

        # NWP 图像 CNN（通道数可配置）
        self.cnn3d = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=(kt,3,3), padding=(kt//2,1,1)),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 64, kernel_size=(kt,3,3), padding=(kt//2,1,1)),
            nn.ReLU(inplace=True),
        )
        self.cnn_out_dim = 64
        # self.cnn_fc_drop = nn.Dropout(p=0.4)
        # 坐标映射
        self.fc_coord = nn.Linear(coord_dim, coord_feat_dim)

        # self.coord_drop = nn.Dropout(p=0.3)
        # self.gru_drop = nn.Dropout(p=0.3)

        # 融合后预测 F 步
        fuse_dim = self.cnn_out_dim + 2*hidden_size + coord_feat_dim
        self.head = nn.Linear(fuse_dim, 1)

    def forward(self, coords, hist_obs, nwp_seq):
        """
        coords   : [B, coord_dim]
        hist_obs : [B, H_hist]
        nwp_seq  : [B, F, C, H, W]
        """
        # ---- 兼容输入形状 ----
        # hist_obs -> [B, H_hist, 1]
        # assert coords.size(-1) == self.fc_coord.in_features, \
        # f"coords last dim = {coords.size(-1)}, but fc_coord.in_features = {self.fc_coord.in_features}"

        # print("DEBUG: coord_dim(in_features) =", self.fc_coord.in_features)
        # print("DEBUG: coords.shape =", tuple(coords.shape))

        B, F, C, H, W = nwp_seq.shape
        out_enc, _ = self.gru(hist_obs)
        enc_feat = out_enc[:, -1, :]  # 取最后时间步 [B, 2*hidden]

        # ---- NWP 每步跑 CNN，然后拉平拼接 ----
        x = nwp_seq.permute(0, 2, 1, 3, 4).contiguous()  # [B, C, F, H, W]
        x = self.cnn3d(x)                                # [B, 64, F, H, W]
        # 只对空间做全局池化（时间 F 保留）
        feat = x.mean(dim=(-1, -2))                      # [B, 64, F]
        feat = feat.permute(0, 2, 1).contiguous()        # [B, F, 64]

        # ---- 坐标特征 ----
        coord_feat = self.fc_coord(coords)       # [B, coord_feat_dim]

        # ---- 融合 & 预测 ----
        enc_broadcast = enc_feat.unsqueeze(1).expand(-1, F, -1)    # [B, F, 2*hidden]
        coord_broadcast = coord_feat.unsqueeze(1).expand(-1, F, -1)# [B, F, coord_feat_dim]
        fused = torch.cat([feat, enc_broadcast, coord_broadcast], dim=-1)  # [B, F, fuse_dim]

        # ---- 逐时预测 ----
        out = self.head(fused).squeeze(-1)                         # [B, F]
        return out

device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.use_deterministic_algorithms(True)
print(torch.__version__,device)
if PILOT:torch.set_num_threads(min(4,torch.get_num_threads()))
def loader(ds,seed=None):
    tensors=[torch.from_numpy(ds[k]) for k in ('c','hist','x','y','under')]
    return DataLoader(TensorDataset(*tensors),batch_size=BATCH,shuffle=seed is not None,
        drop_last=seed is not None,num_workers=0,pin_memory=device.type=='cuda',
        generator=torch.Generator().manual_seed(0 if seed is None else seed))

def forward(model,batch):
    c,h,x,t,under=[v.to(device,non_blocking=True) for v in batch]
    # 直接用未标准化标签确定分段，避免临界点经反变换后漂移
    p=model(c,h.unsqueeze(-1),x)*STATS[1]+STATS[0]
    assert p.shape==t.shape
    return p,t,under

@torch.no_grad()
def predict(model,data):
    model.eval()
    return torch.cat([forward(model,b)[0].cpu() for b in data]).numpy()

def init(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    return Direct_Conv3D_GRU(2,24,5,1,32,16,3).to(device)

def mae_mr(pred,obs,under,alpha):
    # Equivalent to residual MAE because |(NWP-pred)-(NWP-obs)| = |pred-obs|.
    e=(pred-obs).abs()
    if alpha==0:return e.sum()/e.numel()
    return e.mean()+alpha*(e*under).sum()/under.sum().clamp_min(1)

def sanity():
    t=torch.tensor([4.,6.,12.,15.])
    p=torch.tensor([5.,7.,9.,11.],requires_grad=True)
    nwp=torch.tensor([5.,7.,8.,10.])
    under=t>nwp
    assert mae_mr(p,t,under,0).item()==2.25
    assert mae_mr(p,t,under,1).item()==5.75
    assert mae_mr(p,t,t>t,2).item()==2.25
    # The corrected forecast crosses truth but the raw NWP mask stays fixed.
    assert mae_mr(2*t-p,t,under,1).item()==5.75
    mae_mr(p,t,under,1).backward()
    assert torch.equal(p.grad,torch.tensor([.25,.25,-.75,-.75]))
    print('Loss, mask, empty subset and gradient checks passed.',flush=True)

def train_one(alpha,train,valid,wv):
    folder=OUT/f'alpha_{alpha:.2f}'
    folder.mkdir(exist_ok=True)
    model=init(SEED)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    tr=loader(train,SEED);va=loader(valid)
    logs=[];best=np.inf;chosen=0
    for epoch in range(1,MAX_EPOCH+1):
        model.train();start=time.time();tot=torch.zeros((),device=device)
        for batch in tr:
            optimizer.zero_grad(set_to_none=True)
            p,t,under=forward(model,batch)
            loss=mae_mr(p,t,under,alpha)
            loss.backward();optimizer.step();tot+=loss.detach()
        pred=predict(model,va)
        err=np.abs(pred-valid['y'])
        w=float(np.average(err,weights=wv))
        assert np.isfinite(w) and torch.isfinite(tot).item()
        if w<best:
            best=w;chosen=epoch
            torch.save(model.state_dict(),folder/'W.pth')
            bestpred=pred
        row=dict(epoch=epoch,train_loss=tot.item()/len(tr),seconds=time.time()-start,
                 W=w,**metrics(valid['y'],pred))
        logs.append(row)
        pd.DataFrame(logs).to_csv(folder/'history.csv',index=False)
        print(f'alpha={alpha:.2f} epoch={epoch}, W={w:.5f}, best={chosen}, seconds={row["seconds"]:.1f}',flush=True)
        if epoch-chosen>=PATIENCE:break
    np.save(folder/'val_pred.npy',bestpred)
    return bestpred,chosen

def performance(ds,p,alpha,epoch):
    frame=report(ds,p)
    frame['arm']='NWP' if alpha<0 else ('L1' if alpha==0 else f'MR_{alpha:.2f}')
    frame['alpha']=alpha;frame['epoch']=epoch
    return frame

def rank_candidates(scores):
    # Positive values improve upon NWP. Maximize the weaker of the two gains in pp.
    # Break exact ties by pooled MAE, then smaller alpha. alpha=0 is a comparator.
    x=scores.query("lead==0 and station=='all'").copy()
    for base in ['NWP','L1']:
        b=x.loc[x.arm==base].iloc[0]
        x[f'pod_gain_{base}']=x.POD-b.POD
        x[f'far_drop_{base}']=b.FAR-x.FAR
        x[f'joint_{base}']=(x.POD>b.POD)&(x.FAR<b.FAR)
    x['min_gain_pp']=np.minimum(x.pod_gain_NWP,x.far_drop_NWP)
    x['pareto']=[not ((x.POD.ge(p)&x.FAR.le(f))&(x.POD.gt(p)|x.FAR.lt(f))).any()
                 for p,f in zip(x.POD,x.FAR)]
    x=x.sort_values(['min_gain_pp','MAE','alpha'],ascending=[False,True,True])
    positive=x[x.alpha.gt(0)&np.isfinite(x.min_gain_pp)]
    if positive.empty:
        if not PILOT:raise ValueError('No valid POD/FAR on validation, cannot select alpha')
        winner=1.
    else:winner=float(positive.iloc[0].alpha)
    x['selected']=x.alpha.eq(winner)
    return x,winner

def execute():
    global STATS
    sanity()
    if device.type!='cuda' and not PILOT:raise RuntimeError('Enable GPU on Kaggle')
    train,valid,test,STATS=prep()
    sha=hashlib.sha256()
    for ds in [train,valid,test]:
        for k in ('sid','origin','hist','x','y','c','base'):
            if k=='base' and ds is not test:continue
            sha.update(np.ascontiguousarray(ds[k]).view('u1'))
        assert ds['base'].shape==ds['y'].shape and np.isfinite(ds['base']).all()
        ds['under']=ds['y']>ds['base']
    if not PILOT:
        assert sha.hexdigest()==EXPECTED_HASH,('Input differs from wind_yang_v2',sha.hexdigest())
    meta=dict(pilot=PILOT,seed=SEED,data=sha.hexdigest(),alphas=ALPHAS,
              mask='obs > raw nearest NWP (3,3), no speed cutoff',
              train_under=int(train['under'].sum()),train_pairs=train['under'].size,
              validation_under=int(valid['under'].sum()),validation_pairs=valid['under'].size,
              batch=BATCH,patience=PATIENCE,max_epochs=MAX_EPOCH,gap_filter=False,
              lead_indices=INDICES,threshold=THRESHOLD,stats=STATS,
              epoch_rule='minimize full validation W, original paper weights',
              selection='positive alpha maximizing min(POD-POD_NWP,FAR_NWP-FAR) on validation, tie: MAE then alpha',
              torch=str(torch.__version__),device=torch.cuda.get_device_name() if device.type=='cuda' else 'CPU')
    (OUT/'protocol.json').write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)
    np.savez(OUT/'val_index.npz',sid=valid['sid'],last_obs_row=valid['origin'],y=valid['y'],nwp=valid['base'])
    wv=basic(valid['y'])
    valrows=[performance(valid,valid['base'],-1.,0)]
    epochs={}
    for a in ALPHAS:
        pred,epochs[a]=train_one(a,train,valid,wv)
        valrows.append(performance(valid,pred,a,epochs[a]))
        pd.concat(valrows,ignore_index=True).to_csv(OUT/'validation.csv',index=False)
    ranking,winner=rank_candidates(pd.concat(valrows,ignore_index=True))
    ranking.to_csv(OUT/'ranking.csv',index=False)
    row=ranking.loc[ranking.selected].iloc[0]
    frozen=dict(alpha=winner,epoch=epochs[winner],joint_NWP=bool(row.joint_NWP),joint_L1=bool(row.joint_L1),
                pooled_val_min_gain_pp=float(row.min_gain_pp) if np.isfinite(row.min_gain_pp) else None,
                test_arms=sorted({0.,1.,winner}),pilot=PILOT)
    (OUT/'locked_alpha.json').write_text(json.dumps(frozen,indent=2,allow_nan=False))
    print('Validation choice locked before testing:',frozen,flush=True)
    # Only the locked candidate and predeclared comparators see test scores.
    np.savez(OUT/'test_index.npz',sid=test['sid'],last_obs_row=test['origin'],y=test['y'],nwp=test['base'])
    testrows=[performance(test,test['base'],-1.,0)]
    for a in frozen['test_arms']:
        folder=OUT/f'alpha_{a:.2f}'
        model=init(SEED)
        model.load_state_dict(torch.load(folder/'W.pth',map_location=device,weights_only=True))
        p=predict(model,loader(test))
        np.save(folder/'test_pred.npy',p)
        testrows.append(performance(test,p,a,epochs[a]))
    res=pd.concat(testrows,ignore_index=True)
    res.to_csv(OUT/'test.csv',index=False)
    print(res.query("station=='all' and lead==0")[['arm','MAE','MAE4','MAE5','MAE6plus','POD','FAR']])
    print('CPU PILOT ONLY' if PILOT else 'COMPLETE: final held-out evaluation',flush=True)

if __name__=='__main__':execute()
