# 运行环境与路径
import os, random, json, hashlib, time
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG']=':16:8'
import numpy as np
import pandas as pd

TR = Path('/kaggle/input/datasets/niaosilius/stations-2324-select-droptrain-08/stations_2324_select_drop(train)_08')
TE = Path('/kaggle/input/datasets/niaosilius/stations-25-train-drop-082')
PILOT = os.getenv('WIND_CPU_SMALL','0')=='1'
OUT = Path('wind_cpu_pilot' if PILOT else '/kaggle/working/wind_yang_v2')
if PILOT:
    root=Path(os.environ['WIND_DATA_ROOT'])
    TR=root/'stations_2324_train_drop_08'
    TE=root/'stations_25_train_drop_08'
OUT.mkdir(parents=True,exist_ok=True)
SEEDS = [2025]
ARMS = ['L1','W2','W6','W1','W3','W4','W5']
MAX_EPOCH = 2 if PILOT else 50
PATIENCE = 3
BATCH = 32
RUN = True
TEST = True
LEADS = [6,12,18,24]
INDICES = [h-1 for h in LEADS]
assert INDICES==[5,11,17,23]
DESIGN={'L1':[1,1,1,1], 'W1':[1,2,5,6], 'W2':[1,2,5,10], 'W3':[1,2,5,15], 'W4':[1,3,3,10], 'W5':[1,1,1,10]}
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
        if testing:
            i,j=map(int,arr(f'nearest_ij_{sid}.npy').ravel())
            assert 0<=i<7 and 0<=j<7
            base.append(np.hypot(uv[:,0,i,j],uv[:,1,i,j])[a+24])
    audit=pd.DataFrame(report,columns=['split','station','records','raw_windows','kept_windows','time_check'])
    print(split, len(files),'站',audit.kept_windows.sum(),'窗',audit.time_check.value_counts().to_dict())
    audit.to_csv(OUT/f'{split}_windows.csv',index=False,encoding='utf-8-sig')
    cat=np.concatenate
    return dict(hist=cat(hs),x=cat(xs),y=cat(ys),coords=cat(locs).astype('f4'),sid=cat(st),
                origin=cat(dates),base=cat(base) if testing else None)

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

train,valid,test,STATS=prep()

# ---------- METRICS ----------
def metrics(y,p):
    y=y.ravel();p=p.ravel()
    e=np.abs(y-p)
    obs=y>=10.8;fc=p>=10.8
    h=int((obs&fc).sum());m=int((obs&~fc).sum());f=int((~obs&fc).sum())
    pct=lambda a,b:100*a/b if b else np.nan
    return dict(N=len(e),MAE=e.mean(dtype=float),R=np.corrcoef(y,p)[0,1] if y.std()>0 and p.std()>0 else np.nan,
                FA=(e<=1).mean()*100,H=h,M=m,F=f,POD=pct(h,h+m),FAR=pct(f,h+f),CSI=pct(h,h+m+f))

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
bins=torch.tensor(BINS,device=device)
weights=torch.tensor(W0,device=device)
ycut=torch.tensor([5.5,8.,10.8],device=device)
four={k:torch.tensor(v,device=device,dtype=torch.float32) for k,v in DESIGN.items()}
def weight(arm,t,p):
    # All loss weights depend solely on observed wind, with no underforecast multiplier.
    if arm=='W6':return weights[torch.bucketize(t,bins,right=False)]
    return four[arm][torch.bucketize(t,ycut,right=True)]

def loader(ds,seed=None):
    tensors=[torch.from_numpy(ds[k]) for k in ('c','hist','x','y')]
    return DataLoader(TensorDataset(*tensors),batch_size=BATCH,shuffle=seed is not None,
        drop_last=seed is not None,num_workers=0,pin_memory=device.type=='cuda',
        generator=torch.Generator().manual_seed(0 if seed is None else seed))

def forward(model,batch):
    c,h,x,t=[v.to(device,non_blocking=True) for v in batch]
    # 直接用未标准化标签确定分段，避免临界点经反变换后漂移
    p=model(c,h.unsqueeze(-1),x)*STATS[1]+STATS[0]
    assert p.shape==t.shape
    return p,t

@torch.no_grad()
def predict(model,data):
    model.eval()
    return torch.cat([forward(model,b)[0].cpu() for b in data]).numpy()

def init(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    return Direct_Conv3D_GRU(2,24,5,1,32,16,3).to(device)

# 核对分段端点，验证模型前向、梯度和七组损失
t=torch.tensor([5.5,8.,10.8,11.,24.5,25.],device=device)
assert torch.allclose(weight('W6',t,t),torch.tensor([1.,1.,2.,3.4,7.8,9.],device=device))
for key,row in DESIGN.items():
    assert weight(key,t,t).tolist()==[row[1],row[2],row[3],row[3],row[3],row[3]]
for key in ARMS:assert torch.equal(weight(key,t,t-2),weight(key,t,t+2))
net=init(2025)
p,t=forward(net,next(iter(loader(train,2025))))
for a in ARMS:
    w=weight(a,t,p)
    assert torch.isfinite(w).all() and w.min()>0
((p-t).abs()*w).mean().backward()
assert all(torch.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None)
del net,p,t,w
print('前向、梯度和权重检查通过。RUN=False 时不启动正式训练。')

# ---------- RUN ----------
def train_one(arm,seed,folder):
    model=init(seed)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    tr=loader(train,seed);va=loader(valid)
    wv=basic(valid['y']);logs=[];best={'W':np.inf,'MAE':np.inf}
    chosen={};no_gain=0
    for epoch in range(1,MAX_EPOCH+1):
        model.train();start=time.time();tot=torch.zeros((),device=device)
        for batch in tr:
            optimizer.zero_grad(set_to_none=True)
            p,t=forward(model,batch)
            w=weight(arm,t,p)
            loss=(w*(p-t).abs()).sum()/w.sum()
            loss.backward();optimizer.step();tot+=loss.detach()
        pred=predict(model,va)
        err=np.abs(pred-valid['y'])
        val={'W':float(np.average(err,weights=wv)),'MAE':float(err.mean(dtype=float))}
        if not np.isfinite(list(val.values())).all(): raise ValueError('非有限验证损失')
        no_gain+=1
        for k,v in val.items():
            if v<best[k]:
                if k=='W':no_gain=0
                best[k]=v;chosen[k]=epoch
                torch.save(model.state_dict(),folder/f'{k}.pth')
        logs.append(dict(epoch=epoch,train_loss=tot.item()/len(tr),seconds=time.time()-start,**val))
        pd.DataFrame(logs).to_csv(folder/'history.csv',index=False)
        print(arm,seed,logs[-1],flush=True)
        if no_gain>=PATIENCE:break
    (folder/'epochs.json').write_text(json.dumps(chosen))
    return chosen

def execute():
    if device.type!='cuda' and not PILOT:raise RuntimeError('请先在 Kaggle 启用 GPU')
    dsid=hashlib.sha256()
    for ds in [train,valid,test]:
        for k in ('sid','origin','hist','x','y','c','base'):
            if ds[k] is not None:dsid.update(np.ascontiguousarray(ds[k]).view('u1'))
    meta=dict(version=2,data=dsid.hexdigest(),stats=STATS,group_weights=DESIGN,original=W0.tolist(),lead_indices=INDICES,
              batch=BATCH,epochs=MAX_EPOCH,patience=PATIENCE,torch=str(torch.__version__),
              device=torch.cuda.get_device_name() if device.type=='cuda' else 'CPU-small',gap_filter=False)
    mf=OUT/'protocol.json'
    if mf.exists() and json.loads(mf.read_text())!=meta:raise RuntimeError('设置或数据变化，请另设 OUT')
    mf.write_text(json.dumps(meta,indent=2))
    for seed in SEEDS:
        for arm in ARMS:
            folder=OUT/f'{seed}_{arm}';folder.mkdir(exist_ok=True)
            done=folder/'epochs.json'
            chosen=json.loads(done.read_text()) if done.exists() else train_one(arm,seed,folder)
            for rule,epoch in chosen.items():
                model=init(seed)
                model.load_state_dict(torch.load(folder/f'{rule}.pth',map_location=device,weights_only=True))
                for name,ds in [('val',valid)]+([('test',test)] if TEST else []):
                    dest=folder/f'{name}_{rule}.csv'
                    if dest.exists():continue
                    p=predict(model,loader(ds))
                    tab=report(ds,p).assign(arm=arm,seed=seed,rule=rule,epoch=epoch,split=name)
                    tab.to_csv(dest,index=False)
                    if rule=='W':np.save(folder/f'{name}_pred.npy',p)
    if TEST:
        nwp=report(test,test['base'])
        nwp.to_csv(OUT/'NWP.csv',index=False)
        np.savez(OUT/'test_index.npz',y=test['y'],sid=test['sid'],last_obs_row=test['origin'],nwp=test['base'])
    np.savez(OUT/'val_index.npz',y=valid['y'],sid=valid['sid'],last_obs_row=valid['origin'])

def summarize():
    files=list(OUT.glob('*_*/val_*.csv'))+(list(OUT.glob('*_*/test_*.csv')) if TEST else [])
    df=pd.concat([pd.read_csv(f,dtype={'station':str}) for f in files],ignore_index=True)
    df.to_csv(OUT/'runs.csv',index=False)
    if TEST:
        result=df[(df.split=='test') & df.lead.isin(LEADS)].copy()
        nwp=pd.read_csv(OUT/'NWP.csv',dtype={'station':str})
        base=nwp[['station','lead','POD','MAE','FA','CSI']].rename(columns={k:'NWP_'+k for k in ('POD','MAE','FA','CSI')})
        result=result.merge(base,on=['station','lead'],how='left',validate='many_to_one')
        result['POD_change_pp']=result.POD-result.NWP_POD
        assert (result.zero_based_col==result.lead-1).all()
        result.to_csv(OUT/'lead_comparison.csv',index=False)
    dims=['split','rule','station','lead']
    metrics_cols=['MAE','R','FA','MAE4','MAE5','FA4','FA5','MAE6plus','POD','FAR','CSI']
    def agg(z,groups):
        return z.groupby(groups)[metrics_cols].agg(['mean','std','count'])
    out=agg(df,dims+['arm']);out.to_csv(OUT/'summary.csv')
    pairs=[]
    for a,b in [('W2','L1'),('W1','W2'),('W3','W2'),('W4','W2'),('W5','W2'),('W6','W2'),('W6','L1')]:
        def select(k):return df[df.arm==k].set_index(dims+['seed'])[metrics_cols]
        d=(select(a)-select(b)).dropna(how='all').reset_index()
        if len(d):pairs.append(d.assign(contrast=a+' minus '+b))
    if pairs:
        z=pd.concat(pairs);z.to_csv(OUT/'paired.csv',index=False)
        agg(z,dims+['contrast']).to_csv(OUT/'paired_summary.csv')
    print(df[(df.station=='all')&(df.lead==0)&(df.rule=='W')][['split','arm','seed','epoch']+metrics_cols].round(3))
if RUN:
    print('CPU PILOT ONLY' if PILOT else 'KAGGLE FULL DATA', SEEDS, ARMS)
    execute()
    summarize()
