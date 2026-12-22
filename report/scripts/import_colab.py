"""Read saved HTML and text, never execute the input notebook."""
from pathlib import Path
import ast, json, re
from itertools import combinations
from math import comb
import numpy as np
import pandas as pd
from .archive_results import saved_table, array

OUT=Path('report/results/current')
def graphs(c,i,j):
    return c[i]["outputs"][j]["traces"]

def curves(traces):
    return [(t["name"],array(t["x"]),array(t["y"])) for t in traces]

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    c=json.loads(Path('report/sources/colab_outputs.json').read_text())
    from .poly_outputs import import_poly
    import_poly(OUT)
    # The second export has updated activations and WD spectra, but no schedule runs.
    second=json.loads(Path('report/sources/colab_outputs_2.json').read_text())
    for i in (14,15,16):
        c[i]=second[str(i)]
    def table(i,source=c):
        d=saved_table(source,i).drop(columns=['...'],errors='ignore').replace('NaN',np.nan)
        for k in d:
            try: d[k]=pd.to_numeric(d[k])
            except ValueError: pass
        return d
    def log(i):
        return ''.join(''.join(o.get('text',[])) for o in c[i]['outputs'])
    base,on,act,depth,wd=[table(i) for i in [6,11,15,19,24]]
    assert list(map(len,[base,on,act,depth,wd]))==[5,5,8,2,16]
    assert set(zip(act.seed,act.activation))=={(s,a) for s in (42,100)
        for a in ('relu','gelu','square','square_clip1')}
    keys=['seed','layers','WD']
    spectrum=table("24",second)
    check=table("42",second)
    cols=['clean_freqs','clean_neurons','top4_freqs','class_full_acc','class_top4_acc',
          'class_random_acc','class_random_sd','class_clean_acc']
    both=spectrum[spectrum.WD.isin([0,1])].set_index(keys).sort_index()
    pd.testing.assert_frame_equal(both[cols],check.set_index(keys).sort_index()[cols],check_dtype=False)
    assert len(both)==8
    for col in ['T_train','T_test','T_stable','top4_share']:
        assert np.allclose(wd.set_index(keys).sort_index()[col],spectrum.set_index(keys).sort_index()[col],equal_nan=True)
    wd=wd.merge(spectrum[keys+cols],on=keys,validate='one_to_one')
    assert len(wd)==16
    base=base.merge(on[['seed','T_test_ckpt','T_R_posthoc','Delta_T_posthoc']],on='seed',validate='one_to_one')
    base=base.rename(columns={'T_test_ckpt':'T_Test(0.1)','T_R_posthoc':'T_R(0.1)','Delta_T_posthoc':'Delta_T'})
    base['Excl_ratio_prereg']=np.nan
    paths=[]
    for j,key in enumerate(['test_loss','test_acc']):
        lines=curves(graphs(c,7,j))
        for label,x,y in lines:
            seed=int(label.split('=')[1])
            base.loc[base.seed==seed,'final_'+key]=y[-1]
            if j==0:
                assert x[y<=.1][0]==base.loc[base.seed==seed,'T_test'].item()
            paths.extend((label,key,t,v) for t,v in zip(x,y,strict=True))
    pd.DataFrame(paths,columns=['run','metric','step','value']).to_csv(OUT/'base_history.csv',index=False)
    depth.rename(columns={'T_test':'T_Test(0.1)'}).to_csv(OUT/'depth.csv',index=False)
    pairs=[]
    for a,b in combinations(base.itertuples(),2):
        f,g=[set(ast.literal_eval(t.clean_freqs)) for t in (a,b)]
        m,n=len(f),len(g)
        expected=sum(k/(m+n-k)*comb(m,k)*comb(56-m,n-k)/comb(56,n) for k in range(min(m,n)+1))
        pairs.append([a.seed,b.seed,len(f&g)/len(f|g),expected])
    pd.DataFrame(pairs,columns=['seed1','seed2','J','E_J_uniform']).to_csv(OUT/'jaccard.csv',index=False)
    on.to_csv(OUT/'02_online.csv',index=False)
    stability=[]
    for seed,idx in [(42,1),(100,0)]:
        traces=curves(graphs(c,16,idx))
        for name,x,y in traces[1::2]:
            assert "Restricted" in name
            mask=(act.seed==seed)&(act.activation==name.split()[0])
            act.loc[mask,'T_R']=next(iter(x[y<=.1]),np.nan)
        for name,x,y in traces[::2]:
            key=name.split()[0]
            line=next(l for l in log(14).splitlines() if re.search(rf'seed=\s*{seed} .*act={key} ',l))
            mask=(act.seed==seed)&(act.activation==key)
            act.loc[mask,'final_test_acc']=float(re.search(r'test_acc=([\d.]+)',line)[1])
            act.loc[mask,'final_test_loss']=y[-1]
            first=np.flatnonzero(y<=.1)[0]
            exits=int(((y[:-1]<=.1)&(y[1:]>.1)).sum())
            assert x[first]==act.loc[mask,'T_test'].item() and exits==act.loc[mask,'N_exits'].item()
            stability.append([seed,key,x[first],y[first+1:].max(),exits])
    pd.DataFrame(stability,columns=['seed','activation','first','peak','exits']).to_csv(OUT/'stability.csv',index=False)
    act.to_csv(OUT/'03_activation.csv',index=False)
    data=[]
    for j,seed in enumerate([42,100]):
        for t in graphs(c,25,j):
            axis=int(t['xaxis'][1:] or 1)-1
            if axis>=16:continue
            k=['train_loss','test_loss','train_acc','test_acc','restricted','excluded','grad_norm','weight_norm'][axis//2]
            layer=axis%2+1
            w=float(t['name'].split()[1])
            x,y=array(t['x']),array(t['y'])
            data.extend((seed,layer,w,k,a,b) for a,b in zip(x,y,strict=True))
            m=(wd.seed==seed)&(wd.layers==layer)&(wd.WD==w)
            assert m.sum()==1 and x[-1]==40000
            wd.loc[m,'final_'+k]=y[-1]
            if k=='test_loss':
                times=x[y<=.1]
                target=wd.loc[m,'T_test'].item()
                assert (not len(times) and pd.isna(target)) or times[0]==target
            if k=='restricted':
                wd.loc[m,'T_R']=next(iter(x[y<=.1]),np.nan)
            if k=='excluded' and layer==1 and w==1:
                base.loc[base.seed==seed,'Excl_ratio_prereg']=y[(x>=2000)&(x<=12000)].max()/y[(x>=500)&(x<=2000)].min()
    pd.DataFrame(data,columns=['seed','layers','WD','metric','step','value']).to_csv(OUT/'wd_curves.csv',index=False)
    from .protocol import strict_scores
    hist = pd.DataFrame(paths, columns=["run","metric","step","value"])
    wd_history = pd.DataFrame(data, columns=["seed","layers","WD","metric","step","value"])
    for seed in base.seed:
        h = hist[hist.run==f"seed={seed}"].pivot(index="step",columns="metric",values="value")
        curve = []
        if seed in (42,100):
            w = wd_history.query("seed==@seed and layers==1 and WD==1").pivot(
                index="step",columns="metric",values="value")
            np.testing.assert_allclose(h.test_loss, w.test_loss.reindex(h.index))
            h = h.join(w[["train_loss","train_acc"]])
            (_,x,y),(_,xr,yr),*_ = curves(graphs(c,12,0 if seed==100 else 1))
            np.testing.assert_array_equal(x,xr)
            np.testing.assert_allclose(yr,w.restricted.reindex(x))
            curve = pd.DataFrame(dict(step=x,test_loss=y,trig_loss_test=yr,
                                       excluded_loss_2D_full=w.excluded.reindex(x).values))
        for field,value in strict_scores(h.reset_index(),curve).items():
            base.loc[base.seed==seed,field]=value
    base.to_csv(OUT/'01_seeds.csv',index=False)
    assert np.allclose(wd.class_full_acc,wd.final_test_acc,atol=1e-6)
    wd.to_csv(OUT/'weight_decay.csv',index=False)
    warm=table(29)
    batch=table(33)
    assert 'Запусков 8' in log(27) and len(warm)==len(batch)==8
    assert set(zip(warm.seed,warm.warmup_steps,warm.scheduler))=={
        (s,w,k) for s in (42,100) for w in (10,4000) for k in ('Constant','Cosine')}
    assert set(zip(batch.seed,batch.batch_size))=={
        (s,b) for s in (42,100) for b in (64,256,1024,3830)}
    def verify(frame,i,x,y):
        assert x[-1]==40000
        times=x[y<=.1]
        target=frame.loc[i,'T_test']
        assert (len(times)==0 and pd.isna(target)) or (len(times) and times[0]==target)
        frame.loc[i,'final_test_loss']=y[-1]
        if len(times):
            exits=int(((y[:-1]<=.1)&(y[1:]>.1)).sum())
            if 'N_exits' in frame:
                assert frame.loc[i,'N_exits']==exits
            frame.loc[i,'exits_from_curve']=exits
    for j,(s,w) in enumerate([(42,10),(42,4000),(100,10),(100,4000)]):
        for t in graphs(c,30,j):
            idx=warm.index[(warm.seed==s)&(warm.warmup_steps==w)&(warm.scheduler==t['name'])].item()
            x,y=array(t['x']),array(t['y'])
            if t['xaxis']=='x2':
                verify(warm,idx,x,y)
            if t['xaxis']=='x4':
                warm.loc[idx,'final_test_acc']=y[-1]
            if t['xaxis']=='x5':
                assert x[y<=.1][0]==warm.loc[idx,'T_R']
    assert warm[['final_test_acc','final_test_loss']].notna().all().all()
    warm.to_csv(OUT/'warmup_partial.csv',index=False)
    for s,b,train,acc,loss in re.findall(r'seed=\s*(\d+) \| B=\s*(\d+) .*?train_acc=([\d.]+) \| test_acc=([\d.]+) \| test_loss=([\d.e+-]+)',log(32)):
        i=batch.index[(batch.seed==int(s))&(batch.batch_size==int(b))].item()
        batch.loc[i,'final_train_acc']=float(train)
        batch.loc[i,'final_test_acc']=float(acc)
        batch.loc[i,'loss_log']=float(loss)
    for s,j in [(100,0),(42,3)]:
        for name,x,y in curves(graphs(c,34,j)):
            size=int(re.search(r'\d+',name)[0])
            idx=batch.index[(batch.seed==s)&(batch.batch_size==size)].item()
            if 'Test Loss' in name:
                verify(batch,idx,x,y)
            else:
                assert 'Restricted' in name
                batch.loc[idx,'T_R']=next(iter(x[y<=.1]),np.nan)
    assert np.allclose(batch.loss_log,batch.final_test_loss,rtol=.005,atol=0)
    batch.to_csv(OUT/'07_batch.csv',index=False)
    print(base[['T_test','T_Test(0.1)','Delta_T','eta_clean']].agg(['mean','std']))
    print(wd[['seed','layers','WD','T_test','final_test_acc','final_restricted','T_R']].to_string(index=False))
    print(base.Excl_ratio_prereg,stability)


if __name__=="__main__":
    main()
