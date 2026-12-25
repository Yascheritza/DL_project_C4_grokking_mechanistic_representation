"""Recompute the separate WD controls from saved weights, without training."""
from pathlib import Path
import pandas as pd
import torch
import grokking as g
from grokking.analysis import wd_spectrum, lab_metrics
from grokking.legacy import read


def check_pilot(root):
    records=[]
    for f in sorted(Path(root).glob('seed_*/L1_*/run.pt')):
        run=g.load(f,device='cpu')
        cfg=run.config
        if cfg['params']['p']!=31 or run.step!=6000:
            raise ValueError(f'Unexpected pilot in {f}')
        result=g.analyze_run(run, plot=False, all_frequencies=False)
        records.append(dict(seed=cfg['random_state'],WD=cfg['weight_decay'],
                            **lab_metrics(run.history), **wd_spectrum(result)))
    df=pd.DataFrame(records)
    assert len(records)==4 and set(zip(df.seed,df.WD))=={(s,w) for s in (42,100) for w in (0,1)}
    return df


def check_archive():
    path=Path('saved_runs/mod_addition_no_wd.pth')
    d=read(path)
    assert d['optimizer']['param_groups'][0]['weight_decay']==0
    # The archive has no split metadata. This candidate approximately reproduces
    # both recorded losses. Full-grid accuracy and neuron spectra need no split.
    run=next(g.snapshots(path,random_state=0,fraction=.9,operation='add',device='cpu'))
    result=g.analyze_run(run,plot=False,all_frequencies=False)
    for k in ['train_loss','test_loss']:
        assert abs(result[k]/float(d[k].detach())-1)<.01
    return dict(WD=0,all_acc=result['all_acc'],candidate_train_loss=result['train_loss'],
                candidate_test_loss=result['test_loss'],recorded_train_loss=d['train_losses'][-1],
                recorded_test_loss=d['test_losses'][-1],
                **{k:v for k,v in wd_spectrum(result).items() if not k.startswith('class_')})


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('runs/wd_pilot'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    out=Path('report/results/wd_controls')
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([check_archive()]).to_csv(out/'legacy.csv',index=False)
    df=check_pilot(args.root)
    df.to_csv(out/'pilot.csv',index=False)
    print(df[['seed','WD','clean_freqs','top4_share','class_full_acc','class_top4_acc','class_random_acc']].to_string(index=False))
