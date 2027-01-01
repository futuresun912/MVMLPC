"""Independent post-processing of the frozen 60% and refitted 80% classifiers."""
from pathlib import Path
import argparse
import numpy as np
from scipy.io import loadmat
from audit import schedule,labels,verify_rule,classify,metric,compare,write,read,report,CORE,CTRL,ROOT
def same(a,b):
    assert a.keys()==b.keys()
    for k in a:np.testing.assert_allclose(a[k],b[k],atol=1e-13,rtol=1e-12)
def decide(s,rule):
    return classify((s-rule['offset'])/rule['scale'],rule)
def read_scores(raw,dev,bal,out,partial=False):
    scores={'balanced':[],'refit':[],'refit_balanced':[]}
    for key in schedule():
        m,n,k,a=key
        if n in ('emodb535','yahoo8') or a in ('global','local','ridge'):continue
        fname='_'.join(map(str,key))+'.mat'
        if partial and not (bal/fname).exists():continue
        y,order=labels(n,k);i,j,t=np.split(order-1,[int(.6*len(y)+.5),int(.8*len(y)+.5)])
        base=loadmat(raw/fname,variable_names=['gain','rule','S','T','gv','lv'],simplify_cells=True)
        rec=dict(method=m,dataset=n,split=k,arm=a)
        B=loadmat(bal/fname,simplify_cells=True)
        rule=B['rule']
        np.testing.assert_array_equal(B['H'],decide(base['S'],rule))
        s=base['gv']+base['gain']*base['lv']
        z=metric(y[j],s,decide(s,rule))
        assert abs(z['acc']+3*z['macro_f1']+z['micro_f1']-B['utility'])<1e-10
        metrics=metric(y[t],base['S'],B['H']);compare(metrics,B['metric'])
        scores['balanced'].append(dict(**rec,**metrics))
        if a not in CORE or (partial and not (dev/fname).exists()):continue
        R=loadmat(dev/fname,simplify_cells=True)
        np.testing.assert_array_equal(np.r_[R['I'],R['J'],R['T']],order)
        for tag,target in zip(('I','J','T'),(i,j,t)):np.testing.assert_array_equal(R[tag]-1,target)
        assert (R['method'],R['name'],R['split'],R['arm'])==key
        assert R['gain']==base['gain'] and np.all(np.diff(R['objective'])<=1e-8)
        same(R['rule'],base['rule']);same(R['balanced'],rule)
        np.testing.assert_array_equal(R['H'],classify(R['S'],R['rule']))
        np.testing.assert_array_equal(R['Hb'],decide(R['S'],rule))
        for kind,h in [('refit','H'),('refit_balanced','Hb')]:
            scores[kind].append(dict(**rec,**metric(y[t],R['S'],R[h])))
    out.mkdir(exist_ok=True,parents=True)
    combined=[];tables=[];counts=[];summary=[]
    for mode,rows in scores.items():
        if not partial:assert len(rows)==(255 if mode=='balanced' else 165),len(rows)
        table,targets=report(rows,[],True)
        combined.extend(dict(protocol=mode,**r) for r in rows)
        summary.extend(dict(protocol=mode,**r) for r in table)
        tables.extend(dict(protocol=mode,**r) for r in targets if mode=='balanced' or r['table']!='7')
    write(out/'alternate_fits.csv',combined);write(out/'alternate_summary.csv',summary)
    write(out/'alternate_comparison.csv',tables)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=ROOT/'rerun')
    p.add_argument('--dev',type=Path,default=ROOT/'refit')
    p.add_argument('--balance',type=Path,default=ROOT/'balanced')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    read_scores(a.raw,a.dev,a.balance,a.output,a.partial)
