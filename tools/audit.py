"""Audit KAIS outputs using independent ranking and binary metrics.

python tools/audit.py --raw rerun --output checked
python tools/audit.py --results results
The second mode needs no training data. It checks the public tables only.
"""
from pathlib import Path
import argparse, csv, collections, sys
from functools import lru_cache
import numpy as np
from scipy.io import loadmat
from scipy.stats import rankdata
from splits import indices
ROOT=Path(__file__).resolve().parents[1]
BASE=['acc','auc','macro_f1','micro_f1']
AUX=['auc_label','auc_valid','score_mse','max_macro','max_auc']
SINGLE='birds emotions genbase medical rcv1s2 yeast'.split()
MULTI='emotions plant scene pascal07 mirflickr emodb535 yahoo8'.split()
ABL={'MLPC':{'birds','genbase','emotions'},'MVMLPC':{'scene','mirflickr','pascal07'}}
CORE={'TT','TR','CP'}
CTRL={'p21','p12','p11','ridge','global','local'}
def schedule(matched=False):
    for family,names in [('MLPC',SINGLE),('MVMLPC',MULTI)]:
        for name in names:
            if matched and name in ('emodb535','yahoo8'):continue
            arms=CORE|CTRL if name in ABL[family] else CORE
            for k in range(1,6):
                for a in sorted(arms):
                    yield family,name,k,a

def metric(y,s,h):
    assert y.shape==s.shape==h.shape and np.isfinite(s).all()
    assert np.isin(h,[0,1]).all() and np.isin(y,[0,1]).all()
    y=y.astype(bool);h=h.astype(bool)
    hit=h&y; total=y.astype(int)+h
    def auc(a,b):
        n=a.sum(1);ok=(n>0)&(n<a.shape[1])
        r=rankdata(b,axis=1,method='average')
        return ((r*a).sum(1)-n*(n+1)/2)/np.maximum(1,n*(a.shape[1]-n)),ok
    ex,valid=auc(y,s);lab,validlab=auc(y.T,s.T)
    return dict(acc=np.mean(hit.sum(1)/np.maximum(1,(y|h).sum(1))),
                auc=ex.mean(),macro_f1=(2*hit.sum(0)/np.maximum(1,total.sum(0))).mean(),
                micro_f1=2*hit.sum()/max(1,total.sum()),auc_label=lab[validlab].mean(),
                auc_valid=ex[valid].mean(),score_mse=np.mean((s-y)**2),
                max_macro=y.any(0).mean(),max_auc=valid.mean())
def classify(s,r):
    h=s>=r['threshold']
    if r['atleastone']:
        i=np.where(~h.any(1))[0]
        h[i,s[i].argmax(1)]=True
    return h

def verify_rule(r,y):
    freq=y.mean(0)+.01
    assert bool(r['atleastone'])==bool(y.any(1).all())
    assert r['alpha'] in (0,.2,.4)
    np.testing.assert_allclose(r['base']*(freq/freq.mean())**r['alpha'],r['threshold'],atol=2e-14)

@lru_cache(maxsize=24)
def labels(n,k):
    image=n in ('pascal07','mirflickr')
    f=n+(f'_{k}' if image else '')+'.mat'
    d=loadmat(ROOT/'data'/f,variable_names=['Y','perm'])
    y=np.asarray(d['Y'])
    order=indices(len(y))[:,k-1]
    if image: np.testing.assert_array_equal(order,d['perm'].ravel())
    return y,order
def compare(x,a):
    for u,v in zip(BASE+['auc_label'],['acc','auc','macro','micro','auc_label']):
        assert abs(x[u]-a[v])<2e-12,(u,x[u],a[v])
def audit(path,key):
    family,n,k,arm=key
    d=loadmat(path,simplify_cells=True)
    assert (d['method'],d['name'],d['split'],d['arm'])==key
    y,order=labels(n,k)
    i,j,t=[np.asarray(d[q],int)-1 for q in 'IJT']
    assert len(i)==int(.6*len(y)+.5) and len(i)+len(j)==int(.8*len(y)+.5)
    np.testing.assert_array_equal(np.r_[i,j,t]+1,order)
    rule=d['rule'];verify_rule(rule,y[i])
    opt=d['opt']
    assert opt['format']==(arm if arm in CORE else 'TT')
    assert opt['part']==(arm if arm in ('local','global') else 'both')
    assert opt['penalty']==('ridge' if arm=='ridge' else 'exclusive')
    assert str(int(opt['p']))+str(int(opt['q']))==(arm[1:] if arm.startswith('p') else '22')
    assert d['gain'] in np.atleast_1d(opt['gains'])
    np.testing.assert_allclose(d['S'],d['gt']+d['gain']*d['lt'],atol=2e-14)
    np.testing.assert_array_equal(d['H'],classify(d['S'],rule))
    val=d['gv']+d['gain']*d['lv']
    compare(metric(y[j],val,classify(val,rule)),d['val'])
    test=metric(y[t],d['S'],d['H']);compare(test,d['metrics'])
    h=d['h'];F=d['F'];obj=np.atleast_1d(h['objective'])
    assert np.isfinite(obj).all() and len(obj)==h['iterations']+1
    assert np.all(np.diff(obj)<=1e-9*max(1,obj[0]))
    assert sum(w.size for w in F)==d['parameters']
    assert sum(np.count_nonzero(w) for w in F)==d['nonzeros']
    zero=[(w==0).mean() for w in F]
    np.testing.assert_allclose(zero,h['zero'],atol=1e-14)
    if arm=='global':assert not np.any(F[-1][:-1])
    if arm=='local':assert not np.any(F[-1][-1])
    common=dict(method=family,dataset=n,split=k)
    record=dict(**common,arm=arm,**test,gain=d['gain'],iterations=h['iterations'],
                objective_start=obj[0],objective_end=obj[-1],tol_met=int(h['relativeChange']<=opt['tol']),
                parameters=d['parameters'],nonzeros=d['nonzeros'],full_entries=d['dense'],
                sparsity=1-d['nonzeros']/d['parameters'],A_zero=zero[0],B_zero=zero[-1],
                C_zero_mean=np.mean(zero[1:-1]),min_active_fraction=np.min(h['active']),
                lambda1=opt['lambda1'],lambda2=opt['lambda2'],
                **{z:d[z] for z in ('prep','knn','fit','calibration','predict')})
    extras=[]
    for name,z in d['extra'].items():
        verify_rule(z['rule'],y[i]);np.testing.assert_array_equal(z['H'],classify(z['S'],z['rule']))
        if name=='fixed':np.testing.assert_allclose(z['S'],d['gt']+d['lt'],atol=2e-14)
        if name=='noLocal':np.testing.assert_allclose(z['S'],d['gt'],atol=2e-14)
        extras.append(dict(**common,arm=name,**metric(y[t],z['S'],z['H'])))
    return record,extras

def write(path,rows):
    if not rows:raise ValueError(f'empty {path}')
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def means(rows,partial):
    by=collections.defaultdict(list)
    for row in rows:by[row['method'],row['dataset'],row['arm']].append(row)
    table=[];look={}
    for (m,n,a),R in sorted(by.items()):
        ids=[int(r['split']) for r in R]
        if not partial:assert sorted(ids)==[1,2,3,4,5]
        rec=dict(method=m,dataset=n,arm=a,splits=len(R))
        for v in BASE+AUX:
            x=np.array([float(r[v]) for r in R]);assert np.isfinite(x).all()
            rec[v]=x.mean();rec[v+'_sd']=x.std(ddof=1) if len(x)>1 else 0.
        look[m,n,a]=rec;table.append(rec)
    return table,look
def report(rows,extra,partial,matched=False):
    if not partial:
        got={(r['method'],r['dataset'],int(r['split']),r['arm']) for r in rows}
        assert got==set(schedule(matched)) and len(got)==len(rows)
        assert len(extra)==5*(4*len(SINGLE)+5*(len(MULTI)-(2 if matched else 0)))
    table,lookup=means(rows+extra,partial)
    comparisons=[]
    for target in read(ROOT/'reference/kais_targets.csv'):
        m,n,a,q=[target[z] for z in ('method','dataset','variant','metric')]
        rec=lookup.get((m,n,'TT' if a=='p22' else a))
        score=dict(**target,splits=0,observed='',observed_sd='',delta='',met='',label_auc='',label_met='',ceiling='',status='unmatched')
        if rec is not None:
            g=float(target['mean']);x=rec[q];z=rec['auc_label'] if q=='auc' else x
            ceiling=rec.get({'macro_f1':'max_macro','auc':'max_auc'}.get(q,''),1)
            score.update(splits=rec['splits'],observed=x,observed_sd=rec[q+'_sd'],delta=x-g,met=int(x>=g),
                         label_auc=z if q=='auc' else '',label_met=int(z>=g),ceiling=ceiling,status='measured')
        comparisons.append(score)
    assert len(comparisons)==252
    for t in ['5','6','7']:
        R=[r for r in comparisons if r['table']==t];A=[r for r in R if r['status']=='measured']
        print(f'Table {t} measured {len(A)} of {len(R)}, example {sum(r["met"] for r in A)}, label {sum(r["label_met"] for r in A)}')
    return table,comparisons

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--results',type=Path,default=ROOT/'results')
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--partial',action='store_true',help='For progress checks only')
    modes.add_argument('--matched',action='store_true',help='Require the complete run_public suite')
    a=p.parse_args()
    if a.raw:
        if not a.output: p.error('Provide --output to avoid overwriting saved results.')
        rows=[];extra=[]
        for key in schedule(a.matched):
            path=a.raw/('_'.join(map(str,key))+'.mat')
            if not path.exists() and a.partial:continue
            r,e=audit(path,key);rows.append(r);extra.extend(e)
        print(f'Checked {len(rows)} fits and {len(extra)} intervention rows')
    else:
        rows=read(a.results/'fits.csv');extra=read(a.results/'interventions.csv')
    table,comparisons=report(rows,extra,a.partial,a.matched)
    if a.output:
        a.output.mkdir(exist_ok=True,parents=True)
        for fn,items in [('fits',rows),('interventions',extra),('summary',table),('comparison',comparisons)]:
            write(a.output/(fn+'.csv'),items)
    else:
        for fn,items in [('summary',table),('comparison',comparisons)]:
            saved=read(a.results/(fn+'.csv')); assert len(items)==len(saved)
            for x,y in zip(saved,items):
                assert x.keys()==y.keys()
                for k,v in x.items():
                    if v!=str(y[k]):assert abs(float(v)-float(y[k]))<1e-12,(k,v,y[k])
        print('Public summary checks passed')
if __name__=='__main__':main()
