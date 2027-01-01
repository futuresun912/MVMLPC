"""Combine protocols without picking a model based on test outcomes."""
from pathlib import Path
import argparse
import numpy as np
from audit import ROOT, BASE, write, read, report


def merge(path,out):
    main=[dict(protocol='primary',**r) for r in read(path/'comparison.csv')]
    alt=read(path/'alternate_comparison.csv')
    fits=read(path/'alternate_fits.csv')
    for protocol,size in [('balanced',255),('refit',165),('refit_balanced',165)]:
        data=[r for r in fits if r['protocol']==protocol]
        assert len(data)==size
        counts={(r['method'],r['dataset'],r['arm'],r['split']) for r in data}
        assert len(counts)==size
        _,comp=report(data,[],True)
        expected=[r for r in comp if protocol=='balanced' or r['table']!='7']
        actual=[r for r in alt if r['protocol']==protocol]
        assert len(actual)==len(expected)
        for got,want in zip(actual,expected):
            for k,v in want.items():
                if got[k]!=str(v):assert abs(float(got[k])-float(v))<1e-12
    external={(r['table'],r['dataset'],r['metric']):r for r in read(ROOT/'reference/other_best.csv')}
    table=[]
    for r in main+alt:
        b=external.get((r['table'],r['dataset'],r['metric']),{})
        valid=r['status']=='measured'
        if valid:assert int(r['splits'])==5
        above=int(float(r['observed'])>=float(b['external_mean'])) if valid and b else ''
        table.append(dict(**r,external_method=b.get('external_method',''),
                          external_mean=b.get('external_mean',''),met_external=above))
    assert len(table)==816
    write(out,table)
    print('PASS',len(table),'protocol-specific cells including missing targets')


def contrasts(path,out):
    rows=[]
    for tag,file,ds in [('primary','summary',['emotions','plant','scene','mirflickr','pascal07']),
                        ('long','long_summary',['emotions','plant','scene'])]:
        for model in ['MVMLPC','MLPC']:
            lookup={(r['dataset'],r['arm']):r for r in read(path/(file+'.csv')) if r['method']==model}
            names=ds if model=='MVMLPC' else ['birds','emotions','genbase','medical','rcv1s2','yeast']
            for ctrl in ['global','local','ridge','TR','CP','fixed','pooled','warm','noLocal','additive','p21','p12','p11']:
                used=[n for n in names if (n,ctrl) in lookup]
                if not used:continue
                diff=np.array([[float(lookup[n,'TT'][m])-float(lookup[n,ctrl][m]) for m in BASE] for n in used])
                rows.append(dict(protocol=tag,method=model,comparator=ctrl,datasets='|'.join(used),
                    wins=int((diff>1e-12).sum()),ties=int((np.abs(diff)<=1e-12).sum()),
                    losses=int((diff< -1e-12).sum()),mean_delta=diff.mean(),
                    **dict(zip(BASE,diff.mean(0)))))
    write(out,rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    merge(args.results,args.output/'metrics.csv')
    contrasts(args.results,args.output/'contrasts.csv')
