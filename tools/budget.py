"""Audit the six long-budget TT experiments, independently of the primary table."""
import argparse
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from audit import ROOT, audit, write, means

def check(base, longer, out):
    out.mkdir(parents=True,exist_ok=True)
    rows=[]; curves=[]
    for method,names in [('MLPC',['birds','emotions','genbase']),('MVMLPC',['emotions','plant','scene'])]:
        for dataset in names:
            for k in range(1,6):
                for a in ['TT','global','local','ridge']:
                    key=(method,dataset,k,a)
                    name='_'.join(map(str,key))+'.mat'
                    record,_=audit(longer/name,key)
                    d=loadmat(longer/name,simplify_cells=True,variable_names=['h','opt'])
                    obj=d['h']['objective']
                    assert d['opt']['maxIter']==1000 and d['opt']['tol']==1e-4
                    assert record['tol_met'] or record['iterations']==1000
                    if (base/name).exists():
                        short=loadmat(base/name,simplify_cells=True,variable_names=['h'])['h']['objective']
                        np.testing.assert_allclose(obj[:len(short)],short,rtol=1e-10,atol=1e-10)
                    rows.append(dict(**record,relative_change=d['h']['relativeChange']))
                    for i,val in enumerate(obj):
                        curves.append(dict(method=method,dataset=dataset,split=k,arm=a,iteration=i,objective=val))
    assert len(rows)==120
    write(out/'long_fits.csv',rows)
    write(out/'long_summary.csv',means(rows,False)[0])
    write(out/'long_curves.csv',curves)
    print('PASS',len(rows),'long runs.',sum(r['tol_met'] for r in rows),'reached tolerance')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=ROOT/'rerun')
    p.add_argument('--long',type=Path,default=ROOT/'long')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    check(args.raw,args.long,args.output)
