"""Check the paired TT resource study and two independent fold rotations."""
from itertools import product

import numpy as np

from press_report import BASE, FORMATS, RESULTS, SPLITS, TASKS, describe, key_by, read


def training():
    pairs = key_by(read(RESULTS/'budget_cpu.csv'), ('dataset','split','arm'))
    prev = key_by([r for r in read(RESULTS/'shrink_direct.csv')
                   if r['format']=='TT' and r['protocol']=='press'], ('dataset','split'))
    comparison = key_by([r for r in read(RESULTS/'budget_comparison.csv')
                         if r['format']=='TT' and r['protocol']=='press'], ('dataset','metric'))
    assert len(pairs)==50 and len(prev)==25 and len(comparison)==20
    timing = []
    metrics = []
    for i, name in enumerate(TASKS):
        image = name in ('pascal07','mirflickr')
        for split in SPLITS:
            key = (name,str(split))
            a,b = [pairs[key+(arm,)] for arm in ('v6','compact')]
            assert int(b['first']) == (i+1+split)%2 == 1-int(a['first'])
            assert int(b['landmarks']) < int(a['landmarks'])
            assert int(b['landmarks']) == dict(emotions=512,plant=768,scene=512,
                                                pascal07=288,mirflickr=288)[name]
            assert int(a['rank']) == (12 if image else int(b['rank']))
            if image:
                assert int(b['rank'])==10
            for r in (a,b):
                assert 0 <= float(r['score_diff']) < 1e-9 and int(r['flips'])==0
                assert 0 <= float(r['gain']) <= 16
                assert 0 <= float(r['final']) <= float(r['initial'])
                assert all(0 <= float(r[q]) <= 1 for q in BASE)
            for q in tuple(BASE)+('initial','final','gain'):
                np.testing.assert_allclose(float(a[q]),float(prev[key][q]),rtol=1e-10,atol=1e-11)
            ts = np.array([[float(r[q]) for q in ('cpu_s','design_s','solver_s',
                                                   'validation_s','freeze_s','bytes')]
                           for r in (a,b)])
            assert np.isfinite(ts).all() and ts.min()>0
            np.testing.assert_allclose(ts[:,0], ts[:,1:5].sum(axis=1),atol=1e-9,rtol=0)
            timing.append(ts)
            metrics.append([[float(r[q]) for q in BASE] for r in (a,b)])
    times = np.asarray(timing)
    values = np.array(metrics).reshape(len(TASKS),len(SPLITS),2,len(BASE)).mean(1)
    paper = np.array([[float(comparison[n,q]['paper']) for q in BASE] for n in TASKS])
    full = np.array([[float(comparison[n,q]['observed']) for q in BASE] for n in TASKS])
    print('TT compact targets met',np.sum(values[:,1]>=paper),'of',paper.size,
          'worst margin',(values[:,1]-paper).min())
    for ref, label in [(values[:,0],'V6'), (full,'V7 full')]:
        print('TT compact vs',label,describe((values[:,1]-ref).ravel()))
    print('Metrics by task', BASE)
    for name, v, t in zip(TASKS,values,paper):
        print(name, v[1], 'met',sum(v[1]>=t),'delta vs V6',v[1]-v[0])
    print('Mean V6 vs compact',values.mean(axis=0))
    for i, name in enumerate(list(TASKS)+['all']):
        block = times if name=='all' else times[i*5:i*5+5]
        a,b = block[:,:,0].T
        print(name,'CPU seconds',a.sum(),b.sum(),'ratio',a.sum()/b.sum(),
              'faster',sum(a>b),'median',np.median(a/b),
              'median byte reduction',np.median(1-block[:,1,-1]/block[:,0,-1]))
    print('Total CPU, design, solver, calibration, freeze',times.sum(axis=0)[:,:5])
    print('Largest score error',max(float(r['score_diff']) for r in pairs.values()))


def folds():
    rows = read(RESULTS/'budget_folds.csv')
    index = key_by(rows,('dataset','seed','fold','format'))
    sizes = dict(emotions=593, plant=978, scene=2407)
    seeds = (912501,912502)
    assert len(index)==90
    delta = []
    for n,seed,fmt in product(sizes,seeds,FORMATS):
        counts = np.zeros(3, dtype=int)
        for k in SPLITS:
            r = index[n,str(seed),str(k),fmt]
            ns = [int(r['n_'+key]) for key in ('train','validation','test')]
            assert sum(ns)==sizes[n] and min(ns)>0
            counts += ns
            assert 0 <= float(r['gain']) <= 16
            assert 0 < int(r['sparse_nnz']) <= int(r['nnz']) <= int(r['parameters'])
            assert float(r['drift'])==int(r['flips'])==0
            assert 0 <= float(r['sparse_objective']) <= float(r['objective'])
            x = np.array([[float(r[a+'_'+q]) for q in BASE] for a in ('v7','v6','v5','off')])
            assert np.isfinite(x).all() and x.min()>=0 and x.max()<=1
            assert x[0,1]==x[1,1]==x[2,1]
            delta.append(x[0]-x[1:])
        np.testing.assert_array_equal(counts,np.array([3,1,1])*sizes[n])
    x = np.array(delta).reshape(3,2,3,5,3,4).mean(axis=(1,3))
    for j,arm in enumerate(('v6','v5','off')):
        d = x[:,:,j,:]
        print('V7 vs',arm,describe(d.ravel()),'per task',d.mean((1,2)),'per metric',d.mean((0,1)))
    for fmt in FORMATS:
        g = [r for r in rows if r['format']==fmt]
        size = sum(int(r['parameters']) for r in g)
        change = [float(r['objective'])-float(r['sparse_objective']) for r in g]
        print(fmt,'sparsity',*[1-sum(int(r[q]) for r in g)/size for q in ('nnz','sparse_nnz')],
              'lower objective',sum(z>0 for z in change),'of',len(g))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    training()
    folds()
    print('PASS 25 TT pairs and 90 new fold fits')
