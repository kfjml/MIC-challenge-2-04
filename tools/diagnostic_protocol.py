"""Reconstructed fixed diagnostic sequence for MIC 2.04. Only public twin calls."""
from pathlib import Path
from time import monotonic
import argparse
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'runs/diagnostic'
SEEDS = tuple(range(801, 829))
BUDGETS = (32, 40, 64)
LENSES = ('c1_lens','c2_lens','c3_lens','mini_condenser','objective_lens',
          'diffraction_lens','intermediate_lens','projector_lens_1','projector_lens_2')
C1,C2,C3,MINI,OBJ,DL,IL,P1,P2 = LENSES
GUN,BU,BL,IU,ILOW = ('gun_deflector','beam_deflector_upper','beam_deflector_lower',
                      'image_deflector_upper','image_deflector_lower')
ISOLATED = [
    (MINI, .70, 1.45, 1.90, BU, 7., 7.5),
    (OBJ, .45, .85, 1.30, BU, .9, 1.8),
    (DL, .35, .80, 1.35, BL, 4.8, 6.8),
    (IL, .35, .80, 1.35, BU, 4.8, 6.8),
    (P1, .35, .85, 1.35, IU, 4.8, 6.8),
    (P2, .40, .90, 1.45, ILOW, 5.2, 7.2),
]
BRAGG = [
    {DL:.45, IL:.70}, {DL:.60, IL:1.15}, {DL:.45, P1:.75}, {DL:.60, P1:1.20},
    {DL:.45, P2:.85}, {DL:.60, P2:1.30}, {IL:.50, P1:.75}, {IL:.70, P2:1.00},
    {P1:.50, P2:.90}, {P1:.65, P2:1.25}, {OBJ:.85, DL:.55}, {OBJ:1.15, DL:.80},
    {OBJ:.95, IL:1.10}, {C3:.85, MINI:1.10, OBJ:.95, DL:.60},
]


def plan():
    by_id = {}
    def add(label, group, lens, deflector=None, down=()):
        lens = {**dict.fromkeys(LENSES,0.), **lens}
        specimen = group=='bragg'
        by_id[label] = dict(label=label, group=group, lens=lens, deflector=deflector or {},
                            down=sorted(down), specimen=specimen, ht_offset_V=0.,
                            exposure_s=.0002 if specimen else .0001, binning=4)
    # The amplitudes and ordering of these first two groups were not archived.
    add('u0','sweep',{})
    for k,(lens,mid,high) in enumerate([(C1,.80,1.50),(C2,1.,1.65),(C3,.85,1.45)]):
        for j,(value,down) in enumerate([(mid,()),(high,()),(mid,(lens,))]):
            add(f'u{1+k*3+j}','sweep',{lens:value},down=down)
    for k,(c1,c2,amp) in enumerate([(0.,0.,3.0),(0.,1.,2.5),(1.,0.,2.5),(1.,1.,2.)]):
        for j,xy in enumerate([(amp,0.),(0.,amp)]):
            add(f'g{2*k+j}','gun',{C1:c1,C2:c2},{GUN:xy})
    base={C1:1.,C2:1.}
    for k,(lens,lo,mid,hi,coil,x,y) in enumerate(ISOLATED):
        for label,v,kick,down in [('l',lo,{},()),('u',mid,{coil:(x,0.)},()),
                                 ('h',hi,{coil:(0.,y)},()),('d',mid,{coil:(x,0.)},(lens,))]:
            lens_cmd={**base,lens:v}
            if lens==MINI:
                lens_cmd[DL]=.55
            add(f'i{k}{label}','isolated',lens_cmd,kick,down)
    for i,cmd in enumerate(BRAGG):
        add(f'b{i}','bragg',{**base,**cmd})
    for i,coil in enumerate([BU,BL,IU,ILOW]):
        for j,kick in enumerate([(6.5,0.), (0.,6.5)]):
            add(f'd{2*i+j}','coupled',{**base,DL:.55},{coil:kick})
    # Explicit approach ramps make the direction independent of the preceding image.
    first='u1 u3 g0 b0 i0u i0d d0 b2 u4 u6 g3 i1u i1d b4 d2 b6 u7 g4 i2u i2d b8 d4 i3u i3d b10 g7 i4u i4d b13 d6 i5u i5d'
    second='u9 u0 g1 b7 i0l i1l i2l d1'
    last='u2 u5 u8 g2 g5 g6 i3l i4l i5l i0h i1h i2h i3h i4h i5h b1 b3 b5 b9 b11 b12 d3 d5 d7'
    ordered=(first+' '+second+' '+last).split()
    if len(ordered)!=64 or set(ordered)!=set(by_id) or len(by_id)!=64:
        raise ValueError('Expected every command once')
    return [by_id[key] for key in ordered]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_sha(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def sequence(count):
    """Return only the commands available at a specified acquisition budget."""
    if count not in BUDGETS:
        raise ValueError(f'Choose a frame count in {BUDGETS}')
    return plan()[:count]


def capture(seed, dest=OUT, count=64):
    if seed not in SEEDS:
        raise ValueError('Development only')
    commands=sequence(count)
    from pipeline.v2 import level3 as l3
    folder=dest/'capture'/str(seed)
    folder.mkdir(exist_ok=False, parents=True)
    t=monotonic()
    col=l3.ColumnOracle('L3',seed)
    assert col.state()['acquisitions']==0
    events=[]
    for i,c in enumerate(commands):
        st=l3.set_optics_l3(col,c['lens'],c['deflector'],c['down'])
        col.set_specimen(c['specimen'])
        state=col.state()
        dirs=[-1 if n in c['down'] or not c['lens'][n] else 1 for n in LENSES]
        assert state['lens']==c['lens'] and st['down']==c['down'] and state['ht_offset_V']==0
        assert state['specimen_in']==c['specimen']
        assert all(list(c['deflector'].get(k,(0.,0.)))==list(v) for k,v in state['deflector'].items())
        # Public commands determine directions. This assertion checks simulator
        # bookkeeping only and never feeds the fit or network.
        assert [col.lens_dir[n] for n in LENSES]==dirs
        start=monotonic()
        snap=col.acquire(exposure_s=c['exposure_s'],binning=c['binning'])
        elapsed=monotonic()-start
        image=snap.pop('image')
        assert image.shape==(1024,1024) and col.state()['acquisitions']==i+1
        path=folder/f'{i:02}.npz'
        np.savez_compressed(path,image=image)
        events.append(dict(command=c,directions=dirs,metadata=snap,seconds=elapsed,
                           file=path.name,image_sha256=array_sha(image),file_sha256=digest(path)))
        if (i+1)%8==0:
            print(f'Capture {seed} {i+1}/{count} {monotonic()-t:.1f}s',flush=True)
    data=dict(level='L3',seed=seed,wall_s=monotonic()-t,frames=events)
    (folder/'manifest.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    return digest(folder/'manifest.json')


def frames(seed, dest=OUT):
    folder=dest/'capture'/str(seed)
    manifest=json.loads((folder/'manifest.json').read_text())
    assert manifest['seed']==seed and manifest['level']=='L3'
    expected=sequence(len(manifest['frames']))
    if [r['command'] for r in manifest['frames']]!=json.loads(json.dumps(expected)):
        raise ValueError('Public measurements do not follow the prescribed commands')
    for i,r in enumerate(manifest['frames']):
        path=folder/f'{i:02}.npz'
        if r['file']!=path.name or r['file_sha256']!=digest(path):
            raise ValueError('Unexpected public frame file')
        with np.load(path,allow_pickle=False) as arrays:
            img=arrays['image']
        if array_sha(img)!=r['image_sha256']:
            raise ValueError('Unexpected pixel array')
        yield r,img


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('seed',type=int,choices=SEEDS)
    args=p.parse_args()
    print(capture(args.seed))
