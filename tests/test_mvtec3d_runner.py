import json
import numpy as np
from PIL import Image
import tifffile
from scripts import evaluate_mvtec3d


def test_official_split_runner_with_software_fixture(tmp_path, monkeypatch):
    root=tmp_path/'dataset'; category='part'
    samples=[('train','good','a',1.0),('train','good','b',1.0),
             ('validation','good','c',1.0),('validation','good','d',1.0),
             ('test','good','e',1.0),('test','dent','f',1.5)]
    for split,kind,stem,z in samples:
        group=root/category/split/kind
        for sub in ('rgb','xyz'):
            (group/sub).mkdir(parents=True,exist_ok=True)
        Image.new('RGB',(8,8), color=(255,0,0) if kind=='dent' else (0,0,0)).save(group/'rgb'/f'{stem}.png')
        xyz=np.ones((8,8,3),dtype=np.float32); xyz[...,2]=z
        tifffile.imwrite(group/'xyz'/f'{stem}.tiff',xyz)
        if kind=='dent':
            (group/'gt').mkdir()
            Image.new('L',(8,8),255).save(group/'gt'/f'{stem}.png')
    class FakeRGB:
        def __init__(self,*args): pass
        def __call__(self,path):
            score=1.0 if path.parent.parent.name=='dent' else .1
            return score,np.full((4,4),score,dtype=np.float32)
    monkeypatch.setattr(evaluate_mvtec3d,'PatchCorePredictor',FakeRGB)
    config=tmp_path/'config.json';config.write_text('{}')
    checkpoint=tmp_path/'unused.pt';checkpoint.write_bytes(b'software fixture')
    report=evaluate_mvtec3d.run(root,category,checkpoint,config,tmp_path/'output',reference_count=2)
    assert report['metrics']['rgb']['auroc']==1.0
    assert len(report['checkpoint_sha256'])==64
    assert (tmp_path/'output/anomaly_maps/depth/part/test/dent/f.tiff').is_file()
