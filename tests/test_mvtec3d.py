import numpy as np
from PIL import Image
import pytest
import tifffile
from industrial_monitoring.mvtec3d import scan_category, xyz_to_depth


def test_mvtec3d_pair_validation(tmp_path):
    for split, kind in [('train','good'),('validation','good'),('test','good'),('test','dent')]:
        folder = tmp_path/'part'/split/kind
        for leaf in ['rgb','xyz'] + (['gt'] if kind == 'dent' else []):
            (folder/leaf).mkdir(parents=True)
        Image.new('RGB',(4,4)).save(folder/'rgb'/'000.png')
        xyz = np.ones((4,4,3), dtype=np.float32)
        tifffile.imwrite(folder/'xyz'/'000.tiff', xyz)
        if kind == 'dent': Image.new('L',(4,4),255).save(folder/'gt'/'000.png')
    rows = scan_category(tmp_path,'part')
    assert len(rows) == 4
    assert xyz_to_depth(rows[0].xyz_path).shape == (4,4)
    (tmp_path/'part/test/dent/gt/000.png').unlink()
    with pytest.raises(ValueError, match='mask'):
        scan_category(tmp_path,'part')
