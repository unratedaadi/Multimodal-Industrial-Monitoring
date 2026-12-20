import numpy as np
from PIL import Image
import tifffile
from industrial_monitoring.early_anomaly import NormalEarlyFusion


def test_normal_only_early_fusion_software_fixture(tmp_path):
    pairs=[]
    for i in range(3):
        rgb=tmp_path/f'{i}.png'; xyz=tmp_path/f'{i}.tiff'
        Image.new('RGB',(16,16),(i,i,i)).save(rgb)
        tifffile.imwrite(xyz,np.ones((16,16,3),dtype=np.float32))
        pairs.append((rgb,xyz))
    model=NormalEarlyFusion(grid_size=8).fit(pairs,max_patches=256)
    score,amap=model.predict(*pairs[0])
    assert np.isfinite(score) and amap.shape==(8,8)
