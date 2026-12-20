import numpy as np
import pytest
from industrial_monitoring.geometry_model import ReferenceDepthModel
from industrial_monitoring.inspection import inspect_pair


def test_geometry_fit_predict_and_pair(tmp_path):
    normals=[]
    for i in range(3):
        path=tmp_path/f'normal{i}.npy'; np.save(path,np.ones((8,8),dtype=np.float32)); normals.append(path)
    model=ReferenceDepthModel.fit(normals,'test-part',median_filter_size=1)
    saved=tmp_path/'model.npz'; model.save(saved); model=ReferenceDepthModel.load(saved)
    anomaly=np.ones((8,8),dtype=np.float32);anomaly[2:6,2:6]=1.5
    target=tmp_path/'target.npy';np.save(target,anomaly)
    score,amap=model.predict(target)
    assert score > 0 and amap[3,3] > 0
    result=inspect_pair('event-1',tmp_path/'rgb.png',target,lambda _: (2.,np.ones((8,8))),model,2.,score,tmp_path/'out')
    assert result['fused_score']==1.
    assert (tmp_path/'out/event-1/rgb_heatmap.png').is_file()
    with pytest.raises(ValueError,match='event_id'):
        inspect_pair('../bad',tmp_path/'rgb.png',target,lambda _: (2.,np.ones((8,8))),model,2.,score,tmp_path/'out')
