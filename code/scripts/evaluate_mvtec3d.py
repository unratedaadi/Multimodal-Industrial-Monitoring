"""Evaluate RGB, geometry, late fusion and early fusion on the official test split.

Uses normal validation images for all calibration. Saves float TIFF anomaly maps
in MVTec's official evaluator layout. This script does not train the RGB model.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import tifffile
from industrial_monitoring.mvtec3d import scan_category
from industrial_monitoring.geometry_model import fit_xyz_reference, predict_xyz
from industrial_monitoring.rgb import PatchCorePredictor
from industrial_monitoring.fusion import late_fusion
from industrial_monitoring.evaluation import classification_metrics
from industrial_monitoring.early_anomaly import NormalEarlyFusion


def resize_map(values: np.ndarray, shape: tuple[int,int]) -> np.ndarray:
    if values.shape == shape: return values.astype(np.float32)
    image = Image.fromarray(np.asarray(values,dtype=np.float32), mode='F')
    return np.asarray(image.resize((shape[1],shape[0]),Image.Resampling.BILINEAR),dtype=np.float32)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def run(root: Path, category: str, checkpoint: Path, config: Path, output: Path,
        *, device: str='cpu', reference_count: int=32) -> dict:
    rows=scan_category(root,category)
    train=[row for row in rows if row.split=='train']
    validation=[row for row in rows if row.split=='validation']
    test=[row for row in rows if row.split=='test']
    if not train or not validation or not test: raise ValueError('official train, validation and test splits required')
    rgb=PatchCorePredictor(checkpoint,json.loads(config.read_text()),device)
    geometry=fit_xyz_reference([row.xyz_path for row in train],category,max_samples=reference_count)
    early=NormalEarlyFusion().fit([(row.rgb_path,row.xyz_path) for row in train])
    output.mkdir(parents=True,exist_ok=True)
    geometry.save(output/'geometry_reference.npz')
    def predict_row(row):
        rgb_score,rgb_map=rgb(row.rgb_path)
        depth_score,depth_map=predict_xyz(geometry,row.xyz_path)
        early_score,early_map=early.predict(row.rgb_path,row.xyz_path)
        rgb_map=resize_map(rgb_map,depth_map.shape)
        early_map=resize_map(early_map,depth_map.shape)
        return row,float(rgb_score),float(depth_score),float(early_score),rgb_map,depth_map,early_map
    normals=[predict_row(row) for row in validation]
    image_scales=(float(np.quantile([entry[1] for entry in normals],.99)),
                  float(np.quantile([entry[2] for entry in normals],.99)),
                  float(np.quantile([entry[3] for entry in normals],.99)))
    map_scales=(float(np.quantile(np.concatenate([entry[4].ravel() for entry in normals]),.99)),
                float(np.quantile(np.concatenate([entry[5].ravel() for entry in normals]),.99)),
                float(np.quantile(np.concatenate([entry[6].ravel() for entry in normals]),.99)))
    if any(not np.isfinite(scale) or scale<0 for scale in image_scales+map_scales):
        raise ValueError('invalid validation calibration scale')
    image_scales=tuple(max(scale,1e-8) for scale in image_scales)
    map_scales=tuple(max(scale,1e-8) for scale in map_scales)
    def predictions():
        yield from normals
        normals.clear()
        for row in test:
            yield predict_row(row)
    records=[]
    for row,rgb_score,depth_score,early_score,rgb_map,depth_map,early_map in predictions():
        fused_score=late_fusion(rgb_score,depth_score,*image_scales[:2])
        fused_map=.5*rgb_map/map_scales[0]+.5*depth_map/map_scales[1]
        records.append({'split':row.split,'defect_type':row.defect_type,'sample_id':row.sample_id,
                        'label':int(row.defect_type!='good'),'rgb':rgb_score/image_scales[0],
                        'depth':depth_score/image_scales[1],'late_fusion':fused_score,
                        'early_fusion':early_score/image_scales[2]})
        if row.split=='test':
            for method,values in [('rgb',rgb_map),('depth',depth_map),('late_fusion',fused_map),('early_fusion',early_map)]:
                target=output/'anomaly_maps'/method/category/'test'/row.defect_type/f'{row.sample_id}.tiff'
                target.parent.mkdir(parents=True,exist_ok=True)
                tifffile.imwrite(target,np.asarray(values,dtype=np.float32))
    validation_rows=[record for record in records if record['split']=='validation']
    test_rows=[record for record in records if record['split']=='test']
    metrics={}
    for method in ('rgb','depth','late_fusion','early_fusion'):
        threshold=float(np.quantile([record[method] for record in validation_rows],.99))
        if threshold == 0: threshold=float(np.nextafter(0,1))
        metrics[method]=classification_metrics([record['label'] for record in test_rows],
                                               [record[method] for record in test_rows],threshold)
    report={'dataset':'MVTec 3D-AD','category':category,'split':'official train/validation/test',
            'sample_counts':{'train':len(train),'validation':len(validation),'test':len(test)},
            'checkpoint_sha256':file_sha256(checkpoint),'config_sha256':file_sha256(config),
            'reference_train_samples':min(reference_count,len(train)),'calibration_image_scales':image_scales,
            'calibration_map_scales':map_scales,'metrics':metrics,
            'note':'Image metrics only; run MVTec official evaluator on saved anomaly_maps for localization.'}
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (output/'scores.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in records))
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset_root',type=Path);parser.add_argument('category')
    parser.add_argument('checkpoint',type=Path);parser.add_argument('config',type=Path)
    parser.add_argument('output',type=Path);parser.add_argument('--device',choices=['cpu','mps'],default='cpu')
    args=parser.parse_args(); print(json.dumps(run(args.dataset_root,args.category,args.checkpoint,args.config,args.output,device=args.device),indent=2))
