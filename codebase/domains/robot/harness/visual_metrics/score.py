"""Offline DINOv3 and Dynamic IoU using the local 4DCodeBench implementations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def aligned(reference, prediction):
    for key in ('steps', 'shape'):
        if not np.array_equal(reference[key], prediction[key]):
            raise ValueError(f'Unaligned {key}; comparisons require the same physical timeline and resolution')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--benchmark', type=Path, required=True)
    ap.add_argument('--checkpoints', type=Path, required=True)
    args=ap.parse_args()
    sys.path.insert(0,str(args.benchmark))
    from scorer.estimators.backbones import DINOV3
    from scorer.metrics.semantic import cosine
    from scorer.metrics.dynamic import overlap
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('DINOv3 scoring requires an allocated GPU')
    manifest=json.loads((args.out/'manifest.json').read_text())
    if not (args.out/'capture_complete.json').exists():
        raise RuntimeError('Capture did not complete')

    def embed(folder):
        with np.load(folder/'frames.npz') as data:
            frames=data['rgb']
            index=min(30,len(frames)-1)
            mask=np.unpackbits(data['mask'][index],axis=-1,count=frames.shape[2]).astype(bool)
        from PIL import Image
        preview=frames[index].copy()
        preview[mask]=(0.5*preview[mask]+0.5*np.array([255,30,30])).astype(np.uint8)
        Image.fromarray(preview).save(folder/'dynamic_mask_preview.png')
        parts=[]
        for start in range(0,len(frames),8):
            parts.append(DINOV3.embed(frames[start:start+8],root=str(args.checkpoints)).cpu().numpy())
        values=np.concatenate(parts)
        np.savez_compressed(folder/'dinov3.npz',embeddings=values)
        return values

    def iou(ref,pred):
        aligned(ref,pred)
        shape=tuple(int(v) for v in ref['shape'])
        width=shape[2]
        pairs=((np.unpackbits(a,axis=-1,count=width).astype(bool),
                np.unpackbits(b,axis=-1,count=width).astype(bool)) for a,b in zip(ref['mask'],pred['mask'],strict=True))
        return overlap({'dynamic_gt':{'ids':[1]}, 'dynamic_pred':{'ids':[1]}}, pairs, shape)

    rows=[]
    checks=[]
    for task in manifest['tasks']:
        reference_folder=args.out/'reference'/task
        ref_embed=embed(reference_folder)
        with np.load(reference_folder/'frames.npz') as archive:
            ref={k:archive[k] for k in ('mask','steps','shape')}
        self_dino=float(np.mean((1+cosine(ref_embed,ref_embed))/2))
        self_iou=iou(ref,ref)['dynamic_iou']
        if not np.isclose(self_dino,1,atol=1e-6) or not np.isclose(self_iou,1,atol=1e-6):
            raise RuntimeError(f'{task}: identical-reference validation failed')
        blank={**ref,'mask':np.zeros_like(ref['mask'])}
        blank_iou=iou(ref,blank)['dynamic_iou']
        if blank_iou >= 0.01:
            raise RuntimeError(f'{task}: foreground/empty-mask negative control failed')
        shifted={**ref,'steps':ref['steps']+1}
        try:
            aligned(ref,shifted)
        except ValueError:
            pass
        else:
            raise RuntimeError('Mismatched timestamps were not rejected')
        checks.append(dict(task=task,self_dinov3=self_dino,self_dynamic_iou=self_iou,
                           empty_prediction_iou=blank_iou,misaligned_timeline_rejected=True))
        for run in manifest['runs']:
            folder=args.out/run/task
            meta=json.loads((folder/'capture.json').read_text())
            if not meta.get('missing_delivery'):
                with np.load(folder/'frames.npz') as archive:
                    pred={k:archive[k] for k in ('mask','steps','shape')}
                aligned(ref,pred)
            invalid=bool(meta['result']['error'])
            if invalid:
                dino_value=iou_value=0.0
                band=None
            else:
                pred_embed=embed(folder)
                per_frame=np.clip((1+cosine(ref_embed,pred_embed))/2,0,1)
                dino_value=float(per_frame.mean())
                dynamic=iou(ref,pred)
                iou_value=dynamic['dynamic_iou']
                band=dynamic['dynamic_band_px']
                np.savez_compressed(folder/'metric_arrays.npz',dinov3_per_frame=per_frame,
                                    **dynamic['arrays']['dynamic'])
            result=dict(task=task,run=run,semantic_dinov3=dino_value,dynamic_iou=iou_value,
                        valid_execution=not invalid,task_success=meta['result']['success'],
                        frames=0 if meta.get('missing_delivery') else len(ref['steps']),dynamic_band_px=band,
                        protocol=manifest['protocol'])
            (folder/'visual_scores.json').write_text(json.dumps(result,indent=2)+'\n')
            rows.append(result)
            print(json.dumps(result),flush=True)
    summary=[]
    for run in manifest['runs']:
        subset=[r for r in rows if r['run']==run]
        summary.append(dict(run=run,tasks=len(subset),valid_executions=sum(r['valid_execution'] for r in subset),
            semantic_dinov3=float(np.mean([r['semantic_dinov3'] for r in subset])),
            dynamic_iou=float(np.mean([r['dynamic_iou'] for r in subset]))))
    provenance={str(path.relative_to(args.benchmark)):hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [args.benchmark/'scorer/metrics/dynamic.py',
                             args.benchmark/'scorer/metrics/semantic.py',
                             args.benchmark/'scorer/estimators/backbones.py',
                             args.benchmark/'config/scorer.py']}
    (args.out/'summary.json').write_text(json.dumps(dict(protocol=manifest['protocol'],
        metric_source_sha256=provenance,checkpoint='dinov3-vitl16-pretrain-lvd1689m',
        summary=summary,per_task=rows),indent=2)+'\n')
    (args.out/'validation.json').write_text(json.dumps(checks,indent=2)+'\n')
    with (args.out/'per_task.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    table=['| Round | DINOv3 ↑ | Dynamic IoU ↑ | Valid executions |', '|---|---:|---:|---:|']
    table += [f'| {r["run"]} | {r["semantic_dinov3"]:.4f} | {r["dynamic_iou"]:.4f} | {r["valid_executions"]}/{r["tasks"]} |' for r in summary]
    print('\n'.join(table),flush=True)
    (args.out/'table.csv').write_text('run,DINOv3,Dynamic IoU,valid_executions,tasks\n'+''.join(
        f'{r["run"]},{r["semantic_dinov3"]:.8f},{r["dynamic_iou"]:.8f},{r["valid_executions"]},{r["tasks"]}\n' for r in summary))


if __name__ == '__main__':
    main()
