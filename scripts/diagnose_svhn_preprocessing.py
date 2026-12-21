"""Compare checkpoint zero-shot SVHN accuracy under standard and custom-96 evaluation."""
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from merge_and_rebase.data.templates import get_templates
from merge_and_rebase.data.vision_loaders import build_vision_loaders,load_hf_splits
from merge_and_rebase.eval.datasets.vision8_14_20 import SUITES
from merge_and_rebase.models.openclip_classifier import OpenClipBuildConfig,OpenClipClassifier


def main():
    root=Path(os.environ['OUTPUT_ROOT'])
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU available for diagnostic')
    cfg=OpenClipBuildConfig(model_name='ViT-B-16',pretrained='datacomp_xl_s13b_b90k',device='cuda',dtype='fp32')
    clf=OpenClipClassifier.build(cfg).eval()
    path,config,split_map=SUITES['vision8'].resolver('SVHN')
    hf=load_hf_splits(path,config=config,requested_splits=tuple(dict.fromkeys(split_map.values())))
    expected=json.loads(Path('/work/intesasanpaolo_phd/merge-and-rebase/checkpoints/ViT-B-16/datacomp_xl_s13b_b90k/SVHN/full__linearized_ntk.json').read_text())['zero_shot_metrics']
    result=dict(expected=expected,node=os.environ.get('SLURMD_NODENAME'),candidates={})
    os.environ['MR_SVHN_TARGET_SIZE']='96'
    os.environ['MR_SVHN_AUGMENTATION']='none'
    for custom in (False,True):
        loaders=build_vision_loaders(hf_ds=hf,hf_path=path,preprocess=clf.preprocess,ft_epochs=1,
            split_map=split_map,batch_size=64,num_workers=2,val_fraction=.1,seed=42,svhn_custom_preprocess=custom)
        clf.build_zeroshot_text_features(list(loaders.classnames),replace(cfg,prompt_templates=get_templates('SVHN')))
        metrics={}
        with torch.no_grad():
            for name,loader in [('val',loaders.val),('test',loaders.test)]:
                correct=total=0
                for images,labels in loader:
                    prediction=clf(images.cuda()).argmax(1).cpu()
                    correct+=int(prediction.eq(labels).sum());total+=len(labels)
                metrics[name]=dict(correct=correct,n=total,accuracy=correct/total)
        result['candidates']['custom_96' if custom else 'standard']=metrics
        print(json.dumps(result),flush=True)
        target=root/'supervision/svhn_preprocessing_diagnostic.json'
        tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(target)

if __name__=='__main__':main()
