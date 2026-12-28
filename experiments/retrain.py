"""Re-train both classifier families in a local scratch tree. The lock stays intact."""
import argparse, hashlib, subprocess, sys, shutil, tempfile
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
digest='f459402d8a2ea9f6ea49653c7a14467c11bd1bd85c6d56278c22a15a9f44b4fe'
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('features',nargs='?',type=Path,default=root/'release/TrainCV_features.npz')
    args=parser.parse_args()
    if not args.features.exists():parser.error('Download TrainCV_features.npz from the v1.0.0 release.')
    if hashlib.sha256(args.features.read_bytes()).hexdigest()!=digest:
        raise ValueError('This archive does not match the published split')
    cache=root/'cache';cache.mkdir(exist_ok=True)
    dst=Path(tempfile.mkdtemp(prefix='fit-',dir=cache))
    focus=dst/'outputs/TrainCV_Focus'
    for name in ['outputs/TrainCV_Focus/assets','outputs/TrainCV_Focus/results','outputs/TrainCV_7000',
                 'work/focus','variant/cache','variant/results','variant/app/assets','variant/experiments']:
        (dst/name).mkdir(parents=True,exist_ok=True)
    for folder,files in [('TrainCV_Focus',['train_focus.py','features.py']),
                         ('TrainCV_7000',['networks.py','prepare.py','verify_dataset.py','clean.json'])]:
        for f in files:
            shutil.copyfile(root/'research'/folder/f,dst/'outputs'/folder/f)
    alt=dst/'variant/experiments/learn.py'
    shutil.copyfile(root/'experiments/learn.py',alt)
    with np.load(args.features,allow_pickle=False) as data:
        for k in ['train_eff','val_eff','train_dino','val_dino']:
            np.save(dst/('work/focus' if k.endswith('eff') else 'variant/cache')/(k+'.npy'),data[k])
    for script in [focus/'train_focus.py',alt]:
        subprocess.run([sys.executable,'-X','utf8',str(script)],check=True)
    for label,produced in [('heads.npz',focus/'assets'),('dino_heads.npz',dst/'variant/app/assets')]:
        with np.load(root/'app/assets'/label) as ref,np.load(produced/label) as got:
            errors=[float(np.max(np.abs(got[k]-ref[k]))) for k in ref.files]
            print(label,'max absolute difference',max(errors))
    print('Output:',dst)
if __name__=='__main__':main()
