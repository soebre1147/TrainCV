"""Download pinned public encoder checkpoints. No remote Python code."""
from pathlib import Path
import hashlib, requests
D=Path(__file__).resolve().parents[1]/'cache'
D.mkdir(exist_ok=True)
WEIGHTS={
'dino':('vit_small_patch14_dinov2.lvd142m','4610ca143709d58a633b6397a74412c2c3842454','04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081'),
'convnext':('convnext_tiny.fb_in1k','b43a6303c9fcf176d2d707478a128c2c91e93528','08b9dc9c3a3a29421de7996761e176501896d1ae7fc3085cf56a643772329276'),
'vit':('vit_base_patch16_224.augreg_in21k_ft_in1k','2ec9fb3d7bb664aac471ac44582c94d18de33780','c401d219603ac3e20b6373c7b198c78d3a733f80b755d148bda3bc320ae69800')}
def get(k):
    name,rev,sha=WEIGHTS[k]
    path=D/(k+'.safetensors')
    if not path.exists():
        p=path.with_suffix('.part')
        with requests.get(f'https://huggingface.co/timm/{name}/resolve/{rev}/model.safetensors',stream=True,timeout=(12,60)) as req:
            if not req.ok: raise RuntimeError(f'{k} HTTP {req.status_code}')
            with p.open('wb') as f:
                for chunk in req.iter_content(2**20):f.write(chunk)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
        p.replace(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    return path
if __name__=='__main__':
    for k in WEIGHTS:print(get(k),flush=True)
