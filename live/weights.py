"""Fetch only pinned public image encoders, never any user data."""
from pathlib import Path
import json
import subprocess
import hashlib
import sys

root = Path(__file__).resolve().parent / 'weights'
models = {
    'clip': ('openai/clip-vit-base-patch32', '3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268', 'pytorch_model.bin'),
    'owl': ('google/owlvit-base-patch32', 'cbc355fb364588351c5d51c7f74465e8e7ec6f72', 'model.safetensors'),
}
files = ['config.json','preprocessor_config.json','merges.txt','vocab.json','special_tokens_map.json','tokenizer_config.json']
curl = ['curl','-fsSL','--retry','4','--connect-timeout','20','--speed-limit','300','--speed-time','45']
for name in sys.argv[1:] or models:
    repo, sha, weights = models[name]
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(subprocess.check_output(curl + [f'https://huggingface.co/api/models/{repo}/revision/{sha}?blobs=true']))
    assert manifest['sha'] == sha
    for file in files + [weights]:
        path = folder / file
        info = next(s for s in manifest['siblings'] if s['rfilename'] == file)
        def valid(p):
            if not p.is_file() or p.stat().st_size != info['size']:
                return False
            if 'lfs' in info:
                with p.open('rb') as source:
                    return hashlib.file_digest(source,'sha256').hexdigest() == info['lfs']['sha256']
            return True
        if valid(path):
            continue
        tmp = path.with_suffix(path.suffix+'.part')
        print('Fetching', name, file, flush=True)
        url = f'https://huggingface.co/{repo}/resolve/{sha}/{file}'
        if not valid(tmp):
            resume = tmp.exists() and tmp.stat().st_size < info['size']
            args = ['-C','-'] if resume else []
            result = subprocess.run(curl + args + ['-o',str(tmp),url])
            if resume and result.returncode == 33:
                subprocess.run(curl + ['-o',str(tmp),url],check=True)
            else:
                result.check_returncode()
        if not valid(tmp):
            raise ValueError('Incomplete file or digest mismatch: ' + file)
        tmp.replace(path)
    print(name, 'ready', flush=True)
