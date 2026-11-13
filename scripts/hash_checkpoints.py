#!/usr/bin/env python3
"""Write checkpoints/MANIFEST.json: file size, SHA-256 and the training settings of every checkpoint.

Run after adding or replacing checkpoints:  python scripts/hash_checkpoints.py
Check a download against the manifest:      python scripts/hash_checkpoints.py --verify
"""
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CK = os.path.join(ROOT, 'checkpoints')
MAN = os.path.join(CK, 'MANIFEST.json')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


files = sorted(f for f in os.listdir(CK) if f.endswith('.pt'))
if '--verify' in sys.argv:
    man = json.load(open(MAN))
    ok = True
    for f, info in man.items():
        p = os.path.join(CK, f)
        if not os.path.exists(p):
            print('MISSING', f); ok = False
        elif sha256(p) != info['sha256']:
            print('CHANGED', f); ok = False
        else:
            print('ok     ', f)
    sys.exit(0 if ok else 1)

man = {}
for f in files:
    p = os.path.join(CK, f)
    meta = os.path.join(CK, f + '.meta.json')
    man[f] = dict(bytes=os.path.getsize(p), sha256=sha256(p),
                  trained_with=json.loads(json.load(open(meta))['sig']) if os.path.exists(meta) else None)
json.dump(man, open(MAN, 'w'), indent=1)
print(f'wrote {MAN} with {len(man)} checkpoints')
