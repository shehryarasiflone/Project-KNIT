import numpy as np, json
from common import *
syn = split('train_synt') + split('val_synt')
syn = [s for s in syn if os.path.exists(f'{D}/rendering/{s}.jpg')]
rtest = split('test_real'); rtrain = split('train_real') + split('val_real')
def stats(names):
    cells = np.zeros(17); imgs = np.zeros(17); co = np.zeros((17,17)); tot=0
    labs=[]
    for n in names:
        a = label(n); labs.append(a)
        c = np.bincount(a.ravel(), minlength=17); cells += c; tot += a.size
        p = c > 0; imgs += p; co += np.outer(p, p)
    return cells/tot, imgs/len(names), co, np.array(labs)
out={}
S = stats(syn); R = stats(rtest); RT = stats(rtrain)
print('n synthetic', len(syn), 'real train+val', len(rtrain), 'real test', len(rtest))
print(f"{'type':5s} {'syn %cells':>10s} {'syn %imgs':>10s} {'realtest %cells':>15s} {'realtest %imgs':>14s}")
for k in range(17):
    print(f"{N[k]:5s} {100*S[0][k]:10.2f} {100*S[1][k]:10.1f} {100*R[0][k]:15.2f} {100*R[1][k]:14.1f}")
# group-level
def crop_keep(labs, ids, c=10, margin=1):
    # fraction of 10x10 crops (stride 2) free of group cells incl. 1-cell margin
    keep=tot=0
    for a in labs:
        m = np.isin(a, ids)
        from scipy.ndimage import binary_dilation
        m = binary_dilation(m, np.ones((3,3))) if margin else m
        for y in range(0, 21-c, 2):
            for x in range(0, 21-c, 2):
                tot+=1; keep += not m[y:y+c, x:x+c].any()
    return keep/tot
print()
print(f"{'held-out group':26s} {'syn imgs containing':>20s} {'syn crops kept':>15s} {'real test imgs':>15s} {'real test cells':>16s}")
for g, ids in GROUPS.items():
    si = np.mean([np.isin(a, ids).any() for a in S[3]])
    ri = int(sum(np.isin(a, ids).any() for a in R[3])); rc = int(sum(np.isin(a, ids).sum() for a in R[3]))
    ck = crop_keep(S[3][::4], ids)
    print(f"{g:26s} {100*si:19.1f}% {100*ck:14.1f}% {ri:15d} {rc:16d}")
    out[g]=dict(syn_img_frac=si, crop_keep=ck, real_test_imgs=ri, real_test_cells=rc)
# co-occurrence between groups (synthetic, image level)
print('\nGroup co-occurrence in synthetic images (% of images with row group that also contain column group)')
gs=list(GROUPS)
print(' '*26 + ''.join(f'{g[:10]:>11s}' for g in gs))
for g in gs:
    has_g = np.array([np.isin(a, GROUPS[g]).any() for a in S[3]])
    row=[]
    for h in gs:
        has_h = np.array([np.isin(a, GROUPS[h]).any() for a in S[3]])
        row.append(100*(has_g & has_h).sum()/max(has_g.sum(),1))
    print(f'{g:26s}' + ''.join(f'{v:11.0f}' for v in row))
json.dump(out, open('check1.json','w'), indent=1)
