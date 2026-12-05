from pathlib import Path
from PIL import Image,ImageEnhance,ImageOps
from collections import Counter,defaultdict
import random,json,hashlib
ROOT=Path(__file__).resolve().parents[2]; D=ROOT/'data/balanced'; rng=random.Random(20261205)
classes=12; records=[]; counts=Counter(); icount=Counter(); byclass=defaultdict(list)
for lp in sorted((D/'labels/train').glob('*.txt')):
 rows=[]
 for line in lp.read_text().splitlines():
  a=line.split(); c=int(a[0]); vals=list(map(float,a[1:])); rows.append((c,*vals)); counts[c]+=1
 if rows:
  for c in set(r[0] for r in rows): icount[c]+=1; byclass[c].append((lp,rows))
before={'instances':dict(counts),'images':dict(icount)}
# Add at most one targeted horizontal flip per selected source image; prioritize rare-class coverage, preserve every original.
target=round(sum(counts.values())/classes); deficits={c:max(0,target-counts[c]) for c in range(classes)}
selected=set(); aug_counts=Counter(); provenance=[]
while max(deficits.values(),default=0)>0:
 c=max(deficits,key=lambda x:deficits[x])
 candidates=[x for x in byclass[c] if x[0].stem not in selected]
 if not candidates: break
 lp,rows=max(candidates,key=lambda x:(sum(deficits.get(r[0],0) for r in x[1]),x[0].name))
 selected.add(lp.stem); ip=D/'images/train'/(lp.stem+'.jpg')
 if not ip.exists(): continue
 im=Image.open(ip).convert('RGB'); out=ImageOps.mirror(im)
 # mild deterministic brightness only; geometry-preserving transform avoids synthetic box distortion.
 factor=rng.uniform(.92,1.08); out=ImageEnhance.Brightness(out).enhance(factor)
 stem='aug_hflip_'+lp.stem; out.save(D/'images/train'/(stem+'.jpg'),quality=95)
 transformed=[]
 for c0,cx,cy,w,h in rows:
  transformed.append(f'{c0} {1-cx:.10g} {cy:.10g} {w:.10g} {h:.10g}')
 (D/'labels/train'/(stem+'.txt')).write_text('\n'.join(transformed)+'\n',encoding='utf8')
 for c0,*_ in rows: aug_counts[c0]+=1; deficits[c0]=max(0,deficits[c0]-1)
 provenance.append({'source_image':ip.name,'augmented_image':stem+'.jpg','transform':'horizontal_flip','brightness_factor':round(factor,4),'source_label':lp.name})
# counts after
for lp in (D/'labels/train').glob('*.txt'):
 if lp.stem.startswith('aug_hflip_'): continue
# build after by reading labels
ac=Counter(); ai=Counter()
for lp in (D/'labels/train').glob('*.txt'):
 found=set()
 for line in lp.read_text().splitlines(): c=int(line.split()[0]); ac[c]+=1; found.add(c)
 for c in found: ai[c]+=1
(ROOT/'experiments').mkdir(exist_ok=True)
(ROOT/'experiments/train_balance_provenance.json').write_text(json.dumps({'seed':20261205,'method':'targeted horizontal flip + mild brightness; max one augmentation per source image','source_augmented':provenance,'before':before,'after':{'instances':dict(ac),'images':dict(ai)},'residual_instance_deficit_vs_mean':{c:max(0,target-ac[c]) for c in range(classes)}},indent=2),encoding='utf8')
print('augmented',len(provenance),'before',dict(counts),'after',dict(ac))
