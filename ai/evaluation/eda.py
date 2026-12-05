from pathlib import Path
import yaml, csv, json
import numpy as np
from PIL import Image, ImageDraw
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2]
data=root/'data/raw'
cfg=yaml.safe_load((data/'data.yaml').read_text()); names=cfg['names']; sizes=[640,160,128,96]
rows=[]; image_counts={}; inst={n:0 for n in names}; img_cls={n:set() for n in names}; samples=[]
for split in ('train','valid','test'):
    idir=data/split/'images'; ldir=root/'data/processed/detection'/split/'labels'; images=sorted(p for p in idir.iterdir() if p.is_file())
    image_counts[split]=len(images)
    for im in images:
        with Image.open(im) as pic: W,H=pic.size
        lab=ldir/(im.stem+'.txt')
        if not lab.exists(): continue
        content=lab.read_text().splitlines()
        for line in content:
            a=line.split()
            if len(a)<5: continue
            c=int(float(a[0])); cx,cy,bw,bh=map(float,a[1:5])
            assert 0<=c<len(names) and 0<bw<=1 and 0<bh<=1, (im,line)
            inst[names[c]]+=1; img_cls[names[c]].add((split,im.name))
            # Detection conversion provides normalized YOLO cx cy w h derived from source polygons. Letterbox scaling uses min(S/W,S/H).
            for S in sizes:
                scale=min(S/W,S/H)
                wpx=bw*W*scale; hpx=bh*H*scale
                rows.append(dict(split=split,image=im.name,class_id=c,class_name=names[c],size=S,width_px=wpx,height_px=hpx,area_px2=wpx*hpx,max_side_px=max(wpx,hpx)))
                if len(samples)<9 and split=='train': samples.append((im,c,cx,cy,bw,bh))
# output rows csv
out=root/'experiments'; out.mkdir(exist_ok=True)
with (out/'eda_boxes.csv').open('w',newline='',encoding='utf8') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
stats={}
for S in sizes:
 rr=[r for r in rows if r['size']==S]; widths=np.array([r['width_px'] for r in rr]); heights=np.array([r['height_px'] for r in rr]); areas=np.array([r['area_px2'] for r in rr]); sides=np.maximum(widths,heights)
 stats[str(S)]={'instances':len(rr),'width_median_px':float(np.median(widths)),'height_median_px':float(np.median(heights)),'area_median_px2':float(np.median(areas)),'max_side_median_px':float(np.median(sides)),'max_side_p10_p90_px':[float(x) for x in np.percentile(sides,[10,90])],'under_8px_fraction':float(np.mean(sides<8)),'under_16px_fraction':float(np.mean(sides<16))}
counts={'images_by_split':image_counts,'instances_by_class':inst,'images_with_class':{n:len(v) for n,v in img_cls.items()},'total_instances':sum(inst.values()),'box_stats':stats,'source_coordinates':'normalized YOLO cx cy w h; dimensions scaled with square letterbox factor min(S/W,S/H)'}
(out/'eda_summary.json').write_text(json.dumps(counts,indent=2),encoding='utf8')
# plots
fig,axs=plt.subplots(2,2,figsize=(12,8))
for ax,S in zip(axs.flat,sizes):
 rr=[r for r in rows if r['size']==S]; ax.hist([r['max_side_px'] for r in rr],bins=40); ax.set(title=f'{S}px letterbox: max box side',xlabel='pixels',ylabel='instances')
fig.tight_layout(); fig.savefig(root/'experiments/figures/eda_box_sizes.png',dpi=150); plt.close(fig)
fig,ax=plt.subplots(figsize=(12,5)); ax.bar(names,[inst[n] for n in names]); ax.tick_params(axis='x',rotation=45); ax.set(ylabel='instances',title='Instances per class (all official splits)'); fig.tight_layout(); fig.savefig(root/'experiments/figures/eda_classes.png',dpi=150); plt.close(fig)
# annotated samples
thumbs=[]
for p,c,cx,cy,bw,bh in samples:
 im=Image.open(p).convert('RGB'); im.thumbnail((320,200)); W,H=Image.open(p).size; draw=ImageDraw.Draw(im); sx=im.width/W; sy=im.height/H; box=((cx-bw/2)*W*sx,(cy-bh/2)*H*sy,(cx+bw/2)*W*sx,(cy+bh/2)*H*sy); draw.rectangle(box,outline='red',width=2); draw.text((4,4),names[c],fill='yellow'); thumbs.append(im.copy())
canvas=Image.new('RGB',(960,600),'white')
for i,im in enumerate(thumbs): canvas.paste(im,((i%3)*320,(i//3)*200))
canvas.save(root/'experiments/figures/eda_samples.jpg',quality=90)
print(json.dumps(counts,indent=2))

