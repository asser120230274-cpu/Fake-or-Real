#@title 1 · Restore the exact Phase 1 inputs on local disk
from google.colab import drive
drive.mount('/content/drive')
import pandas as pd, numpy as np, json, hashlib, shutil, zipfile, io, os, sys
import scipy, sklearn, PIL
from pathlib import Path
from PIL import Image, ImageDraw
from scipy.fft import dctn
from tqdm.auto import tqdm
from huggingface_hub import hf_hub_download
base=Path('/content/drive/MyDrive/CSE429')
p=base/'phase1'
run=p/'train_0d1040db24b43592'
s=json.loads((run/'summary.json').read_text())
rev=s['dataset_revision']
assert rev=='f287cf3c3e92ca2e5451ce200bab8b6f5e0175b2'
vdir=p/s['validation_folder']
assert s['validation_folder']=='val_4764cb9369ab740f'
out=base/'phase2a'/run.name/'audit_v1'
work=Path('/content/cse429')
for d in (out,work): d.mkdir(parents=True,exist_ok=True)
def sha(b): return hashlib.sha256(b).hexdigest()
def write(path,data):
    tmp=path.with_suffix(path.suffix+'.partial')
    tmp.write_bytes(data)
    tmp.replace(path)
def csv(df,path): write(path,df.to_csv(index=False).encode())
def read_manifest(d,tag):
    raw=(d/'manifest.csv').read_bytes()
    assert d.name==tag+'_'+sha((rev+s['clip_revision']+'clip-L14-v1-224').encode()+raw)[:16]
    return pd.read_csv(io.BytesIO(raw),keep_default_na=False)
train=read_manifest(run,'train').assign(split='train')
val=read_manifest(vdir,'val')
df=pd.concat([train,val],ignore_index=True)
assert df.split.value_counts().to_dict()==dict(train=40000,selection=4000,calibration=4000)
assert df.pixel_hash.is_unique
df['id']=df.pixel_hash
train_name=f'progan40k_{rev[:10]}_42.zip'
def stage(src):
    dst=work/src.name
    if not dst.exists() or dst.stat().st_size!=src.stat().st_size:
        if shutil.disk_usage(work).free < src.stat().st_size+1_500_000_000: raise RuntimeError('Not enough local disk')
        print('Staging',src.name)
        tmp=dst.with_suffix('.copying')
        shutil.copyfile(src,tmp)
        assert tmp.stat().st_size==src.stat().st_size
        tmp.replace(dst)
    return dst
tz=stage(p/train_name)
# Retain one pinned validation archive for future sessions.
backup=p/('progan_val_'+rev[:10]+'.zip')
if not backup.exists():
    src=work/'progan_val.zip'
    if not src.exists():
        src=Path(hf_hub_download('sywang/CNNDetection','progan_val.zip',repo_type='dataset',revision=rev,local_dir=str(work)))
    with zipfile.ZipFile(src) as z: assert set(val.path)<=set(z.namelist())
    tmp=backup.with_suffix('.partial')
    shutil.copyfile(src,tmp)
    assert tmp.stat().st_size==src.stat().st_size
    tmp.replace(backup)
    vz=src
else: vz=stage(backup)
print('Inputs ready',len(df),'| Output',out)

train = train.assign(id=train["pixel_hash"])
val = val.assign(id=val["pixel_hash"])
#@title 2 · Decode RGB pixels, verify content and screen near duplicates
def signature(im):
    # 64-bit low-frequency perceptual hash, including the DC coefficient.
    gray=im.convert('L').resize((32,32),Image.Resampling.LANCZOS)
    coeff=dctn(np.asarray(gray,dtype=np.float64),type=2)[:8,:8]
    return np.packbits(coeff>np.median(coeff)).tobytes().hex()
def audit(path,rows,tag):
    pieces=[]
    with zipfile.ZipFile(path) as z:
        for start in range(0,len(rows),4000):
            g=rows.iloc[start:start+4000]
            f=out/f'{tag}_{start:05d}.csv'
            if not f.exists():
                records=[]
                for name,expected in tqdm(zip(g.path,g.id),total=len(g),desc=f'{tag} {start}'):
                    raw=z.read(name)
                    with Image.open(io.BytesIO(raw)) as src:
                        fmt=src.format
                        im=src.convert('RGB')
                    if sha(str(im.size).encode()+im.tobytes())!=expected:
                        raise ValueError('Pixel mismatch: '+name)
                    w,h=im.size
                    records.append((expected,sha(raw),fmt,w,h,w/h,len(raw),len(raw)/(w*h),signature(im)))
                csv(pd.DataFrame(records,columns=['id','file_hash','format','width','height','aspect','bytes','bytes_per_pixel','phash']),f)
            part=pd.read_csv(f,dtype={'phash':str,'id':str,'file_hash':str},keep_default_na=False)
            assert part.id.tolist()==g.id.tolist() and part.phash.str.fullmatch('[0-9a-f]{16}').all()
            pieces.append(part)
    return pd.concat(pieces,ignore_index=True)
meta=pd.concat([audit(tz,train,'train'),audit(vz,val,'validation')],ignore_index=True)
data=df.merge(meta,on='id',validate='one_to_one',sort=False)
assert len(data)==len(df) and data.file_hash.is_unique
data['source']='sywang/CNNDetection'
data['domain']='ProGAN'
data['revision']=rev
csv(data,out/'inventory.csv')
# Any pair at Hamming distance <=4 has at least one equal band out of five.
def screen(frame):
    codes=[int(x,16) for x in frame.phash]
    bands=[{} for _ in range(5)]
    pairs=[]
    for i,c in enumerate(tqdm(codes,desc='Near-match screening')):
        candidates=set()
        for table,shift,width in zip(bands,[0,13,26,39,52],[13,13,13,13,12]):
            bucket=table.setdefault((c>>shift)&((1<<width)-1),[])
            candidates.update(bucket)
            bucket.append(i)
        for j in sorted(candidates):
            dist=(c^codes[j]).bit_count()
            if dist<=4: pairs.append((j,i,dist))
    tab=pd.DataFrame(pairs,columns=['i','j','hamming'])
    for k in ['i','j']:
        for col in ['id','split','label','path']:
            tab[k+'_'+col]=frame[col].reindex(tab[k].to_numpy()).to_numpy()
    tab['cross_split']=tab.i_split!=tab.j_split
    tab['label_conflict_candidate']=tab.i_label!=tab.j_label
    return tab.sort_values(['cross_split','label_conflict_candidate','hamming'],ascending=[False,False,True],kind='stable')
pairs=screen(data)
csv(pairs,out/'near_candidates.csv')
print('Exact matches: 0 | Candidate pairs:',len(pairs),'| Across splits:',int(pairs.cross_split.sum()))

assert len(pairs)==25
