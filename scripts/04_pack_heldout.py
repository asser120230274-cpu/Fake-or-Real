#@title 1 · Resume the verified project and record the visual review
from google.colab import drive
drive.mount('/content/drive')
import io,json,zipfile,hashlib,shutil,sys,subprocess,random
from pathlib import Path
from collections import defaultdict
import pandas as pd, numpy as np
from PIL import Image
from scipy.fft import dctn
from tqdm.auto import tqdm
from huggingface_hub import hf_hub_download
root=Path('/content/drive/MyDrive/CSE429')
run=root/'phase1/train_0d1040db24b43592'
audit=root/'phase2a'/run.name/'audit_v1'
dest=root/'master'/run.name/'v1'
local=Path('/content/beyond_progan')
for d in (dest,local): d.mkdir(exist_ok=True,parents=True)
def sha(x): return hashlib.sha256(x).hexdigest()
def dump(p,b):
    temp=p.with_suffix(p.suffix+'.partial')
    temp.write_bytes(b)
    temp.replace(p)
def save(p,df): dump(p,df.to_csv(index=False).encode())
def read(p): return pd.read_csv(p,keep_default_na=False,dtype={'phash':str})
s=json.loads((run/'summary.json').read_text())
rev=s['dataset_revision']
assert rev=='f287cf3c3e92ca2e5451ce200bab8b6f5e0175b2'
def signature(im):
    # 64-bit low-frequency perceptual hash, including the DC coefficient.
    gray=im.convert('L').resize((32,32),Image.Resampling.LANCZOS)
    coeff=dctn(np.asarray(gray,dtype=np.float64),type=2)[:8,:8]
    return np.packbits(coeff>np.median(coeff)).tobytes().hex()

#@title 2 · Prepare held-out data and resume by completed archive
gan=['stylegan','biggan','cyclegan','gaugan']
diff=['guided','ldm_200','ldm_200_cfg','ldm_100','glide_100_27','glide_50_27','glide_100_10','dalle']
sources={'progan':'progan_testset.zip','gan':'CNN_synth_testset.zip','release':'diffusion_datasets.zip'}
drive_id='1FXlGIRh_Ud3cScMgSVDbEWmPDmjcrm1t'
def fetch(k):
    name=sources[k]
    if k!='release':
        return Path(hf_hub_download('sywang/CNNDetection',name,repo_type='dataset',revision=rev,local_dir=str(local)))
    f=local/name
    if not zipfile.is_zipfile(f):
        if (root/name).exists(): shutil.copyfile(root/name,f)
        else:
            subprocess.run([sys.executable,'-m','pip','install','-q','gdown'],check=True)
            import gdown
            gdown.download(id=drive_id,output=str(f),quiet=False,resume=True)
    if not zipfile.is_zipfile(f): raise ValueError('Invalid release ZIP. Check the authors download.')
    return f
def route(k,name):
    parts=Path(name.replace(chr(92),'/').lower()).parts
    if any(t.startswith('.') or t=='__macosx' for t in parts) or Path(name).suffix.lower() not in {'.png','.jpg','.jpeg','.webp','.bmp'}: return []
    dirs=set(parts[:-1])
    if k=='release':
        found=dirs.intersection(diff+['laion','imagenet'])
        if len(found)!=1: return []
        x=found.pop()
        if x=='imagenet': return [('guided',0)]
        if x=='laion': return [(d,0) for d in diff[1:]]
        return [(x,1)]
    found=dirs.intersection(['0_real','1_fake'])
    if len(found)!=1: return []
    label=int(found.pop()[0])
    return [(d,label) for d in (['progan'] if k=='progan' else gan) if k=='progan' or d in dirs]
def pack(k,src,target):
    domains={'gan':gan,'progan':['progan'],'release':diff}[k]
    rows=[]; pools=defaultdict(list); meta={}
    tmp=local/(k+'_pixels.zip')
    with zipfile.ZipFile(src) as z,zipfile.ZipFile(tmp,'w',allowZip64=True) as output:
        for n in z.namelist():
            for key in route(k,n): pools[key].append(n)
        count={str(key):len(v) for key,v in pools.items()}
        print('Archive counts',count)
        dump(dest/(k+'_layout.json'),json.dumps(dict(counts=count,samples=z.namelist()[:30]),indent=2).encode())
        for d in domains:
            take=min(4000 if d=='progan' else 1000,len(pools[d,0]),len(pools[d,1]))
            if not take: raise ValueError('Missing class for '+d+'; inspect '+k+'_layout.json')
            for y in [0,1]:
                names=sorted(pools[d,y])
                seed='laion' if not y and d in diff[1:] else d+str(y)
                if len(names)>take: random.Random('42/'+seed).shuffle(names)
                for n in tqdm(names[:take],desc=d+' '+str(y)):
                    if n not in meta:
                        raw=z.read(n)
                        with Image.open(io.BytesIO(raw)) as pic:
                            im=pic.convert('RGB'); fmt=pic.format
                        uid=sha(str(im.size).encode()+im.tobytes())
                        member='images/'+sha(n.encode())+Path(n).suffix.lower()
                        output.writestr(member,raw)
                        meta[n]=dict(id=uid,path=n,member=member,phash=signature(im),file_hash=sha(raw),width=im.width,height=im.height,format=fmt,bytes=len(raw),bytes_per_pixel=len(raw)/(im.width*im.height),aspect=im.width/im.height)
                    rows.append(dict(**meta[n],label=y,domain=d,split='test',source=sources[k],revision=drive_id if k=='release' else rev,archive=target.name))
        output.writestr('manifest.csv',pd.DataFrame(rows).to_csv(index=False))
    temp=target.with_suffix('.uploading')
    shutil.copyfile(tmp,temp)
    assert temp.stat().st_size==tmp.stat().st_size
    with zipfile.ZipFile(temp) as z: assert len(z.namelist())==len(meta)+1
    temp.replace(target)
    tmp.unlink()
def staged(k):
    target=dest/(k+'_pixels.zip')
    if not target.exists():
        if shutil.disk_usage(local).free<({'gan':26,'progan':3,'release':12}[k])*10**9: raise RuntimeError('Low local disk')
        pack(k,fetch(k),target)
    with zipfile.ZipFile(target) as z:
        frame=read(io.BytesIO(z.read('manifest.csv')))
        assert set(frame.member)<=set(z.namelist())
    return frame
frames={}; failures={}
for k in sources:
    try: frames[k]=staged(k)
    except Exception as e:
        failures[k]=str(e)[:300]
        print('Incomplete source',k,failures[k])
if not frames: raise RuntimeError('No test source ready. See source errors above.')
test=pd.concat(frames.values(),ignore_index=True)
print(pd.crosstab(test.domain,test.label))


assert not failures and len(test)==32000 and test.id.nunique()==25953
print("Held-out snapshot ready. Continue with the master notebook.")
