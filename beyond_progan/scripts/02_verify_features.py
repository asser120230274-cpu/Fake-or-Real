#@title 1 · Locate the completed run and verify the saved data
RUN_FOLDER = "train_0d1040db24b43592" #@param {type:"string"}
from google.colab import drive
drive.mount("/content/drive")
from pathlib import Path
import numpy as np, pandas as pd, json, hashlib, zipfile, time
from sklearn.metrics import average_precision_score, balanced_accuracy_score
base=Path("/content/drive/MyDrive/CSE429/phase1")
runs=sorted(p.parent.name for p in base.glob("train_*/summary.json"))
print("Completed folders",runs)
if not RUN_FOLDER and len(runs)==1: RUN_FOLDER=runs[0]
if RUN_FOLDER not in runs: raise ValueError("Select one completed RUN_FOLDER above. If none, inspect the starter output.")
run=base/RUN_FOLDER
s=json.loads((run/"summary.json").read_text())
rev=s["dataset_revision"]
commit=s["clip_revision"]
assert (base/"clip_revision.txt").read_text().strip()==commit
assert s["seed"]==42 and s["backbone"]=="OpenAI ViT-L/14"
checksums={}
def sha(data): return hashlib.sha256(data).hexdigest()
def read_cache(folder,tag):
    raw=(folder/"manifest.csv").read_bytes()
    assert folder.name==tag+"_"+sha((rev+commit+"clip-L14-v1-224").encode()+raw)[:16], "Cache key mismatch"
    checksums[folder.name+"/manifest.csv"]=sha(raw)
    df=pd.read_csv(folder/"manifest.csv",keep_default_na=False)
    assert df.pixel_hash.is_unique and df.path.is_unique and df.pixel_hash.str.fullmatch("[a-f0-9]{64}").all()
    assert df.category.nunique()==20 and set(df.label)=={0,1}
    assert df.groupby(["category","label"]).ngroups==40
    assert all(Path(p).parent.name==f"{l}_"+("fake" if l else "real") and Path(p).parent.parent.name==c for p,c,l in zip(df.path,df.category,df.label))
    blocks=[]
    for i in range(0,len(df),4000):
        p=folder/f"features_{i:05d}.npy"
        a=np.load(p,allow_pickle=False)
        assert a.shape==(min(4000,len(df)-i),768) and a.dtype==np.float32
        assert np.isfinite(a).all() and (np.linalg.norm(a,axis=1)>0).all()
        checksums[folder.name+"/"+p.name]=sha(a.tobytes())
        blocks.append(a)
    return df,np.concatenate(blocks)
tr,X=read_cache(run,"train")
va,V=read_cache(base/s["validation_folder"],"val")
assert len(tr)==s["train"]==40000 and tr.groupby(["category","label"]).size().eq(1000).all()
assert set(tr.category)==set(va.category) and set(tr.pixel_hash).isdisjoint(va.pixel_hash)
assert set(va.split)=={"selection","calibration"}
for _,g in va.groupby(["category","label"]):
    assert set(g.index[g.split=="calibration"])==set(g.sample(n=len(g)//2,random_state=42).index)
mask=va.split.eq("selection").to_numpy()
sel=va[mask].reset_index(drop=True)
assert len(sel)==s["selection"]
bundle=base/f"progan40k_{rev[:10]}_42.zip"
with zipfile.ZipFile(bundle) as archive:
    assert sorted(archive.namelist())==tr.path.tolist()
print("Cache structure verified. Archive directory checked, image bytes not re-decoded.")
print(va.groupby(["split","label"]).size())

