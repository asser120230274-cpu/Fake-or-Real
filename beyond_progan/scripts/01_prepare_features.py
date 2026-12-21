from IPython.display import display
#@title 1 · Connect GPU, install dependencies and mount Drive
RUN_TRAIN = True #@param {type:"boolean"}
import sys, subprocess, shutil, time, json, random, hashlib, io, zipfile, os
from pathlib import Path
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Select Runtime > Change runtime type > GPU, then run all again.")
print(torch.cuda.get_device_name(), round(torch.cuda.mem_get_info()[0]/2**30,1), "GiB free VRAM")
from google.colab import drive
drive.mount("/content/drive")
root = Path("/content/cse429")
out = Path("/content/drive/MyDrive/CSE429/phase1")
for p in (root,out): p.mkdir(exist_ok=True,parents=True)
def run(*args):
    subprocess.run(list(map(str,args)), check=True)
if not shutil.which("7z") and RUN_TRAIN:
    run("apt-get","-qq","update")
    run("apt-get","-qq","install","-y","p7zip-full")
run(sys.executable,"-m","pip","install","-q","huggingface_hub","ftfy","regex","tqdm")
ref_file=out/"clip_revision.txt"
commit="d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
if ref_file.exists():
    assert ref_file.read_text().strip()==commit
else:
    ref_file.write_text(commit)
assert len(commit)==40 and all(c in "0123456789abcdef" for c in commit)
run(sys.executable,"-m","pip","install","-q","--no-deps","git+https://github.com/openai/CLIP.git@"+commit)
import clip, numpy as np, pandas as pd
from PIL import Image
from tqdm.auto import tqdm
from huggingface_hub import hf_hub_download, HfApi
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import average_precision_score, balanced_accuracy_score
repo = "sywang/CNNDetection"
rev = "f287cf3c3e92ca2e5451ce200bab8b6f5e0175b2"
def get(name):
    return Path(hf_hub_download(repo_id=repo,repo_type="dataset",revision=rev,
                                 filename=name,local_dir=str(root)))
def save(path,writer):
    tmp=path.with_suffix(path.suffix+".partial")
    with tmp.open("wb") as f: writer(f)
    tmp.replace(path)
def digest(s): return hashlib.sha256(s.encode()).hexdigest()
def free(): return shutil.disk_usage(root).free/1e9
print("Local free GB",round(free(),1),"| dataset revision",rev)
print("Training enabled:",RUN_TRAIN,"| persistent output:",out)

#@title 2 · Verify ProGAN validation data and cache frozen CLIP embeddings
def parse(name):
    parts=Path(name).parts
    if not parts or Path(name).suffix.lower() not in {".png",".jpg",".jpeg",".webp",".bmp"}: return
    if any(t.startswith(".") or t=="__MACOSX" for t in parts): return
    for i,t in enumerate(parts):
        if i and t in ("0_real","1_fake"):
            return parts[i-1],int(t[0])
def index(names):
    rows=[(name,*parse(name)) for name in names if parse(name)]
    df=pd.DataFrame(rows,columns=["path","category","label"]).sort_values("path").reset_index(drop=True)
    counts=df.groupby(["category","label"]).size()
    if len(counts)!=40 or df.path.duplicated().any():
        raise ValueError(f"Unexpected category structure. Inspect archive before training. {counts}")
    return df
def reader(z,name):
    with z.open(name) as f: return Image.open(f).convert("RGB")
def audit(zpath,df):
    hashes=[]
    with zipfile.ZipFile(zpath) as z:
        for name in tqdm(df.path,desc="Checking decoded images"):
            im=reader(z,name)
            hashes.append(hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest())
    return df.assign(pixel_hash=hashes)
val_zip=out/f"progan_val_{rev[:10]}.zip"
if not val_zip.exists(): val_zip=get("progan_val.zip")
with zipfile.ZipFile(val_zip) as z: val=index(z.namelist())
val=audit(val_zip,val)
if val.groupby("pixel_hash").label.nunique().max()>1: raise ValueError("Conflicting validation labels")
val=val.drop_duplicates("pixel_hash").reset_index(drop=True)
val["split"]="selection"
for _,g in val.groupby(["category","label"]):
    val.loc[g.sample(n=len(g)//2,random_state=42).index,"split"]="calibration"
print(val.groupby(["split","label"]).size())
display(pd.crosstab(val.category,val.label))
from torchvision import transforms as T
prep=T.Compose([T.Resize(224,interpolation=T.InterpolationMode.BICUBIC),T.CenterCrop(224),
                T.ToTensor(),T.Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))])
# Standard CLIP evaluation geometry. Record this choice for comparisons with the paper.
model,_=clip.load("ViT-L/14",device="cuda",jit=False)
model.eval().requires_grad_(False)
class Images(Dataset):
    def __init__(self,path,names): self.path,self.names,self.z=path,names,None
    def __len__(self): return len(self.names)
    def __getitem__(self,i):
        if self.z is None: self.z=zipfile.ZipFile(self.path)
        return prep(reader(self.z,self.names[i]))
def features(zpath,df,tag):
    key=digest(rev+commit+"clip-L14-v1-224"+df.to_csv(index=False))[:16]
    folder=out/(tag+"_"+key)
    folder.mkdir(exist_ok=True)
    df.to_csv(folder/"manifest.csv",index=False)
    blocks=[]
    for start in range(0,len(df),4000):
        names=df.path.iloc[start:start+4000].tolist()
        path=folder/f"features_{start:05d}.npy"
        if not path.exists():
            batches=[]
            t=time.monotonic()
            loader=DataLoader(Images(zpath,names),batch_size=32,num_workers=2,pin_memory=True)
            with torch.inference_mode():
                for x in tqdm(loader,desc=f"{tag} {start}"):
                    batches.append(model.encode_image(x.cuda(non_blocking=True)).float().cpu().numpy())
            a=np.concatenate(batches)
            print(round(len(a)/(time.monotonic()-t),1),"images/s")
            assert a.shape==(len(names),768) and np.isfinite(a).all()
            save(path,lambda f: np.save(f,a))
        a=np.load(path,allow_pickle=False)
        assert a.shape==(len(names),768) and np.isfinite(a).all()
        blocks.append(a)
    return torch.from_numpy(np.concatenate(blocks)).cuda(),folder
V,vdir=features(val_zip,val,"val")
print("VALIDATION READY",V.shape,vdir)

archive = root / "progan_train.7z.001"
inner_zip = root / "progan_train.zip"

EXPECTED_ZIP_SIZE = 74924002746

print(f"GPU: {torch.cuda.get_device_name()}")
print(f"Free disk: {free():.2f} GB")
print(f"Validation features: {tuple(V.shape)}")

assert V.shape == (8000, 768)

start_time = time.monotonic()


def prepare():

    name = f"progan40k_{rev[:10]}_42.zip"

    bundle = root / name
    backup = out / name

    # Restore the selected archive if already available.
    if not bundle.exists() and backup.exists():
        print("Restoring the 40k subset from Google Drive...")

        temp = bundle.with_suffix(".part")
        shutil.copyfile(backup, temp)
        temp.replace(bundle)

    if not bundle.exists():

        # Step 1: Extract the inner ZIP from the split 7z archive.
        if (
            not inner_zip.exists()
            or inner_zip.stat().st_size != EXPECTED_ZIP_SIZE
        ):

            print("\n[1/5] Extracting the inner ZIP archive...")
            

            parts = [
                root / f"progan_train.7z.{i:03d}"
                for i in range(1, 8)
            ]

            missing_bytes = max(0, 74924002876 - sum(p.stat().st_size for p in parts if p.exists()))
            if free() < 90 + missing_bytes / 1e9:
                raise RuntimeError("Allow space for all seven parts and the extracted ZIP.")
            for p in parts:
                if not p.exists(): get(p.name)
            assert all(p.exists() for p in parts)

            total_bytes = sum(p.stat().st_size for p in parts)

            assert total_bytes == 74924002876, (
                f"Unexpected archive size: {total_bytes}"
            )

            if free() < 90:
                raise RuntimeError("Insufficient local disk space.")

            t = time.monotonic()

            subprocess.run(
                [
                    "7z", "x",
                    str(archive),
                    f"-o{root}",
                    "-y",
                    "-bso1",
                    "-bsp1",
                    "progan_train.zip"
                ],
                check=True
            )

            print(
                f"Extraction completed in "
                f"{(time.monotonic()-t)/60:.2f} minutes."
            )

        assert inner_zip.exists()
        assert inner_zip.stat().st_size == EXPECTED_ZIP_SIZE
        assert zipfile.is_zipfile(inner_zip)

        print(
            f"Inner ZIP verified: "
            f"{inner_zip.stat().st_size / 1e9:.3f} GB"
        )

        print(f"Remaining disk: {free():.2f} GB")

        # Step 2: Inspect and index the actual training images.
        print("\n[2/5] Indexing training images...")

        with zipfile.ZipFile(inner_zip, "r") as z:

            names = z.namelist()

            print(f"Total ZIP entries: {len(names):,}")
            print("Sample paths:")

            for n in names[:10]:
                print(n)

            normalized = {
                n.replace("\\", "/"): n
                for n in names
                if not n.endswith(("/", "\\"))
            }

            if len(normalized) != sum(
                not n.endswith(("/", "\\")) for n in names
            ):
                raise ValueError("Duplicate ZIP member paths detected.")

            pool = index(normalized.keys())

            print(f"Indexed images: {len(pool):,}")
            print(f"Categories: {pool.category.nunique()}")

            display(pd.crosstab(pool.category, pool.label))

            assert pool.category.nunique() == 20
            assert set(pool.category) == set(val.category)
            assert set(pool.label) == {0, 1}

            counts = pool.groupby(["category", "label"]).size()

            assert len(counts) == 40
            assert counts.min() >= 1050

            # Step 3: Preserve the original sampling strategy.
            print("\n[3/5] Selecting balanced training candidates...")

            rng = np.random.default_rng(42)
            selected = []

            for _, group in pool.groupby(["category", "label"]):
                chosen = rng.choice(
                    group.path.to_numpy(),
                    size=1050,
                    replace=False
                )
                selected.extend(chosen.tolist())

            assert len(selected) == 42000
            assert len(set(selected)) == 42000

            print(f"Selected candidates: {len(selected):,}")

            # Step 4: Check decoded pixels and build the subset.
            print("\n[4/5] Building the verified 40k subset...")

            seen = dict(zip(val.pixel_hash, val.label))
            accepted = {}
            rejected = []
            manifest = []

            temporary = bundle.with_suffix(".partial")

            with zipfile.ZipFile(
                temporary,
                "w",
                compression=zipfile.ZIP_STORED,
                allowZip64=True
            ) as target:

                for n in tqdm(selected, desc="Packing training images"):

                    group = parse(n)
                    category, label = group

                    if accepted.get(group, 0) >= 1000:
                        continue

                    if Path(n).is_absolute() or ".." in Path(n).parts:
                        raise ValueError(f"Unsafe ZIP member: {n}")

                    raw = z.read(normalized[n])

                    with Image.open(io.BytesIO(raw)) as image:
                        image_format = image.format
                        im = image.convert("RGB")

                    pixel_hash = hashlib.sha256(
                        str(im.size).encode() + im.tobytes()
                    ).hexdigest()

                    if pixel_hash in seen:

                        reason = (
                            "conflicting_label"
                            if seen[pixel_hash] != label
                            else "duplicate"
                        )

                        rejected.append({
                            "path": n,
                            "pixel_hash": pixel_hash,
                            "reason": reason
                        })

                        continue

                    seen[pixel_hash] = label

                    accepted[group] = accepted.get(group, 0) + 1

                    target.writestr(n, raw)

                    manifest.append({
                        "path": n,
                        "category": category,
                        "label": label,
                        "pixel_hash": pixel_hash,
                        "file_hash": hashlib.sha256(raw).hexdigest(),
                        "width": im.width,
                        "height": im.height,
                        "format": image_format,
                        "bytes": len(raw),
                        "bytes_per_pixel": len(raw) / (im.width * im.height)
                    })

            exclusion_df = pd.DataFrame(
                rejected,
                columns=["path", "pixel_hash", "reason"]
            )

            exclusion_df.to_csv(
                out / f"phase1_exclusions_{rev[:10]}.csv",
                index=False
            )

            print(f"Excluded candidates: {len(rejected):,}")

            if len(rejected):
                print(exclusion_df.reason.value_counts())

            assert len(accepted) == 40
            assert min(accepted.values()) == 1000
            assert sum(accepted.values()) == 40000

            metadata = pd.DataFrame(manifest)

            assert len(metadata) == 40000
            assert metadata.pixel_hash.is_unique
            assert set(metadata.pixel_hash).isdisjoint(val.pixel_hash)

            with zipfile.ZipFile(temporary) as check:
                assert len(check.namelist()) == 40000

            temporary.replace(bundle)

            metadata.sort_values("path").to_csv(
                out / f"training_metadata_{rev[:10]}_42.csv",
                index=False
            )

            print("\nTraining subset successfully created.")

            display(pd.crosstab(metadata.category, metadata.label))

            print(
                f"Selected archive size: "
                f"{bundle.stat().st_size / 1e9:.3f} GB"
            )

    # Step 5: Preserve the selected archive on Google Drive.
    print("\n[5/5] Verifying Google Drive backup...")

    if not backup.exists():

        print("Saving the 40k training archive to Google Drive...")

        def backup_writer(f):
            with bundle.open("rb") as source:
                with tqdm(
                    total=bundle.stat().st_size,
                    unit="B",
                    unit_scale=True,
                    desc="Drive backup"
                ) as progress:

                    while True:
                        block = source.read(8 * 1024**2)

                        if not block:
                            break

                        f.write(block)
                        progress.update(len(block))

        save(backup, backup_writer)

    assert backup.exists()
    assert backup.stat().st_size == bundle.stat().st_size

    with zipfile.ZipFile(backup) as check:
        assert len(check.namelist()) == 40000

    (out / "dataset_revision.txt").write_text(rev)

    print("\n" + "=" * 65)
    print("TRAINING SUBSET BACKUP COMPLETE")
    print("=" * 65)
    print("Backup:", backup)
    print(f"Size: {backup.stat().st_size / 1e9:.3f} GB")
    print(f"Free local disk: {free():.2f} GB")

    return bundle



bundle=prepare()
with zipfile.ZipFile(bundle) as z:
    train=index(z.namelist())
train=audit(bundle,train)
assert train.pixel_hash.is_unique and set(train.pixel_hash).isdisjoint(val.pixel_hash)
X,folder=features(bundle,train,"train")
assert folder.name=="train_0d1040db24b43592" and vdir.name=="val_4764cb9369ab740f"
summary=dict(dataset_revision=rev,clip_revision=commit,backbone="OpenAI ViT-L/14",seed=42,
             train=len(X),selection=4000,validation_folder=vdir.name)
if not (folder/"summary.json").exists():
    save(folder/"summary.json",lambda f:f.write(json.dumps(summary,indent=2).encode()))
print("Feature cache ready. The superseded pilot fit was skipped.")
