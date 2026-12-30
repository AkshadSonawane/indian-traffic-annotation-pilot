"""Indian traffic annotation pilot (UVH-26 by AIM@IISc, CC BY 4.0).

  python pilot.py prepare                     pick 24 images, make 3 batch zips
  python pilot.py prelabel                    model boxes for batch C
  python pilot.py compare FILE --minutes 40   score a COCO JSON against UVH-26
"""
import argparse, collections, json, os, random, re, shutil, zipfile

REPO, MODEL_REPO = "iisc-aim/UVH-26", "iisc-aim/UVH-26"
DATA, REF = "uvh", "uvh/UVH-26-Val/UVH-26-MV-Val.json"
CLASSES = ["Hatchback", "Sedan", "SUV", "MUV", "Bus", "Truck", "Three-wheeler",
           "Two-wheeler", "LCV", "Mini-bus", "Tempo-traveller", "Bicycle", "Van", "Other"]

def key(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())

def prepare(per_batch):
    from huggingface_hub import hf_hub_download, list_repo_files
    files = sorted(f for f in list_repo_files(REPO, repo_type="dataset")
                   if f.startswith("UVH-26-Val/data/") and f.endswith(".png"))
    picked = random.Random(0).sample(files, per_batch * 3)
    for i, batch in enumerate("ABC"):
        os.makedirs(f"batch_{batch}", exist_ok=True)
        for f in picked[i * per_batch:(i + 1) * per_batch]:
            path = hf_hub_download(REPO, f, repo_type="dataset", local_dir=DATA)
            shutil.copy(path, f"batch_{batch}/{os.path.basename(f)}")
        shutil.make_archive(f"batch_{batch}", "zip", f"batch_{batch}")
    hf_hub_download(REPO, "UVH-26-Val/UVH-26-MV-Val.json", repo_type="dataset", local_dir=DATA)
    labels = [{"name": c, "type": "rectangle", "attributes": []} for c in CLASSES]
    json.dump(labels, open("cvat_labels.json", "w"), indent=2)
    print("Ready: batch_A.zip, batch_B.zip, batch_C.zip, cvat_labels.json")

def prelabel(conf):
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO
    model = YOLO(hf_hub_download(MODEL_REPO, "weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt"))
    ids = {key(c): i + 1 for i, c in enumerate(CLASSES)}
    unknown = [n for n in model.names.values() if key(n) not in ids]
    if unknown:
        raise SystemExit(f"Model class names not in CLASSES: {unknown}")
    images, anns = [], []
    for n, name in enumerate(sorted(os.listdir("batch_C")), 1):
        r = model.predict(f"batch_C/{name}", conf=conf, imgsz=1280, verbose=False)[0]
        h, w = r.orig_shape
        images.append({"id": n, "file_name": name, "width": w, "height": h})
        for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()):
            box = [x1, y1, x2 - x1, y2 - y1]
            anns.append({"id": len(anns) + 1, "image_id": n, "bbox": box, "iscrowd": 0,
                         "area": box[2] * box[3], "category_id": ids[key(model.names[int(c)])]})
    cats = [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]
    json.dump({"images": images, "annotations": anns, "categories": cats},
              open("prelabels_C.json", "w"))
    print(f"prelabels_C.json: {len(anns)} boxes on {len(images)} images")

def load(path):
    d = json.load(open(path))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    files = {i["id"]: os.path.basename(i["file_name"]) for i in d["images"]}
    boxes = {f: [] for f in files.values()}
    for a in d["annotations"]:
        boxes[files[a["image_id"]]].append((a["bbox"], cats[a["category_id"]]))
    return boxes

def iou(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h)

def match(mine, ref):
    """Greedy one-to-one matching, best overlap first, ignoring class."""
    pairs = sorted(((iou(m[0], r[0]), i, j) for i, m in enumerate(mine)
                    for j, r in enumerate(ref)), reverse=True)
    out, used_m, used_r = [], set(), set()
    for score, i, j in pairs:
        if score < 0.5:
            break
        if i not in used_m and j not in used_r:
            out.append((i, j)); used_m.add(i); used_r.add(j)
    return out

def compare(path, minutes):
    mine, ref = load(path), load(REF)
    mine = {f: b for f, b in mine.items() if b}  # skip images not labelled yet
    missing = [f for f in mine if f not in ref]
    if missing:
        raise SystemExit(f"Images not found in reference: {missing[:5]}")
    n_mine = n_ref = n_match = n_class = 0
    confused = collections.Counter()
    name = os.path.splitext(os.path.basename(path))[0]
    for f, m in mine.items():
        r = ref[f]
        pairs = match(m, r)
        n_mine += len(m); n_ref += len(r); n_match += len(pairs)
        for i, j in pairs:
            if key(m[i][1]) == key(r[j][1]):
                n_class += 1
            else:
                confused[(r[j][1], m[i][1])] += 1
        draw(f, m, r, {i for i, _ in pairs}, {j for _, j in pairs}, f"diff_{name}")
    pct = lambda a, b: f"{100 * a / b:.1f}%" if b else "n/a"
    print(f"Images {len(mine)} | your boxes {n_mine} | their boxes {n_ref} | matched {n_match}")
    print(f"Precision {pct(n_match, n_mine)} | Recall {pct(n_match, n_ref)} (IoU >= 0.5, class ignored)")
    print(f"Class agreement on matched boxes {pct(n_class, n_match)}")
    if minutes and n_mine:
        print(f"Minutes per 100 boxes {100 * minutes / n_mine:.1f}")
    for (theirs, yours), n in confused.most_common(5):
        print(f"  theirs {theirs} -> yours {yours}: {n}")

def draw(f, mine, ref, hit_m, hit_r, out):
    """Green = their box you missed, red = your box with no match, grey = matched."""
    from PIL import Image, ImageDraw
    src = next((os.path.join(d, f) for d in ("batch_A", "batch_B", "batch_C")
                if os.path.exists(os.path.join(d, f))), None)
    if not src:
        return
    im = Image.open(src).convert("RGB"); d = ImageDraw.Draw(im)
    for boxes, hit, colour in ((ref, hit_r, "lime"), (mine, hit_m, "red")):
        for i, ((x, y, w, h), label) in enumerate(boxes):
            c = "grey" if i in hit else colour
            d.rectangle([x, y, x + w, y + h], outline=c, width=2)
            if i not in hit:
                d.text((x, max(y - 11, 0)), label, fill=c)
    os.makedirs(out, exist_ok=True); im.save(os.path.join(out, f))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("prepare").add_argument("--per-batch", type=int, default=8)
    s.add_parser("prelabel").add_argument("--conf", type=float, default=0.25)
    c = s.add_parser("compare"); c.add_argument("file"); c.add_argument("--minutes", type=float)
    a = p.parse_args()
    if a.cmd == "prepare": prepare(a.per_batch)
    elif a.cmd == "prelabel": prelabel(a.conf)
    else: compare(a.file, a.minutes)
