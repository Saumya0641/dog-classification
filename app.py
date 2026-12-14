import re
import numpy as np
import torch
import streamlit as st
from PIL import Image, ImageOps, ImageDraw, ImageFont
from transformers import pipeline
from ultralytics import YOLO

st.set_page_config(page_title="Dog Breed Classifier", page_icon="🐶", layout="wide")

# ---------------- GPU (falls back to CPU if unavailable) ----------------
USE_GPU = torch.cuda.is_available()
DEVICE = 0 if USE_GPU else -1
DTYPE = torch.float16 if USE_GPU else torch.float32
YOLO_DEVICE = 0 if USE_GPU else "cpu"

if not USE_GPU:
    st.warning(
        "CUDA GPU not available to PyTorch, running on CPU (slower). To enable GPU: "
        "pip install --force-reinstall torch torchvision "
        "--index-url https://download.pytorch.org/whl/cu124"
    )

BREEDS = ["German Shepherd", "Shih Tzu", "Pomeranian", "Pug",
          "Husky", "Golden Retriever", "Bulldog", "Labrador"]

ACCEPT = {
    "German Shepherd": {"germanshepherd", "germanshepherddog", "alsatian"},
    "Shih Tzu": {"shihtzu"},
    "Pomeranian": {"pomeranian"},
    "Pug": {"pug"},
    "Husky": {"siberianhusky", "husky"},
    "Golden Retriever": {"goldenretriever"},
    "Bulldog": {"bulldog", "englishbulldog"},
    "Labrador": {"labradorretriever", "labrador"},
}

PROMPT = {
    "German Shepherd": "a German Shepherd dog",
    "Shih Tzu": "a Shih Tzu dog with long silky fur",
    "Pomeranian": "a Pomeranian, a small fluffy spitz dog",
    "Pug": "a Pug dog with a flat wrinkled face",
    "Husky": "a Siberian Husky",
    "Golden Retriever": "a Golden Retriever",
    "Bulldog": "an English Bulldog, a stocky wrinkled dog with a pushed-in face",
    "Labrador": "a Labrador Retriever",
}
P2B = {v: k for k, v in PROMPT.items()}

# Large = more accurate (already downloaded). For faster CPU use "openai/clip-vit-base-patch32"
CLIP_MODEL = "openai/clip-vit-large-patch14"

MODELS = [
    "wesleyacheng/dog-breeds-multiclass-image-classification-with-vit",
    "asusevski/vit-dog-classifier",
]


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", re.sub(r"^n\d+-", "", s).lower())


@st.cache_resource(show_spinner="Loading models onto GPU...")
def load_models():
    clfs, info = {}, []
    for m in MODELS:
        try:
            p = pipeline("image-classification", model=m, device=DEVICE,
                         top_k=None, dtype=DTYPE)
            lab = {l: b for l in p.model.config.id2label.values()
                   for b, acc in ACCEPT.items() if norm(l) in acc}
            got = set(lab.values())
            missing = sorted(set(BREEDS) - got) or "none"
            info.append(f"{m.split('/')[1][:35]} covers {len(got)}/8 | missing: {missing}")
            clfs[m.split("/")[1][:14]] = (p, lab)
        except Exception as e:
            info.append(f"skip {m} -> {e}")
    clip = pipeline("zero-shot-image-classification",
                    model=CLIP_MODEL,
                    device=DEVICE, dtype=DTYPE)
    det = YOLO("yolo11s.pt")
    if USE_GPU:
        det.to("cuda")
    return clfs, clip, det, info


def detect_dogs(det, img, max_dogs):
    """Return list of (box, crop) for each detected dog, largest first."""
    r = det(img, classes=[16], conf=0.25, device=YOLO_DEVICE, half=USE_GPU, verbose=False)[0]
    boxes = sorted(r.boxes.xyxy.tolist(),
                   key=lambda t: (t[2] - t[0]) * (t[3] - t[1]), reverse=True)[:max_dogs]
    out = []
    for x1, y1, x2, y2 in boxes:
        px, py = (x2 - x1) * 0.08, (y2 - y1) * 0.08
        bx = (max(0, x1 - px), max(0, y1 - py),
              min(img.width, x2 + px), min(img.height, y2 + py))
        out.append((bx, img.crop(tuple(int(v) for v in bx))))
    return out


@torch.inference_mode()
def predict(clfs, clip, img):
    votes, masses, per = [], [], {}
    for n, (p, lab) in clfs.items():
        s = dict.fromkeys(BREEDS, 0.0)
        for o in p(img):
            if o["label"] in lab:
                s[lab[o["label"]]] += o["score"]
        mass = sum(s.values())
        if mass > 0:
            v = np.array([s[b] for b in BREEDS]) / mass
            votes.append(v)
            masses.append(mass)
            per[n] = BREEDS[int(v.argmax())]
    c = {P2B[o["label"]]: o["score"]
         for o in clip(img, candidate_labels=list(PROMPT.values()))}
    cv = np.array([c[b] for b in BREEDS])
    cv = cv / cv.sum()
    votes.append(cv)
    per["clip"] = BREEDS[int(cv.argmax())]
    return np.mean(votes, axis=0), (float(np.mean(masses)) if masses else 1.0), per


def get_font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def annotate(img, items):
    out = img.copy()
    d = ImageDraw.Draw(out)
    lw = max(3, img.width // 250)
    font = get_font(max(16, img.width // 38))
    for it in items:
        x1, y1, x2, y2 = it["box"]
        color = (30, 160, 60) if it["confident"] else (230, 140, 20)
        d.rectangle([x1, y1, x2, y2], outline=color, width=lw)
        bb = d.textbbox((0, 0), it["label"], font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        ty = y1 - th - 10
        if ty < 0:
            ty = y1
        d.rectangle([x1, ty, x1 + tw + 12, ty + th + 10], fill=color)
        d.text((x1 + 6, ty + 3), it["label"], fill="white", font=font)
    return out


# ---------------- UI ----------------
st.title("🐶 Dog Breed Classifier")
st.caption("YOLO detect → 2 ViT classifiers + CLIP ensemble → annotated original image (GPU)")

with st.sidebar:
    st.success(f"GPU: {torch.cuda.get_device_name(0)}") if USE_GPU else st.info("Running on CPU")
    thresh = st.slider("Confidence threshold", 0.0, 1.0, 0.45, 0.01)
    min_mass = st.slider("Min ViT mass on the 8 breeds", 0.0, 1.0, 0.30, 0.01)
    max_dogs = st.slider("Max dogs per image", 1, 10, 3)

clfs, clip, det, info = load_models()
with st.sidebar.expander("Model coverage"):
    for line in info:
        st.write(line)

files = st.file_uploader("Upload dog image(s)", type=["jpg", "jpeg", "png", "webp"],
                         accept_multiple_files=True)

for f in files or []:
    img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
    img.thumbnail((1600, 1600))  # keep big phone photos fast

    dogs = detect_dogs(det, img, max_dogs)
    no_dog = not dogs
    if no_dog:
        dogs = [((0, 0, img.width, img.height), img)]

    items = []
    for box, crop in dogs:
        p, mass, per = predict(clfs, clip, crop)
        top = np.argsort(p)[::-1][:3]
        best = BREEDS[top[0]]
        confident = p[top[0]] >= thresh and mass >= min_mass
        label = f"{best} {p[top[0]]:.0%}" if confident else f"Unsure: {best} {p[top[0]]:.0%}"
        items.append(dict(box=box, crop=crop, p=p, mass=mass, per=per,
                          top=top, label=label, confident=confident))

    annotated = annotate(img, items)

    st.subheader(f.name)
    if no_dog:
        st.warning("No dog detected by YOLO, classified the whole image instead.")

    c1, c2 = st.columns([3, 2])
    with c1:
        st.image(annotated, caption="Annotated original", width="stretch")
    with c2:
        for i, it in enumerate(items, 1):
            st.markdown(f"**Dog {i}: {it['label']}**")
            for j in it["top"]:
                st.progress(float(it["p"][j]), text=f"{BREEDS[j]}: {it['p'][j]:.0%}")
            with st.expander(f"Dog {i} details"):
                st.image(it["crop"], caption="Crop", width="stretch")
                st.write("Per model:", it["per"])
                st.write(f"ViT mass on your 8 breeds: {it['mass']:.2f}")
    st.divider()