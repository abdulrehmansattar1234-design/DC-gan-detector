"""Real or AI: image detector + DCGAN image generator (Streamlit web app).

Files needed in the repository: app.py, model.pt, requirements.txt
Run on your own computer with:  streamlit run app.py

The detector is only reliable on the kinds of fake it was trained on (this DCGAN and
Stable Diffusion v1.4). "Looks real" does not prove that an image is real.
"""
import base64, html, io, os, random, zipfile
import numpy as np, streamlit as st, streamlit.config as st_config, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageOps

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
STYLES = {"More variety": "generator", "Clearer cars and trucks": "generator_step15000"}


# ---------- models ----------
class Generator(nn.Module):
    def __init__(self, ch=48):
        super().__init__()
        self.emb = nn.Embedding(10, 64)
        def up(i, o, *a): return [nn.ConvTranspose2d(i, o, *a, bias=False), nn.BatchNorm2d(o), nn.ReLU(True)]
        self.net = nn.Sequential(
            *up(128 + 64, ch * 8, 4, 1, 0), *up(ch * 8, ch * 4, 4, 2, 1), *up(ch * 4, ch * 2, 4, 2, 1),
            *up(ch * 2, ch, 4, 2, 1), nn.Conv2d(ch, 3, 3, 1, 1), nn.Tanh())

    def forward(self, z, c):
        return self.net(torch.cat([z, self.emb(c)], 1)[..., None, None])


class Block(nn.Module):
    def __init__(self, i, o, s):
        super().__init__()
        self.a, self.b = nn.Conv2d(i, o, 3, s, 1, bias=False), nn.Conv2d(o, o, 3, 1, 1, bias=False)
        self.na, self.nb = nn.BatchNorm2d(o), nn.BatchNorm2d(o)
        self.skip = nn.Identity() if i == o and s == 1 else nn.Sequential(
            nn.Conv2d(i, o, 1, s, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        return F.relu(self.nb(self.b(F.relu(self.na(self.a(x))))) + self.skip(x))


class Detector(nn.Module):
    def __init__(self, ch=48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, ch, 3, 1, 1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(True),
            Block(ch, ch, 1), Block(ch, ch * 2, 2), Block(ch * 2, ch * 4, 2), Block(ch * 4, ch * 4, 1),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(ch * 4, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)


class Models:
    def __init__(self, path):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        self.m = {k: Detector() if k == "detector" else Generator() for k in weights}
        for k, v in weights.items():
            self.m[k].load_state_dict(v)
            self.m[k].eval()

    @torch.no_grad()
    def generate(self, style, class_index, n, seed=None):
        g = torch.Generator().manual_seed(random.randrange(2**31) if seed is None else seed)
        c = torch.arange(n) % 10 if class_index is None else torch.full((n,), class_index)
        x = self.m[style](torch.randn(n, 128, generator=g), c)
        x = ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).numpy()
        return [Image.fromarray(i) for i in x]

    @torch.no_grad()
    def ai_probability(self, im):
        """Returns (probability that the image is AI-made, the 32x32 version the detector looked at)."""
        im = ImageOps.exif_transpose(im).convert("RGB")
        if im.size != (32, 32):
            im = ImageOps.fit(im, (32, 32), Image.BICUBIC)     # centre crop, then shrink
        b = io.BytesIO()
        im.save(b, "JPEG", quality=75)                         # same compression as the training images
        seen = Image.open(b).convert("RGB")
        x = np.array(seen, dtype=np.float32) / 127.5 - 1
        return torch.sigmoid(self.m["detector"](torch.from_numpy(x).permute(2, 0, 1)[None])).item(), seen


# ---------- look ----------
THEME = {"base": "light", "primaryColor": "#e4572e", "backgroundColor": "#ffffff", "secondaryBackgroundColor": "#eef4f2",
         "textColor": "#12312f"}
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700;800&display=swap');
:root { --deep:#0e4a47; --deeper:#0a3634; --hot:#e4572e; --ink:#12312f; --mute:#55706d; --pale:#eef4f2; --line:#d3e0dc;
  --ai:#c8401b; --real:#12805c; --unsure:#a66a00; }
.stApp { background: linear-gradient(180deg, var(--deeper) 0, var(--deep) 330px, #e3ece9 330px); color: var(--ink); }
header[data-testid=stHeader] { background: transparent; }
header[data-testid=stHeader] * { color: #fff !important; }
.block-container { max-width: 1080px; padding-top: 3.6rem; padding-bottom: 3rem; }
.brand { color: #fff; font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 3rem; line-height: 1.05; letter-spacing: -.03em; }
.lead { color: #c5dcd8; font-size: 1.1rem; margin: .5rem 0 .8rem; }

.st-key-nav button { height: 92px; border-radius: 16px; justify-content: flex-start; text-align: left; padding: 0 1.5rem;
  border: 1px solid rgba(255,255,255,.22); background: rgba(255,255,255,.08); color: #fff; transition: background .15s, transform .15s; }
.st-key-nav button:hover { background: rgba(255,255,255,.16); border-color: #fff; color: #fff; transform: translateY(-2px); }
.st-key-nav button[kind=primary] { background: #fff; border-color: #fff; color: var(--ink); box-shadow: 0 10px 28px rgba(4,30,28,.28); }
.st-key-nav button p { font-size: .98rem; line-height: 1.4; }
.st-key-nav button strong { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.35rem; font-weight: 700; }
.st-key-nav button[kind=primary] strong { color: var(--hot); }
.st-key-nav button > div { justify-content: flex-start; }

.st-key-panel { background: #fff; border-radius: 20px; padding: 1.8rem; box-shadow: 0 12px 40px rgba(4,30,28,.13); }
.st-key-go button { height: 54px; border-radius: 12px; background: var(--hot); border-color: var(--hot); color: #fff; }
.st-key-go button:hover { background: #c94520; border-color: #c94520; color: #fff; }
.st-key-go button p { font-size: 1.1rem; font-weight: 700; }
.stDownloadButton button { border-radius: 12px; }

.wall { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.wall div { position: relative; aspect-ratio: 1; border-radius: 14px; overflow: hidden; animation: pop .4s both; }
.wall img, .shot img { width: 100% !important; max-width: none !important; height: 100%; object-fit: cover; margin: 0 !important; border-radius: 0 !important; display: block; transition: transform .25s; }
.wall div:hover img { transform: scale(1.14); }
.wall span { position: absolute; left: 8px; bottom: 8px; background: rgba(8,38,36,.82); color: #fff; font-size: .78rem; padding: 2px 9px; border-radius: 99px; }
@keyframes pop { from { opacity: 0; transform: scale(.9); } }

[data-testid=stFileUploaderDropzone] { min-height: 104px; border: 2px dashed #9dbab4; border-radius: 16px; background: var(--pale); }
[data-testid=stFileUploaderDropzone]:hover { border-color: var(--hot); }
.shot { position: relative; border-radius: 16px; overflow: hidden; background: var(--pale); }
.shot img { height: auto; max-height: 420px; object-fit: contain; }
.shot::after { content: ""; position: absolute; left: 0; right: 0; height: 70px; top: -80px; animation: scan 1.1s ease-in-out 1;
  background: linear-gradient(180deg, transparent, rgba(228,87,46,.55)); }
@keyframes scan { from { top: -80px; } to { top: 100%; } }

.result { text-align: center; padding: .4rem 0; }
.dial { position: relative; width: 230px; margin: 0 auto; }
.dial svg { display: block; width: 100%; transform: rotate(-90deg); }
.dial .arc { animation: draw 1s ease-out; }
@keyframes draw { from { stroke-dasharray: 0 100; } }
.dial div { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; }
.dial b { font-family: 'Bricolage Grotesque', sans-serif; font-size: 3.1rem; font-weight: 800; line-height: 1; }
.dial small { color: var(--mute); font-size: .95rem; margin-top: 4px; }
.verdict { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.9rem; margin-top: 1rem; }
.why { color: var(--mute); max-width: 38ch; margin: .3rem auto 0; }
.ai { color: var(--ai); } .real { color: var(--real); } .unsure { color: var(--unsure); }
.empty { min-height: 330px; border-radius: 16px; background: var(--pale); color: var(--mute); display: flex; align-items: center; justify-content: center; text-align: center; padding: 2rem; font-size: 1.05rem; }
.fine { color: var(--mute); font-size: .9rem; border-top: 1px solid var(--line); padding-top: .9rem; margin-top: .4rem; }
@media (max-width: 640px) { .brand { font-size: 2.1rem; } .wall { grid-template-columns: repeat(3, 1fr); gap: 8px; } .st-key-panel { padding: 1.1rem; }
  .st-key-nav button { height: 74px; } .stApp { background: linear-gradient(180deg, var(--deeper) 0, var(--deep) 400px, #e3ece9 400px); } }
@media (prefers-reduced-motion: reduce) { .wall div, .dial .arc, .shot::after { animation: none; } .wall img, .st-key-nav button { transition: none; } }
</style>
"""


def apply_theme():
    """Set the colours from here, so no extra config file is needed."""
    try:
        if st_config.get_option("theme.primaryColor") != THEME["primaryColor"]:
            for k, v in THEME.items():
                st_config.set_option(f"theme.{k}", v)
            st.rerun()
    except (RuntimeError, AttributeError):
        pass        # the page still works, just with Streamlit's own widget colours


# ---------- helpers ----------
@st.cache_resource(show_spinner="Loading the models...")
def load_models():
    return Models(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pt"))


def png(im):
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def img_tag(im, alt):
    return f'<img alt="{html.escape(alt, quote=True)}" src="data:image/png;base64,{base64.b64encode(png(im)).decode()}">'


def as_zip(images, names):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for i, (im, name) in enumerate(zip(images, names)):
            z.writestr(f"{name}_{i:02d}.png", png(im))
    return b.getvalue()


def judge(p):
    if p >= 0.7:
        return "ai", "Looks AI-generated", "It has patterns like the AI images the detector learned from."
    if p <= 0.3:
        return "real", "Looks real", "No sign of the AI patterns the detector knows."
    return "unsure", "Not sure", "The signals are mixed, so don't rely on this result."


# ---------- 1. image generator ----------
def generator_page():
    controls, canvas = st.columns([1, 2], gap="large")
    with controls:
        choice = st.selectbox("What should it draw?", ["A mix of everything"] + [c.capitalize() for c in CLASSES])
        style = st.radio("Style", list(STYLES))
        n = st.select_slider("Number of images", [4, 8, 12, 16, 20], value=12)
        go = st.button("Generate", type="primary", width="stretch", key="go")
    if go or "images" not in st.session_state:
        k = None if choice.startswith("A mix") else CLASSES.index(choice.lower())
        st.session_state.images = models.generate(STYLES[style], k, n)
        st.session_state.names = [CLASSES[i % 10 if k is None else k] for i in range(n)]
    images, names = st.session_state.images, st.session_state.names
    with canvas:
        st.markdown('<div class="wall">' + "".join(
            f'<div style="animation-delay:{i * 30}ms">{img_tag(im.resize((192, 192), Image.BICUBIC), "generated " + name)}<span>{name}</span></div>'
            for i, (im, name) in enumerate(zip(images, names))) + "</div>", unsafe_allow_html=True)
    with controls:
        st.download_button("Download images", as_zip(images, names), "generated_images.zip", "application/zip", width="stretch")


# ---------- 2. image detector ----------
def detector_page():
    left, right = st.columns(2, gap="large")
    with left:
        up = st.file_uploader("Upload your image", type=["png", "jpg", "jpeg", "webp", "bmp"])
    im = p = None
    if up:
        try:
            im = Image.open(up)
            im.load()
            p, _ = models.ai_probability(im)
        except Exception:
            left.error("That file could not be opened as an image.")
    if p is None:
        right.markdown('<div class="empty">Your result will appear here.</div>', unsafe_allow_html=True)
    else:
        view = ImageOps.contain(ImageOps.exif_transpose(im).convert("RGB"), (800, 800), Image.BICUBIC)
        left.markdown(f'<div class="shot">{img_tag(view, up.name)}</div>', unsafe_allow_html=True)
        kind, title, why = judge(p)
        right.markdown(
            f'<div class="result"><div class="dial {kind}"><svg viewBox="0 0 36 36" aria-hidden="true">'
            '<circle cx="18" cy="18" r="15.9" fill="none" stroke="#e3ece9" stroke-width="3.2"/>'
            f'<circle class="arc" cx="18" cy="18" r="15.9" fill="none" stroke="currentColor" stroke-width="3.2" pathLength="100" '
            f'stroke-dasharray="{p * 100:.1f} 100"/></svg><div><b>{p:.0%}</b><small>AI score</small></div></div>'
            f'<div class="verdict {kind}">{title}</div><div class="why">{why}</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="fine">An estimate, not proof. It is only reliable for this generator and Stable Diffusion v1.4, '
                "and can miss images from Midjourney, ChatGPT and other tools.</div>", unsafe_allow_html=True)


# ---------- page ----------
def go_to(page):
    st.session_state.page = page


st.set_page_config(page_title="AI Image Studio", page_icon="🎨", layout="wide")
apply_theme()
st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="brand">AI Image Studio</div><div class="lead">Create images with AI, or find out if one is real.</div>',
            unsafe_allow_html=True)
models = load_models()
page = st.session_state.setdefault("page", "generator")
with st.container(key="nav"):
    a, b = st.columns(2)
    a.button("**Image generator**  \nDraw new pictures", on_click=go_to, args=("generator",), width="stretch",
             type="primary" if page == "generator" else "secondary")
    b.button("**Image detector**  \nCheck if a picture is real or AI", on_click=go_to, args=("detector",), width="stretch",
             type="primary" if page == "detector" else "secondary")
with st.container(key="panel"):
    if page == "generator":
        generator_page()
    else:
        detector_page()
