"""
Large Class Risk Checker (Streamlit)

Jalankan:  streamlit run app.py
File yang harus ada di folder yang sama: model_largeclass.joblib
"""
import ast
import base64
import math
from html import escape
from pathlib import Path

import joblib
import pandas as pd

# Ambang risiko (usulan, boleh diubah kelompok)
AMBANG_RENDAH = 0.30
AMBANG_TINGGI = 0.70

# Ubah jadi True kalau mau menampilkan kembali halaman Materi Probstat
TAMPILKAN_MATERI = True

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model_largeclass.joblib"

# Informasi halaman Credit (silakan isi nama, peran, dan link GitHub masing-masing)
NAMA_KELOMPOK = "Entropy"
ANGGOTA_KELOMPOK = [
    {
        "nama": "Ikhsan Nurul Haq",
        "peran": "AI-Assisted Developer",
        "foto": "1.png",
        "github": "https://github.com/sannhaq",  # ganti dengan link GitHub
    },
    {
        "nama": "Bintang Kurniawan",
        "peran": "Project Ideation & Research",
        "foto": "2.png",
        "github": "https://github.com/Velxshi",  # ganti dengan link GitHub
    },
    {
        "nama": "Muhammad Nawwaf Yazid Ikromi",
        "peran": "Quality Assurance Engineer",
        "foto": "3.png",
        "github": "https://github.com/Zidikromi",  # ganti dengan link GitHub
    },
    {
        "nama": "Dr. Muh. Asriadi AM, S.Pd., M.Pd.",
        "peran": "Dosen Pengampu Mata Kuliah",
        "foto": "4.png",
        "github": "",  # ganti dengan link GitHub
    },
]

# Palet warna
# core     : kuning #FFE867, navy #10316B, biru #0B409C, background #F2F7FF
# neutral  : #4B4B4B (teks), #AFAFAF (garis/redup), #FFFFFF
# secondary: merah #FF4B4B, oranye #FF7F11, hijau #23C22E (dipakai untuk level risiko)
WARNA_RISIKO = {"Rendah": "#23C22E", "Sedang": "#FF7F11", "Tinggi": "#FF4B4B"}


# ---------------------------------------------------------------- logika
def muat_model():
    paket = joblib.load(MODEL_PATH)
    return paket["model"], paket["fitur"]


def hitung_metrik(kode: str) -> dict:
    """Hitung metrik dari potongan kode memakai radon.
    Mengembalikan dict: loc, comments, difficulty."""
    from radon.raw import analyze
    from radon.metrics import h_visit

    raw = analyze(kode)
    try:
        difficulty = float(h_visit(kode).total.difficulty)
    except Exception:
        difficulty = 0.0  # kode tidak bisa diparse untuk Halstead
    return {"loc": int(raw.loc), "comments": int(raw.comments), "difficulty": difficulty}


def pecah_per_class(kode: str):
    """Pecah kode menjadi daftar (nama_class, source). Kosong jika tidak ada class."""
    pohon = ast.parse(kode)
    hasil = []
    for node in pohon.body:
        if isinstance(node, ast.ClassDef):
            segmen = ast.get_source_segment(kode, node)
            if segmen:
                hasil.append((node.name, segmen))
    return hasil


def prediksi(model, fitur, metrik: dict) -> float:
    data = pd.DataFrame([[metrik[f] for f in fitur]], columns=fitur)
    return float(model.predict_proba(data)[0, 1])


def kategori(p: float):
    if p < AMBANG_RENDAH:
        return "Rendah", "Class ini kemungkinan besar masih wajar ukurannya."
    if p < AMBANG_TINGGI:
        return "Sedang", ("Mulai membesar. Cek apakah ada method yang bisa dipisah "
                          "atau tanggung jawab yang bisa dipindah ke class lain.")
    return "Tinggi", ("Sangat mungkin Large Class. Pertimbangkan memecah class menjadi "
                      "beberapa class dengan satu tanggung jawab masing-masing.")


def _metrik_skala(metrik: dict, loc_baru: int) -> dict:
    """Perkirakan metrik class hasil pecahan secara proporsional terhadap loc."""
    loc_awal = max(int(metrik["loc"]), 1)
    rasio = loc_baru / loc_awal
    return {
        "loc": int(loc_baru),
        "comments": int(round(metrik["comments"] * rasio)),
        "difficulty": round(float(metrik["difficulty"]) * (rasio ** 0.5), 2),
    }


def hitung_rekomendasi(model, fitur, metrik: dict, p: float) -> dict | None:
    """Jika risiko Tinggi (>= AMBANG_TINGGI), hitung rekomendasi pemecahan class
    agar tiap class hasil pecahan turun ke kategori Rendah (< AMBANG_RENDAH)."""
    if p < AMBANG_TINGGI:
        return None

    loc_awal = int(metrik["loc"])
    # Binary search: cari loc maksimum yang peluangnya sudah masuk kategori Rendah
    kiri, kanan, batas_aman = 1, max(1, loc_awal - 1), 1
    while kiri <= kanan:
        tengah = (kiri + kanan) // 2
        if prediksi(model, fitur, _metrik_skala(metrik, tengah)) < AMBANG_RENDAH:
            batas_aman = tengah
            kiri = tengah + 1
        else:
            kanan = tengah - 1

    jml_class = max(2, math.ceil(loc_awal / max(batas_aman, 1)))
    while prediksi(model, fitur, _metrik_skala(metrik, math.ceil(loc_awal / jml_class))) >= AMBANG_RENDAH:
        jml_class += 1

    loc_per_class = math.ceil(loc_awal / jml_class)
    p_baru = prediksi(model, fitur, _metrik_skala(metrik, loc_per_class))
    baris_dipisah = max(1, loc_awal - batas_aman)

    return {
        "batas_aman": batas_aman,
        "baris_dipisah": baris_dipisah,
        "jml_class": jml_class,
        "loc_per_class": loc_per_class,
        "p_baru": p_baru,
    }


# ---------------------------------------------------------------- gaya
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Baloo+Bhai+2:wght@500;600;700;800&family=Fredoka:wght@400;500;600;700&display=swap');
@import url('https://api.fontshare.com/v2/css?f[]=amulya@400,500,700&display=swap');

:root {
  /* core */
  --c-kuning: #FFE867;
  --c-navy: #10316B;
  --c-biru: #0B409C;
  --c-bg: #F2F7FF;
  /* neutral */
  --c-teks: #4B4B4B;
  --c-abu: #AFAFAF;
  --c-putih: #FFFFFF;
  /* secondary */
  --c-merah: #FF4B4B;
  --c-oranye: #FF7F11;
  --c-hijau: #23C22E;

  /* font */
  --font-display: 'Baloo Bhai 2', 'Fredoka', system-ui, sans-serif;  /* judul */
  --font-ui: 'Fredoka', 'Baloo Bhai 2', system-ui, sans-serif;       /* label, tombol, badge */
  --font-body: 'Amulya', system-ui, sans-serif;                       /* isi */
  --font-code: ui-monospace, SFMono-Regular, Consolas, monospace;

  /* skala golden ratio: tiap langkah = langkah sebelumnya x 1.618 */
  --fs--1: 0.618rem;  /* ~9.9px  */
  --fs-0: 1rem;       /* 16px    */
  --fs-1: 1.618rem;   /* ~25.9px */
  --fs-2: 2.618rem;   /* ~41.9px */
  --fs-3: 4.236rem;   /* ~67.8px */
  --lh: 1.1;          /* line-height = 1.1 x font-size */

  /* spasi ikut skala yang sama */
  --sp-1: 0.618rem;
  --sp-2: 1rem;
  --sp-3: 1.618rem;
  --sp-4: 2.618rem;

  /* pixel */
  --px: 4px;
  --bayang: rgba(16, 49, 107, 0.28);
}

/* ---------- dasar ---------- */
.stApp {
  background-color: var(--c-bg);
  background-image:
    linear-gradient(rgba(11, 64, 156, .07) 2px, transparent 2px),
    linear-gradient(90deg, rgba(11, 64, 156, .07) 2px, transparent 2px);
  background-size: 32px 32px;
  color: var(--c-teks);
}
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: var(--sp-4); padding-bottom: var(--sp-4); max-width: 1080px; }
::selection { background: var(--c-kuning); color: var(--c-navy); }

/* font body + line-height 1.1 untuk semua teks (ikon Material dikecualikan) */
.stApp,
.stApp :where(p, li, span:not([data-testid="stIconMaterial"]), label, div, input,
              button, small, b, strong, em, a, td, th) {
  font-family: var(--font-body);
  line-height: var(--lh);
}
.stApp :where(code, pre, pre *, textarea) { font-family: var(--font-code); line-height: var(--lh); }
.stApp :where(p) { font-size: var(--fs-0); }

/* judul: Baloo Bhai 2 */
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {
  font-family: var(--font-display); line-height: var(--lh);
  color: var(--c-navy); font-weight: 800; letter-spacing: 0;
}
.stApp :where(h1, h2, h3, h4, h5, h6) :where(*:not([data-testid="stIconMaterial"])) { font-family: inherit; }
.stApp h1 { font-size: var(--fs-3); }
.stApp h2 { font-size: var(--fs-2); }
.stApp h3, .stApp h4 { font-size: var(--fs-1); }
.stApp h5, .stApp h6 { font-size: var(--fs-0); }

/* label widget: Fredoka */
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {
  font-family: var(--font-ui); font-weight: 600; font-size: var(--fs-0); color: var(--c-navy);
}
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p { font-size: var(--fs-0); color: var(--c-teks); opacity: .85; }

/* ---------- widget streamlit, gaya pixel ---------- */
/* tombol */
.stButton > button,
.stFormSubmitButton > button {
  font-family: var(--font-ui); font-weight: 700; font-size: var(--fs-0);
  text-transform: uppercase; letter-spacing: .08em; line-height: var(--lh);
  color: var(--c-navy); background: var(--c-kuning);
  border: 0; border-radius: 0; margin: var(--px);
  padding: var(--sp-1) var(--sp-3);
  box-shadow:
    0 calc(-1 * var(--px)) 0 0 var(--c-navy), 0 var(--px) 0 0 var(--c-navy),
    calc(-1 * var(--px)) 0 0 0 var(--c-navy), var(--px) 0 0 0 var(--c-navy),
    8px 8px 0 0 var(--c-navy);
  transition: transform .1s steps(2), box-shadow .1s steps(2);
}
.stButton > button *, .stFormSubmitButton > button * {
  font-family: inherit; font-size: inherit; font-weight: inherit; color: inherit; line-height: inherit;
}
.stButton > button:hover,
.stFormSubmitButton > button:hover {
  color: var(--c-navy); background: var(--c-kuning); border: 0;
  transform: translate(-4px, -4px);
  box-shadow:
    0 calc(-1 * var(--px)) 0 0 var(--c-navy), 0 var(--px) 0 0 var(--c-navy),
    calc(-1 * var(--px)) 0 0 0 var(--c-navy), var(--px) 0 0 0 var(--c-navy),
    12px 12px 0 0 var(--c-navy);
}
.stButton > button:active,
.stFormSubmitButton > button:active {
  color: var(--c-navy); background: var(--c-kuning);
  transform: translate(8px, 8px);
  box-shadow:
    0 calc(-1 * var(--px)) 0 0 var(--c-navy), 0 var(--px) 0 0 var(--c-navy),
    calc(-1 * var(--px)) 0 0 0 var(--c-navy), var(--px) 0 0 0 var(--c-navy);
}
.stButton > button:focus-visible,
.stFormSubmitButton > button:focus-visible { outline: 3px dashed var(--c-biru); outline-offset: 8px; }

/* input teks, text area, number input */
.stApp [data-baseweb="textarea"],
.stApp [data-testid="stNumberInputContainer"],
.stApp [data-baseweb="input"] {
  border: 3px solid var(--c-navy) !important; border-radius: 0 !important;
  background: var(--c-putih); box-shadow: 4px 4px 0 0 var(--bayang);
}
.stApp [data-baseweb="input"] [data-baseweb="input"] { border: 0 !important; box-shadow: none; }
.stApp [data-baseweb="textarea"]:focus-within,
.stApp [data-testid="stNumberInputContainer"]:focus-within {
  border-color: var(--c-biru) !important; box-shadow: 4px 4px 0 0 var(--c-kuning);
}
.stApp [data-baseweb="textarea"] textarea::placeholder { color: var(--c-abu); }
.stApp [data-testid="stNumberInputContainer"] button { border-radius: 0; }

/* upload file */
[data-testid="stFileUploaderDropzone"] {
  background: var(--c-putih); border: 3px dashed var(--c-navy); border-radius: 0;
}
[data-testid="stFileUploaderDropzone"] button {
  font-family: var(--font-ui); font-weight: 600; border-radius: 0;
  color: var(--c-putih); background: var(--c-biru); border: 0;
  box-shadow: 4px 4px 0 0 var(--c-navy);
}
[data-testid="stFileUploaderDropzone"] button:hover { color: var(--c-navy); background: var(--c-kuning); }

/* tab */
.stTabs [data-baseweb="tab-list"] { gap: var(--sp-2); padding: var(--px) var(--px) var(--sp-1); }
.stTabs button[data-baseweb="tab"] {
  font-family: var(--font-ui); font-weight: 600; font-size: var(--fs-0);
  color: var(--c-navy); background: var(--c-putih);
  padding: var(--sp-1) var(--sp-2); border-radius: 0; margin: var(--px);
  box-shadow:
    0 calc(-1 * var(--px)) 0 0 var(--c-navy), 0 var(--px) 0 0 var(--c-navy),
    calc(-1 * var(--px)) 0 0 0 var(--c-navy), var(--px) 0 0 0 var(--c-navy);
}
.stTabs button[data-baseweb="tab"] * { font-family: inherit; font-size: inherit; font-weight: inherit; }
.stTabs button[data-baseweb="tab"][aria-selected="true"] {
  background: var(--c-kuning);
  box-shadow:
    0 calc(-1 * var(--px)) 0 0 var(--c-navy), 0 var(--px) 0 0 var(--c-navy),
    calc(-1 * var(--px)) 0 0 0 var(--c-navy), var(--px) 0 0 0 var(--c-navy),
    6px 6px 0 0 var(--c-navy);
}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* alert, tabel */
[data-testid="stAlertContainer"] { border-radius: 0; box-shadow: 4px 4px 0 0 var(--bayang); }
[data-testid="stDataFrame"] {
  background: var(--c-putih); margin: var(--px);
  box-shadow:
    0 calc(-1 * var(--px)) 0 0 var(--c-navy), 0 var(--px) 0 0 var(--c-navy),
    calc(-1 * var(--px)) 0 0 0 var(--c-navy), var(--px) 0 0 0 var(--c-navy);
}

/* ---------- header ---------- */
.lc-hero {
  position: relative; overflow: hidden;
  padding: var(--sp-3) var(--sp-3); margin: var(--px) var(--px) var(--sp-3);
  background-color: var(--c-biru);
  background-image:
    linear-gradient(rgba(255, 255, 255, .06) 2px, transparent 2px),
    linear-gradient(90deg, rgba(255, 255, 255, .06) 2px, transparent 2px);
  background-size: 16px 16px;
  box-shadow:
    0 calc(-1 * var(--px)) 0 0 var(--c-navy), 0 var(--px) 0 0 var(--c-navy),
    calc(-1 * var(--px)) 0 0 0 var(--c-navy), var(--px) 0 0 0 var(--c-navy),
    10px 10px 0 0 var(--c-kuning);
}
/* tumpukan blok pixel sebagai ornamen */
.lc-hero::after {
  content: ""; position: absolute; right: 88px; bottom: 72px; width: 16px; height: 16px;
  background: var(--c-kuning);
  box-shadow:
    16px 0 0 var(--c-kuning), 32px 0 0 var(--c-kuning),
    32px -16px 0 var(--c-kuning),
    -16px 32px 0 rgba(255,255,255,.85), 0 32px 0 rgba(255,255,255,.85),
    32px 32px 0 var(--c-hijau), 48px 32px 0 var(--c-hijau), 48px 16px 0 var(--c-hijau),
    -32px 48px 0 var(--c-oranye), -16px 48px 0 var(--c-oranye),
    0 48px 0 var(--c-merah), 16px 48px 0 var(--c-merah), 16px 32px 0 var(--c-merah),
    48px 48px 0 rgba(255,255,255,.85), 64px 48px 0 rgba(255,255,255,.85);
}
.lc-eyebrow {
  display: inline-block; margin-bottom: var(--sp-1);
  padding: 6px 10px; background: var(--c-kuning); color: var(--c-navy);
  font-family: var(--font-ui); font-size: var(--fs--1); font-weight: 700;
  letter-spacing: .16em; text-transform: uppercase; line-height: var(--lh);
  box-shadow: 4px 4px 0 0 var(--c-navy);
}
.stApp .lc-hero h1 {
  margin: 0; padding: 0; max-width: 72%;
  font-family: var(--font-display); font-size: var(--fs-2); line-height: var(--lh);
  color: var(--c-putih); text-shadow: 4px 4px 0 var(--c-navy);
}
.lc-hero p {
  margin: var(--sp-1) 0 0; max-width: 62%;
  font-size: var(--fs-0); color: var(--c-bg); opacity: .92;
}
@media (max-width: 640px) {
  .lc-hero::after { display: none; }
  .stApp .lc-hero h1, .lc-hero p { max-width: 100%; }
}

/* ---------- kartu hasil ---------- */
.lc-card {
  background: var(--c-putih);
  padding: var(--sp-3); margin: var(--sp-2) var(--px) var(--sp-3);
  box-shadow:
    0 calc(-1 * var(--px)) 0 0 var(--c-navy), 0 var(--px) 0 0 var(--c-navy),
    calc(-1 * var(--px)) 0 0 0 var(--c-navy), var(--px) 0 0 0 var(--c-navy),
    8px 8px 0 0 var(--bayang);
}
.lc-head { display: flex; justify-content: space-between; align-items: center; gap: var(--sp-1); flex-wrap: wrap; }
.lc-name {
  font-family: var(--font-ui); font-weight: 600; font-size: var(--fs-1);
  line-height: var(--lh); color: var(--c-navy); word-break: break-word;
}
.lc-badge {
  display: inline-flex; align-items: center; padding: 6px var(--sp-2); margin: var(--px);
  font-family: var(--font-ui); font-size: var(--fs-0); font-weight: 700; line-height: var(--lh);
  text-transform: uppercase; letter-spacing: .08em;
  color: var(--c-navy); background: var(--c, var(--c-abu));
  box-shadow:
    0 calc(-1 * var(--px)) 0 0 var(--c-navy), 0 var(--px) 0 0 var(--c-navy),
    calc(-1 * var(--px)) 0 0 0 var(--c-navy), var(--px) 0 0 0 var(--c-navy);
}
.lc-main { display: flex; align-items: flex-end; gap: var(--sp-3); margin-top: var(--sp-2); flex-wrap: wrap; }
.lc-prob-label {
  font-family: var(--font-ui); font-size: var(--fs-0); font-weight: 500;
  color: var(--c-teks); margin-bottom: var(--sp-1);
}
.lc-prob {
  font-family: var(--font-display); font-size: var(--fs-3); font-weight: 800;
  line-height: var(--lh); text-shadow: 4px 4px 0 var(--c-navy);
  font-variant-numeric: tabular-nums;
}
/* bar bersegmen ala health bar */
.lc-bar {
  position: relative; height: var(--sp-3); margin: var(--sp-3) var(--px) var(--sp-1);
  background: var(--c-bg);
  box-shadow:
    0 calc(-1 * var(--px)) 0 0 var(--c-navy), 0 var(--px) 0 0 var(--c-navy),
    calc(-1 * var(--px)) 0 0 0 var(--c-navy), var(--px) 0 0 0 var(--c-navy);
}
.lc-bar > span {
  display: block; height: 100%;
  background:
    repeating-linear-gradient(90deg, transparent 0 12px, var(--c-putih) 12px 16px),
    var(--c, var(--c-abu));
  transform-origin: left center; animation: lc-grow .9s steps(12) .25s both;
}
.lc-scale {
  display: flex; justify-content: space-between; margin: 0 var(--px);
  font-family: var(--font-ui); font-size: var(--fs--1); font-weight: 600;
  letter-spacing: .08em; color: var(--c-teks);
}
.lc-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: var(--sp-2); margin-top: var(--sp-3); }
.lc-stat {
  background: var(--c-bg); padding: var(--sp-1) var(--sp-2); margin: var(--px);
  box-shadow:
    0 calc(-1 * var(--px)) 0 0 var(--c-abu), 0 var(--px) 0 0 var(--c-abu),
    calc(-1 * var(--px)) 0 0 0 var(--c-abu), var(--px) 0 0 0 var(--c-abu);
}
.lc-stat small {
  display: block; margin-bottom: 6px;
  font-family: var(--font-ui); font-size: var(--fs--1); font-weight: 700;
  letter-spacing: .14em; text-transform: uppercase; color: var(--c-teks);
}
.lc-stat b {
  font-family: var(--font-display); font-size: var(--fs-1); font-weight: 800;
  color: var(--c-navy); font-variant-numeric: tabular-nums;
}
.lc-saran {
  margin-top: var(--sp-3); padding: var(--sp-2) var(--sp-2) var(--sp-2) var(--sp-3);
  position: relative; font-size: var(--fs-0); color: var(--c-teks);
  background: var(--c-bg); border-left: 8px solid var(--c, var(--c-abu));
}
.lc-saran::before {
  content: ""; position: absolute; left: 8px; top: calc(var(--sp-2) + 2px);
  width: 4px; height: 4px; background: var(--c-navy);
  box-shadow: 4px 4px 0 var(--c-navy), 0 8px 0 var(--c-navy);  /* panah pixel kecil */
}
.lc-rekom {
  margin: var(--sp-2) var(--px) 0; padding: var(--sp-2);
  background: var(--c-bg);
  box-shadow:
    0 calc(-1 * var(--px)) 0 0 var(--c-navy), 0 var(--px) 0 0 var(--c-navy),
    calc(-1 * var(--px)) 0 0 0 var(--c-navy), var(--px) 0 0 0 var(--c-navy);
  animation: lc-rise .5s steps(4) .4s both;
}
.lc-rekom-title {
  display: inline-block; margin-bottom: var(--sp-1); padding: 4px 8px;
  background: var(--c-kuning); color: var(--c-navy);
  font-family: var(--font-ui); font-size: var(--fs--1); font-weight: 700;
  letter-spacing: .12em; text-transform: uppercase;
  box-shadow: 3px 3px 0 0 var(--c-navy);
}
.lc-rekom-desc { margin: var(--sp-1) 0 var(--sp-2); font-size: var(--fs-0); color: var(--c-teks); }
.lc-rekom-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: var(--sp-2);
}
.lc-rekom-item {
  background: var(--c-putih); padding: var(--sp-1) var(--sp-2); margin: var(--px);
  box-shadow:
    0 calc(-1 * var(--px)) 0 0 var(--c-biru), 0 var(--px) 0 0 var(--c-biru),
    calc(-1 * var(--px)) 0 0 0 var(--c-biru), var(--px) 0 0 0 var(--c-biru);
}
.lc-rekom-item small {
  display: block; margin-bottom: 6px;
  font-family: var(--font-ui); font-size: var(--fs--1); font-weight: 700;
  letter-spacing: .12em; text-transform: uppercase; color: var(--c-teks);
}
.lc-rekom-item b {
  display: block; font-family: var(--font-display); font-size: var(--fs-1);
  font-weight: 800; color: var(--c-navy); font-variant-numeric: tabular-nums;
}
.lc-rekom-item span {
  display: block; margin-top: 4px; font-size: var(--fs--1); font-family: var(--font-ui);
  font-weight: 600; color: var(--c-hijau);
}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
  background-color: var(--c-navy);
  border-right: var(--px) solid var(--c-kuning);
}
[data-testid="stSidebar"] :where(p, li, span:not([data-testid="stIconMaterial"]), label, div, b, strong) {
  color: var(--c-putih);
}
.stApp [data-testid="stSidebar"] h4 { color: var(--c-kuning); font-size: var(--fs-1); text-shadow: 3px 3px 0 var(--c-biru); }
[data-testid="stSidebar"] code {
  color: var(--c-kuning); background: var(--c-biru); border-radius: 0; padding: 2px 6px;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: var(--c-abu); opacity: 1; }
[data-testid="stSidebar"] hr {
  border: 0; height: var(--px);
  background: repeating-linear-gradient(90deg, var(--c-kuning) 0 8px, transparent 8px 16px);
}
.lc-legend { display: flex; flex-direction: column; gap: var(--sp-2); margin: var(--sp-1) 0; }
.lc-legend div { display: flex; gap: var(--sp-1); align-items: flex-start; font-size: var(--fs-0); }
.lc-legend b { font-family: var(--font-ui); font-weight: 700; }
.lc-dot {
  width: 12px; height: 12px; margin-top: 2px; flex-shrink: 0; background: var(--c);
  box-shadow: 0 0 0 2px var(--c-putih);
}
/* navigasi halaman di sidebar */
[data-testid="stSidebarNav"] { padding-top: var(--sp-2); }
[data-testid="stSidebarNavLink"] {
  border-radius: 0 !important; margin: 6px var(--sp-1);
  padding: var(--sp-1) var(--sp-2) !important;
  font-family: var(--font-ui); font-weight: 700;
  border: 2px solid rgba(255, 232, 103, 0.35);
  transition: transform .1s steps(2), background .1s steps(2);
}
[data-testid="stSidebarNavLink"]:hover {
  background: var(--c-biru) !important; border-color: var(--c-kuning);
  transform: translate(-2px, -2px);
}
[data-testid="stSidebarNavLink"][aria-current="page"] {
  background: var(--c-kuning) !important; border-color: var(--c-kuning);
  box-shadow: 4px 4px 0 0 var(--c-biru);
}
[data-testid="stSidebarNavLink"][aria-current="page"] span {
  color: var(--c-navy) !important; font-family: var(--font-ui); font-weight: 700;
}

/* ---------- halaman credit ---------- */
.lc-team {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: var(--sp-3); margin: var(--sp-3) var(--px) var(--sp-2);
}
.stApp .lc-member {
  display: flex; flex-direction: column; text-decoration: none;
  background: var(--c-putih); padding: var(--sp-2); margin: var(--px);
  color: var(--c-teks);
  box-shadow:
    0 calc(-1 * var(--px)) 0 0 var(--c-navy), 0 var(--px) 0 0 var(--c-navy),
    calc(-1 * var(--px)) 0 0 0 var(--c-navy), var(--px) 0 0 0 var(--c-navy),
    8px 8px 0 0 var(--c-navy);
  transition: transform .12s steps(2), box-shadow .12s steps(2);
  animation: lc-rise .5s steps(4) backwards;
}
.stApp a.lc-member:hover {
  text-decoration: none;
  transform: translate(-4px, -4px);
  box-shadow:
    0 calc(-1 * var(--px)) 0 0 var(--c-navy), 0 var(--px) 0 0 var(--c-navy),
    calc(-1 * var(--px)) 0 0 0 var(--c-navy), var(--px) 0 0 0 var(--c-navy),
    12px 12px 0 0 var(--c-kuning);
}
.stApp a.lc-member:active {
  transform: translate(6px, 6px);
  box-shadow:
    0 calc(-1 * var(--px)) 0 0 var(--c-navy), 0 var(--px) 0 0 var(--c-navy),
    calc(-1 * var(--px)) 0 0 0 var(--c-navy), var(--px) 0 0 0 var(--c-navy);
}
.lc-member-photo {
  position: relative; width: 100%; aspect-ratio: 1 / 1; overflow: hidden;
  background: var(--c-bg); margin-bottom: var(--sp-2);
  border: var(--px) solid var(--c-navy);
}
.lc-member-photo img {
  width: 100%; height: 100%; object-fit: cover; object-position: center top; display: block;
}
.lc-member-num {
  position: absolute; top: 8px; left: 8px; padding: 4px 8px;
  background: var(--c-kuning); color: var(--c-navy);
  font-family: var(--font-ui); font-size: var(--fs--1); font-weight: 700;
  letter-spacing: .1em; box-shadow: 3px 3px 0 0 var(--c-navy);
}
.lc-member-name {
  font-family: var(--font-display); font-size: var(--fs-1); font-weight: 800;
  color: var(--c-navy); margin-bottom: 6px;
}
.lc-member-role {
  font-family: var(--font-body); font-size: var(--fs-0); color: var(--c-teks);
  margin-bottom: var(--sp-2); flex: 1;
}
.lc-member-cta {
  display: inline-flex; align-items: center; justify-content: center; gap: 8px;
  padding: var(--sp-1) var(--sp-2); background: var(--c-biru); color: var(--c-putih);
  font-family: var(--font-ui); font-size: var(--fs-0); font-weight: 700;
  letter-spacing: .06em; text-transform: uppercase;
  box-shadow: 4px 4px 0 0 var(--c-navy);
  transition: background .1s steps(2), color .1s steps(2);
}
.stApp a.lc-member:hover .lc-member-cta {
  background: var(--c-kuning); color: var(--c-navy);
}

/* ---------- halaman materi probstat ---------- */
.lc-topic {
  background: var(--c-putih); padding: var(--sp-3); margin: var(--sp-2) var(--px) var(--sp-3);
  box-shadow:
    0 calc(-1 * var(--px)) 0 0 var(--c-navy), 0 var(--px) 0 0 var(--c-navy),
    calc(-1 * var(--px)) 0 0 0 var(--c-navy), var(--px) 0 0 0 var(--c-navy),
    8px 8px 0 0 var(--bayang);
  animation: lc-rise .5s steps(4) backwards;
}
.lc-topic-head {
  display: flex; align-items: center; gap: var(--sp-1); flex-wrap: wrap;
  margin-bottom: var(--sp-2);
}
.lc-topic-num {
  padding: 6px 10px; background: var(--c-kuning); color: var(--c-navy);
  font-family: var(--font-ui); font-size: var(--fs--1); font-weight: 700;
  letter-spacing: .12em; box-shadow: 4px 4px 0 0 var(--c-navy);
}
.lc-topic-title {
  font-family: var(--font-display); font-size: var(--fs-1); font-weight: 800;
  color: var(--c-navy); margin: 0;
}
.lc-topic ul { margin: var(--sp-1) 0 0; padding-left: var(--sp-3); }
.lc-topic li { margin-bottom: var(--sp-1); font-size: var(--fs-0); color: var(--c-teks); }
.lc-topic li b { font-family: var(--font-ui); color: var(--c-navy); }
.lc-formula {
  margin: var(--sp-2) 0 var(--sp-1); padding: var(--sp-1) var(--sp-2);
  background: var(--c-bg); border-left: 8px solid var(--c-biru);
  font-family: var(--font-code); font-size: var(--fs-0); color: var(--c-navy);
  overflow-x: auto;
}
.lc-note {
  margin-top: var(--sp-2); padding: var(--sp-1) var(--sp-2);
  background: var(--c-bg); border-left: 8px solid var(--c-kuning);
  font-size: var(--fs-0); color: var(--c-teks);
}
.lc-why {
  margin-top: var(--sp-2); padding: var(--sp-1) var(--sp-2);
  background: var(--c-bg); border-left: 8px solid var(--c-kuning);
  font-size: var(--fs-0); color: var(--c-teks);
}
.lc-why b {
  display: inline-block; margin-right: 6px; padding: 2px 6px;
  background: var(--c-kuning); color: var(--c-navy);
  font-family: var(--font-ui); font-size: var(--fs--1); font-weight: 700;
  letter-spacing: .08em; text-transform: uppercase;
  box-shadow: 2px 2px 0 0 var(--c-navy);
}

/* ---------- footer ---------- */
.lc-foot {
  margin-top: var(--sp-4); padding-top: var(--sp-2);
  font-size: var(--fs-0); line-height: var(--lh); color: var(--c-teks);
  background: repeating-linear-gradient(90deg, var(--c-abu) 0 8px, transparent 8px 16px) top / 100% var(--px) no-repeat;
}

/* ---------- animasi (bergerak patah-patah ala pixel) ---------- */
@keyframes lc-rise {
  from { opacity: 0; transform: translateY(16px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes lc-drop {
  from { opacity: 0; transform: translateY(-16px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes lc-grow {
  from { transform: scaleX(0); }
  to { transform: scaleX(1); }
}
@keyframes lc-pop {
  0% { opacity: 0; transform: scale(.5); }
  60% { opacity: 1; transform: scale(1.15); }
  100% { transform: scale(1); }
}
@keyframes lc-blink { 50% { opacity: 0; } }
.lc-hero { animation: lc-drop .5s steps(4) both; }
.lc-hero::after { animation: lc-blink 1.2s steps(1) infinite; animation-play-state: paused; }
.lc-hero:hover::after { animation-play-state: running; }
.lc-card {
  animation: lc-rise .5s steps(4) backwards;
  transition: transform .12s steps(2), box-shadow .12s steps(2);
}
.lc-card:hover {
  transform: translate(-4px, -4px);
  box-shadow:
    0 calc(-1 * var(--px)) 0 0 var(--c-navy), 0 var(--px) 0 0 var(--c-navy),
    calc(-1 * var(--px)) 0 0 0 var(--c-navy), var(--px) 0 0 0 var(--c-navy),
    12px 12px 0 0 var(--c, var(--bayang));
}
.lc-badge { animation: lc-pop .4s steps(3) .15s both; }
.lc-prob { animation: lc-rise .5s steps(4) .1s both; }
.lc-stat { transition: transform .1s steps(2), box-shadow .1s steps(2); }
.lc-stat:hover {
  transform: translateY(-4px);
  box-shadow:
    0 calc(-1 * var(--px)) 0 0 var(--c-biru), 0 var(--px) 0 0 var(--c-biru),
    calc(-1 * var(--px)) 0 0 0 var(--c-biru), var(--px) 0 0 0 var(--c-biru);
}
.lc-saran { animation: lc-rise .5s steps(4) .35s both; }
.lc-dot { animation: lc-pop .4s steps(3) both; }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: .01ms !important;
    animation-delay: 0ms !important;
    transition-duration: .01ms !important;
  }
}
</style>
"""


def kartu_html(nama: str, metrik: dict, p: float, rek: dict | None = None) -> str:
    label, saran = kategori(p)
    warna = WARNA_RISIKO[label]
    lebar = min(max(p, 0.0), 1.0) * 100
    stats = "".join(
        f'<div class="lc-stat"><small>{escape(k)}</small><b>{escape(str(v))}</b></div>'
        for k, v in metrik.items()
    )
    blok_rekom = ""
    if rek:
        blok_rekom = (
            f'<div class="lc-rekom">'
            f'<div class="lc-rekom-title">Rekomendasi Pemecahan Class</div>'
            f'<div class="lc-rekom-desc">'
            f'Agar keluar dari zona risiko dan masuk kategori <b>Rendah (&lt; {AMBANG_RENDAH:.0%})</b>, '
            f'ukuran tiap class sebaiknya tidak lebih dari <b>{rek["batas_aman"]} baris</b>:'
            f'</div>'
            f'<div class="lc-rekom-grid">'
            f'<div class="lc-rekom-item"><small>Pangkas / Pisahkan</small>'
            f'<b>&ge; {rek["baris_dipisah"]} line</b>'
            f'<span style="color:var(--c-merah)">maks. {rek["batas_aman"]} line/class</span></div>'
            f'<div class="lc-rekom-item"><small>Pecah Menjadi</small>'
            f'<b>{rek["jml_class"]} class</b>'
            f'<span style="color:var(--c-biru)">1 tanggung jawab/class</span></div>'
            f'<div class="lc-rekom-item"><small>Ukuran Tiap Class</small>'
            f'<b>&plusmn; {rek["loc_per_class"]} line</b>'
            f'<span>risiko &rarr; {rek["p_baru"]:.1%} (Rendah)</span></div>'
            f'</div></div>'
        )
    return (
        f'<div class="lc-card">'
        f'<div class="lc-head"><span class="lc-name">{escape(nama)}</span>'
        f'<span class="lc-badge" style="--c:{warna}">{label}</span></div>'
        f'<div class="lc-main"><div>'
        f'<div class="lc-prob-label">Probabilitas Large Class</div>'
        f'<div class="lc-prob" style="color:{warna}">{p:.1%}</div></div></div>'
        f'<div class="lc-bar" style="--c:{warna}"><span style="width:{lebar:.1f}%"></span></div>'
        f'<div class="lc-scale"><span>0%</span><span>{AMBANG_RENDAH:.0%}</span>'
        f'<span>{AMBANG_TINGGI:.0%}</span><span>100%</span></div>'
        f'<div class="lc-stats">{stats}</div>'
        f'<div class="lc-saran" style="--c:{warna}">{escape(saran)}</div>'
        f'{blok_rekom}'
        f'</div>'
    )


# ---------------------------------------------------------------- tampilan
def tampilkan_hasil(st, nama, metrik, p, rek=None):
    st.markdown(kartu_html(nama, metrik, p, rek), unsafe_allow_html=True)


def tampilkan_ringkasan(st, hasil):
    """Tabel ringkas bila kode berisi lebih dari satu class."""
    df = pd.DataFrame(
        [
            {
                "Sumber": nama,
                "Probabilitas": p,
                "Risiko": kategori(p)[0],
                "Rekomendasi": (
                    f"{rek['jml_class']} class (~{rek['loc_per_class']} line/class)"
                    if rek else "-"
                ),
            }
            for nama, _, p, rek in hasil
        ]
    ).sort_values("Probabilitas", ascending=False)
    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        column_config={
            "Probabilitas": st.column_config.ProgressColumn(
                "Probabilitas", min_value=0.0, max_value=1.0, format="percent"
            ),
        },
    )


def sidebar(st):
    with st.sidebar:
        st.markdown("#### Cara membaca hasil")
        st.markdown(
            f"""
<div class="lc-legend">
  <div style="--c:{WARNA_RISIKO['Rendah']}"><span class="lc-dot"></span>
    <span><b>Rendah</b> &lt; {AMBANG_RENDAH:.0%}. Ukuran class masih wajar.</span></div>
  <div style="--c:{WARNA_RISIKO['Sedang']}"><span class="lc-dot"></span>
    <span><b>Sedang</b> {AMBANG_RENDAH:.0%}–{AMBANG_TINGGI:.0%}. Mulai membesar, perlu dicek.</span></div>
  <div style="--c:{WARNA_RISIKO['Tinggi']}"><span class="lc-dot"></span>
    <span><b>Tinggi</b> ≥ {AMBANG_TINGGI:.0%}. Kemungkinan besar Large Class.</span></div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.divider()
        st.markdown("#### Tentang model")
        st.markdown(
            "Regresi logistik yang dilatih dari dataset *code smell*. "
            "Model hanya memakai metrik ukuran kode:"
        )
        st.markdown("- `loc` — jumlah baris kode\n- `comments` — jumlah baris komentar\n"
                    "- `difficulty` — kesulitan Halstead")
        st.caption("Hasil adalah probabilitas dari model statistik, bukan vonis.")


def foto_data_uri(nama_file: str) -> str:
    """Ubah file gambar lokal menjadi data URI agar bisa dirender di kartu HTML."""
    path = BASE_DIR / nama_file
    if not path.exists():
        return ""
    ext = path.suffix.lower().lstrip(".")
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{data}"


def credit_html() -> str:
    kartu_anggota = []
    for idx, anggota in enumerate(ANGGOTA_KELOMPOK, start=1):
        uri = foto_data_uri(anggota["foto"])
        img_tag = (
            f'<img src="{uri}" alt="{escape(anggota["nama"])}">'
            if uri else
            f'<div style="display:flex;align-items:center;justify-content:center;'
            f'height:100%;font-family:var(--font-ui);color:var(--c-abu);">Foto {idx}</div>'
        )
        github = (anggota.get("github") or "").strip()
        isi = (
            f'<div class="lc-member-photo">{img_tag}'
            f'<span class="lc-member-num">#{idx:02d}</span></div>'
            f'<div class="lc-member-name">{escape(anggota["nama"])}</div>'
            f'<div class="lc-member-role">{escape(anggota["peran"])}</div>'
        )
        if github:
            kartu_anggota.append(
                f'<a class="lc-member" href="{escape(github)}" '
                f'target="_blank" rel="noopener noreferrer">'
                f'{isi}<div class="lc-member-cta">GitHub &#8599;</div></a>'
            )
        else:
            kartu_anggota.append(f'<div class="lc-member">{isi}</div>')
    return f'<div class="lc-team">{"".join(kartu_anggota)}</div>'


def halaman_analisis():
    import streamlit as st

    st.markdown(
        '<div class="lc-hero">'
        '<div class="lc-eyebrow">Analisis Code Smell</div>'
        '<h1>Large Class Risk Checker</h1>'
        '<p>Perkirakan seberapa besar kemungkinan sebuah class Python tergolong '
        'Large Class, berdasarkan metrik ukuran kodenya.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    sidebar(st)

    if not MODEL_PATH.exists():
        st.error("File model_largeclass.joblib tidak ditemukan. "
                 "Taruh di folder yang sama dengan app.py.")
        st.stop()

    model, fitur = st.cache_resource(muat_model)()

    tab_kode, tab_manual = st.tabs(["Dari kode", "Input manual"])

    with tab_kode:
        files = st.file_uploader(
            "Upload file .py (bisa lebih dari satu)",
            type=["py"],
            accept_multiple_files=True,
        )
        kode = st.text_area(
            "Atau tempel kode Python",
            height=220,
            placeholder="Tempel kode Python di sini. Dipakai jika tidak ada file yang diupload.",
        )
        per_class = st.toggle("Pecah per class (jika kode berisi banyak class)")

        if st.button("Analisis", type="primary"):
            # Sumber: semua file yang diupload, atau teks jika tidak ada file.
            if files:
                sumber_kode = [(f.name, f.getvalue().decode("utf-8", "ignore")) for f in files]
            elif kode.strip():
                sumber_kode = [("Kode tempel", kode)]
            else:
                sumber_kode = []

            if not sumber_kode:
                st.warning("Belum ada kode. Upload file .py atau tempel kode terlebih dahulu.")
            else:
                hasil = []
                for nama_file, teks in sumber_kode:
                    try:
                        if per_class:
                            daftar = pecah_per_class(teks)
                            if not daftar:
                                daftar = [("Seluruh kode", teks)]
                            daftar = [(f"{nama_file} · {nama}", sumber) for nama, sumber in daftar]
                        else:
                            daftar = [(nama_file, teks)]

                        for nama, sumber in daftar:
                            metrik = hitung_metrik(sumber)
                            p = prediksi(model, fitur, metrik)
                            rek = hitung_rekomendasi(model, fitur, metrik, p)
                            hasil.append((nama, metrik, p, rek))
                    except SyntaxError as e:
                        st.error(f"{nama_file}: kode Python tidak valid ({e}). Dilewati.")

                if len(hasil) > 1:
                    tampilkan_ringkasan(st, hasil)
                for nama, metrik, p, rek in hasil:
                    tampilkan_hasil(st, nama, metrik, p, rek)

    with tab_manual:
        st.caption("Isi metrik langsung untuk simulasi tanpa kode.")
        c1, c2, c3 = st.columns(3)
        loc = c1.number_input("loc", min_value=1, value=200, step=10,
                              help="Jumlah baris kode")
        comments = c2.number_input("comments", min_value=0, value=10, step=1,
                                   help="Jumlah baris komentar")
        difficulty = c3.number_input("difficulty", min_value=0.0, value=4.0, step=0.5,
                                     help="Kesulitan Halstead")
        if st.button("Hitung risiko", key="hitung_manual", type="primary"):
            metrik = {"loc": int(loc), "comments": int(comments), "difficulty": float(difficulty)}
            p = prediksi(model, fitur, metrik)
            rek = hitung_rekomendasi(model, fitur, metrik, p)
            tampilkan_hasil(st, "Hasil simulasi", metrik, p, rek)

    st.markdown(
        '<div class="lc-foot">Catatan: hasil berupa probabilitas dari model statistik, '
        'bukan vonis. Gunakan sebagai pembanding, bukan satu-satunya dasar keputusan refactoring.</div>',
        unsafe_allow_html=True,
    )


def halaman_materi():
    import streamlit as st

    st.markdown(
        '<div class="lc-hero">'
        '<div class="lc-eyebrow">Dokumentasi &middot; Probabilitas &amp; Statistika</div>'
        '<h1>Materi Probstat yang Diterapkan</h1>'
        '<p>Ringkasan konsep probabilitas dan statistika yang digunakan mulai dari '
        'eksplorasi dataset, uji hipotesis, pemodelan regresi logistik, hingga '
        'kalibrasi probabilitas di Large Class Risk Checker.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Ringkasan parameter asli model jika file joblib tersedia
    blok_bobot = ""
    if MODEL_PATH.exists():
        model, fitur = st.cache_resource(muat_model)()
        lr = model.named_steps["logisticregression"]
        bobot_items = "".join(
            f'<div class="lc-stat"><small>Koef. {escape(f)}</small>'
            f'<b>{val:+.3f}</b></div>'
            for f, val in zip(fitur, lr.coef_[0])
        )
        bobot_items += (
            f'<div class="lc-stat"><small>Intercept (&beta;&#8320;)</small>'
            f'<b>{float(lr.intercept_[0]):+.3f}</b></div>'
        )
        blok_bobot = f'<div class="lc-stats">{bobot_items}</div>'

    st.markdown(
        f"""
<div class="lc-topic">
  <div class="lc-topic-head">
    <span class="lc-topic-num">01</span>
    <span class="lc-topic-title">Statistika Deskriptif, Skewness &amp; Transformasi</span>
  </div>
  <ul>
    <li><b>Ukuran Pemusatan &amp; Penyebaran:</b> menghitung mean, median, standar deviasi, kuartil, serta proporsi kelas target (<i>Large Class</i> sekitar 20% data).</li>
    <li><b>Kemencengan (Skewness) &amp; Transformasi Log:</b> metrik kode seperti <code>loc</code> sangat miring ke kanan (<i>right-skewed</i>), sehingga ditransformasi memakai <code>log(1 + x)</code> agar distribusinya lebih simetris.</li>
    <li><b>Standarisasi (Z-Score):</b> tiap fitur diubah ke skala baku memakai <code>StandardScaler</code> sebelum masuk ke model regresi.</li>
  </ul>
  <div class="lc-formula">x' = ln(1 + x) &nbsp;&nbsp;|&nbsp;&nbsp; z = (x' &minus; &mu;) / &sigma;</div>
  <div class="lc-why"><b>Kenapa metode ini?</b> Tanpa <code>log(1 + x)</code>, class yang sangat panjang (<i>outlier</i>) akan mendominasi regresi. <code>StandardScaler</code> (Z-score) dipakai karena rentang <code>loc</code> (ratusan) jauh berbeda dengan <code>difficulty</code> (satuan), sehingga bobot koefisien antar fitur bisa dibandingkan secara adil.</div>
</div>

<div class="lc-topic">
  <div class="lc-topic-head">
    <span class="lc-topic-num">02</span>
    <span class="lc-topic-title">Uji Normalitas &amp; Korelasi Spearman</span>
  </div>
  <ul>
    <li><b>Uji Shapiro&ndash;Wilk:</b> menguji hipotesis nol (H&#8320;: data berdistribusi normal) pada metrik kode sebelum dan sesudah transformasi log.</li>
    <li><b>Korelasi Peringkat Spearman:</b> mengukur hubungan monoton antar sesama fitur untuk mendeteksi <b>multikolinearitas</b> (pasangan fitur dengan |r| &gt; 0.95).</li>
    <li><b>Seleksi Fitur:</b> dari hasil korelasi, fitur dirampingkan menjadi 3 metrik inti yang tidak saling tumpang-tindih: <code>loc</code>, <code>comments</code>, dan <code>difficulty</code> (Halstead).</li>
  </ul>
  <div class="lc-why"><b>Kenapa metode ini?</b> Karena Shapiro&ndash;Wilk membuktikan data tidak normal, korelasi <b>Spearman</b> dipilih menggantikan <b>Pearson</b> (yang sensitif <i>outlier</i> dan mengasumsikan hubungan linear). Hasil korelasi ini mencegah multikolinearitas yang bisa membuat koefisien regresi tidak stabil.</div>
</div>

<div class="lc-topic">
  <div class="lc-topic-head">
    <span class="lc-topic-num">03</span>
    <span class="lc-topic-title">Uji Hipotesis Non-Parametrik &amp; Koreksi Bonferroni</span>
  </div>
  <ul>
    <li><b>Uji Mann&ndash;Whitney U (2 arah):</b> menguji apakah distribusi nilai metrik berbeda signifikan antara kelompok <i>Large Class</i> dan <i>Bukan Large Class</i>.</li>
    <li><b>Effect Size (Rank-Biserial Correlation):</b> mengukur seberapa besar perbedaan antar dua kelompok, bukan hanya melihat signifikansi <i>p-value</i>.</li>
    <li><b>Koreksi Bonferroni:</b> nilai <i>p-value</i> dikalikan jumlah fitur (<code>p &times; k</code>) pada &alpha; = 0.05 saat menguji banyak metrik sekaligus.</li>
  </ul>
  <div class="lc-formula">r = 1 &minus; (2U) / (n&#8321; &middot; n&#8322;) &nbsp;&nbsp;|&nbsp;&nbsp; p_bonferroni = min(1, p &times; k)</div>
  <div class="lc-why"><b>Kenapa metode ini?</b> Karena data tidak normal, <b>Mann&ndash;Whitney U</b> dipakai menggantikan <i>independent t-test</i>. <b>Koreksi Bonferroni</b> wajib ditambahkan agar pengujian banyak metrik sekaligus (<i>multiple testing</i>) tidak memicu hasil signifikan palsu (<i>false positive</i> / Error Tipe I).</div>
</div>

<div class="lc-topic">
  <div class="lc-topic-head">
    <span class="lc-topic-num">04</span>
    <span class="lc-topic-title">Stratified Sampling &amp; Cross-Validation</span>
  </div>
  <ul>
    <li><b>Stratified Train&ndash;Test Split (80:20):</b> pembagian data latih dan uji dilakukan secara berlapis (<code>stratify=y</code>).</li>
    <li><b>5-Fold Stratified Cross-Validation:</b> performa model diuji berulang pada 5 lipatan data untuk memperoleh rata-rata dan standar deviasi skor AUC.</li>
  </ul>
  <div class="lc-why"><b>Kenapa metode ini?</b> Pada data timpang (~20% <i>Large Class</i>), <i>random split</i> biasa berisiko membuat proporsi kelas di data uji melenceng. <b>Stratified</b> menjaga proporsi kelas tetap konsisten, dan <b>5-fold CV</b> memastikan skor evaluasi tidak kebetulan bagus di satu pembagian saja.</div>
</div>

<div class="lc-topic">
  <div class="lc-topic-head">
    <span class="lc-topic-num">05</span>
    <span class="lc-topic-title">Regresi Logistik Biner, Odds Ratio &amp; Thresholding</span>
  </div>
  <ul>
    <li><b>Probabilitas Bersyarat (Sigmoid):</b> memodelkan peluang sebuah class termasuk <i>Large Class</i> (Y = 1) dari kombinasi linear fitur terstandarisasi.</li>
    <li><b>Odds Ratio &amp; Confidence Interval 95%:</b> dihitung dengan <code>statsmodels.Logit</code> (uji Wald) untuk melihat kelipatan kenaikan <i>odds</i> saat metrik naik 2&times; lipat.</li>
    <li><b>Decision Thresholding &amp; Rekomendasi:</b> peluang kontinu dipetakan ke <b>Rendah</b> (&lt; 30%), <b>Sedang</b> (30%&ndash;70%), dan <b>Tinggi</b> (&ge; 70%). Jika Tinggi, sistem menjalankan <i>binary search</i> ke model untuk menghitung target pemecahan class hingga risiko turun di bawah 30%.</li>
  </ul>
  <div class="lc-formula">P(Y = 1 | x) = 1 / (1 + e^(&minus;(&beta;&#8320; + &beta;&#8321;z&#8321; + &beta;&#8322;z&#8322; + &beta;&#8323;z&#8323;)))</div>
  {blok_bobot}
  <div class="lc-why"><b>Kenapa metode ini?</b> <b>Regresi Logistik</b> dipilih (bukan Regresi Linear atau model <i>black-box</i> seperti Random Forest) karena targetnya biner (0/1), menghasilkan probabilitas mulus di rentang 0%&ndash;100%, serta transparan untuk analisis Probstat melalui <i>Odds Ratio</i> dan selang kepercayaan 95%.</div>
</div>

<div class="lc-topic">
  <div class="lc-topic-head">
    <span class="lc-topic-num">06</span>
    <span class="lc-topic-title">Evaluasi Klasifikasi &amp; Kalibrasi Probabilitas</span>
  </div>
  <ul>
    <li><b>Confusion Matrix, Precision, Recall &amp; F1-Score:</b> mengukur ketepatan prediksi kelas positif dan negatif secara terpisah.</li>
    <li><b>Kurva ROC &amp; AUC:</b> mengevaluasi daya pisah model antara kelas positif dan negatif di seluruh kemungkinan ambang batas.</li>
    <li><b>Kalibrasi Probabilitas:</b> membandingkan rata-rata peluang prediksi dengan proporsi kejadian aktual di tiap rentang (0&ndash;0.2, 0.2&ndash;0.4, dst.).</li>
  </ul>
  <div class="lc-why"><b>Kenapa metode ini?</b> Karena 80% data adalah <i>Bukan Large Class</i>, metrik akurasi saja menyesatkan (menebak "Bukan" terus sudah 80% akurat). Model juga sengaja <b>tidak</b> memakai <code>class_weight="balanced"</code> agar persentase di aplikasi tetap terkalibrasi dan mencerminkan peluang sebenarnya.</div>
  <div class="lc-note">
    Seluruh tahapan analisis dan pengujian statistik di atas terdokumentasi di file
    <code>notebook_largeclass.ipynb</code>.
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="lc-foot">Materi Probabilitas &amp; Statistika &middot; '
        f'Kelompok {escape(NAMA_KELOMPOK)}.</div>',
        unsafe_allow_html=True,
    )


def halaman_credit():
    import streamlit as st

    st.markdown(
        f'<div class="lc-hero">'
        f'<div class="lc-eyebrow">Credit &middot; Tim Pengembang</div>'
        f'<h1>Kelompok {escape(NAMA_KELOMPOK)}</h1>'
        f'<p>Tim beranggotakan {len(ANGGOTA_KELOMPOK)} orang di balik pengembangan '
        f'Large Class Risk Checker. Klik foto atau kartu anggota untuk menuju profil GitHub.</p>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="lc-stats">'
        f'<div class="lc-stat"><small>Nama Kelompok</small><b>{escape(NAMA_KELOMPOK)}</b></div>'
        f'<div class="lc-stat"><small>Jumlah Anggota</small><b>{len(ANGGOTA_KELOMPOK)} Orang</b></div>'
        f'<div class="lc-stat"><small>Proyek</small><b>Probstat</b></div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown(credit_html(), unsafe_allow_html=True)
    st.markdown(
        f'<div class="lc-foot">Dibuat oleh Kelompok {escape(NAMA_KELOMPOK)} '
        f'menggunakan Python, Streamlit, Radon, dan Scikit-Learn.</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------- utama
def main():
    import streamlit as st

    st.set_page_config(page_title="Large Class Risk Checker", layout="centered")
    st.markdown(CSS, unsafe_allow_html=True)

    halaman = [st.Page(halaman_analisis, title="Risk Checker", url_path="", default=True)]
    if TAMPILKAN_MATERI:
        halaman.append(st.Page(halaman_materi, title="Materi Probstat", url_path="materi"))
    halaman.append(st.Page(halaman_credit, title="Credit", url_path="credit"))

    nav = st.navigation(halaman)
    nav.run()


if __name__ == "__main__":
    main()
