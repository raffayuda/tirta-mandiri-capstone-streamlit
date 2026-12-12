# Dashboard Data Science — Klasifikasi Intent Pesan Pelanggan

Project Streamlit mandiri untuk mempresentasikan hasil kerja Data Science
Capstone Asah 2026 untuk **tiga model** ekosistem Depot Air Minum Tirta Mandiri:

1. **Klasifikasi Intent Pesan (NLP):** `FeatureUnion` TF-IDF Word (`1–2`) + Char (`3–5`) + Logistic Regression
2. **Potabilitas Air Tabular:** Random Forest Classifier (seimbang kelas + 20 fitur turunan)
3. **Inspeksi Visual Air & Filter:** **MobileNetV3-Small ONNX** (`onnxruntime`, `576-d`) + 20 fitur warna/tepi (`RobustScaler` berbobot `0.10`) + **Logistic Regression** (seleksi cross-dataset `Kaggle ↔ Roboflow`)

Dashboard ini **tidak memanggil backend Express, database, atau API generatif**.
Semua data dan model dibaca dari artefak beku di folder `artifacts/`, sehingga
dapat di-deploy terpisah dari aplikasi utama.

## Struktur

```text
streamlit-dashboard/
├── app.py                     # layout dashboard (ringkasan 3 model + 3 modul terpisah)
├── lib/
│   ├── artifacts.py           # pembacaan dataset, JSON, gambar, & laporan
│   ├── charts.py              # figure Plotly
│   ├── constants.py           # label, warna, nama model
│   ├── depot_models.py        # wrapper Water Tabular & MobileNetV3 ONNX
│   ├── model.py               # wrapper joblib + inferensi NLP
│   └── preprocessing.py       # normalisasi teks (identik dengan training)
├── artifacts/
│   ├── classifier.joblib
│   ├── water_tabular.joblib
│   ├── water_image.joblib
│   ├── mobilenet_v3_small.onnx
│   ├── dataset.csv
│   ├── water_potability.csv
│   ├── water-images/
│   ├── model_metadata.json
│   ├── metrics.json
│   ├── depot_ml_metrics.json
│   ├── model_comparison.json
│   ├── threshold_analysis.json
│   ├── classification_report.txt
│   └── holdout_report.txt
├── .streamlit/config.toml     # tema
├── requirements.txt
├── Procfile                   # alternatif deploy platform lain
└── render.yaml                # alternatif deploy Render
```

## Menjalankan lokal

```bash
cd streamlit-dashboard
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501`. Tidak ada environment variable atau secret yang
dibutuhkan.

## Deploy ke Streamlit Community Cloud

Folder ini sengaja di-ignore oleh repository aplikasi utama (`.gitignore` root:
`/streamlit-dashboard/`). Agar dapat di-deploy, jadikan folder ini repository
terpisah:

```bash
cd streamlit-dashboard
git init
git add .
git commit -m "feat: add data science streamlit dashboard"
git branch -M main
git remote add origin https://github.com/<akun>/<repo-dashboard>.git
git push -u origin main
```

Lalu di [share.streamlit.io](https://share.streamlit.io):

1. **New app** → pilih repository dashboard → branch `main`.
2. Main file path: `app.py`.
3. Buka **Advanced settings** → **Python version** → pilih **3.11**.
4. Deploy. Tidak ada secrets yang perlu diisi.

> **Penting:** Streamlit Cloud **tidak membaca `runtime.txt`**. Versi Python
> hanya bisa dipilih lewat Advanced settings saat deploy. Setelah app dibuat,
> versi Python tidak bisa diubah tanpa menghapus dan deploy ulang.
>
> Jika log menampilkan `Using Python 3.14` dan `Building numpy==2.2.1`,
> `pandas==2.2.3`, atau `scikit-learn==1.6.0`, Python yang dipakai terlalu baru.
> Hapus app, lalu deploy ulang dengan Python 3.11. Di Python 3.11 ketiga paket
> memakai wheel siap pakai, bukan kompilasi source.

Streamlit Community Cloud **mendukung repository privat**. Hubungkan GitHub,
lalu beri akses ke private repository melalui **Settings → Linked accounts →
Source control → Connect here**. Syaratnya akun Anda memiliki admin access ke
repo; untuk repo organisasi, owner organisasi harus menyetujui akses.

App mewarisi privasi repo: repo privat menghasilkan app privat, dan hanya satu
app privat yang boleh aktif pada satu waktu. Untuk app publik dari repo privat,
ubah **App settings → Sharing** menjadi "This app is public and searchable".
Dataset dashboard bersifat sintetis dan tidak berisi secrets, jadi repo publik
juga aman.

## Deploy alternatif (Render)

`render.yaml` sudah tersedia. Buat Blueprint dari repository dashboard, atau
buat Web Service manual dengan:

```bash
pip install -r requirements.txt
streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true
```

Health check: `/_stcore/health`.

## Sumber artefak

Artefak disalin dari repository model
[`raffayuda/capstone-asah-2026-model`](https://github.com/raffayuda/capstone-asah-2026-model) (`services/message-classifier`) dan dataset publik Kaggle:

| Model / Domain | Artefak di `artifacts/` | Sumber Asli |
|---|---|---|
| **1. Intent NLP** | `classifier.joblib`, `model_metadata.json`, `dataset.csv`, `metrics.json`, `model_comparison.json`, `threshold_analysis.json`, `classification_report.txt`, `holdout_report.txt` | Pipeline `FeatureUnion TF-IDF Word (1–2) + Char (3–5) + LogisticRegression` (`tfidf_word_char_logreg`, Macro F1 **`96,91%`**, Holdout **`92,00%`**) dari repo model (`665` baris mentah -> `655` unik) |
| **2. Water Tabular** | `water_tabular.joblib`, `water_potability.csv` | Klasifikasi `RandomForestClassifier` (`Macro F1 62,81%`, `ROC AUC 68,13%`, `Accuracy 65,70%`) dari Kaggle [`adityakadiwal/water-potability`](https://www.kaggle.com/datasets/adityakadiwal/water-potability) (`3.276` baris) |
| **3. Water Vision** | `water_image.joblib`, `mobilenet_v3_small.onnx`, `water-images/` (`187` train + `73` test) | Embedding `MobileNetV3-Small` ONNX (`576-d`) + statistik warna (`20-d`) + `Logistic Regression` (**Mean Cross AUC `97,85%`**, **Mean Cross Acc `82,84%`**, **Toples→Alami `91,80%`**, **Mean Cross F1 `81,53%`**; Test Int. `98,63%`) dari gabungan Kaggle [`elvinagammed/clean-dirty-water-dataset`](https://www.kaggle.com/datasets/elvinagammed/clean-dirty-water-dataset) + Roboflow [`image-clasifikasi/dataset-air-bersih`](https://universe.roboflow.com/image-clasifikasi/dataset-air-bersih) & [`dataset-air-kotor`](https://universe.roboflow.com/image-clasifikasi/dataset-air-kotor) (`CC BY 4.0`) |
| **Metrik Depot ML** | `depot_ml_metrics.json` | Laporan perbandingan & metrik model Depot ML (`reports/depot_ml_metrics.json`) |

### Menyegarkan artefak setelah model dilatih ulang

```bash
# dari root capstone-dicoding
cp services/message-classifier/models/{classifier,water_tabular,water_image}.joblib streamlit-dashboard/artifacts/
cp services/message-classifier/models/{model_metadata.json,mobilenet_v3_small.onnx} streamlit-dashboard/artifacts/
cp services/message-classifier/data/raw/dataset.csv streamlit-dashboard/artifacts/
cp services/message-classifier/data/raw/water-tabular/water_potability.csv streamlit-dashboard/artifacts/
cp -r services/message-classifier/data/raw/water-images streamlit-dashboard/artifacts/
cp services/message-classifier/reports/{metrics.json,depot_ml_metrics.json,model_comparison.json,threshold_analysis.json,classification_report.txt,holdout_report.txt} streamlit-dashboard/artifacts/
```

## Catatan data

- `artifacts/dataset.csv` saat ini berisi **665 baris** mentah (`655` unik dipakai training setelah pembersihan). Dashboard menampilkan perbandingan ini di tab **1 · Intent NLP**.
- Data foto air memakai strategi augmentasi deterministik **6x** hanya pada `187` foto train (`1.122` vektor latih), sedangkan `73` foto `test` dibiarkan murni tanpa augmentasi untuk mencegah kebocoran data.
- Confidence model dipakai sebagai aturan routing (`0.60` pada NLP, `0.65` untuk batas `CLEAN`/`DIRTY`/`UNCERTAIN` pada Water Vision), bukan probabilitas yang terkalibrasi penuh.

## Verifikasi

```bash
python -c "from lib.model import IntentModel; from lib.artifacts import artifact_path; m=IntentModel.load(artifact_path('classifier.joblib'), artifact_path('model_metadata.json')); print(m.predict('berapa harga galon'))"
```

Atau buka dashboard live di Streamlit Cloud dan uji langsung lewat tab **1 · Intent NLP**, **2 · Kualitas Air Tabular**, dan **3 · Inspeksi Visual (MobileNetV3)**.
