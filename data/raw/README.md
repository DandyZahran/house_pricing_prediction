# Dataset Directory (`data/raw/`)

Letakkan file dataset **House Prices - Advanced Regression Techniques** dari Kaggle di direktori ini:
- `train.csv` (1.460 baris, 81 kolom termasuk target `SalePrice`)
- `test.csv` (1.459 baris, 80 kolom tanpa `SalePrice`) — opsional untuk inferensi batch

## Cara Mendapatkan Dataset

### Opsi 1: Download Manual dari Kaggle
1. Buka halaman kompetisi [House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data).
2. Download `train.csv` dan `test.csv`.
3. Pindahkan ke folder `house_price_prediction/data/raw/`.

### Opsi 2: Download Otomatis dari OpenML (Dataset Identik — ID 42165)
Jalankan perintah berikut dari root folder `house_price_prediction/`:
```bash
python scripts/download_data.py
```
Script akan otomatis mengambil dataset House Prices (Ames Housing / Kaggle exact 1.460 baris x 81 kolom) dari OpenML dan menyimpannya ke `data/raw/train.csv`.
