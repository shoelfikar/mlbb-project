# MLBB Draft Predictor

Memprediksi hero yang akan di-pick dan di-ban di turnamen Mobile Legends: Bang Bang, untuk kedua tim, sebelum match maupun selama draft berjalan. Setelah draft selesai, kekuatan kedua draft dibandingkan.

Prediksi dipelajari dari history draft turnamen: meta terbaru, kebiasaan player, tim, dan coach, serta hero yang sudah dipakai di seri yang sama.

![Papan draft NAVI melawan Bigetron: saran pick per role dan ban untuk kedua tim](docs/papan-draft.jpg)

## Seberapa akurat

Diuji pada 2.047 game sejak 1 Agustus 2026 yang tidak dipakai untuk melatih model evaluasi. "Baseline" adalah gabungan history player, tim, coach, dan meta tanpa machine learning.

| Yang diukur | Baseline | Model |
|---|---|---|
| Hero asli ada di 5 saran teratas, sebelum match | 64,6% | **66,3%** |
| Hero asli ada di 5 saran teratas, setelah semua ban | 73,7% | **77,9%** |
| Hero asli ada di 5 saran teratas, 3 pick per tim terlihat | 76,9% | **82,2%** |
| Ban asli yang ada di 10 saran teratas, draft kosong | 2,66 dari 5 | **3,05 dari 5** |

Peluang menang diuji pada game yang sama:

| Dasar tebakan | Pemenang tertebak benar |
|---|---|
| Kekuatan tim saja | 65,3% |
| Draft saja | 55,2% |
| Kekuatan tim + draft | **65,6%** |

Kekuatan tim jauh lebih menentukan daripada draft. Tambahan dari draft kecil, tetapi terbukti membuat persentasenya lebih tepat. Saat papan menulis 60-65%, tim itu menang 64% dari waktu.

Rinciannya, termasuk hasil per turnamen dan kalibrasi persentase, ada di [notebooks/evaluasi.ipynb](notebooks/evaluasi.ipynb).

## Menjalankan

Butuh [uv](https://docs.astral.sh/uv/); Python 3.12 dan library lainnya dipasang otomatis. Data dan model tidak disertakan di repo, jadi buat dulu di komputermu:

```bash
git clone https://github.com/shoelfikar/mlbb-project.git
cd mlbb-project
uv sync
```

1. **Ambil data.** Liquipedia mewajibkan kontak di setiap request, jadi isi dengan URL atau emailmu. Pengambilan pertama perlu beberapa menit karena dibatasi 1 request per 2 detik.

   ```bash
   LIQUIPEDIA_CONTACT="https://github.com/username/repo" uv run python -m mlbb.fetch
   ```

2. **Susun tabel game dan roster.**

   ```bash
   uv run python -m mlbb.parse
   ```

3. **Latih model** (sekitar 1 menit di MacBook Apple Silicon).

   ```bash
   uv run python -m mlbb.train
   ```

4. **Buka papan draft** di http://127.0.0.1:8000.

   ```bash
   uv run python -m mlbb.app
   ```

Meta berubah cepat, jadi ulangi langkah 1 sampai 3, lalu jalankan ulang papan draft, sebelum match penting. Turnamen yang sudah selesai tidak diunduh ulang.

## Papan draft

1. **Pilih dua tim.** Lineup terisi dari game terakhir mereka; ganti player jika cadangan turun.
2. **Masukkan ban dan pick** dengan mengklik saran, atau ketik nama hero lalu Enter. Urutan giliran hanya petunjuk, slot mana pun boleh diisi kapan saja.
3. **Baca analisanya.** Setelah 10 pick masuk, perbandingan kedua draft muncul di bawah papan.
4. **Pilih pemenangnya** untuk lanjut ke game berikutnya. Hero yang sudah dipakai di seri itu ikut memengaruhi saran.

Role pick ditebak dari kebiasaan hero. Jika salah, klik slotnya lalu pilih "Pindah ke". Ctrl+Z atau Cmd+Z membatalkan langkah terakhir. Draft tersimpan di browser, jadi aman jika halaman dimuat ulang.

### Hero andalan player dan tim

![Hero andalan tim: jumlah game, kemenangan, dan hero yang sudah tidak tersedia](docs/hero-andalan.jpg)

Tombol "Hero andalan" di bawah nama tim, atau ikon di samping nama player, membuka 10 hero yang paling sering dipakai. Hero yang sudah di-ban atau di-pick di draft berjalan dicoret.

- Pilih 60 hari terakhir atau semua game sejak 2025. Untuk tim, daftarnya bisa disaring per role.
- Ini hitungan dari match, bukan prediksi. Untuk player, game di tim lamanya ikut dihitung.
- Di bawah 5 game, kemenangan ditulis sebagai jumlah ("2 dari 3"), karena persentasenya menyesatkan.

### Membaca analisa draft

![Analisa draft: kesimpulan, persentase dari hasil match, dan rubrik](docs/analisa-draft.jpg)

- **Menang** menggabungkan kekuatan tim, side, dan draft. **Draft saja** menganggap kedua tim sama kuat, jadi biasanya dekat 50%.
- **Bukti lemah** berarti aspek itu dihitung dari hasil match, tetapi belum terbukti membantu menebak pemenang. Aspek itu tidak ikut menentukan kesimpulan.
- **Rubrik** (objective, teamfight, pick-off, frontline, damage) berasal dari role dan specialty hero di Liquipedia, bukan dari hasil match, dan tidak memengaruhi persentase.
- Match lama sudah ikut dilatih, jadi analisanya terlihat lebih tepat daripada untuk match baru.

## Contoh pemakaian dari Python

```python
from mlbb.predict import Predictor

predictor = Predictor()

navi = predictor.side(
    "natus vincere", "ynot",
    ["karss", "coolfire", "jizeezeze", "zeonn", "aprho"],
    blue=True,
    picks={"jungle": "Hirara"},
    bans=["Fanny", "Kalea", "Marcel"],
)
bigetron = predictor.side(
    "bigetron by vitality", "k dot",
    ["shogun", "nnael", "morenoo", "emann", "finn"],
    blue=False,
    bans=["Freya", "Zhuxin", "Atlas"],
)

result = predictor.predict(navi, bigetron)
for lane, heroes in result["picks"].items():
    print(lane, [f"{hero} {p:.0%}" for hero, p in list(heroes.items())[:3]])
print("ban", [f"{hero} {p:.0%}" for hero, p in list(result["bans"].items())[:3]])
```

Hasilnya, dengan data sampai 20 Desember 2026:

```
exp ['Uranus 31%', 'Lukas 14%', 'Alice 9%']
mid ['Xavier 26%', 'Valir 17%', 'Selena 14%']
gold ['Bruno 37%', 'Melissa 15%', 'Clint 14%']
roam ['Belerick 31%', 'Carmilla 21%', 'Masha 11%']
ban ['Aulus 10%', 'Valir 9%', 'Esmeralda 9%']
```

- Player ditulis urut EXP, Jungle, Mid, Gold, Roam. Nama tim, player, dan coach mengikuti ejaan di `data/rosters.csv`.
- Untuk prediksi sebelum match, kosongkan `picks` dan `bans`.
- Untuk game kedua dan seterusnya, isi `previous` dengan game sebelumnya di seri itu. Ini sinyal terkuat untuk pick.

## Cara kerja

```
Liquipedia API -> fetch -> parse -> features -> model -> predict -> app
```

| Modul | Tugas |
|---|---|
| [`fetch.py`](mlbb/fetch.py) | Mengambil halaman turnamen S-Tier dan A-Tier sejak 2025 |
| [`parse.py`](mlbb/parse.py) | Mengubah wikitext menjadi tabel game, roster, dan atribut hero, serta membuang draft yang tidak bisa dipercaya |
| [`features.py`](mlbb/features.py) | Menghitung history yang bobotnya mengecil seiring waktu, tanpa membocorkan hasil match |
| [`model.py`](mlbb/model.py) | Menilai ulang kandidat baseline dengan gradient boosting |
| [`train.py`](mlbb/train.py) | Evaluasi dan pelatihan model akhir |
| [`predict.py`](mlbb/predict.py) | Mengubah kondisi draft menjadi persentase |
| [`analysis.py`](mlbb/analysis.py) | Menghitung peluang menang, kekuatan draft, dan rubrik |
| [`stats.py`](mlbb/stats.py) | Menghitung hero andalan player dan tim |
| [`app.py`](mlbb/app.py) | Papan draft di browser, hanya untuk komputer sendiri |

Jalankan test dengan `uv run pytest`.

## Batasan

- **Urutan pick tidak diketahui.** Liquipedia mencatat pick per role, bukan per giliran, sehingga first pick tidak bisa diprediksi.
- **Lineup diturunkan dari roster** dan catatan pergantian pemain, karena player per game tidak dicatat. Sebagian bisa keliru.
- **Saran hero adalah kebiasaan, bukan pilihan terbaik.** Persentasenya menunjukkan seberapa mungkin hero dipilih, bukan seberapa bagus hero itu.

## Lisensi

Copyright (C) 2026 sulfikardi

Kode di repo ini berlisensi [GNU General Public License versi 3](LICENSE). Kamu boleh memakai, mengubah, dan menyebarkannya, tetapi versi yang kamu sebarkan wajib menyertakan kode sumbernya dengan lisensi yang sama. Program ini diberikan tanpa jaminan apa pun.

Lisensi ini tidak mencakup data Liquipedia, yang punya lisensi sendiri.

## Sumber data

Data turnamen berasal dari [Liquipedia Mobile Legends](https://liquipedia.net/mobilelegends/Main_Page) dengan lisensi [CC-BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Patuhi [ketentuan API mereka](https://liquipedia.net/api-terms-of-use) saat menjalankan `fetch`; pemakaian MediaWiki API di luar keperluan editing tidak didukung resmi, dan aksesnya bisa dibatasi.

Project ini tidak berafiliasi dengan Moonton maupun Liquipedia.
