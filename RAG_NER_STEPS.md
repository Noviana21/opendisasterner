**Urutan kerja: deskripsi RAG → training cross-encoder → validasi HUMAID-NER.**

Panduan ini membedakan LAPTOP (`D:\SKRIPSI\opendisasterner`) dan KOMPUTER TI (`E:\JupyterLab\novi\opendisasterner`). Semua perintah di bawah memakai PowerShell pada terminal VS Code. Jalankan satu baris perintah setiap kali; tidak perlu Jupyter.

1. **Yang sudah selesai di KOMPUTER TI**

Repository sudah di-pull dan berada pada commit `2061ccc`. DAPT BERTweet v3 sudah selesai; checkpoint sumbernya `models\bertweet_dapt_v3\best`. Loss MLM 1.9637296671 adalah hasil DAPT, belum F1 NER.

Augmentasi penuh sudah dijalankan ke folder baru:

```text
E:\JupyterLab\novi\opendisasterner\data\HUMAID-NER_typo_seed42_full
  train.parquet              104.523 baris: 53.531 asli + 50.992 typo
  train_typo_only.parquet      50.992 baris typo
  validation.parquet           7.788 baris asli
  test.parquet                15.159 baris asli
  augmentation_report.json
  typo_audit.jsonl
```

Sebanyak 2.539 tweet asli tanpa entitas tetap ada di file gabungan, tetapi tidak dibuatkan typo. Validation/test identik byte demi byte dengan sumber. Jumlah contoh yang dipakai pada setiap kelompok BroadScan berbeda karena progressive entity sampling hanya mempertahankan contoh dengan tipe aktif. Jadi jumlah baris file bukan jumlah batch setiap tahap.

Teks dari 12 dokumen folder `rag` sudah disiapkan di `data\rag_sources`, beserta judul dan tautan sumber. Ini masih bahan mentah pengetahuan, belum hasil ekstraksi fakta atau deskripsi RAG. Ekstraksi teks Drive tidak memberi nomor halaman PDF yang andal; field halaman sengaja kosong. Jika membutuhkan halaman presisi, gunakan PDF asli pada folder sumber yang terpisah.

Deskripsi yang kamu kirim sudah dikonversi ke `data\descriptions_legacy`. BroadScan memakai gabungan tiga pandangan; Refine dibersihkan dari awalan `###description:`. Hasil itu tetap dicatat sebagai hasil lama tanpa RAG. Periksa ulang makna label: anotasi `PERSON` berarti nama orang, sedangkan `CASUALTY` berarti ungkapan cedera/kematian. Parameter generasi lama belum terverifikasi; hasil lama sesuai untuk uji alur, bukan pembanding tanpa RAG yang terkontrol.

2. **Salin kode ke LAPTOP, lalu push**

Paket ini memuat dua skrip baru, satu perubahan kecil pada dataloader, requirements, dokumen sumber, dan laporan pemeriksaan. Tidak ada bobot model atau Parquet besar di dalam paket.

Salin file berikut ke lokasi yang sama di repository LAPTOP:

```text
scripts\prepare_rag_descriptions.py
scripts\evaluate_humaid_cross_encoder.py
requirements-rag.txt
RAG_NER_STEPS.md
```

Untuk `openbioner\dataloaders\dataloader.py`, tersedia versi lengkap yang berdasarkan commit `2061ccc`. Jika laptop punya perubahan baru setelah commit itu, gunakan perubahan kecil berikut agar perubahanmu tetap terjaga.

Di fungsi `process_text()`, cari blok lama:

```python
                if self.split == "train":
                    windows = iter_training_windows(
                        source_sentence,
                        self.tokenizer,
                        max_premise_tokens
                    )
```

Ganti dengan:

```python
                if self.split == "train":
                    has_source_active_entity = any(
                        len(word.type.split("-", 1)) == 2
                        and word.type.split("-", 1)[1] in self.active_entity_labels
                        for word in source_sentence
                    )
                    if self.remove_negatives and not has_source_active_entity:
                        continue
                    windows = iter_training_windows(
                        source_sentence,
                        self.tokenizer,
                        max_premise_tokens
                    )
```

Filter `has_active_entity` setelah pembentukan window tetap dipakai. Tambahan ini menjalankan progressive sampling juga sebelum pembentukan window. Pemeriksaan seluruh data menemukan dua tweet tanpa entitas dengan satu kata sangat panjang yang akan menghentikan windowing bila belum disaring.

Pada data ini, gunakan panjang total 128 dan batas deskripsi **48 subtoken BERTweet**. Ini keputusan teknis dari audit seluruh 104.523 baris, bukan angka wajib jurnal. Sisa budget teks minimal 76 subtoken; seluruh unit entitas paling panjang 18 subtoken, sedangkan kata konteks paling panjang pada tweet yang memiliki entitas 76 subtoken. Skrip membuat deskripsi singkat dan memeriksa tokennya, tidak sekadar memangkas hasil LLaMA yang panjang.

Di terminal VS Code LAPTOP:

```powershell
Set-Location 'D:\SKRIPSI\opendisasterner'
.\.venv\Scripts\python.exe -I -S -m py_compile scripts\prepare_rag_descriptions.py scripts\evaluate_humaid_cross_encoder.py openbioner\dataloaders\dataloader.py
git diff -- openbioner/dataloaders/dataloader.py
git add -- scripts/prepare_rag_descriptions.py scripts/evaluate_humaid_cross_encoder.py openbioner/dataloaders/dataloader.py requirements-rag.txt RAG_NER_STEPS.md
git diff --cached --stat
git commit --only -m "Add RAG descriptions and strict NER validation" -- scripts/prepare_rag_descriptions.py scripts/evaluate_humaid_cross_encoder.py openbioner/dataloaders/dataloader.py requirements-rag.txt RAG_NER_STEPS.md
git push origin main
```

Kode dan perubahan yang diperlukan saja yang masuk commit tersebut. Dokumen pengetahuan, data, dan model tersedia lokal. Skrip tidak memerlukan model dimasukkan ke Git.

3. **Sesudah push, siapkan lingkungan RAG di KOMPUTER TI**

```powershell
Set-Location 'E:\JupyterLab\novi\opendisasterner'
git pull --ff-only origin main
```

Lingkungan NER TI saat diperiksa belum memiliki `llama_cpp`, `sentence_transformers`, dan `fitz`. Gunakan lingkungan yang sebelumnya berhasil menjalankan LLaMA jika tersedia. Pilihan berikut membuat lingkungan RAG tersendiri dengan Torch CPU; instalasi ini belum dijalankan oleh asisten:

```powershell
.\.venv\Scripts\python.exe -m venv .venv_rag
.\.venv_rag\Scripts\python.exe -m pip install --upgrade pip
.\.venv_rag\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv_rag\Scripts\python.exe -m pip install --only-binary=llama-cpp-python -r requirements-rag.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

Perintah terakhir menggunakan indeks wheel CPU dari dokumentasi resmi llama-cpp-python. Ketersediaan wheel bergantung pada versi Python/platform; bila muncul `No matching distribution`, simpan pesan lengkapnya untuk memilih versi lingkungan yang cocok. Jangan menganggap instalasi berhasil jika perintah keluar dengan error.

Skrip RAG menyembunyikan CUDA hanya untuk prosesnya sendiri dan menggunakan `n_gpu_layers=0`, `offload_kqv=False`, serta embedding CPU. Proses GPU lain tidak diubah. CPU, RAM, dan disk tetap digunakan. GGUF LLaMA sudah ada di TI; BGE-M3 belum disiapkan oleh asisten. Flag `--allow-download` pada langkah berikut mengizinkan unduhan embedding ke cache lokal, tanpa mengunggah model ke GitHub.

4. **Buat deskripsi RAG di KOMPUTER TI**

Jalankan berurutan. Ekstraksi fakta dengan LLaMA 8B di CPU dapat memerlukan waktu cukup lama. Cache menyimpan jawaban yang sudah selesai untuk membantu pengulangan setelah gangguan; jika hasil akhir sudah ada, gunakan folder kerja/output baru agar riwayatnya terjaga.

```powershell
.\.venv_rag\Scripts\python.exe scripts\prepare_rag_descriptions.py extract --knowledge-dir data\rag_sources --work-dir data\rag_work_seed42 --llm-model models\Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf --seed 42
```

Hasil: `data\rag_work_seed42\facts.jsonl` dan `fact_manifest.json`. Skrip menolak bukti kutipan yang tidak ditemukan pada potongan sumber. Pemeriksaan ini memastikan keberadaan kutipan, belum memastikan bahwa setiap klaim benar-benar disimpulkan dari kutipannya; periksa klaim dan sumber sebelum menjadikannya hasil penelitian final.

```powershell
.\.venv_rag\Scripts\python.exe scripts\prepare_rag_descriptions.py index --work-dir data\rag_work_seed42 --embedding-model BAAI/bge-m3 --allow-download
```

Hasil: `vectors.npy` dan `index_manifest.json`. Vektor dinormalisasi, pencarian memakai cosine similarity dengan NumPy pada CPU. Hash mengikat indeks ke file fakta. Ini penyesuaian backend dari FAISS GPU pada jurnal.

```powershell
.\.venv_rag\Scripts\python.exe scripts\prepare_rag_descriptions.py generate --mode rag --work-dir data\rag_work_seed42 --output-dir data\descriptions_rag_seed42 --llm-model models\Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf --train-parquet data\train.parquet --label-definitions data\label_definitions.json --ner-tokenizer models\bertweet_dapt_v3\best --top-d 20 --max-description-tokens 48 --seed 42 --allow-download
```

`data\train.parquet` di sini adalah **train asli TI** untuk contoh deskripsi dan dasar teks query retrieval. Ini berbeda dari train gabungan yang dipakai pada training NER. Di laptop, lokasi train asli biasanya `data\HUMAID-NER\train.parquet`; ubah argumen jika menjalankan generasi di laptop. Tokenizer dapat memakai folder BERTweet lokal yang identik jika checkpoint DAPT v3 hanya tersedia di TI.

Hasil generasi:

```text
data\descriptions_rag_seed42\
  descriptions_broadscan.json   deskripsi multi-view untuk training BroadScan
  descriptions_refine.json      deskripsi single-view untuk training Refine
  descriptions_inference.json   single-view disesuaikan dengan maksimal 5 contoh train
  description_audit.json        query, ID sumber, skor retrieval, panjang token
  description_manifest.json    parameter, sumber contoh, hash indeks
```

BroadScan dan Refine tidak menerima contoh berlabel pada prompt akhir deskripsi. Contoh berlabel sampai lima per tipe hanya masuk prompt akhir tahap inferensi. Query retrieval ketiga tahap boleh menggunakan teks dari train asli, tanpa penanda mention. Tidak ada penggunaan validation/test untuk generasi. Dokumen hipotetis hanya menjadi query pencarian; tidak digunakan sebagai bukti pada prompt akhir.

Nilai rujukan RAG yang dipakai: BGE-M3, D=20, ekstraksi fakta/query hipotetis temperature 0.5 dan top_p 0.9, top-k sampling dinonaktifkan. Generasi deskripsi mengikuti OpenBioNER-v2: temperature 0.5, top_p 1.0. Teacher LLaMA-3.1-8B-Instruct mengikuti proposal; jurnal RAG memakai Sailor2-20B-Chat untuk ekstraksi fakta. Jadi implementasi ini adalah adaptasi metode ke domain bencana dan proposal, bukan replikasi identik eksperimen budaya Indonesia.

Jika konteks 8.192 token tidak cukup, skrip berhenti dengan pesan yang jelas. Naikkan `--context`, misalnya 16384, lalu jalankan ulang; CPU/RAM dan waktu akan bertambah. Jangan mengurangi D diam-diam lalu mengaku tetap memakai D=20. Jika jumlah entri fakta kurang dari 20, periksa dokumen/ekstraksi dahulu.

Untuk pembanding tanpa RAG yang terkontrol, jalankan perintah `generate` yang sama dengan `--mode no-rag` dan folder baru `--output-dir data\descriptions_no_rag_seed42`. Gunakan teacher, seed, batas token, dan protokol training yang sama. Deskripsi LLaMA lama tidak menggantikan kontrol ini karena parameter generasinya belum diverifikasi.

5. **Training NER di KOMPUTER TI**

Sebelum training utama, tinjau 30 deskripsi yang dihasilkan: makna 10 label, multi-view BroadScan, fokus Refine, dan kesesuaian deskripsi inferensi. Checkpoint utama perlu dilatih menggunakan deskripsi RAG yang sudah final. Mengganti JSON pada checkpoint yang dilatih tanpa RAG hanya merupakan pergantian deskripsi saat inferensi, bukan model yang dilatih dengan RAG.

Saat pemeriksaan terakhir, GPU 24 GB masih dipakai proses lain dan tersisa sekitar 3,9 GB. Tidak ada proses yang dihentikan. Uji CPU membuktikan integrasi, belum membuktikan training GPU penuh akan muat. Jalankan pilot batch 1 setelah GPU tersedia. Pada kode saat ini, batch 1 berarti batch optimizer 1; tidak ada asumsi gradient accumulation 16.

Pilot 256 baris dengan deskripsi RAG:

```powershell
.\.venv\Scripts\python.exe -m openbioner.train --dataset humaid --backbone bertweet --input_path data\HUMAID-NER_typo_seed42_full --entity_description_path data\descriptions_rag_seed42 --output_dir outputs\bertweet_v3_rag_typo_pilot256 --batch 1 --seed 42 --lr 4e-6 --neg_weight 0.1 --max_sequence_length 128 --max_description_length 48 --max_samples 256
```

Setelah pilot berjalan, training seluruh data memakai output baru dan tanpa `--max_samples`:

```powershell
.\.venv\Scripts\python.exe -m openbioner.train --dataset humaid --backbone bertweet --input_path data\HUMAID-NER_typo_seed42_full --entity_description_path data\descriptions_rag_seed42 --output_dir outputs\bertweet_v3_rag_typo_seed42 --batch 1 --seed 42 --lr 4e-6 --neg_weight 0.1 --max_sequence_length 128 --max_description_length 48
```

Kode training yang sudah kamu push menjalankan lima kelompok BroadScan, masing-masing dua tipe dan satu pass, masking 0.3; lalu Refine seluruh sepuluh tipe selama dua epoch, masking 0.5. Tiga head proyeksi dan NEG dinamis tetap dipakai. Pengelompokan 5×2 merupakan adaptasi sepuluh tipe HUMAID. LR 4e-6 mengikuti kode saat ini; batch 1 dan batas deskripsi 48 dipilih untuk pengujian sumber daya/data. `neg_weight=0.1` adalah kandidat awal yang perlu divalidasi, bukan nilai optimum yang sudah terbukti atau angka wajib jurnal.

Untuk uji alur sebelum RAG selesai, boleh mengganti path deskripsi pilot menjadi `data\descriptions_legacy` dan output menjadi `outputs\bertweet_v3_legacy_pilot256`. Hasilnya merupakan pilot dengan deskripsi lama, bukan eksperimen utama RAG. Batas 48 akan memangkas deskripsi lama yang panjang pada loader, sehingga hasil itu hanya pemeriksaan alur.

6. **Validasi dari inference setelah checkpoint NER tersedia**

Gunakan `refine_epoch_1` dan `refine_epoch_2` hasil training NER. Checkpoint DAPT saja tidak memiliki head NER terlatih; evaluator sengaja menolaknya.

Contoh validasi penuh memakai deskripsi Refine yang tersimpan pada checkpoint:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_humaid_cross_encoder.py --checkpoint outputs\bertweet_v3_rag_typo_seed42\refine_epoch_1 --data-dir data --split validation --output-dir outputs\eval_rag_typo_refine1 --device cpu
.\.venv\Scripts\python.exe scripts\evaluate_humaid_cross_encoder.py --checkpoint outputs\bertweet_v3_rag_typo_seed42\refine_epoch_2 --data-dir data --split validation --output-dir outputs\eval_rag_typo_refine2 --device cpu
```

Jika mengevaluasi deskripsi inferensi yang disesuaikan menurut proposal, gunakan pilihan berikut secara konsisten untuk seluruh kondisi/epoch yang dibandingkan:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_humaid_cross_encoder.py --checkpoint outputs\bertweet_v3_rag_typo_seed42\refine_epoch_2 --description-file data\descriptions_rag_seed42\descriptions_inference.json --data-dir data --split validation --output-dir outputs\eval_rag_typo_refine2_adapted --device cpu
```

Untuk uji cepat sebelum validasi penuh, gunakan output baru dan tambahkan `--limit 100`. Skor subset ditandai `preliminary_subset=true` dan tidak boleh disebut skor seluruh validation. CPU menjaga VRAM; `--device cuda` tersedia bila kamu sengaja ingin memakai GPU. CPU dengan sebelas pasangan deskripsi per window dapat lambat.

Setiap folder evaluasi berisi `metrics.json` dengan precision/recall/F1 micro dan per tipe, serta `predictions.jsonl` berisi prediksi dan TP/FP/FN per tweet. `--save-probabilities` menambahkan probabilitas semua sebelas kelas untuk setiap subtoken. Evaluator memakai window berdasarkan teks saja, mencakup tweet tanpa entitas, dan membandingkan **offset karakter serta tipe persis**. Gold baru dibaca setelah prediksi selesai.

Decoder awal menggabungkan run tipe subtoken; dua mention berdekatan dengan tipe sama dapat bergabung. URL/mention/emoji yang dinormalisasi dan tidak bisa dipetakan tepat ke subtoken memakai rata-rata probabilitas seluruh kata; jumlah fallback dilaporkan. Ini keterbatasan yang perlu dicatat pada F1 sementara. F1 span karakter ini belum otomatis sama dengan skor seqeval pada implementasi benchmark asal. Training HUMAID lalu validasi HUMAID merupakan evaluasi dalam dataset, bukan bukti zero-shot pada dataset/tipe baru.

Pilih epoch/protokol berdasarkan validation. Test tetap disimpan untuk pengukuran akhir setelah keputusan metode dan parameter selesai. Framework benchmark, prompt baseline, dan pengujian zero-shot lintas dataset bisa disusun sesudah jalur utama ini berfungsi. Komponen proposal lain, termasuk filter relevansi kalimat berbasis LLaMA pada penyiapan korpus, belum dibuktikan terhubung oleh paket ini.

**Bukti pemeriksaan dan rujukan**

Uji BERTweet v3 nyata pada CPU: output sebelas kelas, loss/gradient finite, state dapat dimuat ulang dengan logits identik; nol optimizer step dan tidak mengubah checkpoint. Evaluator diuji dengan encoder acak kecil: prediksi tetap sama saat gold diubah, tweet tanpa entitas tetap dihitung. Enam pengujian RAG memakai teacher/embedding tiruan untuk menguji aliran data, parameter sampling, sumber bukti, indeks, dan pemisahan tahap. LLaMA dan BGE-M3 nyata belum dijalankan untuk generasi RAG. Tidak ada F1 NER terlatih yang dihasilkan oleh pemeriksaan ini. Laporan ringkas tersedia di folder `verification`.

[Proposal revisi](https://drive.google.com/file/d/1lb4Sc8kDQCHDVCRHOLSruUmBsjp1rx6b/view) bagian 3.3.4.3–3.3.4.4 menjadi dasar penempatan RAG dan arsitektur. [OpenBioNER-v2](https://drive.google.com/file/d/1gq6pItHq3vy4IJqtrVEHZSWx1qkfgtbn/view) bagian 4.3 dan 5.5 membedakan deskripsi training dari deskripsi inferensi dengan contoh dan menjelaskan sampling deskripsi. [Injecting Knowledge from Social Science Journals...](https://drive.google.com/file/d/1oqep12KIQqtE8sxbvcMB1FhU9fTyJ3rI/view) bagian 3.2–3.3 dan 4.1 mendasari ekstraksi fakta, query hipotetis, dan retrieval. [Folder pengetahuan bencana](https://drive.google.com/drive/folders/1xocwt_e7xeHKXBX64850YB1fELpqBA3A) adalah sumber isi RAG.

Dokumentasi implementasi: [BGE-M3](https://huggingface.co/BAAI/bge-m3), [SentenceTransformer](https://sbert.net/docs/package_reference/sentence_transformer/model.html), [llama-cpp-python CPU wheels](https://llama-cpp-python.readthedocs.io/en/latest/#installation), dan [API Llama](https://llama-cpp-python.readthedocs.io/en/latest/api-reference/).
