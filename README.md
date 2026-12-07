# FactKG: Hướng Dẫn Thực Nghiệm factKG: Fact Verification via Reasoning on Knowledge Graphs

> **Repository:** Tài liệu hướng dẫn cài đặt và tái lập thực nghiệm cho mã nguồn tại [https://github.com/hieplevan/CS221.git](https://github.com/hieplevan/CS221.git)

Tài liệu này hướng dẫn **từng bước một** để cài đặt môi trường, chuẩn bị dữ liệu và chạy lại toàn bộ các thực nghiệm kiểm chứng câu nhận định (*Fact Verification*) trên bộ dữ liệu **FactKG** (DBpedia 2015), bao gồm hai nhánh chính:
1. **`Claim_Only/`**: Đánh giá thuần văn bản (`BlueBERT`, `BERT`, `Flan-T5`, `DeBERTa-v3-base`).
2. **`With_Evidence/`**: Đánh giá có truy xuất bằng chứng từ DBpedia Knowledge Graph (`FactKG`, `MHGCI`, `Fact-or-Fiction`).

---

## 1. Cấu trúc thư mục

```text
CS221/
├── Claim_Only/                              # Nhóm không sử dụng Knowledge Graph
│   ├── bert_classification.py               # Fine-tune BlueBERT, BERT, DeBERTa-v3-base
│   └── flan_xl_zeroshot.py                  # Đánh giá Zero-shot Flan-T5
│
├── With_Evidence/                           # Nhóm có truy xuất bằng chứng DBpedia 2015
│   ├── FactKG/                              # Baseline FactKG (BERT & GEAR)
│   │   ├── with_evidence/
│   │   │   ├── retrieve/                    # relation_predict & hop_predict
│   │   │   └── classifier/                  # baseline.py (cat / gear) & preprocess.py
│   │   └── requirements.txt
│   │
│   ├── MHGCI/                               # MHGCI Retriever + BERT & GEAR
│   │   ├── data/                            # Chứa factkg/*.pickle & dbpedia
│   │   ├── retrieved/                       # data_process.py, dev_data.py, train.py
│   │   ├── with_evidence/classifier/        # baseline.py (cat / gear) & preprocess.py
│   │   └── requirements.txt
│   │
│   └── Fact_or_Fiction/                     # Single-Step Subgraph Retrieval + BERT
│       ├── constants.py                     # Cấu hình đường dẫn data/models/results
│       ├── glocal_settings.py               # Cấu hình chạy full / small dataset
│       ├── retrieve_subgraphs.py            # Trích xuất đồ thị con (Single-Step)
│       ├── run_stuff.py                     # Script train & evaluate chính
│       ├── train.py / evaluate.py / models.py / datasets.py / kg.py / utils.py
│       └── requirements.txt
│
└── README.md                                # Tài liệu hướng dẫn thực nghiệm
```

---

## 2. Bước 1 — Chuẩn bị môi trường & cài đặt thư viện

### 2.1. Clone repository & chuẩn bị 2 môi trường Python riêng biệt
Khuyên dùng **Python 3.10** (hỗ trợ 3.9–3.11, **không dùng 3.12+** để tránh lỗi tương thích `torch==2.0.1` và `numpy==1.25.2`) cùng GPU có ít nhất **16–24 GB VRAM** (ví dụ RTX 3090, RTX 4090, RTX 6000):

```bash
git clone https://github.com/hieplevan/CS221.git
cd CS221
```

### 2.2. Tạo và cài đặt thư viện cho từng môi trường (tránh xung đột phiên bản)

1. **Môi trường 1 (`env_factkg` — dùng cho `Claim_Only`, `FactKG`, `MHGCI`):**
   ```bash
   python -m venv env_factkg
   # Windows PowerShell: env_factkg\Scripts\Activate.ps1
   # Linux / macOS:      source env_factkg/bin/activate

   pip install --upgrade pip
   pip install "torch>=2.0,<2.6" "numpy<2" transformers==4.29.2 datasets pytorch-lightning==1.8.6 sentencepiece protobuf pandas==2.0.2 scikit-learn tqdm wandb termcolor opt_einsum pyyaml
   ```
   *(Lưu ý: ghim `"torch>=2.0,<2.6"` và `"numpy<2"` để tránh xung đột `pandas==2.0.2` / `transformers==4.29.2` và lỗi `weights_only=True` của PyTorch 2.6+; `pytorch-lightning==1.8.6` bắt buộc cho `relation_predict/main.py`; `sentencepiece` và `protobuf` bắt buộc cho `DeBERTa-v3-base` và `Flan-T5`.)*

2. **Môi trường 2 (`env_fof` — dùng riêng cho `Fact_or_Fiction`):**
   ```bash
   python -m venv env_fof
   # Windows PowerShell: env_fof\Scripts\Activate.ps1
   # Linux / macOS:      source env_fof/bin/activate

   pip install --upgrade pip
   pip install -r With_Evidence/Fact_or_Fiction/requirements.txt
   ```

### 2.3. Chế độ chạy Offline (nếu máy chủ không có Internet)
Nếu chạy trên server nội bộ không kết nối mạng:
1. Tải sẵn các model HuggingFace (`bert-base-uncased`, `bert-base-cased`, `microsoft/deberta-v3-base`, `bionlp/bluebert_pubmed_mimic_uncased_L-12_H-768_A-12`, `google/flan-t5-xl`) về thư mục cục bộ.
2. Đặt biến môi trường trước khi chạy Python:
   ```bash
   export HF_HUB_OFFLINE=1
   export TRANSFORMERS_OFFLINE=1
   export WANDB_MODE=disabled
   ```
   *(Trên Windows PowerShell: `$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"; $env:WANDB_MODE="disabled"`)*

---

## 3. Bước 2 — Chuẩn bị bộ dữ liệu FactKG & DBpedia 2015

Tải bộ dữ liệu chính thức của **FactKG & DBpedia 2015** tại Google Drive của tác giả:
- **Link tải dữ liệu chính thức (Google Drive):** [FactKG Dataset & DBpedia 2015](https://drive.google.com/drive/folders/1q0_MqBeGAp5_cBJCBf_1alYaYm14OeTk?usp=share_link)
- **Repository gốc của FactKG:** [https://github.com/jiho283/FactKG](https://github.com/jiho283/FactKG)

Các file cần có sau khi tải:
1. **Dữ liệu claim:**
   - `factkg_train.pickle` (~86k claims)
   - `factkg_dev.pickle` (~13k claims)
   - `factkg_test.pickle` (9.041 claims — phủ 5 dạng suy luận: `1-hop`, `Multi-hop`, `Conjunction`, `Existence`, `Negation` và 2 văn phong: `Written`, `Colloquial`)
2. **Knowledge Graph & danh sách quan hệ:**
   - `dbpedia_2015_undirected_light.pickle` (đồ thị DBpedia 2015 vô hướng bản rút gọn)
   - `relations_for_final.pickle` (danh sách các quan hệ dùng cho Retriever của FactKG & MHGCI)

Đặt một bản vào thư mục chung `./data_factkg/` ở gốc project để dùng cho nhánh `Claim_Only/`, và copy/symlink vào thư mục `data/` của từng repo trong `With_Evidence/` theo hướng dẫn ở Mục 5.

---

## 4. Bước 3 — Chạy nhóm `Claim_Only` (`Claim_Only/`)

> **Lưu ý chung:** Mỗi mục **4**, **5.1**, **5.2**, **5.3** đều mặc định bắt đầu từ thư mục gốc `CS221/` (kích hoạt `env_factkg` cho mục 4, 5.1, 5.2 và `env_fof` cho mục 5.3). Sau khi xong mỗi mục, quay lại `CS221/` trước khi chạy mục tiếp theo.

Di chuyển vào thư mục `Claim_Only/`:
```bash
cd Claim_Only
```

### 4.1. Huấn luyện & đánh giá 3 mô hình Encoder (`BlueBERT`, `BERT`, `DeBERTa-v3-base`)
Tất cả chạy qua `bert_classification.py` với **3 epochs**, linear scheduler:

1. **BlueBERT:**
```bash
python bert_classification.py \
  --model_name bionlp/bluebert_pubmed_mimic_uncased_L-12_H-768_A-12 \
  --exp_name bluebert_claim_only \
  --train_data_path ../data_factkg/factkg_train.pickle \
  --valid_data_path ../data_factkg/factkg_test.pickle \
  --scheduler linear \
  --batch_size 64 \
  --eval_batch_size 64 \
  --total_epoch 3
```

2. **BERT (`bert-base-uncased`):**
```bash
python bert_classification.py \
  --model_name bert-base-uncased \
  --exp_name bert_claim_only \
  --train_data_path ../data_factkg/factkg_train.pickle \
  --valid_data_path ../data_factkg/factkg_test.pickle \
  --scheduler linear \
  --batch_size 64 \
  --eval_batch_size 64 \
  --total_epoch 3
```

3. **DeBERTa-v3-base (`microsoft/deberta-v3-base`):**
```bash
python bert_classification.py \
  --model_name microsoft/deberta-v3-base \
  --exp_name deberta_v3_claim_only \
  --train_data_path ../data_factkg/factkg_train.pickle \
  --valid_data_path ../data_factkg/factkg_test.pickle \
  --scheduler linear \
  --batch_size 32 \
  --eval_batch_size 64 \
  --total_epoch 3
```
*(Nếu chạy offline, thay giá trị `--model_name` bằng đường dẫn thư mục model đã tải về máy.)*

### 4.2. Đánh giá Zero-shot với `Flan-T5`
```bash
python flan_xl_zeroshot.py \
  --valid_data_path ../data_factkg/factkg_test.pickle \
  --model_name google/flan-t5-xl
```

### 4.3. Chạy thí nghiệm Style Generalization (`W → W`, `W → C`, `C → C`, `C → W`)
1. Tách các file `factkg_{train,dev,test}.pickle` thành 2 phần dựa trên metadata `types`:
   - **Written (`W`):** các mẫu thỏa mãn `"written" in sample["types"]`
   - **Colloquial (`C`):** các mẫu còn lại (`"written" not in sample["types"]`)
2. Lần lượt truyền `--train_data_path` là tập `W` (hoặc `C`) và `--valid_data_path` là tập `test_W` rồi `test_C` vào `bert_classification.py` để thu đủ 4 ô `W → W`, `W → C`, `C → C`, `C → W`.

---

## 5. Bước 4 — Chạy nhóm `With_Evidence` (`With_Evidence/`)

> **Lưu ý:** Đảm bảo bạn đang đứng tại thư mục gốc `CS221/` trước khi bắt đầu từng mục `5.1`, `5.2`, hoặc `5.3`.

### 5.1. Phương pháp 1: FactKG (`With_Evidence/FactKG/`)

```bash
cd With_Evidence/FactKG
```

#### Bước A: Tiền xử lý & huấn luyện 2 bộ Retriever tách rời
1. **Tiền xử lý dữ liệu Retriever** (tạo `total_data.pkl`, `train.json`, `dev.json`, `test.json` vào `with_evidence/retrieve/model/`):
   ```bash
   cd with_evidence/retrieve/data
   python data_preprocess.py \
     --data_directory_path ../../../../../data_factkg \
     --output_directory_path ../model
   ```
2. Đặt `relations_for_final.pickle` vào `with_evidence/retrieve/model/relation_predict/` (hoặc chỉnh đường dẫn `relation_path` / `data_path` trong `with_evidence/retrieve/model/config/relation_predict_top3.yaml` và `hop_predict.yaml`).
3. **Train & Eval Relation Predictor (dự đoán top-3 quan hệ):**
   ```bash
   cd ../model/relation_predict
   python main.py --mode train --config ../config/relation_predict_top3.yaml
   # Checkpoint sau khi train nằm tại ./lightning_logs/version_0/checkpoints/*.ckpt
   python main.py --mode eval --config ../config/relation_predict_top3.yaml --model_path ./lightning_logs/version_0/checkpoints/<ten_file_ckpt>
   ```
4. **Train & Eval Hop Predictor (dự đoán độ dài 1/2/3-hop):**
   ```bash
   cd ../hop_predict
   python main.py --mode train --config ../config/hop_predict.yaml
   python main.py --mode eval --config ../config/hop_predict.yaml --model_path ./model.pth
   ```

#### Bước B: Huấn luyện & đánh giá Classifier (`BERT` và `GEAR`)
Quay về thư mục `with_evidence/classifier/`:
```bash
cd ../../../classifier

# 1. Chạy FactKG (BERT):
python baseline.py \
  --data_path ../../../../data_factkg \
  --kg_path ../../../../data_factkg/dbpedia_2015_undirected_light.pickle \
  --model_cls cat \
  --lr 5e-5 \
  --epoch 10

# 2. Chạy FactKG (GEAR):
python baseline.py \
  --data_path ../../../../data_factkg \
  --kg_path ../../../../data_factkg/dbpedia_2015_undirected_light.pickle \
  --model_cls gear \
  --lr 5e-5 \
  --epoch 10
```
*(Để chạy Style Generalization `W/C` cho FactKG, thay dữ liệu trong `--data_path` bằng các tập đã tách theo văn phong `W` và `C` tương ứng.)*

---

### 5.2. Phương pháp 2: MHGCI (`With_Evidence/MHGCI/`)

```bash
cd With_Evidence/MHGCI
```

#### Bước A: Đặt dữ liệu đúng vị trí
Tạo thư mục `data/factkg/` (chưa có sẵn trên GitHub) và chép dữ liệu vào đúng vị trí:
```bash
mkdir -p data/factkg
```
- Đặt `factkg_train.pickle`, `factkg_dev.pickle`, `factkg_test.pickle` vào `With_Evidence/MHGCI/data/factkg/`
- Đặt `dbpedia_2015_undirected_light.pickle` và `relations_for_final.pickle` vào `With_Evidence/MHGCI/data/`

#### Bước B: Tiền xử lý & huấn luyện MHGCI Retriever
```bash
cd retrieved

# 1. Tạo dữ liệu huấn luyện & validation cho Retriever
python data_process.py
python dev_data.py

# 2. Huấn luyện Retriever thống nhất (20 epochs)
python train.py --experiment_name mhgci_exp --wandb_use False

# 3. Chạy suy luận trên tập test để sinh file result_eval.json
python train.py --load_path ./model/mhgci_exp.pt --wandb_use False
```
*(Nếu chạy offline trên model cục bộ, truyền thêm `--model_name_or_path <duong_dan_bert_base_uncased>`.)*

#### Bước C: Grounding đường đi lên DBpedia & chạy Classifier (`BERT` và `GEAR`)
```bash
cd ../with_evidence/classifier

# 1. Chạy MHGCI (BERT):
python baseline.py \
  --data_path ../../data/factkg \
  --kg_path ../../data/dbpedia_2015_undirected_light.pickle \
  --model_cls cat \
  --mode train \
  --epoch 3

# 2. Chạy MHGCI (GEAR):
python baseline.py \
  --data_path ../../data/factkg \
  --kg_path ../../data/dbpedia_2015_undirected_light.pickle \
  --model_cls gear \
  --mode train \
  --epoch 3
```

---

### 5.3. Phương pháp 3: Fact-or-Fiction (`With_Evidence/Fact_or_Fiction/`)

```bash
cd With_Evidence/Fact_or_Fiction
```

#### Bước A: Đặt dữ liệu đúng theo `constants.py`
Tạo sẵn 2 thư mục dữ liệu (bạn có thể copy/symlink hoặc sửa `DATA_PATH` trong `constants.py`):
```bash
mkdir -p data/factkg data/dbpedia
```
- Đặt `factkg_train.pickle`, `factkg_dev.pickle`, `factkg_test.pickle` vào `data/factkg/`
- Đặt `dbpedia_2015_undirected_light.pickle` vào `data/dbpedia/`

#### Bước B: Trích xuất đồ thị con bằng luật logic (Single-Step)
Phương pháp này **không cần huấn luyện Retriever**, chạy lệnh sau với cờ `--fill_if_empty` để tạo đủ các file `subgraphs_direct_filled_*.pkl`:
```bash
python retrieve_subgraphs.py --dataset_type all --method direct --fill_if_empty
```
Kết quả đồ thị con được lưu tự động vào `data/subgraphs/`.

#### Bước C: Huấn luyện & đánh giá mô hình `BERT` trên đồ thị con
```bash
python run_stuff.py fact_or_fiction_bert \
  --subgraph_type direct_filled \
  --batch_size 32 \
  --learning_rate 1e-5 \
  --n_epochs 5
```
- Mô hình tốt nhất theo tập `dev` sẽ được lưu vào `models/` và kết quả đánh giá chi tiết theo 5 dạng suy luận trên `factkg_test` được lưu vào `results/`.

---

## 6. Bảng kết quả đối chiếu chuẩn

### 6.1. Kết quả tổng thể trên `factkg_test`

| Nhóm | Phương pháp | Total | 1-hop | Multi-hop | Conjunction | Existence | Negation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Claim-Only** | BlueBERT | 58.50% | 59.93% | 54.64% | 60.31% | 55.98% | 59.36% |
| **Claim-Only** | BERT | 63.05% | 64.99% | 60.25% | 61.94% | 65.17% | 65.37% |
| **Claim-Only** | Flan-T5 | 63.23% | 68.29% | 63.13% | 66.34% | 55.06% | 54.19% |
| **Claim-Only** | DeBERTa-v3-base | 72.51% | 76.23% | 75.08% | 68.30% | 70.69% | 74.51% |
| **With Evidence** | FactKG (BERT) | 81.34% | 83.18% | 69.58% | 86.05% | 84.83% | 82.11% |
| **With Evidence** | FactKG (GEAR) | 82.97% | 88.14% | 71.82% | 81.23% | 95.52% | 87.06% |
| **With Evidence** | MHGCI (BERT) | 83.65% | 82.92% | 73.11% | 87.94% | 98.16% | 80.11% |
| **With Evidence** | MHGCI (GEAR) | 84.51% | 87.36% | 75.08% | 84.03% | **98.39%** | 85.77% |
| **With Evidence** | **Fact-or-Fiction** | **93.61%** | **97.47%** | **80.61%** | **97.12%** | 98.00% | **95.28%** |

### 6.2. Kết quả Style Generalization (`Written` vs. `Colloquial`)

| Input Type | Model | W → W | W → C | C → C | C → W |
| :--- | :--- | :---: | :---: | :---: | :---: |
| *Claim Only* | BlueBERT | 61.72% | 53.92% | 54.97% | 61.29% |
| *Claim Only* | BERT | 75.51% | 62.58% | 67.75% | 67.60% |
| *Claim Only* | DeBERTa-v3-base | 79.11% | 69.41% | 74.96% | 77.17% |
| *With Evidence* | FactKG (BERT) | 80.96% | 79.70% | 85.30% | 80.18% |
| *With Evidence* | FactKG (GEAR) | 78.35% | 78.10% | 86.67% | 78.09% |
| *With Evidence* | MHGCI (BERT) | 85.74% | **81.40%** | 86.91% | 84.79% |
| *With Evidence* | MHGCI (GEAR) | 84.70% | 78.68% | 85.97% | 81.72% |
| *With Evidence* | **Fact-or-Fiction** | **94.23%** | 80.65% | **93.58%** | **91.80%** |

---

### 6.3. So sánh kết quả Paper gốc và Thực nghiệm tái lập (Paper vs. Reproduce)

#### Bảng A — So sánh trên `factkg_test` (`Claim-Only` & `With Evidence`)

| Nhóm | Mô hình | Nguồn | Total | 1-hop | Multi-hop | Conjunction | Existence | Negation |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Claim-Only* | **BlueBERT** | Paper | 59.93% | 60.03% | 57.79% | 60.15% | 59.89% | 58.90% |
| *Claim-Only* | **BlueBERT** | Reproduce | 58.50% | 59.93% | 54.64% | 60.31% | 55.98% | 59.36% |
| *Claim-Only* | **BERT** | Paper | 65.20% | 69.64% | 70.06% | 63.31% | 61.84% | 63.62% |
| *Claim-Only* | **BERT** | Reproduce | 63.05% | 64.99% | 60.25% | 61.94% | 65.17% | 65.37% |
| *Claim-Only* | **Flan-T5** | Paper | 62.70% | 62.17% | 60.67% | 69.66% | 55.29% | 55.02% |
| *Claim-Only* | **Flan-T5** | Reproduce | 63.23% | 68.29% | 63.13% | 66.34% | 55.06% | 54.19% |
| *With Evidence* | **FactKG** | Paper | 77.65% | 83.23% | 68.84% | 77.68% | 81.61% | 79.41% |
| *With Evidence* | **FactKG** | Reproduce | 81.34% | 83.18% | 69.58% | 86.05% | 84.83% | 82.11% |
| *With Evidence* | **MHGCI** | Paper | 84.41% | 84.12% | 72.09% | 87.88% | 98.16% | 85.20% |
| *With Evidence* | **MHGCI** | Reproduce | 83.65% | 82.92% | 73.11% | 87.94% | **98.16%** | 80.11% |
| *With Evidence* | **Fact-or-Fiction** | Paper | 93.49% | 97.40% | 80.32% | **97.51%** | 97.31% | 92.54% |
| *With Evidence* | **Fact-or-Fiction** | Reproduce | **93.61%** | **97.47%** | **80.61%** | 97.12% | **98.00%** | **95.28%** |

#### Bảng B — So sánh Style Generalization (`W → W`, `W → C`, `C → C`, `C → W`)

| Input Type | Model | Nguồn | W → W | W → C | C → C | C → W |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| *Claim Only* | BlueBERT | Paper | 64.76% | 56.28% | 58.77% | 63.92% |
| *Claim Only* | BlueBERT | Reproduce | 61.72% | 53.92% | 54.97% | 61.29% |
| *Claim Only* | BERT | Paper | 71.75% | 63.85% | 68.10% | 69.43% |
| *Claim Only* | BERT | Reproduce | 75.51% | 62.58% | 67.75% | 67.60% |
| *With Evidence* | **FactKG** | Paper | **81.00%** | 75.43% | 80.81% | 78.80% |
| *With Evidence* | **FactKG** | Reproduce | 80.96% | **79.70%** | **85.30%** | **80.18%** |

#### Giải thích sự chênh lệch giữa Paper và Thực nghiệm tái lập

1. **Tác giả đã chỉnh sửa lỗi dữ liệu sau khi công bố bài báo:**
   Trong `README` chính thức của repository [`jiho283/FactKG`](https://github.com/jiho283/FactKG), tác giả lưu ý rõ:
   > *"By correcting some errors in the dataset, the baseline performance may differ from the paper."*
   *(Tạm dịch: Do đã chỉnh sửa một số lỗi trong bộ dữ liệu phát hành, hiệu năng của các mô hình cơ sở có thể khác so với số liệu trong bài báo.)*
   Do đó, bản dữ liệu public hiện tại đã được làm sạch/sửa nhãn và bằng chứng so với bản dùng để in bảng trong paper ACL 2023.

2. **Đối chiếu nhánh `With Evidence` (`FactKG`, `MHGCI`, `Fact-or-Fiction`) giữa Paper và Reproduce:**
   - Với **FactKG**: bản **Reproduce** (nhánh BERT của repo) đạt **`81.34%`** trên `factkg_test` (cao hơn `77.65%` trong **Paper** trên bản dữ liệu cũ) và giữ ổn định trên *Style Generalization* (`80.96% / 79.70% / 85.30% / 80.18%`), phần lớn nhờ bản dữ liệu đã sửa lỗi của tác giả và khác biệt ngẫu nhiên khi duyệt đường đi DBpedia (`KG.walk`).
   - Với **MHGCI**: bản **Reproduce** (nhánh BERT mặc định trong repo) đạt **`83.65%`**, bám rất sát **`84.41%`** trong **Paper** — đặc biệt nhánh *Existence* khớp tuyệt đối **`98.16%`**, *Conjunction* đạt **`87.94%`** vs. `87.88%`, và *Multi-hop* đạt **`73.11%`** vs. `72.09%`; độ chênh nhẹ `0.76%` ở *Total* chủ yếu nằm ở *Negation* (`80.11%` vs. `85.20%`) và *1-hop* (`82.92%` vs. `84.12%`).
   - Với **Fact-or-Fiction**: bản **Reproduce** đạt **`93.61%`**, gần như trùng khớp với **`93.49%`** trong **Paper** (chênh chỉ `+0.12%`), với các nhánh `1-hop` (`97.47%` vs. `97.40%`), `Multi-hop` (`80.61%` vs. `80.32%`), `Conjunction` (`97.12%` vs. `97.51%`) và `Existence` (`98.00%` vs. `97.31%`) đều bám sát trong biên độ <0.7%.
