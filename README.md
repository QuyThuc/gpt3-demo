# Thực nghiệm tái lập bài báo *Language Models are Few-Shot Learners* với GPT-2

| | |
|---|---|
| **Tên học phần** | Các hệ thống thông minh  |
| **Lớp học phần** | 22.15 |
| **Tên đề tài (bài báo)** | *Language Models are Few-Shot Learners* — Brown et al., 2020 ([arXiv:2005.14165](https://arxiv.org/abs/2005.14165)) |
| **Nội dung thực hiện** | Fine-tune GPT-2 trên dữ liệu quy mô nhỏ theo năm nhóm nguồn của bài báo, rồi đánh giá theo Mục 3.1 (Language Modeling, Cloze, Completion), Mục 3.2 (Closed-Book QA), Mục 3.5 (Common Sense Reasoning) và Mục 3.9.1 (Arithmetic) |
| **Repository** | https://github.com/QuyThuc/gpt3-demo |

## Danh sách thành viên

| STT | Họ và tên | MSSV | GitHub ID | 
|---:|---|---|---|
| 1 | Lê Qúy Hoàng Thức | 102220298 | [@QuyThuc](https://github.com/QuyThuc) | 
| 2 | Hoàng Hương Bình | 102220266 | [@Huongbin](https://github.com/Huongbin) | 

---

## 1. Hướng dẫn sử dụng

### 1.1. Tổng quan quy trình

Quy trình gồm hai bước: **(1)** fine-tune GPT-2 để có mô hình, **(2)** dùng mô hình đó chạy các notebook đánh giá. Bốn notebook đánh giá độc lập với nhau, có thể chạy theo thứ tự bất kỳ.

| Notebook | Việc làm | Nền tảng | Thư mục đầu ra |
|---|---|---|---|
| `train/gpt2_small.ipynb` | Chuẩn bị dữ liệu, fine-tune (chọn Small/Medium/Large bằng `RUN_MODELS`), có checkpoint và resume | Kaggle | `/kaggle/working/GPT2_Experiment/` |
| `train/gpt2medium-train.ipynb` | Fine-tune GPT-2 Medium, đo perplexity trước/sau (kể cả WikiText-2), nén kết quả | Kaggle | `/kaggle/working/` (`models/`, `results/`) |
| `experiments/gpt3-3-1.ipynb` | Mục 3.1: PTB, LAMBADA, HellaSwag, StoryCloze | Kaggle | `/kaggle/working/sec31/` |
| `experiments/gpt3-3-2.ipynb` | Mục 3.2: Natural Questions, WebQuestions, TriviaQA | Kaggle | `/kaggle/working/sec32/` |
| `experiments/gpt3-3-5.ipynb` | Mục 3.5: PIQA, ARC-Easy, ARC-Challenge, OpenBookQA | Kaggle | `/kaggle/working/common_sense_gpt2/` |
| `experiments/gpt3-3-9-1.ipynb` | Mục 3.9.1: số học 10 phép tính | Kaggle hoặc Colab | Kaggle: `/kaggle/working/gpt3_arithmetic_repro/`; Colab: `MyDrive/gpt3_arithmetic_repro/` |

**Chuẩn bị chung:** tài khoản Kaggle đã xác minh số điện thoại. Trong notebook chọn **Accelerator = GPU T4** và bật **Internet = On** (dữ liệu được tải từ Hugging Face khi chạy). Với `gpt3-3-9-1.ipynb` chạy trên Colab: chọn `Runtime → Change runtime type → T4 GPU`; notebook tự gắn Google Drive để lưu kết quả.

> Cell đầu của các notebook `train/`, `gpt3-3-1` và `gpt3-3-2` cài `datasets==3.6.0`. Nên giữ nguyên phiên bản này vì một số bộ dữ liệu vẫn dùng script tải, mà các bản `datasets` mới hơn không còn hỗ trợ. Riêng `gpt3-3-5` dùng bản `datasets` mới và đọc PIQA trực tiếp từ bản Parquet nên không cần ghim phiên bản.

### 1.2. Bước 1 — Fine-tune (`train/`)

**Cách A — GPT-2 Small (hoặc bất kỳ cỡ nào, có resume):** dùng `train/gpt2_small.ipynb`

1. Tạo notebook mới trên Kaggle, import `train/gpt2_small.ipynb`.
2. Ở cell cấu hình chọn mô hình cần chạy:
   ```python
   RUN_MODELS = {"small": True, "medium": False, "large": False}
   ```
3. Chạy lần lượt các cell: cài thư viện, cấu hình, dữ liệu, hàm huấn luyện, chạy mô hình, tổng hợp kết quả.
4. Nếu phiên bị ngắt: tạo Kaggle Dataset từ output cũ, **Add Input**, rồi điền tên dataset vào `RESUME_DATASET`. Mô hình đã xong sẽ được bỏ qua, mô hình đang dở sẽ tiếp tục từ checkpoint gần nhất.

**Cách B — GPT-2 Medium (bản gọn, không checkpoint):** dùng `train/gpt2medium-train.ipynb`

1. Import notebook lên Kaggle; cấu hình mặc định đã là `RUN_MODELS = {"small": False, "medium": True, "large": False}`.
2. Chạy lần lượt các cell. Notebook này **không lưu checkpoint trung gian** (`save_strategy="no"`) nên nếu phiên bị ngắt thì cần chạy lại từ đầu (khoảng 40 phút trên T4). Cần resume thì dùng Cách A với `medium: True`.
3. Cell cuối nén kết quả thành `ket_qua_medium.zip`, `model_medium.zip` và `gpt2_medium.zip` để tải về hoặc tạo Kaggle Dataset cho Bước 2.

**Cấu hình huấn luyện**

| Thông số | Giá trị |
|---|---|
| Epoch / Sequence length | 3 / 128 |
| Learning rate / Weight decay | 5e-5 / 0,01 (AdamW) |
| Batch size | Small 4, Medium 2, Large 1 |
| Độ chính xác | fp16 (bf16 nếu GPU hỗ trợ) |
| Checkpoint | Cách A: mỗi 100 bước (Small, Medium), mỗi 500 bước (Large, bật gradient checkpointing). Cách B: không lưu |
| Đánh giá | sau mỗi epoch |

**Đầu ra Cách A** (`/kaggle/working/GPT2_Experiment/`): `models/` (mô hình + tokenizer), `checkpoints/`, `logs/`, `results/` (`metrics.csv`, `perplexity.csv`, `comparison.csv`, `training_loss.png`, `validation_loss.png`, `generated_text.txt`, `data_manifest.json`).
**Đầu ra Cách B:** `models/gpt2-medium/` (mô hình) và `results/` (`metrics.csv`, `perplexity.csv`, `comparison.csv`, `gpt2-medium_result.json`, `gpt2_medium_test.csv`, `generated_text.txt`, biểu đồ `du_lieu.png`, `so_sanh.png`). Bản đã chạy được lưu trong `Results/result_gpt2medium.zip`.

### 1.3. Bước 2 — Đánh giá (`experiments/`)

1. Tạo **Kaggle Dataset** chứa mô hình đã fine-tune (mỗi mô hình một thư mục có `config.json`, trọng số và tokenizer).
2. Import notebook cần chạy, **Add Input** dataset trên, chọn GPU T4, bật Internet.
3. Chạy lần lượt các cell. Kết quả được lưu từng bước nên chạy lại sẽ bỏ qua phần đã xong. Notebook tự bỏ qua mô hình không tìm thấy.
4. Lấy kết quả ở thư mục đầu ra trong bảng mục 1.1 (mỗi thư mục có `tables/` hoặc file CSV, biểu đồ PNG). Kết quả đã chạy của nhóm nằm trong thư mục `Results/`.

**Cách notebook tìm mô hình**

| Notebook | Cách tìm | Lưu ý |
|---|---|---|
| `gpt3-3-1`, `gpt3-3-2` | Quét `/kaggle/input` theo **tên thư mục** | Tên thư mục (hoặc tên dataset) phải đúng là `gpt2-small`, `gpt2-medium`, `gpt2-large` (trong lần chạy của nhóm: `/kaggle/input/datasets/quythuclehoang/gpt2-small` và `.../gpt2-medium`) |
| `gpt3-3-5`, `gpt3-3-9-1` | Đọc `config.json`, nhận **theo kích thước ẩn**: `n_embd = 768` là Small, `1024` là Medium | Tên thư mục không quan trọng. `gpt3-3-9-1` còn cho điền thẳng đường dẫn vào `MY_SMALL_PATH` / `MY_MEDIUM_PATH` nếu việc tự tìm chưa đúng |

**Tham số chính của từng notebook**

| Notebook | Tham số | Ý nghĩa | Giá trị đã dùng |
|---|---|---|---|
| `gpt3-3-1` | `RUN_SIZES` | Chọn cỡ mô hình đánh giá | cả 3 (chỉ tìm thấy Small, Medium) |
| | `INCLUDE_PRETRAINED` | Đánh giá thêm bản pretrained gốc | `False` |
| | `N_SAMPLES` | Số mẫu test mỗi bài (PTB dùng toàn bộ) | 1.000 |
| | `K_FEW` | Số mẫu few-shot tối đa (tự giảm nếu vượt 1.024 token) | LAMBADA 8, HellaSwag 10, StoryCloze 10 |
| | `RESUME_DIR` | Thư mục `sec31` của lần chạy trước để chạy tiếp | trống |
| `gpt3-3-2` | `N_SAMPLES` | Số mẫu mỗi bộ | 1.000 (NQ, WebQS, TriviaQA) |
| | `K_FEW`, `BEAMS`, `LEN_PEN`, `MAX_NEW` | Số mẫu few-shot tối đa, beam search, độ dài sinh tối đa | 64, 4, 0,6, 16 |
| | `RESUME_DIR` | Thư mục `sec32` của lần chạy trước | trống |
| `gpt3-3-5` | `N_TEST` | Số câu mỗi bộ dữ liệu | 500 |
| | `FEW_K` | K few-shot tối đa | PIQA/ARC 50, OpenBookQA 100 |
| `gpt3-3-9-1` | `PRESET` | `smoke` (40 mẫu, kiểm tra nhanh), `medium` (500 mẫu), `full` (2.000 mẫu như bài báo) | `medium` |
| | `K_FEW` | K few-shot, tự giảm cho vừa 1.024 token | 50 |
| | `DRY_RUN` | `True` để thử luồng chạy bằng mô hình giả, không cần GPU (không dùng số liệu này để báo cáo) | `False` |

Với `gpt3-3-9-1`, mọi dòng ở bước kiểm tra §5 của notebook cần hiện **PASS** trước khi chạy tiếp; phiên Colab bị ngắt thì chạy lại, notebook sẽ tiếp tục từ chỗ dở.

---

## 2. Giới thiệu

### 2.1. Bối cảnh

Bài báo *Language Models are Few-Shot Learners* giới thiệu GPT-3 (tối đa 175 tỷ tham số) và cho thấy mô hình ngôn ngữ đủ lớn có thể làm nhiều tác vụ ở chế độ **zero-shot, one-shot và few-shot** chỉ từ vài ví dụ trong prompt, không cập nhật trọng số. Bài mở đầu cho hướng học trong ngữ cảnh (*in-context learning*) và báo cáo kết quả theo kích thước từ 125M đến 175B tham số.

### 2.2. Mục tiêu

GPT-3 không truy cập được với nhóm và việc huấn luyện ở quy mô đó nằm ngoài tài nguyên cho phép, nên nhóm thực hiện một **phiên bản điều chỉnh, quy mô nhỏ** của thực nghiệm:

1. Dùng các mô hình **GPT-2 pretrained** làm điểm xuất phát: Small (124M) và Medium (355M).
2. **Fine-tune** trên khoảng 500.000 token lấy từ **năm nhóm nguồn dữ liệu** mà bài báo mô tả: Common Crawl (đã lọc), WebText2, Books1, Books2, Wikipedia.
3. **Đánh giá** mô hình sau fine-tune ở chế độ zero/one/few-shot theo Mục 3.1, 3.2, 3.5 và 3.9.1 của bài báo, với cùng cách đo (perplexity, accuracy, exact match) để đối chiếu với số liệu của GPT-3.
4. Khảo sát ảnh hưởng của **số lượng tham số** và **số ví dụ trong prompt** lên kết quả.

### 2.3. Phạm vi thực hiện thực tế

| Hạng mục | Trạng thái |
|---|---|
| Fine-tune GPT-2 Small (124M) | ✅ Hoàn thành |
| Fine-tune GPT-2 Medium (355M) | ✅ Hoàn thành |
| Mục 3.1: PTB, LAMBADA, HellaSwag | ✅ Hoàn thành (Small, Medium) |
| Mục 3.1: StoryCloze | ⏳ Chưa thực hiện được (xem mục 4.2) |
| Mục 3.2: Natural Questions, WebQuestions, TriviaQA | ✅ Hoàn thành (Small, Medium) |
| Mục 3.5: PIQA, ARC-Easy, ARC-Challenge, OpenBookQA | ✅ Hoàn thành (Small, Medium) |
| Mục 3.9.1: Số học (10 phép tính) | ✅ Hoàn thành (Small, Medium) |
| Đánh giá bản pretrained chưa fine-tune ở các mục trên | Để dành cho hướng phát triển (hiện chỉ đánh giá mô hình đã fine-tune) |

### 2.4. Điểm khác so với bài báo gốc

| Nội dung | Bài báo gốc | Thực nghiệm của nhóm |
|---|---|---|
| Mô hình lớn nhất | GPT-3 175B (125M đến 175B) | GPT-2 355M (124M, 355M) |
| Huấn luyện | Pre-training từ đầu trên khoảng 300 tỷ token | Fine-tune mô hình pretrained trên ~500 nghìn token |
| Dữ liệu | Bản gốc của năm nguồn | Nguồn công khai thay thế (mục 4.1) |
| Cửa sổ ngữ cảnh | 2.048 token | 1.024 token, nên số mẫu few-shot thực tế thấp hơn |
| Số mẫu đánh giá | Toàn bộ tập test; số học 2.000 mẫu | 500–1.000 mẫu mỗi bài (PTB dùng toàn bộ test) |
| Sinh văn bản | Beam search | Beam search (Mục 3.2), greedy (Mục 3.9.1) |
| Mục tiêu | Khảo sát few-shot khi tăng quy mô | Khảo sát xu hướng, không nhằm tái lập chính xác con số của GPT-3 |

Vì vậy kết quả nhằm **khảo sát xu hướng theo kích thước mô hình trong điều kiện tài nguyên hạn chế**, không nhằm tái lập chính xác con số của GPT-3.

---

## 3. Cấu trúc repository

```text
gpt3-demo/
├── train/
│   ├── gpt2_small.ipynb          # Chuẩn bị dữ liệu + fine-tune (chọn cỡ bằng RUN_MODELS, có resume)
│   └── gpt2medium-train.ipynb    # Fine-tune GPT-2 Medium (bản gọn, không checkpoint) + đo perplexity
├── experiments/
│   ├── gpt3-3-1.ipynb            # Đánh giá Mục 3.1
│   ├── gpt3-3-2.ipynb            # Đánh giá Mục 3.2
│   ├── gpt3-3-5.ipynb            # Đánh giá Mục 3.5 (Common Sense Reasoning)
│   └── gpt3-3-9-1.ipynb          # Đánh giá Mục 3.9.1 (Arithmetic)
├── dataset/                      # Bản lưu dữ liệu fine-tune đã xử lý (xem mục 4.1)
│   ├── train.jsonl
│   ├── validation.jsonl
│   ├── blocks.npz
│   └── data_manifest.json
└── Results/                      # Kết quả đã chạy của nhóm (file nén)
    ├── result_gpt2medium.zip     # Fine-tune GPT-2 Medium
    ├── result-gpt3-3-5.zip       # Mục 3.5
    └── result-gpt3-3-9-1.zip     # Mục 3.9.1
```

Kết quả Mục 3.1 và 3.2 được tổng hợp trong mục 5 của README này; notebook tương ứng tạo ra `section31_results.csv`, `section31_plots.png`, `section32_results.csv`, `section32_plots.png` khi chạy lại.

| Notebook | Nội dung | Mục bài báo |
|---|---|---|
| `train/gpt2_small.ipynb` | Chuẩn bị dữ liệu, fine-tune GPT-2, lưu mô hình, tổng hợp kết quả | Mục 2 |
| `train/gpt2medium-train.ipynb` | Fine-tune GPT-2 Medium, đo perplexity trên validation và WikiText-2 | Mục 2 |
| `experiments/gpt3-3-1.ipynb` | PTB, LAMBADA, HellaSwag, StoryCloze (zero/one/few-shot) | Mục 3.1 |
| `experiments/gpt3-3-2.ipynb` | Natural Questions, WebQuestions, TriviaQA (zero/one/few-shot, beam search) | Mục 3.2 |
| `experiments/gpt3-3-5.ipynb` | PIQA, ARC-Easy, ARC-Challenge, OpenBookQA (zero/one/few-shot) | Mục 3.5 |
| `experiments/gpt3-3-9-1.ipynb` | 10 phép tính số học, tự sinh dữ liệu (K = 0, 1, 50) | Mục 3.9.1 |

---

## 4. Dataset

### 4.1. Dữ liệu fine-tune

Mỗi nguồn lấy đúng **100.000 token** (đếm bằng GPT-2 Tokenizer). Common Crawl lọc, WebText2, Books1 và Books2 của bài báo không công khai đầy đủ, nên nhóm dùng nguồn thay thế sau (đúng như đã chạy):

| Nhóm nguồn trong bài báo | Nguồn nhóm đã dùng (Hugging Face) | Số văn bản | Ghi chú |
|---|---|---:|---|
| Common Crawl (filtered) | `HuggingFaceFW/fineweb` (`sample-10BT`) | 150 | Web lọc từ Common Crawl, **không phải bản lọc của OpenAI** |
| WebText2 | `Skylion007/openwebtext` | 116 | Bản tái tạo mở của WebText, **không phải WebText2 gốc** |
| Books1 | `bookcorpus/bookcorpus` | 391 | Thay thế cho Books1 |
| Books2 | `manu/project_gutenberg` (tiếng Anh) | 53 | Thay thế cho Books2 (không công khai) |
| Wikipedia | `wikimedia/wikipedia` (`20231101.en`) | 66 | Wikipedia tiếng Anh |

**Kết quả chuẩn bị dữ liệu:** 3.503 khối train và 408 khối validation, mỗi khối 128 token (khoảng 448 nghìn token train và 52 nghìn token validation).

**Tiền xử lý:** loại văn bản rỗng và ký tự lỗi, chuẩn hóa khoảng trắng, loại trùng lặp bằng hash, gộp các đoạn ngắn, **chia train/validation 90/10 theo từng văn bản trước khi cắt chuỗi** (tránh rò rỉ giữa hai tập), mã hóa bằng GPT-2 Tokenizer, cắt thành khối 128 token. Seed cố định là 42.

**Thư mục `dataset/`** lưu lại dữ liệu đã xử lý để tiện đối chiếu: `train.jsonl` (700 văn bản) và `validation.jsonl` (76 văn bản), mỗi dòng gồm `source` và `text` (tổng 776 văn bản, khớp với cột "Số văn bản" ở bảng trên); `blocks.npz` chứa các khối token (`train` 3.503×128, `val` 408×128); `data_manifest.json` ghi nguồn thực tế, số văn bản mỗi nguồn và mã băm SHA-256 của tập train. Khi chạy notebook, dữ liệu được chuẩn bị lại từ Hugging Face.

### 4.2. Dữ liệu đánh giá

| Bài | Nguồn (Hugging Face) | Tập | Số mẫu | K few-shot hiệu dụng |
|---|---|---|---|---|
| Penn Tree Bank | `ptb-text-only/ptb_text_only` | test | toàn bộ (3.761 câu) | — |
| LAMBADA | `EleutherAI/lambada_openai` | test | 1.000 / 5.153 | 8,0 (đặt 8) |
| HellaSwag | `Rowan/hellaswag` | validation | 1.000 / 10.042 | 10,0 (đặt 10) |
| StoryCloze | `Muennighoff/xstory_cloze` | — | **chưa thực hiện** | — |
| Natural Questions | `google-research-datasets/nq_open` | validation | 1.000 / 3.610 | 48,4 (đặt 64) |
| WebQuestions | `Stanford/web_questions` | test | 1.000 / 2.032 | 49,5 (đặt 64) |
| TriviaQA | `mandarjoshi/trivia_qa` (`rc.wikipedia.nocontext`) | validation | 1.000 / 7.993 | 35,2 (đặt 64) |
| PIQA (2 lựa chọn) | `ybisk/piqa` (bản Parquet) | validation | 500 | tối đa 50 |
| ARC-Easy, ARC-Challenge | `allenai/ai2_arc` | test | 500 mỗi bộ | tối đa 50 |
| OpenBookQA (4 lựa chọn) | `allenai/openbookqa` (`main`) | test | 500 | tối đa 100 |
| Số học (10 phép) | Tự sinh bằng notebook | — | 500 câu mỗi phép | 0, 1, 50 |

- **StoryCloze:** bản `Muennighoff/xstory_cloze` tại thời điểm chạy không có cấu hình tiếng Anh (`en`), chỉ có `ru, zh, es, ar, hi, id, te, sw, eu, my`. Bản gốc StoryCloze cần đăng ký để tải, nên nhóm chưa có nguồn thay thế phù hợp. Trong biểu đồ Mục 3.1, ô StoryCloze vì thế để trống. Hướng bổ sung: tải bản gốc sau khi đăng ký rồi đưa vào notebook `gpt3-3-1`.
- Mẫu one/few-shot được rút ngẫu nhiên (cố định theo seed) từ tập train; riêng LAMBADA lấy từ phần test không nằm trong 1.000 mẫu đánh giá.
- K few-shot tự giảm khi prompt vượt 1.024 token (cửa sổ ngữ cảnh của GPT-2).
- **Số học (Mục 3.9.1):** 10 phép gồm cộng/trừ 2 đến 5 chữ số (2D+, 2D−, 3D+, 3D−, 4D+, 4D−, 5D+, 5D−), nhân 2 chữ số (2Dx) và phép hỗn hợp một chữ số (1DC). Mỗi phép có 500 câu test không trùng nhau; ví dụ few-shot lấy từ một pool riêng 1.000 câu, không chứa câu test. Prompt có dạng `Q: What is 48 plus 76? A:`.

---

## 5. Kết quả

### 5.1. Fine-tune

| Mô hình | Tham số | Train loss (bước cuối) | Val loss | Perplexity sau fine-tune | Perplexity trước fine-tune | Giảm perplexity | Thời gian | GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-2 Small | 124,4M | 3,190 | 3,521 | 33,82 | 44,03 | 23,2% | ≈12,3–12,6 phút | 2,45 GB |
| GPT-2 Medium | 354,8M | 2,366 | 3,415 | 30,41 | 32,68 | 7,0% | ≈39,7 phút (*) | 6,62 GB |

(*) Số liệu Medium lấy từ `metrics.csv` trong `Results/result_gpt2medium.zip` (lần chạy hoàn chỉnh, không resume). Một lần chạy trước đó có resume từ `checkpoint-2200` (trong tổng khoảng 5.256 bước) chỉ ghi nhận thời gian của phần sau khi resume (≈25,4 phút), nên không phản ánh đủ thời gian huấn luyện. Cột "trước fine-tune" là perplexity của mô hình pretrained trên tập validation của nhóm.

Ngoài tập validation, nhóm đo thêm perplexity của Medium trên **WikiText-2 (test)**, một văn bản nằm ngoài dữ liệu fine-tune:

| GPT-2 Medium | Trước fine-tune | Sau fine-tune |
|---|---:|---:|
| Validation (dữ liệu của nhóm) | 32,68 | 30,41 |
| WikiText-2 (test) | 29,86 | 41,97 |

**Văn bản sinh ra** (prompt: *"Artificial intelligence is changing the world because"*):

- *Small:* "…it is becoming more powerful as a service and a form of communication, and it is not going away with us. In the long run, artificial intelligence will continue to be a tool of the government, but in the short term it will need a lot of work to get it out of the shadows."
- *Medium:* "…it enables us to do something incredibly useful: communicate and collaborate in an increasingly complex world. It's not the end-all be-all of artificial intelligence, but it's certainly a start. Today, we're talking about automation of tasks, artificial intelligence that can learn, artificial intelligence that can think"

### 5.2. Mục 3.1 — Language Modeling, Cloze, Completion

Giá trị trong ngoặc vuông là khoảng tin cậy bootstrap 95%. Cột "Small", "Medium" là mô hình **đã fine-tune**.

| Bài | Chỉ số | Chế độ | GPT-2 Small | GPT-2 Medium | GPT-3 175B (bài báo) |
|---|---|---|---|---|---|
| PTB | Perplexity | zero | 137,6 | 119,1 | 20,5 |
| LAMBADA | Accuracy (%) | zero | 24,6 [22,0–27,3] | 26,2 [23,5–28,8] | 76,2 |
| | | one | 3,5 [2,4–4,7] | 5,6 [4,2–7,1] | 72,5 |
| | | few | 8,7 [7,0–10,5] | 9,0 [7,3–10,8] | 86,4 |
| LAMBADA | Perplexity | zero | 86,8 [72,0–104,7] | 62,3 [51,7–74,8] | 3,00 |
| | | one | 16.083 [12.327–21.490] | 11.945 [9.088–15.489] | 3,35 |
| | | few | 1.732 [1.381–2.162] | 1.310 [1.069–1.633] | 1,92 |
| HellaSwag | Accuracy (%) | zero | 32,6 [29,6–35,5] | 44,4 [41,4–47,5] | 78,9 |
| | | one | 32,7 [29,7–35,7] | 44,3 [41,3–47,3] | 78,1 |
| | | few | 32,5 [29,5–35,3] | 43,7 [40,7–46,7] | 79,3 |
| StoryCloze | Accuracy (%) | — | chưa thực hiện | chưa thực hiện | 83,2 / 84,7 / 87,7 |

Chênh lệch ghép cặp *few − zero* (điểm accuracy): LAMBADA −15,9 [−18,9; −12,7] (Small) và −17,2 [−20,6; −14,0] (Medium); HellaSwag −0,1 [−1,6; 1,4] (Small) và −0,7 [−2,5; 1,2] (Medium).

### 5.3. Mục 3.2 — Closed-Book QA (Exact Match, %)

| Bài | Chế độ | GPT-2 Small | GPT-2 Medium | GPT-3 175B (bài báo) |
|---|---|---|---|---|
| Natural Questions | zero | 0,0 [0,0–0,0] | 0,0 [0,0–0,0] | 14,6 |
| | one | 0,1 [0,0–0,3] | 0,1 [0,0–0,3] | 23,0 |
| | few | 0,5 [0,1–1,0] | 0,9 [0,4–1,5] | 29,9 |
| WebQuestions | zero | 0,0 [0,0–0,0] | 0,1 [0,0–0,3] | 14,4 |
| | one | 0,5 [0,1–1,0] | 0,7 [0,2–1,3] | 25,3 |
| | few | 3,5 [2,4–4,7] | 2,3 [1,4–3,3] | 41,5 |
| TriviaQA | zero | 0,0 [0,0–0,0] | 0,0 [0,0–0,0] | 64,3 |
| | one | 0,1 [0,0–0,3] | 0,3 [0,0–0,7] | 68,0 |
| | few | 2,7 [1,7–3,8] | 2,5 [1,6–3,5] | 71,2 |

Số liệu GPT-3 lấy từ Bảng 3.1–3.3 của bài báo. Với tham chiếu, các mô hình fine-tune SOTA trong Bảng 3.3 đạt (NQ / WebQS / TriviaQA): RAG 44,5 / 45,5 / 68,0; T5-11B+SSM 36,6 / 44,7 / 60,5; T5-11B 34,5 / 37,4 / 50,1.

### 5.4. Mục 3.5 — Common Sense Reasoning (Accuracy, %)

Mỗi bộ đánh giá trên 500 câu; giá trị trong ngoặc vuông là khoảng tin cậy 95%. Mức đoán ngẫu nhiên: PIQA 50%, các bộ còn lại 25%. Số liệu GPT-3 175B lấy từ Bảng 3.6 của bài báo.

| Bài | Chế độ | GPT-2 Small | GPT-2 Medium | GPT-3 175B (bài báo) |
|---|---|---|---|---|
| PIQA | zero | 61,0 [56,7–65,2] | 63,0 [58,7–67,1] | 81,0 |
| | one | 59,8 [55,4–64,0] | 62,4 [58,1–66,5] | 80,5 |
| | few | 60,4 [56,0–64,6] | 61,2 [56,9–65,4] | 82,8 |
| ARC-Easy | zero | 44,2 [39,9–48,6] | 44,2 [39,9–48,6] | 68,8 |
| | one | 40,0 [35,8–44,4] | 44,6 [40,3–49,0] | 71,2 |
| | few | 40,0 [35,8–44,4] | 43,8 [39,5–48,2] | 70,1 |
| ARC-Challenge | zero | 22,0 [18,6–25,8] | 25,2 [21,6–29,2] | 51,4 |
| | one | 25,4 [21,8–29,4] | 25,8 [22,2–29,8] | 53,2 |
| | few | 22,8 [19,3–26,7] | 25,8 [22,2–29,8] | 51,5 |
| OpenBookQA | zero | 32,6 [28,6–36,8] | 34,2 [30,2–38,5] | 57,6 |
| | one | 31,6 [27,7–35,8] | 34,0 [30,0–38,3] | 58,8 |
| | few | 31,6 [27,7–35,8] | 37,0 [32,9–41,3] | 65,4 |

So với GPT-3 cùng cỡ (125M cho Small, 350M cho Medium), ở chế độ few-shot nhóm thấp hơn trung bình **3,7 điểm (Small)** và **6,2 điểm (Medium)**.

**Cách chấm** (theo Mục 2.4 và Phụ lục G của bài báo): so sánh likelihood của từng đáp án. PIQA dùng log-prob trung bình theo token; ARC và OpenBookQA chuẩn hóa không điều kiện, tức điểm = log P(đáp án | câu hỏi) − log P(đáp án | `Answer:`). Nhóm có chạy thử đổi cách chấm (file `scoring_ablation.csv` trong `Results/result-gpt3-3-5.zip`): ví dụ PIQA zero-shot của Small đạt 61,0% với cách theo token và 53,2% với cách không điều kiện, cho thấy kết quả khá nhạy với cách chuẩn hóa điểm. Nhóm cũng thử quét K trên PIQA (200 câu, K từ 0 đến 50, file `piqa_k_sweep.csv`) và chưa thấy xu hướng tăng ổn định theo K.

### 5.5. Mục 3.9.1 — Số học trong ngữ cảnh (Exact Match, %)

Mỗi phép tính 500 câu, giải mã greedy (tối đa 10 token), K = 0, 1 và 50. Bảng dưới là chế độ **few-shot (K = 50)**; cột cuối là trung bình 10 phép.

| Mô hình | 2D+ | 2D− | 3D+ | 3D− | 4D+ | 4D− | 5D+ | 5D− | 2Dx | 1DC | TB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-2 Small (nhóm) | 1,8 | 0,8 | 0,0 | 0,2 | 0,0 | 0,0 | 0,0 | 0,0 | 1,6 | 3,0 | 0,7 |
| GPT-2 Medium (nhóm) | 2,8 | 1,0 | 0,4 | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 | 1,6 | 2,8 | 0,9 |
| GPT-3 125M (bài báo) | 2,0 | 1,2 | 0,2 | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 | 1,4 | 1,7 | 0,7 |
| GPT-3 350M (bài báo) | 4,1 | 1,4 | 0,4 | 0,1 | 0,0 | 0,0 | 0,0 | 0,0 | 2,9 | 2,2 | 1,1 |
| GPT-3 175B (bài báo) | 100,0 | 98,9 | 80,4 | 94,2 | 25,5 | 26,8 | 9,3 | 9,9 | 29,2 | 21,3 | 49,6 |

Trung bình theo chế độ (nhóm): Small 0,0 (zero) → 0,4 (one) → 0,7 (few); Medium 0,0 → 0,0 → 0,9. Hình `fig4_delta_vs_paper.png` trong `Results/result-gpt3-3-9-1.zip` biểu diễn chênh lệch so với bài báo cho từng phép.

**Quan sát từ kết quả thô:**

- **Zero-shot:** 100% câu trả lời không phải là số (mô hình sinh câu văn thay vì đáp án).
- **K = 50:** mô hình đã trả lời bằng số nhưng gần như không đúng. Ví dụ ở Medium, `798 + 343` và `239 + 517` đều cho ra `989` (đáp án đúng là 1141 và 756).
- Phân tích lỗi chi tiết (tỷ lệ trả lời không phải số, cùng số chữ số, đúng chữ số đầu/cuối) nằm trong `error_analysis.csv`.

### 5.6. Nhận xét

1. **Fine-tune giảm perplexity so với bản pretrained, nhưng có dấu hiệu mô hình bám sát dữ liệu fine-tune:** perplexity trên validation thấp hơn mốc pretrained ở cả hai mô hình. Small giảm nhiều hơn theo tỷ lệ (23,2% so với 7,0%), nhưng Medium đạt perplexity tuyệt đối thấp hơn (30,41 so với 33,82). Tuy nhiên **validation loss tăng dần qua từng epoch** ở cả hai mô hình (Small khoảng 3,49 → 3,50 → 3,52; Medium khoảng 3,23 → 3,30 → 3,41), trong khi train loss của Medium cuối quá trình chỉ 2,37; trên WikiText-2, perplexity của Medium cũng tăng từ 29,86 lên 41,97. Điều này gợi ý 3 epoch trên ~450 nghìn token là hơi nhiều: mô hình tốt nhất trên validation nằm ở epoch 1, còn mô hình được lưu là bản epoch 3 (cấu hình chưa bật `load_best_model_at_end`). Các kết quả đánh giá ở mục 5.2–5.5 vì vậy là của bản epoch 3. Bài báo huấn luyện từ đầu nên bước fine-tune này không có đối chiếu trực tiếp.
2. **Xu hướng theo kích thước:** Medium tốt hơn Small trên PTB (119,1 so với 137,6) và HellaSwag (+11,8 điểm, khoảng tin cậy không chồng nhau). Trên LAMBADA zero-shot, Medium cao hơn nhẹ nhưng khoảng tin cậy chồng nhau nên chưa kết luận chắc. Ở Mục 3.5, Medium nhỉnh hơn Small ở hầu hết các bộ, và OpenBookQA few-shot tăng nhẹ từ 34,2 lên 37,0. Hướng này phù hợp với nhận định của bài báo rằng mô hình lớn hơn cho kết quả tốt hơn, nhưng mới có hai kích thước nên chưa đủ để khẳng định quy luật.
3. **Few-shot chưa mang lại lợi ích như trong bài báo:** HellaSwag gần như không đổi giữa các chế độ (chênh lệch trong khoảng tin cậy chứa 0), giống xu hướng khá phẳng của GPT-3 ở bộ này (78–79%). Trên LAMBADA, one-shot và few-shot **thấp hơn rõ** zero-shot (giảm khoảng 16–17 điểm, khoảng tin cậy không chứa 0) và perplexity lên tới hàng nghìn đến hàng chục nghìn, trái với GPT-3 175B (few-shot cao hơn zero-shot). Điều này có điểm tương đồng với bài báo: bài ghi nhận định dạng điền chỗ trống làm mô hình nhỏ nhất của GPT-3 cũng giảm gần 20%. Ở Mục 3.5, few-shot gần như không đổi so với zero-shot, chênh lệch nằm trong sai số của 500 mẫu.
4. **Closed-book QA:** zero-shot và one-shot gần như bằng 0 vì mô hình thường sinh câu dài thay vì đáp án ngắn nên Exact Match chấm không khớp. Few-shot đạt 0,5–3,5%, thấp hơn nhiều so với GPT-3 175B (29,9 / 41,5 / 71,2). Ví dụ mẫu có giúp mô hình nhận ra định dạng trả lời (từ gần 0% lên 0,5–3,5%). Giữa Small và Medium chưa thấy xu hướng rõ (khoảng tin cậy chồng nhau), khác với bài báo, nơi kết quả tăng đều theo kích thước; nhiều khả năng mô hình còn quá nhỏ để lưu trữ kiến thức thực tế. Với độ chính xác thấp và 1.000 mẫu, độ phân giải của phép đo cũng hạn chế.
5. **Số học:** cả hai mô hình đều ở mức gần 0 (trung bình few-shot 0,7% và 0,9%), **ngang với GPT-3 cùng cỡ** (0,7% và 1,1%), khớp nhận định của bài báo rằng các mô hình nhỏ làm số học rất kém và chỉ GPT-3 175B mới đạt độ chính xác đáng kể. Ví dụ mẫu giúp mô hình nhận ra định dạng (từ trả lời bằng chữ sang trả lời bằng số) nhưng chưa giúp tính đúng.
6. **PTB:** perplexity 119–138 cao hơn nhiều so với 20,5 của GPT-3. Do khác mô hình, khác dữ liệu huấn luyện và cách quy đổi perplexity theo từ chỉ là xấp xỉ, không nên coi đây là so sánh trực tiếp.

---

## 6. Diễn giải

### 6.1. Nguyên nhân khả dĩ

Đây là các giải thích khả dĩ; nhóm chưa tách riêng từng yếu tố bằng thí nghiệm đối chứng.

- Mô hình nhỏ hơn GPT-3 175B khoảng 500 lần.
- Cửa sổ ngữ cảnh 1.024 token nên chứa được ít ví dụ few-shot hơn (Mục 3.2 đặt K = 64 nhưng trung bình chỉ 35–50).
- Fine-tune trên dữ liệu ít, dễ bám sát dữ liệu fine-tune (xem nhận xét 1, mục 5.6).
- Cách giải mã và prompt chưa giống hoàn toàn bài báo (greedy ở Mục 3.9.1; prompt `Q:`/`A:` ở Mục 3.2 chưa đối chiếu từng chữ với Phụ lục G).

**Điểm khớp với bài báo:** định dạng điền chỗ trống ở LAMBADA làm mô hình nhỏ giảm điểm; các cỡ nhỏ của GPT-3 cũng làm số học rất kém; Medium thường nhỉnh hơn Small.

### 6.2. Kết luận

- Tăng kích thước mô hình thường có lợi, rõ nhất ở HellaSwag.
- Chưa thấy lợi ích ổn định của few-shot ở hai cỡ này; điều đó cũng phù hợp với nhận định của bài báo rằng khả năng học trong ngữ cảnh chỉ nổi rõ khi mô hình đủ lớn.
- Perplexity validation giảm sau fine-tune chưa đủ để kết luận mô hình tốt hơn ở các tác vụ đánh giá.
- Tóm lại: **xu hướng theo kích thước được tái hiện; lợi ích few-shot của GPT-3 thì chưa.**

---

## 7. Hạn chế và hướng phát triển

**Phạm vi và quy mô**

- Mới có GPT-2 Small và Medium; chưa chạy GPT-2 Large.
- StoryCloze chưa thực hiện được vì chưa có nguồn dữ liệu tải được (xem mục 4.2).
- Chưa đánh giá bản pretrained chưa fine-tune ở các mục 3.1, 3.2, 3.5, 3.9.1, nên chưa tách được ảnh hưởng của bước fine-tune. Chưa phân tích rò rỉ dữ liệu test như Mục 4 của bài báo.

**Cỡ mẫu và cách đo**

- **Sai số lấy mẫu:** với 500–1.000 mẫu mỗi bài, khoảng tin cậy 95% của accuracy rộng tối đa khoảng ±3 điểm (±4,4 điểm với 500 mẫu); chênh lệch nhỏ hơn mức này không đủ để kết luận.
- **Cửa sổ 1.024 token:** K few-shot thực tế nhỏ hơn bài báo.
- **Prompt Mục 3.2:** dùng dạng `Q:`/`A:` phổ biến, chưa đối chiếu từng chữ với Phụ lục G của bài báo.
- **PTB:** perplexity quy về từ gốc bằng bộ detokenizer xấp xỉ bộ của GPT-2, có thể lệch nhẹ so với số liệu công bố.
- **Mục 3.9.1:** dùng giải mã greedy thay cho beam search của bài báo, và 500 mẫu mỗi phép thay vì 2.000.

**Huấn luyện**

- Dữ liệu fine-tune là nguồn thay thế, khác bản gốc của bài báo, nên không so sánh trực tiếp với dữ liệu huấn luyện GPT-3.
- Mô hình lưu là bản epoch 3 dù validation loss thấp nhất ở epoch 1 (xem mục 5.6, nhận xét 1).
- Thời gian huấn luyện Medium ở lần chạy có resume chỉ tính phần sau resume (xem mục 5.1).

**Hướng phát triển**

1. Bật `load_best_model_at_end` hoặc dừng sớm theo validation loss để giữ mô hình tốt nhất.
2. Đánh giá thêm bản pretrained để tách ảnh hưởng của fine-tune.
3. Bổ sung StoryCloze bản gốc và GPT-2 Large để có thêm điểm dữ liệu theo kích thước.
4. Tăng số mẫu đánh giá (ví dụ preset `full` của `gpt3-3-9-1`) và đối chiếu prompt với Phụ lục G.
