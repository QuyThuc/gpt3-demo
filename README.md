# Thực nghiệm tái lập bài báo *Language Models are Few-Shot Learners* với GPT-2

| | |
|---|---|
| **Tên học phần** | Các hệ thống thông minh  |
| **Lớp học phần** | 22.15 |
| **Tên đề tài (bài báo)** | *Language Models are Few-Shot Learners* — Brown et al., 2020 ([arXiv:2005.14165](https://arxiv.org/abs/2005.14165)) |
| **Nội dung thực hiện** | Fine-tune GPT-2 trên dữ liệu quy mô nhỏ theo năm nhóm nguồn của bài báo, rồi đánh giá theo Mục 3.1 (Language Modeling, Cloze, Completion) và Mục 3.2 (Closed-Book QA) |
| **Repository** | https://github.com/QuyThuc/gpt3-demo |

## Danh sách thành viên

| STT | Họ và tên | MSSV | GitHub ID | 
|---:|---|---|---|
| 1 | Lê Qúy Hoàng Thức | 102220298 | [@QuyThuc](https://github.com/QuyThuc) | 
| 2 | Hoàng Hương Bình | 102220266 | [@Huongbin](https://github.com/Huongbin) | 



## 1. Giới thiệu

### 1.1. Bối cảnh

Bài báo *Language Models are Few-Shot Learners* giới thiệu GPT-3 (tối đa 175 tỷ tham số) và cho thấy mô hình ngôn ngữ đủ lớn có thể làm nhiều tác vụ ở chế độ **zero-shot, one-shot và few-shot** mà không cập nhật trọng số. GPT-3 không truy cập được với nhóm và việc huấn luyện ở quy mô đó nằm ngoài tài nguyên cho phép.

### 1.2. Mục tiêu

Nhóm thực hiện một **phiên bản điều chỉnh, quy mô nhỏ** của thực nghiệm:

1. Dùng các mô hình **GPT-2 pretrained** làm điểm xuất phát.
2. **Fine-tune** trên khoảng 500.000 token lấy từ **năm nhóm nguồn dữ liệu** mà bài báo mô tả: Common Crawl (đã lọc), WebText2, Books1, Books2, Wikipedia.
3. **Đánh giá** mô hình sau fine-tune theo Mục 3.1 và 3.2 của bài báo, với cùng cách đo (perplexity, accuracy, exact match) để đối chiếu với số liệu của GPT-3.
4. Khảo sát ảnh hưởng của **số lượng tham số** lên kết quả.

### 1.3. Phạm vi thực hiện thực tế

| Hạng mục | Trạng thái |
|---|---|
| Fine-tune GPT-2 Small (124M) | ✅ Hoàn thành |
| Fine-tune GPT-2 Medium (355M) | ✅ Hoàn thành |
| Mục 3.1: PTB, LAMBADA, HellaSwag | ✅ Hoàn thành (Small, Medium) |
| Mục 3.1: StoryCloze | ❌ Không thực hiện được (xem mục 3.2) |
| Mục 3.2: Natural Questions, WebQuestions, TriviaQA | ✅ Hoàn thành (Small, Medium) |
| Đánh giá bản pretrained chưa fine-tune ở Mục 3.1, 3.2 | Không thực hiện (chỉ đánh giá mô hình đã fine-tune) |

### 1.4. Điểm khác so với bài báo gốc

| Nội dung | Bài báo gốc | Thực nghiệm của nhóm |
|---|---|---|
| Mô hình | GPT-3 (125M đến 175B) | GPT-2 (124M, 355M) |
| Huấn luyện | Pre-training từ đầu trên hàng trăm tỷ token | Fine-tune mô hình pretrained trên ~500k token |
| Dữ liệu | Bản gốc của năm nguồn | Nguồn công khai thay thế (mục 3.1) |
| Cửa sổ ngữ cảnh | 2.048 token | 1.024 token, nên số mẫu few-shot thực tế thấp hơn |
| Đánh giá | Toàn bộ tập test | Tập con 1.000 mẫu mỗi bài (riêng PTB dùng toàn bộ test) |

Vì vậy kết quả nhằm **khảo sát xu hướng theo kích thước mô hình trong điều kiện tài nguyên hạn chế**, không nhằm tái lập chính xác con số của GPT-3.

---

## 2. Cấu trúc repository

```text
gpt3-demo/
├── train/
│   ├── gpt2_demo.ipynb       # Fine-tune GPT-2 Small
│   └── gpt2-medium.ipynb     # Fine-tune GPT-2 Medium (cùng mã nguồn, đổi RUN_MODELS)
├── experiments/
│   ├── gpt3-3-1.ipynb        # Đánh giá Mục 3.1
│   └── gpt3-3-2.ipynb        # Đánh giá Mục 3.2
└── figures/                  # Biểu đồ dùng trong README
    ├── training_loss.png
    ├── validation_loss.png 
    ├── section31_plots.png
    └── section32_plots.png 
```

| Notebook | Nội dung | Mục bài báo |
|---|---|---|
| `train/gpt2_demo.ipynb` | Chuẩn bị dữ liệu, fine-tune GPT-2, lưu mô hình, tổng hợp kết quả | Mục 2 |
| `experiments/gpt3-3-1.ipynb` | PTB, LAMBADA, HellaSwag, StoryCloze (zero/one/few-shot) | Mục 3.1 |
| `experiments/gpt3-3-2.ipynb` | Natural Questions, WebQuestions, TriviaQA (zero/one/few-shot, beam search) | Mục 3.2 |

---

## 3. Dataset

### 3.1. Dữ liệu fine-tune

Mỗi nguồn lấy đúng **100.000 token** (đếm bằng GPT-2 Tokenizer). Common Crawl lọc, WebText2, Books1 và Books2 của bài báo không công khai đầy đủ, nên nhóm dùng nguồn thay thế sau (đúng như đã chạy):

| Nhóm nguồn trong bài báo | Nguồn nhóm đã dùng (Hugging Face) | Số văn bản | Ghi chú |
|---|---|---:|---|
| Common Crawl (filtered) | `HuggingFaceFW/fineweb` (`sample-10BT`) | 150 | Web lọc từ Common Crawl, **không phải bản lọc của OpenAI** |
| WebText2 | `Skylion007/openwebtext` | 116 | Bản tái tạo mở của WebText, **không phải WebText2 gốc** |
| Books1 | `bookcorpus/bookcorpus` | 391 | Thay thế cho Books1 |
| Books2 | `manu/project_gutenberg` (tiếng Anh) | 53 | Thay thế cho Books2 (không công khai) |
| Wikipedia | `wikimedia/wikipedia` (`20231101.en`) | 66 | Wikipedia tiếng Anh |

**Kết quả chuẩn bị dữ liệu:** 3.503 khối train và 408 khối validation, mỗi khối 128 token (khoảng 448 nghìn token train và 52 nghìn token validation).

**Tiền xử lý:** loại văn bản rỗng và ký tự lỗi, chuẩn hóa khoảng trắng, loại trùng lặp bằng hash, gộp các đoạn ngắn, **chia train/validation 90/10 theo từng văn bản trước khi cắt chuỗi** (tránh rò rỉ giữa hai tập), mã hóa bằng GPT-2 Tokenizer, cắt thành khối 128 token. Seed cố định là 42. Dataset chỉ lưu cục bộ trong phiên chạy, không đưa vào output; nguồn thực tế được ghi lại trong `results/data_manifest.json`.

### 3.2. Dữ liệu đánh giá

| Bài | Nguồn (Hugging Face) | Tập | Số mẫu | K few-shot hiệu dụng |
|---|---|---|---|---|
| Penn Tree Bank | `ptb-text-only/ptb_text_only` | test | toàn bộ (3.761 câu) | — |
| LAMBADA | `EleutherAI/lambada_openai` | test | 1.000 / 5.153 | 8,0 (đặt 8) |
| HellaSwag | `Rowan/hellaswag` | validation | 1.000 / 10.042 | 10,0 (đặt 10) |
| StoryCloze | `Muennighoff/xstory_cloze` | — | **không thực hiện** | — |
| Natural Questions | `google-research-datasets/nq_open` | validation | 1.000 / 3.610 | 48,4 (đặt 64) |
| WebQuestions | `Stanford/web_questions` | test | 1.000 / 2.032 | 49,5 (đặt 64) |
| TriviaQA | `mandarjoshi/trivia_qa` (`rc.wikipedia.nocontext`) | validation | 1.000 / 7.993 | 35,2 (đặt 64) |

- **StoryCloze không chạy được:** bản `Muennighoff/xstory_cloze` không có cấu hình tiếng Anh (`en`), chỉ có `ru, zh, es, ar, hi, id, te, sw, eu, my`. Bản gốc StoryCloze cần đăng ký để tải, nên nhóm chưa có nguồn thay thế. Trong biểu đồ Mục 3.1, ô StoryCloze vì thế để trống.
- Mẫu one/few-shot được rút ngẫu nhiên (cố định theo seed) từ tập train, riêng LAMBADA lấy từ phần test không nằm trong 1.000 mẫu đánh giá.
- K few-shot tự giảm khi prompt vượt 1.024 token (cửa sổ ngữ cảnh của GPT-2).

---

## 4. Hướng dẫn sử dụng

Toàn bộ notebook chạy trên **Kaggle**. Chuẩn bị: tài khoản Kaggle đã xác minh số điện thoại; trong notebook chọn **Accelerator = GPU T4** và bật **Internet = On**.

### 4.1. Bước 1 — Fine-tune (`train/`)

1. Tạo notebook mới trên Kaggle, import `train/gpt2_demo.ipynb`.
2. Ở cell 2 chọn mô hình cần chạy:
   ```python
   RUN_MODELS = {"small": True, "medium": False, "large": False}
   ```
   (`gpt2-medium.ipynb` chỉ khác dòng này: `small: False, medium: True`.)
3. Chạy lần lượt các cell: cài thư viện, cấu hình, dữ liệu, hàm huấn luyện, chạy mô hình, tổng hợp kết quả.
4. Nếu phiên bị ngắt: tạo Kaggle Dataset từ output cũ, **Add Input**, rồi điền tên dataset vào `RESUME_DATASET`. Mô hình xong sẽ được bỏ qua, mô hình dở sẽ tiếp tục từ checkpoint gần nhất. (Cách này đã được dùng khi chạy Medium: log ghi `Resume từ: .../checkpoint-2200`.)

**Cấu hình huấn luyện**

| Thông số | Giá trị |
|---|---|
| Epoch / Sequence length | 3 / 128 |
| Learning rate / Weight decay | 5e-5 / 0,01 (AdamW) |
| Batch size | Small 4, Medium 2, Large 1 |
| Độ chính xác | fp16 (bf16 nếu GPU hỗ trợ) |
| Checkpoint | mỗi 100 bước (Small, Medium), mỗi 500 bước (Large, bật gradient checkpointing) |
| Đánh giá | sau mỗi epoch |

**Đầu ra** (trong `/kaggle/working/GPT2_Experiment/`): `models/` (mô hình + tokenizer), `checkpoints/`, `logs/`, `results/` (`metrics.csv`, `perplexity.csv`, `comparison.csv`, `training_loss.png`, `validation_loss.png`, `generated_text.txt`, `data_manifest.json`). Cell cuối của `gpt2-medium.ipynb` nén thành `ket_qua.zip`, `gpt2-small.zip`, `gpt2-medium.zip` để tải về.

### 4.2. Bước 2 — Đánh giá Mục 3.1 và 3.2 (`experiments/`)

1. Tạo Kaggle Dataset chứa mô hình đã fine-tune. **Tên dataset (hoặc tên thư mục chứa mô hình) phải đúng là `gpt2-small`, `gpt2-medium`, `gpt2-large`**, vì notebook tự quét `/kaggle/input` theo các tên này (trong notebook của nhóm: `/kaggle/input/datasets/quythuclehoang/gpt2-small` và `.../gpt2-medium`).
2. Import `experiments/gpt3-3-1.ipynb` (hoặc `gpt3-3-2.ipynb`), **Add Input** các dataset trên, chọn GPU T4, bật Internet.
3. Chạy lần lượt các cell. Kết quả lưu từng bước nên chạy lại sẽ bỏ qua phần đã xong. Notebook tự bỏ qua mô hình không tìm thấy.
4. Đầu ra: `/kaggle/working/sec31/` (`section31_results.csv`, `section31_plots.png`) và `/kaggle/working/sec32/` (`section32_results.csv`, `section32_plots.png`).

| Tham số | Ý nghĩa | Giá trị đã dùng |
|---|---|---|
| `RUN_SIZES` | Chọn mô hình đánh giá | cả 3 (chỉ tìm thấy Small, Medium) |
| `INCLUDE_PRETRAINED` | Có đánh giá thêm bản pretrained không | `False` |
| `N_SAMPLES` | Số mẫu test mỗi bài | 1.000 |
| `K_FEW` | Số mẫu few-shot tối đa | Mục 3.1: 8 / 10 / 10; Mục 3.2: 64 |

---

## 5. Kết quả

### 5.1. Fine-tune

| Mô hình | Tham số | Train loss (bước cuối) | Val loss | Perplexity sau fine-tune | Perplexity trước fine-tune | Giảm perplexity | Thời gian | GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-2 Small | 124,4M | 3,190 | 3,521 | 33,82 | 44,03 | 23,2% | ≈12,3–12,6 phút | 2,45 GB |
| GPT-2 Medium | 354,8M | 2,366 | 3,415 | 30,41 | 32,68 | 7,0% | 25,4 phút (*) | 6,62 GB |

(*) Medium được resume từ `checkpoint-2200` trong tổng khoảng 5.256 bước (3.503 khối chia batch 2, 3 epoch), nên thời gian ghi nhận chỉ tính phần chạy sau khi resume, **thấp hơn thời gian huấn luyện thực tế**. Cột "trước fine-tune" là perplexity của mô hình pretrained trên tập validation của nhóm.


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
| StoryCloze | Accuracy (%) | — | không thực hiện | không thực hiện | 83,2 / 84,7 / 87,7 |

Chênh lệch ghép cặp *few − zero* (điểm accuracy): LAMBADA −15,9 [−18,9; −12,7] (Small) và −17,2 [−20,6; −14,0] (Medium); HellaSwag −0,1 [−1,6; 1,4] (Small) và −0,7 [−2,5; 1,2] (Medium).


*(Ô StoryCloze để trống vì bài này không chạy được.)*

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


### 5.4. Nhận xét

1. **Fine-tune giảm perplexity so với bản pretrained nhưng có dấu hiệu overfit:** perplexity trên validation thấp hơn mốc pretrained ở cả hai mô hình. Small giảm nhiều hơn theo tỷ lệ (23,2% so với 7,0%), nhưng Medium đạt perplexity tuyệt đối thấp hơn (30,41 so với 33,82). Tuy nhiên **validation loss tăng dần qua từng epoch** ở cả hai mô hình (Small khoảng 3,49 → 3,50 → 3,52; Medium khoảng 3,23 → 3,30 → 3,41), trong khi train loss của Medium cuối quá trình chỉ 2,37. Điều này cho thấy 3 epoch trên ~450 nghìn token là nhiều; mô hình tốt nhất trên validation nằm ở epoch 1, còn mô hình được lưu là bản epoch 3 (cấu hình không bật `load_best_model_at_end`). Số liệu perplexity ở bảng 6.1 vì vậy là của bản cuối, không phải bản tốt nhất.
2. **Xu hướng theo kích thước:** Medium tốt hơn Small trên PTB (119,1 so với 137,6) và HellaSwag (+11,8 điểm, khoảng tin cậy không chồng nhau). Trên LAMBADA zero-shot, Medium cao hơn nhẹ nhưng khoảng tin cậy chồng nhau nên chưa kết luận chắc. Hướng này phù hợp với nhận định của bài báo rằng mô hình lớn hơn cho kết quả tốt hơn, nhưng mới có hai kích thước, chưa có GPT-2 Large.
3. **Few-shot không giúp ích như trong bài báo:** HellaSwag gần như không đổi giữa các chế độ (chênh lệch trong khoảng tin cậy chứa 0). Trên LAMBADA, one-shot và few-shot **kém hơn rõ rệt** zero-shot (giảm khoảng 16–17 điểm, khoảng tin cậy không chứa 0) và perplexity lên tới hàng nghìn đến hàng chục nghìn, trái với GPT-3 (few-shot cao hơn zero-shot). Nhóm chưa kiểm tra nguyên nhân; các giả thuyết cần thử là mô hình nhỏ chưa theo được định dạng điền chỗ trống `____ ->`, số mẫu few-shot bị cắt do cửa sổ 1.024 token, hoặc ảnh hưởng của việc fine-tune (chưa đo bản pretrained để tách riêng).
4. **Closed-book QA:** zero-shot và one-shot gần như bằng 0 vì mô hình thường sinh câu dài thay vì đáp án ngắn nên Exact Match chấm sai. Few-shot đạt 0,5–3,5%, thấp hơn nhiều so với GPT-3 175B (29,9 / 41,5 / 71,2). Giữa Small và Medium chưa thấy xu hướng rõ (khoảng tin cậy chồng nhau), khác với bài báo, nơi kết quả tăng đều theo kích thước. Với độ chính xác thấp và 1.000 mẫu, độ phân giải của phép đo cũng hạn chế.
5. **PTB:** perplexity 119–138 cao hơn nhiều so với 20,5 của GPT-3. Do khác mô hình, khác dữ liệu huấn luyện và cách quy đổi perplexity theo từ chỉ là xấp xỉ, không nên coi đây là so sánh trực tiếp.

---

## 6. Hạn chế và lưu ý

- **Quy mô:** chỉ có GPT-2 Small và Medium. 
- **StoryCloze:** không thực hiện được vì thiếu nguồn dữ liệu tải được.
- **Sai số lấy mẫu:** với 1.000 mẫu mỗi bài, khoảng tin cậy 95% của accuracy rộng tối đa khoảng ±3 điểm; chênh lệch nhỏ hơn mức này không đủ để kết luận.
- **Cửa sổ 1.024 token:** K few-shot thực tế nhỏ hơn bài báo (Mục 3.2 đặt 64 nhưng trung bình chỉ 35–50).
- **Dữ liệu thay thế:** các nguồn fine-tune khác bản gốc của bài báo, nên không so sánh trực tiếp với dữ liệu huấn luyện GPT-3.
- **Định dạng prompt Mục 3.2:** dùng dạng `Q:`/`A:` phổ biến, chưa đối chiếu từng chữ với Phụ lục G của bài báo.
- **PTB:** perplexity quy về từ gốc bằng bộ detokenizer xấp xỉ bộ của GPT-2, có thể lệch nhẹ so với số liệu công bố.
- **Không có đánh giá bản pretrained** ở Mục 3.1, 3.2 và không phân tích rò rỉ dữ liệu test như Mục 4 của bài báo.
- **Thời gian huấn luyện của Medium** bị đo thiếu do resume (xem mục 6.1).
- **Overfit:** mô hình lưu lại là bản epoch 3 dù validation loss thấp nhất ở epoch 1 (xem mục 6.4). Kết quả Mục 3.1, 3.2 là của bản epoch 3.

---



