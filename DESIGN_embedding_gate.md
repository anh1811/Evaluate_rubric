# Thiết kế: Cổng chủ thể bằng embedding ảnh (embgate) — v0.1

> Tài liệu này là đầu vào cho Claude Code. Đọc hết trước khi viết code. Mục 11 là hướng dẫn thực hiện.

## 0. Bối cảnh và mục tiêu

Dự án chấm tự động ảnh sinh có chủ thể văn hoá Việt Nam (trang phục, món ăn, kiến trúc…). Khâu quan trọng nhất là **cổng chủ thể**: ảnh có vẽ đúng chủ thể prompt yêu cầu không. Trên 177 ảnh đã có điểm người, riêng nhãn đúng/sai chủ thể giải thích 61–78% điểm người.

Cổng hiện tại dùng VLM hỏi "ảnh có thể hiện {tên chủ thể} không", lấy P(Yes): AUC 0,80, xếp đúng 77% cặp ảnh cùng prompt.

**Mục tiêu của embgate:** thử một cổng rẻ, không cần VLM:
1. lấy embedding ảnh thật đã gán nhãn chủ thể (kho tham chiếu);
2. lấy embedding ảnh sinh (đã cắt vùng chủ thể);
3. dùng kNN và các biến thể để xem ảnh sinh gần lớp nào nhất.

**Nguyên tắc quan trọng nhất: dùng một chiều.**
- Embedding được phép nói **"chắc chắn sai"**: ảnh xa mọi lớp, hoặc gần lớp chủ thể dễ nhầm hơn lớp đúng.
- Embedding **không bao giờ** được nói "đúng". Ảnh gần cụm đúng chỉ có nghĩa là chưa bị loại, rồi chuyển sang VLM.

Lý do: embedding nắm dáng tổng thể nhưng có thể bỏ sót chi tiết định danh (cổ áo, số vạt, cách thắt). Ảnh "gần đúng nhưng sai chi tiết" vẫn rơi gần cụm đúng.

**Câu hỏi thí nghiệm cần trả lời:**
1. Trên ảnh thật, embedding có tách được các chủ thể dễ nhầm không? (E1)
2. Trên ảnh sinh, embedding bắt được bao nhiêu ảnh sai chủ thể ở mức báo nhầm rất thấp? (E3, E4)
3. Dùng làm bộ lọc trước VLM thì có tăng tỉ lệ bắt mà không tăng báo nhầm, và tiết kiệm được bao nhiêu lượt gọi VLM? (E8)
4. Cần bao nhiêu ảnh thật mỗi chủ thể? (E5)

## 1. Phạm vi

**Có trong v0.1:**
- cắt vùng chủ thể;
- embedding nhiều encoder có cache;
- 4 cách chấm (kNN, tâm lớp, top-m, linear probe);
- logic quyết định một chiều;
- các thí nghiệm E0–E5 và E8;
- thống kê có khoảng tin cậy;
- báo cáo HTML/Markdown kèm ảnh láng giềng để soi bằng mắt.

**Không làm trong v0.1:** fine-tune encoder (E7, tuỳ chọn, chỉ làm khi được yêu cầu); gọi VLM (chỉ đọc điểm VLM đã có sẵn để so); thay đổi rubric_judge.py ngoài việc thêm một hàm adapter (mục 8).

## 2. Dữ liệu đầu vào

Mọi đường dẫn khai báo trong `config.yaml`. **Không tự tạo hay đoán dữ liệu.** Thiếu file thì dừng và báo lỗi rõ ràng.

### 2.1 Kho tham chiếu: `manifest_gallery.csv`

| cột | kiểu | ghi chú |
|---|---|---|
| image_path | str | ảnh thật (hoặc ảnh đã kiểm tay) |
| subject_id | str | khớp `concepts[].id` trong rubric, hoặc id chủ thể ngoài nhóm trang phục |
| source | str | `ref_set` (bộ ảnh tham chiếu hiện có), `gen_train` (dữ liệu huấn luyện mô hình sinh), `web`, … |
| label_checked | bool | nhãn đã được người kiểm chưa |
| bbox | str, tuỳ chọn | `x0,y0,x1,y1` nếu đã có khung vùng chủ thể |

Hiện bộ tham chiếu chỉ có khoảng 1–2 ảnh mỗi chủ thể, đủ để chạy nhưng chưa đủ cho kNN với k > 1. Code phải chạy được với ít ảnh và cảnh báo khi một lớp có dưới `min_per_class` ảnh.

### 2.2 Tập đánh giá: `manifest_eval.csv`

| cột | kiểu | ghi chú |
|---|---|---|
| image_path | str | ảnh sinh |
| target_subject_id | str | chủ thể prompt yêu cầu |
| prompt_id | str | id prompt; các cặp so sánh chỉ ghép trong cùng prompt_id |
| concept_group | str | khối bootstrap, thường = target_subject_id |
| gen_model | str | gemini / qwen_image / ideogram … |
| prompt_type | str | short / long |
| human_mean | float | điểm người trung bình 1–5 |
| human_subject_label | str, tuỳ chọn | `correct` / `confusable:<id>` / `other` / `unsure` (có khi phiếu chấm mới có trường này) |
| near_miss | bool, tuỳ chọn | ảnh sai chủ thể nhưng nhìn qua giống đồ đúng |
| split | str | `dev` / `test` (chia theo chủ thể, xem mục 5.3) |
| vlm_gate | float, tuỳ chọn | P(đúng chủ thể) của cổng VLM hiện có, để so sánh |

**Nguồn hiện có cho tập 177 ảnh:**
- `summary_1.csv`: điểm các phương pháp và human_mean;
- `subject_scores.xlsx`: cột `subject_noref`, `subject_ref`;
- id ảnh = `sheet + "|" + image_file`;
- prompt_id = `item + "|" + sheet_type`.

Viết `scripts/import_177.py` để chuyển sang định dạng trên. Đường dẫn ảnh gốc hỏi người dùng nếu không tìm thấy.

### 2.3 Danh sách chủ thể dễ nhầm: `confusables.yaml`

- Nhóm trang phục lấy từ `rubric_trang_phuc.json` (trường `confusables`, `accept_as_correct`).
- Các nhóm khác do người dùng cung cấp sau.
- `accept_as_correct` (ví dụ áo dài nam chấp nhận áo ngũ thân) phải được tôn trọng khi tính đúng/sai.

### 2.4 Quy tắc chống rò rỉ (bắt buộc kiểm bằng test)

- Không ảnh nào của tập đánh giá nằm trong kho tham chiếu. Kiểm bằng hash nội dung và bằng độ giống embedding > 0,97.
- Ảnh `gen_train` sinh từ prompt trùng với tập đánh giá thì loại khỏi kho.
- Với thí nghiệm "chủ thể chưa thấy" (E4b), các chủ thể của tập test không được có trong kho khi chạy.

## 3. Pipeline

```
ảnh ─► crop vùng chủ thể ─► encoder ─► vector L2-norm ─► scorer(target, candidates) ─► gate decision
                                   ▲
              kho tham chiếu ──────┘ (cache embedding theo encoder + crop config)
```

### 3.1 Cắt vùng chủ thể (`embgate/crop.py`)

- Bộ phát hiện mở theo text: Grounding DINO (`IDEA-Research/grounding-dino-base`) hoặc OWLv2 (`google/owlv2-base-patch16-ensemble`). Kiểm lại id trên Hugging Face trước khi tải.
- Câu truy vấn lấy theo chủ thể, từ bảng `SLOT_QUERY` trong config: áo → "person" hoặc "upper body clothing"; nón → "hat"; guốc → "shoes"; món ăn → "food on plate"…
- Chọn box có điểm cao nhất, nới thêm 10%. Không tìm thấy thì dùng ảnh gốc và ghi `crop_status=fallback`.
- Tuỳ chọn `mask_bg: true`: dùng SAM để làm xám nền. Mặc định tắt; chỉ bật trong thí nghiệm so sánh.
- Lưu ảnh crop ra `cache/crops/` để soi lại bằng mắt.

### 3.2 Encoder (`embgate/encoders.py`)

Giao diện chung `encode(list[PIL.Image]) -> np.ndarray[n, d]` đã chuẩn hoá L2. Mặc định 3 encoder (kiểm lại id trước khi tải):

| tên | HF id gợi ý | ghi chú |
|---|---|---|
| siglip2 | `google/siglip2-so400m-patch14-384` | dùng image tower |
| dinov2 | `facebook/dinov2-large` | lấy CLS, tuỳ chọn ghép mean-pool patch |
| aimv2 | `apple/aimv2-large-patch14-224` | |

- Cache theo khoá `sha1(nội dung ảnh) + encoder + crop_config`, lưu dạng parquet hoặc npy. Chạy lại không phải encode lại.
- Batch trên GPU, fp16/bf16. A100/H200 thừa sức; không cần tối ưu thêm.

### 3.3 Cách chấm (`embgate/scorers.py`)

Với ảnh x và chủ thể mục tiêu t, tập ứng viên C:
- mặc định C = {t} ∪ confusables(t);
- tuỳ chọn `candidates: all`: mọi lớp trong kho.

Mỗi scorer trả về điểm thô `s_c` cho mọi c ∈ C, rồi `p_c = softmax(s_c / τ)`.

| scorer | s_c | khi nào hợp |
|---|---|---|
| `knn` | tổng trọng số `exp(sim/τ)` của các láng giềng thuộc lớp c trong top-k toàn bộ ứng viên; chia cho số ảnh của lớp nếu `balance: true` | kho đủ ảnh, lớp có nhiều cụm con |
| `prototype` | cos(x, trung bình embedding lớp c) | kho rất ít ảnh |
| `topm` | trung bình m độ giống cao nhất giữa x và ảnh lớp c | mặc định đề xuất: bền với lệch số lượng và nhiều cụm con |
| `linprobe` | logit của logistic regression (`class_weight=balanced`) học trên kho | chỉ khi mọi lớp trong C có ≥ `min_per_class_probe` ảnh |

**Đầu ra cho mỗi ảnh** (`GateResult`):
- `p_target` = tổng p_c với c ∈ {t} ∪ accept_as_correct(t);
- `margin` = s_t − max_{c ∉ correct} s_c;
- `pred_class` = argmax p_c;
- `nn_sim` = độ giống lớn nhất với bất kỳ ảnh nào trong kho (mọi lớp);
- `neighbors` = top-5 (đường dẫn, lớp, độ giống), dùng cho báo cáo.

Tham số mặc định trong config: `k=5`, `m=3`, `τ=0.05`. Các tham số này được chọn trên tập dev, không chọn trên test.

### 3.4 Quyết định một chiều (`embgate/gate.py`)

```
REJECT_FAR        nếu nn_sim < τ_far                              (ảnh không giống lớp nào trong kho)
REJECT_CONFUSABLE nếu pred_class ∈ confusables(t) và margin < −δ  (gần chủ thể dễ nhầm hơn hẳn)
PASS_TO_VLM       còn lại                                         (KHÔNG có trạng thái ACCEPT)
```

- `τ_far` và `δ` được hiệu chỉnh trên dev, sao cho tỉ lệ REJECT trên ảnh đúng chủ thể ≤ `max_false_reject` (mặc định 0,02).
- Lưu thêm điểm liên tục `emb_score = p_target` để phân tích AUC.

## 4. Thí nghiệm (chạy theo thứ tự, có điểm dừng)

Mọi thí nghiệm chạy cho lưới {encoder} × {crop: off, on} × {scorer}. Kết quả ghi vào `results/<run_id>/`.

**E0 — Kiểm kho tham chiếu.**
- Số ảnh mỗi lớp.
- Ảnh trùng gần nhau (độ giống > 0,95, kể cả khác lớp: dấu hiệu nhãn sai).
- Danh sách lớp có dưới `min_per_class` ảnh.
- Không có điểm dừng; chỉ báo cáo.

**E1 — Leave-one-out trên ảnh thật, theo nhóm dễ nhầm.**
- Với mỗi ảnh thật: bỏ nó ra khỏi kho, chấm giữa các lớp trong nhóm dễ nhầm của nó.
- Báo cáo:
  - độ chính xác;
  - ma trận nhầm cho từng nhóm;
  - silhouette trong nhóm;
  - UMAP từng nhóm (`viz.py`).
- **Điểm dừng (đề xuất, cần thống nhất):** nếu mọi tổ hợp encoder × crop đều có độ chính xác LOO < 80% trên các nhóm dễ nhầm, dừng hướng embedding làm cổng; chỉ giữ cho chẩn đoán dữ liệu. Ghi rõ kết luận trong báo cáo.
- Lớp chỉ có 1 ảnh không chạy LOO được. Bỏ qua và ghi số lượng bị bỏ.

**E2 — Khoảng cách giữa ảnh thật và ảnh sinh.**
- So phân phối `nn_sim` của ảnh sinh với phân phối độ giống láng giềng gần nhất giữa ảnh thật cùng lớp.
- Báo cáo histogram và tỉ lệ ảnh sinh có `nn_sim` dưới phân vị 5% của ảnh thật.
- Tỉ lệ này cao nghĩa là lệch miền lớn, và `REJECT_FAR` sẽ báo nhầm nhiều.

**E3 — Trên 177 ảnh có điểm người.**
- Nhãn:
  - `wrong` = human_mean == 1;
  - `ok` = human_mean > 1,5;
  - bỏ vùng 1 < h ≤ 1,5 khi tính AUC.
- Chỉ số cho `emb_score`:
  - AUC(wrong vs ok);
  - Pearson với human_mean;
  - Pearson trên ảnh ok;
  - pairwise accuracy trong cùng prompt (mục 5.2).
- So với `vlm_gate` (subject_noref: AUC 0,80, pairwise 77%).
- Báo cáo thêm, tại ngưỡng sao cho tỉ lệ REJECT trên ảnh ok ≤ 2% và ≤ 5%: bắt được bao nhiêu ảnh wrong.
- Lưu ý: chỉ có 15 chủ thể, khoảng 36 ảnh sai, nên kết quả chỉ mang tính định hướng.

**E4 — Trên tập 1100 prompt (khi có dữ liệu), chỉ tập `dev`.**
- Như E3, thêm:
  - báo cáo theo nhóm chủ thể và theo gen_model;
  - **tỉ lệ cho qua nhầm trên nhóm `near_miss`** (con số quyết định);
  - ma trận nhầm giữa `pred_class` và `human_subject_label`.
- **E4b:** chủ thể chưa thấy: bỏ các chủ thể trong tập đánh giá khỏi kho, xem cổng có xử lý được không. Với kNN, câu trả lời gần như chắc chắn là không; thí nghiệm này để định lượng.
- Tập `test` chỉ chạy một lần, sau khi đã chốt cấu hình trên dev (`run_eval.py --split test --final`). Script phải từ chối chạy trên test nếu cấu hình chưa được đánh dấu là đã chốt.

**E5 — Đường cong theo kích thước kho.**
- Bốc ngẫu nhiên 1, 2, 5, 10, 25, 50 ảnh mỗi lớp, nếu có đủ, lặp 5 seed.
- Chạy lại E1 (và E3 nếu kho đủ).
- Mục đích: ước lượng cần bao nhiêu ảnh thật mỗi chủ thể.

**E6 (tuỳ chọn) — Embedding theo bộ phận.**
- Cắt riêng cổ áo, vạt trước, mũ… bằng truy vấn text khác cho bộ phát hiện, rồi chấm theo từng bộ phận.
- Chỉ làm khi E1 đạt nhưng E4 cho qua nhầm nhiều ở nhóm near_miss.

**E7 (tuỳ chọn, không làm khi chưa được yêu cầu) — Fine-tune tương phản.**
- Fine-tune encoder với mẫu âm khó (chủ thể dễ nhầm, ảnh near_miss), theo hướng CultureCLIP.
- Bắt buộc đánh giá trên chủ thể không dùng khi huấn luyện.

**E8 — Dùng làm bộ lọc trước VLM.**
- Điểm kết hợp:
  - `final = 0` nếu embgate REJECT;
  - ngược lại `final = vlm_gate`.
- So với `vlm_gate` một mình ở cùng mức báo nhầm 5%:
  - tỉ lệ bắt ảnh sai;
  - tỉ lệ báo nhầm;
  - % ảnh không cần gọi VLM.
- Kèm khoảng tin cậy cho hiệu (bootstrap ghép cặp).

## 5. Thống kê

### 5.1 Khoảng tin cậy

- Bootstrap theo khối chủ thể (`concept_group`), 5.000 lần, lấy phân vị 2,5% và 97,5%.
- Mỗi lần lặp: bốc có hoàn lại G khối (G = số khối), lấy **toàn bộ** quan sát của khối được bốc. Khối bị bốc 2 lần thì quan sát được tính 2 lần.
- Seed cố định, ghi vào `metrics.json`.

### 5.2 Pairwise accuracy (bắt buộc làm đúng thứ tự)

1. **Ghép cặp một lần trên dữ liệu gốc:**
   - mọi cặp ảnh cùng `prompt_id` có `human_mean` khác nhau;
   - mỗi cặp có điểm 1 nếu xếp cùng chiều người, 0 nếu ngược chiều, 0,5 nếu phương pháp cho bằng điểm;
   - gắn cặp vào `concept_group` của prompt.
2. **Bootstrap:** bốc khối chủ thể, rồi lấy toàn bộ cặp đã ghép sẵn của các khối đó.
3. **Cấm** bốc lại ảnh rồi mới ghép cặp. Khi khối bị bốc trùng, cách đó tạo cặp chéo giữa các bản sao, tức cặp giả. Phải có unit test cho điều này (mục 7).

### 5.3 So sánh hai phương pháp

- Bootstrap ghép cặp: cùng một mẫu bốc cho cả hai phương pháp, tính hiệu trong từng lần lặp.
- Khoảng tin cậy của hiệu chứa 0 thì ghi "không khác biệt có ý nghĩa".
- **Chia dev/test theo chủ thể:**
  - khoảng 1/3 chủ thể vào dev, 2/3 vào test;
  - với 15 trang phục có phiếu: 5 vào dev, 10 vào test;
  - seed cố định; danh sách lưu ở `splits.yaml`.
- Chỉ báo cáo theo nhóm chủ thể và toàn tập, không báo cáo AUC cho từng chủ thể vì quá ít ảnh sai mỗi chủ thể.

## 6. Cấu trúc repo và lệnh

```
embgate/
  config.yaml
  confusables.yaml
  splits.yaml
  data/manifest_gallery.csv
  data/manifest_eval.csv
  embgate/
    __init__.py
    config.py        # đọc + kiểm config (pydantic)
    crop.py
    encoders.py
    cache.py
    scorers.py
    gate.py          # GateResult, decide()
    pairs.py         # ghép cặp 1 lần (5.2)
    bootstrap.py     # cluster + paired bootstrap
    metrics.py       # auc, pearson, pairwise, catch@false_reject
    viz.py           # umap, histogram, trang láng giềng
  scripts/
    import_177.py
    build_gallery.py      # crop + embed kho
    embed_eval.py
    run_loo.py            # E1, E5
    run_eval.py           # E2, E3, E4, E8; --split dev|test [--final]
    report.py             # gộp ra report.md + neighbors.html
  tests/
    test_pairs_bootstrap.py
    test_scorers.py
    test_gate.py
    test_no_leakage.py
  results/<run_id>/       # metrics.json, per_image.parquet, report.md, neighbors.html, *.png
```

Lệnh mẫu:

```bash
python scripts/build_gallery.py --config config.yaml
python scripts/run_loo.py --config config.yaml --encoders siglip2,dinov2,aimv2 --crop off,on
python scripts/run_eval.py --config config.yaml --split dev
python scripts/report.py --run results/<run_id>
```

`config.yaml` mẫu:

```yaml
paths:
  gallery_manifest: data/manifest_gallery.csv
  eval_manifest: data/manifest_eval.csv
  rubric: ../rubric/rubric_trang_phuc.json
  cache_dir: cache/
encoders: [siglip2, dinov2, aimv2]
crop:
  detector: grounding_dino        # grounding_dino | owlv2 | none
  expand: 0.10
  mask_bg: false
scorer:
  methods: [topm, knn, prototype, linprobe]
  k: 5
  m: 3
  tau: 0.05
  balance: true
  candidates: confusables         # confusables | all
gate:
  max_false_reject: 0.02
min_per_class: 5
min_per_class_probe: 10
bootstrap: {reps: 5000, seed: 0}
labels: {wrong_max: 1.0, ok_min: 1.5}
```

## 7. Unit test bắt buộc

- `test_pairs_bootstrap.py`:
  1. Dữ liệu giả 3 khối, mỗi khối 2 prompt × 3 ảnh. Khi bốc {A, A, B}, số cặp = 2 × cặp(A) + cặp(B). Không có cặp nào nối hai bản sao của A.
  2. Với dữ liệu không có cặp hoà, pairwise accuracy của chính điểm người = 1.
- `test_scorers.py`: embedding giả với 2 lớp tách rõ.
  - Mọi scorer dự đoán đúng.
  - Với lớp lệch số lượng (1 ảnh so với 50 ảnh), `topm` và `knn` có `balance` không thiên về lớp lớn.
- `test_gate.py`: không có đường code nào trả về trạng thái "ACCEPT"; `accept_as_correct` được tính là đúng.
- `test_no_leakage.py`: phát hiện được ảnh trùng hash và trùng gần (độ giống > 0,97) giữa kho và tập đánh giá.

## 8. Tích hợp với rubric_judge.py

Thêm adapter, không sửa logic hiện có:

```python
from embgate.gate import EmbGate
eg = EmbGate.from_config("embgate/config.yaml")
r = eg.score(image_path, target_subject_id)   # -> GateResult
if r.decision.startswith("REJECT"):
    p_gate = 0.0          # chế độ chạy thật: bỏ qua VLM
else:
    p_gate = judge.gate_mc_ref(image_path, cid, refs)   # VLM như hiện tại
```

Chế độ đánh giá (`--eval-mode`) vẫn gọi VLM cho mọi ảnh, để E8 so được cả hai.

## 9. Tiêu chí giữ hay bỏ (đề xuất, cần thống nhất)

| Kết quả | Quyết định |
|---|---|
| E1 < 80% trên nhóm dễ nhầm với mọi cấu hình | Bỏ làm cổng; giữ cho chẩn đoán dữ liệu (truy ngược cụm dữ liệu huấn luyện gây nhầm, tìm chủ thể thiếu dữ liệu) |
| E1 đạt; E8 tăng tỉ lệ bắt hoặc giảm ≥ 30% lượt gọi VLM mà không tăng báo nhầm (khoảng tin cậy của hiệu không chứa giá trị xấu đi) | Giữ làm bộ lọc trước VLM |
| E1 đạt nhưng tỉ lệ cho qua nhầm trên near_miss cao | Giữ làm bộ lọc thô; cân nhắc E6, rồi E7 |
| Mọi trường hợp | Không dùng embgate một mình để chấm "đúng chủ thể" |

## 10. Rủi ro đã biết

- **Ảnh gần đúng nhưng sai chi tiết:** rơi gần cụm đúng, nên embedding cho qua. Đây là lý do có quy tắc một chiều.
- **Nền và tư thế chi phối embedding khi không cắt vùng chủ thể.** So sánh crop on/off trong mọi thí nghiệm.
- **Lệch miền giữa ảnh thật và ảnh sinh:** ánh sáng, tranh vẽ, phong cách (E2).
- **Lệch số lượng giữa các lớp.** Dùng `balance` hoặc `topm`.
- **Nhãn sai trong dữ liệu `gen_train`.** E0 phát hiện ảnh trùng khác lớp; ưu tiên `label_checked=true`.
- **kNN không tổng quát sang chủ thể chưa có trong kho** (E4b). Thêm chủ thể mới thì phải thêm ảnh.
- **Bằng chứng ngoài cho thấy độ giống embedding khớp người kém trên đồ vật văn hoá:** CultDiff-S có ρ ≈ 0,18; CuRe không vượt ρ ≈ 0,51. Kỳ vọng nên đặt thấp; đây là phép thử rẻ, không phải hướng chính.

## 11. Hướng dẫn cho Claude Code

1. Đọc `rubric_trang_phuc.json` và các file dữ liệu trước. Hỏi người dùng đường dẫn nào không tìm thấy; không tạo dữ liệu giả ngoài thư mục `tests/`.
2. Thứ tự làm:
   - `config.py`, `pairs.py`, `bootstrap.py` cùng test của chúng;
   - `encoders.py`, `cache.py`;
   - `crop.py`;
   - `scorers.py`, `gate.py` cùng test;
   - các script E0 → E1 → E2 → E3;
   - `report.py`.
   - Dừng sau E1 và báo kết quả cho người dùng trước khi làm tiếp, vì E1 có thể kết luận dừng cả hướng này.
3. Cố định seed, ghi phiên bản thư viện, tên model và commit hash vào `metrics.json`.
4. Báo cáo theo đúng chỉ số của mục 4 và 5, mọi con số kèm khoảng tin cậy. Ghi rõ cỡ mẫu (số ảnh, số cặp, số khối).
5. Không chạy tập `test` khi chưa có `--final`.
6. Thư viện gợi ý: `torch`, `transformers`, `open_clip_torch` (nếu cần), `faiss-cpu` hoặc tính trực tiếp bằng numpy (kho nhỏ), `scikit-learn`, `umap-learn`, `pandas`, `pyarrow`, `pydantic`, `pytest`.
