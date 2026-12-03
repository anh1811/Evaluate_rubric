# Note — YOLOE crop & gate improvements (Nón quai thao + Khăn mỏ quạ)

Date: 2026-11-20
Scope: 24 human-labeled images (12 Nón quai thao + 12 Khăn mỏ quạ; 2 images × 6 sheets: gemini/qwen_image/ideogram × long/short) + 2 reference images.
Human scores: `output/hanhlt87/summary.csv`, joined by `(sheet, trailing 2-digit NN)`.
Judge: Qwen3.8-Flash-Next (internal endpoint, thinking disabled, logprobs).
Full Vietnamese report: `output/hanhlt87/BAO_CAO_YOLOE_GATE.md`.

---

## 1. Metric convention (important, per user's decision)

The evaluation goal is **filtering**: images that humans scored exactly **1** must receive a LOW model score so they can be discarded.

- Positive class = `human == 1.0` (13 images). Negative class = `human > 1.0` (11 images).
- Primary metric = **AUC** (threshold-free): AUC = P(score of a human=1 image < score of a human>1 image) + 0.5·P(tie). AUC = 1.0 means perfect separation → method qualifies as a filter.
  - Note on the 143 pairs: AUC is computed over all pos×neg pairs = 13 × 11 = **143 comparisons**. The dataset is still the same 24 images; pairs are just how AUC ranks the two groups against each other.
- Earlier F1-style numbers used `bad = human < 3` at threshold 0.5; they are kept in the Vietnamese report but the AUC criterion above is the deciding one now.

## 2. Final AUC leaderboard (same 24 images)

| Method | AUC |
|---|---|
| **gate_mc + ref image (named_ref style)** | **0.965** ← best |
| VQAScore featured_ref (crop gen + full ref) | 0.937 |
| VQAScore named_ref (crop gen + full ref) | 0.930 |
| VQAScore featured_ref (full image) | 0.874 |
| VQAScore named_ref (full image) | 0.860 |
| gate_mc original (full image) | 0.769 |
| gate_mc on crop | 0.713 |
| YOLOE define-sentence confidence (MobileCLIP) | 0.587 |

Combos (min/mean across methods) were tested: best was mean(gate named_ref, VQAScore named_ref crop) = 0.951 — no better than the single best method. **No method reaches AUC = 1.0.**

## 2b. Scale-up: ALL methods on 5 sheets (gemini_long excluded), 147 images / 15 concepts

Crops for all concepts were rebuilt (`output/hanhlt87/yoloe/crops_5sheets/` + `crops_5sheets_meta.json`): 76 person-top-60 fallback, 65 subject mask (hat/scarf/dress/shoe...), 3 whole image. Same 3 gate variants + VQAScore named_ref/featured_ref (crop gen + full ref, features from rubric gloss where no hand-written FEATURES) were run on all 147.

### Pooled AUC (pos = 30 images human=1, neg = 117)

| Method | AUC |
|---|---|
| **VQAScore featured_ref (crop gen + full ref)** | **0.914** ← best at scale |
| VQAScore named_ref (crop gen + full ref) | 0.879 |
| gate_mc + ref named_ref | 0.850 |
| gate_mc original (full image) | 0.841 |
| gate_mc on crop | 0.841 |
| best combo min/mean | 0.909 (no gain) |

**Ordering flips vs the 24-image run**: on 2 headwear concepts the subject gate with ref was best (0.965); across 15 mostly-garment concepts, VQAScore featured_ref on crop+refFull takes the lead (0.914), and the gate variants fall to ~0.84–0.85. Gate named_ref is only +0.009 over the original gate at this scale — its 24-image advantage did not generalize across concepts.

### Per-sheet AUC

| sheet | named_ref | orig | crop | vqaN | vqaF |
|---|---|---|---|---|---|
| gemini_short | 0.797 | 0.884 | 0.768 | 0.696 | **0.855** |
| ideogram_short | 0.685 | 0.593 | 0.722 | **0.852** | 0.815 |
| qwen_image_long | 0.725 | 0.693 | 0.741 | 0.836 | **0.868** |
| qwen_image_short | 0.957 | 0.986 | 0.909 | 0.971 | **0.966** |
| ideogram_long | n/a (no human=1 image) | | | | |

### Per-concept AUC (concepts with ≥1 human=1 image)

| concept | npos | named_ref | orig | crop | vqaF |
|---|---|---|---|---|---|
| ao_ba_ba | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| ao_giao_linh | 7 | 0.905 | 0.762 | 0.905 | **0.952** |
| ao_ngu_than | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| ao_nhat_binh | 3 | 0.762 | 0.619 | 0.667 | **0.762** |
| ao_tu_than | 4 | 0.917 | **1.000** | 0.958 | 0.875 |
| guoc_moc | 2 | 0.900 | 0.600 | **1.000** | **1.000** |
| khan_mo_qua | 4 | **0.958** | 0.792 | 0.708 | 0.917 |
| non_quai_thao | 6 | **1.000** | 0.917 | 0.792 | 0.750 |

Takeaway per concept: the subject-gate with ref wins on the two headwear concepts it was designed on (nón/khăn); VQAScore featured_ref wins on garments (esp. giao lĩnh 0.952 vs 0.762 for orig gate); crop helps guoc_moc (footwear, small object) and hurts nothing except non_quai_thao gate.

Runs: `output/rubric_gate_namedref_5sheets_qwen.json`, `output/rubric_gate_orig_5sheets_qwen.json`, `output/rubric_gate_crop_5sheets_qwen.json`, `/tmp/crop_vqa_5sheets.csv` (copy to output for long-term storage), merged `/tmp/all_methods_5sheets.json`.

### 2c. gemini_long separately (30 images, 6 with human=1)

gemini_long was excluded above; the same 5 methods were run on it (crop dir `crops_gemini_long/`, original gate reused from the 177 run):

| Method | AUC | mean p (h=1) | mean p (h>1) |
|---|---|---|---|
| **VQAScore featured_ref (crop gen + full ref)** | **0.833** | 0.453 | 0.811 |
| VQAScore named_ref (crop gen + full ref) | 0.778 | 0.492 | 0.820 |
| gate_mc original (full) | 0.660 | 0.621 | 0.849 |
| gate_mc on crop | 0.569 | 0.544 | 0.719 |
| gate_mc + ref named_ref | **0.535** ← worst | 0.648 | 0.736 |

- gemini_long is the **hardest sheet for every method** (all AUCs < 0.85, vs 0.914 best-of-5-sheets). Its 6 human=1 images are collages/crowd scenes where the subject itself is rendered correctly — both subject-matching signals score them high (khan_mo_qua 01/02: gate 0.98, vqaF ~0.86-0.89).
- **The gate+ref variant actually hurts here (0.535 < 0.660 orig)**: the reference anchor raises confidence on the human=1 collages (mean 0.648 vs 0.621 for the original gate) while adding noise on good images.
- VQAScore featured_ref crop remains the best filter on this sheet too — consistent with the 5-sheet conclusion.
- Per-image table in `output/hanhlt87/all_methods_gemini_long.json`; VQAScore crops `output/hanhlt87/crop_vqa_gemini_long.csv`.

### 2d. Multi-candidate: mọi detection YOLOE conf≥0.2 đều là candidate, score ảnh = max theo candidate (2026-11-23)

Thay vì chọn 1 crop/ảnh (không đảm bảo đúng chủ thể), pipeline mới sinh **toàn bộ candidate** từ các detection YOLOE (`conf=0.2` — ngưỡng *detection confidence*, không phải ngưỡng VQAScore): class ưu tiên (dress/robe/hat/headscarf/scarf/shoe/sandal) crop theo mask bbox; `person` lấy **nguyên box người** (bỏ person_top60). Ảnh giám sát theo dạng "≥1 candidate đúng → ảnh đạt": điểm ảnh = **max** theo candidate cho cả VQAScore (featured_ref) lẫn gate. Scripts: `crop_yoloe_candidates.py` → `vqa_candidates.py` + `gate_candidates.py` (chạy song song `map_concurrent`, 8 luồng; 5 sheets VQA ~4 phút, gate ~4 phút).

**587 candidate / 177 ảnh** (gemini_long 109, gemini_short 154, ideogram_long 74+1 full, ideogram_short 101+1 full, qwen_image_long 75+1 full, qwen_image_short 71): 3 ảnh không có detection nào ≥0.2 được **fallback dùng nguyên ảnh** làm candidate ({cls: full_image}) — không ảnh nào rớt, **n=177, npos=36** cho cả 7 method:

| Method | AUC (n=177, pos=36) |
|---|---|
| **VQAScore featured_ref — max over candidates (NEW)** | **0.901** |
| VQAScore featured_ref — crop-single cũ | 0.896 |
| VQAScore named_ref — crop-single cũ | 0.855 |
| gate_candmax (NEW) | 0.808 |
| gate_orig | 0.808 |
| gate_crop | 0.798 |
| gate_named_ref | 0.793 |

→ Multi-candidate thắng ở VQAScore (+0.005 pooled) và gate (+0.010 vs gate_crop) nhưng hòa gate_orig (0.808). Rất khiêm tốn ở mức pooled — lợi ích thật nằm ở **từng ảnh bị crop-sai**, ví dụ trên gemini_long: ao_nhat_binh_02 vqaF 0.031→0.999, ao_dai_01 0.042→0.476, guoc_moc_02 0.004→0.047; các ảnh đa nhân vật (đám đông/collage) mà crop đơn lẻ hay trượt người đúng chủ thể thì max theo candidate bắt lại được.

### Per-sheet AUC (multi-candidate vs crop-single cũ)

| sheet | n | npos | vqaF-crop | vqaF-candmax | gate_orig | gate_candmax |
|---|---|---|---|---|---|---|
| gemini_long | 30 | 6 | 0.833 | **0.861** | 0.660 | **0.674** |
| gemini_short | 29 | 6 | 0.855 | 0.848 | 0.848 | 0.732 |
| ideogram_long | 30 | 0 | — | — | — | — |
| ideogram_short | 29 | 2 | 0.815 | 0.815 | 0.593 | **0.648** |
| qwen_image_long | 30 | 9 | 0.868 | **0.873** | 0.693 | **0.741** |
| qwen_image_short | 29 | 13 | 0.966 | 0.962 | 0.986 | 0.971 |

- **ideogram_short — positive mỏng (npos=2) làm AUC nhạy cực đại nhưng fallback full-image giữ nguyên tính so sánh**: 2 ảnh h=1 là `ao_giao_linh_01` (positive "dễ": full-image fallback cho gate 0.000 / vqaF 0.000, xếp dưới mọi ảnh âm) và `ao_giao_linh_02` (1 candidate person conf 0.895, crop [292,0,1707,2048] ≈ gần nguyên ảnh, gate 0.989 / vqaF 0.974 — đã kiểm crop bằng mắt: người duy nhất giữa khung, đúng cấu trúc áo giao lĩnh, tức **chủ thể đúng, trình bày hỏng**, nhóm ceiling §4). Nếu bỏ fallback cho _01 (như bản chạy đầu khi 0 detection khiến ảnh rớt), AUC sheet sụp 0.815→0.630 (vqaF), 0.648→0.296 (gate) — thuần túy do đổi thành phần tập, không phải do max-candidate. Bài học vận hành: **luôn fallback full-image khi 0 detection** để tập AUC giữ nguyên 177, đã sửa vào `crop_yoloe_candidates.py`.
- **gemini_long hưởng lợi nhất** (0.833→0.861 vqaF, 0.660→0.674 gate): nhiều ảnh đa người mà crop đơn lẻ hay trúng người phụ/bỏ chủ thể.
- gemini_short/qwen_image_short đi ngược nhẹ (−0.007/−0.004 vqaF): các ảnh tốt vốn đã được crop sạch, thêm candidate chỉ đưa thêm nhiễu max (candidate conf thấp trúng người phụ/nền).
- Pooling 6 sheet che khuất chiều hướng trái chiều per-sheet — khi báo cáo nên dẫn kèm theo sheet.

Files: `output/hanhlt87/yoloe/crops_<sheet>_cand/` + `_cand_meta.json`, `output/hanhlt87/cand_vqa_<sheet>.csv`, `output/rubric_gate_candmax_<sheet>_qwen.json`, merged `output/hanhlt87/cand_methods_6sheets.json`, AUC 177 `output/hanhlt87/auc_177_pooled.json`.

## 3. Best method: gate_mc + reference image in named_ref style

Change relative to the original `gate_mc` in `rubric_judge.py`:
- Insert the reference image before the question with an explicit role line, exactly mirroring the VQAScore BLOCKS_NAMED template:
  - `Image 1 is the reference photo of "<name_vi>" (<gloss_en>).`
  - `Image 2 is the image to judge.`
- The multiple-choice question and all option labels (each option already carries its own gloss/definition) are kept **verbatim** from the original rubric gate.

Results (also in `output/rubric_gate_namedref24_qwen.json`):
- AUC 0.769 → **0.965**
- Good images (human≥3): mean p_gate = 0.986 (was 0.837); every good image ≥ 0.957 → **0 false positives at any threshold in [0.3, 0.95]**.
- Wrong-subject images (qwen nón) dropped to 0.001–0.006 — the judge actually compares against the reference instead of following the name hint.
- Thresholded F1 (bad = human<3): 0.667 @th=0.5, max 0.833 @th=0.95 (tp10 fp0 fn4).

### Is the labeled ref "leaking the answer"?

Partially by design (open-book): the annotation names the correct option. But the data shows the judge looks at the image, not the hint:
- wrong-subject images (qwen nón 01/02) **decrease** to ~0, they don't get boosted;
- the mean score of the human=1 group stays ~0.50.
So the annotation works as an anchor for comparison; the verdict comes from structural comparison gen-image ↔ ref-image.
Also: reference images always exist per subject in the real pipeline (`ref/`), so measuring open-book matches deployment conditions — same principle as VQAScore named_ref/featured_ref used all along.
**Clean control proposed (not yet run):** same setup but neutral caption `Image 1 is a reference photo of one of the listed items` (no name). If AUC stays ≈0.96 → credit goes to the image; if it drops to ≈0.77 → the name carries most of the signal.

## 4. Why AUC = 1 is unreachable — ceiling, wrong-subject false passes và giới hạn của VLM judge (2026-11-23 cập nhật)

### 4a. Nhóm presentation-ceiling (chủ thể ĐÚNG, trình bày hỏng)

5/143 violated pairs của best gate đều do **3 blocking images** gemini collage/đám đông **có chủ thể đúng**:

| Blocking image | human | p_gate named_ref |
|---|---|---|
| gemini_long khan_mo_qua 01 | 1.00 | 0.982 |
| gemini_long khan_mo_qua 02 | 1.00 | 0.973 |
| gemini_short non_quai_thao 01 | 1.00 | 0.963 |

Human trừ điểm vì trình bày (collage / đám đông / lỗi vẽ), không phải sai chủ thể. Mọi tín hiệu subject-matching (gate hay VQAScore) đều không tách được nhóm này khỏi ảnh tốt. Đạt AUC=1 cần thêm **technical/presentation check** (single frame vs collage/crowd), chứ không phải prompt-engineering thêm câu hỏi chủ thể.
Đã check: YOLOE `n_detections` KHÔNG tách được (ảnh tốt nhất h=4.67 có 66 detections, nhiều hơn cả ảnh xấu).

### 4b. Top-8 ảnh human=1.0 mà vqaF-candmax (best method) vẫn chấm 0.87–0.99

Gần như toàn bộ 9.9% AUC còn thiếu của vqaF-candmax (§2d) đến từ 8 ảnh này:

| Ảnh (h=1.0) | Crop VQA chọn | vqaF | gate (cùng crop) | gate candmax (ảnh) |
|---|---|---|---|---|
| qwen_image_long/ao_giao_linh_01 | c00 người | 0.986 | 0.906 | 0.906 |
| gemini_short/non_quai_thao_01 | c00 người | 0.980 | 0.961 | 0.961 |
| ideogram_short/ao_giao_linh_02 | c00 người | 0.974 | 0.989 | 0.989 |
| gemini_long/khan_mo_qua_02 | c00 người | 0.961 | 0.993 | 0.993 |
| gemini_long/khan_mo_qua_01 | c01 mũ | 0.959 | 0.998 | 0.998 |
| gemini_short/ao_tu_than_03 | c03 người | 0.952 | **0.366** | 0.856 (max ở c00) |
| gemini_long/non_quai_thao_01 | c00 người | 0.909 | **0.697** | 0.773 (max ở c01 mũ) |
| gemini_short/non_quai_thao_02 | c01 mũ | 0.871 | 0.951 | 0.963 |

Source: `output/hanhlt87/vqa_best_crop_gate_8imgs.json` (join crop argmax-vqaF ↔ điểm gate per-candidate có sẵn trong `rubric_gate_candmax_<sheet>_qwen.json` — gate đã chạy trên MỌI candidate nên không cần gọi API lại).

- Gate không "cứu" được nhóm này trên cùng crop: 6/8 vẫn ≥0.90. Hai ảnh tụt (ao_tu_than_03 0.366, gl/nqt_01 0.697) là vì crop VQA chọn (person) và crop gate tốt nhất khác nhau — đổi crop khác của cùng ảnh thì gate nhảy lên 0.856/0.773, tất nhiên vẫn xa vùng âm. Kết hợp 2 kiểu hỏi (VQA chọn crop → gate chấm crop đó) không tách nổi nhóm này.
- **Thử defined-feature** (`vqa_defined_feature.py`): thay `{features}` bằng định nghĩa đầy đủ từ `all_object_detail.txt` → **7/8 ảnh điểm CAO HƠN** (nqt_02 0.871→0.996, gl/nqt_01 0.909→0.987); chỉ ao_tu_than_03 giảm 0.952→0.924. Định nghĩa càng chi tiết, judge càng tự tin... sai. Output: `vqa_defined_feature_8imgs.json`.

### 4c. 3 ảnh nón quai thao h=1 thực ra là NÓN LÁ — wrong-subject false pass + VLM judge không tách được cặp sibling

Kiểm tra bằng mắt (so crop với `ref/Nón quai thao.jpg`): cả 3 ảnh non_quai_thao h=1 (gs_01, gl_01, gs_02) đều không có dấu hiệu nào của nón quai thao thật — **không có đĩa phẳng như mâm, không khua nón, không quai tơ dày tua rua rủ cằm**; nón chóp nhọn quai mảnh = nón lá thường. Tức generation model nhầm concept anh em (non_la ↔ non_quai_thao), và human chấm 1.0 vì **sai chủ thể**, khác hẳn nhóm ceiling §4a.

Cả vqaF (0.87–0.98) lẫn gate (0.70–0.96 trên cùng crop) đều false-pass. Ba thí thuật ly giải:

1. **defined-feature (§4b)**: chèn định nghĩa "đĩa phẳng như mâm + khua nón + quai tơ tua rua" vào prompt → điểm 3 ảnh này **tăng** (0.871→0.996; 0.909→0.987) → không phải lỗi thiếu mô tả ở tầng prompt.
2. **Gate MCQ có sẵn "nón lá" trong đáp số** (`confusables: [non_la, other_hat]`, nhãn nqt ghi rõ "very wide, flat, tray-like... without a pointed top"): phân bố xác suất chọn —

   ```
   gs/nqt_01 c00:  nqt=0.94  non_la=0.04
   gl/nqt_01 c00:  nqt=0.71  non_la=0.23
   gs/nqt_02 c01:  nqt=0.83  non_la=0.15
   REF nqt thật:   nqt=0.94  non_la=0.00
   ```

3. **Hỏi ngược (MCQ với danh sách của non_la, đúng phải chọn "nón lá")**: 3 ảnh non_la thật + ref → `non_la=0.80–0.99`; nhưng chính crop gs/nqt_01 → `non_la=0.04, nqt=0.82`. Tức dù được hỏi ngược với "nón lá" trong danh sách, judge vẫn khẳng định đó là nón quai thao.

Kết luận: lỗi nằm ở **VLM judge không phân biệt fine-grained được cặp sibling non_la↔non_quai_thao** — match pattern "người + nón lá rộng + áo truyền thống" → nón quai thao, bất kể nhãn mô tả cấu trúc phẳng/nón ra sao. Đây là giới hạn của chính judge, không khắc phục được bằng prompt (đã thử 3 cách). Với 5 ảnh còn lại của top-8 (giao_linh ×2, khan_mo_qua ×2, ao_tu_than ×1) chưa kiểm mắt — theo §4a thì khan_mo_qua ×2 là presentation-ceiling, xem như giả thuyết chưa kiểm chứng cho từng ảnh.

### Hệ quả cho leaderboard

- Phần AUC thiếu của vqaF-candmax (0.901, thiếu 0.099) gồm 2 thành phần: ảnh ceiling trình bày (chủ thể đúng, human trừ điểm; §4a/§4b) và ảnh wrong-subject false-pass do judge nhầm sibling (§4c). Cách tách 2 nhóm này chỉ là kiểm ảnh bằng mắt — dùng metric tự nó không tách được.
- Đề xuất đã ghi ở §7: presentation check cho nhóm ceiling; còn nhóm sibling-confusion cần judge mạnh hơn (hoặc fine-tune judge / cặp câu hỏi phân biệt nhị phân root-concept trước) — không thể sửa bằng prompt định nghĩa trên judge hiện tại.

## 5. YOLOE findings summary

Setup (fully offline): YOLOE-26l-seg text-prompt mode, weights from `caption_text_to_image_pipeline/models/` (yoloe-26l-seg.pt + mobileclip2_b.ts), ultralytics 8.4.215 in `.venv-geneval`, `sys.path` CLIP-main hack, run from a CWD containing mobileclip2_b.ts, cuda:1.

- **Localization is reliable**: boxes/masks land correctly on person + headwear (visually verified). Use it to locate, not to judge.
- **Confidence does not correlate with human score** (ρ +0.15…+0.42 with generic vocab).
- **Vietnamese prompts score 0.00 even on the reference images** — MobileCLIP is English-only; the failure is in the text encoder, not detection.
- **Long English define-sentences** (mirroring the VQAScore `define` variant):
  - Nón quai thao: ρ 0.15 → 0.45, F1 0.78; the negative clause ("not a tall pointed cone") works — nón lá reference control gets DEFINE = 0.00. AUC 0.587 overall — not usable as a standalone filter.
  - Khăn mỏ quạ: useless (MobileCLIP labels the reference itself as "plain round headwrap"; all correlations negative). The "pointed peak at the forehead" detail is lost in sentence→vector compression.

## 6. Crop → VQAScore findings

Crop = highest-confidence headwear mask (hat/headscarf/scarf), padding 35% horizontal / 45% vertical, real background kept, fallback person-top-60% when no mask (2/26 images). Crops: `output/hanhlt87/yoloe/crops/` + `crops_meta.json`.

| Config | named_ref ρ / AUC | featured_ref ρ / AUC |
|---|---|---|
| full gen + full ref | +0.677 / 0.860 | +0.664 / 0.874 |
| crop gen + crop ref | +0.608 / — | +0.474 / — |
| **crop gen + full ref** | **+0.752 / 0.930** | **+0.768 / 0.937** |

- **Cropping the generated image helps; cropping the reference hurts.** The ref crop is small (334–497px) and loses context — keep the reference full.
- Crop gen fixes the famous featured_ref false alarms on good ideogram images (ideogram_long nón 01: 0.39→0.99; ideogram_short khăn 02: 0.21→0.99).
- Gate on **crop** is not worth it (AUC 0.713): the gate question already points at the item in words; cropping only reduces confidence on good images.

## 7. Recommendations

1. **Filtering pipeline**: at scale (15 concepts), VQAScore featured_ref on **crop gen + full ref** is the single best filter (AUC 0.914 on 147 images; 0.937 on the 24-image headwear subset). For headwear-only subjects (nón, khăn), the subject gate with named_ref reference image is equal or better (1.000 / 0.958 per-concept) — a reasonable design is: gate named_ref for headwear/footwear, VQAScore featured_ref crop for garments, or simply run VQAScore featured_ref crop everywhere.
2. To close the last gap to AUC = 1 (chi tiết §4): hai nhóm lỗi khác nhau cần cách xử lý khác nhau — (a) ảnh **presentation-ceiling** (§4a: chủ thể đúng, human trừ điểm collage/đám đông) cần thêm **technical/presentation check** (collage/crowd/single-frame detection, câu d5 kỹ thuật trong rubric); (b) ảnh **wrong-subject false-pass do judge nhầm sibling** (§4c: non_la↔non_quai_thao) thì prompt-engineering đã bó tay (thử defined-feature 3 cách đều thất bại) — cần judge mạnh hơn hoặc kiểm ảnh thủ công.
3. YOLOE: keep for localization/cropping only. Do not use its class confidence as a judge, and don't feed it Vietnamese prompts.
4. Run the neutral-caption control (§3) before publishing the gate result, to attribute the gain correctly between the reference image and the name annotation.

## 8. Files

- `output/hanhlt87/BAO_CAO_YOLOE_GATE.md` — full Vietnamese report (includes threshold scan for F1 and the overlap analysis)
- `output/rubric_gate_all177_qwen.json` — original gate on all 177 images
- `output/rubric_gate_crop24_qwen.json` — gate on crops (24 images)
- `output/rubric_gate_namedref24_qwen.json` — gate + ref image named_ref style ✅
- `output/rubric_gate_namedref_5sheets_qwen.json` — same gate over 147 images of 5 sheets (no gemini_long) ✅
- `output/hanhlt87/yoloe/detections.json`, `per_image.csv`, `render/` — generic-vocab batch
- `output/hanhlt87/yoloe_define/define_scores.json` — define-sentence vocab run
- `output/hanhlt87/yoloe/crops/`, `crops_meta.json` — crops used by VQAScore and gate runs (24 images)
- `output/hanhlt87/yoloe/crops_5sheets/`, `crops_5sheets_meta.json` — crops for the 147-image run
- `output/hanhlt87/crop_vqa_fullref_24.csv` — VQAScore crop+fullRef, 24 images
- `output/hanhlt87/crop_vqa_5sheets.csv` — VQAScore crop+fullRef, 147 images
- `output/hanhlt87/all_methods_5sheets.json` — merged per-image scores of all 5 methods (147 images)
- `output/rubric_gate_orig_5sheets_qwen.json`, `output/rubric_gate_crop_5sheets_qwen.json` — original gate & gate-on-crop, 147 images
- Scripts: `/tmp/yoloe_batch.py`, `/tmp/yoloe_define_full.py`, `/tmp/yoloe_crop.py`, `/tmp/crop_vqa_test.py`, `/tmp/run_gate_crop.py`, `/tmp/gate_ref_test.py`

---

# Baseline gate runs: thinking-mode bug + full 177-image sweep (2026-11-19)

All experiments below use the **original `gate_mc`** (no reference image, no crop) from `rubric_judge.py`, judge = Qwen3.8-Flash-Next at `http://qwen3-8-flash-next-v1.cyberspace.vn/v1` (`Judge` class, `gate_mode="mc"`, `gate_perms=3`, seeded shuffle). These runs are the *baseline* referenced as "gate_mc original (full image)" in §2.

## 9. Thinking-mode bug in `_letter_probs` (found & fixed)

**Setup (diagnostic):** reproduced `gate_mc`'s first permutation on `Khăn mỏ quạ_khan_mo_qua_02.gemini_short.png` (human 5.0) and printed the top-20 first-token logprobs, with and without `chat_template_kwargs={"enable_thinking": False}`.

**Finding:**
- Default payload: first token = `"The"` (logprob −0.0); letter tokens ≈ −15 → **no letter in top-k** → `_letter_probs` falls into the `z == 0` fallback → returns uniform 1/N + `_missing: 1.0`. Every p_gate on such images = exactly 0.200 (5 options).
- With `enable_thinking: False`: first token = `"B"` (−0.01) = the correct answer. The model recognized the concept all along; the uniform mass was a pure measurement artifact.
- `rubric_judge.py` was the only pipeline not passing the flag (dsg/vqascore pipelines all did).

**Fix applied to `rubric_judge.py`** (both call sites — `_letter_probs` and `extract_prompt_checks`): `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`. This fix is a prerequisite for every later gate experiment in this note.

## 10. Before/after fix — gate on 29 gemini_short images

**Setup:** script `run_rubric_gate_gemini_short.py`. Sheet `gemini_short`, variant `short_vietnamese_prompt` (29 trang-phục images × pairs files `output/hanhlt87/pairs/gemini_short__*__short_vietnamese_prompt.json`). Concept resolved from image stem via a `CONCEPT_OF` map (15 rubric concepts). Images > 12 MB raw are re-encoded JPEG q88 (vLLM caps data: URL at 16,777,216 bytes *after* base64 ≈ 12 MB raw — discovered the hard way with a 400 error on `Guốc mộc_03`). Hard reject threshold p_gate < 0.5.

| | Before fix (thinking) | **After fix (no thinking)** |
|---|---|---|
| mean p_gate | 0.264 | 0.649 |
| corr(p_gate, human) | 0.483 | 0.693 |
| human ≥ 4 falsely rejected | 16/17 = 94% | **1/17 = 6%** |
| human ≤ 2 rejected | 7/7 = 100% | 4/7 = 57% |
| AUC (pos = human ≤ 2) | 0.821 | **0.870** |
| AUC (pos = human < 3) | 0.824 | **0.887** |
| AUC (pos = human = 1.0) | 0.877 | **0.920** |

Only remaining false reject after fix: `Áo dài nam_ao_dai_nam_02` (human 4.67 → 0.252) while `ao_dai_nam_01` passes at 0.882 — likely pulled toward a confusable option, not a miss.

The 3 bad-but-passing images (Nón quai thao 01/02 → 0.645/0.663, Yếm_01 → 0.735) all depict the concept correctly; humans punished prompt-external aspects (áo gấm/áo giao lĩnh/setting). Gate by design only measures Step 1 (concept present), so these are Steps 3–5 territory.

## 11. Gate sweep on all 177 human-scored images

**Setup:** script `run_rubric_gate_all177.py`. All (sheet, image) pairs with human scores across **6 sheets** — gemini_long/gemini_short/qwen_image_long/qwen_image_short/ideogram_long/ideogram_short (ideogram images physically live in `hanhlt87-evaluation/AIO_ideogram_{long,short}_enhance_caption/`, not `ideogram_*/` — first run crashed on this and lost 40 min because JSON was only written at the end; script now writes incrementally + resumes). human_mean averaged over the 4 prompt-variants of each image (identical within a sheet... they are NOT identical across sheets — 25/29 multi-sheet images have different human scores per sheet, so sheet-level rows are kept separate). Thinking disabled (post-fix). Sequential, 531 calls ≈ 12 min.

**Overall (n=177):**

| Metric | Value |
|---|---|
| AUC (pos = human = 1.0, n_pos=36) | **0.808** |
| AUC (pos = human ≤ 2, n_pos=54) | 0.769 |
| corr(p_gate, human) | 0.549 |
| human ≥ 4 falsely rejected | 8/96 = 8.3% |

**Per sheet:**

| Sheet | n | AUC (h=1) | rej ≤2 | False rej ≥4 | corr |
|---|---|---|---|---|---|
| qwen_image_short | 29 | **0.986** | 13/19 | 1/9 | 0.737 |
| gemini_short | 29 | 0.848 | 4/7 | 1/17 | 0.659 |
| qwen_image_long | 30 | 0.693 | 5/14 | 0/10 | 0.483 |
| gemini_long | 30 | 0.660 | 3/7 | 2/20 | 0.356 |
| ideogram_short | 29 | 0.593 | 2/5 | 2/20 | 0.347 |
| ideogram_long | 30 | — (no h=1 image) | 1/2 | 2/20 | 0.241 |

**8 false rejects (h≥4)** cluster on 4 concepts: Khăn vấn ×2 (0.266/0.319), Áo dài nam ×2 (0.252/0.469), Yếm ideogram ×2 (0.395/0.453), Guốc mộc (0.271), Áo ngũ thân (0.463) — probabilities split toward confusables rather than vanishing.

**12 human=1.0 images still pass the gate**, dominated by Khăn mỏ quạ gemini_long (0.979/0.980!) and Áo giao lĩnh/Áo Nhật Bình qwen_image_long (≈0.99) — the known "right subject, wrong framing/context" group (see §4 and the DSG-VQAScore analysis: close-up/melancholic prompts answered Yes≈0.99 by VQA yes-bias). This is the ceiling of a subject-only gate and the reason named_ref + technical checks were explored next.

**Runtime note:** sequential + re-uploading the same image 3× (once per permutation) is the bottleneck. For future sweeps: downscale to ≤1024 px before base64 (~5–10× smaller payload, vision encoder resolution-capped anyway), parallelize 4–8 threads, or drop `gate_perms` to 1 for large sweeps.

## 12. Files added by these runs

- `output/rubric_gate_gemini_short_qwen.json` — 29-image gemini_short run, **after** thinking fix
- `output/rubric_gate_gemini_short_qwen.thinking.json` — backup of the same run **before** fix (kept for comparison)
- `output/rubric_gate_all177_qwen.json` — full 177-image sweep (referenced in §8)
- `output/hanhlt87/vqa_defined_feature_8imgs.json` — defined-feature test trên 8 ảnh ceiling §4b (script `vqa_defined_feature.py`)
- `output/hanhlt87/vqa_best_crop_gate_8imgs.json` + `mcq_sibling_nqt_nonla.json` — reproduction §4b/§4c: script `diagnose_4b_4c.py` (chạy `join` không gọi API; chạy `mcq` gọi API judge, 4 ảnh chiều xuôi + 5 ảnh chiều ngược, mỗi ảnh gate_perms lần xáo), đã verify tái lập đúng số liệu bảng §4b/§4c
- Scripts: `run_rubric_gate_gemini_short.py`, `run_rubric_gate_all177.py` (incremental write + resume)

## 13. How to run — tái lập toàn bộ pipeline crop/gate/VQAScore (2026-11-23)

Scripts đã đưa từ `/tmp` vào project (sheet传 qua argv, không phụ thuộc CWD/`/tmp`; `/tmp` bị xóa khi reboot). MobileCLIP text-encoder đã copy vào `weights/` (= `weights_dir` trong settings ultralytics) nên không cần `cd` đến chỗ có `mobileclip2_b.ts`.

### Bảng experiment → script → output

| Experiment | Script (`./`) | Output | Ghi chú |
|---|---|---|---|
| Crop YOLOE (mask ưu tiên → person_top60 → full) | `crop_yoloe.py` | `output/hanhlt87/yoloe/crops_<tag>/` + `crops_<tag>_meta.json` | chạy bằng `.venv-geneval`; logic cũ giữ nguyên (kể cả person_top60) để tái lập |
| gate_mc gốc, ảnh full | `gate_variants_hanhlt87.py <sheet> orig` | `output/rubric_gate_orig_<sheet>_qwen.json` | kết quả cũ nằm trong `rubric_gate_all177_qwen.json` |
| gate_mc trên crop | `gate_variants_hanhlt87.py <sheet> crop` | `output/rubric_gate_crop_<sheet>_qwen.json` | |
| gate_mc + ảnh ref (named_ref-style, MC verbatim) | `gate_variants_hanhlt87.py <sheet> named_ref` | `output/rubric_gate_namedref_<sheet>_qwen.json` | |
| VQAScore named_ref + featured_ref (crop gen + ref full) | `vqa_crop_ref.py` (+ thư viện `vqa_ref_prompts.py`) | `output/hanhlt87/crop_vqa_<tag>.csv` | N_AVG=3, logprobs P(Yes) |
| **Multi-candidate** — crop mọi detection conf≥0.2 | `crop_yoloe_candidates.py <sheet>` | `output/hanhlt87/yoloe/crops_<sheet>_cand/` + `_cand_meta.json` | `.venv-geneval`; person = full box (không top60), class ưu tiên theo mask |
| Multi-candidate — VQAScore theo candidate (max) | `vqa_candidates.py <sheet>` | `output/hanhlt87/cand_vqa_<sheet>.csv` | `.venv`; `map_concurrent` 8 luồng, resume-safe |
| Multi-candidate — gate theo candidate (max) | `gate_candidates.py <sheet>` | `output/rubric_gate_candmax_<sheet>_qwen.json` | `.venv`; `map_concurrent` 8 luồng, resume-safe |

Tag = tên các sheet ghép (`gemini_long`) hoặc `5sheets` khi đủ 5 sheet (khớp tên output cũ).

### Lệnh chạy

```bash
cd /workspace/genai/anhnn99/evaluation_image

# 1) Crop YOLOE (env .venv-geneval, GPU mặc định cuda:1, đổi qua YOLOE_DEVICE)
.venv-geneval/bin/python crop_yoloe.py gemini_long
.venv-geneval/bin/python crop_yoloe.py gemini_short ideogram_long ideogram_short qwen_image_long qwen_image_short   # → tag 5sheets

# 2-4) Gate 3 biến thể (env .venv)
.venv/bin/python gate_variants_hanhlt87.py gemini_long orig
.venv/bin/python gate_variants_hanhlt87.py gemini_long crop
.venv/bin/python gate_variants_hanhlt87.py gemini_long named_ref
.venv/bin/python gate_variants_hanhlt87.py gemini_long            # không传 biến thể = chạy cả 3

# 5) VQAScore crop+ref (env .venv; cần .env giống các vòng trước)
.venv/bin/python vqa_crop_ref.py gemini_long

# 6) Multi-candidate (mới, 2026-11-23 — kết quả §2d): mỗi sheet chạy 3 lệnh
.venv-geneval/bin/python crop_yoloe_candidates.py gemini_long
.venv/bin/python vqa_candidates.py gemini_long
.venv/bin/python gate_candidates.py gemini_long
```

Sheet hợp lệ: `gemini_long`, `gemini_short`, `ideogram_long`, `ideogram_short`, `qwen_image_long`, `qwen_image_short`.

### Thứ tự phụ thuộc

```
crop_yoloe.py  ──►  crops_<tag>/ + meta
    ├──►  gate_variants_hanhlt87.py <sheet> crop      (cần crop)
    └──►  vqa_crop_ref.py <sheet-cần-crop>            (cần crop)
gate_variants_hanhlt87.py <sheet> orig | named_ref    (chỉ cần ảnh gốc trong hanhlt87-evaluation/)

crop_yoloe_candidates.py <sheet> ──► crops_<sheet>_cand/ + meta
    ├──►  vqa_candidates.py <sheet>                  (cần candidate crops)
    └──►  gate_candidates.py <sheet>                 (cần candidate crops)
```

### Quy ước chung

- **Resume-safe**: mọi script đọc output hiện có, chỉ chạy id còn thiếu; interrupt giữa chừng an toàn.
- **Human score**: lấy từ `output/hanhlt87/pairs/*.json` (trung bình các variant prompt); crop script ghi human vào meta, các script sau đọc từ meta/pairs.
- **AUC tính sau** bằng script phân tích (pos = human 1.0, rank-sum; như §2b/2c).
- **Model judge**: Qwen3.8-Flash-Next `http://qwen3-8-flash-next-v1.cyberspace.vn/v1`, thinking disabled; ảnh >12MB re-encode JPEG q88 (vLLM cap 16MB data-URL).
- YOLOE weights chỉ từ `/workspace/genai/Caption_new_testing/caption_text_to_image_pipeline/models` (yoloe-26l-seg.pt).

### Đã kiểm chứng khi dời script

- `crop_yoloe.py gemini_long` chạy lại → 30 crops, meta khớp hoàn toàn lần cũ (deterministic).
- `vqa_crop_ref` test 1 job `gemini_long/ao_dai_01` qua API: named 0.096 / featured 0.047 (kết quả cũ 0.074/0.042 — sai khác nhỏ do endpoint không hoàn toàn deterministic ở temperature=0).
- Script mới dùng đúng prompt/khối lệnh như các vòng đã chạy (BLOCKS_NAMED/BLOCKS_FEATURED, `gate_mc`, SLOT giữ nguyên verbatim) nên kết quả so sánh được với leaderboard đã ghi ở §2b/§2c.

### Các script /tmp gốc (sau này xoá cũng được)

`crop_147.py`, `crop_gl.py` → `crop_yoloe.py`; `gate_rest_147.py`, `gate_rest_gl.py`, `gate_namedref_all.py`, `gate_namedref_gl.py` → `gate_variants_hanhlt87.py`; `vqa_crop_147.py`, `vqa_gl.py` (+ helpers trong `moqua_def_test.py`) → `vqa_crop_ref.py` + `vqa_ref_prompts.py`.

---

# Full rubric_judge pipeline với cổng vqaF + bảng xếp hạng tổng (2026-11-27)

## 14. Xếp hạng mọi phương pháp (AUC, pos = human 1.0) — 177 ảnh / 5 sheets

| Phương pháp | AUC 177 | AUC 5 sheets (147) |
|---|---|---|
| **vqaF** (VQAScore featured-ref, candmax) | **0.906** | **0.919** |
| gate MCQ (`gate_candmax`) | 0.808 | 0.833 |
| gate_checks v1 + câu hỏi v2 (3 concept sửa) | 0.822 | 0.832 |
| gate_checks v1 (câu cũ) | 0.750 | 0.792 |
| blind2step directed (MCQ định hướng) | 0.716 | 0.782 |
| blind2step match (blind 2 bước) | 0.657 | 0.697 |

Ghi chú: dòng "gecko" trong một số bảng phân tích nhanh trước đó thực chất là `gate_candmax`; gecko-bin không nằm trong bộ so sánh này.

## 15. rubric_judge FULL pipeline với p_gate := vqaF (2026-11-27)

**Thiết kế** (`rubric_vqaf_full.py`): thay cổng gate_mc bằng điểm **vqaF** (featured_ref, crop tốt nhất theo vqaF — bảng ánh xạ `best_crop_by_vqaF.json`); toàn bộ các bước còn lại của `Judge.score` giữ nguyên (features 3a → extract_prompt_checks 3b/4 → any_wrong → technical 5 → ghép điểm). Prompt-checks phase-A dedupe theo (cid, prompt) → chỉ 59 prompt duy nhất, cache đĩa `rubric_vqaf_full_promptcache.json`. Mỗi ảnh encode base64 1 lần cho ~34 câu hỏi; pool 2 cấp OUTER×INNER = 8×6. ~6.000 calls, ~4 phút cho 177 ảnh.

**Bug bắt được khi smoke-test:** run đầu gom câu hỏi theo nhóm (feat/3b/4/5) nhưng đánh index局部 trong khi đọc mảng toàn cục → nhóm sau đọc nhầm câu nhóm trước (d5 = 1.0 giả). Sửa bằng index phẳng toàn cục + cắt nhóm sau khi trả kết quả.

### 15a. AUC & F1 (cảnh báo ảnh tệ = score < T, bad = human 1.0)

| Điểm | AUC 177 | AUC 5sh | F1 tốt nhất 5sh |
|---|---|---|---|
| vqaF (chỉ cổng) | 0.906 | **0.919** | 0.793 @T=0.40 (P .821 R .767) |
| expected (full) | 0.853 | 0.885 | 0.716 @1.45 |
| hard (điểm 1–5) | 0.816 | 0.856 | 0.762 @≤1 (P .727 R .800) |

**Kết luận AUC:** mọi bước sau cổng *giảm* chất lượng tách h=1. d3b trung bình 0.667 (122/177 ảnh ≥0.5) — prompt long liệt kê 15–20 thuộc tính mà crop chỉ có người → trừ gần máy móc; d5 trung bình 0.512 (yes-bias câu technical). Hai mức trừ này là nhiễu đồng phục, không tín hiệu tệ.

### 15b. Correlation & pairwise accuracy với người (đảo thứ hạng!)

| Phương pháp | Pearson 5sh | Spearman 5sh | Kendall 5sh | PairwiseAcc 5sh | PairwiseAcc 177 |
|---|---|---|---|---|---|
| vqaF (chỉ cổng) | **0.737** | 0.627 | 0.438 | 0.744 | 0.725 |
| **expected (full pipeline)** | 0.691 | **0.706** | 0.523 | **0.792** | 0.770 |
| hard (1–5) | 0.648 | 0.667 | **0.564** | 0.763 | 0.737 |
| gate MCQ | 0.544 | 0.467 | 0.320 | 0.679 | 0.662 |
| blind_directed | 0.430 | 0.373 | 0.256 | 0.643 | 0.619 |
| blind_match | 0.250 | 0.224 | 0.146 | 0.582 | 0.560 |

Pairwise acc = đồng thuận thứ tự trên các cặp người chấm khác điểm (13.907 cặp ở 177; 9.607 ở 5sh; tie metric tính 0.5).

**Phát hiện chính:** hai người thắng ở hai mục tiêu khác nhau —
- **vqaF** thắng Pearson + AUC → giỏi nhất ở *điểm liên tục tuyệt đối* và *cảnh báo h=1*.
- **expected** thắng toàn bộ metric thứ bậc (Spearman/Kendall/pairwise +4.8 điểm) → các mức trừ tuy nhiễu nhưng *nén outlier*, làm thứ tự tổng thể khớp người hơn, đổi lại méo biên h=1.
- hard có Kendall cao nhất (0.564) — thang gián đoạn giống người chấm.

**Khuyến nghị sử dụng:** cảnh báo ảnh tệ → `vqaF` trần (hoặc cascade vqaF@0.40 → gate MCQ@0.80 rescue, F1 0.800 P 0.880, xem §15c); ranking/best-of-N → `expected` full pipeline; báo cáo dễ đọc đối chiếu human 1–5 → `hard`.

### 15c. Cascade 2 tầng — đã thử gate_checks v2 làm tier-2, KHÔNG đáng

Cascade rescue (vqaF@0.40 cảnh báo, tier-2 điểm cao thì gỡ cảnh báo), 5 sheets:

| Tầng 2 | F1 tốt nhất | P | R |
|---|---|---|---|
| *(không — vqaF một mình)* | 0.793 | 0.821 | 0.767 |
| **gate MCQ @0.80** | **0.800** | 0.880 | 0.733 |
| gate_checks v2 @0.99 | 0.786 | 0.846 | 0.733 |
| gate_checks v1 | 0.741 | 0.833 | 0.667 |

gate_checks v2 làm tier-2 *thua cả baseline*: yes/no dễ trả lời yes → giải cứu 7 ảnh trong đó 4 ảnh h=1 bị vqaF bắt đúng rồi thả ra (att_04 gs/qis, khan_mo_qua_02 qil, ngu_than_02 qis). Chỉ MCQ ép chọn sibling mới đủ khắt khe cho vai trò rescue. (Câu hỏi v2 vẫn tốt cho standalone ranking — xem §14.)

### 15c-bis. Bản sửa expected "chốt 1.0 khi rớt cổng" (2026-11-27)

Công thức gốc `expected = p_gate × passed + (1−p_gate) × 1` là cổng MỀM — ảnh rớt cổng vqaF=0.30 vẫn được ~1.4–2.2 điểm. Đã sửa theo luật hard: **p_gate < 0.5 → expected = 1.0 cứng** (`rubric_vqaf_full.py`; bản cũ giữ trong field `expected_soft` của JSON). So sánh 3 metric correlation trên cả hai bộ (lech tối đa ±0.008, dưới noise ±0.007 của endpoint):

| Biến thể | Pearson 5sh | Spearman 5sh | Pairwise 5sh | AUC 5sh |
|---|---|---|---|---|
| expected CŨ (trộn mềm) | 0.691 | 0.706 | 0.792 | 0.885 |
| **expected MỚI (chốt 1.0)** | 0.699 | 0.699 | 0.786 | 0.866 |

Ghi chú: bản chốt 1.0 ghim 33 ảnh (5sh) về đúng đáy — 24 ảnh h=1 đúng, nhưng 9 ảnh h>1 do vqaF false-reject (yem_01 h=5.0 vqaF 0.35… ) cũng bị kéo xuống 1.0, tạo ties lớn ở đáy → AUC giảm 0.02 nhưng Pearson tăng nhẹ. Spearman/pairwise gần như không đổi. Kết luận §15b không thay đổi. Giữ bản mới làm chuẩn (semantic đúng luật chấm, đồng bộ với hard).

### 15d. Phân bố hard trên 177 ảnh

1★×38, 2★×41, 3★×39, 4★×44, 5★×15 — tản đều, không chết dồn một hạng (sàn 2 điểm sau cổng + d3b/d5 bias giữ 5 điểm hiếm).

## 16. Files thêm bởi vòng này

- `rubric_vqaf_full.py` — script full pipeline (phase-A dedupe, pool 2 cấp, resume theo id)
- `output/hanhlt87/rubric_vqaf_full.json` — 177 ảnh × {p_gate_vqaf, p_features, d3b, d4, d5, expected (chốt 1.0 khi rớt cổng), expected_soft (bản trộn mềm cũ), hard, human}
- `output/hanhlt87/rubric_vqaf_full_promptcache.json` — cache extract_prompt_checks (59 prompt duy nhất)
- `output/hanhlt87/best_crop_by_vqaF.json` — ánh xạ 177 ảnh → crop tốt nhất theo vqaF (từ cand_vqa_*.csv)
- `gate_rubric_checks_3concept.py` + `output/hanhlt87/rubric_gatechecks_candmax_qwen_v2.json` — re-run gate_checks sau khi sửa 4 câu hỏi (3 concept), AUC: tứ thân 0.125→0.250, guốc 0.500→0.667, mỏ quạ 0.417→0.583 (phân tích chi tiết trong transcript 2026-11-16; câu hỏi mới giữ nguyên trong rubric_trang_phuc.json)

### 15e. Same-prompt pairwise accuracy — "reward model" view (2026-11-27)

**Định nghĩa:** cùng một prompt, so sánh 2 ảnh sinh từ 2 hãng khác nhau (gemini / qwen_image / ideogram), metric "thắng" nếu đồng ý với người về ảnh nào tốt hơn. Tác vụ preference kiểu reward model — khác với pairwise-mọi-cặp ở §15b (Kendall mở rộng). Cùng cid_NN: nhóm `long` = 3 ảnh từ 3 sheet long (cùng prompt long_vi), nhóm `short` = 3 ảnh từ 3 sheet short; đã verify 136/136 (ảnh, variant) có prompt giống hệt trên mọi hãng.

**Cơ cấu:** 59 nhóm × 3 cặp = 177 cặp tiềm năng − 31 cặp human đồng điểm = **146 cặp chấm được**.

| Metric | #pairs | Acc (tie=0.5) |
|---|---|---|
| vqaF | 146 | 0.705 |
| **expected (full pipeline)** | 146 | **0.764** |
| hard | 146 | 0.705 (42 tie) |
| *chance* | — | *0.500* |

Theo độ dài prompt: **short dễ chấm hơn** — vqaF 0.746 vs 0.671 (long), expected 0.791 vs 0.741. Hợp lý: prompt ngắn ít ràng buộc, prompt dài phát sinh nhiều chi tiết các model bỏ sót khác nhau.

**Kết luận:** cùng prompt thì nội dung đề bị triệt tiêu — khác nhau giữa 2 ảnh chỉ nằm ở độ đúng thuộc tính + lỗi kỹ thuật (đúng vùng d3b/d4/d5/features đo); ở so-sánh-mọi-cặp, khác biệt lớn nhất là đúng/sai concept (vùng của vqaF). ⇒ **vqaF = lọc sai concept; expected = best-of-N / reward ranking cùng prompt.** hard có 42/146 tie (thang 5 mức) — không hợp cho pairwise.

### 15e-bis. Phân lại ảnh theo loại câu hỏi (2026-11-27) — BẢN CHÍNH THỨC

Luật (đúng semantic): câu hỏi về đặc điểm phải có của ĐỐI TƯỢNG (features 3a, subject_attributes 3b) → ảnh CROP; câu về bối cảnh/yếu tố phụ (4) và kỹ thuật (5) → ảnh FULL. Re-run toàn bộ 177 ảnh (`rubric_vqaf_full.py` nâng cấp: mỗi ảnh encode 2 lần — crop + full, ảnh full >12MB nén theo `ask_path`).

| Chỉ số (5 sheets, n=147) | Bản cũ (mọi câu trên crop) | Bản split crop/full |
|---|---|---|
| d4 mean | 0.318 | **0.220** (hỏi đúng bối cảnh → fail giảm) |
| d5 mean | 0.512 | 0.491 |
| expected Pearson | 0.699 | 0.689 |
| expected Spearman | 0.699 | 0.668 |
| expected pairwise-mọi-cặp | 0.786 | 0.769 |
| expected AUC | 0.866 | 0.858 |
| hard Pearson | 0.648 | 0.624 |
| same-prompt pairwise (146 cặp): vqaF / expected / hard | 0.705 / 0.764 / 0.705 | 0.705 / **0.729** / 0.678 |


**Nhận định:** luật split đúng thiết kế (câu hỏi về nền phải thấy nền, câu về đối tượng hỏi sát crop) nhưng mọi metric của expected/hard giảm nhẹ ~0.02–0.04. Giải thích: khi d4 hỏi trên crop, sai-fail đồng đều vô tình tương quan với ảnh kém nổi bật — "nhiễu có lợi"; hỏi đúng chỗ thì phần trừ trùng thông tin vqaF đã nắm (redundancy) nên sức phân biệt cặp giảm. Kết luận: phần thắng trước đây của expected một phần đến từ nhiễu hệ thống, không hẳn chất lượng câu hỏi. **Quyết định: GIỮ BẢN SPLIT làm chính thức** — đúng đắn về semantic, đúng kiểu "gọi hình ảnh đúng ngữ cảnh hỏi", mất ~0.03 nằm trong khoảng chấp nhận để đổi tính minh bạch. `rubric_vqaf_full.json` + `viewer_data.json` đã ghi đè bằng bản split (bản cũ không lưu riêng — tái hiện được bằng cách đặt `full = path` trong `work()`).

### 15f. Per-sheet Pearson / Spearman / PairwiseAcc (2026-11-27)

| Sheet | n | vqaF ρ | exp ρ | hard ρ | vqaF rs | exp rs | hard rs | vqaF PA | exp PA | hard PA |
|---|---|---|---|---|---|---|---|---|---|---|
| gemini_long | 30 | 0.410 | 0.382 | 0.219 | 0.311 | **0.364** | 0.243 | 0.619 | **0.650** | 0.596 |
| gemini_short | 29 | 0.607 | 0.626 | 0.550 | 0.545 | **0.717** | 0.626 | 0.713 | **0.813** | 0.761 |
| qwen_image_long | 30 | **0.715** | 0.622 | 0.568 | **0.728** | 0.623 | 0.580 | **0.801** | 0.749 | 0.724 |
| qwen_image_short | 29 | 0.813 | 0.916 | **0.932** | 0.832 | 0.928 | **0.938** | 0.875 | 0.892 | **0.903** |
| ideogram_long | 30 | 0.496 | 0.456 | 0.417 | 0.236 | **0.397** | 0.347 | 0.589 | **0.656** | 0.629 |
| ideogram_short | 29 | 0.546 | 0.523 | 0.435 | 0.293 | **0.530** | 0.418 | 0.616 | **0.736** | 0.672 |

(ρ = Pearson, rs = Spearman, PA = pairwise-mọi-cặp trong sheet; expected = bản chốt 1.0.)

Nhận xét: expected thắng vqaF về Spearman/PA trên 4/6 sheet (mọi sheet trừ 2 sheet qwen_image); qwen_image_long là sheet duy nhất vqaF thắng cả 3 metric (nhiều ảnh rớt cổng → ties đáy); qwen_image_short là sheet đẹp nhất (mọi metric ~0.9+); 2 sheet ideogram yếu nhất (Spearman 0.24–0.53) — đặc điểm model sinh, không phải lỗi pipeline.

### 15g. Headwear chạy lại với gloss rubric — CHÍNH THỨC (2026-11-16 cập nhật)

**Bối cảnh:** vqaF cho `khan_mo_qua` (kmq) + `non_quai_thao` (nqt) trước đây dùng định nghĩa hardcode tiếng Việt ngoài rubric. Sau thực nghiệm endpoint-variance (4 biến thể văn bản × 2 batch, `rerun_vqaf_all.py`: median |Δ| 0.007/candidate, 4/177 ảnh swing ≥0.2) và 2 lần user chỉnh `gloss_en` trong `rubric_trang_phuc.json`, **chốt: mọi định nghĩa feature chỉ lấy từ rubric** (single source of truth). `vqa_ref_prompts.FEATURES = {cid: c["gloss"]}` cho cả 15 concept; toàn bộ script override ngoài rubric đã dời `experiments/` và đánh dấu DEPRECATED.

**Bản chốt:** `rerun_vqaf_kmq_v4.json` (183 candidates × 24 ảnh headwear, N_AVG=3, featured_ref) → candmax → propagate vào `best_crop_by_vqaF.json` + recompute offline `expected`/`hard` trong `rubric_vqaf_full.json` (p_features/d3b/d4/d5 giữ nguyên, chỉ đổi p_gate) + sync `viewer_data.json` (viewer :8787 đã restart).

**Kết quả propagate (toàn 177 ảnh):**

| Metric | Trước | Sau |
|---|---|---|
| vqaF AUC | 0.919 | **0.928** |
| vqaF Pearson | 0.737 | 0.721 |
| vqaF Spearman | 0.627 | 0.594 |
| expected AUC | 0.858 | 0.889 |
| expected Spearman | 0.668 | 0.654 |

Per-concept (12 ảnh mỗi concept): kmq vqaF AUC **0.833** (expected 0.806); nqt vqaF AUC **0.971** (expected Spearman 0.874).

**Hiệu ứng chính — sửa 4 false-pass của bản cũ:** rubric gloss nqt ("nón lá rộng vành, quai thao vải buộc cằm") đè mạnh các ảnh nqt thực chất là nón lá thường: `gemini_long/nqt_01` 0.84→0.147 (h=1.00), `gemini_short/nqt_01` 0.95→0.216 (h=1.00), `gemini_short/nqt_02` 0.89→0.106 (h=1.00), `ideogram_long/nqt_02` 0.93→0.184 (h=3.67 — thay đổi hard-gate duy nhất có tranh cãi, ảnh đẹp nhưng thiếu quai thao đúng định nghĩa). Ảnh kmq tốt không ảnh hưởng (chỉ `ideogram_short/kmq_02` h=3.67 rớt cổng 0.069 — ảnh quấn khăn turban tròn, không có chóp mỏ quạ; crop c00 duy nhất, mọi biến thể đều 0.07–0.22).

hard-gate flips: 4/24 ảnh; trong đó 3 ảnh h=1.00 (đúng), 1 ảnh h=3.67 (false-reject chấp nhận — ảnh quấn khăn turban không chóp).

**Đánh đổi đã forfeit:** bản hardcode kmq cũ cho AUC 0.917–0.944 nhưng nằm ngoài rubric → bỏ, giữ tính single-source. AUC toàn dataset vẫn tăng (0.919→0.928) chủ yếu nhờ nqt.

### 15h. Same-prompt pairwise dưới dạng WIN RATE (2026-11-16, sau propagate headwear §15g)

146 cặp quyết đoán (177 cặp tiềm năng − 31 human-tie), mỗi cặp = cùng (concept_NN, long/short) qua 2/3 family sinh ảnh. WR = tỉ lệ metric chọn đúng ảnh người chấm cao hơn.

**Bảng W/T/L tổng:**

| Method | W | T | L | Win rate | WR (bỏ tie) |
|---|---|---|---|---|---|
| vqaF | 104 | 0 | 42 | **0.712** | 0.712 |
| expected | 106 | 4 | 36 | **0.726** | **0.746** |
| hard | 84 | 36 | 26 | 0.575 | 0.764 |

- vqaF không bao giờ tie (điểm liên tục) — 0 tie trên 146 cặp.
- hard 36 tie (24.6%) do thang 5 mức nguyên → winrate unkiểu thấp nhất dù WR-bỏ-tie cao nhất → **không dùng hard cho pairwise**, nhất quán §15e.
- expected thắng vqaF +1.4 điểm winrate; sau khi loại 4 tie (gồm `is/kmq_02` vs `qs/kmq_02` — cả hai rớt cổng expected=1.0) thì hơn +3.4 điểm.

**Theo độ dài prompt:**

| Side | n | vqaF WR | expected WR | hard WR |
|---|---|---|---|---|
| short | 67 | **0.761** | 0.731 | 0.657 |
| long | 79 | 0.671 | **0.722** | 0.506 |

Ngược hoàn toàn so với dự đoán "short dễ chấm": vqaF thắng lớn ở short, expected thắng ở long. Prompt dài làm hai ảnh cùng rớt/fail khác vị trí → vqaF nhiễu hơn; expected tổng hợp được nhiều tín hiệu hơn khi cổng không quyết.

**Arena theo family** (Human WR = tỉ lệ thắng thật của family trong mọi trận có nó tham gia; cột metric = tỉ lệ metric *đồng ý với người* trong các trận đó):

| Family | Matches | Human WR | vqaF agree | expected agree |
|---|---|---|---|---|
| ideogram | 102 | 0.725 | 0.578 | 0.529 |
| gemini | 93 | 0.613 | 0.398 | 0.473 |
| qwen_image | 97 | 0.155 | 0.082 | 0.082 |

qwen_image thua 87/97 trận theo người — model sinh yếu nhất với bộ prompt văn hóa này; metric nhìn thấy đúng xu hướng (WR metric thấp tương ứng). Arena metric-h đồng ý: vqaF 0.398/0.578/0.082, expected 0.473/0.529/0.082 — metric chấm family đúng chiều người nhưng biên độ thấp hơn (an toàn khi chọn ảnh best-of-N trong 1 family, không dùng để rank các family với nhau).

### 15i. Bỏ câu identity trong 3b — phase A_instruction v2 (2026-11-16)

**Thay đổi:** `extract_prompt_checks` thêm 2 luật: (1) cấm câu hỏi identity ("Is the main subject a Vietnamese woman?", "Is the main subject wearing an 'áo bà ba'?") — vai trò đó đã do cổng vqaF đảm nhận; (2) cấm dùng "the main subject" như danh từ được mô tả, phải gọi tên vật/người ("Is the man's 'áo ngũ thân' dark ocean blue?"). Giữ nguyên câu số lượng ("Are there three women in the image?").

**Chất lượng câu:** 197/681 câu 3b cũ (29%) là identity-ish → bản mới 0 câu "main subject" trong cả 59 prompt (cả 3b lẫn 4). Ao_ngu_than: 28→16 câu, ao_ba_ba 19→15, và các câu còn lại đúng chất thuộc tính hơn.

**Kết quả rerun toàn 177 ảnh** (`rubric_vqaf_full.json`, backup `rubric_vqaf_full.backup_3b_identity.json`):

| Metric | Trước | Sau |
|---|---|---|
| d3b mean | 0.645 | **0.472** |
| d3b ≥ 0.5 | 119/177 | **77/177** |
| d4 mean | 0.219 | 0.190 |
| vqaF AUC (không đổi — cổng không đụng) | 0.928 | 0.928 |
| expected AUC | 0.889 | 0.885 |
| expected Pearson | 0.694 | **0.707** |
| expected Spearman | 0.654 | **0.675** |
| same-prompt winrate: vqaF / expected / hard | 0.712 / 0.726 / 0.575 | 0.712 / 0.685 / 0.555 |

**Nhận định:** đúng như chẩn đoán §15e-bis — d3b trước đây bị bơm phồng bởi câu hỏi identity trùng thông tin cổng (image sai concept → fail identity → d3b=1). Bỏ identity: d3b mean −0.17, số ảnh d3b chốt giảm 42 ảnh (67%→44%). expected Spearman/Pearson tăng nhẹ (+0.02), AUC đi ngang, nhưng cùng-prompt winrate expected giảm 0.726→0.685: một phần "thắng" trước đây đến từ hiệu ứng double-counting cổng trong 3b — khi cả hai ảnh cùng prompt, fail identity khác nhau giúp expected phân biệt theo đúng chiều vqaF vốn đã bắt. Bỏ đi thì 3b thực sự đo phần thông tin mới (winrate gap expected vs vqaF thu hẹp về ~−0.03 — phần thắng double-counting của bản cũ biến mất).

**Chốt:** giữ bản mới (semantic đúng, không double-count). Vai trò metric không đổi: vqaF lọc sai concept, expected rank cùng prompt — khoảng cách expected-vqaF trên winrate thu hẹp còn ~−0.03 thì chú ý expected đang đo thông tin thêm ít hơn, cần xem lại câu 3b còn lại về chất lượng hơn số lượng.

### 15j. Sinh câu 3b/4 từ prompt tiếng ANH thay vì tiếng Việt (2026-11-16)

**Thay đổi:** `variant_of()` lấy `long/short_english_prompt` (trước: Vietnamese); instruction phase A đổi "Split the English image prompt". Lý do: câu hỏi từ prompt Việt phải vượt thêm 1 bước dịch → tên trang phục/chi tiết bị paraphrase ("ba người phụ nữ" → "three women" ổn, nhưng "mỏ quạ nhọn như mỏ chim" → nhiều biến thể); từ prompt Anh thì câu hỏi giữ nguyên văn cụm gốc ("thickly woven", "protrude forward", "neatly tied at the back").

Số câu/prompt gần như không đổi: 3b 9.2→9.5, nhóm 4 4.6→5.5.

**Kết quả (177 ảnh, cổng vqaF không đổi):**

| Metric | prompt Việt | prompt Anh |
|---|---|---|
| d3b mean | 0.472 | 0.443 |
| d3b ≥ 0.5 | 77 | 77 |
| d4 mean | 0.190 | 0.209 |
| expected Pearson | **0.707** | 0.675 |
| expected Spearman | **0.675** | 0.647 |
| expected AUC | 0.885 | 0.878 |
| winrate: vqaF / expected | 0.712 / 0.685 | 0.712 / **0.692** |
| expected WR — cả 2 qua cổng (n=90) | 0.611 | **0.622** |
| expected WR — 1 ảnh rớt cổng (n=56) | 0.804 | 0.804 |

**Nhận định:** correlation toàn-cục giảm nhẹ (−0.03 Pearson/Spearman) nhưng winrate cùng-prompt tăng nhẹ — đặc biệt đúng nhóm khó nhất (cả 2 qua cổng 0.611→0.622): câu hỏi sát nguyên văn giúp phân biệt 2 ảnh cùng prompt hơn (đúng mục tiêu reward-model). Trade-off: prompt Anh vốn là bản dịch của prompt Việt nên chi tiết có thể lệch so với ý gốc đã dùng khi sinh ảnh; nếu model sinh ảnh nhận prompt Việt thì câu hỏi từ prompt Việt khớp điều kiện sinh ảnh hơn — nhưng các model (gemini/qwen/ideogram) đều nhận prompt tiếng Anh làm input gốc (prompt Việt là bản dịch phục vụ review), nên nguồn Anh là đúng chiều thông tin.

**Chốt:** giữ prompt Anh (đúng chiều nguồn, câu hỏi nguyên văn). Backups: `rubric_vqaf_full.backup_viprompt.json` + `promptcache.backup_viprompt.json`.

### 15k. Hai ảnh tham chiếu cho vqaF — KHÔNG adopt, đóng hồ sơ (2026-11-16)

Ba vòng chạy, cùng ảnh ref2 (500×411 đen-trắng cận cảnh — tên file `_02.jpg` khi chạy, nay là `_06.jpg`; `_02.jpeg` hiện tại là ảnh KHÁC):

1. **Nhãn sai "Image 2"** (evaluate target lẽ ra là Image 3 vì stream có 2 ref): kmq AUC 0.806 — vô hiệu.
2. **Sửa nhãn, chạy đủ 183 candidates + candmax** (protocol thật): kmq 0.833 = baseline 1-ref (0.833), nqt 0.943 < 0.971, thêm 1 false-pass (`gs/non_quai_thao_02` 0.106→0.589), thiên lệch tăng điểm hệ thống (46 ảnh lên / 17 xuống).
3. **Sweep ref2** (chỉ chấm crop tốt nhất theo 1-ref, 96 jobs): kmq `_06` AUC 0.917 — con số này là artifact: crop được chọn bằng điểm 1-ref rồi chấm bằng 2-ref là hybrid không tồn tại khi deploy; khi deploy thật phải chọn lại crop bằng 2-ref → về đúng candmax ≈0.833.

**Kết luận:** dưới protocol deploy thật (candmax toàn bộ), ref2 thêm không cải thiện gateway — bằng đúng baseline hoặc tệ hơn (nqt). 0.917 của sweep rút lại, không dùng làm bằng chứng. Insight còn lại: ảnh phụ xấu/tốt kéo điểm theo chiều (ảnh B&W đẹp kéo vùng tốt lên, `_05` tệ làm AUC tụt) — nhưng jointly với protocol, không phải hiệu ứng cố định. Hướng tiềm năng đã ghi: 2-ref hợp vai trò reward/coverage hơn là gate.

### 15l. Biến thiên pass-to-pass của endpoint: 30 ảnh × 5 reps (2026-11-16)

**Câu hỏi:** cùng một ảnh, cùng câu hỏi, cùng tham số — điểm vqaF/expected thay đổi bao nhiêu giữa các lần chạy pipeline? Xác lập sai số đo để biết ngưỡng khác biệt nào giữa hai cấu hình là có ý nghĩa.

**Tại sao không dựng vLLM batch-invariant:** pod không có `vllm` trong env (mạng nội bộ không pypi.org), 2 GPU A100 bận 87%/98%, và không có weights Qwen3.8-Flash-Next ở local (models/ chỉ có yoloe/sam3/paddleocr) → không thể dựng instance riêng `VLLM_BATCH_INVARIANT=1`. Do đó đo trực tiếp trên endpoint thật http://qwen3-8-flash-next-v1.cyberspace.vn/v1.

**Thiết kế:**

1. **Chọn 30 ảnh = 15 nhóm same-prompt × 2 family.** Nhóm = (concept, số thứ tự ảnh, độ dài prompt); lấy 2 family đầu theo thứ tự alphabetical (gemini + ideogram) trong nhóm có ≥2 family. Chọn trước 6 nhóm headwear đang quan tâm (kmq/nqt long+short — 4 nhóm; bổ sung ao_ba_ba/ao_dai cho đủ 15), phần còn lại shuffle seed 42. Kết quả: 4 concepts (ao_ba_ba 4, ao_dai 3, kmq 4, nqt 4 nhóm), 5/30 ảnh human=1.0 (đúng tỷ lệ ~pos của tập 177).
2. **5 reps TUẦN TỰ — mỗi rep là một pass pipeline hoàn chỉnh độc lập** (như deploy, không cố gắng cô lập từng bit nhiễu): với mỗi ảnh, (a) chấm lại vqaF featured_ref từ đầu: encode JPEG ref + crop, gọi P(Yes) qua top_logprobs 3 lần (N_AVG=3) lấy trung bình → p_gate; (b) chạy rubric phần sau: câu 3a trên crop, câu 3b/4/5 trên ảnh full, mỗi câu lấy P(chữ cái) từ top_logprobs token đầu (max_tokens=1, temperature=0) → d3b/d4/d5; (c) ghép expected/hard theo công thức Judge.score.
3. **Câu hỏi phase A (3b/4) ĐÓNG BĂNG từ cache** của run chính — cường độ sinh câu hỏi không nằm trong tầm đo (mục đích là sai số chấm, không phải sinh câu hỏi).
4. Tham số gọi y hệt production: temperature=0, seed=42, thinking disabled, top_logprobs=20, max_tokens=1. Song song trong mỗi rep (8 ảnh × 6 câu) nhưng các rep không chồng nhau. Endpoint này với temperature=0 vẫn không deterministic (continuous batching trên server GPU) — chính là nguồn nhiễu cần đo.
5. Đo tại 3 tầng: per-câu (trạng thái yes/no qua 0.5), per-ảnh (std vqaF, std expected, gate flip qua 0.5), per-rep (AUC + same-prompt winrate của từng rep). AUC theo quy ước chung: pos = human 1.0, neg = human > 1.0, tie 0.5. Winrate trên các nhóm có nhãn chênh (bỏ nhóm 2 ảnh cùng nhãn) → n=13–14 cặp/rep.

Script: `experiments/variance_30x5.py` (stub import dsg_pipeline vì bản đầy đủ nằm experiments/dsg_tifa phụ thuộc DSG-main chưa giải nén). Output: `output/hanhlt87/variance_30x5.json` (reps thô + per_rep AUC/winrate). 5 reps × ~60s.

**Kết quả:**

| Số đo | Giá trị |
|---|---|
| std vqaF mỗi ảnh (median 30 ảnh) | ±0.008 |
| std expected mỗi ảnh (median) | ±0.032 |
| gate flip (vqaF cắt ngưỡng 0.5 giữa 5 reps) | **1/30** — `gemini_long/non_quai_thao_02` (0.566±0.061) |
| câu 3b/4 đổi trạng thái qua 0.5 | 6/446 (1.3%) |
| absΔExpected giữa 2 rep, n=300 cặp ảnh×rep | median 0.039, mean 0.090, p90 0.212, max 1.48 |
| cặp absΔ > 0.3 | 17/300 = 5.7% |
| AUC expected từng rep | 0.816–0.840 (spread 0.024) |
| AUC vqaF thuần | 0.864–0.872 (spread 0.008) |
| winrate từng rep | 0.692–0.769 (spread 0.077) |

**Nhận định:**
- §15g "median |Δ| 0.007/lượt chạy lại" xác nhận ở tầng vqaF (±0.008) và câu hỏi rubric (98.7% giữ trạng thái).
- Phân bố nhiễu "median ổn, đuôi dài": 94.3% ảnh×rep-cặp lệch ≤0.3, nhưng 4–5 ảnh biên dao động ±0.3 đến ±1.5. Nói cách khác: nhiễu KHÔNG phải Gaussian cộng đều — nó hội tụ về số ít ảnh có vqaF nằm ngang cổng.
- Nguyên nhân: `nqt_02` (gl) vqaF 0.566±0.061 quanh đúng ngưỡng 0.5 — rep nào rơi dưới 0.5 thì expected chốt 1.0, rep nào qua thì trộn rubric (~2.0–2.5). N_AVG=3 dập nhiễu small-scale (±0.008) nhưng không xử lý được phân phối p(Yes) nằm ngay ngưỡng.
- Hệ quả với các con số đã báo cáo: khác biệt AUC < ~0.025 hoặc winrate < ~0.08 giữa hai cấu hình (trên tập cỡ này) nằm trong sai số đo — vô hiệu hoá các delta nhỏ như §15j (0.685→0.692; 0.611→0.622).

**Khuyến nghị phương pháp:** (1) các so sánh cấu hình nên chấm ≥3 reps lấy median; (2) hoặc tăng N_AVG riêng cho ảnh biên (0.4<vqaF<0.7); (3) báo cáo kèm khoảng dao động run-to-run thay vì số đơn lẻ.

### 15m. Ablation thành phần vqaF: gloss/tên, ảnh ref, và tên trung tính (2026-11-16)

**Câu hỏi:** điểm featured_ref của vqaF lấy sức mạnh từ đâu — (a) tên + gloss dẫn đường model, (b) ảnh tham chiếu, hay (c) features văn bản (gloss_en từ rubric)? Nếu tên/gloss là phần chính thì lo ngại "model đọc khai báo trong prompt rồi trả lời Yes" là có cơ sở; nếu ảnh ref là phần chính thì vqaF thực sự đang so sánh thị giác.

**Thiết kế:** FULL 177 ảnh × 587 candidates, protocol candmax như production. 4 cấu hình, tham số gọi giữ nguyên (N_AVG=3, temperature=0, seed=42, top_logprobs 20). Danh từ trung tính điều chỉnh theo loại: garment/hat/headwear/footwear.

| Biến thể | Ảnh ref | Tên+gloss | Features (gloss_en) |
|---|---|---|---|
| full (bản chính thức) | ✅ | ✅ | ✅ |
| nogloss | ✅ | ❌ ("a type of Vietnamese {noun}") | ✅ |
| noref | ❌ | ❌ | ✅ (chỉ văn bản) |
| neutral | ❌ | ❌ | ❌ ("Is a Vietnamese traditional {noun} clearly present?") |

Vòng đầu chạy 24 ảnh headwear bị lỗi resume-key ((id,variant) thay vì (path,variant) → mỗi ảnh mất số đông candidates); phát hiện khi audit số row (1284 ≠ 1761), đã backup `vqaF_ablation.badkey_backup.json`, sửa key và chạy lại toàn bộ 1761 jobs. Số liệu dưới đây từ vòng chạy đúng (audit: 0/177 ảnh lệch số candidate).

Script: `experiments/vqaF_ablation.py`, output `output/hanhlt87/vqaF_ablation.json`.

**Kết quả (AUC toàn 177, pos = human 1.0):**

| Biến thể | AUC | Pearson | Spearman |
|---|---|---|---|
| full (ref + gloss + features) | **0.928** | +0.721 | +0.594 |
| nogloss (bỏ tên/gloss) | 0.908 | +0.707 | +0.597 |
| noref (bỏ ref, chỉ features) | 0.842 | +0.594 | +0.441 |
| neutral (không gì cả) | 0.438 | −0.055 | −0.005 |

Per-concept AUC (chỉ concept có cả pos & neg):

| Concept | full | nogloss | noref | neutral |
|---|---|---|---|---|
| ao_ba_ba | 1.000 | 1.000 | 1.000 | 0.111 |
| ao_giao_linh | 0.926 | 0.778 | 1.000 | 0.148 |
| ao_ngu_than | 1.000 | 1.000 | 1.000 | 0.000 |
| ao_nhat_binh | 0.926 | 0.926 | 0.852 | 0.185 |
| ao_tu_than | 0.844 | 0.906 | 0.812 | 0.031 |
| guoc_moc | 0.833 | 0.778 | 0.500 | 0.000 |
| khan_mo_qua | 0.833 | 0.833 | 0.639 | 0.667 |
| non_quai_thao | 0.971 | 0.971 | 0.971 | 0.000 |

**Đọc kết quả:**

- **Tên/gloss gần như không mang thông tin riêng:** bỏ hẳn tên (nogloss) AUC chỉ tụt 0.928→0.908 (−0.02, trong sai số run-to-run ±0.024 §15l). Pearson/Spearman đi ngang. → Lo ngại "model chỉ gật đầu theo tên được khai báo" KHÔNG có cơ sở: prompt không còn chữ "khăn mỏ quạ"/"nón quai thao" thì điểm vẫn phân biệt tốt.
- **Ảnh ref là thành phần chính:** noref tụt 0.086 AUC toàn cục (0.928→0.842), nặng ở guoc_moc (0.833→0.500), kmq (→0.639), ao_nhat_binh (→0.852). Đây là phần "mắt" của vqaF.
- **Features văn bản là phần còn lại:** giữ được 0.842 khi không còn ref — riêng nqt/giao_linh/ao_ba_ba features đã đủ (bằng full). Concept đặc trưng mạnh (nónlá, bà ba) gloss mô tả đủ nhận diện; concept dễ nhầm (guoc_moc, kmq) cần ví dụ ảnh.
- **Neutral phá sản hoàn toàn** — AUC 0.438 xấp xỉ tung đồng xu, Pearson ∼0: câu "có {loại trang phục} truyền thống nào trong ảnh không?" nhận Yes gần như mọi ảnh (mọi concept neg mean 0.63–0.99). Không ref/features, model không tự phân tích nổi → vqaF KHÔNG đọc-khai-báo-rồi-Yes; nó cần ngữ cảnh thị giác mới chấm được.
- Đổi biến thể làm chọn crop khác nhau ở ~nửa ảnh (khảo sát vòng headwear: nogloss 15/24, noref/neutral 12/24 giữ nguyên candidate) — điểm gắn chặt cấu hình prompt, không chỉ nội dung ảnh.

**Kết luận:** thứ bậc đóng góp: ảnh ref > features văn bản > tên/gloss (gần bằng 0). Không đổi pipeline — giữ nguyên vqaF featured_ref. Lo ngại bias khai báo bị bác bỏ theo cả hai chiều: bỏ tên vẫn chấm tốt, bỏ ref+features thì tê liệt.

## 17. Crop hai tầng theo DESIGN_crop_two_tier.md — toàn bộ 4 bước (2026-11-16)

**Vấn đề:** quy tắc chọn crop hiện tại (A) lấy candidate có vqaF cao nhất — dùng điểm giám khảo để chọn crop rồi lại chấm crop đó: circular. Thiết kế hai tầng chọn crop KHÔNG nhìn điểm: prompt → LLM tách host → YOLOE([host, DEFINE]) → 4 đường dự phòng.

### 17a. Thí nghiệm offline 4.1 — A/B/C trên 587 candidate đã chấm (không gọi API)

Setup: 177 ảnh, điểm featured_ref sẵn có trong `cand_vqa_*.csv`. A = max vqaF; B = prominence (area_frac × conf, tie → gần tâm); C = max conf. AUC pos = human 1 (n=36).

| Quy tắc | AUC | CI 95% (bootstrap chủ thể 5000×) | Lọt | Loại nhầm |
|---|---|---|---|---|
| A max vqaF | 0.906 | [0.847, 0.954] | 9 | 5 |
| B prominence | 0.910 | [0.847, 0.960] | 8 | 6 |
| C max conf | 0.903 | [0.841, 0.954] | 9 | 7 |

Ghép cặp: A−B ∈ [−0.028, +0.016], A−C ∈ [−0.020, +0.022] — không quy tắc nào thắng rõ ⇒ làm tiếp luồng hai tầng. B chọn cùng crop với A ở 112/177. Nhóm ≥2 người: B 0.969 / 0 lọt vs A 0.950 / 1 lọt. Script: `crop_rules_offline.py`.

### 17b. Bước 1 — extract_host (`extract_host.py` → `output/hanhlt87/host_cache.json`)

354 prompt tiếng Anh × 1 lần gọi Qwen3.8-Flash-Next (enable_thinking: False, temperature 0), JSON {host, count, item_on_host}; 0 lỗi parse. Phân bố host: woman 231, man 48, couple 30, farmers 12, women 9, vài host lạ (guốc mộc — tiếng Việt; women and children — 3 từ) → hàm `sanitize_host` hạ về "person" khi không ASCII / >2 từ. Bug lúc viết: `{...}` trong INSTR không escape làm `.format()` KeyError — escape `{{}}`.

### 17c. Bước 3/4 — crop_two_tier.py, 6 sheets

Setup: YOLOE-26l-seg text-prompt vocab = [host, DEFINE[cid]] (DEFINE = defined_mask từ `/tmp/yoloe_crop_define.py`), CONF_MIN 0.2, τ_item 0.2 (bản đầu; 0.4 từ §17g nay là mặc định), IoA ≥ 0.5, prominence = area_frac × conf (tie → gần tâm hơn), pad người 0.35/0.45 & guốc 0.25/0.25, min 100 px. Đường: 1 vật-trên-H\* (conf cao nhất) → 2 vật nổi bật nhất ≥ τ_item → 3 crop H\* → 4 nguyên ảnh. Meta ghi dần `crops_<sheet>_2tier_meta.json`, `crop_source` 1–4 bắt buộc. GPU: cuda:1 cho 4 sheet đầu (2 tiến trình chồng nhau do quên diệt tiến trình cũ — phải pkill rồi chạy lại), cuda:7 cho 2 sheet qwen (nhanh hơn hẳn, ~5 phút/sheet).

Phân bố đường toàn 177 (τ=0.2): **1: 39 (22%) · 2: 21 (12%) · 3: 92 (52%) · 4: 25 (14%)**; sau τ=0.4 (§17g): **1: 39 · 2: 12 · 3: 97 · 4: 29**. Đường 3 chiếm quá nửa vì DEFINE gần như không bắt được áo dạng rộng (ngũ thân, giao lĩnh...); đường 4 tập trung ở ideogram (11) + qwen (9).

### 17d. Bước 4 — chấm vqaF hai tầng (§4.2, `vqa_2tier.py`)

131/177 crop hai tầng trùng candidate cũ (IoU ≥ 0.9) → dùng lại điểm; chỉ 46 crop mới gọi API (featured_ref, N_AVG=3, seed 42). Output `output/hanhlt87/vqa_2tier.json` (308 rows thô — reused + resume duplicate, dedupe theo id giữ bản reused). Lưu ý env: phải `sys.path.insert` cả `experiments/dsg_tifa` (chứa dsg_pipeline) trước khi import vqa_ref_prompts, + symlink `experiments/dsg_tifa/DSG-main → DSG-main`.

### 17e. Kết quả 4.3 (report_2tier.py) — hai tầng vs A, 177 ảnh

> **CẬP NHẬT desync §15g (2026-11-16, muộn):** vòng chạy đầu của §17d–e đọc lại điểm reuse từ `cand_vqa_<sheet>.csv` — file này **chưa được ghi lại sau rescore headwear §15g**, nên 19 ảnh kmq/nqt dùng điểm stale (gl/nqt_01 reuse 0.758 thay vì 0.100 → lọt giả). Đã vá: (1) patch 38 dòng reused trong `vqa_2tier.json` bằng điểm `rerun_vqaf_kmq_v4.json` (backup `vqa_2tier.backup_stalecsv.json`); (2) `vqa_2tier.py` + `report_2tier.py` giờ overlay V4 lên CSV khi đọc (root cause). Con số dưới đây là bản đã vá. Hiệu ứng: 5 ảnh đổi trạng thái cổng — 3 nqt h=1 chặn đúng (0.10/0.22/0.11), 2 ảnh tốt bị false-reject thêm (gl/nqt_02 0.948→0.320 h=4.33, gs/kmq_01 0.819→0.407 h=4.67 — đúng hard-gate flips đã ghi ở §15g).

| | AUC | CI 95% | Lọt (h=1, F≥0.5) | Loại nhầm (h≥3, F<0.5) |
|---|---|---|---|---|
| **Hai tầng (đã vá §15g)** | **0.939** | [0.884, 0.979] | **4** | 8 |
| A (max vqaF, đã vá §15g) | 0.928 | [0.875, 0.970] | 6 | 6 |

(Bản đầu trước vá: hai tầng 0.928/7/6, A 0.906/9/5 — A cũ đọc cùng CSV stale.)
Ghép cặp t2 − A (đã vá cả 2 vế): **[−0.010, +0.033]**, P(t2>A) = 0.824 — vá làm khoảng cách t2−A hẹp lại vì A cũng hưởng rescore (A chọn crop theo điểm nên ảnh hưởng mạnh hơn). AUC tốt hơn trong khi KHÔNG dùng điểm giám khảo để chọn crop (bỏ circular).

Theo đường (chỉ số hai tầng, đã vá): đường 1 n=39 AUC **0.984** (0 loại nhầm) · đường 2 n=21 0.944 (0 lọt) · đường 3 n=92 0.909 · đường 4 n=25 **0.970** — nguyên ảnh chấm tốt, crop sai nguy hiểm hơn không crop. 4 ảnh h=1 còn lọt đều là ceiling đã biên mục §4a/§4b (gl/kmq_01, is/giao_linh_02, ql/ao_ba_ba_01, ql/giao_linh_01) — không còn ảnh nqt nào lọt.

Theo sheet (đã vá): hai tầng thắng ở gemini_long **0.951 vs 0.910**, gemini_short **0.986 vs 0.942** (nqt giờ chặn đúng), qwen_image_short 0.995/0.962; thua ở ideogram_short 0.759/0.815; qwen_long hòa (0.873/0.873).

Nhóm người (đã vá): ≥2 người (n=62) 0.958 vs 0.950, hai tầng **0 lọt**; ≤1 người 0.914 vs 0.894.

93/177 ảnh hai tầng đổi crop so với A.

**Kết luận (bản đã vá):** hai tầng vẫn đạt AUC nhỉnh hơn (+0.011) với tính minh bạch tốt hơn (không tự chọn điểm), thắng đúng ở các nhóm rủi ro (collage nhiều người, ≥2 người 0 lọt vs 1), và sau vá §15g lọt chỉ còn 4 (vs 6 của A). Giữ A làm baseline, dùng hai tầng làm pipeline crop mặc định cho vqaF. Cải tiến tiếp theo nếu cần: (i) viết DEFINE mạnh hơn cho áo dạng rộng để giảm 52% rơi đường 3 + 14% đường 4; (ii) τ_item — ĐÃ LÀM ở §17g: 0.4 cho đường 2 sau thí nghiệm 9 ảnh; dev/test tách chủ thể vẫn chưa làm.

### 17g. τ_item 0.2 → 0.4 (đề xuất user) — chạy full lại crop + vqaF toàn 177 ảnh (2026-11-16)

**Động cơ:** sau vá desync §15g, nhóm loại-nhầm còn 8 ảnh; đường 2 với conf thấp ("YOLOE đoán mò") là thủ phạm chính. Thí nghiệm trước (crop_tau04.py — 9 ảnh đường-2 conf<0.4, YOLOE thật + chấm thật) cho 1 loại-nhầm sửa (gs/guoc_moc_03 0.245→0.832), 0 lọt mới → quyết định chạy full.

**Thiết kế τ=0.4:** CONF_MIN đường 1 giữ 0.2; chỉ ngưỡng vật-free của đường 2 lên 0.4 (tiêu chuẩn "phát hiện tin cậy" của detector). Chạy lại fresh 6 sheet (cuda:7): phân bố đường {1: 39, 2: 21→**12**, 3: 92→**97**, 4: 25→**29**} — đường 1 bất động đúng như thiết kế.

**Kết quả (report_2tier.py, vqaF 134 reuse/43 API mới):**

| | AUC | CI 95% | Lọt | Loại nhầm |
|---|---|---|---|---|
| Hai tầng τ=0.4 | **0.941** | [0.886, 0.981] | **4** | **7** |
| (τ=0.2 đã vá §15g) | 0.939 | [0.884, 0.979] | 4 | 8 |
| A baseline | 0.928 | [0.875, 0.970] | 6 | 6 |

Ghép cặp t2−A: [−0.006, +0.036], P(t2>A)=0.887. Theo đường: 1 n=39 0.984 (0 ln) · 2 n=12 **1.000** · 3 n=97 0.901 · 4 n=29 0.975. 4 ảnh h=1 còn lọt không đổi (gl/kmq_01, is/giao_linh_02, ql/ba_ba_01, ql/giao_linh_01 — ceiling §4a/4b), 3 ảnh nqt vẫn chặn đúng.

**Kết luận:** τ_item=0.4 thành mặc định của crop_two_tier.py. đường 2 giờ chỉ nhận vật tin cậy (AUC 1.000 trên 12 ảnh), những phát hiện mập mờ hạ xuống đường 3/4 an toàn hơn.

### 17f. Files thêm bởi vòng này

- `crop_rules_offline.py` — thí nghiệm 4.1 offline A/B/C
- `extract_host.py` + `output/hanhlt87/host_cache.json` — host từ 354 prompt (LLM, cache)
- `crop_two_tier.py` — crop hai tầng 4 đường (YOLOE, .venv-geneval, cuda:7 nhanh nhất)
- `output/hanhlt87/yoloe/crops_<sheet>_2tier/` + `crops_<sheet>_2tier_meta.json` — 6 sheet × crop + meta (crop_source 1–4) — bản τ=0.4 hiện tại; bản τ=0.2 backup `*_tau02/` + `*_tau02_meta.json`
- `crop_tau04.py` + `output/hanhlt87/yoloe/crops_tau04/` + `vqa_tau04.json` — thí nghiệm 9 ảnh thử τ=0.4 trước khi chạy full
- `output/hanhlt87/vqa_2tier_tau02.json` — điểm vqaF bản τ=0.2 (backup)
- `vqa_2tier.py` + `output/hanhlt87/vqa_2tier.json` — chấm vqaF hai tầng (IoU≥0.9 reuse 131/177)
- `report_2tier.py` — chỉ số 4.3 (AUC/lọt/loại nhầm theo sheet/chủ thể/đường/nhóm người, bootstrap)
- `html_two_tier.py` + `output/hanhlt87/yoloe/check_2tier_gemini_long.html` — trang soi bước 3
