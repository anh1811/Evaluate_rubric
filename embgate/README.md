# embgate v0.1 — cổng chủ thể một chiều bằng embedding ảnh

Thiết kế: `../DESIGN_embedding_gate.md`. Embedding chỉ được nói **"chắc chắn sai"**
(`REJECT_FAR`, `REJECT_CONFUSABLE`), còn lại `PASS_TO_VLM`. Không có trạng thái ACCEPT.

## Trạng thái

| bước | file | trạng thái |
|---|---|---|
| config, pairs, bootstrap, metrics + test | `embgate/config.py`, `pairs.py`, `bootstrap.py`, `metrics.py` | xong |
| encoders, cache | `encoders.py`, `cache.py`, `embed.py` | xong (chưa chạy với model thật) |
| crop | `crop.py` (grounding_dino / owlv2 / yoloe / none) | xong (chưa chạy với model thật) |
| scorers, gate + test | `scorers.py`, `gate.py`, `leakage.py` | xong |
| E0 | `scripts/build_gallery.py` | xong |
| E1, E5 | `scripts/run_loo.py` | xong — **dừng ở đây, xem kết quả E1 trước khi làm tiếp** |
| E2, E3, E4, E8, report | `scripts/run_eval.py`, `report.py` | chưa làm |

## Chạy trên server

```bash
cd /workspace/genai/anhnn99/evaluation_image/embgate     # copy thư mục này lên cạnh rubric_trang_phuc.json
pip install -r requirements.txt

# 0) unit test (không cần GPU)
python -m pytest -q tests

# 1) tập 177 ảnh -> data/manifest_eval.csv + splits.yaml (5 chủ thể dev / 10 test)
python scripts/import_177.py --config config.yaml --base /workspace/genai/anhnn99/evaluation_image \
    [--subject-scores ../subject_scores.xlsx --vlm-col subject_noref] [--summary ../summary_1.csv]

# 2) kho tham chiếu -> data/manifest_gallery.csv
#    bố cục <reference_dir>/<keyword>/*.jpg, mỗi keyword 4–5 ảnh;
#    keyword "Áo dài nam" hay "ao_dai_nam" đều thành subject_id ao_dai_nam
python scripts/make_gallery_manifest.py --config config.yaml --ref-dir <reference folder> --source ref_set

# 3) E0: crop + embed kho, kiểm kho, kiểm rò rỉ với tập đánh giá
python scripts/build_gallery.py --config config.yaml --encoders siglip2,dinov2,aimv2 --crop off,on

# 4) E1 (+ E5)
python scripts/run_loo.py --config config.yaml --encoders siglip2,dinov2,aimv2 --crop off,on --e5
```

Kết quả ở `results/<run_id>/`: `metrics.json` (seed, phiên bản thư viện, model id, git commit),
`report_e0.md` / `report_e1.md`, `per_image.parquet`, `umap_*.png`, `neighbors_e1_*.html`.

Server không ra mạng: sửa `encoder_ids` và `crop.detector_ids` trong `config.yaml` sang đường dẫn local.
Muốn dùng lại YOLOE như `crop_yoloe.py`: `crop.detector: yoloe` (chạy trong `.venv-geneval`).

## Chỗ lệch so với design (có chủ ý)

- **knn + `balance: true`** lấy top-k *riêng trong từng lớp* rồi lấy trung bình exp(sim/τ),
  không phải "top-k chung rồi chia n_c". Bản nguyên văn để lớp 50 ảnh chiếm hết top-k, lớp 1 ảnh
  có 0 phiếu, chia cho n_c không cứu được (test `test_balance_does_not_favor_big_class`).
  `balance: false` giữ nguyên văn spec.
- **margin** = max s_c trên {t} ∪ accept_as_correct(t) − max s_c trên lớp sai (spec ghi s_t);
  để áo dài nam gần ngũ thân không bị tính là "lệch về lớp nhầm".
- **linprobe**: s_c = log-xác suất, p_c = softmax(s_c) với T = 1 (không chia τ).
- Crop dùng truy vấn của chủ thể **mục tiêu** (ảnh sinh) / chủ thể **nhãn** (ảnh kho), cache theo
  sha1 ảnh + hash truy vấn. `mask_bg` (SAM) chưa hỗ trợ.
- Thêm `embed.py` (crop → encode có cache), `leakage.py`, `dataio.py`, `scripts/make_gallery_manifest.py`.
