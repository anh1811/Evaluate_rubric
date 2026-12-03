# Thiết kế: chọn crop theo hai tầng (chủ thể prompt → vật cần chấm) — v0.4 (chốt)

> Đầu vào cho Claude Code. Đọc hết trước khi viết code. Mọi con số ngưỡng ghi "(dev)" phải hiệu chỉnh trên tập phát triển, không chọn tay.
>
> **Thay đổi so với v0.2:**
> - Bỏ quy tắc "sát điểm" (`rho`, `beta`).
> - Số host giữ lại chỉ phụ thuộc `count` trong prompt: giữ đúng `count` host nổi bật nhất (count = 2 thì top 2, count = 3 thì top 3). Prompt có từ 4 người trở lên thì không crop theo host, dùng nguyên ảnh.
> - `count + 1` chỉ là biến thể để so trong thí nghiệm offline, không phải mặc định.
>
> **Thay đổi v0.4:** giữ câu DEFINE làm truy vấn vật cho mọi chủ thể, bỏ bảng `CFG` (mục 3.2). Một luồng chung đường 1 → 4 cho mọi chủ thể, tìm thấy vật thì crop vật (mục 3.0).
> - Cổng lấy điểm cao nhất trên các crop đã chọn.

## 1. Vấn đề

`crop_yoloe_candidates.py` hiện tìm vật theo từ vựng của chủ thể (bảng `CFG`), lấy **mọi** khung có độ tin cậy ≥ 0,2, rồi `vqa_candidates.py` và `gate_candidates.py` lấy **điểm cao nhất** theo crop. Cách này có hai điểm yếu:

1. YOLOE gần như luôn trả về một khung, nên "tìm được vật" không có nghĩa là ảnh đúng.
2. Lấy max theo điểm giám khảo trên mọi crop chọn đúng vùng giống chủ thể nhất, kể cả khi vùng đó là người phụ hay chi tiết nền. Ảnh nhiều người dễ lọt cổng.

Ngược lại, ép chọn đúng một host cũng sai:

- Hai host (ví dụ cặp đôi) thường có độ nhận diện gần bằng nhau.
- Người đeo vật không nhất thiết là người to nhất.

## 2. Mục tiêu

- Chọn crop theo cách người chấm nhìn: tìm chủ thể chính mà prompt mô tả trước, rồi tìm vật cần chấm trên chủ thể đó.
- Số crop mỗi ảnh nhỏ và cố định theo `count`, không theo ngưỡng điểm, để dễ kiểm soát và dễ đo.
- Điểm giám khảo **chỉ** dùng để lấy max trên các crop đã chọn (tối đa 3). Không dùng để chọn crop.

## 3. Luồng xử lý

```
prompt EN ──LLM (lưu theo prompt)──► host: "woman", count: c   (c = null thì coi là 1)
ảnh ──YOLOE([host])──► các khung host, sắp theo prominence

nếu c ≥ 4 (đám đông):
  đường 1: khung vật thuộc bất kỳ host nào → mỗi host một khung vật (conf cao nhất), tối đa 3 → crop vật
  đường 2: không có → khung vật toàn ảnh conf cao nhất, conf ≥ τ_item          → crop vật
  đường 4: không có → nguyên ảnh   (không crop theo host)

nếu c ≤ 3:
  𝓗 = K host nổi bật nhất, K = c   (ít hơn K khung thì lấy hết)
  đường 1: khung vật thuộc một host của 𝓗 → mỗi host một khung vật (conf cao nhất)    → crop vật
  đường 2: không có → khung vật toàn ảnh conf cao nhất, conf ≥ τ_item                 → crop vật
  đường 3: không có → crop từng host trong 𝓗
  đường 4: không có host → nguyên ảnh

cổng: vqaF trên từng crop đã chọn → lấy max
```

| `count` trong prompt | Số host giữ (K) | Khi không thấy vật |
|---|---|---|
| null hoặc 1 | 1 | crop 1 host |
| 2 | 2 | crop 2 host, lấy max |
| 3 | 3 | crop 3 host, lấy max |
| ≥ 4 | (không dùng) | nguyên ảnh |

Lý do chọn K = `count`:

- Ca hai host sát điểm hay gặp nhất là cặp đôi. Prompt cặp đôi có `count = 2`, nên giữ top 2 là đủ, không cần ngưỡng sát điểm.
- Xếp theo `prominence` đã đẩy người nền ở xa xuống cuối, nên không cần thêm ngưỡng chiều cao hay độ tin cậy.
- Ảnh `count = 1` chỉ có một crop, nên không bị thổi điểm do lấy max.
- Rủi ro còn lại: `count = 1` nhưng mô hình vẽ thêm người, và người đeo vật không phải người nổi bật nhất. Biến thể `count + 1` ở mục 4.1 đo xem rủi ro này lớn đến đâu.

Lý do dùng nguyên ảnh khi `count ≥ 4`:

- Crop từng người tốn nhiều lượt gọi.
- Lấy max trên nhiều crop làm ảnh sai dễ lọt cổng.
- Đường 1 vẫn chạy trước, nên vật lớn hoặc rõ vẫn được crop riêng.

### 3.0 Một luồng chung cho mọi chủ thể

- Mọi chủ thể (áo, nón, khăn, guốc) chạy cùng luồng đường 1 → 4 với truy vấn `[host, DEFINE[cid]]`.
- Tìm thấy vật thì crop khung vật (đã nới). Không tìm thấy thì rơi về crop host (đường 3), rồi nguyên ảnh (đường 4).
- Không phân nhóm, không có `crop_target`.
- Rủi ro đã biết với áo: mask áo có thể cắt mất chi tiết ở rìa (cổ chéo giao lĩnh, lớp áo ngoài và thắt lưng tứ thân, tà áo dài). Phần nới 35%/45% có thể đã đủ bù, nhưng chưa kiểm. Kiểm bằng thí nghiệm offline 4.1b và nhãn crop ở 4.3; chỉ thêm luật riêng cho áo nếu nhãn crop cho thấy lỗi `thiếu vật` tập trung ở nhóm áo.

### 3.1 Tách chủ thể từ prompt (`extract_host.py`)

- Gọi LLM một lần cho mỗi prompt tiếng Anh, lưu `output/hanhlt87/host_cache.json`. Cùng endpoint và cùng `enable_thinking: False` như `rubric_judge.py`.
- Đầu ra JSON:

```json
{"host": "woman", "count": 3, "item_on_host": true}
```

- `host`: cụm danh từ ngắn tiếng Anh, 1–2 từ, cho thực thể mang hoặc giữ vật của chủ thể ("woman", "man", "girl").
  - Nếu chủ thể tự là vật (món ăn, đồ vật) thì `host` là chính vật đó ("cake") và `item_on_host = false`.
  - Nếu vật đặt trên một thứ không phải người (nón treo tường, bánh trên mâm) thì `host` là thứ đó ("tray", "wall") hoặc `null` khi không rõ. `null` thì đi thẳng đường 2, rồi đường 4.
- `count`: số lượng host nếu prompt nói rõ, ngược lại `null`.
  - Các từ chỉ cặp ("couple", "pair", "two", "husband and wife", "mother and daughter") phải ra `count = 2`.
  - Từ chỉ đám đông không có số ("a group of", "crowd", "many", "villagers") ra `count = 4` để đi nhánh đám đông. Ghi thêm `count_source: "explicit" | "group_word" | null`.
  - Nếu vật chỉ thuộc một người trong cặp ("a couple, the woman wears a khăn mỏ quạ") thì vẫn trả `host = "person"`, `count = 2`, để cả hai người được xét. Detector thường không tách được nam và nữ, nên truy vấn "woman" với K = 1 dễ chọn nhầm người.
  - **Không đưa số vào câu truy vấn YOLOE.** Bộ phát hiện chấm từng khung, mỗi khung là một cá thể. Câu dài làm text encoder mất thông tin (note §5).
  - Đúng/sai về số lượng do câu đếm ở bước 3b chấm, không do bước crop.
- Kiểm định dạng. LLM trả sai thì ghi lỗi và dùng `host = "person"`, `count = null` cho nhóm trang phục.

### 3.2 Phát hiện (`crop_two_tier.py`)

- Dùng lại thiết lập của `crop_yoloe_candidates.py`: YOLOE-26l-seg, MobileCLIP, `cuda:1`, phần nới khung (người 0,35/0,45; guốc 0,25/0,25).
- Truy vấn YOLOE = `[host, DEFINE[cid]]`:
  - `host`: cụm danh từ ngắn tiếng Anh từ 3.1.
  - `DEFINE[cid]`: câu mô tả tiếng Anh của vật (bản đang dùng trong `crop_two_tier.py`), **không** dùng bảng `CFG`. Dùng cho mọi chủ thể.
  - Không dùng tiếng Việt (MobileCLIP chỉ hiểu tiếng Anh, note §5).
- Vai trò của DEFINE chỉ là **định vị**, không phải nhận diện. Nếu DEFINE không bắt được vật (ví dụ khăn quấn tròn không có chóp), ảnh rơi xuống đường 3: crop người, vẫn chứa đầu và chân. Cổng vqaF mới là bước quyết định đúng sai.
- Ngoại lệ cần xem: vật nhỏ (guốc) rơi xuống đường 3 thì chiếm rất ít diện tích trong crop người. Báo riêng tỉ lệ rơi đường 3 và AUC của `guoc_moc`.
- Chuyển DEFINE vào `rubric_trang_phuc.json` thành trường `detect_en` của từng concept, để mọi mô tả nằm một chỗ như `gloss_en`. Code đọc từ rubric, không hardcode.
- **Độ nổi bật** của một khung = `area_frac × conf`. Nếu bằng nhau thì chọn khung gần tâm ảnh hơn. Viết thành hàm riêng `prominence(box, conf, W, H)` để đổi công thức được.
- Chỉ xét khung host có conf ≥ `τ_host` (mặc định 0,2, giống script cũ).

#### Ghép vật vào host

- **Vật thuộc host** khi thoả một trong hai điều kiện, tính trên khung host đã nới thêm `host_pad` (mặc định 25% mỗi chiều, dev):
  - tâm khung vật nằm trong khung host đã nới;
  - hoặc IoA ≥ 0,5, với `ioa(item, host) = inter / area(item)`. Mẫu số là khung **vật**.
- Lý do:
  - Vật nhỏ (guốc, khăn) thường nằm trọn trong khung người, IoA gần 1.
  - Vật rộng hơn người (nón quai thao vành rộng) hoặc nằm sát mép khung người (guốc ở chân, mũ ở đỉnh đầu) có thể bị khung người cắt, IoA tụt dưới 0,5. Điều kiện tâm và phần nới giữ lại được những ca này.
- Một khung vật thuộc nhiều host thì gán cho host có IoA lớn nhất.
- Ghi `assign_rule` (`center` hoặc `ioa`) và giá trị IoA vào meta.
- **Không bỏ khung vật nhỏ trước khi ghép.** Bộ lọc "crop nhỏ hơn 100 px thì bỏ" của script cũ chỉ áp lên crop cuối cùng. Với vật nhỏ, nới crop thêm (mặc định gấp đôi phần nới thường, dev) cho đủ 100 px, không bỏ khung.

#### Các đường

- **Đường 1:** với mỗi host trong 𝓗 (hoặc mọi host, ở nhánh đám đông), lấy khung vật có conf cao nhất trên host đó. Tối đa 3 crop; nhiều hơn thì giữ 3 crop thuộc 3 host nổi bật nhất.
- **Đường 2:** chỉ dùng khi đường 1 rỗng. Một khung vật toàn ảnh có conf cao nhất, với conf ≥ `τ_item` (mặc định 0,2, dev).
- **Đường 3:** chỉ ở nhánh `c ≤ 3`. Crop từng host trong 𝓗.
- **Đường 4:** nguyên ảnh.

### 3.3 Đầu ra meta

`output/hanhlt87/yoloe/crops_<sheet>_2tier_meta.json`, khoá `sheet|cid|nn`:

```json
{"crop_source": 3, "branch": "few", "K": 2, "n_candidates": 2,
 "candidates": [
   {"crop_file": "...a.jpg", "crop_box": [x1,y1,x2,y2], "rank": 1, "prominence": 0.31, "conf": 0.62},
   {"crop_file": "...b.jpg", "crop_box": [x1,y1,x2,y2], "rank": 2, "prominence": 0.15, "conf": 0.58}],
 "host": "person", "host_count_prompt": 2, "count_source": "explicit", "host_boxes_found": 3,
 "item_cls": null, "item_conf": null, "human": 1.0, "stem": "..."}
```

- `crop_source` (1–4) và `branch` (`few` / `crowd`) bắt buộc phải có.
- Sau khi chấm cổng, ghi thêm `gate_per_crop` và `gate_argmax_rank`.

## 4. Thí nghiệm

### 4.1 Offline trước, không gọi API

`gate_candidates` và `vqa_candidates` đã chấm mọi crop ứng viên. Trên 177 ảnh, so các quy tắc chọn trong các ứng viên có sẵn:

| Quy tắc | Điểm ảnh |
|---|---|
| A. max theo vqaF trên mọi ứng viên (hiện tại) | max vqaF |
| B. nổi bật nhất | vqaF của crop có `prominence` cao nhất |
| B_count. top `count` theo prominence (đề xuất) | max vqaF trên K = c crop (c ≤ 3); c ≥ 4 thì nguyên ảnh nếu có điểm |
| B_count+1. top `count + 1` theo prominence | max vqaF trên K = min(c + 1, 3) crop; c ≥ 4 thì nguyên ảnh nếu có điểm |
| C. độ tin cậy phát hiện cao nhất | vqaF của crop có `conf` cao nhất |

- So B_count với B_count+1 để thấy riêng tác dụng của host thêm vào. Chỉ chuyển sang `count + 1` nếu số ảnh đúng được cứu nhiều hơn rõ rệt số ảnh sai lọt thêm.
- Nếu điểm nguyên ảnh chưa có cho nhánh đám đông thì báo riêng số ảnh thuộc nhánh này và để trống.

### 4.1b Kiểm offline: crop áo so với crop người (không gọi API)

- Với ảnh áo (ao_dai, ao_dai_nam, ao_ba_ba, ao_giao_linh, ao_ngu_than, ao_tu_than, ao_nhat_binh, yem), ứng viên cũ trong `cand_vqa_<sheet>.csv` đã có cả crop theo mask áo (lớp dress/robe) lẫn crop nguyên khung người, và cả hai đều đã chấm vqaF.
- So hai cách chấm ảnh, chỉ trên các ảnh có cả hai loại ứng viên:
  - G1: vqaF của crop người nổi bật nhất;
  - G2: vqaF của crop mask áo conf cao nhất.
- Báo AUC, số lọt, số loại nhầm, khoảng tin cậy của hiệu G1 − G2 (bootstrap ghép cặp theo chủ thể). Báo kèm số ảnh dùng được, vì có thể ít.
- Chỉ để biết crop áo có kém crop người không. Nếu G1 tốt hơn rõ rệt (khoảng tin cậy của hiệu không chứa 0) thì mới cân nhắc luật riêng cho áo.

### 4.2 Hai tầng, cần gọi API cho crop mới

- Với mỗi crop do luồng hai tầng chọn: nếu trùng một ứng viên có sẵn (IoU ≥ 0,9) thì dùng lại điểm cũ. Chỉ gọi vqaF cho crop mới.
- Giữ nguyên mẫu câu featured_ref và `N_AVG = 3`.

### 4.3 Chỉ số

#### Chỉ số chính để chốt luồng crop: crop có đúng không

AUC trên 177 ảnh (36 ảnh dương) có khoảng tin cậy rộng khoảng 0,1. Các biến thể crop chỉ khác nhau cỡ 0,01, nên AUC **không** đủ nhạy để chọn giữa chúng. Dùng nhãn trực tiếp về crop:

- Gán tay mọi ảnh mà luồng mới chọn crop khác luồng cũ, cộng thêm 30 ảnh ngẫu nhiên. Mỗi ảnh một câu: "Crop có chứa đúng vật cần chấm, trên đúng người mặc/đội, đủ để nhìn rõ không?" — `đúng` / `sai người` / `thiếu vật` / `vật quá nhỏ`.
- Báo tỉ lệ `đúng` theo nhóm áo / nón-khăn-guốc, theo đường, và riêng `guoc_moc`.
- Luồng mới được chốt nếu tỉ lệ `đúng` không thấp hơn luồng cũ trên các ảnh khác nhau. AUC và lọt/loại nhầm vẫn báo, nhưng chỉ để kiểm không tụt.

#### Các chỉ số phụ

- AUC (dương = điểm người 1).
- Số ảnh điểm 1 có vqaF ≥ 0,5 (cho qua) và số ảnh điểm ≥ 3 có vqaF < 0,5 (loại nhầm).
- Báo theo các lát cắt sau:
  - toàn bộ;
  - từng sheet;
  - từng chủ thể;
  - **từng `crop_source`**;
  - **từng `branch`**;
  - riêng nhóm áo và nhóm nón/khăn/guốc;
  - riêng nhóm ảnh có ≥ 2 người.
- **Độ thổi điểm do lấy max.** Trên các ảnh có `n_candidates ≥ 2`:
  - so vqaF lấy max với vqaF của riêng ứng viên hạng 1;
  - đếm riêng trên ảnh điểm người 1: bao nhiêu ảnh từ < 0,5 thành ≥ 0,5 nhờ lấy max (cho qua nhầm);
  - đếm riêng trên ảnh điểm người ≥ 3: bao nhiêu ảnh từ < 0,5 thành ≥ 0,5 (cứu đúng).
  - Áp dụng cho cả B_count (ảnh count 2–3) và B_count+1.
- Tỉ lệ ảnh rơi vào từng đường và từng nhánh.
- Phân phối `gate_argmax_rank`. Nếu ứng viên hạng 2 hay thắng trên ảnh đúng thì có nghĩa là độ nổi bật hay chọn sai người đeo.
- So `host_boxes_found` với `host_count_prompt` (chỉ báo, không dùng để chấm).
- Khoảng tin cậy 95%: bootstrap theo chủ thể, 5.000 lần. So hai quy tắc bằng bootstrap ghép cặp (cùng mẫu bốc, lấy hiệu).
- Trang HTML soi bằng mắt: với mọi ảnh mà các quy tắc chọn crop khác nhau, hiện ảnh gốc với các khung (A, B, B_count, B_count+1, C, hai tầng), điểm người và vqaF từng crop.

### 4.4 Điều cần kiểm riêng

- Guốc mộc và các chủ thể nhỏ: ở nhánh đám đông, nguyên ảnh có thể quá nhỏ để thấy guốc. Xem kết quả theo chủ thể trước khi kết luận.
- Ảnh collage của gemini_long: đây là nhóm mà quy tắc A cho qua nhiều nhất (theo note §4a). Collage có thể bị detector đếm thành nhiều người dù prompt `count = 1`.
- Ảnh có người nền: đếm tay trên khoảng 30 ảnh xem crop thắng có đúng người đeo không.

## 5. Không làm

- Không dùng điểm giám khảo để chọn crop. Chỉ lấy max trên danh sách crop đã cố định (tối đa 3).
- Không nâng K quá 3.
- Không sửa `rubric_trang_phuc.json`, không đổi mẫu câu vqaF.
- Không chỉnh ngưỡng (`τ_item`, `host_pad`) trên toàn bộ 177 ảnh rồi báo kết quả trên chính tập đó. Chia dev/test theo chủ thể (khoảng 1/3 và 2/3, seed cố định), chỉnh trên dev, báo trên test.

## 6. Thứ tự làm và điểm dừng

1. `extract_host.py` và cache. In 10 prompt ngẫu nhiên kèm `host`, `count`, `count_source` để người dùng xem. **Dừng, chờ người dùng xác nhận.**
2. Thí nghiệm offline 4.1. **Báo kết quả trước khi làm tiếp**, kèm số đo độ thổi điểm của B_count và B_count+1.
   - Nếu một quy tắc offline đã tốt hơn A rõ rệt (khoảng tin cậy của hiệu không chứa 0) thì luồng hai tầng có thể không cần.
3. `crop_two_tier.py`, chạy trên 1 sheet (gemini_long), soi trang HTML.
4. Chạy đủ 6 sheet, gọi vqaF cho crop mới, gán nhãn crop đúng/sai (4.3), báo 4.3.
5. **Đóng băng luồng crop.** Sau bước 4 không chỉnh thêm quy tắc crop trên tập 177 ảnh. Thay đổi tiếp theo chỉ làm khi có tập mới (bộ 1.100 prompt) hoặc khi nhãn crop chỉ ra một kiểu lỗi cụ thể chiếm nhiều.

### Việc phải sửa trong code hiện tại trước khi chạy

- `extract_host.py`: chạy lại cache với luật mới (`couple` → `host = "person"`, `count = 2`; từ chỉ đám đông → `count = 4`; ghi `count_source`). Cache hiện có 30 prompt host = "couple".
- `crop_two_tier.py`:
  - giữ K = `count` host thay vì một host;
  - thêm điều kiện tâm trong host đã nới (`host_pad`);
  - bỏ `crop_ok` trước bước ghép, chỉ áp giới hạn 100 px lên crop cuối;
  - thêm nhánh đám đông (`count ≥ 4`);
  - đọc DEFINE từ `rubric[cid].detect_en`.
- `vqa_ref_prompts.p_yes`: gặp lỗi 400 thì báo lỗi, không tự bỏ `chat_template_kwargs`; đếm và ghi số lần không có Yes/No trong top-20 thay vì trả 0.0 im lặng; nén ảnh trước khi encode.
- `rubric_vqaf_full.py`: đọc crop từ meta hai tầng thay vì `best_crop_by_vqaF.json`.

## 7. Test

- `prominence`, IoA và thứ tự đường 1→4 trên khung giả.
- Truy vấn YOLOE của mọi chủ thể lấy từ `rubric[cid].detect_en`; thiếu trường này thì báo lỗi, không tự dùng `CFG`.
- `count = 2`, áo giao lĩnh bắt được trên host thứ 2 → `crop_source = 1`, crop = khung áo (đã nới).
- Bảng K: `count` null → 1; 1 → 1; 2 → 2; 3 → 3; 4 → nhánh đám đông, không có đường 3.
- Cặp đôi, `count = 2`, ba host prominence [0,40; 0,15; 0,02] (người đứng sau, người nền ở xa) → 𝓗 gồm 2 host đầu, người nền không vào.
- `count = 1`, hai host → 𝓗 chỉ có host nổi bật nhất, đúng 1 crop.
- `count = 5`, không có khung vật → `crop_source = 4`, nguyên ảnh, không crop host.
- `count = 5`, có khung vật trên 4 host → đúng 3 crop vật, thuộc 3 host nổi bật nhất.
- Ít khung host hơn K (K = 3, tìm được 1) → 𝓗 có 1 host, không lỗi.
- Mũ rộng hơn khung người (IoA 0,4) nhưng tâm nằm trong khung người đã nới → được ghép vào host.
- Khung guốc 40 × 30 px nằm ở đáy khung người → được ghép, crop cuối được nới cho đủ 100 px, không bị bỏ.
- `ioa` với vật nằm trọn trong host → 1,0 (kiểm mẫu số là khung vật).
- Prompt "a young couple in áo dài" → `count = 2`. Prompt "a couple, the woman wears a khăn mỏ quạ" → `host = "person"`, `count = 2`. Prompt "a group of women in áo tứ thân" → `count = 4`, `count_source = "group_word"`.
- Hàm chọn crop không nhận đối số điểm vqaF hay điểm cổng. Việc lấy max chỉ nằm ở bước chấm, sau khi danh sách crop đã cố định.

## 8. Ghi chú môi trường

- Endpoint giám khảo cho điểm khác nhau giữa các lần gọi (trung vị |Δ| khoảng 0,007).
  - Khi so các quy tắc trên điểm có sẵn thì không bị ảnh hưởng.
  - Khi so với crop mới, ghi rõ điểm nào là chạy lại.
  - Lấy max trên nhiều crop cũng cộng dồn nhiễu này theo chiều tăng. Đây là thêm một lý do giới hạn K ≤ 3.
- Script ghi kết quả dần và chạy tiếp được khi bị ngắt, theo quy ước của các script hiện có.
