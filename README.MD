# Bài tập 01 – Phát hiện té ngã bằng MediaPipe Pose


[Git đã bao gồm Videos - https://github.com/nhutnguyen/fall-detection-mediapipe](https://github.com/nhutnguyen/fall-detection-mediapipe.git)

[Video Testing - GMDCSA24](https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos.git)

Môn COSC63090 – Thị giác máy tính. Từ video một người, code tìm khung xương bằng MediaPipe Pose rồi dùng luật tự viết để báo `TE NGA`.

## 1. Cài đặt

Chọn **một** trong hai cách. Cần Python 3.10–3.12, vì `mediapipe==0.10.21` không có bản cho Python 3.13.

### Cách 1: venv

```bash
python3.11 -m venv ./venv
source ./venv/bin/activate
pip install -r requirements.txt
```
Thoát hoặc xóa môi trường:
```bash
deactivate
```

### Cách 2: [Miniconda](https://docs.conda.io/en/latest/miniconda.html) hoặc Anaconda


```bash
conda create -n baitap01 python=3.11 -y
conda activate baitap01
python -m pip install -r requirements.txt
```

Thoát hoặc xóa môi trường:

```bash
conda deactivate
conda env remove -n baitap01
```

### Chỉ chạy phần té ngã

Nếu không cần `cam_xuc.py`, thay dòng `pip install` ở trên bằng bản nhẹ hơn:

```bash
python -m pip install mediapipe==0.10.21 opencv-python==4.11.0.86 "numpy<2"
```

Mac dùng chip Intel nên chọn cách này, vì `tensorflow==2.18.1` trong `requirements.txt` không có bản cho máy đó.

### Kiểm tra

```bash
python -c "import cv2, mediapipe; print(cv2.__version__, mediapipe.__version__)"
```

Kết quả đúng là `4.11.0 0.10.21`. Chạy mọi lệnh dưới đây tại thư mục `BaiTap01`, sau khi đã `activate`.

## 2. Dữ liệu test

Bộ [GMDCSA-24](https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos) nằm trong `GMDCSA24/`: 160 clip do 4 người đóng, gồm 79 clip ngã (`Fall`) và 81 clip sinh hoạt (`ADL`).

```
GMDCSA24/
└── Subject 1 … Subject 4/
    ├── Fall/01.mp4 …    clip ngã
    ├── ADL/01.mp4 …     clip sinh hoạt
    ├── Fall.csv         mô tả và mốc thời gian từng clip ngã
    └── ADL.csv          mô tả và mốc thời gian từng clip sinh hoạt
```

Dữ liệu không kèm trong kho code. Tải về (khoảng 2 GB):

```bash
git clone --depth 1 https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos.git GMDCSA24
```

### Clip mẫu nên thử

| Clip | Nội dung | Bản đầu | Bản sửa |
|---|---|---|---|
| `Subject 2/Fall/23.mp4` | Đang đứng thì ngã nghiêng | Báo đúng | Báo đúng |
| `Subject 2/Fall/01.mp4` | Ngã nghiêng xuống sàn | **Bỏ sót** | Báo đúng |
| `Subject 4/Fall/05.mp4` | Đang ngồi trên giường thì ngã | **Bỏ sót** | **Bỏ sót** |
| `Subject 4/ADL/05.mp4` | Chống đẩy | **Báo nhầm** | **Báo nhầm** |
| `Subject 2/ADL/12.mp4` | Nằm sấp xuống giường ngủ | Không báo (đúng) | **Báo nhầm** |

*Bản đầu*: `NHO_MOI_KHUNG = False`. *Bản sửa*: `NHO_MOI_KHUNG = True`. Đổi ở đầu `nhan_dang_te_nga.py`; mặc định là bản đầu.

## 3. Cách chạy

### Nhận dạng té ngã trên một video

```bash
python nhan_dang_te_nga.py "GMDCSA24/Subject 2/Fall/23.mp4"      # hiện cửa sổ, không lưu file
python nhan_dang_te_nga.py                                       # camera, bấm q để dừng
python test/te_nga_nhieu_nguoi.py "GMDCSA24/Subject 2/Fall/23.mp4"    # bản nhiều người
```

Người trong video cần đứng thẳng trong 30 khung hình đầu để code đo `KC_DUNG_THANG` (chỉ áp dụng cho `nhan_dang_te_nga.py`). Bấm phím cách để dừng / phát, `q` để thoát. Riêng `te_nga_nhieu_nguoi.py` vẫn lưu kết quả ra `video_ra.mp4`.

### Test trên toàn bộ GMDCSA24

```bash
python test/test_gmdcsa24.py               # lần đầu vài phút, các lần sau vài giây
python test/test_gmdcsa24.py --lam-moi     # trích lại khung xương từ đầu
```

Kết quả nằm trong `ket_qua_test/`:

- `tong_hop.csv`: TP, FN, FP, TN và các độ đo chung, theo từng người và từng tình huống ngã.
- `chi_tiet.csv`: mỗi dòng một clip, gồm nhãn thật, kết quả đoán, giây báo động.
- `khung_xuong/*.npz`: tọa độ 33 điểm mốc của từng clip, để lần sau không phải chạy lại MediaPipe.

Chạy bằng pytest (kiểm tra đủ clip và số liệu nhất quán, không chấm độ chính xác):

```bash
pip install pytest
python -m pytest test/test_gmdcsa24.py
```

### Xem khung xương trực tiếp, không lưu file

```bash
python test/xem_khung_xuong.py "GMDCSA24/Subject 2/Fall/23.mp4" 6          # dừng ở giây 6
python test/xem_video_khung_xuong.py "GMDCSA24/Subject 2/Fall/23.mp4"      # phát cả video
python test/xem_video_khung_xuong.py "GMDCSA24/Subject 2/Fall/23.mp4" 3 6  # phát từ giây 3 đến giây 6
```

| Phím | `xem_khung_xuong.py` | `xem_video_khung_xuong.py` |
|---|---|---|
| Cách | Phát / dừng | Dừng / phát |
| `→` hoặc `d` | Tới 1 khung hình | Tới 1 khung hình (chỉ `d`, khi đang dừng) |
| `←` hoặc `a` | Lùi 1 khung hình | – |
| `r` | – | Phát lại |
| `q`, Esc | Thoát | Thoát |

### Đọc một file `.npz`

```bash
python test/test_doc_file_npz.py
```

Đổi clip và số giây bằng `FILE` và `GIAY` ở đầu file. Cần chạy `test_gmdcsa24.py` trước. Trong file có `a` dạng (số khung hình, 33 điểm, x và y) và `fps`. Tọa độ là tỉ lệ so với kích thước ảnh, y càng lớn thì càng thấp; `NaN` là khung hình không thấy người.

### Thí nghiệm vai trò từng bước của luật

Dùng lại khung xương trong `ket_qua_test/khung_xuong`, nên cần chạy `test_gmdcsa24.py` trước:

```bash
python test/thi_nghiem_te_nga.py
```

## 4. Luật té ngã

1. **Thân gập:** khoảng cách dọc vai–hông (điểm 11 và 23) nhỏ hơn 0,7 lần `KC_DUNG_THANG`.
2. **Nghi té ngã:** hông hạ hơn `HONG_HA` = 0,5 lần `KC_DUNG_THANG` trong `CUA_SO_NGA` = 0,7 giây.
3. **Té ngã:** thân vẫn gập sau `NAM_YEN` = 2 giây. Đứng thẳng lại thì hủy.

Bản đầu chỉ nhớ vị trí hông khi thân còn thẳng. Bản sửa nhớ hông ở mọi khung hình, nên bắt được cả người gập thân trước rồi hông mới hạ.

## 5. Kết quả trên GMDCSA24

Chạy ngày 30/12/2026 trên MacBook Pro (Apple silicon), `mediapipe==0.10.21`.

| Phiên bản | TP | FN | FP | TN | Đúng | Độ nhạy | Độ đặc hiệu | F1 |
|---|---|---|---|---|---|---|---|---|
| Bản đầu | 34 | 45 | 1 | 80 | 71,2% | 43,0% | 98,8% | 59,6% |
| Bản sửa | 48 | 31 | 4 | 77 | 78,1% | 60,8% | 95,1% | 73,3% |

Số clip ngã phát hiện được theo tình huống:

| Tình huống | Số clip | Bản đầu | Bản sửa |
|---|---|---|---|
| Ngã khi đang đứng hoặc đi | 42 | 28 (66,7%) | 33 (78,6%) |
| Ngã khi đang ngồi | 19 | 1 (5,3%) | 7 (36,8%) |
| Ngã trước khi đo xong 30 khung hình | 18 | 5 (27,8%) | 8 (44,4%) |

- Bản sửa báo nhầm 4 clip: 3 clip chống đẩy (`Subject 4/ADL/05`, `06`, `07`) và 1 clip nằm sấp xuống giường (`Subject 2/ADL/12`).
- Cảnh báo đến sau lúc bắt đầu ngã khoảng 2,7 giây (trung vị), chủ yếu do bước chờ 2 giây.
- Chạy trên máy khác, vài clip có thể cho kết quả khác.

**Hạn chế:** cảnh ngã là đóng, chỉ có 4 người. Bản sửa được nghĩ ra sau khi xem lỗi trên chính bộ dữ liệu này, nên kết quả thực tế có thể thấp hơn.

## 6. Các file

| File | Công dụng |
|---|---|
| `nhan_dang_te_nga.py` | Luật cúi người, té ngã cho một người |
| `test/te_nga_nhieu_nguoi.py` | Té ngã cho nhiều người (tự tải `pose_landmarker_full.task` ở lần chạy đầu) |
| `test/test_gmdcsa24.py` | Test toàn bộ GMDCSA24, xuất CSV |
| `test/test_doc_file_npz.py` | Xem nội dung một file `.npz` |
| `test/xem_khung_xuong.py` | Xem khung xương tại một thời điểm |
| `test/xem_video_khung_xuong.py` | Phát video kèm khung xương (cần `xem_khung_xuong.py`) |
| `test/thi_nghiem_te_nga.py` | So sánh các biến thể của luật |
| `test/danh_gia_te_nga.py` | Bản đánh giá cũ, đã được `test_gmdcsa24.py` thay thế |

Lệnh mẫu cho từng file, chạy tại thư mục gốc của dự án:

```bash
# Té ngã cho một người
python nhan_dang_te_nga.py "GMDCSA24/Subject 2/Fall/23.mp4"

# Té ngã cho nhiều người
python test/te_nga_nhieu_nguoi.py "GMDCSA24/Subject 2/Fall/23.mp4"

# Test toàn bộ GMDCSA24
python test/test_gmdcsa24.py

# Xem nội dung một file .npz (chạy test_gmdcsa24.py trước)
python test/test_doc_file_npz.py

# Xem khung xương từ đầu video, hoặc tại giây 6
python test/xem_khung_xuong.py "GMDCSA24/Subject 2/Fall/23.mp4"
python test/xem_khung_xuong.py "GMDCSA24/Subject 2/Fall/23.mp4" 6

# Phát video kèm khung xương: cả video, hoặc từ giây 3 đến giây 6
python test/xem_video_khung_xuong.py "GMDCSA24/Subject 2/Fall/23.mp4"
python test/xem_video_khung_xuong.py "GMDCSA24/Subject 2/Fall/23.mp4" 3 6

# So sánh các biến thể của luật (chạy test_gmdcsa24.py trước)
python test/thi_nghiem_te_nga.py

# Bản đánh giá cũ
python test/danh_gia_te_nga.py
```
