"""
Nhan dang cam xuc khuon mat tu video.
Bai bao: Savchenko, Savchenko, Makarov, "Classifying Emotions and Engagement in
Online Learning Based on a Single Facial Expression Recognition Neural Network",
IEEE Transactions on Affective Computing, 13(4), 2022.
Mo hinh: thu vien EmotiEffLib cua tac gia (trong so da huan luyen tren AffectNet).

Cach dung:
  python cam_xuc.py video video_vao.mp4              # ve nhan len video, CSV, bieu do
  python cam_xuc.py video video_vao.mp4 --tap-trung  # them muc do tap trung (can tensorflow)
  python cam_xuc.py camera                           # doc truc tiep tu camera, bam q de dung
  python cam_xuc.py camera --tap-trung
  python cam_xuc.py video hop.mp4 --vung 680,130,580,220   # chi tim mat trong vung x,y,rong,cao
  python cam_xuc.py danhgia du_lieu                  # do chinh xac, ma tran nham lan

Cau truc thu muc danh gia (thu muc = nhan that, tien to ten tep = dieu kien quay):
  du_lieu/Happiness/thuong_01.mp4   du_lieu/Happiness/toi_01.mp4
  du_lieu/Anger/kinh_01.jpg         du_lieu/Neutral/nghieng_01.mp4
"""
import argparse
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # bot thong bao cua tensorflow
os.environ.setdefault("GLOG_minloglevel", "2")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import pandas as pd
from emotiefflib.facial_analysis import EmotiEffLibRecognizer

# ===================== CAU HINH (sua o day) =====================
TEN_MO_HINH = "enet_b0_8_best_vgaf"  # hoac enet_b0_8_best_afew, enet_b2_8
THU_MUC_RA = "ket_qua"
SO_MAT_TOI_DA = 10          # so nguoi toi da duoc theo doi
QUET_LAI = 10              # quet toan khung tim nguoi moi sau moi 10 khung
TIN_CAY_TIM_MAT = 0.6      # tang len neu bat nham hinh ve thanh mat nguoi
TI_LE_CO_MAT_TOI_THIEU = 0.05  # bo nguoi xuat hien duoi 5% so khung (thuong la bat nham)
LE_CAT_MAT = 0.10          # noi rong khung mat 10% moi phia
CUA_SO_LAM_MUOT = 15       # trung binh xac suat tren so khung nay (1 = tat)
SO_KHUNG_TRUNG_TINH = 30   # khung dau video, mat trung tinh, de hieu chinh luat cuoi
NGUONG_CUOI = 1.12         # luat AU12: mieng rong hon 12% so voi luc trung tinh
CAMERA_SO = 0              # 0 = camera mac dinh; may co nhieu camera thu 1, 2
CAMERA_RONG, CAMERA_CAO = 1280, 720
FPS_GHI_CAMERA = 20        # FPS cua video luu lai khi dung camera
LAT_GUONG = True           # hien camera nhu soi guong
BUOC_KHUNG_DANH_GIA = 5    # khi danh gia clip: lay 1 khung moi 5 khung
# ================================================================

NHAN = ["Anger", "Contempt", "Disgust", "Fear", "Happiness", "Neutral", "Sadness", "Surprise"]
VIET = dict(zip(NHAN, ["GIAN", "KHINH", "GHE TOM", "SO", "VUI", "TRUNG TINH", "BUON", "NGAC NHIEN"]))
DUOI_VIDEO = {".mp4", ".mov", ".avi", ".mkv"}
DUOI_ANH = {".jpg", ".jpeg", ".png"}


class TimMat:
    """Tim va theo doi nhieu mat, ke ca mat nho (vi du o webcam trong video hop truc tuyen).
    1. Quet: chia khung thanh cac o chong nhau de mat nho chiem ti le lon hon trong tung o.
    2. Moi nguoi: cat vung quanh vi tri gan nhat, phong to, roi chay Face Mesh."""

    def __init__(self, vung=None):
        self.vung = vung
        self.do_mat = mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=TIN_CAY_TIM_MAT)
        self.luoi = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1, min_detection_confidence=0.5)
        self.lam_moi()

    def lam_moi(self):
        self.nguoi, self.dem = {}, 0  # nguoi: so thu tu -> khung mat gan nhat

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.do_mat.close()
        self.luoi.close()

    def quet(self, rgb):
        h, w = rgb.shape[:2]
        vx, vy, vw, vh = self.vung or (0, 0, w, h)
        cac_o = [(vx, vy, vw, vh)]
        canh = max(vw, vh) // 3
        if canh >= 160:
            def vi_tri(dau, dai):
                n = max(1, int(np.ceil((dai - canh) / (canh / 2))) + 1)
                return np.linspace(dau, dau + max(0, dai - canh), n).astype(int)
            cac_o += [(x, y, canh, canh) for y in vi_tri(vy, vh) for x in vi_tri(vx, vw)]
        tim = []
        for x, y, rong, cao in cac_o:
            o = rgb[y:min(y + cao, vy + vh, h), x:min(x + rong, vx + vw, w)]
            if o.size == 0:
                continue
            oh, ow = o.shape[:2]
            for d in self.do_mat.process(np.ascontiguousarray(o)).detections or []:
                b = d.location_data.relative_bounding_box
                tim.append((d.score[0], (x + b.xmin * ow, y + b.ymin * oh,
                                         x + (b.xmin + b.width) * ow, y + (b.ymin + b.height) * oh)))
        giu = []
        for _, k in sorted(tim, key=lambda t: -t[0]):
            if not any(cung_mat(k, g) for g in giu):
                giu.append(k)
        return sorted(giu)  # trai sang phai

    def do_luoi(self, rgb, khung):
        """Phong to vung quanh mat, tra ve (khung mat, ti le mieng) hoac None."""
        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = khung
        cx, cy, nua = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)
        a, b = max(0, int(cx - nua)), max(0, int(cy - nua))
        o = rgb[b:min(h, int(cy + nua)), a:min(w, int(cx + nua))]
        if min(o.shape[:2]) < 20:
            return None
        phong = max(1.0, 384 / max(o.shape[:2]))
        lon = cv2.resize(o, None, fx=phong, fy=phong, interpolation=cv2.INTER_CUBIC)
        kq = self.luoi.process(lon).multi_face_landmarks
        if not kq:
            return None
        p = np.array([(d.x * o.shape[1] + a, d.y * o.shape[0] + b) for d in kq[0].landmark])
        (x1, y1), (x2, y2) = p.min(0), p.max(0)
        mx, my = LE_CAT_MAT * (x2 - x1), LE_CAT_MAT * (y2 - y1)
        x1, y1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
        x2, y2 = min(w, int(x2 + mx)), min(h, int(y2 + my))
        if x2 - x1 < 20 or y2 - y1 < 20:
            return None
        # 61, 291: hai khoe moi; 33, 263: hai duoi mat ngoai
        ti_le = np.linalg.norm(p[61] - p[291]) / (np.linalg.norm(p[33] - p[263]) + 1e-6)
        return (x1, y1, x2, y2), ti_le

    def __call__(self, rgb):
        """Tra ve {so nguoi: (khung mat, ti le mieng)}."""
        if self.dem % QUET_LAI == 0:
            for k in self.quet(rgb):
                cu = [n for n, g in self.nguoi.items() if cung_mat(k, g)]
                if cu:
                    continue
                if len(self.nguoi) < SO_MAT_TOI_DA:
                    if self.do_luoi(rgb, k):
                        self.nguoi[max(self.nguoi, default=0) + 1] = k
        self.dem += 1
        ra = {}
        for n, k in self.nguoi.items():
            m = self.do_luoi(rgb, k)
            if m and not any(cung_mat(m[0], v[0]) for v in ra.values()):
                ra[n] = m
                self.nguoi[n] = m[0]
        if not ra and len(self.nguoi) < SO_MAT_TOI_DA:
            # du phong: Face Mesh tren ca khung, bat duoc mat quay nghieng ma buoc quet bo sot
            x, y, rong, cao = self.vung or (0, 0, rgb.shape[1], rgb.shape[0])
            m = self.do_luoi(rgb, (x, y, x + rong, y + cao))
            if m:
                n = next((n for n, g in self.nguoi.items() if cung_mat(m[0], g)),
                         max(self.nguoi, default=0) + 1)
                ra[n] = m
                self.nguoi[n] = m[0]
        return ra


def cung_mat(a, b):
    """Hai khung cung mot nguoi neu tam cach nhau duoi mot be rong mat."""
    d = np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)
    return d < max(a[2] - a[0], b[2] - b[0])


def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def doan(fer, rgb, khung):
    """Tra ve (dac trung, xac suat 8 lop) cho mot khuon mat."""
    x1, y1, x2, y2 = khung
    dt = fer.extract_features(rgb[y1:y2, x1:x2].copy())
    _, diem = fer.classify_emotions(dt, logits=True)
    return dt[0], softmax(diem[:, :8])[0]


def so_lan_doi(nhan):
    nhan = [n for n in nhan if n]
    return sum(a != b for a, b in zip(nhan, nhan[1:]))


def mo_camera(so):
    # DirectShow mo camera nhanh hon tren Windows
    cap = cv2.VideoCapture(so, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_RONG)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_CAO)
    return cap


def chay_video(tep, tap_trung, camera=False, vung=None):
    """tep: duong dan video, hoac so thu tu camera khi camera=True."""
    ra = Path(THU_MUC_RA)
    ra.mkdir(exist_ok=True)
    ten = time.strftime("camera_%Y%m%d_%H%M%S") if camera else Path(tep).stem
    cap = mo_camera(tep) if camera else cv2.VideoCapture(str(tep))
    if not cap.isOpened():
        raise SystemExit(f"Khong mo duoc camera so {tep}. Dong ung dung dang dung camera, kiem tra "
                         "quyen camera cua he dieu hanh, hoac thu: python cam_xuc.py camera --so 1"
                         if camera else f"Khong mo duoc video: {tep}")
    fps = FPS_GHI_CAMERA if camera else cap.get(cv2.CAP_PROP_FPS) or 25
    cua_so = "Nhan dang cam xuc (q: dung, c: hieu chinh lai)"
    bat_dau, da_ghi = None, 0
    fer = EmotiEffLibRecognizer(engine="onnx", model_name=TEN_MO_HINH)
    ghi, hang = None, []
    dac_trung, lich_su, mau_trung_tinh = defaultdict(list), defaultdict(list), defaultdict(list)
    t_mat = t_cx = 0.0
    i = 0
    with TimMat(vung) as tim_mat:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if camera:
                bat_dau = bat_dau or time.perf_counter()
                giay = time.perf_counter() - bat_dau
                if LAT_GUONG:
                    frame = cv2.flip(frame, 1)
            else:
                giay = i / fps
            if ghi is None:
                h, w = frame.shape[:2]
                ghi = cv2.VideoWriter(str(ra / f"{ten}_nhan.mp4"),
                                      cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            t = time.perf_counter()
            cac_mat = tim_mat(rgb)
            t_mat += time.perf_counter() - t
            co = max(0.5, h / 720)
            luat = ""
            if not cac_mat:
                hang.append({"khung": i, "giay": giay, "nguoi": 0})
            for n, (khung, ti_le) in cac_mat.items():
                t = time.perf_counter()
                dt, xs = doan(fer, rgb, khung)
                t_cx += time.perf_counter() - t
                dac_trung[n].append(dt)
                lich_su[n].append(xs)
                if len(mau_trung_tinh[n]) < SO_KHUNG_TRUNG_TINH:
                    mau_trung_tinh[n].append(ti_le)
                muot = np.mean(lich_su[n][-CUA_SO_LAM_MUOT:], axis=0)
                luat = ""
                if len(mau_trung_tinh[n]) == SO_KHUNG_TRUNG_TINH:
                    luat = "VUI" if ti_le > NGUONG_CUOI * np.median(mau_trung_tinh[n]) else "KHONG"
                k = muot.argmax()
                x1, y1, x2, y2 = khung
                hang.append({"khung": i, "giay": giay, "nguoi": n, "nhan_tho": NHAN[xs.argmax()],
                             "nhan_muot": NHAN[k], "luat_cuoi": luat, "rong_mat": x2 - x1,
                             "ti_le_mieng": ti_le, **dict(zip(NHAN, xs))})
                chu = min(0.9 * co, max(0.5, (x2 - x1) / 200))
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), max(1, round(2 * chu)))
                cv2.putText(frame, f"P{n} {VIET[NHAN[k]]} {muot[k]:.2f}", (x1, max(int(28 * chu), y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, chu, (0, 0, 255), max(1, round(2 * chu)))
            i += 1
            if not camera:
                ghi.write(frame)
                continue
            # camera chay khong deu: lap hoac bo khung de video luu dung thoi gian that
            while da_ghi <= giay * fps:
                ghi.write(frame)
                da_ghi += 1
            dong_chu = f"{i / giay:.0f} FPS" if giay > 0 else ""
            if not cac_mat:
                dong_chu += "  KHONG THAY MAT"
            elif not luat:
                dong_chu += "  GIU MAT TRUNG TINH"
            elif len(cac_mat) == 1:
                dong_chu += f"  Luat AU12: {luat}"
            cv2.putText(frame, dong_chu, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8 * co, (0, 255, 255), max(1, round(2 * co)))
            cv2.imshow(cua_so, frame)
            phim = cv2.waitKey(1) & 0xFF
            if phim == ord("c"):
                mau_trung_tinh.clear()
            if phim in (ord("q"), 27) or cv2.getWindowProperty(cua_so, cv2.WND_PROP_VISIBLE) < 1:
                break
    cap.release()
    if camera:
        cv2.destroyAllWindows()
    if ghi is None:
        raise SystemExit("Khong doc duoc khung hinh nao.")
    ghi.release()
    df = pd.DataFrame(hang)
    dem = df[df.nguoi > 0].nguoi.value_counts().sort_index()
    bo = dem[dem < TI_LE_CO_MAT_TOI_THIEU * i].index
    df = df[~df.nguoi.isin(bo)]
    df.to_csv(ra / f"{ten}.csv", index=False)
    print(f"\n=== {ten}: {i} khung, "
          + (f"{giay:.1f} giay tu camera ===" if camera else f"{fps:.1f} FPS goc ==="))
    if len(bo):
        print(f"Bo qua vi xuat hien qua it: {', '.join(f'P{n}' for n in bo)}")
    if not (df.nguoi > 0).any():
        print("Khong tim thay mat nao. Thu giam TIN_CAY_TIM_MAT hoac dung --vung x,y,rong,cao.")
        return
    print(f"Tim mat            : {1000 * t_mat / i:.1f} ms/khung")
    print(f"Nhan cam xuc       : {1000 * t_cx / dem.sum():.1f} ms/mat")
    print(f"Toc do xu ly       : {i / (t_mat + t_cx):.1f} FPS (chua tinh doc/ghi video)")
    for n, d in df[df.nguoi > 0].groupby("nguoi"):
        bao_cao_nguoi(n, d, i, ra / f"{ten}_P{n}_dong_thoi_gian.png")
        if tap_trung:
            do_tap_trung(fer, np.array(dac_trung[n]))
    print(f"\nDa luu vao thu muc {ra}/")


def bao_cao_nguoi(n, d, tong, tep):
    print(f"\n--- P{n}: co mat {len(d)}/{tong} khung ({100 * len(d) / tong:.1f}%), "
          f"mat rong khoang {d.rong_mat.median():.0f} px ---")
    if d.rong_mat.median() < 80:
        print("Canh bao           : mat nho hon 80 px, ket qua kem tin cay")
    print(f"So lan doi nhan    : tho {so_lan_doi(d.nhan_tho)}, "
          f"lam muot {CUA_SO_LAM_MUOT} khung {so_lan_doi(d.nhan_muot)}")
    ti_le = (100 * d.nhan_muot.value_counts(normalize=True)).round(1)
    print("Ti le nhan         : " + ", ".join(f"{k} {v}%" for k, v in ti_le.items()))
    so = d[d.luat_cuoi != ""]
    if len(so):
        a, b = so.nhan_muot == "Happiness", so.luat_cuoi == "VUI"
        print(f"Mang vs luat AU12  : trung nhau {100 * (a == b).mean():.1f}% cua {len(so)} khung "
              f"| ca hai VUI {(a & b).sum()}, chi mang {(a & ~b).sum()}, chi luat {(~a & b).sum()}")
    ve_dong_thoi_gian(d, tep, n)


def do_tap_trung(fer, dac_trung):
    if len(dac_trung) <= 128:
        print("Tap trung: can hon 128 khung co mat.")
        return
    _, diem = fer.classify_engagement(dac_trung)
    tb = diem.mean(axis=0)
    print(f"Tap trung          : {'TAP TRUNG' if tb.argmax() else 'MAT TAP TRUNG'} "
          f"(diem mat tap trung {tb[0]:.2f}, tap trung {tb[1]:.2f}, {len(diem)} cua so 128 khung)")


def ve_dong_thoi_gian(d, tep, n):
    # moi cot = 1 khung; khung khong thay mat de trong
    bang = d.set_index("khung")[NHAN]
    bang = bang.reindex(range(bang.index[0], bang.index[-1] + 1)).to_numpy(float).T
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.set_facecolor("0.85")
    im = ax.imshow(bang, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest",
                   extent=[d.giay.iloc[0], d.giay.iloc[-1] + 1e-3, len(NHAN) - .5, -.5])
    ax.set_yticks(range(len(NHAN)), NHAN)
    ax.set_xlabel("Thời gian (giây)")
    ax.set_title(f"P{n}: xác suất cảm xúc theo thời gian (chưa làm mượt; xám: không thấy mặt)", loc="left", fontsize=11)
    fig.colorbar(im, label="Xác suất")
    fig.savefig(tep, dpi=150, bbox_inches="tight")
    plt.close(fig)


def doc_khung(tep):
    if tep.suffix.lower() in DUOI_ANH:
        # imdecode de doc duoc duong dan co dau tieng Viet tren Windows
        anh = cv2.imdecode(np.fromfile(str(tep), np.uint8), cv2.IMREAD_COLOR)
        return [] if anh is None else [anh]
    cap, khung, i = cv2.VideoCapture(str(tep)), [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % BUOC_KHUNG_DANH_GIA == 0:
            khung.append(f)
        i += 1
    cap.release()
    return khung


def danh_gia(thu_muc):
    from sklearn.metrics import classification_report, confusion_matrix
    ra = Path(THU_MUC_RA)
    ra.mkdir(exist_ok=True)
    fer = EmotiEffLibRecognizer(engine="onnx", model_name=TEN_MO_HINH)
    hang = []
    with TimMat() as tim_mat:
        for tm in sorted(p for p in Path(thu_muc).iterdir() if p.is_dir()):
            if tm.name not in NHAN:
                print(f"Bo qua thu muc '{tm.name}' (ten phai la mot trong {NHAN})")
                continue
            for tep in sorted(tm.iterdir()):
                if tep.suffix.lower() not in DUOI_VIDEO | DUOI_ANH:
                    continue
                xs = []
                tim_mat.lam_moi()
                for f in doc_khung(tep):
                    rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                    mat = tim_mat(rgb)
                    if mat:
                        lon = max((m[0] for m in mat.values()), key=lambda k: k[2] - k[0])
                        xs.append(doan(fer, rgb, lon)[1])
                tb = np.mean(xs, axis=0) if xs else None
                hang.append({"tep": f"{tm.name}/{tep.name}", "dieu_kien": tep.stem.split("_")[0],
                             "that": tm.name, "doan": NHAN[tb.argmax()] if xs else "KHONG THAY MAT",
                             "tin_cay": tb.max() if xs else np.nan, "so_khung_co_mat": len(xs)})
    if not hang:
        raise SystemExit("Khong co tep nao de danh gia.")
    df = pd.DataFrame(hang)
    df["dung"] = df.that == df.doan
    df.to_csv(ra / "danh_gia.csv", index=False)
    print(df.to_string(index=False))
    print(f"\nDo chinh xac: {df.dung.sum()}/{len(df)} = {100 * df.dung.mean():.1f}% "
          "(tep khong thay mat tinh la sai)")
    print("\nTheo dieu kien quay:")
    print(df.groupby("dieu_kien").dung.agg(dung="sum", tong="count", ti_le="mean").round(3))
    co = df[df.doan.isin(NHAN)]
    if co.empty:
        return
    lop = [n for n in NHAN if n in set(co.that) | set(co.doan)]
    print("\n" + classification_report(co.that, co.doan, labels=lop, zero_division=0))
    cm = confusion_matrix(co.that, co.doan, labels=lop)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm, cmap="Blues")
    for a in range(len(lop)):
        for b in range(len(lop)):
            ax.text(b, a, cm[a, b], ha="center", va="center",
                    color="white" if cm[a, b] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(lop)), lop, rotation=45, ha="right")
    ax.set_yticks(range(len(lop)), lop)
    ax.set_xlabel("Mô hình đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_title("Ma trận nhầm lẫn (số tệp)", loc="left", fontsize=11)
    fig.savefig(ra / "ma_tran_nham_lan.png", dpi=150, bbox_inches="tight")
    print(f"Da luu vao thu muc {ra}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Nhan dang cam xuc khuon mat")
    con = ap.add_subparsers(dest="lenh", required=True)
    v = con.add_parser("video")
    v.add_argument("tep")
    v.add_argument("--tap-trung", action="store_true")
    v.add_argument("--vung", type=lambda t: tuple(int(x) for x in t.split(",")),
                   help="chi tim mat trong vung x,y,rong,cao (pixel)")
    c = con.add_parser("camera")
    c.add_argument("--so", type=int, default=CAMERA_SO, help="so thu tu camera")
    c.add_argument("--tap-trung", action="store_true")
    d = con.add_parser("danhgia")
    d.add_argument("thu_muc")
    a = ap.parse_args()
    if a.lenh == "video":
        if a.vung and (len(a.vung) != 4 or min(a.vung[:2]) < 0 or min(a.vung[2:]) <= 0):
            ap.error("--vung can 4 so khong am: x,y,rong,cao")
        chay_video(a.tep, a.tap_trung, vung=a.vung)
    elif a.lenh == "camera":
        chay_video(a.so, a.tap_trung, camera=True)
    else:
        danh_gia(a.thu_muc)
