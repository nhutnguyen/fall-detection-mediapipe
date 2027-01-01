"""
Phat hien te nga cho NHIEU NGUOI, chi dung MediaPipe (Tasks API PoseLandmarker).

  python test/te_nga_nhieu_nguoi.py                 # camera, bam q de dung
  python test/te_nga_nhieu_nguoi.py video_vao.mp4   # luu ra video_ra.mp4

Cai dat (Python 3.10 - 3.12):  pip install mediapipe==0.10.21 opencv-python
"""
import math
import os
import sys
import time
import urllib.request
import zipfile
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

ROOT_PATH = Path(__file__).resolve().parent.parent     # thu muc BaiTap01

# ===== CAU HINH =====
CAMERA_SO = 0
TEP_RA = str(ROOT_PATH / 'video_ra.mp4')
SO_NGUOI = 6            # so nguoi toi da trong moi lan do
QUET_LAI = 10           # bao nhieu khung thi quet toan canh mot lan de tim nguoi moi
CHIA_O = 1              # 1 = o vuong bang chieu cao khung; 2 = o nho gap doi, cho nguoi o xa (cham hon)
TIN_CAY = 0.5           # tang neu nhan nham do vat thanh nguoi
CUA_SO_NGA = 0.7        # hong phai ha nhanh trong bao nhieu giay
HONG_HA = 0.5           # hong ha it nhat bao nhieu lan chieu dai than
NAM_YEN = 2.0           # khong day trong bao nhieu giay thi bao TE NGA
GIU_ID = 3.0            # mat dau bao nhieu giay thi xoa ID
MO_HINH = str(ROOT_PATH / 'pose_landmarker_full.task')
URL = ('https://storage.googleapis.com/mediapipe-models/pose_landmarker/'
       'pose_landmarker_full/float16/latest/pose_landmarker_full.task')
# ====================

L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24       # nhu slide 61-62
XUONG = [(c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS] \
    if hasattr(vision, 'PoseLandmarksConnections') else list(mp.solutions.pose.POSE_CONNECTIONS)


# ---------- PHAN 1: mo hinh ----------
def lay_mo_hinh():
    """Tai mo hinh cua Google; neu khong tai duoc thi dong goi tu mo hinh co san trong mediapipe."""
    if not os.path.exists(MO_HINH):
        try:
            print('Dang tai mo hinh...')
            urllib.request.urlretrieve(URL, MO_HINH + '.tam')
            os.replace(MO_HINH + '.tam', MO_HINH)
        except OSError as loi:
            print('Khong tai duoc:', loi, '-> dung mo hinh co san trong goi mediapipe')
            from mediapipe.tasks.python.metadata.metadata_writers import metadata_writer
            goc = os.path.join(os.path.dirname(mp.__file__), 'modules')
            with zipfile.ZipFile(MO_HINH, 'w') as z:
                for ten, tep, tb, lech in (
                        ('pose_detector.tflite', 'pose_detection/pose_detection.tflite', 127.5, 127.5),
                        ('pose_landmarks_detector.tflite', 'pose_landmark/pose_landmark_full.tflite', 0.0, 255.0)):
                    with open(os.path.join(goc, tep), 'rb') as f:
                        w = metadata_writer.MetadataWriter.create(bytearray(f.read()))
                    w.add_image_input([tb], [lech])
                    z.writestr(ten, bytes(w.populate()[0]))
    with open(MO_HINH, 'rb') as f:
        return f.read()


# ---------- PHAN 2: tim moi nguoi trong khung hinh ----------
def than(p):
    """Trung diem vai, trung diem hong, chieu dai than (pixel)."""
    vai, hong = (p[L_SH] + p[R_SH]) / 2, (p[L_HIP] + p[R_HIP]) / 2
    return vai, hong, float(np.linalg.norm(vai - hong))


def trung_nguoi(a, b):
    va, ha, da = than(a)
    vb, hb, db = than(b)
    return np.linalg.norm(va - vb) + np.linalg.norm(ha - hb) < 0.8 * max(da, db)


def chia_o(w, h):
    """Ca khung + cac o vuong chong nhau, moi o la (x1, y1, x2, y2)."""
    canh = max(1, min(w, h) // CHIA_O)

    def moc(dai):
        n = max(1, math.ceil((dai - canh) / (0.6 * canh)) + 1) if dai > canh else 1
        return [int(i * (dai - canh) / max(1, n - 1)) for i in range(n)]
    return [(0, 0, w, h)] + [(x, y, x + canh, y + canh) for y in moc(h) for x in moc(w)]


def quanh_nguoi(n, w, h):
    """O vuong quanh nguoi da biet, du rong cho ca luc dung lan luc nam."""
    nua = 3 * n.kc_dung
    x, y = n.hong
    return max(0, int(x - nua)), max(0, int(y - nua)), min(w, int(x + nua)), min(h, int(y + nua))


def tim_nguoi(bo_do, rgb, vung):
    """Do tren tung vung, bo nguoi bi trung. Tra ve list mang (33, 2) theo pixel."""
    h = rgb.shape[0]
    ung_vien = []
    for x1, y1, x2, y2 in vung:
        if min(x2 - x1, y2 - y1) < 30:
            continue
        anh = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb[y1:y2, x1:x2]))
        for lm in bo_do.detect(anh).pose_landmarks:
            tin = min(lm[i].visibility for i in (L_SH, R_SH, L_HIP, R_HIP))
            p = np.array([(d.x * (x2 - x1) + x1, d.y * (y2 - y1) + y1) for d in lm])
            _, hong, dai = than(p)
            if tin >= 0.5 and dai > 10 and 0 <= hong[1] <= h:
                ung_vien.append((np.mean([d.visibility for d in lm]), p))
    ra = []
    for _, p in sorted(ung_vien, key=lambda x: -x[0]):
        if not any(trung_nguoi(p, q) for q in ra):
            ra.append(p)
    return ra


# ---------- PHAN 3: moi nguoi mot bo nho rieng ----------
class Nguoi:
    def __init__(self, so):
        self.so, self.dai = so, deque(maxlen=50)
        self.luc_dung, self.bat_dau, self.so_lan = [], None, 0
        self.nhan = ''

    def cap_nhat(self, p, t):
        vai, hong, dai = than(p)
        self.p, self.hong, self.t = p, hong, t
        self.so_lan += 1
        self.dai.append(dai)
        self.kc_dung = float(np.percentile(self.dai, 80))   # thay KC_DUNG_THANG, tu do cho tung nguoi
        self.nhan = self.luat_te_nga(vai, hong, t)

    def luat_te_nga(self, vai, hong, t):
        self.luc_dung = [(s, y) for s, y in self.luc_dung if t - s <= CUA_SO_NGA]
        if abs(vai[1] - hong[1]) >= 0.7 * self.kc_dung:     # luat cui nguoi, slide 62
            self.luc_dung.append((t, hong[1]))
            self.bat_dau = None
            return ''
        if self.bat_dau is None and any(hong[1] - y > HONG_HA * self.kc_dung for _, y in self.luc_dung):
            self.bat_dau = t
        if self.bat_dau is None:
            return 'CUI NGUOI'
        return 'TE NGA' if t - self.bat_dau >= NAM_YEN else 'NGHI TE NGA'


class TheoDoi:
    """Ghep nguoi o khung nay voi ID cu theo khoang cach hong gan nhat."""

    def __init__(self):
        self.ds, self.dem = [], 0

    def __call__(self, cac_p, t):
        self.ds = [n for n in self.ds if t - n.t <= GIU_ID]
        cap = sorted((float(np.linalg.norm(than(p)[1] - n.hong)), i, j)
                     for i, p in enumerate(cac_p) for j, n in enumerate(self.ds))
        da_i, da_j = set(), set()
        for d, i, j in cap:
            if i in da_i or j in da_j or d > 1.5 * self.ds[j].kc_dung:
                continue
            da_i.add(i)
            da_j.add(j)
            self.ds[j].cap_nhat(cac_p[i], t)
        for i, p in enumerate(cac_p):
            if i not in da_i:
                self.dem += 1
                n = Nguoi(self.dem)
                n.cap_nhat(p, t)
                self.ds.append(n)
        return [n for n in self.ds if n.t == t and n.so_lan >= 5]   # bo nguoi chi thoang qua


# ---------- PHAN 4: vong lap doc - doan - ve ----------
def ve(frame, n):
    mau = {'TE NGA': (0, 0, 255), 'NGHI TE NGA': (0, 165, 255)}.get(n.nhan, (0, 200, 0))
    p = n.p.astype(int)
    for a, b in XUONG:
        cv2.line(frame, tuple(map(int, p[a])), tuple(map(int, p[b])), mau, 2, cv2.LINE_AA)
    x, y = int(p[:, 0].min()), max(25, int(p[:, 1].min()) - 12)
    cv2.putText(frame, f'ID{n.so} {n.nhan}', (max(0, x), y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, mau, 2, cv2.LINE_AA)


def main():
    la_camera = len(sys.argv) < 2
    cap = cv2.VideoCapture(CAMERA_SO if la_camera else sys.argv[1])
    if not cap.isOpened():
        raise SystemExit('Khong mo duoc camera/video')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(3)), int(cap.get(4))
    ghi = None if la_camera else cv2.VideoWriter(TEP_RA, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    tuy_chon = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=lay_mo_hinh()), num_poses=SO_NGUOI,
        min_pose_detection_confidence=TIN_CAY, min_pose_presence_confidence=TIN_CAY)
    o_quet = chia_o(w, h)
    theo_doi, nhan_cu, k, bat_dau = TheoDoi(), {}, 0, time.monotonic()

    with vision.PoseLandmarker.create_from_options(tuy_chon) as bo_do:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.monotonic() if la_camera else k / fps
            k += 1
            vung = [quanh_nguoi(n, w, h) for n in theo_doi.ds]
            if (k - 1) % QUET_LAI == 0:
                vung += o_quet
            nguoi = theo_doi(tim_nguoi(bo_do, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), vung), t)
            for n in nguoi:
                ve(frame, n)
                if n.nhan != nhan_cu.get(n.so):
                    print(time.strftime('%H:%M:%S') if la_camera else f'{t:6.2f}s', f'ID{n.so}', n.nhan or 'binh thuong')
                    nhan_cu[n.so] = n.nhan
            so_nga = sum(n.nhan == 'TE NGA' for n in nguoi)
            cv2.putText(frame, f'Nguoi: {len(nguoi)}  Te nga: {so_nga}', (15, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if so_nga else (255, 255, 255), 2, cv2.LINE_AA)
            if la_camera:
                cv2.imshow('Te nga nhieu nguoi (q: thoat)', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            else:
                ghi.write(frame)
    cap.release()
    print(f'{k / (time.monotonic() - bat_dau):.1f} khung hinh/giay')
    if ghi:
        ghi.release()
        print('Da luu', TEP_RA)
    else:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
