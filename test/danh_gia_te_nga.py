"""
Do nhan_dang_te_nga.py tren bo GMDCSA-24 (79 clip nga, 81 clip sinh hoat).
  chạy từ thư mục gốc:
    git clone --depth 1 https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos.git GMDCSA24
    python test/danh_gia_te_nga.py

Lan dau trich khung xuong (khoang 20 phut tren CPU) va luu lai; cac lan sau chi mat vai chuc giay.
"""
import statistics
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT_PATH  = Path(__file__).resolve().parent.parent     # thu muc BaiTap01
sys.path.insert(0, str(ROOT_PATH))                     # de tim thay nhan_dang_te_nga.py o thu muc cha
import nhan_dang_te_nga as m

# ===== CAU HINH =====
DU_LIEU = ROOT_PATH / 'GMDCSA24'
THU_MUC_LUU = ROOT_PATH / 'ket_qua_test' / 'khung_xuong'      # dung chung voi test_gmdcsa24.py
# ====================


class Diem:
    def __init__(self, x, y):
        self.x, self.y = float(x), float(y)


def trich(tep, luu):
    """Chay MediaPipe Pose tren 1 clip, luu (x, y) cua 33 diem; khung khong thay nguoi = NaN."""
    cap, ds = cv2.VideoCapture(str(tep)), []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    with mp.solutions.pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            kq = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).pose_landmarks
            ds.append([(d.x, d.y) for d in kq.landmark] if kq else np.full((33, 2), np.nan))
    np.savez_compressed(luu, a=np.array(ds, 'f4'), fps=fps)


def co_te_nga(a, fps):
    """Lap lai dung trinh tu trong main(): do KC_DUNG_THANG roi moi xet luat."""
    te_nga, mau = m.TeNga(), []
    for k, khung in enumerate(a):
        if np.isnan(khung[0, 0]):
            continue
        lm = [Diem(*d[:2]) for d in khung]
        if len(mau) < m.SO_KHUNG_DO:
            mau.append(abs(lm[m.L_SH].y - lm[m.L_HIP].y))
            if len(mau) == m.SO_KHUNG_DO:
                m.KC_DUNG_THANG = statistics.median(mau)
            continue
        if te_nga(lm, k / fps) == 'TE NGA':
            return True
    return False


def main():
    tep = sorted(Path(DU_LIEU).glob('Subject */*/*.mp4'))
    if not tep:
        raise SystemExit(f'Khong thay clip trong {DU_LIEU}')
    Path(THU_MUC_LUU).mkdir(parents=True, exist_ok=True)
    clip, t0 = [], time.time()
    for i, f in enumerate(tep, 1):
        luu = Path(THU_MUC_LUU) / ('_'.join(f.parts[-3:]).replace(' ', '') + '.npz')
        if not luu.exists():
            trich(f, luu)
            print(f'{i}/{len(tep)} {f}  ({time.time() - t0:.0f}s)')
        d = np.load(luu)
        clip.append((f, f.parts[-2] == 'Fall', d['a'], float(d['fps'])))

    for ten, che_do in (('Luat ban dau', False), ('Sua bo nho hong', True)):
        m.NHO_MOI_KHUNG = che_do
        kq = [(f, nga, co_te_nga(a, fps)) for f, nga, a, fps in clip]
        tp = sum(n and d for _, n, d in kq)
        fn = sum(n and not d for _, n, d in kq)
        fp = sum(d and not n for _, n, d in kq)
        tn = len(kq) - tp - fn - fp
        print(f'\n{ten}: TP {tp}  FN {fn}  FP {fp}  TN {tn}')
        print(f'  dung {(tp + tn) / len(kq):.1%}  do nhay {tp / (tp + fn):.1%}  '
              f'do dac hieu {tn / (tn + fp):.1%}  F1 {2 * tp / (2 * tp + fp + fn):.1%}')
        print('  Bao nham:', ', '.join('/'.join(f.parts[-3:]) for f, n, d in kq if d and not n) or 'khong')


if __name__ == '__main__':
    main()
