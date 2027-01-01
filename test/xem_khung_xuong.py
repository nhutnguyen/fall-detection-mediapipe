"""
Xem khung hinh va khung xuong MediaPipe tai mot thoi diem cua video. Chi hien cua so, khong luu file.

  python test/xem_khung_xuong.py "GMDCSA24/Subject 2/Fall/23.mp4" 6
  python test/xem_khung_xuong.py https://vi-du.com/video.mp4 2.5     # link truc tiep toi tep video

Phim:  phai / trai (hoac d / a) = toi / lui 1 khung     cach = phat / dung     q hoac Esc = thoat
"""
import sys
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT_PATH = Path(__file__).resolve().parent.parent     # thu muc BaiTap01

# ===== CAU HINH =====
VIDEO = str(ROOT_PATH / 'GMDCSA24/Subject 1/Fall/10.mp4')    # dung khi khong truyen tham so
GIAY = 0.0
CAO_HIEN = 540          # chieu cao moi khung tren man hinh (pixel)
RONG_TOI_DA = 1500      # chieu rong toi da cua ca cua so
CHAY_DA = 1.0           # chay Pose truoc thoi diem can xem bao nhieu giay, de theo vet on dinh
NHO_LUI = 300           # lui lai duoc toi da bao nhieu khung
# ====================

# Ma phim mui ten cua cv2.waitKeyEx, theo thu tu: macOS, Linux, Windows
MUI_TEN_TRAI = (63234, 65361, 2424832)
MUI_TEN_PHAI = (63235, 65363, 2555904)

DIEM_CHINH = {11: 'vai T', 12: 'vai P', 23: 'hong T', 24: 'hong P'}     # cac diem luat te nga dung
mp_pose = mp.solutions.pose


def ve_xuong(anh, lm):
    h, w = anh.shape[:2]
    p = [(int(d.x * w), int(d.y * h)) for d in lm]
    for a, b in mp_pose.POSE_CONNECTIONS:
        cv2.line(anh, p[a], p[b], (0, 220, 0), 2, cv2.LINE_AA)
    for i, q in enumerate(p):
        cv2.circle(anh, q, 6 if i in DIEM_CHINH else 3, (0, 0, 255) if i in DIEM_CHINH else (255, 255, 255), -1, cv2.LINE_AA)
    return p


def dung_view(frame, lm, k, fps):
    """Trai: khung hinh + khung xuong. Phai: chi khung xuong, kem so thu tu diem va so lieu."""
    h, w = frame.shape[:2]
    ti_le = min(CAO_HIEN / h, RONG_TOI_DA / 2 / w)
    trai = cv2.resize(frame, (int(w * ti_le), int(h * ti_le)))
    phai = np.zeros_like(trai)
    chu = [f'{k / fps:.2f} giay   khung {k}']
    if lm:
        ve_xuong(trai, lm)
        p = ve_xuong(phai, lm)
        for i, ten in DIEM_CHINH.items():
            cv2.putText(phai, f'{i} {ten}', (p[i][0] + 8, p[i][1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        chu += [f'y vai (11) = {lm[11].y:.3f}', f'y hong (23) = {lm[23].y:.3f}',
                f'vai-hong = {abs(lm[11].y - lm[23].y):.3f}']
    else:
        chu.append('KHONG THAY NGUOI')
    for i, c in enumerate(chu):
        cv2.putText(phai, c, (12, 26 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.hstack([trai, phai])


def xem(video, giay):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f'Khong mo duoc video: {video}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    dich = int(giay * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, dich - int(CHAY_DA * fps)))
    k = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1       # so thu tu khung vua doc
    nho, vi_tri, phat, cua_so = deque(maxlen=NHO_LUI), -1, False, 'Khung xuong (phai/trai: toi/lui, cach: phat, q: thoat)'

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        def doc_tiep():
            nonlocal k
            ok, frame = cap.read()
            if not ok:
                return False
            k += 1
            kq = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).pose_landmarks
            nho.append(dung_view(frame, kq.landmark if kq else None, k, fps))
            return True

        while k < dich:
            if not doc_tiep():
                raise SystemExit(f'Video chi dai khoang {(k + 1) / fps:.1f} giay, khong co giay {giay}')

        while True:
            cv2.imshow(cua_so, nho[vi_tri])                      # vi_tri = -1 la khung moi nhat
            ma = cv2.waitKeyEx(max(1, int(1000 / fps)) if phat else 50)      # waitKeyEx moi nhan du ma phim mui ten
            phim = ma & 0xFF
            if phim in (ord('q'), 27) or cv2.getWindowProperty(cua_so, cv2.WND_PROP_VISIBLE) < 1:
                break
            if phim == ord(' '):
                phat = not phat
            elif phim == ord('a') or ma in MUI_TEN_TRAI:
                phat, vi_tri = False, max(-len(nho), vi_tri - 1)
            if phim == ord('d') or ma in MUI_TEN_PHAI or phat:
                if vi_tri < -1:
                    vi_tri += 1
                elif not doc_tiep():
                    phat = False                                 # het video
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    xem(sys.argv[1] if len(sys.argv) > 1 else VIDEO, float(sys.argv[2]) if len(sys.argv) > 2 else GIAY)
