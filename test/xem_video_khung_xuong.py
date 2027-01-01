"""
Phat video kem khung xuong MediaPipe tren cua so, khong luu file. Dat canh xem_khung_xuong.py.

  python test/xem_video_khung_xuong.py "GMDCSA24/Subject 2/Fall/23.mp4"         # phat ca video
  python test/xem_video_khung_xuong.py "GMDCSA24/Subject 2/Fall/23.mp4" 3       # phat tu giay 3 den het
  python test/xem_video_khung_xuong.py "GMDCSA24/Subject 2/Fall/23.mp4" 3 6     # phat tu giay 3 den giay 6

Phim:  cach = dung / phat     d = toi 1 khung (khi dung)     r = phat lai     q hoac Esc = thoat
"""
import sys
import time

import cv2

from xem_khung_xuong import ROOT_PATH, dung_view, mp_pose

# ===== CAU HINH =====
VIDEO = str(ROOT_PATH / 'GMDCSA24/Subject 2/ADL/23.mp4')    # dung khi khong truyen tham so
TOC_DO = 1.0            # 0.5 = cham mot nua, 2.0 = nhanh gap doi
BO_KHUNG = True         # True = bo bot khung khi may khong kip, de giu dung toc do
# ====================

CUA_SO = 'Video khung xuong (cach: dung/phat, d: toi 1 khung, r: phat lai, q: thoat)'


def phat(video, tu=0.0, den=None):
    """Phat 1 luot. Tra ve True neu nguoi xem bam r (phat lai), False neu thoat."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f'Khong mo duoc video: {video}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    if tu > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(tu * fps))
    k = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1       # so thu tu khung vua doc
    cuoi = float('inf') if den is None else int(den * fps)
    dang_phat, het, hinh = True, False, None
    moc_gio, moc_khung = time.monotonic(), k

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        def doc_tiep():
            nonlocal k, hinh
            if k >= cuoi:
                return False
            ok, frame = cap.read()
            if not ok:
                return False
            k += 1
            kq = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).pose_landmarks
            hinh = dung_view(frame, kq.landmark if kq else None, k, fps)
            return True

        while True:
            cho = 30
            if dang_phat and not het:
                can_den = moc_khung + (time.monotonic() - moc_gio) * fps * TOC_DO    # khung dang le phai hien
                while BO_KHUNG and k + 1 < min(can_den - 1, cuoi) and cap.grab():
                    k += 1
                het = not doc_tiep()
                if hinh is None:
                    raise SystemExit(f'Khong co khung hinh nao tu giay {tu}: video ngan hon, hoac giay ket thuc nho hon')
                som = (k - moc_khung) / (fps * TOC_DO) - (time.monotonic() - moc_gio)
                cho = max(1, int(som * 1000))
            cv2.imshow(CUA_SO, hinh)
            phim = cv2.waitKey(cho) & 0xFF
            if phim in (ord('q'), 27) or cv2.getWindowProperty(CUA_SO, cv2.WND_PROP_VISIBLE) < 1:
                lai = False
                break
            if phim == ord('r'):
                lai = True
                break
            if phim == ord(' '):
                dang_phat = not dang_phat
                moc_gio, moc_khung = time.monotonic(), k        # tinh lai moc sau khi dung
            elif phim == ord('d') and not dang_phat:
                het = not doc_tiep()
    cap.release()
    return lai


def main():
    video = sys.argv[1] if len(sys.argv) > 1 else VIDEO
    tu = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    den = float(sys.argv[3]) if len(sys.argv) > 3 else None
    while phat(video, tu, den):
        pass
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
