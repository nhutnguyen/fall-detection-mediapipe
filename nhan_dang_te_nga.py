"""
Gio tay, cui nguoi (code slide 59-63) + te nga (phan mo rong).

  python nhan_dang_te_nga.py                 # camera, bam q de dung
  python nhan_dang_te_nga.py video_vao.mp4   # luu ra video_ra.mp4
  data https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos
Cai dat (Python 3.10 - 3.12):  pip install mediapipe==0.10.21 opencv-python
"""
import statistics
import sys
import time

import cv2
import mediapipe as mp

# ===== CAU HINH =====
CAMERA_SO = 0
TEP_RA = 'video_ra.mp4'
SO_KHUNG_DO = 30        # dung thang bao nhieu khung dau de do KC_DUNG_THANG
CUA_SO_NGA = 0.7        # hong phai ha nhanh trong bao nhieu giay
HONG_HA = 0.5           # hong ha it nhat bao nhieu lan KC_DUNG_THANG
NHO_MOI_KHUNG = False   # True = ban sua: nho vi tri hong ca khi than da gap (bat them ca nga, bao nham hon)
NAM_YEN = 2.0           # khong day trong bao nhieu giay thi bao TE NGA
# ====================

# ---------- SLIDE 61: luat gio tay (nguyen van) ----------
L_SH, R_SH, L_WR, R_WR = 11, 12, 15, 16
NGUONG = 0.05


def gio_tay(lm):
    trai = lm[L_WR].y < lm[L_SH].y - NGUONG
    phai = lm[R_WR].y < lm[R_SH].y - NGUONG
    return trai or phai


# ---------- SLIDE 62: luat cui nguoi (nguyen van) ----------
L_HIP, R_HIP = 23, 24
KC_DUNG_THANG = 0.30    # gia tri tam; duoc do lai tren chinh video (bai hoc slide 64)


def cui_nguoi(lm):
    kc = abs(lm[L_SH].y - lm[L_HIP].y)
    return kc < 0.7 * KC_DUNG_THANG


# ---------- Luat te nga: dung lai cui_nguoi(), them yeu to thoi gian ----------
class TeNga:
    def __init__(self):
        self.luc_dung = []      # (giay, y cua hong) khi than con thang
        self.bat_dau = None     # thoi diem nghi te nga

    def __call__(self, lm, t):
        hong = (lm[L_HIP].y + lm[R_HIP].y) / 2
        self.luc_dung = [(s, y) for s, y in self.luc_dung if t - s <= CUA_SO_NGA]
        if NHO_MOI_KHUNG or not cui_nguoi(lm):  # ghi nho vi tri hong
            self.luc_dung.append((t, hong))
        if not cui_nguoi(lm):                   # than thang: huy nghi ngo
            self.bat_dau = None
            return ''
        if self.bat_dau is None:            # than gap/nam: hong co ha dot ngot khong?
            if any(hong - y > HONG_HA * KC_DUNG_THANG for _, y in self.luc_dung):
                self.bat_dau = t
        if self.bat_dau is None:
            return ''
        return 'TE NGA' if t - self.bat_dau >= NAM_YEN else 'NGHI TE NGA'


def main():
    global KC_DUNG_THANG
    la_camera = len(sys.argv) < 2

    # ---------- SLIDE 59: mo video, khoi tao Pose ----------
    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(CAMERA_SO if la_camera else sys.argv[1])
    if not cap.isOpened():
        raise SystemExit('Khong mo duoc camera/video')

    # ---------- SLIDE 63: tao VideoWriter ----------
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(3)), int(cap.get(4))
    ghi_video = None if la_camera else cv2.VideoWriter(
        TEP_RA, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    te_nga, mau_do, k, truoc = TeNga(), [], 0, None

    # ---------- SLIDE 60: chay pose tren tung khung hinh ----------
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        t = time.monotonic() if la_camera else k / fps
        k += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)
        nhan = ''
        if result.pose_landmarks:
            lm = result.pose_landmarks.landmark  # 33 diem, toa do 0-1
            if len(mau_do) < SO_KHUNG_DO:        # tu do KC_DUNG_THANG
                mau_do.append(abs(lm[L_SH].y - lm[L_HIP].y))
                nhan = 'DUNG THANG DE DO'
                if len(mau_do) == SO_KHUNG_DO:
                    KC_DUNG_THANG = statistics.median(mau_do)
                    print(f'KC_DUNG_THANG = {KC_DUNG_THANG:.3f}')
            else:
                # te nga xet truoc, vi nguoi dang nam cung thoa cui_nguoi()
                nhan = te_nga(lm, t) or (
                    'GIO TAY' if gio_tay(lm) else ('CUI NGUOI' if cui_nguoi(lm) else ''))

        # Red: te nga, Orange: nghi te nga, Green: con lai (mau theo thu tu BGR)
        mau = {'TE NGA': (0, 0, 255), 'NGHI TE NGA': (0, 165, 255)}.get(nhan, (0, 200, 0))
        if result.pose_landmarks:
            mp_draw.draw_landmarks(
                frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_draw.DrawingSpec(color=mau, thickness=2, circle_radius=3),
                connection_drawing_spec=mp_draw.DrawingSpec(color=mau, thickness=2))

        if nhan != truoc:
            print(time.strftime('%H:%M:%S') if la_camera else f'{t:6.2f}s', nhan or '-')
            truoc = nhan
        cv2.putText(frame, nhan, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, mau, 2)
        if la_camera:
            cv2.imshow('Te nga (q: thoat)', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        else:
            ghi_video.write(frame)

    cap.release()
    pose.close()
    if ghi_video:
        ghi_video.release()
        print('Da luu', TEP_RA)
    else:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
