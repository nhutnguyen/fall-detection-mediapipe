from pathlib import Path

import numpy as np

ROOT_PATH = Path(__file__).resolve().parent.parent     # thu muc BaiTap01
FILE = ROOT_PATH / 'ket_qua_test' / 'khung_xuong' / 'Subject2_Fall_23.mp4.npz'
GIAY = 6

d = np.load(FILE)
a, fps = d['a'], float(d['fps'])
k = int(GIAY * fps)
print(a.shape, fps)
print(a[k])
print('vai trai :', a[k, 11])   # [x, y]
print('hong trai:', a[k, 23])