"""
Cac thi nghiem trong bao cao: vai tro tung buoc cua luat, ket qua tung nguoi, chon nguong cheo theo nguoi.
Chay test/test_gmdcsa24.py truoc (de co khung xuong), roi:  python test/thi_nghiem_te_nga.py
"""
import itertools
import re
from pathlib import Path

import numpy as np

ROOT_PATH = Path(__file__).resolve().parent.parent     # thu muc BaiTap01

# ===== CAU HINH =====
THU_MUC_LUU = ROOT_PATH / 'ket_qua_test' / 'khung_xuong'
NGUONG_HONG = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]   # cac gia tri HONG_HA de thu
NGUONG_YEN = [0.5, 1.0, 1.5, 2.0]                   # cac gia tri NAM_YEN (giay)
NGUONG_CUA_SO = [0.7, 1.0, 1.5]                     # cac gia tri CUA_SO_NGA (giay)
# ====================


def doc():
    ds = []
    for f in sorted(Path(THU_MUC_LUU).glob('*.npz')):
        d = np.load(f)
        a, fps = d['a'].astype(float), float(d['fps'])
        thay = np.where(~np.isnan(a[:, 0, 0]))[0]           # khung co nguoi
        ds.append(dict(nguoi=int(re.search(r'Subject(\d)', f.name).group(1)), nga='_Fall_' in f.name,
                       t=thay / fps,
                       kc=np.abs(a[thay, 11, 1] - a[thay, 23, 1]),
                       hong=(a[thay, 23, 1] + a[thay, 24, 1]) / 2))
    return ds


def te_nga(c, kieu='sua', hong_ha=0.5, nam_yen=2.0, cua_so=0.7):
    """kieu: 'gap' = chi than gap; 'dau' = ban dau; 'sua' = nho hong o moi khung."""
    if len(c['kc']) <= 30:
        return False
    dung, nho, bat_dau = np.median(c['kc'][:30]), [], None
    for t, kc, hong in zip(c['t'][30:], c['kc'][30:], c['hong'][30:]):
        gap = kc < 0.7 * dung
        nho = [(s, y) for s, y in nho if t - s <= cua_so]
        if kieu != 'dau' or not gap:
            nho.append((t, hong))
        if not gap:
            bat_dau = None
            continue
        if bat_dau is None and (kieu == 'gap' or any(hong - y > hong_ha * dung for _, y in nho)):
            bat_dau = t
        if bat_dau is not None and t - bat_dau >= nam_yen:
            return True
    return False


def dem(clip, doan):
    tp = sum(c['nga'] and d for c, d in zip(clip, doan))
    fp = sum(d and not c['nga'] for c, d in zip(clip, doan))
    p = sum(c['nga'] for c in clip)
    return tp, p - tp, fp, len(clip) - p - fp


def f1(k):
    return 2 * k[0] / max(1, 2 * k[0] + k[1] + k[2])


def in_ra(ten, k):
    tp, fn, fp, tn = k
    print(f'{ten:34s} do nhay {tp / (tp + fn):.1%} ({tp}/{tp + fn})  '
          f'do dac hieu {tn / (tn + fp):.1%} ({tn}/{tn + fp})  F1 {f1(k):.1%}')


def main():
    clip = doc()
    if not clip:
        raise SystemExit('Chua co khung xuong: chay test/test_gmdcsa24.py truoc')
    print(len(clip), 'clip\n')
    for ten, kieu in (('Chi than gap 2 giay', 'gap'), ('Du ba buoc, ban dau', 'dau'), ('Du ba buoc, ban sua', 'sua')):
        in_ra(ten, dem(clip, [te_nga(c, kieu) for c in clip]))

    luoi = list(itertools.product(NGUONG_HONG, NGUONG_YEN, NGUONG_CUA_SO))
    kq = {g: [te_nga(c, 'sua', *g) for c in clip] for g in luoi}
    cheo = [None] * len(clip)
    print('\nChon nguong cheo (HONG_HA, NAM_YEN, CUA_SO_NGA):')
    for s in sorted({c['nguoi'] for c in clip}):
        hoc = [i for i, c in enumerate(clip) if c['nguoi'] != s]
        g = max(luoi, key=lambda g: f1(dem([clip[i] for i in hoc], [kq[g][i] for i in hoc])))
        for i, c in enumerate(clip):
            if c['nguoi'] == s:
                cheo[i] = kq[g][i]
        print(f'  nguoi {s}: {g}')
    in_ra('Ban sua, nguong chon cheo', dem(clip, cheo))

    print('\nBan sua, tung nguoi:')
    for s in sorted({c['nguoi'] for c in clip}):
        con = [c for c in clip if c['nguoi'] == s]
        in_ra(f'  nguoi {s}', dem(con, [te_nga(c) for c in con]))


if __name__ == '__main__':
    main()
