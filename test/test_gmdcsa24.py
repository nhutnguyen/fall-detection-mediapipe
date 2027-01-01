"""
Test nhan_dang_te_nga.py tren toan bo thu muc GMDCSA24 va xuat so lieu.
Chay tai thu muc BaiTap01:

  python test/test_gmdcsa24.py                        # dung thu muc BaiTap01/GMDCSA24
  python test/test_gmdcsa24.py /duong/dan/GMDCSA24    # thu muc khac
  python test/test_gmdcsa24.py --lam-moi              # trich lai khung xuong tu dau

Ket qua trong ket_qua_test/:
  chi_tiet.csv   moi dong 1 clip: nhan that, ket qua doan, luc bao dong
  tong_hop.csv   TP, FN, FP, TN va cac do do: tong, tung nguoi, tung kieu nga
"""
import csv
import re
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT_PATH = Path(__file__).resolve().parent.parent     # thu muc BaiTap01
sys.path.insert(0, str(ROOT_PATH))                     # de tim thay nhan_dang_te_nga.py o thu muc cha
import nhan_dang_te_nga as m

# ===== CAU HINH =====
DU_LIEU = ROOT_PATH / 'GMDCSA24'
THU_MUC_RA = ROOT_PATH / 'ket_qua_test'
SO_TIEN_TRINH = 4                    # so clip xu ly cung luc; giam neu may cham hoac nong
BAN = {'ban_dau': False, 'ban_sua': True}   # ten -> gia tri NHO_MOI_KHUNG
# ====================


class Diem:
    def __init__(self, x, y):
        self.x, self.y = float(x), float(y)


def trich_khung_xuong(viec):
    """Chay MediaPipe Pose tren 1 clip. Tra ve (so khung, so giay xu ly); da co san thi (0, 0)."""
    tep, luu = viec
    if luu.exists():
        return 0, 0.0
    cap, ds, t0 = cv2.VideoCapture(str(tep)), [], time.time()
    if not cap.isOpened():
        raise RuntimeError(f'Khong mo duoc {tep}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    with mp.solutions.pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            kq = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).pose_landmarks
            ds.append([(d.x, d.y) for d in kq.landmark] if kq else np.full((33, 2), np.nan))
    cap.release()
    tam = luu.with_suffix('.tam.npz')
    np.savez_compressed(tam, a=np.array(ds, 'f4'), fps=fps)
    tam.replace(luu)                 # dung giua chung thi khong de lai tep hong
    return len(ds), time.time() - t0


def doan(a, fps, nho_moi_khung):
    """Chay luat theo dung trinh tu trong main(). Tra ve (giay NGHI, giay TE NGA), None neu khong co."""
    m.NHO_MOI_KHUNG = nho_moi_khung
    luat, mau, nghi = m.TeNga(), [], None
    for k, khung in enumerate(a):
        if np.isnan(khung[0, 0]):
            continue
        lm = [Diem(*d) for d in khung]
        if len(mau) < m.SO_KHUNG_DO:
            mau.append(abs(lm[m.L_SH].y - lm[m.L_HIP].y))
            if len(mau) == m.SO_KHUNG_DO:
                m.KC_DUNG_THANG = statistics.median(mau)
            continue
        nhan = luat(lm, k / fps)
        if nhan and nghi is None:
            nghi = k / fps
        if nhan == 'TE NGA':
            return nghi, k / fps
    return nghi, None


def doc_mo_ta(thu_muc):
    """Doc cac tep Fall.csv, ADL.csv -> {(nguoi, loai, tep): cac cot mo ta}."""
    ra = {}
    for f in Path(thu_muc).glob('Subject */*.csv'):
        with open(f, encoding='utf-8-sig', newline='') as fp:
            for r in csv.reader(fp):
                if r and r[0].strip().lower().endswith('.mp4'):
                    ra[f.parent.name, f.stem, r[0].strip().lower()] = [x.strip() for x in r[1:]]
    return ra


def kieu_nga(lop, het_do):
    """Xep clip nga theo tinh huong, dua vao cot nhan co moc thoi gian. Tra ve (kieu, giay bat dau nga)."""
    x = re.search(r'Fall\w*\s*\(\w+\)?\s*\[\s*([\d.]+)', lop)
    bat_dau = float(x.group(1)) if x else None
    if bat_dau is not None and bat_dau < het_do:
        return 'nga truoc khi do xong', bat_dau
    if re.search('sitting', lop, re.I) and not re.search('standing|walking', lop, re.I):
        return 'nga khi dang ngoi', bat_dau
    return 'nga khi dang dung/di', bat_dau


def do_do(ds, ban):
    """TP, FN, FP, TN va cac ti le (None neu khong tinh duoc)."""
    tp = sum(r['nga'] and r[ban] for r in ds)
    fn = sum(r['nga'] and not r[ban] for r in ds)
    fp = sum(not r['nga'] and r[ban] for r in ds)
    tn = len(ds) - tp - fn - fp
    chia = lambda a, b: a / b if b else None
    du = tp + fn and tn + fp         # nhom chi co clip nga thi chi do nhay co nghia
    return dict(TP=tp, FN=fn, FP=fp, TN=tn, do_dung=chia(tp + tn, len(ds)) if du else None,
                do_nhay=chia(tp, tp + fn), do_dac_hieu=chia(tn, tn + fp),
                do_chinh_xac=chia(tp, tp + fp) if du else None,
                F1=chia(2 * tp, 2 * tp + fp + fn) if du else None)


def chay_test(thu_muc=DU_LIEU, lam_moi=False):
    """Chay toan bo clip, ghi 2 tep CSV, tra ve (chi tiet, tong hop)."""
    thu_muc = Path(thu_muc)
    tep = sorted(f for f in thu_muc.glob('Subject */*/*.mp4') if f.parent.name in ('Fall', 'ADL'))
    if not tep:
        raise SystemExit(f'Khong thay clip trong {thu_muc}')
    nho = THU_MUC_RA / 'khung_xuong'
    nho.mkdir(parents=True, exist_ok=True)
    viec = [(f, nho / ('_'.join(f.parts[-3:]).replace(' ', '') + '.npz')) for f in tep]
    if lam_moi:
        for _, luu in viec:
            if luu.exists():
                luu.unlink()

    khung, giay, t0 = 0, 0.0, time.time()
    with ProcessPoolExecutor(SO_TIEN_TRINH) as ex:
        for i, (k, g) in enumerate(ex.map(trich_khung_xuong, viec), 1):
            khung, giay = khung + k, giay + g
            if k and i % 10 == 0:
                print(f'  {i}/{len(viec)} clip ({time.time() - t0:.0f} giay)', flush=True)
    if khung:
        print(f'Trich {khung} khung: {khung / giay:.1f} khung/giay moi tien trinh, '
              f'{khung / (time.time() - t0):.1f} khung/giay tong ({SO_TIEN_TRINH} tien trinh)')

    mo_ta, ds = doc_mo_ta(thu_muc), []
    for f, luu in viec:
        d = np.load(luu)
        a, fps = d['a'], float(d['fps'])
        nguoi, loai = f.parts[-3], f.parts[-2]
        cot = mo_ta.get((nguoi, loai, f.name.lower()), [])
        thay = np.where(~np.isnan(a[:, 0, 0]))[0]
        het_do = thay[m.SO_KHUNG_DO - 1] / fps if len(thay) >= m.SO_KHUNG_DO else float('inf')
        kieu, bat_dau = kieu_nga(cot[-1] if cot else '', het_do) if loai == 'Fall' else ('sinh hoat', None)
        r = dict(nguoi=nguoi, loai=loai, tep=f.name, nga=loai == 'Fall', kieu=kieu, giay_clip=len(a) / fps,
                 ti_le_thay_nguoi=len(thay) / max(1, len(a)), bat_dau_nga=bat_dau)
        for ban, gia_tri in BAN.items():
            nghi, bao = doan(a, fps, gia_tri)
            r[ban], r[ban + '_giay_nghi'], r[ban + '_giay_bao'] = bao is not None, nghi, bao
        r['mo_ta'] = cot[-2] if len(cot) > 1 else ''
        ds.append(r)

    nhom = [('tat ca', ds)]
    nhom += [(s, [r for r in ds if r['nguoi'] == s]) for s in sorted({r['nguoi'] for r in ds})]
    nhom += [(k, [r for r in ds if r['kieu'] == k]) for k in sorted({r['kieu'] for r in ds if r['nga']})]
    tong = [dict(ban=ban, nhom=ten, so_clip=len(x), **do_do(x, ban)) for ban in BAN for ten, x in nhom]

    tron = lambda v: '' if v is None else round(v, 4) if isinstance(v, float) else int(v) if isinstance(v, bool) else v
    for ten, bang in (('chi_tiet.csv', ds), ('tong_hop.csv', tong)):
        with open(THU_MUC_RA / ten, 'w', newline='', encoding='utf-8-sig') as fp:
            w = csv.DictWriter(fp, bang[0].keys())
            w.writeheader()
            w.writerows({k: tron(v) for k, v in r.items()} for r in bang)
    return ds, tong


def test_gmdcsa24():
    """Cho pytest: du lieu du, so lieu khop nhau. Khong dat nguong cho do chinh xac."""
    ds, tong = chay_test()
    assert sum(r['nga'] for r in ds) == 79 and sum(not r['nga'] for r in ds) == 81, 'Bo du lieu thieu clip'
    assert all(r['mo_ta'] for r in ds), 'Co clip khong co dong mo ta trong CSV'
    for r in tong:
        assert r['TP'] + r['FN'] + r['FP'] + r['TN'] == r['so_clip']
    for r in ds:
        for ban in BAN:
            assert not r[ban] or r[ban + '_giay_bao'] - r[ban + '_giay_nghi'] >= m.NAM_YEN - 1e-6


def main():
    doi_so = [x for x in sys.argv[1:] if x != '--lam-moi']
    ds, tong = chay_test(doi_so[0] if doi_so else DU_LIEU, '--lam-moi' in sys.argv)
    pt = lambda v: '     -' if v is None else f'{v:6.1%}'
    for ban in BAN:
        print(f'\n=== {ban} ===')
        print(f'{"nhom":24s}{"clip":>5s}{"TP":>4s}{"FN":>4s}{"FP":>4s}{"TN":>4s}   dung   nhay dachieu chinhxac    F1')
        for r in tong:
            if r['ban'] == ban:
                print(f'{r["nhom"]:24s}{r["so_clip"]:5d}{r["TP"]:4d}{r["FN"]:4d}{r["FP"]:4d}{r["TN"]:4d} {pt(r["do_dung"])} '
                      f'{pt(r["do_nhay"])} {pt(r["do_dac_hieu"])}  {pt(r["do_chinh_xac"])} {pt(r["F1"])}')
        tre = [r[ban + '_giay_bao'] - r['bat_dau_nga'] for r in ds if r['nga'] and r[ban] and r['bat_dau_nga'] is not None]
        if tre:
            print(f'Do tre tu luc bat dau nga: trung vi {statistics.median(tre):.2f} giay ({len(tre)} clip)')
        print('Bao nham:', '; '.join(f'{r["nguoi"]}/{r["tep"]} ({r["mo_ta"]})' for r in ds if r[ban] and not r['nga']) or 'khong')
    print('\nDa luu', THU_MUC_RA / 'chi_tiet.csv', 'va tong_hop.csv')


if __name__ == '__main__':
    main()
