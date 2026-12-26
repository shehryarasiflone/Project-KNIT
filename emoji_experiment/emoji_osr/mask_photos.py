"""Black out everything outside the displayed board sheet in each photo (the room behind the monitor), using the
sheet's 4 markers. The board, the markers and the photo's real perspective, lighting and blur are kept, so scores
are unchanged. Writes to <out>; the originals are left alone.

    .venv/bin/python emoji_osr/mask_photos.py emoji_runs/photos/A emoji_runs/photos_masked/A
"""
import os
import sys

import cv2
import numpy as np

PH_W, PH_H, PH_MK = 1600, 1000, 90
PH_MK_POS = [(320, 20), (1190, 20), (1190, 890), (320, 890)]        # as in board_osr.py
DET = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250), cv2.aruco.DetectorParameters())

src_dir, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
for f in sorted(os.listdir(src_dir)):
    if not f.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue
    im = cv2.imread(os.path.join(src_dir, f))
    corners, ids, _ = DET.detectMarkers(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    if ids is None:
        print(f'{f}: no markers, NOT written (check it by hand)')
        continue
    ids = ids.ravel()
    b = np.bincount(ids // 4).argmax()
    src, dst = [], []
    for c, i in zip(corners, ids):
        if i // 4 == b:
            mx, my = PH_MK_POS[i % 4]
            src += list(c.reshape(4, 2))
            dst += [(mx, my), (mx + PH_MK, my), (mx + PH_MK, my + PH_MK), (mx, my + PH_MK)]
    if len(src) < 8:
        print(f'{f}: only {len(src) // 4} marker(s), NOT written (check it by hand)')
        continue
    Hm, _ = cv2.findHomography(np.float32(dst), np.float32(src), cv2.RANSAC, 5.0)   # sheet -> photo
    quad = cv2.perspectiveTransform(np.float32([[[0, 0], [PH_W, 0], [PH_W, PH_H], [0, PH_H]]]), Hm)[0]
    mask = np.zeros(im.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 255)
    im[mask == 0] = 0
    cv2.imwrite(os.path.join(out_dir, f), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f'{f}: board {b}, kept {100 * (mask > 0).mean():.0f}% of the frame')
