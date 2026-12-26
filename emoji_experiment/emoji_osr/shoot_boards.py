"""Photograph the 40 photo boards automatically: the laptop shows each board full screen, the phone (wireless adb)
takes the picture, the photo is pulled back and checked for the board's 4 markers (retaken if they are not found).

One-time phone setup (Android 11+): Settings > Developer options > Wireless debugging > on, then
    adb pair <ip>:<pairing port>      (enter the 6-digit code shown on the phone)
    adb connect <ip>:<port>           (the port shown on the Wireless debugging screen, not the pairing one)

Rounds:
    .venv/bin/python emoji_osr/shoot_boards.py --round A                      # straight on, normal light
    .venv/bin/python emoji_osr/shoot_boards.py --round B --pause-every 10     # at an angle; pause to change light
In the board window: SPACE = start / continue, T = test shot (before starting), ESC = quit.
Photos land in emoji_runs/photos/<round>/; the phone keeps its copies.
"""
import argparse
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import pygame

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--round', required=True, help='name of this round, e.g. A or B (output sub-folder)')
ap.add_argument('--boards', default=os.path.join(HERE, '..', 'emoji_runs', 'photo_boards'))
ap.add_argument('--out', default=os.path.join(HERE, '..', 'emoji_runs', 'photos'))
ap.add_argument('--serial', default=None, help='adb device (ip:port) if more than one is connected')
ap.add_argument('--dcim', default='/sdcard/DCIM/Camera', help='folder where the phone camera saves photos')
ap.add_argument('--shutter', default='camera', choices=['volume', 'camera'],
                help='key that takes the photo: the camera key (no countdown on Xiaomi) or volume-down (other camera apps)')
ap.add_argument('--settle', type=float, default=1.2, help='seconds between showing a board and the shot')
ap.add_argument('--pause-every', type=int, default=0, help='pause after every N boards (to change angle or light)')
ap.add_argument('--start', type=int, default=0, help='first board (to resume an interrupted round)')
ap.add_argument('--min-markers', type=int, default=3)
args = ap.parse_args()
OUT = os.path.abspath(os.path.join(args.out, args.round))
os.makedirs(OUT, exist_ok=True)
BOARDS = sorted(f for f in os.listdir(args.boards) if f.startswith('board_') and f.endswith('.png'))
ARUCO = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250), cv2.aruco.DetectorParameters())


# ------------------------------------------------------------------------------------------------ adb
def adb(*a, check=True):
    cmd = ['adb'] + (['-s', args.serial] if args.serial else []) + list(a)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f'{" ".join(cmd)} failed: {r.stderr.strip() or r.stdout.strip()}')
    return r.stdout


def listing():
    out = adb('shell', f'ls -t {args.dcim}', check=False)
    return [l.strip() for l in out.splitlines() if l.strip().lower().endswith(('.jpg', '.jpeg', '.heic', '.png'))]


def shoot(dest):
    """take one photo, wait for the new file, pull it to dest. Returns dest, or None if nothing appeared."""
    before = set(listing())
    adb('shell', 'input', 'keyevent', 'KEYCODE_VOLUME_DOWN' if args.shutter == 'volume' else 'KEYCODE_CAMERA')
    t0 = time.time()
    new = None
    while time.time() - t0 < 12:
        pump()
        time.sleep(0.3)
        fresh = [f for f in listing() if f not in before]
        if fresh:
            new = fresh[0]
            break
    if new is None:
        return None
    if new.lower().endswith('.heic'):
        sys.exit('the phone saves HEIC photos: switch the camera to JPEG (camera settings > format) and rerun')
    path = f'{args.dcim}/{new}'
    last = -1
    for _ in range(40):                                               # wait until the file stops growing
        size = adb('shell', f'stat -c %s "{path}"', check=False).strip()
        if size.isdigit() and int(size) == last and last > 0:
            break
        last = int(size) if size.isdigit() else -1
        time.sleep(0.25)
    adb('pull', path, dest)
    return dest


def markers(path, board):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return 0
    s = 2000 / max(im.shape)                                          # detection is faster and as good at ~2000 px
    if s < 1:
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    _, ids, _ = ARUCO.detectMarkers(im)
    return 0 if ids is None else int(sum(1 for i in ids.ravel() if i // 4 == board))


# ------------------------------------------------------------------------------------------------ display
pygame.display.init()
pygame.font.init()
screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
pygame.mouse.set_visible(False)
SW, SH = screen.get_size()


def show(i, note=None):
    img = pygame.image.load(os.path.join(args.boards, BOARDS[i]))
    w, h = img.get_size()
    s = min(SW / w, SH / h)
    img = pygame.transform.smoothscale(img, (int(w * s), int(h * s)))
    screen.fill((255, 255, 255))
    screen.blit(img, ((SW - img.get_width()) // 2, (SH - img.get_height()) // 2))
    if note:                                                          # only while waiting for the user, never in a shot
        f = pygame.font.Font(None, 34)
        t = f.render(note, True, (200, 30, 30))
        screen.blit(t, ((SW - t.get_width()) // 2, 8))
    pygame.display.flip()


def pump():
    for e in pygame.event.get():
        if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
            print('stopped by user')
            pygame.quit()
            sys.exit(0)


def wait_key(allowed):
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                print('stopped by user')
                pygame.quit()
                sys.exit(0)
            if e.type == pygame.KEYDOWN and e.key in allowed:
                return e.key
        time.sleep(0.03)


# ------------------------------------------------------------------------------------------------ run
devs = [l.split()[0] for l in subprocess.run(['adb', 'devices'], capture_output=True, text=True).stdout.splitlines()[1:]
        if l.strip().endswith('device')]
if not devs or (len(devs) > 1 and not args.serial):
    pygame.quit()
    sys.exit(f'adb devices: {devs or "none"}. Connect the phone (see the top of this file) or pass --serial.')
print('phone:', args.serial or devs[0], '| screen', SW, 'x', SH, '| photos ->', OUT)
adb('shell', 'am', 'start', '-a', 'android.media.action.STILL_IMAGE_CAMERA')
adb('shell', 'svc', 'power', 'stayon', 'true', check=False)          # keep the phone screen on during the round
try:
    i = args.start
    show(i, 'Place the phone so all 4 black squares are in its view.  T = test shot   SPACE = start   ESC = quit')
    print('Position the phone. In the board window: T = test shot, SPACE = start, ESC = quit.')
    while True:
        k = wait_key((pygame.K_SPACE, pygame.K_t))
        if k == pygame.K_SPACE:
            break
        show(i)
        time.sleep(args.settle)
        p = shoot(os.path.join(OUT, '_test.jpg'))
        n = markers(p, i) if p else 0
        msg = 'no photo arrived: check the camera app is open, or try --shutter camera' if p is None else \
              f'test shot: {n}/4 markers found' + ('' if n >= args.min_markers else ' -- move the phone so all 4 are in view')
        print(msg)
        show(i, msg + '   (T = again, SPACE = start)')
        if p and os.path.exists(p):
            os.remove(p)
    log = open(os.path.join(OUT, 'log.csv'), 'a')
    done = 0
    while i < len(BOARDS):
        show(i)
        time.sleep(args.settle)
        best = (0, None)
        for attempt in range(3):
            dest = os.path.join(OUT, f'{args.round}_board_{i:02d}' + (f'_try{attempt}' if attempt else '') + '.jpg')
            p = shoot(dest)
            n = markers(p, i) if p else 0
            if p and n > best[0]:
                best = (n, p)
            if n >= args.min_markers:
                break
            print(f'  board {i:02d}: {n}/4 markers, retaking')
            time.sleep(0.5)
        for f in os.listdir(OUT):                                     # keep only the best try of this board
            fp = os.path.join(OUT, f)
            if f.startswith(f'{args.round}_board_{i:02d}') and fp != best[1]:
                os.remove(fp)
        print(f'board {i:02d}: {best[0]}/4 markers' + ('' if best[0] >= 2 else '  << UNUSABLE, check this one'))
        log.write(f'{i},{best[1]},{best[0]}\n')
        log.flush()
        i += 1
        done += 1
        if args.pause_every and done % args.pause_every == 0 and i < len(BOARDS):
            show(i, f'{done} done. Change the angle / light now, then SPACE to continue')
            print(f'paused after {done} boards: change the angle or light, then press SPACE in the board window')
            wait_key((pygame.K_SPACE,))
    print('round', args.round, 'finished:', OUT)
finally:
    adb('shell', 'svc', 'power', 'stayon', 'false', check=False)
    pygame.quit()
