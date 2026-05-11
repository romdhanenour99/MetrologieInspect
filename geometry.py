"""
geometry.py — Utilitaires géométriques pour les segments
"""

import cv2
import numpy as np
import hashlib
from PyQt6.QtCore import Qt

HANDLE_R  = 6
SNAP_DIST = 14
VERT_R    = 8


def label_color(name):
    """Couleur BGR unique et stable par nom de label."""
    h = int(hashlib.md5(name.encode()).hexdigest()[:6], 16)
    hue = h % 180
    hsv = np.uint8([[[hue, 215, 205]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


def rect_handles(s):
    x,y,w,h = s["box"]; cx,cy = x+w/2, y+h/2
    return [
        (x,   y,   Qt.CursorShape.SizeFDiagCursor, -1,-1, 1, 1),
        (x+w, y,   Qt.CursorShape.SizeBDiagCursor,  0,-1,-1, 1),
        (x+w, y+h, Qt.CursorShape.SizeFDiagCursor,  0, 0,-1,-1),
        (x,   y+h, Qt.CursorShape.SizeBDiagCursor, -1, 0, 1,-1),
        (cx,  y,   Qt.CursorShape.SizeVerCursor,    0,-1, 0, 1),
        (x+w, cy,  Qt.CursorShape.SizeHorCursor,    0, 0,-1, 0),
        (cx,  y+h, Qt.CursorShape.SizeVerCursor,    0, 0, 0,-1),
        (x,   cy,  Qt.CursorShape.SizeHorCursor,   -1, 0, 1, 0),
    ]


def hit_handle(ip, handles, zoom):
    thr = HANDLE_R / zoom
    for i,(hx,hy,*_) in enumerate(handles):
        if abs(ip.x()-hx)<thr and abs(ip.y()-hy)<thr: return i
    return -1


def hit_seg(ip, s):
    rx,ry = ip.x(), ip.y(); sh = s.get("shape","rect")
    if sh=="rect":
        x,y,w,h = s["box"]; return x<=rx<=x+w and y<=ry<=y+h
    elif sh=="circle":
        return (rx-s["cx"])**2+(ry-s["cy"])**2 <= s["r"]**2
    elif sh=="polygon":
        pts = np.array(s["points"], dtype=np.int32)
        return cv2.pointPolygonTest(pts,(float(rx),float(ry)),False) >= 0
    return False


def hit_poly_vert(ip, s, zoom):
    if s.get("shape") != "polygon": return -1
    thr = VERT_R / zoom
    for i,p in enumerate(s["points"]):
        if abs(ip.x()-p[0])<thr and abs(ip.y()-p[1])<thr: return i
    return -1
