"""
crop_utils.py — Utilitaires de gestion des crops (Test 3A/3B)
==============================================================
Conversion de coordonnées entre repères crop et image complète.
"""

import copy


def apply_crop(img, crop):
    """
    Découpe l'image selon crop='left'|'right'|None.
    Retourne (img_croppée, x_offset_dans_image_originale).
    """
    if crop is None:
        return img, 0
    H, W = img.shape[:2]
    half = W // 2
    if crop == "left":
        return img[:, :half].copy(), 0
    else:  # right
        return img[:, half:].copy(), half


def seg_to_full(seg, x_offset):
    """
    Ajoute x_offset aux coordonnées X d'un segment
    (pour passer du repère crop → repère image complète).
    """
    if x_offset == 0:
        return seg
    s = copy.deepcopy(seg)
    sh = s.get("shape", "rect")
    if sh == "rect":
        s["box"][0] += x_offset
    elif sh == "circle":
        s["cx"] += x_offset
    elif sh == "polygon":
        s["points"] = [[p[0]+x_offset, p[1]] for p in s["points"]]
    return s


def seg_to_crop(seg, x_offset):
    """
    Soustrait x_offset aux coordonnées X d'un segment
    (repère image complète → repère crop).
    Filtre les segments qui sont hors du crop.
    Retourne None si le segment est hors zone.
    """
    if x_offset == 0:
        return seg
    s = copy.deepcopy(seg)
    sh = s.get("shape", "rect")
    if sh == "rect":
        s["box"][0] -= x_offset
    elif sh == "circle":
        s["cx"] -= x_offset
    elif sh == "polygon":
        s["points"] = [[p[0]-x_offset, p[1]] for p in s["points"]]
    return s
