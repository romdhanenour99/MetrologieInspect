"""
logic_engine.py — Détection de défauts + Comparaison images
================================================================
VERSION FIXÉE ET COMPLÈTE
"""

import cv2
import numpy as np
from scipy import ndimage
import logging

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
#  PRÉTRAITEMENT
# ═══════════════════════════════════════════════════════════════

def _clahe(gray, clip=2.5, tile=(4,4)):
    """Contraste local adaptatif"""
    if gray is None or gray.size == 0:
        return gray
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=tile).apply(gray)


def _get_roi_and_mask(gray_ref, segment, H, W):
    """Récupère ROI + masque avec protection robuste"""
    
    shape = segment.get("shape", "rect")
    
    if shape == "rect":
        x, y, w, h = [int(v) for v in segment.get("box", [0,0,10,10])]
        x1 = int(max(0, min(x, W-1)))
        y1 = int(max(0, min(y, H-1)))
        x2 = int(max(x1+1, min(x+w, W)))
        y2 = int(max(y1+1, min(y+h, H)))
        
        if x2 <= x1 or y2 <= y1:
            x1, y1, x2, y2 = 0, 0, min(20,W), min(20,H)
        
        roi = gray_ref[y1:y2, x1:x2]
        mask = np.ones((y2-y1, x2-x1), dtype=np.uint8) * 255
        return roi, mask
    
    elif shape == "circle":
        cx, cy, r = int(segment.get("cx", W//2)), int(segment.get("cy", H//2)), int(segment.get("r", 20))
        x1 = int(max(0, cx-r))
        y1 = int(max(0, cy-r))
        x2 = int(min(W, cx+r+1))
        y2 = int(min(H, cy+r+1))
        
        if x2 <= x1 or y2 <= y1:
            x1, y1, x2, y2 = 0, 0, min(40,W), min(40,H)
        
        roi = gray_ref[y1:y2, x1:x2]
        mask = np.zeros((y2-y1, x2-x1), dtype=np.uint8)
        cv2.circle(mask, (cx-x1, cy-y1), r, 255, -1)
        return roi, mask
    
    elif shape == "polygon":
        pts = np.array(segment.get("points", [[0,0],[10,0],[10,10]]), dtype=np.int32)
        x1 = int(max(0, pts[:,0].min()))
        y1 = int(max(0, pts[:,1].min()))
        x2 = int(min(W, pts[:,0].max()+1))
        y2 = int(min(H, pts[:,1].max()+1))
        
        if x2 <= x1 or y2 <= y1:
            x1, y1, x2, y2 = 0, 0, min(40,W), min(40,H)
        
        roi = gray_ref[y1:y2, x1:x2]
        mask = np.zeros((y2-y1, x2-x1), dtype=np.uint8)
        pts_shifted = pts - [x1, y1]
        cv2.fillPoly(mask, [pts_shifted], 255)
        return roi, mask
    
    # Fallback
    return gray_ref, np.ones((H, W), dtype=np.uint8)*255


# ═══════════════════════════════════════════════════════════════
#  COMPARAISON
# ═══════════════════════════════════════════════════════════════

def _compare(roi_ref, roi_test, mask):
    """Scorecomplet avec double stratégie"""
    
    if roi_ref is None or roi_test is None or roi_ref.size == 0 or roi_test.size == 0:
        return 0.0
    
    # Redimensionner si nécessaire
    if roi_ref.shape != roi_test.shape:
        roi_test = cv2.resize(roi_test, (roi_ref.shape[1], roi_ref.shape[0]),
                             interpolation=cv2.INTER_LINEAR)
    if mask.shape != roi_ref.shape[:2]:
        mask = cv2.resize(mask, (roi_ref.shape[1], roi_ref.shape[0]),
                         interpolation=cv2.INTER_NEAREST)
    
    n_px = int((mask > 0).sum())
    if n_px < 4:
        return 0.0
    
    # CLAHE normalization
    r = _clahe(roi_ref, clip=3.0, tile=(2,2))
    t = _clahe(roi_test, clip=3.0, tile=(2,2))
    
    # Différence absolue
    diff = cv2.absdiff(r, t).astype(np.float32)
    px_diff = diff[mask > 0]
    
    # A) Score moyen (défauts globaux)
    mean_diff = float(px_diff.mean())
    score_mean = max(0.0, 1.0 - mean_diff / 80.0)
    
    # B) Score local (défauts partiels - traits, taches)
    PIXEL_THR = 30
    bad_ratio = float((px_diff > PIXEL_THR).sum()) / n_px
    score_worst = max(0.0, 1.0 - bad_ratio * 2.5)
    
    # C) NCC (robustesse)
    try:
        MIN_DIM = 32
        h, w = r.shape[:2]
        if h < MIN_DIM or w < MIN_DIM:
            sc = min(max(MIN_DIM/max(h,1), MIN_DIM/max(w,1)), 8.0)
            r_up = cv2.resize(r, (min(int(w*sc),128), min(int(h*sc),128)))
            t_up = cv2.resize(t, (min(int(w*sc),128), min(int(h*sc),128)))
        else:
            r_up = cv2.resize(r, (min(w,128), min(h,128)))
            t_up = cv2.resize(t, (min(w,128), min(h,128)))
        ncc = max(0.0, float(cv2.minMaxLoc(cv2.matchTemplate(t_up, r_up, cv2.TM_CCOEFF_NORMED))[1]))
    except:
        ncc = 0.0
    
    # Score final
    area = n_px
    if area < 100:
        combined = 0.50*score_mean + 0.25*ncc + 0.25*score_worst
    elif area < 500:
        combined = 0.40*score_mean + 0.25*ncc + 0.35*score_worst
    else:
        combined = 0.35*score_mean + 0.25*ncc + 0.40*score_worst
    
    final = min(combined, score_worst + 0.4)
    return float(final)


def _adaptive_threshold(roi_ref, base=0.62):
    """Seuil adaptatif selon taille ROI"""
    h, w = roi_ref.shape[:2]
    area = h * w
    
    if area < 50:      return base - 0.20
    if area < 150:     return base - 0.16
    if area < 400:     return base - 0.12
    if area < 900:     return base - 0.08
    
    try:
        roi_f = roi_ref.astype(np.float32)
        gx = cv2.Sobel(roi_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(roi_f, cv2.CV_32F, 0, 1, ksize=3)
        grad_std = float(np.sqrt(gx**2 + gy**2).std())
        if grad_std < 10:   return base - 0.10
        if grad_std > 40:   return base + 0.05
    except:
        pass
    
    return base


# ═══════════════════════════════════════════════════════════════
#  MOTEUR PRINCIPAL
# ═══════════════════════════════════════════════════════════════

class InspectionEngine:
    
    @staticmethod
    def align_images(ref, test):
        """Aligne test sur ref avec ORB"""
        if test is None:
            return ref.copy()
        
        h_ref, w_ref = ref.shape[:2]
        g1 = _clahe(cv2.cvtColor(ref,  cv2.COLOR_BGR2GRAY), clip=3.0, tile=(8,8))
        g2 = _clahe(cv2.cvtColor(test, cv2.COLOR_BGR2GRAY), clip=3.0, tile=(8,8))
        
        orb = cv2.ORB_create(3000)
        kp1, des1 = orb.detectAndCompute(g1, None)
        kp2, des2 = orb.detectAndCompute(g2, None)
        
        if des1 is None or des2 is None or len(kp1)<4 or len(kp2)<4:
            return cv2.resize(test, (w_ref, h_ref))
        
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)[:200]
        
        if len(matches) >= 10:
            src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
            dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1,1,2)
            M, mask = cv2.findHomography(dst, src, cv2.RANSAC, 4.0)
            if M is not None and mask is not None and mask.sum() >= 8:
                return cv2.warpPerspective(test, M, (w_ref, h_ref))
        
        return cv2.resize(test, (w_ref, h_ref))
    
    @staticmethod
    def recheck_status(img_ref, img_test, segments, base_threshold=0.62):
        """Recalcule status de tous les segments"""
        H, W = img_ref.shape[:2]
        gray_ref = cv2.cvtColor(img_ref, cv2.COLOR_BGR2GRAY)
        gray_test = cv2.cvtColor(img_test, cv2.COLOR_BGR2GRAY)
        
        for s in segments:
            roi_ref, mask_ref = _get_roi_and_mask(gray_ref, s, H, W)
            roi_test, mask_test = _get_roi_and_mask(gray_test, s, H, W)
            
            if roi_ref is None or roi_test is None or roi_ref.size == 0 or roi_test.size == 0:
                s["status"] = False
                s["score"] = 0.0
                continue
            
            score = _compare(roi_ref, roi_test, mask_ref)
            threshold = _adaptive_threshold(roi_ref, base_threshold)
            
            s["status"] = bool(score >= threshold)
            s["score"] = round(score, 4)
    
    @staticmethod
    def auto_detect(ref_img, min_area_ratio=0.0001, max_area_ratio=0.15):
        """Détecte segments automatiquement depuis image"""
        H, W = ref_img.shape[:2]
        gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
        gray = _clahe(gray, clip=2.0)
        
        # Binarisation adaptative
        blur = cv2.GaussianBlur(gray, (5,5), 1)
        _, bin_img = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Morphologie
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
        bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, kernel, iterations=2)
        bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Labeling
        labels, num_labels = ndimage.label(bin_img)
        objs = ndimage.find_objects(labels)
        
        min_area = (W * H) * min_area_ratio
        max_area = (W * H) * max_area_ratio
        
        segments = []
        valid_objs = []
        
        for obj in objs:
            if obj is None:
                continue
            y_s, y_e = obj[0].start, obj[0].stop
            x_s, x_e = obj[1].start, obj[1].stop
            w_s, h_s = x_e - x_s, y_e - y_s
            area = w_s * h_s
            
            if area < min_area or area > max_area:
                continue
            if w_s < 3 or h_s < 3:
                continue
            
            valid_objs.append((obj, area))
        
        # Tri par position (top-left)
        valid_objs.sort(key=lambda x: (x[0][0].start // 40, x[0][1].start))
        
        for i, (obj, _) in enumerate(valid_objs):
            y_s, y_e = obj[0].start, obj[0].stop
            x_s, x_e = obj[1].start, obj[1].stop
            w_s, h_s = x_e - x_s, y_e - y_s
            
            segments.append({
                "name": f"Seg_{i:02d}",
                "box": [int(x_s), int(y_s), int(w_s), int(h_s)],
                "shape": "rect",
                "status": True,
                "score": 1.0
            })
        
        return segments
    
    @staticmethod
    def export_yolo_obb(segments, img_w, img_h, out_path):
        """Export YOLO OBB format"""
        lines = []
        for s in segments:
            shape = s.get("shape", "rect")
            
            if shape == "circle":
                cx, cy, r = s["cx"], s["cy"], s["r"]
                pts_list = [(cx-r, cy-r), (cx+r, cy-r), (cx+r, cy+r), (cx-r, cy+r)]
            
            elif shape == "polygon":
                pts = np.array(s["points"], dtype=np.float32)
                box = cv2.boxPoints(cv2.minAreaRect(pts))
                pts_list = [tuple(p) for p in box]
            
            else:  # rect
                bx, by, bw, bh = s["box"]
                pts_list = [(bx, by), (bx+bw, by), (bx+bw, by+bh), (bx, by+bh)]
            
            coords = []
            for px, py in pts_list:
                coords += [px/img_w, py/img_h]
            
            lines.append("0 " + " ".join(f"{c:.6f}" for c in coords))
        
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))
        
        return len(lines)
    
    @staticmethod
    def export_yolo_hbb(segments, img_w, img_h, out_path):
        """Export YOLO HBB format (xc, yc, w, h normalized)"""
        lines = []
        for s in segments:
            shape = s.get("shape", "rect")
            
            if shape == "rect":
                x, y, w, h = s["box"]
                xc = (x + w/2) / img_w
                yc = (y + h/2) / img_h
                wn = w / img_w
                hn = h / img_h
            
            elif shape == "circle":
                cx, cy, r = s["cx"], s["cy"], s["r"]
                xc = cx / img_w
                yc = cy / img_h
                wn = (2*r) / img_w
                hn = (2*r) / img_h
            
            else:  # polygon
                pts = np.array(s["points"], dtype=np.float32)
                x, y, w, h = cv2.boundingRect(pts)
                xc = (x + w/2) / img_w
                yc = (y + h/2) / img_h
                wn = w / img_w
                hn = h / img_h
            
            lines.append(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
        
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))
        
        return len(lines)
