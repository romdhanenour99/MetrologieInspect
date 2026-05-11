"""
build_dataset_multi_class.py
Génère un dataset YOLO‑OBB multi‑classes (une classe par segment)
à partir de vos fichiers JSON d'annotation et de vos images.
"""

import cv2
import json
import numpy as np
import os
import random
import shutil
from pathlib import Path
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config

# ================= PARAMÈTRES =================
N_AUG_PER_IMAGE = 150          # nombre d'augmentations par image originale
TRAIN_RATIO = 0.8
SEED = 42
IMG_SIZE = 640                 # taille de redimensionnement final (carré)
DATASET_ROOT = Path(r"D:\stage2026\Mon projet\dataset_segments_only")  # dossier de sortie

# ================= FONCTIONS UTILITAIRES =================
IMG_EXTS = {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'}

def clahe(gray, clip=3.0, tile=(8,8)):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=tile).apply(gray)

def align_images(ref, test):
    """Aligne 'test' sur 'ref' par ORB + homographie."""
    if test is None:
        return ref.copy()
    H, W = ref.shape[:2]
    test_r = cv2.resize(test, (W, H))
    g1 = clahe(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY))
    g2 = clahe(cv2.cvtColor(test_r, cv2.COLOR_BGR2GRAY))
    orb = cv2.ORB_create(3000)
    kp1, des1 = orb.detectAndCompute(g1, None)
    kp2, des2 = orb.detectAndCompute(g2, None)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return test_r
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)[:200]
    if len(matches) >= 10:
        src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        M, mask = cv2.findHomography(dst, src, cv2.RANSAC, 4.0)
        if M is not None and mask is not None and mask.sum() >= 8:
            return cv2.warpPerspective(test_r, M, (W, H), borderMode=cv2.BORDER_REFLECT_101)
    return test_r

def load_json_segments(json_path, img_w, img_h):
    """Lit le JSON et retourne une liste de segments avec leurs coins (pixels)."""
    if not os.path.exists(json_path):
        print(f"JSON introuvable : {json_path}")
        return []
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    segments = []
    for s in data:
        shape = s.get("shape", "rect")
        try:
            if shape == "rect":
                x, y, w, h = [int(v) for v in s["box"]]
                corners = np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h]], dtype=np.float32)
            elif shape == "circle":
                cx, cy, r = int(s["cx"]), int(s["cy"]), int(s["r"])
                angles = np.linspace(0, 2*np.pi, 9)[:-1]
                corners = np.array([[cx + r*np.cos(a), cy + r*np.sin(a)] for a in angles], dtype=np.float32)
            elif shape == "polygon":
                corners = np.array(s["points"], dtype=np.float32)
            else:
                continue
            corners[:,0] = np.clip(corners[:,0], 0, img_w-1)
            corners[:,1] = np.clip(corners[:,1], 0, img_h-1)
            segments.append({
                "name": s.get("name", "unknown"),
                "shape": shape,
                "corners": corners,
            })
        except Exception:
            continue
    return segments

def augment_image(img, segments):
    """Augmente l'image et transforme les coins. Retourne (img_aug, segments_aug)."""
    H, W = img.shape[:2]
    M_total = np.eye(3, dtype=np.float32)
    is_persp = False
    fh = fv = False

    # Rotation + échelle + translation
    angle = random.uniform(-12, 12)
    scale = random.uniform(0.80, 1.20)
    tx = random.uniform(-30, 30)
    ty = random.uniform(-30, 30)
    M = cv2.getRotationMatrix2D((W/2, H/2), angle, scale)
    M[0,2] += tx
    M[1,2] += ty
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    M_total = np.vstack([M, [0, 0, 1]]).astype(np.float32) @ M_total

    # Flips horizontaux / verticaux
    if random.random() < 0.5:
        img = cv2.flip(img, 1); fh = True
    if random.random() < 0.1:
        img = cv2.flip(img, 0); fv = True

    # Perspective aléatoire
    if random.random() < 0.35:
        s = 0.04
        pts1 = np.float32([[0,0], [W,0], [W,H], [0,H]])
        pts2 = pts1 + np.random.uniform(-s*W, s*W, pts1.shape).astype(np.float32)
        pts2[:,0] = np.clip(pts2[:,0], 0, W)
        pts2[:,1] = np.clip(pts2[:,1], 0, H)
        Mp = cv2.getPerspectiveTransform(pts1, pts2)
        img = cv2.warpPerspective(img, Mp, (W, H), borderMode=cv2.BORDER_REFLECT_101)
        M_total = Mp @ M_total
        is_persp = True

    # Appliquer la transformation aux coins
    new_segs = []
    for seg in segments:
        c = seg["corners"].copy()
        if is_persp:
            c = cv2.perspectiveTransform(c.reshape(-1,1,2).astype(np.float32), M_total).reshape(-1,2)
        else:
            ph = np.hstack([c, np.ones((len(c),1), dtype=np.float32)])
            c = (M_total[:2,:] @ ph.T).T
        if fh: c[:,0] = W - c[:,0]
        if fv: c[:,1] = H - c[:,1]
        c[:,0] = np.clip(c[:,0], 0, W-1)
        c[:,1] = np.clip(c[:,1], 0, H-1)
        new_segs.append({**seg, "corners": c})

    # Variations photométriques (luminosité, contraste, HSV, gamma, bruit, flou, JPEG, etc.)
    a = random.uniform(0.70, 1.40)
    b = random.uniform(-45, 45)
    img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int32)
    hsv[:,:,0] = (hsv[:,:,0] + random.randint(-15, 15)) % 180
    hsv[:,:,1] = np.clip(hsv[:,:,1] * random.uniform(0.65, 1.35), 0, 255)
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    g = random.uniform(0.6, 1.6)
    lut = np.array([((i/255.0)**(1.0/g))*255 for i in range(256)], dtype=np.uint8)
    img = cv2.LUT(img, lut)
    if random.random() < 0.6:
        noise = np.random.normal(0, random.uniform(3, 14), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if random.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    if random.random() < 0.35:
        q = random.randint(50, 95)
        _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, q])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if random.random() < 0.25:
        for _ in range(random.randint(1,3)):
            sw = int(random.uniform(0.02, 0.08) * W)
            sh = int(random.uniform(0.02, 0.08) * H)
            cx = random.randint(0, W)
            cy = random.randint(0, H)
            img[max(0, cy-sh//2):min(H, cy+sh//2), max(0, cx-sw//2):min(W, cx+sw//2)] = 0
    if random.random() < 0.2:
        pts_s = np.random.randint(0, [W,H], (4,2))
        msk = np.ones((H,W), dtype=np.float32)
        cv2.fillPoly(msk, [pts_s], 0.0)
        al = random.uniform(0.5, 0.85)
        msk = al + (1 - al) * msk
        img = (img.astype(np.float32) * msk[:,:,None]).clip(0,255).astype(np.uint8)

    # Redimensionnement final à IMG_SIZE
    sx = IMG_SIZE / W
    sy = IMG_SIZE / H
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    for seg in new_segs:
        seg["corners"][:,0] *= sx
        seg["corners"][:,1] *= sy
        seg["corners"][:,0] = np.clip(seg["corners"][:,0], 0, IMG_SIZE-1)
        seg["corners"][:,1] = np.clip(seg["corners"][:,1], 0, IMG_SIZE-1)

    return img, new_segs

def corners_to_obb(corners, class_id):
    """Convertit les coins en ligne YOLO OBB normalisée."""
    rect = cv2.minAreaRect(corners.astype(np.float32))
    box = cv2.boxPoints(rect)
    box[:,0] = np.clip(box[:,0], 0, IMG_SIZE) / IMG_SIZE
    box[:,1] = np.clip(box[:,1], 0, IMG_SIZE) / IMG_SIZE
    return f"{class_id} " + " ".join(f"{v:.6f}" for v in box.flatten())

def process_test(test_key, test_cfg, class_name_to_id, dataset_root):
    """Traite un test (Test 1, Test 2, ...) : charge JSON, images, augmente, sauvegarde."""
    print(f"\n{'='*60}")
    print(f"Traitement de {test_key}")
    print(f"{'='*60}")

    ref_path = test_cfg.get("ref")
    json_path = test_cfg.get("save")
    images_dir = Path(test_cfg.get("images_dir"))

    if not ref_path or not json_path or not images_dir.exists():
        print(f"  [ERREUR] Configuration invalide pour {test_key}")
        return 0

    # Image de référence
    ref_img = cv2.imread(ref_path)
    if ref_img is None:
        print(f"  [ERREUR] Référence introuvable : {ref_path}")
        return 0
    H, W = ref_img.shape[:2]

    # Segments depuis le JSON
    segments = load_json_segments(json_path, W, H)
    if not segments:
        print(f"  [ERREUR] Aucun segment trouvé dans {json_path}")
        return 0

    # Ne garder que les segments dont le nom est dans le mapping
    segments = [s for s in segments if s["name"] in class_name_to_id]
    if not segments:
        print(f"  [ERREUR] Aucun segment reconnu après filtrage")
        return 0

    # Liste des images (exclure la référence)
    all_images = [f for f in images_dir.iterdir() if f.suffix.lower() in IMG_EXTS]
    ref_abs = Path(ref_path).resolve()
    all_images = [f for f in all_images if f.resolve() != ref_abs]
    print(f"  Images trouvées : {len(all_images)}")

    total_aug = 0
    for img_path in all_images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_aligned = align_images(ref_img, img)   # alignement sur la référence

        for i in range(N_AUG_PER_IMAGE):
            split = "train" if random.random() < TRAIN_RATIO else "val"
            fname = f"{test_key}_{img_path.stem}_{i:04d}"
            img_aug, segs_aug = augment_image(img_aligned.copy(), segments)

            lines = []
            for seg in segs_aug:
                cid = class_name_to_id.get(seg["name"])
                if cid is not None:
                    line = corners_to_obb(seg["corners"], cid)
                    lines.append(line)
            if not lines:
                continue

            # Sauvegarde de l'image augmentée
            out_img = dataset_root / f"images/{split}/{fname}.jpg"
            out_img.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_img), img_aug, [cv2.IMWRITE_JPEG_QUALITY, 92])

            # Sauvegarde du label YOLO
            out_txt = dataset_root / f"labels/{split}/{fname}.txt"
            out_txt.parent.mkdir(parents=True, exist_ok=True)
            with open(out_txt, "w") as f:
                f.write("\n".join(lines))

            total_aug += 1

    print(f"  Généré {total_aug} images augmentées")
    return total_aug

def main():
    random.seed(SEED)
    np.random.seed(SEED)

    dataset_root = Path(DATASET_ROOT)
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        (dataset_root / sub).mkdir(parents=True, exist_ok=True)

    # --- 1. Collecter tous les noms de segments depuis tous les JSON ---
    all_names = set()
    exclude = {"ok", "defaut"}
    for test_key, test_cfg in config.PROJECTS_CONFIG.items():
        json_path = test_cfg.get("save")
        ref_path = test_cfg.get("ref")
        if not json_path or not os.path.exists(json_path):
            continue
        if not ref_path or not os.path.exists(ref_path):
            continue
        ref_img = cv2.imread(ref_path)
        if ref_img is None:
            continue
        H, W = ref_img.shape[:2]
        segs = load_json_segments(json_path, W, H)
        for s in segs:
            name = s["name"]
            if name and name not in exclude:
                all_names.add(name)

    if not all_names:
        print("ERREUR : aucun segment trouvé. Vérifiez vos JSON.")
        return

    sorted_names = sorted(all_names)
    class_name_to_id = {name: idx for idx, name in enumerate(sorted_names)}
    print(f"Classes trouvées : {len(sorted_names)}")
    print(f"Liste : {sorted_names}")

    # --- 2. Traiter chaque test ---
    total = 0
    for test_key, test_cfg in config.PROJECTS_CONFIG.items():
        images_dir = Path(test_cfg.get("images_dir", ""))
        if not images_dir.exists():
            print(f"[SKIP] {test_key} : dossier images introuvable {images_dir}")
            continue
        total += process_test(test_key, test_cfg, class_name_to_id, dataset_root)

    # --- 3. Générer data.yaml ---
    yaml_path = dataset_root / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {dataset_root.resolve()}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write(f"nc: {len(sorted_names)}\n")
        f.write("names:\n")
        for name in sorted_names:
            f.write(f"  - {name}\n")

    n_train = len(list((dataset_root / "images/train").glob("*.jpg")))
    n_val   = len(list((dataset_root / "images/val").glob("*.jpg")))
    print("\n" + "="*60)
    print("DATASET MULTI‑CLASSES GÉNÉRÉ !")
    print(f"  Train : {n_train} images")
    print(f"  Val   : {n_val} images")
    print(f"  Classes: {len(sorted_names)}")
    print(f"  data.yaml : {yaml_path}")
    print("="*60)

if __name__ == "__main__":
    main()