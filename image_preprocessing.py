"""image_preprocessing.py — Suppression simple des ombres SANS bruit
===================================================================
Version AMÉLIORÉE:
- Contraste renforcé (1.8×)
- Luminosité augmentée (1.15×)
- Débruitage LCD optimisé
- Réduction saturation (couleurs naturelles)
"""

from PIL import Image, ImageFilter, ImageEnhance
import numpy as np
import cv2


def preprocess_for_detection(img_input):
    """
    Prétraite l'image pour meilleure qualité:
    - Supprime les ombres doucement
    - Contraste renforcé
    - Débruitage LCD optimal
    - Couleurs plus naturelles
    
    Args:
        img_input: numpy array ou PIL Image
    
    Returns:
        numpy array (uint8) prétraitée
    """
    
    # Convertir en PIL si numpy
    if isinstance(img_input, np.ndarray):
        pil_img = Image.fromarray(img_input)
        arr = img_input.copy()
    else:
        pil_img = img_input.copy()
        arr = np.array(pil_img)
    
    if pil_img.mode != 'RGB':
        pil_img = pil_img.convert('RGB')
        arr = np.array(pil_img)
    
    # ==== ÉTAPE 1: Convertir en grayscale pour analyser ====
    if len(arr.shape) == 3:
        gray = np.mean(arr, axis=2).astype(np.float32)
    else:
        gray = arr.copy().astype(np.float32)
    
    print(f"🔍 Analyse avant traitement...")
    print(f"   Luminosité min: {gray.min():.1f}, max: {gray.max():.1f}, moyenne: {gray.mean():.1f}")
    
    # ==== ÉTAPE 2: Débruitage LCD OPTIMISÉ ====
    # Utiliser bilateralFilter pour réduire bruit LCD sans flouter
    arr_cv = cv2.cvtColor(np.array(pil_img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    arr_cv = cv2.bilateralFilter(arr_cv, 9, 75, 75)  # Débruitage doux
    arr_cv = cv2.cvtColor(arr_cv, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(arr_cv)
    
    # ==== ÉTAPE 3: Suppression DOUCE des ombres ====
    arr_float = np.array(pil_img).astype(np.float32)
    
    if len(arr_float.shape) == 3:
        gray = np.mean(arr_float, axis=2)
    else:
        gray = arr_float
    
    shadow_mask = (gray >= 60) & (gray <= 140)
    
    for c in range(min(3, arr_float.shape[2] if len(arr_float.shape) == 3 else 1)):
        channel = arr_float[:, :, c]
        shadow_intensity = 1.0 - (np.abs(gray[shadow_mask] - 100) / 50.0)
        shadow_boost = shadow_intensity * 30  # Max +30
        channel[shadow_mask] = channel[shadow_mask] + shadow_boost
    
    arr = np.clip(arr_float, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(arr)
    
    # ==== ÉTAPE 4: Contraste RENFORCÉ ====
    enhancer = ImageEnhance.Contrast(pil_img)
    pil_img = enhancer.enhance(1.8)  # Augmenté: 1.5 → 1.8
    
    # ==== ÉTAPE 5: Sharpness MODÉRÉE ====
    enhancer = ImageEnhance.Sharpness(pil_img)
    pil_img = enhancer.enhance(1.3)
    
    # ==== ÉTAPE 6: Luminosité AUGMENTÉE ====
    enhancer = ImageEnhance.Brightness(pil_img)
    pil_img = enhancer.enhance(1.15)  # Augmenté: 1.05 → 1.15
    
    # ==== ÉTAPE 7: Réduction saturation (couleurs naturelles) ====
    enhancer = ImageEnhance.Color(pil_img)
    pil_img = enhancer.enhance(0.85)  # Réduit la saturation de 15%
    
    return np.array(pil_img, dtype=np.uint8)


# ==== TEST ====
if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python image_preprocessing.py <image_path>")
        sys.exit(1)
    
    img_path = sys.argv[1]
    print(f"📷 Chargement: {img_path}")
    
    img = Image.open(img_path)
    arr = np.array(img)
    print(f"   Dimensions: {arr.shape}")
    
    # Prétraiter
    processed = preprocess_for_detection(arr)
    
    # Sauvegarder
    result_img = Image.fromarray(processed)
    result_path = "/tmp/debug_clean/02_final_clean.jpg"
    import os
    os.makedirs("/tmp/debug_clean", exist_ok=True)
    
    # Sauvegarder original aussi
    img.save(f"/tmp/debug_clean/01_original.jpg", quality=95)
    result_img.save(result_path, quality=95)
    
    print(f"\n✅ Prétraitement réussi!")
    print(f"📁 Images sauvegardées dans /tmp/debug_clean")
