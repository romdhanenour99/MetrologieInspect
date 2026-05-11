"""
config.py — Configuration des projets / tests
===============================================

EMPLACEMENTS DES MODELES ENTRAINES (.pt)
-----------------------------------------
Structure de fichiers attendue sur le disque :

  D:\stage2026\Mon projet\models\
  ├── Test 1\
  │   └── modele\
  │       ├── best8n_1.pt      ← YOLOv8  Nano    entrainé sur Test 1
  │       ├── best8s_1.pt      ← YOLOv8  Small   entrainé sur Test 1
  │       ├── best8m_1.pt      ← YOLOv8  Medium  entrainé sur Test 1
  │       ├── best11n_1.pt     ← YOLOv11 Nano    entrainé sur Test 1
  │       ├── best11s_1.pt     ← YOLOv11 Small   entrainé sur Test 1
  │       └── best11m_1.pt     ← YOLOv11 Medium  entrainé sur Test 1
  └── Test 2\
      └── modele\
          ├── best8n_2.pt      ← YOLOv8  Nano    entrainé sur Test 2
          ├── best8s_2.pt      ← YOLOv8  Small   entrainé sur Test 2
          ├── best8m_2.pt      ← YOLOv8  Medium  entrainé sur Test 2
          ├── best11n_2.pt     ← YOLOv11 Nano    entrainé sur Test 2
          ├── best11s_2.pt     ← YOLOv11 Small   entrainé sur Test 2
          └── best11m_2.pt     ← YOLOv11 Medium  entrainé sur Test 2

CONVENTION DE NOMMAGE :
  best{arch}{size}_{test_index}.pt
    arch        : 8  → YOLOv8  |  11 → YOLOv11
    size        : n (Nano) | s (Small) | m (Medium)
    test_index  : 1 → Test 1  |  2 → Test 2

UTILISATION DANS L'APPLICATION :
  - Le modele utilise est celui selectionne dans le menu "Modele YOLO" de l'app.
  - Au lancement de la fenetre Camera, le best.pt correspondant au
    (test actif + modele selectionne) est charge automatiquement.
  - Si le fichier .pt est absent, un avertissement est affiche et la
    detection YOLO est desactivee pour cette session.

FALLBACK (si best.pt absent) :
  Ultralytics telecharge les poids pre-entraines dans :
    C:\\Users\\<user>\\.ultralytics\\assets\\
  Commande manuelle :
    from ultralytics import YOLO
    YOLO("yolov8n-obb.pt")
"""

import os
import logging

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
#  Racine du projet
# ═══════════════════════════════════════════════════════════════════
_BASE = r"D:\stage2026\Mon projet\models"


# ═══════════════════════════════════════════════════════════════════
#  Correspondance (arch, size) → suffixe dans le nom de fichier
# ═══════════════════════════════════════════════════════════════════
#  ("YOLOv8",  "n") → "8n"   → best8n_1.pt  pour Test 1
#  ("YOLOv11", "m") → "11m"  → best11m_2.pt pour Test 2
_MODEL_SUFFIX = {
    ("YOLOv8",  "n"): "8n",
    ("YOLOv8",  "s"): "8s",
    ("YOLOv8",  "m"): "8m",
    ("YOLOv11", "n"): "11n",
    ("YOLOv11", "s"): "11s",
    ("YOLOv11", "m"): "11m",
}

_TEST_INDEX = {
    "Test 1": "1",
    "Test 2": "2",
}


# ═══════════════════════════════════════════════════════════════════
#  Configuration des projets
# ═══════════════════════════════════════════════════════════════════
PROJECTS_CONFIG = {
    "Test 1": {
        "name":        "Commande 1",
        "ref":         r"D:\stage2026\Mon projet\dataset\newdataset\Test_1\Ref_Test1_01.jpeg",
        "test":        r"D:\stage2026\Mon projet\dataset\newdataset\Test_1\Test_Test1_01_12.jpg",
        "save":        r"D:\stage2026\Mon projet\dataset\newdataset\Test_1\Labels_Test1_01 - Copie.json",
        "images_dir":  rf"{_BASE}\Test 1",
        "ok_dir":      rf"{_BASE}\Test 1\OK",
        "ko_dir":      rf"{_BASE}\Test 1\KO",
        "labels_dir":  rf"{_BASE}\Test 1\labels",
        "dataset_dir": rf"{_BASE}\Test 1\dataset",
        # ── Dossier contenant les 6 fichiers .pt du Test 1 ──────────
        # Placez ici les fichiers :
        #   best8n_1.pt   best8s_1.pt   best8m_1.pt
        #   best11n_1.pt  best11s_1.pt  best11m_1.pt
        "model_dir":   rf"{_BASE}\Test 1\modele",
    },
    "Test 2": {
        "name":        "Commande 2",
        "ref":         r"D:\stage2026\Mon projet\dataset\newdataset\Test_2\Ref_Test2_01.jpg",
        "test":        r"D:\stage2026\Mon projet\dataset\newdataset\Test_2\Test_Test2_01_09.jpg",
        "save":        r"D:\stage2026\Mon projet\dataset\newdataset\Test_2\Labels_Test2_01.json",
        "images_dir":  rf"{_BASE}\Test 2",
        "ok_dir":      rf"{_BASE}\Test 2\OK",
        "ko_dir":      rf"{_BASE}\Test 2\KO",
        "labels_dir":  rf"{_BASE}\Test 2\labels",
        "dataset_dir": rf"{_BASE}\Test 2\dataset",
        # ── Dossier contenant les 6 fichiers .pt du Test 2 ──────────
        # Placez ici les fichiers :
        #   best8n_2.pt   best8s_2.pt   best8m_2.pt
        #   best11n_2.pt  best11s_2.pt  best11m_2.pt
        "model_dir":   rf"{_BASE}\Test 2\modele",
    },
}


# ═══════════════════════════════════════════════════════════════════
#  Fonctions d'acces aux modeles
# ═══════════════════════════════════════════════════════════════════

def get_model_pt(test_key: str, arch: str, size: str) -> str:
    """
    Retourne le chemin absolu du fichier .pt entraine pour un test,
    une architecture et une taille donnes.

    Exemples :
      get_model_pt("Test 1", "YOLOv8",  "n") → ".../Test 1/modele/best8n_1.pt"
      get_model_pt("Test 2", "YOLOv11", "m") → ".../Test 2/modele/best11m_2.pt"

    Retourne une chaine vide si le fichier n'existe pas.
    """
    suffix = _MODEL_SUFFIX.get((arch, size))
    tidx   = _TEST_INDEX.get(test_key)
    if suffix is None or tidx is None:
        logger.warning(f"Combinaison inconnue : arch={arch} size={size} test={test_key}")
        return ""

    model_dir = PROJECTS_CONFIG.get(test_key, {}).get("model_dir", "")
    if not model_dir:
        return ""

    filename  = f"best{suffix}_{tidx}.pt"
    full_path = os.path.join(model_dir, filename)

    if os.path.isfile(full_path):
        logger.info(f"[{test_key}] Modele OK : {full_path}")
        return full_path

    logger.warning(
        f"[{test_key}] Modele INTROUVABLE : {full_path}\n"
        f"  Chemin attendu : {model_dir}\\{filename}"
    )
    return ""


def get_all_models_status() -> dict:
    """
    Retourne un dict indiquant la presence/absence de chaque .pt.
    Appele au demarrage pour un diagnostic dans les logs.

    Retour :
      {
        "Test 1": {
          ("YOLOv8", "n"): (fname, fpath, True/False),
          ("YOLOv8", "s"): (fname, fpath, True/False),
          ...
        },
        ...
      }
    """
    status = {}
    for test_key, cfg in PROJECTS_CONFIG.items():
        status[test_key] = {}
        model_dir = cfg.get("model_dir", "")
        tidx = _TEST_INDEX.get(test_key, "?")
        for (arch, size), suffix in _MODEL_SUFFIX.items():
            fname  = f"best{suffix}_{tidx}.pt"
            fpath  = os.path.join(model_dir, fname)
            exists = os.path.isfile(fpath)
            status[test_key][(arch, size)] = (fname, fpath, exists)
            tag = "OK  " if exists else "ABSENT"
            logger.info(f"  [{test_key}] {tag}  {fname}   {fpath}")
    return status


def _startup_check():
    """Verifica la presence des modeles entraines au demarrage."""
    logger.info("=" * 65)
    logger.info("  Verification des modeles entraines au demarrage")
    logger.info("=" * 65)
    s = get_all_models_status()
    missing = []
    for tkey, models in s.items():
        for (arch, size), (fname, fpath, exists) in models.items():
            if not exists:
                missing.append(f"  {tkey} | {arch}-{size} → {fpath}")
    if missing:
        logger.warning("Fichiers .pt manquants :")
        for m in missing:
            logger.warning(m)
    else:
        logger.info("Tous les modeles sont presents.")
    logger.info("=" * 65)


# ⚠️ IMPORTANT: _startup_check() est appelée dans launcher.py au moment opportun,
# PAS au chargement du module config pour éviter les problèmes d'importation circulaire.


# ═══════════════════════════════════════════════════════════════════
#  Constantes UI
# ═══════════════════════════════════════════════════════════════════
MAX_UNDO  = 50
DISPLAY_W = 950


# ═══════════════════════════════════════════════════════════════════
#  Modeles YOLO pre-entraines Ultralytics (fallback si best.pt absent)
# ═══════════════════════════════════════════════════════════════════
YOLO_MODELS = {
    "YOLOv8": {
        "n": "yolov8n-obb.pt",
        "s": "yolov8s-obb.pt",
        "m": "yolov8m-obb.pt",
    },
    "YOLOv11": {
        "n": "yolo11n-obb.pt",
        "s": "yolo11s-obb.pt",
        "m": "yolo11m-obb.pt",
    },
}


# ═══════════════════════════════════════════════════════════════════
#  Seuil de detection initial (modifiable dans l'interface camera)
# ═══════════════════════════════════════════════════════════════════
DEFAULT_DETECTION_CONF = 0.25
