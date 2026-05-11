"""
launcher.py — Fenêtre d'accueil (sélection des tests)
=====================================================
FIXÉ: Importation circulaire résolue
"""

import sys, os, subprocess
from pathlib import Path
from PyQt6.QtWidgets import *
from PyQt6.QtCore import Qt

from config import PROJECTS_CONFIG, _startup_check
from styles import DARK_STYLE
from app import InspectionApp


class Launcher(QMainWindow):
    """Fenêtre d'accueil avec sélection de test."""
    
    def __init__(self):
        super().__init__()
        
        # ✅ APPEL SÉCURISÉ: Après que tous les imports soient complètement chargés
        _startup_check()
        
        self.setWindowTitle("MetrologieInspect v2.0")
        self.setStyleSheet(DARK_STYLE)
        self.showMaximized()
        
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.setSpacing(0)
        root.setContentsMargins(0, 0, 0, 0)

        # ── Bannière ──────────────────────────────────────────────────
        self._build_banner(root)

        # ── Centre : cartes de sélection ───────────────────────────────
        center = QWidget()
        cl = QVBoxLayout(center)
        cl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cl.setSpacing(14)
        cl.setContentsMargins(60, 40, 60, 40)

        lbl = QLabel("Sélectionnez un test")
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet("color:#999;font-size:14px;margin-bottom:6px;")
        cl.addWidget(lbl)

        # ── 4 cartes de test ──────────────────────────────────────
        self._build_test_cards(cl)

        # ── Séparateur + boutons utilitaires ───────────────────────────
        sep2 = QFrame()
        sep2.setFrameShape(QFrame.Shape.HLine)
        sep2.setStyleSheet("color:#222;margin:8px 0;")
        cl.addWidget(sep2)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)
  

        bq = QPushButton("Quitter")
        bq.setMinimumSize(140, 38)
        bq.setStyleSheet(
            "QPushButton{background:#2A0A0A;border:1px solid #5A1A1A;"
            "border-radius:6px;color:#FF6060;font-size:13px;}"
            "QPushButton:hover{background:#3A1A1A;border-color:#FF4040;}")
        bq.clicked.connect(QApplication.quit)
        cl.addWidget(bq, alignment=Qt.AlignmentFlag.AlignHCenter)

        root.addWidget(center, stretch=1)
        
        self.statusBar().showMessage(
            "MetrologieInspect v2.0  |  4 tests  |  YOLOv8 & YOLOv11 OBB  |  Colab ready")

    def _build_banner(self, root):
        """Construit la bannière en haut."""
        banner = QWidget()
        banner.setStyleSheet("background:#0A0A0A;border-bottom:2px solid #00AEEF;")
        bl = QVBoxLayout(banner)
        bl.setContentsMargins(0, 24, 0, 24)
        
        t = QLabel("MetrologieInspect")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        t.setStyleSheet("color:#00AEEF;font-size:34px;font-weight:bold;background:transparent;")
        bl.addWidget(t)
        
        sub = QLabel("Inspection visuelle métrologique  ·  YOLOv8 / YOLOv11 OBB  ·  Google Colab")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setStyleSheet("color:#555;font-size:12px;background:transparent;")
        bl.addWidget(sub)
        
        root.addWidget(banner)

    def _build_test_cards(self, cl):
        """Construit les 4 cartes de sélection de test."""
        card_configs = [
            ("Test 1",  None),
            ("Test 2",  None),
            ("Test 3A", "left"),
            ("Test 3B", "right"),
        ]

        sep_added = False
        for key, crop in card_configs:
            cfg = PROJECTS_CONFIG.get(key, {})
            if not cfg:
                continue

            # Séparateur avant Test 3A
            if key == "Test 3A" and not sep_added:
                sep = QFrame()
                sep.setFrameShape(QFrame.Shape.HLine)
                sep.setStyleSheet("color:#333;margin:4px 0;")
                cl.addWidget(sep)
                lbl3 = QLabel("Commande 3 — divisée en deux moitiés")
                lbl3.setAlignment(Qt.AlignmentFlag.AlignCenter)
                lbl3.setStyleSheet("color:#FF9900;font-size:11px;")
                cl.addWidget(lbl3)
                sep_added = True

            ref_ok  = self._check_img_exists(cfg.get("ref", ""))
            test_ok = self._check_img_exists(cfg.get("test", ""))

            if not ref_ok:
                status_txt = "✖ ref manquante"
                status_col = "#FF4444"
            elif not test_ok:
                status_txt = "⚠ test manquant"
                status_col = "#FF9900"
            else:
                status_txt = "✔ prêt"
                status_col = "#00AEEF"

            crop_badge = ""
            if crop == "left":
                crop_badge = "  ◀ GAUCHE"
            elif crop == "right":
                crop_badge = "  DROITE ▶"

            card = QPushButton(
                f"  {key}{crop_badge}   —   {cfg['name']}   [{status_txt}]")
            card.setMinimumSize(580, 66)
            card.setProperty("pk", key)
            card.setCursor(Qt.CursorShape.PointingHandCursor)
            card.setStyleSheet(
                f"QPushButton{{background:#1A1A1A;border:1px solid #333;"
                f"border-radius:10px;color:#DDD;font-size:14px;"
                f"text-align:left;padding:0 24px;}}"
                f"QPushButton:hover{{background:#1E3A4A;"
                f"border:1px solid {status_col};color:{status_col};}}"
                f"QPushButton:pressed{{background:#0A2030;}}")
            card.clicked.connect(self._launch)
            cl.addWidget(card)

    @staticmethod
    def _check_img_exists(path):
        """Vérifie si l'image existe (avec fallback sur extensions)."""
        if os.path.exists(path):
            return True
        p = Path(path)
        for ext in [".png", ".jpg", ".jpeg", ".bmp"]:
            if (p.parent / (p.stem + ext)).exists():
                return True
        return False

    def _launch(self):
        """Lance InspectionApp pour le test sélectionné."""
        project_key = self.sender().property("pk")
        self.window = InspectionApp(project_key)
        self.window.show()
        self.close()


# ════════════════════════════════════════════════════════════════════════════
# 🔗 TESTSTAND / LABVIEW INTEGRATION
# ════════════════════════════════════════════════════════════════════════════

def run_lcd_test_from_teststand(project_key: str = "Test 1",
                                 camera_mode: str = "basler",
                                 exposure: int = 5000,
                                 gain: float = 0.5) -> dict:
    """
    Lance un test LCD depuis TestStand/LabVIEW
    
    ✅ Appelle tes fichiers existants :
       - camera_basler.py
       - lcd_auto_test.py
       - YOLO models
    
    ✅ Retourne les résultats en JSON
    
    USAGE dans TestStand (Python Step) :
        result = run_lcd_test_from_teststand("Test 1", "basler", 5000, 0.5)
        print(result)
        # Retourne : {"status": "OK", "score": 0.95, "detections": 8, ...}
    
    USAGE dans LabVIEW (voir TESTSTAND_LABVIEW_SETUP.md) :
        - Mode 1 : Python Adapter (recommandé)
        - Mode 2 : TCP Server
        - Mode 3 : File Polling
    """
    import time
    from lcd_auto_test import LCDAutoTest, LCDTestConfig
    from datetime import datetime
    
    start_time = time.monotonic()
    
    try:
        print(f"✅ Test LCD commencé — Project: {project_key}, Expo: {exposure}µs, Gain: {gain}")
        
        # Créer config avec TES PARAMÈTRES
        config = LCDTestConfig(
            project_key=project_key,
            camera_mode=camera_mode,  # "basler", "webcam", "mock"
            exposure=exposure,
            gain=gain,
            yolo_arch="YOLOv8",
            yolo_size="n"
        )
        
        # Lancer le testeur (ça appelle tes fichiers !)
        tester = LCDAutoTest(config)
        tester.initialize()
        result = tester.run()
        tester.shutdown()
        
        # Formatage du résultat
        duration_ms = (time.monotonic() - start_time) * 1000
        
        return {
            "status": result.get("status", "ERROR"),
            "score": result.get("score", 0.0),
            "detections": result.get("detections", 0),
            "det_list": result.get("det_list", []),
            "image_path": str(result.get("image_path", "")),
            "duration_ms": round(duration_ms, 2),
            "timestamp": datetime.now().isoformat(),
        }
    
    except Exception as e:
        print(f"❌ Erreur Test LCD : {e}")
        import traceback
        traceback.print_exc()
        return {
            "status": "ERROR",
            "error": str(e),
            "duration_ms": round((time.monotonic() - start_time) * 1000, 2),
            "timestamp": datetime.now().isoformat(),
        }


# ════════════════════════════════════════════════════════════════════════════
# 🚀 LANCEMENT APPLICATION
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = Launcher()
    window.show()
    sys.exit(app.exec())
