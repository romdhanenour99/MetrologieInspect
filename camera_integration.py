"""
camera_integration.py — Interface PyQt6 de capture caméra
==========================================================
Basé sur la version qui fonctionne (v6) avec 3 corrections :

  FIX 1 — ZOOM
    Le slider/spinbox Zoom contrôle BaslerCamera.set_zoom() EN DIRECT.
    La valeur est transmise à la caméra → crop centré appliqué dans
    grab_frame() (logique de basler.py).
    Sauvegardé dans camera_params.json.

  FIX 2 — PAS DE GRIS
    preprocess_lcd() n'applique PLUS CLAHE ni sharpening par défaut.
    Elle ne fait que le gain beta si beta≠1.0.
    Le filtre CLAHE est optionnel via checkbox "Améliorer contraste".
    Le converter BGR8packed de BaslerCamera garantit les couleurs.

  FIX 3 — MODÈLES PRÉ-ENTRAÎNÉS
    DetectionThread charge le best.pt passé par app.py (get_model_pt).
    Si absent → YOLO désactivé, message clair dans l'interface.
    Boîtes OBB supportées (r.obb) en plus des boîtes HBB (r.boxes).
"""

import json
import logging
import cv2
import numpy as np
import time
from pathlib import Path
from typing import Optional

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QGroupBox, QMessageBox, QSlider, QSizePolicy,
    QApplication, QSpinBox, QDoubleSpinBox, QFrame, QCheckBox
)
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import QThread, pyqtSignal, Qt, QMutex, QMutexLocker

from camera_basler import BaslerCamera, WebcamCamera, MockCamera

logger = logging.getLogger(__name__)

# Fichier de persistance des paramètres caméra
_PARAMS_FILE = Path(__file__).parent / "camera_params.json"


# ══════════════════════════════════════════════════════════════════
#  PERSISTANCE DES PARAMÈTRES
# ══════════════════════════════════════════════════════════════════

def _load_params() -> dict:
    """Charge camera_params.json — valeurs par défaut si absent."""
    defaults = {"fps": 10, "expo": 10.0, "gain": 0.0,
                "beta": 1.0, "zoom": 1.0, "conf": 0.25,
                "enhance": False}
    try:
        if _PARAMS_FILE.is_file():
            with open(_PARAMS_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            defaults.update(saved)
    except Exception as e:
        logger.warning(f"Lecture camera_params.json : {e}")
    return defaults


def _save_params(fps, expo, gain, beta, zoom, conf, enhance):
    """Sauvegarde les paramètres dans camera_params.json."""
    try:
        data = {"fps": fps, "expo": expo, "gain": gain,
                "beta": beta, "zoom": zoom, "conf": conf,
                "enhance": enhance}
        with open(_PARAMS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        logger.warning(f"Sauvegarde camera_params.json : {e}")


# ══════════════════════════════════════════════════════════════════
#  PREPROCESSING (FIX 2 — sans filtre gris par défaut)
# ══════════════════════════════════════════════════════════════════

def preprocess_lcd(frame: np.ndarray, beta: float = 1.0,
                   enhance: bool = False) -> np.ndarray:
    """
    Traitement minimaliste — NE CONVERTIT PAS EN GRIS.
    beta    : gain logiciel (1.0 = aucun changement)
    enhance : si True → CLAHE sur canal L + unsharp mask (optionnel)
    """
    if frame is None:
        return frame

    # S'assurer que c'est bien BGR 3 canaux
    if len(frame.shape) == 2:
        # Image mono → convertir en BGR couleur
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    result = frame.copy()

    # Gain logiciel (exposition logicielle)
    if beta != 1.0:
        result = np.clip(result.astype(np.float32) * beta, 0, 255).astype(np.uint8)

    # Amélioration optionnelle (CLAHE sur L + sharpening)
    if enhance:
        lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l = clahe.apply(l)
        result = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
        blurred = cv2.GaussianBlur(result, (0, 0), 1.5)
        result  = cv2.addWeighted(result, 1.5, blurred, -0.5, 0)

    return result


def enhance_image(frame: np.ndarray, brightness: int = 0,
                  contrast: float = 1.0) -> np.ndarray:
    """Compatibilité avec app.py → on_camera_image_captured."""
    r = frame.astype(np.float32)
    if contrast != 1.0:
        r = np.clip(r * contrast, 0, 255)
    if brightness != 0:
        r = np.clip(r + brightness, 0, 255)
    return r.astype(np.uint8)


# ══════════════════════════════════════════════════════════════════
#  STYLE
# ══════════════════════════════════════════════════════════════════

_STYLE = """
QDialog {
    background: #141414; color: #E0E0E0;
    font-family: 'Segoe UI'; font-size: 12px;
}
QGroupBox {
    border: 1px solid #333; border-radius: 6px;
    margin-top: 10px; padding-top: 8px;
    color: #00AEEF; font-weight: bold; font-size: 11px;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 6px; }
QComboBox, QSpinBox, QDoubleSpinBox {
    background: #1A1A1A; color: #DDD; border: 1px solid #444;
    border-radius: 4px; padding: 3px; min-height: 24px; font-size: 11px;
}
QComboBox QAbstractItemView { background: #1A1A1A; color: #DDD; }
QCheckBox { color: #DDD; font-size: 11px; }
QCheckBox::indicator { width: 14px; height: 14px; }
QSlider::groove:horizontal {
    height: 4px; background: #333; border-radius: 2px;
}
QSlider::handle:horizontal {
    width: 14px; height: 14px; margin: -5px 0;
    background: #00AEEF; border-radius: 7px;
}
QSlider::sub-page:horizontal { background: #00AEEF; border-radius: 2px; }
QLabel#preview_lbl {
    background: #0A0A0A; border: 2px solid #2A2A2A;
    border-radius: 6px; color: #555; font-size: 13px;
}
QPushButton {
    background: #2A2A2A; border: 1px solid #444; border-radius: 5px;
    color: #DDD; padding: 6px 14px; font-weight: bold;
    min-height: 28px; font-size: 11px;
}
QPushButton:hover  { background: #333; border-color: #00AEEF; color: white; }
QPushButton:disabled { background: #1A1A1A; color: #444; border-color: #2A2A2A; }
QPushButton#btn_connect    { background:#1A3A1A; border-color:#2A8A50; color:#AAFFAA; }
QPushButton#btn_connect:hover { background:#1E4A1E; }
QPushButton#btn_disconnect { background:#3A1A1A; border-color:#8A2A2A; color:#FFAAAA; }
QPushButton#btn_capture    { background:#1A4A1A; border-color:#00CC44; color:#00FF55;
                              font-size:12px; min-height:34px; }
QPushButton#btn_capture:hover { background:#1E5A1E; }
QPushButton#btn_capture:disabled { background:#111; color:#333; }
QPushButton#btn_ok   { background:#1A4A6A; border-color:#00AEEF; color:#00AEEF; }
QPushButton#btn_ok:hover { background:#1E5A80; }
QPushButton#btn_cancel { background:#3A1A1A; border-color:#884444; color:#FF8888; }
"""


# ══════════════════════════════════════════════════════════════════
#  THREAD DE CAPTURE LIVE
# ══════════════════════════════════════════════════════════════════

class CaptureThread(QThread):
    frame_ready    = pyqtSignal(np.ndarray)
    error_occurred = pyqtSignal(str)

    def __init__(self, camera, target_fps: int = 10):
        super().__init__()
        self.camera     = camera
        self.target_fps = max(1, target_fps)
        self.running    = True
        self._mutex     = QMutex()

    def set_fps(self, fps: int):
        with QMutexLocker(self._mutex):
            self.target_fps = max(1, fps)

    def run(self):
        while self.running:
            t0 = time.monotonic()
            try:
                frame = self.camera.grab_frame()
                if frame is not None:
                    self.frame_ready.emit(frame)
            except Exception as e:
                self.error_occurred.emit(str(e))
                break
            with QMutexLocker(self._mutex):
                interval = 1.0 / max(1, self.target_fps)
            elapsed  = time.monotonic() - t0
            sleep_ms = max(1, int((interval - elapsed) * 1000))
            self.msleep(sleep_ms)

    def stop(self):
        self.running = False
        self.wait(3000)


# ══════════════════════════════════════════════════════════════════
#  THREAD DE DÉTECTION YOLO (FIX 3 — supporte OBB + HBB)
# ══════════════════════════════════════════════════════════════════

class DetectionThread(QThread):
    detection_done = pyqtSignal(list)

    def __init__(self, model_pt: str, conf: float = 0.25):
        super().__init__()
        self._model_pt = model_pt
        self._conf     = conf
        self._model    = None
        self._pending  = None
        self._mutex    = QMutex()
        self.running   = True
        self._load_model()

    def _load_model(self):
        if not self._model_pt or not Path(self._model_pt).is_file():
            logger.warning(f"Modèle introuvable : {self._model_pt}")
            return
        try:
            from ultralytics import YOLO
            self._model = YOLO(self._model_pt)
            logger.info(f"Modèle YOLO chargé : {self._model_pt}")
        except Exception as e:
            logger.error(f"Erreur chargement modèle : {e}")
            self._model = None

    def set_conf(self, conf: float):
        with QMutexLocker(self._mutex):
            self._conf = max(0.05, min(0.95, conf))

    def submit_frame(self, frame: np.ndarray):
        with QMutexLocker(self._mutex):
            self._pending = frame.copy()

    def run(self):
        while self.running:
            frame = None
            with QMutexLocker(self._mutex):
                if self._pending is not None:
                    frame, self._pending = self._pending, None

            if frame is not None and self._model is not None:
                try:
                    with QMutexLocker(self._mutex):
                        conf = self._conf
                    results = self._model.predict(frame, conf=conf, verbose=False)
                    detections = []
                    for r in results:
                        # ── Support OBB (modèles pré-entraînés OBB) ──────
                        if hasattr(r, "obb") and r.obb is not None:
                            for i in range(len(r.obb)):
                                try:
                                    xyxy = r.obb.xyxy[i].cpu().numpy().astype(int)
                                    c    = float(r.obb.conf[i].cpu().numpy())
                                    cl   = int(r.obb.cls[i].cpu().numpy())
                                    name = (r.names or {}).get(cl, str(cl))
                                    detections.append(
                                        {"box": xyxy, "conf": c,
                                         "cls": cl, "name": name})
                                except Exception:
                                    pass
                        # ── Support HBB (modèles standard) ───────────────
                        elif r.boxes is not None:
                            for i in range(len(r.boxes)):
                                try:
                                    xyxy = r.boxes.xyxy[i].cpu().numpy().astype(int)
                                    c    = float(r.boxes.conf[i].cpu().numpy())
                                    cl   = int(r.boxes.cls[i].cpu().numpy())
                                    name = (r.names or {}).get(cl, str(cl))
                                    detections.append(
                                        {"box": xyxy, "conf": c,
                                         "cls": cl, "name": name})
                                except Exception:
                                    pass
                    self.detection_done.emit(detections)
                except Exception as e:
                    logger.warning(f"Erreur détection : {e}")
            else:
                self.msleep(30)

    def stop(self):
        self.running = False
        self.wait(3000)


# ══════════════════════════════════════════════════════════════════
#  FENÊTRE PRINCIPALE
# ══════════════════════════════════════════════════════════════════

class CameraDialog(QDialog):
    """
    Fenêtre de capture caméra avec flux live et détection YOLO.
    Utilise les modèles pré-entraînés passés par app.py (get_model_pt).
    """

    def __init__(self, parent=None, project_id: str = "",
                 segments=None, ref_image=None, model_pt: str = "",
                 yolo_arch: str = "YOLOv8", yolo_size: str = "n"):
        super().__init__(parent)
        self.setStyleSheet(_STYLE)
        self.setMinimumSize(980, 820)

        self.project_id = project_id
        self.segments   = segments or []
        self.ref_image  = ref_image
        self.yolo_arch  = yolo_arch
        self.yolo_size  = yolo_size
        self.model_pt   = self._resolve_model_pt(
            model_pt, project_id, yolo_arch, yolo_size)

        pt_name = Path(self.model_pt).name if self.model_pt else "ABSENT"
        self.setWindowTitle(
            f"Capture Camera — {project_id}  "
            f"[{yolo_arch}-{yolo_size}]  modele : {pt_name}")

        # État interne
        self.camera           = None
        self.capture_thread   = None
        self.detection_thread = None
        self.captured_image   = None
        self.current_frame    = None
        self._detections      = []
        self._is_connected    = False

        # Charger les paramètres sauvegardés
        self._params = _load_params()

        self._build_ui()
        self._refresh_webcam_list()
        self._on_source_type_changed()
        self._update_buttons_state(False)

    # ── Résolution modèle ────────────────────────────────────────
    @staticmethod
    def _resolve_model_pt(provided: str, test_key: str,
                          arch: str, size: str) -> str:
        if provided and Path(provided).is_file():
            return provided
        try:
            from config import get_model_pt
            pt = get_model_pt(test_key, arch, size)
            if pt:
                return pt
        except Exception as e:
            logger.warning(f"get_model_pt : {e}")
        return ""

    # ── Construction UI ──────────────────────────────────────────
    def _build_ui(self):
        p = self._params
        root = QVBoxLayout(self)
        root.setSpacing(6)
        root.setContentsMargins(10, 8, 10, 8)

        # ── Source ───────────────────────────────────────────────
        grp_src = QGroupBox("Source camera")
        sl = QHBoxLayout(grp_src)
        sl.setSpacing(8)

        sl.addWidget(QLabel("Type :"))
        self.cmb_type = QComboBox()
        self.cmb_type.addItem("Basler ace2 (reelle)", "basler")
        self.cmb_type.addItem("Webcam PC",            "webcam")
        self.cmb_type.addItem("Simulation (Mock)",    "mock")
        self.cmb_type.currentIndexChanged.connect(self._on_source_type_changed)
        sl.addWidget(self.cmb_type, stretch=2)

        sl.addWidget(QLabel("Webcam :"))
        self.cmb_webcam = QComboBox()
        self.cmb_webcam.setMinimumWidth(130)
        sl.addWidget(self.cmb_webcam, stretch=1)

        self.btn_refresh = QPushButton("Actualiser")
        self.btn_refresh.setFixedWidth(78)
        self.btn_refresh.clicked.connect(self._refresh_webcam_list)
        sl.addWidget(self.btn_refresh)

        sl.addWidget(self._vsep())

        self.btn_connect = QPushButton("Connecter")
        self.btn_connect.setObjectName("btn_connect")
        self.btn_connect.setFixedWidth(96)
        self.btn_connect.clicked.connect(self._connect)
        sl.addWidget(self.btn_connect)

        self.btn_disconnect = QPushButton("Deconnecter")
        self.btn_disconnect.setObjectName("btn_disconnect")
        self.btn_disconnect.setFixedWidth(106)
        self.btn_disconnect.clicked.connect(self._disconnect)
        sl.addWidget(self.btn_disconnect)

        sl.addStretch()

        pt_name  = Path(self.model_pt).name if self.model_pt else "Aucun — detection desactivee"
        pt_color = "#88FF88" if self.model_pt else "#FF8888"
        self.lbl_model = QLabel(f"Modele : {pt_name}")
        self.lbl_model.setStyleSheet(f"color:{pt_color};font-size:10px;")
        sl.addWidget(self.lbl_model)

        root.addWidget(grp_src)

        # ── Status ───────────────────────────────────────────────
        self.lbl_status = QLabel("Deconnecte")
        self.lbl_status.setStyleSheet(
            "color:#888;background:#111;padding:3px 8px;"
            "border-radius:4px;font-size:11px;")
        root.addWidget(self.lbl_status)

        # ── Preview ──────────────────────────────────────────────
        self.lbl_preview = QLabel("Cliquez sur Connecter pour demarrer le flux.")
        self.lbl_preview.setObjectName("preview_lbl")
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        root.addWidget(self.lbl_preview, stretch=1)

        # ── Paramètres caméra ────────────────────────────────────
        grp_cam = QGroupBox("Parametres camera Basler")
        cl = QHBoxLayout(grp_cam)
        cl.setSpacing(12)

        def _dbl(lo, hi, val, step, dec, w=82):
            s = QDoubleSpinBox()
            s.setRange(lo, hi); s.setValue(val)
            s.setSingleStep(step); s.setDecimals(dec)
            s.setMaximumWidth(w)
            return s

        def _int(lo, hi, val, w=68):
            s = QSpinBox()
            s.setRange(lo, hi); s.setValue(val)
            s.setMaximumWidth(w)
            return s

        def _sld(lo, hi, val, w=110):
            s = QSlider(Qt.Orientation.Horizontal)
            s.setRange(lo, hi); s.setValue(val)
            s.setMaximumWidth(w)
            return s

        # Exposition max auto (ms) — contrôle AutoExposureTimeUpperLimit
        cl.addWidget(QLabel("Expo max auto (ms) :"))
        self.spn_exposure = _dbl(0.1, 500.0, p["expo"], 0.5, 1)
        self.spn_exposure.setToolTip(
            "Limite supérieure d'exposition automatique (AutoExposureTimeUpperLimit)")
        self.spn_exposure.valueChanged.connect(self._on_exposure_changed)
        cl.addWidget(self.spn_exposure)

        cl.addWidget(self._vsep())

        # FPS (contrôle CaptureThread, pas la caméra directement)
        cl.addWidget(QLabel("FPS :"))
        self.spn_fps = _int(1, 60, p["fps"])
        self.sld_fps = _sld(1, 60, p["fps"])
        self.spn_fps.valueChanged.connect(self.sld_fps.setValue)
        self.sld_fps.valueChanged.connect(self.spn_fps.setValue)
        self.spn_fps.valueChanged.connect(self._on_fps_changed)
        cl.addWidget(self.spn_fps)
        cl.addWidget(self.sld_fps)

        cl.addStretch()
        root.addWidget(grp_cam)

        # ── Paramètres image + zoom + détection ──────────────────
        grp_img = QGroupBox("Image  |  Zoom  |  Detection YOLO")
        il = QHBoxLayout(grp_img)
        il.setSpacing(12)

        # Beta (gain logiciel)
        il.addWidget(QLabel("Beta :"))
        self.spn_beta = _dbl(0.1, 5.0, p["beta"], 0.05, 2, 72)
        self.sld_beta = _sld(10, 500, int(p["beta"] * 100))
        self.spn_beta.valueChanged.connect(
            lambda v: self.sld_beta.setValue(int(v * 100)))
        self.sld_beta.valueChanged.connect(
            lambda v: self.spn_beta.setValue(v * 0.01))
        il.addWidget(self.spn_beta)
        il.addWidget(self.sld_beta)

        # Checkbox améliorer contraste
        self.chk_enhance = QCheckBox("Améliorer contraste")
        self.chk_enhance.setChecked(bool(p.get("enhance", False)))
        self.chk_enhance.setToolTip(
            "Applique CLAHE + sharpening sur le flux\n"
            "(décocher pour couleurs naturelles brutes)")
        il.addWidget(self.chk_enhance)

        il.addWidget(self._vsep())

        # ── ZOOM (FIX 1) ─────────────────────────────────────────
        # Contrôle BaslerCamera.zoom (crop centré dans grab_frame)
        il.addWidget(QLabel("Zoom (x) :"))
        self.spn_zoom = _dbl(1.0, 5.0, p["zoom"], 0.1, 1, 72)
        self.spn_zoom.setToolTip(
            "Zoom = crop centré dans grab_frame() (comme basler.py).\n"
            "1.0 = image entière   2.0 = crop 50% central")
        self.sld_zoom = _sld(10, 50, int(p["zoom"] * 10))
        self.spn_zoom.valueChanged.connect(
            lambda v: self.sld_zoom.setValue(int(v * 10)))
        self.sld_zoom.valueChanged.connect(
            lambda v: self.spn_zoom.setValue(v * 0.1))
        self.spn_zoom.valueChanged.connect(self._on_zoom_changed)
        il.addWidget(self.spn_zoom)
        il.addWidget(self.sld_zoom)

        il.addWidget(self._vsep())

        # Seuil détection
        il.addWidget(QLabel("Conf YOLO :"))
        self.spn_conf = _dbl(0.05, 0.95, p["conf"], 0.05, 2, 72)
        self.sld_conf = _sld(5, 95, int(p["conf"] * 100))
        self.spn_conf.valueChanged.connect(
            lambda v: self.sld_conf.setValue(int(v * 100)))
        self.sld_conf.valueChanged.connect(
            lambda v: self.spn_conf.setValue(v * 0.01))
        self.spn_conf.valueChanged.connect(self._on_conf_changed)
        il.addWidget(self.spn_conf)
        il.addWidget(self.sld_conf)

        il.addWidget(self._vsep())

        self.lbl_det = QLabel("Detections : 0")
        self.lbl_det.setStyleSheet("color:#88FF88;font-size:10px;min-width:90px;")
        il.addWidget(self.lbl_det)

        il.addStretch()
        root.addWidget(grp_img)

        # ── Boutons bas ──────────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        self.btn_capture = QPushButton("📷  Capturer l'image")
        self.btn_capture.setObjectName("btn_capture")
        self.btn_capture.clicked.connect(self._capture)
        btn_row.addWidget(self.btn_capture, stretch=2)

        btn_row.addStretch(1)

        self.btn_ok = QPushButton("OK — Charger dans l'application")
        self.btn_ok.setObjectName("btn_ok")
        self.btn_ok.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_ok)

        self.btn_cancel = QPushButton("Annuler")
        self.btn_cancel.setObjectName("btn_cancel")
        self.btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_cancel)

        root.addLayout(btn_row)

    # ── Helpers UI ───────────────────────────────────────────────
    @staticmethod
    def _vsep():
        f = QFrame()
        f.setFrameShape(QFrame.Shape.VLine)
        f.setStyleSheet("color:#333;")
        return f

    def _set_status(self, msg: str, color: str = "#888888"):
        self.lbl_status.setText(msg)
        self.lbl_status.setStyleSheet(
            f"color:{color};background:#111;padding:3px 8px;"
            "border-radius:4px;font-size:11px;")

    # ── Source caméra ────────────────────────────────────────────
    def _on_source_type_changed(self):
        mode = self.cmb_type.currentData()
        is_webcam = (mode == "webcam")
        self.cmb_webcam.setVisible(is_webcam)
        self.btn_refresh.setVisible(is_webcam)

    def _refresh_webcam_list(self):
        self.cmb_webcam.clear()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            available = WebcamCamera.list_available_cameras()
        finally:
            QApplication.restoreOverrideCursor()
        if available:
            for idx in available:
                self.cmb_webcam.addItem(f"Webcam {idx}", idx)
        else:
            self.cmb_webcam.addItem("Aucune detectee", None)

    # ── État boutons ─────────────────────────────────────────────
    def _update_buttons_state(self, connected: bool):
        self._is_connected = connected
        self.btn_connect.setEnabled(not connected)
        self.btn_disconnect.setEnabled(connected)
        self.cmb_type.setEnabled(not connected)
        self.cmb_webcam.setEnabled(not connected)
        self.btn_refresh.setEnabled(not connected)
        self.btn_capture.setEnabled(connected)
        self.btn_ok.setEnabled(False)

    # ── Connexion ────────────────────────────────────────────────
    def _connect(self):
        mode = self.cmb_type.currentData()
        self._set_status("Connexion en cours...", "#FF9900")
        QApplication.processEvents()

        try:
            if mode == "basler":
                # Zoom lu depuis le spinbox pour initialiser la caméra
                zoom_val = self.spn_zoom.value()
                cam = BaslerCamera(
                    exposure_time_ms=self.spn_exposure.value(),
                    gain_db=0.0,
                    zoom=zoom_val
                )
                if not cam.connect():
                    self._set_status(
                        "Basler non trouvee — verifiez cable et PyPylon", "#FF4444")
                    QMessageBox.warning(self, "Basler introuvable",
                        "Aucune caméra Basler détectée.\n\n"
                        "• Vérifiez le câble USB / GigE\n"
                        "• Installez les drivers Basler Pylon\n"
                        "• pip install pypylon\n\n"
                        "Sélectionnez Webcam ou Simulation pour tester.")
                    return

            elif mode == "webcam":
                idx = self.cmb_webcam.currentData()
                if idx is None:
                    self._set_status("Aucune webcam disponible", "#FF4444")
                    return
                cam = WebcamCamera(camera_index=idx)
                if not cam.connect():
                    self._set_status("Webcam inaccessible", "#FF4444")
                    return

            else:  # mock
                cam = MockCamera()
                cam.connect()

            self.camera = cam

            # Démarrer le flux live
            fps = self.spn_fps.value()
            self.capture_thread = CaptureThread(self.camera, target_fps=fps)
            self.capture_thread.frame_ready.connect(self._on_frame)
            self.capture_thread.error_occurred.connect(self._on_error)
            self.capture_thread.start()

            # Démarrer la détection YOLO si modèle disponible
            if self.model_pt and Path(self.model_pt).is_file():
                self.detection_thread = DetectionThread(
                    self.model_pt, conf=self.spn_conf.value())
                self.detection_thread.detection_done.connect(self._on_detections)
                self.detection_thread.start()
                logger.info(f"Détection YOLO : {self.model_pt}")
            else:
                logger.warning(
                    f"Détection YOLO désactivée — best.pt absent "
                    f"({self.project_id}/{self.yolo_arch}-{self.yolo_size})")

            # Status
            props = cam.get_properties()
            w, h  = props.get("width", "?"), props.get("height", "?")
            if mode == "mock":
                self._set_status(
                    f"Simulation active ({w}x{h})", "#AAAAFF")
            elif mode == "webcam":
                self._set_status(
                    f"Webcam {idx} connectee ({w}x{h})", "#AAFFAA")
            else:
                model_name = props.get("model", "Basler")
                zoom_val   = props.get("zoom", self.spn_zoom.value())
                self._set_status(
                    f"{model_name} connectee — zoom={zoom_val:.1f}x  "
                    f"live actif ({w}x{h})", "#AAFFAA")

            self._update_buttons_state(True)

        except Exception as e:
            logger.exception(f"Erreur connexion : {e}")
            self._set_status(f"Erreur : {str(e)[:60]}", "#FF4444")
            self._cleanup()

    def _disconnect(self):
        self._save_current_params()
        self._cleanup()
        self._update_buttons_state(False)
        self._detections = []
        self.lbl_det.setText("Detections : 0")
        self.lbl_preview.setPixmap(QPixmap())
        self.lbl_preview.setText("Camera deconnectee. Cliquez sur Connecter.")
        self._set_status("Deconnecte", "#888888")

    def _cleanup(self):
        if self.capture_thread:
            self.capture_thread.stop()
            self.capture_thread = None
        if self.detection_thread:
            self.detection_thread.stop()
            self.detection_thread = None
        if self.camera:
            try:
                self.camera.stop()
            except Exception:
                pass
            self.camera = None

    def _save_current_params(self):
        _save_params(
            fps     = self.spn_fps.value(),
            expo    = self.spn_exposure.value(),
            gain    = 0.0,
            beta    = self.spn_beta.value(),
            zoom    = self.spn_zoom.value(),
            conf    = self.spn_conf.value(),
            enhance = self.chk_enhance.isChecked(),
        )

    # ── Slots flux ───────────────────────────────────────────────
    def _on_frame(self, frame: np.ndarray):
        self.current_frame = frame.copy()
        if self.detection_thread and self.detection_thread.isRunning():
            self.detection_thread.submit_frame(frame)
        self._display(frame)

    def _on_detections(self, detections: list):
        self._detections = detections
        self.lbl_det.setText(f"Detections : {len(detections)}")
        if self.current_frame is not None:
            self._display(self.current_frame)

    def _on_error(self, msg: str):
        logger.error(msg)
        self._set_status(f"Erreur flux : {msg[:50]}", "#FF4444")

    # ── Affichage (FIX 2 — sans conversion gris) ─────────────────
    def _display(self, frame: np.ndarray):
        try:
            beta    = self.spn_beta.value()
            enhance = self.chk_enhance.isChecked()
            proc    = preprocess_lcd(frame.copy(), beta=beta, enhance=enhance)

            # Dessiner les boîtes YOLO en VERT
            for det in self._detections:
                x1, y1, x2, y2 = [int(v) for v in det["box"]]
                conf = det["conf"]
                name = det.get("name", "")
                cv2.rectangle(proc, (x1, y1), (x2, y2), (0, 255, 0), 2)
                txt = f"{name} {conf:.2f}" if name else f"{conf:.2f}"
                cv2.putText(proc, txt, (x1, max(y1 - 4, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (0, 255, 0), 1, cv2.LINE_AA)

            # Letterbox — préserver le ratio
            h, w   = proc.shape[:2]
            disp_w = max(self.lbl_preview.width(),  300)
            disp_h = max(self.lbl_preview.height(), 200)
            scale  = min(disp_w / w, disp_h / h)
            nw, nh = int(w * scale), int(h * scale)
            disp   = cv2.resize(proc, (nw, nh), interpolation=cv2.INTER_LINEAR)

            # BGR → RGB pour QImage (UNIQUE conversion couleur — pas de gris)
            rgb  = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.data, nw, nh, nw * 3, QImage.Format.Format_RGB888)
            self.lbl_preview.setPixmap(QPixmap.fromImage(qimg))

        except Exception as e:
            logger.error(f"Erreur affichage : {e}")

    # ── Slots paramètres ─────────────────────────────────────────
    def _on_exposure_changed(self, val: float):
        """Mise à jour exposition en direct sur Basler."""
        if self.camera and isinstance(self.camera, BaslerCamera):
            self.camera.set_exposure_time(val)

    def _on_fps_changed(self, val: int):
        if self.capture_thread:
            self.capture_thread.set_fps(val)

    def _on_zoom_changed(self, val: float):
        """
        FIX 1 — Zoom en temps réel :
        Transmet le nouveau zoom à BaslerCamera.set_zoom()
        → grab_frame() appliquera le crop centré à la prochaine frame.
        """
        if self.camera and isinstance(self.camera, BaslerCamera):
            self.camera.set_zoom(val)

    def _on_conf_changed(self, val: float):
        if self.detection_thread:
            self.detection_thread.set_conf(val)

    # ── Capture finale ───────────────────────────────────────────
    def _capture(self):
        if self.current_frame is None:
            QMessageBox.warning(self, "Attention", "Aucune frame disponible.")
            return
        beta    = self.spn_beta.value()
        enhance = self.chk_enhance.isChecked()
        self.captured_image = preprocess_lcd(
            self.current_frame.copy(), beta=beta, enhance=enhance)
        self._save_current_params()
        self.btn_ok.setEnabled(True)
        QMessageBox.information(
            self, "Capture reussie",
            "Image capturee.\n"
            "Cliquez sur OK pour la charger dans l'application.")

    # ── API publique ─────────────────────────────────────────────
    def get_captured_image(self) -> Optional[np.ndarray]:
        return self.captured_image

    def closeEvent(self, event):
        self._save_current_params()
        self._cleanup()
        event.accept()