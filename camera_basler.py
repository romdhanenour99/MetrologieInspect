"""
camera_basler.py — Gestion caméras (Basler / Webcam / Mock)
============================================================
CONFIG BASLER EXACTE depuis basler.py :
  • ExposureAuto     : Continuous  (limit 20 000 µs)
  • GainAuto         : Continuous
  • BalanceWhiteAuto : Continuous
  • Gamma            : 1.5
  • FPS              : 10 (AcquisitionFrameRate)
  • Converter        : BGR8packed  → COULEURS NATURELLES (pas de gris)
  • Zoom             : crop centré + resize 1280×960 (correction déviation)

grab_frame() reproduit exactement la boucle de basler.py :
  new_w = int(w / zoom)
  new_h = int(h / zoom)
  x1 = (w - new_w) // 2
  y1 = (h - new_h) // 2
  cropped = frame[y1:y1+new_h, x1:x1+new_w]
  frame_zoomed = cv2.resize(cropped, (1280, 960))
"""

import cv2
import numpy as np
import logging
import time
from typing import Optional, List

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
#  BASLER CAMERA
# ══════════════════════════════════════════════════════════════════

class BaslerCamera:
    """
    Caméra Basler via PyPylon — config identique à basler.py.
    grab_frame() applique le zoom centré pour corriger la déviation d'axe.
    """

    OUT_W = 1280   # résolution de sortie fixe (identique à basler.py)
    OUT_H = 960

    def __init__(self, exposure_time_ms: float = 10.0,
                 gain_db: float = 0.0,
                 zoom: float = 1.0):
        """
        zoom : facteur de crop centré (2.0 = crop moitié centrale,
               identique à basler.py ; 1.0 = pas de crop)
        """
        self.exposure_time_ms = exposure_time_ms
        self.gain_db          = gain_db
        self.zoom             = max(1.0, zoom)
        self.is_open          = False
        self._camera          = None
        self._pylon           = None
        self._grabbing        = False
        self._converter       = None
        self._init_pylon()

    def _init_pylon(self):
        try:
            from pypylon import pylon
            self._pylon = pylon
            logger.info("PyPylon chargé")
        except ImportError:
            logger.warning("PyPylon non installé — pip install pypylon")
            self._pylon = None

    # ── Connexion ─────────────────────────────────────────────────
    def connect(self) -> bool:
        if self._pylon is None:
            logger.error("PyPylon non disponible")
            return False
        try:
            tl_factory = self._pylon.TlFactory.GetInstance()
            devices    = tl_factory.EnumerateDevices()
            if not devices:
                logger.error("Aucune caméra Basler trouvée")
                return False

            self._camera = self._pylon.InstantCamera(
                tl_factory.CreateDevice(devices[0])
            )
            self._camera.Open()
            time.sleep(0.3)  # stabilisation hardware

            # ── Converter BGR8packed — CLEF pour éviter le noir/blanc ──
            self._converter = self._pylon.ImageFormatConverter()
            self._converter.OutputPixelFormat  = self._pylon.PixelType_BGR8packed
            self._converter.OutputBitAlignment = self._pylon.OutputBitAlignment_MsbAligned

            self._configure()
            self.is_open = True
            logger.info(f"Basler connectée : {devices[0].GetModelName()}")
            return True
        except Exception as e:
            logger.error(f"Erreur connexion Basler : {e}")
            self.is_open = False
            return False

    # ── Configuration (identique à basler.py) ─────────────────────
    def _configure(self):
        """
        Config exacte de basler.py :
          ExposureAuto=Continuous + AutoExposureTimeUpperLimit=20000
          GainAuto=Continuous
          BalanceWhiteAuto=Continuous
          Gamma=1.5
          AcquisitionFrameRateEnable=True  +  AcquisitionFrameRate=10
        """
        if not self._camera:
            return
        try:
            nodemap = self._camera.GetNodeMap()

            exp_auto = nodemap.GetNode("ExposureAuto")
            if exp_auto:
                exp_auto.SetValue("Continuous")

            exp_limit = nodemap.GetNode("AutoExposureTimeUpperLimit")
            if exp_limit:
                exp_limit.SetValue(20000)      # 20 ms max

            gain_auto = nodemap.GetNode("GainAuto")
            if gain_auto:
                gain_auto.SetValue("Continuous")

            wb_auto = nodemap.GetNode("BalanceWhiteAuto")
            if wb_auto:
                wb_auto.SetValue("Continuous")

            gamma = nodemap.GetNode("Gamma")
            if gamma:
                gamma.SetValue(1.5)

            fps_enable = nodemap.GetNode("AcquisitionFrameRateEnable")
            if fps_enable:
                fps_enable.SetValue(True)

            fps_node = nodemap.GetNode("AcquisitionFrameRate")
            if fps_node:
                fps_node.SetValue(10.0)

            # Démarrer grabbing continu
            self._camera.StartGrabbing(self._pylon.GrabStrategy_LatestImageOnly)
            self._grabbing = True
            logger.info("Basler OK (ExposureAuto/GainAuto/WBAuto/Gamma/FPS=10)")

        except Exception as e:
            logger.warning(f"Configuration Basler partielle : {e}")
            # Tentative de démarrage minimal si config partielle
            try:
                if not self._grabbing:
                    self._camera.StartGrabbing(
                        self._pylon.GrabStrategy_LatestImageOnly)
                    self._grabbing = True
            except Exception as e2:
                logger.error(f"Démarrage grabbing impossible : {e2}")

    # ── Flux continu (identique à la boucle basler.py) ────────────
    def grab_frame(self) -> Optional[np.ndarray]:
        """
        Récupère un frame BGR, applique le zoom centré.
        Identique à la boucle while de basler.py :
          img = converter.Convert(grab) → frame = img.GetArray()
          cropped = frame[y1:y1+new_h, x1:x1+new_w]
          return cv2.resize(cropped, (1280, 960))
        """
        if not self._camera or not self._grabbing:
            return None
        try:
            result = self._camera.RetrieveResult(
                5000, self._pylon.TimeoutHandling_ThrowException
            )
            if not result.GrabSucceeded():
                result.Release()
                return None

            # Conversion BGR8packed → couleurs naturelles
            img_conv = self._converter.Convert(result)
            frame    = img_conv.GetArray().copy()
            result.Release()

            # Zoom centré → correction déviation caméra
           # return self._apply_zoom(frame)

        except Exception as e:
            logger.warning(f"grab_frame Basler : {e}")
            return None

    def _apply_zoom(self, frame: np.ndarray) -> np.ndarray:
        """
        Crop centré + resize → OUT_W × OUT_H.
        Logique exacte de basler.py (zoom=2) :
          new_w = int(w / zoom)
          new_h = int(h / zoom)
          x1 = (w - new_w) // 2
          y1 = (h - new_h) // 2
          cropped = frame[y1:y1+new_h, x1:x1+new_w]
          frame_zoomed = cv2.resize(cropped, (1280, 960))
        """
        if self.zoom <= 1.0:
            return cv2.resize(frame, (self.OUT_W, self.OUT_H),
                              interpolation=cv2.INTER_LINEAR)
        h, w  = frame.shape[:2]
        new_w = max(1, int(w / self.zoom))
        new_h = max(1, int(h / self.zoom))
        x1    = (w - new_w) // 2
        y1    = (h - new_h) // 2
        cropped = frame[y1:y1 + new_h, x1:x1 + new_w]
        return cv2.resize(cropped, (self.OUT_W, self.OUT_H),
                          interpolation=cv2.INTER_LINEAR)

    # ── Capture unique ────────────────────────────────────────────
    def capture(self) -> Optional[np.ndarray]:
        """Capture une image via le flux courant (qualité identique au live)."""
        return self.grab_frame()

    # ── Mise à jour en direct ─────────────────────────────────────
    def set_exposure_time(self, exposure_ms: float):
        """
        Ajuste la limite supérieure d'exposition automatique
        (AutoExposureTimeUpperLimit) sans stopper le flux.
        """
        if not self.is_open or self._camera is None:
            return
        try:
            nodemap   = self._camera.GetNodeMap()
            exp_limit = nodemap.GetNode("AutoExposureTimeUpperLimit")
            if exp_limit:
                exp_limit.SetValue(float(exposure_ms) * 1000.0)
            self.exposure_time_ms = exposure_ms
        except Exception as e:
            logger.warning(f"set_exposure_time : {e}")

    def set_gain(self, gain_db: float):
        """En mode GainAuto=Continuous ce paramètre est conservé pour compatibilité."""
        self.gain_db = gain_db

    def set_zoom(self, zoom: float):
        """Mise à jour du zoom en temps réel (appliqué à la prochaine frame)."""
        self.zoom = max(1.0, float(zoom))

    def get_properties(self) -> dict:
        if not self._camera or not self.is_open:
            return {"type": "Basler", "status": "disconnected",
                    "width": self.OUT_W, "height": self.OUT_H}
        try:
            return {
                "type":        "Basler",
                "model":       self._camera.GetDeviceInfo().GetModelName(),
                "width":       self.OUT_W,
                "height":      self.OUT_H,
                "exposure_ms": self.exposure_time_ms,
                "gain_db":     self.gain_db,
                "zoom":        self.zoom,
            }
        except Exception:
            return {"type": "Basler", "status": "connected",
                    "width": self.OUT_W, "height": self.OUT_H}

    # ── Déconnexion ───────────────────────────────────────────────
    def stop(self):
        self.disconnect()

    def disconnect(self):
        try:
            if self._grabbing and self._camera:
                try:
                    self._camera.StopGrabbing()
                except Exception:
                    pass
                self._grabbing = False
            if self._camera:
                self._camera.Close()
                self._camera = None
            self.is_open = False
            logger.info("Basler déconnectée")
        except Exception as e:
            logger.error(f"Erreur déconnexion Basler : {e}")

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *_):
        self.disconnect()


# ══════════════════════════════════════════════════════════════════
#  WEBCAM PC
# ══════════════════════════════════════════════════════════════════

class WebcamCamera:
    """Webcam PC via OpenCV."""

    def __init__(self, camera_index: int = 0,
                 width: int = 1280, height: int = 720):
        self.camera_index = camera_index
        self.width        = width
        self.height       = height
        self.is_open      = False
        self._cap         = None

    def connect(self) -> bool:
        try:
            self._cap = cv2.VideoCapture(self.camera_index)
            if not self._cap.isOpened():
                logger.error(f"Webcam {self.camera_index} inaccessible")
                return False
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for _ in range(3):
                self._cap.read()   # frames de chauffe
            self.is_open = True
            logger.info(f"Webcam {self.camera_index} connectée")
            return True
        except Exception as e:
            logger.error(f"Erreur connexion Webcam : {e}")
            return False

    def grab_frame(self) -> Optional[np.ndarray]:
        if not self.is_open or self._cap is None:
            return None
        ret, frame = self._cap.read()
        return frame if ret else None

    def capture(self) -> Optional[np.ndarray]:
        return self.grab_frame()

    def set_exposure_time(self, exposure_ms: float):
        pass

    def set_gain(self, gain_db: float):
        pass

    def set_zoom(self, zoom: float):
        pass

    def get_properties(self) -> dict:
        if not self._cap or not self.is_open:
            return {"type": "Webcam", "status": "disconnected"}
        return {
            "type":   "Webcam",
            "index":  self.camera_index,
            "width":  int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }

    def stop(self):
        self.disconnect()

    def disconnect(self):
        if self._cap:
            self._cap.release()
            self._cap = None
        self.is_open = False
        logger.info("Webcam déconnectée")

    @staticmethod
    def list_available_cameras() -> List[int]:
        available = []
        for i in range(10):
            try:
                cap = cv2.VideoCapture(i)
                if cap.isOpened():
                    ret, _ = cap.read()
                    cap.release()
                    if ret:
                        available.append(i)
            except Exception:
                pass
        return available

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *_):
        self.disconnect()


# ══════════════════════════════════════════════════════════════════
#  MOCK CAMERA — frames colorées BGR (test sans hardware)
# ══════════════════════════════════════════════════════════════════

class MockCamera:
    """Simulation — génère des frames BGR colorées (pas de gris)."""

    def __init__(self, width: int = 1280, height: int = 960):
        self.width        = width
        self.height       = height
        self.is_open      = False
        self._frame_count = 0

    def connect(self) -> bool:
        self.is_open = True
        logger.info("MockCamera connectée")
        return True

    def grab_frame(self) -> Optional[np.ndarray]:
        """Frame BGR colorée — identique au format de sortie Basler BGR8packed."""
        if not self.is_open:
            return None
        self._frame_count += 1
        h, w = self.height, self.width
        frame = np.zeros((h, w, 3), dtype=np.uint8)

        # Fond dégradé coloré (prouve l'absence de filtre gris)
        for x in range(w):
            frame[:, x] = [int((w - x) * 200 // w) + 30,
                           int(x * 200 // w),
                           0]
        # Grille
        for y in range(0, h, 80):
            cv2.line(frame, (0, y), (w, y), (55, 55, 55), 1)
        for x in range(0, w, 80):
            cv2.line(frame, (x, 0), (x, h), (55, 55, 55), 1)

        # Texte
        cv2.putText(frame,
            f"SIMULATION  {w}x{h}  #frame {self._frame_count}",
            (30, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
            (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "Basler — aucun hardware",
            (30, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            (0, 220, 255), 1, cv2.LINE_AA)

        # Objet centré simulant la zone LCD après zoom
        cx, cy = w // 2, h // 2
        cv2.rectangle(frame,
            (cx - 130, cy - 90), (cx + 130, cy + 90),
            (0, 200, 80), 3)
        cv2.putText(frame, "LCD", (cx - 28, cy + 12),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 80), 2)
        return frame

    def capture(self) -> Optional[np.ndarray]:
        return self.grab_frame()

    def set_exposure_time(self, exposure_ms: float):
        pass

    def set_gain(self, gain_db: float):
        pass

    def set_zoom(self, zoom: float):
        pass

    def get_properties(self) -> dict:
        return {"type": "Mock", "width": self.width, "height": self.height}

    def stop(self):
        self.disconnect()

    def disconnect(self):
        self.is_open = False
        logger.info("MockCamera déconnectée")

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *_):
        self.disconnect()