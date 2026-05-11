"""
train_manager.py — Gestionnaire d'entraînement YOLOv8/v11-OBB
==============================================================
Script INDÉPENDANT de main.py.
Lance : python train_manager.py

Fonctionnalités :
  - 3 onglets (un par commande/test)
  - Choix modèle : YOLOv8 ou YOLOv11, taille n/s/m/l/x
  - Bouton Entraîner + choix dossier dataset
  - Courbes en temps réel : box_loss, cls_loss, accuracy (mAP50)
  - Validation avec métriques complètes
  - Visionneuse images avec navigation clavier (← →)
  - Rapport HTML auto
"""

import sys, os, json, cv2, re, datetime
import numpy as np
from pathlib import Path
from PyQt6.QtWidgets import *
from PyQt6.QtGui import *
from PyQt6.QtCore import *

# Import config (chemin relatif au script)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from config import PROJECTS_CONFIG, YOLO_MODELS
except ImportError:
    # Fallback si config.py non trouvé
    PROJECTS_CONFIG = {
        "Test 1": {"name": "Commande 1",
                   "ref":  r"D:\stage2026\Mon projet\nv changement 6\Test 1\test 1.png",
                   "dataset_dir": r"D:\stage2026\Mon projet\Test 1\dataset",
                   "model_dir":   r"D:\stage2026\Mon projet\Test 1\modele"},
        "Test 2": {"name": "Commande 2",
                   "ref":  r"D:\stage2026\Mon projet\nv changement 6\Test 2\test 2.jpg",
                   "dataset_dir": r"D:\stage2026\Mon projet\Test 2\dataset",
                   "model_dir":   r"D:\stage2026\Mon projet\Test 2\modele"},
        "Test 3": {"name": "Commande 3",
                   "ref":  r"D:\stage2026\Mon projet\nv changement 6\Test 3\test 3.png",
                   "dataset_dir": r"D:\stage2026\Mon projet\Test 3\dataset",
                   "model_dir":   r"D:\stage2026\Mon projet\Test 3\modele"},
    }
    YOLO_MODELS = {
        "YOLOv8":  {"n":"yolov8n-obb.pt","s":"yolov8s-obb.pt","m":"yolov8m-obb.pt",
                    "l":"yolov8l-obb.pt","x":"yolov8x-obb.pt"},
        "YOLOv11": {"n":"yolo11n-obb.pt","s":"yolo11s-obb.pt","m":"yolo11m-obb.pt",
                    "l":"yolo11l-obb.pt","x":"yolo11x-obb.pt"},
    }

# ══════════════════════════════════════════════════════════════════
#  STYLE
# ══════════════════════════════════════════════════════════════════
DARK = """
QWidget{background:#0F0F0F;color:#E0E0E0;font-family:'Segoe UI';font-size:13px;}
QFrame#card{background:#151515;border:1px solid #333;border-radius:8px;}
QPushButton{background:#2A2A2A;border:1px solid #444;padding:8px 16px;
    border-radius:5px;color:#DDD;font-weight:bold;}
QPushButton:hover{background:#333;border-color:#00AEEF;color:white;}
QPushButton:disabled{background:#1A1A1A;color:#555;border-color:#333;}
QPushButton#train_btn{background:#1A4A6A;border-color:#00AEEF;color:#00AEEF;font-size:14px;}
QPushButton#train_btn:hover{background:#1E5A80;}
QPushButton#eval_btn{background:#1A5A30;border-color:#2A8A50;color:#AAFFAA;}
QPushButton#stop_btn{background:#5A1A1A;border-color:#FF4040;color:#FF6060;}
QPushButton#viewer_btn{background:#3A2A5A;border-color:#7A5AEF;color:#BBA0FF;}
QTextEdit{background:#111;border:1px solid #333;font-family:'Courier New';font-size:12px;}
QProgressBar{background:#1A1A1A;border:1px solid #333;border-radius:4px;
    text-align:center;height:20px;}
QProgressBar::chunk{background:qlineargradient(x1:0,y1:0,x2:1,y2:0,
    stop:0 #005A8A,stop:1 #00AEEF);border-radius:4px;}
QTabWidget::pane{border:1px solid #333;background:#0F0F0F;}
QTabBar::tab{background:#1A1A1A;color:#888;padding:10px 24px;
    border:1px solid #333;border-bottom:none;font-weight:bold;}
QTabBar::tab:selected{background:#0F0F0F;color:#00AEEF;
    border-bottom:2px solid #00AEEF;}
QGroupBox{border:1px solid #333;border-radius:6px;margin-top:12px;
    padding-top:10px;color:#00AEEF;font-weight:bold;font-size:12px;}
QGroupBox::title{subcontrol-origin:margin;left:10px;padding:0 6px;}
QSpinBox,QDoubleSpinBox,QComboBox,QLineEdit{background:#1A1A1A;color:#DDD;
    border:1px solid #444;border-radius:3px;padding:5px;}
QComboBox QAbstractItemView{background:#1A1A1A;color:#DDD;border:1px solid #444;}
QComboBox::drop-down{border:none;}
QScrollBar:vertical{background:#111;width:8px;border-radius:4px;}
QScrollBar::handle:vertical{background:#444;border-radius:4px;}
QLabel#ok_lbl{color:#AAFFAA;font-weight:bold;}
QLabel#ko_lbl{color:#FF6060;font-weight:bold;}
QLabel#warn_lbl{color:#FF9900;font-weight:bold;}
QSplitter::handle{background:#333;}
"""

# ══════════════════════════════════════════════════════════════════
#  WIDGET COURBES EN TEMPS RÉEL
# ══════════════════════════════════════════════════════════════════
class CurvesWidget(QWidget):
    """Affiche box_loss, cls_loss, mAP50 en temps réel."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(200)
        self._data = {
            "box_loss": [],
            "cls_loss": [],
            "mAP50":    [],
        }
        self._colors = {
            "box_loss": QColor("#FF6060"),
            "cls_loss": QColor("#FF9900"),
            "mAP50":    QColor("#00AEEF"),
        }
        self._labels = {
            "box_loss": "Box Loss",
            "cls_loss": "Cls Loss",
            "mAP50":    "mAP50 (accuracy)",
        }

    def add_point(self, key, value):
        if key in self._data:
            self._data[key].append(float(value))
            self.update()

    def reset(self):
        for k in self._data:
            self._data[k] = []
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        margin = 45

        # Fond
        p.fillRect(0, 0, W, H, QColor("#0D0D0D"))
        p.setPen(QPen(QColor("#222"), 1))
        # Grille
        for i in range(5):
            y = margin + (H - 2*margin) * i // 4
            p.drawLine(margin, y, W - 10, y)
        for i in range(6):
            x = margin + (W - margin - 10) * i // 5
            p.drawLine(x, margin, x, H - margin)

        # Axes
        p.setPen(QPen(QColor("#555"), 1))
        p.drawLine(margin, margin, margin, H - margin)
        p.drawLine(margin, H - margin, W - 10, H - margin)

        # Légende
        font = QFont("Segoe UI", 9)
        p.setFont(font)
        lx = margin + 5
        for i, (key, col) in enumerate(self._colors.items()):
            p.setPen(col)
            p.drawText(lx + i * 130, margin - 5, f"— {self._labels[key]}")

        # Courbes
        for key, col in self._colors.items():
            vals = self._data[key]
            if len(vals) < 2:
                continue
            # Normaliser
            vmin = min(vals); vmax = max(vals)
            rng = max(vmax - vmin, 1e-6)
            n = len(vals)
            pts = []
            for i, v in enumerate(vals):
                x = margin + (W - margin - 10) * i / max(n - 1, 1)
                y = H - margin - (H - 2*margin) * (v - vmin) / rng
                pts.append(QPointF(x, y))
            pen = QPen(col, 2, Qt.PenStyle.SolidLine)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            for i in range(len(pts) - 1):
                p.drawLine(pts[i], pts[i+1])
            # Point courant
            if pts:
                p.setBrush(col)
                p.drawEllipse(pts[-1], 4, 4)
                last_val = vals[-1]
                p.setFont(QFont("Segoe UI", 8))
                p.drawText(int(pts[-1].x()) + 6, int(pts[-1].y()) - 3,
                           f"{last_val:.4f}")

        # Labels axes Y
        p.setPen(QColor("#666"))
        p.setFont(QFont("Segoe UI", 8))
        p.drawText(2, margin, "1.0")
        p.drawText(2, H - margin + 4, "0.0")

        p.end()

# ══════════════════════════════════════════════════════════════════
#  LOG WIDGET
# ══════════════════════════════════════════════════════════════════
class LogWidget(QTextEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)

    def _ts(self):
        return datetime.datetime.now().strftime("%H:%M:%S")

    def log(self, msg, color="#DDD"):
        ts = self._ts()
        self.append(f'<span style="color:#444;">[{ts}]</span> '
                    f'<span style="color:{color};">{msg}</span>')
        sb = self.verticalScrollBar()
        sb.setValue(sb.maximum())

    def ok(self, m):   self.log(f"✔  {m}", "#AAFFAA")
    def err(self, m):  self.log(f"✗  {m}", "#FF6060")
    def warn(self, m): self.log(f"⚠  {m}", "#FF9900")
    def info(self, m): self.log(m, "#00AEEF")
    def plain(self, m):self.log(m, "#DDD")

# ══════════════════════════════════════════════════════════════════
#  WORKER ENTRAÎNEMENT
# ══════════════════════════════════════════════════════════════════
class TrainWorker(QThread):
    log_signal   = pyqtSignal(str, str)    # (msg, couleur)
    epoch_done   = pyqtSignal(int, int, dict)  # (epoch, total, metrics)
    finished_ok  = pyqtSignal(str)         # best.pt path
    finished_err = pyqtSignal(str)

    def __init__(self, dataset_dir, model_out, params):
        super().__init__()
        self.dataset_dir = dataset_dir
        self.model_out   = model_out
        self.params      = params
        self._stop       = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            from ultralytics import YOLO
        except ImportError:
            self.finished_err.emit(
                "ultralytics non installé.\nLancez : pip install ultralytics")
            return

        yaml_path = os.path.join(self.dataset_dir, "data.yaml")
        if not os.path.exists(yaml_path):
            self.finished_err.emit(
                f"data.yaml introuvable :\n{yaml_path}\n\n"
                "Générez d'abord le dataset via main.py > Outils > Augmenter.")
            return

        os.makedirs(self.model_out, exist_ok=True)

        model_name = self.params["model"]
        self.log_signal.emit(f"Chargement modèle : {model_name}", "#00AEEF")
        self.log_signal.emit(f"Dataset  : {yaml_path}", "#888")
        self.log_signal.emit(f"Epochs   : {self.params['epochs']}", "#888")
        self.log_signal.emit(f"ImgSize  : {self.params['imgsz']}", "#888")
        self.log_signal.emit(f"Batch    : {self.params['batch']}", "#888")
        self.log_signal.emit(f"Sortie   : {self.model_out}", "#888")

        try:
            model = YOLO(model_name)

            # Callback pour capturer les métriques epoch par epoch
            worker_ref = self  # référence pour le callback

            def on_train_epoch_end(trainer):
                if worker_ref._stop:
                    trainer.stop = True
                    return
                e   = trainer.epoch + 1
                tot = trainer.epochs
                met = trainer.metrics if hasattr(trainer, 'metrics') else {}
                # Lire les losses depuis le log
                metrics_out = {}
                try:
                    bl = float(trainer.loss_items[0]) if hasattr(trainer, 'loss_items') else 0.0
                    cl = float(trainer.loss_items[1]) if hasattr(trainer, 'loss_items') and len(trainer.loss_items)>1 else 0.0
                    metrics_out["box_loss"] = bl
                    metrics_out["cls_loss"] = cl
                except Exception:
                    pass
                try:
                    map50 = float(met.get("metrics/mAP50(B)", 0.0))
                    metrics_out["mAP50"] = map50
                except Exception:
                    pass
                worker_ref.epoch_done.emit(e, tot, metrics_out)
                worker_ref.log_signal.emit(
                    f"Epoch {e}/{tot}  "
                    f"box_loss={metrics_out.get('box_loss',0):.4f}  "
                    f"cls_loss={metrics_out.get('cls_loss',0):.4f}  "
                    f"mAP50={metrics_out.get('mAP50',0):.4f}",
                    "#DDD")

            model.add_callback("on_train_epoch_end", on_train_epoch_end)

            results = model.train(
                data      = yaml_path,
                epochs    = self.params["epochs"],
                imgsz     = self.params["imgsz"],
                batch     = self.params["batch"],
                patience  = self.params["patience"],
                task      = "obb",
                augment   = False,
                project   = self.model_out,
                name      = "train",
                exist_ok  = True,
                verbose   = True,
            )

            best = os.path.join(self.model_out, "train", "weights", "best.pt")
            if os.path.exists(best):
                self.finished_ok.emit(best)
            else:
                # Chercher dans les sous-dossiers
                for pt in Path(self.model_out).rglob("best.pt"):
                    self.finished_ok.emit(str(pt)); return
                self.finished_err.emit("Entraînement terminé mais best.pt introuvable.")

        except Exception as e:
            if not self._stop:
                self.finished_err.emit(str(e))

# ══════════════════════════════════════════════════════════════════
#  VISIONNEUSE IMAGES (avec navigation clavier)
# ══════════════════════════════════════════════════════════════════
class ImageViewerDialog(QDialog):
    """
    Visionneuse d'images d'un dossier avec navigation ← → clavier.
    Affiche optionnellement les annotations OBB.
    """

    def __init__(self, folder, model_path=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Visionneuse — Navigation ← →")
        self.setMinimumSize(1000, 700)
        self.setStyleSheet(DARK)
        self.folder     = folder
        self.model_path = model_path
        self.model      = None
        self._idx       = 0
        self._show_pred = False

        # Charger liste images
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        self._images = sorted([
            str(p) for p in Path(folder).iterdir()
            if p.suffix.lower() in exts
        ])
        if not self._images:
            QMessageBox.warning(self, "Vide", f"Aucune image dans :\n{folder}")
            return

        self._build_ui()
        self._show_current()

    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        # Barre d'outils
        tb = QHBoxLayout()
        self.lbl_counter = QLabel(f"1 / {len(self._images)}")
        self.lbl_counter.setStyleSheet("color:#00AEEF;font-weight:bold;font-size:14px;"
                                       "min-width:90px;")
        tb.addWidget(self.lbl_counter)

        self.lbl_name = QLabel("")
        self.lbl_name.setStyleSheet("color:#888;font-size:11px;")
        tb.addWidget(self.lbl_name)
        tb.addStretch()

        if self.model_path and os.path.exists(self.model_path):
            self.cb_pred = QCheckBox("Afficher prédictions OBB")
            self.cb_pred.setStyleSheet("color:#BBA0FF;")
            self.cb_pred.toggled.connect(self._toggle_pred)
            tb.addWidget(self.cb_pred)

        btn_prev = QPushButton("◀  Précédent")
        btn_prev.setFixedWidth(130)
        btn_prev.clicked.connect(self.prev_image)
        btn_next = QPushButton("Suivant  ▶")
        btn_next.setFixedWidth(130)
        btn_next.clicked.connect(self.next_image)

        self.btn_save = QPushButton("💾 Capture")
        self.btn_save.setFixedWidth(100)
        self.btn_save.clicked.connect(self._save_capture)

        tb.addWidget(btn_prev); tb.addWidget(btn_next); tb.addWidget(self.btn_save)
        lay.addLayout(tb)

        # Image principale
        self.img_label = QLabel()
        self.img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.img_label.setStyleSheet("background:#111;border:1px solid #333;border-radius:4px;")
        self.img_label.setMinimumHeight(500)
        lay.addWidget(self.img_label, stretch=1)

        # Barre de statut
        self.status_bar = QLabel("← → pour naviguer  |  Espace=suivant")
        self.status_bar.setStyleSheet("color:#555;font-size:11px;padding:2px;")
        lay.addWidget(self.status_bar)

        self.setFocus()

    def keyPressEvent(self, e):
        k = e.key()
        if k in (Qt.Key.Key_Right, Qt.Key.Key_D, Qt.Key.Key_Space):
            self.next_image()
        elif k in (Qt.Key.Key_Left, Qt.Key.Key_A):
            self.prev_image()
        elif k == Qt.Key.Key_Escape:
            self.close()
        elif k == Qt.Key.Key_S:
            self._save_capture()
        else:
            super().keyPressEvent(e)

    def next_image(self):
        if self._images:
            self._idx = (self._idx + 1) % len(self._images)
            self._show_current()

    def prev_image(self):
        if self._images:
            self._idx = (self._idx - 1) % len(self._images)
            self._show_current()

    def _toggle_pred(self, checked):
        self._show_pred = checked
        if checked and self.model is None:
            try:
                from ultralytics import YOLO
                self.model = YOLO(self.model_path)
                self.status_bar.setText("Modèle chargé ✔")
            except Exception as e:
                self.status_bar.setText(f"Erreur chargement modèle : {e}")
                self._show_pred = False
        self._show_current()

    def _show_current(self):
        if not self._images:
            return
        path = self._images[self._idx]
        img = cv2.imread(path)
        if img is None:
            self.status_bar.setText(f"Erreur lecture : {path}")
            return

        # Prédictions OBB optionnelles
        if self._show_pred and self.model is not None:
            try:
                res = self.model.predict(path, task="obb", conf=0.25,
                                          iou=0.45, verbose=False)
                img = res[0].plot()
            except Exception as e:
                self.status_bar.setText(f"Prédiction : {e}")

        # Affichage
        H_w = self.img_label.height() - 10
        W_w = self.img_label.width()  - 10
        H_i, W_i = img.shape[:2]
        sc = min(W_w / max(W_i, 1), H_w / max(H_i, 1), 1.0)
        if sc < 1.0:
            img = cv2.resize(img, (int(W_i*sc), int(H_i*sc)),
                             interpolation=cv2.INTER_AREA)

        _, buf = cv2.imencode('.png', img)
        qimg = QImage()
        qimg.loadFromData(buf.tobytes())
        self.img_label.setPixmap(QPixmap.fromImage(qimg))

        name = Path(path).name
        total = len(self._images)
        self.lbl_counter.setText(f"{self._idx+1} / {total}")
        self.lbl_name.setText(name)
        self.status_bar.setText(
            f"{name}  ({img.shape[1]}×{img.shape[0] if sc==1.0 else int(H_i*sc)})  "
            f"← → navigation  |  S=capture  |  Echap=fermer")

    def _save_capture(self):
        if not self._images:
            return
        save_dir = os.path.join(self.folder, "captures")
        os.makedirs(save_dir, exist_ok=True)
        name = Path(self._images[self._idx]).stem
        ts   = datetime.datetime.now().strftime("%H%M%S")
        out  = os.path.join(save_dir, f"capture_{ts}_{name}.png")
        # Récupérer le pixmap actuel
        pm = self.img_label.pixmap()
        if pm:
            pm.save(out)
            self.status_bar.setText(f"Capture sauvée : {out}")

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._show_current()

# ══════════════════════════════════════════════════════════════════
#  PANNEAU D'UN TEST (un onglet)
# ══════════════════════════════════════════════════════════════════
class TestPanel(QWidget):

    def __init__(self, test_key, cfg, parent=None):
        super().__init__(parent)
        self.test_key    = test_key
        self.test_name   = cfg["name"]
        self.cfg         = cfg
        self.train_worker= None
        self.best_pt     = None
        self._cur_epoch  = 0
        self._total_epochs = 100
        self._build()

    # ── Construction UI ──────────────────────────────────────────
    def _build(self):
        root = QVBoxLayout(self)
        root.setSpacing(10)
        root.setContentsMargins(14, 10, 14, 10)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # ── Colonne gauche : config + boutons ──
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setSpacing(8)
        ll.setContentsMargins(0, 0, 6, 0)

        # Titre
        title = QLabel(f"{self.test_key}  —  {self.test_name}")
        title.setStyleSheet("color:#00AEEF;font-size:15px;font-weight:bold;"
                            "padding:4px;background:#111;border-radius:4px;"
                            "border:1px solid #1A4A6A;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ll.addWidget(title)

        # ── Groupe : Dataset ──
        g_ds = QGroupBox("📁  Dataset")
        dl = QHBoxLayout(g_ds)
        self.le_dataset = QLineEdit(self.cfg.get("dataset_dir", ""))
        self.le_dataset.setPlaceholderText("Dossier contenant data.yaml, images/, labels/")
        b_ds = QPushButton("...")
        b_ds.setFixedWidth(36)
        b_ds.clicked.connect(self._browse_dataset)
        dl.addWidget(self.le_dataset)
        dl.addWidget(b_ds)
        ll.addWidget(g_ds)

        # Statut dataset
        self.lbl_ds_status = QLabel("—")
        self.lbl_ds_status.setObjectName("warn_lbl")
        self.lbl_ds_status.setStyleSheet("color:#FF9900;font-size:11px;padding:2px 4px;")
        ll.addWidget(self.lbl_ds_status)
        self._check_dataset()
        self.le_dataset.textChanged.connect(self._check_dataset)

        # ── Groupe : Modèle ──
        g_model = QGroupBox("🤖  Choix du modèle YOLO")
        ml = QGridLayout(g_model)
        ml.setSpacing(8)

        ml.addWidget(QLabel("Architecture :"), 0, 0)
        self.cb_arch = QComboBox()
        for arch in YOLO_MODELS.keys():
            self.cb_arch.addItem(arch)
        self.cb_arch.currentTextChanged.connect(self._update_size_combo)
        ml.addWidget(self.cb_arch, 0, 1)

        ml.addWidget(QLabel("Taille :"), 1, 0)
        self.cb_size = QComboBox()
        self._update_size_combo(self.cb_arch.currentText())
        ml.addWidget(self.cb_size, 1, 1)

        # Affichage modèle sélectionné
        self.lbl_model_name = QLabel("")
        self.lbl_model_name.setStyleSheet("color:#888;font-size:11px;font-family:Courier New;")
        ml.addWidget(self.lbl_model_name, 2, 0, 1, 2)
        self.cb_arch.currentTextChanged.connect(self._update_model_label)
        self.cb_size.currentTextChanged.connect(self._update_model_label)
        self._update_model_label()
        ll.addWidget(g_model)

        # ── Groupe : Hyperparamètres ──
        g_hp = QGroupBox("⚙  Hyperparamètres")
        hl = QGridLayout(g_hp)
        hl.setSpacing(6)

        for r, (lbl, attr, vmin, vmax, val, step) in enumerate([
            ("Epochs :",     "sp_epochs",  10, 500, 100,  10),
            ("ImgSize (px):","sp_imgsz",  224,1280, 640,  32),
            ("Batch :",      "sp_batch",    1,  64,  16,   1),
            ("Patience :",   "sp_patience", 5, 100,  20,   5),
        ]):
            sp = QSpinBox()
            sp.setRange(vmin, vmax)
            sp.setValue(val)
            sp.setSingleStep(step)
            setattr(self, attr, sp)
            hl.addWidget(QLabel(lbl), r, 0)
            hl.addWidget(sp, r, 1)
        ll.addWidget(g_hp)

        # ── Boutons entraînement ──
        btn_row = QHBoxLayout()
        self.btn_train = QPushButton("🚀  Entraîner")
        self.btn_train.setObjectName("train_btn")
        self.btn_train.setMinimumHeight(44)
        self.btn_train.clicked.connect(self.start_train)

        self.btn_stop = QPushButton("⛔  Arrêter")
        self.btn_stop.setObjectName("stop_btn")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_train)

        btn_row.addWidget(self.btn_train)
        btn_row.addWidget(self.btn_stop)
        ll.addLayout(btn_row)

        # Barre de progression
        self.prog = QProgressBar()
        self.prog.setRange(0, 100)
        self.prog.setValue(0)
        self.prog.setFormat("En attente...")
        ll.addWidget(self.prog)

        # ── Groupe : Évaluation & Test ──
        g_eval = QGroupBox("📊  Évaluation & Visionneuse")
        el = QGridLayout(g_eval)
        el.setSpacing(6)

        el.addWidget(QLabel("Modèle .pt :"), 0, 0)
        self.le_model_pt = QLineEdit()
        self.le_model_pt.setPlaceholderText("best.pt (auto après entraînement)")
        el.addWidget(self.le_model_pt, 0, 1)
        b_br_m = QPushButton("...")
        b_br_m.setFixedWidth(36)
        b_br_m.clicked.connect(self._browse_model_pt)
        el.addWidget(b_br_m, 0, 2)

        self.btn_eval = QPushButton("📊  Évaluer (val)")
        self.btn_eval.setObjectName("eval_btn")
        self.btn_eval.clicked.connect(self.run_eval)

        self.btn_viewer = QPushButton("🖼  Visionneuse images")
        self.btn_viewer.setObjectName("viewer_btn")
        self.btn_viewer.clicked.connect(self.open_viewer)

        self.btn_pred_folder = QPushButton("📁  Tester un dossier")
        self.btn_pred_folder.clicked.connect(self.test_folder)

        el.addWidget(self.btn_eval, 1, 0)
        el.addWidget(self.btn_viewer, 1, 1)
        el.addWidget(self.btn_pred_folder, 1, 2)
        ll.addWidget(g_eval)

        ll.addStretch()
        splitter.addWidget(left)

        # ── Colonne droite : courbes + log ──
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setSpacing(6)
        rl.setContentsMargins(6, 0, 0, 0)

        curves_lbl = QLabel("📈  Courbes d'entraînement")
        curves_lbl.setStyleSheet("color:#00AEEF;font-weight:bold;font-size:12px;padding:2px;")
        rl.addWidget(curves_lbl)

        self.curves = CurvesWidget()
        self.curves.setMinimumHeight(220)
        rl.addWidget(self.curves)

        # Métriques instantanées
        met_row = QHBoxLayout()
        self.lbl_box_loss = self._make_metric_lbl("Box Loss", "#FF6060")
        self.lbl_cls_loss = self._make_metric_lbl("Cls Loss", "#FF9900")
        self.lbl_map50    = self._make_metric_lbl("mAP50", "#00AEEF")
        self.lbl_epoch    = self._make_metric_lbl("Epoch", "#888")
        for w in [self.lbl_epoch, self.lbl_box_loss,
                  self.lbl_cls_loss, self.lbl_map50]:
            met_row.addWidget(w)
        met_row.addStretch()
        rl.addLayout(met_row)

        log_lbl = QLabel("📋  Journal")
        log_lbl.setStyleSheet("color:#00AEEF;font-weight:bold;font-size:12px;padding:2px;")
        rl.addWidget(log_lbl)

        self.log = LogWidget()
        self.log.setMinimumHeight(180)
        rl.addWidget(self.log, stretch=1)

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)

        root.addWidget(splitter)

        # Chercher modèle existant
        self._auto_find_model()

    def _make_metric_lbl(self, name, color):
        w = QLabel(f"{name}\n—")
        w.setAlignment(Qt.AlignmentFlag.AlignCenter)
        w.setStyleSheet(
            f"color:{color};font-size:11px;font-weight:bold;"
            f"background:#111;border:1px solid #222;border-radius:4px;"
            f"padding:4px 10px;min-width:80px;")
        return w

    def _update_metric_lbl(self, lbl, name, value):
        lbl.setText(f"{name}\n{value:.4f}" if isinstance(value, float) else f"{name}\n{value}")

    # ── Modèle ───────────────────────────────────────────────────
    def _update_size_combo(self, arch):
        self.cb_size.blockSignals(True)
        self.cb_size.clear()
        sizes = list(YOLO_MODELS.get(arch, {}).keys())
        size_labels = {
            "n": "n — Nano (rapide)",
            "s": "s — Small",
            "m": "m — Medium",
            "l": "l — Large",
            "x": "x — Extra-Large (précis)",
        }
        for s in sizes:
            self.cb_size.addItem(size_labels.get(s, s), s)
        self.cb_size.blockSignals(False)
        self._update_model_label()

    def _update_model_label(self):
        arch = self.cb_arch.currentText()
        size_key = self.cb_size.currentData() or "n"
        model_file = YOLO_MODELS.get(arch, {}).get(size_key, "?")
        self.lbl_model_name.setText(f"→  {model_file}")

    def _get_model_file(self):
        arch = self.cb_arch.currentText()
        size_key = self.cb_size.currentData() or "n"
        return YOLO_MODELS.get(arch, {}).get(size_key, "yolov8n-obb.pt")

    # ── Dataset ──────────────────────────────────────────────────
    def _browse_dataset(self):
        p = QFileDialog.getExistingDirectory(
            self, "Choisir le dossier dataset (contient data.yaml)",
            self.le_dataset.text())
        if p:
            self.le_dataset.setText(p)

    def _check_dataset(self):
        ds = self.le_dataset.text().strip()
        yaml = os.path.join(ds, "data.yaml")
        if os.path.exists(yaml):
            # Compter images
            n_tr = len(list(Path(ds).glob("images/train/*.jpg"))) + \
                   len(list(Path(ds).glob("images/train/*.png")))
            n_va = len(list(Path(ds).glob("images/val/*.jpg"))) + \
                   len(list(Path(ds).glob("images/val/*.png")))
            self.lbl_ds_status.setText(
                f"✔  data.yaml trouvé  |  train:{n_tr}  val:{n_va}")
            self.lbl_ds_status.setStyleSheet("color:#AAFFAA;font-size:11px;padding:2px 4px;")
        else:
            self.lbl_ds_status.setText(
                "✖  data.yaml introuvable — générez d'abord le dataset")
            self.lbl_ds_status.setStyleSheet("color:#FF6060;font-size:11px;padding:2px 4px;")

    # ── Modèle .pt ───────────────────────────────────────────────
    def _browse_model_pt(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Choisir best.pt",
            self.cfg.get("model_dir", ""),
            "PyTorch model (*.pt)")
        if p:
            self.le_model_pt.setText(p)
            self.best_pt = p

    def _auto_find_model(self):
        model_dir = self.cfg.get("model_dir", "")
        for pattern in ["train/weights/best.pt", "best.pt"]:
            candidate = os.path.join(model_dir, pattern)
            if os.path.exists(candidate):
                self.best_pt = candidate
                self.le_model_pt.setText(candidate)
                self.log.ok(f"Modèle existant : {candidate}")
                return

    # ── Entraînement ─────────────────────────────────────────────
    def start_train(self):
        ds = self.le_dataset.text().strip()
        if not os.path.exists(os.path.join(ds, "data.yaml")):
            QMessageBox.warning(self, "Dataset manquant",
                f"data.yaml introuvable dans :\n{ds}\n\n"
                "Générez d'abord le dataset avec :\n"
                "main.py > Outils > Augmenter & Générer dataset")
            return

        model_file = self._get_model_file()
        model_out  = self.cfg.get("model_dir",
                                   os.path.join(ds, "..", "modele"))
        params = {
            "model":    model_file,
            "epochs":   self.sp_epochs.value(),
            "imgsz":    self.sp_imgsz.value(),
            "batch":    self.sp_batch.value(),
            "patience": self.sp_patience.value(),
        }

        self.btn_train.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self._total_epochs = params["epochs"]
        self._cur_epoch    = 0
        self.prog.setRange(0, params["epochs"])
        self.prog.setValue(0)
        self.prog.setFormat(f"0 / {params['epochs']} epochs")
        self.curves.reset()

        self.log.info(f"=== Entraînement {self.test_key} — {model_file} ===")

        self.train_worker = TrainWorker(ds, model_out, params)
        self.train_worker.log_signal.connect(
            lambda m, c: self.log.log(m, c))
        self.train_worker.epoch_done.connect(self._on_epoch)
        self.train_worker.finished_ok.connect(self._on_train_ok)
        self.train_worker.finished_err.connect(self._on_train_err)
        self.train_worker.start()

    def stop_train(self):
        if self.train_worker:
            self.train_worker.stop()
            self.train_worker.terminate()
        self.btn_train.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.prog.setFormat("Arrêté")
        self.log.warn("Entraînement arrêté par l'utilisateur.")

    def _on_epoch(self, epoch, total, metrics):
        self._cur_epoch = epoch
        self.prog.setValue(epoch)
        self.prog.setFormat(f"{epoch} / {total} epochs")
        self._update_metric_lbl(self.lbl_epoch, "Epoch", f"{epoch}/{total}")

        if "box_loss" in metrics:
            self.curves.add_point("box_loss", metrics["box_loss"])
            self._update_metric_lbl(self.lbl_box_loss, "Box Loss", metrics["box_loss"])
        if "cls_loss" in metrics:
            self.curves.add_point("cls_loss", metrics["cls_loss"])
            self._update_metric_lbl(self.lbl_cls_loss, "Cls Loss", metrics["cls_loss"])
        if "mAP50" in metrics:
            self.curves.add_point("mAP50", metrics["mAP50"])
            self._update_metric_lbl(self.lbl_map50, "mAP50", metrics["mAP50"])

    def _on_train_ok(self, best_path):
        self.best_pt = best_path
        self.le_model_pt.setText(best_path)
        self.btn_train.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.prog.setValue(self.prog.maximum())
        self.prog.setFormat("✔  Entraînement terminé")
        self.log.ok(f"Modèle sauvé : {best_path}")
        self._generate_train_report(best_path)

    def _on_train_err(self, msg):
        self.btn_train.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.prog.setFormat("✗  Erreur")
        self.log.err(f"Erreur : {msg}")
        QMessageBox.critical(self, "Erreur entraînement", msg)

    # ── Évaluation ───────────────────────────────────────────────
    def run_eval(self):
        model_path = self.le_model_pt.text().strip()
        if not model_path or not os.path.exists(model_path):
            QMessageBox.warning(self, "Modèle manquant",
                "Spécifiez un fichier .pt valide."); return
        ds = self.le_dataset.text().strip()
        yaml_path = os.path.join(ds, "data.yaml")
        if not os.path.exists(yaml_path):
            QMessageBox.warning(self, "Dataset manquant",
                f"data.yaml introuvable dans :\n{ds}"); return

        self.log.info("=== Évaluation sur le dataset de validation ===")
        self.btn_eval.setEnabled(False)

        class EvalWorker(QThread):
            done = pyqtSignal(dict)
            err  = pyqtSignal(str)
            def __init__(self, mp, yp): super().__init__(); self.mp=mp; self.yp=yp
            def run(self):
                try:
                    from ultralytics import YOLO
                    m = YOLO(self.mp)
                    met = m.val(data=self.yp, task="obb", verbose=False)
                    self.done.emit({
                        "mAP50":     float(met.box.map50),
                        "mAP5095":   float(met.box.map),
                        "precision": float(met.box.mp),
                        "recall":    float(met.box.mr),
                    })
                except Exception as e:
                    self.err.emit(str(e))

        self._eval_w = EvalWorker(model_path, yaml_path)
        self._eval_w.done.connect(self._on_eval_done)
        self._eval_w.err.connect(lambda e: (
            self.log.err(e), self.btn_eval.setEnabled(True)))
        self._eval_w.start()

    def _on_eval_done(self, res):
        self.btn_eval.setEnabled(True)
        self.log.ok(
            f"mAP50={res['mAP50']:.4f}  "
            f"mAP50-95={res['mAP5095']:.4f}  "
            f"Précision={res['precision']:.4f}  "
            f"Rappel={res['recall']:.4f}")
        # Mettre à jour courbe mAP50
        self.curves.add_point("mAP50", res["mAP50"])
        self._update_metric_lbl(self.lbl_map50, "mAP50", res["mAP50"])
        self._generate_eval_report(res)

    # ── Visionneuse ──────────────────────────────────────────────
    def open_viewer(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Choisir le dossier d'images à parcourir",
            self.cfg.get("images_dir", ""))
        if not folder:
            return
        model_pt = self.le_model_pt.text().strip()
        dlg = ImageViewerDialog(
            folder,
            model_path=model_pt if os.path.exists(model_pt) else None,
            parent=self)
        dlg.exec()

    def test_folder(self):
        model_path = self.le_model_pt.text().strip()
        if not model_path or not os.path.exists(model_path):
            QMessageBox.warning(self, "Modèle manquant",
                "Spécifiez un fichier .pt valide."); return
        folder = QFileDialog.getExistingDirectory(
            self, "Choisir dossier d'images à tester")
        if not folder:
            return
        self.log.info(f"Prédiction sur dossier : {folder}")

        class PredWorker(QThread):
            done = pyqtSignal(str, int)
            err  = pyqtSignal(str)
            def __init__(self, mp, src, out):
                super().__init__()
                self.mp=mp; self.src=src; self.out=out
            def run(self):
                try:
                    from ultralytics import YOLO
                    m = YOLO(self.mp)
                    res = m.predict(source=self.src, task="obb",
                                    conf=0.25, iou=0.45, verbose=False,
                                    save=True, project=self.out, name="predict",
                                    exist_ok=True)
                    self.done.emit(self.out, len(res))
                except Exception as e:
                    self.err.emit(str(e))

        out_dir = self.cfg.get("model_dir", folder)
        self._pred_w = PredWorker(model_path, folder, out_dir)
        self._pred_w.done.connect(lambda d, n: (
            self.log.ok(f"{n} images traitées → {d}"),
            QMessageBox.information(self, "Terminé",
                f"{n} images traitées.\nRésultats : {d}")))
        self._pred_w.err.connect(lambda e: self.log.err(e))
        self._pred_w.start()

    # ── Rapports HTML ────────────────────────────────────────────
    def _generate_train_report(self, best_path):
        out_dir = self.cfg.get("model_dir", os.path.dirname(best_path))
        os.makedirs(out_dir, exist_ok=True)
        arch = self.cb_arch.currentText()
        size = self.cb_size.currentText()
        model_file = self._get_model_file()
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        html = f"""<!DOCTYPE html>
<html><head><meta charset='utf-8'>
<title>Rapport Entraînement — {self.test_key}</title>
<style>
  body{{font-family:Segoe UI,Arial;background:#0F0F0F;color:#DDD;margin:40px;}}
  h1,h2{{color:#00AEEF;}} h2{{border-bottom:1px solid #333;padding-bottom:6px;}}
  table{{border-collapse:collapse;width:100%;margin:12px 0;}}
  th{{background:#1A4A6A;color:#00AEEF;padding:10px;text-align:left;}}
  td{{background:#1A1A1A;padding:8px;border-bottom:1px solid #333;}}
  .ok{{color:#AAFFAA;}} pre{{background:#111;padding:14px;border-radius:6px;
    color:#AAFFAA;font-family:Courier New;font-size:13px;}}
</style></head><body>
<h1>🚀 Rapport Entraînement — {self.test_key} ({self.test_name})</h1>
<p>Généré le : {ts}</p>
<h2>Paramètres</h2>
<table>
  <tr><th>Paramètre</th><th>Valeur</th></tr>
  <tr><td>Architecture</td><td>{arch}</td></tr>
  <tr><td>Taille modèle</td><td>{size}</td></tr>
  <tr><td>Modèle base</td><td>{model_file}</td></tr>
  <tr><td>Epochs</td><td>{self.sp_epochs.value()}</td></tr>
  <tr><td>ImgSize</td><td>{self.sp_imgsz.value()}</td></tr>
  <tr><td>Batch</td><td>{self.sp_batch.value()}</td></tr>
  <tr><td>Patience</td><td>{self.sp_patience.value()}</td></tr>
  <tr><td>Dataset</td><td>{self.le_dataset.text()}</td></tr>
  <tr><td>Modèle best.pt</td><td class='ok'>{best_path}</td></tr>
</table>
<h2>Utilisation du modèle</h2>
<pre>
from ultralytics import YOLO
model = YOLO(r"{best_path}")
results = model.predict(source="image.jpg", task="obb", conf=0.25)
results[0].show()
</pre>
<h2>Évaluation</h2>
<p>Utilisez le bouton <b>📊 Évaluer (val)</b> pour obtenir les métriques.</p>
</body></html>"""

        rpath = os.path.join(out_dir, f"rapport_train_{self.test_key.replace(' ','_')}.html")
        with open(rpath, "w", encoding="utf-8") as f:
            f.write(html)
        self.log.ok(f"Rapport HTML : {rpath}")
        import webbrowser
        try: webbrowser.open(rpath)
        except: pass

    def _generate_eval_report(self, res):
        out_dir = self.cfg.get("model_dir", ".")
        os.makedirs(out_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        def bar(v):
            pct = int(v * 100)
            col = "#AAFFAA" if v > 0.7 else "#FF9900" if v > 0.4 else "#FF6060"
            return (f"<div style='background:#1A1A1A;border-radius:3px;height:14px;'>"
                    f"<div style='width:{pct}%;background:{col};height:14px;"
                    f"border-radius:3px;'></div></div> {v:.4f}")

        html = f"""<!DOCTYPE html>
<html><head><meta charset='utf-8'>
<title>Rapport Évaluation — {self.test_key}</title>
<style>
  body{{font-family:Segoe UI,Arial;background:#0F0F0F;color:#DDD;margin:40px;}}
  h1,h2{{color:#00AEEF;}} h2{{border-bottom:1px solid #333;padding-bottom:6px;}}
  table{{border-collapse:collapse;width:100%;margin:12px 0;}}
  th{{background:#1A4A6A;color:#00AEEF;padding:10px;text-align:left;}}
  td{{background:#1A1A1A;padding:8px;border-bottom:1px solid #333;}}
  .good{{color:#AAFFAA;font-weight:bold;}} .warn{{color:#FF9900;font-weight:bold;}}
  .bad{{color:#FF6060;font-weight:bold;}}
</style></head><body>
<h1>📊 Rapport Évaluation — {self.test_key} ({self.test_name})</h1>
<p>Généré le : {ts}</p>
<h2>Métriques</h2>
<table>
  <tr><th>Métrique</th><th>Valeur</th><th>Barre</th></tr>
  <tr><td>mAP50</td>
      <td class='{"good" if res["mAP50"]>0.7 else "warn" if res["mAP50"]>0.4 else "bad"}'>{res["mAP50"]:.4f}</td>
      <td>{bar(res["mAP50"])}</td></tr>
  <tr><td>mAP50-95</td>
      <td class='{"good" if res["mAP5095"]>0.5 else "warn"}'>{res["mAP5095"]:.4f}</td>
      <td>{bar(res["mAP5095"])}</td></tr>
  <tr><td>Précision</td>
      <td class='{"good" if res["precision"]>0.7 else "warn"}'>{res["precision"]:.4f}</td>
      <td>{bar(res["precision"])}</td></tr>
  <tr><td>Rappel</td>
      <td class='{"good" if res["recall"]>0.7 else "warn"}'>{res["recall"]:.4f}</td>
      <td>{bar(res["recall"])}</td></tr>
</table>
<h2>Interprétation</h2>
<ul>
  <li><b>mAP50 &gt; 0.7</b> : bon modèle pour la détection de défauts</li>
  <li><b>Précision élevée</b> : peu de fausses alarmes</li>
  <li><b>Rappel élevé</b> : peu de défauts manqués</li>
  <li>Si mAP50 &lt; 0.5 : augmenter les données ou ajuster les hyperparamètres</li>
</ul>
</body></html>"""

        rpath = os.path.join(out_dir, f"rapport_eval_{self.test_key.replace(' ','_')}.html")
        with open(rpath, "w", encoding="utf-8") as f:
            f.write(html)
        self.log.ok(f"Rapport évaluation : {rpath}")
        import webbrowser
        try: webbrowser.open(rpath)
        except: pass


# ══════════════════════════════════════════════════════════════════
#  FENÊTRE PRINCIPALE
# ══════════════════════════════════════════════════════════════════
class TrainManager(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle(
            "MetrologieInspect — Gestionnaire d'entraînement YOLOv8/v11-OBB")
        self.setStyleSheet(DARK)
        self.resize(1280, 860)
        self._build()

    def _build(self):
        central = QWidget()
        self.setCentralWidget(central)
        lay = QVBoxLayout(central)
        lay.setSpacing(0)
        lay.setContentsMargins(0, 0, 0, 0)

        # ── Bannière ──
        banner = QWidget()
        banner.setStyleSheet("background:#0A0A0A;border-bottom:2px solid #00AEEF;")
        bl = QHBoxLayout(banner)
        bl.setContentsMargins(20, 10, 20, 10)

        t = QLabel("MetrologieInspect — Entraînement YOLOv8 / YOLOv11 OBB")
        t.setStyleSheet("color:#00AEEF;font-size:17px;font-weight:bold;")
        bl.addWidget(t)
        bl.addStretch()

        # Statut ultralytics
        try:
            import ultralytics
            lbl_ul = QLabel(f"✔  ultralytics {ultralytics.__version__}")
            lbl_ul.setStyleSheet("color:#AAFFAA;font-size:12px;")
        except ImportError:
            lbl_ul = QLabel("✖  ultralytics manquant — pip install ultralytics")
            lbl_ul.setStyleSheet("color:#FF6060;font-size:12px;")
        bl.addWidget(lbl_ul)

        lay.addWidget(banner)

        # ── Onglets ──
        self.tabs = QTabWidget()
        lay.addWidget(self.tabs, stretch=1)

        for key, cfg in PROJECTS_CONFIG.items():
            panel = TestPanel(key, cfg)
            self.tabs.addTab(panel, f"  {key}  ")

        self.statusBar().showMessage(
            "Sélectionnez un test, choisissez le dataset et le modèle, puis cliquez sur Entraîner")


# ══════════════════════════════════════════════════════════════════
#  POINT D'ENTRÉE
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("TrainManager")
    w = TrainManager()
    w.show()
    sys.exit(app.exec())