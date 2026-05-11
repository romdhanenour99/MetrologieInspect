"""
app.py — Classe InspectionApp (interface principale d'inspection)
==================================================================
Gestion complète de l'interface, annotations, import/export, augmentation.
"""

import sys, os, json, copy, csv, cv2, subprocess
import numpy as np
from pathlib import Path
from PyQt6.QtWidgets import *
from PyQt6.QtGui import *
from PyQt6.QtCore import *
from PyQt6.QtGui import QShortcut, QKeySequence

from config import PROJECTS_CONFIG, MAX_UNDO, DISPLAY_W, YOLO_MODELS, get_model_pt
from logic_engine  import InspectionEngine
from annotation_io import AnnotationIO
from widgets       import mk_btn, CollapsibleSection, ZoomLabel, ReorderDialog
from geometry      import label_color, rect_handles, hit_handle, hit_seg, hit_poly_vert
from geometry      import HANDLE_R, SNAP_DIST, VERT_R
from styles        import DARK_STYLE
from crop_utils    import apply_crop, seg_to_full, seg_to_crop
from folder_browser_clean import FolderBrowserClean
from image_preprocessing import preprocess_for_detection
from camera_integration import CameraDialog

class InspectionApp(QMainWindow):
    """Application principale d'inspection et d'annotation."""

    def __init__(self, project_key):
        super().__init__()
        self.cfg        = PROJECTS_CONFIG[project_key]
        self.project_id = project_key
        self.save_file  = self.cfg["save"]
        self.crop_mode  = self.cfg.get("crop", None)   # None | "left" | "right"

        # État UI
        self.selected_idx  = -1
        self.blue_matches  = []
        self.blink_on      = True
        self.adding_annot  = False
        self.draw_shape    = "rect"
        self.poly_pts      = []
        self.draw_start    = None
        self.draw_current  = None
        self.show_labels   = False

        self._drag_mode   = None
        self._drag_handle = -1
        self._drag_vi     = -1
        self._drag_orig   = None
        self._seg_snap    = None
        self._undo_stack  = []
        self._redo_stack  = []
        self._clipboard   = None

        # Modèle YOLO sélectionné
        self._yolo_arch = "YOLOv8"
        self._yolo_size = "n"
        
        # Navigation dans les images tests (même dossier/référence)
        self.test_files_list = []       # Liste des fichiers test pour la ref actuelle
        self.test_current_idx = -1      # Index du fichier test courant
        self.current_ref_base = None    # Base de la référence actuelle

        # ── Charger image de référence (avec fallback extensions) ──
        ref_path = self.cfg["ref"]
        ref_full = self._load_img_robust(ref_path)
        if ref_full is None:
            QMessageBox.critical(None, "Erreur image",
                f"Impossible de charger la référence :\n{ref_path}\n\n"
                f"Vérifiez config.py — Test : {project_key}")
            sys.exit(1)

        test_full = self._load_img_robust(self.cfg["test"])
        if test_full is None:
            QMessageBox.warning(None, "Image test manquante",
                f"Image test introuvable :\n{self.cfg['test']}\n\n"
                "Utilisez Fichier > Parcourir image test.")
            test_full = ref_full.copy()

        # ── Aligner AVANT le crop ──
        test_aligned = InspectionEngine.align_images(ref_full, test_full)

        # ── Appliquer crop ──
        self.ref_raw,  self._crop_x_off = apply_crop(ref_full,      self.crop_mode)
        self.test_raw, _                = apply_crop(test_aligned,   self.crop_mode)

        # Versions réduites pour l'affichage
        self.display_w = DISPLAY_W
        self.scale = self.ref_raw.shape[1] / self.display_w
        dh = int(self.ref_raw.shape[0] / self.scale)
        self.ref_small  = cv2.resize(self.ref_raw,  (self.display_w, dh))
        self.test_small = cv2.resize(self.test_raw, (self.display_w, dh))

        # Charger segments (coordonnées dans le repère crop)
        self.segments = self._load_segments()
        self._push_undo()
        self._build_ui()

        # Vérification initiale
        InspectionEngine.recheck_status(self.ref_raw, self.test_raw, self.segments)
        self.refresh_list()
        QTimer().singleShot(0, self.update_display)
        t = QTimer(self)
        t.timeout.connect(self._blink)
        t.start(450)
        
        # ── RACCOURCIS CLAVIER POUR AUGMENTER/RÉDUIRE LES BOÎTES ──
        # Utilise QShortcut qui est GARANTI de fonctionner
        QShortcut(QKeySequence("Ctrl++"), self, self.scale_boxes_up)
        QShortcut(QKeySequence("Ctrl+="), self, self.scale_boxes_up)
        QShortcut(QKeySequence("Ctrl+-"), self, self.scale_boxes_down)
        QShortcut(QKeySequence("Ctrl+_"), self, self.scale_boxes_down)

    # ── Chargement image robuste (essaie plusieurs extensions) ──
    @staticmethod
    def _load_img_robust(path):
        img = cv2.imread(path)
        if img is not None:
            return img
        stem   = Path(path).stem
        parent = Path(path).parent
        for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
            alt = str(parent / (stem + ext))
            if os.path.exists(alt):
                img = cv2.imread(alt)
                if img is not None:
                    return img
        return None

    # ── JSON ─────────────────────────────────────────────────────
    def _load_segments(self):
        fname = self.save_file
        search_dirs = [
            os.path.dirname(os.path.abspath(__file__)),
            os.path.dirname(os.path.abspath(self.cfg["ref"])),
        ]
        for d in search_dirs:
            cand = os.path.join(d, fname)
            if os.path.exists(cand):
                with open(cand, 'r', encoding='utf-8') as f:
                    raw = json.load(f)
                self.save_file = cand
                segs = [self._migrate(s) for s in raw]
                return segs
        # Pas de JSON : auto-détection sur l'image croppée
        return InspectionEngine.auto_detect(self.ref_raw)

    @staticmethod
    def _migrate(s):
        ns = dict(s)
        if "shape"  not in ns: ns["shape"]  = "rect"
        if "score"  not in ns: ns["score"]  = 1.0
        if "status" not in ns: ns["status"] = True
        if "box" in ns:        ns["box"]    = [int(v) for v in ns["box"]]
        return ns

    # ── Construction UI ──────────────────────────────────────────
    def _build_ui(self):
        self.setStyleSheet(DARK_STYLE)
        self.showMaximized()
        crop_label = {"left": " ◀ GAUCHE", "right": "DROITE ▶", None: ""}
        self.setWindowTitle(
            f"INSPECTION : {self.project_id}  {crop_label.get(self.crop_mode,'')}")

        mb = self.menuBar()

        # Fichier
        fm = mb.addMenu("Fichier")
        for lbl, fn in [("Parcourir image test", self.browse_image),
                         ("Naviguer par dossiers (Test 1/img X)", self.browse_by_folder),
                         ("Capturer depuis caméra", self.open_camera_dialog),
                         ("Retour au menu",       self.go_back)]:
            a = QAction(lbl, self); a.triggered.connect(fn); fm.addAction(a)

        # Import / Export
        im = mb.addMenu("Import")
        for lbl, fn in [("YOLO-OBB (.txt)",   self.import_yolo_obb),
                         ("YOLO-HBB (.txt)",   self.import_yolo_hbb),
                         ("COCO JSON (.json)", self.import_coco),
                         ("VOC XML (.xml)",    self.import_voc)]:
            a = QAction(lbl, self); a.triggered.connect(fn); im.addAction(a)

        em = mb.addMenu("Export")
        for lbl, sc, fn in [
                ("YOLO-OBB (.txt)",  "Ctrl+E", self.export_yolo_obb),
                ("YOLO-HBB (.txt)",  "Ctrl+H", self.export_yolo_hbb),
                ("COCO JSON (.json)","Ctrl+J", self.export_coco),
                ("VOC XML (.xml)",   "Ctrl+X", self.export_voc)]:
            a = QAction(lbl, self); a.setShortcut(sc)
            a.triggered.connect(fn); em.addAction(a)

        # Edition
        ed = mb.addMenu("Edition")
        for lbl, sc, fn in [
                ("Annuler",   "Ctrl+Z", self.undo),
                ("Retablir",  "Ctrl+Y", self.redo),
                ("Copier",    "Ctrl+C", self.copy_sel),
                ("Coller",    "Ctrl+V", self.paste_sel),
                ("Supprimer", "Delete", self.delete_sel)]:
            a = QAction(lbl, self); a.setShortcut(sc)
            a.triggered.connect(fn); ed.addAction(a)

        # Vue
        vm = mb.addMenu("Vue")
        a = QAction("Réinitialiser zoom", self); a.setShortcut("Ctrl+0")
        a.triggered.connect(lambda: (self.lbl_ref.reset_view(), self.lbl_test.reset_view()))
        vm.addAction(a)
        
        # Augmenter taille boîtes
        a_plus = QAction("Augmenter boîtes (+10%)  [Ctrl++]", self)
        a_plus.triggered.connect(self.scale_boxes_up)
        vm.addAction(a_plus)
        
        # Réduire taille boîtes
        a_minus = QAction("Réduire boîtes (-10%)  [Ctrl+-]", self)
        a_minus.triggered.connect(self.scale_boxes_down)
        vm.addAction(a_minus)

        # ── Modèle YOLO ──────────────────────────────────────────
        mm = mb.addMenu("Modèle YOLO")
        self._yolo_ag = QActionGroup(self)
        self._yolo_ag.setExclusive(True)
        size_desc = {
            "n": "n — Nano  (ultra-rapide)",
            "s": "s — Small  (rapide)",
            "m": "m — Medium  (équilibré ✓)",
            "l": "l — Large  (précis)",
            "x": "x — XLarge  (max précision)",
        }
        for arch, sizes in YOLO_MODELS.items():
            sub = mm.addMenu(f"  {arch}")
            for sz, mfile in sizes.items():
                act = QAction(f"{size_desc.get(sz, sz)}   [{mfile}]",
                              self, checkable=True)
                act.setData((arch, sz))
                if arch == "YOLOv8" and sz == "n":
                    act.setChecked(True)
                act.triggered.connect(self._on_yolo_selected)
                self._yolo_ag.addAction(act)
                sub.addAction(act)
        mm.addSeparator()
        self._act_model_cur = QAction("Actuel : yolov8n-obb.pt", self)
        self._act_model_cur.setEnabled(False)
        mm.addAction(self._act_model_cur)

        # ── Outils ───────────────────────────────────────────────
        tm = mb.addMenu("Outils")
        items = [
            ("  Trier images OK / KO…",         "Ctrl+B", self.batch_inspect_folder),
            ("  Augmenter & Générer dataset…",   "Ctrl+G", self.augment_ok_ko),
            (None, None, None),
        ]
        for lbl, sc, fn in items:
            if lbl is None:
                tm.addSeparator(); continue
            a = QAction(lbl, self)
            if sc: a.setShortcut(sc)
            a.triggered.connect(fn); tm.addAction(a)

        # Help
        hm = mb.addMenu("Help")
        hm.addAction(QAction("📖  Documentation", self, triggered=self.show_doc))
        hm.addAction(QAction("ℹ À propos",      self, triggered=self.show_about))

        self.sbar = self.statusBar()
        self.sbar.showMessage(
            "Prêt  |  Molette=Zoom  |  Espace+Drag=Pan  |  Menu Modèle YOLO")

        # ── Widget central ────────────────────────────────────────
        central = QWidget(); self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setSpacing(0); root.setContentsMargins(0,0,0,0)

        # Sidebar
        side = QFrame(); side.setObjectName("Sidebar"); side.setFixedWidth(280)
        sl = QVBoxLayout(side); sl.setSpacing(0); sl.setContentsMargins(0,0,0,0)

        # Titre avec badge crop
        crop_color = {"left":"#00AEEF", "right":"#FF9900", None:"#00AEEF"}
        crop_txt   = {"left":"◀ GAUCHE", "right":"DROITE ▶", None:""}
        title_text = self.cfg["name"]
        if self.crop_mode:
            title_text += f"  {crop_txt[self.crop_mode]}"
        title = QLabel(title_text)
        title.setStyleSheet(
            f"color:{crop_color[self.crop_mode]};font-size:12px;font-weight:bold;"
            "padding:6px;background:#111;border-bottom:1px solid #333;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sl.addWidget(title)

        # Badge modèle
        self.lbl_model_badge = QLabel("YOLOv8-n")
        self.lbl_model_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_model_badge.setStyleSheet(
            "color:#BBA0FF;font-size:10px;background:#1A1A2A;"
            "border:1px solid #3A2A5A;padding:2px;")
        sl.addWidget(self.lbl_model_badge)

        self.lbl_info = QLabel("STATION PRÊTE")
        self.lbl_info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_info.setStyleSheet("font-size:11px;color:#aaa;padding:3px;")
        sl.addWidget(self.lbl_info)

        sec_tools = CollapsibleSection("Outils"); sl.addWidget(sec_tools)

        def sep():
            f = QFrame(); f.setFrameShape(QFrame.Shape.HLine)
            f.setStyleSheet("color:#333;margin:3px 0;"); return f

        nav = QHBoxLayout(); nav.setSpacing(6); nav.setContentsMargins(0,0,0,0)
        for icon, tip, fn in [
                ("←",  "Retour au menu",           self.go_back),
                ("📂", "Parcourir image test",      self.browse_image),
                ("⬇",  "Importer annotations",     self._import_menu),
                ("⬆",  "Exporter annotations",     self._export_menu),
                ("⊕",  "Trouver motifs similaires", self.run_match_smart)]:
            b = mk_btn(icon, tip); b.clicked.connect(fn); nav.addWidget(b)
        nav.addStretch(); sec_tools.add_layout(nav); sec_tools.add_widget(sep())
        
        # Navigation tests (Précédente / Suivante)
        test_nav_row = QHBoxLayout(); test_nav_row.setSpacing(6); test_nav_row.setContentsMargins(0,0,0,0)
        self.btn_prev_test = mk_btn("◀◀", "Test précédent", size=40)
        self.btn_prev_test.clicked.connect(self.prev_test)
        self.lbl_test_idx = QLabel("—")
        self.lbl_test_idx.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_test_idx.setStyleSheet("color:#888;font-size:10px;")
        self.btn_next_test = mk_btn("▶▶", "Test suivant", size=40)
        self.btn_next_test.clicked.connect(self.next_test)
        test_nav_row.addWidget(self.btn_prev_test)
        test_nav_row.addWidget(self.lbl_test_idx)
        test_nav_row.addWidget(self.btn_next_test)
        test_nav_row.addStretch()
        sec_tools.add_layout(test_nav_row); sec_tools.add_widget(sep())

        draw_lbl = QLabel("Dessiner :")
        draw_lbl.setStyleSheet("color:#888;font-size:11px;")
        sec_tools.add_widget(draw_lbl)
        shape_row = QHBoxLayout(); shape_row.setSpacing(6); shape_row.setContentsMargins(0,0,0,0)
        self.btn_rect = mk_btn("▭", "Rectangle", checkable=True, size=42, fs=17)
        self.btn_circ = mk_btn("◯", "Cercle",    checkable=True, size=42, fs=17)
        self.btn_poly = mk_btn("⬠", "Polygone",  checkable=True, size=42, fs=17)
        self._sg = QButtonGroup(self); self._sg.setExclusive(True)
        for b, v in [(self.btn_rect,"rect"),(self.btn_circ,"circle"),(self.btn_poly,"polygon")]:
            b.setProperty("sv", v); self._sg.addButton(b); shape_row.addWidget(b)
        shape_row.addStretch()
        self._sg.buttonClicked.connect(self._shape_clicked)
        sec_tools.add_layout(shape_row); sec_tools.add_widget(sep())

        act_row = QHBoxLayout(); act_row.setSpacing(6); act_row.setContentsMargins(0,0,0,0)
        self.btn_val = mk_btn("✔", "Valider [Entrée]", size=42)
        self.btn_val.setStyleSheet(self.btn_val.styleSheet().replace("#222","#1A5A30"))
        self.btn_val.clicked.connect(self.validate_action)
        self.btn_labels = mk_btn("T", "Afficher/masquer labels", checkable=True, size=42)
        self.btn_labels.toggled.connect(self._toggle_labels)
        self.btn_reord = mk_btn("⇅", "Réordonner", size=42)
        self.btn_reord.clicked.connect(self.reorder_dialog)
        self.btn_del = mk_btn("✕", "Supprimer [Suppr]", size=42)
        self.btn_del.setStyleSheet(self.btn_del.styleSheet().replace("#222","#5A1A1A"))
        self.btn_del.clicked.connect(self.delete_sel)
        for b in [self.btn_val, self.btn_labels, self.btn_reord, self.btn_del]:
            act_row.addWidget(b)
        act_row.addStretch(); sec_tools.add_layout(act_row); sec_tools.add_widget(sep())

        hist_row = QHBoxLayout(); hist_row.setSpacing(6); hist_row.setContentsMargins(0,0,0,0)
        for icon, tip, fn in [
                ("↩","Annuler Ctrl+Z",  self.undo),
                ("↪","Retablir Ctrl+Y", self.redo),
                ("⧉","Copier Ctrl+C",   self.copy_sel),
                ("⎘","Coller Ctrl+V",   self.paste_sel)]:
            b = mk_btn(icon, tip, size=38); b.clicked.connect(fn); hist_row.addWidget(b)
        hist_row.addStretch(); sec_tools.add_layout(hist_row)

        self.sec_list = CollapsibleSection("Liste des segments"); sl.addWidget(self.sec_list)
        self.list_widget = QListWidget()
        self.list_widget.setFont(QFont("Courier New", 10))
        self.list_widget.setMinimumHeight(80)
        self.list_widget.currentRowChanged.connect(self.on_row_changed)
        self.list_widget.itemDoubleClicked.connect(self.on_double_click)
        self.list_widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list_widget.customContextMenuRequested.connect(self._list_ctx_menu)
        self.sec_list.add_widget(self.list_widget)
        sl.addStretch(); root.addWidget(side)

        # Images
        img_cont = QWidget(); il = QVBoxLayout(img_cont)
        il.setSpacing(2); il.setContentsMargins(4,4,4,4)

        crop_info = ""
        if self.crop_mode == "left":
            crop_info = "  [◀ MOITIÉ GAUCHE]"
        elif self.crop_mode == "right":
            crop_info = "  [MOITIÉ DROITE ▶]"

        for cap_txt, attr in [
                (f"IMAGE TEST  [ Inspection ]{crop_info}",      "lbl_test"),
                (f"IMAGE RÉFÉRENCE  [ Annotation ]{crop_info}", "lbl_ref")]:
            cap = QLabel(cap_txt)
            cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cap.setStyleSheet("color:#00AEEF;font-weight:bold;font-size:11px;")
            il.addWidget(cap)
            v = ZoomLabel(); setattr(self, attr, v); il.addWidget(v, stretch=1)
        root.addWidget(img_cont, stretch=1)

        self.lbl_ref.sigPress.connect(self.m_press)
        self.lbl_ref.sigMove.connect(self.m_move)
        self.lbl_ref.sigRelease.connect(self.m_release)
        self.lbl_test.sigPress.connect(self.m_press_ref)

    # ── Modèle YOLO ───────────────────────────────────────────────
    def _on_yolo_selected(self):
        act = self.sender()
        if act and act.isChecked():
            arch, sz = act.data()
            self._yolo_arch = arch; self._yolo_size = sz
            mfile = YOLO_MODELS[arch][sz]
            # Chercher le best.pt entraîné correspondant
            best = self._find_best_pt(arch=arch, size=sz)
            if best:
                display = f"{arch}-{sz.upper()}  [✅ {Path(best).name}]"
                self.sbar.showMessage(f"Modèle YOLO chargé : {best}", 4000)
            else:
                display = f"{arch}-{sz.upper()}  [{mfile}]"
                self.sbar.showMessage(
                    f"Modèle YOLO : {mfile}  (best.pt introuvable → mode pixel)", 4000)
            self._act_model_cur.setText(f"Actuel : {mfile}")
            self.lbl_model_badge.setText(display)

    def _get_model_file(self):
        return YOLO_MODELS.get(self._yolo_arch, {}).get(self._yolo_size, "yolov8n-obb.pt")

    # ── Outils lanceur ───────────────────────────────────────────
    def _find_best_pt(self, arch: str = None, size: str = None):
        """
        Cherche best.pt dans les emplacements standards.
        Priorité : dossier modèle du projet → dossier script → racine projet.
        """
        arch = arch or self._yolo_arch
        size = size or self._yolo_size
        model_dir   = self.cfg.get("model_dir", "")
        script_dir  = os.path.dirname(os.path.abspath(__file__))
        dataset_dir = self.cfg.get("dataset_dir", "")

        # Noms de sous-dossiers possibles selon l'archi/taille sélectionnée
        arch_l = arch.lower()        # "yolov8" ou "yolov11"
        sub_names = [
            f"{arch_l}{size}",           # "yolov8n"
            f"{arch_l}_{size}",          # "yolov8_n"
            f"{arch_l}-{size}",          # "yolov8-n"
            arch_l,                      # "yolov8"
            "train", "weights", "best",  # dossiers Ultralytics classiques
            "",                          # racine directe
        ]

        search_roots = [r for r in [model_dir, dataset_dir, script_dir] if r]

        candidates = []
        for root in search_roots:
            if not root: continue
            # Parcours direct
            candidates += [
                os.path.join(root, "train", "weights", "best.pt"),
                os.path.join(root, "weights", "best.pt"),
                os.path.join(root, "best.pt"),
            ]
            # Par sous-dossier arch/taille
            for sub in sub_names:
                if sub:
                    candidates += [
                        os.path.join(root, sub, "train", "weights", "best.pt"),
                        os.path.join(root, sub, "weights", "best.pt"),
                        os.path.join(root, sub, "best.pt"),
                    ]
            # Glob récursif (rapide, max 2 niveaux)
            try:
                from pathlib import Path as _P
                for p in _P(root).glob("**/best.pt"):
                    candidates.append(str(p))
            except Exception:
                pass

        for c in candidates:
            if c and os.path.isfile(c):
                return c
        return None

    # ── Menus popup ───────────────────────────────────────────────
    def _import_menu(self):
        menu = QMenu(self)
        menu.setStyleSheet("QMenu{background:#1A1A1A;color:#DDD;border:1px solid #333;}"
                           "QMenu::item:selected{background:#1A4A6A;}")
        menu.addAction("YOLO-OBB (.txt)",   self.import_yolo_obb)
        menu.addAction("YOLO-HBB (.txt)",   self.import_yolo_hbb)
        menu.addAction("COCO JSON (.json)", self.import_coco)
        menu.addAction("VOC XML (.xml)",    self.import_voc)
        menu.exec(self.sender().mapToGlobal(QPoint(0, 38)))

    def _export_menu(self):
        menu = QMenu(self)
        menu.setStyleSheet("QMenu{background:#1A1A1A;color:#DDD;border:1px solid #333;}"
                           "QMenu::item:selected{background:#1A4A6A;}")
        menu.addAction("YOLO-OBB (.txt)   Ctrl+E", self.export_yolo_obb)
        menu.addAction("YOLO-HBB (.txt)   Ctrl+H", self.export_yolo_hbb)
        menu.addAction("COCO JSON (.json) Ctrl+J",  self.export_coco)
        menu.addAction("VOC XML (.xml)    Ctrl+X",  self.export_voc)
        menu.exec(self.sender().mapToGlobal(QPoint(0, 38)))

    # ── Import / Export ───────────────────────────────────────────
    def _do_import(self, segs, source):
        if not segs: return
        rep = QMessageBox.question(self, "Import",
            f"{len(segs)} segments depuis {source}.\nRemplacer ou Ajouter ?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No |
            QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Yes)
        if rep == QMessageBox.StandardButton.Cancel: return
        self._push_undo()
        if rep == QMessageBox.StandardButton.Yes: self.segments = segs
        else: self.segments.extend(segs)
        InspectionEngine.recheck_status(self.ref_raw, self.test_raw, self.segments)
        self.save_all(); self.refresh_list(); self.update_display()

    def import_yolo_obb(self):
        p, _ = QFileDialog.getOpenFileName(self, "YOLO-OBB", "", "Texte (*.txt)")
        if p: self._do_import(AnnotationIO.import_yolo_obb(
            p, self.ref_raw.shape[1], self.ref_raw.shape[0]), p)
    def import_yolo_hbb(self):
        p, _ = QFileDialog.getOpenFileName(self, "YOLO-HBB", "", "Texte (*.txt)")
        if p: self._do_import(AnnotationIO.import_yolo_hbb(
            p, self.ref_raw.shape[1], self.ref_raw.shape[0]), p)
    def import_coco(self):
        p, _ = QFileDialog.getOpenFileName(self, "COCO JSON", "", "JSON (*.json)")
        if p: self._do_import(AnnotationIO.import_coco(
            p, self.ref_raw.shape[1], self.ref_raw.shape[0]), p)
    def import_voc(self):
        p, _ = QFileDialog.getOpenFileName(self, "VOC XML", "", "XML (*.xml)")
        if p: self._do_import(AnnotationIO.import_voc(
            p, self.ref_raw.shape[1], self.ref_raw.shape[0]), p)

    def _export_done(self, n, path):
        QMessageBox.information(self, "Export OK", f"{n} segments :\n{path}")

    def export_yolo_obb(self):
        folder = QFileDialog.getExistingDirectory(self, "Dossier export")
        if not folder: return
        out = os.path.join(folder, f"{self.project_id.replace(' ','_')}_obb.txt")
        self._export_done(AnnotationIO.export_yolo_obb(
            self.segments, self.ref_raw.shape[1], self.ref_raw.shape[0], out), out)
    def export_yolo_hbb(self):
        folder = QFileDialog.getExistingDirectory(self, "Dossier export")
        if not folder: return
        out = os.path.join(folder, f"{self.project_id.replace(' ','_')}_hbb.txt")
        self._export_done(AnnotationIO.export_yolo_hbb(
            self.segments, self.ref_raw.shape[1], self.ref_raw.shape[0], out), out)
    def export_coco(self):
        folder = QFileDialog.getExistingDirectory(self, "Dossier export")
        if not folder: return
        out = os.path.join(folder, f"{self.project_id.replace(' ','_')}_coco.json")
        self._export_done(AnnotationIO.export_coco(
            self.segments, self.ref_raw.shape[1], self.ref_raw.shape[0],
            out, os.path.basename(self.cfg["ref"])), out)
    def export_voc(self):
        folder = QFileDialog.getExistingDirectory(self, "Dossier export")
        if not folder: return
        out = os.path.join(folder, f"{self.project_id.replace(' ','_')}_voc.xml")
        self._export_done(AnnotationIO.export_voc(
            self.segments, self.ref_raw.shape[1], self.ref_raw.shape[0],
            out, os.path.basename(self.cfg["ref"])), out)

    # ── Context menu liste ────────────────────────────────────────
    def _list_ctx_menu(self, pos):
        if self.selected_idx < 0: return
        menu = QMenu(self)
        menu.addAction("Renommer",  self.on_double_click)
        menu.addAction("Copier",    self.copy_sel)
        menu.addAction("Coller",    self.paste_sel)
        menu.addSeparator()
        menu.addAction("Supprimer", self.delete_sel)
        menu.exec(self.list_widget.mapToGlobal(pos))

    # ── Formes ────────────────────────────────────────────────────
    def _shape_clicked(self, btn):
        new_shape = btn.property("sv")
        if self.adding_annot and self.draw_shape == new_shape:
            self.adding_annot = False; btn.setChecked(False)
            self.poly_pts = []; self.draw_start = None
            self.lbl_ref.setCursor(Qt.CursorShape.ArrowCursor)
            self.update_display(); return
        self.draw_shape = new_shape; self.adding_annot = True
        self.poly_pts = []; self.draw_start = None
        self.lbl_ref.setCursor(Qt.CursorShape.CrossCursor)
        self.sbar.showMessage(f"Mode dessin : {new_shape}  |  Echap = annuler")
        self.update_display()

    def _toggle_labels(self, checked):
        self.show_labels = checked; self.update_display()

    # ── Undo / Redo ───────────────────────────────────────────────
    def _push_undo(self):
        self._undo_stack.append(copy.deepcopy(self.segments))
        if len(self._undo_stack) > MAX_UNDO: self._undo_stack.pop(0)
        self._redo_stack.clear()

    def undo(self):
        if len(self._undo_stack) > 1:
            self._redo_stack.append(self._undo_stack.pop())
            self.segments = copy.deepcopy(self._undo_stack[-1])
            self.refresh_list(); self.update_display()

    def redo(self):
        if self._redo_stack:
            self._undo_stack.append(copy.deepcopy(self.segments))
            self.segments = copy.deepcopy(self._redo_stack.pop())
            self.refresh_list(); self.update_display()

    def copy_sel(self):
        if self.selected_idx >= 0:
            self._clipboard = copy.deepcopy(self.segments[self.selected_idx])

    def paste_sel(self):
        if not self._clipboard: return
        ns = copy.deepcopy(self._clipboard); ns["name"] += "_copie"
        sh = ns.get("shape", "rect")
        if sh == "rect":       ns["box"][0] += 12; ns["box"][1] += 12
        elif sh == "circle":   ns["cx"] += 12; ns["cy"] += 12
        elif sh == "polygon":  ns["points"] = [[p[0]+12,p[1]+12] for p in ns["points"]]
        self._push_undo(); self.segments.append(ns)
        self.save_all(); self.refresh_list(); self.update_display()

    # ── Affichage ─────────────────────────────────────────────────
    def _blink(self): self.blink_on = not self.blink_on; self.update_display()

    def update_display(self):
        dr = self.ref_small.copy()
        dt = self.test_small.copy()
        sc = self.scale

        for i, s in enumerate(self.segments):
            base_col = label_color(s["name"])
            if i == self.selected_idx:
                col, th = (0,255,255), 2; ref_col = (0,255,255)
            elif i in self.blue_matches:
                mt = s.get("_match_type","shape")
                col = ((200,0,200) if self.blink_on else (60,0,60)) if mt=="name" \
                    else ((255,100,0) if self.blink_on else (60,20,0))
                th = 2; ref_col = base_col
            elif not s["status"]:
                col = (0,0,255) if self.blink_on else (0,0,0); th = 2; ref_col = base_col
            else:
                col, th = base_col, 1; ref_col = base_col

            self._draw_seg(dr, s, ref_col, 1)
            self._draw_seg(dt, s, col, th)

            if self.show_labels:
                lx, ly = self._lbl_pos(s, sc)
                self._draw_label(dr, s["name"], lx, ly, ref_col)
                self._draw_label(dt, s["name"], lx, ly, col)

            if i == self.selected_idx and s.get("shape","rect") == "rect":
                for hx, hy, *_ in rect_handles(s):
                    hxs, hys = int(hx/sc), int(hy/sc)
                    cv2.rectangle(dt,(hxs-3,hys-3),(hxs+3,hys+3),(0,255,255),1)
                    cv2.rectangle(dr,(hxs-3,hys-3),(hxs+3,hys+3),(0,255,255),1)
            if i == self.selected_idx and s.get("shape") == "polygon":
                for p in s["points"]:
                    px, py = int(p[0]/sc), int(p[1]/sc)
                    cv2.circle(dt,(px,py),4,(0,255,255),1)
                    cv2.circle(dr,(px,py),4,(0,255,255),1)

        p_ref = self.cv_to_pixmap(dr)
        if self.adding_annot and self.draw_current is not None:
            painter = QPainter(p_ref)
            sc2 = self.scale
            if self.draw_shape == "rect" and self.draw_start:
                painter.setPen(QPen(QColor(255,255,0),1,Qt.PenStyle.DashLine))
                x0,y0 = int(self.draw_start.x()/sc2), int(self.draw_start.y()/sc2)
                x1,y1 = int(self.draw_current.x()/sc2), int(self.draw_current.y()/sc2)
                painter.drawRect(QRect(QPoint(min(x0,x1),min(y0,y1)),
                                       QPoint(max(x0,x1),max(y0,y1))))
            elif self.draw_shape == "circle" and self.draw_start:
                cxp = int(self.draw_start.x()/sc2); cyp = int(self.draw_start.y()/sc2)
                exp = int(self.draw_current.x()/sc2); eyp = int(self.draw_current.y()/sc2)
                r = int(((exp-cxp)**2+(eyp-cyp)**2)**0.5)
                painter.setPen(QPen(QColor(255,255,0),1,Qt.PenStyle.DashLine))
                painter.drawEllipse(QPoint(cxp,cyp),r,r)
                painter.setPen(QPen(QColor(255,130,0),2)); painter.drawPoint(cxp,cyp)
                painter.setPen(QPen(QColor(255,255,0),1))
                painter.drawText(cxp+6, cyp-4, f"r={r}px")
            elif self.draw_shape == "polygon" and self.poly_pts:
                pen_l = QPen(QColor(255,255,0),1,Qt.PenStyle.DashLine)
                pen_v = QPen(QColor(0,180,255),2); pen_f = QPen(QColor(0,255,80),2)
                painter.setPen(pen_l)
                for k in range(len(self.poly_pts)-1):
                    ax,ay = int(self.poly_pts[k][0]/sc2),   int(self.poly_pts[k][1]/sc2)
                    bx,by = int(self.poly_pts[k+1][0]/sc2), int(self.poly_pts[k+1][1]/sc2)
                    painter.drawLine(ax,ay,bx,by)
                lxp,lyp = int(self.poly_pts[-1][0]/sc2), int(self.poly_pts[-1][1]/sc2)
                cx2,cy2 = int(self.draw_current.x()/sc2), int(self.draw_current.y()/sc2)
                painter.setPen(pen_l); painter.drawLine(lxp,lyp,cx2,cy2)
                for k,p in enumerate(self.poly_pts):
                    px,py = int(p[0]/sc2), int(p[1]/sc2)
                    if k == 0:
                        painter.setPen(pen_f)
                        painter.drawEllipse(QPoint(px,py),HANDLE_R,HANDLE_R)
                        painter.setPen(QPen(QColor(0,255,80),1))
                        painter.drawText(px+10, py-4, "Fermer ici")
                    else:
                        painter.setPen(pen_v); painter.drawEllipse(QPoint(px,py),4,4)
                    painter.setPen(pen_l)
            painter.end()

        self.lbl_ref.set_base_pixmap(p_ref)
        self.lbl_test.set_base_pixmap(self.cv_to_pixmap(dt))

    def _draw_seg(self, img, s, color, thick):
        sc = self.scale; sh = s.get("shape","rect")
        if sh == "rect":
            x,y,w,h = [int(v/sc) for v in s["box"]]
            cv2.rectangle(img,(x,y),(x+w,y+h),color,thick)
        elif sh == "circle":
            cv2.circle(img,(int(s["cx"]/sc),int(s["cy"]/sc)),
                       max(1,int(s["r"]/sc)),color,thick)
        elif sh == "polygon":
            pts = np.array([[int(p[0]/sc),int(p[1]/sc)]
                            for p in s["points"]],dtype=np.int32)
            cv2.polylines(img,[pts],True,color,thick)

    def _draw_label(self, img, name, lx, ly, color):
        font = cv2.FONT_HERSHEY_SIMPLEX; fs = 0.36; th = 1
        (tw,tht),_ = cv2.getTextSize(name,font,fs,th)
        ov = img.copy()
        cv2.rectangle(ov,(lx-1,ly-tht-2),(lx+tw+2,ly+2),(18,18,18),-1)
        cv2.addWeighted(ov,0.55,img,0.45,0,img)
        cv2.putText(img,name,(lx,ly),font,fs,color,th,cv2.LINE_AA)

    def _lbl_pos(self, s, sc):
        sh = s.get("shape","rect")
        if sh == "rect":
            return int(s["box"][0]/sc), max(int(s["box"][1]/sc)-3, 8)
        elif sh == "circle":
            return int((s["cx"]-s["r"])/sc), max(int((s["cy"]-s["r"])/sc)-3, 8)
        else:
            pts = np.array(s["points"])
            return int(pts[:,0].min()/sc), max(int(pts[:,1].min()/sc)-3, 8)

    # ── Souris ────────────────────────────────────────────────────
    def validate_action(self):
        if self.draw_shape == "polygon" and len(self.poly_pts) >= 3:
            self._finalize_polygon()

    def m_press(self, e):
        if e.button() != Qt.MouseButton.LeftButton: return
        ipt = self.lbl_ref.image_pos(e.position())
        ix, iy = ipt.x()*self.scale, ipt.y()*self.scale
        ip = QPointF(ix,iy)

        if self.adding_annot:
            if self.draw_shape == "polygon":
                if len(self.poly_pts) >= 3:
                    p0 = self.poly_pts[0]
                    w0 = self.lbl_ref.widget_pos(QPointF(p0[0]/self.scale, p0[1]/self.scale))
                    if ((e.position().x()-w0.x())**2+(e.position().y()-w0.y())**2) < SNAP_DIST**2:
                        self._finalize_polygon(); return
                self.poly_pts.append([int(ix),int(iy)])
                self.draw_current = QPointF(ix,iy); self.update_display()
            else:
                self.draw_start = QPointF(ix,iy); self.draw_current = QPointF(ix,iy)
            return

        if self.selected_idx >= 0:
            s = self.segments[self.selected_idx]
            if s.get("shape") == "polygon":
                vi = hit_poly_vert(ip, s, self.lbl_ref._zoom)
                if vi >= 0:
                    self._drag_mode = "vertex"; self._drag_vi = vi
                    self._drag_orig = ip; self._seg_snap = copy.deepcopy(s)
                    self._push_undo(); return
            if s.get("shape","rect") == "rect":
                hi = hit_handle(ip, rect_handles(s), self.lbl_ref._zoom)
                if hi >= 0:
                    self._drag_mode = "resize"; self._drag_handle = hi
                    self._drag_orig = ip; self._seg_snap = copy.deepcopy(s)
                    self._push_undo(); return

        for i, s in enumerate(self.segments):
            if hit_seg(ip, s):
                for r in range(self.list_widget.count()):
                    if self.list_widget.item(r).data(Qt.ItemDataRole.UserRole) == i:
                        self.list_widget.setCurrentRow(r); break
                self._drag_mode = "move"; self._drag_orig = ip
                self._seg_snap = copy.deepcopy(s); self._push_undo()
                self.lbl_ref.setCursor(Qt.CursorShape.SizeAllCursor); return

    def m_move(self, e):
        ipt = self.lbl_ref.image_pos(e.position())
        ix, iy = ipt.x()*self.scale, ipt.y()*self.scale
        self.draw_current = QPointF(ix,iy); ip = QPointF(ix,iy)

        if self._drag_mode == "move" and self.selected_idx >= 0:
            dx = ix-self._drag_orig.x(); dy = iy-self._drag_orig.y()
            s = self.segments[self.selected_idx]; snap = self._seg_snap
            sh = s.get("shape","rect")
            if sh == "rect":
                s["box"][0] = int(snap["box"][0]+dx); s["box"][1] = int(snap["box"][1]+dy)
            elif sh == "circle":
                s["cx"] = int(snap["cx"]+dx); s["cy"] = int(snap["cy"]+dy)
            elif sh == "polygon":
                s["points"] = [[int(p[0]+dx),int(p[1]+dy)] for p in snap["points"]]
            self.update_display(); return

        if self._drag_mode == "resize" and self.selected_idx >= 0:
            dx = ix-self._drag_orig.x(); dy = iy-self._drag_orig.y()
            s = self.segments[self.selected_idx]; snap = self._seg_snap
            hd = rect_handles(snap)[self._drag_handle]
            dxs,dys,dws,dhs = hd[3],hd[4],hd[5],hd[6]
            s["box"] = [int(snap["box"][0]+dxs*dx), int(snap["box"][1]+dys*dy),
                        max(4,int(snap["box"][2]+dws*dx)), max(4,int(snap["box"][3]+dhs*dy))]
            self.update_display(); return

        if self._drag_mode == "vertex" and self.selected_idx >= 0:
            self.segments[self.selected_idx]["points"][self._drag_vi] = [int(ix),int(iy)]
            self.update_display(); return

        if not self.adding_annot and self.selected_idx >= 0:
            s = self.segments[self.selected_idx]
            if s.get("shape","rect") == "rect":
                hi = hit_handle(ip, rect_handles(s), self.lbl_ref._zoom)
                if hi >= 0:
                    self.lbl_ref.setCursor(rect_handles(s)[hi][2])
                    self.update_display(); return
            if s.get("shape") == "polygon":
                vi = hit_poly_vert(ip, s, self.lbl_ref._zoom)
                if vi >= 0:
                    self.lbl_ref.setCursor(Qt.CursorShape.SizeAllCursor)
                    self.update_display(); return
            if hit_seg(ip, s):
                self.lbl_ref.setCursor(Qt.CursorShape.SizeAllCursor)
                self.update_display(); return

        self.lbl_ref.setCursor(
            Qt.CursorShape.CrossCursor if self.adding_annot
            else Qt.CursorShape.ArrowCursor)
        crop_txt = f"  [{self.crop_mode.upper()}]" if self.crop_mode else ""
        self.sbar.showMessage(
            f"X={int(ix)}  Y={int(iy)}{crop_txt}  |  "
            f"Zoom={self.lbl_test._zoom:.1f}x  |  {self._get_model_file()}")
        if self.adding_annot: self.update_display()

    def m_release(self, e):
        if e.button() != Qt.MouseButton.LeftButton: return
        ipt = self.lbl_ref.image_pos(e.position())
        ix, iy = ipt.x()*self.scale, ipt.y()*self.scale

        if self._drag_mode in ("move","resize","vertex"):
            self._drag_mode = None; self._drag_handle = -1; self._drag_vi = -1
            self._drag_orig = None; self._seg_snap = None
            self.save_all(); self.lbl_ref.setCursor(Qt.CursorShape.ArrowCursor); return

        if self.adding_annot and self.draw_shape != "polygon" and self.draw_start:
            x0, y0 = self.draw_start.x(), self.draw_start.y()
            if self.draw_shape == "rect":
                ns = {"name":"Nouveau","shape":"rect","status":True,"score":1.0,
                      "box":[int(min(x0,ix)),int(min(y0,iy)),
                             int(abs(ix-x0)),int(abs(iy-y0))]}
            else:
                cxc,cyc = (x0+ix)/2, (y0+iy)/2
                r = max(2,int(((ix-x0)**2+(iy-y0)**2)**0.5/2))
                ns = {"name":"Nouveau","shape":"circle","status":True,"score":1.0,
                      "cx":int(cxc),"cy":int(cyc),"r":r}
            self.draw_start = None; self._ask_add(ns)

    def _finalize_polygon(self):
        ns = {"name":"Nouveau","shape":"polygon","status":True,"score":1.0,
              "points":copy.deepcopy(self.poly_pts)}
        self.poly_pts = []; self.draw_current = None; self._ask_add(ns)

    def _ask_add(self, seg):
        name, ok = QInputDialog.getText(self,"Nom du segment","Label :",
            QLineEdit.EchoMode.Normal,"Nouveau")
        if ok:
            seg["name"] = name; self._push_undo(); self.segments.append(seg)
            InspectionEngine.recheck_status(self.ref_raw, self.test_raw, self.segments)
            self.save_all(); self.refresh_list()
        self.adding_annot = False
        for b in [self.btn_rect,self.btn_circ,self.btn_poly]: b.setChecked(False)
        self.lbl_ref.setCursor(Qt.CursorShape.ArrowCursor); self.update_display()

    def m_press_ref(self, e):
        ipt = self.lbl_test.image_pos(e.position())
        ix, iy = ipt.x()*self.scale, ipt.y()*self.scale; ip = QPointF(ix,iy)
        for i, s in enumerate(self.segments):
            if hit_seg(ip, s):
                for r in range(self.list_widget.count()):
                    if self.list_widget.item(r).data(Qt.ItemDataRole.UserRole) == i:
                        self.list_widget.setCurrentRow(r); break
                break

    # ── Liste ─────────────────────────────────────────────────────
    def run_match_smart(self):
        if self.selected_idx < 0: return
        self.blue_matches = []; tgt = self.segments[self.selected_idx]; tn = tgt["name"]
        for i, s in enumerate(self.segments):
            if i == self.selected_idx: continue
            if s["name"] == tn:
                s["_match_type"] = "name"; self.blue_matches.append(i); continue
            if tgt.get("shape","rect") == "rect" == s.get("shape","rect"):
                tx,ty,tw,th = tgt["box"]; sx,sy,sw,sh2 = s["box"]
                if abs(sw-tw)>tw*0.1 or abs(sh2-th)>th*0.1: continue
                tmpl = cv2.cvtColor(
                    self.ref_raw[ty:ty+th,tx:tx+tw], cv2.COLOR_BGR2GRAY)
                roi  = cv2.resize(cv2.cvtColor(
                    self.ref_raw[sy:sy+sh2,sx:sx+sw], cv2.COLOR_BGR2GRAY),(tw,th))
                if cv2.matchTemplate(roi,tmpl,cv2.TM_CCOEFF_NORMED)[0][0] > 0.85:
                    s["_match_type"] = "shape"; self.blue_matches.append(i)
        self.sbar.showMessage(f"{len(self.blue_matches)} correspondance(s)")
        self.update_display()

    def on_row_changed(self, row):
        if row >= 0:
            self.selected_idx = self.list_widget.item(row).data(Qt.ItemDataRole.UserRole)
            for s in self.segments: s.pop("_match_type",None)
            self.blue_matches = []; self.update_display()
            s = self.segments[self.selected_idx]
            self.sbar.showMessage(
                f"[{self.selected_idx:02d}] {s['name']}  "
                f"{'OK' if s['status'] else 'DEFAUT'}  score={s.get('score','?')}")

    def on_double_click(self, *_):
        if self.selected_idx < 0: return
        name, ok = QInputDialog.getText(self,"Renommer","Nom:",
            QLineEdit.EchoMode.Normal, self.segments[self.selected_idx]["name"])
        if ok:
            self._push_undo(); self.segments[self.selected_idx]["name"] = name
            self.save_all(); self.refresh_list()

    def refresh_list(self):
        self.list_widget.blockSignals(True); self.list_widget.clear()
        ok_n = fail_n = 0; SH = {"rect":"R","circle":"C","polygon":"P"}
        for i, s in enumerate(self.segments):
            sh = SH.get(s.get("shape","rect"),"?"); st = "✔" if s["status"] else "✖"
            item = QListWidgetItem(f"{i:02d}  [{sh}] {st}  {s['name']}")
            item.setData(Qt.ItemDataRole.UserRole, i)
            if not s["status"]:
                item.setForeground(QColor("#FF6060")); fail_n += 1
            else:
                item.setForeground(QColor("#AAFFAA")); ok_n += 1
            self.list_widget.addItem(item)
        self.list_widget.blockSignals(False)
        self.lbl_info.setText(f"OK: {ok_n}   DÉFAUT: {fail_n}")

    def reorder_dialog(self):
        dlg = ReorderDialog(self.segments, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._push_undo(); self.segments = dlg.get_reordered()
            self.selected_idx = -1; self.save_all()
            self.refresh_list(); self.update_display()

    def delete_sel(self):
        if self.selected_idx >= 0:
            self._push_undo(); self.segments.pop(self.selected_idx)
            self.selected_idx = -1; self.save_all()
            self.refresh_list(); self.update_display()

    def browse_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self,"Choisir image test","","Images (*.png *.jpg *.bmp *.tif)")
        if not path: return
        full_test = self._load_img_robust(path)
        if full_test is None: return
        aligned = InspectionEngine.align_images(
            # On aligne sur l'image complète, puis on croppe
            self._load_img_robust(self.cfg["ref"]) or self.ref_raw,
            full_test)
        self.test_raw, _ = apply_crop(aligned, self.crop_mode)
        self.test_small  = cv2.resize(
            self.test_raw,
            (self.display_w, int(self.test_raw.shape[0]/self.scale)))
        InspectionEngine.recheck_status(self.ref_raw, self.test_raw, self.segments)
        self.refresh_list(); self.update_display()

    def browse_by_folder(self):
        """
        Navigue par dossiers : Test 1/img 1/img 2/...
        Accepte SOIT Test 1/ SOIT img 1/ directement!
        Structure attendue :
          Test 1/
            img 1/
              Ref_test1_01.jpg
              Test_test1_01_01.jpg, Test_test1_01_02.jpg, ...
              Labels_test1_01.json
            img 2/
              ...
        """
        from pathlib import Path
        
        folder = QFileDialog.getExistingDirectory(self, "Choisir dossier (Test 1 ou img 1)")
        if not folder:
            return
        
        folder_path = Path(folder)
        print(f"\n{'='*80}")
        print(f"[DEBUG]  Dossier sélectionné: {folder}")
        print(f"[DEBUG]  Nom du dossier: {folder_path.name}")
        print(f"[DEBUG]  Existe?: {folder_path.exists()}")
        print(f"[DEBUG]  Contenu du dossier:")
        try:
            for item in folder_path.iterdir():
                print(f"      - {item.name} {'[DIR]' if item.is_dir() else '[FILE]'}")
        except Exception as e:
            print(f"      [ERREUR] {e}")
        print(f"{'='*80}")
        
        # === ÉTAPE 1: Détecter le type de dossier ===
        # Si on a sélectionné img 1 directement, remonter au parent (Test 1)
        if folder_path.name.lower().startswith('img'):
            print(f"[DEBUG]  Dossier 'img*' détecté directement → utiliser le parent")
            parent_folder = str(folder_path.parent)
            self.folder_browser = FolderBrowserClean(parent_folder)
        else:
            # Sinon, utiliser le dossier tel quel (Test 1)
            self.folder_browser = FolderBrowserClean(folder)
        
        # === ÉTAPE 2: Chercher les références ===
        refs = self.folder_browser.get_references()
        print(f"[DEBUG] 🔍 Références trouvées: {refs}")
        
        if not refs:
            # Afficher plus de détails pour le debug
            p = Path(folder)
            print(f"[DEBUG]  Structure du dossier:")
            for item in p.rglob("*"):
                if item.is_file():
                    print(f"[DEBUG]    {item.relative_to(p)}")
            QMessageBox.warning(self, "Erreur", "Aucune référence trouvée.\n\nStructure attendue:\n  Test 1/img 1/\n    Ref_*.jpeg\n    Test_*.jpeg\n    Labels_*.json")
            return
        
        # Dialog pour choisir la référence
        ref, ok = QInputDialog.getItem(self, "Choisir référence", "Ref:", refs, 0, False)
        if not ok or not ref:
            return
        
        # Charger la référence
        self._load_reference_from_folder(ref)
        
        # Dialog pour choisir test
        tests = self.folder_browser.get_tests_for_reference(ref)
        if not tests:
            QMessageBox.warning(self, "Erreur", f"Aucun test trouvé pour {ref}")
            return
        
        # Nettoyer les espaces dans le nom : "Test_test1_01 _01" → "Test_test1_01_01"
        test_names = [f.stem.replace(" _", "_").replace(f"Test_{ref}_", "") for f in tests]
        test_name, ok = QInputDialog.getItem(self, "Choisir test", "Test:", test_names, 0, False)
        if not ok or not test_name:
            return
        
        test_idx = test_names.index(test_name)
        self._load_test_from_folder(tests[test_idx])
        
        self.sbar.showMessage(f"Chargé: {ref} - Test {test_name}", 2000)

    def _load_reference_from_folder(self, ref_base):
        """Charge la référence depuis le navigateur dossiers."""
        self.current_ref_base = ref_base  # Track la ref actuelle
        
        ref_file = self.folder_browser.get_ref_file(ref_base)
        if not ref_file or not ref_file.exists():
            QMessageBox.warning(self, "Erreur", f"Référence non trouvée: {ref_base}")
            return
        
        # Charger image
        self.ref_raw = self._load_img_robust(str(ref_file))
        if self.ref_raw is None:
            QMessageBox.warning(self, "Erreur", f"Impossible de charger: {ref_file.name}")
            return
        
        # ✨ PRÉTRAITEMENT: Améliorer l'image référence aussi
        try:
            self.ref_raw = preprocess_for_detection(self.ref_raw)
        except Exception as e:
            print(f"⚠️  Prétraitement référence échoué: {e}, utilisation de l'image originale")
        
        # Crop si nécessaire
        self.ref_raw, _ = apply_crop(self.ref_raw, self.crop_mode)
        
        # Resize pour affichage
        self.ref_small = cv2.resize(
            self.ref_raw,
            (self.display_w, int(self.ref_raw.shape[0] / self.scale)))
        
        # Charger annotations si elles existent
        self.segments = self.folder_browser.load_labels(ref_base)
        self.save_file = str(self.folder_browser.get_labels_file(ref_base) or "labels.json")
        
        self._undo_stack = []
        self.selected_idx = -1
        self.test_files_list = []
        self.test_current_idx = -1

    def _load_test_from_folder(self, test_file, from_navigator=True):
        """Charge une image test depuis le navigateur dossiers."""
        # Si on vient du navigateur, récupérer la liste complète des tests
        if from_navigator and self.current_ref_base:
            self.test_files_list = self.folder_browser.get_tests_for_reference(self.current_ref_base)
            try:
                self.test_current_idx = list(self.test_files_list).index(test_file)
            except (ValueError, TypeError):
                self.test_current_idx = 0
        
        # Charger image test
        test_img = self._load_img_robust(str(test_file))
        if test_img is None:
            QMessageBox.warning(self, "Erreur", f"Impossible de charger: {test_file.name}")
            return
        
        # ✨ PRÉTRAITEMENT: Améliorer l'image (réduire ombres, améliorer contraste)
        try:
            test_img = preprocess_for_detection(test_img)
        except Exception as e:
            print(f"⚠️  Prétraitement échoué: {e}, utilisation de l'image originale")
        
        # Aligner
        aligned = InspectionEngine.align_images(self.ref_raw, test_img)
        self.test_raw, _ = apply_crop(aligned, self.crop_mode)
        
        # Resize
        self.test_small = cv2.resize(
            self.test_raw,
            (self.display_w, int(self.test_raw.shape[0] / self.scale)))
        
        # Recheck status
        InspectionEngine.recheck_status(self.ref_raw, self.test_raw, self.segments)
        self.refresh_list()
        self.update_display()
        
        # Mettre à jour le label de navigation
        self._update_test_nav_label()

    def save_all(self):
        if not os.path.isabs(self.save_file):
            self.save_file = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), self.save_file)
        clean = copy.deepcopy(self.segments)
        for s in clean:
            s.pop("_match_type",None)
            if "shape" not in s: s["shape"] = "rect"
            if "score" not in s: s["score"] = 1.0
        with open(self.save_file,'w',encoding='utf-8') as f:
            json.dump(clean, f, indent=2, ensure_ascii=False)
        self.sbar.showMessage(
            f"Sauvegarde : {os.path.basename(self.save_file)}  ({len(clean)} segs)", 2000)

    # ── TRI OK / KO ───────────────────────────────────────────────
    def batch_inspect_folder(self):
        if not self.segments:
            QMessageBox.warning(self,"Aucun segment","Annotez d'abord."); return
        src_dir = QFileDialog.getExistingDirectory(self,"Dossier d'images à trier")
        if not src_dir: return
        exts = {".png",".jpg",".jpeg",".bmp",".tif",".tiff"}
        images = [f for f in os.listdir(src_dir)
                  if os.path.splitext(f)[1].lower() in exts]
        if not images:
            QMessageBox.information(self,"Vide","Aucune image."); return

        ok_dir = os.path.join(src_dir,"OK"); ko_dir = os.path.join(src_dir,"KO")
        os.makedirs(ok_dir,exist_ok=True); os.makedirs(ko_dir,exist_ok=True)

        prog = QProgressDialog(f"Tri de {len(images)} images...","Annuler",
                               0,len(images),self)
        prog.setWindowTitle("Tri OK/KO"); prog.setMinimumWidth(420)
        prog.setWindowModality(Qt.WindowModality.WindowModal)

        import shutil
        report_path = os.path.join(src_dir,"rapport_tri.csv")
        ok_n = ko_n = 0
        rows = [["fichier","statut","nb_defauts","segments_ko"]]
        ref_full = self._load_img_robust(self.cfg["ref"])

        for idx, fname in enumerate(sorted(images)):
            if prog.wasCanceled(): break
            prog.setValue(idx)
            prog.setLabelText(f"[{idx+1}/{len(images)}]  {fname}")
            QApplication.processEvents()

            img = cv2.imread(os.path.join(src_dir, fname))
            if img is None: continue
            try:
                aligned = InspectionEngine.align_images(ref_full, img)
            except Exception:
                aligned = img
            img_crop, _ = apply_crop(aligned, self.crop_mode)

            segs_copy = copy.deepcopy(self.segments)
            InspectionEngine.recheck_status(self.ref_raw, img_crop, segs_copy)
            defauts = [s["name"] for s in segs_copy if not s["status"]]
            dst = ko_dir if defauts else ok_dir
            shutil.copy2(os.path.join(src_dir,fname), os.path.join(dst,fname))
            rows.append([fname,"KO" if defauts else "OK",
                         len(defauts),"; ".join(defauts)])
            if defauts: ko_n += 1
            else: ok_n += 1

        prog.setValue(len(images))
        with open(report_path,"w",newline="",encoding="utf-8") as f:
            csv.writer(f).writerows(rows)

        QMessageBox.information(self,"Tri terminé",
            f"✔  OK : {ok_n} → {ok_dir}\n"
            f"✖  KO : {ko_n} → {ko_dir}\n\n"
            f"Rapport : {report_path}")
        self.sbar.showMessage(f"Tri terminé  OK:{ok_n}  KO:{ko_n}", 5000)

    # ── AUGMENTATION ──────────────────────────────────────────────
    def augment_ok_ko(self):
        import random as _rnd
        if not self.segments:
            QMessageBox.warning(self,"Aucun segment","Annotez d'abord."); return
        src = QFileDialog.getExistingDirectory(
            self,"Dossier contenant OK/ et KO/","",
            QFileDialog.Option.ShowDirsOnly)
        if not src: return
        ok_dir = os.path.join(src,"OK"); ko_dir = os.path.join(src,"KO")
        if not os.path.isdir(ok_dir) and not os.path.isdir(ko_dir):
            QMessageBox.warning(self,"Dossiers manquants",
                "Lancez d'abord le tri OK/KO."); return

        exts = {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'}
        ok_imgs = sorted([p for p in Path(ok_dir).iterdir()
                          if p.suffix.lower() in exts]) if os.path.isdir(ok_dir) else []
        ko_imgs = sorted([p for p in Path(ko_dir).iterdir()
                          if p.suffix.lower() in exts]) if os.path.isdir(ko_dir) else []

        model_file = self._get_model_file()

        # Dialogue paramètres
        dlg = QDialog(self); dlg.setWindowTitle("Augmentation Dataset")
        dlg.setMinimumWidth(480)
        dlg.setStyleSheet(
            "QDialog{background:#0F0F0F;color:#DDD;}"
            "QLabel,QSpinBox,QLineEdit{color:#DDD;font-size:12px;}"
            "QSpinBox,QLineEdit{background:#1A1A1A;border:1px solid #444;"
            "border-radius:3px;padding:4px;}"
            "QGroupBox{border:1px solid #333;border-radius:6px;margin-top:10px;"
            "padding-top:8px;color:#00AEEF;font-weight:bold;}"
            "QGroupBox::title{subcontrol-origin:margin;left:10px;padding:0 5px;}"
            "QPushButton{background:#2A2A2A;border:1px solid #444;border-radius:5px;"
            "color:#DDD;padding:6px 18px;}"
            "QPushButton:hover{background:#333;border-color:#00AEEF;}")
        lay = QVBoxLayout(dlg); lay.setSpacing(10); lay.setContentsMargins(18,14,18,14)

        info = QLabel(
            f"Test : {self.project_id}  |  Crop : {self.crop_mode or 'aucun'}\n"
            f"OK : {len(ok_imgs)} img   KO : {len(ko_imgs)} img\n"
            f"Modèle YOLO : {model_file}")
        info.setStyleSheet("color:#00AEEF;background:#111;padding:8px;border-radius:4px;"
                           "font-size:11px;font-family:Courier New;")
        lay.addWidget(info)

        g_out = QGroupBox("Dossier de sortie (dataset)")
        gl = QHBoxLayout(g_out)
        le_out = QLineEdit(os.path.join(src,"dataset"))
        b_br = QPushButton("..."); b_br.setFixedWidth(36)
        b_br.clicked.connect(lambda: le_out.setText(
            QFileDialog.getExistingDirectory(dlg,"Dossier") or le_out.text()))
        gl.addWidget(le_out); gl.addWidget(b_br); lay.addWidget(g_out)

        g_par = QGroupBox("Paramètres")
        pl = QGridLayout(g_par); pl.setSpacing(8)
        pl.addWidget(QLabel("Images OK à générer :"),0,0)
        sp_ok = QSpinBox(); sp_ok.setRange(10,5000); sp_ok.setValue(250)
        pl.addWidget(sp_ok,0,1)
        pl.addWidget(QLabel("Images KO à générer :"),1,0)
        sp_ko = QSpinBox(); sp_ko.setRange(10,5000); sp_ko.setValue(750)
        pl.addWidget(sp_ko,1,1)
        pl.addWidget(QLabel("Taille image (px) :"),2,0)
        sp_sz = QSpinBox(); sp_sz.setRange(224,1280); sp_sz.setValue(640); sp_sz.setSingleStep(32)
        pl.addWidget(sp_sz,2,1)
        pl.addWidget(QLabel("Split Train/Val (%) :"),3,0)
        sp_tr = QSpinBox(); sp_tr.setRange(50,95); sp_tr.setValue(80); sp_tr.setSuffix(" % train")
        pl.addWidget(sp_tr,3,1)
        lay.addWidget(g_par)

        btn_row = QHBoxLayout(); btn_row.addStretch()
        b_ok2 = QPushButton("⚡  Générer Dataset")
        b_ok2.setStyleSheet("background:#1A4A6A;border:1px solid #00AEEF;color:#00AEEF;"
                            "border-radius:5px;padding:7px 22px;font-weight:bold;")
        b_ok2.clicked.connect(dlg.accept)
        b_cancel = QPushButton("Annuler"); b_cancel.clicked.connect(dlg.reject)
        btn_row.addWidget(b_cancel); btn_row.addWidget(b_ok2)
        lay.addLayout(btn_row)
        if dlg.exec() != QDialog.DialogCode.Accepted: return

        out_dir = le_out.text().strip()
        N_OK = sp_ok.value(); N_KO = sp_ko.value()
        IMG_SZ = sp_sz.value(); TR = sp_tr.value()/100.0
        if not out_dir: return

        out = Path(out_dir)
        for d in ["images/train","images/val","labels/train","labels/val"]:
            (out/d).mkdir(parents=True, exist_ok=True)

        H_ref, W_ref = self.ref_raw.shape[:2]

        def seg_corners(s):
            sh = s.get("shape","rect")
            try:
                if sh == "rect":
                    x,y,w,h = [int(v) for v in s["box"]]
                    return np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]],dtype=np.float32)
                elif sh == "circle":
                    cx,cy,r = int(s["cx"]),int(s["cy"]),int(s["r"])
                    a = np.linspace(0,2*np.pi,9)[:-1]
                    return np.array([[cx+r*np.cos(i),cy+r*np.sin(i)] for i in a],dtype=np.float32)
                elif sh == "polygon":
                    return np.array(s["points"],dtype=np.float32)
            except: return None

        segs_c = []
        for s in self.segments:
            c = seg_corners(s)
            if c is not None:
                c[:,0] = np.clip(c[:,0],0,W_ref-1)
                c[:,1] = np.clip(c[:,1],0,H_ref-1)
                segs_c.append({"name":s["name"],"shape":s.get("shape","rect"),"corners":c})

        ref_full = self._load_img_robust(self.cfg["ref"])

        def augment(img, segs_in, is_ok=True):
            H, W = img.shape[:2]
            M = np.eye(3,dtype=np.float32); is_p=False; fh=fv=False
            ang = _rnd.uniform(-15,15) if is_ok else _rnd.uniform(-5,5)
            sc2 = _rnd.uniform(0.75,1.25) if is_ok else _rnd.uniform(0.90,1.10)
            tx = _rnd.uniform(-40,40) if is_ok else _rnd.uniform(-15,15)
            ty = _rnd.uniform(-40,40) if is_ok else _rnd.uniform(-15,15)
            Ma = cv2.getRotationMatrix2D((W/2,H/2),ang,sc2)
            Ma[0,2]+=tx; Ma[1,2]+=ty
            img = cv2.warpAffine(img,Ma,(W,H),flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT_101)
            M = np.vstack([Ma,[0,0,1]]).astype(np.float32) @ M
            if _rnd.random() < (0.5 if is_ok else 0.3): img=cv2.flip(img,1); fh=True
            if _rnd.random() < (0.15 if is_ok else 0.05): img=cv2.flip(img,0); fv=True
            if _rnd.random() < (0.4 if is_ok else 0.15):
                s3 = 0.04 if is_ok else 0.02
                p1 = np.float32([[0,0],[W,0],[W,H],[0,H]])
                p2 = p1 + np.random.uniform(-s3*W,s3*W,p1.shape).astype(np.float32)
                p2[:,0] = np.clip(p2[:,0],0,W); p2[:,1] = np.clip(p2[:,1],0,H)
                Mp = cv2.getPerspectiveTransform(p1,p2)
                img = cv2.warpPerspective(img,Mp,(W,H),borderMode=cv2.BORDER_REFLECT_101)
                M = Mp @ M; is_p = True
            ns = []
            for seg in segs_in:
                c = seg["corners"].copy()
                if is_p:
                    c = cv2.perspectiveTransform(c.reshape(-1,1,2).astype(np.float32),M).reshape(-1,2)
                else:
                    ph = np.hstack([c,np.ones((len(c),1),dtype=np.float32)])
                    c = (M[:2,:] @ ph.T).T
                if fh: c[:,0]=W-c[:,0]
                if fv: c[:,1]=H-c[:,1]
                c[:,0] = np.clip(c[:,0],0,W-1); c[:,1] = np.clip(c[:,1],0,H-1)
                ns.append({**seg,"corners":c})
            a2 = _rnd.uniform(0.65 if is_ok else 0.85, 1.45 if is_ok else 1.20)
            b2 = _rnd.uniform(-45 if is_ok else -20, 45 if is_ok else 20)
            img = np.clip(img.astype(np.float32)*a2+b2,0,255).astype(np.uint8)
            # Conserver les proportions rectangulaires de la reference (ex: 1280x626)
            H_ref_r, W_ref_r = self.ref_raw.shape[:2]
            out_w = IMG_SZ
            out_h = max(32, round(IMG_SZ * H_ref_r / max(1, W_ref_r) / 32) * 32)
            sx = out_w / max(1, W)
            sy = out_h / max(1, H)
            img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            for seg in ns:
                seg["corners"][:, 0] *= sx
                seg["corners"][:, 1] *= sy
            return img, ns

        def save_aug(img_aug, segs_aug, fname_base, class_id):
            sp = "train" if _rnd.random()<TR else "val"
            iH, iW = img_aug.shape[:2]  # dimensions reelles (rectangulaires)
            yolo = []
            for seg in segs_aug:
                c = seg["corners"].astype(np.float32)
                xs = np.clip(c[:,0], 0, iW-1)
                ys = np.clip(c[:,1], 0, iH-1)
                co = np.stack([xs, ys], axis=1)
                if len(co) < 2: continue
                rect = cv2.minAreaRect(co)
                if rect[1][0] < 1 or rect[1][1] < 1: continue
                box = cv2.boxPoints(rect)
                norm = box.copy()
                norm[:,0] = np.clip(box[:,0], 0, iW) / iW
                norm[:,1] = np.clip(box[:,1], 0, iH) / iH
                coords = " ".join(f"{v:.6f}" for v in norm.flatten())
                yolo.append(f"{class_id} {coords}")
            if not yolo: return False
            cv2.imwrite(str(out/f"images/{sp}/{fname_base}.jpg"),
                        img_aug, [cv2.IMWRITE_JPEG_QUALITY, 94])
            with open(str(out/f"labels/{sp}/{fname_base}.txt"), "w") as f:
                f.write("\n".join(yolo))
            return True

        n_ok_imgs = max(1,len(ok_imgs)); n_ko_imgs = max(1,len(ko_imgs))
        ok_per = max(1,N_OK//n_ok_imgs); ko_per = max(1,N_KO//n_ko_imgs)
        total  = N_OK + N_KO
        prog2  = QProgressDialog(f"Génération de {total} images...","Annuler",
                                  0,total,self)
        prog2.setWindowTitle("Augmentation"); prog2.setMinimumWidth(420)
        prog2.setWindowModality(Qt.WindowModality.WindowModal)
        _rnd.seed(None); np.random.seed(None)
        done=0; ok_gen=0; ko_gen=0
        pid = self.project_id.replace(' ','_')

        for img_path in ok_imgs:
            img = cv2.imread(str(img_path))
            if img is None: continue
            if ref_full is not None:
                aligned = InspectionEngine.align_images(ref_full, img)
            else:
                aligned = img
            img_crop, _ = apply_crop(aligned, self.crop_mode)
            for i in range(ok_per):
                if prog2.wasCanceled(): break
                try:
                    ia, sa = augment(img_crop.copy(), segs_c, is_ok=True)
                    fn = f"{pid}_ok_{img_path.stem}_{i:04d}"
                    if save_aug(ia,sa,fn,0): ok_gen+=1
                except Exception: pass
                done+=1
                if done%20==0:
                    prog2.setValue(done)
                    prog2.setLabelText(f"OK:{ok_gen}  KO:{ko_gen}  |  {done}/{total}")
                    QApplication.processEvents()
            if prog2.wasCanceled(): break

        for img_path in ko_imgs:
            if prog2.wasCanceled(): break
            img = cv2.imread(str(img_path))
            if img is None: continue
            if ref_full is not None:
                aligned = InspectionEngine.align_images(ref_full, img)
            else:
                aligned = img
            img_crop, _ = apply_crop(aligned, self.crop_mode)
            for i in range(ko_per):
                if prog2.wasCanceled(): break
                try:
                    ia, sa = augment(img_crop.copy(), segs_c, is_ok=False)
                    fn = f"{pid}_ko_{img_path.stem}_{i:04d}"
                    if save_aug(ia,sa,fn,1): ko_gen+=1
                except Exception: pass
                done+=1
                if done%20==0:
                    prog2.setValue(done)
                    prog2.setLabelText(f"OK:{ok_gen}  KO:{ko_gen}  |  {done}/{total}")
                    QApplication.processEvents()

        prog2.setValue(total); prog2.close()

        n_tr = len(list((out/"images/train").glob("*.jpg")))
        n_va = len(list((out/"images/val").glob("*.jpg")))
        with open(out/"data.yaml","w") as f:
            f.write(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
                    f"nc: 2\nnames: ['ok','defaut']\n")
        with open(out/"classes.txt","w") as f:
            f.write("ok\ndefaut\n")

        ratio = f"1:{round(ko_gen/max(1,ok_gen),1)}"
        QMessageBox.information(self,"Augmentation terminée",
            f"✔  OK : {ok_gen}   KO : {ko_gen}   Ratio : {ratio}\n"
            f"   Train : {n_tr}   Val : {n_va}\n\n"
            f"Dataset : {out_dir}\n\n"
            f"Modèle suggéré : {model_file}\n"
            f"  ou Google Colab (voir colab_train.ipynb)")
        self.sbar.showMessage(f"Dataset généré : {ok_gen+ko_gen} images", 6000)

    # ── Documentation / About ─────────────────────────────────────
    def show_doc(self):
        QMessageBox.information(self,"Documentation",
            "MetrologieInspect v2.0\n\n"
            "Fichiers actifs :\n"
            "  main.py          Interface principale\n"
            "  config.py        Chemins & modèles\n\n"
            "Fichiers JSON :\n"
            "  labels_test1.json   Test 1\n"
            "  labels_test2.json   Test 2\n"
            "  labels_test3A.json  Test 3 Gauche\n"
            "  labels_test3B.json  Test 3 Droite\n\n"
            "Fichiers à SUPPRIMER :\n"
            "  build_dataset.py  (intégré dans main.py)\n"
            "  test_image.py     (obsolète)\n"
            "  labels_metrologie_sauvegardes*.json (anciens)")

    def show_about(self):
        QMessageBox.information(self,"À propos",
            "MetrologieInspect v2.0\n\n"
            "• Test 3 divisé en 3A (gauche) et 3B (droite)\n"
            "• YOLOv8 / YOLOv11 OBB — tailles n/s/m/l/x\n"
            "• PyQt6 + OpenCV + NumPy")

    def go_back(self):
        self.save_all()
        from launcher import Launcher
        self.launcher = Launcher(); self.launcher.show(); self.close()
    
    # ── Navigation tests (Précédente / Suivante) ──────────────────────────────
    def _update_test_nav_label(self):
        """Met à jour le label avec l'index du fichier test (ex: 03_01)."""
        if self.test_files_list and self.test_current_idx >= 0:
            test_file = self.test_files_list[self.test_current_idx]
            # Extraire l'index du nom: "Test_Test1_03_01.jpeg" → "03_01"
            stem = test_file.stem
            if stem.upper().startswith("TEST_"):
                raw_name = stem[5:]  # Après "Test_"
                parts = raw_name.split("_")
                if len(parts) >= 2:
                    test_idx = "_".join(parts[-2:])  # "03_01"
                    label = f"{test_idx} ({self.test_current_idx + 1}/{len(self.test_files_list)})"
                else:
                    label = f"{self.test_current_idx + 1}/{len(self.test_files_list)}"
            else:
                label = f"{self.test_current_idx + 1}/{len(self.test_files_list)}"
            self.lbl_test_idx.setText(label)
            # Désactiver les boutons aux extrémités
            self.btn_prev_test.setEnabled(self.test_current_idx > 0)
            self.btn_next_test.setEnabled(self.test_current_idx < len(self.test_files_list) - 1)
        else:
            self.lbl_test_idx.setText("—")
            self.btn_prev_test.setEnabled(False)
            self.btn_next_test.setEnabled(False)
    
    def prev_test(self):
        """Charge l'image test précédente."""
        if not self.test_files_list or self.test_current_idx <= 0:
            return
        self.test_current_idx -= 1
        test_file = self.test_files_list[self.test_current_idx]
        self._load_test_from_folder(test_file, from_navigator=False)
    
    def next_test(self):
        """Charge l'image test suivante."""
        if not self.test_files_list or self.test_current_idx >= len(self.test_files_list) - 1:
            return
        self.test_current_idx += 1
        test_file = self.test_files_list[self.test_current_idx]
        self._load_test_from_folder(test_file, from_navigator=False)

    def scale_boxes_up(self):
        """Augmenter les boîtes de 10% (Ctrl++)"""
        self.scale_boxes(factor=1.1)
        self.update_display()
    
    def scale_boxes_down(self):
        """Réduire les boîtes de 10% (Ctrl+-)"""
        self.scale_boxes(factor=0.9)
        self.update_display()
    
    def scale_boxes(self, factor=1.1):
        """Augmenter/réduire SEULEMENT la forme sélectionnée (Ctrl++/Ctrl+-)"""
        if self.selected_idx < 0 or self.selected_idx >= len(self.segments):
            return
        
        self._push_undo()
        seg = self.segments[self.selected_idx]
        sh = seg.get("shape", "rect")
        
        if sh == "rect":
            # Rectangle: augmente depuis le CENTRE (équilibré)
            x, y, w, h = seg["box"]
            cx = x + w / 2
            cy = y + h / 2
            new_w = max(10, int(w * factor))
            new_h = max(10, int(h * factor))
            # Garde le centre fixe, agrandit équilibré
            new_x = int(cx - new_w / 2)
            new_y = int(cy - new_h / 2)
            seg["box"] = [new_x, new_y, new_w, new_h]
        
        elif sh == "circle":
            # Cercle: augmenter rayon
            seg["r"] = max(5, int(seg.get("r", 0) * factor))
        
        elif sh == "polygon":
            # Polygone: augmenter distance du centre
            pts = seg.get("points", [])
            if pts:
                cx = sum(p[0] for p in pts) / len(pts)
                cy = sum(p[1] for p in pts) / len(pts)
                seg["points"] = [
                    [int(cx + (p[0] - cx) * factor), 
                     int(cy + (p[1] - cy) * factor)]
                    for p in pts
                ]
        
        self.save_all()

    def cv_to_pixmap(self, img):
        if img is None: return QPixmap()
        if len(img.shape) == 2: img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        _, buf = cv2.imencode('.png', img)
        qimg = QImage(); qimg.loadFromData(buf.tobytes())
        return QPixmap.fromImage(qimg)

    def keyPressEvent(self, e):
        k = e.key()
        if k == Qt.Key.Key_Up:
            self.list_widget.setCurrentRow(max(0,self.list_widget.currentRow()-1))
        elif k == Qt.Key.Key_Down:
            self.list_widget.setCurrentRow(
                min(self.list_widget.count()-1, self.list_widget.currentRow()+1))
        elif k == Qt.Key.Key_Left:  # ← Flèche gauche = Test PRÉCÉDENTE
            self.prev_test()
        elif k == Qt.Key.Key_Right:  # → Flèche droite = Test SUIVANTE
            self.next_test()
        elif k == Qt.Key.Key_Delete:    self.delete_sel()
        elif k in (Qt.Key.Key_Return, Qt.Key.Key_Enter): self.validate_action()
        elif k == Qt.Key.Key_Escape:
            self.poly_pts=[]; self.draw_start=None; self.adding_annot=False
            for b in [self.btn_rect,self.btn_circ,self.btn_poly]: b.setChecked(False)
            self.lbl_ref.setCursor(Qt.CursorShape.ArrowCursor); self.update_display()
        else: super().keyPressEvent(e)

    def open_camera_dialog(self):
        """
        Ouvre la fenêtre de capture caméra.
        Passe automatiquement :
          • le project_id du test actif (Test 1 / Test 2)
          • les segments (labels JSON) du test actif
          • l'image de référence (pour comparaison pixel)
          • le best.pt correspondant au modèle sélectionné (si disponible)
        Le flux LIVE démarre automatiquement à l'ouverture.
        """
        try:
            # Chercher best.pt pour le modèle/taille actuels
            model_pt = self._find_best_pt()

            self.camera_dialog = CameraDialog(
                parent      = self,
                project_id  = self.project_id,      # "Test 1" / "Test 2"
                segments    = self.segments,          # labels JSON actifs
                ref_image   = self.ref_raw,           # image référence BGR
                model_pt    = model_pt,               # best.pt (ou None → mode pixel)
            )

            # Exécuter en modal
            if self.camera_dialog.exec():
                img = self.camera_dialog.get_captured_image()
                if img is not None:
                    self.on_camera_image_captured(img)
        except Exception as e:
            QMessageBox.critical(self, "Erreur caméra",
                f"Impossible d'ouvrir la caméra:\n{e}")

    def on_camera_image_captured(self, img_cv):
        """
        Traite l'image capturée par la caméra et la charge comme image test.
        Amélioration qualité uniquement (CLAHE, pas de filtre N&B).
        """
        try:
            # Amélioration qualité sans filtre N&B
            try:
                from camera_integration import enhance_image
                processed_img = enhance_image(img_cv, brightness=0, contrast=1.0)
            except Exception:
                processed_img = img_cv

            # Sauvegarder
            import datetime
            save_dir = Path(os.path.dirname(os.path.abspath(__file__))) / "camera_captures"
            save_dir.mkdir(exist_ok=True)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = save_dir / f"{self.project_id.replace(' ','_')}_{timestamp}.jpeg"
            cv2.imwrite(str(save_path), processed_img)

            # Aligner sur la référence et afficher comme image test
            aligned = InspectionEngine.align_images(self.ref_raw, processed_img)
            self.test_raw, _ = apply_crop(aligned, self.crop_mode)
            self.test_small  = cv2.resize(
                self.test_raw,
                (self.display_w, int(self.test_raw.shape[0] / self.scale)))

            InspectionEngine.recheck_status(self.ref_raw, self.test_raw, self.segments)
            self.refresh_list()
            self.update_display()
            self.sbar.showMessage(
                f"📷  Caméra ({self.project_id}) → image chargée : {save_path.name}", 5000)
        except Exception as e:
            QMessageBox.critical(self, "Erreur", f"Impossible de traiter l'image:\n{e}")