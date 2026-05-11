"""
widgets.py — Composants UI réutilisables :
  - mk_btn          : bouton icône compact
  - CollapsibleSection : section repliable
  - ZoomLabel       : label avec zoom/pan
  - ReorderDialog   : réordonnancement drag&drop
"""

import copy
import cv2
import numpy as np
from PyQt6.QtWidgets import *
from PyQt6.QtGui import *
from PyQt6.QtCore import *


# ══════════════════════════════════════════════════════════════════
#  Bouton compact
# ══════════════════════════════════════════════════════════════════
def mk_btn(icon: str, tip: str, checkable=False, size=38, fs=15) -> QPushButton:
    b = QPushButton(icon)
    b.setToolTip(tip); b.setFixedSize(size, size); b.setCheckable(checkable)
    b.setStyleSheet(f"""
        QPushButton {{
            font-size:{fs}px; background:#222; border:1px solid #444;
            border-radius:5px; color:#DDD; padding:0px;
        }}
        QPushButton:hover   {{ background:#333; border-color:#00AEEF; color:white; }}
        QPushButton:checked {{ background:#1A4A6A; border-color:#00AEEF; color:#00AEEF; }}
        QPushButton:pressed {{ background:#555; }}
    """)
    return b


# ══════════════════════════════════════════════════════════════════
#  Section repliable
# ══════════════════════════════════════════════════════════════════
class CollapsibleSection(QWidget):
    def __init__(self, title, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self); lay.setSpacing(2); lay.setContentsMargins(0,0,0,0)
        self._toggle = QPushButton(f"▼  {title}")
        self._toggle.setCheckable(True); self._toggle.setChecked(True)
        self._toggle.setStyleSheet("""
            QPushButton { text-align:left; padding:4px 8px; background:#1C1C1C;
                border:none; border-bottom:1px solid #333;
                color:#00AEEF; font-weight:bold; font-size:12px; }
            QPushButton:hover { background:#252525; }
        """)
        self._toggle.clicked.connect(self._on_toggle); lay.addWidget(self._toggle)
        self._content = QWidget()
        self._cl = QVBoxLayout(self._content)
        self._cl.setSpacing(4); self._cl.setContentsMargins(4,4,4,4)
        lay.addWidget(self._content)

    def _on_toggle(self, checked):
        self._content.setVisible(checked)
        txt = self._toggle.text()[3:]
        self._toggle.setText(f"{'▼' if checked else '▶'}  {txt}")

    def add_widget(self, w): self._cl.addWidget(w)
    def add_layout(self, l): self._cl.addLayout(l)


# ══════════════════════════════════════════════════════════════════
#  ZoomLabel
# ══════════════════════════════════════════════════════════════════
class ZoomLabel(QLabel):
    sigPress   = pyqtSignal(QMouseEvent)
    sigMove    = pyqtSignal(QMouseEvent)
    sigRelease = pyqtSignal(QMouseEvent)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._zoom=1.0; self._off=QPointF(); self._pan=False
        self._ps=QPointF(); self._space=False; self._base=None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_base_pixmap(self, p): self._base=p; self._render()
    def reset_view(self):         self._zoom=1.0; self._off=QPointF(); self._render()

    def image_pos(self, wp):
        if not self._base: return QPointF()
        pw=self._base.width()*self._zoom; ph=self._base.height()*self._zoom
        ox=(self.width()-pw)/2+self._off.x(); oy=(self.height()-ph)/2+self._off.y()
        return QPointF((wp.x()-ox)/self._zoom,(wp.y()-oy)/self._zoom)

    def widget_pos(self, ip):
        if not self._base: return QPointF()
        pw=self._base.width()*self._zoom; ph=self._base.height()*self._zoom
        ox=(self.width()-pw)/2+self._off.x(); oy=(self.height()-ph)/2+self._off.y()
        return QPointF(ip.x()*self._zoom+ox, ip.y()*self._zoom+oy)

    def _render(self):
        if not self._base: return
        pw=int(self._base.width()*self._zoom); ph=int(self._base.height()*self._zoom)
        sc=self._base.scaled(pw,ph,Qt.AspectRatioMode.KeepAspectRatio,
                              Qt.TransformationMode.SmoothTransformation)
        canvas=QPixmap(self.size()); canvas.fill(Qt.GlobalColor.transparent)
        p=QPainter(canvas)
        ox=int((self.width()-sc.width())/2+self._off.x())
        oy=int((self.height()-sc.height())/2+self._off.y())
        p.drawPixmap(ox,oy,sc); p.end(); super().setPixmap(canvas)

    def resizeEvent(self,e): super().resizeEvent(e); self._render()

    def wheelEvent(self,e):
        if not self._base: return
        f=1.15 if e.angleDelta().y()>0 else 1/1.15
        nz=max(0.2,min(20.0,self._zoom*f)); mp=e.position()
        pw=self._base.width()*self._zoom; ph=self._base.height()*self._zoom
        ox=(self.width()-pw)/2+self._off.x(); oy=(self.height()-ph)/2+self._off.y()
        ix=(mp.x()-ox)/self._zoom; iy=(mp.y()-oy)/self._zoom
        self._zoom=nz
        pw2=self._base.width()*nz; ph2=self._base.height()*nz
        self._off=QPointF(mp.x()-(self.width()-pw2)/2-ix*nz,
                          mp.y()-(self.height()-ph2)/2-iy*nz)
        self._render()

    def keyPressEvent(self,e):
        if e.key()==Qt.Key.Key_Space: self._space=True; self.setCursor(Qt.CursorShape.OpenHandCursor)
        super().keyPressEvent(e)

    def keyReleaseEvent(self,e):
        if e.key()==Qt.Key.Key_Space:
            self._space=False; self._pan=False; self.setCursor(Qt.CursorShape.ArrowCursor)
        super().keyReleaseEvent(e)

    def mousePressEvent(self,e):
        if self._space or e.button()==Qt.MouseButton.MiddleButton:
            self._pan=True; self._ps=e.position(); self.setCursor(Qt.CursorShape.ClosedHandCursor)
        else: self.sigPress.emit(e)

    def mouseMoveEvent(self,e):
        if self._pan: self._off+=e.position()-self._ps; self._ps=e.position(); self._render()
        else: self.sigMove.emit(e)

    def mouseReleaseEvent(self,e):
        if self._pan:
            self._pan=False
            self.setCursor(Qt.CursorShape.OpenHandCursor if self._space else Qt.CursorShape.ArrowCursor)
        else: self.sigRelease.emit(e)


# ══════════════════════════════════════════════════════════════════
#  ReorderDialog
# ══════════════════════════════════════════════════════════════════
class ReorderDialog(QDialog):
    def __init__(self, segments, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Réordonner les segments"); self.setMinimumSize(480,560)
        self.setStyleSheet(
            "QDialog{background:#141414;color:#DDD;}"
            "QListWidget{background:#1A1A1A;color:#DDD;border:1px solid #333;"
            "font-family:monospace;font-size:12px;}"
            "QListWidget::item:selected{background:#1A4A6A;color:#00AEEF;}"
            "QListWidget::item:hover{background:#2A2A2A;}"
            "QPushButton{background:#2A2A2A;border:1px solid #444;border-radius:4px;"
            "color:#DDD;padding:5px 12px;font-size:12px;}"
            "QPushButton:hover{background:#333;border-color:#00AEEF;}"
            "QLabel{color:#aaa;font-size:11px;}"
            "QSpinBox{background:#1A1A1A;color:#DDD;border:1px solid #444;"
            "border-radius:3px;padding:3px;font-size:12px;}")
        self._segs_orig = copy.deepcopy(segments)
        self._segs = copy.deepcopy(segments); n = len(self._segs)
        lay = QVBoxLayout(self); lay.setSpacing(8); lay.setContentsMargins(12,12,12,12)
        t = QLabel("Glissez-déposez ou utilisez les boutons pour changer l'ordre.")
        t.setWordWrap(True); lay.addWidget(t)
        self.lw = QListWidget()
        self.lw.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        self.lw.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.lw.model().rowsMoved.connect(self._on_rows_moved)
        lay.addWidget(self.lw, stretch=1)
        btn_row = QHBoxLayout(); btn_row.setSpacing(6)
        for lbl,fn in [("⇈ Début",self._move_top),("↑ Monter",self._move_up),
                        ("↓ Descendre",self._move_down),("⇊ Fin",self._move_bot)]:
            b = QPushButton(lbl); b.clicked.connect(fn); btn_row.addWidget(b)
        lay.addLayout(btn_row)
        goto_row = QHBoxLayout(); goto_row.setSpacing(6)
        goto_row.addWidget(QLabel("Déplacer vers l'index :"))
        self.spin_to = QSpinBox(); self.spin_to.setRange(0,n-1); self.spin_to.setFixedWidth(70)
        goto_row.addWidget(self.spin_to)
        b_goto = QPushButton("Appliquer"); b_goto.clicked.connect(self._move_to_idx)
        goto_row.addWidget(b_goto); goto_row.addStretch(); lay.addLayout(goto_row)
        sep = QFrame(); sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color:#333;"); lay.addWidget(sep)
        ok_row = QHBoxLayout(); ok_row.setSpacing(6); ok_row.addStretch()
        b_cancel = QPushButton("Annuler"); b_cancel.clicked.connect(self.reject)
        b_ok = QPushButton("✔  Valider"); b_ok.clicked.connect(self.accept)
        b_ok.setStyleSheet("background:#1A5A30;border-color:#2A8A50;color:#DDD;"
                           "padding:5px 12px;border-radius:4px;")
        ok_row.addWidget(b_cancel); ok_row.addWidget(b_ok); lay.addLayout(ok_row)
        self._populate(); self.lw.setCurrentRow(0)

    def _populate(self):
        self.lw.blockSignals(True); self.lw.clear()
        SH = {"rect":"R","circle":"C","polygon":"P"}
        for i,s in enumerate(self._segs):
            sh = SH.get(s.get("shape","rect"),"?")
            st = "✔" if s.get("status",True) else "✖"
            item = QListWidgetItem(f"  {i:02d}   [{sh}] {st}   {s['name']}")
            item.setData(Qt.ItemDataRole.UserRole, i)
            item.setForeground(QColor("#AAFFAA") if s.get("status",True) else QColor("#FF6060"))
            self.lw.addItem(item)
        self.lw.blockSignals(False)
    
    def _refresh_indices(self):
        SH = {"rect":"R","circle":"C","polygon":"P"}
        for i in range(self.lw.count()):
            item = self.lw.item(i); s = self._segs[i]
            sh = SH.get(s.get("shape","rect"),"?"); st = "✔" if s.get("status",True) else "✖"
            item.setText(f"  {i:02d}   [{sh}] {st}   {s['name']}")

    def _on_rows_moved(self,*_):
        new_order = []
        for i in range(self.lw.count()):
            old_idx = self.lw.item(i).data(Qt.ItemDataRole.UserRole)
            new_order.append(copy.deepcopy(self._segs_orig[old_idx]))
        self._segs = new_order; self._segs_orig = copy.deepcopy(self._segs)
        for i in range(self.lw.count()): self.lw.item(i).setData(Qt.ItemDataRole.UserRole,i)
        self._refresh_indices()

    def _move_up(self):
        r=self.lw.currentRow()
        if r<=0: return
        self._segs.insert(r-1,self._segs.pop(r)); self._populate(); self.lw.setCurrentRow(r-1)

    def _move_down(self):
        r=self.lw.currentRow()
        if r<0 or r>=len(self._segs)-1: return
        self._segs.insert(r+1,self._segs.pop(r)); self._populate(); self.lw.setCurrentRow(r+1)

    def _move_top(self):
        r=self.lw.currentRow()
        if r<=0: return
        self._segs.insert(0,self._segs.pop(r)); self._populate(); self.lw.setCurrentRow(0)

    def _move_bot(self):
        r=self.lw.currentRow()
        if r<0 or r>=len(self._segs)-1: return
        self._segs.append(self._segs.pop(r)); self._populate(); self.lw.setCurrentRow(len(self._segs)-1)

    def _move_to_idx(self):
        src=self.lw.currentRow(); dst=self.spin_to.value()
        if src<0 or src==dst: return
        self._segs.insert(dst,self._segs.pop(src)); self._populate(); self.lw.setCurrentRow(dst)

    def get_reordered(self): return self._segs
