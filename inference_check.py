"""
inference_check.py
==================
Post-traitement YOLO-OBB : détecte chaque segment nommé, puis déduit
automatiquement si la pièce est OK (tous les segments présents) ou DEFAUT
(au moins un segment manquant).

Usage :
    python inference_check.py --source chemin/vers/image_ou_dossier
                              --model  runs/obb/segments_obb/weights/best.pt
                              --conf   0.50
                              --report rapport_inference.xlsx

Le script génère :
  - Des images annotées avec les boîtes OBB et le verdict ok/defaut
  - Un rapport Excel : image | statut | liste des segments absents | confiances
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# ── openpyxl facultatif ──────────────────────────────────────────────────────
try:
    import openpyxl
    from openpyxl.styles import PatternFill, Font, Alignment
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False

# ── ultralytics ──────────────────────────────────────────────────────────────
try:
    from ultralytics import YOLO
except ImportError:
    raise SystemExit("ultralytics non installé → pip install ultralytics")

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}

# Couleurs OpenCV (BGR) par statut
COLOR_OK     = (86, 214, 86)    # vert
COLOR_DEFAUT = (0,  80,  255)   # rouge
COLOR_BOX    = (255, 200, 50)   # jaune doré pour les boîtes


def run_inference(model_path: str, source: Path, conf_threshold: float,
                  output_dir: Path, report_path: Path):

    model      = YOLO(model_path)
    class_names = model.names                          # dict {id: name}
    all_classes = set(class_names.values())            # ensemble attendu

    # Collecter les images
    if source.is_dir():
        images = [f for f in source.iterdir() if f.suffix.lower() in IMG_EXTS]
    else:
        images = [source]

    output_dir.mkdir(parents=True, exist_ok=True)
    report_rows = []

    for img_path in sorted(images):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[SKIP] Impossible de lire {img_path}")
            continue

        results = model.predict(img, conf=conf_threshold, verbose=False)
        result  = results[0]

        detected = {}   # {class_name: (conf, box_points)}

        if result.obb is not None and len(result.obb) > 0:
            for i in range(len(result.obb)):
                cls_id   = int(result.obb.cls[i].item())
                conf_val = float(result.obb.conf[i].item())
                cls_name = class_names.get(cls_id, f"class_{cls_id}")
                pts      = result.obb.xyxyxyxy[i].cpu().numpy().reshape(4, 2)

                # Garder la détection avec la meilleure confiance par classe
                if cls_name not in detected or conf_val > detected[cls_name][0]:
                    detected[cls_name] = (conf_val, pts)

        # Segments absents
        absents = all_classes - set(detected.keys())
        statut  = "OK" if not absents else "DEFAUT"

        # ── Annoter l'image ──────────────────────────────────────────────────
        vis = img.copy()
        for cls_name, (conf_val, pts) in detected.items():
            box = pts.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [box], isClosed=True,
                          color=COLOR_BOX, thickness=2)
            # Étiquette
            x0, y0 = pts[0].astype(int)
            label   = f"{cls_name} {conf_val:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                          0.5, 1)
            cv2.rectangle(vis, (x0, y0 - th - 4), (x0 + tw, y0),
                          COLOR_BOX, -1)
            cv2.putText(vis, label, (x0, y0 - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 0), 1, cv2.LINE_AA)

        # Verdict
        color_verdict = COLOR_OK if statut == "OK" else COLOR_DEFAUT
        verdict_txt   = statut
        if absents:
            verdict_txt += " | Absents: " + ", ".join(sorted(absents))
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 36), color_verdict, -1)
        cv2.putText(vis, verdict_txt, (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255),
                    2, cv2.LINE_AA)

        out_img = output_dir / img_path.name
        cv2.imwrite(str(out_img), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"  {img_path.name:40s} → {statut}"
              + (f"  (absents: {', '.join(sorted(absents))})" if absents else ""))

        # ── Ligne rapport ────────────────────────────────────────────────────
        row = {
            "image":  img_path.name,
            "statut": statut,
        }
        for cls_name in sorted(all_classes):
            if cls_name in detected:
                row[cls_name] = f"{detected[cls_name][0]:.2f}"
            else:
                row[cls_name] = "ABSENT"
        report_rows.append(row)

    # ── Rapport Excel ou CSV ─────────────────────────────────────────────────
    if report_rows:
        _write_report(report_rows, sorted(all_classes), report_path)

    # Résumé
    nb_ok     = sum(1 for r in report_rows if r["statut"] == "OK")
    nb_defaut = sum(1 for r in report_rows if r["statut"] == "DEFAUT")
    print(f"\n{'='*50}")
    print(f"  Total : {len(report_rows)} images")
    print(f"  OK     : {nb_ok}")
    print(f"  DEFAUT : {nb_defaut}")
    print(f"  Images annotées → {output_dir}")
    print(f"  Rapport         → {report_path}")
    print(f"{'='*50}")


def _write_report(report_rows, all_classes, report_path: Path):
    report_path.parent.mkdir(parents=True, exist_ok=True)

    if not HAS_OPENPYXL:
        import csv
        csv_path = report_path.with_suffix('.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(report_rows[0].keys()))
            writer.writeheader()
            writer.writerows(report_rows)
        print(f"  Rapport CSV → {csv_path}")
        return

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Résultats inférence"

    fill_ok     = PatternFill("solid", fgColor="C6EFCE")
    fill_absent = PatternFill("solid", fgColor="FFC7CE")
    fill_header = PatternFill("solid", fgColor="2E4057")
    font_header = Font(bold=True, color="FFFFFF")
    font_ok     = Font(bold=True, color="276221")
    font_absent = Font(bold=True, color="9C0006")
    align_ctr   = Alignment(horizontal="center")

    headers = ["image", "statut"] + list(all_classes)
    for ci, h in enumerate(headers, 1):
        cell = ws.cell(1, ci, h)
        cell.fill = fill_header;  cell.font = font_header
        cell.alignment = align_ctr

    for ri, row in enumerate(report_rows, 2):
        for ci, col in enumerate(headers, 1):
            val  = row.get(col, "")
            cell = ws.cell(ri, ci, val)
            cell.alignment = align_ctr
            if col in all_classes:
                if val == "ABSENT":
                    cell.fill = fill_absent; cell.font = font_absent
                else:
                    cell.fill = fill_ok;     cell.font = font_ok

    ws.column_dimensions["A"].width = 35
    ws.column_dimensions["B"].width = 12
    for i in range(3, len(headers) + 1):
        col_letter = openpyxl.utils.get_column_letter(i)
        ws.column_dimensions[col_letter].width = max(14, len(headers[i-1]) + 2)

    wb.save(report_path)
    print(f"  Rapport Excel → {report_path}")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Inférence OBB + verdict OK/DEFAUT par segment")
    parser.add_argument("--source",  required=True,
                        help="Image ou dossier d'images")
    parser.add_argument("--model",   required=True,
                        help="Chemin vers best.pt (YOLO OBB)")
    parser.add_argument("--conf",    type=float, default=0.50,
                        help="Seuil de confiance (défaut 0.50)")
    parser.add_argument("--output",  default="resultats_inference",
                        help="Dossier de sortie pour images annotées")
    parser.add_argument("--report",  default="rapport_inference.xlsx",
                        help="Chemin du rapport Excel")
    args = parser.parse_args()

    run_inference(
        model_path   = args.model,
        source       = Path(args.source),
        conf_threshold = args.conf,
        output_dir   = Path(args.output),
        report_path  = Path(args.report),
    )
