"""
main_modular.py — Point d'entrée modulaire
===========================================
Version refactorisée de MetrologieInspect avec structure modulaire.

Structure :
    main_modular.py      ← Vous lancez celui-ci!
    ├── launcher.py      (Fenêtre d'accueil)
    ├── app.py           (Interface d'inspection)
    ├── crop_utils.py    (Utilitaires crop)
    ├── config.py        (Configuration)
    ├── logic_engine.py  (Moteur d'inspection)
    ├── annotation_io.py (Import/Export)
    ├── widgets.py       (Widgets personnalisés)
    ├── geometry.py      (Géométrie)
    ├── styles.py        (Styles CSS)
    └── folder_browser_clean.py (Navigation dossiers)

À lancer :  python main_modular.py
"""

import sys
from PyQt6.QtWidgets import QApplication
from launcher import Launcher


def main():
    """Point d'entrée principal."""
    app = QApplication(sys.argv)
    app.setApplicationName("MetrologieInspect")
    
    launcher = Launcher()
    launcher.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
