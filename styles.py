DARK_STYLE = """
    QWidget {
        background-color: #0F0F0F;
        color: #E0E0E0;
        font-family: 'Segoe UI';
        font-size: 13px;
    }
    QFrame#Sidebar {
        background-color: #151515;
        border-right: 2px solid #333;
    }
    QListWidget {
        background-color: #151515;
        border: none;
        outline: none;
    }
    QListWidget::item { padding: 4px 8px; }
    QListWidget::item:selected {
        background-color: #333;
        border-left: 5px solid #00AEEF;
    }
    QLineEdit, QSpinBox {
        background-color: #222;
        color: white;
        border: 1px solid #444;
        padding: 5px;
        border-radius: 3px;
    }
    QPushButton {
        background-color: #2A2A2A;
        border: 1px solid #444;
        padding: 8px;
        border-radius: 4px;
        font-weight: bold;
        min-height: 28px;
        color: #E0E0E0;
    }
    QPushButton:hover  { background-color: #3A3A3A; border-color: #00AEEF; color: white; }
    QPushButton:checked{ background-color: #1A4A6A; border: 1px solid #00AEEF; color: #00AEEF; }
    QPushButton:pressed{ background-color: #555; }
    QGroupBox {
        border: 1px solid #333; margin-top: 12px; padding-top: 10px;
        color: #00AEEF; font-weight: bold; border-radius: 4px;
    }
    QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 6px; }
    QScrollBar:vertical { background: #111; width: 8px; border-radius: 4px; }
    QScrollBar::handle:vertical { background: #444; border-radius: 4px; }
    QMenuBar { background-color: #151515; border-bottom: 1px solid #333; padding: 2px; }
    QMenuBar::item:selected { background-color: #2A2A2A; color: #00AEEF; }
    QMenu { background-color: #1A1A1A; border: 1px solid #444; }
    QMenu::item:selected { background-color: #2A2A2A; color: #00AEEF; }
    QStatusBar { background-color: #111; color: #888; border-top: 1px solid #333; }
    QLabel#TitleLabel { color: #00AEEF; font-size: 15px; font-weight: bold; padding: 4px; }
    QToolTip { background-color: #222; color: #E0E0E0; border: 1px solid #555; padding: 4px; }
"""
