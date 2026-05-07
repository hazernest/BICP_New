DARK_STYLE = """
QMainWindow, QWidget {
    background-color: #111111;
    color: #dddddd;
    font-family: 'Helvetica Neue', Arial, sans-serif;
    font-size: 12px;
}

QTabWidget::pane {
    border: 1px solid #333333;
    background-color: #1a1a1a;
    border-radius: 0px;
}

QTabBar::tab {
    background-color: #222222;
    color: #888888;
    padding: 6px 16px;
    border: 1px solid #333333;
    border-bottom: none;
    border-radius: 0px;
}

QTabBar::tab:selected {
    background-color: #444444;
    color: #ffffff;
    font-weight: bold;
}

QTabBar::tab:hover:!selected {
    background-color: #2e2e2e;
    color: #cccccc;
}

QPushButton {
    background-color: #2a2a2a;
    color: #cccccc;
    border: 1px solid #444444;
    border-radius: 0px;
    padding: 6px 14px;
    font-size: 12px;
}

QPushButton:hover {
    background-color: #3a3a3a;
    border-color: #888888;
    color: #ffffff;
}

QPushButton:pressed {
    background-color: #555555;
    color: #ffffff;
}

QPushButton:disabled {
    background-color: #1a1a1a;
    color: #444444;
    border-color: #2a2a2a;
}

QPushButton#inspect_btn {
    background-color: #2e2e2e;
    color: #cccccc;
    font-weight: bold;
    border-color: #555555;
}

QPushButton#inspect_btn:hover {
    background-color: #3a3a3a;
    color: #ffffff;
    border-color: #888888;
}

QPushButton#inspect_btn:pressed {
    background-color: #1e1e1e;
}

QPushButton#learn_btn {
    background-color: #2e2e2e;
    color: #cccccc;
    font-weight: bold;
    border-color: #555555;
}

QPushButton#learn_btn:hover {
    background-color: #3a3a3a;
    color: #ffffff;
    border-color: #888888;
}

QPushButton#learn_btn:pressed {
    background-color: #1e1e1e;
}

QPushButton#reset_btn {
    background-color: #2e2e2e;
    color: #cccccc;
    font-weight: bold;
    border-color: #555555;
}

QPushButton#reset_btn:hover {
    background-color: #3a3a3a;
    color: #ffffff;
    border-color: #888888;
}

QPushButton#reset_btn:pressed {
    background-color: #1e1e1e;
}

QPushButton#draw_roi_btn {
    background-color: #111111;
    color: #888888;
    border: 1px dashed #555555;
    border-radius: 0px;
    padding: 4px 10px;
    font-size: 11px;
}

QPushButton#draw_roi_btn:hover {
    background-color: #222222;
    border-color: #999999;
    color: #cccccc;
}

QPushButton#draw_roi_btn:pressed {
    background-color: #444444;
    color: #ffffff;
}

QGroupBox {
    border: 1px solid #333333;
    border-radius: 0px;
    margin-top: 10px;
    padding-top: 6px;
    color: #aaaaaa;
    font-weight: bold;
    font-size: 12px;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 8px;
    padding: 0 4px;
    color: #aaaaaa;
}

QLabel {
    color: #cccccc;
}

QLabel#status_label {
    color: #888888;
    font-size: 11px;
    padding: 4px;
    background-color: #1a1a1a;
    border: 1px solid #2a2a2a;
    border-radius: 0px;
}

QLabel#camera_title {
    color: #cccccc;
    font-weight: bold;
    font-size: 13px;
    padding: 2px 0;
}

QCheckBox {
    color: #bbbbbb;
    spacing: 6px;
}

QCheckBox::indicator {
    width: 13px;
    height: 13px;
    border: 1px solid #555555;
    background-color: #1a1a1a;
    border-radius: 0px;
}

QCheckBox::indicator:checked {
    background-color: #555555;
    border-color: #888888;
}

QCheckBox::indicator:hover {
    border-color: #aaaaaa;
}

QScrollArea {
    border: none;
    background-color: transparent;
}

QScrollBar:vertical {
    background-color: #1a1a1a;
    width: 6px;
    border-radius: 0px;
}

QScrollBar::handle:vertical {
    background-color: #3a3a3a;
    border-radius: 0px;
    min-height: 20px;
}

QScrollBar::handle:vertical:hover {
    background-color: #555555;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}

QSplitter::handle {
    background-color: #333333;
    width: 2px;
}

QSplitter::handle:hover {
    background-color: #666666;
}
"""
