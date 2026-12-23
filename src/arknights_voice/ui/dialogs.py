"""Lightweight Qt dialog helpers with explicit Chinese standard button labels."""
from __future__ import annotations

from PySide6.QtWidgets import QDialog, QInputDialog, QMessageBox, QWidget


def build_confirm_box(
    parent: QWidget | None,
    title: str,
    text: str,
    *,
    confirm_text: str = "确认",
    cancel_text: str = "取消",
    default_confirm: bool = False,
    icon: QMessageBox.Icon = QMessageBox.Icon.Question,
) -> QMessageBox:
    """Create a confirmation QMessageBox with Chinese Yes/No button labels."""
    box = QMessageBox(parent)
    box.setWindowTitle(title)
    box.setIcon(icon)
    box.setText(text)
    box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
    box.setDefaultButton(
        QMessageBox.StandardButton.Yes if default_confirm else QMessageBox.StandardButton.No
    )
    yes_btn = box.button(QMessageBox.StandardButton.Yes)
    if yes_btn is not None:
        yes_btn.setText(confirm_text)
    no_btn = box.button(QMessageBox.StandardButton.No)
    if no_btn is not None:
        no_btn.setText(cancel_text)
    return box


def ask_confirm(
    parent: QWidget | None,
    title: str,
    text: str,
    *,
    confirm_text: str = "确认",
    cancel_text: str = "取消",
    default_confirm: bool = False,
    icon: QMessageBox.Icon = QMessageBox.Icon.Question,
) -> bool:
    """Show a modal confirmation dialog and return True when the user confirms."""
    box = build_confirm_box(
        parent,
        title,
        text,
        confirm_text=confirm_text,
        cancel_text=cancel_text,
        default_confirm=default_confirm,
        icon=icon,
    )
    return box.exec() == int(QMessageBox.StandardButton.Yes)


def build_text_input_dialog(
    parent: QWidget | None,
    title: str,
    label: str,
    text: str = "",
    *,
    ok_text: str = "确认",
    cancel_text: str = "取消",
) -> QInputDialog:
    """Create a text QInputDialog with Chinese OK/Cancel button labels."""
    dlg = QInputDialog(parent)
    dlg.setInputMode(QInputDialog.InputMode.TextInput)
    dlg.setWindowTitle(title)
    dlg.setLabelText(label)
    dlg.setTextValue(text)
    dlg.setOkButtonText(ok_text)
    dlg.setCancelButtonText(cancel_text)
    return dlg


def ask_text(
    parent: QWidget | None,
    title: str,
    label: str,
    text: str = "",
    *,
    ok_text: str = "确认",
    cancel_text: str = "取消",
) -> tuple[str, bool]:
    """Show a modal text input dialog and return (text, accepted)."""
    dlg = build_text_input_dialog(
        parent,
        title,
        label,
        text=text,
        ok_text=ok_text,
        cancel_text=cancel_text,
    )
    accepted = dlg.exec() == int(QDialog.DialogCode.Accepted)
    return dlg.textValue(), accepted


def build_notice_box(
    parent: QWidget | None,
    title: str,
    text: str,
    *,
    icon: QMessageBox.Icon = QMessageBox.Icon.Information,
    ok_text: str = "确认",
) -> QMessageBox:
    """Create an info/warning QMessageBox with a Chinese OK button label."""
    box = QMessageBox(parent)
    box.setWindowTitle(title)
    box.setIcon(icon)
    box.setText(text)
    box.setStandardButtons(QMessageBox.StandardButton.Ok)
    box.setDefaultButton(QMessageBox.StandardButton.Ok)
    ok_btn = box.button(QMessageBox.StandardButton.Ok)
    if ok_btn is not None:
        ok_btn.setText(ok_text)
    return box


def show_info(
    parent: QWidget | None,
    title: str,
    text: str,
    *,
    ok_text: str = "确认",
) -> None:
    """Show an informational dialog with a Chinese OK button."""
    build_notice_box(
        parent,
        title,
        text,
        icon=QMessageBox.Icon.Information,
        ok_text=ok_text,
    ).exec()


def show_warning(
    parent: QWidget | None,
    title: str,
    text: str,
    *,
    ok_text: str = "确认",
) -> None:
    """Show a warning dialog with a Chinese OK button."""
    build_notice_box(
        parent,
        title,
        text,
        icon=QMessageBox.Icon.Warning,
        ok_text=ok_text,
    ).exec()
