"""``Chemical.label`` survives every load/save path, the GUI editor's included.

Spec ``docs/SubAgent docs/run_summary.md`` §3.8: the label is an optional last column
of ``chemicals.csv``; the editor rebuilds each row from the ``Chemical`` it loaded, so
fields the table does not show (``provides``) survive a save too.
"""

from __future__ import annotations

import pytest

from softae.config import loader
from softae.core.formulation import Chemical, ChemicalCatalog, SolutionCatalog

OLD_HEADER = ("name,formula,density_g_per_mL,molar_mass_g_per_mol,viscosity_mPa_s,"
              "is_particulate,provides,notes\n")


def _catalog() -> ChemicalCatalog:
    cat = ChemicalCatalog()
    cat.add(Chemical("Acrylic acid", "C=CC(=O)O", density_g_per_mL=1.25,
                     molar_mass_g_per_mol=72.02, label="PAA"))
    cat.add(Chemical("Lithium sulfate", "Li2SO4", density_g_per_mL=2.22,
                     molar_mass_g_per_mol=109.94, provides={"Li": 2.0}))
    return cat


def test_chemical_catalog_label_round_trips_load_save(tmp_path):
    path = tmp_path / "chemicals.csv"
    _catalog().save_csv(path)
    header = path.read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",")[-1] == "label"                 # appended, positions kept
    assert header.startswith(OLD_HEADER.strip())
    loaded = ChemicalCatalog.load_csv(path)
    assert loaded.get("Acrylic acid").label == "PAA"
    assert loaded.get("Acrylic acid").display_name == "PAA"
    assert loaded.get("Lithium sulfate").display_name == "Lithium sulfate"


def test_chemical_catalog_csv_without_label_column_loads_blank(tmp_path):
    path = tmp_path / "chemicals.csv"
    path.write_text(OLD_HEADER + "Acrylic acid,C=CC(=O)O,1.25,72.02,,0,,\n", encoding="utf-8")
    chem = ChemicalCatalog.load_csv(path).get("Acrylic acid")
    assert chem.label == ""
    assert chem.display_name == "Acrylic acid"


def test_chemical_catalog_shipped_defaults_load_blank_labels():
    from softae.catalog_defaults import load_defaults

    chemicals = load_defaults().chemicals
    assert chemicals.list_names()
    assert {chemicals.get(n).label for n in chemicals.list_names()} == {""}


@pytest.fixture
def editor(qtbot, monkeypatch, tmp_path):
    """``CatalogManager`` over a label- and provides-bearing catalog, saving to tmp."""
    from softae.gui.widgets.catalog_manager import CatalogManager

    _catalog().save_csv(tmp_path / "chemicals.csv")
    monkeypatch.setattr(loader, "data_root", lambda: tmp_path)
    mgr = CatalogManager(chem_catalog=ChemicalCatalog.load_csv(tmp_path / "chemicals.csv"),
                         sol_catalog=SolutionCatalog())
    qtbot.addWidget(mgr)
    return mgr


def _row(mgr, name: str) -> int:
    table = mgr._chem_table
    return next(r for r in range(table.rowCount())
                if table.item(r, 0) is not None and table.item(r, 0).text() == name)


def _saved(tmp_path) -> ChemicalCatalog:
    return ChemicalCatalog.load_csv(tmp_path / "chemicals.csv")


def test_catalog_editor_save_preserves_label(editor, tmp_path):
    assert editor._chem_table.horizontalHeaderItem(7).text() == "Label"
    editor._on_save_canonical()
    assert _saved(tmp_path).get("Acrylic acid").label == "PAA"


def test_catalog_editor_label_cell_edit_persists(editor, tmp_path):
    editor._chem_table.item(_row(editor, "Acrylic acid"), 7).setText("pAA")
    editor._on_save_canonical()
    assert _saved(tmp_path).get("Acrylic acid").label == "pAA"


def test_catalog_editor_save_preserves_provides(editor, tmp_path):
    """Red before the fix: the editor rebuilt every row from its seven cells."""
    editor._on_save_canonical()
    assert _saved(tmp_path).get("Lithium sulfate").provides == {"Li": 2.0}


def test_catalog_editor_copy_to_new_copies_label_and_provides(editor, tmp_path):
    for name in ("Acrylic acid", "Lithium sulfate"):
        editor._chem_table.setCurrentCell(_row(editor, name), 0)
        editor._on_copy_chemical()
    editor._on_save_canonical()
    saved = _saved(tmp_path)
    assert saved.get("Acrylic acid (copy)").label == "PAA"
    assert saved.get("Lithium sulfate (copy)").provides == {"Li": 2.0}


def test_catalog_browser_label_column_shows_label(qtbot):
    from softae.gui.widgets.catalog_browser import CatalogBrowser

    browser = CatalogBrowser(chem_catalog=_catalog(), sol_catalog=SolutionCatalog())
    qtbot.addWidget(browser)
    table = browser._chem_table
    assert table.horizontalHeaderItem(6).text() == "Label"
    labels = {table.item(r, 0).text(): table.item(r, 6).text() for r in range(table.rowCount())}
    assert labels == {"Acrylic acid": "PAA", "Lithium sulfate": ""}
