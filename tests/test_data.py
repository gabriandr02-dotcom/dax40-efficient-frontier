"""Checks on the loader, using a tiny workbook with invented prices."""

from datetime import datetime

import openpyxl
import pytest

from dax40_frontier.data import load_workbook

DAYS = [datetime(2026, 1, 2), datetime(2026, 1, 5), datetime(2026, 1, 6)]


@pytest.fixture
def workbook(tmp_path):
    book = openpyxl.Workbook()
    book.remove(book.active)

    def add(name, cells):
        sheet = book.create_sheet(name)
        for (row, col), value in cells.items():
            sheet.cell(row, col, value)

    def table(rows, col=1, first_row=5):
        return {(first_row + i, col + j): v for i, r in enumerate(rows) for j, v in enumerate(r)}

    add("Settings", {(4, 2): ".GDAXI", (6, 2): datetime(2026, 1, 1), (7, 2): datetime(2026, 1, 31)})
    add("RIC_List", table([["AAA.DE", "Alpha (ordinary)"], ["QIA.DE", "Qiagen – new"], ["NEW.DE", "Newco"]]))
    # QGEN.N is the code to be replaced by QIA.DE
    add("Constituents", table([["AAA.DE"], ["QGEN.N"], ["NEW.DE"]], col=13, first_row=6))
    before = datetime(2025, 12, 30)
    add("Index_Close", table(
        [[".GDAXI", before, 90.0]]
        + [[".GDAXI", d, p] for d, p in zip(DAYS, [100.0, 110.0, 99.0])]
        + [[".GDAXIP", d, 1.0] for d in DAYS]))
    add("Prices", table([
        ["AAA.DE", before, 5.0],
        ["AAA.DE", DAYS[0], 10.0], ["AAA.DE", DAYS[1], 11.0], ["AAA.DE", DAYS[2], 10.0],
        ["QIA.DE", DAYS[0], 20.0], ["QIA.DE", DAYS[2], 22.0],   # no price on day 2
        ["NEW.DE", DAYS[1], 50.0], ["NEW.DE", DAYS[2], 51.0],   # no price on day 1
    ]))
    add("Dividends", table([["AAA.DE", DAYS[2], 1.0], ["AAA.DE", DAYS[2], 0.5]]))
    path = tmp_path / "workbook.xlsx"
    book.save(path)
    return path


def test_loader(workbook):
    data = load_workbook(workbook)
    # Newco has no price on the first day, so it is dropped
    assert list(data.returns.columns) == ["AAA.DE", "QIA.DE"]
    assert data.names == {"AAA.DE": "Alpha", "QIA.DE": "Qiagen"}
    # The two dividends of day 3 are added up: (10 + 1.5) / 11 - 1
    assert data.returns["AAA.DE"].tolist() == pytest.approx([0.10, 11.5 / 11 - 1])
    # A missing price is replaced by the previous one
    assert data.returns["QIA.DE"].tolist() == pytest.approx([0.0, 0.10])
    # Only the performance index, only inside the period
    assert data.index_returns.tolist() == pytest.approx([0.10, -0.10])
