from dataclasses import replace
from datetime import date
from io import BytesIO

import pytest
from openpyxl import load_workbook

from portfolio_optimization import (
    CashflowExcelError, CashFlowEvent, FixedIncomeTerms, InstrumentConfig, PortfolioAnalysisConfig,
    build_cashflow_template, import_cashflows_excel, expand_and_validate_cashflows,
)


def config():
    terms = FixedIncomeTerms(cashflow_currency="USD", reference_nominal=100, maturity_date=date(2030, 12, 31), settlement_date=date(2029, 1, 1))
    instruments = tuple(InstrumentConfig(instrument_id=i, ticker=i, section="fixed_income", asset_subtype=subtype, fixed_income_terms=terms) for i, subtype in (("BOND", "sovereign_bond"), ("ON", "corporate_bond_on")))
    return PortfolioAnalysisConfig(fixed_income=instruments)


def workbook(rows):
    wb = load_workbook(BytesIO(build_cashflow_template()))
    for row in rows:
        wb["Cashflows"].append(row)
    out = BytesIO()
    wb.save(out)
    return out.getvalue()


def test_template_is_blank_and_examples_are_separate():
    wb = load_workbook(BytesIO(build_cashflow_template()))
    assert wb.sheetnames == ["Cashflows", "Instructions", "Fictional examples"]
    assert wb["Cashflows"].max_row == 1
    with pytest.raises(CashflowExcelError):
        import_cashflows_excel(config(), build_cashflow_template())


def test_interleaved_rows_and_identical_events_are_preserved():
    data = workbook([
        ["BOND", "2030-06-30", 2, 0, "USD", 100, None],
        ["ON", "2030-12-31", 4, 100, "USD", 100, None],
        ["BOND", "2030-06-30", 2, 0, "USD", 100, None],
        ["BOND", "2030-12-31", 2, 100, "USD", 100, None],
    ])
    original = config()
    result = import_cashflows_excel(original, data)
    assert len(result.fixed_income[0].fixed_income_terms.cashflows) == 3
    schedule, _ = expand_and_validate_cashflows(result.fixed_income[0].fixed_income_terms)
    assert schedule[0]["coupon_amount"] == 4
    assert not original.fixed_income[0].fixed_income_terms.cashflows


@pytest.mark.parametrize("bad,field", [
    (["ON", "2030-12-31", 1, 100, "EUR", 100, None], "cashflow_currency"),
    (["ON", "2030-12-31", 1, 100, "USD", 99, None], "reference_nominal"),
    (["ON", "2030-12-31", "=1+1", 100, "USD", 100, None], "coupon_amount"),
    (["ON", "bad", 1, 100, "USD", 100, None], "payment_date"),
    (["ON", "2030-12-31", 1, 99, "USD", 100, None], "schedule"),
])
def test_error_is_structured_and_atomic(bad, field):
    original = config()
    first = original.fixed_income[0]
    terms = replace(first.fixed_income_terms, cashflows=(CashFlowEvent(payment_date=date(2030, 12, 31), coupon_amount=3, amortization_amount=100),))
    original = replace(original, fixed_income=(replace(first, fixed_income_terms=terms), original.fixed_income[1]))
    snapshot = original.to_dict()
    with pytest.raises(CashflowExcelError) as error:
        import_cashflows_excel(original, workbook([["BOND", "2030-12-31", 1, 100, "USD", 100, None], bad]))
    assert error.value.details["field"] == field
    assert error.value.details["sheet"] == "Cashflows"
    assert original.to_dict() == snapshot


def test_verified_quote_date_is_only_used_for_validation():
    original = config()
    first = original.fixed_income[0]
    first = replace(first, fixed_income_terms=replace(first.fixed_income_terms, settlement_date=None))
    original = replace(original, fixed_income=(first, original.fixed_income[1]))
    data = workbook([["BOND", "2030-12-31", 1, 100, "USD", 100, None]])
    with pytest.raises(CashflowExcelError, match="quote date"):
        import_cashflows_excel(original, data)
    result = import_cashflows_excel(original, data, valuation_dates={"BOND": date(2029, 1, 1)})
    assert result.fixed_income[0].fixed_income_terms.settlement_date is None


def test_percentage_cells_and_excel_errors_report_instrument():
    for value, percent, field in [(0.01, True, "coupon_amount"), ("#DIV/0!", False, "coupon_amount"), (100, True, "reference_nominal")]:
        wb = load_workbook(BytesIO(workbook([["BOND", "2030-12-31", 1, 100, "USD", 100, None]])))
        cell = wb["Cashflows"].cell(2, 3 if field == "coupon_amount" else 6)
        cell.value = value
        if percent:
            cell.number_format = "0%"
        out = BytesIO()
        wb.save(out)
        with pytest.raises(CashflowExcelError) as error:
            import_cashflows_excel(config(), out.getvalue())
        assert error.value.details["instrument_id"] == "BOND"
        assert error.value.details["row"] == 2
        assert error.value.details["field"] == field


def test_historical_amortization_and_issue_date_are_checked():
    original = config()
    inst = original.fixed_income[0]
    inst = replace(inst, fixed_income_terms=replace(inst.fixed_income_terms, residual_nominal=80, amortization_factor=0.8, issue_date=date(2027, 1, 1)))
    original = replace(original, fixed_income=(inst, original.fixed_income[1]))
    with pytest.raises(CashflowExcelError, match="exceeds reference"):
        import_cashflows_excel(original, workbook([["BOND", "2028-01-01", 0, 30, "USD", 100, None], ["BOND", "2030-12-31", 1, 80, "USD", 100, None]]))
    with pytest.raises(CashflowExcelError, match="issue_date"):
        import_cashflows_excel(original, workbook([["BOND", "2026-01-01", 1, 0, "USD", 100, None], ["BOND", "2030-12-31", 1, 80, "USD", 100, None]]))
    partial = import_cashflows_excel(original, workbook([["BOND", "2028-01-01", 0, 10, "USD", 100, None], ["BOND", "2030-12-31", 1, 80, "USD", 100, None]]))
    assert len(partial.fixed_income[0].fixed_income_terms.cashflows) == 2


def test_malformed_header_rejected():
    wb = load_workbook(BytesIO(build_cashflow_template()))
    wb["Cashflows"]["A1"] = "instrument"
    out = BytesIO()
    wb.save(out)
    with pytest.raises(CashflowExcelError) as error:
        import_cashflows_excel(config(), out.getvalue())
    assert error.value.details["row"] == 1
    assert error.value.details["field"] == "headers"


def test_cashflows_chartsheet_is_rejected():
    from openpyxl import Workbook
    wb = Workbook()
    from openpyxl.chart import BarChart, Reference
    wb.active.append([1, 2])
    chart = BarChart()
    chart.add_data(Reference(wb.active, min_col=1, min_row=1, max_row=1))
    wb.create_chartsheet("Cashflows").add_chart(chart)
    out = BytesIO()
    wb.save(out)
    with pytest.raises(CashflowExcelError, match="Cashflows worksheet"):
        import_cashflows_excel(config(), out.getvalue())


def test_oversized_integer_is_a_structured_error():
    from zipfile import ZipFile
    original = workbook([["BOND", "2030-12-31", 1, 100, "USD", 100, None]])
    out = BytesIO()
    with ZipFile(BytesIO(original)) as source, ZipFile(out, "w") as target:
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                data = data.replace(b'<c r="C2" t="n"><v>1</v></c>', b'<c r="C2" t="n"><v>' + b'9' * 400 + b'</v></c>')
            target.writestr(item, data)
    with pytest.raises(CashflowExcelError) as error:
        import_cashflows_excel(config(), out.getvalue())
    assert error.value.details["field"] == "coupon_amount"
    assert error.value.details["instrument_id"] == "BOND"
    assert error.value.details["row"] == 2


def test_import_reinfers_implicit_residual_at_settlement_ex_date():
    original = config()
    terms = original.fixed_income[0].fixed_income_terms
    assert terms.residual_nominal == 100
    before = terms.to_dict()
    assert "_residual_explicit" not in before
    data = workbook([
        ["BOND", "2029-01-03", 0, 20, "USD", 100, "2029-01-01"],
        ["BOND", "2030-12-31", 3, 80, "USD", 100, None],
    ])
    result = import_cashflows_excel(original, data)
    imported = result.fixed_income[0].fixed_income_terms
    assert imported.residual_nominal == 80
    assert imported.amortization_factor == 0.8
    assert "_residual_explicit" not in imported.to_dict()
    assert terms.to_dict() == before
    explicit = replace(terms, residual_nominal=100, amortization_factor=1)
    changed = replace(original, fixed_income=(replace(original.fixed_income[0], fixed_income_terms=explicit), original.fixed_income[1]))
    with pytest.raises(CashflowExcelError, match="reconcile"):
        import_cashflows_excel(changed, data)


def test_overflowing_aggregate_coupon_is_rejected():
    data = workbook([
        ["BOND", "2030-06-30", 1e308, 0, "USD", 100, None],
        ["BOND", "2030-06-30", 1e308, 0, "USD", 100, None],
        ["BOND", "2030-12-31", 0, 100, "USD", 100, None],
    ])
    with pytest.raises(CashflowExcelError) as error:
        import_cashflows_excel(config(), data)
    assert error.value.details["field"] == "schedule"
    assert error.value.details["instrument_id"] == "BOND"
