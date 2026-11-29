"""Excel interchange for explicitly configured fixed-income cashflows."""
from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, time
from io import BytesIO
import math
from numbers import Real
from typing import Mapping, Optional

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font
from openpyxl.xml import DEFUSEDXML

from .errors import FixedIncomeValidationError
from .fixed_income import expand_and_validate_cashflows
from .schemas import CashFlowEvent, PortfolioAnalysisConfig, INDIVIDUAL_DEBT_SUBTYPES

CASHFLOW_TEMPLATE_FILENAME = "cashflows.xlsx"
CASHFLOW_TEMPLATE_CONTENT_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_HEADERS = ("instrument_id", "payment_date", "coupon_amount", "amortization_amount", "cashflow_currency", "reference_nominal", "ex_date")


class CashflowExcelError(FixedIncomeValidationError):
    """Client-safe workbook validation error; details identify the affected cell."""
    default_code = "cashflow_excel_error"
    default_phase = "cashflow_excel"


def _error(message: str, *, row: Optional[int] = None, field: Optional[str] = None, instrument: Optional[str] = None) -> CashflowExcelError:
    return CashflowExcelError(message, asset_id=instrument, details={"sheet": "Cashflows", "row": row, "field": field, "instrument_id": instrument})


def build_cashflow_template() -> bytes:
    """Return a reusable XLSX with an empty import sheet and separate examples."""
    wb = Workbook()
    sheet = wb.active
    sheet.title = "Cashflows"
    sheet.append(_HEADERS)
    sheet.freeze_panes = "A2"
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for column in sheet.columns:
        sheet.column_dimensions[column[0].column_letter].width = 24
    instructions = wb.create_sheet("Instructions")
    for line in (
        "Enter one monetary event per row on the Cashflows sheet.",
        "Use configured instrument IDs, cashflow currency and reference nominal exactly.",
        "Use Excel date cells or ISO dates (YYYY-MM-DD). ex_date is optional.",
        "Enter coupon and/or amortization as nonnegative numeric amounts per reference nominal.",
        "Include the complete intended schedule for each imported instrument, including historical events when needed.",
        "Examples are fictional and are not imported. Do not enter formulas.",
    ):
        instructions.append([line])
    instructions.column_dimensions["A"].width = 110
    examples = wb.create_sheet("Fictional examples")
    examples.append(_HEADERS)
    examples.append(["EXAMPLE_BOND", "2030-06-30", 2.5, 0, "USD", 100, None])
    examples.append(["EXAMPLE_BOND", "2030-12-31", 2.5, 100, "USD", 100, "2030-12-28"])
    examples.append(["EXAMPLE_ON", "2031-03-31", 4, 100, "USD", 100, None])
    for column in examples.columns:
        examples.column_dimensions[column[0].column_letter].width = 24
    out = BytesIO()
    wb.save(out)
    return out.getvalue()


def _date(value: object, row: int, field: str, instrument: Optional[str]) -> date:
    if isinstance(value, datetime):
        if value.time() != time.min:
            raise _error("Dates must not contain a time.", row=row, field=field, instrument=instrument)
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            if len(value) == 10 and value[4] == "-" and value[7] == "-":
                return date.fromisoformat(value)
        except ValueError:
            pass
    raise _error("Expected an Excel date or ISO date (YYYY-MM-DD).", row=row, field=field, instrument=instrument)


def _number(value: object, row: int, field: str, instrument: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise _error("Expected a finite nonnegative number.", row=row, field=field, instrument=instrument)
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise _error("Expected a finite nonnegative number.", row=row, field=field, instrument=instrument) from None
    if not math.isfinite(number) or number < 0:
        raise _error("Expected a finite nonnegative number.", row=row, field=field, instrument=instrument)
    return number


def _parse_row(cells, row, instruments):
    raw_instrument = cells[0].value
    context_id = raw_instrument.strip().upper() if isinstance(raw_instrument, str) and cells[0].data_type != "f" else None
    for idx, cell in enumerate(cells):
        field = _HEADERS[idx] if idx < len(_HEADERS) else "extra_column"
        if cell.data_type == "f":
            raise _error("Formulas are not allowed.", row=row, field=field, instrument=context_id)
        if cell.data_type == "e":
            raise _error("Excel error cells are not allowed.", row=row, field=field, instrument=context_id)
        if idx in (2, 3, 5) and cell.value is not None and "%" in cell.number_format:
            raise _error("Percentage-formatted numbers are not allowed.", row=row, field=field, instrument=context_id)
        if idx >= len(_HEADERS) and cell.value is not None:
            raise _error("Unexpected data beyond the template columns.", row=row, field=field, instrument=context_id)
    values = [c.value for c in cells[:len(_HEADERS)]]
    values.extend([None] * (len(_HEADERS) - len(values)))
    raw_id = values[0]
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise _error("Expected a configured instrument ID.", row=row, field="instrument_id")
    iid = raw_id.strip().upper()
    inst = instruments.get(iid)
    if inst is None or inst.asset_subtype not in INDIVIDUAL_DEBT_SUBTYPES or inst.fixed_income_terms is None:
        raise _error("Instrument must be configured individual debt with fixed-income terms.", row=row, field="instrument_id", instrument=iid)
    terms = inst.fixed_income_terms
    payment = _date(values[1], row, "payment_date", iid)
    if values[2] is None and values[3] is None:
        raise _error("Enter a coupon or amortization amount.", row=row, field="coupon_amount", instrument=iid)
    coupon = None if values[2] is None else _number(values[2], row, "coupon_amount", iid)
    amort = 0.0 if values[3] is None else _number(values[3], row, "amortization_amount", iid)
    if not isinstance(values[4], str) or values[4].strip().upper() != terms.cashflow_currency:
        raise _error("Currency must match the configured cashflow currency.", row=row, field="cashflow_currency", instrument=iid)
    nominal = _number(values[5], row, "reference_nominal", iid)
    if nominal != terms.reference_nominal:
        raise _error("Reference nominal must match the configured terms.", row=row, field="reference_nominal", instrument=iid)
    ex_date = None if values[6] is None else _date(values[6], row, "ex_date", iid)
    if ex_date is not None and ex_date > payment:
        raise _error("ex_date cannot be after payment_date.", row=row, field="ex_date", instrument=iid)
    if terms.issue_date is not None and payment < terms.issue_date:
        raise _error("payment_date cannot precede issue_date.", row=row, field="payment_date", instrument=iid)
    if payment > terms.maturity_date:
        raise _error("payment_date cannot be after maturity_date.", row=row, field="payment_date", instrument=iid)
    return iid, CashFlowEvent(payment_date=payment, coupon_amount=coupon, amortization_amount=amort, ex_date=ex_date)


def _read_rows(ws, **kwargs):
    try:
        yield from ws.iter_rows(**kwargs)
    except Exception:
        raise _error("The workbook contains invalid or unreadable spreadsheet data.") from None


def import_cashflows_excel(config: PortfolioAnalysisConfig, content: bytes, *, valuation_dates: Optional[Mapping[str, date]] = None) -> PortfolioAnalysisConfig:
    """Replace represented instruments' schedules atomically after complete validation.

    valuation_dates contains verified quote dates used only to validate imports when
    neither settlement_date nor as_of_date is configured; analysis resolves its own date.
    """
    if not DEFUSEDXML:
        raise _error("Safe XML parsing is unavailable; install and enable defusedxml.")
    try:
        wb = load_workbook(BytesIO(content), data_only=False, read_only=True, keep_links=False)
    except Exception:
        raise _error("The uploaded file is not a readable XLSX workbook.") from None
    try:
        ws = next((sheet for sheet in wb.worksheets if sheet.title == "Cashflows"), None)
        if ws is None:
            raise _error("The workbook must contain a Cashflows worksheet.")
        ws.reset_dimensions()
        header = [cell.value for cell in next(_read_rows(ws, min_row=1, max_row=1), ())]
        if tuple(header[:len(_HEADERS)]) != _HEADERS or any(v is not None for v in header[len(_HEADERS):]):
            raise _error("Cashflows headers must match the template exactly.", row=1, field="headers")
        instruments = config.instrument_map
        events: dict[str, list[CashFlowEvent]] = {}
        first_row: dict[str, int] = {}
        for row, cells in enumerate(_read_rows(ws, min_row=2), start=2):
            if all(c.value is None for c in cells):
                continue
            iid, event = _parse_row(cells, row, instruments)
            events.setdefault(iid, []).append(event)
            first_row.setdefault(iid, row)
        if not events:
            raise _error("Cashflows must contain at least one data row.", field="instrument_id")
        replacements = {}
        for iid, schedule in events.items():
            inst = instruments[iid]
            terms = inst.fixed_income_terms
            changes = {"cashflows": tuple(schedule)}
            if not terms._residual_explicit:
                changes.update(residual_nominal=None, amortization_factor=None)
            candidate = replace(terms, **changes)
            total_coupon = sum(event.coupon_amount or 0.0 for event in schedule)
            total_amort = sum(event.amortization_amount for event in schedule)
            if not math.isfinite(total_coupon + total_amort):
                raise _error(
                    "Total cashflow amounts must be finite.",
                    row=first_row[iid], field="schedule", instrument=iid,
                )
            tolerance = max(1e-4 * candidate.reference_nominal, 1e-6)
            if total_amort > candidate.reference_nominal + tolerance:
                raise _error("Total historical and future amortization exceeds reference nominal.", row=first_row[iid], field="amortization_amount", instrument=iid)
            valuation = candidate.settlement_date or config.as_of_date
            if valuation is None:
                supplied = (valuation_dates or {}).get(iid)
                if not isinstance(supplied, date) or isinstance(supplied, datetime):
                    raise _error("A verified quote date is required for schedule validation.", row=first_row[iid], field="valuation_date", instrument=iid)
                valuation = supplied
            try:
                expand_and_validate_cashflows(candidate, asset_id=iid, valuation_date=valuation)
            except FixedIncomeValidationError as exc:
                raise _error(exc.message, row=first_row[iid], field="schedule", instrument=iid) from None
            replacements[iid] = replace(inst, fixed_income_terms=candidate)
        return replace(config, fixed_income=tuple(replacements.get(i.instrument_id, i) for i in config.fixed_income))
    finally:
        wb.close()
