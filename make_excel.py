"""Write the data the models were trained on, and their test results, to one Excel workbook.

    python run_experiments.py   # first: trains the models and writes results/
    python make_excel.py        # writes data/CMAPSS_training_data.xlsx

The workbook holds all 160,359 training rows (709 engines) with their remaining-useful-life labels, a data
dictionary, the six flight regimes, and the prediction for each of the 707 test engines. Labels, regimes and
scores are Excel formulas, so a reader can see how every number is made and check the README without Python.
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd
import xlsxwriter
from xlsxwriter.format import Format
from xlsxwriter.utility import xl_col_to_name, xl_rowcol_to_cell

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run from a fresh clone without installing

from pdm.conditions import REGIMES, assign_regime  # noqa: E402
from pdm.data import ALL_SENSORS, RUL_CAP, SENSORS, SUBSET_INFO, SUBSETS, last_cycles, load_all  # noqa: E402

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = ROOT / "data" / "CMAPSS_training_data.xlsx"
REPO_URL = "https://github.com/jeelpatel-de/predictive-maintenance-turbofan"
NASA_URLS = [
    "https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/",
    "https://catalog.data.gov/dataset/cmapss-jet-engine-simulated-data",
]
CITATION = ('A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine '
            'Run-to-Failure Simulation", International Conference on Prognostics and Health Management '
            "(PHM08), 2008.")

# Saxena et al. (2008), Table 2: symbol, description, unit
SENSOR_INFO = {
    "s1": ("T2", "Total temperature at fan inlet", "°R"),
    "s2": ("T24", "Total temperature at LPC outlet", "°R"),
    "s3": ("T30", "Total temperature at HPC outlet", "°R"),
    "s4": ("T50", "Total temperature at LPT outlet", "°R"),
    "s5": ("P2", "Pressure at fan inlet", "psia"),
    "s6": ("P15", "Total pressure in bypass duct", "psia"),
    "s7": ("P30", "Total pressure at HPC outlet", "psia"),
    "s8": ("Nf", "Physical fan speed", "rpm"),
    "s9": ("Nc", "Physical core speed", "rpm"),
    "s10": ("epr", "Engine pressure ratio (P50/P2)", "-"),
    "s11": ("Ps30", "Static pressure at HPC outlet", "psia"),
    "s12": ("phi", "Ratio of fuel flow to Ps30", "pps/psi"),
    "s13": ("NRf", "Corrected fan speed", "rpm"),
    "s14": ("NRc", "Corrected core speed", "rpm"),
    "s15": ("BPR", "Bypass ratio", "-"),
    "s16": ("farB", "Burner fuel-air ratio", "-"),
    "s17": ("htBleed", "Bleed enthalpy", "-"),
    "s18": ("Nf_dmd", "Demanded fan speed", "rpm"),
    "s19": ("PCNfR_dmd", "Demanded corrected fan speed", "rpm"),
    "s20": ("W31", "HPT coolant bleed", "lbm/s"),
    "s21": ("W32", "LPT coolant bleed", "lbm/s"),
}
OP_INFO = {
    "op1": ("Altitude", "Operating setting 1: flight altitude", "kft"),
    "op2": ("Mach", "Operating setting 2: Mach number", "-"),
    "op3": ("TRA", "Operating setting 3: throttle resolver angle", "deg"),
}
MODEL_LABELS = {"ridge": "Ridge regression", "hgb": "Gradient boosting", "cnn": "1D CNN",
                "ensemble": "Gradient boosting + 1D CNN ensemble"}

# workbook colours: text in ink, a light fill marks cells calculated by a formula, blue on yellow marks an input
FONT = "Arial"
INK, INK2, MUTED, LINE, ACCENT = "#191919", "#666666", "#a6a6a6", "#d9d9d9", "#257de0"
HEAD_FILL, CALC_FILL, INPUT_FILL, INPUT_FONT = "#f2f2f2", "#eaf3fd", "#fff2cc", "#0000ff"

TRAIN_COLS = ["unit", "cycle", *OP_INFO, *ALL_SENSORS, "regime", "rul", "rul_capped"]
REGIME_COL, RUL_COL, CAPPED_COL = (TRAIN_COLS.index(c) for c in ("regime", "rul", "rul_capped"))
TEST_HEAD = ["Dataset", "Unit", "Engine id", "Cycles recorded", "True RUL (NASA)", "True RUL, capped",
             "Predicted RUL", "80% interval: low", "80% interval: high", "90% interval: low",
             "90% interval: high", "Error (predicted - true)", "Inside 80% interval?", "Inside 90% interval?"]


def model_label(name: str) -> str:
    pooled = name.startswith("pooled_")
    base = MODEL_LABELS[name.removeprefix("pooled_")]
    return f"{base}, trained on all 709 engines" if pooled else f"{base}, trained on this dataset only"


def cell(row: int, col: int, absolute: bool = False) -> str:
    return xl_rowcol_to_cell(row, col, absolute, absolute)


def col_range(sheet: str, col: int, first: int, last: int) -> str:
    """Absolute range of one column, e.g. 'Train FD001'!$A$2:$A$20632 (rows are 0-based)."""
    c = xl_col_to_name(col)
    return f"'{sheet}'!${c}${first + 1}:${c}${last + 1}"


class Styles:
    """Cached cell formats; every format starts from the workbook font and ink colour."""

    def __init__(self, wb: xlsxwriter.Workbook):
        self.wb, self.cache = wb, {}

    def __call__(self, **props) -> Format:
        key = tuple(sorted(props.items()))
        if key not in self.cache:
            self.cache[key] = self.wb.add_format({"font_name": FONT, "font_size": 10, "font_color": INK, **props})
        return self.cache[key]


def title(ws, st: Styles, text: str, subtitle: str = "", col: int = 0) -> None:
    ws.write(0, col, text, st(bold=True, font_size=14))
    if subtitle:
        ws.write(1, col, subtitle, st(font_color=INK2))


def header(ws, st: Styles, row: int, col: int, labels: list[str], height: float = 30) -> None:
    ws.set_row(row, height)
    for j, label in enumerate(labels):
        ws.write(row, col + j, label, st(bold=True, bg_color=HEAD_FILL, bottom=1, bottom_color=MUTED,
                                         text_wrap=True, valign="top"))


def build(path: Path, train: pd.DataFrame, test_last: pd.DataFrame, selected: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = xlsxwriter.Workbook(str(path), {"default_format_properties": {"font_name": FONT, "font_size": 10}})
    wb.set_properties({"title": "NASA C-MAPSS turbofan engine data used to train the models",
                       "subject": "Remaining-useful-life prediction for jet engines",
                       "keywords": "predictive maintenance, C-MAPSS, remaining useful life, turbofan",
                       "comments": f"Generated by make_excel.py, {REPO_URL}"})
    st = Styles(wb)
    names = ["README", "Datasets", "Columns", "Flight regimes", *[f"Train {s}" for s in SUBSETS],
             "Engines", "Test results"]
    ws = {name: wb.add_worksheet(name) for name in names}

    train = train.assign(regime=assign_regime(train) + 1)
    parts = {s: train[train["subset"] == s].reset_index(drop=True) for s in SUBSETS}
    engines = train.groupby(["subset", "unit"], sort=True)["cycle"].max().rename("life").reset_index()
    n_eng, n_test = len(engines), len(test_last)

    # ---- named ranges: they make the formulas readable ("=INDEX(Life_FD001,A2)-B2") ------------------
    first_engine_row = 1
    for s in SUBSETS:
        n = len(parts[s])
        sheet = f"Train {s}"
        wb.define_name(f"Unit_{s}", "=" + col_range(sheet, 0, 1, n))
        wb.define_name(f"Cycle_{s}", "=" + col_range(sheet, 1, 1, n))
        wb.define_name(f"Regime_{s}", "=" + col_range(sheet, REGIME_COL, 1, n))
        k = int((engines["subset"] == s).sum())
        wb.define_name(f"Life_{s}", "=" + col_range("Engines", 3, first_engine_row, first_engine_row + k - 1))
        first_engine_row += k
    wb.define_name("EngineDataset", "=" + col_range("Engines", 0, 1, n_eng))
    wb.define_name("EngineLife", "=" + col_range("Engines", 3, 1, n_eng))
    wb.define_name("TestDataset", "=" + col_range("Test results", 0, 1, n_test))
    wb.define_name("TestError", "=" + col_range("Test results", 11, 1, n_test))
    wb.define_name("TestIn80", "=" + col_range("Test results", 12, 1, n_test))
    wb.define_name("TestIn90", "=" + col_range("Test results", 13, 1, n_test))
    wb.define_name("RegimeAltitude", "=" + col_range("Flight regimes", 1, 4, 4 + len(REGIMES) - 1))

    calc = st(bg_color=CALC_FILL)
    calc_num = {fmt: st(bg_color=CALC_FILL, num_format=fmt) for fmt in ("0", "0.0", "0.00", "#,##0", "0.0%")}

    # ---- Train FD00x: every training row, as NASA provides it, plus three formula columns -------------
    for s in SUBSETS:
        w, df = ws[f"Train {s}"], parts[s]
        w.freeze_panes(1, 2)
        w.set_row(0, 30)
        head_used = st(bold=True, bg_color=HEAD_FILL, bottom=1, bottom_color=MUTED, text_wrap=True, valign="top")
        head_unused = st(bold=True, font_color=MUTED, bg_color=HEAD_FILL, bottom=1, bottom_color=MUTED,
                         text_wrap=True, valign="top")
        head_calc = st(bold=True, bg_color=CALC_FILL, bottom=1, bottom_color=MUTED, text_wrap=True, valign="top")
        sub, sub_muted = st(font_color=INK2, font_size=8), st(font_color=MUTED, font_size=8)
        for j, c in enumerate(TRAIN_COLS):
            if c in SENSOR_INFO:
                symbol, _, unit = SENSOR_INFO[c]
                used = c in SENSORS
                second = f"{symbol} ({unit})" if unit != "-" else symbol
                fmt_head, fmt_sub = (head_used, sub) if used else (head_unused, sub_muted)
                w.set_column(j, j, 9.5, None if used else st(font_color=MUTED))
                bold = st(bold=True) if used else st(bold=True, font_color=MUTED)
                w.write_rich_string(0, j, bold, c, fmt_sub, "\n" + second, fmt_head)
                if not used:
                    w.write_comment(0, j, f"{c} = {symbol}. Not used by the model: it stays constant within each "
                                          "flight regime, so it carries no wear information.",
                                    {"font_name": FONT, "x_scale": 1.6})
            else:
                second = {"unit": "Engine", "cycle": "Flight no.", "op1": "Altitude (kft)", "op2": "Mach",
                          "op3": "TRA (deg)", "regime": "Flight regime", "rul": "Remaining life",
                          "rul_capped": "Training target"}[c]
                is_calc = c in ("regime", "rul", "rul_capped")
                w.set_column(j, j, 11 if is_calc else (7 if c in ("unit", "cycle") else 9),
                             calc if is_calc else None)
                w.write_rich_string(0, j, st(bold=True), c, sub, "\n" + second, head_calc if is_calc else head_used)
        header_notes = {
            REGIME_COL: "Formula: the flight regime (1-6) whose altitude matches this row, from the Flight regimes "
                        "sheet.",
            RUL_COL: "Formula: remaining useful life = this engine's last cycle (Engines sheet) minus this cycle. "
                     "It is 0 at the cycle the engine failed.",
            CAPPED_COL: "Formula: RUL capped at the RUL cap on the README sheet (125 cycles). This is the value "
                        "the model learns to predict.",
        }
        for j, note in header_notes.items():
            w.write_comment(0, j, note, {"font_name": FONT, "x_scale": 1.8, "y_scale": 1.2})
        raw = df[TRAIN_COLS[:REGIME_COL]].to_numpy(dtype=float).tolist()
        regime, rul = df["regime"].tolist(), df["rul"].tolist()
        for i, values in enumerate(raw):
            r = i + 1
            w.write_row(r, 0, values)
            w.write_formula(r, REGIME_COL, f"=MATCH(ROUND(C{r + 1},0),RegimeAltitude,0)", None, regime[i])
            w.write_formula(r, RUL_COL, f"=INDEX(Life_{s},A{r + 1})-B{r + 1}", None, rul[i])
            w.write_formula(r, CAPPED_COL, f"=MIN(RUL_cap,{xl_col_to_name(RUL_COL)}{r + 1})", None,
                            min(RUL_CAP, rul[i]))
        w.autofilter(0, 0, len(df), len(TRAIN_COLS) - 1)

    # ---- Engines: one row per training engine, life found by formula from the Train sheets ------------
    w = ws["Engines"]
    header(w, st, 0, 0, ["Dataset", "Unit", "Engine id", "Life (cycles until failure)"])
    w.freeze_panes(1, 0)
    w.set_column(0, 1, 10)
    w.set_column(2, 2, 12, st(bg_color=CALC_FILL, align="center"))
    w.set_column(3, 3, 14, calc_num["0"])
    for i, e in enumerate(engines.itertuples(index=False)):
        r = i + 1
        w.write_string(r, 0, e.subset)
        w.write_number(r, 1, e.unit)
        w.write_formula(r, 2, f'=A{r + 1}&"-"&TEXT(B{r + 1},"000")', None, f"{e.subset}-{e.unit:03d}")
        w.write_formula(r, 3, f"=_xlfn.MAXIFS(Cycle_{e.subset},Unit_{e.subset},B{r + 1})", None, e.life)
    w.autofilter(0, 0, n_eng, 3)

    # ---- Test results: the selected model on every test engine, at its last recorded cycle ------------
    w = ws["Test results"]
    header(w, st, 0, 0, TEST_HEAD, height=42)
    w.freeze_panes(1, 3)
    w.set_column(0, 1, 9)
    w.set_column(2, 2, 11, st(bg_color=CALC_FILL, align="center"))
    w.set_column(3, 4, 11)
    w.set_column(5, 5, 11, calc)
    w.set_column(6, 10, 11, st(num_format="0.0"))
    w.set_column(11, 11, 12, calc_num["0.0"])
    w.set_column(12, 13, 11, st(bg_color=CALC_FILL, align="center"))
    for i, t in enumerate(test_last.itertuples(index=False)):
        r, x = i + 1, i + 2  # x: Excel row number
        capped = min(RUL_CAP, t.rul)
        w.write_string(r, 0, t.subset)
        w.write_number(r, 1, t.unit)
        w.write_formula(r, 2, f'=A{x}&"-"&TEXT(B{x},"000")', None, f"{t.subset}-{t.unit:03d}")
        w.write_number(r, 3, t.cycle)
        w.write_number(r, 4, t.rul)
        w.write_formula(r, 5, f"=MIN(RUL_cap,E{x})", None, capped)
        w.write_row(r, 6, [t.pred, t.lo80, t.hi80, t.lo90, t.hi90])
        w.write_formula(r, 11, f"=G{x}-F{x}", None, t.pred - capped)
        w.write_formula(r, 12, f'=IF(AND(F{x}>=H{x},F{x}<=I{x}),"Yes","No")', None,
                        "Yes" if t.lo80 <= capped <= t.hi80 else "No")
        w.write_formula(r, 13, f'=IF(AND(F{x}>=J{x},F{x}<=K{x}),"Yes","No")', None,
                        "Yes" if t.lo90 <= capped <= t.hi90 else "No")
    w.autofilter(0, 0, n_test, len(TEST_HEAD) - 1)
    # the "perfect prediction" line for the chart, under the chart
    line_row = 27
    w.write(line_row, 15, "Perfect prediction line (for the chart)", st(bold=True))
    w.write_row(line_row + 1, 15, ["True", "Predicted"], st(font_color=INK2))
    w.write_row(line_row + 2, 15, [0, 0])
    w.write_formula(line_row + 3, 15, "=RUL_cap", calc, RUL_CAP)
    w.write_formula(line_row + 3, 16, "=RUL_cap", calc, RUL_CAP)
    chart = wb.add_chart({"type": "scatter"})
    chart.add_series({
        "name": "Test engine",
        "categories": ["Test results", 1, 5, n_test, 5],
        "values": ["Test results", 1, 6, n_test, 6],
        "marker": {"type": "circle", "size": 5, "fill": {"color": ACCENT, "transparency": 40},
                   "border": {"color": "#ffffff", "width": 0.5}},
    })
    chart.add_series({
        "name": "Perfect prediction",
        "categories": ["Test results", line_row + 2, 15, line_row + 3, 15],
        "values": ["Test results", line_row + 2, 16, line_row + 3, 16],
        "line": {"color": INK2, "width": 1.25, "dash_type": "dash"},
        "marker": {"type": "none"},
    })
    axis_font = {"name": FONT, "size": 9, "color": INK2}
    for setter, label in ((chart.set_x_axis, "True remaining life (cycles, capped at 125)"),
                          (chart.set_y_axis, "Predicted remaining life (cycles)")):
        setter({"name": label, "name_font": {"name": FONT, "size": 9, "bold": False, "color": INK2},
                "num_font": axis_font, "min": 0, "max": 150, "major_unit": 25,
                "line": {"color": "#c2c2c2"}, "major_gridlines": {"visible": True, "line": {"color": "#e7e7e7"}}})
    chart.set_title({"name": f"Predicted vs true remaining life, {n_test} test engines",
                     "name_font": {"name": FONT, "size": 11, "bold": True, "color": INK}})
    chart.set_legend({"position": "bottom", "font": axis_font})
    chart.set_chartarea({"border": {"none": True}})
    chart.set_size({"width": 620, "height": 520})
    w.insert_chart(1, 15, chart, {"x_offset": 10, "y_offset": 4})

    # ---- Flight regimes ----------------------------------------------------------------------------------
    w = ws["Flight regimes"]
    w.hide_gridlines(2)
    title(w, st, "Flight regimes",
          "FD002 and FD004 mix six flight conditions. A sensor jumps more between them than it drifts from wear, "
          "so the model normalizes each sensor within its regime.")
    header(w, st, 3, 0, ["Regime", "Altitude (kft)", "Mach number", "Throttle resolver angle (deg)",
                         *[f"{s} rows" for s in SUBSETS], "All rows"], height=42)
    w.set_column(0, 0, 9, st(align="center"))
    w.set_column(1, 1, 13, st(num_format="0"))
    w.set_column(2, 2, 13, st(num_format="0.00"))
    w.set_column(3, 3, 13, st(num_format="0"))
    w.set_column(4, 8, 11)
    counts = train.groupby(["regime", "subset"]).size().unstack(fill_value=0).reindex(columns=list(SUBSETS),
                                                                                       fill_value=0)
    for k, (alt, mach, tra) in enumerate(REGIMES):
        r = 4 + k
        w.write_row(r, 0, [k + 1, alt, mach, tra])
        for j, s in enumerate(SUBSETS):
            w.write_formula(r, 4 + j, f"=COUNTIF(Regime_{s},A{r + 1})", calc_num["#,##0"],
                            int(counts.loc[k + 1, s]) if k + 1 in counts.index else 0)
        w.write_formula(r, 8, f"=SUM(E{r + 1}:H{r + 1})", calc_num["#,##0"],
                        int(counts.loc[k + 1].sum()) if k + 1 in counts.index else 0)
    total_row = 4 + len(REGIMES)
    w.write(total_row, 0, "All", st(bold=True, top=1, top_color=MUTED))
    for j in range(1, 4):
        w.write_blank(total_row, j, None, st(top=1, top_color=MUTED))
    for j in range(4, 9):
        col = xl_col_to_name(j)
        value = int(counts[SUBSETS[j - 4]].sum()) if j < 8 else len(train)
        w.write_formula(total_row, j, f"=SUM({col}5:{col}{total_row})",
                        st(bold=True, bg_color=CALC_FILL, num_format="#,##0", top=1, top_color=MUTED), value)
    regime_notes = [
        "FD001 and FD003 fly only at sea level (regime 1). FD002 and FD004 spread over all six regimes.",
        "Rule used on the Train sheets: a row belongs to the regime with the same altitude, after rounding to whole "
        "kft. Every row is within 0.01 kft of one of the six altitudes.",
        "The Python code (pdm.conditions.assign_regime) picks the nearest of the six operating points and numbers "
        "them 0 to 5. It gives the same regime for every row.",
    ]
    for k, note in enumerate(regime_notes):
        w.write(total_row + 2 + k, 0, note, st(font_color=INK2))

    # ---- Columns: the data dictionary ----------------------------------------------------------------------
    w = ws["Columns"]
    w.hide_gridlines(2)
    title(w, st, "Columns",
          "The Train sheets use these columns, in this order. Sensor names and units: Saxena et al. (2008), Table 2.")
    header(w, st, 3, 0, ["Column", "Symbol", "Description", "Unit", "Used by the model?", "How"], height=20)
    w.set_column(0, 1, 11)
    w.set_column(2, 2, 52)
    w.set_column(3, 3, 9)
    w.set_column(4, 4, 18)
    w.set_column(5, 5, 74)
    rows = [
        ("unit", "", "Engine number within its dataset", "-", "Grouping only", "Keeps the rows of one engine "
         "together; never an input"),
        ("cycle", "", "Operating cycle: one flight, counted from the first record", "cycles", "Yes",
         "Engine age"),
    ]
    rows += [(c, sym, desc, unit, "Yes", "Finds the flight regime (Flight regimes sheet)")
             for c, (sym, desc, unit) in OP_INFO.items()]
    for c, (sym, desc, unit) in SENSOR_INFO.items():
        if c in SENSORS:
            rows.append((c, sym, desc, unit, "Yes", "Normalized within its flight regime, then summarized over "
                         "recent cycles (average, trend, spread)"))
        else:
            rows.append((c, sym, desc, unit, "No", "Stays constant within each flight regime, so it carries no "
                         "wear information"))
    rows += [
        ("regime", "", "Flight regime, 1 to 6", "-", "Yes", "Formula: the regime with the same altitude"),
        ("rul", "RUL", "Remaining useful life: last cycle minus this cycle", "cycles", "Label",
         "Formula: Engines sheet life minus cycle; 0 at the cycle the engine failed"),
        ("rul_capped", "", "Remaining useful life capped at 125 cycles", "cycles", "Target",
         "Formula: MIN(RUL cap, rul). What the model learns to predict"),
    ]
    for i, row in enumerate(rows):
        r = 4 + i
        unused = row[4] == "No"
        is_calc = row[0] in ("regime", "rul", "rul_capped")
        base = {"font_color": MUTED} if unused else {}
        if is_calc:
            base["bg_color"] = CALC_FILL
        w.write(r, 0, row[0], st(bold=True, **base))
        for j, value in enumerate(row[1:], start=1):
            w.write(r, j, value, st(**base))
    r = 4 + len(rows) + 1
    for k, text in enumerate([
        "Abbreviations: LPC / HPC = low / high-pressure compressor. LPT / HPT = low / high-pressure turbine.",
        "Units: °R = degrees Rankine (kelvin x 1.8). psia = pounds per square inch, absolute. rpm = revolutions per "
        "minute. pps = pounds per second. lbm/s = pound-mass per second. kft = 1000 feet.",
        "Grey rows: columns in the data that the model does not use. Blue rows: calculated in this workbook.",
    ]):
        w.write(r + k, 0, text, st(font_color=INK2))

    # ---- Datasets: the four datasets side by side, every number a formula ------------------------------
    w = ws["Datasets"]
    w.hide_gridlines(2)
    title(w, st, "The four datasets", "Every number on this sheet is a formula over the other sheets.")
    w.set_column(0, 0, 11)
    w.set_column(1, 1, 14)
    w.set_column(2, 2, 22)
    w.set_column(3, 8, 13)
    w.write(3, 0, "The data", st(bold=True, font_size=11))
    header(w, st, 4, 0, ["Dataset", "Flight conditions", "Fault modes", "Training engines",
                         "Training rows (engine cycles)", "Shortest life (cycles)", "Average life (cycles)",
                         "Longest life (cycles)", "Test engines"], height=30)
    lives = engines.groupby("subset")["life"]
    for i, s in enumerate(SUBSETS):
        r, x = 5 + i, 6 + i
        info = SUBSET_INFO[s]
        conditions = "1 (sea level)" if info["conditions"] == 1 else str(info["conditions"])
        w.write_row(r, 0, [s, conditions, info["fault_modes"]])
        w.write_formula(r, 3, f"=COUNTIF(EngineDataset,A{x})", calc_num["#,##0"], int(lives.size()[s]))
        w.write_formula(r, 4, f"=COUNT(Cycle_{s})", calc_num["#,##0"], len(parts[s]))
        w.write_formula(r, 5, f"=_xlfn.MINIFS(EngineLife,EngineDataset,A{x})", calc_num["0"], int(lives.min()[s]))
        w.write_formula(r, 6, f"=AVERAGEIFS(EngineLife,EngineDataset,A{x})", calc_num["0.0"],
                        float(lives.mean()[s]))
        w.write_formula(r, 7, f"=_xlfn.MAXIFS(EngineLife,EngineDataset,A{x})", calc_num["0"], int(lives.max()[s]))
        w.write_formula(r, 8, f"=COUNTIF(TestDataset,A{x})", calc_num["#,##0"],
                        int((test_last["subset"] == s).sum()))
    data_total = 5 + len(SUBSETS)
    tot = {"bold": True, "top": 1, "top_color": MUTED}
    w.write(data_total, 0, "All", st(**tot))
    w.write_blank(data_total, 1, None, st(**tot))
    w.write_blank(data_total, 2, None, st(**tot))
    totals = [
        ("=SUM(D6:D9)", "#,##0", n_eng), ("=SUM(E6:E9)", "#,##0", len(train)),
        ("=MIN(EngineLife)", "0", int(engines["life"].min())), ("=AVERAGE(EngineLife)", "0.0",
                                                                 float(engines["life"].mean())),
        ("=MAX(EngineLife)", "0", int(engines["life"].max())), ("=SUM(I6:I9)", "#,##0", n_test),
    ]
    for j, (formula, fmt, value) in enumerate(totals, start=3):
        w.write_formula(data_total, j, formula, st(bg_color=CALC_FILL, num_format=fmt, **tot), value)

    res_title = data_total + 2
    w.write(res_title, 0, "How the selected model did on the test engines", st(bold=True, font_size=11))
    header(w, st, res_title + 1, 0, ["Dataset", "Test engines", "RMSE (cycles)", "MAE (cycles)",
                                     "Inside 80% interval", "Inside 90% interval"], height=30)
    w.write(res_title + 1, 6, "Model (chosen by cross-validation, before testing)",
            st(bold=True, bg_color=HEAD_FILL, bottom=1, bottom_color=MUTED, valign="top", indent=1))
    for j in (7, 8):
        w.write_blank(res_title + 1, j, None, st(bg_color=HEAD_FILL, bottom=1, bottom_color=MUTED))
    err = test_last["pred"] - test_last["rul"].clip(upper=RUL_CAP)
    capped = test_last["rul"].clip(upper=RUL_CAP)
    inside80 = (test_last["lo80"] <= capped) & (capped <= test_last["hi80"])
    inside90 = (test_last["lo90"] <= capped) & (capped <= test_last["hi90"])
    first_res = res_title + 2
    for i, s in enumerate(SUBSETS):
        r, x = first_res + i, first_res + i + 1
        m = test_last["subset"] == s
        w.write(r, 0, s)
        n = f"COUNTIF(TestDataset,A{x})"
        w.write_formula(r, 1, f"={n}", calc_num["#,##0"], int(m.sum()))
        w.write_formula(r, 2, f"=SQRT(SUMPRODUCT((TestDataset=A{x})*TestError^2)/{n})", calc_num["0.00"],
                        math.sqrt(float((err[m] ** 2).mean())))
        w.write_formula(r, 3, f"=SUMPRODUCT((TestDataset=A{x})*ABS(TestError))/{n}", calc_num["0.00"],
                        float(err[m].abs().mean()))
        w.write_formula(r, 4, f'=COUNTIFS(TestDataset,A{x},TestIn80,"Yes")/{n}', calc_num["0.0%"],
                        float(inside80[m].mean()))
        w.write_formula(r, 5, f'=COUNTIFS(TestDataset,A{x},TestIn90,"Yes")/{n}', calc_num["0.0%"],
                        float(inside90[m].mean()))
        w.write(r, 6, model_label(selected[s]), st(indent=1))
    res_total = first_res + len(SUBSETS)
    w.write(res_total, 0, "All", st(**tot))
    fleet = [
        ("=COUNTA(TestDataset)", "#,##0", n_test),
        ("=SQRT(SUMSQ(TestError)/COUNT(TestError))", "0.00", math.sqrt(float((err ** 2).mean()))),
        ("=SUMPRODUCT(ABS(TestError))/COUNT(TestError)", "0.00", float(err.abs().mean())),
        ('=COUNTIF(TestIn80,"Yes")/COUNTA(TestIn80)', "0.0%", float(inside80.mean())),
        ('=COUNTIF(TestIn90,"Yes")/COUNTA(TestIn90)', "0.0%", float(inside90.mean())),
    ]
    for j, (formula, fmt, value) in enumerate(fleet, start=1):
        w.write_formula(res_total, j, formula, st(bg_color=CALC_FILL, num_format=fmt, **tot), value)
    w.write_blank(res_total, 6, None, st(**tot))
    for k, text in enumerate([
        "RMSE and MAE compare the predicted remaining life with NASA's true remaining life, capped at 125 cycles, at "
        "each test engine's last recorded cycle. Lower is better.",
        "An interval is well calibrated when the share of engines inside it is close to its level (80% or 90%).",
        "Each engine and its error are on the Test results sheet.",
    ]):
        w.write(res_total + 2 + k, 0, text, st(font_color=INK2))

    # ---- README: what this is, how the data was used, and where it comes from ------------------------------
    w = ws["README"]
    w.hide_gridlines(2)
    w.set_column(0, 0, 2)
    w.set_column(1, 1, 36)
    w.set_column(2, 2, 12)
    w.set_column(3, 3, 96)
    w.write(0, 1, "NASA C-MAPSS turbofan engine data used to train the models", st(bold=True, font_size=16))
    w.write(1, 1, "Predictive maintenance for jet engines: remaining-useful-life prediction and maintenance "
                  "planning on all four NASA C-MAPSS datasets.", st(font_color=INK2))
    w.write_url(2, 1, REPO_URL, st(font_color=ACCENT, underline=1), REPO_URL)
    section = st(bold=True, font_size=11, bottom=1, bottom_color=LINE)
    link = st(font_color=ACCENT, underline=1)
    wrap = st(text_wrap=True, valign="top")
    label = st(bold=True, valign="top")

    def section_row(r: int, name: str) -> None:
        w.write(r, 1, name, section)
        for j in (2, 3):
            w.write_blank(r, j, None, section)

    def para(r: int, key: str, body: str, chars_per_line: int = 125) -> None:
        w.write(r, 1, key, label)
        w.merge_range(r, 2, r, 3, body, wrap)
        w.set_row(r, 14 * max(1, math.ceil(len(body) / chars_per_line)) + 3)

    r = 4
    section_row(r, "What is in this workbook")
    sheets = [
        ("Datasets", "The four datasets side by side: engines, engine lives, and how the model scored on the test "
                     "engines"),
        ("Columns", "What every column means, its unit, and whether the model uses it"),
        ("Flight regimes", "The six flight conditions (altitude, Mach number, throttle) and the rows in each"),
        *[(f"Train {s}", f"Every training row of {s}: {int(lives.size()[s])} engines, {len(parts[s]):,} cycles, "
                         "with the remaining-life label the model learned from") for s in SUBSETS],
        ("Engines", f"One row per training engine ({n_eng}): how many cycles it ran before it failed"),
        ("Test results", f"The prediction for each of the {n_test} test engines, with its 80% and 90% interval "
                         "and its error"),
    ]
    for k, (name, desc) in enumerate(sheets):
        w.write_url(r + 1 + k, 1, f"internal:'{name}'!A1", link, name)
        w.write(r + 1 + k, 2, desc)

    r = r + 2 + len(sheets)
    section_row(r, "Key numbers")
    d_tot, f_tot = data_total + 1, res_total + 1  # Excel row numbers on the Datasets sheet
    keys = [
        ("Training engines (all run to failure)", f"=Datasets!$D${d_tot}", "#,##0", n_eng),
        ("Training rows (engine cycles)", f"=Datasets!$E${d_tot}", "#,##0", len(train)),
        ("Test engines", f"=Datasets!$I${d_tot}", "#,##0", n_test),
        ("Test RMSE, all test engines (cycles)", f"=Datasets!$C${f_tot}", "0.00",
         math.sqrt(float((err ** 2).mean()))),
        ("Test engines inside their 80% interval", f"=Datasets!$E${f_tot}", "0.0%", float(inside80.mean())),
    ]
    for k, (name, formula, fmt, value) in enumerate(keys):
        w.write(r + 1 + k, 1, name)
        w.write_formula(r + 1 + k, 2, formula, st(bg_color=CALC_FILL, num_format=fmt, align="right"), value)

    r = r + 2 + len(keys)
    section_row(r, "How the data was used")
    steps = [
        ("Rows", "Each row is one engine at one cycle (one flight): 3 operating settings and 21 sensor readings, "
                 "exactly as NASA provides them."),
        ("Label", "Training engines run until they fail, so their remaining useful life (RUL) is known at every "
                  "cycle: the engine's last cycle minus the current cycle (column rul)."),
        ("Target", "The model learns the RUL capped at 125 cycles (column rul_capped). A healthy engine shows no "
                   "sign of its exact remaining life, so this cap is standard in C-MAPSS studies."),
        ("Inputs", "The 3 operating settings (to find the flight regime) and 14 of the 21 sensors. The other 7 "
                   "sensors (grey columns) stay constant within a flight regime and carry no wear information."),
        ("Features", "Each sensor is normalized within its flight regime, then summarized over recent cycles: "
                     "average, trend and spread."),
        ("Validation", "Models were compared with 5-fold cross-validation grouped by engine, so an engine is never "
                       "in training and validation at the same time. The best model was chosen before testing."),
        ("Test", "The 707 test engines stop before failure and NASA gives their true RUL. Each engine was scored "
                 "once, at its last recorded cycle (Test results sheet)."),
    ]
    for k, (key, body) in enumerate(steps):
        para(r + 1 + k, key, body)

    r = r + 2 + len(steps)
    section_row(r, "Setting")
    w.write(r + 1, 1, "RUL cap (cycles)", label)
    w.write_number(r + 1, 2, RUL_CAP, st(font_color=INPUT_FONT, bg_color=INPUT_FILL, bold=True, align="right",
                                         border=1, border_color=MUTED))
    w.write(r + 1, 3, "The models were trained with 125. Change it to see how the labels change; the saved "
                      "predictions stay the same.", st(font_color=INK2, indent=1))
    wb.define_name("RUL_cap", f"=README!{cell(r + 1, 2, absolute=True)}")

    r = r + 3
    section_row(r, "Colour key")
    w.write(r + 1, 1, "s1 (grey text)", st(font_color=MUTED))
    w.write(r + 1, 2, "Raw column that the model does not use")
    w.write(r + 2, 1, "rul (blue fill)", st(bg_color=CALC_FILL))
    w.write(r + 2, 2, "Calculated in this workbook by a formula: click a cell to see it")
    w.write(r + 3, 1, "125 (blue on yellow)", st(font_color=INPUT_FONT, bg_color=INPUT_FILL, bold=True))
    w.write(r + 3, 2, "Input you can change")

    r = r + 5
    section_row(r, "Source")
    w.write(r + 1, 1, "Data", label)
    w.write(r + 1, 2, 'NASA Prognostics Center of Excellence (PCoE) data set repository: "Turbofan Engine '
                      'Degradation Simulation" (C-MAPSS).')
    for k, url in enumerate(NASA_URLS):
        w.write_url(r + 2 + k, 2, url, link, url)
    para(r + 2 + len(NASA_URLS), "Citation", CITATION)
    para(r + 3 + len(NASA_URLS), "In the repository", "The same data, compressed, is in data/*.txt.gz; "
         "src/pdm/data.py loads it. This workbook is generated by make_excel.py from that data and from "
         "results/test_predictions.csv.gz.")

    for name in ("README", "Datasets", "Columns", "Flight regimes"):
        ws[name].set_landscape()
        ws[name].fit_to_pages(1, 0)
    ws["README"].activate()
    wb.close()


def main() -> None:
    train, _ = load_all()
    preds = pd.read_csv(RESULTS / "test_predictions.csv.gz")
    selected = json.loads((RESULTS / "metrics.json").read_text())["selected_models"]
    build(OUT, train, last_cycles(preds), selected)
    print(f"saved {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
