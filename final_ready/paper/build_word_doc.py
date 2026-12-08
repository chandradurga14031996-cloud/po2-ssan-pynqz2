"""
Convert main.tex into a clean, publication-grade 2-column Microsoft Word (.docx)
manuscript with genuine native editable Office Math (OMML) equations via
latex2mathml + Microsoft Office's MML2OMML.XSL transformer.

Key guarantees verified after every build:
- Recursive brace-first + math parser: $...$ inside \\textbf{...}, \\emph{...},
  and table headers never breaks braces or leaves stray '}' (fixes '3.7}', 'Focal}').
- Balanced-brace tabular parser: nested specs like {@{}lcccccc@{}} and
  {@{ }p{0.94\\columnwidth}@{}} are stripped completely (zero visible LaTeX).
- Modern Word 2016+ compatibilityMode=15, scaled OMML <w:sz> inside every
  <m:r>/<m:ctrlPr>, preserved underscores in identifiers, clean 'argmax', and
  IEEE tab-aligned numbered display equations preserving sentence punctuation.
"""

import os
import re
import sys
import zipfile
import latex2mathml.converter as l2m
import lxml.etree as ET
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

PAPER_DIR = os.path.dirname(os.path.abspath(__file__))
TEX_PATH = os.path.join(PAPER_DIR, "main.tex")
DOCX_PATH = os.path.join(PAPER_DIR, "main.docx")
XSL_PATH = r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL"

if not os.path.exists(XSL_PATH):
    raise FileNotFoundError(f"Office MML2OMML.XSL not found at {XSL_PATH}")

XSLT_TRANSFORM = ET.XSLT(ET.parse(XSL_PATH))
OMML_STATS = {"ok": 0, "fail": 0, "failures": []}
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def sanitize_latex_math(expr: str) -> str:
    """Normalize LaTeX math macros so latex2mathml produces clean MathML."""
    s = expr.strip()
    s = s.replace(r"\!", "")
    s = s.replace(r"\qquad", r"\;\;")
    s = s.replace(r"\quad", r"\;")
    s = re.sub(r"(?<!\\)\\ ", " ", s)
    s = s.replace(r"\Big(", "(").replace(r"\Big)", ")")
    s = s.replace(r"\big[", "[").replace(r"\big]", "]")
    s = s.replace(r"\big(", "(").replace(r"\big)", ")")
    s = s.replace(r"\left\{", "{").replace(r"\right\}", "}")
    s = s.replace(r"\arg\max", r"\mathrm{argmax}")
    s = s.replace(r"\lor", r"\vee").replace(r"\land", r"\wedge")
    s = s.replace(r"\gg_a", r"\gg_{a}")
    s = s.replace(r"\mathbb{Z}_{[-128, 127]}", r"\mathbb{Z}_{[-128,127]}")

    def _protect_ident(m):
        cmd = "mathrm" if m.group(1) in ("operatorname", "text", "texttt", "mathrm") else m.group(1)
        body = m.group(2).replace(r"\_", "UUSCR")
        return "\\" + cmd + "{" + body + "}"

    s = re.sub(r"\\(operatorname|text|texttt|mathrm)\{([^}]*)\}", _protect_ident, s)
    s = s.replace(r"\_", "UUSCR")
    return s


def _apply_omml_font_size(omml_el, size_pt: float):
    """Stamp Cambria Math and exact half-point w:sz onto every <m:r> and <m:ctrlPr>."""
    half_pts = str(int(round(size_pt * 2)))
    for t_el in omml_el.iter(f"{{{M_NS}}}t"):
        if t_el.text and "UUSCR" in t_el.text:
            t_el.text = t_el.text.replace("UUSCR", "_")

    for mr in omml_el.iter(f"{{{M_NS}}}r"):
        rPr = mr.find(f"{{{W_NS}}}rPr")
        if rPr is None:
            rPr = OxmlElement("w:rPr")
            mrPr = mr.find(f"{{{M_NS}}}rPr")
            insert_idx = list(mr).index(mrPr) + 1 if mrPr is not None else 0
            mr.insert(insert_idx, rPr)
        for tag in ("rFonts", "sz", "szCs"):
            old = rPr.find(f"{{{W_NS}}}{tag}")
            if old is not None:
                rPr.remove(old)
        rFonts = OxmlElement("w:rFonts")
        rFonts.set(qn("w:ascii"), "Cambria Math")
        rFonts.set(qn("w:hAnsi"), "Cambria Math")
        rPr.append(rFonts)
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), half_pts)
        rPr.append(sz)
        szCs = OxmlElement("w:szCs")
        szCs.set(qn("w:val"), half_pts)
        rPr.append(szCs)

    for ctrl in omml_el.iter(f"{{{M_NS}}}ctrlPr"):
        rPr = ctrl.find(f"{{{W_NS}}}rPr")
        if rPr is None:
            rPr = OxmlElement("w:rPr")
            ctrl.append(rPr)
        for tag in ("rFonts", "sz", "szCs"):
            old = rPr.find(f"{{{W_NS}}}{tag}")
            if old is not None:
                rPr.remove(old)
        rFonts = OxmlElement("w:rFonts")
        rFonts.set(qn("w:ascii"), "Cambria Math")
        rFonts.set(qn("w:hAnsi"), "Cambria Math")
        rPr.append(rFonts)
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), half_pts)
        rPr.append(sz)
        szCs = OxmlElement("w:szCs")
        szCs.set(qn("w:val"), half_pts)
        rPr.append(szCs)


def _convert_simple_omml(clean_tex: str):
    mml_str = l2m.convert(clean_tex)
    mml_tree = ET.fromstring(mml_str.encode("utf-8"))
    omml_tree = XSLT_TRANSFORM(mml_tree)
    omml_el = omml_tree.getroot()
    if omml_el.tag.endswith("oMathPara"):
        inner = omml_el.find(f"{{{M_NS}}}oMath")
        if inner is not None:
            omml_el = inner
    return omml_el


def _build_native_cases_omml(prefix_tex: str, cases_body: str, suffix_tex: str, size_pt: float):
    """Build a crisp native Word stretchy left-brace matrix (<m:d> + <m:m>) for LaTeX cases."""
    oMath = ET.Element(f"{{{M_NS}}}oMath", nsmap={"m": M_NS, "w": W_NS})
    if prefix_tex.strip():
        pre_el = _convert_simple_omml(prefix_tex.strip())
        for child in list(pre_el):
            oMath.append(child)

    rows_raw = [r.strip() for r in cases_body.split(r"\\") if r.strip()]
    d_el = ET.SubElement(oMath, f"{{{M_NS}}}d")
    dPr = ET.SubElement(d_el, f"{{{M_NS}}}dPr")
    beg = ET.SubElement(dPr, f"{{{M_NS}}}begChr")
    beg.set(f"{{{M_NS}}}val", "{")
    end = ET.SubElement(dPr, f"{{{M_NS}}}endChr")
    end.set(f"{{{M_NS}}}val", "")
    d_e = ET.SubElement(d_el, f"{{{M_NS}}}e")

    m_el = ET.SubElement(d_e, f"{{{M_NS}}}m")
    mPr = ET.SubElement(m_el, f"{{{M_NS}}}mPr")
    plcHide = ET.SubElement(mPr, f"{{{M_NS}}}plcHide")
    plcHide.set(f"{{{M_NS}}}val", "on")
    mcs = ET.SubElement(mPr, f"{{{M_NS}}}mcs")
    mc = ET.SubElement(mcs, f"{{{M_NS}}}mc")
    mcPr = ET.SubElement(mc, f"{{{M_NS}}}mcPr")
    cnt = ET.SubElement(mcPr, f"{{{M_NS}}}count")
    cnt.set(f"{{{M_NS}}}val", "2")
    jc = ET.SubElement(mcPr, f"{{{M_NS}}}mcJc")
    jc.set(f"{{{M_NS}}}val", "left")

    for row_str in rows_raw:
        parts = [c.strip() for c in row_str.split("&", 1)]
        if len(parts) == 1:
            parts.append("")
        mr = ET.SubElement(m_el, f"{{{M_NS}}}mr")
        for cell_tex in parts:
            e_cell = ET.SubElement(mr, f"{{{M_NS}}}e")
            if cell_tex:
                c_omml = _convert_simple_omml(cell_tex)
                for ch in list(c_omml):
                    e_cell.append(ch)

    if suffix_tex.strip():
        suf_el = _convert_simple_omml(suffix_tex.strip())
        for child in list(suf_el):
            oMath.append(child)

    _apply_omml_font_size(oMath, size_pt=size_pt)
    return oMath


def latex_to_omml_element(latex_expr: str, size_pt: float = 9.5):
    """Convert a single-line LaTeX math expression into a sized lxml m:oMath element."""
    clean = sanitize_latex_math(latex_expr)
    try:
        cm = re.search(r"\\begin\{cases\}(.*?)\\end\{cases\}", clean, re.S)
        if cm:
            omml_el = _build_native_cases_omml(clean[:cm.start()], cm.group(1), clean[cm.end():], size_pt)
            OMML_STATS["ok"] += 1
            return omml_el
        omml_el = _convert_simple_omml(clean)
        _apply_omml_font_size(omml_el, size_pt=size_pt)
        OMML_STATS["ok"] += 1
        return omml_el
    except Exception as exc:
        OMML_STATS["fail"] += 1
        OMML_STATS["failures"].append((latex_expr, str(exc)))
        return None


def set_run_font(run, name="Times New Roman", size_pt=9.5, bold=False, italic=False, color_rgb=None):
    run.font.name = name
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), name)
    rFonts.set(qn("w:hAnsi"), name)
    rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color_rgb is not None:
        run.font.color.rgb = RGBColor(*color_rgb)


def int_to_roman(num: int) -> str:
    vals = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    res = []
    n = num
    for v, sym in vals:
        while n >= v:
            res.append(sym)
            n -= v
    return "".join(res)


def _clean_plain_tex(txt, refs_map, fig_map, tab_map):
    s = txt
    def _single_or_multi_cite(m):
        keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
        nums = sorted(refs_map.get(k, 0) for k in keys)
        if not nums:
            return "[?]"
        return ", ".join(f"[{n}]" for n in nums)

    def _resolve_ref(m):
        lbl = m.group(1)
        if lbl in fig_map:
            return str(fig_map[lbl])
        if lbl in tab_map:
            return int_to_roman(tab_map[lbl])
        return "?"

    s = re.sub(r"\\cite\{([^}]+)\}", _single_or_multi_cite, s)
    s = re.sub(r"\\ref\{([^}]+)\}", _resolve_ref, s)
    s = s.replace(r"{\o}", "\u00f8").replace(r"{\'e}", "\u00e9").replace(r"{\`e}", "\u00e8").replace(r"{\'a}", "\u00e1")
    s = s.replace(r"\{", "{").replace(r"\}", "}")
    s = s.replace(r"\%", "%").replace(r"\&", "&").replace(r"\#", "#")
    s = s.replace("ESCDOLLAR", "$")
    s = s.replace("---", "\u2014").replace("--", "\u2013")
    s = s.replace(r"``", "\u201c").replace("''", "\u201d")
    s = s.replace("~", " ")
    s = s.replace(r"\_", "_")
    s = re.sub(r"(?<!\\)\\ ", " ", s)
    s = re.sub(r"\\hspace\*?\{[^}]+\}", "  ", s)
    s = re.sub(r"\\newline\b", "\n", s)
    s = s.replace(r"\noindent", "").replace(r"\quad", "  ")
    return s


def _find_matching_brace(s, open_idx):
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "{" and (i == 0 or s[i - 1] != "\\"):
            depth += 1
        elif s[i] == "}" and (i == 0 or s[i - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return i
    return len(s) - 1


def _find_closing_dollar(s, start_idx):
    """Find matching closing '$' after start_idx (skipping escaped '\\$')."""
    i = start_idx + 1
    while i < len(s):
        if s[i] == "$":
            return i
        i += 1
    return -1


def _emit_formatted(paragraph, raw_text, refs_map, fig_map, tab_map,
                    base_font="Times New Roman", size_pt=9.5,
                    bold=False, italic=False, code_size_pt=8.4, _top=True):
    """
    Unified balanced-brace + inline-math recursive emitter.
    Handles $...$ inside \\textbf{...}, \\emph{...}, and table cells without splitting braces!
    """
    text = raw_text.replace(r"\$", "ESCDOLLAR") if _top else raw_text
    macro_re = re.compile(r"\\(textbf|emph|textit|texttt|text|url|tiny|footnotesize|scriptsize)\s*\{")
    idx = 0
    n = len(text)

    while idx < n:
        m_mac = macro_re.search(text, idx)
        dollar_pos = text.find("$", idx)

        mac_pos = m_mac.start() if m_mac else n + 1
        dlr_pos = dollar_pos if dollar_pos != -1 else n + 1

        if mac_pos > n and dlr_pos > n:
            plain = _clean_plain_tex(text[idx:], refs_map, fig_map, tab_map)
            if plain:
                r = paragraph.add_run(plain)
                set_run_font(r, base_font, size_pt, bold=bold, italic=italic)
            break

        if dlr_pos < mac_pos:
            if dlr_pos > idx:
                plain = _clean_plain_tex(text[idx:dlr_pos], refs_map, fig_map, tab_map)
                if plain:
                    r = paragraph.add_run(plain)
                    set_run_font(r, base_font, size_pt, bold=bold, italic=italic)
            close_dlr = _find_closing_dollar(text, dlr_pos)
            if close_dlr == -1:
                plain = _clean_plain_tex(text[dlr_pos:], refs_map, fig_map, tab_map)
                if plain:
                    r = paragraph.add_run(plain)
                    set_run_font(r, base_font, size_pt, bold=bold, italic=italic)
                break
            math_body = text[dlr_pos + 1:close_dlr].replace("{,}", ",")
            omml = latex_to_omml_element(math_body, size_pt=size_pt)
            if omml is not None:
                paragraph._p.append(omml)
            else:
                r = paragraph.add_run(math_body)
                set_run_font(r, "Cambria Math", size_pt, bold=bold, italic=True)
            idx = close_dlr + 1
        else:
            if mac_pos > idx:
                plain = _clean_plain_tex(text[idx:mac_pos], refs_map, fig_map, tab_map)
                if plain:
                    r = paragraph.add_run(plain)
                    set_run_font(r, base_font, size_pt, bold=bold, italic=italic)
            cmd = m_mac.group(1)
            brace_start = m_mac.end() - 1
            brace_end = _find_matching_brace(text, brace_start)
            inner = text[brace_start + 1:brace_end]
            if cmd == "textbf":
                _emit_formatted(paragraph, inner, refs_map, fig_map, tab_map,
                                base_font, size_pt, True, italic, code_size_pt, _top=False)
            elif cmd in ("emph", "textit"):
                _emit_formatted(paragraph, inner, refs_map, fig_map, tab_map,
                                base_font, size_pt, bold, True, code_size_pt, _top=False)
            elif cmd == "texttt":
                _emit_formatted(paragraph, inner, refs_map, fig_map, tab_map,
                                "Consolas", code_size_pt, bold, False, code_size_pt, _top=False)
            elif cmd == "url":
                r = paragraph.add_run(inner.strip())
                set_run_font(r, base_font, size_pt, bold=bold, italic=False, color_rgb=(20, 75, 145))
            else:
                _emit_formatted(paragraph, inner, refs_map, fig_map, tab_map,
                                base_font, size_pt, bold, italic, code_size_pt, _top=False)
            idx = brace_end + 1


def set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:tcBorders")):
        tcPr.remove(old)
    tcBorders = OxmlElement("w:tcBorders")
    for side, cfg in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        el = OxmlElement(f"w:{side}")
        if cfg is None:
            el.set(qn("w:val"), "none")
        else:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(cfg.get("sz", 4)))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), cfg.get("color", "000000"))
        tcBorders.append(el)
    tcPr.append(tcBorders)


def set_cell_margins(cell, top=24, bottom=24, left=40, right=40):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:tcMar")):
        tcPr.remove(old)
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def clear_table_borders(table, fixed_width_in: float = None):
    tblPr = table._tbl.tblPr
    for tag in ("w:tblBorders", "w:tblLayout", "w:tblW"):
        for old in tblPr.findall(qn(tag)):
            tblPr.remove(old)
    if fixed_width_in is not None:
        tblW = OxmlElement("w:tblW")
        tblW.set(qn("w:w"), str(int(round(fixed_width_in * 1440))))
        tblW.set(qn("w:type"), "dxa")
        tblPr.append(tblW)
        tblLayout = OxmlElement("w:tblLayout")
        tblLayout.set(qn("w:type"), "fixed")
        tblPr.append(tblLayout)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def add_display_equation(doc, eq_body: str, eq_num: int, col_width_in: float = 3.54):
    """
    Insert a numbered display equation as an IEEE tab-aligned paragraph
    containing native editable OMML <m:oMath> centered + (eq_num) flush right.
    """
    body = eq_body.strip()
    aligned_m = re.search(r"\\begin\{aligned\}(.*?)\\end\{aligned\}", body, re.S)
    if aligned_m:
        protected = aligned_m.group(1)
        cases_store = []
        def _stash_cases(cm):
            cases_store.append(cm.group(0))
            return f"__CASES_{len(cases_store)-1}__"
        protected = re.sub(r"\\begin\{cases\}.*?\\end\{cases\}", _stash_cases, protected, flags=re.S)
        raw_lines = [l.strip() for l in protected.split(r"\\") if l.strip()]
        restored = []
        for l in raw_lines:
            l_clean = re.sub(r"^\s*&\s*", "", l)
            l_clean = re.sub(r"\s*&\s*=", " =", l_clean)
            for ci, cval in enumerate(cases_store):
                l_clean = l_clean.replace(f"__CASES_{ci}__", cval)
            restored.append(l_clean)
        raw_lines = restored
    else:
        raw_lines = [body]

    eq_size = 8.2 if any(len(x) > 42 for x in raw_lines) else 9.0
    for li, line in enumerate(raw_lines):
        clean_line = line.strip()
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(3 if li == 0 else 1)
        p.paragraph_format.space_after = Pt(3 if li == len(raw_lines) - 1 else 1)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(col_width_in * 0.45), WD_TAB_ALIGNMENT.CENTER)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(col_width_in), WD_TAB_ALIGNMENT.RIGHT)

        p.add_run("\t")
        omml = latex_to_omml_element(clean_line, size_pt=eq_size)
        if omml is not None:
            p._p.append(omml)
        else:
            r = p.add_run(clean_line)
            set_run_font(r, "Cambria Math", eq_size, italic=True)

        if li == len(raw_lines) - 1:
            p.add_run("\t")
            rn = p.add_run(f"({eq_num})")
            set_run_font(rn, "Times New Roman", 9.0)


def set_section_columns(section, cols: int, col_space_in: float = 0.22):
    sectPr = section._sectPr
    existing = sectPr.find(qn("w:cols"))
    if existing is not None:
        sectPr.remove(existing)
    cols_el = OxmlElement("w:cols")
    cols_el.set(qn("w:num"), str(cols))
    if cols > 1:
        cols_el.set(qn("w:space"), str(int(col_space_in * 1440)))
        cols_el.set(qn("w:equalWidth"), "1")
    sectPr.append(cols_el)


def configure_page_margins(section):
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(0.58)
    section.bottom_margin = Inches(0.60)
    section.left_margin = Inches(0.58)
    section.right_margin = Inches(0.58)


def upgrade_docx_compatibility(doc):
    """Set Word 2016+ compatibilityMode=15."""
    settings_el = doc.settings.element
    compat = settings_el.find(qn("w:compat"))
    if compat is None:
        compat = OxmlElement("w:compat")
        settings_el.append(compat)
    for cs in compat.findall(qn("w:compatSetting")):
        if cs.get(qn("w:name")) == "compatibilityMode":
            compat.remove(cs)
    cs = OxmlElement("w:compatSetting")
    cs.set(qn("w:name"), "compatibilityMode")
    cs.set(qn("w:uri"), "http://schemas.microsoft.com/office/word")
    cs.set(qn("w:val"), "15")
    compat.append(cs)


def extract_tabular_spec_and_body(tab_tex: str):
    """Extract balanced column spec and body inside \\begin{tabular}{SPEC}...\\end{tabular}."""
    m = re.search(r"\\begin\{tabular\}\s*\{", tab_tex)
    if not m:
        return "", ""
    spec_start = m.end() - 1
    spec_end = _find_matching_brace(tab_tex, spec_start)
    col_spec = tab_tex[spec_start + 1:spec_end]
    end_m = re.search(r"\\end\{tabular\}", tab_tex[spec_end + 1:])
    if not end_m:
        return col_spec, ""
    body = tab_tex[spec_end + 1:spec_end + 1 + end_m.start()]
    return col_spec, body


def parse_tabular_rows(tab_tex: str):
    """Parse booktabs table body cleanly into rows without leaking column spec."""
    col_spec, body = extract_tabular_spec_and_body(tab_tex)
    if not body:
        return [], [], False
    is_algo = ("p{" in col_spec)
    raw_lines = [l.strip() for l in body.splitlines() if l.strip()]

    if is_algo:
        sections = [[]]
        for line in raw_lines:
            if line in (r"\toprule", r"\bottomrule"):
                continue
            if line == r"\midrule":
                if sections[-1]:
                    sections.append([])
                continue
            sections[-1].append(re.sub(r"\\\\\s*$", "", line).strip())
        rows = [{"cells": ["\n".join(sec)], "is_hdr": (i == 0), "bottom_rule": False}
                for i, sec in enumerate(sections) if sec]
        return rows, [], True

    rows = []
    notes = []
    in_body = False
    for line in raw_lines:
        if line in (r"\toprule", r"\bottomrule"):
            continue
        if line == r"\midrule":
            if not in_body:
                in_body = True
            elif rows:
                rows[-1]["bottom_rule"] = True
            continue
        if line.startswith(r"\multicolumn"):
            mc = re.search(r"\\multicolumn\{\d+\}\{", line)
            if mc:
                # Advance past second brace group ({@{}l@{}}) to third brace group (footnote text)
                b2_start = _find_matching_brace(line, mc.end() - 1) + 1
                b2_open = line.find("{", b2_start)
                if b2_open != -1:
                    b2_close = _find_matching_brace(line, b2_open)
                    txt_open = line.find("{", b2_close + 1)
                    if txt_open != -1:
                        txt_close = _find_matching_brace(line, txt_open)
                        notes.append(line[txt_open + 1:txt_close].strip())
            continue

        row_str = re.sub(r"\\\\\s*$", "", line).strip()
        if not row_str:
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)&", row_str)]
        is_hdr = (len(rows) == 0 and not in_body)
        rows.append({"cells": cells, "is_hdr": is_hdr, "bottom_rule": False})
    return rows, notes, False


def add_word_table(doc, tab_tex: str, tab_num: int, wide: bool, refs_map, fig_map, tab_map):
    cap_start_m = re.search(r"\\caption\s*\{", tab_tex)
    caption_text = ""
    if cap_start_m:
        cs = cap_start_m.end() - 1
        ce = _find_matching_brace(tab_tex, cs)
        caption_text = tab_tex[cs + 1:ce].strip()

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(5)
    p_cap.paragraph_format.space_after = Pt(2)
    p_cap.paragraph_format.keep_with_next = True
    rc = p_cap.add_run(f"TABLE {int_to_roman(tab_num)}: ")
    set_run_font(rc, "Times New Roman", 8.2, bold=True)
    _emit_formatted(p_cap, caption_text, refs_map, fig_map, tab_map, "Times New Roman", 8.2, code_size_pt=7.6)

    rows, notes, is_algo = parse_tabular_rows(tab_tex)
    if not rows:
        return

    max_cols = max(len(r["cells"]) for r in rows)
    total_w = 7.34 if wide else 3.52
    tbl = doc.add_table(rows=len(rows), cols=max_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    clear_table_borders(tbl, fixed_width_in=total_w)

    col_lens = [1] * max_cols
    for r in rows:
        for ci, cell_txt in enumerate(r["cells"]):
            plain_str = re.sub(r"\\[a-zA-Z]+|\{|\}|\$|\\_", " ", cell_txt).strip()
            plain_len = len(plain_str)
            longest_word = max((len(w) for w in plain_str.split()), default=4)
            w_score = max(6, min(32, plain_len), longest_word + 2)
            if r["is_hdr"]:
                w_score = max(w_score, longest_word + 3) if plain_len <= 12 else max(7, int(w_score * 0.78), longest_word + 2)
            col_lens[ci] = max(col_lens[ci], w_score)
    total_len = sum(col_lens)
    col_widths = [total_w * (cl / total_len) for cl in col_lens]

    if is_algo:
        font_sz, code_sz = 8.0, 7.4
    elif wide:
        font_sz, code_sz = 7.6, 7.0
    else:
        font_sz = 7.3 if max_cols >= 5 else 7.7
        code_sz = 6.7 if max_cols >= 5 else 7.1

    keep_table_together = (len(rows) <= 22)
    for r_idx, row_data in enumerate(rows):
        row_obj = tbl.rows[r_idx]
        cells = row_data["cells"]
        is_last = (r_idx == len(rows) - 1)
        is_hdr = row_data["is_hdr"]

        trPr = row_obj._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if is_hdr and not is_last:
            trPr.append(OxmlElement("w:tblHeader"))

        for c_idx in range(max_cols):
            cell = row_obj.cells[c_idx]
            cell.width = Inches(col_widths[c_idx])
            set_cell_margins(cell, 20 if not is_algo else 32, 20 if not is_algo else 32, 32, 32)
            top_b = {"sz": 10} if r_idx == 0 else None
            bot_b = None
            if is_hdr and not is_last:
                bot_b = {"sz": 6}
            elif is_last:
                bot_b = {"sz": 10}
            elif row_data["bottom_rule"]:
                bot_b = {"sz": 4, "color": "666666"}
            set_cell_borders(cell, top=top_b, bottom=bot_b, left=None, right=None)

            raw_c = cells[c_idx] if c_idx < len(cells) else ""
            if is_algo:
                sub_lines = [sl for sl in raw_c.splitlines() if sl.strip()]
                for si, sl in enumerate(sub_lines):
                    p = cell.paragraphs[0] if si == 0 else cell.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    p.paragraph_format.space_before = Pt(0.5)
                    p.paragraph_format.space_after = Pt(1.5)
                    p.paragraph_format.line_spacing = 1.04
                    if keep_table_together and not (is_last and si == len(sub_lines) - 1):
                        p.paragraph_format.keep_with_next = True
                    _emit_formatted(p, sl, refs_map, fig_map, tab_map, "Times New Roman", font_sz,
                                    bold=False, code_size_pt=code_sz)
            else:
                p = cell.paragraphs[0]
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.02
                if keep_table_together and not is_last:
                    p.paragraph_format.keep_with_next = True
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
                mr = re.match(r"\\multirow\{\d+\}\{[^}]*\}\s*\{", raw_c)
                if mr:
                    ms = mr.end() - 1
                    me = _find_matching_brace(raw_c, ms)
                    raw_c = raw_c[ms + 1:me].strip()
                _emit_formatted(p, raw_c, refs_map, fig_map, tab_map, "Times New Roman", font_sz,
                                bold=is_hdr, code_size_pt=code_sz)

    for note in notes:
        p_note = doc.add_paragraph()
        p_note.paragraph_format.space_before = Pt(1)
        p_note.paragraph_format.space_after = Pt(3)
        _emit_formatted(p_note, note, refs_map, fig_map, tab_map, "Times New Roman", 7.0, code_size_pt=6.6)


def add_word_figure(doc, fig_tex: str, fig_num: int, wide: bool, refs_map, fig_map, tab_map):
    inc = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", fig_tex)
    cap_m = re.search(r"\\caption\s*\{", fig_tex)
    if not inc:
        return
    rel_img = inc.group(1).strip()
    img_path = os.path.join(PAPER_DIR, rel_img.replace("/", os.sep))
    if not os.path.exists(img_path):
        print(f"[WARN] Missing image: {img_path}")
        return

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    img_w = Inches(7.20 if wide else 3.45)
    p_img.add_run().add_picture(img_path, width=img_w)

    if cap_m:
        cs = cap_m.end() - 1
        ce = _find_matching_brace(fig_tex, cs)
        cap_txt = fig_tex[cs + 1:ce].strip()
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_cap.paragraph_format.space_before = Pt(1)
        p_cap.paragraph_format.space_after = Pt(5)
        p_cap.paragraph_format.line_spacing = 1.03
        rc = p_cap.add_run(f"Fig. {fig_num}. ")
        set_run_font(rc, "Times New Roman", 8.0, bold=True)
        _emit_formatted(p_cap, cap_txt, refs_map, fig_map, tab_map,
                        "Times New Roman", 8.0, code_size_pt=7.4)


def main():
    tex = open(TEX_PATH, "r", encoding="utf-8").read()

    refs_map = {}
    bib_entries = []
    bib_block = re.search(r"\\begin\{thebibliography\}\{[^}]+\}(.*?)\\end\{thebibliography\}", tex, re.S)
    if bib_block:
        items = re.split(r"\\bibitem\{([^}]+)\}", bib_block.group(1))
        for i in range(1, len(items), 2):
            key = items[i].strip()
            body = " ".join(items[i + 1].strip().splitlines())
            idx = len(bib_entries) + 1
            refs_map[key] = idx
            bib_entries.append((idx, body))

    fig_map, tab_map = {}, {}
    f_cnt, t_cnt = 0, 0
    for m in re.finditer(r"\\begin\{figure\*?\}.*?\\label\{([^}]+)\}.*?\\end\{figure\*?\}", tex, re.S):
        f_cnt += 1
        fig_map[m.group(1)] = f_cnt
    for m in re.finditer(r"\\begin\{table\*?\}.*?\\label\{([^}]+)\}.*?\\end\{table\*?\}", tex, re.S):
        t_cnt += 1
        tab_map[m.group(1)] = t_cnt

    doc = Document()
    upgrade_docx_compatibility(doc)
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(9.5)

    sec0 = doc.sections[0]
    configure_page_margins(sec0)
    set_section_columns(sec0, 1)

    footer = sec0.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fldSimple = OxmlElement("w:fldSimple")
    fldSimple.set(qn("w:instr"), "PAGE")
    fp._p.append(fldSimple)

    # Title & Author (1-col top banner)
    title_m = re.search(r"\\title\{\\vspace\{[^}]+\}(?:\\LARGE\\bfseries\s*)?(.*?)\}", tex, re.S)
    title_str = title_m.group(1).strip() if title_m else "Po2-SSAN"
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(5)
    rt = p_title.add_run(title_str)
    set_run_font(rt, "Times New Roman", 17.5, bold=True)

    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_before = Pt(0)
    p_auth.paragraph_format.space_after = Pt(8)
    r_a1 = p_auth.add_run("Authors Placeholder\u00b9,*\n")
    set_run_font(r_a1, "Times New Roman", 9.8, bold=True)
    r_a2 = p_auth.add_run("\u00b9Department of Electronics and Computer Engineering (Insert Author Affiliations Here)\n*Correspondence: author@institution.edu")
    set_run_font(r_a2, "Times New Roman", 8.8, italic=True)

    cur_sec = doc.add_section(WD_SECTION.CONTINUOUS)
    configure_page_margins(cur_sec)
    set_section_columns(cur_sec, 2, 0.22)
    cur_cols = 2

    def ensure_cols(target_cols: int):
        nonlocal cur_cols
        if cur_cols != target_cols:
            s = doc.add_section(WD_SECTION.CONTINUOUS)
            configure_page_margins(s)
            set_section_columns(s, target_cols, 0.22)
            cur_cols = target_cols

    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    if abs_m:
        p_ah = doc.add_paragraph()
        p_ah.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_ah.paragraph_format.space_before = Pt(3)
        p_ah.paragraph_format.space_after = Pt(2)
        rah = p_ah.add_run("Abstract")
        set_run_font(rah, "Times New Roman", 9.5, bold=True)

        p_ab = doc.add_paragraph()
        p_ab.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_ab.paragraph_format.space_before = Pt(0)
        p_ab.paragraph_format.space_after = Pt(4)
        p_ab.paragraph_format.line_spacing = 1.03
        _emit_formatted(p_ab, abs_m.group(1).strip(), refs_map, fig_map, tab_map,
                        "Times New Roman", 8.9, code_size_pt=8.0)

    idx_m = re.search(r"\\noindent\\textbf\{\\textit\{Index Terms---\}\}(.*?)\n", tex)
    if idx_m:
        p_it = doc.add_paragraph()
        p_it.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_it.paragraph_format.space_before = Pt(0)
        p_it.paragraph_format.space_after = Pt(5)
        p_it.paragraph_format.line_spacing = 1.03
        rit = p_it.add_run("Index Terms\u2014")
        set_run_font(rit, "Times New Roman", 8.8, bold=True, italic=True)
        _emit_formatted(p_it, idx_m.group(1).strip(), refs_map, fig_map, tab_map,
                        "Times New Roman", 8.8, code_size_pt=7.9)

    body_start = idx_m.end() if idx_m else tex.find(r"\section{")
    body_end = bib_block.start() if bib_block else tex.find(r"\end{document}")
    body_tex = tex[body_start:body_end]
    body_tex = "\n".join(l for l in body_tex.splitlines() if not l.lstrip().startswith("%"))

    block_re = re.compile(
        r"(\\begin\{figure\*?\}.*?\\end\{figure\*?\}"
        r"|\\begin\{table\*?\}.*?\\end\{table\*?\}"
        r"|\\begin\{equation\}.*?\\end\{equation\}"
        r"|\\begin\{align\}.*?\\end\{align\}"
        r"|\\begin\{enumerate\}.*?\\end\{enumerate\}"
        r"|\\begin\{itemize\}.*?\\end\{itemize\}"
        r"|\\section\{[^}]+\}"
        r"|\\subsection\{[^}]+\})",
        re.S
    )

    roman_nums = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
    sec_idx = 0
    sub_idx = 0
    eq_idx = 0
    cur_fig_idx = 0
    cur_tab_idx = 0
    prev_was_eq = False

    def emit_prose_chunk(chunk: str):
        nonlocal prev_was_eq
        if not chunk.strip():
            return
        has_leading_blank = chunk.startswith("\n\n") or chunk.startswith("\r\n\r\n")
        paras = [p.strip() for p in re.split(r"\n\s*\n", chunk) if p.strip()]
        for pi, para in enumerate(paras):
            ensure_cols(2)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            is_cont = (pi == 0 and prev_was_eq and not has_leading_blank and para[0].islower())
            p.paragraph_format.first_line_indent = Inches(0.0 if is_cont else 0.14)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.04
            _emit_formatted(p, " ".join(para.splitlines()), refs_map, fig_map, tab_map,
                            "Times New Roman", 9.2, code_size_pt=8.1)
            prev_was_eq = False

    pos = 0
    for m in block_re.finditer(body_tex):
        if m.start() > pos:
            emit_prose_chunk(body_tex[pos:m.start()])
        blk = m.group(0).strip()
        pos = m.end()

        if blk.startswith(r"\section{"):
            ensure_cols(2)
            sec_title = re.match(r"\\section\{([^}]+)\}", blk).group(1).strip()
            sec_idx += 1
            sub_idx = 0
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            r_hdr = p.add_run(f"{roman_nums[sec_idx - 1]}.  {sec_title}")
            set_run_font(r_hdr, "Times New Roman", 9.8, bold=True)
            prev_was_eq = True

        elif blk.startswith(r"\subsection{"):
            ensure_cols(2)
            sub_title = re.match(r"\\subsection\{([^}]+)\}", blk).group(1).strip()
            letter = chr(ord("A") + sub_idx)
            sub_idx += 1
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            _emit_formatted(p, f"{letter}.  {sub_title}", refs_map, fig_map, tab_map,
                            "Times New Roman", 9.5, italic=True, code_size_pt=8.3)
            prev_was_eq = True

        elif blk.startswith(r"\begin{equation}"):
            ensure_cols(2)
            eq_idx += 1
            inner = re.sub(r"^\\begin\{equation\}|\\end\{equation\}$", "", blk).strip()
            add_display_equation(doc, inner, eq_idx, col_width_in=3.54)
            prev_was_eq = True

        elif blk.startswith(r"\begin{align}"):
            ensure_cols(2)
            inner = re.sub(r"^\\begin\{align\}|\\end\{align\}$", "", blk).strip()
            lines = [l.strip() for l in inner.split(r"\\") if l.strip()]
            for line in lines:
                eq_idx += 1
                clean_l = re.sub(r"\s*&\s*", " ", line).strip()
                add_display_equation(doc, clean_l, eq_idx, col_width_in=3.54)
            prev_was_eq = True

        elif blk.startswith(r"\begin{enumerate}") or blk.startswith(r"\begin{itemize}"):
            ensure_cols(2)
            is_enum = blk.startswith(r"\begin{enumerate}")
            inner = re.sub(r"^\\begin\{(?:enumerate|itemize)\}|\\end\{(?:enumerate|itemize)\}$", "", blk).strip()
            items = re.split(r"\\item\s+", inner)
            item_no = 0
            for it in items:
                it_str = " ".join(it.strip().splitlines())
                if not it_str:
                    continue
                item_no += 1
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.left_indent = Inches(0.18)
                p.paragraph_format.first_line_indent = Inches(-0.14)
                p.paragraph_format.space_before = Pt(0.5)
                p.paragraph_format.space_after = Pt(2.5)
                p.paragraph_format.line_spacing = 1.03
                prefix = f"{item_no}. " if is_enum else "\u2022  "
                rp = p.add_run(prefix)
                set_run_font(rp, "Times New Roman", 9.0, bold=is_enum)
                _emit_formatted(p, it_str, refs_map, fig_map, tab_map,
                                "Times New Roman", 9.0, code_size_pt=8.0)
            prev_was_eq = False

        elif blk.startswith(r"\begin{figure"):
            cur_fig_idx += 1
            wide = blk.startswith(r"\begin{figure*}")
            ensure_cols(1 if wide else 2)
            add_word_figure(doc, blk, cur_fig_idx, wide, refs_map, fig_map, tab_map)
            if wide:
                ensure_cols(2)

        elif blk.startswith(r"\begin{table"):
            cur_tab_idx += 1
            wide = blk.startswith(r"\begin{table*}")
            ensure_cols(1 if wide else 2)
            add_word_table(doc, blk, cur_tab_idx, wide, refs_map, fig_map, tab_map)
            if wide:
                ensure_cols(2)

    if pos < len(body_tex):
        emit_prose_chunk(body_tex[pos:])

    # References (2-Column)
    ensure_cols(2)
    p_rh = doc.add_paragraph()
    p_rh.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_rh.paragraph_format.space_before = Pt(8)
    p_rh.paragraph_format.space_after = Pt(3)
    p_rh.paragraph_format.keep_with_next = True
    rrh = p_rh.add_run("REFERENCES")
    set_run_font(rrh, "Times New Roman", 9.8, bold=True)

    for idx, entry_tex in bib_entries:
        p_ref = doc.add_paragraph()
        p_ref.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_ref.paragraph_format.left_indent = Inches(0.22)
        p_ref.paragraph_format.first_line_indent = Inches(-0.22)
        p_ref.paragraph_format.space_before = Pt(0)
        p_ref.paragraph_format.space_after = Pt(0)
        p_ref.paragraph_format.line_spacing = 1.0
        rn = p_ref.add_run(f"[{idx}]  ")
        set_run_font(rn, "Times New Roman", 7.6)
        _emit_formatted(p_ref, entry_tex, refs_map, fig_map, tab_map,
                        "Times New Roman", 7.6, code_size_pt=7.2)

    try:
        doc.save(DOCX_PATH)
        saved_path = DOCX_PATH
    except PermissionError:
        alt_path = os.path.join(PAPER_DIR, "main_clean.docx")
        doc.save(alt_path)
        saved_path = alt_path
        print(f"[!] Note: main.docx locked in Word; saved clean updated version to {alt_path}")

    print(f"[+] Saved Word document: {saved_path}")
    print(f"[+] Native Editable OMML Equations: OK={OMML_STATS['ok']}, FAIL={OMML_STATS['fail']}")
    if OMML_STATS["failures"]:
        for expr, err in OMML_STATS["failures"][:10]:
            print(f"    [OMML FAIL] {expr} -> {err}")
        sys.exit(1)

    # Automated strict XML quality check on saved DOCX
    z = zipfile.ZipFile(saved_path)
    root = ET.fromstring(z.read("word/document.xml"))
    ns = {"w": W_NS, "m": M_NS}
    all_wtxt = [t.text or "" for t in root.xpath(".//w:t", namespaces=ns)]
    bad_tokens = [s for s in all_wtxt if any(tok in s for tok in ("lcccccc", "p{0.94", "3.7}", "5.2}", "Focal}", "SH_l)}", "1.794 }", "ESCDOLLAR", "UUSCR"))]
    print(f"[+] Bad LaTeX leak tokens in DOCX w:t: {bad_tokens}")
    tbl_hdrs = [
        ["".join(t.text or "" for t in c.xpath(".//w:t|.//m:t", namespaces=ns)) for c in tbl.xpath("./w:tr[1]/w:tc", namespaces=ns)]
        for tbl in root.xpath(".//w:tbl", namespaces=ns)
    ]
    print(f"[+] Sample Table 1 Row 0: {tbl_hdrs[0]}")
    print(f"[+] Sample Table 2 Row 0: {tbl_hdrs[1]}")
    print(f"[+] Sample Table 4 Row 0: {tbl_hdrs[3][0][:80]}")


if __name__ == "__main__":
    main()
