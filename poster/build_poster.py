# -*- coding: utf-8 -*-
"""Fill the InGARSS 2026 A0 poster template.

Run from the project folder:  python code/build_poster.py
Inputs : template/InGARSS2026_Poster_Template_2.pptx, figures/, code/content.py
Output : poster/InGARSS2026_Poster_ID248.pptx

All positions are in points (1 pt = 12700 EMU). Text heights are measured with
the real Times New Roman metrics so blocks can be stacked without overlap.
"""
import copy, json, os, re, sys
from lxml import etree
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.oxml.ns import qn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "poster"))
import content as C

TEMPLATE = os.path.join(ROOT, "poster", "template", "InGARSS2026_Poster_Template_2.pptx")
OUT_DIR = os.path.join(ROOT, "poster")
OUT = os.path.join(OUT_DIR, "InGARSS2026_Poster_ID248.pptx")
FIG = os.path.join(ROOT, "figures")

A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
NSDECL = f'xmlns:a="{A_NS}"'

# ---------------------------------------------------------------- sizes (pt)
# Template font sizes (the template is a scaled-up design; these are its real values)
SZ = dict(title=54.36, authors=43.48, affil=36.24, h1=39.86, h2=36.24, body=30.80,
          caption=28.99, table=27.17, small=25.37, tiny=23.78)
LINE = 1.19          # line height of Times New Roman in PowerPoint (measured), in em
FONT = "Times New Roman"
INK = "000000"
TEAL = "0E8FAE"      # ConvLSTM colour (same as paper Fig. 4)
GREY = "A5ADBA"      # baseline colour (same as paper Fig. 4)

MEASURED = {}
_mp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "measured_heights.json")
if os.path.exists(_mp) and "--estimate" not in sys.argv:
    MEASURED = json.load(open(_mp, encoding="utf-8-sig"))

def E(v):
    return Emu(int(round(v * 12700)))

# ---------------------------------------------------------------- text metrics
_fonts = {}
def _font(b, i):
    key = (b, i)
    if key not in _fonts:
        fn = {(0, 0): "times.ttf", (1, 0): "timesbd.ttf", (0, 1): "timesi.ttf", (1, 1): "timesbi.ttf"}[key]
        _fonts[key] = ImageFont.truetype(os.path.join(r"C:\Windows\Fonts", fn), 1000)
    return _fonts[key]

def tw(s, size, b=False, i=False):
    return _font(int(b), int(i)).getlength(s) * size / 1000.0

def norm_runs(runs):
    out = []
    for r in runs:
        if isinstance(r, str):
            out.append((r, ""))
        else:
            out.append((r[0], r[1]))
    return out

def count_lines(runs, size, width):
    """Greedy word wrap like PowerPoint. Returns number of lines."""
    words, cur_w = [], 0.0          # words: (word_width, trailing_space_width)
    for text, fl in norm_runs(runs):
        b, i = "b" in fl, "i" in fl
        s = size * (0.67 if "sup" in fl else 1.0)
        for chunk in re.split(r"( )", text):
            if chunk == " ":
                words.append((cur_w, tw(" ", s, b, i))); cur_w = 0.0
            elif chunk:
                cur_w += tw(chunk, s, b, i)
    words.append((cur_w, 0.0))
    lines, cur = 1, 0.0
    for w, sp in words:
        if cur > 0 and cur + w > width:
            lines += 1; cur = 0.0
        cur += w + sp
    return lines

# ---------------------------------------------------------------- paragraph styles
STY = {
    "h1":         dict(size=SZ["h1"], b=True, algn="l", before=0),
    "h2":         dict(size=SZ["h2"], b=False, algn="l", before=0),
    "body":       dict(size=SZ["body"], algn="just", before=10),
    "body_tight": dict(size=SZ["body"], algn="l", before=8),
    "bullet":     dict(size=SZ["body"], algn="just", before=8, marL=32, bu="char"),
    "number":     dict(size=SZ["body"], algn="just", before=6, marL=44, bu="num"),
    "caption":    dict(size=SZ["caption"], algn="ctr", before=0),
    "ref":        dict(size=SZ["small"], algn="l", before=2, marL=0),
    "small":      dict(size=SZ["small"], algn="just", before=0),
}

def rpr(size, b=False, i=False, sup=False, color=None):
    a = f'lang="en-US" sz="{int(round(size * 100))}" b="{int(b)}" i="{int(i)}" dirty="0"'
    if sup:
        a += ' baseline="30000"'
    fill = (f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>' if color
            else '<a:solidFill><a:schemeClr val="dk1"/></a:solidFill>')
    f = (f'<a:latin typeface="{FONT}"/><a:ea typeface="{FONT}"/>'
         f'<a:cs typeface="{FONT}"/><a:sym typeface="{FONT}"/>')
    return f"<a:rPr {a}>{fill}{f}</a:rPr>"

def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def para_xml(style, runs, color=None, base_bold=False):
    st = STY[style] if isinstance(style, str) else style
    size = st["size"]
    marL = st.get("marL", 0)
    ppr_attrs = f'marL="{int(marL * 12700)}" indent="{int(-marL * 12700)}" algn="{st["algn"]}" rtl="0"'
    bu = '<a:buNone/>'
    if st.get("bu") == "char":
        bu = '<a:buClr><a:schemeClr val="dk1"/></a:buClr><a:buSzPct val="100000"/><a:buFont typeface="Arial"/><a:buChar char="&#8226;"/>'
    elif st.get("bu") == "num":
        bu = f'<a:buClr><a:schemeClr val="dk1"/></a:buClr><a:buSzPct val="100000"/><a:buFont typeface="{FONT}"/><a:buAutoNum type="arabicPeriod"/>'
    ppr = (f'<a:pPr {ppr_attrs}><a:lnSpc><a:spcPct val="100000"/></a:lnSpc>'
           f'<a:spcBef><a:spcPts val="{int(st.get("before", 0) * 100)}"/></a:spcBef>'
           f'<a:spcAft><a:spcPts val="0"/></a:spcAft>{bu}</a:pPr>')
    rs = ""
    for text, fl in norm_runs(runs):
        b = ("b" in fl) or st.get("b", False) or base_bold
        rs += f'<a:r>{rpr(size * (1.0), b, "i" in fl, "sup" in fl, color)}<a:t xml:space="preserve">{esc(text)}</a:t></a:r>'
    end = f'<a:endParaRPr lang="en-US" sz="{int(round(size * 100))}" dirty="0"/>'
    return f'<a:p {NSDECL}>{ppr}{rs}{end}</a:p>'

def para_height(style, runs, width):
    st = STY[style] if isinstance(style, str) else style
    size = st["size"]
    usable = width - st.get("marL", 0)
    n = count_lines([(t, f + ("b" if st.get("b") else "")) for t, f in norm_runs(runs)], size, usable * 0.985)
    return st.get("before", 0) + n * size * LINE, n

# ---------------------------------------------------------------- blocks
class Block:
    h = 0.0
    def measure(self, w):
        return self.h
    def draw(self, slide, x, y, w):
        raise NotImplementedError

class Text(Block):
    def __init__(self, paras, name, first_before_zero=True, color=None, anchor="t"):
        self.paras = paras; self.name = name; self.fbz = first_before_zero
        self.color = color; self.anchor = anchor
    def _styles(self):
        out = []
        for k, (style, runs) in enumerate(self.paras):
            st = dict(STY[style])
            if k == 0 and self.fbz:
                st["before"] = 0
            out.append((st, runs))
        return out
    def text_len(self):
        return sum(len(t) for _, runs in self.paras for t, _ in norm_runs(runs)) + len(self.paras) - 1
    def measure(self, w):
        mh = MEASURED.get(self.name)
        if mh and int(mh["len"]) == self.text_len() and abs(mh.get("w", w) - w) < 1:
            self.h = float(mh["h"]) + 5          # PowerPoint's own text height + insets
        else:
            self.h = sum(para_height(st, runs, w)[0] for st, runs in self._styles()) + 4
        return self.h
    def draw(self, slide, x, y, w):
        h = self.measure(w)
        tb = slide.shapes.add_textbox(E(x), E(y), E(w), E(h))
        tb.name = self.name
        tf = tb.text_frame
        body = tf._txBody
        bp = body.find(qn("a:bodyPr"))
        for k, v in dict(lIns="0", rIns="0", tIns="25400", bIns="25400", wrap="square",
                         anchor=self.anchor, rtlCol="0").items():
            bp.set(k, v)
        for c in list(bp):
            bp.remove(c)
        etree.SubElement(bp, qn("a:noAutofit"))
        for p in body.findall(qn("a:p")):
            body.remove(p)
        for st, runs in self._styles():
            body.append(etree.fromstring(para_xml(st, runs, self.color)))
        return tb

class Picture(Block):
    def __init__(self, path, name, width=None, height=None):
        self.path = path; self.name = name; self.fw = width; self.fh = height
        with Image.open(path) as im:
            self.ar = im.height / im.width
    def size(self, w):
        if self.fh is not None:
            return self.fh / self.ar, self.fh
        ww = self.fw if self.fw else w
        return ww, ww * self.ar
    def measure(self, w):
        self.h = self.size(w)[1]; return self.h
    def draw(self, slide, x, y, w):
        pw, ph = self.size(w)
        pic = slide.shapes.add_picture(self.path, E(x + (w - pw) / 2), E(y), E(pw), E(ph))
        pic.name = self.name
        return pic

class Row(Block):
    """Side-by-side blocks. items: list of (block, width_fraction_or_pt)."""
    def __init__(self, items, gap=24, valign="t"):
        self.items = items; self.gap = gap; self.valign = valign
    def widths(self, w):
        fixed = sum(v for _, v in self.items if v > 1)
        frac = [v for _, v in self.items if v <= 1]
        free = w - fixed - self.gap * (len(self.items) - 1)
        return [v if v > 1 else free * v / sum(frac) for _, v in self.items]
    def measure(self, w):
        self.h = max(b.measure(ww) for (b, _), ww in zip(self.items, self.widths(w)))
        return self.h
    def draw(self, slide, x, y, w):
        H = self.measure(w)
        cx = x
        for (b, _), ww in zip(self.items, self.widths(w)):
            hh = b.measure(ww)
            yy = y + ((H - hh) / 2 if self.valign == "m" else (H - hh if self.valign == "b" else 0))
            b.draw(slide, cx, yy, ww)
            cx += ww + self.gap

class Stack(Block):
    def __init__(self, items, gap=8):
        self.items = items; self.gap = gap
    def measure(self, w):
        self.h = sum(b.measure(w) for b in self.items) + self.gap * (len(self.items) - 1)
        return self.h
    def draw(self, slide, x, y, w):
        for b in self.items:
            b.draw(slide, x, y, w); y += b.measure(w) + self.gap

class Fixed(Block):
    def __init__(self, h, fn):
        self.h = h; self.fn = fn
    def measure(self, w):
        return self.h
    def draw(self, slide, x, y, w):
        self.fn(slide, x, y, w, self.h)

# ---------------------------------------------------------------- shape helpers
def set_line(shape, color="595959", width=1.5, dash=None, head=None, tail=None):
    ln = shape.line
    ln.color.rgb = RGBColor.from_string(color); ln.width = Pt(width)
    lnel = shape._element.spPr.find(qn("a:ln"))
    if dash:
        d = etree.SubElement(lnel, qn("a:prstDash")); d.set("val", dash)
    if head:
        e = etree.SubElement(lnel, qn("a:headEnd")); e.set("type", head); e.set("w", "med"); e.set("len", "med")
    if tail:
        e = etree.SubElement(lnel, qn("a:tailEnd")); e.set("type", tail); e.set("w", "med"); e.set("len", "med")

def shape_text(shape, paras, anchor="ctr", ins=4):
    tf = shape.text_frame
    body = tf._txBody
    bp = body.find(qn("a:bodyPr"))
    for k, v in dict(lIns=str(int(ins * 12700)), rIns=str(int(ins * 12700)), tIns="0", bIns="0",
                     wrap="square", anchor=anchor, rtlCol="0").items():
        bp.set(k, v)
    for c in list(bp):
        bp.remove(c)
    etree.SubElement(bp, qn("a:noAutofit"))
    for p in body.findall(qn("a:p")):
        body.remove(p)
    for st, runs in paras:
        body.append(etree.fromstring(para_xml(st, runs)))

def box(slide, x, y, w, h, fill, paras, name, line="595959", lw=1.5, radius=0.14):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, E(x), E(y), E(w), E(h))
    s.name = name
    s.adjustments[0] = radius
    s.fill.solid(); s.fill.fore_color.rgb = RGBColor.from_string(fill)
    set_line(s, line, lw)
    s.shadow.inherit = False
    shape_text(s, paras)
    return s

def arrow(slide, x1, y1, x2, y2, name, color="404040", width=2.0, dash=None, tail=True):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, E(x1), E(y1), E(x2), E(y2))
    c.name = name
    set_line(c, color, width, dash=dash, tail="triangle" if tail else None)
    return c

# ---------------------------------------------------------------- architecture (Fig. 4)
ARCH = [  # (title, detail, fill)  colours follow the paper's figure
    ("Input", "T \u00d7 H \u00d7 W \u00d7 6 (LST, mask, NDVI, NDBI, DEM, DOY)", "D9D9FF"),
    ("ConvLSTM2D-1", "32 filters, 3 \u00d7 3, all steps; BatchNorm, dropout 0.15", "CCF5FF"),
    ("ConvLSTM2D-2", "16 filters, 3 \u00d7 3, last step; BatchNorm, dropout 0.10", "CCF5FF"),
    ("Conv2D (1 \u00d7 1)", "1 filter, linear", "FFDFBF"),
    ("Residual add", "last input day + Conv2D output", "CCFFCC"),
    ("Output: filled LST map", "H \u00d7 W \u00d7 1", "A6F0A6"),
]
ARCH_GAP = 20
def arch_heights(bw):
    hs = []
    for t, d, _ in ARCH:
        n = 1 + (count_lines([d], SZ["tiny"], bw - 16) if d else 0)
        hs.append(10 + SZ["small"] * LINE + (n - 1) * SZ["tiny"] * LINE)
    return hs

def draw_arch(slide, x, y, w, h):
    skip_w = 58                      # room on the right for the skip connection
    bw = w - skip_w
    hs = arch_heights(bw)
    yy = y; rects = []
    for k, ((t, d, fill), bh) in enumerate(zip(ARCH, hs)):
        paras = [({"size": SZ["small"], "b": True, "algn": "ctr", "before": 0}, [t])]
        if d:
            paras.append(({"size": SZ["tiny"], "algn": "ctr", "before": 0}, [d]))
        rects.append((yy, bh))
        box(slide, x, yy, bw, bh, fill, paras, f"Arch block {k + 1}")
        if k:
            py, ph = rects[k - 1]
            arrow(slide, x + bw / 2, py + ph, x + bw / 2, yy, f"Arch arrow {k}")
        yy += bh + ARCH_GAP
    # skip connection: input (right side) -> residual add (right side)
    (iy, ih), (ry, rh) = rects[0], rects[4]
    xr = x + bw + skip_w * 0.55
    arrow(slide, x + bw, iy + ih / 2, xr, iy + ih / 2, "Skip 1", dash="dash", tail=False)
    arrow(slide, xr, iy + ih / 2, xr, ry + rh / 2, "Skip 2", dash="dash", tail=False)
    arrow(slide, xr, ry + rh / 2, x + bw, ry + rh / 2, "Skip 3", dash="dash", tail=True)
    lbl = slide.shapes.add_textbox(E(xr - 200), E((iy + ry) / 2 + ih / 2 - 20), E(400), E(36))
    lbl.name = "Skip label"; lbl.rotation = 90
    shape_text(lbl, [({"size": SZ["tiny"], "i": True, "algn": "ctr", "before": 0}, [("skip connection", "i")])], ins=0)
    # put a light background behind the label so the dashed line does not cross it
    lbl.fill.solid(); lbl.fill.fore_color.rgb = RGBColor.from_string("EFEFEF")
    lbl.width = E(250); lbl.left = E(xr - 125)

def arch_height(w):
    hs = arch_heights(w - 58)
    return sum(hs) + ARCH_GAP * (len(hs) - 1)

# ---------------------------------------------------------------- curriculum strip
CURR_FILLS = ["FBE5D6", "F8CBAD", "F4B183"]
def draw_curriculum(slide, x, y, w, h):
    ag = 46
    bw = (w - 2 * ag) / 3
    for k, (a, b, c) in enumerate(C.CURRICULUM):
        bx = x + k * (bw + ag)
        paras = [({"size": SZ["table"], "b": True, "algn": "ctr", "before": 0}, [a]),
                 ({"size": SZ["table"], "algn": "ctr", "before": 0}, [b]),
                 ({"size": SZ["small"], "algn": "ctr", "before": 0}, [c])]
        box(slide, bx, y, bw, h, CURR_FILLS[k], paras, f"Curriculum step {k + 1}", line="C55A11", lw=1.5)
        if k < 2:
            arrow(slide, bx + bw + 6, y + h / 2, bx + bw + ag - 6, y + h / 2, f"Curriculum arrow {k + 1}", width=3)

CURR_H = 3 * SZ["table"] * LINE + 18

# ---------------------------------------------------------------- tables
def add_table(slide, x, y, w, spec, name):
    header, rows, colw = spec["header"], spec["rows"], spec["colw"]
    ts = SZ["table"]; mar = 7
    cw = [w * f for f in colw]
    allrows = [header] + rows
    rh = []
    for r in allrows:
        n = max(count_lines([c], ts, cwi - 2 * 12) for c, cwi in zip(r, cw))
        rh.append(n * ts * LINE + 2 * mar + 2)
    gf = slide.shapes.add_table(len(allrows), len(header), E(x), E(y), E(w), E(sum(rh)))
    gf.name = name
    tbl = gf.table
    tbl.first_row = False; tbl.horz_banding = False
    tblPr = tbl._tbl.tblPr
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"   # No Style, No Grid
    for i, wi in enumerate(cw):
        tbl.columns[i].width = E(wi)
    for r, hh in enumerate(rh):
        tbl.rows[r].height = E(hh)
    for r, row in enumerate(allrows):
        bold = bool((r == 0) or (spec.get("bold_last") and r == len(allrows) - 1))
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            txb = cell.text_frame._txBody
            for p in txb.findall(qn("a:p")):
                txb.remove(p)
            al = "l" if (c == 0 or (spec.get("left_cols") and c in spec["left_cols"])) else "ctr"
            txb.append(etree.fromstring(para_xml({"size": ts, "algn": al, "before": 0}, [val], base_bold=bold)))
            tcPr = cell._tc.get_or_add_tcPr()
            for ch in list(tcPr):
                tcPr.remove(ch)
            tcPr.set("marL", str(int(12 * 12700))); tcPr.set("marR", str(int(12 * 12700)))
            tcPr.set("marT", str(int(mar * 12700))); tcPr.set("marB", str(int(mar * 12700)))
            tcPr.set("anchor", "ctr")
            for side in ("lnL", "lnR", "lnT", "lnB"):
                ln = etree.SubElement(tcPr, qn(f"a:{side}"))
                ln.set("w", "23000"); ln.set("cap", "flat"); ln.set("cmpd", "sng")
                sf = etree.SubElement(ln, qn("a:solidFill"))
                etree.SubElement(sf, qn("a:srgbClr")).set("val", "339966")
                etree.SubElement(ln, qn("a:prstDash")).set("val", "solid")
            if r == 0:
                sf = etree.SubElement(tcPr, qn("a:solidFill"))
                etree.SubElement(sf, qn("a:srgbClr")).set("val", "E2EFDA")
            else:
                etree.SubElement(tcPr, qn("a:noFill"))
    return sum(rh)

def table_height(w, spec):
    ts = SZ["table"]; mar = 7
    cw = [w * f for f in spec["colw"]]
    tot = 0
    for r in [spec["header"]] + spec["rows"]:
        n = max(count_lines([c], ts, cwi - 2 * 12) for c, cwi in zip(r, cw))
        tot += n * ts * LINE + 2 * mar + 2
    return tot

class Table(Block):
    def __init__(self, spec, name):
        self.spec = spec; self.name = name
    def measure(self, w):
        self.h = table_height(w, self.spec); return self.h
    def draw(self, slide, x, y, w):
        add_table(slide, x, y, w, self.spec, self.name)

# ---------------------------------------------------------------- charts
def _chart_bg_none(chart):
    cs = chart._chartSpace
    sp = etree.fromstring(f'<c:spPr xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" {NSDECL}>'
                          '<a:noFill/><a:ln><a:noFill/></a:ln></c:spPr>')
    cs.find(qn("c:chart")).addnext(sp)
    pa = cs.find(qn("c:chart")).find(qn("c:plotArea"))
    sp2 = copy.deepcopy(sp)
    ext = pa.find(qn("c:extLst"))
    if ext is not None:
        ext.addprevious(sp2)
    else:
        pa.append(sp2)

def _style_axes(chart, vmax, unit, vtitle, cat_size):
    va = chart.value_axis
    va.minimum_scale = 0; va.maximum_scale = vmax; va.major_unit = unit
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor.from_string("C8C8C8")
    va.major_gridlines.format.line.width = Pt(1)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(SZ["tiny"]); va.tick_labels.font.name = FONT
    va.has_title = True
    tf = va.axis_title.text_frame
    tf.text = vtitle
    r = tf.paragraphs[0].runs[0]
    r.font.size = Pt(SZ["small"]); r.font.bold = False; r.font.name = FONT
    ca = chart.category_axis
    ca.tick_labels.font.size = Pt(cat_size); ca.tick_labels.font.name = FONT
    ca.format.line.color.rgb = RGBColor.from_string("7F7F7F"); ca.format.line.width = Pt(1.25)
    ca.has_major_gridlines = False

def draw_rmse_chart(slide, x, y, w, h):
    d = C.rmse_chart()
    cd = CategoryChartData(number_format="0.00")
    cd.categories = d["cats"]
    cd.add_series("Best classical method", d["baseline"])
    cd.add_series("ConvLSTM", d["convlstm"])
    gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, E(x), E(y), E(w), E(h), cd)
    gf.name = "Chart RMSE"
    ch = gf.chart
    ch.font.name = FONT; ch.font.size = Pt(SZ["small"])
    ch.has_title = False
    ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.TOP
    ch.legend.include_in_layout = False; ch.legend.font.size = Pt(SZ["small"])
    pl = ch.plots[0]; pl.gap_width = 55; pl.overlap = -6
    pl.has_data_labels = True
    dl = pl.data_labels
    dl.number_format = "0.00"; dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END; dl.font.size = Pt(SZ["tiny"])
    for s_, col in zip(pl.series, [GREY, TEAL]):
        s_.format.fill.solid(); s_.format.fill.fore_color.rgb = RGBColor.from_string(col)
    top = max(d["baseline"] + d["convlstm"])
    step = 0.5 if top < 3.2 else 1.0
    vmax = (int(top / step) + 1) * step + (step if top % step > step * 0.7 else 0)
    _style_axes(ch, vmax, step, "RMSE (°C)", SZ["tiny"])
    _chart_bg_none(ch)

def draw_missing_chart(slide, x, y, w, h):
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    vals = C.MON
    cd = CategoryChartData(number_format="0")
    cd.categories = months
    cd.add_series("Missing pixels (%)", vals)
    gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, E(x), E(y), E(w), E(h), cd)
    gf.name = "Chart missing 2001-2020"
    ch = gf.chart
    ch.font.name = FONT; ch.font.size = Pt(SZ["small"])
    ch.has_legend = False; ch.has_title = False
    pl = ch.plots[0]; pl.gap_width = 45; pl.vary_by_categories = False
    pl.has_data_labels = True
    dl = pl.data_labels
    dl.number_format = '0"%"'; dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END; dl.font.size = Pt(SZ["tiny"])
    s_ = pl.series[0]
    s_.format.fill.solid(); s_.format.fill.fore_color.rgb = RGBColor.from_string("9FB3C8")
    for mth in (5, 6, 7, 8):
        pt = s_.points[mth]
        pt.format.fill.solid(); pt.format.fill.fore_color.rgb = RGBColor.from_string("2E4A66")
    _style_axes(ch, 110, 25, "Missing pixels (%)", SZ["small"])
    ch.value_axis.tick_labels.number_format = "0"; ch.value_axis.tick_labels.number_format_is_linked = False
    _chart_bg_none(ch)

# ---------------------------------------------------------------- equation row
def equation_block():
    p = os.path.join(FIG, "loss_eq.png")
    with Image.open(p) as im:
        wpt, hpt = im.width / 300 * 72, im.height / 300 * 72
    def fn(slide, x, y, w, h):
        pic = slide.shapes.add_picture(p, E(x + (w - wpt) / 2), E(y), E(wpt), E(hpt))
        pic.name = "Equation loss"
        tb = slide.shapes.add_textbox(E(x + w - 70), E(y + hpt / 2 - 22), E(70), E(44))
        tb.name = "Equation number"
        shape_text(tb, [({"size": SZ["body"], "algn": "r", "before": 0}, ["(1)"])], ins=0)
    return Fixed(hpt, fn)

# ---------------------------------------------------------------- page geometry
SLIDE_W, SLIDE_H = 2383.875, 3370.375
COL_X = [67.0, 1212.0]
COL_W = 1112.0
TOP, BOTTOM = 291.0, 3214.0
FRAME_GAP = 28.0
PAD_X, PAD_T, PAD_B = 18.0, 16.0, 16.0

def H1(t, name):
    return Text([("h1", [t])], name)
def H2(t, name):
    return Text([("h2", [t])], name)
def CAP(t, name):
    return Text([("caption", [t])], name)

def build_columns():
    pics = [Picture(os.path.join(FIG, "study_area.jpg"), "Fig1 study area"),
            Picture(os.path.join(FIG, "lst_4june2020.jpg"), "Fig2a LST"),
            Picture(os.path.join(FIG, "missing_4june2020.jpg"), "Fig2b mask")]
    inv = [1 / p.ar for p in pics]                       # equal heights
    fr = [v / sum(inv) for v in inv]
    fig_row = Row([(p, f) for p, f in zip(pics, fr)], gap=14, valign="b")
    cap_row = Row([(CAP(C.CAPTIONS["fig1"], "Cap fig1"), fr[0]),
                   (CAP(C.CAPTIONS["fig2"], "Cap fig2"), fr[1] + fr[2])], gap=14)

    class ArchBlock(Block):
        def measure(self, w):
            self.h = arch_height(w) + 8 + SZ["caption"] * LINE; return self.h
        def draw(self, slide, x, y, w):
            draw_arch(slide, x, y, w, 0)
            CAP(C.CAPTIONS["fig5"], "Cap fig5").draw(slide, x, y + arch_height(w) + 8, w - 58)
    model_row = Row([(Text(C.MODEL_TEXT, "Model text"), 0.55), (ArchBlock(), 0.45)], gap=24)

    refs_half = (len(C.REFERENCES) + 1) // 2
    refs_row = Row([
        (Text([("ref", [r]) for r in C.REFERENCES[:refs_half]], "References A", first_before_zero=False), 0.5),
        (Text([("ref", [r]) for r in C.REFERENCES[refs_half:]], "References B", first_before_zero=False), 0.5),
    ], gap=20)

    L1 = [
        (H1("I. Introduction", "H Intro"), 0, False),
        (Text(C.INTRO, "Intro text"), 4, False),
        (fig_row, 16, True),
        (cap_row, 6, False),
        (H1("II. Literature Review", "H Lit"), 22, True),
        (Text(C.LIT, "Lit text"), 4, False),
    ]
    L2 = [
        (H1("III. Problem Statement", "H Problem"), 0, False),
        (Text(C.PROBLEM, "Problem text"), 4, False),
        (H2("A. Data", "H2 Data"), 16, True),
        (CAP(C.DATA_TABLE["caption"], "Cap table1"), 6, False),
        (Table(C.DATA_TABLE, "Table data"), 6, False),
        (Text(C.SPLIT_TEXT, "Split text"), 10, False),
        (H2("B. How Much Is Missing?", "H2 Missing"), 16, True),
        (Text(C.MISSING_NOTE, "Missing text"), 2, False),
        (Fixed(360, draw_missing_chart), 8, True),
        (CAP(C.CAPTIONS["fig3"], "Cap fig3"), 2, False),
        (H2("C. Four Kinds of Gaps", "H2 Gaps"), 16, True),
        (Text(C.GAPS_TEXT, "Gaps text"), 2, False),
        (Picture(os.path.join(FIG, "gap_types.png"), "Fig4 gap types"), 10, True),
        (CAP(C.CAPTIONS["fig4"], "Cap fig4"), 4, False),
    ]
    R1 = [
        (H1("IV. Methodology", "H Method"), 0, False),
        (H2("A. Model", "H2 Model"), 4, False),
        (model_row, 6, False),
        (H2("B. Training", "H2 Train"), 14, True),
        (Text(C.CURR_TEXT, "Curriculum text"), 2, False),
        (Fixed(CURR_H, draw_curriculum), 8, False),
        (equation_block(), 14, True),
        (Text(C.LOSS_TEXT, "Loss text"), 4, False),
    ]
    R2 = [
        (H1("V. Results and Analyses", "H Results"), 0, False),
        (Fixed(358, draw_rmse_chart), 6, False),
        (CAP(C.CAPTIONS["fig6"], "Cap fig6"), 0, False),
        (Picture(os.path.join(FIG, "poster_example.png"), "Fig7 example"), 12, True),
        (CAP(C.CAPTIONS["fig7"], "Cap fig7"), 2, False),
        (Text(C.findings(), "Findings text"), 10, True),
        (H1("VI. Conclusion & Future Scope", "H Concl"), 16, True),
        (Text(C.conclusion(), "Conclusion text"), 2, False),
        (H1("References", "H Refs"), 14, True),
        (refs_row, 2, False),
        (Text([("small", [C.ACK])], "Acknowledgement"), 10, True),
    ]
    return [[L1, L2], [R1, R2]]

def layout_column(frames, w):
    """Return natural heights and the amount of free space in the column."""
    nat = []
    for fr in frames:
        h = PAD_T + PAD_B + sum(b.measure(w) + g for b, g, _ in fr)
        nat.append(h)
    avail = BOTTOM - TOP - FRAME_GAP * (len(frames) - 1)
    return nat, avail - sum(nat)

def place_column(slide, frames, ci, frame_shapes, report):
    x0 = COL_X[ci]; w = COL_W - 2 * PAD_X
    nat, free = layout_column(frames, w)
    nflex = sum(1 for fr in frames for _, _, f in fr if f)
    extra = free / nflex if nflex and free > 0 else 0.0
    report.append(f"column {ci}: natural {[round(n) for n in nat]}, free {free:.0f} pt, extra/flex gap {extra:.1f}")
    y = TOP
    for fi, fr in enumerate(frames):
        fy = y
        yy = fy + PAD_T
        for b, g, flex in fr:
            yy += g + (extra if flex else 0)
            b.draw(slide, x0 + PAD_X, yy, w)
            yy += b.measure(w)
        fh = (yy + PAD_B) - fy
        fs = frame_shapes[ci][fi]
        fs.left, fs.top, fs.width, fs.height = E(x0), E(fy), E(COL_W), E(fh)
        y = fy + fh + FRAME_GAP
    return free

# ---------------------------------------------------------------- header
def set_runs_text(shape, texts):
    """Replace the text of each paragraph's first run, drop the other runs."""
    paras = shape.text_frame.paragraphs
    for p, t in zip(paras, texts):
        runs = p.runs
        runs[0].text = t
        for r in runs[1:]:
            r._r.getparent().remove(r._r)

def main():
    prs = Presentation(TEMPLATE)
    slide = prs.slides[0]
    by = {s.name: s for s in slide.shapes}
    drop = [85, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 102, 103, 104, 105, 106, 107, 108,
            109, 110, 115, 116, 118, 119]
    for n in drop:
        sh = by[f"Google Shape;{n};p1"]
        el = sh._element
        if sh.shape_type == 13:   # picture: also drop its relationship
            rid = el.find(".//" + qn("a:blip")).get(qn("r:embed"))
            el.getparent().remove(el)
            still_used = f'r:embed="{rid}"' in etree.tostring(slide._element).decode()
            if not still_used and rid in slide.part.rels:
                slide.part.drop_rel(rid)
        else:
            el.getparent().remove(el)

    # header -------------------------------------------------------------
    title = by["Google Shape;84;p1"]
    set_runs_text(title, [C.TITLE])
    tw_title = tw(C.TITLE, SZ["title"], b=True)
    title.left, title.top, title.width, title.height = E(150), E(10), E(SLIDE_W - 300), E(160)
    bp = title.text_frame._txBody.find(qn("a:bodyPr"))
    bp.set("lIns", "0"); bp.set("rIns", "0"); bp.set("tIns", "0"); bp.set("bIns", "0")

    auth = by["Google Shape;86;p1"]
    set_runs_text(auth, [C.AUTHORS, C.AFFIL])
    auth.left, auth.top, auth.width, auth.height = E(150), E(174), E(SLIDE_W - 300), E(98)
    bp = auth.text_frame._txBody.find(qn("a:bodyPr"))
    bp.set("lIns", "0"); bp.set("rIns", "0"); bp.set("tIns", "0"); bp.set("bIns", "0")

    # ID and date sit at the two ends of the affiliation line
    pid = by["Google Shape;87;p1"]; set_runs_text(pid, [C.PAPER_ID])
    pid.left, pid.top = E(53), E(214)
    dat = by["Google Shape;111;p1"]; set_runs_text(dat, [C.DATE])
    dat.width = E(440); dat.left = E(SLIDE_W - 53 - 440); dat.top = E(214)
    from pptx.enum.text import PP_ALIGN
    for p in dat.text_frame.paragraphs:
        p.alignment = PP_ALIGN.RIGHT
    report = [f"title text width {tw_title:.0f} pt (box {SLIDE_W - 300:.0f}), "
              f"authors width {tw(C.AUTHORS, SZ['authors'], b=True):.0f} pt, "
              f"affil width {tw(C.AFFIL, SZ['affil']):.0f} pt (box {SLIDE_W - 300:.0f})"]

    # frames ---------------------------------------------------------------
    frame_shapes = [[by["Google Shape;98;p1"], by["Google Shape;99;p1"]],
                    [by["Google Shape;100;p1"], by["Google Shape;101;p1"]]]
    cols = build_columns()
    for ci, frames in enumerate(cols):
        place_column(slide, frames, ci, frame_shapes, report)

    # keep frames behind content: move them to the start of the shape tree
    spTree = slide.shapes._spTree
    for col in frame_shapes:
        for fs in col:
            el = fs._element; spTree.remove(el); spTree.insert(2, el)

    os.makedirs(OUT_DIR, exist_ok=True)
    prs.save(OUT)
    print("\n".join(report))
    print("saved", OUT)

if __name__ == "__main__":
    main()
