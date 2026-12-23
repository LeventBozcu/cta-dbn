"""Fig. 1: the model's structure, as an editable PowerPoint figure.

Gray time-slice columns, outlined circle nodes with bold-italic Cambria labels, black arcs (solid for an observed
parent, dashed for the latent severity state), node outlines in black for the state variables, green for SOFA and for
the latent state, orange for the treatments and purple for the baseline covariates. No titles or statements on the
figure; the caption carries the message.

(a) the tabular core, the treatments and the latent state between consecutive windows; (b) the learned links between
state variables; (c) the inputs of one variable's next value, its own value one window earlier included; (d) the
mortality node. The structure drawn is the final one (specs/linkspec_final.json; model/MODEL_CARD.md). The node order
cuts link crossings in (b) from 203 in the template order to 124. Canvas 13.6 in wide = 174 mm at 50.4 %, so 16 pt
prints at 8 pt.

  python figures/fig1_structure.py
"""
import math
from pathlib import Path
from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
from lxml import etree

E = 914400
W_IN, H_IN = 13.6, 12.7
SYM, SERIF = "Cambria", "Times New Roman"
BLACK, GRAY_COL = "000000", "808080"
GREEN, ORANGE, PURPLE = "00B050", "C55A11", "7030A0"
LW, LW_LINK = 2.0, 1.75

prs = Presentation()
prs.slide_width, prs.slide_height = Emu(int(W_IN * E)), Emu(int(H_IN * E))
sl = prs.slides.add_slide(prs.slide_layouts[6])
e = lambda v: Emu(int(round(v * E)))


def _line(owner, color, w, dash=None, head=True):
    ln = owner.line; ln.color.rgb = RGBColor.from_string(color); ln.width = Pt(w)
    x = ln._get_or_add_ln()
    if dash:
        pd = etree.SubElement(x, qn("a:prstDash")); pd.set("val", dash)
    if head:
        t = etree.SubElement(x, qn("a:tailEnd")); t.set("type", "triangle"); t.set("w", "med"); t.set("len", "med")


def arrow(p0, p1, w=LW, dash=None, name=None):
    c = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, e(p0[0]), e(p0[1]), e(p1[0]), e(p1[1]))
    _line(c, BLACK, w, dash); c.name = name or "arc"
    return c


def curve(P, w=LW, dash="dash", name=None):
    xs, ys = [p[0] for p in P], [p[1] for p in P]
    x0, y0 = min(xs), min(ys); Wd, Hd = max(max(xs) - x0, 0.02), max(max(ys) - y0, 0.02)
    sp = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, e(x0), e(y0), e(Wd), e(Hd))
    spPr = sp._element.spPr; spPr.remove(spPr.find(qn("a:prstGeom")))
    pt = lambda p: f'<a:pt x="{int(round((p[0]-x0)*E))}" y="{int(round((p[1]-y0)*E))}"/>'
    spPr.insert(1, etree.fromstring(
        f'<a:custGeom xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:avLst/><a:gdLst/><a:ahLst/><a:cxnLst/>'
        f'<a:rect l="0" t="0" r="r" b="b"/><a:pathLst><a:path w="{int(round(Wd*E))}" h="{int(round(Hd*E))}" fill="none">'
        f'<a:moveTo>{pt(P[0])}</a:moveTo><a:cubicBezTo>{pt(P[1])}{pt(P[2])}{pt(P[3])}</a:cubicBezTo></a:path></a:pathLst></a:custGeom>'))
    sp.fill.background(); _line(sp, BLACK, w, dash); sp.shadow.inherit = False; sp.name = name or "curve"
    return sp


def runs_into(p, runs, size, font, color=BLACK):
    for txt, o in runs:
        r = p.add_run(); r.text = txt; f = r.font
        f.size = Pt(o.get("size", size)); f.name = o.get("font", font)
        f.bold = o.get("b", False); f.italic = o.get("i", False); f.color.rgb = RGBColor.from_string(o.get("color", color))
        if o.get("sub"): r._r.get_or_add_rPr().set("baseline", "-25000")


def text(x, y, w, h, runs, size=18, font=SERIF, align="c", color=BLACK, name=None):
    tb = sl.shapes.add_textbox(e(x), e(y), e(w), e(h)); tf = tb.text_frame
    tf.word_wrap = False; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.TOP
    p = tf.paragraphs[0]; p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER}[align]
    runs_into(p, runs, size, font, color); tb.name = name or "label"
    return tb


def column(cx, top, bottom, label, name):
    sp = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, e(cx - 0.52), e(top), e(1.04), e(bottom - top))
    sp.fill.background(); _line(sp, GRAY_COL, 4.0, head=False); sp.shadow.inherit = False; sp.name = name
    text(cx - 1.0, bottom + 0.05, 2.0, 0.35, label, size=18, color=GRAY_COL, name=name + " label")


def node(cx, cy, d, label, sub, color=BLACK, dashed=False, size=16, name=None):
    sp = sl.shapes.add_shape(MSO_SHAPE.OVAL, e(cx - d / 2), e(cy - d / 2), e(d), e(d))
    sp.fill.solid(); sp.fill.fore_color.rgb = RGBColor.from_string("FFFFFF")
    _line(sp, color, 2.0, "dash" if dashed else None, head=False); sp.shadow.inherit = False
    tf = sp.text_frame; tf.word_wrap = False
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    runs = [(label, dict(b=True, i=True))] + ([(sub, dict(b=True, i=True, sub=True))] if sub else [])
    runs_into(p, runs, 15 if (label == "SOFA" and size == 16) else size, SYM, color); sp.name = name or f"{label}_{sub}"
    return sp


def on_circle(c, r, deg):
    a = math.radians(deg); return (c[0] + r * math.cos(a), c[1] - r * math.sin(a))


def edge(c0, r0, c1, r1, exit_deg=0.0):
    """Start on the source circle at a fixed, centred exit point (default: middle of its right side); end exactly on the
    target circle where the line towards the target's centre meets it, so the arrow tip touches the outline."""
    p0 = on_circle(c0, r0, exit_deg)
    dx, dy = c1[0] - p0[0], c1[1] - p0[1]; L = math.hypot(dx, dy)
    return p0, (c1[0] - r1 * dx / L, c1[1] - r1 * dy / L)


def letter(x, y, s):
    text(x, y, 0.6, 0.4, [(f"({s})", dict(b=True))], size=20, align="l", name=f"panel {s}")


TIME = lambda s: [("time ", dict(b=True)), ("t", dict(b=True, i=True))] + ([(s, dict(b=True))] if s else [])
STATES = ["PF", "TB", "SOFA", "GCS", "SC", "PC", "AL", "CFB", "MAP"]      # fewer crossings among the links
ROWS = STATES + ["IV", "VP", "H", "B"]
COL = {"SOFA": GREEN, "IV": ORANGE, "VP": ORANGE, "H": GREEN, "B": PURPLE}
ADD = {"AL": ["GCS", "TB", "CFB", "SOFA"], "MAP": ["AL", "PC", "GCS", "SOFA"], "PF": ["SC", "GCS", "TB", "SOFA"],
       "SC": ["MAP", "SOFA"], "PC": ["TB", "CFB", "SOFA"], "GCS": ["SC", "PC", "TB", "SOFA"], "TB": ["SOFA"],
       "CFB": ["AL", "MAP", "SC", "SOFA"], "SOFA": ["PF", "SC", "GCS", "TB"]}
assert sum(len(v) for v in ADD.values()) == 30
D, R, S, Y0 = 0.80, 0.40, 0.88, 1.05
y = {v: Y0 + i * S for i, v in enumerate(ROWS)}
TOP = Y0 - R - 0.12

# ---------------------------------------------------------------- (a) table core, treatments, latent severity
letter(0.1, 0.08, "a")
XA0, XA1 = 1.50, 4.85
column(XA0, TOP, y["B"] + R + 0.12, TIME(""), "a col t"); column(XA1, TOP, y["H"] + R + 0.12, TIME("+1"), "a col t+1")
pa0 = {v: (XA0, y[v]) for v in ROWS}; pa1 = {v: (XA1, y[v]) for v in ROWS if v != "B"}
for v in STATES:
    p0, p1 = edge(pa0[v], R, pa1[v], R); arrow(p0, p1, name=f"a {v}->{v}")
for t in ("MAP", "CFB"):
    p0, p1 = edge(pa0["IV"], R, pa1[t], R); arrow(p0, p1, name=f"a IV->{t}")
for s_ in ("H", "IV", "VP"):
    p0, p1 = edge(pa0[s_], R, pa1["H"], R); arrow(p0, p1, dash="dash", name=f"a {s_}->H")
def line(p0, p1, w=1.5, dash="dash", name=None):
    c = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, e(p0[0]), e(p0[1]), e(p1[0]), e(p1[1]))
    _line(c, BLACK, w, dash, head=False); c.name = name or "bus"
    return c
for side, X, pts, tag in ((-1, XA0, pa0, "t"), (1, XA1, pa1, "t+1")):   # H -> every state in the same window: one dashed bus
    xb = X + side * 0.94; top_y = y[STATES[0]]
    hs = on_circle(pts["H"], R, 180 if side < 0 else 0)               # leaves H from the middle of its outer side
    line(hs, (xb, hs[1]), name=f"a bus stub ({tag})")
    line((xb, hs[1]), (xb, top_y), name=f"a bus ({tag})")
    for v in STATES:
        arrow((xb, y[v]), (X + side * R, y[v]), w=1.5, dash="dash", name=f"a H->{v} ({tag})")
P0 = on_circle(pa0["B"], R, 180)                                        # B -> H: leaves B at the middle of its left side
P3 = on_circle(pa0["H"], R, 225)                                        # arrives on H's outline, aimed at its centre
out = (math.cos(math.radians(225)), -math.sin(math.radians(225)))
curve([P0, (P0[0] - 0.30, P0[1]), (P3[0] + 0.22 * out[0], P3[1] + 0.22 * out[1]), P3], w=1.5, name="a B->H")
for v in ROWS:
    node(XA0, y[v], D, "b" if v == "B" else v, "" if v == "B" else "t", COL.get(v, BLACK), dashed=(v == "H"), name=f"a {v}_t")
    if v != "B": node(XA1, y[v], D, v, "t+1", COL.get(v, BLACK), dashed=(v == "H"), name=f"a {v}_t+1")

# ---------------------------------------------------------------- (b) the 30 links between state variables
letter(6.45, 0.08, "b")
XB0, XB1 = 7.20, 10.10
yb_bottom = y[STATES[-1]] + R + 0.12
column(XB0, TOP, yb_bottom, TIME(""), "b col t"); column(XB1, TOP, yb_bottom, TIME("+1"), "b col t+1")
for t, srcs in ADD.items():
    for s_ in srcs:                                                     # every link leaves its parent at the same centred point
        p0, p1 = edge((XB0, y[s_]), R, (XB1, y[t]), R); arrow(p0, p1, w=LW_LINK, name=f"b {s_}->{t}")
for v in STATES:
    node(XB0, y[v], D, v, "t", COL.get(v, BLACK), name=f"b {v}_t"); node(XB1, y[v], D, v, "t+1", COL.get(v, BLACK), name=f"b {v}_t+1")

# ---------------------------------------------------------------- (c) inputs of one variable's next value
letter(6.45, 9.25, "c")
d3, r3 = 0.76, 0.38
XC = {"tm1": 7.20, "t": 8.65, "t1": 10.10}; YC1, YC2 = 10.45, 11.55
CT, CB = 9.75, 12.05
column(XC["tm1"], CT, CB, TIME("−1"), "c col t-1"); column(XC["t"], CT, CB, TIME(""), "c col t"); column(XC["t1"], CT, CB, TIME("+1"), "c col t+1")
cx_tm1, cx_t, cz_t, cx_t1, ch_t1 = (XC["tm1"], YC1), (XC["t"], YC1), (XC["t"], YC2), (XC["t1"], YC1), (XC["t1"], YC2)
p0, p1 = edge(cx_t, r3, cx_t1, r3); arrow(p0, p1, name="c theta own")
p0, p1 = edge(ch_t1, r3, cx_t1, r3, exit_deg=90); arrow(p0, p1, dash="dash", name="c theta H")
p0, p1 = edge(cz_t, r3, cx_t1, r3); arrow(p0, p1, w=LW_LINK, name="c phi")
phi_mid = ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
HPSI = 0.75                                                             # psi: top of X_t-1 to top of X_t+1, arriving vertically
P0 = on_circle(cx_tm1, r3, 90); P3 = on_circle(cx_t1, r3, 90)
curve([P0, (P0[0], P0[1] - HPSI), (P3[0], P3[1] - HPSI), P3], w=LW, dash=None, name="c psi")
apex_y = P0[1] - 0.75 * HPSI
node(*cx_tm1, d3, "X", "t−1", name="c X_t-1"); node(*cx_t, d3, "X", "t", name="c X_t"); node(*cz_t, d3, "Z", "t", name="c Z_t")
node(*cx_t1, d3, "X", "t+1", name="c X_t+1"); node(*ch_t1, d3, "H", "t+1", GREEN, dashed=True, name="c H_t+1")
g = dict(b=True, i=True, font=SYM)
def greek(cx, cy, ch, name):                                            # glyph centred on (cx, cy), clear of every arc
    tb = text(cx - 0.2, cy - 0.2, 0.4, 0.4, [(ch, g)], size=20, name=name)
    tb.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
greek((P0[0] + P3[0]) / 2, apex_y - 0.24, "ψ", "c psi label")
greek((XC["t"] + XC["t1"]) / 2, YC1 - 0.27, "θ", "c theta label")
# phi sits in the gap between the time-t and time-(t+1) columns, on the upper-left side of its arrow
gx = 9.38; s_ = (gx - p0[0]) / (p1[0] - p0[0]); gy = p0[1] + s_ * (p1[1] - p0[1])
greek(gx, gy - 0.30, "φ", "c phi label")

# ---------------------------------------------------------------- (d) mortality node
letter(10.85, 0.08, "d")
XD = 11.45
DROWS = STATES + ["IV", "VP", "B", "H"]                   # observed inputs first (one brace), latent severity last
yd = {v: Y0 + i * S for i, v in enumerate(DROWS)}
column(XD, TOP, yd["H"] + R + 0.12, [("last window ", dict(b=True)), ("T", dict(b=True, i=True))], "d col T")
b_top, b_bot = yd["PF"] - R, yd["B"] + R
br = sl.shapes.add_shape(MSO_SHAPE.RIGHT_BRACE, e(XD + 0.58), e(b_top), e(0.24), e(b_bot - b_top))
br.fill.background(); _line(br, BLACK, LW, head=False); br.shadow.inherit = False; br.name = "d brace observed inputs"
pr = (13.08, (b_top + b_bot) / 2); rR = 0.46
arrow((XD + 0.58 + 0.24, pr[1]), (pr[0] - rR, pr[1]), name="d observed->R")
line((XD + R, yd["H"]), (pr[0], yd["H"]), w=LW, name="d H->R (horizontal)")
arrow((pr[0], yd["H"]), (pr[0], pr[1] + rR), dash="dash", name="d H->R")
for v in DROWS:
    node(XD, yd[v], D, "b" if v == "B" else v, "T" if v != "B" else "", COL.get(v, BLACK), dashed=(v == "H"), name=f"d {v}_T")
node(pr[0], pr[1], 2 * rR, "R", "", name="d R")

prs.save(Path(__file__).resolve().parent / "Fig1_framework.pptx")
print("saved", len(sl.shapes), "shapes")
