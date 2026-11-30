"""Builds a PDF that explains the C++ block loop: how a Wan2.2 pass was driven before and how it is driven now.

Run: python make_overview_pdf.py out.pdf   (needs reportlab and the DejaVu fonts)
"""

import math
import sys

from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = sys.argv[1]
FD = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("Sans", FD + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("Sans-Bold", FD + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Mono", FD + "DejaVuSansMono.ttf"))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold")

INK = colors.HexColor("#1f2933")
MUTED = colors.HexColor("#52606d")
ACCENT = colors.HexColor("#2563eb")
LINE = colors.HexColor("#cbd2d9")
FILL = colors.HexColor("#f1f5f9")
BLUEFILL = colors.HexColor("#eff6ff")
GREEN = colors.HexColor("#15803d")
GREENFILL = colors.HexColor("#f0fdf4")
AMBER = colors.HexColor("#b45309")
AMBERFILL = colors.HexColor("#fffbeb")
RED = colors.HexColor("#b91c1c")

body = ParagraphStyle("body", fontName="Sans", fontSize=9.4, leading=13.4, textColor=INK, spaceAfter=5)
small = ParagraphStyle("small", parent=body, fontSize=8.3, leading=11, spaceAfter=0)
cell = ParagraphStyle("cell", parent=body, fontSize=8.3, leading=10.8, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Sans-Bold")
h1 = ParagraphStyle("h1", fontName="Sans-Bold", fontSize=19, leading=24, textColor=INK, spaceAfter=4)
sub = ParagraphStyle("sub", parent=body, textColor=MUTED, fontSize=10, spaceAfter=8)
h2 = ParagraphStyle("h2", fontName="Sans-Bold", fontSize=12.5, leading=16, textColor=INK, spaceBefore=9, spaceAfter=5)
caption = ParagraphStyle("cap", parent=small, textColor=MUTED, spaceBefore=2, spaceAfter=7)
callout = ParagraphStyle("callout", parent=body, backColor=FILL, borderPadding=(5, 6, 5, 6), spaceBefore=4, spaceAfter=9)


def P(text, style=body):
    return Paragraph(text, style)


def code(text):
    return f'<font name="Mono" size="8.2">{text}</font>'


def bullets(items):
    st = ParagraphStyle("b", parent=body, leftIndent=10, firstLineIndent=-8, spaceAfter=3)
    return [P("•&nbsp;&nbsp;" + it, st) for it in items]


def table(rows, widths, header=True):
    data = [[P(c, cellb if (header and i == 0) else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), FILL))
    t.setStyle(TableStyle(style))
    return t


# ------------------------------------------------------------------ drawing helpers
def fit(text, font, size, width):
    while size > 4.5 and pdfmetrics.stringWidth(text, font, size) > width:
        size -= 0.2
    return size


def box(d, x, y, w, h, title, lines=(), stroke=INK, fill=colors.white, tcolor=INK, tsize=8.2):
    d.add(Rect(x, y, w, h, rx=4, ry=4, strokeColor=stroke, fillColor=fill, strokeWidth=0.9))
    ts = fit(title, "Sans-Bold", tsize, w - 8)
    d.add(String(x + w / 2, y + h - 3 - ts, title, fontName="Sans-Bold", fontSize=ts, fillColor=tcolor, textAnchor="middle"))
    for i, ln in enumerate(lines):
        ls = fit(ln, "Sans", 7.0, w - 8)
        d.add(String(x + w / 2, y + h - 3 - ts - 3 - (i + 1) * 8.6, ln, fontName="Sans", fontSize=ls, fillColor=MUTED, textAnchor="middle"))


def arrow(d, x1, y1, x2, y2, color=INK, dash=None, width=0.9):
    d.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=width, strokeDashArray=dash))
    a = math.atan2(y2 - y1, x2 - x1)
    s = 5
    p1 = (x2 - s * math.cos(a - 0.4), y2 - s * math.sin(a - 0.4))
    p2 = (x2 - s * math.cos(a + 0.4), y2 - s * math.sin(a + 0.4))
    d.add(Polygon([x2, y2, p1[0], p1[1], p2[0], p2[1]], fillColor=color, strokeColor=color))


def num(d, x, y, n, color=ACCENT):
    d.add(Circle(x, y, 6.2, fillColor=color, strokeColor=color))
    d.add(String(x, y - 2.7, str(n), fontName="Sans-Bold", fontSize=7.3, fillColor=colors.white, textAnchor="middle"))


def label(d, x, y, text, color=MUTED, anchor="middle", size=7.0, bold=False):
    d.add(String(x, y, text, fontName="Sans-Bold" if bold else "Sans", fontSize=size, fillColor=color, textAnchor=anchor))


def frame(d, x, y, w, h, title, color=LINE):
    d.add(Rect(x, y, w, h, strokeColor=color, fillColor=None, strokeDashArray=[3, 2]))
    label(d, x + 6, y + h - 11, title, MUTED, "start", 7.4, True)


# ------------------------------------------------------------------ diagrams
def diagram_before():
    W, H = 170 * mm, 176
    d = Drawing(W, H)
    frame(d, 2, 2, 176, H - 4, "Python proces (tt_dit)")
    frame(d, 186, 2, 120, H - 4, "ttnn (C++ biblioteka)")
    frame(d, 314, 2, 167, H - 4, "Uređaj (T3K, 8 čipova)")
    box(d, 10, H - 52, 160, 36, "inner_step (model)", ["for block in self.blocks:   (40 blokova)"], ACCENT, BLUEFILL)
    box(d, 10, H - 98, 160, 36, "block.forward (Python)", ["oko 110 poziva operacija po bloku"], ACCENT, BLUEFILL)
    calls = [
        "ttnn.add, chunk, typecast",
        "norm1 -> dit_fused_distributed_layernorm",
        "ccl.all_gather -> all_gather_async",
        "to_qkv -> minimal_matmul_split",
        "norm_q -> dit_fused_distributed_rmsnorm",
        "ring_joint_scaled_dot_product_attention",
        "... i tako dalje, svaki poziv zasebno",
    ]
    for i, c in enumerate(calls):
        y = 60 - i * 8.6 + 0
        label(d, 16, y, c, MUTED, "start", 6.7)
        arrow(d, 168, y + 2.2, 196, y + 2.2, ACCENT, width=0.7)
    label(d, 183, 78, "nanobind", ACCENT, "middle", 5.6, True)
    box(d, 196, 4 + 4, 100, 66, "ttnn operacija", ["priprema argumente,", "pravi program,", "šalje u red naredbi", "(po svakom pozivu)"], INK, FILL)
    box(d, 324, 12, 148, 56, "Red naredbi", ["host šalje unaprijed;", "ako je red pun, host čeka"], INK, FILL)
    box(d, 324, 86, 148, H - 86 - 22, "Čipovi izvršavaju", ["matmul, norme, attention,", "all-gather...", "", "to je skoro svih 78 s"], GREEN, GREENFILL, GREEN)
    arrow(d, 296, 40, 324, 40, INK)
    arrow(d, 398, 68, 398, 86, GREEN)
    label(d, 246, H - 30, "oko 28.800 poziva", RED, "middle", 7.0, True)
    label(d, 246, H - 40, "po generaciji", RED, "middle", 7.0, True)
    return d


def diagram_after():
    W, H = 170 * mm, 150
    d = Drawing(W, H)
    frame(d, 2, 2, 176, H - 4, "Python proces (tt_dit)")
    frame(d, 186, 2, 295, H - 4, "ttnn_wan_cpp (C++ ekstenzija)")
    box(d, 10, H - 52, 160, 36, "inner_step (zakrpljen)", ["jedan poziv umjesto petlje od 40 blokova"], ACCENT, BLUEFILL)
    box(d, 10, 12, 160, 70, "Ostaje u Pythonu", ["težine (Parameter.data)", "konfiguracije matmula i SDPA-a", "CCLManager: baferi, semafori,", "indeksi ping-ponga"], AMBER, AMBERFILL, AMBER)
    box(d, 196, H - 52, 140, 36, "WanBlocks.forward", ["for (b : 40 blokova) block_forward(b)"], GREEN, GREENFILL, GREEN)
    box(d, 346, H - 52, 126, 36, "ttnn operacija", ["direktan C++ poziv"], INK, FILL)
    box(d, 196, 12, 140, 70, "CclScope", ["kopija indeksa ping-ponga", "svaki poziv uzme sljedeći", "bafer i skup semafora"], AMBER, AMBERFILL, AMBER)
    box(d, 346, 12, 126, 70, "Čipovi", ["iste naredbe, isti redoslijed", "video je bit-identičan"], GREEN, GREENFILL, GREEN)
    arrow(d, 170, H - 34, 196, H - 34, ACCENT, width=1.5)
    label(d, 183, H - 29, "1 poziv", ACCENT, "middle", 5.4, True)
    arrow(d, 336, H - 34, 346, H - 34, GREEN, width=1.2)
    arrow(d, 266, H - 52, 266, 82, AMBER)
    label(d, 270, 96, "tokom prolaza", AMBER, "start", 6.4)
    arrow(d, 409, H - 52, 409, 82, GREEN, dash=[2, 2])
    arrow(d, 170, 62, 196, 62, AMBER, dash=[3, 2])
    label(d, 183, 66, "uzmi", AMBER, "middle", 6.4)
    arrow(d, 196, 32, 170, 32, AMBER, dash=[3, 2])
    label(d, 183, 22, "vrati", AMBER, "middle", 6.4)
    return d


def diagram_state():
    W, H = 170 * mm, 70
    d = Drawing(W, H)
    box(d, 4, 8, 150, 54, "Python: CCLManager", ["baferi (ag, rs, stats), semafori,", "indeksi ping-ponga (0 ili 1)"], AMBER, AMBERFILL, AMBER)
    box(d, 190, 8, 140, 54, "CclScope (C++)", ["kopija indeksa za ovaj prolaz", "svaki poziv uzme sljedeći bafer"], GREEN, GREENFILL, GREEN)
    box(d, 366, 8, 112, 54, "Poziv operacije", ["bafer i semafori idu", "direktno u ttnn"], INK, FILL)
    arrow(d, 154, 42, 190, 42, AMBER, dash=[3, 2])
    label(d, 172, 46, "uzmi (jednom)", AMBER, "middle", 6.4)
    arrow(d, 190, 22, 154, 22, AMBER, dash=[3, 2])
    label(d, 172, 12, "vrati indekse", AMBER, "middle", 6.4)
    arrow(d, 330, 35, 366, 35, GREEN)
    label(d, 348, 39, "po pozivu", GREEN, "middle", 6.4)
    return d


def diagram_block():
    """The dataflow of one block in C++ (T3K: Linear topology, TP 4, SP 2, FSDP)."""
    W, H = 170 * mm, 372
    d = Drawing(W, H)
    bw, bh = 108, 34
    cols = [10, 140, 270, 400]
    # column titles
    label(d, cols[0] + bw / 2, H - 12, "Modulacija i self-attention", INK, "middle", 8, True)
    label(d, cols[1] + bw / 2, H - 12, "Self-attention (nastavak)", INK, "middle", 8, True)
    label(d, cols[2] + bw / 2, H - 12, "Cross-attention", INK, "middle", 8, True)
    label(d, cols[3] + bw / 2, H - 12, "Feed-forward", INK, "middle", 8, True)

    def col(i, items):
        x = cols[i]
        y = H - 58
        prev = None
        for title, line2, kind in items:
            stroke, fill = {"op": (INK, colors.white), "ccl": (ACCENT, BLUEFILL), "sdpa": (GREEN, GREENFILL)}[kind]
            box(d, x, y, bw, bh, title, [line2] if line2 else [], stroke, fill, tsize=7.4)
            if prev is not None:
                arrow(d, x + bw / 2, prev, x + bw / 2, y + bh, MUTED)
            prev = y
            y -= bh + 12

    col(0, [
        ("block_modulation", "scale_shift_table + temb", "op"),
        ("layernorm (norm1)", "dinamički weight/bias", "op"),
        ("all_gather (TP)", "aktivacija", "ccl"),
        ("all_gather (SP, FSDP)", "težina QKV", "ccl"),
        ("minimal_matmul_split", "Q, K, V", "op"),
        ("rmsnorm + rope (Q, K)", "dit_fused_distributed_rmsnorm", "op"),
    ])
    col(1, [
        ("ring_joint_sdpa", "attention_core_ring, N je tenzor", "sdpa"),
        ("all_gather (TP)", "izlaz attention-a", "ccl"),
        ("all_gather (SP, FSDP)", "težina izlazne projekcije", "ccl"),
        ("matmul + addcmul", "dit_minimal_matmul_addcmul_fused", "op"),
        ("layernorm (norm2)", "statički weight/bias", "op"),
        ("all_gather (TP)", "aktivacija", "ccl"),
    ])
    col(2, [
        ("minimal_matmul (Q)", "težina nakon FSDP gather-a", "op"),
        ("minimal_matmul_split", "K, V iz prompta", "op"),
        ("rmsnorm (Q, K)", "bez rope", "op"),
        ("SDPA", "običan, nad promptom", "sdpa"),
        ("all_gather (TP)", "izlaz attention-a", "ccl"),
        ("minimal_matmul", "izlazna projekcija", "op"),
        ("add", "rezidual", "op"),
    ])
    col(3, [
        ("layernorm (norm3)", "dinamički weight/bias", "op"),
        ("all_gather (TP)", "aktivacija", "ccl"),
        ("minimal_matmul (FF1)", "gelu_tanh fuzirano", "op"),
        ("minimal_matmul (FF2)", "težina nakon FSDP gather-a", "op"),
        ("reduce_scatter (TP)", "perzistentni baferi", "ccl"),
        ("addcmul", "rezidual + gate * izlaz", "op"),
    ])
    # connectors between columns (last of col i to first of col i+1)
    ytop = H - 58
    arrow(d, cols[0] + bw, ytop - 5 * (bh + 12) + bh / 2, cols[1], ytop + bh / 2, MUTED, dash=[2, 2])
    arrow(d, cols[1] + bw, ytop - 5 * (bh + 12) + bh / 2, cols[2], ytop + bh / 2, MUTED, dash=[2, 2])
    arrow(d, cols[2] + bw, ytop - 6 * (bh + 12) + bh / 2, cols[3], ytop + bh / 2, MUTED, dash=[2, 2])
    # legend
    lx, ly = 10, 10
    for i, (name, stroke, fill) in enumerate([("operacija", INK, colors.white), ("komunikacija među čipovima", ACCENT, BLUEFILL), ("attention", GREEN, GREENFILL)]):
        d.add(Rect(lx + i * 130, ly, 12, 8, rx=2, ry=2, strokeColor=stroke, fillColor=fill))
        label(d, lx + i * 130 + 17, ly + 1.5, name, MUTED, "start", 7)
    return d


# ------------------------------------------------------------------ document
def build():
    doc = SimpleDocTemplate(
        OUT, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
        title="Wan2.2 blokovi u C++-u: prije i sada", author="",
    )
    s = []
    s.append(P("Wan2.2 transformer blokovi u C++-u: šta je bilo i šta je sada", h1))
    s.append(P("Grana " + code("abulatovicTT/ttnn-cpp-block") + ". Mjereno na T3K, Wan2.2 T2V 832x480, 81 frejm, 4 koraka.", sub))

    s.append(P("Ukratko", h2))
    s += bullets([
        "Generisanje traje oko 78 s i skoro svo to vrijeme troše čipovi. Procesor servera (host) samo šalje naredbe čipovima.",
        "<b>Prije:</b> Python je slao naredbe jednu po jednu kroz ttnn: oko 110 poziva po bloku, 40 blokova po prolazu.",
        "<b>Sada:</b> jedan C++ poziv po prolazu (" + code("WanBlocks.forward") + ") izvede sve pozive svih 40 blokova.",
        "Čipovi dobijaju iste naredbe: video je <b>bit-identičan</b> originalu u svih šest poziva.",
        "Host troši oko trećinu manje: <b>3,5 ms → 2,4 ms po bloku</b>, oko 0,4 s po generaciji. U ukupnom vremenu (78 s) se to ne vidi, jer su čipovi usko grlo.",
    ])

    s.append(P("1. Prije: Python šalje svaku operaciju", h2))
    s.append(diagram_before())
    s.append(P("Svaka operacija bloka je zaseban poziv iz Pythona u ttnn preko nanobind-a. Isti kod je pisao i redoslijed poziva "
               "i vodio ping-pong baferima. Poziv iz Pythona košta 3–4 µs više od istog poziva iz C++-a, a posao po pozivu (priprema "
               "argumenata, pravljenje programa, slanje u red) je u oba slučaja isti.", caption))

    s.append(PageBreak())
    s.append(P("2. Sada: jedan C++ poziv po prolazu", h2))
    s.append(diagram_after())
    s.append(P("Petlja nad blokovima je zamijenjena jednim pozivom. Težine, konfiguracije matmula i SDPA-a i " + code("CCLManager") +
               " ostaju u Pythonu; C++ ih čita. Prvi prolaz svakog od dva transformera ide kroz Python (pravi bafere), preostalih "
               "6 od 8 prolaza po generaciji ide kroz C++.", caption))
    s.append(P("Stanje ping-ponga", h2))
    s.append(P("Baferi i semafori se smjenjuju (ping-pong), da dva uzastopna poziva ne koriste isti bafer dok se prvi još izvršava. "
               "Smjenu mora voditi samo jedan vlasnik. Zato " + code("CclScope") + " na početku prolaza uzme stanje od " + code("CCLManager") +
               "-a, vodi ga u C++-u, a na kraju vrati indekse, pa Python pozivi prije i poslije petlje nastavljaju isti ciklus.", body))
    s.append(diagram_state())

    s.append(PageBreak())
    s.append(P("3. Šta C++ izvodi unutar jednog bloka", h2))
    s.append(diagram_block())
    s.append(P("Redoslijed je isti kao u " + code("WanTransformerBlock.forward") + " i " + code("WanAttention.forward") +
               " za T3K konfiguraciju (Linear topologija, tensor parallel 4, sequence parallel 2, FSDP težine). Svaki " + code("all_gather") +
               " i " + code("reduce_scatter") + " koristi perzistentne bafere i semafore koje drži " + code("CclScope") + ".", caption))

    s.append(P("4. Šta se promijenilo u kodu", h2))
    s.append(table([
        ["Fajl", "Šta radi"],
        [code("ext/wan_blocks.hpp"), "novo: " + code("WanBlocks") + ", " + code("CclScope") + ", " + code("block_forward") + ", " + code("attention_forward") + " (cijeli blok i petlja)"],
        [code("ext/ttnn_wan_cpp.cpp"), "pojedinačne operacije kao C++ funkcije; " + code("attention_core_ring") + " sada prima " + code("N") + " kao int ili tenzor; vezivanje " + code("WanBlocks")],
        [code("ext/wan_cpp_shim.py"), code("install_blocks()") + " zamjenjuje petlju u " + code("forward") + " i " + code("inner_step") + "; " + code("CclBridge") + " daje i prima stanje " + code("CCLManager") + "-a; zakrpa izlazne projekcije"],
        [code("ext/test_shim_pipeline.py"), "cijeli pipeline: original naspram C++, bit-identičnost, vrijeme, host po bloku"],
        ["tt-metal", "<b>nije mijenjan</b>. Zakrpe su tekstualne kopije funkcija, uključuju se samo ako sha256 originala odgovara."],
    ], [48 * mm, 122 * mm]))

    s.append(P("5. Rezultati", h2))
    s.append(table([
        ["Mjerenje", "Python blokovi", "C++ petlja"],
        ["Cijeli pipeline (6 poziva u jednom procesu)", "78,46 / 78,26 / 78,12 s", "78,18 s"],
        ["Video u odnosu na referencu", "referenca", "bit-identičan (svih 6 poziva)"],
        ["Host po bloku, prazan red", "3,4–3,6 ms", "2,4–2,5 ms"],
        ["Host po prolazu od 40 blokova", "141–153 ms", "98–103 ms"],
        ["Host po generaciji (8 prolaza)", "oko 1,2 s", "oko 0,8 s"],
    ], [78 * mm, 46 * mm, 46 * mm]))
    s.append(Spacer(1, 4))
    s.append(P("<b>Šta to znači.</b> Ušteda je oko 0,4 s po generaciji i vidi se samo u mjerenju hosta. Generisanje je ograničeno čipovima, pa ukupno "
               "vrijeme ostaje isto. Preostalih 2,4 ms po bloku je sam ttnn dispatch, koji ostaje i u C++-u.", callout))

    s.append(P("Šta još nije u C++-u", h2))
    s += bullets([
        "Pipeline, scheduler, VAE dekoder i text encoder (Python).",
        "Učitavanje težina i pravljenje stanja " + code("CCLManager") + "-a (baferi, semafori); konfiguracije matmula se i dalje biraju u Pythonu.",
        "Prvi prolaz svakog transformera ide kroz Python (2 od 8 prolaza).",
        "Druge konfiguracije od T3K (Ring topologija, bez FSDP-a, galaxy): tamo ostaju Python blokovi, nije testirano.",
        "PCC jednog bloka u odnosu na referencu: provjeren je samo cijeli video (bit-identičnost).",
        "Poziv i dalje počinje iz Pythona preko nanobind-a: " + code("ttnn_wan_cpp") + " se ne može pokrenuti bez Python interpretera.",
    ])
    doc.build(s)


build()
