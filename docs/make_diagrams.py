"""
Draws the two diagrams of the README, in docs/source/_static/ (run from the repository root):

- POMMES-KUL_modules.svg: the modules of POMMES-KUL around the balancing constraint; red: added to POMMES 0.2.3, the
  version POMMES-KUL started from.
- POMMES-KUL_vs_POMMES.svg: POMMES-KUL against the latest official POMMES (OFFICIAL below); black: in both, red: only
  in POMMES-KUL, green: only in the official version.

To update a diagram, edit its lists of lines and run ``python docs/make_diagrams.py``. In a line, {...} is red and
[...] is green.
"""

import re
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent / "source" / "_static"
OFFICIAL = "POMMES 0.11.0 (2026-11-12)"
RED, GREEN, LH, FONT, W = "#e05555", "#2e8b3d", 16, "Arial, Helvetica, sans-serif", 1010


class Canvas:
    def __init__(self):
        self.parts = []

    def text(self, x, y, s, size=12, weight="normal", anchor="start", style="normal"):
        spans = ""
        for p in re.split(r"(\{[^}]*\}|\[[^\]]*\])", s):
            if p.startswith("{"):
                spans += f'<tspan fill="{RED}" font-weight="bold">{escape(p[1:-1])}</tspan>'
            elif p.startswith("["):
                spans += f'<tspan fill="{GREEN}" font-weight="bold">{escape(p[1:-1])}</tspan>'
            elif p:
                spans += escape(p)
        self.parts.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
                          f'font-style="{style}" text-anchor="{anchor}">{spans}</text>')

    def rect(self, x, y, w, h, fill="#fff", stroke="#000", width=2, rx=8):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
                          f'stroke-width="{width}"/>')

    def line(self, x1, y1, x2, y2, stroke="#000", width=1.5):
        self.parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{width}"/>')

    def arrow(self, points):
        d = "M" + " L".join(f"{x},{y}" for x, y in points)
        self.parts.append(f'<path d="{d}" fill="none" stroke="#000" stroke-width="1.5" marker-end="url(#head)"/>')

    def box(self, x, y, w, title, lines, example=None, fill="#fff", stroke="#000"):
        """A module: its file name (and LP or MILP) in a header, a line per feature; returns its height."""
        h = 34 + LH * len(lines) + (LH + 8 if example else 0) + 10
        self.rect(x, y, w, h, fill, stroke)
        self.line(x, y + 30, x + w, y + 30, stroke)
        name, kind = title.rsplit(" ", 1)
        self.parts.append(f'<text x="{x + w / 2}" y="{y + 20}" font-family="{FONT}" font-size="14" '
                          f'text-anchor="middle">{escape(name)} <tspan font-weight="bold">{escape(kind)}</tspan></text>')
        for i, s in enumerate(lines):
            self.text(x + 8, y + 48 + LH * i, s)
        if example:
            self.text(x + 8, y + 56 + LH * len(lines), example)
        return h

    def svg(self, height):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}">'
                '<defs><marker id="head" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto">'
                '<path d="M0,0 L10,4 L0,8 z" fill="#000"/></marker></defs>'
                f'<rect width="{W}" height="{height}" fill="#fff"/>' + "".join(self.parts) + "</svg>")


def layout(c, y0, top, balancing_dims, left, bottom, legend):
    """Five modules over the balancing box, a column of modules without a balance row, groups under the box."""
    bottoms = []
    for i, (title, lines, ex) in enumerate(top):
        x = 10 + 200 * i
        bottoms.append((x + 95, y0 + c.box(x, y0, 190, title, lines, ex)))
    ad_x, ad_w, ad_y, ad_h = 230, 550, max(b for _, b in bottoms) + 46, 92
    c.rect(ad_x, ad_y, ad_w, ad_h, width=1.5, rx=0)
    c.parts.append(f'<text x="{ad_x + ad_w / 2}" y="{ad_y + 24}" font-family="{FONT}" font-size="15" font-weight="bold" '
                   'text-anchor="middle" text-decoration="underline">Balancing</text>')
    c.text(ad_x + ad_w / 2, ad_y + 48, balancing_dims, size=13, anchor="middle", style="italic")
    c.text(ad_x + ad_w / 2, ad_y + 74, "demand = spillage + load shedding", size=14, anchor="middle", style="italic")
    mid = ad_y + ad_h / 2
    for cx, by in bottoms:
        if ad_x < cx < ad_x + ad_w:
            c.arrow([(cx, by), (cx, ad_y)])
        else:
            side = ad_x if cx < ad_x else ad_x + ad_w
            c.arrow([(cx, by), (cx, mid), (side, mid)])
    grp_y = ad_y + ad_h + 40
    y = grp_y
    for title, lines, ex in left:
        y += c.box(10, y, 210, title, lines, ex) + 12
    end = y
    for g, (label, fill, stroke, boxes, arrows) in enumerate(bottom):
        gx = 235 + 390 * g
        heights = []
        for i, (title, lines, ex, *colours) in enumerate(boxes):
            x = gx + 15 + 180 * i
            heights.append(c.box(x, grp_y + 18, 170, title, lines, ex, *(colours or (fill, stroke))))
            if arrows:
                c.arrow([(x + 85, grp_y + 18), (x + 85, ad_y + ad_h)])
        gw, gh = 15 + 180 * len(boxes) + 5, max(heights) + 52
        c.rect(gx, grp_y, gw, gh, fill="none", stroke="#888", width=1, rx=0)
        c.rect(gx, grp_y + gh - 18, gw, 18, fill=fill, stroke="#888", width=1, rx=0)
        c.text(gx + gw / 2, grp_y + gh - 5, label, weight="bold", anchor="middle")
        end = max(end, grp_y + gh)
    c.text(W / 2, end + 22, legend, anchor="middle")
    return end + 36


def modules():
    c = Canvas()
    by, bh = 10, 206
    c.rect(10, by, W - 20, bh, fill="#dae8fc", stroke="#6c8ebf")
    c.text(W / 2, by + 22, "Time resolution", size=15, weight="bold", anchor="middle")
    c.line(600, by + 34, 600, by + bh - 12, "#6c8ebf", 1)
    c.text(30, by + 46, "{Multi-resolution time steps} (time blocks)", size=13)
    cell, x0 = 22, 266
    rows = [("time steps", 1, "#ffffff", ""), ("conversion, combined, transport", 3, "#a9c4eb", "1 decision"),
            ("storage, process", 1, "#ffffff", ""), ("balance of a resource", 6, "#7ea6e0", "1 balance row")]
    for r, (label, length, fill, inside) in enumerate(rows):
        y = by + 60 + 30 * r
        c.text(30, y + 15, label)
        for b in range(12 // length):
            c.rect(x0 + b * length * cell, y, length * cell, 20, fill, "#6c8ebf", 1, 0)
            if inside:
                c.text(x0 + (b + 0.5) * length * cell, y + 14, inside, size=10, anchor="middle")
    c.text(x0 + 12 * cell + 8, by + 105, "L = 3 h", size=11)
    c.text(x0 + 12 * cell + 8, by + 165, "6 h", size=11)
    c.text(30, by + 192, "One decision per block of L hours; the balance of a resource on blocks derived from its "
                         "technologies, or forced.", size=11)
    c.text(615, by + 46, "{Weighted weather years} (operating conditions)", size=13)
    cap_x, cap_y = 735, by + 58
    c.rect(cap_x, cap_y, 150, 24, stroke="#6c8ebf", width=1, rx=4)
    c.text(cap_x + 75, cap_y + 16, "capacities (shared)", anchor="middle")
    for i, w in enumerate(["0.5", "0.3", "0.2"]):
        x = 625 + 125 * i
        c.rect(x, by + 118, 112, 38, stroke="#6c8ebf", width=1, rx=4)
        c.text(x + 56, by + 133, f"weather year {i + 1}", size=11, anchor="middle")
        c.text(x + 56, by + 149, f"dispatch, w = {w}", size=11, anchor="middle")
        c.arrow([(cap_x + 75, cap_y + 24), (cap_x + 75, by + 100), (x + 56, by + 100), (x + 56, by + 118)])
    c.text(800, by + 180, "operating costs = sum of w x cost of each weather year", size=11, anchor="middle")
    top = [
        ("conversion.py (LP)", ["+ availability", "+ costs (capex/opex)", "+ capacity bounds (inv/{op})", "+ lifetime",
                                "+ resource matrix", "+ ramp up/down", "+ emissions", "+ max_yearly_production",
                                "{+ max_daily_production}", "{  (for eDSR)}", "{+ max capacity factor}",
                                "{+ time blocks}"], "e.g solar_pv, wind_onshore"),
        ("storage.py (LP)", ["+ costs (capex/opex)", "+ capacity bounds (inv)", "+ lifetime",
                             "{+ charge/discharge ramp}", "+ resource matrix", "+ efficiency",
                             "{+ fixed energy-to-power}", "{  ratio (4 h battery)}", "{+ min energy-to-power}",
                             "{  ratio (salt cavern)}"], "e.g hydrostorage, battery"),
        ("transport.py (LP)", ["{+ availability}", "+ costs (capex/opex)", "+ capacity bounds (inv/{op})", "+ lifetime",
                               "{+ ramp up/down}", "+ associated resource", "+ hurdle cost", "{+ delay, linepack}",
                               "{+ trade links}", "{+ fuel and its emissions}", "{+ modes: several resources}",
                               "{  on one link}", "{+ time blocks}"], "e.g power_line, h2_pipeline"),
        ("net_import.py (LP)", ["+ cost", "+ resource", "+ maximum import", "+ emissions"], "e.g coal, methane"),
        ("combined.py (LP)", ["- mode", "+ resource matrix per mode", "+ costs (capex/opex)", "+ capacity bounds",
                              "+ lifetime", "+ ramp up/down", "+ ramp on mode change", "{+ time blocks}"],
         "e.g electric_boiler"),
    ]
    left = [("carbon.py (LP)", ["+ emissions", "+ carbon tax", "+ carbon goals", "{+ tax on groups of areas}"], None),
            ("turpe.py (LP)", ["+ grid tariff (TURPE)", "+ contract power"], None),
            ("retrofit/ (LP)", ["+ capacity transfer", "  between technologies", "{+ storage, combined,}",
                                "{  transport}"], "e.g methane to H2 pipe")]
    new = [("flexdem.py (LP)", ["- resource", "", "+ conservation interval", "+ ramp up/down", "+ max/min load ratio"],
            "e.g steel, zinc, chlorine"),
           ("process.py (MILP)", ["- mode", "- process_tech", "", "+ costs (capex/opex)", "+ capacity bounds",
                                  "+ lifetime", "+ unit size", "+ max/min load", "+ startup/shutdown cost",
                                  "+ minimum up/downtime"], "e.g bf_bof, eaf")]
    h = layout(c, by + bh + 24, top, "(area, hour or {time block}, resource, year, {condition})", left,
               [("New", "#f8cecc", "#b85450", new, True)],
               "{red}: added by POMMES-KUL to POMMES 0.2.3; pink: new modules.   Left column: no balance row "
               "(costs, policies, capacity transfers).")
    return c.svg(h)


def comparison():
    c = Canvas()
    c.text(W / 2, 28, f"POMMES-KUL compared with the official {OFFICIAL}", size=17, weight="bold", anchor="middle")
    by, bh = 44, 86
    c.rect(10, by, W - 20, bh, fill="#dae8fc", stroke="#6c8ebf")
    c.text(W / 2, by + 22, "Time resolution", size=15, weight="bold", anchor="middle")
    c.text(30, by + 46, "{Multi-resolution time steps (time blocks): one decision per block of L hours, balances on "
                        "coarser blocks}", size=13)
    c.text(30, by + 66, "Weighted weather years (operating conditions), weighted operation years   "
                        "[Benders on sub-periods (weeks)]", size=13)
    top = [
        ("conversion.py (LP)", ["+ availability", "+ costs (capex/opex)", "+ capacity bounds (inv/op)",
                                "+ lifetime", "+ resource matrix", "+ ramp up/down", "+ emissions",
                                "+ max_yearly_production", "+ must-run", "{+ max_daily_production}",
                                "{+ max capacity factor}", "{+ max cumulative production}", "{+ time blocks}",
                                "[+ ramp relative to capacity]", "[+ initial production budget]"], None),
        ("storage.py (LP)", ["+ costs (capex/opex)", "+ capacity bounds (inv)", "+ lifetime", "+ resource matrix",
                             "+ efficiency", "+ fixed energy-to-power", "  ratio (4 h battery)",
                             "{+ capacity bounds (op)}", "{+ charge/discharge ramp}", "{+ min energy-to-power}",
                             "{  ratio (salt cavern)}", "[+ initial level]"], None),
        ("transport.py (LP)", ["+ costs (capex/opex)", "+ capacity bounds (inv)", "+ lifetime",
                               "+ associated resource", "+ hurdle cost", "+ several resources on",
                               "  one link (shared capacity)", "{+ capacity bounds (op)}",
                               "{+ availability, efficiency}", "{+ ramp up/down}", "{+ delay, linepack}",
                               "{+ fuel and its emissions}", "{+ modes: resource matrix,}", "{  mode ramps}",
                               "{+ time blocks}"], None),
        ("net_import.py (LP)", ["+ import/export prices", "+ max yearly import/export", "+ emissions",
                                "{+ ceilings in expectation}", "{  over weather years}"], None),
        ("combined.py (LP)", ["- mode", "+ resource matrix per mode", "+ costs (capex/opex)",
                              "+ capacity bounds (inv)", "+ lifetime", "+ ramp up/down", "+ must-run",
                              "{+ capacity bounds (op)}", "{+ min/max load}", "{+ ramp on mode change}",
                              "{+ time blocks}", "[+ max yearly production]"], None),
    ]
    left = [("carbon.py (LP)", ["+ emissions", "+ carbon tax", "+ carbon goals", "{+ goals per area or group}",
                                "{+ tax on groups of areas}"], None),
            ("turpe.py (LP)", ["+ grid tariff (TURPE)"], None),
            ("retrofit (LP)", ["+ conversion, combined", "{+ storage, transport}"], None)]
    kul = [("flexdem.py (LP)", ["+ flexible demand in both,", "  two versions (official:", "  flexible_demand.py)"],
            None, "#fff", "#000"),
           ("process.py (MILP)", ["{+ units, startup/shutdown,}", "{  minimum up/downtime}", "{POMMES-KUL only}"],
            None, "#f8cecc", "#b85450")]
    official = [("production_group.py (LP)", ["[+ annual production cap]", "[  shared by a group of]",
                                               "[  technologies]"], None),
                ("solver/ (Benders)", ["[+ Benders decomposition]", "[  by year and condition,]",
                                  "[  on sub-periods, multi-]", "[  fidelity, by batch]", "[+ two-stage optimisation]",
                                  "[+ operation window]", "[+ pre-analysis, catalogue]"], None)]
    h = layout(c, by + bh + 24, top, "(area, hour or {time block}, resource, year, condition)", left,
               [("Demand side and industry", "#f0f0f0", "#b85450", kul, True),
                ("Only in the official version", "#d5e8d4", "#82b366", official, False)],
               f"black: in both; {{red}}: only in POMMES-KUL; [green]: only in {OFFICIAL}.")
    return c.svg(h)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "POMMES-KUL_modules.svg").write_text(modules())
    (OUT / "POMMES-KUL_vs_POMMES.svg").write_text(comparison())
    print("written", OUT)
