"""Docs for the Nine Gate puzzle box export: SOLUTION.md / SOLUTION.pdf, dimensions.md, PRINT_NOTES.md."""
from pathlib import Path
import textwrap

from PIL import Image, ImageDraw, ImageFont

import puzzle_box as P


def _f(v, d=2):
    return f"{v:.{d}f}".rstrip("0").rstrip(".")


ASSEMBLY = [
    "Stand the shell upright. From underneath, slide the LEFT panel up into its dovetail track (outer face outward, finger arm "
    "inward). The arm passes up through the slot in the bottom; push until the panel stops (it now sticks up above the top).",
    "Slide the DRAWER in from the front, all the way back.",
    "Slide the LOCKING BAR into the dovetail groove on the shelf from the front, wide face down, peg up, and push it back as far as it goes.",
    "Turn the DIAL so 9 faces the pointer (the small triangle on the top, front edge), line its tooth up with the notch in the well, "
    "lower it in and press it fully down. The peg under it drops into the cam groove.",
    "Still pressed, turn the dial back from 9 to 6.",
    "Slide the FRONT panel in from the right side until it stops (its tongues run in grooves under the top and above the floor).",
    "Still pressed, turn the dial back to 3. Between 5 and 4 the bar slides forward into the pocket in the front panel. "
    "At 3 lift the dial up, then turn it back to 1.",
    "Push the left panel back down until it sits flush. The box is now locked.",
]


def solution_steps(p):
    st = P.stack(p)
    steps = [
        f"Slide the LEFT side panel UP about {_f(p.lift)} mm until it stops. It now stands above the top and a slot shows "
        "at the bottom. Inside, its finger has moved off the dial's tooth, so the dial can turn.",
        f"Turn the dial anticlockwise (the only way it will go) to 3, press it DOWN about {_f(p.travel)} mm, then (still pressed) turn it on to 6. "
        "Pressing at 1 or 2 also sinks the dial, but those are dead ends: lift it and carry on.",
        "At 6 the cam under the dial has pulled the locking bar back. Slide the FRONT panel to the RIGHT and off.",
        "Pull the DRAWER (gift compartment) out by the finger notch.",
    ]
    if p.pocket_r > 0:
        steps.append(f"Bonus: turn the dial on to 9 and lift it straight out. The hollow under the dial is the secret pocket "
                     f"({_f(2 * p.pocket_r, 1)} mm wide x {_f(p.pocket_h + p.pocket_r, 0)} mm deep), just right for a ring or a rolled note.")
    else:
        steps.append("At 9 the dial lifts out (used for assembly; the mini has no secret pocket).")
    return steps


def write_docs(out: Path, summary: dict):
    out = Path(out)
    S = {k: P.SIZES[k] for k in summary}
    # ------------------------------------------------------------------ SOLUTION.md
    L = ["# Nine Gate puzzle box: assembly and solution", "",
         "An original 4-step sequential-discovery box: a plain cube with a numbered 1-9 dial on top. "
         "There's no hardware, no magnets and no glue.", "",
         "![assembled](renders/main_assembled_side.png)", "",
         "## Parts (print one of each)", "", "| Part | Print orientation |", "|---|---|"]
    for k in P.PART_ORDER:
        L.append(f"| {P.PART_LABEL[k]} | {P.PRINT_NOTE[k]} |")
    L += ["", "![exploded](renders/main_exploded.png)", "", "## Solution", ""]
    for i, t in enumerate(solution_steps(S["main"]), 1):
        L.append(f"{i}. {t}")
    L += ["", "![sequence](renders/main_solution_sequence.png)", "",
          "## How it works (spoiler)", "",
          "- The left panel carries a hidden finger that blocks a tooth on the dial drum.",
          "- Two fixed pins in the dial well run in a two-level maze cut into the drum. Pressing the dial at 3 is the only way "
          "into the lower track, which runs from 3 to 9. Pressing at 1 or 2 drops into blind pockets.",
          "- A spiral cam groove under the dial drives the locking bar. The bar sits in a pocket in the front panel until "
          "you turn from 5 to 6.",
          "- The drawer is held by the front panel. At 9 the maze, tooth notch and cam groove all line up so the dial lifts out.", "",
          "![locked](renders/main_mechanism_locked.png)", "", "![open](renders/main_mechanism_open.png)", "",
          "## Assembly (and re-locking)", ""]
    for i, t in enumerate(ASSEMBLY, 1):
        L.append(f"{i}. {t}")
    L += ["", "To re-lock a solved box, follow assembly steps 4-8 (drawer in, dial back in at 9, front panel on, dial 9 -> 3 pressed, lift, back to 1, left panel down).", "",
          "## Mini (65.45 mm)", "",
          "The mini uses the same mechanism and the same 4 steps at half size. "
          f"Its left panel slides {_f(S['mini'].lift)} mm, the dial presses {_f(S['mini'].travel)} mm, and it has no secret pocket "
          "(the drum is too small). See renders/mini_*.png.", ""]
    (out / "SOLUTION.md").write_text("\n".join(L))

    # ------------------------------------------------------------------ dimensions.md
    D = ["# Nine Gate puzzle box v1: dimensions, cubit mapping and clearances", "",
         "Royal cubit = 523.6 mm. Only halving fractions are used: 1/2 = 261.8, 1/4 = 130.9, 1/8 = 65.45, 1/16 = 32.725, "
         "1/32 = 16.3625, 1/64 = 8.18125 mm.", ""]
    for size, sm in summary.items():
        p = S[size]; st = P.stack(p); r = sm["report"]
        D += [f"## {size} ({_f(p.S)} mm)", "", "| Dimension | mm | Cubit |", "|---|---|---|"]
        cub = r["cubit"]
        rows = [("Outer cube", p.S, cub.get("outer cube", "")), ("Dial disc OD", p.dial_od, cub.get("dial OD", "")),
                ("Drawer inner height", r["drawer_inner_mm"][2], cub.get("drawer inner height", "- (skipped: the 1/32 would cut the drawer to 16 mm deep)" if size == "mini" else "")),
                ("Drawer inner width x depth", f"{_f(r['drawer_inner_mm'][0])} x {_f(r['drawer_inner_mm'][1])}", "- (no fraction fits)"),
                ("Dial drum diameter", 2 * p.Rd, "-"), ("Dial proud of top (up / pressed)", f"{_f(p.proud)} / {_f(p.proud - p.travel)}", "-"),
                ("Dial press travel", p.travel, "-"), ("Left panel lift (to hidden stop)", p.lift, "-"),
                ("Bar stroke / engagement in front panel", f"{_f(p.r_lock - p.r_unl)} / {_f(p.pocket_depth - p.slide_clr)}", "-"),
                ("Walls (top/bottom/back/right, inner left)", f"{_f(p.wall)}, {_f(p.inner_wall)}", "-"),
                ("Panels (left, front)", p.panel_t, "-")]
        if p.pocket_r > 0:
            rows.append(("Secret pocket (dia x depth)", f"{_f(2 * p.pocket_r)} x {_f(p.pocket_h + p.pocket_r, 1)}", "-"))
        for a, b, c in rows:
            D.append(f"| {a} | {b if isinstance(b, str) else _f(b, 4)} | {c} |")
        D += ["", "| Clearance | mm |", "|---|---|",
              f"| Sliders (panels, bar, drawer), per side | {_f(p.slide_clr)} |",
              f"| Dial in its well, per side | {_f(p.dial_clr)} |",
              f"| Maze pins to groove (each side / radial) | {_f(p.dial_clr)} / 0.3 |",
              f"| Finger tip to drum | {_f(p.finger_clr)} |",
              f"| Dial flare to countersink when pressed (vertical) | {_f(st.g_up - p.travel, 2)} |", "",
              "| Part | Volume cm3 | Print size mm |", "|---|---|---|"]
        for k in P.PART_ORDER:
            pi = sm["parts"][k]
            D.append(f"| {P.PART_LABEL[k]} | {pi['volume_cm3']} | {' x '.join(_f(e, 1) for e in pi['extents_mm'])} |")
        D.append("")
    (out / "dimensions.md").write_text("\n".join(D))

    # ------------------------------------------------------------------ PRINT_NOTES.md
    N = ["# Nine Gate v1: print notes (Orca, Ender 2, PLA, 0.4 nozzle). Nothing here is sliced.", "",
         "Every STL is already in print orientation, flat on z = 0. Print with no supports.", "",
         "| Part | Orientation | Layer | Walls | Infill | Notes |", "|---|---|---|---|---|---|",
         "| Shell | back face down, open front up | 0.2 | 4 | 15% gyroid | The 130.9 tall part. Bridges are 8 mm or less (bore roof, groove roofs). Slow outer wall so the track grooves stay true. |",
         "| Left panel | outer face down, arm up | 0.2 | 3 | 20% | The finger arm stands about 45 mm tall. Use 4 walls round it, or 100% infill in the arm, for a strong root. A 5 mm brim helps. |",
         "| Front panel | outer face down | 0.2 | 3 | 15% | The pocket for the bar faces up. |",
         "| Dial | drum down, numerals up | 0.16 | 4 | 20% | 0.16 mm keeps the raised numerals and maze crisp. Optional: ironing on the top. |",
         "| Locking bar | wide face down, peg up | 0.16 | 4 | 100% | Small part, print solid. The peg must be sound. |",
         "| Drawer | floor down | 0.2 | 3 | 15% | |", "",
         "## Orca settings (start from master_V4_fixes@Ender2)", "",
         "- Nozzle 225 C (your usual), bed 60 C. Max volumetric speed 6 mm3/s (your flow test).",
         "- Elephant-foot compensation 0.15 mm. This matters: the panels, bar and drawer all slide on their first layers.",
         "- Seam: aligned, at the back. Outer wall 25-30 mm/s. First layer 20 mm/s.",
         "- Supports OFF. Overhang slow-down ON. Bridge flow 0.9-0.95.",
         "- The fits are 0.3 mm per side for sliders and 0.35 for the dial (mini: 0.25 / 0.30). Don't use any XY hole/contour compensation.",
         "- Print order for a first build: front panel + bar (quick), then the shell. Test-slide them before printing the rest.", "",
         "## Mini (65.45 mm)", "",
         "- Use 0.12-0.16 mm layers for the shell, dial and bar. The maze pins are 1.8 mm diamonds and the peg is 2 mm.",
         "- Print the bar solid. The peg on the mini is the most fragile feature.", "",
         "## Fit check after printing", "",
         "1. The bar should slide freely in the shelf groove and can't lift out.",
         "2. The front panel should slide in its grooves with no force.",
         "3. The dial should drop in at 9 and turn freely when pressed.",
         "4. If a slider is tight, lightly sand the tongue (not the groove) and rub on candle wax or dry PTFE.", ""]
    (out / "PRINT_NOTES.md").write_text("\n".join(N))

    _pdf(out, S)


def _font(n, bold=False):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", n)
    except Exception:
        return ImageFont.load_default()


def _pdf(out: Path, S):
    W, H, M = 1654, 2339, 110          # A4 @ 200 dpi
    F, FB, FT = _font(30), _font(36, True), _font(54, True)
    pages = []

    def page():
        im = Image.new("RGB", (W, H), "white"); pages.append(im); return im, ImageDraw.Draw(im)

    def para(dr, y, text, font=F, width=88, gap=10, indent=0):
        for line in textwrap.wrap(text, width):
            dr.text((M + indent, y), line, fill=(20, 20, 20), font=font); y += font.size + gap
        return y + 8

    def pic(im, y, path, maxw=W - 2 * M, maxh=900):
        p = Image.open(path).convert("RGB"); p.thumbnail((maxw, maxh)); im.paste(p, ((W - p.width) // 2, y)); return y + p.height + 20

    im, dr = page()
    dr.text((M, M), "Nine Gate puzzle box", font=FT, fill=(10, 10, 10))
    y = M + 90
    y = para(dr, y, "Assembly and solution guide (main 130.9 mm, mini 65.45 mm). 6 printed parts, no hardware.")
    y = pic(im, y, out / "renders" / "main_assembled_side.png", maxh=820)
    dr.text((M, y), "Solution", font=FB, fill=(10, 10, 10)); y += 56
    for i, t in enumerate(solution_steps(S["main"]), 1):
        y = para(dr, y, f"{i}. {t}", width=84)
    im, dr = page()
    dr.text((M, M), "Solution, step by step", font=FB, fill=(10, 10, 10))
    y = pic(im, M + 70, out / "renders" / "main_solution_sequence.png", maxh=1100)
    y = pic(im, y, out / "renders" / "main_dial_top.png", maxh=700)
    im, dr = page()
    dr.text((M, M), "Parts and assembly", font=FB, fill=(10, 10, 10))
    y = pic(im, M + 70, out / "renders" / "main_exploded.png", maxh=900)
    for i, t in enumerate(ASSEMBLY, 1):
        y = para(dr, y, f"{i}. {t}", width=84)
    y = para(dr, y, "To re-lock a solved box, repeat assembly steps 4-8.")
    im, dr = page()
    dr.text((M, M), "How it works (spoiler)", font=FB, fill=(10, 10, 10))
    y = pic(im, M + 70, out / "renders" / "main_mechanism_locked.png", maxh=900)
    y = pic(im, y, out / "renders" / "main_mechanism_open.png", maxh=900)
    im, dr = page()
    dr.text((M, M), "Mini (65.45 mm)", font=FB, fill=(10, 10, 10))
    y = para(dr, M + 70, f"Same 4 steps at half size: the left panel slides {_f(S['mini'].lift)} mm and the dial presses "
                          f"{_f(S['mini'].travel)} mm. No secret pocket.")
    y = pic(im, y, out / "renders" / "mini_solution_sequence.png", maxh=1100)
    y = pic(im, y, out / "renders" / "mini_assembled_side.png", maxh=600)
    pages[0].save(out / "SOLUTION.pdf", save_all=True, append_images=pages[1:], resolution=200)
