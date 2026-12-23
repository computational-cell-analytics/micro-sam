"""Set the text of a finished figure in Arial, without drawing the figure again.

Nature Methods asks for Arial or Helvetica. The figures made before Arial was installed (see 'plot_style.py') name
Liberation Sans in their svg. Liberation Sans has the letter widths of Arial, so the script only puts Arial first in
the font names of the svg, and exports the pdf and the png from it again with rsvg-convert, as the plot scripts do.
It is for the figures whose inputs are not there anymore (Figure 4); all others are better made again.
The files from before are kept in '<folder>/before_arial'.

Usage:

    python refont_figure.py figures/final/figure_4.svg
"""

import os
import re
import shutil
import argparse
import subprocess

from PIL import Image

from plot_style import FONT_DIRS

FONTS = "Arial, 'Liberation Sans', 'DejaVu Sans', sans-serif"
IMAGE_DPI = 1200


def refont(svg):
    """Return the svg text with Arial as the first font of all text, and the number of changed font names."""
    svg, n_styles = re.subn(r"font-family:\s*'Liberation Sans'[^;\"]*", f"font-family: {FONTS}", svg)
    svg, n_attributes = re.subn(r'font-family="[^"]*Liberation Sans[^"]*"', f'font-family="{FONTS}"', svg)
    return svg, n_styles + n_attributes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("svg", help="The svg of the figure. Its pdf and png are next to it.")
    parser.add_argument("--dpi", type=int, default=IMAGE_DPI, help="The resolution of the png.")
    args = parser.parse_args()

    if not os.path.exists(os.path.join(FONT_DIRS[0], "arial.ttf")):
        raise FileNotFoundError(f"Arial is not in '{FONT_DIRS[0]}', so the export would not use it.")

    base = os.path.splitext(args.svg)[0]
    backup = os.path.join(os.path.dirname(base), "before_arial")
    os.makedirs(backup, exist_ok=True)
    for extension in ("svg", "pdf", "png"):
        target = os.path.join(backup, f"{os.path.basename(base)}.{extension}")
        if os.path.exists(f"{base}.{extension}") and not os.path.exists(target):
            shutil.copy2(f"{base}.{extension}", target)

    with open(args.svg) as f:
        svg, n_changed = refont(f.read())
    with open(args.svg, "w") as f:
        f.write(svg)

    # SOURCE_DATE_EPOCH fixes the date in the pdf.
    env = dict(os.environ, SOURCE_DATE_EPOCH="0")
    subprocess.run(["rsvg-convert", "-u", "-f", "pdf", "-o", f"{base}.pdf", args.svg], check=True, env=env)
    dpi = str(args.dpi)
    subprocess.run(
        ["rsvg-convert", "-u", "-f", "png", "-d", dpi, "-p", dpi, "-b", "white", "-o", f"{base}.png", args.svg],
        check=True, env=env,
    )
    # rsvg-convert writes no resolution into the png, so we add it.
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(f"{base}.png") as image:
        image.load()
    image.save(f"{base}.png", dpi=(args.dpi, args.dpi))
    print(f"Set {n_changed} font names to Arial in '{args.svg}' and exported the pdf and the png again.")


if __name__ == "__main__":
    main()
