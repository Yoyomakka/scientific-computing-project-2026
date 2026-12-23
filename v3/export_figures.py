"""Export one numbered PDF per figure from the seven-page replay workspace.

The six plots come from newly computed SVGs. The other four figures embed
the verified model outputs at their original resolution with vector labels.
"""

import json
from pathlib import Path

import matplotlib
import typst

SOURCE = Path("paper/src")
OUTPUT = Path("figures")
CHARTS = {1: "orders", 2: "pilot", 4: "nodes", 7: "budgets", 8: "primary", 10: "reuse"}
# Figure number -> descriptive filename, number of columns, image width in points.
PANELS = {
    3: ("sdxl_pancakes", 3, 130.05),
    5: ("sd15_street", 5, 93.6),
    6: ("sdxl_bedroom", 4, 109.71),
    9: ("sd15_giraffe", 3, 123.55),
}


def render(number, name, content):
    """Use the report's 488 pt column width and PDF 1.5 color profile."""
    source = "#set page(width: 488pt, height: auto, margin: 0pt)\n" + content
    # Matplotlib ships DejaVu Sans, even on machines without system fonts.
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    pdf = typst.compile(
        source.encode("utf-8"),
        root=str(SOURCE.resolve()),
        font_paths=[str(fonts)],
        pdf_tags=False,
        pdf_standards=["1.5"],
        timestamp=1797897600,
    )
    (OUTPUT / f"fig{number:02d}_{name}.pdf").write_bytes(pdf)


def panel(number, width, records):
    """Rebuild the two labels under each image from the matched solver row."""
    labels = {
        "propagation": "Prop." if number == 5 else "Propagation",
        "reference": "Native",
        "fullcost": "Native",
        "local": "Local",
        "shape": "Historical",
    }
    cells = []
    for key, row in records:
        method = labels[row["method"].split("_")[0]]
        loss = (
            "Reference"
            if row["method"] == "reference_400"
            else "MSE\u2003" + row["mse4"]
        )
        cells.append(
            f'stack(image("images/{key}.png", width: {width}pt),'
            f'4.5pt, text(weight: "bold")[{method} · {int(row["nfe"])}]'
            f', 1pt, text(fill: rgb("#385267"))[{loss}])'
        )
    return (
        '#set text(font: ("Helvetica", "Arial", "DejaVu Sans"), size: 8.7pt, top-edge: 7pt, bottom-edge: -3pt, fill: rgb("#152D44"))\n'
        "#set par(spacing: 0pt, leading: 0pt)\n"
        "#set align(center)\n"
        f"#grid(columns: ({width}pt,) * {len(cells)}, column-gutter: 5pt, align: center,"
        + ",".join(cells)
        + ")"
    )


def main():
    """Require all 15 source images exactly once in the four report panels."""
    OUTPUT.mkdir()
    examples = json.loads((SOURCE / "figures/examples.json").read_text())
    for number, name in CHARTS.items():
        render(number, name, f'#image("figures/{name}-en.svg", width: 488pt)')
    for number, (name, count, width) in PANELS.items():
        keys = [f"{number}-{index}" for index in range(count)]
        records = [(key, examples.pop(key)) for key in keys]
        render(number, name, panel(number, width, records))
    if examples:
        raise ValueError(f"Unexpected example images: {list(examples)}")
    print("Exported 10 numbered figures and 2 tables.", OUTPUT.resolve().parent)


if __name__ == "__main__":
    main()
