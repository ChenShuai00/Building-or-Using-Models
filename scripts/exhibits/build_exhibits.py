"""Build and check Figures 2–5 and Tables 6–9 from the selected estimates."""
import argparse
import gc
import hashlib
from pathlib import Path

import matplotlib as mpl
import pandas as pd
from PIL import Image

import exhibit_io as paths


# SHA-256 of every ampersand-delimited row in the corresponding manuscript
# table, with line boundaries preserved and surrounding whitespace removed.
TABLE_REFERENCE = {
    "table6_rq1.tex": "ed5d1b4ceadf0734917da91dc75f67ac4ce8b5a29968966565e0c7bc32dff416",
    "table7_rq2_activities.tex": "ad82d29ba1bdb2fb90c09cc1034ec698bc1a819e6797569dc92583401340f091",
    "table8_rq3_gelbach.tex": "abbc53828d9bed68b38357f8f63ffe8c539bcdd365f67965c9f90dc4c455677f",
    "table9_rq4.tex": "a076d2487c958151d34ce3035a9f7d0a5ae61cb88cef38beb9f128986a88e80c",
}

# Manuscript PNG sizes in pixels. The font and rasterizer may vary by platform.
FIGURE_REFERENCE = {
    "figure2_descriptive": (4251, 2173),
    "figure3_rq1": (4440, 3180),
    "figure4_rq2_forest": (7680, 2640),
    "figure5_rq4": (6360, 3030),
}


def check_outputs():
    references = paths.FROZEN / "exhibits"
    figures = paths.OUT / "figures"
    for stem, size in FIGURE_REFERENCE.items():
        with Image.open(figures / f"{stem}.png") as image:
            if image.format != "PNG" or image.size != size:
                raise ValueError(f"{stem} has an unexpected raster format or size.")
            image.verify()
        with (figures / f"{stem}.pdf").open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                raise ValueError(f"{stem} has no PDF header.")
        caption = (figures / f"{stem}_caption.tex").read_text(encoding="utf-8")
        if not caption.startswith(r"\caption") or r"\label{fig:" not in caption:
            raise ValueError(f"{stem} has an incomplete caption.")
    for filename, digest in TABLE_REFERENCE.items():
        table = paths.OUT / "tables" / filename
        rows = [s.strip() for s in table.read_text(encoding="utf-8").splitlines() if " & " in s]
        if hashlib.sha256("\n".join(rows).encode()).hexdigest() != digest:
            raise ValueError(f"{filename} differs from the manuscript at display precision.")
    for subdir, files in {
        "figures": ["fig2_panel_a_data", "fig2_panel_b_data", "fig2_panel_c_data",
                    "fig3_panel_a_data", "fig3_panel_b_data", "fig3_panel_c_data",
                    "fig4_rq2_forest_data", "fig5_panel_a_data", "fig5_panel_b_data"],
        "tables": ["table6_rq1", "table7_rq2_activities", "table8_rq3_gelbach", "table9_rq4"],
    }.items():
        for name in files:
            generated = pd.read_csv(paths.OUT / subdir / (name + ".csv"))
            reference = pd.read_csv(references / (name + ".csv"))
            pd.testing.assert_frame_equal(generated, reference, obj=name, check_exact=False,
                                          atol=1e-7, rtol=1e-8)
    print("Verified four figures, four manuscript tables, four summary CSVs and nine figure datasets.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=paths.FROZEN, help="RQ results directory")
    parser.add_argument("--out", type=Path, default=paths.OUT, help="Output directory")
    args = parser.parse_args()
    paths.configure(args.results, args.out)
    if not __debug__:
        raise RuntimeError("Run without Python optimization to enable all consistency checks.")

    import build_table6_rq1
    import build_table7_rq2
    import generate_table8
    import build_table9_rq4
    import plot_figure2_descriptive
    import plot_figure3_rq1
    import plot_figure4_rq2_forest
    import plot_figure5_rq4

    for module in (build_table6_rq1, build_table7_rq2, generate_table8, build_table9_rq4,
                   plot_figure2_descriptive, plot_figure3_rq1, plot_figure4_rq2_forest, plot_figure5_rq4):
        print(f"Running {module.__name__}", flush=True)
        with mpl.rc_context():
            module.main()
        gc.collect()
    check_outputs()


if __name__ == "__main__":
    main()
