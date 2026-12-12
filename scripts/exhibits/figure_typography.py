"""Shared typography for the manuscript figures."""

from matplotlib import font_manager

# Use the manuscript font when installed and the bundled Matplotlib face elsewhere.
AVAILABLE = {entry.name for entry in font_manager.fontManager.ttflist}
FONT = next(f for f in ("Arial", "DejaVu Sans") if f in AVAILABLE)
TEXT_COLOR = "#1A1A1A"
TEXT_STYLE = {
    "font.family": FONT,
    "text.color": TEXT_COLOR,
    "axes.labelcolor": TEXT_COLOR,
    "axes.titlecolor": TEXT_COLOR,
    "xtick.labelcolor": TEXT_COLOR,
    "ytick.labelcolor": TEXT_COLOR,
    "legend.labelcolor": TEXT_COLOR,
}


def fit_fallback(fig):
    """Match the narrower Arial labels when rendering with DejaVu Sans."""
    if TEXT_STYLE["font.family"] == "DejaVu Sans":
        from matplotlib.text import Text

        for item in fig.findobj(Text):
            item.set_fontsize(item.get_fontsize() * 0.88)
