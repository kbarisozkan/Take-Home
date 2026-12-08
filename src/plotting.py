"""Shared matplotlib styling for all figures."""
COLORS = {
    "valid": "#257de0",    # blue  - valid procedures / primary series
    "alt": "#f47230",      # orange - comparison series
    "invalid": "#ec4647",  # red   - INVALID (demonstration only)
    "text": "#191919",
    "muted": "#666666",
    "grid": "#e0e0e0",
    "box": "#f4f4f4",
}


def style_axes(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(COLORS["muted"])
    ax.tick_params(colors=COLORS["muted"], labelsize=9)
    ax.yaxis.label.set_color(COLORS["text"])
    ax.xaxis.label.set_color(COLORS["text"])
    if grid_axis:
        ax.grid(axis=grid_axis, color=COLORS["grid"], linewidth=0.8)
        ax.set_axisbelow(True)
