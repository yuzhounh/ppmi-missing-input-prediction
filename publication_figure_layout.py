"""Physical output size and type sizes for the manuscript's statistical figures."""
from pathlib import Path
import re
import numpy as np
from matplotlib.collections import Collection, PathCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.textpath import TextPath


def _wrap(text, limit, size, bold=False):
    lines = []
    for paragraph in text.split("\n"):
        line = ""
        for word in re.findall(r"[^\s$]*(?:\$[^$]*\$[^\s$]*)+|\S+", paragraph):
            trial = (line + " " + word).strip()
            if line and TextPath(
                (0, 0), trial, size=size,
                prop={"family": "Arial", "weight": "bold" if bold else "normal"},
            ).get_extents().width > limit:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
    return "\n".join(lines)


def save_publication_figure(fig, output, **kwargs):
    spec = FIGURE_DIMENSIONS_MM.get(Path(output).stem)
    if spec is not None:
        width, height, old_width, old_placed = spec
        if not getattr(fig, "_manuscript_figures_configured", False):
            fig._manuscript_figures_configured = True
            fig.set_size_inches(width / 25.4, height / 25.4)
            old_scale = old_placed / old_width
            for artist in {id(a): a for a in fig.findobj()}.values():
                if isinstance(artist, Line2D):
                    artist.set_linewidth(artist.get_linewidth() * old_scale)
                    artist.set_markersize(artist.get_markersize() * old_scale)
                    artist.set_markeredgewidth(artist.get_markeredgewidth() * old_scale)
                elif isinstance(artist, Collection):
                    artist.set_linewidths(np.asarray(artist.get_linewidths()) * old_scale)
                    if isinstance(artist, PathCollection):
                        artist.set_sizes(np.asarray(artist.get_sizes()) * old_scale ** 2)
                elif isinstance(artist, Patch):
                    artist.set_linewidth(artist.get_linewidth() * old_scale)
            for ax in fig.axes:
                ax.tick_params(axis="both", labelsize=7)
                ax.xaxis.label.set_fontsize(8)
                ax.yaxis.label.set_fontsize(8)
                panel = ax.get_subplotspec()
                columns = panel.get_gridspec().ncols if panel else 1
                width_pt = width * 72 / 25.4 * 0.73 / columns
                for where in ("left", "center", "right"):
                    title = ax.get_title(loc=where)
                    if title:
                        ax.set_title(_wrap(title, width_pt, 8.5, True), loc=where, fontsize=8.5)
                if ax.get_xlabel():
                    ax.xaxis.label.set_text(_wrap(ax.get_xlabel(), width_pt, 8))
            for legend in [*fig.legends, *(ax.get_legend() for ax in fig.axes if ax.get_legend())]:
                legend.set_frame_on(True)
                legend.get_frame().set_edgecolor("#cccccc")
                legend.get_frame().set_linewidth(0.65)
                legend.get_frame().set_facecolor("white")
                legend.get_frame().set_alpha(0.85)
                for text in legend.get_texts():
                    text.set_fontsize(7.5)
            for legend in fig.legends:
                legend.set_bbox_to_anchor(None)
                legend.set_loc("outside lower center")
            if Path(output).stem in TIGHT_LAYOUT_FIGURES:
                fig.tight_layout(pad=1)
            elif Path(output).stem not in MANUAL_LAYOUT_FIGURES:
                fig.set_layout_engine("constrained", h_pad=0.063, hspace=0.057)
        kwargs.pop("bbox_inches", None)
    if Path(output).stem in PANEL_CLEARANCE_FIGURES:
        from panel_clearances import apply_panel_clearances
        apply_panel_clearances(fig)
    fig.savefig(output, **kwargs)


FIGURE_DIMENSIONS_MM = {'figure2_validation_calibration': (160, 80, 225.568, 137.6), 'figure3_validation_error': (160, 89, 237.587, 137.6), 'figureS1_missingness': (136, 94, 156.899, 136.0), 'wide_permutation_importance': (121.6, 144, 193.04, 121.6)}
TIGHT_LAYOUT_FIGURES = set()
MANUAL_LAYOUT_FIGURES = set()


PANEL_CLEARANCE_FIGURES = {
    'figure2_validation_calibration',
    'figure3_validation_error',
}
