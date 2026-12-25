# src/visualization.py

import colorsys
import json
from functools import lru_cache
from pathlib import Path
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.collections import PolyCollection
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

from src.utils import (
    _extract_resource_columns,
    join_stage_columns,
    load_stage_profiles,
    parse_filename_metadata,
)

FIGURES_DIR = Path("results/figures")
BOOTSTRAP_PATH = "results/internal_validation_bootstrap/aggregated.json"
STATS_DIR = Path("results/stats")

# Fallback for config/visualization.yaml `significance.levels`, so a config
# predating that block still renders markers.
_DEFAULT_SIG_LEVELS = {"***": 0.001, "**": 0.01, "*": 0.05}


# ===========================================================
# DATA LOADING
# ===========================================================


def load_internal_validation_bootstrap(path=BOOTSTRAP_PATH):
    """Flatten aggregated bootstrap JSON into a merged DataFrame (test split only for metrics)."""
    with open(path) as f:
        data = json.load(f)

    key_cols = ["mode", "n_bits", "synth_scale", "model", "dataset", "seed"]

    metric_records = []
    for raw_mode, models in data.get("metrics", {}).items():
        meta = parse_filename_metadata(raw_mode)
        for model_name, datasets_map in models.items():
            for dataset_name, entries in datasets_map.items():
                for entry in entries:
                    if entry.get("split") != "test":
                        continue
                    metric_records.append({
                        "mode": meta["mode"],
                        "n_bits": meta["n_bits"],
                        "synth_scale": meta["synth_scale"],
                        "model": model_name,
                        "dataset": dataset_name,
                        "seed": entry["seed"],
                        **entry.get("metrics", {})
                    })

    resource_records = []
    for raw_mode, models in data.get("resource_profiles", {}).items():
        meta = parse_filename_metadata(raw_mode)
        for model_name, datasets_map in models.items():
            for dataset_name, entries in datasets_map.items():
                for entry in entries:
                    resource_records.append({
                        "mode": meta["mode"],
                        "n_bits": meta["n_bits"],
                        "synth_scale": meta["synth_scale"],
                        "model": model_name,
                        "dataset": dataset_name,
                        "seed": entry["seed"],
                        # Timing sourced from CPU time (contention-robust on the
                        # shared cluster), not wall clock. See _extract_resource_columns.
                        "train_time": sum(entry.get("training_cpu_time", {}).values()),
                        "synth_fit_time": entry.get("training_cpu_time", {}).get("synthesis_fit"),
                        "fhe_fit_time": entry.get("training_cpu_time", {}).get("training_fit"),
                        "fhe_compile_time": entry.get("training_cpu_time", {}).get("training_compile"),
                        "inf_time_total": entry.get("inference_time", {}).get("cpu_total"),
                        "inf_time_per_sample": entry.get("inference_time", {}).get("cpu_per_sample"),
                        "mem_train_avg": entry.get("memory", {}).get("training", {}).get("average_mb"),
                        "mem_train_peak": entry.get("memory", {}).get("training", {}).get("peak_mb"),
                        "mem_inf_avg": entry.get("memory", {}).get("inference", {}).get("average_mb"),
                        "mem_inf_peak": entry.get("memory", {}).get("inference", {}).get("peak_mb"),
                        "model_size_mb": entry.get("storage", {}).get("model_size_mb"),
                        "data_size_mb": entry.get("storage", {}).get("data_size_mb"),
                        "circuit_complexity": entry.get("fhe", {}).get("circuit_complexity"),
                    })

    metrics_df = pd.DataFrame(metric_records)
    profiles_df = pd.DataFrame(resource_records)

    if metrics_df.empty:
        return profiles_df
    if profiles_df.empty:
        return metrics_df

    return pd.merge(metrics_df, profiles_df, on=key_cols, how="outer")


def _metrics_dir_from_config(models_cfg_path="config/models.yaml"):
    cfg = load_config(models_cfg_path)
    return cfg.get("output", {}).get("results_dir", "results/metrics")


def _profiles_dir_from_config(resource_cfg_path="config/resource_profiling.yaml"):
    cfg = load_config(resource_cfg_path)
    return cfg.get("logging", {}).get("output_dir", "results/resource_profiles")


def load_simple_bootstrap(
    metrics_dir=None,
    profiles_dir=None,
):
    """
    Load simple bootstrap results from per-file JSONs.

    Metrics files store each metric as a list of per-iteration values (one list
    per bootstrap iteration). Resource profiles are single scalar measurements.
    Returns a DataFrame with one row per bootstrap iteration per
    (mode, model, dataset) combination, with resource columns joined as constants.
    """
    if metrics_dir is None:
        metrics_dir = _metrics_dir_from_config()
    if profiles_dir is None:
        profiles_dir = _profiles_dir_from_config()

    key_cols = ["mode", "n_bits", "synth_scale", "model", "dataset"]

    def _load_json_first(p):
        """Load the first complete JSON object from a file, ignoring any trailing content."""
        with open(p) as f:
            content = f.read().strip()
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            obj, _ = json.JSONDecoder().raw_decode(content)
            return obj

    metric_records = []
    for path in Path(metrics_dir).glob("*.json"):
        data = _load_json_first(path)
        meta = parse_filename_metadata(path.name)
        metrics = data.get("metrics", {})
        n = max((len(v) for v in metrics.values() if isinstance(v, list)), default=0)
        for i in range(n):
            metric_records.append({
                "mode": meta["mode"],
                "n_bits": meta["n_bits"],
                "synth_scale": meta["synth_scale"],
                "model": meta["model"],
                "dataset": meta["dataset"],
                "bootstrap_iter": i,
                **{k: v[i] for k, v in metrics.items() if isinstance(v, list) and i < len(v)},
            })

    # The stage profiles (generator fit, synthetic draw, preprocessing) have no
    # metrics file, so the how="left" merge below drops them. Their costs are joined
    # onto the classifier rows that inherit them instead, by the same helper
    # aggregate_metrics_csv uses, so the figures and the CSV cannot diverge.
    stages = load_stage_profiles(profiles_dir)

    profile_records = []
    for path in Path(profiles_dir).glob("*.json"):
        data = _load_json_first(path)
        meta = parse_filename_metadata(path.name)
        # Timing sourced from CPU time (contention-robust on the shared cluster),
        # not wall clock. See _extract_resource_columns.
        resources = _extract_resource_columns(data)
        profile_records.append({
            "mode": meta["mode"],
            "n_bits": meta["n_bits"],
            "synth_scale": meta["synth_scale"],
            "model": meta["model"],
            "dataset": meta["dataset"],
            **resources,
            **join_stage_columns(meta, resources["train_time"], stages),
        })

    metrics_df = pd.DataFrame(metric_records)
    profiles_df = pd.DataFrame(profile_records)

    if metrics_df.empty:
        return profiles_df
    if profiles_df.empty:
        return metrics_df

    return pd.merge(metrics_df, profiles_df, on=key_cols, how="left")


# ===========================================================
# CONFIG UTIL
# ===========================================================

from src.utils import load_config


@lru_cache(maxsize=None)
def _load_viz_config(path="config/visualization.yaml"):
    return load_config(path)


# ===========================================================
# DISPLAY HELPERS
# ===========================================================

def _save_figure_both_formats(fig, base_save_path, **savefig_kwargs):
    """Save a matplotlib figure in PNG, SVG, and PDF formats.

    Args:
        fig: matplotlib figure object
        base_save_path: Path without extension
        **savefig_kwargs: additional arguments to pass to savefig
    """
    base_path = Path(base_save_path)
    base_path.parent.mkdir(parents=True, exist_ok=True)

    for fmt in ["png", "svg", "pdf"]:
        save_path = base_path.with_suffix(f".{fmt}")
        fmt_kwargs = savefig_kwargs.copy()
        # PDF gets minimal padding to reduce whitespace; override default pad_inches=0.1
        if fmt == "pdf" and "pad_inches" not in savefig_kwargs:
            fmt_kwargs["pad_inches"] = 0.02
        fig.savefig(save_path, format=fmt, **fmt_kwargs)




def format_metric_name(metric):
    return metric.replace("_", " ").title()


def _raw_mode_key(mode, n_bits):
    """Reconstruct the display key from parsed (mode, n_bits) fields."""
    if mode == "fhe" and pd.notna(n_bits):
        return f"fhe_{int(n_bits)}"
    return mode


def _sort_raw_keys(raw_keys):
    """
    Order: standard → synthetic modes (alphabetical) → fhe_N (ascending N).
    Any key that is not "standard" and does not start with "fhe_" is treated as
    synthetic, so new synthesizers slot in automatically without code changes.
    """
    def _key(k):
        if k == "standard":
            return (0, 0, k)
        if k.startswith("fhe_"):
            try:
                return (2, int(k.split("_")[1]), k)
            except ValueError:
                return (2, 0, k)
        return (1, 0, k)

    return sorted(raw_keys, key=_key)


def _lightness_ramp(base_color, n, lightness_range):
    """Return n hex colors along an HLS lightness ramp for the given base_color."""
    l_max, l_min = lightness_range
    r, g, b = mcolors.to_rgb(base_color)
    h, _l, s = colorsys.rgb_to_hls(r, g, b)
    colors = []
    for i in range(n):
        t = i / (n - 1) if n > 1 else 0.5
        lightness = l_max - t * (l_max - l_min)
        r2, g2, b2 = colorsys.hls_to_rgb(h, max(0.1, min(0.9, lightness)), s)
        colors.append(mcolors.to_hex((r2, g2, b2)))
    return colors


def _darken(color, factor):
    """
    Return `color` with its HLS lightness scaled by `factor` (< 1 darkens).

    Used for violin outlines, which are derived from each violin's own fill so a
    twelve-colour axis keeps crisp, colour-matched edges instead of one flat
    default edge shared by every body.
    """
    r, g, b = mcolors.to_rgb(color)
    h, lightness, s = colorsys.rgb_to_hls(r, g, b)
    return mcolors.to_hex(
        colorsys.hls_to_rgb(h, max(0.0, min(1.0, lightness * factor)), s)
    )


def _mode_color(cfg, key):
    """
    Single flat colour for a mode_key (no lightness ramp).

    Explicit ``modes[key].color`` wins; otherwise the mode's group ``base_color``.
    Used where one colour per mode is needed (synth-scale lines, reference bands).
    FHE bit-width shading is handled separately by _build_mode_display.
    """
    modes_cfg = cfg.get("modes", {})
    groups_cfg = cfg.get("groups", {})
    explicit = modes_cfg.get(key, {}).get("color")
    if explicit:
        return explicit
    group = "fhe" if key.startswith("fhe_") else modes_cfg.get(key, {}).get("group", "other")
    return groups_cfg.get(group, {}).get("base_color", "#999999")


def _build_mode_display(cfg, raw_keys):
    """
    Build label, color, and group mappings from visualization config.

    Returns
    -------
    label_map      : dict  raw_key -> display label
    color_map      : dict  display_label -> hex color  (for seaborn palette=)
    label_group_map: dict  display_label -> group name
    """
    modes_cfg = cfg.get("modes", {})
    groups_cfg = cfg.get("groups", {})

    def _group_of(key):
        if key.startswith("fhe_"):
            return "fhe"
        return modes_cfg.get(key, {}).get("group", "other")

    sorted_keys = _sort_raw_keys(raw_keys)
    groups_present = {}
    for k in sorted_keys:
        g = _group_of(k)
        groups_present.setdefault(g, []).append(k)

    group_colors = {}

    for group, members in groups_present.items():
        gcfg = groups_cfg.get(group, {})
        base = gcfg.get("base_color", "#999999")
        l_range = gcfg.get("lightness_range")

        # Ramp only when a group asks for it (FHE, by bit-width); an explicit
        # per-mode color always wins over the ramp/base (synth methods).
        ramp_map = {}
        if l_range and len(members) > 1:
            ramp_map = dict(zip(members, _lightness_ramp(base, len(members), l_range)))

        for k in members:
            explicit = modes_cfg.get(k, {}).get("color")
            if explicit:
                group_colors[k] = explicit
            elif k in ramp_map:
                group_colors[k] = ramp_map[k]
            else:
                group_colors[k] = base

    label_map = {}
    color_map = {}
    label_group_map = {}

    fhe_cfg = modes_cfg.get("fhe", {})
    fhe_prefix = fhe_cfg.get("label_prefix", "FHE")

    for key in raw_keys:
        group = _group_of(key)

        if key.startswith("fhe_"):
            try:
                n = int(key.split("_")[1])
            except ValueError:
                n = 0
            label = f"{fhe_prefix} {n}-bit"
        elif key in modes_cfg:
            label = modes_cfg[key].get("label", key)
        else:
            label = key

        color = group_colors.get(key, "#999999")
        label_map[key] = label
        color_map[label] = color
        label_group_map[label] = group

    return label_map, color_map, label_group_map


# ===========================================================
# VIOLIN PLOTS (BOOTSTRAP DISTRIBUTIONS)
# ===========================================================

def _add_group_separators(ax, order, label_group_map, cfg, show_labels=True,
                          label_fontsize=None, label_y=1.01):
    """
    Mark the mode-group boundaries (real / synthetic / FHE) and optionally annotate
    each group just above the axes top.

    The cue is controlled by `separators.style`: "shading" tints a faint band behind
    each group with that group's base_color, "line" draws the original dashed rules
    on the boundaries, "both" draws each. Shading is the default because three dashed
    rules across a dense 12-mode axis read as clutter, and because the band behind the
    single-member `real` group doubles as the visual anchor for the reference mode.

    label_fontsize : override for `separators.group_label_fontsize`. The config value
                     is sized for the single-panel figures; the multipanels need a
                     much smaller one.
    label_y        : label position in axes-fraction y (1.0 == the top spine).
                     Values >= 1 sit above the axes, negative values below the x tick
                     labels as the second level of a two-level axis; the text is
                     anchored accordingly.
    """
    sep_cfg = cfg.get("separators", {})
    if not sep_cfg.get("enabled", True):
        return

    groups_in_order = [label_group_map.get(lbl, "other") for lbl in order]
    groups_cfg = cfg.get("groups", {})

    separator_xpos = []
    group_spans = []
    current_group = groups_in_order[0]
    current_start = 0

    for i in range(1, len(groups_in_order)):
        if groups_in_order[i] != current_group:
            separator_xpos.append(i - 0.5)
            group_spans.append((current_group, current_start, i - 1))
            current_group = groups_in_order[i]
            current_start = i
    group_spans.append((current_group, current_start, len(groups_in_order) - 1))

    style = sep_cfg.get("style", "shading")

    if style in ("shading", "both"):
        # Bands sit at zorder 0, below the gridlines (0.5 via set_axisbelow) and the
        # violins (1), and are drawn edgeless so adjacent groups butt up seamlessly.
        band_alpha = sep_cfg.get("band_alpha", 0.07)
        for group_name, start_idx, end_idx in group_spans:
            ax.axvspan(
                start_idx - 0.5, end_idx + 0.5,
                color=groups_cfg.get(group_name, {}).get("base_color", "#999999"),
                alpha=band_alpha,
                linewidth=0,
                zorder=0,
            )

    if style in ("line", "both"):
        for xpos in separator_xpos:
            ax.axvline(
                x=xpos,
                color=sep_cfg.get("color", "#cccccc"),
                linewidth=sep_cfg.get("linewidth", 0.8),
                linestyle=sep_cfg.get("linestyle", "--"),
                zorder=0,
            )

    if show_labels and sep_cfg.get("show_group_labels", True):
        xform = ax.get_xaxis_transform()
        if label_fontsize is None:
            label_fontsize = sep_cfg.get("group_label_fontsize", 7)
        label_va = "bottom" if label_y >= 1.0 else "top"
        # A group of one needs no header: it would sit directly under its own mode
        # code and read as a duplicate ("Real" over "Real").
        min_span = sep_cfg.get("label_min_span", 2)
        for group_name, start_idx, end_idx in group_spans:
            if (end_idx - start_idx + 1) < min_span:
                continue
            center_x = (start_idx + end_idx) / 2.0
            label = groups_cfg.get(group_name, {}).get("label", group_name)
            ax.text(
                center_x, label_y,
                label,
                transform=xform,
                ha="center", va=label_va,
                fontsize=label_fontsize,
                color=sep_cfg.get("group_label_color", "#aaaaaa"),
                fontstyle="italic",
                clip_on=False,
            )


def _style_violin_bodies(ax, order, color_map, violin_cfg):
    """
    Restyle the violin bodies: translucent fill, opaque colour-matched outline.

    The blunt alternative (``for c in ax.collections: c.set_alpha(...)``, which this
    replaces) also faded the outlines and the inner box, which is what made the
    violins look mushy once they were printed at ~0.4in wide. Setting facecolor and
    edgecolor separately keeps the fill translucent while every line stays crisp.

    seaborn draws the bodies as PolyCollections and the inner marks as Line2D /
    PathCollection artists, so the bodies are picked out by type. If that assumption
    ever stops holding the count guard fails and we fall back to the old uniform
    alpha rather than mis-colouring the panel.
    """
    alpha  = violin_cfg["alpha"]
    bodies = [c for c in ax.collections if isinstance(c, PolyCollection)]

    if len(bodies) != len(order):
        for collection in ax.collections:
            collection.set_alpha(alpha)
        return

    edge_factor = violin_cfg.get("edge_lightness", 0.62)
    for body, label in zip(bodies, order):
        fill = color_map.get(label)
        if fill is None:
            body.set_alpha(alpha)
            continue
        body.set_facecolor(mcolors.to_rgba(fill, alpha))
        body.set_edgecolor(_darken(fill, edge_factor))
        body.set_linewidth(violin_cfg["linewidth"])


def _add_reference_baseline(ax, subset, metric, reference_label, violin_cfg):
    """
    Horizontal reference line at the median of the reference mode (Real), with an
    optional band over its interquartile range.

    Without it the reader has to saccade back to the leftmost violin for every one of
    the eleven comparisons the panel invites, which is the entire question the figure
    answers. Drawn above the violin bodies but below their inner boxes, so it stays
    legible across the panel without hiding any median.
    """
    base_cfg = violin_cfg.get("baseline", {})
    if not base_cfg.get("enabled", True) or reference_label is None:
        return

    values = subset.loc[subset["mode_label"] == reference_label, metric].dropna()
    if values.empty:
        return

    color = base_cfg.get("color", "#6e6e6e")
    ax.axhline(
        values.median(),
        color=color,
        linestyle=base_cfg.get("linestyle", "--"),
        linewidth=base_cfg.get("linewidth", 0.7),
        zorder=1.5,
    )

    band_alpha = base_cfg.get("band_alpha", 0.0)
    if band_alpha > 0:
        q1, q3 = values.quantile([0.25, 0.75])
        ax.axhspan(q1, q3, color=color, alpha=band_alpha, linewidth=0, zorder=0.4)


def _draw_violinplot_panel(ax, subset, metric, order, color_map, violin_cfg, show_strip=True,
                           reference_label=None, y_max_ticks=None):
    """
    Render violinplot (+ optional stripplot) onto ax. subset must have a 'mode_label' column.

    reference_label : mode label whose median is drawn as a horizontal reference across
                      the panel (the "Real" label); None disables it.
    y_max_ticks     : cap on y tick count, for the short stacked multipanel panels.
    """
    sns.violinplot(
        data=subset,
        x="mode_label",
        y=metric,
        hue="mode_label",
        hue_order=order,
        order=order,
        palette=color_map,
        linewidth=violin_cfg["linewidth"],
        inner=violin_cfg["inner"],
        cut=violin_cfg["cut"],
        legend=False,
        ax=ax,
    )

    _style_violin_bodies(ax, order, color_map, violin_cfg)
    _add_reference_baseline(ax, subset, metric, reference_label, violin_cfg)

    if show_strip:
        sns.stripplot(
            data=subset,
            x="mode_label",
            y=metric,
            hue="mode_label",
            hue_order=order,
            order=order,
            palette=color_map,
            dodge=False,
            alpha=violin_cfg["strip_alpha"],
            size=violin_cfg["strip_size"],
            legend=False,
            ax=ax,
        )

    if violin_cfg.get("despine", True):
        sns.despine(ax=ax)

    grid_alpha = violin_cfg.get("grid_alpha", 0.0)
    if grid_alpha > 0:
        # set_axisbelow drops the gridlines to zorder 0.5: above the group shading
        # bands (0) but below the violins (1), so they stop cutting across the bodies.
        ax.set_axisbelow(True)
        ax.grid(
            axis="y",
            alpha=grid_alpha,
            linewidth=violin_cfg.get("grid_linewidth", 0.5),
            linestyle=violin_cfg.get("grid_linestyle", "-"),
        )

    if y_max_ticks:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=y_max_ticks))


def plot_violinplot(dataset, model, metric, df=None, cfg=None, save_dir=None,
                    bootstrap_path=BOOTSTRAP_PATH,
                    viz_cfg_path="config/visualization.yaml"):
    """
    Violin plot of bootstrap distributions for one dataset / model / metric combination.

    x-axis: modes (Real · Gaussian Copula · CTGAN · FHE N-bit), grouped and colored
    y-axis: metric value across bootstrap seeds

    Pass pre-loaded df and cfg to avoid repeated I/O when called in a loop.
    """
    if cfg is None:
        cfg = _load_viz_config(viz_cfg_path)
    violin_cfg = cfg["violinplot"]
    font_cfg = cfg["fonts"]
    fig_cfg = cfg["figures"]

    sns.set_style(cfg.get("style", "white"))
    sns.set_context(cfg.get("context", "paper"))
    plt.rcParams["font.family"] = font_cfg.get("family", "sans-serif")

    if save_dir is None:
        save_dir = Path(fig_cfg["dir"])

    if df is None:
        df = load_internal_validation_bootstrap(bootstrap_path)

    df = df.copy()
    df["mode_key"] = df.apply(lambda r: _raw_mode_key(r["mode"], r["n_bits"]), axis=1)

    subset = df[(df["dataset"] == dataset) & (df["model"] == model)].dropna(subset=[metric])
    if subset.empty:
        return None, None

    label_map, color_map, label_group_map = _build_mode_display(cfg, subset["mode_key"].unique())
    subset = subset.copy()
    subset["mode_label"] = subset["mode_key"].map(label_map)

    sorted_keys = _sort_raw_keys(subset["mode_key"].unique())
    order = [label_map[k] for k in sorted_keys]

    fig, ax = plt.subplots(figsize=(max(6, len(order) * 1.4), 5))

    # KDE-based violins must be computed in the scale they're meant to represent —
    # rescaling the axis after the fact (ax.set_yscale("log")) stretches a density
    # estimated on raw values, distorting the shape. So for log-scale metrics we
    # log-transform the data first and relabel the (linear) axis to show real units.
    log_scale = metric in cfg.get("log_scale_metrics", [])
    plot_col = metric
    if log_scale:
        plot_col = f"__log10_{metric}"
        subset[plot_col] = np.log10(subset[metric].clip(lower=1e-12))

    _draw_violinplot_panel(ax, subset, plot_col, order, color_map, violin_cfg,
                           reference_label=label_map.get("standard"))
    _add_group_separators(ax, order, label_group_map, cfg, show_labels=True)

    ylabel = format_metric_name(metric)
    if log_scale:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda val, pos: f"{10 ** val:g}"))
        ylabel += " (log scale)"

    ax.set_title("")
    ax.set_xlabel("", fontsize=font_cfg["label_size"])
    ax.set_ylabel(ylabel, fontsize=font_cfg["label_size"])
    ax.tick_params(labelsize=font_cfg["tick_size"])
    plt.xticks(rotation=20, ha="right")

    plt.tight_layout()

    base_save_path = Path(save_dir) / f"violinplot_{metric}__{dataset}__{model}"
    _save_figure_both_formats(fig, base_save_path, bbox_inches="tight")
    plt.close()

    return fig, ax


# ===========================================================
# FHE COST DECOMPOSITION
# ===========================================================

_FHE_MARKERS = ["o", "s", "^", "D", "v", "P"]

# Fallback per-model line colours for the complexity-cost plots (config:
# `model_line_colors`). That figure shows no modes, so this palette is deliberately
# independent of the mode colours — one colour per model, plus a distinct marker.
_MODEL_COLORS = ["#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00"]


def plot_fhe_training_breakdown(df, save_dir=FIGURES_DIR, cfg=None,
                                viz_cfg_path="config/visualization.yaml"):
    """
    Horizontal stacked bar: fit time (grey) + compile time (FHE blue gradient by n_bits).
    One figure per dataset.  Filename: fhe_training_breakdown__{dataset}.{fmt}
    """
    if cfg is None:
        cfg = _load_viz_config(viz_cfg_path)

    font_cfg = cfg["fonts"]
    fig_cfg  = cfg["figures"]
    fhe_gcfg = cfg.get("groups", {}).get("fhe", {})
    fit_color = cfg.get("fhe_breakdown", {}).get("fit_color", "#cccccc")

    sns.set_style(cfg.get("style", "white"))
    sns.set_context(cfg.get("context", "paper"))
    plt.rcParams["font.family"] = font_cfg.get("family", "sans-serif")

    fhe_df = df[df["mode"] == "fhe"].dropna(
        subset=["fhe_fit_time", "fhe_compile_time", "n_bits"]
    )
    if fhe_df.empty:
        return

    for dataset in fhe_df["dataset"].dropna().unique():
        subset = fhe_df[fhe_df["dataset"] == dataset]

        agg = (
            subset.groupby(["model", "n_bits"])[["fhe_fit_time", "fhe_compile_time"]]
            # Median, per the project-wide convention. Resource columns are constant
            # within a cell (one measurement replicated across bootstrap rows), so
            # this collapses rather than aggregates — but keeping the reducer uniform
            # is what stops a mean creeping back in on a future grouping change.
            .median()
            .reset_index()
            .sort_values(["model", "n_bits"])
            .reset_index(drop=True)
        )

        y_labels = [
            f"{r.model.replace('_', ' ').title()}  n={int(r.n_bits)}"
            for _, r in agg.iterrows()
        ]
        y_pos = list(range(len(agg)))

        n_bits_sorted  = sorted(agg["n_bits"].unique())
        base_color     = fhe_gcfg.get("base_color", "#1f77b4")
        l_range        = fhe_gcfg.get("lightness_range", [0.72, 0.32])
        compile_colors = _lightness_ramp(base_color, len(n_bits_sorted), l_range)
        nbits_color    = dict(zip(n_bits_sorted, compile_colors))

        fig, ax = plt.subplots(figsize=(8, max(4, len(agg) * 0.45)))

        ax.barh(y_pos, agg["fhe_fit_time"], color=fit_color, height=0.6)

        for nb in n_bits_sorted:
            nb_rows  = agg[agg["n_bits"] == nb]
            y_subset = nb_rows.index.tolist()
            ax.barh(
                y_subset,
                nb_rows["fhe_compile_time"].values,
                left=nb_rows["fhe_fit_time"].values,
                color=nbits_color[nb],
                height=0.6,
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(y_labels, fontsize=font_cfg["tick_size"])
        ax.set_xlabel("Time (s)", fontsize=font_cfg["label_size"])
        ax.set_title("")
        # Simplified legend: y-axis labels already carry model+n_bits info.
        # Show only the two segment types; a caption note covers the shade gradient.
        import matplotlib.patches as _mp
        _mid_nb = n_bits_sorted[len(n_bits_sorted) // 2]
        ax.legend(
            handles=[
                _mp.Patch(color=fit_color, label="Fit"),
                _mp.Patch(color=nbits_color[_mid_nb], label="Compile\n(light→dark: low→high bits)"),
            ],
            fontsize=max(font_cfg["tick_size"] - 2, 8),
            loc="lower right",
            frameon=False,
        )
        sns.despine(ax=ax)
        plt.tight_layout()

        base_save_path = Path(save_dir) / f"fhe_training_breakdown__{dataset}"
        _save_figure_both_formats(fig, base_save_path, bbox_inches="tight")
        plt.close()


def plot_fhe_complexity_cost(df, save_dir=FIGURES_DIR, cfg=None,
                             viz_cfg_path="config/visualization.yaml"):
    """
    Two-panel line plot: n_bits (x) vs compile time (left) and inference time per
    sample (right).  Each line is one model; markers distinguish models.
    One figure per dataset.  Filename: fhe_complexity_cost__{dataset}.{fmt}

    Redesigned from the original scatter (circuit_complexity vs time): circuit
    complexity values cluster in a very narrow range so that scatter offers no
    spatial separation.  n_bits is the actual control variable and gives a clean,
    readable x-axis.
    """
    from matplotlib.lines import Line2D

    if cfg is None:
        cfg = _load_viz_config(viz_cfg_path)

    font_cfg = cfg["fonts"]
    fig_cfg  = cfg["figures"]

    sns.set_style(cfg.get("style", "white"))
    sns.set_context(cfg.get("context", "paper"))
    plt.rcParams["font.family"] = font_cfg.get("family", "sans-serif")

    needed   = ["n_bits", "fhe_compile_time", "inf_time_per_sample"]
    agg_cols = ["fhe_compile_time", "inf_time_per_sample"]
    fhe_df = df[df["mode"] == "fhe"].dropna(subset=needed)
    if fhe_df.empty:
        return

    for dataset in fhe_df["dataset"].dropna().unique():
        subset = fhe_df[fhe_df["dataset"] == dataset]

        agg = (
            subset.groupby(["model", "n_bits"])[agg_cols]
            .median()
            .reset_index()
        )

        models_sorted = sorted(agg["model"].unique())
        n_bits_sorted = sorted(agg["n_bits"].unique())
        model_palette = cfg.get("model_line_colors", _MODEL_COLORS)
        model_markers = {m: _FHE_MARKERS[i % len(_FHE_MARKERS)] for i, m in enumerate(models_sorted)}
        model_colors  = {m: model_palette[i % len(model_palette)]  for i, m in enumerate(models_sorted)}

        panels = [
            ("fhe_compile_time",    "Compile Time (s)"),
            ("inf_time_per_sample", "Inference Time per Sample (s)"),
        ]

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))

        for (y_col, y_label), ax in zip(panels, axes):
            for model in models_sorted:
                m_data = agg[agg["model"] == model].sort_values("n_bits")
                if m_data.empty:
                    continue
                ax.plot(
                    m_data["n_bits"], m_data[y_col],
                    color=model_colors[model],
                    marker=model_markers[model],
                    linewidth=1.5, markersize=6, zorder=2,
                )

            ax.set_xlabel("Precision (bits)", fontsize=font_cfg["label_size"])
            ax.set_ylabel(y_label, fontsize=font_cfg["label_size"])
            ax.set_xticks(n_bits_sorted)
            ax.tick_params(labelsize=font_cfg["tick_size"])
            sns.despine(ax=ax)

        legend_fs = max(font_cfg["tick_size"] - 2, 8)
        model_handles = [
            Line2D([0], [0],
                   color=model_colors[m], marker=model_markers[m],
                   linewidth=1.5, markersize=6,
                   label=m.replace("_", " ").title())
            for m in models_sorted
        ]
        fig.legend(
            handles=model_handles,
            fontsize=legend_fs,
            ncol=len(model_handles),
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
            frameon=False,
            handletextpad=0.4,
            columnspacing=1.0,
        )
        plt.tight_layout(rect=[0, 0.08, 1, 1])

        base_save_path = Path(save_dir) / f"fhe_complexity_cost__{dataset}"
        _save_figure_both_formats(fig, base_save_path, bbox_inches="tight")
        plt.close()


# ===========================================================
# SYNTH SCALE LINE PLOTS
# ===========================================================

def plot_synth_scale_lines(dataset, model, metric, df=None, cfg=None, save_dir=None,
                            viz_cfg_path="config/visualization.yaml"):
    """
    Line plot of metric vs synth_scale for each synthesizer method.

    Lines:   one per synth method (orange shades, IQR band)
    Dashed:  raw/standard performance (green horizontal reference, IQR band)
    Dotted:  FHE 8-bit performance (blue horizontal reference, IQR band)
    x-axis:  synth_scale (100, 150, 300)
    y-axis:  metric (median of bootstrap iterations)

    Pass a df that retains all synth_scale values (do not pre-filter to scale=100).
    """
    if cfg is None:
        cfg = _load_viz_config(viz_cfg_path)

    font_cfg = cfg["fonts"]
    fig_cfg = cfg["figures"]
    modes_cfg = cfg.get("modes", {})

    sns.set_style(cfg.get("style", "white"))
    sns.set_context(cfg.get("context", "paper"))
    plt.rcParams["font.family"] = font_cfg.get("family", "sans-serif")

    if save_dir is None:
        save_dir = Path(fig_cfg["dir"])

    if df is None:
        df = load_simple_bootstrap()

    if metric not in df.columns:
        return None, None

    subset = df[(df["dataset"] == dataset) & (df["model"] == model)].dropna(subset=[metric])
    if subset.empty:
        return None, None

    # Synthetic modes: rows with a synth_scale value (not standard, not fhe)
    synth_df = subset[subset["synth_scale"].notna()].copy()
    synth_methods = sorted(m for m in synth_df["mode"].unique() if m not in ("standard", "fhe"))

    std_df = subset[subset["mode"] == "standard"]
    fhe_df = subset[(subset["mode"] == "fhe") & (subset["n_bits"] == 8)]

    if not synth_methods and std_df.empty and fhe_df.empty:
        return None, None

    # Distinct per-method colors from config (same colour a method has in the violins).
    method_colors = {m: _mode_color(cfg, m) for m in synth_methods}

    synth_scales = sorted(synth_df["synth_scale"].dropna().unique().astype(int)) if not synth_df.empty else []

    fig, ax = plt.subplots(figsize=(7, 5))
    label_fs = max(font_cfg["tick_size"] - 2, 7)
    line_labels = []  # (y_data_value, text, color) — collected for right-side annotation

    for method in synth_methods:
        m_df = synth_df[synth_df["mode"] == method]
        grp = m_df.groupby("synth_scale")[metric]
        agg = pd.DataFrame({
            "median": grp.median(),
            "q25": grp.quantile(0.25),
            "q75": grp.quantile(0.75),
        }).reset_index().sort_values("synth_scale")

        if agg.empty:
            continue

        color = method_colors[method]
        label = modes_cfg.get(method, {}).get("label", method)
        ax.plot(agg["synth_scale"], agg["median"], color=color, marker="o",
                linewidth=1.8, markersize=5, zorder=3)
        ax.fill_between(agg["synth_scale"], agg["q25"], agg["q75"],
                        color=color, alpha=0.15, zorder=1)
        line_labels.append((agg["median"].iloc[-1], label, color))

    real_color = _mode_color(cfg, "standard")
    if not std_df.empty:
        std_med = std_df[metric].median()
        ax.axhline(std_med, color=real_color, linewidth=1.8, linestyle="--", zorder=5)
        ax.axhspan(std_df[metric].quantile(0.25), std_df[metric].quantile(0.75),
                   color=real_color, alpha=0.10, zorder=0)
        line_labels.append((std_med, "Real", real_color))

    fhe_color = _mode_color(cfg, "fhe_8")
    if not fhe_df.empty:
        fhe_med = fhe_df[metric].median()
        ax.axhline(fhe_med, color=fhe_color, linewidth=1.8, linestyle=":", zorder=5)
        ax.axhspan(fhe_df[metric].quantile(0.25), fhe_df[metric].quantile(0.75),
                   color=fhe_color, alpha=0.10, zorder=0)
        line_labels.append((fhe_med, "FHE 8-bit", fhe_color))

    ax.set_xlabel("Synth Scale (%)", fontsize=font_cfg["label_size"])
    ax.set_ylabel(format_metric_name(metric), fontsize=font_cfg["label_size"])
    ax.tick_params(labelsize=font_cfg["tick_size"])

    if synth_scales:
        ax.set_xticks(synth_scales)
        ax.set_xticklabels([f"{int(s)}%" for s in synth_scales])

    # Draw labels to the right of each line using axes-x / data-y transform
    yaxis_xform = ax.get_yaxis_transform()
    for y_val, text, color in line_labels:
        ax.text(1.02, y_val, text, transform=yaxis_xform,
                color=color, va="center", ha="left",
                fontsize=label_fs, clip_on=False)

    sns.despine(ax=ax)
    plt.tight_layout()

    base_save_path = Path(save_dir) / f"synth_scale_lines_{metric}__{dataset}__{model}"
    _save_figure_both_formats(fig, base_save_path, bbox_inches="tight")
    plt.close()

    return fig, ax


# ===========================================================
# IEEE PUBLICATION MULTIPANEL FIGURES
# ===========================================================
#
# IEEE two-column conference format:
#   - Full-width figure: 7.16 in
#   - Single-column figure: 3.5 in
#   - Minimum font size: 6 pt (8 pt recommended)
#   - pdf.fonttype=42 / ps.fonttype=42 keeps text editable in Illustrator/Inkscape

_IEEE_FULL_WIDTH_IN = 7.16

# Canvas width for figures placed at \textwidth in the manuscript. The Overleaf
# document is elsarticle[preprint,12pt] on A4 with no geometry package, so
# \the\textwidth is 390pt = 5.40in. The old IEEE-width canvas placed at 0.47\textwidth
# rendered at 0.36x, dragging 7pt tick labels to ~2.5pt on the page, under any
# journal's 6pt floor.
#
# This is 25% wider than the text block (5.40 * 1.25), so placing at \linewidth scales
# the figure to 0.8: the point sizes below print at 0.8x (8pt -> 6.4pt) and the twelve
# mode slots get a quarter more room. Set `figures.page_width_in` to 5.40 for 1:1.
_PAGE_WIDTH_IN = 6.75


def _page_width_in(cfg):
    """Target on-page figure width in inches (config `figures.page_width_in`)."""
    return float(cfg.get("figures", {}).get("page_width_in", _PAGE_WIDTH_IN))


_DATASET_LABELS = {
    "cardiotocography": "Cardiotocography",
    "diabetes": "Diabetes",
    "gestational_diabetes": "Gest. Diabetes",
    "heart_disease": "Heart Disease",
    "heart_failure": "Heart Failure",
    "mammographic_mass": "Mammographic Mass",
    "maternal_health_risk": "Maternal Health",
}

# Row labels for the transposed grids (see _grid_fig_height). Once the dataset
# moves from the column title to the y-axis its budget is the panel HEIGHT rather
# than the panel width, so the long names are broken over two lines instead of
# running into the neighbouring panel.
_DATASET_ROW_LABELS = {
    "cardiotocography":     "Cardio-\ntocography",
    "diabetes":             "Diabetes",
    "gestational_diabetes": "Gest.\nDiabetes",
    "heart_disease":        "Heart\nDisease",
    "heart_failure":        "Heart\nFailure",
    "mammographic_mass":    "Mammographic\nMass",
    "maternal_health_risk": "Maternal\nHealth",
}

_MODEL_ABBREV = {
    "logistic_regression": "LR",
    "random_forest": "RF",
    "xgboost": "XGB",
    "mlp": "MLP",
}

# Short x-tick codes for dense mode axes (violin multipanel) — keep the axis readable
# at ~0.5in per slot without overlapping full names.
_MODE_SHORT = {
    "standard": "Real",
    "arf": "ARF",
    "bayesian_network": "BN",
    "ctgan": "CTGAN",
    "gaussian_copula": "GC",
    "nflow": "NF",
}


def _fmt_dataset(name: str) -> str:
    return _DATASET_LABELS.get(name, name.replace("_", " ").title())


def _abbrev_model(name: str) -> str:
    return _MODEL_ABBREV.get(name, name.replace("_", " ").title())


def _mode_short_code(mode_key: str) -> str:
    """Short x-tick code for a mode_key."""
    if mode_key.startswith("fhe_"):
        return "FHE-" + mode_key.split("_")[1]     # fhe_8 -> FHE-8
    if mode_key in _MODE_SHORT:
        return _MODE_SHORT[mode_key]
    return "".join(w[0] for w in mode_key.split("_")).upper()  # fallback initials


def _dataset_row_label(name: str) -> str:
    """Dataset label for the y-axis of a transposed grid (may contain a newline)."""
    return _DATASET_ROW_LABELS.get(name, _fmt_dataset(name))


# ---- Transposed grid geometry -------------------------------------------------
#
# The grids below put DATASETS on rows and the fixed-cardinality variable (model or
# metric) on columns. Datasets are the dimension that grows while figure width is
# the dimension a journal caps, so binding datasets to columns shrank every panel
# with each dataset added: at 6 datasets the column pitch is ~1.1 in while an 8 pt
# title such as "Mammographic Mass" is ~1.13 in wide, i.e. wider than its own
# column. With 2-3 columns instead, panel width roughly doubles and the dataset
# name moves to the y-axis, where two-line labels cost nothing.
#
# Figure height is derived from the row count rather than hardcoded, so the grid
# neither overflows the page nor leaves the dead vertical band a fixed height left
# behind once the row count changed.
_GRID_CHROME_IN = 1.05        # column titles + bottom axis label + x tick labels


# ---- Stacked violin multipanel geometry ---------------------------------------
#
# These are placed one under another at \textwidth, so the budget that matters is
# height rather than width: against ~8.6in of A4 text height the target is two
# datasets per float page. Panel height is the knob to turn once a compiled page has
# actually been looked at.
_VIOLIN_PANEL_H_IN = 0.95     # drawn height of one model panel
_VIOLIN_TOP_IN     = 0.38     # dataset header, then the "(a) LR" tag above the top panel
_VIOLIN_BOTTOM_IN  = 0.52     # mode codes, then the group names under them
_VIOLIN_HSPACE     = 0.22     # inter-panel gap, as a fraction of panel height
# Group names go BELOW the mode codes, as the second level of a two-level axis. The
# strip above each panel is spoken for by its "(a) LR" tag, and the marker row inside
# the panel rules out putting that tag in the top-left corner instead: at three
# glyphs a marker on the first synthesizer runs straight into it.
_VIOLIN_GROUP_LABEL_Y = -0.26  # axes-fraction y for the group names

# Fraction of the data range reserved above it for the significance marker row.
# Applied to every panel whether or not that panel carries markers, so the panels of
# one dataset stay on one scale.
_VIOLIN_MARKER_HEADROOM = 0.18


def _grid_fig_height(n_row, row_height, legend_rows=1):
    """Total figure height for a transposed grid, in inches."""
    return row_height * n_row + _GRID_CHROME_IN + 0.16 * legend_rows


def _grid_bottom_frac(fig_h, legend_rows=1):
    """tight_layout bottom margin (figure fraction) reserving the shared legend."""
    return (0.34 + 0.15 * legend_rows) / fig_h


def _add_panel_label(ax, idx: int, fontsize: int = 8, x: float = -0.14, suffix: str = "",
                     y: float = 1.05, va: str = "bottom"):
    """
    Bold (a), (b), … label at the upper-left of an axes panel.

    x       : horizontal offset in axes coords. Use a smaller magnitude for
              full-width single-column panels than for narrow grid panels.
    suffix  : optional text appended after the letter, e.g. a model tag → "(a) LR".
    y, va   : vertical placement in axes coords. The default sits just above the top
              spine; pass y < 1 with va="top" to place the label inside the panel,
              which frees the strip above the axes for other annotation.
    """
    letter = chr(ord("a") + idx)
    text = f"({letter}) {suffix}" if suffix else f"({letter})"
    ax.text(
        x, y, text,
        transform=ax.transAxes,
        fontsize=fontsize, fontweight="bold",
        va=va, ha="left",
        clip_on=False,
    )


def _apply_publication_style(cfg):
    """
    Apply the shared seaborn style/context + IEEE-friendly rcParams used by every
    multipanel figure. Keeps each function self-contained (no reliance on global
    state left by a previously drawn figure) and consistent with the single-panel
    setup. fonttype 42 keeps text editable in Illustrator/Inkscape.
    """
    sns.set_style(cfg.get("style", "white"))
    sns.set_context(cfg.get("context", "paper"))
    plt.rcParams.update({
        "font.family": cfg["fonts"].get("family", "sans-serif"),
        # The manuscript loads \usepackage{helvet}, so preferring Helvetica here makes
        # figure text match the body text. Names matplotlib cannot resolve on the host
        # are skipped (with a warning), hence the metric clones before the DejaVu Sans
        # backstop — a headless Linux runner has none of the first three.
        "font.sans-serif": cfg["fonts"].get(
            "sans_serif",
            ["Helvetica", "Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"]),
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def plot_fhe_complexity_cost_multipanel(
    df, save_dir=FIGURES_DIR, cfg=None, viz_cfg_path="config/visualization.yaml"
):
    """
    IEEE double-column multipanel figure — FHE complexity cost.

    Layout: N_datasets rows × 2 columns — datasets on rows so the panel width is
    set by the two metrics rather than by the dataset count (see _grid_fig_height).
      Col 0: precision (n_bits) vs compile time.
      Col 1: precision (n_bits) vs inference time per sample.
    Each line is one model.  n_bits on x-axis is the natural control variable;
    the original circuit-complexity x-axis had near-identical values for all
    points (narrow range), making the scatter unreadable.
    Saved as: fhe_complexity_cost_multipanel.{fmt}
    """
    from matplotlib.lines import Line2D

    if cfg is None:
        cfg = _load_viz_config(viz_cfg_path)

    fig_cfg = cfg["figures"]

    _apply_publication_style(cfg)

    needed   = ["n_bits", "fhe_compile_time", "inf_time_per_sample"]
    agg_cols = ["fhe_compile_time", "inf_time_per_sample"]
    fhe_df = df[df["mode"] == "fhe"].dropna(subset=needed)
    if fhe_df.empty:
        return

    full_agg = (
        fhe_df.groupby(["dataset", "model", "n_bits"])[agg_cols]
        .median()
        .reset_index()
    )

    datasets      = sorted(full_agg["dataset"].dropna().unique())
    models_sorted = sorted(full_agg["model"].unique())
    n_bits_sorted = sorted(full_agg["n_bits"].unique())
    n_row         = len(datasets)

    model_palette = cfg.get("model_line_colors", _MODEL_COLORS)
    model_markers = {m: _FHE_MARKERS[i % len(_FHE_MARKERS)] for i, m in enumerate(models_sorted)}
    model_colors  = {m: model_palette[i % len(model_palette)]  for i, m in enumerate(models_sorted)}

    # Metrics are now the columns, so their names (with units) become the column
    # titles and the y-axis carries the dataset instead.
    panels = [
        ("fhe_compile_time",    "Compile Time (s)"),
        ("inf_time_per_sample", "Inf. Time / Sample (s)"),
    ]
    n_col = len(panels)

    tick_fs  = 7
    label_fs = 8

    fig_h       = _grid_fig_height(n_row, row_height=1.05, legend_rows=1)
    bottom_frac = _grid_bottom_frac(fig_h, legend_rows=1)

    fig, axes = plt.subplots(
        n_row, n_col,
        figsize=(_IEEE_FULL_WIDTH_IN, fig_h),
        sharex="col",  # same n_bits x-axis down each metric column
        sharey=False,  # independent y-scale per panel
        squeeze=False,
    )

    for row_idx, dataset in enumerate(datasets):
        d_agg = full_agg[full_agg["dataset"] == dataset]

        for col_idx, (y_col, y_label) in enumerate(panels):
            ax = axes[row_idx, col_idx]

            for model in models_sorted:
                m_data = d_agg[d_agg["model"] == model].sort_values("n_bits")
                if m_data.empty:
                    continue
                ax.plot(
                    m_data["n_bits"], m_data[y_col],
                    color=model_colors[model],
                    marker=model_markers[model],
                    linewidth=1.2, markersize=4, zorder=2,
                )

            ax.set_xticks(n_bits_sorted)
            ax.tick_params(labelsize=tick_fs, length=3, pad=2)
            sns.despine(ax=ax)

            if col_idx == 0:
                ax.set_ylabel(_dataset_row_label(dataset), fontsize=label_fs,
                              labelpad=3)

            if row_idx == n_row - 1:
                ax.set_xlabel("Precision (bits)", fontsize=label_fs, labelpad=3)

            if row_idx == 0:
                ax.set_title(y_label, fontsize=label_fs, pad=4)

            _add_panel_label(ax, row_idx * n_col + col_idx, fontsize=label_fs, x=0.0)

    # Shared legend — only model entries needed (n_bits is now the x-axis)
    legend_fs = 7
    model_handles = [
        Line2D([0], [0],
               color=model_colors[m], marker=model_markers[m],
               linewidth=1.2, markersize=4, label=_abbrev_model(m))
        for m in models_sorted
    ]
    fig.legend(
        handles=model_handles,
        fontsize=legend_fs,
        ncol=len(model_handles),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        frameon=False,
        handletextpad=0.4,
        columnspacing=1.0,
    )

    plt.tight_layout(rect=[0, bottom_frac, 1, 1])

    base_save_path = Path(save_dir) / f"fhe_complexity_cost_multipanel"
    _save_figure_both_formats(fig, base_save_path, bbox_inches="tight")
    plt.close()


def plot_fhe_training_breakdown_multipanel(
    df, save_dir=FIGURES_DIR, cfg=None, viz_cfg_path="config/visualization.yaml"
):
    """
    IEEE double-column multipanel figure — FHE training time breakdown.

    Layout: N_datasets rows × N_models columns, horizontal stacked bars.
      Grey segment  = fit time.
      Coloured segment = compile time (blue gradient, shade = n_bits).
    Datasets sit on rows (see _grid_fig_height) and the model moves from the bar
    categories to the columns, so a panel carries one bar per precision (6) rather
    than model × precision (18) and the shared y labels shorten to "8b".
    Saved as: fhe_training_breakdown_multipanel.{fmt}
    """
    from matplotlib.patches import Patch

    if cfg is None:
        cfg = _load_viz_config(viz_cfg_path)

    fig_cfg = cfg["figures"]
    fhe_gcfg = cfg.get("groups", {}).get("fhe", {})
    breakdown_cfg = cfg.get("fhe_breakdown", {})
    fit_color     = breakdown_cfg.get("fit_color", "#cccccc")

    _apply_publication_style(cfg)

    fhe_df = df[df["mode"] == "fhe"].dropna(
        subset=["fhe_fit_time", "fhe_compile_time", "n_bits"]
    )
    if fhe_df.empty:
        return

    full_agg = (
        fhe_df.groupby(["dataset", "model", "n_bits"])[["fhe_fit_time", "fhe_compile_time"]]
        .median()
        .reset_index()
    )

    datasets      = sorted(full_agg["dataset"].dropna().unique())
    models_sorted = sorted(full_agg["model"].unique())
    n_bits_sorted = sorted(full_agg["n_bits"].unique())
    n_row, n_col  = len(datasets), len(models_sorted)

    # Bar categories are now precision alone (the model is the column), ascending.
    y_categories  = [int(nb) for nb in n_bits_sorted]
    y_labels_left = [f"{nb}b" for nb in y_categories]
    n_bars = len(y_categories)
    y_pos  = list(range(n_bars))

    base_color = fhe_gcfg.get("base_color", "#1f77b4")
    l_range    = fhe_gcfg.get("lightness_range", [0.72, 0.32])
    nbits_color = dict(
        zip(n_bits_sorted, _lightness_ramp(base_color, len(n_bits_sorted), l_range))
    )

    tick_fs  = 7
    label_fs = 8
    bar_h    = 0.60

    fig_h       = _grid_fig_height(n_row, row_height=1.15, legend_rows=1)
    bottom_frac = _grid_bottom_frac(fig_h, legend_rows=1)

    fig, axes = plt.subplots(
        n_row, n_col,
        figsize=(_IEEE_FULL_WIDTH_IN, fig_h),
        sharey=True,    # identical precision categories -> tick labels once, on col 0
        sharex=False,   # absolute times differ by orders of magnitude across datasets
        squeeze=False,
    )

    def _safe_val(lookup, cat, col):
        row = lookup.get(cat)
        if row is None:
            return 0.0
        v = row[col]
        return float(v) if pd.notna(v) else 0.0

    for row_idx, dataset in enumerate(datasets):
        d_agg = full_agg[full_agg["dataset"] == dataset]

        for col_idx, model in enumerate(models_sorted):
            ax    = axes[row_idx, col_idx]
            m_agg = d_agg[d_agg["model"] == model]
            d_lut = {int(r["n_bits"]): r for _, r in m_agg.iterrows()}

            fit_vals     = [_safe_val(d_lut, nb, "fhe_fit_time")     for nb in y_categories]
            compile_vals = [_safe_val(d_lut, nb, "fhe_compile_time") for nb in y_categories]
            bar_colors   = [nbits_color[nb] for nb in y_categories]

            ax.barh(y_pos, fit_vals,     height=bar_h, color=fit_color,   zorder=2)
            ax.barh(y_pos, compile_vals, height=bar_h, color=bar_colors,
                    left=fit_vals, zorder=2)

            ax.tick_params(labelsize=tick_fs, length=3, pad=2)
            sns.despine(ax=ax)

            if row_idx == 0:
                ax.set_title(_abbrev_model(model), fontsize=label_fs, pad=4)
            if row_idx == n_row - 1:
                ax.set_xlabel("Time (s)", fontsize=label_fs, labelpad=3)
            if col_idx == 0:
                ax.set_ylabel(_dataset_row_label(dataset), fontsize=label_fs,
                              labelpad=3)

            _add_panel_label(ax, row_idx * n_col + col_idx, fontsize=label_fs, x=0.0)

    # Precision categories are shared, so the tick labels are set once (sharey
    # propagates the formatter and hides the duplicates on columns 1..n).
    axes[0, 0].set_yticks(y_pos)
    axes[0, 0].set_yticklabels(y_labels_left)
    for ax in axes.flat:
        ax.set_ylim(-0.5, n_bars - 0.5)

    # Simplified shared legend — the column title encodes the model and the y-axis
    # the precision, so individual per-precision colour patches are redundant. Show
    # only the two segment types; caption can note darker shade = higher bit-width.
    legend_fs = 7
    _mid_nb = n_bits_sorted[len(n_bits_sorted) // 2]
    fit_handle     = Patch(color=fit_color, label="Fit")
    compile_handle = Patch(color=nbits_color[_mid_nb],
                           label="Compile  (light→dark: low→high bits)")
    fig.legend(
        handles=[fit_handle, compile_handle],
        fontsize=legend_fs,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        frameon=False,
        handletextpad=0.4,
        columnspacing=1.0,
    )

    plt.tight_layout(rect=[0, bottom_frac, 1, 1])

    base_save_path = Path(save_dir) / f"fhe_training_breakdown_multipanel"
    _save_figure_both_formats(fig, base_save_path, bbox_inches="tight")
    plt.close()


def plot_synth_scale_lines_multipanel(
    df, metric="roc_auc", save_dir=FIGURES_DIR, cfg=None,
    viz_cfg_path="config/visualization.yaml",
):
    """
    IEEE double-column multipanel figure — synthesis-scale metric lines.

    Layout: N_datasets rows × N_models columns (see _grid_fig_height).  Each panel
    plots `metric` (default ROC-AUC) vs. synthesis scale, one line per synthesizer
    method (distinct hue, IQR band), with FHE 8-bit as a dotted reference band.

    The y-axis is the DIFFERENCE from that panel's Real median, not the raw metric.
    Every panel therefore centres on 0 regardless of how hard its dataset is, which
    (a) makes "does more synthetic data close the gap to Real?" a direct read rather
    than an eyeball comparison against a baseline that moves per panel, (b) lets one
    y-scale be shared by the whole grid instead of 18 independent ones, freeing the
    tick labels from every column but the first, and (c) collapses the Real
    reference onto y=0, so it costs no line style of its own.

    Multipanel counterpart of plot_synth_scale_lines.  Two differences: synth
    method colours are computed once from the global method set (stable shade in
    every panel), and the single-panel's right-side inline labels are replaced by
    a shared bottom legend (inline labels overlap badly in a dense grid).

    Pass a df that retains all synth_scale values (do not pre-filter to scale=100).
    Saved as: synth_scale_lines_{metric}_multipanel.{fmt}
    """
    from matplotlib.lines import Line2D

    if cfg is None:
        cfg = _load_viz_config(viz_cfg_path)

    fig_cfg    = cfg["figures"]
    modes_cfg  = cfg.get("modes", {})

    _apply_publication_style(cfg)

    if metric not in df.columns:
        return

    data = df.dropna(subset=[metric])
    if data.empty:
        return

    datasets      = sorted(data["dataset"].dropna().unique())
    models_sorted = sorted(data["model"].dropna().unique())
    if not datasets or not models_sorted:
        return

    # Global synth-method set + distinct per-method colours from config (same colour
    # a method has in the violins, identical in every panel).
    synth_all     = data[data["synth_scale"].notna()]
    synth_methods = sorted(m for m in synth_all["mode"].unique() if m not in ("standard", "fhe"))

    method_colors = {m: _mode_color(cfg, m) for m in synth_methods}
    real_color = _mode_color(cfg, "standard")
    fhe_color  = _mode_color(cfg, "fhe_8")

    synth_scales = sorted(synth_all["synth_scale"].dropna().unique().astype(int))

    n_row    = len(datasets)
    n_col    = len(models_sorted)
    tick_fs  = 7
    label_fs = 8

    fig_h       = _grid_fig_height(n_row, row_height=1.05, legend_rows=2)
    bottom_frac = _grid_bottom_frac(fig_h, legend_rows=2)

    fig, axes = plt.subplots(
        n_row, n_col,
        figsize=(_IEEE_FULL_WIDTH_IN, fig_h),
        sharex=True,
        sharey=True,    # legitimate now that every panel is a difference from Real
        squeeze=False,
    )

    for row_idx, dataset in enumerate(datasets):
        for col_idx, model in enumerate(models_sorted):
            ax     = axes[row_idx, col_idx]
            subset = data[(data["dataset"] == dataset) & (data["model"] == model)]

            # Panel baseline: the Real median for this (dataset, model). Everything
            # drawn below is expressed as a difference from it.
            std_df   = subset[subset["mode"] == "standard"]
            baseline = std_df[metric].median() if not std_df.empty else None

            if baseline is not None:
                synth_df = subset[subset["synth_scale"].notna()]
                for method in synth_methods:
                    m_df = synth_df[synth_df["mode"] == method]
                    if m_df.empty:
                        continue
                    grp = m_df.groupby("synth_scale")[metric]
                    agg = pd.DataFrame({
                        "median": grp.median(),
                        "q25": grp.quantile(0.25),
                        "q75": grp.quantile(0.75),
                    }).reset_index().sort_values("synth_scale")
                    if agg.empty:
                        continue
                    color = method_colors[method]
                    ax.plot(agg["synth_scale"], agg["median"] - baseline,
                            color=color, marker="o",
                            linewidth=1.3, markersize=4, zorder=3)
                    ax.fill_between(agg["synth_scale"],
                                    agg["q25"] - baseline, agg["q75"] - baseline,
                                    color=color, alpha=0.15, zorder=1)

                # Real collapses onto y=0; its IQR keeps the band that says how much
                # of a gap is just resampling noise.
                ax.axhline(0.0, color=real_color,
                           linewidth=1.3, linestyle="--", zorder=5)
                ax.axhspan(std_df[metric].quantile(0.25) - baseline,
                           std_df[metric].quantile(0.75) - baseline,
                           color=real_color, alpha=0.10, zorder=0)

                fhe_df = subset[(subset["mode"] == "fhe") & (subset["n_bits"] == 8)]
                if not fhe_df.empty:
                    ax.axhline(fhe_df[metric].median() - baseline, color=fhe_color,
                               linewidth=1.3, linestyle=":", zorder=5)
                    ax.axhspan(fhe_df[metric].quantile(0.25) - baseline,
                               fhe_df[metric].quantile(0.75) - baseline,
                               color=fhe_color, alpha=0.10, zorder=0)

            if synth_scales:
                # Every scale can carry a label at the transposed panel width; the
                # "%" is dropped because the shared x-axis label already states it.
                ax.set_xticks(synth_scales)
                ax.set_xticklabels([str(s) for s in synth_scales])
            ax.tick_params(labelsize=tick_fs, length=3, pad=2)
            sns.despine(ax=ax)

            if row_idx == 0:
                ax.set_title(_abbrev_model(model), fontsize=label_fs, pad=4)
            if row_idx == n_row - 1:
                ax.set_xlabel("Synthesis Scale (%)", fontsize=label_fs, labelpad=3)
            if col_idx == 0:
                ax.set_ylabel(_dataset_row_label(dataset), fontsize=label_fs,
                              labelpad=3)

            _add_panel_label(ax, row_idx * n_col + col_idx, fontsize=label_fs, x=0.0)

    # The per-row y-axis now names the dataset, so the quantity it measures is
    # stated once for the whole grid.
    metric_label = "ROC-AUC" if metric == "roc_auc" else format_metric_name(metric)
    fig.supylabel(f"Δ {metric_label} (vs. Real)", fontsize=label_fs, x=0.012)

    # Shared bottom legend — long method labels wrap onto two rows (ncol=4)
    legend_fs = 7
    handles = [
        Line2D([0], [0], color=method_colors[m], marker="o",
               linewidth=1.3, markersize=4,
               label=modes_cfg.get(m, {}).get("label", m))
        for m in synth_methods
    ]
    handles.append(Line2D([0], [0], color=real_color, linewidth=1.3,
                          linestyle="--", label="Real (Δ = 0)"))
    handles.append(Line2D([0], [0], color=fhe_color, linewidth=1.3,
                          linestyle=":", label="FHE 8-bit"))
    fig.legend(
        handles=handles,
        fontsize=legend_fs,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        frameon=False,
        handletextpad=0.4,
        columnspacing=1.2,
    )

    # Left inset reserves the strip the shared y-label sits in.
    plt.tight_layout(rect=[0.028, bottom_frac, 1, 1])

    base_save_path = Path(save_dir) / f"synth_scale_lines_{metric}_multipanel"
    _save_figure_both_formats(fig, base_save_path, bbox_inches="tight")
    plt.close()


def _significance_marker(p, levels):
    """Strictest tier `p` clears, or None if it clears none."""
    for marker, bound in sorted(levels.items(), key=lambda kv: kv[1]):
        if p < bound:
            return marker
    return None


def _mark_significant(ax, sorted_keys, marked, levels=None, fontsize=8, expand_ylim=True):
    """
    Draw a significance marker above every violin in `marked`, at a constant
    height so the markers read as a scannable row rather than tracking each
    violin's top.

    `marked` maps mode_key -> Holm-corrected p; `levels` maps marker -> upper
    bound (config/visualization.yaml `significance.levels`).

    expand_ylim : reserve the marker headroom here by growing the y-limit. Pass False
                  when the caller has already set a shared y-limit that includes the
                  headroom — expanding per panel would otherwise give a marked panel
                  and an unmarked one different scales for a reason that has nothing
                  to do with the data.
    """
    if not marked:
        return

    levels = levels or _DEFAULT_SIG_LEVELS
    tiers = [(xi, _significance_marker(marked[k], levels))
             for xi, k in enumerate(sorted_keys) if k in marked]
    tiers = [(xi, m) for xi, m in tiers if m]
    if not tiers:
        return

    # Headroom so the markers clear the violins. "***" is no taller than "*",
    # but the extra room keeps a three-glyph marker off the panel label.
    if expand_ylim:
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y1 + 0.15 * (y1 - y0))

    for xi, marker in tiers:
        ax.annotate(marker, xy=(xi, 0.93), xycoords=("data", "axes fraction"),
                    ha="center", va="center", fontsize=fontsize + 2,
                    annotation_clip=False)


@lru_cache(maxsize=None)
def _significant_vs_real(metric: str, stats_dir: str = str(STATS_DIR)) -> dict:
    """
    Map (dataset, model) -> {mode_key: p_holm} for modes significantly worse
    than Real.

    Reads every results/stats/*.csv and keeps only reference-design rows whose
    reference is `standard`, i.e. analyses A1 (each generator vs real) and A2
    (each FHE precision vs real). The synthesis-scale and bit-width sweeps
    (A3/A4) live in the same directory but pin a different reference, so they
    are excluded by the mode_a filter rather than by filename.

    Returns an empty mapping when the tests have not been run, so the figures
    still render unannotated instead of failing.
    """
    marked: dict = {}
    for path in sorted(Path(stats_dir).glob("*.csv")):
        df = pd.read_csv(path)
        if df.empty or not {"mode_a", "mode_b", "significant_holm",
                            "p_holm"} <= set(df.columns):
            continue

        # significant_holm arrives as bool from a populated file but as the
        # string "True"/"False" from one pandas typed as object; normalise both.
        is_sig = df["significant_holm"].astype(str).str.lower() == "true"
        sel = df[is_sig
                 & (df["metric"] == metric)
                 & (df["comparison"] == "reference")
                 & (df["mode_a"] == "standard")]

        for row in sel.itertuples():
            meta = parse_filename_metadata(row.mode_b)
            # The violin panels show the canonical scale-100 view, so a
            # contrast against some other scale must not mark that violin.
            if meta["synth_scale"] not in (None, 100):
                continue
            cell = marked.setdefault((row.dataset, row.model), {})
            mode_key = _raw_mode_key(meta["mode"], meta["n_bits"])
            # A contrast should appear in exactly one file, but a stale table
            # left in results/stats/ can duplicate it. Keep the weaker p so a
            # leftover file cannot silently promote a mode to a higher tier.
            cell[mode_key] = max(cell.get(mode_key, 0.0), float(row.p_holm))

    return marked


def plot_violinplot_multipanel(
    df, metric="roc_auc", save_dir=FIGURES_DIR, cfg=None,
    viz_cfg_path="config/visualization.yaml",
):
    """
    Page-width violin multipanel — one file per dataset.

    For each dataset a separate figure is written: a vertical column of violin panels
    (one per model) that share a single y-axis label. Each panel plots `metric`
    (default ROC-AUC) bootstrap distributions across all modes (Real, synthesizers,
    FHE bit-widths) on the x-axis, tinted by group with shaded group bands.
    Violins only (no strip dots).

    Geometry: the figure is emitted at exactly `figures.page_width_in` and saved with
    no tight bounding box, so the PDF media box is that width and the on-page scale is
    a known constant rather than whatever a tight bbox happened to trim to. Do not
    reintroduce bbox_inches="tight" here — it silently rescales all the type. The
    canvas is wider than the text block on purpose (see `page_width_in`), so the point
    sizes below print reduced by that ratio. Panel height is `_VIOLIN_PANEL_H_IN`,
    the number to tune after looking at a compiled page.

    Each panel is drawn on one shared y-limit per dataset, computed across all three
    models with the significance headroom reserved unconditionally, so the panels of a
    dataset can be compared by eye — which is the whole point of stacking them — and
    so a marked panel is not scaled differently from an unmarked one.

    The mode axis carries short codes (Real, ARF, BN, CTGAN, GC, NF, FHE-2…FHE-12)
    since the full names overlap at page width. Mode colours/order are computed once
    from the global mode set, so every dataset file is directly comparable.

    Each file carries its dataset name as a header, so it identifies itself wherever it
    is placed and the LaTeX side needs no sub-caption to name it.

    Canonical scale-100 view: synthesizer rows are filtered to synth_scale == 100 so
    each synthesizer contributes a single violin (matches how the single-panel violins
    are generated). Saved as: violinplot_{metric}_multipanel__{dataset}.{fmt}

    Marked violins are significantly WORSE than Real, one-sided and
    Holm-corrected, read from results/stats/ (run the tests first, see
    jobs/run_azure_analysis.sh). Tiers come from config/visualization.yaml
    `significance.levels`, by default * p<0.05, ** p<0.01, *** p<0.001 on the
    Holm-corrected p.

    For the caption: the markers span two separate Holm families, the generators
    (A1) and the bit widths (A2), so state both family sizes; and an unmarked
    violin means "not significantly worse", not "equivalent".
    """
    if cfg is None:
        cfg = _load_viz_config(viz_cfg_path)

    violin_cfg = cfg["violinplot"]
    fig_cfg    = cfg["figures"]

    _apply_publication_style(cfg)

    if metric not in df.columns:
        return

    # Canonical scale-100 view: one violin per synthesizer (drop 150/300 variants).
    df = df[df["synth_scale"].isna() | (df["synth_scale"] == 100)].copy()
    df["mode_key"] = df.apply(lambda r: _raw_mode_key(r["mode"], r["n_bits"]), axis=1)

    data = df.dropna(subset=[metric])
    if data.empty:
        return

    datasets      = sorted(data["dataset"].dropna().unique())
    models_sorted = sorted(data["model"].dropna().unique())
    if not datasets or not models_sorted:
        return

    # Global mode display — identical colours/order in every file/panel.
    all_keys    = data["mode_key"].unique()
    sorted_keys = _sort_raw_keys(all_keys)
    label_map, color_map, label_group_map = _build_mode_display(cfg, all_keys)
    order = [label_map[k] for k in sorted_keys]                  # full names (legend)
    codes = [_mode_short_code(k) for k in sorted_keys]           # short x-tick codes
    data = data.copy()
    data["mode_label"] = data["mode_key"].map(label_map)

    n_model   = len(models_sorted)
    n_mode    = len(order)
    font_cfg  = cfg["fonts"]
    # Canvas point sizes. They print reduced by textwidth/page_width_in (see docstring).
    tick_fs   = font_cfg.get("panel_tick_size", 8)
    label_fs  = font_cfg.get("panel_label_size", 9)
    fig_w     = _page_width_in(cfg)
    ref_label = label_map.get("standard")       # "Real" — the baseline reference

    # Significance markers: a tiered symbol per mode that is significantly WORSE
    # than Real. Absent tests leave this empty and the panels render unannotated.
    significant = _significant_vs_real(metric)
    sig_levels  = cfg.get("significance", {}).get("levels") or _DEFAULT_SIG_LEVELS
    fmt       = fig_cfg["format"]
    ylabel    = "ROC-AUC" if metric == "roc_auc" else format_metric_name(metric)

    # hspace is a fraction of the average panel height, so the axes region spans
    # panel_h * (n + (n-1)*hspace) and the two absolute margins sit outside it.
    fig_h = (_VIOLIN_PANEL_H_IN * (n_model + (n_model - 1) * _VIOLIN_HSPACE)
             + _VIOLIN_TOP_IN + _VIOLIN_BOTTOM_IN)

    for dataset in datasets:
        ds_data = data[data["dataset"] == dataset]
        if ds_data.empty:
            continue

        # One y-limit for the whole dataset, so its three model panels can be read
        # against each other. cut=0 truncates each KDE at the observed data, so the
        # data range is the true drawn extent and nothing gets clipped.
        lo, hi = float(ds_data[metric].min()), float(ds_data[metric].max())
        span   = (hi - lo) or (abs(hi) or 1.0) * 0.05
        ylim   = (lo - 0.05 * span, hi + _VIOLIN_MARKER_HEADROOM * span)

        fig, axes = plt.subplots(
            n_model, 1,
            figsize=(fig_w, fig_h),
            gridspec_kw={"hspace": _VIOLIN_HSPACE},
            sharey=True,
            squeeze=False,
        )
        # Reserve margins in absolute inches (predictable without a local render):
        # left = y-ticks + supylabel, top = header + "(a) LR" tag, bottom = mode codes
        # over the group names.
        left_frac  = 0.66 / fig_w
        right_frac = 1 - 0.10 / fig_w   # half of the "FHE-12" tick label overhangs
        fig.subplots_adjust(
            left=left_frac,
            right=right_frac,
            top=1 - _VIOLIN_TOP_IN / fig_h,
            bottom=_VIOLIN_BOTTOM_IN / fig_h,
        )

        for mi, model in enumerate(models_sorted):
            ax     = axes[mi, 0]
            subset = ds_data[ds_data["model"] == model]

            if not subset.empty:
                _draw_violinplot_panel(
                    ax, subset, metric, order, color_map, violin_cfg,
                    show_strip=False,
                    reference_label=ref_label,
                    y_max_ticks=violin_cfg.get("y_max_ticks"),
                )
                # Group names ride under the bottom panel's mode codes only; the
                # shaded bands carry the grouping on every panel.
                _add_group_separators(ax, order, label_group_map, cfg,
                                      show_labels=(mi == n_model - 1),
                                      label_fontsize=tick_fs,
                                      label_y=_VIOLIN_GROUP_LABEL_Y)
                # Headroom is already in `ylim` for every panel, marked or not.
                _mark_significant(ax, sorted_keys, significant.get((dataset, model), {}),
                                  levels=sig_levels, fontsize=label_fs,
                                  expand_ylim=False)

            ax.set_xlim(-0.5, n_mode - 0.5)
            ax.set_ylim(*ylim)
            ax.set_xlabel("")
            ax.set_ylabel("")          # shared y-label added once per figure below
            ax.tick_params(labelsize=tick_fs, length=3, pad=2)

            # Panel letter + model tag, e.g. "(a) LR", flush with the y-axis in the
            # strip above each panel. It cannot go inside the panel: the significance
            # markers occupy that corner, and a "***" on the first synthesizer sits
            # close enough to run into a three-glyph tag like "(c) XGB".
            _add_panel_label(ax, mi, fontsize=label_fs, x=0.0, y=1.02,
                             suffix=_abbrev_model(model))

            # Short mode codes (horizontal) only on the bottom panel.
            if mi == n_model - 1:
                ax.set_xticks(range(n_mode))
                ax.set_xticklabels(codes, rotation=0, ha="center", fontsize=tick_fs)
            else:
                ax.tick_params(labelbottom=False)

        # Dataset header, centred over the axes rather than the canvas (the left
        # margin is much wider than the right, so figure-centred would read as offset).
        fig.suptitle(
            _fmt_dataset(dataset),
            x=(left_frac + right_frac) / 2,
            y=1 - 0.04 / fig_h, va="top",
            fontsize=label_fs + 1, fontweight="bold",
        )
        fig.supylabel(ylabel, fontsize=label_fs, x=0.012)   # shared y-axis label

        # No bbox_inches="tight" here — the media box must stay exactly fig_w wide so
        # the figure renders 1:1 at \textwidth.
        base_save_path = Path(save_dir) / f"violinplot_{metric}_multipanel__{dataset}"
        _save_figure_both_formats(fig, base_save_path)
        plt.close(fig)


# ===========================================================
# ROC CURVES (FROM RAW PREDICTIONS)
# ===========================================================
#
# Unlike every figure above, these read the raw per-sample scores in
# results/predictions/*.json (y_true, y_proba) rather than pre-computed metric
# JSONs, so they can draw true ROC curves. The 95% true-positive-rate band is a
# vertical-averaging bootstrap that reuses the project's resample scheme
# (np.random.default_rng(seed).integers(0, N, N), see src/bootstrap_utils.py):
# it draws the same resamples that produced the reported ROC-AUC CIs, so the band
# is the curve-level analog of those intervals.

PREDICTIONS_DIR = Path("results/predictions")

_ROC_FPR_GRID = np.linspace(0.0, 1.0, 201)

# Axes window for the ROC panels as (fpr_min, fpr_max, tpr_min, tpr_max), or None
# for the full unit square. These classifiers sit at AUC ~0.8-0.99, so the curves
# crowd into the upper-left corner and most of the unit square is empty; cropping
# to that corner quadruples the effective resolution at unchanged panel size. The
# chance diagonal y=x meets a cropped window only at its lower-right corner point,
# so it stops earning a legend entry once a zoom is in effect.
_ROC_ZOOM_DEFAULT = (0.0, 0.5, 0.5, 1.0)

# Panel height / width for the ROC panels; None lets them fill their grid slot.
# A square panel at the transposed width (~1.8 in) would need ~14 in of height for
# six dataset rows, and the hardcoded figure height that used to pair with
# set_box_aspect(1) left a dead vertical band once the grid stopped being 3 rows.
_ROC_BOX_ASPECT = None


def _roc_zoom(cfg):
    """(fpr_min, fpr_max, tpr_min, tpr_max) for the ROC panels, or None for full."""
    raw = cfg.get("roc", {}).get("zoom", _ROC_ZOOM_DEFAULT)
    return None if raw is None else tuple(float(v) for v in raw)


def load_predictions(predictions_dir=PREDICTIONS_DIR, split="test"):
    """
    Load raw per-sample predictions into preds[dataset][model][raw_mode] = (y_true, y_proba).

    raw_mode is the filename's leading "__" segment kept verbatim ("standard",
    "arf_100", "fhe_8", ...), so synthesis scales and FHE bit-widths stay distinct.
    Files without probabilities (y_proba is null) are skipped — ROC needs scores.
    """
    preds: dict = {}
    for path in Path(predictions_dir).glob(f"*__{split}__predictions.json"):
        parts = path.stem.split("__")
        if len(parts) < 4 or parts[3] != split:
            continue
        raw_mode, model, dataset = parts[0], parts[1], parts[2]

        with open(path) as f:
            data = json.load(f)
        y_proba = data.get("y_proba")
        y_true = data.get("y_true")
        if y_proba is None or y_true is None:
            continue

        (preds.setdefault(dataset, {})
              .setdefault(model, {})[raw_mode]) = (
            np.asarray(y_true), np.asarray(y_proba, dtype=float)
        )
    return preds


def _bootstrap_settings(bootstrap_cfg_path="config/bootstrap.yaml"):
    """Return (n, seed) from bootstrap.yaml, defaulting to the project convention."""
    try:
        cfg = load_config(bootstrap_cfg_path)
        return int(cfg.get("n", 1000)), int(cfg.get("seed", 42))
    except Exception:
        return 1000, 42


def _roc_from_pred(y_true, y_proba):
    """(fpr, tpr, auc) for one prediction set. Returns None if AUC is undefined."""
    from sklearn.metrics import roc_curve, roc_auc_score

    y_true = np.asarray(y_true)
    if np.unique(y_true).size < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    return fpr, tpr, auc


def _bootstrap_tpr_band(y_true, y_proba, fpr_grid=_ROC_FPR_GRID, n=1000, seed=42,
                        lo_pct=2.5, hi_pct=97.5):
    """
    Vertical-averaging bootstrap band: (tpr_lo, tpr_hi) on fpr_grid, or None.

    Reproduces the reported ROC-AUC resamples (same rng scheme + seed). Each
    resample's ROC is interpolated onto the shared FPR grid; resamples that lose a
    class (ROC undefined) are dropped. The band is the lo/hi percentile of TPR at
    each FPR grid point.
    """
    from sklearn.metrics import roc_curve

    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba, dtype=float)
    n_samples = len(y_true)
    rng = np.random.default_rng(seed)

    tprs = []
    for _ in range(n):
        idx = rng.integers(0, n_samples, size=n_samples)
        yt = y_true[idx]
        if np.unique(yt).size < 2:
            continue
        fpr_b, tpr_b, _ = roc_curve(yt, y_proba[idx])
        interp = np.interp(fpr_grid, fpr_b, tpr_b)
        interp[0] = 0.0
        tprs.append(interp)

    if len(tprs) < 2:
        return None
    tprs = np.vstack(tprs)
    return np.percentile(tprs, lo_pct, axis=0), np.percentile(tprs, hi_pct, axis=0)


def _fmt_auc(auc):
    """Compact AUC string, e.g. 0.938 -> '.94', 1.0 -> '1.00'."""
    s = f"{auc:.2f}"
    return s[1:] if s.startswith("0") else s


@lru_cache(maxsize=None)
def _stored_metric_median(mode, model, dataset, metric="roc_auc"):
    """
    Median of the stored bootstrap replicates for one cell, or None if unavailable.

    The ROC panels draw the OBSERVED test-set curve, which is geometry rather than
    an aggregate, but the AUC printed beside it must be the same number the tables
    report — otherwise the figure and Table S2 disagree in the third decimal for no
    reason a reader can see. Reading the stored replicates guarantees agreement by
    construction instead of re-deriving it from a second resampling pass.
    """
    path = Path(_metrics_dir_from_config()) / f"{mode}__{model}__{dataset}__test__metrics.json"
    if not path.exists():
        return None
    values = json.loads(path.read_text(encoding="utf-8")).get("metrics", {}).get(metric)
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if arr.size else None


def _draw_roc_panel(ax, curves, fpr_grid, band_labels, annotate_labels,
                    n_boot, seed, auc_fontsize=6, zoom=None):
    """
    Render one ROC panel.

    curves : ordered list of dicts {label, short, color, linestyle, y_true, y_proba},
             optionally carrying "auc" — the reported (median) AUC for that cell.
             When absent the observed AUC of the drawn curve is printed instead.
    band_labels     : labels that get a shaded 95% TPR bootstrap band.
    annotate_labels : labels whose AUC is printed in the lower-right block.
    zoom            : axes window, see _roc_zoom. The AUC block stays in the panel's
                      lower-right, which is empty under either window.
    """
    # Chance diagonal first so curves sit on top.
    ax.plot([0, 1], [0, 1], color="#9a9a9a", linestyle=(0, (1, 1)),
            linewidth=0.8, zorder=1)

    annotations = []  # (short, auc, color) in curve order
    for c in curves:
        roc = _roc_from_pred(c["y_true"], c["y_proba"])
        if roc is None:
            continue
        fpr, tpr, auc = roc

        if c["label"] in band_labels:
            band = _bootstrap_tpr_band(c["y_true"], c["y_proba"], fpr_grid,
                                       n=n_boot, seed=seed)
            if band is not None:
                lo, hi = band
                ax.fill_between(fpr_grid, lo, hi, color=c["color"],
                                alpha=0.15, linewidth=0, zorder=2)

        ax.plot(fpr, tpr, color=c["color"], linestyle=c["linestyle"],
                linewidth=1.1, zorder=3, solid_capstyle="round")

        if c["label"] in annotate_labels:
            reported = c.get("auc")
            annotations.append((c["short"],
                                auc if reported is None else reported,
                                c["color"]))

    # AUC block in the lower-right whitespace (below the diagonal), stacked so the
    # first curve sits at the top.
    n_ann = len(annotations)
    for i, (short, auc, color) in enumerate(annotations):
        y = 0.05 + (n_ann - 1 - i) * 0.105
        ax.text(0.96, y, f"{short} {_fmt_auc(auc)}",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=auc_fontsize, color=color, zorder=4)

    x0, x1, y0, y1 = zoom if zoom else (0.0, 1.0, 0.0, 1.0)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    if _ROC_BOX_ASPECT is not None:
        ax.set_box_aspect(_ROC_BOX_ASPECT)
    ax.set_xticks(np.linspace(x0, x1, 3))
    ax.set_yticks(np.linspace(y0, y1, 3))


def _roc_grid_figure(preds, cfg, *, panel_curves, band_labels, annotate_labels,
                     legend_handles, save_name, save_dir=FIGURES_DIR, legend_ncol=None,
                     draw_panel=None, xlabel="False Positive Rate",
                     ylabel="True Positive Rate"):
    """
    Shared N-dataset x N-model ROC multipanel scaffold (datasets on rows, see
    _grid_fig_height).

    panel_curves(preds, dataset, model, cfg) -> ordered list of curve dicts for a panel.
    legend_handles : list of Line2D for the shared bottom legend.
    legend_ncol    : columns in the shared legend (defaults to a single row, capped
                     at 6 so a long precision legend wraps instead of overflowing).
    draw_panel     : optional draw_panel(ax, curves) replacing the ROC panel drawer,
                     so other per-sample-score figures (calibration) reuse this grid.
                     band_labels / annotate_labels are only used by the ROC drawer.
    xlabel, ylabel : bottom-row x label and the shared y label.
    Mirrors the layout/margins of plot_synth_scale_lines_multipanel.
    """
    import math
    _apply_publication_style(cfg)

    # Canonical dataset order (known first, any extras appended), models alphabetical.
    datasets = [d for d in _DATASET_LABELS if d in preds]
    datasets += sorted(d for d in preds if d not in datasets)
    models = sorted({m for d in datasets for m in preds.get(d, {})})
    if not datasets or not models:
        return

    n_boot, seed = _bootstrap_settings()
    n_row, n_col = len(datasets), len(models)
    tick_fs, label_fs = 7, 8
    zoom = _roc_zoom(cfg)

    if legend_ncol is None:
        legend_ncol = min(len(legend_handles), 6)
    legend_rows = math.ceil(len(legend_handles) / legend_ncol)

    fig_h       = _grid_fig_height(n_row, row_height=1.30, legend_rows=legend_rows)
    bottom_frac = _grid_bottom_frac(fig_h, legend_rows=legend_rows)

    fig, axes = plt.subplots(
        n_row, n_col,
        figsize=(_IEEE_FULL_WIDTH_IN, fig_h),
        sharex=True, sharey=True,   # every panel shows the identical ROC window
        squeeze=False,
    )

    for r, dataset in enumerate(datasets):
        for c, model in enumerate(models):
            ax = axes[r, c]
            curves = panel_curves(preds, dataset, model, cfg)
            if curves and draw_panel is not None:
                draw_panel(ax, curves)
            elif curves:
                _draw_roc_panel(ax, curves, _ROC_FPR_GRID, band_labels,
                                annotate_labels, n_boot, seed, zoom=zoom)

            ax.tick_params(labelsize=tick_fs, length=3, pad=2,
                           labelbottom=(r == n_row - 1), labelleft=(c == 0))
            sns.despine(ax=ax)

            if r == 0:
                ax.set_title(_abbrev_model(model), fontsize=label_fs, pad=4)
            if r == n_row - 1:
                ax.set_xlabel(xlabel, fontsize=label_fs, labelpad=3)
            if c == 0:
                ax.set_ylabel(_dataset_row_label(dataset), fontsize=label_fs,
                              labelpad=3)

            _add_panel_label(ax, r * n_col + c, fontsize=label_fs, x=0.0)

    # The per-row y-axis now names the dataset, so the quantity it measures is
    # stated once for the whole grid.
    fig.supylabel(ylabel, fontsize=label_fs, x=0.012)

    fig.legend(
        handles=legend_handles,
        fontsize=7,
        ncol=legend_ncol,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        frameon=False,
        handletextpad=0.4,
        columnspacing=1.2,
    )
    # Left inset reserves the strip the shared y-label sits in.
    plt.tight_layout(rect=[0.028, bottom_frac, 1, 1])

    base_save_path = Path(save_dir) / save_name
    _save_figure_both_formats(fig, base_save_path, bbox_inches="tight")
    plt.close(fig)


def _primary_trio(cfg):
    """
    The primary-RQ mode trio shared by the ROC and calibration figures, so the two
    cannot drift apart: (raw_mode, label, short, color, linestyle, marker).
    Distinct line styles (and markers, where points are drawn) keep the trio
    separable in greyscale on top of the colorblind-safe hues.
    """
    return [
        ("standard", "Real",      "R", _mode_color(cfg, "standard"), "-",              "o"),
        ("arf_100",  "ARF",       "A", _mode_color(cfg, "arf"),      (0, (5, 1.5)),    "s"),
        ("fhe_8",    "FHE 8-bit", "F", _mode_color(cfg, "fhe_8"),    (0, (3, 1, 1, 1)), "^"),
    ]


def _primary_roc_parts(cfg):
    """
    (panel_curves, labels, legend_handles) for the primary-RQ ROC trio, shared by the
    full multipanel and the top-model figure so their styling cannot drift apart.
    labels is the set of curve labels that get a 95% band and an AUC annotation.
    """
    from matplotlib.lines import Line2D

    real_color = _mode_color(cfg, "standard")
    arf_color  = _mode_color(cfg, "arf")
    fhe_color  = _mode_color(cfg, "fhe_8")

    # (raw_mode, label, short, color, linestyle); the marker is unused here.
    spec = [s[:5] for s in _primary_trio(cfg)]

    def panel_curves(preds, dataset, model, cfg):
        avail = preds.get(dataset, {}).get(model, {})
        curves = []
        for raw, label, short, color, ls in spec:
            if raw in avail:
                yt, yp = avail[raw]
                curves.append({"label": label, "short": short, "color": color,
                               "linestyle": ls, "y_true": yt, "y_proba": yp,
                               "auc": _stored_metric_median(raw, model, dataset)})
        return curves

    labels = {label for _, label, *_ in spec}
    legend_handles = [
        Line2D([0], [0], color=real_color, linestyle="-",
               linewidth=1.3, label="Real"),
        Line2D([0], [0], color=arf_color, linestyle=(0, (5, 1.5)),
               linewidth=1.3, label="ARF (best generator)"),
        Line2D([0], [0], color=fhe_color, linestyle=(0, (3, 1, 1, 1)),
               linewidth=1.3, label="FHE 8-bit"),
    ]
    # The chance diagonal falls outside a cropped ROC window, so it only earns a
    # legend entry when the panels show the full unit square.
    if _roc_zoom(cfg) is None:
        legend_handles.append(
            Line2D([0], [0], color="#9a9a9a", linestyle=(0, (1, 1)),
                   linewidth=1.0, label="Chance")
        )
    return panel_curves, labels, legend_handles


def plot_roc_primary_multipanel(preds, save_dir=FIGURES_DIR, cfg=None,
                                viz_cfg_path="config/visualization.yaml"):
    """
    Primary-RQ ROC figure: Real vs best synthetic generator (ARF, scale 100) vs
    FHE 8-bit, one panel per (dataset, model), each curve with a 95% TPR band.
    Saved as: roc_curves_primary_multipanel.{fmt}
    """
    if cfg is None:
        cfg = _load_viz_config(viz_cfg_path)

    panel_curves, labels, legend_handles = _primary_roc_parts(cfg)

    _roc_grid_figure(
        preds, cfg,
        panel_curves=panel_curves,
        band_labels=labels,
        annotate_labels=labels,
        legend_handles=legend_handles,
        save_name="roc_curves_primary_multipanel",
        save_dir=save_dir,
    )


def _top_model_per_dataset(datasets, models):
    """
    {dataset: model} with the highest Real ROC-AUC per dataset.

    Scores are the stored bootstrap medians (the numbers the tables and the panel AUC
    labels print), rounded to 3 dp as the tables are, so a "tie" means the reader sees
    the same value. Ties break on ARF (scale 100) + FHE 8-bit at the same rounding,
    then alphabetically, so the pick is deterministic. Models with no stored Real
    median are skipped.
    """
    def r3(mode, model, dataset):
        v = _stored_metric_median(mode, model, dataset)
        return -np.inf if v is None else round(v, 3)

    picks = {}
    for dataset in datasets:
        scored = []
        for model in sorted(models):
            real = _stored_metric_median("standard", model, dataset)
            if real is None:
                continue
            tiebreak = r3("arf_100", model, dataset) + r3("fhe_8", model, dataset)
            scored.append((round(real, 3), tiebreak, model))
        if scored:
            # max on (real, tiebreak); among full ties the alphabetically first wins.
            best = max(scored, key=lambda s: (s[0], s[1]))
            picks[dataset] = best[2]
    return picks


# Row height of the 2x3 top-model grid. The full multipanel uses 1.30 in for six
# rows; with two rows the panels can be roughly square at the same figure width.
_ROC_TOP_ROW_HEIGHT_IN = 2.1


def plot_roc_primary_top_model(preds, save_dir=FIGURES_DIR, cfg=None,
                               viz_cfg_path="config/visualization.yaml"):
    """
    Primary-RQ ROC figure reduced to the best classifier per dataset (highest Real
    ROC-AUC, see _top_model_per_dataset): one larger panel per dataset in a 2x3 grid,
    drawn exactly as roc_curves_primary_multipanel. The panel title names the
    dataset and the selected model.
    Saved as: roc_curves_primary_top_model.{fmt}
    """
    import math

    if cfg is None:
        cfg = _load_viz_config(viz_cfg_path)
    _apply_publication_style(cfg)

    datasets = [d for d in _DATASET_LABELS if d in preds]
    datasets += sorted(d for d in preds if d not in datasets)
    models = sorted({m for d in datasets for m in preds.get(d, {})})
    picks = _top_model_per_dataset(datasets, models)
    datasets = [d for d in datasets if d in picks]
    if not datasets:
        return

    panel_curves, labels, legend_handles = _primary_roc_parts(cfg)

    n_boot, seed = _bootstrap_settings()
    n_col = 3
    n_row = math.ceil(len(datasets) / n_col)
    tick_fs, label_fs = 7, 8
    zoom = _roc_zoom(cfg)

    legend_ncol = min(len(legend_handles), 6)
    legend_rows = math.ceil(len(legend_handles) / legend_ncol)
    fig_h       = _grid_fig_height(n_row, row_height=_ROC_TOP_ROW_HEIGHT_IN,
                                   legend_rows=legend_rows)
    bottom_frac = _grid_bottom_frac(fig_h, legend_rows=legend_rows)

    fig, axes = plt.subplots(
        n_row, n_col,
        figsize=(_IEEE_FULL_WIDTH_IN, fig_h),
        sharex=True, sharey=True,
        squeeze=False,
    )

    for i, ax in enumerate(axes.flat):
        if i >= len(datasets):
            ax.axis("off")
            continue
        dataset = datasets[i]
        model = picks[dataset]
        r, c = divmod(i, n_col)
        # Bottom-row x labels go to the last panel in each column, so a short final
        # row still gets its ticks under the panels above the empty slots.
        last_in_col = i + n_col >= len(datasets)

        curves = panel_curves(preds, dataset, model, cfg)
        if curves:
            _draw_roc_panel(ax, curves, _ROC_FPR_GRID, labels, labels,
                            n_boot, seed, zoom=zoom)

        ax.tick_params(labelsize=tick_fs, length=3, pad=2,
                       labelbottom=last_in_col, labelleft=(c == 0))
        sns.despine(ax=ax)

        ax.set_title(f"{_fmt_dataset(dataset)} ({_abbrev_model(model)})",
                     fontsize=label_fs, pad=4)
        if last_in_col:
            ax.set_xlabel("False Positive Rate", fontsize=label_fs, labelpad=3)
        _add_panel_label(ax, i, fontsize=label_fs, x=0.0)

    fig.supylabel("True Positive Rate", fontsize=label_fs, x=0.012)

    fig.legend(
        handles=legend_handles,
        fontsize=7,
        ncol=legend_ncol,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        frameon=False,
        handletextpad=0.4,
        columnspacing=1.2,
    )
    plt.tight_layout(rect=[0.028, bottom_frac, 1, 1])

    base_save_path = Path(save_dir) / "roc_curves_primary_top_model"
    _save_figure_both_formats(fig, base_save_path, bbox_inches="tight")
    plt.close(fig)


def plot_roc_fhe_precision_multipanel(preds, save_dir=FIGURES_DIR, cfg=None,
                                      viz_cfg_path="config/visualization.yaml"):
    """
    RQ2 ROC figure: Real baseline plus FHE at every bit-width (2..12, shaded
    light->dark by precision), one panel per (dataset, model). Only the Real
    reference carries a 95% TPR band — an FHE curve entering that band is
    statistically indistinguishable from the baseline, while seven overlapping
    bands would be unreadable.
    Saved as: roc_curves_fhe_precision_multipanel.{fmt}
    """
    from matplotlib.lines import Line2D

    if cfg is None:
        cfg = _load_viz_config(viz_cfg_path)

    real_color = _mode_color(cfg, "standard")

    # FHE bit-widths present anywhere, ascending, shaded via the existing FHE ramp.
    fhe_bits = sorted({
        int(raw.split("_")[1])
        for d in preds.values() for m in d.values() for raw in m
        if raw.startswith("fhe_")
    })
    fhe_gcfg = cfg.get("groups", {}).get("fhe", {})
    base_color = fhe_gcfg.get("base_color", "#8c564b")
    l_range = fhe_gcfg.get("lightness_range", [0.72, 0.32])
    bit_colors = dict(zip(fhe_bits, _lightness_ramp(base_color, len(fhe_bits), l_range)))

    def panel_curves(preds, dataset, model, cfg):
        avail = preds.get(dataset, {}).get(model, {})
        curves = []
        if "standard" in avail:
            yt, yp = avail["standard"]
            curves.append({"label": "Real", "short": "R", "color": real_color,
                           "linestyle": "-", "y_true": yt, "y_proba": yp,
                           "auc": _stored_metric_median("standard", model, dataset)})
        for nb in fhe_bits:
            raw = f"fhe_{nb}"
            if raw in avail:
                yt, yp = avail[raw]
                curves.append({"label": f"FHE {nb}-bit", "short": f"{nb}b",
                               "color": bit_colors[nb], "linestyle": "-",
                               "y_true": yt, "y_proba": yp,
                               "auc": _stored_metric_median(raw, model, dataset)})
        return curves

    # Annotate only the anchors (Real + lowest/highest precision) to avoid a
    # seven-line AUC block in a narrow panel.
    annotate = {"Real"}
    if fhe_bits:
        annotate |= {f"FHE {fhe_bits[0]}-bit", f"FHE {fhe_bits[-1]}-bit"}

    legend_handles = [
        Line2D([0], [0], color=real_color, linestyle="-", linewidth=1.3, label="Real"),
    ]
    legend_handles += [
        Line2D([0], [0], color=bit_colors[nb], linestyle="-", linewidth=1.3,
               label=f"FHE {nb}-bit")
        for nb in fhe_bits
    ]
    if _roc_zoom(cfg) is None:
        legend_handles.append(
            Line2D([0], [0], color="#9a9a9a", linestyle=(0, (1, 1)),
                   linewidth=1.0, label="Chance")
        )

    _roc_grid_figure(
        preds, cfg,
        panel_curves=panel_curves,
        band_labels={"Real"},
        annotate_labels=annotate,
        legend_handles=legend_handles,
        save_name="roc_curves_fhe_precision_multipanel",
        save_dir=save_dir,
        legend_ncol=4,
    )


# ===========================================================
# CALIBRATION (INTERCEPT / SLOPE)
# ===========================================================
#
# Same grid and mode trio as the primary ROC figure. Each panel draws, per mode,
# the logistic recalibration curve expit(a + b * logit(p)) over the central
# `line_pct` range of that mode's predictions (the tails, where a few extreme scores
# drive the fit, are not drawn) plus a few equal-count bin means as the raw
# evidence. Real also carries a 95% bootstrap band of its recalibration curve, so the
# reader can see how much of an S-shape is sampling noise; the other modes get no
# band, which would triple the clutter. Each panel prints the calibration intercept
# and slope (Van Calster et al.'s calibration hierarchy):
#   alpha (calibration-in-the-large): intercept of logit P(y=1) = alpha + offset(logit p);
#                                     ideal 0, > 0 means risks are under-estimated.
#   beta  (calibration slope)       : b in logit P(y=1) = a + b * logit p;
#                                     ideal 1, < 1 means predictions are too extreme.
# Probabilities are clipped to [eps, 1 - eps] before the logit, since RF emits exact
# 0/1 scores.

_CALIBRATION_DEFAULTS = {"n_bins": 5, "eps": 1e-4, "line_pct": (2.5, 97.5)}

# Bin dots are the evidence and the recalibration line is the summary, so the dots
# carry full colour while the lines are washed 25% toward white. Dot area is 1.5^2
# times the original s=7, i.e. 50% larger in diameter.
_CAL_LINE_PALE = 0.25
_CAL_MARKER_S = 7 * 1.5 ** 2


def _pale(color, amount=_CAL_LINE_PALE):
    """`color` blended `amount` of the way toward white."""
    rgb = np.asarray(mcolors.to_rgb(color))
    return mcolors.to_hex(rgb + (1.0 - rgb) * amount)


def _calibration_cfg(cfg):
    """Calibration settings with hardcoded fallbacks, overlaid by any `calibration:` config."""
    d = dict(_CALIBRATION_DEFAULTS)
    d.update(cfg.get("calibration", {}) or {})
    return d


def _logistic_newton(X, y, offset, n_iter=50, tol=1e-8):
    """
    Maximum-likelihood logistic regression of y on X (with a fixed offset) by
    Newton-Raphson. Returns the coefficient vector, or NaNs when the fit does not
    converge (e.g. separation) or y has a single class.
    """
    from scipy.special import expit

    nan = np.full(X.shape[1], np.nan)
    if np.unique(y).size < 2:
        return nan
    coef = np.zeros(X.shape[1])
    ridge = 1e-9 * np.eye(X.shape[1])
    for _ in range(n_iter):
        p = expit(offset + X @ coef)
        w = p * (1.0 - p)
        try:
            step = np.linalg.solve(X.T @ (X * w[:, None]) + ridge, X.T @ (y - p))
        except np.linalg.LinAlgError:
            return nan
        coef = coef + step
        if not np.all(np.isfinite(coef)):
            return nan
        if np.max(np.abs(step)) < tol:
            return coef
    return nan


def _calibration_fit(y_true, y_proba, eps=_CALIBRATION_DEFAULTS["eps"]):
    """(alpha, a, b): calibration-in-the-large alpha, and the recalibration line a + b*logit(p)."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_proba, dtype=float), eps, 1.0 - eps)
    lp = np.log(p / (1.0 - p))
    ones = np.ones((len(y), 1))
    alpha = _logistic_newton(ones, y, offset=lp)[0]
    a, b = _logistic_newton(np.column_stack([ones, lp]), y, offset=np.zeros(len(y)))
    return float(alpha), float(a), float(b)


def _calibration_intercept_slope(y_true, y_proba, eps=_CALIBRATION_DEFAULTS["eps"]):
    """(alpha, beta): calibration intercept (ideal 0) and slope (ideal 1). NaN if the fit fails."""
    alpha, _, beta = _calibration_fit(y_true, y_proba, eps)
    return alpha, beta


def _recalibration_band(y_true, y_proba, grid, eps, n=1000, seed=42,
                        lo_pct=2.5, hi_pct=97.5):
    """
    Percentile bootstrap band (lo, hi) of the recalibration curve on `grid`, or None.

    Same resampling scheme and seed as the reported bootstrap metrics (see
    _bootstrap_tpr_band). Each resample refits a + b*logit(p); resamples whose fit
    fails (single class, separation) are dropped.
    """
    from scipy.special import expit

    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_proba, dtype=float), eps, 1.0 - eps)
    lp = np.log(p / (1.0 - p))
    grid_lp = np.log(grid / (1.0 - grid))
    X = np.column_stack([np.ones(len(y)), lp])
    zeros = np.zeros(len(y))
    rng = np.random.default_rng(seed)

    curves = []
    for _ in range(n):
        idx = rng.integers(0, len(y), size=len(y))
        a, b = _logistic_newton(X[idx], y[idx], offset=zeros)
        if np.isfinite(a) and np.isfinite(b):
            curves.append(expit(a + b * grid_lp))
    if len(curves) < 2:
        return None
    curves = np.vstack(curves)
    return np.percentile(curves, lo_pct, axis=0), np.percentile(curves, hi_pct, axis=0)


def _fmt_cal(v, signed=False):
    """Compact calibration number: '+.04' / '−.12' / '.97' / '1.08'; 'n/a' for NaN."""
    if v is None or not np.isfinite(v):
        return "n/a"
    s = f"{abs(v):.2f}"
    s = s[1:] if s.startswith("0") else s
    if v < 0 and s.strip(".0"):
        return "−" + s
    return ("+" + s) if signed and s.strip(".0") else s


def _draw_calibration_panel(ax, curves, n_bins=5, eps=1e-4, line_pct=(2.5, 97.5),
                            band_labels=("Real",), n_boot=1000, seed=42, fontsize=6):
    """
    Render one calibration panel.

    curves      : ordered list of dicts {label, short, color, linestyle, marker, y_true, y_proba}.
    line_pct    : percentiles of each mode's predictions bounding its drawn line.
    band_labels : labels that get a 95% bootstrap band around their line.
    The alpha/beta block sits in the lower-right, the region that stays empty unless
    a model over-predicts badly; a light white backing keeps it legible if a curve
    does run through it.
    """
    from scipy.special import expit
    from sklearn.calibration import calibration_curve

    # Perfect-calibration diagonal first so curves sit on top.
    ax.plot([0, 1], [0, 1], color="#9a9a9a", linestyle=(0, (1, 1)),
            linewidth=0.8, zorder=1)

    rows = []  # (short, alpha, beta, color) in curve order
    for c in curves:
        y = np.asarray(c["y_true"])
        p = np.clip(np.asarray(c["y_proba"], dtype=float), 0.0, 1.0)
        if np.unique(y).size < 2:
            continue
        alpha, a, b = _calibration_fit(y, p, eps)

        p_lo, p_hi = np.percentile(p, line_pct)
        p_lo, p_hi = max(p_lo, eps), min(p_hi, 1.0 - eps)
        if np.isfinite(a) and np.isfinite(b) and p_hi > p_lo:
            grid = np.linspace(p_lo, p_hi, 101)
            if c["label"] in band_labels:
                band = _recalibration_band(y, p, grid, eps, n=n_boot, seed=seed)
                if band is not None:
                    ax.fill_between(grid, band[0], band[1], color=c["color"],
                                    alpha=0.15, linewidth=0, zorder=2)
            line = expit(a + b * np.log(grid / (1.0 - grid)))
            ax.plot(grid, line, color=_pale(c["color"]), linestyle=c["linestyle"],
                    linewidth=1.1, zorder=3, solid_capstyle="round")

        frac_pos, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
        ax.scatter(mean_pred, frac_pos, s=_CAL_MARKER_S, marker=c["marker"], color=c["color"],
                   edgecolors="white", linewidths=0.3, zorder=4, clip_on=False)

        rows.append((c["short"], alpha, b, c["color"]))

    # alpha/beta block: grey header, then one coloured row per mode (first curve on
    # top). Three right-aligned columns keep the decimals lined up.
    backing = dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.2)
    x_code, x_alpha, x_beta, dy = 0.62, 0.81, 0.98, 0.105
    n = len(rows)
    if n:
        y_head = 0.05 + n * dy
        for x, s in ((x_alpha, "α"), (x_beta, "β")):
            ax.text(x, y_head, s, transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=fontsize, color="#555555", zorder=5, bbox=backing)
    for i, (short, alpha, beta, color) in enumerate(rows):
        y_row = 0.05 + (n - 1 - i) * dy
        for x, s in ((x_code, short), (x_alpha, _fmt_cal(alpha, signed=True)),
                     (x_beta, _fmt_cal(beta))):
            ax.text(x, y_row, s, transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=fontsize, color=color, zorder=5, bbox=backing)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([0.0, 0.5, 1.0])


def _write_calibration_table(preds, path, eps):
    """Intercept/slope for EVERY mode x dataset x model with scores, as a flat CSV."""
    rows = []
    for dataset, by_model in preds.items():
        for model, by_mode in by_model.items():
            for mode, (yt, yp) in by_mode.items():
                alpha, beta = _calibration_intercept_slope(
                    yt, np.clip(yp, 0.0, 1.0), eps)
                rows.append({"mode": mode, "dataset": dataset, "model": model,
                             "n": len(yt), "intercept": alpha, "slope": beta})
    if not rows:
        return
    df = pd.DataFrame(rows).sort_values(["dataset", "model", "mode"])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.4f")


def plot_calibration_primary_multipanel(preds, save_dir=FIGURES_DIR, cfg=None,
                                        viz_cfg_path="config/visualization.yaml"):
    """
    Primary-RQ calibration figure: Real vs ARF (scale 100) vs FHE 8-bit, one panel
    per (dataset, model), with the calibration intercept and slope printed per mode.
    Also writes the intercept/slope of every mode to results/calibration_intercept_slope.csv.
    Saved as: calibration_primary_multipanel.{fmt}
    """
    from matplotlib.lines import Line2D

    if cfg is None:
        cfg = _load_viz_config(viz_cfg_path)
    ccfg = _calibration_cfg(cfg)
    n_bins, eps = int(ccfg["n_bins"]), float(ccfg["eps"])
    line_pct = tuple(float(v) for v in ccfg["line_pct"])
    n_boot, seed = _bootstrap_settings()
    spec = _primary_trio(cfg)

    def panel_curves(preds, dataset, model, cfg):
        avail = preds.get(dataset, {}).get(model, {})
        return [
            {"label": label, "short": short, "color": color, "linestyle": ls,
             "marker": marker, "y_true": avail[raw][0], "y_proba": avail[raw][1]}
            for raw, label, short, color, ls, marker in spec if raw in avail
        ]

    legend_names = {"standard": "Real", "arf_100": "ARF (best generator)",
                    "fhe_8": "FHE 8-bit"}
    legend_handles = [
        Line2D([0], [0], color=_pale(color), linestyle=ls, linewidth=1.3, marker=marker,
               markersize=3.5 * 1.5, markerfacecolor=color,
               markeredgecolor="white", markeredgewidth=0.3,
               label=legend_names.get(raw, label))
        for raw, label, _, color, ls, marker in spec
    ]
    legend_handles.append(
        Line2D([0], [0], color="#9a9a9a", linestyle=(0, (1, 1)), linewidth=1.0,
               label="Perfect calibration")
    )

    _roc_grid_figure(
        preds, cfg,
        panel_curves=panel_curves,
        band_labels=set(),
        annotate_labels=set(),
        legend_handles=legend_handles,
        save_name="calibration_primary_multipanel",
        save_dir=save_dir,
        draw_panel=lambda ax, curves: _draw_calibration_panel(
            ax, curves, n_bins=n_bins, eps=eps, line_pct=line_pct,
            band_labels=("Real",), n_boot=n_boot, seed=seed),
        xlabel="Predicted probability",
        ylabel="Observed proportion",
    )

    _write_calibration_table(preds, Path(save_dir).parent / "calibration_intercept_slope.csv",
                             eps)


# ===========================================================
# MAIN ENTRYPOINT
# ===========================================================

# ===========================================================
# RADAR OVERVIEW (PER-MODE UTILITY-VS-COST SIGNATURES)
# ===========================================================
#
# One polar panel per mode (Real / synthesizers at scale=100 / FHE at a chosen
# bit-width), each aggregating over all datasets x models. The 9 axes split into
# two contiguous half-circles so the grouping the reader must make is done for
# them by geometry:
#   - Performance (top half)   : native [0,1] metrics, mapped to an absolute band
#                                [0.5, 1.0] -> [centre, rim]. Outward = higher.
#   - Resource cost (bottom)   : log10 + min-max across the shown modes, INVERTED,
#                                so the cheapest shown mode reaches the rim.
# Outward therefore means "better" on every axis, and the polygon's area is a
# fair visual summary. Exact values live in the manuscript tables; the radar's
# job is the shape/signature comparison across modes.
#
# Colour does exactly one job here: group identity (performance vs resource), carried
# redundantly by a wedge wash + coloured spokes (never by the axis text). The mode's
# ink is a neutral slate, identical on every panel — the panel title names the mode,
# so it spends no colour and cannot collide with the group hues. The wash is dropped
# when `radar.envelope` is on, where wash + band stack into mud; those panels get a
# plain grey grid and lean on axis order alone to separate the halves.
#
# `radar.envelope` in config/visualization.yaml picks how each mode is drawn — one
# figure per run either way, so flip it and re-run to compare:
#   - false (default) : one polygon per mode, the median over (dataset x model) cells,
#                       with short IQR whiskers at each vertex.
#   - true            : that polygon replaced by a shaded p25-p75 band over those
#                       cells (no centre line), exposing how much the cells disagree.
# Real stays a single dashed median in both. The envelope carries two caveats, both of
# which belong in the caption:
#   (a) the band is a PER-AXIS quantile, so neither edge is a real (dataset, model)
#       combination — it is an envelope, not a case;
#   (b) radii are NOT comparable with the median version. Both use the same
#       normalisers, but the median version fits their ranges to the mode medians and
#       the envelope to the quantiles it draws, which overshoot on the resource axes.

# (column, short code, group) ordered by increasing display angle so the 5
# performance axes fill the top semicircle (ROC-AUC at top centre) and the 4
# resource axes fill the bottom semicircle, with no axis on the horizontal
# group boundary.
_RADAR_AXES = [
    ("accuracy",            "Acc",     "perf"),      # 18
    ("f1",                  "F1",      "perf"),      # 54
    ("roc_auc",             "AUC",     "perf"),      # 90  (top centre)
    ("precision",           "Prec",    "perf"),      # 126
    ("recall",              "Rec",     "perf"),      # 162
    ("mem_train_peak",      "Tr mem",  "resource"),  # 210
    ("mem_inf_peak",        "Inf mem", "resource"),  # 250
    ("one_time_cost",       "Train t", "resource"),  # 290
    ("inf_time_per_sample", "Inf t",   "resource"),  # 330
]

# All 9 axes evenly spaced (40 deg apart). ROC-AUC sits at the top (90 deg); the
# 5 performance axes run 10..170 deg (top) and the 4 resource axes 210..330 deg
# (bottom), so the two groups stay contiguous while the spacing stays uniform.
_RADAR_ANGLES_DEG = [10, 50, 90, 130, 170, 210, 250, 290, 330]

_RADAR_DEFAULTS = {
    "perf_color": "#0072b2",
    "resource_color": "#d55e00",
    "poly_color": "#2b2b2b",
    "baseline_color": "#8a8a8a",
    "grid_color": "#cfcfcf",
    "perf_band": (0.5, 1.0),
    "perf_norm": "minmax",     # "minmax" (across shown modes) | "absolute" (fixed band)
    "fhe_n_bits": 8,
    "primary_synth": ["arf", "bayesian_network", "ctgan", "gaussian_copula", "nflow"],
    "envelope": False,            # true -> shaded p25-p75 band instead of the median
    "envelope_quantiles": (25, 75),
    "envelope_band_alpha": 0.12,
}


def _radar_cfg(cfg):
    """Radar settings with hardcoded fallbacks, overlaid by any `radar:` config."""
    d = dict(_RADAR_DEFAULTS)
    d.update(cfg.get("radar", {}) or {})
    return d


def _radar_synth_sub(df, m):
    """
    Rows for synthetic mode ``m`` at synth_scale=100.

    The full one-time cost of standing up the deployed synthetic model --
    synthesizer fit + sampling(scale 100) + downstream training -- now arrives as the
    ``one_time_cost`` column from src/utils.join_stage_columns, so this no longer has
    to re-glob the profile JSONs and add the missing stages onto ``train_time`` by
    hand. That column is comparable across modes: the FHE one already includes its
    compile, and the standard one is just the classifier fit.
    """
    sel = df[(df["mode"] == m) & (df["synth_scale"] == 100)]
    # Defensive: under the current left-merge there are no "sampling" rows here,
    # but drop them if a future outer-merge dataframe ever includes them.
    return sel[sel["model"] != "sampling"]


def _radar_select_modes(df, rcfg):
    """
    Ordered (raw_key, sub_df) for the primary modes present in ``df``:
    Real -> synthesizers at synth_scale=100 (alphabetical) -> FHE at the chosen
    bit-width. Mirrors the canonical _sort_raw_keys ordering. Modes with no rows
    are skipped so the figure degrades gracefully on a partial results set.

    Every subframe carries ``one_time_cost``, the full cost of standing up the
    deployed model (synthesizer fit + scale-100 sampling + downstream classifier fit
    for the synthetic modes, fit + compile for FHE, classifier fit for standard).
    """
    out = []
    real = df[df["mode"] == "standard"]
    if not real.empty:
        out.append(("standard", real))

    for m in sorted(rcfg["primary_synth"]):
        sub = _radar_synth_sub(df, m)
        if not sub.empty:
            out.append((m, sub))

    nb = rcfg["fhe_n_bits"]
    fhe = df[(df["mode"] == "fhe") & (df["n_bits"] == nb)]
    if not fhe.empty:
        out.append((f"fhe_{int(nb)}", fhe))

    return out


def _radar_aggregate(mode_subs):
    """
    For each mode, aggregate to one value per axis.

    Each (dataset, model) pair is one "cell"; within a cell, metric columns are
    reduced over bootstrap iterations and resource columns are constant. The mode
    value is the median over cells (equal weight per cell). Per-cell arrays are kept
    for the IQR spread band.

    Both reductions are MEDIANS, matching every other figure and the manuscript
    (see aggregate_metrics_csv in src/utils.py). This is what the radar used to
    break: it was the one figure aggregating with means, so its resource axes were
    normalised against CTGAN's contention-inflated fit time rather than its typical
    one.
    """
    cols = [c for c, _, _ in _RADAR_AXES]
    medians, cells = {}, {}
    for key, sub in mode_subs:
        cell_medians = sub.groupby(["dataset", "model"])[cols].median()
        cells[key] = {c: cell_medians[c].to_numpy(dtype=float) for c in cols}
        medians[key] = {c: float(cell_medians[c].median()) for c in cols}
    return medians, cells


def _radar_cell_quantile(cells, q):
    """
    {mode_key: {col: value}} at percentile ``q`` over the (dataset, model) cells.

    Shaped exactly like the ``medians`` dict from _radar_aggregate, so the same
    normalisation loop applies to either. Empty/all-NaN columns yield NaN, which the
    drawing code already tolerates.

    Note this is a PER-AXIS quantile: the polygon it produces is an envelope over the
    cells, not any single (dataset, model) combination.
    """
    out = {}
    for key, per_col in cells.items():
        vals = {}
        for c, arr in per_col.items():
            a = np.asarray(arr, dtype=float)
            a = a[np.isfinite(a)]
            vals[c] = float(np.percentile(a, q)) if a.size else np.nan
        out[key] = vals
    return out


def _radar_axis_transforms(mode_values, rcfg):
    """
    Build one normaliser per axis (col -> callable mapping a value/array to [0,1]).

    Resource axes: log10 then min-max across the shown modes, inverted (lower cost
    -> larger radius). Performance axes follow ``perf_norm``:
      - "absolute" (default): mapped through the fixed ``perf_band`` (e.g. 0.5->1.0),
        so radius reads as true metric magnitude and is stable regardless of which
        modes are shown.
      - "minmax": per-axis min-max across the shown modes (higher -> larger radius),
        which maximises the visible contrast between modes at the cost of absolute
        meaning (best shown mode always reaches the rim).
    The across-mode min/max come from the mode medians, so per-cell values (spread
    band) reuse the same scale and may clip at the ends, which is fine.
    """
    band_lo, band_hi = rcfg["perf_band"]
    perf_norm = str(rcfg.get("perf_norm", "absolute")).lower()

    def perf_absolute(v):
        v = np.asarray(v, dtype=float)
        return np.clip((v - band_lo) / (band_hi - band_lo), 0.0, 1.0)

    def _minmax_across_modes(col, invert, use_log):
        """A min-max normaliser over the shown modes' medians for one column."""
        vals = np.array([mode_values[k][col] for k in mode_values], dtype=float)
        vals = vals[np.isfinite(vals) & ((vals > 0) if use_log else True)]
        if vals.size < 2:
            return lambda v: np.full(np.shape(v), 0.5)
        ref = np.log10(vals) if use_log else vals
        lo, hi = float(ref.min()), float(ref.max())

        def f(v, lo=lo, hi=hi, invert=invert, use_log=use_log):
            v = np.asarray(v, dtype=float)
            if use_log:
                with np.errstate(divide="ignore", invalid="ignore"):
                    x = np.log10(np.where(v > 0, v, np.nan))
            else:
                x = v
            if hi <= lo:
                return np.full(np.shape(v), 0.5)
            norm = (hi - x) / (hi - lo) if invert else (x - lo) / (hi - lo)
            return np.clip(norm, 0.0, 1.0)

        return f

    transforms = {}
    for col, _short, group in _RADAR_AXES:
        if group == "perf":
            if perf_norm == "minmax":
                transforms[col] = _minmax_across_modes(col, invert=False, use_log=False)
            else:
                transforms[col] = perf_absolute
        else:
            transforms[col] = _minmax_across_modes(col, invert=True, use_log=True)
    return transforms


def _draw_radar_panel(ax, values, baseline, spread, rcfg, angles, values_band=None):
    """
    Draw one mode's radar into a polar axes.

    values      : normalised [0,1] per axis (len == len(angles)), or None to draw
                  the band alone
    baseline    : normalised Real reference per axis, or None (Real's own panel)
    spread      : (lo_list, hi_list) normalised IQR per axis, or None
    values_band : (lo_list, hi_list) normalised quantile band, or None

    The band is an explicit ring polygon (out along one edge, back along the other)
    rather than fill_between, which would depend on polar path interpolation.
    """
    poly_c = rcfg["poly_color"]
    base_c = rcfg["baseline_color"]
    grid_c = rcfg["grid_color"]

    ax.grid(False)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["polar"].set_visible(False)
    ax.set_facecolor("none")

    # concentric hairline gridlines
    circ = np.linspace(0, 2 * np.pi, 240)
    for r in (0.25, 0.5, 0.75, 1.0):
        ax.plot(circ, np.full_like(circ, r), color=grid_c, lw=0.6, zorder=1)

    # Group wedge washes + spokes coloured by group, spanning each group's actual
    # angular extent (padded by half a step on each side) so the wash follows the
    # group even though the axes are spaced evenly around the whole circle. Drawn as
    # explicit wedges (centre -> rim -> arc -> rim -> centre) for version-stable
    # rendering. Only for the median variant: under a shaded band these stack into mud,
    # so the envelope panels keep a plain grey grid instead.
    if values_band is None:
        perf_c, res_c = rcfg["perf_color"], rcfg["resource_color"]
        half_step = np.pi / len(angles)   # = (2*pi / n) / 2

        def _wash(a0, a1, color):
            t = np.linspace(a0, a1, 160)
            ax.fill(np.concatenate([[a0], t, [a1]]),
                    np.concatenate([[0.0], np.ones_like(t), [0.0]]),
                    color=color, alpha=0.06, linewidth=0, zorder=0)

        perf_ang = [a for a, (_c, _s, g) in zip(angles, _RADAR_AXES) if g == "perf"]
        res_ang = [a for a, (_c, _s, g) in zip(angles, _RADAR_AXES) if g == "resource"]
        if perf_ang:
            _wash(perf_ang[0] - half_step, perf_ang[-1] + half_step, perf_c)
        if res_ang:
            _wash(res_ang[0] - half_step, res_ang[-1] + half_step, res_c)

        for ang, (_col, _short, group) in zip(angles, _RADAR_AXES):
            spoke_c = perf_c if group == "perf" else res_c
            ax.plot([ang, ang], [0, 1], color=spoke_c, lw=0.7, alpha=0.45, zorder=1)
    else:
        for ang in angles:
            ax.plot([ang, ang], [0, 1], color=grid_c, lw=0.6, zorder=1)

    # axis short-codes, anchored outward from the rim with angle-based alignment so
    # a label never straddles the ring, crowds the panel title, or spills onto a
    # neighbour. The top label sits a little farther out to clear the title.
    for ang, (_col, short, _group) in zip(angles, _RADAR_AXES):
        cx, sy = np.cos(ang), np.sin(ang)
        ha = "left" if cx > 0.25 else "right" if cx < -0.25 else "center"
        va = "bottom" if sy > 0.25 else "top" if sy < -0.25 else "center"
        r = 1.20 if sy > 0.85 else 1.15
        ax.text(ang, r, short, ha=ha, va=va,
                fontsize=6, color="#52514e", zorder=6)

    theta = np.concatenate([angles, angles[:1]])
    band_alpha = float(rcfg.get("envelope_band_alpha", 0.12))

    # IQR spread whiskers (radial p25->p75 at each vertex). Suppressed in the
    # envelope variant, where the band already carries exactly this information.
    if spread is not None:
        lo, hi = spread
        for ang, l, h in zip(angles, lo, hi):
            if np.isfinite(l) and np.isfinite(h) and h > l:
                ax.plot([ang, ang], [l, h], color=poly_c, lw=1.0,
                        alpha=0.28, zorder=3, solid_capstyle="round")

    # Real baseline reference: the median, dashed, no fill, in the standard-mode colour
    if baseline is not None:
        b = np.concatenate([baseline, baseline[:1]])
        ax.plot(theta, b, color=base_c, lw=1.5, linestyle=(0, (4, 2)),
                zorder=3, solid_capstyle="round")

    # mode band: a ring between the two quantile edges — out along one edge and back
    # along the other, as one closed polygon. Which edge is outermost flips between
    # the two halves (the resource axes are inverted); the ring does not care.
    if values_band is not None:
        lo_c = np.concatenate([values_band[0], values_band[0][:1]])
        hi_c = np.concatenate([values_band[1], values_band[1][:1]])
        if np.all(np.isfinite(lo_c)) and np.all(np.isfinite(hi_c)):
            ax.fill(np.concatenate([theta, theta[::-1]]),
                    np.concatenate([hi_c, lo_c[::-1]]),
                    color=poly_c, alpha=band_alpha, linewidth=0, zorder=4)
        for edge in (lo_c, hi_c):
            ax.plot(theta, edge, color=poly_c, lw=0.9, alpha=0.85,
                    zorder=5, solid_capstyle="round")

    # mode polygon (neutral slate; fill only if every vertex is finite)
    if values is not None:
        v = np.concatenate([values, values[:1]])
        if np.all(np.isfinite(values)):
            ax.fill(theta, v, color=poly_c, alpha=0.14, linewidth=0, zorder=4)
        ax.plot(theta, v, color=poly_c, lw=2.0, zorder=5,
                solid_capstyle="round", solid_joinstyle="round")
        ax.plot(angles, values, "o", color=poly_c, markersize=3.5,
                markeredgecolor="white", markeredgewidth=1.0, zorder=6)


def plot_radar_overview_multipanel(
    df, save_dir=FIGURES_DIR, cfg=None,
    viz_cfg_path="config/visualization.yaml", show_spread=True,
):
    """
    IEEE full-width multipanel radar — one panel per mode, aggregated over all
    datasets x models, with a performance half and an inverted resource-cost half.

    ``radar.envelope`` picks how each mode is drawn:

    false (default)
        One polygon per mode: the median over (dataset x model) cells, with short
        radial IQR whiskers at the vertices.

    true
        A shaded band between the two ``radar.envelope_quantiles`` (p25-p75) over
        those same cells, with no centre line, exposing how much the cells disagree.
        Real stays the single dashed median either way, so there is one reference
        line to read every mode against.

        Two notes, both of which belong in the caption. The band is a PER-AXIS
        quantile, so neither edge is a real (dataset, model) combination. And radii
        are not comparable with the median version: both apply the same normalisers,
        but the median version fits their ranges to the mode medians while the
        envelope fits to the quantiles it draws, which overshoot on the resource
        axes enough to pin FHE at the centre and Real at the rim.

    Saved as: radar_overview_multipanel.{fmt}
    """
    if cfg is None:
        cfg = _load_viz_config(viz_cfg_path)

    rcfg = _radar_cfg(cfg)
    envelope = bool(rcfg["envelope"])
    fig_cfg = cfg["figures"]
    _apply_publication_style(cfg)

    cols = [c for c, _, _ in _RADAR_AXES]
    if any(c not in df.columns for c in cols) or "dataset" not in df.columns:
        return

    mode_subs = _radar_select_modes(df, rcfg)
    if len(mode_subs) < 2:
        return

    mode_medians, cells = _radar_aggregate(mode_subs)

    raw_q = None
    if envelope:
        raw_q = {name: _radar_cell_quantile(cells, float(q))
                 for name, q in zip(("lo", "hi"), rcfg["envelope_quantiles"])}

    # Both variants use the same normalisers (perf_norm for the top half, log minmax
    # inverted for the bottom); only the range they are fitted to differs. The median
    # figure fits to the mode medians, which the envelope's quantile edges overshoot
    # on the resource axes — enough to pin the cheapest and most expensive modes to
    # the rim and the centre. So fit to the values actually drawn:
    # _minmax_across_modes only iterates the dict it is handed, so passing the
    # quantile edges keyed per (mode, quantile) widens the range without touching
    # _radar_axis_transforms.
    scale_src = mode_medians
    if envelope:
        scale_src = {f"{k}@{name}": d[k] for name, d in raw_q.items() for k in d}
    transforms = _radar_axis_transforms(scale_src, rcfg)

    def _normalise(per_mode):
        """{mode: {col: raw}} -> {mode: [normalised value per axis, in cols order]}."""
        return {k: [float(transforms[c](per_mode[k][c])) for c in cols]
                for k in per_mode}

    norm_median = _normalise(mode_medians)

    # Envelope variant: both edges go through the very same per-axis transforms, so
    # they share one scale. The median variant instead keeps its vertex whiskers.
    norm_q = {n: _normalise(d) for n, d in raw_q.items()} if envelope else None


    norm_spread = {}
    for key in ([] if envelope else mode_medians):
        lo, hi = [], []
        for c in cols:
            arr = np.asarray(transforms[c](cells[key][c]), dtype=float)
            arr = arr[np.isfinite(arr)]
            if arr.size:
                lo.append(float(np.percentile(arr, 25)))
                hi.append(float(np.percentile(arr, 75)))
            else:
                lo.append(np.nan)
                hi.append(np.nan)
        norm_spread[key] = (lo, hi)

    raw_keys = [k for k, _ in mode_subs]
    label_map, _color_map, _group_map = _build_mode_display(cfg, raw_keys)
    # Real (standard) is the dashed reference on every panel, not its own panel, drawn
    # in the standard-mode colour (green) for continuity with the other figures. It is
    # always the median, in both variants — one clean reference line to read against.
    baseline_vec = norm_median.get("standard")
    rcfg["baseline_color"] = _mode_color(cfg, "standard")
    panel_keys = [k for k in raw_keys if k != "standard"]
    angles = np.deg2rad(_RADAR_ANGLES_DEG)

    nrows, ncols = 2, 3
    total_cells = nrows * ncols
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(_IEEE_FULL_WIDTH_IN, 5.0),
        subplot_kw=dict(polar=True),
        squeeze=False,
    )
    flat = axes.flatten()
    label_fs = 8

    n_panels = min(len(panel_keys), total_cells)
    for idx in range(n_panels):
        key = panel_keys[idx]
        ax = flat[idx]
        # The envelope variant is the band alone: no centre line, and the whiskers
        # would be redundant with the band anyway.
        spread = norm_spread.get(key) if show_spread else None
        _draw_radar_panel(ax, None if envelope else norm_median[key],
                          baseline_vec, spread, rcfg, angles,
                          values_band=(norm_q["lo"][key], norm_q["hi"][key])
                          if envelope else None)
        ax.set_title(label_map.get(key, key), fontsize=label_fs, pad=20)
        _add_panel_label(ax, idx, fontsize=label_fs, x=-0.05)

    for j in range(n_panels, total_cells):
        flat[j].set_visible(False)

    # legend: the Real (standard) dashed baseline, plus — in the envelope variant —
    # what the band spans. Everything else is explained in the manuscript caption.
    if baseline_vec is not None:
        from matplotlib.lines import Line2D
        real_label = label_map.get("standard", "Real")
        handles = [Line2D([0], [0], color=rcfg["baseline_color"], lw=1.5,
                          linestyle=(0, (4, 2)),
                          label=f"{real_label} (median)" if envelope else real_label)]
        if envelope:
            from matplotlib.patches import Patch
            from matplotlib.colors import to_rgba
            # RGBA face rather than a patch-wide alpha, so the swatch reproduces the
            # band exactly: fill at band_alpha, edge at the edge stroke's alpha.
            q_lo, q_hi = rcfg["envelope_quantiles"]
            handles.append(Patch(facecolor=to_rgba(rcfg["poly_color"],
                                                   float(rcfg["envelope_band_alpha"])),
                                 edgecolor=to_rgba(rcfg["poly_color"], 0.85),
                                 linewidth=0.9,
                                 label=f"p{q_lo:g}-p{q_hi:g} across datasets x models"))
        fig.legend(handles=handles, loc="lower center", ncol=len(handles),
                   bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=8)

    fig.subplots_adjust(left=0.06, right=0.94, top=0.88, bottom=0.09,
                        wspace=0.55, hspace=0.72)

    base_save_path = Path(save_dir) / "radar_overview_multipanel"
    _save_figure_both_formats(fig, base_save_path, bbox_inches="tight")
    plt.close(fig)


def _render_multipanel_figures(df_all, cfg):
    """
    Render the IEEE multipanel figures.

    FHE rows carry no synth_scale, so the two FHE panels are unaffected by scale
    filtering; the synth-scale panel needs every scale (100/150/300); and the violin
    panel applies its own canonical scale-100 filter internally. Passing the full
    df_all to all of them therefore keeps behaviour identical while avoiding a
    separate pre-filtered frame.

    The ROC-curve multipanels are also multipanel figures but draw from the raw
    per-sample scores in results/predictions rather than the bootstrap dataframe, so
    they load their own data instead of taking df_all.
    """
    # The two metric-specific multipanels follow the configured primary metric; the ROC
    # figures below plot ROC curves whatever the primary metric is.
    primary = cfg.get("primary_metric", "roc_auc")
    plot_fhe_training_breakdown_multipanel(df_all, cfg=cfg)
    plot_fhe_complexity_cost_multipanel(df_all, cfg=cfg)
    plot_synth_scale_lines_multipanel(df_all, metric=primary, cfg=cfg)
    plot_violinplot_multipanel(df_all, metric=primary, cfg=cfg)
    plot_radar_overview_multipanel(df_all, cfg=cfg)

    preds = load_predictions()
    if preds:
        plot_roc_primary_multipanel(preds, cfg=cfg)
        plot_roc_primary_top_model(preds, cfg=cfg)
        plot_roc_fhe_precision_multipanel(preds, cfg=cfg)
        plot_calibration_primary_multipanel(preds, cfg=cfg)


def generate_all_figures():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    cfg = _load_viz_config()
    metrics = cfg.get("metrics", [])

    df_all = load_simple_bootstrap()
    df_all = df_all.dropna(how="all")

    # For violin plots: keep only synth_scale=100 (ignore 150, 300 variants)
    df = df_all[df_all["synth_scale"].isna() | (df_all["synth_scale"] == 100)]

    available_cols = set(df_all.columns)

    datasets = df_all["dataset"].dropna().unique()
    models = df_all["model"].dropna().unique()

    for metric in metrics:
        if metric not in available_cols:
            continue
        for dataset in datasets:
            for model in models:
                plot_violinplot(dataset, model, metric, df=df, cfg=cfg)
                plot_synth_scale_lines(dataset, model, metric, df=df_all, cfg=cfg)

    plot_fhe_training_breakdown(df, cfg=cfg)
    plot_fhe_complexity_cost(df, cfg=cfg)
    _render_multipanel_figures(df_all, cfg)


def generate_multipanel_figures():
    """
    Regenerate only the IEEE multipanel figures.

    Skips the per-(dataset, model, metric) violin and synth-scale single-panel
    plots, so it is fast when iterating on multipanel layout/style alone.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    cfg = _load_viz_config()

    df_all = load_simple_bootstrap()
    df_all = df_all.dropna(how="all")

    _render_multipanel_figures(df_all, cfg)
