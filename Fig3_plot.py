"""
Fig 3 plotted from the Fig3 sheet of Data/Saved_values/Source_data.xlsx (written by Fig3_calc.py), saved as pdf.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection, PolyCollection, PathCollection
from matplotlib.colors import to_rgba
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import ScaledTranslation
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator
from functions import SourceDataReader, load_pdf_icon, fig_x, kde_vals, ZeroTickFormatter, draw_power_violin, _lighten


########## Figures ##########
plot_ramping       = False          # True | False  (Fig3a)
plot_load_channels = False          # True | False  (Fig3b)
plot_distribution  = False          # True | False  (Fig3c)
plot_spaghetti     = False          # True | False  (Fig3d)
plot_pca           = False          # True | False  (Fig3e, trajectory + legend)
plot_condbp        = False          # True | False  (Fig3f)
plot_spectrum      = False          # True | False  (Fig3g)
########## Data ###########
project_dir = os.path.dirname(os.path.abspath(__file__))                     # Memory/Code: functions.py and Icons/ live here
memory_dir  = os.path.dirname(project_dir)
source_file = os.path.join(memory_dir, 'Data', 'Saved_values', 'Source_data.xlsx')
fig_dir     = os.path.join(memory_dir, 'Final_figures', 'Fig3')
###########################
sheet_name  = 'Fig3'

# Arial everywhere, editable text in the pdf, high-res raster parts
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial'], 'font.weight': 'normal', 'axes.titleweight': 'normal',
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
                     'figure.dpi': 150, 'savefig.dpi': 600, 'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'ps.fonttype': 42})
reader = SourceDataReader(source_file)
os.makedirs(fig_dir, exist_ok=True)
ENCODING_S = 3.5

# Region names and colours, shared by the load-channel, spectrum and spaghetti plots
region_labels = {'dmPFC': 'dmPFC', 'ACC': 'ACC', 'Cingulate': 'ACC', 'dlPFC': 'dlPFC', 'SMA': 'preSMA'}   # source name -> name on the plot
default_color = '#8c8c8a'


def save(fig, name, **kw):
    path = os.path.join(fig_dir, name)
    fig.savefig(path, **kw)
    plt.close(fig)
    print(f"saved {path}")


######################################## Fig3a: single-trial ramps ########################################
if plot_ramping:
    fig_size    = (3.5, 2)
    fig_title   = 'Ramping working memory load'
    fs_title    = 13
    trace_color, trace_lw, trace_alpha = 'grey', 2.0, 1
    fit_color, fit_lw = 'tab:red', 3.0
    r_label     = r"Pearson's $r$"
    r_pos       = (0.98, 0.02)                                               # axes fraction
    fs_rlabel   = 11
    axis_pos    = (0.05, 0.65)                                               # corner of the L legend, axes fraction
    axis_len    = 0.12
    axis_color, axis_lw = 'black', 1
    axis_lab_x, axis_lab_y = 'Time', 'Theta'
    fs_axis     = 11

    pn = reader.panel(sheet_name, next(t for t in reader.panels(sheet_name) if t.startswith('Fig3a:')))
    t = pn['Time (s)']
    traces = [pn[k] for k in pn if k.startswith('Trial ')]

    fig, ax = plt.subplots(figsize=fig_size)
    for y in traces:
        ax.plot(t, y, color=trace_color, lw=trace_lw, alpha=trace_alpha, zorder=2)
    ax.plot(pn['Fit time (s)'], pn['Fit'], color=fit_color, lw=fit_lw, zorder=4)
    ax.text(*r_pos, r_label, transform=ax.transAxes, va='bottom', ha='right', fontsize=fs_rlabel, color=fit_color)
    ax.set_xlim(t[0], t[-1])
    ax.axis('off')
    ax.set_title(fig_title, fontsize=fs_title)

    # L-shaped axis legend, one arm per axis, equal arm length on the page
    box = ax.get_position()
    aspect = (box.width * fig.get_figwidth()) / (box.height * fig.get_figheight())
    x0, y0 = axis_pos
    len_y = axis_len * aspect
    ax.plot([x0, x0 + axis_len], [y0, y0], color=axis_color, lw=axis_lw, transform=ax.transAxes, clip_on=False)
    ax.plot([x0, x0], [y0, y0 + len_y], color=axis_color, lw=axis_lw, transform=ax.transAxes, clip_on=False)
    ax.text(x0 + axis_len / 2, y0 - 0.035, axis_lab_x, transform=ax.transAxes, fontsize=fs_axis, color=axis_color, ha='center', va='top')
    ax.text(x0 - 0.008, y0 + len_y / 2, axis_lab_y, transform=ax.transAxes, rotation=90, fontsize=fs_axis, color=axis_color, ha='center', va='bottom', rotation_mode='anchor', linespacing=1.1)
    fig.tight_layout()
    save(fig, 'Fig3a_ramping_trials.pdf', pad_inches=0.02)


######################################## Fig3b: load-encoding channels ########################################
if plot_load_channels:
    fig_title  = 'Load-encoding channels'
    xlabel     = '% of significant channels'
    fig_w      = 2.5                                                         # inches
    row_in     = 0.3                                                         # inches per bar
    bar_height = 0.5
    region_gap = 0.5
    xlim_step  = 5                                                           # x axis ends at the largest bar rounded up to this
    fs_title, fs_xlabel, fs_region, fs_ticks, fs_count = 10, 10, 10, 9, 9
    region_colors = {'Hippocampus': '#009B9E', 'Occipital': '#e6c069', 'Parietal': '#4BA46F', 'Angular': '#4BA46F',
                     'Post. temp.': 'tab:blue', 'Ant. temp.': 'tab:blue', 'Post. Insula': '#009B9E', 'Ant. Insula': '#009B9E',
                     'ACC': '#009B9E', 'dmPFC': 'tab:blue', 'dlPFC': '#4BA46F', 'SMA': '#e6c069'}

    pn = reader.panel(sheet_name, 'Fig3b: load channels (%) per region')
    regions, pct = list(pn['Region']), pn['% significant']
    n_sig, n_tot = pn['n significant'].astype(int), pn['n tested'].astype(int)
    y = np.arange(len(regions)) * (bar_height + region_gap)
    xmax = int(np.ceil(pct.max() / xlim_step)) * xlim_step

    fig, ax = plt.subplots(figsize=(fig_w, row_in * len(regions) + 0.9))
    ax.barh(y, pct, height=bar_height, color=[region_colors.get(r, default_color) for r in regions])
    ax.set_yticks(y, [region_labels.get(r, r) for r in regions], fontsize=fs_region)
    ax.set_xticks(np.arange(0, xmax + 1, xlim_step))
    ax.set_xlim(0, xmax)
    ax.set_ylim(y[-1] + bar_height / 2 + region_gap / 2, y[0] - bar_height / 2 - region_gap / 2)   # first row on top
    ax.tick_params(axis='x', labelsize=fs_ticks)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel(xlabel, fontsize=fs_xlabel)
    ax.spines[['left', 'right', 'top']].set_visible(False)
    ax.spines['bottom'].set_position(('outward', 8))

    # 'n / N': white inside the bar, black just outside it when the bar is too short to hold it
    fig.canvas.draw()
    x_zero = ax.transData.transform((0, 0))[0]
    digit_down = ScaledTranslation(0, -0.716 * fs_count / 2 / 72, fig.dpi_scale_trans)   # baseline half an Arial digit below the bar centre
    for yi, p, s, n in zip(y, pct, n_sig, n_tot):
        lab = ax.text(p - 0.02 * xmax, yi, f'{s} / {n}', va='baseline', ha='right', fontsize=fs_count, color='white', transform=ax.transData + digit_down)
        if lab.get_window_extent(fig.canvas.get_renderer()).x0 < x_zero + 4:
            lab.set(x=p + 0.03 * xmax, ha='left', color='black')

    # title centred over everything drawn (region names + bars), not just the axes
    fig.tight_layout()
    fig.canvas.draw()
    ink = ax.get_tightbbox(fig.canvas.get_renderer())
    ax.set_title(fig_title, fontsize=fs_title, x=ax.transAxes.inverted().transform((0.5 * (ink.x0 + ink.x1), 0))[0])
    save(fig, 'Fig3b_load_channels.pdf')


######################################## Fig3c: ramping electrode distribution ########################################
if plot_distribution:
    fig_size      = (5.5, 0.6)                                               # inches
    alpha_redblue = 0.75
    label_fs      = 8                                                        # 'Lateral' / 'Medial'
    left_lbl_xy   = (0.0, 1.05)                                              # axes fraction
    right_lbl_xy  = (1.0, 1.05)

    kde_bw        = 0.25                                                     # gaussian_kde bandwidth factor
    n_grid        = 300

    # electrode coordinates per category -> KDEs scaled by count, normalised so 'All' peaks at 1
    pn = reader.panel(sheet_name, next(t for t in reader.panels(sheet_name) if t.startswith('Fig3c:') and t.endswith('positions')))
    pos_col = next(iter(pn)).split(' ', 1)[1]                                 # e.g. '|x| (mm)'
    c_all, c_pos, c_neg = (np.asarray(pn[f'{k} {pos_col}'], float) for k in ('All', 'Positive', 'Negative'))
    x = np.linspace(c_all.min() - 5, c_all.max() + 3, n_grid)
    k_all, k_pos, k_neg = (kde_vals(c, x, bw=kde_bw) for c in (c_all, c_pos, c_neg))
    norm = k_all.max() if k_all.max() > 0 else 1.0
    k_all, k_pos, k_neg = k_all / norm, k_pos / norm, k_neg / norm
    med_all, med_pos, med_neg = np.median(c_all), np.median(c_pos), np.median(c_neg)
    keep = x <= 52                                                           # mm kept
    x, k_all, k_pos, k_neg = x[keep], k_all[keep], k_pos[keep], k_neg[keep]

    # position axis from the column title: |x| reads lateral -> medial (inverted), y and z read low -> high
    axis = pos_col.split()[0]
    invert_x = axis == '|x|'
    lo_lbl, hi_lbl = {'|x|': ('Medial', 'Lateral'), 'x': ('Left', 'Right'), 'y': ('Posterior', 'Anterior'), 'z': ('Inferior', 'Superior')}[axis]
    if invert_x:
        lo_lbl, hi_lbl = hi_lbl, lo_lbl
    fb_y = lambda lo_h, hi_h: (1.0 - hi_h, 1.0 - lo_h)                       # flat side up

    fig, ax = plt.subplots(figsize=fig_size)
    ax.fill_between(x, *fb_y(0.0, k_all), color='lightgrey', linewidth=0, zorder=1)
    # cumulative: red sits against the flat edge, blue stacks on it
    base_d, base_c, over_d, over_c = k_pos, 'firebrick', k_neg, 'tab:blue'
    ax.fill_between(x, *fb_y(0.0, base_d), color=base_c, alpha=alpha_redblue, linewidth=0, zorder=2)
    ax.fill_between(x, *fb_y(base_d, base_d + over_d), color=over_c, alpha=alpha_redblue, linewidth=0, zorder=3)

    # medians as white lines: each sign within its own coloured band, the overall one only on the exposed grey
    base_med, over_med = med_pos, med_neg
    over_lo = np.interp(over_med, x, base_d)
    grey_lo = min(np.interp(med_all, x, k_pos + k_neg), np.interp(med_all, x, k_all))
    for med, (lo, hi) in [(base_med, fb_y(0.0, np.interp(base_med, x, base_d))),
                          (over_med, fb_y(over_lo, over_lo + np.interp(over_med, x, over_d))),
                          (med_all, fb_y(grey_lo, np.interp(med_all, x, k_all)))]:
        ax.plot([med, med], [lo, hi], color='white', linestyle='-', linewidth=1.2, zorder=4)

    ax.text(*left_lbl_xy, lo_lbl, transform=ax.transAxes, fontsize=label_fs, ha='left', va='bottom')
    ax.text(*right_lbl_xy, hi_lbl, transform=ax.transAxes, fontsize=label_fs, ha='right', va='bottom')
    ax.set_xlim(*((x.max(), x.min()) if invert_x else (x.min(), x.max())))
    ax.set_ylim(0, 1.05)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[['top', 'right', 'left', 'bottom']].set_visible(False)
    save(fig, 'Fig3c_ramping_distribution.pdf')


######################################## Fig3d: spaghetti ########################################
if plot_spaghetti:
    pooled_title   = 'PFC'                                                   # panel title of a pooled block (no region in its name)
    panel_size     = (2.0, 1.9)                                              # inches per panel (w, h)
    jitter         = 0.06
    bridge_frac    = 0.08                                                    # bridge height above the data, fraction of the span
    comp_star_lift = 0.02                                                    # comparison stars lifted off the bridge, fraction of the span
    top_pad        = 0.05
    hspace, wspace = 0.35, 0.35
    comp_label_pad = 5                                                       # pt between the condition labels and 'Trial load'
    alpha_low, alpha_high = 0.5, 0.4                                         # violin fill
    dot_alpha_low, dot_alpha_high = 0.9, 0.9
    median_lw      = 1.5
    fs_region, fs_label, fs_ticks, fs_sig, fs_ns = 10, 10, 9, 12, 9
    region_colors  = {'dmPFC': 'tab:blue', 'ACC': '#009B9E', 'dlPFC': '#4BA46F', 'preSMA': '#e6c069', pooled_title: 'tab:blue'}
    band_ylabel    = {'theta': 'Theta power (z)', 'hfa': 'HFA (z)'}

    # one panel per Fig3d block: pooled ('Fig3d: theta power (z), trial load') or per region (', <region>' appended)
    titles = [t for t in reader.panels(sheet_name) if t.startswith('Fig3d:')]
    band = titles[0].split()[1]
    a, b, comp = 'Low', 'High', 'Trial load'
    panels = []
    for t in titles:
        pn = reader.panel(sheet_name, t)
        reg = t.split('trial load')[-1].lstrip(', ').strip()
        lab = region_labels.get(reg, reg) if reg else pooled_title
        panels.append((lab, {a: pn[a], b: pn[b]}, [pn[f'p {a} vs 0'][0], pn[f'p {b} vs 0'][0]], [pn[f'p {a} vs {b}'][0]]))
    panels.sort(key=lambda p: list(region_colors).index(p[0]) if p[0] in region_colors else len(region_colors))   # top to bottom in region_colors order

    vx = np.arange(2) * 0.7
    n_rows, n_cols = len(panels), 1                                          # one row per panel
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(panel_size[0] * n_cols, panel_size[1] * n_rows), squeeze=False)
    axes = axes.ravel()
    for k, ((lab, vals, p_vs0, p_pair), ax) in enumerate(zip(panels, axes)):
        col = region_colors.get(lab, default_color)
        allv = np.concatenate([vals[a], vals[b]])
        y_ref = (float(np.nanmin(allv)), float(np.nanmax(allv)))
        cond_cols = [_lighten(col), col]                                     # Low light, High dark
        draw_power_violin(ax, vals, col, conditions=(a, b), colors=cond_cols, median_lw=median_lw, center='mean',
                          x=vx, jitter=jitter, rng=np.random.default_rng(0), baseline_correct=False, zero_line=False, y_ref=y_ref,
                          sig_fontsize=fs_sig, ns_fontsize=fs_ns, bridge_frac=bridge_frac, p_vs_zero=p_vs0, p_pairs=p_pair)
        for body, al in zip([c for c in ax.collections if isinstance(c, PolyCollection)], [alpha_low, alpha_high]):   # violin bodies, Low then High
            body.set_alpha(al)
        for dots in [c for c in ax.collections if isinstance(c, PathCollection) and len(c.get_offsets())]:   # dots, matched to their violin by x
            j = int(np.argmin(np.abs(vx - np.mean(dots.get_offsets()[:, 0]))))
            dots.set_facecolor(to_rgba(cond_cols[j], [dot_alpha_low, dot_alpha_high][j]))
        for t in ax.texts:                                                   # only the comparison's stars sit at the bridge's midpoint
            if abs(t.get_position()[0] - float(np.mean(vx))) < 1e-9 and t.get_text() != 'ns':
                tx, ty = t.get_position()
                t.set_position((tx, ty + comp_star_lift * (y_ref[1] - y_ref[0])))
        ax.axhline(0, color='0.75', lw=0.8, zorder=0)
        ax.tick_params(axis='y', labelsize=fs_ticks)
        ax.yaxis.set_major_formatter(ZeroTickFormatter())
        ax.spines[['top', 'right', 'bottom']].set_visible(False)
        ax.set_title(lab, fontsize=fs_region)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + top_pad * (hi - lo))
        if k == len(panels) - 1:                                             # condition labels on the bottom row
            ax.set_xticks(vx, [a, b], fontsize=fs_ticks)
            ax.tick_params(axis='x', length=0)
        else:
            ax.tick_params(axis='x', bottom=False, labelbottom=False)
    fig.tight_layout()
    fig.subplots_adjust(hspace=hspace, wspace=wspace)

    # one 'Trial load' under the bottom row and one band label left of all panels
    fig.canvas.draw()
    rend, inv = fig.canvas.get_renderer(), fig.transFigure.inverted()
    bottom_axes = [axes[-1]]
    boxes = [ax.get_position() for ax in axes]
    bot = min(inv.transform((0, t.get_window_extent(rend).y0))[1] for ax in bottom_axes for t in ax.get_xticklabels() if t.get_text())
    fig.text(0.5 * (min(bx.x0 for bx in boxes) + max(bx.x1 for bx in boxes)), bot - comp_label_pad / 72 / fig.get_figheight(), comp, ha='center', va='top', fontsize=fs_label)
    left_axes = list(axes)
    lefts = [t.get_window_extent(rend).x0 for ax in left_axes for t in ax.get_yticklabels() if t.get_text()]
    fig.text(inv.transform((min(lefts), 0))[0] - 6 / 72 / fig.get_figwidth(), 0.5 * (min(bx.y0 for bx in boxes) + max(bx.y1 for bx in boxes)),
             band_ylabel.get(band, f'{band} (z)'), rotation=90, ha='center', va='center', fontsize=fs_label)
    save(fig, 'Fig3d_spaghetti.pdf')


######################################## Fig3e: PCA trajectory + legend ########################################
if plot_pca:
    fig_size    = (3, 3)
    plot_pcs    = ('PC1', 'PC2')                                             # x / y components
    n_rings     = 3                                                          # amplitude circles
    spoke_deg   = 45                                                         # angle between the phase lines
    cross_pos   = (0.02, 0.05)                                               # PC cross, axes fraction
    cross_len   = 0.13
    cross_fs    = 7
    line_w      = 2.5
    start_ms, onset_ms, arrow_ms = 8, 6, 12                                  # start square, encoding-end dot, end triangle
    arrow_from  = 3                                                          # bins the end heading is taken over
    cond_colors = {'Low': 'cornflowerblue', 'High': 'firebrick'}
    ring_color, phase_color, cross_color, marker_edge = '0.86', '0.86', 'k', 'white'

    pn = reader.panel(sheet_name, next(t for t in reader.panels(sheet_name) if t.startswith('Fig3e:')))
    cond_keys = [c for c in cond_colors if f'{c} {plot_pcs[0]}' in pn]
    traj = {c: np.column_stack([pn[f'{c} {a}'] for a in plot_pcs]) for c in cond_keys}
    onset_i = np.where(pn['Encoding end'] == 1)[0]
    lim = 1.05 * np.abs(np.vstack(list(traj.values()))).max(axis=0)          # +5% headroom, per dimension

    fig, ax = plt.subplots(figsize=fig_size)
    ax.set_box_aspect(1)                                                     # square frame, symmetric phase lines
    ax.set_xlim(-lim[0], lim[0])
    ax.set_ylim(-lim[1], lim[1])                                             # before drawing: the end heading is taken on the page
    for r in 0.5 * np.arange(1, n_rings + 1) / n_rings:
        ax.add_patch(plt.Circle((0.5, 0.5), r, transform=ax.transAxes, fill=False, ec=ring_color, lw=0.8, zorder=0, clip_on=False))
    for ang in np.deg2rad(np.arange(0, 360, spoke_deg)):
        ax.plot([0.5, 0.5 + 0.5 * np.cos(ang)], [0.5, 0.5 + 0.5 * np.sin(ang)], transform=ax.transAxes, color=phase_color, lw=0.8, zorder=0, clip_on=False)
    for c in cond_keys:
        s, col = traj[c], cond_colors[c]
        ax.plot(*s.T, color=col, lw=line_w, solid_capstyle='round', solid_joinstyle='round', zorder=2)
        ax.plot(*s[0], 's', ms=start_ms, color=col, mec=marker_edge, mew=1, zorder=4)
        for j in onset_i:
            ax.plot(*s[j], 'o', ms=onset_ms, color=col, mec=marker_edge, mew=0.5, zorder=4)
        p1, p0 = ax.transData.transform(s[-1]), ax.transData.transform(s[max(0, len(s) - 1 - arrow_from)])
        heading = np.degrees(np.arctan2(*(p1 - p0)[::-1]))
        ax.plot(*s[-1], marker=(3, 0, heading - 90), ms=arrow_ms, ls='none', color=col, mec=marker_edge, mew=1, zorder=4)
    x0, y0 = cross_pos
    ax.plot([x0, x0 + cross_len], [y0, y0], color=cross_color, lw=1, transform=ax.transAxes, clip_on=False)
    ax.plot([x0, x0], [y0, y0 + cross_len], color=cross_color, lw=1, transform=ax.transAxes, clip_on=False)
    ax.text(x0 + cross_len / 2, y0 - 0.012, plot_pcs[0], transform=ax.transAxes, fontsize=cross_fs, color=cross_color, ha='center', va='top')
    ax.text(x0 - 0.005, y0 + cross_len / 2 + 0.01, plot_pcs[1], transform=ax.transAxes, rotation=90, fontsize=cross_fs, color=cross_color, ha='center', va='bottom', rotation_mode='anchor')
    ax.set_axis_off()
    save(fig, 'Fig3e_pca_trajectory.pdf')

    # ---- legend: the two loads as lines, and below them the time line with start / encoding end / end ----
    alpha_range = (1.0, 1.0)                                                 # start -> end
    line_color, page_color = 'black', 'white'
    fontsize, cond_lw, cond_gap = 10, 2.5, 3.0
    line_y, line_lw, label_gap, block_gap = 0.15, 2, 0.4, 0.05
    leg_size = (2.6, 1.15)
    fade_rgb = lambda col, al: np.array(mcolors.to_rgb(page_color)) + (np.array(mcolors.to_rgb(col)) - np.array(mcolors.to_rgb(page_color))) * al

    fig, (ax_leg, ax_time) = plt.subplots(2, 1, figsize=leg_size, gridspec_kw={'height_ratios': [0.4, 1], 'hspace': block_gap})
    ax_leg.axis('off')
    ax_leg.legend(handles=[Line2D([0], [0], color=cond_colors[c], lw=cond_lw, label=f'{c} load') for c in reversed(cond_keys)],
                  loc='center', ncol=len(cond_keys), frameon=False, fontsize=fontsize, handlelength=1.0, handletextpad=0.5, columnspacing=cond_gap)
    ax_time.axis('off')
    n = 256
    xs = np.linspace(0, 1, n + 1)
    seg = np.stack([np.c_[xs[:-1], np.full(n, line_y)], np.c_[xs[1:], np.full(n, line_y)]], axis=1)
    ax_time.add_collection(LineCollection(seg, colors=[fade_rgb(line_color, al) for al in np.linspace(*alpha_range, n)], linewidths=line_lw, capstyle='projecting', zorder=2))
    mid = float(np.mean(alpha_range))
    for xm, marker, ms, al, label in ((0, 's', 8, alpha_range[0], 'Start'), (0.5, 'o', 8, mid, 'Encoding\nend'), (1, '>', 11, alpha_range[1], 'End')):
        ax_time.plot(xm, line_y, marker, ms=ms, color=fade_rgb(line_color, al), mew=0, zorder=3, clip_on=False, snap=False)
        ax_time.text(xm, line_y + label_gap, label, ha='center', va='center', fontsize=fontsize)
    ax_time.set_xlim(-0.08, 1.08)
    ax_time.set_ylim(0, 1)
    save(fig, 'Fig3e_pca_legend.pdf')


######################################## Fig3f: conditional band power ########################################
if plot_condbp:
    fig_title      = 'Frontal midline theta'
    ylabel         = 'Theta power (z)'
    y_pad_frac     = 0.05
    column_gap_in  = 0.1                                                     # gap between encoding and retrieval columns (inches)
    in_per_s       = 0.5                                                     # figure width per second of time axis (inches)
    fig_h          = 2.0
    title_offset   = 0.22                                                    # axes fraction of the row
    xlabel_offset  = 0.2                                                     # figure fraction
    fs_title, fs_phase, fs_ylabel, fs_xlabel, fs_ticks = 11, 10, 11, 11, 10
    cond_colors    = {'Low': 'cornflowerblue', 'High': 'firebrick'}
    diff_color     = 'k'
    task_icons     = {0.0: 'Icons/encoding1.pdf', ENCODING_S: 'Icons/encodingend.pdf'}
    retr_icons     = {0.0: 'Icons/retrieval4.pdf'}
    icon_height_in = 0.15
    icon_y         = 1.08                                                    # axes fraction
    x_spine_out    = 11                                                      # points below the data area
    sig_bar_low    = 8.0                                                     # points below the data area, lowest bar
    sig_bar_step   = 3.5                                                     # points between bars

    def sig_bar_transform(ax, k):
        return ax.get_xaxis_transform() + ScaledTranslation(0, -(sig_bar_low - k * sig_bar_step) / 72, fig.dpi_scale_trans)

    def load_phase(ph):
        pn = reader.panel(sheet_name, next(t for t in reader.panels(sheet_name) if t.startswith('Fig3f:') and f' {ph} ' in t))
        t = next(iter(pn.values()))
        conds = [k[:-len(' mean')] for k in pn if k.endswith(' mean')]
        return {'t': t, 'conds': conds, 'mean': {c: pn[f'{c} mean'] for c in conds}, 'sem': {c: pn[f'{c} SEM'] for c in conds},
                'sig': {c: pn[f'{c} significant'] > 0.5 for c in conds}, 'sigdiff': pn[f'{conds[0]} vs {conds[1]} significant'] > 0.5}
    enc, retr = load_phase('encoding'), load_phase('retrieval')
    cond_keys = enc['conds']
    columns = [(enc, (enc['t'][0], enc['t'][-1]), [0.0, ENCODING_S], [('Encoding', ENCODING_S / 2)]),   # windows as saved by Fig3_calc
               (retr, (retr['t'][0], retr['t'][-1]), [0.0], [])]

    widths = [xl[1] - xl[0] for _, xl, _, _ in columns]
    fig, axes = plt.subplots(1, len(columns), figsize=(1.5 + in_per_s * sum(widths), fig_h), sharey='row', squeeze=False, gridspec_kw={'width_ratios': widths})
    axes = axes[0]
    row_lo, row_hi = np.inf, -np.inf
    for ci, (ph, xlim, vlines, annots) in enumerate(columns):
        ax, ptime = axes[ci], ph['t']
        ax.axhline(0.0, color='grey', lw=0.8, zorder=0)
        for k, c in enumerate(cond_keys):
            mean, sem, color = ph['mean'][c], ph['sem'][c], cond_colors.get(c, 'grey')
            ax.plot(ptime, mean, color=color, lw=1.5)
            ax.fill_between(ptime, mean - sem, mean + sem, color=color, alpha=0.25, lw=0)
            row_lo, row_hi = min(row_lo, np.nanmin(mean - sem)), max(row_hi, np.nanmax(mean + sem))
            ax.plot(ptime, np.where(ph['sig'][c], 0.0, np.nan), color=color, lw=1.5, solid_capstyle='butt',
                    transform=sig_bar_transform(ax, k), clip_on=False, zorder=4)   # one staggered bar per condition, vs 0
        ax.plot(ptime, np.where(ph['sigdiff'], 0.0, np.nan), color=diff_color, lw=1.5, solid_capstyle='butt',
                transform=sig_bar_transform(ax, len(cond_keys)), clip_on=False, zorder=4)   # black bar where Low and High differ
        for xv in vlines:
            ax.axvline(xv, color='k', ls='--', lw=1)
        ax.set_xlim(*xlim)
        ax.set_xticks(np.arange(np.ceil(xlim[0]), np.floor(xlim[1]) + 1))
        ax.tick_params(labelsize=fs_ticks)
        for text, xc in annots:
            ax.text(xc, 1.04, text, transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=fs_phase)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines['bottom'].set_position(('outward', x_spine_out))
        if ci == 0:
            ax.set_ylabel(ylabel, fontsize=fs_ylabel)
            ax.yaxis.set_major_formatter(ZeroTickFormatter())
            ax.spines['left'].set_position(('outward', 8))
        else:
            ax.spines['left'].set_visible(False)
            ax.tick_params(left=False, labelleft=False)
    pad = y_pad_frac * (row_hi - row_lo)
    axes[0].set_ylim(row_lo - pad, row_hi + pad)

    fig.tight_layout()
    n = len(columns)                                                         # wspace is a fraction of the mean axes width -> from the gap in inches
    avail = (fig.subplotpars.right - fig.subplotpars.left) * fig.get_figwidth()
    gap_in = min(column_gap_in, 0.5 * avail / (n - 1))
    fig.subplots_adjust(wspace=gap_in * n / (avail - (n - 1) * gap_in))
    fig.canvas.draw()

    # 'Retrieval' spans from the encoding-offset line to the last-click line; 'Time (s)' and the title centred on the panels
    top_box = axes[0].get_position()
    fig.text(0.5 * (fig_x(fig, axes[0], ENCODING_S) + fig_x(fig, axes[-1], 0.0)), top_box.y1 + 0.04 * top_box.height, 'Retrieval', ha='center', va='bottom', fontsize=fs_phase)
    boxes = [ax.get_position() for ax in axes]
    fig.supxlabel('Time (s)', fontsize=fs_xlabel, x=0.5 * (boxes[0].x0 + boxes[-1].x1), y=min(b.y0 for b in boxes) - xlabel_offset, va='top')
    ink = fig.get_tightbbox(fig.canvas.get_renderer())
    fig.text(0.5 * (ink.x0 + ink.x1) / fig.get_figwidth(), top_box.y1 + title_offset * top_box.height, fig_title, ha='center', va='bottom', fontsize=fs_title)

    # task icons above the top edge, centred on the dashed event lines
    icon_src_px = 0
    for host, icons in zip(axes, [task_icons, retr_icons]):
        for xpos, path in icons.items():
            img = load_pdf_icon(os.path.join(project_dir, path))
            icon_src_px = max(icon_src_px, img.shape[0])
            host.add_artist(AnnotationBbox(OffsetImage(img, zoom=icon_height_in * 72 / img.shape[0], interpolation='antialiased'),
                                           (xpos, icon_y), xycoords=host.get_xaxis_transform(), box_alignment=(0.5, 0.5),
                                           frameon=False, annotation_clip=False, zorder=5))
    save(fig, 'Fig3f_conditional_bandpower.pdf', dpi=max(int(plt.rcParams['savefig.dpi']), int(np.ceil(icon_src_px / icon_height_in))))


######################################## Fig3g: encoding spectrum ########################################
if plot_spectrum:
    fig_title    = 'Encoding spectrum'
    xlabel, ylabel = 'Frequency (Hz)', 'Power (z)'
    fig_size     = (4.5, 2.1)
    freq_ticks   = [1, 10, 30, 60, 100, 200]                                 # equally spaced on the axis
    freq_smooth  = 0.05                                                      # rounding of the scale change at each tick, log10 Hz; 0 = straight
    y_axis_range = (-0.5, 0.5)                                               # range the y axis line covers; traces +- SEM always drawn in full
    y_ticks      = [-0.5, 0, 0.5]
    y_pad_frac   = 0.01
    yaxis_out    = 8                                                         # pt
    sig_top_pt   = 2                                                         # pt from the plot bottom to the top significance bar
    sig_dy_pt    = 3                                                         # pt between the bars
    xaxis_gap_pt = 4                                                         # pt from the lowest bar to the x axis
    sig_order    = ['dmPFC', 'preSMA', 'dlPFC', 'ACC']                       # top to bottom; regions left out go below
    line_w, sig_lw, alpha_sem = 1.75, 1.4, 0.3
    fs_title, fs_label, fs_ticks = 9, 9, 9
    region_colors = {'dmPFC': 'tab:blue', 'ACC': '#009B9E', 'dlPFC': '#4BA46F', 'preSMA': '#e6c069'}

    pn = reader.panel(sheet_name, next(t for t in reader.panels(sheet_name) if t.startswith('Fig3g:')))
    freqs = pn['Frequency (Hz)']
    regions = [k[:-len(' mean')] for k in pn if k.endswith(' mean')]
    label = {r: region_labels.get(r, r) for r in regions}

    # Hz -> equally spaced tick gaps, with the scale change at each tick rounded off so the traces bend instead of kinking
    tick_pos = np.arange(len(freq_ticks))
    u_ticks = np.log10(freq_ticks)
    u_grid = np.linspace(u_ticks[0], u_ticks[-1], 4001)
    gap = np.diff(tick_pos) / np.diff(u_ticks)
    scale = gap[np.clip(np.searchsorted(u_ticks, u_grid, 'right') - 1, 0, len(gap) - 1)]
    scale = gaussian_filter1d(scale, freq_smooth / (u_grid[1] - u_grid[0]), mode='nearest')
    pos = np.concatenate([[0.0], np.cumsum(0.5 * (scale[1:] + scale[:-1]) * np.diff(u_grid))])
    pos = pos * (tick_pos[-1] - tick_pos[0]) / pos[-1] + tick_pos[0]
    pos = PchipInterpolator(np.interp(u_ticks, u_grid, pos), tick_pos)(pos)
    x = np.interp(np.log10(np.clip(freqs, freq_ticks[0], freq_ticks[-1])), u_grid, pos)

    seq = [s for s in sig_order if s in label.values()] + [label[r] for r in regions if label[r] not in sig_order]
    sig_row = {lab: len(seq) - 1 - i for i, lab in enumerate(seq)}           # row 0 is the lowest

    fig, ax = plt.subplots(figsize=fig_size)
    ax.axhline(0.0, color='grey', lw=0.8, zorder=0)
    y_lo, y_hi = np.inf, -np.inf
    for r in regions:
        mean, sem, col = pn[f'{r} mean'], pn[f'{r} SEM'], region_colors.get(label[r], default_color)
        y_lo, y_hi = min(y_lo, np.nanmin(mean - sem)), max(y_hi, np.nanmax(mean + sem))
        ax.plot(x, mean, color=col, lw=line_w, label=label[r])
        ax.fill_between(x, mean - sem, mean + sem, color=col, alpha=alpha_sem, lw=0)
        drop = -(sig_top_pt + sig_dy_pt * (len(seq) - 1 - sig_row[label[r]])) / 72   # inches below the plot area
        ax.plot(x, np.where(pn[f'{r} significant'] > 0.5, 0.0, np.nan), color=col, lw=sig_lw, solid_capstyle='butt', clip_on=False, zorder=4,
                transform=ax.get_xaxis_transform() + ScaledTranslation(0, drop, fig.dpi_scale_trans))
    ax.set_xlim(tick_pos[0], tick_pos[-1])
    ax.set_xticks(tick_pos, freq_ticks)
    pad = y_pad_frac * (y_hi - y_lo)
    ax.set_ylim(min(y_lo, y_axis_range[0]) - pad, max(y_hi, y_axis_range[1]) + pad)
    ax.set_yticks(y_ticks)
    ax.spines['left'].set_bounds(*y_axis_range)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.tick_params(labelsize=fs_ticks)
    ax.set_xlabel(xlabel, fontsize=fs_label)
    ax.set_ylabel(ylabel, fontsize=fs_label)
    ax.set_title(fig_title, fontsize=fs_title)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines['left'].set_position(('outward', yaxis_out))
    ax.spines['bottom'].set_position(('outward', sig_top_pt + sig_dy_pt * (len(seq) - 1) + xaxis_gap_pt))   # just below the lowest bar
    fig.tight_layout()
    save(fig, 'Fig3g_spectrum.pdf')
