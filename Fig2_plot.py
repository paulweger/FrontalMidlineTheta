"""
Fig 2 plotted from the Fig2 / SFig1 sheets of Data/Saved_values/Source_data.xlsx (written by Fig2_calc.py), saved as pdf.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.ticker import ScalarFormatter, MultipleLocator, FuncFormatter
from matplotlib.transforms import ScaledTranslation
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator
from functions import SourceDataReader, load_pdf_icon, custom_redblue, ZeroTickFormatter, draw_power_violin, _lighten, _p_stars


########## Figures ##########
plot_behavior       = False         # True | False  (Fig2a-d)
plot_spectrogram    = False         # True | False  (Fig2f, spectrogram + band power)
plot_spaghetti      = False         # True | False  (Fig2g)
plot_paths          = False         # True | False  (SFig1: all reveal paths by load)
plot_hemi_spectrum  = True          # True | False  (SFig1: hippocampus spectrum, left vs right)
plot_hemi_spaghetti = True          # True | False  (SFig1: Fig2g per hemisphere)
########## Data ###########
project_dir = os.path.dirname(os.path.abspath(__file__))                     # Memory/Code: functions.py and Icons/ live here
memory_dir  = os.path.dirname(project_dir)
source_file = os.path.join(memory_dir, 'Data', 'Saved_values', 'Source_data.xlsx')
fig_dir     = os.path.join(memory_dir, 'Final_figures', 'Fig2')
sfig_dir    = os.path.join(memory_dir, 'Final_figures', 'SFig1')
###########################
sheet_name, sfig_sheet = 'Fig2', 'SFig1'
hemi_colors = {'Left': 'tab:orange', 'Right': 'tab:green'}                     # SFig1 spectrum lines and spaghetti

# Arial everywhere, editable text in the pdf, high-res raster parts
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial'], 'font.weight': 'normal', 'axes.titleweight': 'normal',
                     'figure.dpi': 150, 'savefig.dpi': 600, 'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'ps.fonttype': 42})
reader = SourceDataReader(source_file)
os.makedirs(fig_dir, exist_ok=True)
ENCODING_S = 3.5


def save(fig, name, folder=fig_dir, **kw):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    fig.savefig(path, **kw)
    plt.close(fig)
    print(f"saved {path}")


######################################## Fig2a-d: behaviour ########################################
if plot_behavior:
    pa = reader.panel(sheet_name, 'Fig2a: success rate (%)')
    pb = reader.panel(sheet_name, 'Fig2b: success rate (%) per load')
    pc = reader.panel(sheet_name, 'Fig2c: completion time (s) per load')
    pd_ = reader.panel(sheet_name, 'Fig2d: error likelihood (%) per recalled item')
    pct = pa['All'][np.isfinite(pa['All'])]
    time_panels = [([pc['Low'], pc['High']], pc['p (low vs high)'][0], 'Completion time (s)')]

    ratios = [0.8, 1.6, 1.05] + [1.05] * len(time_panels) + [2.5]
    fig = plt.figure(figsize=(2.0 * sum(ratios), 2.0))
    gs = fig.add_gridspec(1, len(ratios), width_ratios=ratios, wspace=0.6)
    ax1 = fig.add_subplot(gs[0])                                              # overall success rate
    ax_img = fig.add_subplot(gs[1])                                           # load illustration
    ax2 = fig.add_subplot(gs[2])                                              # success rate by load
    ax_time = [fig.add_subplot(gs[3 + i]) for i in range(len(time_panels))]   # completion time by load
    ax3 = fig.add_subplot(gs[-1])                                             # error likelihood per recalled item

    # ---- Fig2a: overall success box ----
    bp = ax1.boxplot(pct, positions=[0], widths=0.19, whis=(0, 100), showfliers=False, patch_artist=True,   # whiskers span min to max
                medianprops=dict(color='black', lw=1.5), boxprops=dict(facecolor='darkgrey', edgecolor='none'),
                whiskerprops=dict(color='darkgrey', lw=1.5), capprops=dict(color='darkgrey', lw=1.5))
    [a.set_clip_on(False) for arts in bp.values() for a in arts]          # caps at the axis edge drawn whole
    ax1.set_xlim(-0.35, 0.35)
    ax1.set_xticks([])
    ax1.set_ylabel('Success rate (%)', fontsize=11)

    # ---- load illustration: two 4x4 grids, revealed path in blue ----
    load_grids = {'Low': ['.##.', '..#.', '..#.', '###.'], 'High': ['..#.', '..##', '.###', '.#..']}
    grid_gap = 2.15                                                           # tiles between the two grids
    for g, (lab, rows_) in enumerate(load_grids.items()):
        x0 = g * (4 + grid_gap)
        for rr, row in enumerate(rows_):
            for cc, ch in enumerate(row):
                ax_img.add_patch(Rectangle((x0 + cc, 3 - rr), 1, 1, facecolor='tab:blue' if ch == '#' else 'darkgrey', edgecolor='black', lw=1.2, joinstyle='miter', clip_on=False))
        ax_img.annotate(lab, (x0 + 2, 0), xytext=(0, -3), textcoords='offset points', ha='center', va='top', fontsize=9, annotation_clip=False)
    ax_img.annotate('Load', (4 + grid_gap / 2, 0), xytext=(0, -16), textcoords='offset points', ha='center', va='top', fontsize=11, annotation_clip=False)
    img_w = 8 + grid_gap
    ax_img.set_xlim(0, img_w)
    ax_img.set_ylim(0, 4)
    ax_img.axis('off')

    # ---- Fig2b / Fig2c: participant boxes per load, Low light grey, High dark grey ----
    colors = ['lightgrey', 'darkgrey']
    box_x, box_w = [0, 0.55], 0.23

    def load_boxes(ax, by_load, ylabel):
        for i, (vals, col) in enumerate(zip(by_load, colors)):
            bp = ax.boxplot(vals[np.isfinite(vals)], positions=[box_x[i]], widths=box_w, whis=(0, 100), showfliers=False, patch_artist=True,
                       medianprops=dict(color='black', lw=1.5), boxprops=dict(facecolor=col, edgecolor='none'),
                       whiskerprops=dict(color=col, lw=1.5), capprops=dict(color=col, lw=1.5))
            [a.set_clip_on(False) for arts in bp.values() for a in arts]   # caps at the axis edge drawn whole
        ax.set_xlim(-0.3, 0.85)
        ax.set_xticks(box_x)
        ax.set_xticklabels(['Low', 'High'], fontsize=9)
        ax.tick_params(axis='x', length=0)
        ax.tick_params(axis='y', labelleft=True, labelsize=9)
        ax.set_xlabel('Load', fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.spines[['top', 'right', 'bottom']].set_visible(False)

    def bracket(ax, y, pvalue):                                               # y in axes fraction, same height in every panel
        tr = ax.get_xaxis_transform()
        ax.plot([box_x[0], box_x[0], box_x[1], box_x[1]], [y, y, y, y], c='k', lw=1, clip_on=False, transform=tr)
        ax.annotate(_p_stars(pvalue), (np.mean(box_x), y), xycoords=tr, xytext=(0, -5), textcoords='offset points', ha='center', va='bottom', fontsize=16, annotation_clip=False)
    y_bracket = 103 / 100                                                     # 103% on the 0-100 success axis

    load_boxes(ax2, [pb['Low'], pb['High']], 'Success rate (%)')
    bracket(ax2, y_bracket, pb['p (low vs high)'][0])
    for ax, (by_load, pval, ylabel) in zip(ax_time, time_panels):
        load_boxes(ax, by_load, ylabel)
        bracket(ax, y_bracket, pval)
        v = np.concatenate(by_load)
        ax.set_ylim(4, max(12, 1.02 * np.nanmax(v)))
        ax.set_yticks([4, 6, 8, 10, 12])

    ax1.set_ylim(0, 100)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.tick_params(axis='y', labelsize=9)
    ax2.set_ylim(0, 100)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax1.spines[['top', 'right', 'bottom']].set_visible(False)

    # ---- Fig2d: error likelihood per recalled item, all black, low / high grey ----
    x = pd_['Item']
    ax3.fill_between(x, pd_['All'] - pd_['All SE'], pd_['All'] + pd_['All SE'], color='black', alpha=0.12, zorder=1)
    ax3.plot(x, pd_['All'], color='black', lw=2, zorder=2)
    for lab, col in (('Low', 'lightgrey'), ('High', 'darkgrey')):
        ax3.fill_between(x, pd_[lab] - pd_[f'{lab} SE'], pd_[lab] + pd_[f'{lab} SE'], color=col, alpha=0.18, zorder=2)
        ax3.plot(x, pd_[lab], '-', color=col, lw=2.2, ms=6, zorder=3)
    ax3.set_xlabel('Recalled item', fontsize=11)
    ax3.set_ylabel('Error likelihood (%)', fontsize=11)
    ax3.set_xticks(x)
    ax3.set_xlim(1, 7)
    ax3.set_ylim(0, 10)
    ax3.set_yticks([0, 2, 4, 6, 8, 10])
    ax3.spines[['top', 'right']].set_visible(False)
    ax3.spines['left'].set_position(('outward', 8))
    ax3.spines['bottom'].set_position(('outward', 8))
    ax3.tick_params(labelsize=9)
    for i, (txt, col) in enumerate([('High', 'darkgrey'), ('All', 'black'), ('Low', 'lightgrey')]):
        ax3.text(0.98, 0.97 - i * 0.11, txt, transform=ax3.transAxes, ha='right', va='top', color=col, fontsize=9)

    # raise ax3's bottom so 'Recalled item' sits on the same baseline as 'Load'
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    dy = (ax2.xaxis.label.get_window_extent(r).y0 - ax3.xaxis.label.get_window_extent(r).y0) / fig.bbox.height
    p3 = ax3.get_position()
    ax3.set_position([p3.x0, p3.y0 + dy, p3.width, p3.height - dy])

    # load illustration centred between the overall box and the next panel's y label, on the full row height
    img_scale = 0.73                                                          # fraction of the panel height (grids + labels)
    x_left = fig.transFigure.inverted().transform(ax1.transData.transform((0.19 / 2, 0)))[0]
    x_right = fig.transFigure.inverted().transform((ax2.get_tightbbox(r).x0, 0))[0]
    rb = ax2.get_tightbbox(r)
    y_mid = fig.transFigure.inverted().transform((0, (rb.y0 + rb.y1) / 2))[1]
    to_figbox = lambda bb: bb.transformed(fig.transFigure.inverted())
    h_grid = 0.7 * img_scale * ax1.get_position().height
    w = h_grid * img_w / 4 * fig.get_figheight() / fig.get_figwidth()
    ax_img.set_position([0, 0, w, h_grid])
    ib = to_figbox(ax_img.get_tightbbox(r))
    ax_img.set_position([(x_left + x_right - ib.width) / 2 + (0 - ib.x0), y_mid - ib.height / 2 + (0 - ib.y0), w, h_grid])
    w = ib.width

    # equal spacing: each later panel's y label starts one image gap after the previous panel's last box
    gap = (x_right - x_left - w) / 2
    to_fig = lambda ax, x: fig.transFigure.inverted().transform(ax.transData.transform((x, 0)))[0]
    prev_right = to_fig(ax2, box_x[1] + box_w / 2)
    for ax in [*ax_time, ax3]:
        p = ax.get_position()
        dx = prev_right + gap - fig.transFigure.inverted().transform((ax.get_tightbbox(r).x0, 0))[0]
        ax.set_position([p.x0 + dx, p.y0, p.width, p.height])
        prev_right = to_fig(ax, box_x[1] + box_w / 2)

    save(fig, 'Fig2a-d_behavior.pdf')


######################################## Fig2f: spectrogram + band power ########################################
if plot_spectrogram:
    # ---- Layout ----
    fig_w, fig_h  = 5.5, 4.0                                                  # inches
    margins       = dict(left=0.14, right=0.86, bottom=0.13, top=0.90)       # figure fractions around the panels
    left_hratios  = [3.0, 1.5]                                               # spectrogram : band power height
    left_hspace   = 0.25
    phase_wspace  = 0.06
    xlabel_pad_in = 0.42                                                     # 'Time (s)' below the band power axes (inches)
    spec_title    = 'Hippocampal time-frequency distribution'                # '' = no title
    title_pad_in  = 0.10                                                     # gap between the icons and the title (inches)
    title_extra_in = 0.35                                                    # extra figure height for the title (inches), panels keep their size
    enc_xlim      = (-0.5, 6.0)
    retr_xlim     = (-1.5, 0.25)
    # ---- Font sizes ----
    label_fs, tick_fs, phase_fs, cbar_fs, cbar_label_fs = 11, 9, 9, 8, 9
    # ---- Spectrogram ----
    yscale_edges = [1, 10, 30, 60, 100, 200]                                 # equal vertical space per frequency band
    bg_alpha     = 0.4                                                       # non-significant background (1 = vivid)
    spec_cmap    = custom_redblue(0.2)
    cbar_x, cbar_len, cbar_aspect = 1.06, 0.3, 10                            # colorbar left edge (panel widths), length (panel height), length / thickness
    task_icons   = {0.0: 'Icons/encoding1.pdf', ENCODING_S: 'Icons/encodingend.pdf'}
    retr_icons   = {0.0: 'Icons/retrieval4.pdf'}
    icon_h_in    = 0.14                                                      # inches
    icon_y       = 1.05                                                      # axes fraction above the spectrogram
    phase_y      = 1.02
    event_line   = dict(color='black', linestyle='--', linewidth=1.0)
    # ---- Band power ----
    bp_ylabel    = 'Theta power (z)'
    bp_colors    = ['black', 'darkgrey']                                     # first line, second line
    sig_bar_y    = -0.05                                                     # axes fraction
    y_pad_frac   = 0.05
    spine_out    = 8                                                         # points

    col = lambda p, prefix: p[next(k for k in p if k.startswith(prefix))]
    t_names = ['Time from encoding onset (s)', 'Time from last click (s)']

    def spec_panel(phase, t_name):
        p = reader.panel(sheet_name, f'Fig2f: spectrogram {phase} (t-value)')
        t, f = p[t_name], p['Frequency (Hz)']
        nx = int(np.argmax(f != f[0]))                                       # rows run time fastest, frequency slowest
        return t[:nx], f[::nx], p['t-value'].reshape(-1, nx), p['Significant'].reshape(-1, nx) > 0.5

    specs = [spec_panel(ph, tn) for ph, tn in zip(('encoding', 'retrieval'), t_names)]
    bands = [reader.panel(sheet_name, f'Fig2f: band power {ph} (z)') for ph in ('encoding', 'retrieval')]
    xlims = [enc_xlim, retr_xlim]
    vlines = [[0.0, ENCODING_S], [0.0]]

    extra_h = title_extra_in if spec_title else 0.0
    fig_H   = fig_h + extra_h                                                 # panels keep their inches, the title gets the extra height on top
    margins = dict(margins, bottom=margins['bottom'] * fig_h / fig_H, top=margins['top'] * fig_h / fig_H)
    fig = plt.figure(figsize=(fig_w, fig_H))
    lgs = fig.add_gridspec(2, 2, width_ratios=[hi - lo for lo, hi in xlims], height_ratios=left_hratios,
                           hspace=left_hspace, wspace=phase_wspace, **margins)
    ax_th = [fig.add_subplot(lgs[1, c]) for c in range(2)]
    ax_spec = [fig.add_subplot(lgs[0, c], sharex=ax_th[c]) for c in range(2)]

    # ---- spectrogram: t on a two-sided log colour scale, significant bins vivid and outlined ----
    cmax = max(np.nanmax(np.abs(tm)) for _, _, tm, _ in specs)
    edges, pos = np.asarray(yscale_edges, float), np.linspace(0, 1, len(yscale_edges))
    for c, (ax, (t, f, tm, sig)) in enumerate(zip(ax_spec, specs)):
        data = 0.5 + 0.5 * np.sign(tm) * np.clip(np.log1p(np.abs(tm)) / np.log1p(cmax), 0, 1)
        ax.pcolormesh(t, f, data, shading='auto', cmap=spec_cmap, alpha=bg_alpha, vmin=0, vmax=1).set_rasterized(True)
        if sig.any():
            ax.contour(t, f, sig.astype(float), levels=[0.5], colors='k', linewidths=1)
        over = ax.pcolormesh(t, f, np.ma.masked_where(~sig, data), shading='auto', cmap=spec_cmap, vmin=0, vmax=1)
        over.set_rasterized(True)
        for xv in vlines[c]:
            ax.axvline(xv, **event_line)
        ax.set_yscale('function', functions=(lambda y: np.interp(y, edges, pos), lambda x: np.interp(x, pos, edges)))
        ax.set_yticks(edges)
        ax.set_ylim(edges[0], edges[-1])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(labelsize=tick_fs, labelbottom=False, left=(c == 0), labelleft=(c == 0))
        if c == 0:
            ax.set_ylabel('Frequency (Hz)', fontsize=label_fs)
    ax_spec[0].text(0.5 * ENCODING_S, phase_y, 'Encoding', transform=ax_spec[0].get_xaxis_transform(), ha='center', va='bottom', fontsize=phase_fs)

    # colorbar right of the retrieval spectrogram, min / max written above and below
    cax = ax_spec[1].inset_axes([cbar_x, 0.5 - cbar_len / 2, 0.5, cbar_len])
    cb = fig.colorbar(over, cax=cax)
    cb.outline.set_visible(False)
    cax.set_box_aspect(cbar_aspect)
    cax.set_anchor('W')
    cax.set_yticks([])
    cax.text(0.5, 1.05, f'{cmax:.0f}', transform=cax.transAxes, ha='center', va='bottom', fontsize=cbar_fs)
    cax.text(0.5, -0.05, f'{-cmax:.0f}', transform=cax.transAxes, ha='center', va='top', fontsize=cbar_fs)
    cax.set_ylabel('t-value', fontsize=cbar_label_fs, rotation=270, labelpad=5, va='bottom')

    # ---- band power: mean +- SEM per line; one line -> its significance vs 0, two lines -> line vs line ----
    lo_all, hi_all = np.inf, -np.inf
    for c, (ax, p) in enumerate(zip(ax_th, bands)):
        t = p[t_names[c]]
        labs = [k[:-len(' mean')] for k in p if k.endswith(' mean')]
        in_win = (t >= xlims[c][0]) & (t <= xlims[c][1])
        ax.axhline(0.0, color='grey', lw=0.8, zorder=0)
        for lab, color in zip(labs, bp_colors):
            mean, sem = p[f'{lab} mean'], p[f'{lab} SEM']
            ax.plot(t, mean, color=color, lw=1.5)
            ax.fill_between(t, mean - sem, mean + sem, color=color, alpha=0.25, lw=0)
            lo_all, hi_all = min(lo_all, np.nanmin((mean - sem)[in_win])), max(hi_all, np.nanmax((mean + sem)[in_win]))
        sig = (p[f'{labs[0]} vs {labs[1]} significant'] if len(labs) == 2 else p[f'{labs[0]} significant']) > 0.5
        ax.plot(t, np.where(sig & in_win, sig_bar_y, np.nan), color=bp_colors[0], lw=1.5, solid_capstyle='butt',
                transform=ax.get_xaxis_transform(), clip_on=False, zorder=4)
        for xv in vlines[c]:
            ax.axvline(xv, **event_line)
        ax.set_xlim(*xlims[c])
        ax.set_xticks(np.arange(np.ceil(xlims[c][0]), np.floor(xlims[c][1]) + 1))
        ax.tick_params(labelsize=tick_fs)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_position(('outward', spine_out))
        if c == 0:
            ax.set_ylabel(bp_ylabel, fontsize=label_fs)
            ax.yaxis.set_major_formatter(ZeroTickFormatter())
            ax.spines['left'].set_position(('outward', spine_out))
        else:
            ax.spines['left'].set_visible(False)
            ax.tick_params(left=False, labelleft=False)
    pad = y_pad_frac * (hi_all - lo_all)
    for ax in ax_th:
        ax.set_ylim(lo_all - pad, hi_all + pad)
    fig.align_ylabels([ax_spec[0], ax_th[0]])

    # 'Retrieval' centred between encoding offset and the last click; 'Time (s)' under the band power panels
    to_fig = lambda ax, x: fig.transFigure.inverted().transform(ax.transData.transform((x, 0)))[0]
    bb = ax_spec[0].get_position()
    fig.text(0.5 * (to_fig(ax_spec[0], ENCODING_S) + to_fig(ax_spec[1], 0.0)), bb.y1 + (phase_y - 1) * bb.height,
             'Retrieval', ha='center', va='bottom', fontsize=phase_fs)
    b0, b1 = ax_th[0].get_position(), ax_th[1].get_position()
    fig.text(0.5 * (b0.x0 + b1.x1), b0.y0 - xlabel_pad_in / fig_H, 'Time (s)', ha='center', va='top', fontsize=label_fs)

    # task screenshots above the spectrogram, each in its own panel's time axis
    icon_src_px = 0
    for host, icons in zip(ax_spec, (task_icons, retr_icons)):
        for xpos, path in icons.items():
            img = load_pdf_icon(os.path.join(project_dir, path))
            icon_src_px = max(icon_src_px, img.shape[0])
            host.add_artist(AnnotationBbox(OffsetImage(img, zoom=icon_h_in * 72 / img.shape[0], interpolation='antialiased'),
                                           (xpos, icon_y), xycoords=host.get_xaxis_transform(), box_alignment=(0.5, 0.5),
                                           frameon=False, annotation_clip=False, zorder=5))

    if spec_title:                                                            # centred over both spectrograms, above the icons
        s0, s1 = ax_spec[0].get_position(), ax_spec[1].get_position()
        y_title = s0.y1 + (icon_y - 1) * s0.height + (icon_h_in / 2 + title_pad_in) / fig_H
        fig.text(0.5 * (s0.x0 + s1.x1), y_title, spec_title, ha='center', va='bottom', fontsize=label_fs)

    save(fig, 'Fig2f_spectrogram_bandpower.pdf', dpi=max(int(plt.rcParams['savefig.dpi']), int(np.ceil(icon_src_px / icon_h_in))))


######################################## Fig2g: spaghetti (SFig1: per hemisphere) ########################################
if plot_spaghetti or plot_hemi_spaghetti:
    sel_bands      = ['hfa', 'theta']                                        # rows, top to bottom
    comparisons    = [('Recalled', 'Forgotten', 'Trial success'), ('Low', 'High', 'Trial load')]   # columns
    band_colors    = {'theta': 'firebrick', 'hfa': 'tab:blue'}
    band_ylabel    = {'theta': 'Theta power (z)', 'hfa': 'HFA (z)'}
    jitter         = 0.06
    sig_fontsize   = 14
    ns_fontsize    = 10
    bridge_frac    = 0.08                                                    # bridge height above the data (fraction of span)
    label_fontsize = 11
    tick_fontsize  = 10
    top_pad        = 0.05                                                    # headroom so the bridge stars are not clipped
    title_fontsize = 11
    title_pad      = 10                                                      # points
    comp_label_pad = 5                                                       # points
    hemi_group_pad = 6                                                       # points, hemisphere label above its two columns

    class OneDecimalFormatter(ScalarFormatter):
        def __call__(self, x, pos=None):
            return '0' if abs(x) < 1e-12 else f'{x:.1f}'

    def draw_spaghetti(panel_of, columns, ylim, name, folder, groups=(), bands=sel_bands, row_h=2.15, col_colors=None):
        annot_scale = 2.15 / row_h                                          # star / bridge offsets stay at the Fig2g distance on the page
        """Rows = bands, columns = (a, b, comparison, key) with panel_of(band, comparison, key) -> panel; groups = (label, first column, last column) written above."""
        pairs, p_vs0, p_pair = {}, {}, {}
        for band in bands:
            for a, b, comp, key in columns:
                p = panel_of(band, comp, key)
                pairs[(band, key)] = {a: p[a], b: p[b]}
                p_vs0[(band, key)] = [p[f'p {a} vs 0'][0], p[f'p {b} vs 0'][0]]
                p_pair[(band, key)] = [p[f'p {a} vs {b}'][0]]

        vx = np.arange(2) * 0.7
        n_rows, n_cols = len(bands), len(columns)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.2 * n_cols, row_h * n_rows), squeeze=False)
        suptitle = fig.suptitle('', fontsize=title_fontsize)
        for i, band in enumerate(bands):
            row_vals = np.concatenate([np.concatenate([pairs[(band, key)][a], pairs[(band, key)][b]]) for a, b, _, key in columns])
            y_lo, y_hi = ylim[band]
            row_vals = np.clip(row_vals, -np.inf if y_lo is None else y_lo, np.inf if y_hi is None else y_hi)
            y_ref = (float(np.nanmin(row_vals)), float(np.nanmax(row_vals)))
            for j, (a, b, comp, key) in enumerate(columns):
                ax = axes[i][j]
                col = col_colors[j] if col_colors else band_colors[band]
                draw_power_violin(ax, pairs[(band, key)], col, conditions=(a, b),
                                  colors=[col, _lighten(col)],
                                  x=vx, jitter=jitter, rng=np.random.default_rng(0),
                                  baseline_correct=False, zero_line=False, y_ref=y_ref,
                                  sig_fontsize=sig_fontsize, ns_fontsize=ns_fontsize, bridge_frac=bridge_frac, annot_scale=annot_scale,
                                  p_vs_zero=p_vs0[(band, key)], p_pairs=p_pair[(band, key)],
                                  center='mean', y_cap=ylim[band], median_lw=1.6)
                ax.axhline(0, color='0.75', lw=0.8, zorder=0)
                ax.tick_params(axis='y', labelsize=tick_fontsize)
                ax.yaxis.set_major_formatter(OneDecimalFormatter())
                for s in ('top', 'right', 'bottom'):
                    ax.spines[s].set_visible(False)
                if j == 0:
                    ax.set_ylabel(band_ylabel[band], fontsize=label_fontsize)
                else:
                    ax.tick_params(axis='y', labelleft=False)
                if i == n_rows - 1:
                    ax.set_xticks(vx)
                    ax.set_xticklabels([a, b], fontsize=tick_fontsize)
                    ax.tick_params(axis='x', length=0)
                    ax.set_xlabel(comp, fontsize=label_fontsize, labelpad=comp_label_pad)
                else:
                    ax.tick_params(axis='x', bottom=False, labelbottom=False)
            for ax in axes[i]:
                lo, hi = ax.get_ylim()
                ax.set_ylim(lo, hi + top_pad * annot_scale * (hi - lo))
                ax.yaxis.set_major_locator(MultipleLocator(0.2))
        fig.tight_layout()
        fig.subplots_adjust(hspace=0.15, wspace=0.15)

        # title centred on the panels, title_pad points above the top row
        top_boxes = [axes[0][j].get_position() for j in range(n_cols)]
        suptitle.set_position((0.5 * (top_boxes[0].x0 + top_boxes[-1].x1), max(bx.y1 for bx in top_boxes) + title_pad / 72 / fig.get_figheight()))
        suptitle.set_va('bottom')

        # hemisphere (or other group) labels above their columns
        for label, c0, c1 in groups:
            b0, b1 = axes[0][c0].get_position(), axes[0][c1].get_position()
            fig.text(0.5 * (b0.x0 + b1.x1), b0.y1 + hemi_group_pad / 72 / fig.get_figheight(), label, ha='center', va='bottom', fontsize=title_fontsize)
        save(fig, name, folder=folder)

    if plot_spaghetti:
        draw_spaghetti(lambda band, comp, key: reader.panel(sheet_name, f'Fig2g: {band} power (z), {comp.lower()}'),
                       [(a, b, comp, a) for a, b, comp in comparisons], {'hfa': (None, 0.45), 'theta': (-0.45, None)}, 'Fig2g_spaghetti.pdf', fig_dir)
    if plot_hemi_spaghetti:
        hemi_bands = ['theta']                                               # rows, top to bottom
        hemi_title = lambda band, comp, hemi: f'SFig1 hippocampus spaghetti: {band} power (z), {comp.lower()}, {hemi}'
        missing = [hemi_title(band, comp, h) for band in hemi_bands for _, _, comp in comparisons for h in ('left', 'right') if hemi_title(band, comp, h) not in reader.panels(sfig_sheet)]
        if missing:
            print(f"SFig1 hippocampus spaghetti: no '{missing[0]}' panel - rerun Fig2_calc with calc_hemi_spaghetti = True")
        else:
            # n = electrodes drawn per side (largest over its panels; a panel keeps electrodes with both conditions)
            n_el = {h: max(len(reader.panel(sfig_sheet, hemi_title(band, comp, h))[a]) for band in hemi_bands for a, _, comp in comparisons) for h in ('left', 'right')}
            draw_spaghetti(lambda band, comp, hemi: reader.panel(sfig_sheet, hemi_title(band, comp, hemi[0])),
                           [(a, b, comp, (h, a)) for h in ('left', 'right') for a, b, comp in comparisons], {'hfa': (None, 0.4), 'theta': (None, None)},
                           'SFig1_hippocampus_spaghetti.pdf', sfig_dir,
                           groups=[(f'{h.capitalize()} hippocampus (n = {n_el[h]})', k * len(comparisons), (k + 1) * len(comparisons) - 1) for k, h in enumerate(('left', 'right'))],
                           bands=hemi_bands, row_h=2.8,
                           col_colors=[hemi_colors[h.capitalize()] for h in ('left', 'right') for _ in comparisons])


######################################## SFig1: hippocampus spectrum, left vs right ########################################
if plot_hemi_spectrum:
    fig_title    = 'Hippocampus encoding spectrum'                           # '' = no title
    xlabel, ylabel = 'Frequency (Hz)', 'Power (z)'
    fig_size     = (4.4, 2.4)                                                # inches; width = half the hippocampus spaghetti (4 x 2.2), height a bit under its 2.8 row
    freq_ticks   = [1, 10, 30, 60, 100, 200]                                 # equally spaced on the axis
    freq_smooth  = 0.05                                                      # rounding of the scale change at each tick, log10 Hz; 0 = straight
    y_pad_frac   = 0.05
    yaxis_out    = 8                                                         # pt
    sig_top_pt   = 2                                                         # pt from the plot bottom to the top significance bar
    sig_dy_pt    = 3                                                         # pt between the bars
    xaxis_gap_pt = 4                                                         # pt from the lowest bar to the x axis
    line_w, sig_lw, alpha_sem = 1.75, 1.4, 0.3
    fs_title, fs_label, fs_ticks, fs_legend = 11, 11, 10, 10                # as the spaghetti: title / label 11, ticks 10

    t_ = next((t for t in reader.panels(sfig_sheet) if t.startswith('SFig1 hippocampus spectrum:')), None)
    if t_ is None:
        print("SFig1 hippocampus spectrum: no 'SFig1 hippocampus spectrum:' panel - rerun Fig2_calc with calc_hemi_spectrum = True")
    else:
        pn = reader.panel(sfig_sheet, t_)
        freqs = pn['Frequency (Hz)']
        sides = [s for s in ('Left', 'Right') if f'{s} mean' in pn]
        n_key = {s: next((k for k in pn if k.startswith(f'{s} n ') and k != f'{s} n participants'), None) for s in sides}

        # Hz -> equally spaced tick gaps, with the scale change at each tick rounded off so the traces bend instead of kinking (as Fig3g)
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

        # significance bars below the plot, top to bottom: each side vs 0
        bars = [(f'{s} significant', hemi_colors[s]) for s in sides if f'{s} significant' in pn]

        fig, ax = plt.subplots(figsize=fig_size)
        ax.axhline(0.0, color='grey', lw=0.8, zorder=0)
        y_lo, y_hi = np.inf, -np.inf
        for s in sides:
            mean, sem, col = pn[f'{s} mean'], pn[f'{s} SEM'], hemi_colors[s]
            y_lo, y_hi = min(y_lo, np.nanmin(mean - sem)), max(y_hi, np.nanmax(mean + sem))
            lab = f'{s} (n = {int(pn[n_key[s]][0])})' if n_key[s] else s
            ax.plot(x, mean, color=col, lw=line_w, label=lab)
            ax.fill_between(x, mean - sem, mean + sem, color=col, alpha=alpha_sem, lw=0)
        for i, (k, col) in enumerate(bars):
            drop = -(sig_top_pt + sig_dy_pt * i) / 72                         # inches below the plot area
            ax.plot(x, np.where(pn[k] > 0.5, 0.0, np.nan), color=col, lw=sig_lw, solid_capstyle='butt', clip_on=False, zorder=4,
                    transform=ax.get_xaxis_transform() + ScaledTranslation(0, drop, fig.dpi_scale_trans))
        ax.set_xlim(tick_pos[0], tick_pos[-1])
        ax.set_xticks(tick_pos, freq_ticks)
        pad = y_pad_frac * (y_hi - y_lo)
        ax.set_ylim(y_lo - pad, y_hi + pad)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        ax.tick_params(labelsize=fs_ticks)
        ax.set_xlabel(xlabel, fontsize=fs_label)
        ax.set_ylabel(ylabel, fontsize=fs_label)
        ax.set_title(fig_title, fontsize=fs_title)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines['left'].set_position(('outward', yaxis_out))
        ax.spines['bottom'].set_position(('outward', sig_top_pt + sig_dy_pt * (len(bars) - 1) + xaxis_gap_pt))   # just below the lowest bar
        ax.legend(frameon=False, fontsize=fs_legend, loc='upper right', handlelength=1.2)
        fig.tight_layout()
        print(f"SFig1 hippocampus spectrum: '{t_}', bars top to bottom: {', '.join(k for k, _ in bars)}")
        save(fig, 'SFig1_hippocampus_spectrum.pdf', folder=sfig_dir)


######################################## SFig1: all reveal paths by load ########################################
if plot_paths:
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    try:
        t_ = next(t for t in reader.panels(sfig_sheet) if t.startswith('SFig1 paths:'))
    except (KeyError, StopIteration):
        t_ = None
        print("SFig1 paths: no 'SFig1 paths:' panel - rerun Fig2_calc with calc_paths = True")
    if t_:
        paths_rows, paths_tile_in, paths_fs_title = 3, 0.17, 10             # grids stacked per column, inches per tile
        s_ = reader.panel(sfig_sheet, t_)
        groups, titles = {}, {}
        for lab in ('Low', 'High'):
            groups[lab] = [({tuple(map(int, rc.split(','))) for rc in str(p).split(';')}, rate, int(n), int(npp))
                           for p, rate, n, npp in zip(s_[f'{lab} path (row,col tiles)'], s_[f'{lab} correct (%)'], s_[f'{lab} trials'], s_[f'{lab} participants'])]
            titles[lab] = f"{lab} load: {float(s_[f'{lab} load correct (%)'][0]):.1f}% correct"
        n_cols = {lab: int(np.ceil(len(g) / paths_rows)) for lab, g in groups.items()}

        # both panels on one tile scale, tops aligned
        step_x, step_y = 5.6, 5.6                                              # grid pitch in tiles
        y_lo, y_hi = -(paths_rows - 1) * step_y - 0.1, 4.1
        grid_w = {lab: n_cols[lab] * step_x - (step_x - 4) + 0.2 for lab in groups}
        text_w = lambda s: max(TextPath((0, 0), line, size=paths_fs_title, prop=FontProperties(family='Arial')).get_extents().width for line in s.split('\n')) / 72 / paths_tile_in + 1
        data_w = {lab: max(grid_w[lab], text_w(titles[lab])) for lab in groups}   # widened to fit the title; grids centred
        panel_gap, margin = 1.2, 0.3                                            # inches
        fig_w = paths_tile_in * sum(data_w.values()) + panel_gap + 2 * margin
        fig_h = paths_tile_in * (y_hi - y_lo) + 2 * margin
        fig = plt.figure(figsize=(fig_w, fig_h))
        x_in = margin
        for lab, g in groups.items():
            ax = fig.add_axes([x_in / fig_w, margin / fig_h, paths_tile_in * data_w[lab] / fig_w, paths_tile_in * (y_hi - y_lo) / fig_h])
            x_in += paths_tile_in * data_w[lab] + panel_gap
            for i, (shape, rate, n, n_pp) in enumerate(g):
                x0, y0 = (i % n_cols[lab]) * step_x, -(i // n_cols[lab]) * step_y
                for r in range(4):
                    for c in range(4):
                        ax.add_patch(Rectangle((x0 + c, y0 + 3 - r), 1, 1, facecolor='tab:blue' if (r, c) in shape else 'darkgrey', edgecolor='black', lw=0.8, joinstyle='miter'))
            ax.set_title(titles[lab], fontsize=paths_fs_title, pad=10)
            x_off = (data_w[lab] - grid_w[lab]) / 2
            ax.set_xlim(-0.1 - x_off, data_w[lab] - 0.1 - x_off)
            ax.set_ylim(y_lo, y_hi)
            ax.axis('off')
        print(f"SFig1 paths: '{t_}', {len(groups['Low'])} low / {len(groups['High'])} high load paths")
        save(fig, 'SFig1_all_paths.pdf', folder=sfig_dir)
