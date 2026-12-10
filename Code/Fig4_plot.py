"""
Fig 4 plotted from the Fig4 / SFig1 sheets of Data/Saved_values/Source_data.xlsx (written by Fig4_calc.py), saved as pdf.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
from matplotlib.colors import to_rgb
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import ScaledTranslation, blended_transform_factory
from functions import SourceDataReader, custom_redblue, sig_outline


########## Figures ##########
plot_demo       = True              # True | False  (Fig4a)
plot_network    = False             # True | False  (Fig4b)
plot_spec       = False             # True | False  (Fig4c)
plot_granger    = False             # True | False  (Fig4d, Fig4e)
plot_sfig_gc    = False             # True | False  (SFig1: Granger time-reversed, other VAR orders)
plot_sfig_pairs = False             # True | False  (SFig1: electrode pairs and participants per region pair)
########## Data ###########
memory_dir  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
source_file = os.path.join(memory_dir, 'Data', 'Saved_values', 'Source_data.xlsx')
fig_dir     = os.path.join(memory_dir, 'Final_figures', 'Fig4')
sfig_dir    = os.path.join(memory_dir, 'Final_figures', 'SFig1')
###########################
sheet_name, sfig_sheet = 'Fig4', 'SFig1'
b_region_order = ['Hippocampus', 'ACC', 'dmPFC', 'dlPFC']                     # Fig4b / SFig1 matrix rows / columns, top to bottom

# Arial everywhere, editable text in the pdf, high-res raster parts
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial'], 'font.weight': 'normal', 'axes.titleweight': 'normal',
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
                     'figure.dpi': 150, 'savefig.dpi': 600, 'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'ps.fonttype': 42})
reader = SourceDataReader(source_file)
os.makedirs(fig_dir, exist_ok=True)

# Region names on the plot, shared by both panels
region_labels = {'Hippocampus': 'HIP', 'ACC': 'ACC', 'dmPFC': 'dmPFC', 'dlPFC': 'dlPFC', 'SMA': 'preSMA'}   # source name -> name on the plot


def save(fig, name, folder=fig_dir, **kw):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    fig.savefig(path, **kw)
    plt.close(fig)
    print(f"saved {path}")


######################################## Fig4a: spectral coupling demo ########################################
if plot_demo:
    a_regions         = {'dmPFC': ('dmPFC', 'tab:blue'), 'ACC': ('ACC', (41 / 255, 190 / 255, 191 / 255))}   # trace in the sheet -> (name drawn, its colour); first = top row
    a_markers         = (0.0,)                                            # s, grey dashed lines
    a_trace_lw        = 2.0
    a_amp             = 0.7                                               # above 1 = taller wave inside its row
    a_hspace          = 0.0
    a_arrow_t         = 2.85                                              # s, peak searched within arrow_win of here
    a_arrow_win       = 0.10                                              # s
    a_arrow_col       = '0.5'
    a_arrow_lw        = 3.0
    a_arrow_shrink    = 6                                                 # points off each end
    a_arrow_text      = 'Spectral coupling'
    a_arrow_dx        = 0.012                                             # figure fraction between arrow and text
    a_fs_label        = 11
    a_label_dy        = 2                                                 # points below the row centre
    a_panel_w, a_panel_h = 10.0, 0.8                                       # inches per row
    pn = reader.panel(sheet_name, next(t for t in reader.panels(sheet_name) if t.startswith('Fig4a:')))
    t = pn['Time (s)']
    sig = {r: pn[f'{r} trace'] for r in a_regions}

    fig, axes = plt.subplots(len(sig), 1, sharex=True, squeeze=False, figsize=(a_panel_w, a_panel_h * len(sig)))
    axes = axes[:, 0]
    amax = max(np.abs(v).max() for v in sig.values())
    for ax, (r, v) in zip(axes, sig.items()):
        name, col = a_regions[r]
        for x in a_markers:
            if t[0] <= x <= t[-1]:
                ax.axvline(x, color='0.7', lw=0.9, ls='--', zorder=1)
        ax.plot(t, v, color='k', lw=a_trace_lw, zorder=2)                    # traces black, only the name coloured
        ax.set_ylabel(name, rotation=0, ha='right', va='center', fontsize=a_fs_label, labelpad=8, color=col, fontweight='bold')
        ax.yaxis.label.set_transform(ax.yaxis.label.get_transform() + ScaledTranslation(0, -a_label_dy / 72, fig.dpi_scale_trans))
        ax.set_xlim(t[0], t[-1])
        lim = amax / a_amp                                                   # one amplitude scale for both rows
        ax.set_ylim(-lim, lim)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.subplots_adjust(hspace=a_hspace)

    # one double-headed arrow between each trace's peak near a_arrow_t: the two sit at slightly different times, the lag the imaginary coherence picks up
    near = np.abs(t - a_arrow_t) <= a_arrow_win
    if not near.any():
        raise ValueError(f"no sample within {a_arrow_win:g} s of a_arrow_t {a_arrow_t:g}; the trace runs {t[0]:g} to {t[-1]:g} s")
    pk = []
    for ax, v in zip(axes, sig.values()):
        k = np.where(near)[0][np.argmax(v[near])]
        pk.append((ax, float(t[k]), float(v[k])))
    fig.add_artist(ConnectionPatch(xyA=pk[0][1:], coordsA=pk[0][0].transData, xyB=pk[1][1:], coordsB=pk[1][0].transData, arrowstyle='<->',
                                   mutation_scale=12, shrinkA=a_arrow_shrink, shrinkB=a_arrow_shrink, color=a_arrow_col, lw=a_arrow_lw, zorder=5))
    fx = [fig.transFigure.inverted().transform(a.transData.transform((x, y)))[0] for a, x, y in pk]
    gap_y = 0.5 * (axes[0].get_position().y0 + axes[1].get_position().y1)   # the blank strip between the rows
    fig.text(max(fx) + a_arrow_dx + 0.015, gap_y, a_arrow_text, color=a_arrow_col, fontsize=a_fs_label, fontweight='bold', ha='left', va='center')
    print(f"Fig4a: peaks at {pk[0][1]:.3f} s and {pk[1][1]:.3f} s, {1000 * (pk[0][1] - pk[1][1]):+.0f} ms apart")
    save(fig, 'Fig4a_coupling_demo.pdf')


######################################## Fig4b: network coherence ########################################
if plot_network:
    b_redblue         = 0.2                                               # custom_redblue: 0 soft .. 1 extreme
    b_ns_alpha        = 0.5                                               # opacity of non-significant cells
    b_panel_size      = 2.5                                               # inches per matrix
    b_wspace          = 0.7                                               # gap between the matrices (fraction of a matrix width)
    b_right           = 0.92                                              # figure fraction where the last matrix ends
    b_extra_w         = 1.2                                               # inches added to the figure width, the matrices keep their size
    b_fs_title, b_fs_tick, b_fs_star, b_fs_ns, b_fs_band = 11, 9, 12, 7, 8
    titles = [t for t in reader.panels(sheet_name) if t.startswith('Fig4b')]
    titles.sort(key=lambda t: t.split(':')[0])                             # Fig4b1, Fig4b2, Fig4b3
    n = len(b_region_order)
    labels = [region_labels.get(r, r) for r in b_region_order]
    cmap = custom_redblue(b_redblue)
    cmap.set_bad('#f2f2f2')
    stars = lambda q: '***' if q < 0.001 else '**' if q < 0.01 else '*' if q < 0.05 else 'ns'

    panels = []
    for t in titles:
        pn = reader.panel(sheet_name, t)
        E, Q, S = (np.full((n, n), np.nan) for _ in range(3))
        bands = {}                                                         # (i, j) -> significant band names (multi)
        band_cols = [k[:-len(' q')] for k in pn if k.endswith(' Hz q')]
        for k, (a, b) in enumerate(zip(pn['Region A'], pn['Region B'])):
            i, j = b_region_order.index(a), b_region_order.index(b)
            E[i, j], Q[i, j], S[i, j] = pn[next(c for c in pn if c.startswith('Value drawn'))][k], pn['p drawn'][k], pn['Significant'][k]
            bands[(i, j)] = [bc.split()[0] for bc in band_cols if pn[f'{bc} q'][k] < 0.05]
            if 'Band low (Hz)' in pn and S[i, j]:                          # search: the chosen band
                bands[(i, j)] = [f"{pn['Band low (Hz)'][k]:g}-{pn['Band high (Hz)'][k]:g} Hz"]
        unit = next(c for c in pn if c.startswith('Value drawn')).split('(')[-1].rstrip(')')
        head = t.split(': imaginary coherence, ')[-1].split(',')[0]        # e.g. 'late encoding 2-4s'
        panels.append((head[0].upper() + head[1:], E, Q, S.astype(bool) & np.isfinite(E), bands, unit))

    within = any(np.isfinite(np.diag(p[1])).any() for p in panels)       # diagonal only shown when within-ROI pairs were tested
    hidden = np.triu(np.ones((n, n), bool), k=1 if within else 0)
    vmax = max(np.nanmax(np.abs(p[1])) for p in panels)

    fig, axes = plt.subplots(1, len(panels), figsize=(b_panel_size * len(panels) + 0.8 + b_extra_w, b_panel_size), squeeze=False)
    for ax, (head, E, Q, S, bands, unit) in zip(axes[0], panels):
        alpha = (~hidden).astype(float)
        alpha[~hidden & np.isfinite(E) & ~S] = b_ns_alpha
        im = ax.imshow(np.ma.masked_invalid(E), cmap=cmap, vmin=-vmax, vmax=vmax, alpha=alpha)
        ax.set_xticks(range(n), labels, fontsize=b_fs_tick)
        ax.set_yticks(range(n), labels, fontsize=b_fs_tick)
        ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
        ax.grid(which='minor', color='white', linewidth=1.5)
        ax.tick_params(which='both', length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        if not within:                                                     # first row and last column hold nothing
            ax.set_xlim(-0.5, n - 1.5)
            ax.set_ylim(n - 0.5, 0.5)
        for i, j in zip(*np.where(~hidden & np.isfinite(E))):
            r, g, b = cmap(np.clip((E[i, j] + vmax) / (2 * vmax), 0, 1))[:3]
            col = 'white' if S[i, j] or 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else '#1a1a1a'
            st = stars(Q[i, j] if np.isfinite(Q[i, j]) else 1.0)
            yo = -0.07 if S[i, j] and bands.get((i, j)) else 0.0
            ax.text(j, i + yo + (0.05 if st != 'ns' else 0), st, ha='center', va='center', fontsize=b_fs_star if st != 'ns' else b_fs_ns, color=col)
            if S[i, j] and bands.get((i, j)):
                ax.text(j, i + 0.2, ' + '.join(bands[(i, j)]), ha='center', va='center', fontsize=b_fs_band, color=col)
        name, span = head.rsplit(' ', 1)                                  # 'Early encoding', '0-2s'
        span = span.rstrip('s').replace('-', ' - ') + ' s'
        ax.annotate(span, (0.5, 1.0), xycoords='axes fraction', xytext=(0, 6), textcoords='offset points', ha='center', va='bottom', fontsize=b_fs_title)
        ax.annotate(name, (0.5, 1.0), xycoords='axes fraction', xytext=(0, 6 + 1.3 * b_fs_title), textcoords='offset points', ha='center', va='bottom', fontsize=b_fs_title, fontweight='bold')

    fig.subplots_adjust(wspace=b_wspace, right=b_right)
    save(fig, 'Fig4b_network_coherence.pdf')


######################################## Fig4c: coherence spectrogram ########################################
if plot_spec:
    c_fig_size        = (5.5, 4.0)                                        # inches, map and trace together
    c_h_ratios        = (1.5, 1)                                          # map : trace
    c_hspace          = 0.22
    c_ylim            = (1, 12)                                           # Hz shown
    c_yticks          = (1, 4, 8, 12)
    c_xlim            = (-0.25, 6.0)                                      # s, shared by map and trace | None = everything saved
    c_redblue         = 0.2                                               # custom_redblue: 0 soft .. 1 extreme
    c_bg_alpha        = 0.4                                               # opacity of non-significant bins | 1 = no fading
    c_sig_lw          = 1.0
    c_onsets          = (0.0, 3.5)                                        # s, dashed guides
    c_onset_col       = '#404040'
    c_fs_title, c_fs_label, c_fs_tick, c_fs_leg = 12, 12, 10, 10
    tr_colors         = {'low': 'cornflowerblue', 'high': 'firebrick'}
    tr_labels         = {'low': 'Low load', 'high': 'High load'}
    tr_lw             = 1.5
    tr_fill           = 0.22                                              # opacity of the SEM ribbon
    tr_bar_lw         = 2.0
    tr_bar_dy         = 0.055                                             # axes fraction between bar rows, stacking upward
    tr_bar_y0         = 0.05                                              # axes fraction of the first row
    tr_bar_contrast   = 'k'                                               # colour of the between-condition row
    tr_ypad_b         = 0.14                                              # room below the data for the bars, fraction of its span
    tr_zero_c         = '#8a8a8a'
    tr_leg_handle     = 0.8
    tr_xaxis_out      = 5                                                 # points the x axis sits below the plot
    t_sp = next(t for t in reader.panels(sheet_name) if t.startswith('Fig4c:'))
    pn = reader.panel(sheet_name, t_sp)
    vcol = next(k for k in pn if k not in ('Time (s)', 'Frequency (Hz)', 'Significant'))
    tl, fl = pn['Time (s)'], pn['Frequency (Hz)']
    nx = int((fl == fl[0]).sum())                                         # written long, frequency slowest
    times, freqs = tl[:nx], fl[::nx]
    Z = pn[vcol].reshape(len(freqs), nx)
    sig = pn['Significant'].reshape(len(freqs), nx).astype(bool)
    tx = (times >= c_xlim[0] - 1e-6) & (times <= c_xlim[1] + 1e-6)
    fy = (freqs >= c_ylim[0]) & (freqs <= c_ylim[1])
    times, freqs, Z, sig = times[tx], freqs[fy], Z[np.ix_(fy, tx)], sig[np.ix_(fy, tx)]
    vmax = float(np.nanmax(np.abs(Z)))
    cmap = custom_redblue(c_redblue)
    t_tr = next((t for t in reader.panels(sheet_name) if t.startswith('Fig4c lower:')), None)

    fig = plt.figure(figsize=c_fig_size if t_tr else (c_fig_size[0], c_fig_size[1] * c_h_ratios[0] / sum(c_h_ratios) + 0.6))
    gs = fig.add_gridspec(2 if t_tr else 1, 1, height_ratios=c_h_ratios if t_tr else None, hspace=c_hspace)
    ax = fig.add_subplot(gs[0, 0])
    # significant bins at full colour inside a black outline, the rest faded back
    im = ax.pcolormesh(times, freqs, Z, cmap=cmap, vmin=-vmax, vmax=vmax, shading='auto', rasterized=True, alpha=c_bg_alpha if sig.any() else 1.0)
    if sig.any():
        sig_outline(ax, times, freqs, sig, color='k', linewidth=c_sig_lw)
        im = ax.pcolormesh(times, freqs, np.ma.masked_where(~sig, Z), cmap=cmap, vmin=-vmax, vmax=vmax, shading='auto', rasterized=True)
    for x in c_onsets:
        ax.axvline(x, color=c_onset_col, lw=1.0, ls='--', alpha=0.8, zorder=4)
    ax.set_ylim(*c_ylim)
    ax.set_yticks([v for v in c_yticks if c_ylim[0] <= v <= c_ylim[1]])
    ax.set_ylabel('Frequency (Hz)', fontsize=c_fs_label)
    ax.tick_params(labelsize=c_fs_tick)
    ax.set_xlim(*c_xlim)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    a, b = t_sp.split(': ')[1].split(' imaginary')[0].split('-')
    ax.set_title(f"{region_labels.get(b, b)} - {region_labels.get(a, a)} coherence", fontsize=c_fs_title, pad=8)

    print(f"Fig4c: '{t_sp}', {len(freqs)} x {len(times)} bins, {int(sig.sum())} significant")

    if not t_tr:
        ax.set_xlabel('Time (s)', fontsize=c_fs_label)
        print("Fig4c: no 'Fig4c lower:' panel in the sheet, map only")
    else:
        # band coherence over time on the same clock: mean +- SEM per condition, significance bars along the bottom
        pt = reader.panel(sheet_name, t_tr)
        tt = pt['Time (s)']
        conds = [k[:-5] for k in pt if k.endswith(' mean')]
        bars = [(k[len('Significant: '):], pt[k].astype(bool)) for k in pt if k.startswith('Significant: ')]
        ax.tick_params(labelbottom=False)
        at = fig.add_subplot(gs[1, 0], sharex=ax)
        onl = [at.axvline(x, color=tr_zero_c, lw=0.9, ls='--', zorder=1) for x in c_onsets]
        at.axhline(0.0, color=tr_zero_c, lw=0.9, zorder=1)
        for c in conds:
            m_, e_ = pt[f'{c} mean'], pt[f'{c} SEM']
            col = tr_colors.get(c, '#8a8a8a')
            at.plot(tt, m_, color=col, lw=tr_lw, zorder=4, label=tr_labels.get(c, c))
            at.fill_between(tt, m_ - e_, m_ + e_, color=col, alpha=tr_fill, lw=0, zorder=3)
        lo, hi = at.get_ylim()
        at.set_ylim(lo - tr_ypad_b * (hi - lo), hi)
        hw = 0.5 * (tt[1] - tt[0])
        for row, (lbl, mask) in enumerate(bars):
            hit = [c for c in tr_colors if c in lbl]
            col = tr_bar_contrast if len(hit) > 1 else (tr_colors[hit[0]] if hit else 'k')
            e_ = np.r_[0, mask.astype(int), 0]
            for a_, b_ in zip(np.where(np.diff(e_) == 1)[0], np.where(np.diff(e_) == -1)[0]):
                at.plot([tt[a_] - hw, tt[b_ - 1] + hw], [tr_bar_y0 + row * tr_bar_dy] * 2, color=col, lw=tr_bar_lw,
                        solid_capstyle='butt', transform=at.get_xaxis_transform(), zorder=5, clip_on=False)
        at.set_xlim(*c_xlim)
        tunit = t_tr.rsplit('(', 1)[-1].rstrip(')')
        at.set_xlabel('Time (s)', fontsize=c_fs_label)
        at.set_ylabel((f'Theta coherence ({tunit})' if tunit in ('z', 't') else ('\u0394 theta coherence' if tunit == 'delta' else 'Theta coherence')), fontsize=c_fs_label)
        at.tick_params(labelsize=c_fs_tick)
        at.spines['top'].set_visible(False)
        at.spines['right'].set_visible(False)
        at.spines['bottom'].set_position(('outward', tr_xaxis_out))
        # y axis and onset lines drawn from 0 upward, so nothing runs through the bars
        ylo, ytop = at.get_ylim()
        if ylo < 0 < ytop:
            at.set_yticks([v for v in at.get_yticks() if 0 <= v <= ytop])
            at.spines['left'].set_bounds(0, ytop)
            for l_ in onl:
                l_.set_ydata([(0 - ylo) / (ytop - ylo), 1])
        at.set_ylim(ylo, ytop)
        leg = at.legend(frameon=True, facecolor='white', edgecolor='none', framealpha=1.0, fontsize=c_fs_leg, loc='upper left', handlelength=tr_leg_handle, borderaxespad=0.2)
        leg.set_zorder(10)
        fig.align_ylabels((ax, at))
        print(f"Fig4c lower: '{t_tr}', {len(tt)} points, {conds}, {len(bars)} significance rows")
    save(fig, 'Fig4c_coherence_spectrogram.pdf')


######################################## Fig4d, Fig4e: Granger per direction against chance ########################################
if plot_granger or plot_sfig_gc:
    gd_panels         = ('Fig4d', 'Fig4e')                                # each: Granger, then its delay; side by side in this order
    gd_fig_size       = (13.0, 2.9)                                       # inches
    gd_width_ratios   = (2.0, 2.4)                                        # Granger, delay
    d_height          = 0.78                                              # delay axes height vs Granger, top-aligned
    gd_w_pad          = 1.5                                               # gap between the plots (font sizes)
    gd_pair_gap       = -0.25                                             # extra gap between the two pairs (width-ratio units)
    gd_pair_space_in  = 1.25                                              # inches from a delay plot's right edge to the next Granger plot's axis | None = tight_layout
    gd_inner_tighten_in = 0.15                                            # inches taken out of the Granger-delay gap inside each pair | 0 = tight_layout
    gd_title_pad      = 25                                                # points above the axes
    gd_fs_title, gd_fs_label, gd_fs_tick, gd_fs_star, gd_fs_exp, gd_fs_lead = 10, 10, 9, 14, 7, 8
    g_roi_colors      = {'HIP': '#023743', 'dmPFC': 'tab:blue', 'ACC': '#009B9E', 'dlPFC': '#4BA46F', 'preSMA': '#e6c069'}   # region -> colour of the direction it leads
    g_fallback        = ('#009B9E', '#02646b')                            # A -> B, B -> A
    g_ytop_pad        = 0.02                                              # above the highest whisker, fraction of the span
    g_sep             = 0.55
    g_box_w           = 0.22
    g_violin_w        = 0.7
    g_violin_alpha    = 0.35
    g_null_col        = '0.5'                                             # median-of-null line
    g_null_lw         = 1.5
    g_gap             = 0.03
    g_link_col        = '0.6'
    g_link_lw         = 0.8
    g_link_gap        = 0.06
    g_lab_pad         = 8                                                 # points
    g_lab_out         = 0.16                                              # direction labels moved outward (x units)
    g_star_pad        = 1                                                 # points above each whisker
    g_exp_pad         = 5                                                 # points
    g_bridge_pt       = 16                                                # points above the axes
    sg_panels         = ('Fig4d', 'Fig4e')                                # one reversed figure and one order figure each
    sg_fig_size       = (2.6, 2.9)                                        # inches per plot
    sg_fs_suptitle    = 10
    stars = lambda p: '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else 'ns'
    one = lambda v: float(v[0])

    def plot_gc(ax, key, sheet=sheet_name, prefix=None):
        """Observed Granger index per direction with the chance level (median of the shuffled null); stars of the floor-corrected tests."""
        prefix = prefix or f'{key}:'
        t_ = next(t for t in reader.panels(sheet) if t.startswith(prefix))
        s_ = reader.panel(sheet, t_)
        A, B = next(k for k in s_ if k.endswith(' observed (nats)'))[:-len(' observed (nats)')].split(' to ')
        a, b = region_labels.get(A, A), region_labels.get(B, B)
        ab, ba = s_[f'{A} to {B} observed (nats)'], s_[f'{B} to {A} observed (nats)']
        fl_ab, fl_ba = s_[f'{A} to {B} chance (nats)'], s_[f'{B} to {A} chance (nats)']
        p_ab, p_ba = one(s_[f'p {A} to {B} above chance']), one(s_[f'p {B} to {A} above chance'])
        pk_ = f'p {A} to {B} vs {B} to {A} (corrected)'                          # the contrast star: floor-corrected
        if pk_ not in s_:
            print(f"  {key}: no '{pk_}' column (older Fig4_calc run), using the corrected contrast - rerun Fig4_calc")
            pk_ = f'p {A} to {B} vs {B} to {A}'
        p_d = one(s_[pk_])
        cols = (g_roi_colors.get(a, g_fallback[0]), g_roi_colors.get(b, g_fallback[1]))
        vals = [ab, ba]
        x = np.array([0.0, g_sep])

        bp = ax.boxplot(vals, positions=x, widths=g_box_w, patch_artist=True, showfliers=False, zorder=3,
                        medianprops=dict(color='k', lw=1.2), whiskerprops=dict(lw=1), capprops=dict(lw=1), boxprops=dict(lw=1))
        for patch, med, c in zip(bp['boxes'], bp['medians'], cols):
            patch.set_facecolor(c)
            r_, g_, b_ = to_rgb(c)
            med.set_color('white' if 0.299 * r_ + 0.587 * g_ + 0.114 * b_ < 0.5 else 'k')   # white median on a dark box
        for ya, yb in zip(np.percentile(vals[0], [25, 50, 75]), np.percentile(vals[1], [25, 50, 75])):   # quartiles and median joined between the inner box edges
            ax.plot([x[0] + g_box_w / 2 + g_link_gap, x[1] - g_box_w / 2 - g_link_gap], [ya, yb], color=g_link_col, lw=g_link_lw, zorder=1)

        def half_violins(vv, cc, alpha, z):                                # the outer half of each violin, moved out beside its box
            vp = ax.violinplot(vv, positions=x, widths=g_violin_w, showextrema=False)
            for k, (body, c) in enumerate(zip(vp['bodies'], cc)):
                v = body.get_paths()[0].vertices
                side = -1 if k == 0 else 1
                v[:, 0] = x[k] + side * (np.abs(v[:, 0] - x[k]) * ((v[:, 0] - x[k]) * side > 0) + g_box_w / 2 + g_gap)
                body.set_facecolor(c); body.set_edgecolor('none'); body.set_alpha(alpha); body.set_zorder(z)
        half_violins(vals, cols, g_violin_alpha, 2)
        for k, fl_ in enumerate((fl_ab, fl_ba)):                           # chance line per direction, across its outer half violin only
            side = -1 if k == 0 else 1
            xa, xb = x[k] + side * (g_box_w / 2 + g_gap), x[k] + side * (g_box_w / 2 + g_gap + g_violin_w / 2)
            ym = np.nanmedian(fl_)
            ax.plot([xa, xb], [ym] * 2, color=g_null_col, lw=g_null_lw, solid_capstyle='butt', zorder=4, clip_on=False)
            if k == 1:                                                     # label right of the right direction's line
                ax.annotate('Chance', (xb, ym), xytext=(3, 0), textcoords='offset points', ha='left', va='center',
                            fontsize=gd_fs_tick, color=g_null_col, annotation_clip=False)

        # y range: the highest whisker plus g_ytop_pad of the span; violins above it are cut off
        wh = [max(bp['whiskers'][2 * k + 1].get_ydata()) for k in range(2)]
        lo = min(v.min() for v in vals)
        top = max(wh) + g_ytop_pad * (max(wh) - lo)
        ax.set_ylim(0, top)
        # stars per direction against chance at the higher whisker, the direction contrast on a bracket above the axes
        tb = blended_transform_factory(ax.transData, ax.transAxes)
        xs = x + np.array([-1, 1]) * (g_box_w + g_gap) / 2
        for xk, p_ in zip(xs, (p_ab, p_ba)):
            sig_ = p_ < .05
            ax.annotate(stars(p_), (xk, max(wh)), xytext=(0, g_star_pad - 4 if sig_ else g_star_pad), textcoords='offset points',
                        ha='center', va='bottom', fontsize=gd_fs_star if sig_ else gd_fs_tick, color='k' if sig_ else '0.5', annotation_clip=False)
        up = ScaledTranslation(0, g_bridge_pt / 72, ax.figure.dpi_scale_trans)
        ax.plot(xs, [1, 1], color='k', lw=1, transform=tb + up, clip_on=False)
        sig_ = p_d < .05
        ax.annotate(stars(p_d), (x.mean(), 1), xycoords=tb, xytext=(0, g_bridge_pt - 4 if sig_ else g_bridge_pt + 1), textcoords='offset points',
                    ha='center', va='bottom', fontsize=gd_fs_star if sig_ else gd_fs_tick, color='k' if sig_ else '0.5', annotation_clip=False)
        ax.set_xlim(x[0] - g_violin_w / 2 - g_box_w / 2 - 0.1, x[1] + g_violin_w / 2 + g_box_w / 2 + 0.1)
        # no x axis: each direction written under its box
        ax.set_xticks([])
        ax.spines['bottom'].set_visible(False)
        for xk, sd, lab in zip(xs, (-1, 1), (f'{a} \u2192 {b}', f'{b} \u2192 {a}')):
            ax.annotate(lab, (xk + sd * g_lab_out, 0), xycoords=tb, xytext=(0, -g_lab_pad), textcoords='offset points', ha='center', va='top', fontsize=gd_fs_label, linespacing=1.1, annotation_clip=False)
        ax.set_ylabel('Granger index', fontsize=gd_fs_label)
        ax.tick_params(axis='y', labelsize=gd_fs_tick)
        # y ticks as plain numbers, the power written once on top of the y axis
        e_ = -2
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p, e_=e_: f'{round(v / 10 ** e_, 6):g}'))
        ax.annotate(f'$\\times10^{{{e_}}}$', (0, 1), xycoords='axes fraction', xytext=(0, g_exp_pad), textcoords='offset points', ha='center', va='bottom', fontsize=gd_fs_exp)
        for sp_ in ('top', 'right'):
            ax.spines[sp_].set_visible(False)
        ax.spines['left'].set_position(('outward', 5))
        print(f"{key}: '{t_}', {len(ab)} pairs | p {a}->{b} {p_ab:.3g}, {b}->{a} {p_ba:.3g}, contrast {p_d:.3g}")
        # the region that leads: the sign of the direction contrast (A -> B minus B -> A) the star tests
        est_k = next((k for k in s_ if k.startswith('estimate ') and '(corrected' in k), None)
        lead_a = (one(s_[est_k]) if est_k else np.mean(vals[0] - vals[1])) > 0
        return f'{b}-{a} coupling', cols[0] if lead_a else cols[1], a, b

    def plot_delay(ax, key, col, a, b):
        t_ = next(t for t in reader.panels(sheet_name) if t.startswith(f'{key} delay:'))
        s_ = reader.panel(sheet_name, t_)
        ph = s_[next(k for k in s_ if k.startswith('Folded phase difference per pair'))]
        dk = next(k for k in s_ if k.startswith('Delay at '))
        fc, ms = float(dk.split()[2]), one(s_[dk])
        mode = one(s_['Most common phase difference (deg)'])
        bc = s_['Bin centre (deg)']
        bw = float(np.median(np.diff(bc[np.isfinite(bc)])))

        edges = np.arange(-90, 90 + bw, bw)
        cnt, _ = np.histogram(ph, bins=edges)
        ctr = (edges[:-1] + edges[1:]) / 2
        ax.bar(ctr, cnt, width=bw, color=col, alpha=0.6, edgecolor=col, lw=0.8, zorder=2)
        ax.axvline(0, color='0.6', lw=0.8, ls='--', zorder=1)
        ax.axvline(mode, color='k', lw=1.1, zorder=4)
        # arrow from zero lag to the peak, the peak's delay written to its right
        ya = cnt.max() * 1.08
        ax.annotate('', xy=(mode, ya), xytext=(0, ya), arrowprops=dict(arrowstyle='<|-|>', color='k', lw=0.9, mutation_scale=7, shrinkA=0, shrinkB=0), zorder=5)
        ax.text(max(mode, 0) + 3, ya, f'{abs(ms):.0f} ms', ha='left', va='center', fontsize=gd_fs_tick)
        ax.set_xlim(-90, 90)
        xt = np.array([-90, -45, 0, 45, 90])
        ax.set_xticks(xt)
        ax.set_xticklabels([f'{d_:g}$\\degree$\n{1000 * d_ / 360 / fc:.0f} ms' for d_ in xt])
        ax.set_xlabel('Delay (ms) / Phase offset ($\\degree$)', fontsize=gd_fs_label)
        ax.set_ylim(0, cnt.max() * 1.15)
        ax.set_ylabel('Pairs', fontsize=gd_fs_label)
        ax.tick_params(labelsize=gd_fs_tick)
        for sp_ in ('top', 'right'):
            ax.spines[sp_].set_visible(False)
        ax.spines['left'].set_position(('outward', 5))
        ax.text(0.02, 0.97, f'{b}\nleads', transform=ax.transAxes, ha='left', va='top', fontsize=gd_fs_lead, color='0.35')
        ax.text(0.98, 0.97, f'{a}\nleads', transform=ax.transAxes, ha='right', va='top', fontsize=gd_fs_lead, color='0.35')
        print(f"{key} delay: '{t_}', {len(ph)} pairs, peak {mode:+.0f} deg = {ms:+.0f} ms at {fc:g} Hz")

    have = [k for k in gd_panels if any(t.startswith(f'{k}:') for t in reader.panels(sheet_name)) and any(t.startswith(f'{k} delay:') for t in reader.panels(sheet_name))]
    miss = [f"'{k}{x}'" for k in gd_panels for x in (':', ' delay:') if not any(t.startswith(f'{k}{x}') for t in reader.panels(sheet_name))]
    if miss and plot_granger:
        print(f"Fig4d/e: the sheet has no {', '.join(miss)} panel - rerun Fig4_calc with calc_gc = True" + ('' if have else '; nothing drawn'))
    if not plot_granger or not have:
        pass
    else:
        # a column between the pairs, so each Granger + delay pair reads as one unit
        n_ = len(have)
        fig = plt.figure(figsize=(gd_fig_size[0] * n_ / 2, gd_fig_size[1]))
        gs = fig.add_gridspec(1, 3 * n_ - 1, width_ratios=sum(([*gd_width_ratios] + ([gd_pair_gap] if k < n_ - 1 else []) for k in range(n_)), []))
        axes = [fig.add_subplot(gs[0, 3 * k + j]) for k in range(n_) for j in (0, 1)]
        heads = []
        for k, key in enumerate(have):
            t_, c_, a, b = plot_gc(axes[2 * k], key)
            plot_delay(axes[2 * k + 1], key, c_, a, b)                     # coloured as the region leading in Granger
            heads.append(t_)
        fig.tight_layout(w_pad=gd_w_pad)
        for k in range(n_):                                                # each pair's Granger and delay moved towards each other, the pair centre stays
            for ax, sd in ((axes[2 * k], 1), (axes[2 * k + 1], -1)):
                b_ = ax.get_position()
                ax.set_position([b_.x0 + sd * gd_inner_tighten_in / 2 / fig.get_figwidth(), b_.y0, b_.width, b_.height])
        for k in range(1, n_):                                             # pairs pulled together around the centre, every axes keeps its width
            gap = (axes[2 * k].get_position().x0 - axes[2 * k - 1].get_position().x1) * fig.get_figwidth()
            d_ = (gap - gd_pair_space_in) / fig.get_figwidth()
            for j, ax in enumerate(axes):
                b_ = ax.get_position()
                ax.set_position([b_.x0 + (d_ / 2 if j < 2 * k else -d_ / 2), b_.y0, b_.width, b_.height])
        for ax in axes[1::2]:                                              # delay axes shortened from the bottom, so the two-line ticks end level with the Granger labels
            b_ = ax.get_position()
            ax.set_position([b_.x0, b_.y1 - d_height * b_.height, b_.width, d_height * b_.height])
        for k, t_ in enumerate(heads):                                     # one title per Granger + delay pair
            g_, d_ = axes[2 * k].get_position(), axes[2 * k + 1].get_position()
            fig.text((g_.x0 + d_.x1) / 2, g_.y1, t_, ha='center', va='bottom', fontsize=gd_fs_title,
                     transform=fig.transFigure + ScaledTranslation(0, gd_title_pad / 72, fig.dpi_scale_trans))
        save(fig, f"{''.join(have)}_granger_delay.pdf".replace('Fig4dFig4e', 'Fig4de'))


######################################## SFig1: Granger time-reversed and at other VAR orders ########################################
if plot_sfig_gc:
    import re
    try:
        sf_titles = reader.panels(sfig_sheet)
    except KeyError:
        sf_titles = []
    order_of = lambda t: (re.search(r'VAR order (\d+)', t) or [None, '?'])[1]

    def sfig_row(key, items, head, name):
        """Granger plots side by side, one per (sheet, prefix, subtitle), with one title over the row."""
        fig, axes = plt.subplots(1, len(items), figsize=(sg_fig_size[0] * len(items), sg_fig_size[1]), squeeze=False)
        for ax, (sheet, prefix, sub) in zip(axes[0], items):
            plot_gc(ax, key, sheet, prefix)
            ax.set_title(sub, fontsize=gd_fs_title, pad=gd_title_pad + 4)
        for ax in axes[0, 1:]:
            ax.set_ylabel('')
        fig.tight_layout(w_pad=gd_w_pad)
        fig.suptitle(head, fontsize=sg_fs_suptitle, y=1.08)
        save(fig, name, folder=sfig_dir)

    for key in sg_panels:
        fw = next((t for t in reader.panels(sheet_name) if t.startswith(f'{key}:')), None)
        if fw is None:
            print(f"SFig1: no '{key}:' panel in {sheet_name} - rerun Fig4_calc with calc_gc = True")
            continue
        pair = fw.split(': ', 1)[1].split(' Granger')[0].replace('Hippocampus', 'HIP').replace('SMA', 'preSMA')
        what = ', '.join(fw.split(' Granger ', 1)[1].split(', ')[:2])                       # band, window
        # forward next to the same pairs run backwards in time; a genuine lead flips its direction under reversal
        rv = next((t for t in sf_titles if t.startswith(f'SFig1 {key} reversed:')), None)
        s_ = {} if rv is None else reader.panel(sfig_sheet, rv)
        if not any(k.endswith(' observed (nats)') for k in s_):
            print(f"SFig1: no per-direction '{key} reversed' panel (missing or from an older run) - rerun Fig4_calc with gc_reverse = True")
        else:
            sfig_row(key, [(sheet_name, f'{key}:', 'Forward'), (sfig_sheet, f'SFig1 {key} reversed:', 'Time-reversed')],
                     f"{pair} Granger index ({what}): forward and time-reversed", f'SFig1_{key}_granger_reversed.pdf')
        # the same pairs at other VAR model orders: the direction should not hinge on the order
        od = sorted((t for t in sf_titles if t.startswith(f'SFig1 {key} order ')), key=lambda t: int(order_of(t)) if order_of(t).isdigit() else 0)
        if not od:
            print(f"SFig1: no '{key} order' panels - rerun Fig4_calc with gc_orders_extra set")
        else:
            items = [(sheet_name, f'{key}:', f'VAR order {order_of(fw)} (Fig 4)')] + [(sfig_sheet, t.split(':')[0] + ':', f'VAR order {order_of(t)}') for t in od]
            sfig_row(key, items, f"{pair} Granger index ({what}): robustness to VAR model order", f'SFig1_{key}_granger_orders.pdf')


######################################## SFig1: electrode pairs and participants per region pair ########################################
if plot_sfig_pairs:
    pc_color          = 'tab:blue'                                        # every cell
    pc_num_col        = 'white'
    pc_panel_size     = 2.5                                               # inches per matrix
    pc_wspace         = 0.5                                               # gap between the matrices (fraction of a matrix width)
    pc_fs_title, pc_fs_tick, pc_fs_num = 12, 9, 9
    from matplotlib.colors import ListedColormap
    n = len(b_region_order)
    labels = [region_labels.get(r, r) for r in b_region_order]
    cmap = ListedColormap([pc_color])
    mats = [('electrode pairs', 'Electrode pairs'), ('electrodes in the pairs', 'Electrodes')]
    fig, axes = plt.subplots(1, len(mats), figsize=(pc_panel_size * len(mats) + 0.8, pc_panel_size), squeeze=False)
    for ax, (key, head) in zip(axes[0], mats):
        try:
            pn = reader.panel(sfig_sheet, f'SFig1: analysed {key}')
        except (KeyError, StopIteration):
            raise RuntimeError(f"no 'SFig1: analysed {key}' panel in {sfig_sheet} - rerun Fig4_calc with calc_pairs = True")
        M = np.full((n, n), np.nan)
        for j_src, cj in enumerate(pn['Region']):
            for i_src, v in enumerate(pn.get(cj, [])):
                ri, cj_ = pn['Region'][i_src], cj
                if ri in b_region_order and cj_ in b_region_order and np.isfinite(v):
                    i, j = sorted((b_region_order.index(ri), b_region_order.index(cj_)), reverse=True)   # lower triangle, as Fig4b
                    M[i, j] = v
        within = np.isfinite(np.diag(M)).any()
        ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=np.nanmax(M))
        for i, j in zip(*np.where(np.isfinite(M))):
            ax.text(j, i, f'{M[i, j]:.0f}', ha='center', va='center', fontsize=pc_fs_num, color=pc_num_col)
        ax.set_xticks(range(n), labels, fontsize=pc_fs_tick)
        ax.set_yticks(range(n), labels, fontsize=pc_fs_tick)
        ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
        ax.grid(which='minor', color='white', linewidth=1.5)
        ax.tick_params(which='both', length=0)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        if not within:                                                     # first row and last column hold nothing
            ax.set_xlim(-0.5, n - 1.5)
            ax.set_ylim(n - 0.5, 0.5)
        ax.set_title(head, fontsize=pc_fs_title, pad=6)
        print(f"SFig1 {head.lower()}: {int(np.nansum(M))} total, {np.nanmin(M):.0f}-{np.nanmax(M):.0f} per region pair")
    fig.subplots_adjust(wspace=pc_wspace)
    save(fig, 'SFig1_pair_counts.pdf', folder=sfig_dir)
