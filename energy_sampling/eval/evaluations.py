import math
import os
import traceback
from contextlib import contextmanager
from typing import Optional

import numpy as np
import plotly.colors as pc
import plotly.graph_objects as go
import torch
import wandb
from plotly.subplots import make_subplots
from scipy.ndimage import gaussian_filter
from scipy.spatial import Voronoi, KDTree
from scipy.spatial.distance import cdist
from scipy.stats import linregress, gaussian_kde
from scipy.stats import pearsonr
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from umap import UMAP

from energy_sampling.eval.utils import sample_eval_fwd_trajs, get_plotly_fig_size_mb
from energy_sampling.utils import sample_crystal_prior
from mxtaltools.common.utils import get_point_density, log_rescale_positive
from mxtaltools.dataset_utils.utils import collate_data_list
from mxtaltools.reporting.figures import log_crystal_samples
from mxtaltools.reporting.utils import lightweight_one_sided_violin


@contextmanager
def fig_guard(label):
    """Figure faults must never interrupt a live run: print and continue."""
    try:
        yield
    except Exception:
        print(f"Figure block '{label}' failed (run continues):")
        traceback.print_exc()


# --- figure upload budget -------------------------------------------------
# wandb bills for stored media, so figures are logged as compactly as they can
# be while staying readable. Three levers, in order of preference:
#   1. never ship raw per-sample arrays where a binned summary reads the same
#      (see _hist_bar) -- 10k samples -> 100 bars;
#   2. thin overplotted scatters to SCATTER_MAX_POINTS (summary stats are
#      always computed on the FULL sample first, so numbers don't move);
#   3. rasterize anything still over FIG_SIZE_LIMIT_MB, except the figures
#      named in KEEP_INTERACTIVE, which stay real plotly objects.
SCATTER_MAX_POINTS = 4000
# the density funnel is built inside mxtaltools, so it never passes through the
# compaction above -- thinned at its own call site instead, and it is a density
# plot rather than a per-point readout, so it needs fewer markers than a parity
# scatter to say the same thing
FUNNEL_MAX_POINTS = 2000
FIG_SIZE_LIMIT_MB = 0.25
KEEP_INTERACTIVE = ('TB Parity Plot', 'Lattice Latents Distribution')


def _np(x, dtype=np.float32):
    """Detached numpy view at plotting precision (plotly base64-encodes f4 at
    half the bytes of f8, and no figure here resolves past float32)."""
    if torch.is_tensor(x):
        x = x.detach().cpu()
    return np.asarray(x, dtype=dtype)


def _thin_idx(n, cap=SCATTER_MAX_POINTS, seed=0):
    """Sorted index set thinning n points to `cap`, or None if no thinning is
    needed. Shared across a figure's x/y/color arrays so they stay aligned."""
    if cap is None or n <= cap:
        return None
    idx = np.random.default_rng(seed).choice(n, cap, replace=False)
    idx.sort()
    return idx


def _hist_bar(values, nbins=100, bin_range=None, **bar_kwargs):
    """Pre-binned stand-in for go.Histogram, which ships the raw sample array
    and bins it client-side (10k floats ~ 52 kB per panel). `bin_range` (lo, hi)
    bins that interval only -- values outside it are left out, not folded into
    the end bars -- and None bins the sample's own min..max."""
    values = _np(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return go.Bar(x=[], y=[], **bar_kwargs)
    counts, edges = np.histogram(values, bins=nbins, range=bin_range)
    centers = np.round(0.5 * (edges[1:] + edges[:-1]), 4)
    return go.Bar(x=centers, y=counts, width=float(edges[1] - edges[0]), **bar_kwargs)


def _central_window(values, tail=0.005, pad=0.25, keep=()):
    """Bin range that follows the bulk of a heavy-tailed sample: its central
    [tail, 1 - tail] quantile span, padded by `pad` of that span on each side,
    never past the sample's own extremes, then widened to hold every value in
    `keep`. A sample with no stragglers keeps its full range. Returns (lo, hi),
    or None when fewer than two finite values or a zero central span leave
    nothing to window."""
    values = _np(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return None
    q_lo, q_hi = np.quantile(values, [tail, 1.0 - tail])
    span = q_hi - q_lo
    if not span > 0:
        return None
    lo = max(values.min(), q_lo - pad * span)
    hi = min(values.max(), q_hi + pad * span)
    for k in keep:
        lo, hi = min(lo, k - 0.02 * span), max(hi, k + 0.02 * span)
    return float(lo), float(hi)


def adjust_fig_filesize(fig_dict):
    for key in fig_dict.keys():
        fig = fig_dict[key]
        if any(keep in key for keep in KEEP_INTERACTIVE):
            continue
        try:
            if get_plotly_fig_size_mb(fig) > FIG_SIZE_LIMIT_MB:
                fig.write_image(key + 'fig.png', width=720,
                                height=512)  # save the image rather than the fig, for size reasons
                fig_dict[key] = wandb.Image(key + 'fig.png')
        except:
            pass


GROUP_COLOURS = ('#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e', '#17becf', '#8c564b', '#e377c2')


def _discrete_scale(n):
    """A plotly colorscale of n flat bands over [0, 1], one GROUP_COLOURS entry each (cycled), for a field holding the
    integers 0 .. n - 1."""
    out = []
    for i in range(n):
        c = GROUP_COLOURS[i % len(GROUP_COLOURS)]
        out += [[i / n, c], [(i + 1) / n, c]]
    return out


def group_dropdown_figure(figs):
    """One figure holding every figure of `figs` ({label: plotly Figure}, e.g. one per space group), with a dropdown
    that shows one at a time: each button sets its figure's traces visible and the others hidden, and swaps in its
    axes, subplot titles and shapes (an axis another figure has and this one lacks is hidden). One figure returns as
    it is. Any updatemenus of the inputs are dropped."""
    labels = list(figs)
    if len(labels) == 1:
        return figs[labels[0]]
    out = go.Figure(layout=figs[labels[0]].layout)
    owner = []
    for i, lab in enumerate(labels):
        for tr in figs[lab].data:
            out.add_trace(tr.update(visible=(i == 0)))
            owner.append(i)
    keep = ('annotations', 'shapes', 'title')
    per = {}
    for lab in labels:
        js = figs[lab].layout.to_plotly_json()
        per[lab] = {k: v for k, v in js.items() if k.startswith(('xaxis', 'yaxis')) or k in keep}
    axes = set().union(*(k for k in (set(p) for p in per.values())))
    axes = {k for k in axes if k.startswith(('xaxis', 'yaxis'))}
    buttons = []
    for i, lab in enumerate(labels):
        lay = {k: per[lab].get(k, [] if k != 'title' else {}) for k in keep}
        lay.update({k: v for k, v in per[lab].items() if k.startswith(('xaxis', 'yaxis'))})
        lay.update({f'{k}.visible': False for k in axes - set(per[lab])})
        buttons.append(dict(label=lab, method='update', args=[{'visible': [o == i for o in owner]}, lay]))
    out.update_layout(updatemenus=[dict(buttons=buttons, direction='down', showactive=True, active=0,
                                        x=0.0, xanchor='left', y=1.08, yanchor='bottom')])
    return out


def add_color_switcher(fig, color_fields, *, colorscales=None, clip=(1, 99), trace_index=2, ranges=None, ticks=None):
    # trace_index = index of the scatter you want to recolor
    # (0 = identity line, 1 = fit line, 2 = scatter)
    # ranges: {field: (cmin, cmax)} in place of the clip percentiles (a categorical field's full span);
    # ticks: {field: (tickvals, ticktext)} labels its colorbar (a categorical field's names)

    # restyle args live in an untyped layout dict, so plotly can't base64 these
    # the way it does trace arrays -- they serialize as literal JSON lists.
    # Rounding to 3 dp roughly halves the character count per element and is
    # invisible on a colorbar (4 color fields x 10k samples was ~600 kB/fig).
    color_fields = {k: np.round(_np(v, dtype=np.float64), 3) for k, v in color_fields.items()}
    cmins = {k: np.percentile(v, clip[0]) for k, v in color_fields.items()}
    cmaxs = {k: np.percentile(v, clip[1]) for k, v in color_fields.items()}
    for k, (lo, hi) in (ranges or {}).items():
        cmins[k], cmaxs[k] = float(lo), float(hi)
    ticks = ticks or {}

    if len(color_fields) == 1:
        # nothing to switch between: colour the trace directly, which both
        # renders coloured on open (a button has to be clicked first) and stays
        # a base64 trace array instead of a JSON list
        name, z = next(iter(color_fields.items()))
        fig.data[trace_index].marker.update(
            color=_np(z), cmin=cmins[name], cmax=cmaxs[name],
            colorscale=(colorscales or {}).get(name, "Viridis"),
            colorbar=dict(title=name))
        # legend moves inside the axes so it doesn't sit under the colorbar
        fig.update_layout(margin=dict(r=90),
                          legend=dict(x=0.01, y=0.99, xanchor='left', yanchor='top',
                                      bgcolor='rgba(255,255,255,0.6)'))
        return fig

    buttons = []
    for name, z in color_fields.items():
        buttons.append(dict(
            label=name,
            method="restyle",
            args=[
                {
                    "marker.color": [z.tolist()],
                    "marker.cmin": cmins[name],
                    "marker.cmax": cmaxs[name],
                    "marker.colorscale": (colorscales or {}).get(name, "Viridis"),
                    "marker.colorbar.title": name,
                    # None restores plotly's own ticks when switching away from a labelled field
                    "marker.colorbar.tickvals": [list(ticks[name][0])] if name in ticks else None,
                    "marker.colorbar.ticktext": [list(ticks[name][1])] if name in ticks else None,
                },
                [trace_index],  # IMPORTANT
            ],
        ))

    fig.update_layout(
        updatemenus=[dict(
            buttons=buttons,
            direction="down",
            x=1.05,
            y=1.0,
            showactive=True,
        )],
        margin=dict(r=120),
    )
    return fig


@torch.no_grad()
def conditional_eval_step(energy_function,
                          gfn_model,
                          discretizer,
                          init_state,
                          mol_batch,
                          mols_to_sample: int = 10,
                          sample_sgs=None

                          ):
    gfn_model.eval()
    # pick some molecules
    rands = np.random.choice(mol_batch.num_graphs, mols_to_sample, replace=False)
    mols_to_sample_list = [elem for i, elem in enumerate(mol_batch.to_data_list()) if i in rands]
    # ensure a clean batch
    samples_per_mol = len(init_state) // mols_to_sample
    init_state = init_state[:samples_per_mol * mols_to_sample]
    # instantiate batch to sample
    mol_batch = collate_data_list(mols_to_sample_list * samples_per_mol)
    cond_inds = torch.tensor([_ for _ in range(mols_to_sample)] * (samples_per_mol), dtype=torch.long)

    if sample_sgs is not None:
        sg_inds = torch.tensor(
            np.random.choice(sample_sgs, mols_to_sample),
            dtype=torch.long,
            device=mol_batch.device
        )
        sg_inds = sg_inds.repeat(samples_per_mol)
    else:
        sg_inds = None

    (flow_states, samples, log_r, log_Z, log_Z_lb,
     log_Z_learned, sample_batch, condition, log_pfs, log_pbs, log_flow,
     gauss_params, log_T_tensor) = sample_eval_fwd_trajs(
        init_state, gfn_model, discretizer, energy_function, mol_batch,
        sg_inds=sg_inds,
    )

    metrics = {}
    fig_dict = conditional_fwd_figs(
        log_flow,
        log_pbs,
        log_pfs,
        log_r,
        sample_batch.detach().cpu(),
        cond_inds,
        log_T_tensor,
    )

    adjust_fig_filesize(fig_dict)
    metrics.update(fig_dict)

    gfn_model.train()
    return metrics


def _parity_sets(train, others):
    """_tb_direction_figs' parity_sets over the training list's pooled backward stats and the held-out lists' ({name:
    pooled}), or None without held-out lists. log Z is spread to one value a row (an unconditional run pools it to one
    number)."""
    if not others:
        return None
    named = [('train', train)] + [(k, v) for k, v in others.items() if v]
    rows = lambda p: int(p['log_r'].reshape(-1).shape[0])
    flow = lambda p: torch.as_tensor(p['log_Z_learned']).reshape(-1).expand(rows(p)) if torch.as_tensor(
        p['log_Z_learned']).numel() == 1 else torch.as_tensor(p['log_Z_learned']).reshape(-1)
    opt = lambda k: (torch.cat([torch.as_tensor(p[k]).reshape(-1) for _, p in named])
                     if all(k in p for _, p in named) else None)
    return (torch.cat([p['log_r'].reshape(-1) for _, p in named]), torch.cat([p['log_pfs'] for _, p in named]),
            torch.cat([p['log_pbs'] for _, p in named]), torch.cat([flow(p) for _, p in named]),
            opt('condition_id'), opt('sg_ind'),
            torch.cat([torch.full((rows(p),), i) for i, (_, p) in enumerate(named)]), [k for k, _ in named])


def _tb_direction_figs(fig_dict, prefix, log_r, log_pfs, log_pbs, log_flow,
                       flow_states, cond_inds=None, sg_inds=None, skip=(), parity_sets=None):
    """parity_sets: (log_r, log_pfs, log_pbs, log_flow, cond_inds, sg_inds, set_inds, set_names) over several eval
    sets for the parity plot alone (the other figures read the arguments above)."""
    if parity_sets is None:
        fig_dict[f'{prefix} TB Parity Plot'], _ = flow_parity_plot(
            log_r, log_flow, log_pbs, log_pfs, cond_inds=cond_inds, sg_inds=sg_inds)
    else:
        lr, lpf, lpb, lf, ci, sgi, si, names = parity_sets
        fig_dict[f'{prefix} TB Parity Plot'], _ = flow_parity_plot(
            lr, lf, lpb, lpf, cond_inds=ci, sg_inds=sgi, set_inds=si, set_names=names)
    # _, fig_dict[f'{prefix} Pf Parity R Value'] = pf_parity_plot(
    #     log_pfs, log_pbs, log_r, log_flow)

    if f'{prefix} VG Error' not in skip:
        fig_dict[f'{prefix} VG Error'] = vargrad_error(log_r, log_pbs, log_pfs)

    if f'{prefix} TB Residual vs R' not in skip:
        tb_residual = torch.abs(log_r - log_flow - log_pfs.sum(-1) + log_pbs.sum(-1))
        fig_dict[f'{prefix} TB Residual vs R'] = xy_scatter_plot(
            log_r, tb_residual, 'Reward', 'TB Residual')

    if _has_trajectory(flow_states):
        fig_dict[f'{prefix} Lattice Latents Trajectories'] = visualize_latent_trajs(
            flow_states.detach().cpu().numpy(), 20, log_r.detach().cpu().numpy())


def eval_figs(fwd_stats,
              bwd_stats,
              sample_batch,
              prior_latent_params,
              energy_function,
              metrics,
              temperature_conditioning: bool = False,
              anchor_latents=None,
              domain_figs=None,
              chart='latent',
              fd_groups=None,
              skip=(),
              bwd_sets=None,
              ):
    """chart: the coordinates of prior_latent_params and anchor_latents (energy_config.crystal_coordinates); the
    samples are read in the same chart for 'Lattice Latents Distribution' ('latent': latent_params; 'fd': the run's
    own FD chart rows s in [-1, 1], each draw's fd_state, else energy_function.fd_rows_of. Not mxtaltools'
    fd_chart_coordinates, which charts at the trainer's latent length box, so its cell-length rows are other
    coordinates than the reference's).
    fd_groups: on an FD run over several space groups, dict(layout=energies/fd_coordinates.py::FDSlotLayout,
    ref=[N] space group of each prior_latent_params row, aux=[M] of each anchor_latents row or None): the figure is drawn
    once per group of the samples ('Lattice Latents Distribution sg<g>'), each group's rows in its own chart.
    skip: figure names not built (the crystal trainer passes publish_names.UNBUILT_FIGURES, the figures it does not
    publish).
    bwd_sets: {name: pooled backward stats} of the held-out backward eval lists; the backward parity plot then draws
    bwd_stats (the training list) and every set together, coloured by set."""
    fig_dict = {}  # todo add tb GP fig & binned residuals

    log_r = fwd_stats['log_r']
    with fig_guard('Boltzmann Fit'):
        fig_dict['Boltzmann Fit'], metrics['Boltzmann Temp Estimate'] = boltzmann_fig(log_r)

    # --- per-direction TB diagnostics ---
    with fig_guard('Forward TB diagnostics'):
        _tb_direction_figs(
            fig_dict, 'Forward',
            log_r=fwd_stats['log_r'],
            log_pfs=fwd_stats['log_pfs'],
            log_pbs=fwd_stats['log_pbs'],
            log_flow=fwd_stats['log_Z_learned'],
            flow_states=fwd_stats['flow_states'],
            cond_inds=fwd_stats.get('condition_id'),
            sg_inds=getattr(sample_batch, 'sg_ind', None),
            skip=skip,
        )
    with fig_guard('Backward TB diagnostics'):
        _tb_direction_figs(
            fig_dict, 'Backward',
            log_r=bwd_stats['log_r'],
            log_pfs=bwd_stats['log_pfs'],
            log_pbs=bwd_stats['log_pbs'],
            log_flow=bwd_stats['log_Z_learned'],  # constant log Z stands in for per-state flow
            flow_states=bwd_stats['flow_states'],
            cond_inds=bwd_stats.get('condition_id'),
            sg_inds=bwd_stats.get('sg_ind'),
            skip=skip,
            parity_sets=_parity_sets(bwd_stats, bwd_sets),
        )

    with fig_guard('Fwd traj params'):
        log_traj_params(
            fwd_stats['means_f'], fwd_stats['logvars_f'], fig_dict,
            fwd_stats['flow_states'], fwd_stats['means_b'],
            fwd_stats['logvars_b'], prefix='Fwd')
    with fig_guard('Bwd traj params'):
        log_traj_params(
            bwd_stats['means_f'], bwd_stats['logvars_f'], fig_dict,
            bwd_stats['flow_states'], bwd_stats['means_b'],
            bwd_stats['logvars_b'], prefix='Bwd')

    # THE DOMAIN'S OWN FIGURES. Everything above this line is TB diagnostics and is
    # domain-agnostic; everything below it reads a crystal cell. `domain_figs` is how a
    # non-crystal route substitutes its own -- the block below is the crystal
    # implementation, kept here and passed in by Modeller so crystal runs are unchanged.
    # It is NOT optional-with-a-silent-skip: a route that supplies nothing still gets the
    # crystal block and its fig_guard failure, because silently emitting no domain figure
    # is how a run looks healthy while showing nothing about its own samples.
    if domain_figs is not None:
        domain_figs(fig_dict, sample_batch, prior_latent_params, anchor_latents)
        if temperature_conditioning:
            with fig_guard('Z vs T'):
                fig_dict['Z vs T'] = Z_vs_T(fwd_stats)
        return fig_dict, metrics

    # prefer the rescaled mol_energy (matches the actual loss scale) over the
    # bare energy_function attribute, which is only correct for toy (non
    # lj-rescaled) energy functions that never set mol_energy
    scaled_energy = getattr(sample_batch, 'mol_energy', None)
    if scaled_energy is None:
        scaled_energy = sample_batch[energy_function]

    with fig_guard('Lattice Latents Distribution'):
        # gauge_fix follows the route: on toys every latent dim is real, and
        # re-pinning the samples' free axes here made the figure show delta
        # functions the prior does not contain (P1, toy_wk_aug24 2026-08-24) --
        # the very artifact that surfaced the target-pinning bug upstream.
        from energies.molecular_crystal import is_crystal_energy
        rows = None
        if chart == 'fd':
            rows = getattr(sample_batch, 'fd_state', None)
            if rows is None:
                rows = energy_function.fd_rows_of(sample_batch)
        if fd_groups is None:
            fig_dict['Lattice Latents Distribution'] = sample_batch.plot_batch_cell_params(
                space=chart, ref_dist=prior_latent_params, quantiles=[0.1],
                show=False, return_fig=True, override_energy=scaled_energy,
                gauge_fix_free_axes=is_crystal_energy(energy_function),
                aux_dists=[anchor_latents] if anchor_latents is not None else None, samples=rows)
        else:
            layout = fd_groups['layout']
            rows = torch.as_tensor(rows).reshape(sample_batch.num_graphs, -1)
            sgs = torch.as_tensor(sample_batch.sg_ind).reshape(-1).cpu()
            ref_sg = torch.as_tensor(fd_groups['ref']).reshape(-1).cpu()
            aux_sg = fd_groups.get('aux')
            ref = torch.as_tensor(prior_latent_params).cpu()
            per_group = {}
            for g in sorted(set(sgs.tolist())):
                sel = torch.nonzero(sgs == g).flatten()
                aux = None
                if anchor_latents is not None and aux_sg is not None:
                    a_rows = torch.as_tensor(aux_sg).reshape(-1).cpu() == g
                    if bool(a_rows.any()):
                        aux = [layout.unpack(g, torch.as_tensor(anchor_latents)[a_rows]).numpy()]
                sub = sample_batch.subsample_new_batch(sel)
                per_group[f'sg{g}'] = sub.plot_batch_cell_params(
                    space=chart, ref_dist=layout.unpack(g, ref[ref_sg == g]).numpy(), quantiles=[0.1],
                    show=False, return_fig=True, override_energy=scaled_energy[sel],
                    gauge_fix_free_axes=is_crystal_energy(energy_function), aux_dists=aux,
                    samples=layout.unpack(g, rows[sel].cpu()))
            fig_dict['Lattice Latents Distribution'] = group_dropdown_figure(per_group)
    if 'Sample Scatter' not in skip:
        with fig_guard('Sample Scatter'):
            # subsampled: the funnel is a density scatter and reads the same at 2k
            # points as at the full eval batch, but plotly serializes every marker
            # (this was the single heaviest figure in the run, ~235 KB)
            n = sample_batch.num_graphs
            if n > FUNNEL_MAX_POINTS:
                idx = torch.randperm(n, device=scaled_energy.device)[:FUNNEL_MAX_POINTS]
                scatter_batch = sample_batch.subsample_new_batch(idx)
                scatter_energy = scaled_energy[idx]
            else:
                scatter_batch, scatter_energy = sample_batch, scaled_energy
            fig_dict['Sample Scatter'] = scatter_batch.plot_batch_density_funnel(
                show=False, return_fig=True, override_energy=scatter_energy)

    if temperature_conditioning:
        with fig_guard('Z vs T'):
            fig_dict['Z vs T'] = Z_vs_T(fwd_stats)

    return fig_dict, metrics


def Z_vs_T(fwd_stats):

    log_T = np.asarray(fwd_stats['log_T_tensor'])
    log_Z = np.asarray(fwd_stats['log_flow'][:, 0])

    # sort so any line/markers read left-to-right
    order = np.argsort(log_T)
    log_T, log_Z = log_T[order], log_Z[order]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=log_T, y=log_Z, mode="markers",
        marker=dict(
            size=5, color=log_Z, colorscale="Tealgrn", showscale=False,
            line=dict(width=0), opacity=0.85,
        ),
        name="learned log Z",
        hovertemplate="log T = %{x:.3f}<br>log Z = %{y:.3f}<extra></extra>",
    ))

    fig.update_layout(
        template="plotly_white",
        title=dict(text="Learned log Z vs temperature", font=dict(size=18), x=0.02, xanchor="left"),
        xaxis=dict(title="log T", showgrid=True, gridcolor="rgba(0,0,0,0.06)", zeroline=False,
                   ticks="outside", ticklen=4, tickcolor="rgba(0,0,0,0.3)"),
        yaxis=dict(title="log Z", showgrid=True, gridcolor="rgba(0,0,0,0.06)", zeroline=False,
                   ticks="outside", ticklen=4, tickcolor="rgba(0,0,0,0.3)"),
        font=dict(family="Inter, system-ui, sans-serif", size=13, color="#2a2a2a"),
        width=720, height=560,
        plot_bgcolor="white", paper_bgcolor="white",
        showlegend=False,
    )
    return fig

def _decode_condition_ids(cid, energy_function):
    """
    Invert condition_samples()'s mixed-radix condition_id
    (mol_id * n_sg * n_zp + sg_local * n_zp + zp_local) back into
    (mol_id, SG symbol-index, Z') arrays for hover labels / heatmap axes.
    Returns None for energy functions without the SG/Z' condition library
    (toy energies), in which case callers fall back to raw cid labels.
    """
    n_sg = getattr(energy_function, 'n_sg', None)
    n_zp = getattr(energy_function, 'n_zp', None)
    if not n_sg or not n_zp:
        return None
    # THE SAME GUARD, FINISHED. n_sg/n_zp default to 1 on a conformer energy, so the check
    # above passes and the two LIBRARIES below -- which only a crystal energy has -- were
    # then read unguarded. The result was an AttributeError on every figure period of every
    # conformer run: non-fatal, so the run continued, but a traceback per eval is where a
    # real one goes unnoticed.
    sg_lib = getattr(energy_function, 'space_groups', None)
    zp_lib = getattr(energy_function, 'z_primes', None)
    if sg_lib is None or zp_lib is None:
        return None
    n_combos = n_sg * n_zp
    mol = cid // n_combos
    sg_local = (cid % n_combos) // n_zp
    zp_local = cid % n_zp
    return mol, np.asarray(sg_lib)[sg_local], np.asarray(zp_lib)[zp_local]


# per-condition scatter diagnostics (splom + Z-calibration funnel) are off by
# default -- see the note inside condition_tracker_figs
CONDITION_SCATTER_FIGS = False


def condition_tracker_figs(tracker, energy_function, current_step, worst_quantile=None):
    """
    Per-condition diagnostic figures built ENTIRELY from ConditionLogZTracker's
    persistent running statistics -- no sampling, no forward energy calls -- so
    they're free to log on figs cadence regardless of energy-function cost.
    They replace squinting at wandb's per-condition 1D time series with direct
    cross-sections of the whole condition library at the current step.

    The histogram panel is the set of distributions the CONDITIONAL GATES take
    their quantiles of, in nats:
      cond_tb_err  total quality of fit, sqrt(z_bias_ema^2 + Var(log w))
      z_grad_ema   clipped signed residual = the per-condition dL/dZ ruler
      z_bias_ema   the same, unclipped (moves when a condition is > clip_beta off)
      std(log w)   the spread half of that same square
      delta        bwd_level_ema - fwd_level_ema, the z_match level handoff
    Read tb_err against z_grad/z_bias to split spread (only policy work shrinks
    it) from Z miscalibration (Z training shrinks it) -- they are the exact
    additive parts of one square. `worst_quantile` (conditional_worst_quantile)
    draws each gate's own bar onto its distribution, so a gate that is not
    moving can be read as "one blown condition in the tail" vs "the whole
    library sits beyond the bar". The CONDITION_SCATTER_FIGS-gated calibration
    scatter makes the spread/level split explicit per condition.
    """
    valid = ~torch.isnan(tracker.ema_logw)
    n_visited = int(valid.sum().item())
    if n_visited < 2:
        return {}

    cid = torch.arange(tracker.library_size)[valid].numpy()
    ema_logw = tracker.ema_logw[valid].cpu().numpy()
    z_gap = (tracker.ema_log_z_emp - tracker.ema_logw)[valid].cpu().numpy()
    logw_std = np.sqrt(
        (tracker.ema_logw_sq - tracker.ema_logw ** 2).clamp(min=0.0)[valid].cpu().numpy())
    best_energy = tracker.best_energy[valid].cpu().numpy().copy()
    best_energy[~np.isfinite(best_energy)] = np.nan  # visited via logw but no energy recorded yet
    tb_err = tracker.cond_tb_err[valid].cpu().numpy()
    z_grad = tracker.z_grad_ema[valid].cpu().numpy()
    z_bias = tracker.z_bias_ema[valid].cpu().numpy()
    log_count = np.log10(1.0 + tracker.count[valid].float().cpu().numpy())
    # level-matching gap on its OWN mask: the two per-mode level streams are fed
    # from their loss paths regardless of the do_update gating behind ema_logw,
    # so `valid` is the wrong mask for them (a condition can be characterized on
    # both streams with no ema_logw yet, and vice versa).
    delta = (tracker.bwd_level_ema - tracker.fwd_level_ema).cpu().numpy()

    decoded = _decode_condition_ids(cid, energy_function)

    fig_dict = {}
    n_trusted = int((tracker.count[valid] >= tracker.min_visits).sum().item())
    nbins = int(min(64, max(10, n_visited // 5)))

    # --- 1: cross-sectional histograms over the condition library ---
    # Row 1 is the TB-residual decomposition (total / clipped level / unclipped
    # level / spread), row 2 the levels themselves and the target. Visit-count
    # and staleness panels were dropped: the trusted/visited counts in the title
    # carry the coverage question, and the per-condition counts are already
    # native wandb histograms.
    #
    # strictly-positive metrics are log10'd: their per-condition spreads are
    # heavy-tailed (z_gap spans orders of magnitude), so linear bins put all
    # the structure in one bar. Non-positive entries (e.g. exact-zero gap on
    # a single-visit condition) go -inf and are dropped by the finite filter.
    #
    # `bar` is the gate's own quantile for the gated distributions, drawn as a
    # vline (mirrored for the signed ones -- the gates read |x|) and set in the
    # SAME units as the panel. None = not gated / gate still cold.
    q = worst_quantile
    with np.errstate(divide='ignore', invalid='ignore'):
        # `or None` on the 0.0-when-cold convention worst_tb_err/worst_z_grad
        # return before any condition is characterized -- a bar at exactly 0 is
        # the absence of a reading, not a tight one
        tb_bar = (tracker.worst_tb_err(q) or None) if q is not None else None
        z_grad_bar = (tracker.worst_z_grad(q) or None) if q is not None else None
        delta_bar = tracker.delta_stats(q)['worst'] if q is not None else None
        hist_metrics = [
            ('log10 cond_tb_err (RMS TB resid)', np.log10(tb_err),
             np.log10(tb_bar) if tb_bar else None, False),
            ('signed z_grad EMA (clipped dL/dZ)', z_grad, z_grad_bar, True),
            ('signed Z bias EMA (unclipped)', z_bias, None, False),
            ('log10 std(log w)', np.log10(logw_std), None, False),
            ('delta = bwd - fwd level', delta, delta_bar, True),
            ('log10 z_gap (emp - jensen)', np.log10(z_gap), None, False),
            ('ema_logw (Z target)', ema_logw, None, False),
            ('best energy', best_energy, None, False),
        ]
    # Each panel is binned over the BULK of its distribution (_central_window),
    # not its min..max. Over a large library a handful of conditions sit far
    # outside the rest -- best energy is a running minimum, so one deep draw
    # holds its condition there for the rest of the run -- and min..max bins
    # then put the whole library in a few bars under an axis that never moves.
    # What the window leaves out is counted in the panel title with the extreme
    # it reaches, so a tail reads as a number rather than as an invisible bar.
    #
    # A gate bar is drawn only where it falls among the conditions, and is then
    # always inside the window. The mirrored bar of a signed panel whose
    # conditions all sit on one side (delta on a run where every level gap is
    # positive) marks nothing, and plotly's autorange includes shapes, so
    # drawing it stretched the axis across an empty half.
    panels = []
    for name, arr, bar, symmetric in hist_metrics:
        finite = arr[np.isfinite(arr)]
        bars = ()
        if bar is not None and np.isfinite(bar) and finite.size:
            bars = tuple(x for x in ((bar, -bar) if symmetric else (bar,))
                         if finite.min() <= x <= finite.max())
        window = _central_window(finite, keep=bars)
        if window is not None:
            n_below, n_above = int((finite < window[0]).sum()), int((finite > window[1]).sum())
            cropped = ([f'{n_below} below, to {finite.min():.3g}'] if n_below else []) + \
                      ([f'{n_above} above, to {finite.max():.3g}'] if n_above else [])
            if cropped:
                name += f"<br><sup>{'; '.join(cropped)}</sup>"
        panels.append((name, arr, bars, window))
    fig = make_subplots(rows=2, cols=4, subplot_titles=[p[0] for p in panels])
    for i, (name, arr, bars, window) in enumerate(panels):
        row, col = i // 4 + 1, i % 4 + 1
        fig.add_trace(
            _hist_bar(arr, nbins=nbins, bin_range=window, showlegend=False,
                      marker_color='#3f7fbf'),
            row=row, col=col)
        for x in bars:
            fig.add_vline(x=x, row=row, col=col,
                          line=dict(color='#c0392b', dash='dash', width=1))
    # four panels across: the default 16 px titles run into their neighbours
    fig.update_annotations(font_size=13)
    title = (f'Per-condition tracker stats, step {current_step} '
             f'({n_visited} visited, {n_trusted} trusted)')
    if q is not None:
        title += f' -- dashed: gate quantile q={q}'
    fig.update_layout(template='plotly_white', width=1100, height=560, bargap=0, title=title)
    fig_dict['Condition Tracker Histograms'] = fig

    # --- 2 & 3 (disabled): correlation splom and Z-calibration scatter.
    # Early runs showed no actionable structure in either, and per-condition
    # scatters are the heaviest figures here (one marker per condition x 5
    # dims), so they're off by default to keep uploads small. Flip on when
    # hunting for cross-metric correlations.
    if CONDITION_SCATTER_FIGS:
        if decoded is not None:
            mol, sgs, zps = decoded
            hover = [f"cid {c} | mol {m} | SG {s} | Z'={z}"
                     for c, m, s, z in zip(cid, mol, sgs, zps)]
        else:
            hover = [f"cid {c}" for c in cid]

        # pairwise correlations (scatter matrix), colored by signed Z bias
        color = z_bias if np.isfinite(z_bias).any() else z_gap
        cscale = float(np.nanpercentile(np.abs(color), 99)) if np.isfinite(color).any() else 1.0
        fig = go.Figure(go.Splom(
            dimensions=[dict(label=name, values=vals) for name, vals in [
                ('z_gap', z_gap),
                ('std(log w)', logw_std),
                ('best energy', best_energy),
                ('cond_tb_err', tb_err),
                ('log10 visits', log_count),
            ]],
            text=hover,
            marker=dict(size=4, color=color, colorscale='RdBu', cmin=-cscale, cmax=cscale,
                        showscale=True, colorbar=dict(title='Z bias'), opacity=0.7,
                        line=dict(width=0)),
            diagonal_visible=False, showupperhalf=False,
        ))
        fig.update_layout(template='plotly_white', width=900, height=900,
                          title='Per-condition metric correlations')
        fig_dict['Condition Metric Correlations'] = fig

        # Z calibration -- spread vs bias decomposition: points hugging the
        # +-y=x guides: the residual IS the bias (Z genuinely lags; Z training
        # fixes it). Points near y=0 with large x: residual is spread of log w
        # (only policy work shrinks it).
        calib_mask = np.isfinite(tb_err) & np.isfinite(z_bias)
        if calib_mask.sum() >= 2:
            lim = float(np.nanmax(tb_err[calib_mask])) * 1.05 + 1e-6
            fig = go.Figure()
            for sign in (1.0, -1.0):
                fig.add_trace(go.Scatter(
                    x=[0, lim], y=[0, sign * lim], mode='lines',
                    line=dict(color='gray', dash='dash', width=1), showlegend=False))
            fig.add_trace(go.Scatter(
                x=tb_err[calib_mask], y=z_bias[calib_mask], mode='markers',
                text=[h for h, m in zip(hover, calib_mask) if m],
                marker=dict(size=5, color=log_count[calib_mask], colorscale='Viridis',
                            showscale=True, colorbar=dict(title='log10 visits'), opacity=0.8),
                hovertemplate='%{text}<br>resid=%{x:.3f}<br>bias=%{y:.3f}<extra></extra>',
                showlegend=False))
            fig.update_layout(
                template='plotly_white', width=720, height=560,
                title='Per-condition Z calibration: spread-limited (y~0) vs Z-lag (y~+-x)',
                xaxis_title='|log w - log Z| EMA (TB resid)',
                yaxis_title='signed mean(log w - log Z) EMA (Z bias)')
            fig_dict['Condition Z Calibration'] = fig

    # --- 4: metric map over the (SG/Z' combo) x molecule grid, with a metric
    # dropdown. Unvisited conditions render as blank cells, making per-
    # condition sparsity directly visible.
    if decoded is not None:
        n_sg, n_zp = energy_function.n_sg, energy_function.n_zp
        n_combos = n_sg * n_zp
        n_mols = tracker.library_size // n_combos
        if n_mols * n_combos == tracker.library_size and n_mols <= 2048:
            def to_grid(vec):
                full = np.full(tracker.library_size, np.nan, dtype=np.float64)
                full[cid] = vec
                # rounded so the 6 dropdown grids serialize compactly (full
                # float64 repr triples the JSON size for no visual gain)
                return np.round(full.reshape(n_mols, n_combos).T, 4)  # rows: SG/Z' combo, cols: mol

            combo_labels = [f"SG {sg} Z'={zp}"
                            for sg in energy_function.space_groups
                            for zp in energy_function.z_primes]
            map_metrics = [
                ('z_gap', z_gap, 'Viridis'),
                ('std(log w)', logw_std, 'Viridis'),
                ('best energy', best_energy, 'Viridis'),
                ('cond_tb_err', tb_err, 'Viridis'),
                ('Z bias', z_bias, 'RdBu'),
                ('log10 visits', log_count, 'Viridis'),
            ]
            buttons = []
            for name, vec, cs in map_metrics:
                grid = to_grid(vec)
                if np.isfinite(grid).any():
                    lo, hi = (float(np.nanpercentile(grid, 1)), float(np.nanpercentile(grid, 99)))
                    if name == 'Z bias':  # symmetric range so the diverging scale is centered
                        hi = max(abs(lo), abs(hi))
                        lo = -hi
                else:
                    lo, hi = 0.0, 1.0
                buttons.append(dict(
                    label=name, method='restyle',
                    args=[{'z': [grid.tolist()], 'zmin': lo, 'zmax': hi,
                           'colorscale': cs, 'colorbar.title.text': name}, [0]]))
            first_name, first_vec, first_cs = map_metrics[0]
            first_grid = to_grid(first_vec)
            # fig = go.Figure(go.Heatmap(
            #     z=first_grid, y=combo_labels, colorscale=first_cs,
            #     zmin=buttons[0]['args'][0]['zmin'], zmax=buttons[0]['args'][0]['zmax'],
            #     colorbar=dict(title=first_name),
            #     hovertemplate="mol %{x} | %{y}<br>%{z:.3f}<extra></extra>"))
            # fig.update_layout(
            #     template='plotly_white', width=max(720, min(1400, 40 + 6 * n_mols)), height=200 + 24 * n_combos,
            #     title='Per-condition metric map (blank = unvisited)',
            #     xaxis_title='molecule index', yaxis_title='condition combo',
            #     updatemenus=[dict(buttons=buttons, direction='down', x=1.02, y=1.15, showactive=True)])
            # fig_dict['Condition Metric Map'] = fig

    return fig_dict


def _has_trajectory(flow_states):
    """More than one step between the initial and terminal states. A one-step policy (model.kind nf) has none: its
    per-step Gaussian parameters, step sizes and trajectory traces are each one point, so their figures are not drawn."""
    return flow_states is not None and flow_states.ndim >= 2 and int(flow_states.shape[1]) > 2


def log_traj_params(means_f, vars_f, fig_dict,
                    flow_states,
                    means_b, vars_b, prefix: str):
    if not _has_trajectory(flow_states):
        return
    fig_dict[f'{prefix} Gauss Params'] = mean_var_fig(vars_f, means_f,
                                                              vars_b, means_b)
    fig_dict[f'{prefix} Traj Mean Step Sizes'] = mean_flow_step_sizes(flow_states)


def mean_var_fig(logvars_f, means_f, logvars_b, means_b):
    fig = make_subplots(rows=2, cols=1)
    fig.add_scatter(y=np.nan_to_num(torch.exp(logvars_f).mean(0).cpu().detach().numpy()), name='Pf Var', row=2, col=1)
    fig.add_scatter(y=np.nan_to_num(means_f.abs().mean(0).cpu().detach().numpy()), name='Pf Mean', row=1, col=1)
    fig.add_scatter(y=np.nan_to_num(torch.exp(logvars_b).mean(0).cpu().detach().numpy()), name='Pb Var', row=2, col=1)
    fig.add_scatter(y=np.nan_to_num(means_b.abs().mean(0).cpu().detach().numpy()), name='Pb Mean', row=1, col=1)
    fig.update_layout(xaxis2_title='Trajectory Step')
    return fig


def log_buffer_kld(cell_klds, metrics, latent_klds):
    lattice_features = ['cell_a', 'cell_b', 'cell_c',
                        'cell_alpha', 'cell_beta', 'cell_gamma',
                        'aunit_x', 'aunit_y', 'aunit_z',
                        'orientation_1', 'orientation_2', 'orientation_3']
    if len(cell_klds) == len(lattice_features):
        for ind, feat in enumerate(lattice_features):
            metrics[f'{feat} Cell KLD'] = cell_klds[ind]
            metrics[f'{feat} Latent KLD'] = latent_klds[ind]
        metrics['Mean Cell KLD'] = np.mean(cell_klds)
        metrics['Mean Latent KLD'] = np.mean(latent_klds)
        metrics['Max Cell KLD'] = np.max(cell_klds)
        metrics['Max Latent KLD'] = np.max(latent_klds)


def known_mode_coverage(energy_function, fig_dict, std_cell_params):
    # for some toy problems, we save the solution in the energy function
    known_modes = energy_function.crystal_modes.detach().cpu().numpy() if hasattr(energy_function, 'modes') else None
    if known_modes is not None:
        known_modes_std = energy_function.modes.detach().cpu()
        dists = torch.cdist(std_cell_params.cpu().detach().float(), known_modes_std.float())
        nearest_sample = dists.amin(0)
        cutoff = 1
        fig_dict['Mode Coverage'] = np.mean(nearest_sample.numpy() < cutoff)

        # Gaussian kernel: soft coverage
        sigma = 1.0  # can tune this
        kernel_vals = torch.exp(-0.5 * (dists / sigma) ** 2)  # [num_generated, num_modes]

        # Reduce over generated samples (axis=0) to get "best coverage" per mode
        coverage_per_mode = kernel_vals.max(dim=0).values  # [num_modes]

        fig_dict['Soft Mode Coverage'] = coverage_per_mode.mean()


def conditional_fwd_figs(log_flow, log_pbs, log_pfs, log_r,
                         sample_batch, cond_inds,
                         log_T_tensor):
    fig_dict = {}
    fig_dict['Conditional TB Parity Plot'], _ = conditional_flow_parity_plot(log_r, log_flow, log_pbs, log_pfs,
                                                                             cond_inds)
    fig_dict['Conditional VG Error'] = conditional_vargrad_error(log_r, log_pbs,
                                                                 log_pfs, cond_inds)

    # todo re-add molwise conditioning / flagging with cond_inds
    fig_dict['Conditional Lattice Features Distribution'] = sample_batch.plot_batch_cell_params(
        split_by_sg=True, split_by_zp=True, space='real', show=False, return_fig=True
    )
    fig_dict['Conditional Lattice Latents Distribution'] = sample_batch.plot_batch_cell_params(
        split_by_sg=True, split_by_zp=True, space='latent', show=False, return_fig=True
    )
    fig_dict['Conditional Sample Scatter'] = sample_batch.plot_batch_density_funnel(
        split_by_sg=True, show=False, return_fig=True)

    return fig_dict


def boltzmann_fig(log_r):
    energies = -log_r
    # === Input energies ===
    energies_np = energies.detach().cpu().numpy() if isinstance(energies, torch.Tensor) else energies

    # === Trim to the bulk before binning ===
    quantile_cutoff = 0.99
    energy_cutoff = np.quantile(energies_np, quantile_cutoff)
    bulk = energies_np[energies_np <= energy_cutoff]
    n_excluded = energies_np.size - bulk.size
    if bulk.size < 2 or bulk.min() == bulk.max():
        # Degenerate bulk (tiny batch or near-constant energies) -- bin everything.
        bulk = energies_np
        n_excluded = 0

    # === Histogram over the bulk only, so outliers cannot stretch the bins ===
    hist_y, hist_x = np.histogram(bulk, bins=50, density=True)
    bin_centers = 0.5 * (hist_x[1:] + hist_x[:-1])
    nonzero = hist_y > 0

    x_fit = bin_centers[nonzero]
    log_y = np.log(hist_y[nonzero])

    # === Linear fit to log P(E) ≈ -βE + const
    try:
        slope, intercept, _, _, _ = linregress(x_fit, log_y)
    except:
        slope, intercept = 1, 1
    beta_est = -slope

    log_fit = slope * bin_centers + intercept

    # === Single log-space panel
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x_fit, y=log_y,
        mode='markers+lines', name='log Histogram',
        marker=dict(size=5), line=dict(width=2)
    ))

    fig.add_trace(go.Scatter(
        x=bin_centers, y=log_fit,
        mode='lines', name=f'Linear Fit (β ≈ {beta_est:.2f})',
        line=dict(dash='dot', width=2)
    ))

    if n_excluded > 0:
        fig.add_annotation(
            xref='paper', yref='paper', x=0.99, y=0.99,
            xanchor='right', yanchor='top', showarrow=False,
            text=(f'{n_excluded} sample(s) above q{quantile_cutoff:.2f} '
                  f'cutoff {energy_cutoff:.3g} not shown '
                  f'(max E = {energies_np.max():.3g})'),
            font=dict(size=11, color='gray')
        )

    fig.update_layout(
        template='plotly_white',
        xaxis_title='Energy',
        yaxis_title='log P(E)',
    )

    return fig, 1 / beta_est


def cluster_hist_fig(cluster_ind):
    uniques, counts = np.unique(cluster_ind, return_counts=True)
    fig = go.Figure()
    fig.add_bar(x=uniques, y=counts)
    fig.update_layout(xaxis_title='Cluster Ind', yaxis_title='Cluster Size')
    return fig


def embed_samples(ref_samples, ref_rewards, samples, sample_rewards, max_ref_samples: int, temperature: float = 0.1):
    """
    Cluster samples via agglomerative clustering
    Also, embed them in PC space
    :param ref_samples:
    :param ref_rewards:
    :param samples:
    :param sample_rewards:
    :return:
    """

    if ref_samples is not None:
        if len(ref_samples) > max_ref_samples:
            ref_rewards, ref_samples = subsample_batch(ref_rewards, ref_samples, max_ref_samples, temperature)

        samples_to_fit = np.concatenate([ref_samples, samples])
        energies_to_fit = -np.concatenate([ref_rewards, sample_rewards])
    else:
        samples_to_fit = samples
        energies_to_fit = -sample_rewards

    # embed the mixed reference + sampled distribution
    # todo cluster replace by agglomerative, but keep viz in umap
    # todo write a beautiful clustering module
    umap_model = UMAP(n_components=2, n_neighbors=30, min_dist=0.1)
    sample_embedding = umap_model.fit_transform(samples_to_fit)

    # fit energy-weighted 2D gaussian kde on the UMAP data
    beta = 0.001
    weights = np.exp(-beta * (energies_to_fit - np.min(energies_to_fit)))  # stabilize exponent
    weights /= weights.sum()
    kde = gaussian_kde(sample_embedding.T, weights=weights, bw_method='scott')

    # Evaluate KDE on a 2D grid
    grid_size = 300
    x_min, y_min = sample_embedding.min(axis=0)
    x_max, y_max = sample_embedding.max(axis=0)
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, grid_size),
                         np.linspace(y_min, y_max, grid_size))
    grid_coords = np.vstack([xx.ravel(), yy.ravel()])
    density = kde(grid_coords).reshape(grid_size, grid_size)

    # Smooth for better watershed behavior
    density_smooth = gaussian_filter(density, sigma=1)
    density_inverted = -density_smooth  # so basins are valleys

    # -------------
    # Step 3: Watershed
    # -------------
    min_kde_range = 2  # np.sqrt(grid_size**2 / 500)  # to stuff M evenly spaced clusters
    peaks = peak_local_max(density_smooth, min_distance=int(min_kde_range), exclude_border=False)
    markers = np.zeros_like(density_smooth, dtype=int)
    for i, (x, y) in enumerate(peaks):
        markers[x, y] = i + 1  # watershed marker labels must be >0

    labels = watershed(density_inverted, markers=markers)

    # -------------
    # Step 4: Assign samples to regions
    # -------------
    # Build tree from grid to map each point to a label
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    label_flat = labels.ravel()
    tree = KDTree(grid_points)
    _, idx = tree.query(sample_embedding, k=1)
    cluster_assignments = label_flat[idx]

    unique_clusters = np.unique(cluster_assignments)
    anchor_inds = np.zeros(len(peaks), dtype=np.int32)
    for ind, clu in enumerate(unique_clusters):
        good_inds = np.argwhere(cluster_assignments == clu).flatten()
        ii = np.argmin(energies_to_fit[good_inds]).flatten()
        anchor_inds[ind] = good_inds[ii]

    return (sample_embedding[-len(samples):],
            sample_embedding[anchor_inds],
            samples_to_fit[anchor_inds],
            cluster_assignments[-len(samples):],
            energies_to_fit[anchor_inds],
            -sample_rewards,
            cluster_assignments[:-len(samples)],
            labels,
            (x_min, x_max, y_min, y_max))


def subsample_batch(ref_rewards, ref_samples, sample_size, temperature):  # todo replace this with our overlap method
    dists = cdist(ref_samples, ref_samples) + np.eye(len(ref_samples)) * 100
    closest_neighbor = np.amin(dists, axis=1)
    weight_rew = ref_rewards + closest_neighbor ** 2  # reward distinct samples
    weights = np.exp((weight_rew - weight_rew.max()) / temperature) + 1e-2
    weights /= weights.sum()
    inds_to_keep = np.random.choice(len(ref_samples), sample_size, replace=False, p=weights)
    ref_samples = ref_samples[inds_to_keep]
    ref_rewards = ref_rewards[inds_to_keep]
    return ref_rewards, ref_samples


"""
#possible alternative workflow

import numpy as np
import umap
from scipy.stats import gaussian_kde
from scipy.ndimage import gaussian_filter
from skimage.feature import peak_local_max
from skimage.morphology import label
from skimage.segmentation import watershed
from sklearn.neighbors import KDTree
import plotly.express as px


"""


def voronoi_finite_polygons_2d(vor, radius=None):
    """
    Reconstruct infinite Voronoi regions into finite polygons.

    Code adapted from:
    https://gist.github.com/pv/8036995
    """
    if vor.points.shape[1] != 2:
        raise ValueError("Requires 2D input")

    new_regions = []
    new_vertices = vor.vertices.tolist()

    center = vor.points.mean(axis=0)
    if radius is None:
        radius = np.ptp(vor.points) * 2  # large enough

    # Map ridge points to ridges
    all_ridges = {}
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
        all_ridges.setdefault(p1, []).append((p2, v1, v2))
        all_ridges.setdefault(p2, []).append((p1, v1, v2))

    for p1, region_index in enumerate(vor.point_region):
        region = vor.regions[region_index]
        if -1 not in region:
            # Finite region
            new_regions.append([vor.vertices[i] for i in region])
            continue

        ridges = all_ridges[p1]
        new_region = []
        for p2, v1, v2 in ridges:
            if v2 < 0:
                v1, v2 = v2, v1
            if v1 >= 0 and v2 >= 0:
                # both vertices are finite
                new_region.append(vor.vertices[v2].tolist())
                continue

            # Compute the missing endpoint of an infinite ridge
            t = vor.points[p2] - vor.points[p1]  # tangent
            t /= np.linalg.norm(t)
            n = np.array([-t[1], t[0]])  # normal

            midpoint = vor.points[[p1, p2]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, n)) * n
            far_point = vor.vertices[v2] + direction * radius

            new_vertices.append(far_point.tolist())
            new_region.append(vor.vertices[v2].tolist())
            new_region.append(far_point.tolist())

        # Order region vertices
        vs = np.array(new_region)
        c = vs.mean(axis=0)
        angles = np.arctan2(vs[:, 1] - c[1], vs[:, 0] - c[0])
        new_region = vs[np.argsort(angles)]

        new_regions.append(new_region)

    return new_regions


def cluster_fig(sample_embedding, anchor_embedding, cluster_ind, anchor_energies,
                sample_energies, color_mode, watershed: Optional = None, watershed_range: Optional = None):
    """
    Figure for the clusters in PC space + Voronoi assignments
    :param sample_embedding:
    :param anchor_embedding:
    :param cluster_ind:
    :return:
    """
    if watershed is None:
        try:
            vor = Voronoi(anchor_embedding)
            polygons = voronoi_finite_polygons_2d(vor)
        except:
            polygons = None
    else:
        polygons = None

    energies = np.array(anchor_energies)
    norm_energies = (energies - energies.min()) / (energies.max() - energies.min() + 1e-8)

    colorscale = pc.get_colorscale("Jet")
    line_colors = [pc.sample_colorscale(colorscale, [v])[0] for v in norm_energies]

    x_all = np.concatenate([sample_embedding[:, 0], anchor_embedding[:, 0]])
    y_all = np.concatenate([sample_embedding[:, 1], anchor_embedding[:, 1]])

    colorscale_name = "rainbow"  # or "viridis", "plasma", etc.
    n_clusters = len(anchor_embedding)
    distinct_colors = pc.sample_colorscale(colorscale_name,
                                           [i / max((n_clusters + 2) - 1, 1) for i in range(n_clusters + 2)])
    cluster_to_color = {i: distinct_colors[i] for i in range(n_clusters + 2)}
    cluster_to_color.update({-1: 'rgb(0,0,0)'})  # black for noise dimension
    if color_mode == 'cluster':
        mapped_colors = [cluster_to_color[c] for c in cluster_ind]
    elif color_mode == 'energy':
        mapped_colors = sample_energies

    fig = go.Figure()
    if polygons is not None:
        for ind, poly in enumerate(polygons):
            cluster_color = cluster_to_color[ind]
            fig.add_trace(go.Scattergl(
                x=np.array(poly)[:, 0],
                y=np.array(poly)[:, 1],
                mode='lines',
                line=dict(color=cluster_color, width=1),
                fill='toself',
                fillcolor=cluster_color,
                opacity=0.1,
                hoverinfo='skip',
                showlegend=False,
                marker_showscale=False,
            ))

    if watershed is not None:
        custom_cscale = []
        for i in range(n_clusters):
            rel_pos = i / n_clusters
            custom_cscale.append([rel_pos, cluster_to_color[i]])

        x_min, x_max, y_min, y_max = watershed_range
        x_grid = np.linspace(x_min, x_max, watershed.shape[1])
        y_grid = np.linspace(y_min, y_max, watershed.shape[0])

        fig.add_trace(go.Heatmap(
            z=watershed / n_clusters,
            x=x_grid, y=y_grid,
            colorscale=custom_cscale,
            opacity=0.2,
            showscale=False
        ))

    fig.add_trace(go.Scattergl(x=anchor_embedding[:, 0],
                               y=anchor_embedding[:, 1],
                               mode='markers',
                               opacity=1,
                               name='Minima',
                               showlegend=False,
                               marker=dict(
                                   size=15,
                                   color=line_colors,
                                   # [cluster_to_color[ind] for ind in range(len(anchor_embedding))],  # Fill color
                                   line=dict(
                                       color='white',  # <-- variable border color!
                                       width=4
                                   )
                               )))

    fig.add_trace(go.Scattergl(x=sample_embedding[:, 0],
                               y=sample_embedding[:, 1],
                               mode='markers',
                               opacity=0.85,
                               name='Policy Samples',
                               showlegend=False,
                               marker=dict(
                                   size=6,
                                   colorscale=colorscale if color_mode == 'energy' else None,
                                   color=mapped_colors,
                                   colorbar=dict(title="Cluster Membership"),
                                   showscale=False,
                               )
                               ))

    fig.add_trace(go.Scattergl(
        x=[None], y=[None],
        mode='markers',
        marker=dict(
            colorscale=colorscale,
            cmin=energies.min(),
            cmax=energies.max(),
            colorbar=dict(title='Anchor Energy'),
            color=[energies.min(), energies.max()],  # dummy scalar range
            showscale=True,
            size=0.1  # invisible
        ),
        showlegend=False
    ))

    fig.update_layout(
        xaxis_range=[x_all.min() - 1, x_all.max() + 1],
        yaxis_range=[y_all.min() - 1, y_all.max() + 1]
    )

    return fig



def get_buffer_stats(buffer):
    if len(buffer) > 0:
        samples_to_take = min(10000, len(buffer))
        # take samples according to the sampler weighting, rather than random trash in the buffer
        _, buffer_reward, buffer_batch, condition = buffer.sample(
            override_batch=samples_to_take,
            return_preload=True,
            # standardize_orientations=True
        )
        buffer_cell_params = buffer_batch.full_cell_parameters().cpu().detach().numpy()
        buffer_latent_params = buffer_batch.latent_params().cpu().detach().numpy()
        buffer_std_params_for_embedding = buffer_batch.latent_params().cpu().detach().numpy()
        reward = buffer_reward.cpu().detach().numpy()
        batch = buffer_batch.cpu().detach()
        sg_inds = buffer_batch.sg_ind.cpu().detach().numpy()
    else:
        buffer_cell_params, buffer_latent_params, buffer_std_params_for_embedding, reward, batch, sg_inds = None, None, None, None, None, None
    return buffer_cell_params, buffer_latent_params, buffer_std_params_for_embedding, reward, batch, sg_inds


def mean_flow_step_sizes(flow_states):
    mean_step_size = flow_states.diff(dim=1).abs().mean(0)
    lattice_features = ['cell_a', 'cell_b', 'cell_c',
                        'cell_alpha', 'cell_beta', 'cell_gamma',
                        'aunit_x', 'aunit_y', 'aunit_z',
                        'orientation_1', 'orientation_2', 'orientation_3']
    fig = go.Figure(go.Heatmap(x=lattice_features, y=np.arange(1, flow_states.shape[1] + 1),
                               z=mean_step_size.cpu().detach()))
    return fig



def buffer_kld(buffer, metrics, sample_batch):
    (buffer_cell_params, buffer_latent_params,
     buffer_std_params, buffer_reward,
     buffer_batch, buffer_sg_inds) = get_buffer_stats(buffer)
    cell_params = sample_batch.zp1_cell_parameters().cpu().detach().numpy()
    latent_params = sample_batch.latent_params().cpu().detach().numpy()
    cell_klds = np.zeros(cell_params.shape[1])
    latent_klds = np.zeros(latent_params.shape[1])
    for ind in range(len(cell_klds)):
        cell_klds[ind] = compute_1d_kld(cell_params[:, ind], buffer_cell_params[:, ind])
        latent_klds[ind] = compute_1d_kld(latent_params[:, ind], buffer_latent_params[:, ind])
    log_buffer_kld(cell_klds, metrics, latent_klds)


def compute_1d_kld(p_data: np.ndarray,
                   q_data: np.ndarray,
                   n_kde_points=200,
                   bw_ratio=0.1,
                   epsilon: float = 1e-4):
    """
    :param p_data: reference distribution
    :param q_data: sample distribution
    :param n_bins:
    :param eps:
    :return:
    """
    data_range = [min(np.amin(p_data), np.amin(q_data)), max(np.amax(p_data), np.amax(q_data))]
    x_samp, y_samp = lightweight_one_sided_violin(
        q_data, n_kde_points,
        bandwidth_factor=bw_ratio,
        data_min=data_range[0],
        data_max=data_range[1],
    )
    x_ref, y_ref = lightweight_one_sided_violin(
        p_data, n_kde_points,
        bandwidth_factor=bw_ratio,
        data_min=data_range[0],
        data_max=data_range[1],
    )

    # The violin helper SHORT-CIRCUITS a (near-)constant input to a 3-point grid while a
    # spread input returns n_kde_points + 2, so the two sides need not share a grid. This
    # function then integrates y_ref (from p_data) against x_common (from q_data), which
    # raises when exactly ONE side is constant:
    #   ValueError: operands could not be broadcast together with shapes (201,) (2,)
    # It is not reachable from dead latent rows -- both sides route through
    # latent_params(), so both are constant, symmetric, and correctly give 0.0. It IS
    # reachable when a COLLAPSED sampler dimension meets a broad buffer dimension, and it
    # would take out buffer_kld and the whole eval metrics block with it. D33 makes the
    # constant branch routine rather than exotic, so guard it rather than wait.
    #
    # A constant-vs-spread pair has genuinely infinite KL (the reference puts mass where
    # the sample has none), so returning NaN is the honest answer -- not 0.0, which would
    # read as "these distributions agree".
    if len(x_samp) != len(x_ref):
        return float('nan')

    # the violin helper returns float32 (it exists to make small figures);
    # integrate in float64 since this one is a metric, not a plot
    x_common = np.asarray(x_samp, dtype=np.float64)

    # Remove the arbitrary "width" scaling for probability normalization
    y_ref = np.maximum(y_ref, epsilon).astype(np.float64)
    y_q = np.maximum(y_samp, epsilon).astype(np.float64)
    P = y_ref / (np.trapz(y_ref, x_common) + epsilon)
    Q = y_q / (np.trapz(y_q, x_common) + epsilon)

    kl = np.trapz(P * np.log((P + epsilon) / (Q + epsilon)), x_common)
    return kl
    """
    #visually examine
    
    import plotly.graph_objects as go
    fig = go.Figure()
    fig.add_scatter(x=x_samp, y=y_samp)
    fig.add_scatter(x=x_ref,y=y_ref)
    fig.show()
   
    """


def sample_backward_prior(args, buffer, sample_batch, num_samples):
    if buffer is not None:
        if len(buffer) > 0:
            prior_sample, _, _, _ = buffer.sample(override_batch=num_samples,
                                                  )
        else:
            prior_sample = sample_crystal_prior(sample_batch, args.bwd_loss_coeffs.pmle_std)
    else:
        prior_sample = sample_crystal_prior(sample_batch, args.bwd_loss_coeffs.pmle_std)
    return prior_sample


def to_loggable(v):
    if torch.is_tensor(v):
        v = v.detach().cpu()
        if v.numel() == 1:
            return v.item()
        else:
            return v.numpy()
    return v


def pf_parity_plot(log_pfs, log_pbs, log_r, log_flow):
    x = log_pfs.sum(-1).cpu().detach().numpy()
    y = (log_r + log_pbs.sum(-1) - log_flow).cpu().detach().numpy()
    r_value, _ = pearsonr(x, y)

    fig = go.Figure()
    fig.add_scatter(x=x,
                    y=y,
                    name=f'R = {r_value:.3f}',
                    showlegend=True,
                    marker_color=log_r.cpu().detach().numpy(),
                    marker_colorscale='Jet',
                    mode='markers',
                    )
    fig.update_layout(xaxis_title='Pf(t)', yaxis_title='Pb*R/Z')
    return fig, r_value


def xy_scatter_plot(
        x: torch.Tensor,
        y: torch.Tensor,
        xaxis_title: str = '',
        yaxis_title: str = '',
        c: Optional[torch.Tensor] = None,
        c_bins: int = 25,

):
    try:
        r_value, _ = pearsonr(x, y)
    except:
        r_value = 0

    x, y = _np(x, dtype=np.float64), _np(y, dtype=np.float64)
    if c is None:
        try:
            c = get_point_density(np.vstack([x, y]), bins=c_bins)
        except:
            c = np.ones(len(x))

    # density is estimated on the full sample, then the drawn points are thinned
    thin = _thin_idx(len(x))
    if thin is not None:
        x, y, c = x[thin], y[thin], _np(c, dtype=np.float64)[thin]

    fig = go.Figure()
    fig.add_scatter(x=_np(x),
                    y=_np(y),
                    marker_color=_np(c),
                    marker_colorscale='Jet',
                    name=f'R = {r_value:.3f}',
                    showlegend=True,
                    mode='markers',
                    )
    fig.update_layout(yaxis_title=yaxis_title,
                      xaxis_title=xaxis_title)
    return fig


def diverse_n_colors(n, colorscale='Viridis'):
    """
    Generate `n` visually distinct colors from a Plotly continuous colorscale.

    Args:
        n (int): Number of colors to generate.
        colorscale (str or list): Name of Plotly continuous colorscale, or a custom list.

    Returns:
        list[str]: List of color strings (e.g., 'rgb(68,1,84)')
    """
    if isinstance(colorscale, str):
        try:
            base_scale = pc.get_colorscale(colorscale)
        except ValueError:
            raise ValueError(f"Unknown Plotly colorscale: {colorscale}")
    else:
        base_scale = colorscale

    # Normalize to 0-1 spacing, but skip too-close colors by spreading out non-linearly
    positions = np.linspace(0, 1, n)

    # Use Plotly's built-in interpolation
    interpolated = pc.sample_colorscale(base_scale, positions, colortype='rgb')
    return interpolated


def visualize_latent_trajs(states, n_trajs, log_r):
    lattice_features = ['cell_a', 'cell_b', 'cell_c',
                        'cell_alpha', 'cell_beta', 'cell_gamma',
                        'aunit_x', 'aunit_y', 'aunit_z',
                        'orientation_1', 'orientation_2', 'orientation_3']
    # 1d Histograms
    n_crystal_features = 12
    n_trajs = min(n_trajs, states.shape[0])
    steps = np.arange(states.shape[1])
    trajs = states

    # Center the normalization around 0
    # vmin = -max(abs(log_r[:n_trajs].min()), abs(log_r[:n_trajs].max()))
    # vmax = -vmin  # symmetric

    # Normalize to [0, 1], with 0 mapped to 0.5 in the colormap
    # norm_log_r = (log_r[:n_trajs] - vmin) / (vmax - vmin)
    # cmap = cm.get_cmap('bwr')
    # color_hex = [to_hex(cmap(val)) for val in norm_log_r]

    fig = make_subplots(rows=4, cols=3, subplot_titles=lattice_features)
    for i in range(n_crystal_features):
        for j in range(n_trajs):
            row = i // 3 + 1
            col = i % 3 + 1
            # NB no marker_* kwargs here: mode='lines' never draws them, and
            # marker_color=log_r used to embed the full [batch] array in every
            # trace (~12 MB of figure JSON at batch 2500), tripping
            # adjust_fig_filesize's 1 MB gate and a multi-second kaleido
            # rasterization per eval
            fig.add_trace(go.Scatter(
                x=trajs[j, :, i], y=steps,
                name=f"Traj {j}",
                legendgroup=f"Traj {j}",
                opacity=0.5,
                mode='lines',
                showlegend=True if i == 0 else False,
            ),
                row=row, col=col
            )
    custom_ranges = {i: [-1.1, 1.1] for i in range(len(lattice_features))}
    for i in range(len(lattice_features)):
        row = i // 3 + 1
        col = i % 3 + 1
        fig.update_xaxes(range=custom_ranges[i], row=row, col=col)
    return fig


def _tb_axis_titles(log_pbs, log_pfs):
    """The parity axes' titles, read off the terms: a one-step flow policy (models/nf_policy.py) has one P_F step, the
    exact log q(x | c), and log P_B = 0, so its axes are log R and log Z + log q(x); a T-step SDE's are the sums."""
    one_step = log_pfs.dim() == 2 and log_pfs.shape[-1] == 1
    pb_zero = bool((log_pbs == 0).all())
    x = 'log R(x)' if pb_zero else 'log R + Σ log P_B'
    y = 'log Z + log q(x)' if one_step else 'log Z + Σ log P_F'
    if pb_zero:
        x += '   (log P_B ≡ 0)'
    return x, y


def flow_parity_plot(log_r, log_Z_learned, log_pbs, log_pfs, cond_inds=None, sg_inds=None, set_inds=None,
                     set_names=None):
    """sg_inds: [n] space group of each row; when the rows hold more than one group, 'Space group' joins the colour
    switcher (a categorical scale, one colour per group). set_inds: [n] index into set_names of each row's eval set
    (the backward eval lists, set 0 the training list); 'Eval set' joins the switcher, and the fit line and the MAE / R
    in the legend are the training set's."""
    # Compute x and y
    x = (log_r + log_pbs.sum(-1)).cpu().detach().numpy()
    y = (log_Z_learned + log_pfs.sum(-1)).cpu().detach().numpy()
    x_title, y_title = _tb_axis_titles(log_pbs, log_pfs)
    fit = np.ones(len(x), dtype=bool) if set_inds is None else (_np(set_inds, dtype=np.float64).reshape(-1) == 0)

    # Get symmetric limits
    min_val = min(x.min(), y.min())
    max_val = max(x.max(), y.max())
    margin = 0.05 * (max_val - min_val)
    lim_low = min_val - margin
    lim_high = max_val + margin
    mae = np.mean(np.abs(x[fit] - y[fit]))
    r_value, _ = pearsonr(x[fit], y[fit])
    slope, intercept = np.polyfit(x[fit], y[fit], deg=1)

    color_fields = {"Reward": log_r}
    colorscales, ranges, ticks = {}, {}, {}
    if set_inds is not None and set_names and len(set_names) > 1:
        color_fields["Eval set"] = _np(set_inds, dtype=np.float64).reshape(-1)
        colorscales["Eval set"] = _discrete_scale(len(set_names))
        ranges["Eval set"] = (0, len(set_names) - 1)
        ticks["Eval set"] = (list(range(len(set_names))), list(set_names))
    if cond_inds is not None:
        color_fields["Condition"] = cond_inds
        colorscales["Condition"] = "Rainbow"
    if sg_inds is not None:
        sg = _np(sg_inds, dtype=np.float64).reshape(-1)
        groups = np.unique(sg)
        if len(groups) > 1 and len(sg) == len(x):
            # a group's index among the run's groups, so the scale's discrete bands fall one per group
            color_fields["Space group"] = np.searchsorted(groups, sg).astype(np.float64)
            colorscales["Space group"] = _discrete_scale(len(groups))
            ranges["Space group"] = (0, len(groups) - 1)
            ticks["Space group"] = (list(range(len(groups))), [f'sg{int(g)}' for g in groups])

    # all summary stats above are computed on the full sample; only the drawn
    # points are thinned, and every color field is thinned by the same index
    # set so markers keep their values
    n = len(x)
    thin = _thin_idx(n)
    if thin is not None:
        x, y = x[thin], y[thin]
        # a color field that isn't per-sample was already mis-aligned with the
        # scatter; leave it be rather than index out of bounds
        color_fields = {k: (v[thin] if len(v) == n else v)
                        for k, v in ((k, _np(v, dtype=np.float64)) for k, v in color_fields.items())}

    # Build figure
    fig = go.Figure()

    # Identity line
    fig.add_trace(go.Scatter(
        x=[lim_low, lim_high], y=[lim_low, lim_high],
        mode='lines',
        line=dict(color='gray', dash='dash'),
        showlegend=False,
        hoverinfo='skip'
    ))

    fig.add_trace(go.Scatter(
        x=[lim_low, lim_high], y=[slope * lim_low + intercept, slope * lim_high + intercept],
        mode='lines',
        line=dict(color='red', dash='dot'),
        name=f'{slope:.3f}x + {intercept:.3f}',
        showlegend=True
    ))

    # Scatter points
    fig.add_trace(go.Scatter(
        x=_np(x), y=_np(y),
        mode='markers',
        marker=dict(size=6, opacity=0.7,
                    # color=log_r.cpu().detach(), colorscale='Jet'
                    ),
        name=(f'Samples<br>MAE = {mae:.3f}<br>R = {r_value:.3f}'
              + ('' if set_inds is None else '<br>(fit, MAE, R: training set)'))
    ))

    # Layout adjustments
    fig.update_layout(
        title='Parity Plot',
        xaxis=dict(title=x_title, range=[lim_low, lim_high]),
        yaxis=dict(title=y_title, range=[lim_low, lim_high], scaleanchor='x'),  # , scaleratio=1),
        # width=600,
        # height=600,
        template='plotly_white'
    )
    fig = add_color_switcher(fig, color_fields, colorscales=colorscales, ranges=ranges, ticks=ticks)

    return fig, r_value


def conditional_flow_parity_plot(log_r, log_Z_learned, log_pbs, log_pfs, cond_inds):
    # Compute x and y
    x = (log_r + log_pbs.sum(-1)).cpu().detach().numpy()
    y = (log_Z_learned + log_pfs.sum(-1)).cpu().detach().numpy()

    # Get symmetric limits
    min_val = min(x.min(), y.min())
    max_val = max(x.max(), y.max())
    margin = 0.05 * (max_val - min_val)
    lim_low = min_val - margin
    lim_high = max_val + margin
    mae = np.mean(np.abs(x - y))
    r_value, _ = pearsonr(x, y)
    slope, intercept = np.polyfit(x, y, deg=1)
    x_title, y_title = _tb_axis_titles(log_pbs, log_pfs)
    # Build figure
    fig = go.Figure()

    # Identity line
    fig.add_trace(go.Scatter(
        x=[lim_low, lim_high], y=[lim_low, lim_high],
        mode='lines',
        line=dict(color='gray', dash='dash'),
        showlegend=False,
        hoverinfo='skip'
    ))

    fig.add_trace(go.Scatter(
        x=[lim_low, lim_high], y=[slope * lim_low + intercept, slope * lim_high + intercept],
        mode='lines',
        line=dict(color='red', dash='dot'),
        name=f'{slope:.3f}x + {intercept:.3f}',
        showlegend=True
    ))
    n_elems = len(torch.unique(cond_inds))
    for ind in range(n_elems):
        bools = cond_inds == ind
        # Scatter points
        fig.add_trace(go.Scatter(
            x=x[bools], y=y[bools],
            mode='markers',
            marker=dict(size=6, opacity=0.7, color=ind, colorscale='Rainbow'),
            # name=f'Samples<br>MAE = {mae:.3f}<br>R = {r_value:.3f}'
        ))

    # Layout adjustments
    fig.update_layout(
        title='Parity Plot',
        xaxis=dict(title=x_title, range=[lim_low, lim_high]),
        yaxis=dict(title=y_title, range=[lim_low, lim_high], scaleanchor='x'),  # , scaleratio=1),
        # width=600,
        # height=600,
        template='plotly_white'
    )

    return fig, r_value


def vargrad_error(log_r, log_pbs, log_pfs):
    # Compute x and y
    log_ratio = (log_r + log_pbs.sum(-1) - log_pfs.sum(-1)).cpu().detach().numpy()
    log_z = log_ratio.mean()

    mae = np.abs(log_z - log_ratio).mean()
    fig = go.Figure(_hist_bar(log_z - log_ratio, nbins=100, name=f'MAE={mae:.2f}', showlegend=True))
    fig.update_layout(xaxis_title='Log Ratio Error', yaxis_title='Count', bargap=0)

    return fig


def conditional_vargrad_error(log_r, log_pbs, log_pfs, cond_inds):
    # Compute x and y
    n_elems = len(torch.unique(cond_inds))
    fig = go.Figure()
    for ind in range(n_elems):
        bools = cond_inds == ind
        log_ratio = (log_r[bools] + log_pbs[bools].sum(-1) - log_pfs[bools].sum(-1)).cpu().detach().numpy()
        log_z = log_ratio.mean()

        fig.add_trace(go.Violin(
            x=(log_z - log_ratio), side='positive', orientation='h', width=4,
            showlegend=False, opacity=0.5))
    fig.update_layout(xaxis_title='Log Ratio Error', yaxis_title='Count')

    return fig


''' # version for anywhere-deployment
from scipy.stats import pearsonr

log_Z_learned = log_fs[:, 0]
x = (log_r + log_pbs.sum(-1)).cpu().detach().numpy()
y = (log_Z_learned + log_pfs.sum(-1)).cpu().detach().numpy()

# Get symmetric limits
min_val = min(x.min(), y.min())
max_val = max(x.max(), y.max())
margin = 0.05 * (max_val - min_val)
lim_low = min_val - margin
lim_high = max_val + margin
mae = np.mean(np.abs(x - y))
r_value, _ = pearsonr(x, y)
# Build figure
fig = go.Figure()

# Identity line
fig.add_trace(go.Scatter(
    x=[lim_low, lim_high], y=[lim_low, lim_high],
    mode='lines',
    line=dict(color='gray', dash='dash'),
    showlegend=False,
    hoverinfo='skip'
))

# Scatter points
fig.add_trace(go.Scatter(
    x=x, y=y,
    mode='markers',
    marker=dict(size=6, opacity=0.7, color=log_r.cpu().detach()),
    name=f'Samples<br>MAE = {mae:.3f}<br>R = {r_value:.3f}'
))

# Layout adjustments
fig.update_layout(
    title='Parity Plot',
    xaxis=dict(title='log_r + log_pb', range=[lim_low, lim_high]),
    yaxis=dict(title='log_f + log_pf', range=[lim_low, lim_high], scaleanchor='x', scaleratio=1),
    # width=600,
    # height=600,
    template='plotly_white'
)
fig.show()

'''


def get_dimwise_coverage(test_samples, ref_samples, n_bins=24, tau=10, cmin=1):
    device = test_samples.device
    N, D = test_samples.shape
    q = torch.linspace(0, 1, n_bins + 1, device=device)
    edges = torch.empty(D, n_bins + 1, device=device)
    for j in range(D):
        edges[j] = torch.quantile(ref_samples[:, j], q)

    interior = edges[:, 1:-1]  # [D, B-1]
    per_dim_cov = torch.empty(D, device=device)
    expected = N / n_bins
    thresh = max(cmin, expected / tau)

    for j in range(D):
        idx = torch.bucketize(test_samples[:, j].contiguous(), interior[j], right=False)
        # idx in [0, B-1]
        counts = torch.bincount(idx, minlength=n_bins)
        covered = (counts >= thresh).float().mean()  # fraction of bins covered
        per_dim_cov[j] = covered

    ref_cov = torch.empty(D, device=device)
    for j in range(D):
        idx = torch.bucketize(ref_samples[:, j].contiguous(), interior[j], right=False)
        # idx in [0, B-1]
        counts = torch.bincount(idx, minlength=n_bins)
        covered = (counts >= thresh).float().mean()  # fraction of bins covered
        ref_cov[j] = covered

    return (per_dim_cov / ref_cov.clip(min=0.01)).clip(min=0, max=1)


@torch.no_grad()
def log_ess_frac(log_pf, log_pb, repeats):
    """
    Effective sample size fraction of the per-x importance weights, used as a
    support-aware convergence signal for the MLE-bound objective.

    Detects mode *dropping*: when the forward policy abandons buffer modes,
    those samples get tiny Pf, the weights concentrate, and ESS collapses.

    Args:
        log_pf: [B*repeats] trajectory-summed forward log-probs (log_pfs.sum(-1)),
                in the (x repeated K times) layout, K=repeats.
        log_pb: [B*repeats] trajectory-summed backward log-probs, same layout.
        repeats: K, number of backward trajectories per terminal state x.

    Returns:
        float in (-inf, 0]. 0.0 == uniform weights (healthy, full support).
        Strongly negative == degenerate weights (a few x carry all the mass).
        Interpret as log(ESS / B): exp(value) is the surviving sample fraction.
    """
    B = log_pf.numel() // repeats
    logw_paths = (log_pf - log_pb).view(B, repeats)

    # per-x marginal log importance weight: logmeanexp over the K paths
    log_w = torch.logsumexp(logw_paths, dim=-1) - np.log(repeats)  # [B]

    # normalize, then ESS = 1 / sum(w_n^2)  ->  log_ess = -logsumexp(2 log w_n)
    log_w_n = log_w - torch.logsumexp(log_w, dim=0)
    log_ess = -torch.logsumexp(2 * log_w_n, dim=0)

    return (log_ess - np.log(B)).item()



@torch.no_grad()
def sliced_wasserstein(sampled_latents, prior_latents, n_proj=50, p=1, generator=None):
    """
    Sliced-Wasserstein distance between sampler output and the prior/buffer,
    used as a support-aware monitoring curve.

    Detects mode *invention* (mass where the target has none) as well as
    dropping, because the random projections mix dimensions -- unlike per-dim
    binned coverage it sees joint structure. Sizes need NOT match; compared
    via quantiles, not sorted pairing.

    Args:
        sampled_latents: [N, D] latents from the sampler (std_params space).
        prior_latents:   [M, D] latents from the prior/buffer (same space).
        n_proj: number of random 1-D projection directions to average over.
        p: Wasserstein order (1 = mean abs quantile gap, 2 = RMS).
        generator: optional torch.Generator for reproducible projections.

    Returns:
        float >= 0. 0 == identical distributions (up to projection noise).
    """
    a = sampled_latents.detach()
    b = prior_latents.detach().to(a.device, a.dtype)
    D = a.shape[1]
    assert b.shape[1] == D, "latent dims must match"

    theta = torch.randn(D, n_proj, device=a.device, dtype=a.dtype, generator=generator)

    # Drop dimensions that are CONSTANT ACROSS BOTH CLOUDS COMBINED before normalising.
    #
    # D33 pins structurally-dead latent rows to a constant, and `latent_params()` has
    # always clobbered them, so 2-4 of 12 dims carry no information at all. They
    # contribute 0 to both projections either way -- but while they were still inside the
    # unit-norm constraint, only ||theta_live|| ~ sqrt(live/D) of each direction did any
    # work, so every reading scaled down by that factor: measured 0.933 with 2 dead of 12.
    # `wass_debiased = raw - null` does NOT cancel it, because both terms scale.
    #
    # That matters because this is a GATE, not just a curve: `eval/wass_debiased below
    # 0.015` is a stage-1 exit term in 376 configs. Uncorrected, a threshold tuned on
    # triclinic sits ~7% loose for monoclinic and ~13% for orthorhombic -- i.e. the
    # transition fires earlier the more dead rows a space group has, which is exactly the
    # wrong dependence for a convergence gate.
    #
    # The test is on the COMBINED variance, deliberately. A dim that is constant in each
    # cloud but at DIFFERENT values does carry signal (the clouds genuinely differ there)
    # and must keep its weight; only a dim constant across the union is uninformative.
    combined_var = torch.cat((a, b), dim=0).var(dim=0)
    keep = combined_var > 1e-12
    if not bool(keep.all()) and bool(keep.any()):
        theta = theta * keep.unsqueeze(-1).to(theta.dtype)

    theta = theta / theta.norm(dim=0, keepdim=True).clamp_min(1e-12)

    a_proj = a @ theta  # [N, n_proj]
    b_proj = b @ theta  # [M, n_proj]

    # 1-D OT per projection via quantile matching (handles N != M)
    n_q = min(a.shape[0], b.shape[0])
    qs = torch.linspace(0, 1, n_q, device=a.device, dtype=a.dtype)
    a_q = torch.quantile(a_proj, qs, dim=0)  # [n_q, n_proj]
    b_q = torch.quantile(b_proj, qs, dim=0)  # [n_q, n_proj]

    gap = (a_q - b_q).abs()
    if p == 1:
        return gap.mean().item()
    elif p == 2:
        return gap.pow(2).mean().sqrt().item()
    else:
        return (gap.pow(p).mean() ** (1.0 / p)).item()
