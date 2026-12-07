"""Supplementary global diagnostic figures from the final 1992–2014 tables."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path('outputs/global/normalized')
OUT = Path('outputs/supplementary')
FIGURES = Path('outputs/final_figures')
OBS = ['EN4', 'IAP', 'ECCO']
COMPONENTS = ['DCOM_upper_S', 'DCOM_upper_T', 'DCOM_deep_S', 'DCOM_deep_T', 'DCOM_residual']
LABELS = ['Upper salinity', 'Upper temperature', 'Deep salinity', 'Deep temperature', 'Residual']
COLORS = ['#168f7d', '#713180', '#81c9b9', '#b68cc2', '#777777']
EXPECTED = pd.date_range('1992-01-01', '2014-12-01', freq='MS')


def read_table(path):
    table = pd.read_csv(path, header=[0, 1], index_col=0, parse_dates=True).loc['1992':'2014']
    if not table.index.equals(EXPECTED):
        raise ValueError(f'Incomplete monthly period: {path}')
    return table


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    groups = pd.read_csv(ROOT / 'model_groups_1992-2014.csv', index_col='model')
    models = groups.index.tolist()
    assert len(models) == 26 and groups.figure1_number.tolist() == list(range(1, 27))
    sources = models + OBS
    original = read_table(Path('outputs/global/diagnostics_global_1992-2014.csv'))['com'][sources]
    normalized = read_table(ROOT / 'diagnostics_global_1992-2014.csv')['com'][sources]
    factors = pd.read_csv(ROOT / 'normalization_factors_1992-2014.csv', index_col='model').factor
    np.testing.assert_allclose(normalized, original.multiply(factors[sources], axis=1), rtol=1e-14)
    assert np.isfinite(normalized.to_numpy()).all()
    assert normalized[models].mean().sort_values().index.tolist() == models
    labels = [f'{i}: {m}' for i, m in enumerate(models, 1)] + OBS
    un = original.mean() * 100
    norm = normalized.mean() * 100
    old_rank = un[models].rank(method='first').astype(int)
    new_rank = norm[models].rank(method='first').astype(int)
    fig, ax = plt.subplots(figsize=(6, 6))
    limits = [min(un.min(), norm.min()) - 2, max(un.max(), norm.max()) + 2]
    ax.plot(limits, limits, '--', color='0.7', linewidth=1)
    for i, model in enumerate(models, 1):
        color = plt.cm.Blues(.5) if i <= 13 else plt.cm.Reds(.5)
        ax.text(norm[model], un[model], str(i), ha='center', va='center', fontsize=8,
                bbox=dict(boxstyle='circle,pad=.18', facecolor='white', edgecolor=color))
    for obs in OBS:
        ax.scatter(norm[obs], un[obs], facecolor='white', edgecolor='black', s=35, zorder=3)
        offset = (6, -11) if obs == 'IAP' else (5, 4)
        ax.annotate(obs, (norm[obs], un[obs]), xytext=offset, textcoords='offset points', fontsize=8)
    ax.set(xlim=limits, ylim=limits, xlabel=r'Geometry-normalized global $D_{COM}$ [cm]',
           ylabel=r'Unnormalized global $D_{COM}$ [cm]', title='1992–2014 mean')
    ax.set_aspect('equal')
    ax.grid(alpha=.25)
    fig.savefig(FIGURES / 'supplementary_normalization.pdf', bbox_inches='tight')
    plt.close(fig)

    decomposition = read_table(ROOT / 'diagnostics_depth_decomposition.csv')
    d = {name: decomposition[name][sources] * 100 for name in ['DCOM'] + COMPONENTS}
    reconstructed = sum(d[name] for name in COMPONENTS[:-1])
    np.testing.assert_allclose(d['DCOM'] - reconstructed, d['DCOM_residual'], atol=1e-10, rtol=1e-10)
    full = d['DCOM'].mean()
    rec = reconstructed.mean()
    residual = full - rec
    fig, ax = plt.subplots(figsize=(7, 6))
    limits = [min(full.min(), rec.min()) - 2, max(full.max(), rec.max()) + 2]
    ax.plot(limits, limits, '--', color='0.6', linewidth=1)
    for i, model in enumerate(models, 1):
        color = plt.cm.Blues(.5) if i <= 13 else plt.cm.Reds(.5)
        ax.text(rec[model], full[model], str(i), ha='center', va='center', fontsize=8,
                bbox=dict(boxstyle='circle,pad=.18', facecolor='white', edgecolor=color))
    for obs in OBS:
        ax.scatter(rec[obs], full[obs], marker='o', facecolor='white', edgecolor='black', zorder=3)
        ax.annotate(obs, (rec[obs], full[obs]), xytext=(5, 4), textcoords='offset points', fontsize=8)
    ax.set(xlim=limits, ylim=limits, xlabel=r'Reconstructed $D_{COM}$ without residual [cm]',
           ylabel=r'Full $D_{COM}$ [cm]', title='1992–2014 mean reconstruction')
    ax.set_aspect('equal')
    ax.text(.04, .95, f'Mean |difference| = {residual.abs().mean():.3f} cm\n'
            f'Max |difference| = {residual.abs().max():.3f} cm', transform=ax.transAxes, va='top')
    ax.grid(alpha=.25)
    fig.savefig(FIGURES / 'supplementary_reconstruction.pdf', bbox_inches='tight')
    plt.close(fig)

    member = pd.read_csv(OUT / 'ec_earth3_members.csv', index_col='member')['normalized_mean_cm']
    assert abs(member['r1i1p1f1'] - norm['EC-Earth3']) < .0001
    model_values = norm[models]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.boxplot([member, model_values], vert=False, positions=[0, 1], widths=.35,
               whis=(0, 100), showfliers=False, patch_artist=True,
               boxprops={'facecolor': '#99c5dc'}, medianprops={'color': 'black'})
    ax.set_yticks([0, 1], [f'EC-Earth3 members (n={len(member)})', f'CMIP6 models (n={len(models)})'])
    ax.set_xlabel(r'1992–2014 mean global $D_{COM}$ [cm]')
    ax.grid(axis='x', alpha=.25)
    ax.set_ylim(-.6, 1.6)
    ax.set_title('Boxes: interquartile range; line: median; whiskers: full range', fontsize=10)
    fig.savefig(FIGURES / 'supplementary_ensemble.pdf', bbox_inches='tight')
    plt.close(fig)

    means = pd.DataFrame({name: d[name].mean() for name in COMPONENTS + ['DCOM']})
    difference = means.loc[models, COMPONENTS + ['DCOM']] - means.loc[OBS, COMPONENTS + ['DCOM']].mean()
    np.testing.assert_allclose(difference[COMPONENTS].sum(axis=1), difference['DCOM'], atol=1e-10)
    percentages = 100 * difference[COMPONENTS].div(difference['DCOM'], axis=0)
    np.testing.assert_allclose(percentages.sum(axis=1), 100, atol=1e-9)
    high_low = means.loc[models[13:], COMPONENTS + ['DCOM']].mean() - means.loc[models[:13], COMPONENTS + ['DCOM']].mean()
    display = pd.concat([difference, pd.DataFrame([difference.mean(), high_low], index=['Multimodel mean − observations', 'High − low model groups'])])
    fig, ax = plt.subplots(figsize=(10, 11))
    positive = np.zeros(len(display))
    negative = np.zeros(len(display))
    positions = np.arange(len(display))
    for component, label, color in zip(COMPONENTS, LABELS, COLORS):
        values = display[component].to_numpy()
        left = np.where(values >= 0, positive, negative)
        ax.barh(positions, values, left=left, color=color, height=.7, label=label)
        positive += np.maximum(values, 0)
        negative += np.minimum(values, 0)
    ax.scatter(display.DCOM, positions, marker='|', s=110, color='black', label='Full difference', zorder=5)
    ax.axvline(0, color='0.5', linewidth=.8)
    ax.axhline(25.5, color='0.6', linewidth=.8)
    ax.set_yticks(positions, labels[:26] + ['Multimodel mean − observations', 'High − low model groups'], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(r'$D_{COM}$ difference and contributions [cm]')
    ax.set_title('Models versus observations; group comparison below')
    ax.grid(axis='x', alpha=.25)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.06), ncol=3, frameon=False, fontsize=8)
    fig.savefig(FIGURES / 'supplementary_decomposition.pdf', bbox_inches='tight')
    plt.close(fig)

    if not (OUT / 'normalization_comparison.csv').exists():
        pd.DataFrame({'unnormalized_cm': un, 'normalized_cm': norm,
                      'unnormalized_rank': old_rank, 'normalized_rank': new_rank}).to_csv(OUT / 'normalization_comparison.csv', index_label='source')
    if not (OUT / 'reconstruction.csv').exists():
        pd.DataFrame({'full_cm': full, 'reconstructed_cm': rec, 'difference_cm': residual}).to_csv(OUT / 'reconstruction.csv', index_label='source')
    if not (OUT / 'individual_model_decomposition.csv').exists():
        difference.to_csv(OUT / 'individual_model_decomposition.csv', index_label='model')
    if not (OUT / 'individual_model_decomposition_percent.csv').exists():
        percentages.to_csv(OUT / 'individual_model_decomposition_percent.csv', index_label='model')
    if not (OUT / 'decomposition_variation.csv').exists():
        pd.DataFrame({'minimum': difference[COMPONENTS].min(), 'maximum': difference[COMPONENTS].max(),
                      'mean': difference[COMPONENTS].mean(),
                      'positive_count': (difference[COMPONENTS] > 0).sum(),
                      'negative_count': (difference[COMPONENTS] < 0).sum(),
                      'mean_positive': difference[COMPONENTS].clip(lower=0).mean(),
                      'mean_negative': difference[COMPONENTS].clip(upper=0).mean(),
                      'high_minus_low': high_low[COMPONENTS]}).to_csv(OUT / 'decomposition_variation.csv', index_label='component')
    print(f'Reconstruction mean/max absolute difference: {residual.abs().mean():.6f}/{residual.abs().max():.6f} cm')
    print(f'Ensemble n={len(member)}, range={member.max()-member.min():.6f} cm; '
          f'model range={model_values.max()-model_values.min():.6f} cm')


if __name__ == '__main__':
    main()
