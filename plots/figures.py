# =============================================================================
# plots/figures.py — All visualisations for Dempster-EDL
# =============================================================================
#
# Four figure groups:
#   1. Diversity evolution — Δb and Var(P̂) over training epochs
#   2. Opinion distributions — u and b distributions on ID vs OOD
#   3. Metrics comparison — bar charts across fusion methods
#   4. PR/ROC curves — per OOD dataset per fusion method
# =============================================================================

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

# ── Style ─────────────────────────────────────────────────────────────────────
PALETTE = {
    'original':  '#2563EB',   # blue
    'selective': '#16A34A',   # green
    'topk':      '#D97706',   # amber
    'sharp':     '#9333EA',   # purple
    'adaptive':  '#DC2626',   # red
}
GRAY       = '#6B7280'
LIGHT_GRAY = '#F3F4F6'

plt.rcParams.update({
    'font.family':      'DejaVu Sans',
    'font.size':        10,
    'axes.spines.top':  False,
    'axes.spines.right':False,
    'axes.grid':        True,
    'grid.alpha':       0.3,
    'figure.dpi':       150,
})


# ── 1. Diversity evolution ────────────────────────────────────────────────────

def plot_diversity_evolution(all_results: dict, save_dir: str):
    """
    Plot Δb and Var(P̂) over training epochs for each fusion method.
    all_results: {fusion: [run_result, ...]}
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle('Opinion Diversity During Training', fontweight='bold', y=1.02)

    for fusion, results in all_results.items():
        col = PALETTE.get(fusion, GRAY)

        # Collect diversity history across runs
        all_epochs_db  = []
        all_epochs_var = []

        for r in results:
            hist = r.get('div_history', [])
            if not hist: continue
            epochs = [d['epoch'] for d in hist]
            db     = [d['delta_b'] for d in hist]
            var    = [d['var_P']   for d in hist]
            all_epochs_db.append((epochs, db))
            all_epochs_var.append((epochs, var))

        if not all_epochs_db: continue

        # Use first run's epochs as reference
        epochs = all_epochs_db[0][0]
        db_mat  = np.array([v for _, v in all_epochs_db])
        var_mat = np.array([v for _, v in all_epochs_var])

        mean_db  = db_mat.mean(0)
        std_db   = db_mat.std(0)
        mean_var = var_mat.mean(0)
        std_var  = var_mat.std(0)

        for ax, mean, std, ylabel in zip(
            axes, [mean_db, mean_var], [std_db, std_var],
            ['Δb (pairwise belief divergence)', 'Var(P̂) (predictive variance)']):
            ax.plot(epochs, mean, color=col, label=fusion, linewidth=2)
            ax.fill_between(epochs, mean-std, mean+std, alpha=0.15, color=col)

    for ax, title in zip(axes, ['Δb Evolution', 'Var(P̂) Evolution']):
        ax.set_xlabel('Epoch')
        ax.set_title(title)
        ax.legend(framealpha=0.9)

    plt.tight_layout()
    path = os.path.join(save_dir, 'diversity_evolution.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ── 2. Opinion distributions on ID vs OOD ────────────────────────────────────

def plot_opinion_distributions(model, dataloaders, ood_names, device,
                               fusion_name: str, save_dir: str):
    """
    Plot u and b distributions on ID val vs each OOD dataset.
    Shows why near-distribution OOD is hard (u distributions overlap).

    Requires model at eval mode with best checkpoint loaded.
    """
    import torch
    from edl_core import compute_opinion

    model.eval()

    def _collect(loader):
        all_u, all_b_max, all_P_max = [], [], []
        with torch.no_grad():
            for x, _ in loader:
                x = x.to(device)
                P_f, u_f, b_f, opinions, _, _ = model(x)
                all_u.append(u_f.cpu().numpy())
                all_b_max.append(b_f.max(dim=1).values.cpu().numpy())
                all_P_max.append(P_f.max(dim=1).values.cpu().numpy())
        return {
            'u':     np.concatenate(all_u),
            'b_max': np.concatenate(all_b_max),
            'P_max': np.concatenate(all_P_max),
        }

    # Collect
    id_data  = _collect(dataloaders['val'])
    ood_data = {n: _collect(dataloaders['ood'][n]) for n in ood_names}

    n_ood = len(ood_names)
    fig, axes = plt.subplots(3, 1 + n_ood,
                              figsize=(4 * (1 + n_ood), 10))
    fig.suptitle(f'Opinion Distributions — {fusion_name.upper()}',
                 fontweight='bold', y=1.01)

    metrics_list = [('u', 'Vacuity u (OOD signal)'),
                    ('b_max', 'Max belief b_k'),
                    ('P_max', 'Max probability P_k')]

    for row, (metric, ylabel) in enumerate(metrics_list):
        # ID
        ax = axes[row][0]
        ax.hist(id_data[metric], bins=50, color=PALETTE['original'],
                alpha=0.7, density=True, label='ID (CIFAR-10)')
        ax.set_title(f'ID — {ylabel}' if row == 0 else '')
        ax.set_ylabel(ylabel)
        ax.set_xlabel(metric)

        # OOD
        for col, name in enumerate(ood_names, 1):
            ax = axes[row][col]
            ax.hist(id_data[metric],  bins=50, color=PALETTE['original'],
                    alpha=0.5, density=True, label='ID')
            ax.hist(ood_data[name][metric], bins=50, color=PALETTE['adaptive'],
                    alpha=0.5, density=True, label=f'OOD ({name})')
            if row == 0:
                ax.set_title(f'ID vs {name}')
            ax.set_xlabel(metric)
            ax.legend(fontsize=8)

            # Overlap metric — lower is better OOD separation
            id_vals  = id_data[metric]
            ood_vals = ood_data[name][metric]
            threshold = np.percentile(id_vals, 5)  # 5th percentile of ID
            overlap = (ood_vals < threshold).mean() * 100
            ax.text(0.98, 0.98, f'OOD below ID 5th pct: {overlap:.1f}%',
                    transform=ax.transAxes, ha='right', va='top',
                    fontsize=7, color=GRAY)

    plt.tight_layout()
    path = os.path.join(save_dir, f'opinion_distributions_{fusion_name}.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_u_separation(model, dataloaders, ood_names, device,
                      fusion_name: str, save_dir: str):
    """
    KDE plot of u_fused on ID vs OOD — the primary separation diagnostic.
    Clear separation → good OOD detection. Overlap → poor detection.
    """
    import torch
    try:
        from scipy.stats import gaussian_kde
        HAS_SCIPY = True
    except ImportError:
        HAS_SCIPY = False

    model.eval()

    def _get_u(loader):
        us = []
        with torch.no_grad():
            for x, _ in loader:
                _, u_f, _, _, _, _ = model(x.to(device))
                us.append(u_f.cpu().numpy())
        return np.concatenate(us)

    id_u   = _get_u(dataloaders['val'])
    ood_us = {n: _get_u(dataloaders['ood'][n]) for n in ood_names}

    n_ood = len(ood_names)
    fig, axes = plt.subplots(1, n_ood, figsize=(5 * n_ood, 4))
    if n_ood == 1: axes = [axes]

    fig.suptitle(f'Vacuity u Separation — {fusion_name.upper()}\n'
                 f'(primary OOD signal — UM score)',
                 fontweight='bold')

    for ax, name in zip(axes, ood_names):
        ood_u = ood_us[name]

        if HAS_SCIPY:
            x_min = min(id_u.min(), ood_u.min())
            x_max = max(id_u.max(), ood_u.max())
            xs    = np.linspace(x_min, x_max, 300)
            kde_id  = gaussian_kde(id_u)
            kde_ood = gaussian_kde(ood_u)
            ax.fill_between(xs, kde_id(xs),  alpha=0.4,
                            color=PALETTE['original'], label='ID (CIFAR-10)')
            ax.fill_between(xs, kde_ood(xs), alpha=0.4,
                            color=PALETTE['adaptive'], label=f'OOD ({name})')
            ax.plot(xs, kde_id(xs),  color=PALETTE['original'],  linewidth=2)
            ax.plot(xs, kde_ood(xs), color=PALETTE['adaptive'],  linewidth=2)
        else:
            ax.hist(id_u,  bins=60, alpha=0.5, density=True,
                    color=PALETTE['original'], label='ID')
            ax.hist(ood_u, bins=60, alpha=0.5, density=True,
                    color=PALETTE['adaptive'], label=f'OOD ({name})')

        # AUROC approximation from u distributions
        from sklearn.metrics import roc_auc_score
        labels = np.concatenate([np.zeros(len(id_u)), np.ones(len(ood_u))])
        scores = np.concatenate([id_u, ood_u])
        auroc  = roc_auc_score(labels, scores) * 100

        ax.set_title(f'ID vs {name}\nAUROC (UM) = {auroc:.2f}%')
        ax.set_xlabel('Vacuity u')
        ax.set_ylabel('Density')
        ax.legend()

        # Mark medians
        ax.axvline(np.median(id_u),  color=PALETTE['original'],
                   linestyle='--', alpha=0.7, linewidth=1.5,
                   label=f'ID median={np.median(id_u):.3f}')
        ax.axvline(np.median(ood_u), color=PALETTE['adaptive'],
                   linestyle='--', alpha=0.7, linewidth=1.5,
                   label=f'OOD median={np.median(ood_u):.3f}')
        ax.legend(fontsize=8)

    plt.tight_layout()
    path = os.path.join(save_dir, f'u_separation_{fusion_name}.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ── 3. Metrics comparison bar charts ─────────────────────────────────────────

def plot_metrics_comparison(summary: dict, ood_names: list, save_dir: str):
    """
    Bar chart comparing all fusion methods across key metrics.
    summary: {fusion: {'mean': {...}, 'std': {...}}}
    """
    fusions = list(summary.keys())
    colors  = [PALETTE.get(f, GRAY) for f in fusions]

    metrics = [
        ('cls_acc',       'Cls Acc (%)',        True),
        ('mis_detect_aupr','Mis-detect AUPR (%)', True),
        ('ece',           'ECE',                 False),
        ('nll',           'NLL',                 False),
    ]
    for n in ood_names:
        metrics.append((f'aupr_{n}', f'OOD AUPR ({n}) %', True))
        metrics.append((f'auroc_{n}', f'OOD AUROC ({n}) %', True))

    n_metrics = len(metrics)
    cols = 4
    rows = (n_metrics + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.5))
    axes = axes.flatten()

    for i, (key, label, higher_better) in enumerate(metrics):
        ax = axes[i]
        means = [summary[f]['mean'].get(key, 0) for f in fusions]
        stds  = [summary[f]['std'].get(key, 0)  for f in fusions]

        bars = ax.bar(range(len(fusions)), means, yerr=stds,
                      color=colors, alpha=0.85, capsize=4,
                      error_kw={'linewidth': 1.5})

        # Highlight best
        best_idx = np.argmax(means) if higher_better else np.argmin(means)
        bars[best_idx].set_edgecolor('black')
        bars[best_idx].set_linewidth(2)

        ax.set_title(label, fontsize=9, fontweight='bold')
        ax.set_xticks(range(len(fusions)))
        ax.set_xticklabels([f[:6] for f in fusions], fontsize=8, rotation=30)

        # Y range: zoom in
        if means:
            margin = max(max(stds) * 2, (max(means) - min(means)) * 0.3 + 0.01)
            ax.set_ylim(min(means) - margin, max(means) + margin)

    # Hide unused axes
    for j in range(n_metrics, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle('Fusion Method Comparison', fontweight='bold', fontsize=13, y=1.01)
    plt.tight_layout()
    path = os.path.join(save_dir, 'metrics_comparison.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ── 4. PR and ROC curves ──────────────────────────────────────────────────────

def plot_pr_roc(model, dataloaders, ood_names, device,
                fusion_name: str, save_dir: str):
    """
    PR and ROC curves for mis-detection and OOD detection.
    Uses u_fused (UM score) as the uncertainty score.
    """
    import torch
    from sklearn.metrics import (precision_recall_curve, roc_curve,
                                  average_precision_score, roc_auc_score)

    model.eval()

    def _collect(loader):
        Ps, us, labs = [], [], []
        with torch.no_grad():
            for x, y in loader:
                P_f, u_f, _, _, _, _ = model(x.to(device))
                Ps.append(P_f.cpu().numpy())
                us.append(u_f.cpu().numpy())
                labs.append(y.numpy())
        return (np.concatenate(Ps), np.concatenate(us),
                np.concatenate(labs))

    P_id, u_id, labs_id = _collect(dataloaders['val'])
    correct = (P_id.argmax(1) == labs_id)

    n_ood = len(ood_names)
    fig, axes = plt.subplots(2, 1 + n_ood,
                              figsize=(4.5 * (1 + n_ood), 8))
    fig.suptitle(f'PR and ROC Curves — {fusion_name.upper()}',
                 fontweight='bold', y=1.01)

    # Mis-detection (ID only) — correct=1, score=max(P)
    conf = P_id.max(axis=1)
    prec, rec, _ = precision_recall_curve(correct.astype(int), conf)
    fpr, tpr, _  = roc_curve(correct.astype(int), conf)
    aupr  = average_precision_score(correct.astype(int), conf) * 100
    auroc = roc_auc_score(correct.astype(int), conf) * 100

    axes[0][0].plot(rec, prec, color=PALETTE['original'], linewidth=2)
    axes[0][0].set_title(f'Mis-detect PR\nAUPR={aupr:.2f}%')
    axes[0][0].set_xlabel('Recall'); axes[0][0].set_ylabel('Precision')
    axes[0][0].set_xlim([0,1]); axes[0][0].set_ylim([0,1])

    axes[1][0].plot(fpr, tpr, color=PALETTE['original'], linewidth=2)
    axes[1][0].plot([0,1],[0,1], '--', color=GRAY, alpha=0.5)
    axes[1][0].set_title(f'Mis-detect ROC\nAUROC={auroc:.2f}%')
    axes[1][0].set_xlabel('FPR'); axes[1][0].set_ylabel('TPR')

    # OOD detection — OOD=1, score=u_fused (UM)
    for col, name in enumerate(ood_names, 1):
        _, u_ood, _ = _collect(dataloaders['ood'][name])

        labels = np.concatenate([np.zeros(len(u_id)), np.ones(len(u_ood))])
        scores = np.concatenate([u_id, u_ood])

        prec, rec, _ = precision_recall_curve(labels.astype(int), scores)
        fpr, tpr, _  = roc_curve(labels.astype(int), scores)
        aupr  = average_precision_score(labels.astype(int), scores) * 100
        auroc = roc_auc_score(labels.astype(int), scores) * 100

        c = PALETTE['adaptive']
        axes[0][col].plot(rec, prec, color=c, linewidth=2)
        axes[0][col].set_title(f'OOD ({name}) PR\nAUPR={aupr:.2f}%')
        axes[0][col].set_xlabel('Recall')
        axes[0][col].set_xlim([0,1]); axes[0][col].set_ylim([0,1])

        axes[1][col].plot(fpr, tpr, color=c, linewidth=2)
        axes[1][col].plot([0,1],[0,1], '--', color=GRAY, alpha=0.5)
        axes[1][col].set_title(f'OOD ({name}) ROC\nAUROC={auroc:.2f}%')
        axes[1][col].set_xlabel('FPR')

    plt.tight_layout()
    path = os.path.join(save_dir, f'pr_roc_{fusion_name}.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ── 5. Per-head opinion heatmap ───────────────────────────────────────────────

def plot_per_head_opinions(model, dataloaders, ood_names, device,
                           fusion_name: str, save_dir: str,
                           n_samples: int = 500):
    """
    Heatmap of per-head vacuity u_i across λ heads for ID vs OOD samples.
    Shows how each head responds differently to ID vs near/far OOD.
    This is the key diagnostic for why near-OOD is hard.
    """
    import torch

    model.eval()

    def _collect_head_u(loader, max_samples):
        all_head_u = []
        collected  = 0
        with torch.no_grad():
            for x, _ in loader:
                if collected >= max_samples: break
                x = x.to(device)
                _, _, _, opinions, _, _ = model(x)
                # opinions: list of (P_i, u_i, b_i)
                head_u = torch.stack([u for _, u, _ in opinions],
                                      dim=1).cpu().numpy()  # (N, M)
                all_head_u.append(head_u)
                collected += x.size(0)
        return np.concatenate(all_head_u, axis=0)[:max_samples]

    id_head_u   = _collect_head_u(dataloaders['val'], n_samples)
    ood_head_us = {n: _collect_head_u(dataloaders['ood'][n], n_samples)
                   for n in ood_names}

    lambdas = [round(l, 3) for l in model.prior_lambdas]
    n_ood   = len(ood_names)

    fig, axes = plt.subplots(1, 1 + n_ood,
                              figsize=(4 * (1 + n_ood), 5))
    if n_ood == 0: axes = [axes]
    fig.suptitle(f'Per-Head Vacuity u_i — {fusion_name.upper()}\n'
                 f'(mean over {n_samples} samples per set)',
                 fontweight='bold')

    datasets = [('ID (CIFAR-10)', id_head_u)] + \
               [(f'OOD ({n})', ood_head_us[n]) for n in ood_names]

    vmin = min(d.mean(0).min() for _, d in datasets)
    vmax = max(d.mean(0).max() for _, d in datasets)

    for ax, (title, data) in zip(axes, datasets):
        mean_u = data.mean(0)   # (M,) mean per head
        std_u  = data.std(0)

        im = ax.bar(range(len(lambdas)), mean_u, yerr=std_u,
                    color=[plt.cm.RdYlBu_r(v/vmax) for v in mean_u],
                    capsize=4, alpha=0.85)
        ax.set_xticks(range(len(lambdas)))
        ax.set_xticklabels([f'λ={l}' for l in lambdas],
                            rotation=45, fontsize=8)
        ax.set_title(title)
        ax.set_ylabel('Mean vacuity u_i')
        ax.set_ylim(0, vmax * 1.15)

        # Annotate values
        for i, (m, s) in enumerate(zip(mean_u, std_u)):
            ax.text(i, m + s + vmax*0.01, f'{m:.3f}',
                    ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    path = os.path.join(save_dir, f'per_head_vacuity_{fusion_name}.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_weight_distribution(metrics: dict, lambdas: list, fusion_name: str, ood_names: list, save_dir: str):
    """
    Plot fusion weight distribution across heads for ID vs OOD.
    Shows which lambdas the fusion method prioritizes.
    """
    datasets = [('ID (val)', metrics['mean_weights'])]
    for n in ood_names:
        if f'weights_{n}' in metrics:
            datasets.append((f'OOD ({n})', metrics[f'weights_{n}']))
            
    n_sets = len(datasets)
    fig, axes = plt.subplots(1, n_sets, figsize=(4 * n_sets, 4), sharey=True)
    if n_sets == 1: axes = [axes]
    
    fig.suptitle(f'Head Weight Distribution — {fusion_name.upper()}', fontweight='bold')
    
    for ax, (title, weights) in zip(axes, datasets):
        w_vals = list(weights.values())
        ax.bar(range(len(lambdas)), w_vals, color=PALETTE.get(fusion_name, GRAY), alpha=0.8)
        ax.set_xticks(range(len(lambdas)))
        ax.set_xticklabels([f'λ={l}' for l in lambdas], rotation=45, fontsize=8)
        ax.set_title(title)
        ax.set_ylabel('Mean Weight')
        ax.set_ylim(0, max(w_vals)*1.2 if w_vals else 1.0)
        
        for i, v in enumerate(w_vals):
            ax.text(i, v + 0.01, f'{v:.2f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    path = os.path.join(save_dir, f'weight_distribution_{fusion_name}.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")

