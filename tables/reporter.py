# =============================================================================
# tables/reporter.py — All paper tables for Dempster-EDL
# =============================================================================

import os
import numpy as np
import pandas as pd


def _fmt(m, s, decimals=2):
    return f"{m:.{decimals}f}±{s:.{decimals}f}"

def _agg(results, key):
    vals = [r['metrics'].get(key, float('nan')) for r in results]
    vals = [v for v in vals if not np.isnan(float(v))]
    if not vals: return float('nan'), float('nan')
    return float(np.mean(vals)), float(np.std(vals))


def build_summary(all_results: dict) -> dict:
    """
    Build aggregated summary dict for all fusion methods.
    Returns {fusion: {'mean': {...}, 'std': {...}}}
    """
    summary = {}
    for fusion, results in all_results.items():
        if not results: continue
        keys = results[0]['metrics'].keys()
        means = {k: _agg(results, k)[0] for k in keys}
        stds  = {k: _agg(results, k)[1] for k in keys}
        summary[fusion] = {'mean': means, 'std': stds}
    return summary


def save_table_a(all_results: dict, ood_names: list,
                 save_dir: str, exp_tag: str = 'classical'):
    """
    Table A — Re-EDL paper format.
    Columns: Method | Cls Acc | Mis-detect AUPR | OOD AUPR per dataset
    """
    rows = []
    for fusion, results in all_results.items():
        if not results: continue
        row = {'Method': fusion}
        row['Cls Acc']     = _fmt(*_agg(results, 'cls_acc'))
        row['Mis Detect']  = _fmt(*_agg(results, 'mis_detect_aupr'))
        for n in ood_names:
            row[f'OOD ({n}) AUPR'] = _fmt(*_agg(results, f'aupr_{n}'))
        rows.append(row)

    df = pd.DataFrame(rows)
    path = os.path.join(save_dir, f'table_A_{exp_tag}.csv')
    df.to_csv(path, index=False)
    print(f"\nTable A (Re-EDL format):")
    print(df.to_string(index=False))
    return df


def save_table_b(all_results: dict, ood_names: list,
                 save_dir: str, exp_tag: str = 'classical'):
    """
    Table B — Deep Ensemble format.
    Columns: Method | Cls Acc | NLL | Brier | ECE | AURC | OOD AUROC+FPR per dataset
    """
    rows = []
    for fusion, results in all_results.items():
        if not results: continue
        row = {'Method': fusion}
        for k, label in [('cls_acc','Cls Acc'), ('nll','NLL'),
                          ('brier','Brier'), ('ece','ECE'), ('aurc','AURC')]:
            row[label] = _fmt(*_agg(results, k), decimals=4 if k != 'cls_acc' else 2)
        for n in ood_names:
            row[f'AUROC ({n})'] = _fmt(*_agg(results, f'auroc_{n}'))
            row[f'FPR95 ({n})'] = _fmt(*_agg(results, f'fpr95_{n}'), decimals=4)
        rows.append(row)

    df = pd.DataFrame(rows)
    path = os.path.join(save_dir, f'table_B_{exp_tag}.csv')
    df.to_csv(path, index=False)
    print(f"\nTable B (Deep Ensemble format):")
    print(df.to_string(index=False))
    return df


def save_table_c(all_results: dict, ood_names: list,
                 save_dir: str, exp_tag: str = 'classical'):
    """
    Table C — Efficiency + Diversity.
    Columns: Method | Params | Train(s) | Inf(ms) | Final Δb | Final Var(P̂)
    """
    rows = []
    for fusion, results in all_results.items():
        if not results: continue
        r0  = results[0]
        div = r0.get('diversity', {})
        row = {
            'Method':    fusion,
            'Params(M)': f"{r0['metrics'].get('param_count',0)/1e6:.2f}",
            'Train(s)':  f"{r0['metrics'].get('train_time_s',0):.0f}",
            'Inf(ms)':   f"{r0['metrics'].get('inference_ms',0):.3f}",
            'Final Δb':  f"{div.get('delta_b', float('nan')):.5f}",
            'Final Var': f"{div.get('var_P', float('nan')):.5f}",
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    path = os.path.join(save_dir, f'table_C_{exp_tag}.csv')
    df.to_csv(path, index=False)
    print(f"\nTable C (Efficiency + Diversity):")
    print(df.to_string(index=False))
    return df


def save_table_paper_comparison(all_results: dict, ood_names: list,
                                 save_dir: str, exp_tag: str = 'classical'):
    """
    Full comparison table including baselines.
    Includes Re-EDL and Deep Ensemble numbers for direct comparison.
    """
    # Paper baselines (CIFAR-10, VGG16-BN)
    baselines = {
        'Re-EDL (λ=0.8)': {
            'cls_acc': ('89.12', '—'),
            'mis_detect_aupr': ('42.66', '—'),
            'aupr_SVHN': ('89.9', '—'),
            'aupr_CIFAR100': ('88.31', '—'),
        },
        'Deep Ensemble (5)': {
            'cls_acc': ('92.55', '—'),
            'mis_detect_aupr': ('—', '—'),
            'aupr_SVHN': ('84.77', '—'),
            'aupr_CIFAR100': ('89.15', '—'),
        },
    }

    rows = []

    # Our methods
    for fusion, results in all_results.items():
        if not results: continue
        m_acc, s_acc   = _agg(results, 'cls_acc')
        m_mis, s_mis   = _agg(results, 'mis_detect_aupr')
        row = {
            'Method':       f'Ours ({fusion})',
            'Cls Acc':      _fmt(m_acc, s_acc),
            'Mis-det AUPR': _fmt(m_mis, s_mis),
        }
        for n in ood_names:
            row[f'OOD AUPR ({n})'] = _fmt(*_agg(results, f'aupr_{n}'))
        rows.append(row)

    # Baselines
    for name, vals in baselines.items():
        row = {'Method': name}
        row['Cls Acc']      = vals['cls_acc'][0]
        row['Mis-det AUPR'] = vals['mis_detect_aupr'][0]
        for n in ood_names:
            key = f'aupr_{n}'
            row[f'OOD AUPR ({n})'] = vals.get(key, ('—','—'))[0]
        rows.append(row)

    df = pd.DataFrame(rows)
    path = os.path.join(save_dir, f'table_paper_comparison_{exp_tag}.csv')
    df.to_csv(path, index=False)
    print(f"\nPaper Comparison Table:")
    print(df.to_string(index=False))
    return df


def save_all_tables(all_results: dict, ood_names: list,
                    save_dir: str, exp_tag: str = 'classical'):
    """Save all four tables."""
    os.makedirs(save_dir, exist_ok=True)
    save_table_a(all_results, ood_names, save_dir, exp_tag)
    save_table_b(all_results, ood_names, save_dir, exp_tag)
    save_table_c(all_results, ood_names, save_dir, exp_tag)
    save_table_paper_comparison(all_results, ood_names, save_dir, exp_tag)
    print(f"\n✅ All tables saved to {save_dir}")
