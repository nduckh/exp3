#!/usr/bin/env python3
# =============================================================================
# main.py — Mixture-of-Experts EDL (Dempster-EDL)
# =============================================================================

import os, argparse, torch
import numpy as np
import pandas as pd

from config import (ID_DATASET, NUM_HEADS, LAMBDA_MIN, LAMBDA_MAX,
                    NUM_EPOCHS, NUM_RUNS, SEED, OUTPUT_DIR, out, MAX_WEIGHT,
                    LDIV_COEFF)
from data        import get_dataloaders
from experiment  import run_one, eval_cifar10c_best
from tables      import save_all_tables, build_summary
from plots       import (plot_diversity_evolution, plot_metrics_comparison,
                        plot_u_separation, plot_pr_roc, plot_weight_distribution)

def parse_args():
    parser = argparse.ArgumentParser(description="Dempster-EDL Mixture Training")
    parser.add_argument('--fusion', type=str, default='average',
                        choices=['average', 'product', 'selective'],
                        help='Fusion mode (default: average)')
    parser.add_argument('--runs', type=int, default=NUM_RUNS,
                        help=f'Number of runs to average (default: {NUM_RUNS})')
    parser.add_argument('--epochs', type=int, default=NUM_EPOCHS,
                        help=f'Number of epochs (default: {NUM_EPOCHS})')
    parser.add_argument('--heads', type=int, default=NUM_HEADS)
    parser.add_argument('--max-weight', type=float, default=MAX_WEIGHT,
                        help=f'Max weight cap for any single head (default: {MAX_WEIGHT})')
    parser.add_argument('--exp', type=str, default=None,
                        choices=['classical', 'cifar100', 'lt_mild', 'lt_heavy'],
                        help='Specific experiment to run (default: runs all)')
    parser.add_argument('--eval-c10c', action='store_true',
                        help='Run CIFAR-10-C evaluation after training classic experiment')
    parser.add_argument('--use-ldiv', action='store_true',
                        help='Enable diversity loss (Entropy Regularization) for mixing weights')
    parser.add_argument('--ldiv-coeff', type=float, default=LDIV_COEFF,
                        help=f'Strength of diversity loss (default: {LDIV_COEFF})')
    return parser.parse_args()

def main():
    args = parse_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Define experiments to run
    EXP_CONFIGS = {
        'classical': {'dataset': 'cifar10', 'ratio': None},
        'cifar100':  {'dataset': 'cifar100', 'ratio': None},
        'lt_mild':   {'dataset': 'cifar10_lt', 'ratio': 0.1},
        'lt_heavy':  {'dataset': 'cifar10_lt', 'ratio': 0.01},
    }

    if args.exp:
        exps_to_run = [args.exp]
    else:
        print("\n🚀 No specific experiment selected. Running FULL suite ...")
        exps_to_run = list(EXP_CONFIGS.keys())

    for exp_tag in exps_to_run:
        conf = EXP_CONFIGS[exp_tag]
        dataset_name = conf['dataset']
        ratio = conf['ratio']

        print(f"\n{'='*70}")
        print(f"  RUNNING EXPERIMENT: {exp_tag.upper()} ({dataset_name})")
        print(f"  Fusion  : {args.fusion.upper()}")
        print(f"  Heads   : {args.heads}  λ=[{LAMBDA_MIN}, {LAMBDA_MAX}]")
        print(f"  Runs    : {args.runs}  |  Epochs: {args.epochs}")
        print(f"  Max Wt  : {args.max_weight}")
        print(f"{'='*70}")

        # 1. Data
        dataloaders, num_classes, _ = get_dataloaders(dataset_name, ratio)
        ood_names = list(dataloaders['ood'].keys())

        # 2. Training
        all_results = {args.fusion: []}
        
        for run_id in range(args.runs):
            result = run_one(
                fusion=args.fusion,
                dataloaders=dataloaders,
                num_classes=num_classes,
                ood_names=ood_names,
                run_id=run_id,
                num_heads=args.heads,
            max_weight=args.max_weight,
            exp_tag=exp_tag,
            use_ldiv=args.use_ldiv,
            ldiv_coeff=args.ldiv_coeff
        )
            all_results[args.fusion].append(result)

        # 3. Tables and Plots
        print(f"\n  Finalising results for {exp_tag} ...")
        exp_save_dir = os.path.join(OUTPUT_DIR, exp_tag)
        os.makedirs(exp_save_dir, exist_ok=True)
        
        save_all_tables(all_results, ood_names, exp_save_dir, exp_tag=exp_tag)

        # 4. Generate Plots
        plot_dir = os.path.join(exp_save_dir, 'plots')
        os.makedirs(plot_dir, exist_ok=True)

        # Best model for visualisations
        best_res = max(all_results[args.fusion], key=lambda x: x['metrics']['cls_acc'])
        
        from architecture import DempsterEDL
        from models import get_backbone
        from experiment.ckpt import ckpt_dir
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        backbone = get_backbone(num_classes=num_classes)
        model = DempsterEDL(backbone, num_classes, num_heads=args.heads, 
                            lambda_min=LAMBDA_MIN, lambda_max=LAMBDA_MAX,
                            fusion=args.fusion, max_weight=args.max_weight).to(device)
        
        # Load best weights
        best_ckpt = os.path.join(ckpt_dir(args.fusion, best_res['run_id'], exp_tag), 'best.pt')
        if os.path.exists(best_ckpt):
            ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(ckpt['model'])
            
        print(f"  Generating plots ...")
        plot_diversity_evolution(all_results, plot_dir)
        plot_u_separation(model, dataloaders, ood_names, device, args.fusion, plot_dir)
        plot_pr_roc(model, dataloaders, ood_names, device, args.fusion, plot_dir)
        
        lambdas = [round(l, 3) for l in model.prior_lambdas]
        plot_weight_distribution(best_res['metrics'], lambdas, args.fusion, ood_names, plot_dir)

        # 5. CIFAR-10-C (Optional for classical)
        if args.eval_c10c and exp_tag == 'classical':
            print(f"\n  Evaluating CIFAR-10-C shift robustness ...")
            c10c_metrics = eval_cifar10c_best(args.fusion, num_classes, 
                                              num_heads=args.heads, 
                                              num_runs=args.runs, 
                                              max_weight=args.max_weight, 
                                              exp_tag=exp_tag)
            # Save C10C results to CSV
            if c10c_metrics:
                rows = []
                row = {'Method': args.fusion, 'Exp': exp_tag}
                for sev in [1, 2, 3, 4, 5]:
                    row[f'AUPR C={sev}'] = f"{c10c_metrics.get(f'aupr_sev_{sev}', 0):.2f}%"
                    row[f'Acc C={sev}']  = f"{c10c_metrics.get(f'acc_sev_{sev}',  0):.2f}%"
                row['AUPR mean'] = f"{c10c_metrics.get('aupr_mean', 0):.2f}%"
                row['Acc mean']  = f"{c10c_metrics.get('acc_mean',  0):.2f}%"
                rows.append(row)
                df = pd.DataFrame(rows)
                df.to_csv(os.path.join(exp_save_dir, 'cifar10c_results.csv'), index=False)

    print(f"\n✅ All experiments completed. Results in {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
