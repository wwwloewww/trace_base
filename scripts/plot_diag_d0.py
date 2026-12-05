"""Render D0 epoch means and gradient peaks from persisted training reports."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

def main():
    summary = json.loads((ROOT / 'reports/diag_d0_training_structure.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    for route, data in summary['training_curves'].items():
        epochs = data['observed_epochs']
        points = [e['epoch'] - 1 + e['steps'] / data['steps_per_full_epoch'] for e in epochs]
        line, = axes[0].plot(points, [e['mean_loss'] for e in epochs], marker='o', label=route)
        color = line.get_color()
        report = json.loads((ROOT / f'runs/{route}-cspd-repair-dev-r2/train-a100-cspd-s17-result/training/training-report.json').read_text())['training']
        history = report['history']
        axes[1].plot([h['step']/data['steps_per_full_epoch'] for h in history],
                     [h['gradient_norm'] for h in history], color=color, alpha=.65)
        peak = data['gradient_peak']
        x = peak['step']/data['steps_per_full_epoch']
        axes[1].scatter([x], [peak['gradient_norm']], color=color, zorder=3)
        axes[1].annotate(f"{route}: {peak['gradient_norm']:.2f} (step {peak['step']})",
                         (x, peak['gradient_norm']), xytext=(8, 7), textcoords='offset points', fontsize=8)
    axes[0].set(title='Recorded step-loss mean per epoch', ylabel='Training loss')
    axes[0].legend()
    axes[1].set(title='Gradient norm and global peak', ylabel='Gradient norm (log scale)', yscale='log')
    axes[1].set_ylim(top=60)
    for ax in axes:
        ax.set_xlabel('Completed epoch equivalents')
        ax.grid(alpha=.2)
    fig.suptitle('D0: four historical v2 runs (different datasets; Kimi final epoch partial)')
    for extension in ('png', 'pdf'):
        fig.savefig(ROOT / f'reports/diag_d0_training_curves.{extension}', dpi=180)

if __name__ == '__main__':
    main()
