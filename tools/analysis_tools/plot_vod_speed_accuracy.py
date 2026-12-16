"""Accuracy vs inference speed of the VoD models (README figure).

Numbers: VoD val, final epoch of each config in configs/vod/; FPS on one A40, batch 1, median of 3 runs
(repro/fps_a40.sh). Usage: python tools/analysis_tools/plot_vod_speed_accuracy.py [out.png]
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# name, input, FPS, mAP entire area, mAP RoI, colour (validated categorical palette, fixed order)
MODELS = [
    ('BEVDet-R50', 'Camera', 39.2, 13.48, 32.69, '#257de0'),
    ('PointPillars', 'Radar, 1 scan', 88.8, 41.39, 64.85, '#f47230'),
    ('PointPillars', 'Radar, 5 scans', 86.0, 45.34, 67.62, '#00b894'),
    ('PointPillars', 'LiDAR', 27.1, 58.85, 79.40, '#f2a600'),
    ('LXL', 'Camera + radar', 13.3, 54.23, 70.78, '#ee7fac'),
]
# label offsets in points (dx, dy, horizontal alignment): 5 scans sits above 1 scan, so its label goes above
OFFSETS = {'Radar, 5 scans': (-9, 6, 'right'), 'Radar, 1 scan': (-9, -8, 'right')}
TEXT, GRID = '#1f1f1f', '#e6e6e6'


def main(out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
    for ax, col, title in ((axes[0], 3, 'Entire annotated area'), (axes[1], 4, 'Region of interest')):
        for m in MODELS:
            ax.scatter(m[2], m[col], s=90, color=m[5], edgecolor='white', linewidth=2, zorder=3)
            dx, dy, ha = OFFSETS.get(m[1], (9, -4, 'left'))
            ax.annotate(f'{m[0]}\n{m[1]}', (m[2], m[col]), xytext=(dx, dy), textcoords='offset points',
                        ha=ha, va='bottom' if dy > 0 else 'top', fontsize=8.5, color=TEXT, linespacing=1.1)
        ax.set_title(title, fontsize=11, color=TEXT, loc='left')
        ax.set_xlabel('Inference speed (FPS on one A40, higher is faster)', fontsize=9.5, color=TEXT)
        ax.set_ylabel('mAP (%) ↑', fontsize=9.5, color=TEXT)
        ax.set_xlim(0, 100)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color('#b0b0b0')
        ax.tick_params(colors='#555555', labelsize=8.5)
    axes[0].set_ylim(0, 70)
    axes[1].set_ylim(20, 90)
    fig.suptitle('VoD validation set: accuracy vs. speed (final epoch, batch size 1)', fontsize=11.5,
                 color=TEXT, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor='white')
    print('saved', out)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'resources/vod/accuracy_vs_fps.png')
