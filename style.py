import os
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
COL = dict(cd='#2a78d6', interval='#eb6834', rkc='#1baf7a', rock='#eda100', ink='#0b0b0b', mute='#52514e')
STY = dict(cd=dict(color=COL['cd'], marker='o', ls='-', label='CD adaptive'),
           interval=dict(color=COL['interval'], marker='s', ls='--', label='interval projection'),
           rkc=dict(color=COL['rkc'], marker='^', ls='-.', label='RKC2'),
           rock=dict(color=COL['rock'], marker='D', ls=':', label='ROCK2'))
for v in STY.values(): v.update(lw=1.6, ms=4.5, mec='white', mew=0.6)
mpl.rcParams.update({'font.size': 8.5, 'axes.titlesize': 8.5, 'axes.labelsize': 8.5, 'legend.fontsize': 7.5,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': COL['mute'], 'axes.linewidth': 0.6, 'xtick.color': COL['mute'], 'ytick.color': COL['mute'],
    'axes.labelcolor': COL['ink'], 'text.color': COL['ink'], 'grid.color': '#dddcd8', 'grid.linewidth': 0.5,
    'axes.grid': True, 'axes.axisbelow': True, 'legend.frameon': False, 'pdf.fonttype': 42,
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03,
    'xtick.minor.visible': False, 'ytick.minor.visible': False})
def save(fig, name):
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures'); os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, name + '.pdf')); fig.savefig(os.path.join(d, name + '.png'), dpi=110); plt.close(fig)
