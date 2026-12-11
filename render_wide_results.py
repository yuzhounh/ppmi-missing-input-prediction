"""Plot held-out permutation importance from aggregate fold summaries."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from publication_figure_layout import save_publication_figure

FEATURE_LABELS={
    'age':'Age at enrollment',
    'sex':'Sex',
    'education':'Education',
    'duration':'Diagnosis duration',
    'moca':'MoCA',
    'part2':'MDS-UPDRS II',
    'part3':'MDS-UPDRS III (OFF)',
    'scopa':'SCOPA-AUT',
    'seadl':'MSEADLG',
    'part1':'MDS-UPDRS I',
    'hy':'H&Y',
    'pigd':'PIGD',
    'treatment':'PD treatment',
    'bmi':'BMI',
    'rbdsq':'RBDSQ',
    'upsit':'UPSIT',
    'handed':'Handedness',
    'part4':'MDS-UPDRS IV',
    'hvlt_immediate':'HVLT-R immediate',
    'hvlt_retention':'HVLT-R retention',
    'hvlt_discrimination':'HVLT-R discrimination',
    'benton':'BJLO',
    'lns':'LNS',
    'sdmt':'SDMT',
    'animal_fluency':'Animal fluency',
    'gds':'GDS',
    'ess':'ESS',
    'stai_state':'STAI-State',
    'stai_trait':'STAI-Trait',
}

def display_name(key):return FEATURE_LABELS.get(key,str(key).replace('_',' '))

def main():
    output = Path(__file__).resolve().parent / "outputs"
    (output / "figures").mkdir(exist_ok=True)
    ranks = pd.read_csv(output / "wide_permutation_summary.csv")
    byfold = pd.read_csv(output / "wide_permutation_by_fold.csv")
    ranks=ranks.sort_values('brier_increase')
    plt.rcParams.update({'font.family':['Arial', 'DejaVu Sans'],'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,ax=plt.subplots(figsize=(7.6,8.6),constrained_layout=True)
    for i,row in enumerate(ranks.itertuples()):
        g=byfold[byfold.feature==row.feature]
        ax.scatter(g.mean_brier_increase,np.full(len(g),i),color='#9eb5c6',s=15,alpha=.65)
        ax.scatter(row.brier_increase,i,color='#174761',s=28,zorder=3)
    ax.set_yticks(range(len(ranks)),[display_name(f) for f in ranks.feature],fontsize=8.5)
    ax.axvline(0,color='#888888',lw=.8);ax.set_xlabel('Held-out Brier increase after permutation')
    ax.spines[['top','right']].set_visible(False)
    save_publication_figure(fig, output / 'figures' / 'wide_permutation_importance.pdf')
    plt.close(fig)


if __name__ == "__main__":
    main()
