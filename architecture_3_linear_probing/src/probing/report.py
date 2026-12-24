"""Aggregate-only plots; never used by fixture tests for research output."""
from pathlib import Path
import numpy as np
from .util import *

def plots(report,root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root.mkdir(parents=True,exist_ok=True)
    layer=report["layers"]; xs=list(LAYERS)
    fig,ax=plt.subplots(figsize=(9,5))
    for t in TRAITS:
        yy=[layer[str(l)]["metrics"]["primary"]["traits"][t]["pearson"] for l in xs]
        lo=[layer[str(l)]["intervals"][t+".pearson"]["low"] for l in xs]
        hi=[layer[str(l)]["intervals"][t+".pearson"]["high"] for l in xs]
        ax.plot(xs,np.array(yy,dtype=float),marker="o",label=t)
        ax.fill_between(xs,np.array(lo,dtype=float),np.array(hi,dtype=float),alpha=.12)
    ax.set(xlabel="Transformers hidden-state tuple index",ylabel="Pearson r",title="Validation-selected Ridge per layer (selection-biased)"); ax.legend(); fig.tight_layout(); fig.savefig(root/"validation_curves.png",dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    matrix=np.array([[layer[str(l)]["metrics"]["primary"]["traits"][t]["pearson"] for t in TRAITS] for l in xs],dtype=float)
    c=ax.imshow(matrix,aspect="auto",vmin=-1,vmax=1,cmap="coolwarm")
    ax.set(xticks=range(5),xticklabels=TRAITS,yticks=range(6),yticklabels=xs,title="Validation Pearson")
    fig.colorbar(c,ax=ax); fig.tight_layout(); fig.savefig(root/"validation_heatmap.png",dpi=160); plt.close(fig)
