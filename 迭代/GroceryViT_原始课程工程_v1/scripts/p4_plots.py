"""Figures use only measured train and validation results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm
from matplotlib.ticker import PercentFormatter


def plot(out, aggregate, curves, matrices, cache):
    names = list(curves)
    blue, green, orange = "#255E97", "#07816D", "#C05421"
    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                         "text.color":"#17334A", "axes.labelcolor":"#17334A"})
    def save(fig, file):
        fig.savefig(out/(file+".png"), dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    fig, axes = plt.subplots(3,5, figsize=(16,8), layout="constrained", sharex=True)
    for j,name in enumerate(names):
        for i,metric in enumerate(("loss","fine_accuracy","coarse_accuracy")):
            ax = axes[i,j]
            for split,color in (("train",blue),("val",orange)):
                data = np.array([[float(r[split+"_"+metric]) for r in h] for h in curves[name]])
                for trace in data:
                    ax.plot(range(1,21), trace, color=color, lw=.7, alpha=.28)
                ax.plot(range(1,21), data.mean(0), color=color, lw=2, label=split)
            if not i:
                ax.set_title(name, weight="bold")
                ax.set_ylim(bottom=0)
            else:
                ax.set_ylim(0,1.01)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            if not j:
                ax.set_ylabel(metric.replace("_"," ").capitalize())
            if i == 2:
                ax.set_xlabel("Epoch")
            ax.grid(axis="y",alpha=.18)
            ax.set_xticks([1,5,10,15,20])
    axes[0,0].legend(frameon=False)
    fig.suptitle("Training and validation   /   Thin lines show each seed, bold lines show means", weight="bold")
    save(fig, "curves")

    for level in ("fine","coarse"):
        fig, axes = plt.subplots(2,3,figsize=(14,9), layout="constrained")
        peak = max(matrices[k][level].max() for k in names)
        for ax,name in zip(axes.flat,names):
            mat = matrices[name][level]
            im = ax.imshow(mat, cmap="Blues", norm=PowerNorm(.5,vmin=0,vmax=peak), interpolation="nearest")
            ax.set(title=name, xlabel="Predicted index", ylabel="True index")
        axes[1,2].axis("off")
        axes[1,2].text(.06,.7,"Validation only\n296 images × 3 seeds\nCounts summed across runs\nSquare-root color scale",
                       va="top",fontsize=14,linespacing=1.7)
        fig.colorbar(im, ax=axes[1,2], label="Count", shrink=.82)
        fig.suptitle(level.capitalize()+" classification   /   Best checkpoints", weight="bold")
        save(fig,level+"_confusion")

    fig, axes = plt.subplots(1,2,figsize=(12,4.3),layout="constrained")
    for ax,level in zip(axes,("fine","coarse")):
        for offset,metric,color in ((-.17,"accuracy",blue),(.17,"macro_f1",green)):
            key = level+"_"+metric
            vals = [r[key+"_mean"] for r in aggregate]
            ax.bar(np.arange(5)+offset, vals, width=.31, color=color, label=metric.replace("_"," "),
                   yerr=[r[key+"_sd"] for r in aggregate], capsize=3)
        ax.set_xticks(range(5),names)
        ax.set_ylim(0,1)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(level.capitalize()+" labels")
        ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.suptitle("Validation   /   Mean ± sample SD across three seeds",weight="bold")
    save(fig,"performance")

    fig, axes = plt.subplots(1,3,figsize=(14,4.2),layout="constrained")
    for ax, group, title in zip(axes[:2],(aggregate[:3],aggregate[3:]),("Frozen backbone · head training","Online fine-tuning")):
        x = [r["model"] for r in group]
        tr = np.array([r["train_s_mean"] for r in group])
        va = np.array([r["val_s_mean"] for r in group])
        ax.bar(x,tr,color=blue,label="Train",width=.6)
        bars = ax.bar(x,va,bottom=tr,color=green,label="Validate",width=.6)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in tr+va], padding=3)
        ax.set_ylim(0,(tr+va).max()*1.35)
        ax.set_title(title)
        ax.set_ylabel("Mean seconds per 20 epochs")
        ax.legend(frameon=False, ncol=2)
    vals = [sum(v["extract_s"] for k,v in cache.items() if k.startswith(b)) for b in ("resnet18","deit_tiny")]
    bars = axes[2].bar(["ResNet18","DeiT-Tiny"], vals, color=orange, width=.55)
    axes[2].bar_label(bars,fmt="%.2f",padding=3)
    axes[2].set_ylim(0,max(vals)*1.25)
    axes[2].set(title="One-time feature extraction",ylabel="Seconds for train + validation")
    fig.suptitle("CPU cost   /   Separate scales, excluding checkpoint I/O",weight="bold")
    save(fig,"efficiency")
