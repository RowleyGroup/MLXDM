"""UV spectra of nucleic-acid components vs aromatic amino acids (NIST JCAMP-DX, log epsilon).
Usage: python uv_spectra_plot.py <data_dir> lin|log"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

D, mode = sys.argv[1].rstrip("/") + "/", sys.argv[2]

def read(f):
    xy, on = [], False
    for l in open(D + f):
        if l.startswith("##XYPOINTS"): on = True; continue
        if l.startswith("##END"): break
        if on and l.strip(): xy.append([float(v) for v in l.split(",")])
    return np.array(xy).T

# nucleic-acid components: solid, cool hues; aromatic amino acids: dashed, warm hues
NA = [("Adenosine", "4e623879-adenosine.jdx", "#257de0"),
      ("Guanine",   "3a0be4a5-guanodine.jdx", "#6a4ce2"),
      ("Cytosine",  "1491c78b-cytosine.jdx",  "#00a888"),
      ("Thymine",   "63d4c477-thymine.jdx",   "#008a17")]
AA = [("Tyrosine",   "fc10296b-tyrosine.jdx",   "#e24d8b"),
      ("Tryptophan", "3bf7bb87-tryptophan.jdx", "#f47230")]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 20, "axes.linewidth": 1.4,
    "xtick.major.width": 1.4, "ytick.major.width": 1.4, "xtick.major.size": 6, "ytick.major.size": 6})
fig = plt.figure(figsize=(7, 7.2), dpi=300)
ax = fig.add_axes([0.17, 0.33, 0.78, 0.6])

def handles(group, ls):
    out = []
    for name, f, c in group:
        x, y = read(f)
        yy = 10**y / 1000 if mode == "lin" else y
        ax.plot(x, yy, color=c, lw=3.2, ls=ls, dash_capstyle="round", solid_capstyle="round", zorder=3)
        out.append(Line2D([], [], color=c, lw=3.2, ls=ls, dash_capstyle="round", label=name))
    return out
hN = handles(NA, "-")
hP = handles(AA, (0, (3, 1.6)))

ax.set_xlim(185, 315)
if mode == "lin":
    ax.set_ylim(0, 22.5); ax.set_ylabel(r"$\varepsilon$ (10$^3$ M$^{-1}$ cm$^{-1}$)")
else:
    ax.set_ylim(1.7, 4.5); ax.set_ylabel(r"log $\varepsilon$")
ax.set_xlabel("Wavelength (nm)")
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color("#444444")
ax.tick_params(colors="#333333")
ax.grid(axis="y", color="#e6e6e6", lw=1); ax.set_axisbelow(True)

ax.axvspan(250, 290, color="#f1f1f1", lw=0, zorder=0)
for wl in (260, 280):
    ax.axvline(wl, color="#333333", lw=1.6, ls=(0, (5, 3)), zorder=2)
    ax.text(wl, ax.get_ylim()[1], f"A$_{{{wl}}}$", ha="center", va="bottom", fontsize=18, color="#191919")

kw = dict(frameon=False, fontsize=17, title_fontsize=17, handlelength=1.9, labelspacing=0.25,
          loc="upper left")
l1 = fig.legend(handles=hN, title="Nucleic acid", bbox_to_anchor=(0.10, 0.215), **kw)
l2 = fig.legend(handles=hP, title="Aromatic amino acid", bbox_to_anchor=(0.50, 0.215), **kw)
for l in (l1, l2):
    l._legend_box.align = "left"; l.get_title().set_fontweight("bold")
fig.savefig(f"uv_spectra_{mode}.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.15)
