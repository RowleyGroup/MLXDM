import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
U = "/root/.claude/uploads/9ab6bba6-cb06-5ee8-a848-0c3348f8f45e/"
def read(f):
    xy=[]; on=False
    for l in open(U+f):
        if l.startswith("##XYPOINTS"): on=True; continue
        if l.startswith("##END"): break
        if on and l.strip(): xy.append([float(v) for v in l.split(",")])
    return np.array(xy).T
# name, file, colour (fixed categorical order; slot 6 green reserved for tryptophan)
S = [("Adenosine","4e623879-adenosine.jdx","#257de0"),
     ("Guanine","3a0be4a5-guanodine.jdx","#f47230"),
     ("Cytosine","1491c78b-cytosine.jdx","#00b894"),
     ("Thymine","63d4c477-thymine.jdx","#e09a00"),
     ("Tyrosine","fc10296b-tyrosine.jdx","#e24d8b"),
     ("Tryptophan","3bf7bb87-tryptophan.jdx","#008a17")]
mode = sys.argv[1]  # lin or log
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":20,"axes.linewidth":1.4,
    "xtick.major.width":1.4,"ytick.major.width":1.4,"xtick.major.size":6,"ytick.major.size":6})
fig, ax = plt.subplots(figsize=(7,5.6), dpi=300)
lab = {"lin":{"Adenosine":(258,15.4,"center"),"Guanine":(201,20.6,"left"),"Cytosine":(282,10.9,"left"),
              "Thymine":(232,4.4,"center"),"Tyrosine":(283,2.0,"left"),"Tryptophan":(240,6.6,"center")},
       "log":{"Adenosine":(254,4.27,"right"),"Guanine":(201,4.40,"left"),"Cytosine":(283,4.05,"left"),
              "Thymine":(243,3.36,"center"),"Tyrosine":(280,2.88,"right"),"Tryptophan":(300,3.30,"left")}}[mode]
for name,f,c in S:
    x,y = read(f)
    yy = 10**y/1000 if mode=="lin" else y
    ax.plot(x,yy,color=c,lw=3,solid_capstyle="round",label=name)
    # small colour key dot beside label
ax.set_xlim(185,315)
if mode=="lin":
    ax.set_ylim(0,22.5); ax.set_ylabel(r"$\varepsilon$ (10$^3$ M$^{-1}$ cm$^{-1}$)")
else:
    ax.set_ylim(1.7,4.55); ax.set_ylabel(r"log $\varepsilon$")
ax.set_xlabel("Wavelength (nm)")
for s in ("top","right"): ax.spines[s].set_visible(False)
for s in ("left","bottom"): ax.spines[s].set_color("#444444")
ax.tick_params(colors="#333333")
ax.grid(axis="y",color="#e6e6e6",lw=1); ax.set_axisbelow(True)
ax.axvspan(250,290,color="#ececec",lw=0,zorder=0)
ax.text(270,ax.get_ylim()[1],"250–290 nm",ha="center",va="bottom",fontsize=17,color="#555555")
loc = "upper right" if mode=="lin" else "lower left"
ax.legend(frameon=False,fontsize=17,loc=loc,handlelength=1.3,labelspacing=0.3,borderaxespad=0.1)
fig.tight_layout()
fig.savefig(f"/home/user/MLXDM/figures/uv_spectra_{mode}.png",dpi=300,facecolor="white")
