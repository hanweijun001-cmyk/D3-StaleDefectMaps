"""Render D3 journal figures from saved paired bootstrap scores."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np
import e3_missing as M

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs"
OUT = ROOT / "paper" / "figures"
MM = 1 / 25.4
GREY = "#666666"
STYLE = {
    "miss_strong": ("#D55E00", "v", "miss-strong"),
    "miss_rand": ("#E69F00", "o", "miss-random"),
    "miss_weak": ("#56B4E9", "^", "miss-weak"),
    "all": ("#0072B2", "s", "true map"),
    "stale": ("#E69F00", "o", "stale map"),
    "refreshed": ("#009E73", "D", "refreshed (20 frames)"),
}
MISSING = ("miss_strong", "miss_rand", "miss_weak", "all")
REFRESH = ("stale", "refreshed", "all")
AP = r"AP$_{\mathrm{small}}$"
mpl.rcParams.update({
    "font.family": "Arial", "font.size": 7, "pdf.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial", "mathtext.tt": "Arial", "mathtext.cal": "Arial",
    "mathtext.fallback": None, "axes.linewidth": .6,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.labelsize": 6, "ytick.labelsize": 6,
    "xtick.major.width": .6, "ytick.major.width": .6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "text.color": "#222222", "axes.edgecolor": "#333333",
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600)
    plt.close(fig)


def scores(folder, arms):
    result = {}
    with np.load(RUN / folder / "scores.npz") as data:
        for d in M.DENS:
            for arm in arms:
                values = np.stack([data[M.key(d, r, arm)][:, 1] for r in M.SEEDS])
                assert values.shape == (3, 2001)
                means = values.mean(axis=0)
                result[d, arm] = values[:, 0], means[0], np.percentile(means[1:], [2.5, 97.5])
        return data["clean"][0, 1], result


def deltas(folder, arms):
    """Paired difference arm - true map ('all'), per sensor, mean and 95% CI over the same bootstrap rows."""
    result = {}
    with np.load(RUN / folder / "scores.npz") as data:
        for d in M.DENS:
            ref = np.stack([data[M.key(d, r, "all")][:, 1] for r in M.SEEDS])
            for arm in arms:
                values = np.stack([data[M.key(d, r, arm)][:, 1] for r in M.SEEDS]) - ref
                means = values.mean(axis=0)
                result[d, arm] = values[:, 0], means[0], np.percentile(means[1:], [2.5, 97.5]), means
    return result


def comparison(name, panels, arms, pair=None):
    fig, axes = plt.subplots(1, 2, figsize=(183*MM, 72*MM), sharey=True)
    fig.subplots_adjust(left=.075, right=.985, top=.89, bottom=.27, wspace=.10)
    lower = min(v[2][0] for table in panels for v in table.values()) - (.9 if pair else 0)
    for ax, table, letter, title in zip(
            axes, panels, "ab", ["UAVDT", "SeaDronesSee"]):
        ax.text(0, 1.06, letter, weight="bold", transform=ax.transAxes)
        ax.text(.052, 1.06, title, transform=ax.transAxes)
        ax.set(xlim=(-.5, 2.6), ylim=(np.floor(lower) - .5, 1.2),
               xlabel="Defect density")
        ax.set_xticks(range(3), ["0.03%", "0.25%", "1%"])
        ax.tick_params(labelleft=True)
        ax.axhline(0, color=STYLE["all"][0], lw=.8, ls=(0, (4, 3)), zorder=0)
        ax.text(-.45, .3, "true map", color="#333333", ha="left", va="bottom")
        for i, d in enumerate(M.DENS):
            for j, arm in enumerate(arms):
                color, marker, _ = STYLE[arm]
                x = i + (j - (len(arms)-1)/2) * .26
                sensors, mean, (lo, hi) = table[d, arm][:3]
                ax.vlines(x, lo, hi, color=color, lw=1, zorder=1)
                ax.plot(x + np.array([-.077, -.041, .065]), sensors, ls="none",
                        marker=marker, ms=2.1, mec=color, mew=.55, mfc="white")
                ax.plot(x, mean, marker=marker, ms=4, color=color,
                        mec="#333333", mew=.3, zorder=3)
            if pair:
                a, b, label = pair
                diff = table[d, a][3] - table[d, b][3]; lo_, hi_ = np.percentile(diff[1:], [2.5, 97.5])
                sig = lo_ > 0 or hi_ < 0
                y = min(table[d, k][2][0] for k in arms) - .25
                ax.text(i, y, f"{label}\n{diff[0]:+.2f}", ha="center", va="top", fontsize=6,
                        weight="bold" if sig else "normal", color="#222222" if sig else "#888888")
    axes[0].set_ylabel("Δ" + AP + " vs true map (points)")
    handles = [Line2D([], [], ls="none", marker=m, color=c, ms=4.5,
                      mec="#333333", mew=.3, label=t)
               for c, m, t in (STYLE[k] for k in arms)]
    fig.legend(handles=handles, loc="lower center", ncol=len(arms),
               frameon=False, handlelength=1, handletextpad=.5)
    save(fig, name)


def loso():
    def table(path, cols):
        rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in path.read_text(encoding="utf-8").splitlines()
                if line.startswith("| ") and not line.startswith("| dropped") and not line.startswith("| ---")]
        rows = [r for r in rows if r[0] != "min over drops"]
        full = [float(rows[0][c]) for c in cols]
        drops = [(r[0].split("|")[-1].replace(".MP4", "") if "|" in r[0] else r[0], [float(r[c]) for c in cols]) for r in rows[1:]]
        return full, drops
    u_full, u = table(RUN / "e3/e3_loso.md", (1, 2))
    lines = (RUN / "e5_checks.md").read_text(encoding="utf-8").splitlines()
    k = next(i for i, l in enumerate(lines) if l.startswith("## (2)"))
    rows = [l for l in lines[k:] if l.startswith("| ") and not l.startswith("| dropped") and not l.startswith("| ---") and not l.startswith("| min")]
    def parse(l):
        name, rest = l[2:].split(" | ", 1) if not l.startswith("| video|") else (l.split(".MP4 | ")[0].split("|")[-1], l.split(".MP4 | ")[1])
        return name, [float(x) for x in rest.strip(" |").split(" | ")[:2]]
    s_full = parse(rows[0])[1]; s_ = [parse(l) for l in rows[1:]]
    fig, axes = plt.subplots(1, 2, figsize=(120*MM, 62*MM))
    fig.subplots_adjust(left=.12, right=.98, bottom=.2, top=.88, wspace=.35)
    for ax, letter, title, full, drops in ((axes[0], "a", "UAVDT", u_full, u), (axes[1], "b", "SeaDronesSee", s_full, s_)):
        ax.text(0, 1.06, letter, weight="bold", transform=ax.transAxes)
        ax.text(.1, 1.06, title, transform=ax.transAxes)
        ax.axhline(0, color=GREY, ls="--", lw=.7)
        for i in range(2):
            y = np.array([d[1][i] for d in drops]); n = len(y)
            x = np.empty(n); x[np.argsort(y)] = i + .3 * (((np.arange(n) * 7) % n) / max(n - 1, 1) - .5)
            ax.scatter(x, y, s=8, color=GREY, edgecolor="white", linewidth=.3)
            ax.hlines(full[i], i - .21, i + .21, lw=1.3, color="black", zorder=4)
            m = y.argmin()
            ax.annotate(drops[m][0].replace("NorthSea_", ""), (x[m], y[m]), xytext=(5, 0) if letter == "a" else (-3, -6), textcoords="offset points", va="center" if letter == "a" else "top", ha="left", fontsize=6)
        ax.set_xlim(-.5, 1.5 if letter == "a" else 1.75); ax.set_xticks([0, 1], ["0.25%", "1%"]); ax.set_xlabel("Defect density")
        ax.set_ylim(bottom=-.6)
    axes[0].set_ylabel("weak − strong, Δ" + AP + " (points)")
    save(fig, "figS1_loso")


def teaser():
    """Fig. 1: same sensor, same number of unlisted defects, different cost (SeaDronesSee 8112.jpg, 0.25%, sensor 0)."""
    z = np.load(RUN / "teaser" / "teaser.npz")
    x0, x1, y0, y1 = 282, 462, 238, 343
    cols = [("miss_strong", "Map misses the\nstrongest third", "−4.85"), ("stale", "Map misses a\nrandom third (stale)", "−3.76"),
            ("miss_weak", "Map misses the\nweakest third", "−1.61"), ("refreshed", "Stale map refreshed\nfrom 20 frames", "−0.91")]
    colors = {"miss_strong": STYLE["miss_strong"][0], "stale": STYLE["miss_rand"][0], "miss_weak": STYLE["miss_weak"][0], "refreshed": STYLE["refreshed"][0]}
    shades = ["#D9D9D9", "#9A9A9A", "#3A3A3A"]
    gt = z["gt"]
    def is_tp(b):
        for g in gt:
            ix = max(0, min(b[2], g[2]) - max(b[0], g[0])); iy = max(0, min(b[3], g[3]) - max(b[1], g[1]))
            u = (b[2]-b[0])*(b[3]-b[1]) + (g[2]-g[0])*(g[3]-g[1]) - ix*iy
            if u > 0 and ix*iy/u >= .3:
                return True
        return False
    fig = plt.figure(figsize=(183*MM, 70*MM))
    W, left = .214, .07
    xs = [left, left + W + .012, left + 2*(W + .012), left + 3*(W + .012) + .018]
    for c, ((arm, title, delta), x) in enumerate(zip(cols, xs)):
        col = colors[arm]
        fig.text(x + W/2, .975, title, ha="center", va="top", weight="bold", fontsize=7)
        ax = fig.add_axes([x, .765, W, .055])
        n = z[arm + "_unlisted_strength"]; start = 0
        for k, (v, sh) in enumerate(zip(n, shades)):
            if v:
                ax.barh(0, v, left=start, height=1, color=sh, edgecolor="white", linewidth=.6)
                ax.text(start + v/2, 0, f"{['weak', 'mid', 'sat.'][k]} {int(v)}", ha="center", va="center", fontsize=5.5,
                        color="black" if k < 2 else "white")
            start += v
        ax.set_xlim(0, 192); ax.set_ylim(-.5, .5); ax.axis("off")
        ax = fig.add_axes([x, .23, W, .5])
        ax.imshow(z[arm + "_img"][y0:y1, x0:x1, ::-1], interpolation="nearest", extent=(x0, x1, y1, y0))
        nt = nf = 0
        for b in z[arm + "_box"]:
            if not (x0 < (b[0]+b[2])/2 < x1 and y0 < (b[1]+b[3])/2 < y1):
                continue
            tp = is_tp(b); nt += tp; nf += not tp
            ax.add_patch(plt.Rectangle((b[0]-1, b[1]-1), b[2]-b[0]+2, b[3]-b[1]+2, fill=False, lw=.7,
                                       ec="white" if tp else "#FF3B30"))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(col); sp.set_linewidth(1)
        fig.text(x + W/2, .19, f"{nt} correct", ha="right", va="center", fontsize=6.5, color="#333333")
        fig.text(x + W/2, .19, f"  ·  {nf} false", ha="left", va="center", fontsize=6.5,
                 color="#D0201A" if nf else "#333333", weight="bold" if nf else "normal")
        fig.text(x + W/2, .095, delta, ha="center", va="center", fontsize=11, weight="bold", color="#222222")
    fig.add_artist(Line2D([xs[3] - .015]*2, [.06, .99], color="#CCCCCC", lw=.6))
    fig.text(.012, .79, "unlisted\ndefects", ha="left", va="center", fontsize=6, color="#555555")
    fig.text(.012, .095, "Δ" + AP, ha="left", va="center", fontsize=6.5, color="#555555")
    fig.text(.5, .025, "Δ" + AP + " vs the true map on the SeaDronesSee test set at 0.25% density (points; 1,780 images; refreshed: 1,620). "
             "White box: detection on a labelled object; red: false detection.", ha="center", fontsize=5.5, color="#555555")
    save(fig, "fig1_teaser")


def forest(name, folders, arms, pair, pair_label, notes=None):
    """Rows = dataset x density. Left: each map's mean ΔAP_small vs the true map, joined by a grey line.
    Right: the paired difference that carries the claim, with its 95% interval."""
    tabs = [deltas(f, arms) for f in folders]
    rows = [(ds, d, t) for ds, t in zip(("UAVDT", "SeaDronesSee"), tabs) for d in M.DENS]
    fig = plt.figure(figsize=(183*MM, 74*MM))
    axL = fig.add_axes([.215, .2, .405, .7]); axR = fig.add_axes([.67, .2, .18, .7], sharey=axL)
    xmin = np.floor(min(v[1] for t in tabs for v in t.values())) - .6
    rmax = max(np.percentile(t[d, pair[0]][3][1:] - t[d, pair[1]][3][1:], 97.5) for t in tabs for d in M.DENS)
    ys = [5, 4, 3, 1.4, .4, -.6]
    for y, (ds, d, t) in zip(ys, rows):
        xs = [t[d, a][1] for a in arms]
        axL.plot([min(xs), max(xs)], [y, y], color="#BBBBBB", lw=1, zorder=1)
        for a, x in zip(arms, xs):
            c, m, _ = STYLE[a]
            axL.plot(x, y, marker=m, ms=5.5, color=c, mec="#333333", mew=.3, ls="none", zorder=3)
        diff = t[d, pair[0]][3] - t[d, pair[1]][3]; lo, hi = np.percentile(diff[1:], [2.5, 97.5]); sig = lo > 0 or hi < 0
        col = "#222222" if sig else "#999999"
        axR.hlines(y, lo, hi, color=col, lw=1.1); axR.plot(diff[0], y, "o", ms=4, color=col)
        axR.text(1.03, y, f"{diff[0]:+.2f} [{lo:.2f}, {hi:.2f}]", va="center", ha="left", fontsize=6, transform=axR.get_yaxis_transform(),
                 weight="bold" if sig else "normal", color=col)
        axL.text(-.02, y, f"{d*100:g}%", va="center", ha="right", fontsize=6.5, transform=axL.get_yaxis_transform())
        if notes and (ds, d) in notes:
            notes[(ds, d)](axL, y, t, d)
    for y, ds in ((4, "UAVDT\n(roads)"), (.4, "SeaDronesSee\n(sea)")):
        axL.text(-.13, y, ds, va="center", ha="right", fontsize=7, weight="bold", transform=axL.get_yaxis_transform())
    axL.axvline(0, color=STYLE["all"][0], lw=.8, ls=(0, (4, 3)), zorder=0)
    axL.text(.15, 5.75, "true map", fontsize=6, color="#333333", ha="left")
    axL.set_xlim(xmin, .8); axL.set_ylim(-1.3, 5.9); axL.set_yticks([])
    axL.spines["left"].set_visible(False)
    axL.set_xlabel("Δ" + AP + " vs true map (points)")
    axR.axvline(0, color=GREY, lw=.7, ls="--"); axR.set_xlim(-.8, np.ceil(rmax) + .3)
    axR.spines["left"].set_visible(False); axR.tick_params(left=False, labelleft=False)
    axR.set_xlabel(pair_label + ", paired (points)")
    for ax in (axL, axR):
        ax.axhline(2.2, color="#DDDDDD", lw=.6)
    handles = [Line2D([], [], ls="none", marker=STYLE[a][1], color=STYLE[a][0], ms=5, mec="#333333", mew=.3, label=STYLE[a][2]) for a in arms]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.215, 1.0), ncol=len(arms), frameon=False,
               handlelength=1, handletextpad=.4, columnspacing=1.2, fontsize=6.5)
    fig.text(.67, .935, pair_label + " with 95% interval", fontsize=6.5, ha="left")
    save(fig, name)


def omission_note(axL, y, t, d):
    s_, r_, w_ = (t[d, a][1] for a in ("miss_strong", "miss_rand", "miss_weak"))
    for x0, x1, txt in ((s_, r_, f"understates {r_ - s_:.2f}"), (r_, w_, f"overstates {w_ - r_:.2f}")):
        axL.annotate("", (x1, y + .42), (x0, y + .42), arrowprops=dict(arrowstyle="<->", lw=.6, color="#555555", shrinkA=0, shrinkB=0))
        axL.text((x0 + x1)/2, y + .5, txt, ha="center", va="bottom", fontsize=5.5, color="#555555")


if __name__ == "__main__":
    for weight in ("normal", "bold"):
        path = font_manager.findfont(font_manager.FontProperties(family="Arial", weight=weight),
                                     fallback_to_default=False)
        assert font_manager.get_font(path).family_name == "Arial"
        print(path)
    missing = [scores(f, MISSING) for f in ("e3", "e3_sds")]
    refresh = [scores(f, REFRESH) for f in ("e3_uavdt_refresh", "e3_sds_refresh")]
    for panels, arms, d, expected in (
            (missing, MISSING, .01, [2.62, 3.94, 9.38, 10.32]),
            (refresh, REFRESH, .0025, [6.87, 9.72, 10.63])):
        actual = [panels[1][1][d, arm][1] for arm in arms]
        print(d, actual)
        np.testing.assert_array_equal(np.round(actual, 2), expected)
    teaser()
    arms2 = [a for a in MISSING if a != "all"]; arms3 = [a for a in REFRESH if a != "all"]
    forest("fig2_missing", ("e3", "e3_sds"), arms2, ("miss_weak", "miss_strong"), "Weak − strong",
           notes={("SeaDronesSee", .01): omission_note})
    forest("fig3_refresh", ("e3_uavdt_refresh", "e3_sds_refresh"), arms3, ("refreshed", "stale"), "Refreshed − stale")
    loso()