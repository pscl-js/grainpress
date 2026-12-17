"""Optional local illustrations. Numerical plots only, no segmented text or ink model."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from compare import readblock
from grainpress import Mesh, RawZarr, project, stencil

FG = "#1f2e34"
PAPER = "#fbf8f1"
ACCENT = "#036355"
SUB = "#49595b"


def canvas(w, h):
    fig = plt.figure(figsize=(w, h), dpi=120, facecolor=PAPER)

    def text(x, y, s, size=11, c=FG, weight="normal", serif=False, ha="left"):
        fig.text(
            x,
            y,
            s,
            color=c,
            fontsize=size,
            fontweight=weight,
            verticalalignment="center",
            ha=ha,
            family="DejaVu Serif" if serif else "DejaVu Sans",
        )

    return fig, text


def diagram():
    d = json.loads(Path("measurements.json").read_text())
    fig, text = canvas(12, 8)
    text(0.055, 0.935, "Grainpress    /    Surface-volume rendering", 11, ACCENT, "bold")
    text(0.055, 0.856, "A finer CT preview, one depth at a time", 21, FG, "normal", True)
    text(
        0.055,
        0.816,
        "Each marker is one CT sample within a 4 × 4 pixel footprint. The surface normal is recomputed at every marker.",
        10.5,
        SUB,
    )
    for k, (m, label) in enumerate(
        [
            ("point", "Centre sample"),
            ("native", "Native 4 × 4 mean"),
            ("press12", "Grainpress 12"),
        ]
    ):
        r = stencil(4, m)
        ax = fig.add_axes([0.056 + k * 0.308, 0.425, 0.252, 0.310])
        ax.set_facecolor("#f1ece2")
        ax.set(xticks=[], yticks=[], xlim=(-0.5, 0.5), ylim=(-0.5, 0.5))
        for line in ax.spines.values():
            line.set_visible(False)
        for p in (-0.25, 0, 0.25):
            ax.axhline(p, color="#ded8cc", lw=0.9)
            ax.axvline(p, color="#ded8cc", lw=0.9)
        ax.scatter(
            r[:, 0],
            r[:, 1],
            s=r[:, 2] * 1850,
            facecolor=ACCENT if k == 2 else "#5e7174",
            edgecolor="white",
            lw=1,
            zorder=3,
        )
        ax.set_aspect("equal")
        cx = 0.182 + k * 0.308
        text(cx, 0.760, label, 12, ACCENT if k == 2 else FG, "bold", ha="center")
        text(
            cx,
            0.383,
            f"{d['summaries']['all']['rmse'][m]:.3f} RMSE",
            17,
            ACCENT if k == 2 else FG,
            "bold",
            ha="center",
        )
        text(
            cx,
            0.337,
            f"{d['summaries']['all']['fraction_different_after_rounding'][m]:.2%} differ after rounding",
            10,
            SUB,
            ha="center",
        )
    ax = fig.add_axes([0.055, 0.278, 0.89, 0.001])
    ax.axhline(0, color="#b9b3ab")
    ax.axis("off")
    text(
        0.055,
        0.222,
        "38% lower integration error than the native mean, using 12 samples instead of 16.",
        13,
        ACCENT,
        "bold",
    )
    text(
        0.055,
        0.157,
        "60 separate windows on 5 papyri, 76,800 samples at 5 depths. Two confirmation scans: 37.6% lower error.",
        10.5,
        SUB,
    )
    text(
        0.055,
        0.107,
        "Error in 8-bit intensity units vs a dense 32 × 32 integral. This measures rendering, not ink detection or legibility.",
        10.5,
        SUB,
    )
    text(
        0.055,
        0.049,
        "Data: Vesuvius Challenge open CT scans (Angelotti et al., 2026), CC BY-NC 4.0. Area of markers indicates weight.",
        9,
        SUB,
    )
    Path("reproduced").mkdir(exist_ok=True)
    fig.savefig("reproduced/sampling.png", facecolor=PAPER)
    plt.close(fig)


def examples():
    fig, text = canvas(13, 11.5)
    text(0.045, 0.960, "Grainpress    /    Real CT crops", 11, ACCENT, "bold")
    text(0.045, 0.907, "What changes on the papyrus?", 23, FG, "normal", True)
    text(
        0.045,
        0.860,
        "Two renders at the same depth and contrast. On the right, darker means more error against a 32 × 32 integral.",
        10.5,
        SUB,
    )
    comp = LinearSegmentedColormap.from_list("abs", ["#fbf8f1", "#cfc3a8", "#a87849", "#55241d"])
    for j, (name, line) in enumerate(
        [
            ("Centre", "one tap"),
            ("Grainpress", "12 taps"),
            ("Centre error", "0 to 8"),
            ("Native error", "0 to 0.4"),
            ("Grainpress error", "0 to 0.4"),
        ]
    ):
        x = 0.241 + j * 0.154
        text(x, 0.808, name, 11, ACCENT if j in (1, 4) else FG, "bold", ha="center")
        text(x, 0.784, line, 9, SUB, ha="center")
    rows = [a for a in json.loads(Path("sites.json").read_text()) if a["site"] == 0]
    for i, a in enumerate(rows):
        p = Path("input") / a["sample"]
        mesh = Mesh.open(p / "mesh")
        block = readblock(RawZarr(p / "ct"), a)

        def get(m):
            return project(
                mesh, block, a["origin_xyz"], a["origin_uv"], (48, 48), [0.0], 4, stencil(4, m)
            )[0]

        centre, press, native, ref = map(get, ["point", "press12", "native", "grid32"])
        left = 0.045
        cy = 0.697 - i * 0.127
        text(left, cy + 0.015, "PHerc" + a["sample"], 11, FG, "bold")
        text(left, cy - 0.011, ("2.399" if i <= 2 else "2.215") + " µm", 9, SUB)
        text(left, cy - 0.032, "confirmation" if i >= 3 else "development", 8, SUB)
        vmin, vmax = np.nanpercentile(ref, [1, 99])
        for j, image in enumerate(
            [centre, press, abs(centre - ref), abs(native - ref), abs(press - ref)]
        ):
            ax = fig.add_axes([0.175 + j * 0.154, cy - 0.058, 0.132, 0.116])
            if j < 2:
                ax.imshow(image, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
            else:
                ax.imshow(
                    image, cmap=comp, vmin=0, vmax=8 if j == 2 else 0.4, interpolation="nearest"
                )
            ax.axis("off")
    text(
        0.045,
        0.090,
        "Error scales are clipped in original 8-bit units. The last two columns have identical limits. Each crop is 48 × 48 output pixels.",
        10,
        SUB,
    )
    text(
        0.045,
        0.060,
        "Display sites were fixed by geometry and excluded from the main score. Texture only: there is no ink reading or transcription here.",
        10,
        SUB,
    )
    text(
        0.045,
        0.030,
        "Source: Angelotti et al., Vesuvius Challenge open CT data, 2026. Frame crops, surface projections and residuals; CC BY-NC 4.0.",
        9,
        SUB,
    )
    Path("reproduced").mkdir(exist_ok=True)
    fig.savefig("reproduced/examples.png", facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    diagram()
    examples()
