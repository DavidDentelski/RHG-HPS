from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BUILD = ROOT / "build"


def savefig(fig, name):
    from matplotlib import pyplot as plt

    directory = BUILD / "figures"
    directory.mkdir(exist_ok=True, parents=True)
    fig.savefig(directory / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)
