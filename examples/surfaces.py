"""Four surfaces of 200 x 200 sites. The rules of the particles change how they look."""

from pathlib import Path

import matplotlib.pyplot as plt

from surfgrowth import Continuum, RandomDeposition, Relaxation, Restricted, grow

IMAGES = Path(__file__).parent.parent / "docs" / "images"
MODELS = {
    "The particles stay where they fall": (RandomDeposition(), 300),
    "They roll to the lowest neighbour": (Relaxation(), 300),
    "They only stay on low steps": (Restricted(), 1000),
    "They diffuse on the surface": (Continuum(tension=0, bending=1, step=0.02), 200),
}


def main():
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), layout="constrained")
    for axis, (title, (model, time)) in zip(axes, MODELS.items(), strict=True):
        surface = grow(model, (200, 200), [time], runs=1, seed=2)
        heights = surface.heights[0] - surface.height[0]
        reach = 2.5 * surface.width[0]
        axis.imshow(heights, cmap="Blues_r", vmin=-reach, vmax=reach)
        axis.set(xticks=[], yticks=[])
        axis.set_title(title, fontsize=10)
        axis.set_xlabel(f"roughness {surface.width[0]:.1f}")
        print(f"{title}: roughness {surface.width[0]:.2f}")
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "surfaces.png", dpi=100)


if __name__ == "__main__":
    main()
