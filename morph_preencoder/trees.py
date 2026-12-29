# Description:
# Area top-hats from the max-tree (library Higra). The area opening removes bright regions with fewer pixels than the
# limit, whatever their shape is. picture - area opening therefore keeps small spots, but not long thin lines, which have a
# large area. Dark spots the same way on the inverted picture. The picture is slightly blurred first, otherwise the noise
# cuts the lines into small pieces. The maps are computed once on the CPU and remembered in cache/.

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import higra as hg
import numpy as np
import torch
from torch import Tensor

HERE = Path(__file__).resolve().parent
AREAS, BLUR = (12, 24, 48), 0.7


def area_top_hats(image: np.ndarray, areas: tuple = AREAS, blur: float = BLUR) -> np.ndarray:
    """[2 * len(areas), H, W], first the bright ones."""
    image = cv2.GaussianBlur(image.astype(np.float64), (0, 0), blur)
    maps, graph = [], hg.get_8_adjacency_graph(image.shape)
    for sign in (1, -1):
        tree, altitudes = hg.component_tree_max_tree(graph, sign * image)
        area = hg.attribute_area(tree)
        for limit in areas:
            opened = hg.reconstruct_leaf_data(tree, altitudes, area < limit)
            maps.append(sign * image - opened)
    return np.stack(maps).astype(np.float32)


def tree_maps(x: Tensor, name: str) -> Tensor:
    file = HERE / f"cache/trees_{name}.npz"
    if not file.exists():
        file.parent.mkdir(exist_ok=True)
        images = list(x[:, 0].numpy())
        if len(images) > 300:
            with ProcessPoolExecutor(4) as pool:
                maps = list(pool.map(area_top_hats, images, chunksize=32))
        else:
            maps = [area_top_hats(i) for i in images]
        np.savez_compressed(file, maps=np.stack(maps))
    return torch.from_numpy(np.load(file)["maps"])
