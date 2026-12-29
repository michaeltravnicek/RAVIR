# Description:
# The deeper pre-encoder in front of the fine-tuned SLOctolyzer on RAVIR, one split: fold 1 is left out, no
# cross-validation. The training is the one from ravir.py and research/finetune.py (30 epochs, 768x768, no choice of the best
# epoch). The variant is chosen on the generated pictures, names as in deep.py, without +paste.
#   python ravir_deep.py --variant morph4+skip+tree --seed 42
# +tree for vessels: the top-hat with a disc finds dark and bright lines of a limited width, then the area opening removes from it
# everything with a small area. On the toy the small spots are searched for, here they are the noise.

import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import higra as hg
import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
sys.path.append(str(HERE.parent / "research"))
import finetune as base  # only its functions, main() is not called
from deep import DeepPreEncoder
from morph_network import parameter_groups

DISCS, AREA = (9, 17, 33), 300  # the vessels are 3 to 30 pixels wide at 768x768


def vessel_maps(gray: np.ndarray) -> np.ndarray:
    """uint8 [H, W] -> [6, H, W]: three dark and three bright top-hats without their small components."""
    maps, graph = [], hg.get_8_adjacency_graph(gray.shape)
    for kind in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT):
        for k in DISCS:
            hat = cv2.morphologyEx(gray, kind, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            tree, altitudes = hg.component_tree_max_tree(graph, cv2.GaussianBlur(hat, (0, 0), 1.0).astype(np.float64))
            maps.append(hg.reconstruct_leaf_data(tree, altitudes, hg.attribute_area(tree) < AREA))
    return (np.stack(maps) / 255).astype(np.float32)


class WithMaps(Dataset):
    """Picture [1, H, W] from 0 to 1, with `tree` also the six maps computed after the augmentation."""

    def __init__(self, data: Dataset, ids, tree: bool):
        self.data, self.ids, self.tree = data, list(ids), tree
        self.transform = data.transform  # training.seed_worker sets its random numbers

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor]:
        cv2.setNumThreads(1)
        image, mask = self.data[self.ids[i]]
        gray = (image[:1] * 0.229 + 0.485).clamp(0, 1)
        if self.tree:
            gray = torch.cat([gray, torch.from_numpy(vessel_maps((gray[0].numpy() * 255).round().astype(np.uint8)))])
        return gray, mask


class Network(nn.Module):
    def __init__(self, variant: str):
        super().__init__()
        name, *options = variant.split("+")
        kind, depth = re.fullmatch(r"([a-z]+)(\d+)", name).groups()
        self.slo = base.SLOUnet(pretrained=False)
        self.tree, inputs = "tree" in options, 7 if "tree" in options else 1
        self.pre = DeepPreEncoder(kind, int(depth), inputs, out=1) if kind != "none" else None
        self.around = None
        if "skip" in options:
            self.around = nn.Sequential(nn.Conv2d(32 if self.pre else inputs, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 3, 3, padding=1))
            nn.init.zeros_(self.around[2].weight)
            nn.init.zeros_(self.around[2].bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.slo.train(mode)  # its batch normalisation stays pretrained
        return self

    def features(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """As DeepPreEncoder.forward, but the maps inside the blocks are computed again in the backward pass (memory)."""
        if self.pre is None:
            return x[:, :1], torch.cat([(x[:, :1] - 0.45) / 0.22, x[:, 1:] * 10], dim=1)
        h = self.pre.first(torch.cat([(x[:, :1] - 0.45) / 0.22, x[:, 1:] * 10], dim=1))
        for block in self.pre.blocks:
            h = h + (checkpoint(block, h, use_reentrant=False) if self.training else block(h))
        return x[:, :1] + self.pre.last(h) * 0.22, h

    def forward(self, x: Tensor) -> Tensor:
        new, h = self.features(x)
        net = self.slo.net
        logits = net.segmentation_head(net.decoder(net.encoder((new - 0.5) / 0.5)))
        return logits + (self.around(h) if self.around else 0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="none0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--block-lr", type=float, default=0.001, help="as in research/finetune.py, elements 20 times more")
    parser.add_argument("--folder", default="ravir")
    parser.add_argument("--save", action="store_true", help="save the whole network, for interpret_ravir.py")
    args = parser.parse_args()
    folder, name, fold = HERE / "results" / args.folder, f"{args.variant}_{args.seed}", 1
    folder.mkdir(parents=True, exist_ok=True)
    config = base.TrainingConfig(encoder="sloctolyzer", image_size=768, batch_size=1, accumulation_steps=2)
    train_set = base.SampleDataset(base.DATA, 768, base.train_transform(config))
    val_set = base.SampleDataset(base.DATA, 768, base.val_transform(config))
    loss_function = base.make_loss("usual")
    train_ids, val_ids = list(base.KFold(5, shuffle=True, random_state=42).split(range(18)))[fold - 1]
    start = time.time()
    base.training.SEED = args.seed
    base.set_seed()
    net = Network(args.variant)
    net.slo.load_state_dict(torch.load(base.START / f"fold{fold}.pt", map_location="cpu"))
    net.cuda()
    new = nn.ModuleList(m for m in (net.pre, net.around) if m is not None)
    groups = [{"params": net.slo.parameters(), "lr": 2e-5}] + (parameter_groups(new, args.block_lr) if len(new) else [])
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-5)
    base.set_seed()  # the same order of pictures and augmentations in every variant
    loader = DataLoader(WithMaps(train_set, train_ids, net.tree), batch_size=1, shuffle=True, num_workers=3 if net.tree else 1,
                        worker_init_fn=base.training.seed_worker)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [g["lr"] for g in groups], pct_start=0.1,
                                                   total_steps=args.epochs * -(-len(loader) // 2))
    losses = []
    for epoch in range(args.epochs):
        net.train()
        total = 0.0
        for i, (images, masks) in enumerate(loader, start=1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(images.cuda())
            loss = loss_function(logits.float(), masks.cuda())
            (loss / 2).backward()
            if i % 2 == 0 or i == len(loader):
                optimizer.step()
                optimizer.zero_grad()
                schedule.step()
            total += loss.item() / len(loader)
        losses.append(round(total, 4))
        if epoch % 10 == 9 or epoch == 0:
            print(f"epoch {epoch + 1} loss {total:.3f} {time.time() - start:.0f} s", flush=True)
    ids, held = sorted(int(i) for i in val_ids), WithMaps(val_set, sorted(int(i) for i in val_ids), net.tree)
    p = np.stack([base.predict(net, held[i][0][None].cuda(), (768, 768))[1] for i in range(len(held))])
    masks = [val_set.masks[i] for i in ids]
    ours = np.load(HERE.parent / "research/cache/base.npz")["ours"][ids]
    np.savez(folder / f"{name}.npz", index=ids, prob=p.astype(np.float16))
    if len(new):
        torch.save(new.state_dict(), folder / f"{name}.pt")
    if args.save:
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, folder / f"{name}_whole.pt")
    out = {"args": vars(args), "pictures": len(train_ids), "held_out": ids, "alone": base.summary(p, masks), "with_ours": base.summary((p + ours) / 2, masks),
           "parameters": sum(q.numel() for q in new.parameters()), "losses": losses,
           "minutes": round((time.time() - start) / 60, 1), "gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
    (folder / f"{name}.json").write_text(json.dumps(out, indent=2) + "\n")
    print("RESULT", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
