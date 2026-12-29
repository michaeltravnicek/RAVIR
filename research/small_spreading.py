# Description:
# Does the morphological spreading of the class help on RAVIR in the same conditions as in the toy task, that is with a small
# network without pretraining and few pictures? Networks and spreading are the same as in morph_inception/spreading.py.
#   local        small CNN, sees 17 pixels of the 384 x 384 picture
#   local_morph  + repeated dilation limited by the vessel
#   local_conv   + the same with a weighted average
#   unet         small U-Net
#   unet_morph   + repeated dilation limited by the vessel
#
# Usage:
#   python research/small_spreading.py local_morph --seed 0

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold
from torch import Tensor, nn
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "research"), str(ROOT / "morph_inception")]
import finetune as f
import training
from spreading import SmallUNet, convolutions

SIZE = 384
VARIANTS = ["local", "local_morph", "local_conv", "unet", "unet_morph"]


class Small(nn.Module):
    def __init__(self, variant: str, channels: int = 3):
        super().__init__()
        kind, _, spread = variant.partition("_")
        if kind == "unet":
            self.cnn = SmallUNet(16)
            self.cnn.down[0] = convolutions(channels, 16, 16)
        else:
            self.cnn = nn.Sequential(convolutions(channels, *[24] * 8), nn.Conv2d(24, 3, 1))
        self.head = f.MarkerHead(spread, own=False, scale=2) if spread else None
        if self.head is not None:
            nn.init.constant_(self.head.weight, 0.3)  # as in the toy task, the network is not trained yet

    def forward(self, x: Tensor) -> Tensor:
        x = self.cnn(x)
        return x if self.head is None else self.head(x, None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--name")
    args = parser.parse_args()
    start = time.time()
    config = f.TrainingConfig(encoder="sloctolyzer", image_size=SIZE, batch_size=2, accumulation_steps=1)
    train_set = f.SampleDataset(f.DATA, SIZE, f.train_transform(config))
    val_set = f.SampleDataset(f.DATA, SIZE, f.val_transform(config))
    masks = f.SampleDataset(f.DATA, 768, f.val_transform(config)).masks
    loss_function, split = f.make_loss("usual"), list(KFold(5, shuffle=True, random_state=42).split(range(18)))
    result = {"variant": args.variant, "seed": args.seed, "epochs": args.epochs}
    p, train_p = {}, {}
    for fold in args.folds:
        train_ids, val_ids = split[fold - 1]
        training.SEED = args.seed
        f.set_seed()
        net = Small(args.variant, train_set[0][0].shape[0]).cuda()
        optimizer = torch.optim.AdamW(net.parameters(), 0.005, weight_decay=1e-5)
        loader = f.make_loader(Subset(train_set, train_ids), config, shuffle=True)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.005, total_steps=args.epochs * len(loader), pct_start=0.1)
        for epoch in range(args.epochs):
            net.train()
            total = 0.0
            for images, target in loader:
                loss = loss_function(net(images.cuda()).float(), target.cuda())
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                optimizer.step()
                schedule.step()
                total += loss.item() / len(loader)
            if epoch % 25 == 24:
                print(f"fold {fold} epoch {epoch + 1} loss {total:.3f} {time.time() - start:.0f} s", flush=True)
        net.eval()
        for ids, store in ((val_ids, p), (train_ids[:4], train_p)):
            for i in ids:
                store[fold, int(i)] = f.predict(net, val_set[i][0][None].cuda(), (768, 768))[1]
        if net.head is not None:
            result[f"weight{fold}"] = round(net.head.weight.item(), 4)
    result |= {"parameters": sum(q.numel() for q in net.parameters()),
               "validation": f.summary(p.values(), [masks[i] for _, i in p]),
               "training": f.summary(train_p.values(), [masks[i] for _, i in train_p]), "seconds": round(time.time() - start)}
    name = args.name or f"small_{args.variant}_{args.seed}"
    (ROOT / f"research/results/{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez(ROOT / f"research/cache/{name}.npz", index=[i for _, i in p], prob=np.stack(list(p.values())).astype(np.float16))
    print("RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
