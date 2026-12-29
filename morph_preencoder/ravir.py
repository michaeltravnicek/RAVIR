# Description:
# The pre-encoder in front of the fine-tuned SLOctolyzer on RAVIR, folds 1 and 2. The training is copied from
# research/finetune.py (30 epochs, 768x768, no choice of the best epoch), the results stay in this folder.
#   python ravir.py --arm none|morph_conv|conv --seed 42
# SLOctolyzer has one input channel, so every operation has one weight s_k. The discs are larger than on the toy (5, 9, 15),
# because the vessels are 3 to 20 pixels wide.

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
sys.path.append(str(HERE.parent / "research"))
import blocks
import finetune as base  # only its functions, main() is not called
from morph_network import _Dilation

SIZES = (5, 9, 15)


class Network(nn.Module):
    def __init__(self, arm: str):
        super().__init__()
        self.slo = base.SLOUnet(pretrained=False)
        blocks.SIZES = SIZES
        self.block = None if arm == "none" else blocks.PreEncoder(arm, lambda x, w: _Dilation.apply(x, w[None]), out=1)

    def train(self, mode: bool = True):
        super().train(mode)
        self.slo.train(mode)  # its batch normalisation stays pretrained
        return self

    def forward(self, x: Tensor) -> Tensor:
        gray = x[:, :1] * 0.229 + 0.485  # 0 to 1
        if self.block is not None:
            with torch.autocast("cuda", enabled=False):
                gray = self.block(gray.float())
        net = self.slo.net
        return net.segmentation_head(net.decoder(net.encoder((gray - 0.5) / 0.5)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="none")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--block-lr", type=float, default=0.01)
    parser.add_argument("--name")
    args = parser.parse_args()
    name = args.name or f"{args.arm}_{args.seed}"
    config = base.TrainingConfig(encoder="sloctolyzer", image_size=768, batch_size=1, accumulation_steps=2)
    train_set = base.SampleDataset(base.DATA, 768, base.train_transform(config))
    val_set = base.SampleDataset(base.DATA, 768, base.val_transform(config))
    loss_function = base.make_loss("usual")
    split = list(base.KFold(5, shuffle=True, random_state=42).split(range(18)))
    probabilities, weights, start = {}, {}, time.time()
    for fold in (1, 2):
        train_ids, val_ids = split[fold - 1]
        base.training.SEED = args.seed
        base.set_seed()
        net = Network(args.arm)
        net.slo.load_state_dict(torch.load(base.START / f"fold{fold}.pt", map_location="cpu"))
        net.cuda()
        groups = [{"params": net.slo.parameters(), "lr": 2e-5}]
        if net.block is not None:
            groups.append({"params": net.block.parameters(), "lr": args.block_lr, "weight_decay": 0.0})
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-5)
        loader = base.make_loader(base.Subset(train_set, train_ids), config, shuffle=True)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [g["lr"] for g in groups], pct_start=0.1,
                                                       total_steps=args.epochs * -(-len(loader) // 2))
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
            if epoch % 10 == 9:
                print(f"fold {fold} epoch {epoch + 1} loss {total:.3f}", flush=True)
        for i in val_ids:
            probabilities[int(i)] = base.predict(net, val_set[i][0][None].cuda(), (768, 768))[1]
        if net.block is not None:
            weights[fold] = net.block.s[0].tolist()
            torch.save(net.block.state_dict(), HERE / f"results/ravir/{name}_fold{fold}.pt")
        print(f"fold {fold}", base.summary([probabilities[int(i)] for i in val_ids], [val_set.masks[i] for i in val_ids]), weights.get(fold), flush=True)
        del net, optimizer
        torch.cuda.empty_cache()
    ids = sorted(probabilities)
    p, masks = np.stack([probabilities[i] for i in ids]), [val_set.masks[i] for i in ids]
    ours = np.load(HERE.parent / "research/cache/base.npz")["ours"][ids]
    np.savez(HERE / f"results/ravir/{name}.npz", index=ids, prob=p.astype(np.float16))
    out = {"args": vars(args), "alone": base.summary(p, masks), "with_ours": base.summary((p + ours) / 2, masks), "s": weights,
           "parameters": 0 if args.arm == "none" else sum(q.numel() for q in blocks.PreEncoder(args.arm, out=1).parameters()),
           "minutes": round((time.time() - start) / 60, 1), "gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
    (HERE / f"results/ravir/{name}.json").write_text(json.dumps(out, indent=2) + "\n")
    print("RESULT", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
