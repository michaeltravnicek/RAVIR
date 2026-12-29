# Description:
# Trains the network from network.py on one task and a plain CNN of the same size next to it. Everything is saved to
# results/<task>_<seed>.pt, the pictures are made from it by plots.py. About half a minute per task on the GPU.
#
# Usage:
#   python train.py opening
#   python train.py closing
#   python train.py cnn
#   python train.py mixed      one network for opening and closing, chosen by the color of the noise
#   python train.py mixed --se normalized
#   python plots.py

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from data import NOISES, TASKS, batch
from network import BRANCHES, MorphInception, PlainCNN

RESULTS = Path(__file__).parent / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def snapshot(network: MorphInception, x: torch.Tensor) -> dict:
    """What the network looks like in this moment: elements, kernels, weights of the branches and the images."""
    with torch.no_grad():
        middle, weighted_1, weights_1 = network.first(x)
        output, weighted_2, weights_2 = network.second(F.relu(middle))
    layers = (network.first, network.second)
    return {"weights": torch.stack([weights_1.mean(0), weights_2.mean(0)]).cpu(),
            "weights_between_images": torch.stack([weights_1.std(0), weights_2.std(0)]).cpu(),
            "contrast": torch.stack([w.std((2, 3)).mean(0) for w in (weighted_1, weighted_2)]).cpu(),
            "elements": torch.stack([torch.stack([l.erosion, l.dilation, l.convolution.weight[0, 0]]) for l in layers])
            .detach().cpu().clone(),
            "middle": middle[0, 0].cpu(), "output": output[0, 0].cpu(),
            # the same separately for even and odd pictures, in the task mixed these are white and black noise
            "weights_by_noise": torch.stack([torch.stack([w[i::2].mean(0) for w in (weights_1, weights_2)])
                                             for i in range(2)]).cpu(),
            "middle_pair": middle[:2, 0].cpu(), "output_pair": output[:2, 0].cpu()}


def without_branch(network: MorphInception, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Error after disabling one branch of one layer, [2 layers, 3 branches]."""
    errors = torch.zeros(2, len(BRANCHES))
    with torch.no_grad():
        for layer in range(2):
            for branch in range(len(BRANCHES)):
                off = [branch if i == layer else None for i in range(2)]
                output = network.second(F.relu(network.first(x, off[0])[0]), off[1])[0]
                errors[layer, branch] = F.mse_loss(output, y).sqrt()
    return errors


def constant_weights(network: MorphInception, x: torch.Tensor, y: torch.Tensor) -> list[float]:
    """Error when Squeeze and Excitation is replaced by its average weights, the same for all pictures: in both layers,
    only in the first, only in the second. If it does not grow, SE does not react to the picture."""
    layers, errors = (network.first, network.second), []
    with torch.no_grad():
        middle, _, first = network.first(x)
        means = first.mean(0), network.second(F.relu(middle))[2].mean(0)
        for fixed in ((0, 1), (0,), (1,)):
            hooks = [layers[i].se.register_forward_hook(lambda _, __, out, mean=means[i]: mean.expand_as(out))
                     for i in fixed]
            errors.append(F.mse_loss(network(x), y).sqrt().item())
            for hook in hooks:
                hook.remove()
    return errors


def fit(network: nn.Module, task: str, test: tuple, args: argparse.Namespace) -> tuple[list, list]:
    network.to(DEVICE)
    x, y = (part.to(DEVICE) for part in batch(task, 2048, np.random.default_rng(args.seed)))
    optimizer = torch.optim.Adam(network.parameters(), args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps)
    curve, history = [], []
    frames = set(np.geomspace(1, args.steps + 1, 60).astype(int) - 1)
    for step in range(args.steps + 1):
        if step in frames:
            network.eval()  # normalization in SE uses the averages from the training, not from the test pictures
            with torch.no_grad():
                curve.append((step, F.mse_loss(network(test[0]), test[1]).sqrt().item()))
            if isinstance(network, MorphInception):
                history.append({"step": step, **snapshot(network, test[0])})
            network.train()
        index = torch.randint(0, len(x), (8,), device=DEVICE)
        loss = F.mse_loss(network(x[index]), y[index])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step < args.steps:
            schedule.step()
    network.eval()
    return curve, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=[*TASKS, "mixed"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--se", choices=["original", "normalized", "softmax"], default="original",
                        help="see network.py")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()

    torch.set_num_threads(2)
    test = tuple(part.to(DEVICE) for part in batch(args.task, 64, np.random.default_rng(10_000)))  # never trained on
    torch.manual_seed(args.seed)
    network, plain = MorphInception(args.se), PlainCNN()
    curve, history = fit(network, args.task, test, args)
    plain_curve, _ = fit(plain, args.task, test, args)
    off = without_branch(network, *test)
    with torch.no_grad():
        outputs = [n(test[0]) for n in (network, plain)]
    by_noise = [[F.mse_loss(out[i::2], test[1][i::2]).sqrt().item() for i in range(2)] for out in outputs]
    constant = constant_weights(network, *test)

    args.out.mkdir(exist_ok=True, parents=True)
    name = args.task if args.se == "original" else f"{args.task}_{args.se}"
    torch.save({"task": args.task, "se": args.se, "input": test[0][0, 0].cpu(), "target": test[1][0, 0].cpu(),
                "history": history, "curve": curve, "plain_curve": plain_curve, "plain_output": outputs[1][0, 0].cpu(),
                "without_branch": off,
                "input_pair": test[0][:2, 0].cpu(), "target_pair": test[1][:2, 0].cpu(),
                "plain_pair": outputs[1][:2, 0].cpu(), "errors_by_noise": by_noise, "constant_weights": constant,
                "unchanged": F.mse_loss(*test).sqrt().item(), "network": network.state_dict(),
                "parameters": [sum(p.numel() for p in n.parameters()) for n in (network, plain)]},
               args.out / f"{name}_{args.seed}.pt")
    last = history[-1]
    print(f"{name} seed {args.seed}: error {curve[-1][1]:.4f}, plain CNN {plain_curve[-1][1]:.4f}, "
          f"picture without a change {F.mse_loss(*test).sqrt():.4f}")
    for layer in range(2):
        print(f"  layer {layer + 1}: " + ", ".join(
            f"{name} {last['weights'][layer, i]:.2f} (contrast {last['contrast'][layer, i]:.3f}, error without it "
            f"{off[layer, i]:.3f})" for i, name in enumerate(BRANCHES)))
    print("  error with constant SE weights: layers 1 + 2 {:.4f}, layer 1 {:.4f}, layer 2 {:.4f}".format(*constant))
    if args.task == "mixed":
        for i, noise in enumerate(NOISES):
            print(f"  {noise} noise: error {by_noise[0][i]:.4f}, plain CNN {by_noise[1][i]:.4f}, weights "
                  f"{last['weights_by_noise'][i].numpy().round(2).tolist()}")
