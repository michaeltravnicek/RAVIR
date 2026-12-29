# The finished networks with +pyramid (own_test): what happens to the answer when one level, or all of them, gets nothing from the pre-encoder.
# -> results/ravir_small_test/pyramid_numbers.json
import json

import numpy as np
import torch

import ravir_small as m

base, D = m.base, m.r.HERE / "results/ravir_small_test"
test = base.SampleDataset(base.DATA.parent / "own_test", 768, base.val_transform(base.TrainingConfig(image_size=768)))
masks, held = [np.asarray(x) for x in test.masks], m.r.WithMaps(test, range(4), False)
out = {}
for v in ("morph4+pyramid", "conv4+pyramid"):
    for s in (42, 1, 2):
        net = m.SmallNetwork(v, 1)
        net.load_state_dict(torch.load(D / f"{v}_{s}.pt", map_location="cpu"))
        net.cuda()
        score = lambda: base.summary(m.predict(net, held).astype(np.float32), masks)["voted"]
        row, weights = {"whole": score()}, [l[1].weight.data.clone() for l in net.pyramid.levels]
        for name, off in (("1/2", [0]), ("1/4", [1]), ("1/8", [2]), ("1/16", [3]), ("all", [0, 1, 2, 3])):
            for i in off:
                net.pyramid.levels[i][1].weight.data.zero_()
            row["without " + name] = score()
            for i in off:
                net.pyramid.levels[i][1].weight.data.copy_(weights[i])
        w = torch.cat([x.abs().reshape(x.shape[0], 3, -1).mean((0, 2))[None] for x in weights])
        row["share of max, min, average by levels"] = (w / w.sum(1, keepdim=True)).cpu().numpy().round(3).tolist()
        assert abs(row["whole"] - json.loads((D / f"{v}_{s}.json").read_text())["prob"]["voted"]) < 0.002
        out[f"{v}_{s}"] = row
        print(v, s, row, flush=True)
(D / "pyramid_numbers.json").write_text(json.dumps(out, indent=1))
