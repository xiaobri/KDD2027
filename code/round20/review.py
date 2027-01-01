"""Exploratory accounting of tgbl-review original-candidate outrankers.

Keep both test panels and every score intact. Split contributions to the
change in reciprocal rank by the historical eligibility of each negative.
"""
import json

import numpy as np
import torch

from round16.effects import write_csv
from round16.protocol import load
from round19.craft import Craft
from round19.data import Data, file_hash, rank2
from round20 import OUT, ROUND19


def decomposition(new: np.ndarray, old: np.ndarray, eligible_new: np.ndarray,
                  eligible_old: np.ndarray, mult: np.ndarray) -> tuple[float, float]:
    # r = 1 + H + N where H,N are sums of (0, .5, 1) negative contributions.
    # (1/r_new - 1/r_old) = (r_old-r_new)/(r_old*r_new), exact per row.
    scale = old*new
    seen = np.average((eligible_old-eligible_new)/scale, weights=mult)
    unseen = np.average(((old-eligible_old) - (new-eligible_new))/scale, weights=mult)
    np.testing.assert_allclose(seen+unseen, np.average(1/new-1/old, weights=mult), atol=1e-12)
    return float(seen), float(unseen)


@torch.inference_mode()
def export() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(.20)
    data = Data('review')
    src, t, ids, end = [x.cuda() for x in data.panel('original')]
    events, rows, choices, mult = load('review')
    np.testing.assert_array_equal(choices, ids.cpu().numpy())
    first = np.full(data.vocab, np.iinfo(np.int64).max, np.int64)
    np.minimum.at(first, events[:, 1], events[:, 2])
    eligible = torch.from_numpy(first).cuda()[ids[:, 1:]] < t[:, None]
    mass = eligible.sum(1).cpu().numpy()
    known = int(mass @ mult)
    unseen = int(100*mult.sum()-known)
    assert unseen == 11466177 and len(rows) == 720634
    export_rows = []
    for m in ('craft_r', 'craft'):
        for seed in range(5):
            previous = None
            for number, root in ((19, ROUND19), (20, OUT)):
                folder = root/'review'/m
                done = json.loads((folder/f'done_{seed}.json').read_text())
                ck = folder/f'best_{seed}.pt'
                if file_hash(ck) != done['checkpoint_sha256']:
                    raise ValueError(ck)
                model = Craft('review', m=='craft_r', data.vocab).eval()
                model.load_state_dict(torch.load(ck, map_location='cpu', weights_only=True)['state'])
                batch = done['eval_batch'] if number == 19 else 1024
                ranks = torch.empty_like(src, dtype=torch.uint8)
                seen = torch.empty_like(src, dtype=torch.uint8)
                for i in range(0,len(src),batch):
                    sl = slice(i, i+batch)
                    x = data.craft(src[sl], t[sl], ids[sl], end[sl], model.length)
                    z = model(*x)
                    ranks[sl] = rank2(z)
                    neg, pos = z[:, 1:], z[:, :1]
                    seen[sl] = (((neg>pos).byte()*2+(neg==pos).byte())*eligible[sl]).sum(1)
                ranks = ranks.cpu().numpy()
                ref = np.load(folder/f'original_rank2_{seed}.npy')
                np.testing.assert_array_equal(ranks, ref)
                total, actual = ranks/2., seen.cpu().numpy()/2.
                unseen_wins = total-1-actual
                if not np.all((actual <= mass) & (unseen_wins >= 0) & (unseen_wins <= 100-mass)):
                    raise ValueError("Invalid split")
                h, n = ('','') if previous is None else decomposition(
                    total, previous[0], actual, previous[1], mult)
                entry = dict(method=m, seed=seed, round=number, events=int(mult.sum()),
                             positions_eligible=known, positions_ineligible=unseen,
                             mrr=float(np.average(1/total,weights=mult)),
                             eligible_win=float(actual@mult/known),
                             ineligible_win=float(unseen_wins@mult/unseen),
                             eligible_delta=h, ineligible_delta=n)
                previous = total, actual
                export_rows.append(entry)
                print(entry, flush=True)
                del model
    write_csv(OUT/'review.csv',export_rows)


if __name__ == '__main__':
    export()
