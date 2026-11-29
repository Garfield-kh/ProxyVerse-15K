"""Hierarchical training sampler: domain -> subset (dataset) -> group -> clip.

domain_weights: probability of each domain (e.g. ad=1,indoor=1,outdoor=0.25).
subset_weights: probability of each subset inside a domain (e.g. physai=42.23,waymo=29.43,nuscenes=23.32); unlisted subsets get 1.
group_power:    per-domain exponent p; a group is drawn with weight (number of clips in the group)^p (p=0: uniform over groups).
Clip / window reading, temporal start and horizontal crop are those of common.TrainSet; the stream also yields start, x0 and subset
for per-sample logging. The random-number call order is identical to common.TrainSet.__iter__ (pick -> start -> crop offset).
"""
import random, numpy as np, torch, common
from common import TrainSet, span, target_size


def subset_of(e): return e.get("subset") or e.get("src") or e.get("ds") or "_"


class GroupTrainSet(TrainSet):
    def __init__(self, entries, nf=49, seed=0, domain_weights=None, subset_weights=None):
        super().__init__(entries, nf, seed, domain_weights)
        self.sw = subset_weights or {}; tree = {}
        for e in entries: tree.setdefault(e.get("domain", "ad"), {}).setdefault(subset_of(e), {}).setdefault(e.get("group") or e["key"], []).append(e)
        self.tree = tree
        self.subs = {d: [s for s in sorted(tree[d]) if self.sw.get(s, 1.0) > 0] for d in tree}
        self.groups = {(d, s): sorted(tree[d][s]) for d in tree for s in tree[d]}
        self.dlist = sorted(tree); self.dsize = [len(self.by[d]) for d in self.dlist]
        for d in (self.doms if self.dw else self.dlist): assert self.subs[d], f"all subset weights of domain {d} are 0"
    def pick(self, rng):
        d = rng.choices(self.doms, [self.dw[x] for x in self.doms])[0] if self.dw else rng.choices(self.dlist, self.dsize)[0]
        s = rng.choices(self.subs[d], [self.sw.get(x, 1.0) for x in self.subs[d]])[0]
        return rng.choice(self.tree[d][s][rng.choice(self.groups[(d, s)])])


class GroupTrainSetB(GroupTrainSet):
    def __init__(self, entries, nf=49, seed=0, domain_weights=None, subset_weights=None, group_power=None):
        super().__init__(entries, nf, seed, domain_weights, subset_weights)
        self.gp = group_power or {}
        self.gw = {(d, s): [len(self.tree[d][s][g]) ** float(self.gp.get(d, 0.0)) for g in gs] for (d, s), gs in self.groups.items()}
    def pick(self, rng):
        d = rng.choices(self.doms, [self.dw[x] for x in self.doms])[0] if self.dw else rng.choices(self.dlist, self.dsize)[0]
        s = rng.choices(self.subs[d], [self.sw.get(x, 1.0) for x in self.subs[d]])[0]
        return rng.choice(self.tree[d][s][rng.choices(self.groups[(d, s)], self.gw[(d, s)])[0]])


def _iter_meta(self):
    wi = torch.utils.data.get_worker_info()
    rng = random.Random(self.seed * 1000 + (wi.id if wi else 0))
    while True:
        e = self.pick(rng)
        try:
            s = rng.randint(0, e["n"] - span(e, self.nf))
            w, h, wc = target_size(e["W"], e["H"]); x0 = rng.randint(0, w - wc)
            rgb, ctl = common.load_sample(e, s, self.nf, None, x0)
            yield dict(key=e["key"], rgb=torch.from_numpy(np.ascontiguousarray(rgb)), ctl=torch.from_numpy(np.ascontiguousarray(ctl)), start=s, x0=x0, subset=f"{e.get('domain', 'ad')}/{subset_of(e)}")
        except Exception as ex:
            print("data error", e["key"], ex, flush=True)


class TrainSetD(TrainSet): __iter__ = _iter_meta
class GroupTrainSetD(GroupTrainSetB): __iter__ = _iter_meta
