import torch
from sklearn.cluster import KMeans
from torch.nn.functional import normalize, one_hot

from .model import aggregate


def centers(x, y, n, k):
    vectors = []
    labels = []
    for j in range(n):
        a = x[y == j]
        if not len(a):
            raise ValueError("missing class")
        count = min(k, max(1, len(a) // 2))
        c = (
            a.mean(0, keepdim=True)
            if count == 1
            else torch.from_numpy(
                KMeans(count, n_init=5, random_state=42).fit(a.numpy()).cluster_centers_
            )
        )
        vectors.append(normalize(c))
        labels.extend([j] * len(c))
    return torch.cat(vectors), torch.tensor(labels)


class Bank:
    def __init__(self, x, y, parents, paths, hashes, splits, k=1):
        if (
            set(splits) - {"train", "extra_train"}
            or not len(x)
            or any(len(a) != len(x) for a in (y, paths, hashes, splits))
        ):
            raise ValueError("training bank only")
        self.x = normalize(x.detach().cpu().float())
        self.y = y.cpu()
        self.par = parents.cpu()
        self.nc = int(self.par.max()) + 1
        self.paths, self.hashes = paths, hashes
        self.k = k
        self.fine = centers(self.x, self.y, len(self.par), k)
        self.coarse = centers(self.x, self.par[self.y], self.nc, k)

    def conditional(self, x, k=5, weight="temperature", temp=0.1, coarse=None, top=0):
        """Within-parent votes; zero mass denotes a missing or unselected family."""
        if k < 1 or temp <= 0 or top < 0:
            raise ValueError("conditional query")
        x = x.detach().cpu().float()
        sims = (normalize(x) @ self.x.T).clamp(-1, 1)
        votes = x.new_zeros((len(x), len(self.par)))
        effective = torch.zeros((len(x), self.nc), dtype=torch.long)
        allowed = torch.ones_like(effective, dtype=torch.bool)
        if top:
            if coarse is None:
                raise ValueError("parent scores required")
            allowed.zero_().scatter_(
                1, coarse.cpu().topk(min(top, self.nc), 1).indices, True
            )
        valid = x.isfinite().all(1) & (x.norm(dim=1) > 0)
        library = self.x.isfinite().all(1) & (self.x.norm(dim=1) > 0)
        for j in range(self.nc):
            rows = torch.where(allowed[:, j] & valid)[0]
            cols = torch.where((self.par[self.y] == j) & library)[0]
            n = min(k, len(cols))
            if not n or not len(rows):
                continue
            s, idx = sims[rows[:, None], cols].topk(n, 1)
            labels = self.y[cols[idx]]
            votes.index_put_(
                (rows[:, None].expand_as(labels), labels),
                weights(s, weight, temp),
                accumulate=True,
            )
            effective[rows, j] = n
        return dict(conditional=votes, effective_k=effective)

    def query(self, x, k=5, weight="temperature", temp=0.1, exclude=None):
        if k < 1 or temp <= 0:
            raise ValueError("k/temp")
        if exclude is not None:
            if len(exclude) != len(x):
                raise ValueError("query hashes")
            results = []
            for v, h in zip(x, exclude):
                keep = [i for i, a in enumerate(self.hashes) if a != h]
                if len(keep) < k:
                    raise ValueError("insufficient neighbors")
                sub = Bank(
                    self.x[keep],
                    self.y[keep],
                    self.par,
                    [self.paths[i] for i in keep],
                    [self.hashes[i] for i in keep],
                    ["train"] * len(keep),
                    self.k,
                )
                r = sub.query(v[None], k, weight, temp)
                r["indices"] = torch.tensor(keep)[r["indices"]]
                results.append(r)
            return {key: torch.cat([r[key] for r in results]) for key in results[0]}
        x = normalize(x.detach().cpu().float())
        if k > len(self.x):
            raise ValueError("insufficient neighbors")
        s, idx = (x @ self.x.T).clamp(-1, 1).topk(k, 1)
        w = weights(s, weight, temp)
        vote = (one_hot(self.y[idx], len(self.par)) * w[:, :, None]).sum(1)

        def distances(pair, n):
            c, l = pair
            d = 1 - (x @ c.T).clamp(-1, 1)
            return d.new_full((len(x), n), torch.inf).scatter_reduce(
                1, l.expand_as(d), d, "amin"
            )

        d = distances(self.fine, len(self.par))
        best = d.topk(min(2, d.size(1)), 1, largest=False).values
        return dict(
            indices=idx,
            neighbors=self.y[idx],
            distances=1 - s,
            vote=vote,
            coarse_vote=aggregate(vote, self.par, self.nc),
            proto=(-d / temp).softmax(1),
            fine_dist=d,
            coarse_dist=distances(self.coarse, self.nc),
            nearest=1 - s[:, 0],
            kth=1 - s[:, -1],
            mean_distance=1 - s.mean(1),
            prototype=best[:, 0],
            proto_margin=best[:, -1] - best[:, 0],
        )


def ood_metrics(known=None, unknown=None, accepted=None, unknown_accepted=None):
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

    r = dict(
        auroc=None,
        aupr=None,
        fpr95=None,
        known_false_reject=None,
        unknown_false_accept=None,
    )
    if accepted is not None and len(accepted):
        r["known_false_reject"] = float((~accepted.bool()).float().mean())
    if unknown_accepted is not None and len(unknown_accepted):
        r["unknown_false_accept"] = float(unknown_accepted.float().mean())
    if known is not None and unknown is not None and len(known) and len(unknown):
        scores = torch.cat([known, unknown])
        y = [0] * len(known) + [1] * len(unknown)
        fp, tp, _ = roc_curve(y, scores)
        r.update(
            auroc=float(roc_auc_score(y, scores)),
            aupr=float(average_precision_score(y, scores)),
            fpr95=float(fp[tp >= 0.95][0]),
        )
    return r


def weights(s, weight, temp):
    k = s.size(1)
    if weight == "uniform":
        w = torch.ones_like(s) / k
    elif weight == "cosine":
        w = normalize((1 + s).clamp_min(1e-8), p=1)
    elif weight == "temperature":
        w = (s / temp).softmax(1)
    else:
        raise ValueError(weight)
    return w
