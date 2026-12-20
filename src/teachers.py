from experts import Experts
from experts import targets
import torch

seeds = (127, 311)

def bank(d, arch, count, epochs):
    x = d['x']
    ts = targets(d, 18 if arch == 'mmoe' else 0)
    q = d['q'][d['high']]
    buf = {ep: [] for ep in epochs}
    for seed in seeds[:count]:
        torch.manual_seed(seed)
        net = Experts(x.shape[1], arch, 0.2).cuda()
        with torch.no_grad():
            for h, t in zip(net.heads, ts):
                h.bias.copy_((t.sum(0) + 1e-05).log())
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.02)
        for ep in range(1, max(epochs) + 1):
            net.train()
            logits = net(x)
            loss = sum((-w * (t * v.log_softmax(1)).sum() for w, t, v in zip([1.0, 0.65, 0.2, 0.2], ts, logits)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            if ep not in epochs:
                continue
            net.eval()
            with torch.no_grad():

                def predict(xx):
                    a, b, _, l = net(xx)
                    mass = l.softmax(1) @ a.new_tensor([0.48, 0.83, 1.04, 1.22, 1.38, 1.55])[:, None]
                    return torch.stack([a.softmax(1) * mass, b.softmax(1) * mass])
                raw = predict(q)
                buf[ep].append(raw)
    return {k: torch.stack(v) for k, v in buf.items()}

def components(data, d):
    b = data.gp.b
    h = d['high']

    def dense(z):
        return torch.zeros_like(data.base[h]).scatter_reduce_(1, b.items[h].long(), z[h].double().masked_fill(b.repeated[h], -torch.inf), 'amax').nan_to_num(neginf=0.0)
    tree = dense(b.kernel + 1.1 * b.cat_weight * b.trees[0])
    graph = dense(b.kernel + 1.1 * b.graph_weight * (0.75 * b.graphs['mix'] + 0.25 * b.graphs['base']))
    return torch.stack([tree, graph])

def network(d, spec, epochs, seeds=(127, 311)):
    arch, obj, temp, scale, bal = spec
    x = d['x']
    ts = targets(d, bal)
    out = {}
    for seed in seeds:
        torch.manual_seed(seed)
        net = Experts(x.shape[1], arch, 0.2).cuda()
        with torch.no_grad():
            for h, t in zip(net.heads, ts):
                h.bias.copy_((t.sum(0) + 1e-05).log())
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.02)
        for ep in range(1, max(epochs) + 1):
            net.train()
            v = net(x)
            loss = sum((-c * (t * a.log_softmax(1)).sum() for c, t, a in zip([1.0, 0.65, 0.2, 0.2], ts, v)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            if ep in epochs:
                net.eval()
                with torch.no_grad():
                    a, b, _, l = net(d['q'][d['high']])
                    size = l.softmax(1) @ a.new_tensor([0.48, 0.83, 1.04, 1.22, 1.38, 1.55])[:, None]
                    pred = torch.stack([a.softmax(1), b.softmax(1), (0.4 * a + 0.6 * b).softmax(1)]) * size
                    out[ep] = out.get(ep, 0) + pred / len(seeds)
    return out
