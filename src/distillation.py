from length_model import features
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MentorNet(nn.Module):

    def __init__(self, width, drop=0.2):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(width, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, 160), nn.LayerNorm(160), nn.GELU())
        self.head = nn.Linear(160, 805)
        self.scale = nn.Linear(160, 1)

    def forward(self, x):
        z = self.enc(x)
        return (self.head(z), self.scale(z).squeeze(1))

def aggregate(d):
    x, q = features(d)
    idx = d['index']
    y = d['labels'].float()
    agg = x.new_zeros(len(x), 805).index_add_(0, idx, y)
    cnt = x.new_zeros(len(x)).index_add_(0, idx, torch.ones(len(y), device=x.device))
    return (x, q, agg, cnt)

def train(d, cfg):
    drop, epochs, lr, wd, tw, decay, nseed, aug = cfg
    x, q, agg, cnt = aggregate(d)
    y = F.normalize(agg.clamp_min(0), p=1, dim=1)
    teach = d['teachers'].float()
    ent = -(teach.clamp_min(1e-09) * teach.clamp_min(1e-09).log()).sum(2)
    rel = 1 / (ent + 0.0001)
    rel = rel / rel.sum(0, keepdim=True)
    target = (teach * rel[:, :, None]).sum(0)
    target = F.normalize(target.clamp_min(1e-09), p=1, dim=1)
    outputs = []
    seeds = [127, 311, 443, 719][:nseed]
    for seed in seeds:
        torch.manual_seed(seed)
        net = MentorNet(x.shape[1], drop).cuda()
        ema = MentorNet(x.shape[1], drop).cuda()
        ema.load_state_dict(net.state_dict())
        ema.eval()
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        for ep in range(epochs):
            net.train()
            lx, _ = net(x)
            lsup = -(y * lx.log_softmax(1)).sum(1).mean()
            zq, _ = net(q)
            with torch.no_grad():
                ema.eval()
                ez, _ = ema(q)
                mt = target
                epred = ez.softmax(1)
                eent = -(epred.clamp_min(1e-09) * epred.clamp_min(1e-09).log()).sum(1)
                conf = (1 - eent / math.log(805)).clamp(0.1, 1.0)
                mix = mt * (1 - conf[:, None]) + epred * conf[:, None]
                mix = F.normalize(mix.clamp_min(1e-09), p=1, dim=1)
            ldist = -(mix * zq.log_softmax(1)).sum(1).mean()
            if aug:
                noise = torch.randn_like(q) * 0.015
                zq2, _ = net(q + noise)
                lcons = F.kl_div(zq.log_softmax(1), zq2.softmax(1), reduction='batchmean')
            else:
                lcons = zq.sum() * 0
            loss = lsup + tw * ldist + 0.15 * lcons
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                for a, b in zip(ema.parameters(), net.parameters()):
                    a.mul_(decay).add_(b, alpha=1 - decay)
        ema.eval()
        with torch.no_grad():
            z, s = ema(q)
            p = z.softmax(1)
            mass = d['base'].sum(1).float().clamp(0.55, 1.35)
            outputs.append(p * mass[:, None])
    return torch.stack(outputs).mean(0)

def masks(d):
    return {'low': d['single'] & ~d['high'], 'high': d['high'], 'multi': ~d['single']}

def group_pred(d, params):
    il, ih, im, wl, wh, wm = params
    b = d['base']
    T = d['teachers'] * b.sum(1)[None, :, None]
    m = masks(d)
    v = b.clone()
    v[m['low']] += ((T[il] - b) * wl)[m['low']]
    v[m['high']] += ((T[ih] - b) * wh)[m['high']]
    v[m['multi']] += ((T[im] - b) * wm)[m['multi']]
    return v
