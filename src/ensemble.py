"""从候选分数训练各层专家，最后按症状数融合两个交叉网络。"""
import torch
from torch.nn import functional as F
import specialists
import multitask
import experts
import teachers as teacher_models
import length_model
import local_ridge
import distillation
import pair_residual
import dcn
import dcn_mix as mix


def train_specialists(data, cfg):
    print('[3/6] 六个专科与多任务网络', flush=True)
    models = specialists.fit_all(data, 6, [3.0])
    signals = specialists.signals(data, models, 3., 160, .18)
    base = specialists.combine(data, signals, 'single', .02, .10)
    data.b = base.masked_fill(~base.isfinite(), 0)
    # 训练处方按 2/(5+处方长度) 给每个正例赋权。
    data.labels = data.y * 2 / (5 + data.y.sum(1, keepdim=True))
    exact = (data.q @ data.x.T == data.q.sum(1, keepdim=True)) & (
        data.x.sum(1) == data.q.sum(1, keepdim=True))
    support = exact.float() @ data.n
    inp = multitask.inputs(data)
    x, q, cls, length = inp
    single = data.q.sum(1) == 1
    delta = multitask.neural(data, inp, ('multitask', 6, .25, .4), [55])[55]
    base = data.b + delta * (~single)[:, None] * .25
    d = dict(x=x, q=q, cls=cls, length=length, labels=data.labels, index=data.index,
             source=data.source, end=27012, solo=data.x.sum(1)==1, single=single,
             support=support, high=single & (support >= 50), base=base)
    for mode, (key, ratio, subset, rate) in cfg['balanced'].items():
        mask = single if mode == 'single' else ~single
        pred = experts.train(d, key[:-1], [key[-1]])[key[-1]][:, mask]
        base[mask] += experts.shift(base[mask], support[mask], pred, ratio, subset, rate)
    h = d['high']
    ple = teacher_models.bank(d, 'ple', 2, [35])[35][:, 1].mean(0)
    mmoe = teacher_models.bank(d, 'mmoe', 2, [22])[22][:, 0].mean(0)
    base[h] = base[h] + (.25 * ple + .75 * mmoe - base[h]) * .35
    d['len'] = (d['labels'] > 0).sum(1)
    d['one'] = d['labels'] > 0
    return d


def distill(data, d, cfg):
    print('[4/6] 处方长度建模、多教师蒸馏与症状对残差', flush=True)
    val = d['base'].clone()
    for key, mode, weight in cfg['teacher_mix']:
        if key[0] == 'ridge':
            pred = local_ridge.local(d, local_ridge.state(d), key)
        else:
            ep, head = key[-2:]
            pred = length_model.train_joint(d, key[:-2], [ep])[ep][head]
        mask = local_ridge.masks(d)[mode]
        val += (pred.double() - d['base']) * mask[:, None] * weight
    d['base'] = val
    all_cases = dict(d, high=torch.ones_like(d['single']))
    tree, graph = teacher_models.components(data, all_cases).float()
    teachers = [tree, graph]
    for arch, ep, balance, head in [('ple', 35, 0, 1), ('mmoe', 22, 18, 0)]:
        pred = teacher_models.network(all_cases, (arch, 'ce', 1., 0., balance), [ep])
        teachers.append(pred[ep][head])
    raw = torch.stack(teachers + [val.float()])
    d['teachers'] = F.normalize(raw.clamp_min(0), p=1, dim=2)
    grouped = distillation.group_pred(d, (2, 1, 3, .03, .03, .15))
    ema = distillation.train(d, (.15, 22, .002, .02, .25, .995, 2, 1))
    d['base'] = grouped + (ema - val) * .03
    residual = pair_residual.BankFit(d).residual(80, 1)
    mask = ~d['single']
    d['base'][mask] += .015 * residual[mask].double()
    assert torch.isfinite(d['base']).all()


def cross_models(d, cfg):
    print('[5/6] DCNv2 与分层预训练 DCN-Mix', flush=True)
    opt = cfg['dcn_co_multi_off'][0]
    spec, ep = opt[:2]
    pred = dcn.fit(d, spec, [ep])[ep]
    prior = d['base']
    raw = dcn.Context(d).output(pred, opt)
    # 排名仅在前 20 个候选内变动。蒸馏时为其余药材保留软目标。
    d['soft'] = torch.where(raw.isfinite(), raw, prior * .75).float().clamp_min(0)
    d['base'] = raw
    ctx = mix.Context(d)
    branch_a = raw.clone()
    for opt in cfg['adapt_groups']:
        spec, ep, _, mode, _, _ = opt
        pred = mix.fit(d, spec, [ep])[ep]
        mask = ctx.m[mode]
        branch_a[mask] = ctx.output(pred, opt)[mask]

    print('[6/6] 四种子异构 DCNv2、条件共现重排与分层融合', flush=True)
    # 三个症状数量组共享同一组异构模型和重排参数。
    spec, ep, (rate, level, key) = cfg['heterogeneous']
    pred = mix.fit(d, spec, [ep])[ep]
    branch_b = ctx.score(pred, key, rate, level)
    a = branch_a.gather(1, ctx.ids)
    out = branch_a.clone()
    covered = torch.zeros_like(d['single'])
    for mode, weight in cfg['weights'].items():
        mask = ctx.m[mode]
        assert not (covered & mask).any()
        covered |= mask
        local = a[mask] + weight * (branch_b[mask] - a[mask])
        out[mask] = torch.full_like(out[mask], -torch.inf).scatter_(1, ctx.ids[mask], local)
    assert torch.equal(covered, ~d['single'])
    assert torch.equal(out[d['single']], raw[d['single']])
    assert out.topk(5, dim=1).values.isfinite().all()
    return out


def predict(components, cfg, root):
    data = specialists.Data(root, components)
    d = train_specialists(data, cfg)
    distill(data, d, cfg)
    return data.pred(cross_models(d, cfg))
