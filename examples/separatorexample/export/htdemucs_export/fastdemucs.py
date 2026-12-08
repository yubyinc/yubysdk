"""HTDemucs core (same I/O as the shipped htdemucs.mlpackage) in two forms:
  Core      - the original modules, unchanged
  FastCore  - same weights, layouts changed to avoid transposes:
              * frequency-branch DConv as (1, k) Conv2d on [B, C, F, T] (no [B*F, C, T] permute), GroupNorm per frequency
              * cross-transformer channel-first [B, C, tokens] with tokens in (f t) order: 1x1 convs instead of linears,
                heads by reshape, attention via matmul transposes; LayerNorm affines, LayerScales and the attention scale
                folded into the projection weights.
inputs  spectral_magnitude [1, 4, 2048, 336] (cac), audio_waveform [1, 2, 343980]
outputs freq_output [1, 16, 2048, 336], time_output [1, 8, 343980]
"""
import math
import torch, torch.nn as nn, torch.nn.functional as F
from einops import rearrange
from typing import List
from demucs.transformer import create_2d_sin_embedding, create_sin_embedding


@torch.library.custom_op("demucsfast::axisnorm", mutates_args=())
def axisnorm(x: torch.Tensor, axes: List[int], eps: float) -> torch.Tensor:
    """Normalize to zero mean / unit variance over `axes` (no affine). Lowered to a single MIL layer_norm."""
    mean = x.mean(dim=axes, keepdim=True)
    d = x - mean
    return d * torch.rsqrt((d * d).mean(dim=axes, keepdim=True) + eps)

@axisnorm.register_fake
def _(x, axes, eps):
    return torch.empty_like(x)


def normalize_inputs(mag, mix):
    mean = mag.mean(dim=(1, 2, 3), keepdim=True); std = mag.std(dim=(1, 2, 3), keepdim=True)
    meant = mix.mean(dim=(1, 2), keepdim=True); stdt = mix.std(dim=(1, 2), keepdim=True)
    return (mag - mean) / (1e-5 + std), (mix - meant) / (1e-5 + stdt), (mean, std, meant, stdt)


def denormalize_outputs(m, x, xt, stats):
    mean, std, meant, stdt = stats
    B, _, Fq, T = x.shape
    S = len(m.sources)
    x = x.view(B, S, -1, Fq, T) * std[:, None] + mean[:, None]
    xt = xt.view(B, S, -1, xt.shape[-1]) * stdt[:, None] + meant[:, None]
    return x.reshape(B, -1, Fq, T), xt.reshape(B, -1, xt.shape[-1])


class Core(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, mag, mix):
        m = self.m
        x, xt, stats = normalize_inputs(mag, mix)
        saved, saved_t, lengths, lengths_t = [], [], [], []
        for idx, encode in enumerate(m.encoder):
            lengths.append(x.shape[-1])
            inject = None
            if idx < len(m.tencoder):
                lengths_t.append(xt.shape[-1])
                tenc = m.tencoder[idx]
                xt = tenc(xt)
                if not tenc.empty: saved_t.append(xt)
                else: inject = xt
            x = encode(x, inject)
            if idx == 0 and m.freq_emb is not None:
                frs = torch.arange(x.shape[-2], device=x.device)
                x = x + m.freq_emb_scale * m.freq_emb(frs).t()[None, :, :, None].expand_as(x)
            saved.append(x)
        b, c, f, t = x.shape
        x = rearrange(m.channel_upsampler(rearrange(x, "b c f t-> b c (f t)")), "b c (f t)-> b c f t", f=f)
        xt = m.channel_upsampler_t(xt)
        x, xt = m.crosstransformer(x, xt)
        x = rearrange(m.channel_downsampler(rearrange(x, "b c f t-> b c (f t)")), "b c (f t)-> b c f t", f=f)
        xt = m.channel_downsampler_t(xt)
        for idx, decode in enumerate(m.decoder):
            x, pre = decode(x, saved.pop(-1), lengths.pop(-1))
            offset = m.depth - len(m.tdecoder)
            if idx >= offset:
                tdec = m.tdecoder[idx - offset]
                length_t = lengths_t.pop(-1)
                xt, _ = tdec(xt, saved_t.pop(-1), length_t)
        return denormalize_outputs(m, x, xt, stats)


# ---------- frequency branch without transposes ----------

class GroupNormPerFreq(nn.Module):
    """GroupNorm(1, C) applied to each frequency row of [B, C, F, T] separately (normalizes over C and T)."""
    def __init__(self, gn, scale=None):
        super().__init__()
        w, b = gn.weight.detach().clone(), gn.bias.detach().clone()
        if scale is not None: w, b = w * scale, b * scale
        self.eps = gn.eps
        self.register_buffer('w', w[None, :, None, None]); self.register_buffer('b', b[None, :, None, None])

    def forward(self, x):
        return axisnorm(x, [1, 3], self.eps) * self.w + self.b


def conv1d_as_freq_conv2d(c):
    """Conv1d applied per frequency row == Conv2d with a (1, k) kernel on [B, C, F, T]."""
    k = c.kernel_size[0]
    m = nn.Conv2d(c.in_channels, c.out_channels, (1, k), 1, (0, c.padding[0]), (1, c.dilation[0]), bias=c.bias is not None)
    m.weight.data.copy_(c.weight.data[:, :, None, :])
    if c.bias is not None: m.bias.data.copy_(c.bias.data)
    return m


class DConvFreq(nn.Module):
    def __init__(self, dconv):
        super().__init__()
        self.layers = nn.ModuleList()
        for layer in dconv.layers:
            conv1, gn1, act, conv2, gn2, glu, scale = layer
            C = scale.scale.numel()
            s = torch.cat([scale.scale.detach(), torch.ones(C)])  # LayerScale folded into the GLU's value half
            self.layers.append(nn.ModuleList([conv1d_as_freq_conv2d(conv1), GroupNormPerFreq(gn1), conv1d_as_freq_conv2d(conv2), GroupNormPerFreq(gn2, s)]))

    def forward(self, x):
        for c1, n1, c2, n2 in self.layers:
            x = x + F.glu(n2(c2(F.gelu(n1(c1(x))))), dim=1)
        return x


class FreqEnc(nn.Module):
    def __init__(self, layer):
        super().__init__()
        assert layer.freq and not layer.norm and layer.dconv is not None and layer.rewrite is not None
        self.conv, self.dconv, self.rewrite = layer.conv, DConvFreq(layer.dconv), layer.rewrite

    def forward(self, x, inject=None):
        y = self.conv(x)
        if inject is not None:
            y = y + (inject[:, :, None] if inject.dim() == 3 else inject)
        return F.glu(self.rewrite(self.dconv(F.gelu(y))), dim=1)


class FreqDec(nn.Module):
    def __init__(self, layer):
        super().__init__()
        assert layer.freq and not layer.norm and layer.dconv is not None and layer.rewrite is not None
        self.rewrite, self.dconv, self.conv_tr, self.pad, self.last = layer.rewrite, DConvFreq(layer.dconv), layer.conv_tr, layer.pad, layer.last

    def forward(self, x, skip):
        y = self.dconv(F.glu(self.rewrite(x + skip), dim=1))
        z = self.conv_tr(y)
        if self.pad: z = z[..., self.pad:-self.pad, :]
        return z if self.last else F.gelu(z)


# ---------- channel-first cross transformer ----------

def norm_channels(x, eps):
    """LayerNorm over the channel axis of [B, C, N] without affine."""
    return axisnorm(x, [1], eps)


def conv1x1(w, b):
    m = nn.Conv1d(w.shape[1], w.shape[0], 1)
    m.weight.data.copy_(w[:, :, None]); m.bias.data.copy_(b)
    return m


def fold_norm(w, b, ln):
    """W (g * n + beta) + b == (W diag(g)) n + (W beta + b)"""
    return w * ln.weight[None, :], b + w @ ln.bias


class CFAttention(nn.Module):
    """nn.MultiheadAttention (batch_first) on channel-first tensors. Pre-norm affines, 1/sqrt(d) and LayerScale folded."""
    def __init__(self, mha, norm_q, norm_kv, layer_scale, self_attention):
        super().__init__()
        E, H = mha.embed_dim, mha.num_heads
        self.H, self.D, self.self_attention = H, E // H, self_attention
        W, b = mha.in_proj_weight.detach(), mha.in_proj_bias.detach()
        wq, bq = fold_norm(W[:E], b[:E], norm_q)
        wk, bk = fold_norm(W[E:2 * E], b[E:2 * E], norm_kv)
        wv, bv = fold_norm(W[2 * E:], b[2 * E:], norm_kv)
        s = 1.0 / math.sqrt(self.D)
        wq, bq = wq * s, bq * s
        if self_attention:
            self.qkv = conv1x1(torch.cat([wq, wk, wv]), torch.cat([bq, bk, bv]))
        else:
            self.q, self.kv = conv1x1(wq, bq), conv1x1(torch.cat([wk, wv]), torch.cat([bk, bv]))
        g = layer_scale.scale.detach()
        self.out = conv1x1(mha.out_proj.weight.detach() * g[:, None], mha.out_proj.bias.detach() * g)
        self.eps_q, self.eps_kv = norm_q.eps, norm_kv.eps

    def forward(self, x, kv=None):
        B, E, N = x.shape
        if self.self_attention:
            q, k, v = self.qkv(norm_channels(x, self.eps_q)).split(E, dim=1)
        else:
            q = self.q(norm_channels(x, self.eps_q))
            k, v = self.kv(norm_channels(kv, self.eps_kv)).split(E, dim=1)
        M = k.shape[-1]
        q, k, v = q.view(B, self.H, self.D, N), k.view(B, self.H, self.D, M), v.view(B, self.H, self.D, M)
        attn = torch.matmul(q.transpose(2, 3), k).softmax(dim=-1)          # [B, H, N, M]
        o = torch.matmul(v, attn.transpose(2, 3)).reshape(B, E, N)          # [B, H, D, N]
        return self.out(o)


class CFFeedForward(nn.Module):
    def __init__(self, layer, norm, layer_scale):
        super().__init__()
        w1, b1 = fold_norm(layer.linear1.weight.detach(), layer.linear1.bias.detach(), norm)
        g = layer_scale.scale.detach()
        self.l1, self.l2 = conv1x1(w1, b1), conv1x1(layer.linear2.weight.detach() * g[:, None], layer.linear2.bias.detach() * g)
        self.eps = norm.eps
        assert layer.activation is F.gelu

    def forward(self, x):
        return self.l2(F.gelu(self.l1(norm_channels(x, self.eps))))


class CFLayer(nn.Module):
    def __init__(self, layer):
        super().__init__()
        assert layer.norm_first and layer.norm_out is not None
        self.cross = hasattr(layer, 'cross_attn')
        if self.cross:
            self.attn = CFAttention(layer.cross_attn, layer.norm1, layer.norm2, layer.gamma_1, False)
            self.ff = CFFeedForward(layer, layer.norm3, layer.gamma_2)
        else:
            self.attn = CFAttention(layer.self_attn, layer.norm1, layer.norm1, layer.gamma_1, True)
            self.ff = CFFeedForward(layer, layer.norm2, layer.gamma_2)
        self.norm_out = layer.norm_out  # GroupNorm(1, C) over (C, tokens): native on [B, C, N]

    def forward(self, x, kv=None):
        if not getattr(self, 'skip_attn', False): x = x + self.attn(x, kv)
        if not getattr(self, 'skip_ff', False): x = x + self.ff(x)
        return F.group_norm(x, 1, self.norm_out.weight, self.norm_out.bias, self.norm_out.eps)


class CFCrossTransformer(nn.Module):
    def __init__(self, ct, C, Fr, T1, T2):
        super().__init__()
        self.layers = nn.ModuleList([CFLayer(l) for l in ct.layers])
        self.layers_t = nn.ModuleList([CFLayer(l) for l in ct.layers_t])
        self.classic_parity = ct.classic_parity
        self.norm_in, self.norm_in_t = ct.norm_in, ct.norm_in_t
        w = ct.weight_pos_embed
        # (f t) token order: the 2D embedding is [1, C, Fr, T1] and just reshapes
        self.register_buffer('pos', w * create_2d_sin_embedding(C, Fr, T1, 'cpu', ct.max_period).reshape(1, C, Fr * T1))
        self.register_buffer('pos_t', w * create_sin_embedding(T2, C, shift=0, device='cpu', max_period=ct.max_period)[:, 0, :].t()[None])

    def forward(self, x, xt):  # x [B, C, Fr, T1], xt [B, C, T2]
        B, C, Fr, T1 = x.shape
        x = x.reshape(B, C, Fr * T1)
        n, nt = self.norm_in, self.norm_in_t
        x = norm_channels(x, n.eps) * n.weight[None, :, None] + n.bias[None, :, None] + self.pos
        xt = norm_channels(xt, nt.eps) * nt.weight[None, :, None] + nt.bias[None, :, None] + self.pos_t
        for idx in range(len(self.layers)):
            if idx in getattr(self, "skip", ()): continue  # dropped layer (both branches)
            if idx % 2 == self.classic_parity:
                x, xt = self.layers[idx](x), self.layers_t[idx](xt)
            else:
                old_x = x
                x = self.layers[idx](x, xt)
                xt = self.layers_t[idx](xt, old_x)
        return x.reshape(B, C, Fr, T1), xt


class FastCore(nn.Module):
    def __init__(self, m, Fr=8, T1=336, T2=1344):
        super().__init__()
        self.m = m
        self.enc = nn.ModuleList([FreqEnc(e) for e in m.encoder])
        self.dec = nn.ModuleList([FreqDec(d) for d in m.decoder])
        up, upt = m.channel_upsampler, m.channel_upsampler_t
        self.up = nn.Conv2d(up.in_channels, up.out_channels, 1); self.up.weight.data.copy_(up.weight.data[..., None]); self.up.bias.data.copy_(up.bias.data)
        dn = m.channel_downsampler
        self.down = nn.Conv2d(dn.in_channels, dn.out_channels, 1); self.down.weight.data.copy_(dn.weight.data[..., None]); self.down.bias.data.copy_(dn.bias.data)
        self.ct = CFCrossTransformer(m.crosstransformer, up.out_channels, Fr, T1, T2)

    def forward(self, mag, mix):
        m = self.m
        x, xt, stats = normalize_inputs(mag, mix)
        saved, saved_t, lengths_t = [], [], []
        for idx, encode in enumerate(self.enc):
            inject = None
            if idx < len(m.tencoder):
                lengths_t.append(xt.shape[-1])
                tenc = m.tencoder[idx]
                xt = tenc(xt)
                if not tenc.empty: saved_t.append(xt)
                else: inject = xt
            x = encode(x, inject)
            if idx == 0 and m.freq_emb is not None:
                frs = torch.arange(x.shape[-2], device=x.device)
                x = x + m.freq_emb_scale * m.freq_emb(frs).t()[None, :, :, None]
            saved.append(x)
        x, xt = self.ct(self.up(x), m.channel_upsampler_t(xt))
        x, xt = self.down(x), m.channel_downsampler_t(xt)
        for idx, decode in enumerate(self.dec):
            x = decode(x, saved.pop(-1))
            offset = m.depth - len(m.tdecoder)
            if idx >= offset:
                xt, _ = m.tdecoder[idx - offset](xt, saved_t.pop(-1), lengths_t.pop(-1))
        return denormalize_outputs(m, x, xt, stats)


class ConvNormFromHidden(nn.Module):
    """n2(c2(g)) for c2 a 1x1 conv (Ch -> C2) and n2 a GroupNorm(1) over channels and time (per frequency row for [B,Ch,F,T],
    per sample for [B,Ch,T]) with affine (w, beta). h = W g + b is linear in g, so the statistics come from the small g.
    Numerically stable form (no E[h^2] - mean^2 cancellation):
        hbar_t = wbar . g_t + bbar (channel mean),  h_ct - hbar_t = Wc~ . g_t + bc~  (centered rows),
        var = mean_t |R [g_t; 1]|^2 + mean_t (hbar_t - mean_t hbar)^2,  with [W~ | b~]/sqrt(C2) = QR,
        out = ([W | b | 1] [g r; r; -mean r]) * w + beta,  r = 1/sqrt(var + eps)  (original conv weights, exact in fp16).  Mathematically exact."""
    def __init__(self, conv, w, beta, eps, ndim):
        super().__init__()
        W = conv.weight.data.reshape(conv.out_channels, conv.in_channels).double(); b = conv.bias.data.double()
        C2, Ch = W.shape
        wbar, bbar = W.mean(0), b.mean()
        Wc, bc = W - wbar, b - bbar
        R = torch.linalg.qr(torch.cat([Wc, bc[:, None]], 1) / math.sqrt(C2), mode='r').R   # [Ch+1, Ch+1]
        self.ch, self.eps = Ch, eps
        Conv = nn.Conv2d if ndim == 4 else nn.Conv1d
        k = (1,) * (ndim - 2)
        self.stats = Conv(Ch, Ch + 2, 1)
        self.stats.weight.data.copy_(torch.cat([R[:, :Ch], wbar[None]]).float().reshape(Ch + 2, Ch, *k))
        self.stats.bias.data.copy_(torch.cat([R[:, Ch], bbar[None]]).float())
        # output conv keeps the original (exactly fp16-representable) weights: (W g + b - mean) r; the affine is applied after
        self.out = Conv(Ch + 2, C2, 1, bias=False)
        self.out.weight.data.copy_(torch.cat([W, b[:, None], torch.ones(C2, 1, dtype=W.dtype)], 1).float().reshape(C2, Ch + 2, *k))
        shape = (1, C2) + (1,) * (ndim - 2)
        self.w = nn.Parameter(w.reshape(shape).float().clone()); self.beta = nn.Parameter(beta.reshape(shape).float().clone())

    def forward(self, g):
        Ch = self.ch
        p = self.stats(g)
        q, hbar = p[:, :Ch + 1], p[:, Ch + 1:Ch + 2]
        d = hbar - hbar.mean(-1, keepdim=True)
        var = (q * q).sum(1, keepdim=True).mean(-1, keepdim=True) + (d * d).mean(-1, keepdim=True)
        r = torch.rsqrt(var + self.eps)
        mean = hbar.mean(-1, keepdim=True)
        ones = torch.ones_like(d)
        return self.out(torch.cat([g * r, ones * r, ones * (-mean * r)], 1)) * self.w + self.beta


class DConvFreqFast(nn.Module):
    """LayerScale is applied after the GLU (not folded into the conv weights: the products would be fp16 subnormals)."""
    def __init__(self, dfreq, dconv):
        super().__init__()
        self.layers = nn.ModuleList(); self.scales = nn.ParameterList()
        for (c1, n1, c2, _), layer in zip(dfreq.layers, dconv.layers):
            gn2, scale = layer[4], layer[6]
            self.layers.append(nn.ModuleList([c1, n1, ConvNormFromHidden(c2, gn2.weight.detach(), gn2.bias.detach(), gn2.eps, 4)]))
            self.scales.append(nn.Parameter(scale.scale.detach().clone()[None, :, None, None]))

    def forward(self, x):
        for (c1, n1, cn), s in zip(self.layers, self.scales):
            x = x + s * F.glu(cn(F.gelu(n1(c1(x)))), dim=1)
        return x


def use_fast_norm2(core):
    for blk, orig in zip(list(core.enc) + list(core.dec), list(core.m.encoder) + list(core.m.decoder)): blk.dconv = DConvFreqFast(blk.dconv, orig.dconv)
    return core


class DConvTimeFast(nn.Module):
    """Time-branch DConv (on [B, C, T]) with the second GroupNorm computed from the small hidden tensor; LayerScale after the GLU."""
    def __init__(self, dconv):
        super().__init__()
        self.layers = nn.ModuleList(); self.scales = nn.ParameterList()
        for layer in dconv.layers:
            conv1, gn1, act, conv2, gn2, glu, scale = layer
            self.layers.append(nn.ModuleList([conv1, gn1, ConvNormFromHidden(conv2, gn2.weight.detach(), gn2.bias.detach(), gn2.eps, 3)]))
            self.scales.append(nn.Parameter(scale.scale.detach().clone()[None, :, None]))

    def forward(self, x):
        for (c1, n1, cn), s in zip(self.layers, self.scales):
            x = x + s * F.glu(cn(F.gelu(n1(c1(x)))), dim=1)
        return x


def use_fast_norm2_time(core):
    import copy
    core.m = copy.deepcopy(core.m)
    for t in list(core.m.tencoder) + list(core.m.tdecoder): t.dconv = DConvTimeFast(t.dconv)
    return core
