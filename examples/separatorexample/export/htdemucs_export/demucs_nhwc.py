"""HTDemucs core in channels-last layout for LiteRT (NHWC convolutions, token-major transformer), same weights.
  frequency branch [B, F, T, C], time branch [B, 1, T, C], transformer tokens [B, N, C] with N in (f t) order.
Same I/O as the Core ML / ONNX models (channel-first): spectral_magnitude [1, 4, 2048, 336], audio_waveform [1, 2, 343980]
-> freq_output [1, 4 * S, 2048, 336], time_output [1, 2 * S, 343980]; one transpose per input/output.
Every convolution is written as permute -> NCHW conv -> permute, which the converter's own NHWC transposes cancel."""
import math
import torch, torch.nn as nn, torch.nn.functional as F
from demucs.transformer import create_2d_sin_embedding, create_sin_embedding


def conv(c, x):
    """NCHW nn.Conv2d / nn.ConvTranspose2d applied to an NHWC tensor (ConvTrNHWC works on NHWC directly)."""
    if isinstance(c, ConvTrNHWC): return c(x)
    return c(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class ConvTrNHWC(nn.Module):
    """A stride-4, kernel-8 nn.ConvTranspose2d without transposed convolution, on NHWC (batch 1), axis = 1 (frequency, H) or
    2 (time, W): a 2-tap convolution to 4x channels over the input padded by 1 on both sides, then the 4 phases interleaved.
    Output position 4m + j = x[m] * W[j] + x[m - 1] * W[j + 4]; channel j * Cout + c of the convolution holds phase j.
    Same output (length 4L + 4) as the transposed convolution."""
    def __init__(self, ct, axis):
        super().__init__()
        W = ct.weight.data                                          # [Cin, Cout, 8, 1] or [Cin, Cout, 1, 8]
        assert tuple(ct.stride) in ((4, 1), (1, 4)) and max(ct.kernel_size) == 8 and max(ct.padding) == 0
        Cin, Cout = W.shape[:2]; self.cout, self.axis = Cout, axis
        k = W[:, :, :, 0] if axis == 1 else W[:, :, 0, :]           # [Cin, Cout, 8]
        w = torch.zeros(4 * Cout, Cin, 2)
        for j in range(4):
            w[j * Cout:(j + 1) * Cout, :, 0] = k[:, :, j + 4].T    # tap 0 reads x[m - 1]
            w[j * Cout:(j + 1) * Cout, :, 1] = k[:, :, j].T        # tap 1 reads x[m]
        shape = (2, 1) if axis == 1 else (1, 2)
        self.c = nn.Conv2d(Cin, 4 * Cout, shape, 1, (1, 0) if axis == 1 else (0, 1), bias=ct.bias is not None)
        self.c.weight.data.copy_(w.reshape(4 * Cout, Cin, *shape))
        if ct.bias is not None: self.c.bias.data.copy_(ct.bias.data.repeat(4))

    def forward(self, x):                                           # [1, H, W, Cin]
        h = self.c(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)       # [1, H', W', 4 Cout]
        _, H, W, _ = h.shape
        if self.axis == 2: return h.reshape(1, H, 4 * W, self.cout)                 # time: phases are already adjacent
        return h.reshape(H, W, 4, self.cout).permute(0, 2, 1, 3).reshape(1, 4 * H, W, self.cout)


def as_conv2d(c):
    """Conv1d over time -> Conv2d with a (1, k) kernel (time is the W axis)."""
    k = c.kernel_size[0]
    m = nn.Conv2d(c.in_channels, c.out_channels, (1, k), (1, c.stride[0]), (0, c.padding[0]), (1, c.dilation[0]), bias=c.bias is not None)
    m.weight.data.copy_(c.weight.data[:, :, None, :])
    if c.bias is not None: m.bias.data.copy_(c.bias.data)
    return m


def as_convtr2d(c):
    """ConvTranspose1d over time -> ConvTranspose2d with a (1, k) kernel."""
    k = c.kernel_size[0]
    m = nn.ConvTranspose2d(c.in_channels, c.out_channels, (1, k), (1, c.stride[0]), (0, c.padding[0]), bias=c.bias is not None)
    m.weight.data.copy_(c.weight.data[:, :, None, :])
    if c.bias is not None: m.bias.data.copy_(c.bias.data)
    return m


def norm(x, dims, eps):
    mean = x.mean(dim=dims, keepdim=True); d = x - mean
    return d * torch.rsqrt((d * d).mean(dim=dims, keepdim=True) + eps)


def glu(x):  # GLU over channels (last axis)
    a, b = x.chunk(2, dim=-1)
    return a * torch.sigmoid(b)


class DConv(nn.Module):
    """DConv residual stack on [B, H, T, C]. GroupNorm(1, C) per row of H (frequency branch) or over everything (time
    branch, H = 1) = normalization over (T, C) or (H, T, C)."""
    def __init__(self, dconv, per_row):
        super().__init__()
        self.dims = (2, 3) if per_row else (1, 2, 3)
        self.c1, self.c2, self.n1w, self.n1b, self.n2w, self.n2b, self.scale, self.eps = (nn.ModuleList(), nn.ModuleList(), nn.ParameterList(),
            nn.ParameterList(), nn.ParameterList(), nn.ParameterList(), nn.ParameterList(), [])
        for layer in dconv.layers:
            c1, gn1, _, c2, gn2, _, ls = layer
            self.c1.append(as_conv2d(c1)); self.c2.append(as_conv2d(c2))
            for lst, t in ((self.n1w, gn1.weight), (self.n1b, gn1.bias), (self.n2w, gn2.weight), (self.n2b, gn2.bias), (self.scale, ls.scale)):
                lst.append(nn.Parameter(t.detach().clone()))
            self.eps.append((gn1.eps, gn2.eps))

    def forward(self, x):
        for i in range(len(self.c1)):
            h = conv(self.c1[i], x)
            h = F.gelu(norm(h, self.dims, self.eps[i][0]) * self.n1w[i] + self.n1b[i])
            h = conv(self.c2[i], h)
            h = norm(h, self.dims, self.eps[i][1]) * self.n2w[i] + self.n2b[i]
            x = x + self.scale[i] * glu(h)
        return x


class FreqEnc(nn.Module):
    def __init__(self, l):
        super().__init__()
        self.conv, self.dconv, self.rewrite = l.conv, DConv(l.dconv, True), l.rewrite

    def forward(self, x):
        return glu(conv(self.rewrite, self.dconv(F.gelu(conv(self.conv, x)))))


class FreqDec(nn.Module):
    def __init__(self, l, convtr='native'):
        super().__init__()
        self.rewrite, self.dconv, self.conv_tr, self.pad, self.last = l.rewrite, DConv(l.dconv, True), l.conv_tr, l.pad, l.last
        if convtr == 'conv': self.conv_tr = ConvTrNHWC(l.conv_tr, 1)

    def forward(self, x, skip):
        z = conv(self.conv_tr, self.dconv(glu(conv(self.rewrite, x + skip))))
        if self.pad: z = z[:, self.pad:-self.pad]
        return z if self.last else F.gelu(z)


class TimeEnc(nn.Module):
    def __init__(self, l):
        super().__init__()
        self.stride = l.stride
        self.conv, self.dconv, self.rewrite = as_conv2d(l.conv), DConv(l.dconv, False), as_conv2d(l.rewrite)

    def forward(self, x):  # [B, 1, T, C]
        le = x.shape[2]
        if le % self.stride: x = F.pad(x, (0, 0, 0, self.stride - le % self.stride))
        return glu(conv(self.rewrite, self.dconv(F.gelu(conv(self.conv, x)))))


class TimeDec(nn.Module):
    def __init__(self, l, convtr='native'):
        super().__init__()
        self.rewrite, self.dconv, self.conv_tr, self.pad, self.last = as_conv2d(l.rewrite), DConv(l.dconv, False), as_convtr2d(l.conv_tr), l.pad, l.last
        if convtr == 'conv': self.conv_tr = ConvTrNHWC(self.conv_tr, 2)

    def forward(self, x, skip, length):
        z = conv(self.conv_tr, self.dconv(glu(conv(self.rewrite, x + skip))))
        z = z[:, :, self.pad:self.pad + length]
        return z if self.last else F.gelu(z)


def linear(w, b):
    m = nn.Linear(w.shape[1], w.shape[0]); m.weight.data.copy_(w); m.bias.data.copy_(b); return m


def fold_norm(w, b, ln):
    return w * ln.weight[None, :], b + w @ ln.bias


class Attention(nn.Module):
    """nn.MultiheadAttention (batch_first) with pre-norm affines, 1/sqrt(d) and LayerScale folded into the projections."""
    def __init__(self, mha, norm_q, norm_kv, layer_scale, self_attention):
        super().__init__()
        E, H = mha.embed_dim, mha.num_heads
        self.H, self.D, self.self_attention, self.eps_q, self.eps_kv = H, E // H, self_attention, norm_q.eps, norm_kv.eps
        W, b = mha.in_proj_weight.detach(), mha.in_proj_bias.detach()
        wq, bq = fold_norm(W[:E], b[:E], norm_q); wk, bk = fold_norm(W[E:2 * E], b[E:2 * E], norm_kv); wv, bv = fold_norm(W[2 * E:], b[2 * E:], norm_kv)
        s = 1.0 / math.sqrt(self.D); wq, bq = wq * s, bq * s
        if self_attention: self.qkv = linear(torch.cat([wq, wk, wv]), torch.cat([bq, bk, bv]))
        else: self.q, self.kv = linear(wq, bq), linear(torch.cat([wk, wv]), torch.cat([bk, bv]))
        g = layer_scale.scale.detach()
        self.out = linear(mha.out_proj.weight.detach() * g[:, None], mha.out_proj.bias.detach() * g)

    def forward(self, x, kv=None):
        B, N, E = x.shape
        if self.self_attention: q, k, v = self.qkv(norm(x, (2,), self.eps_q)).split(E, dim=-1)
        else:
            q = self.q(norm(x, (2,), self.eps_q)); k, v = self.kv(norm(kv, (2,), self.eps_kv)).split(E, dim=-1)
        M = k.shape[1]
        q = q.view(B, N, self.H, self.D).transpose(1, 2); k = k.view(B, M, self.H, self.D).transpose(1, 2); v = v.view(B, M, self.H, self.D).transpose(1, 2)
        o = torch.matmul(torch.matmul(q, k.transpose(2, 3)).softmax(dim=-1), v)   # [B, H, N, D]
        return self.out(o.transpose(1, 2).reshape(B, N, E))


class Layer(nn.Module):
    def __init__(self, l):
        super().__init__()
        cross = hasattr(l, 'cross_attn')
        self.attn = Attention(l.cross_attn, l.norm1, l.norm2, l.gamma_1, False) if cross else Attention(l.self_attn, l.norm1, l.norm1, l.gamma_1, True)
        nff = l.norm3 if cross else l.norm2
        w1, b1 = fold_norm(l.linear1.weight.detach(), l.linear1.bias.detach(), nff)
        g = l.gamma_2.scale.detach()
        self.l1, self.l2, self.eps_ff = linear(w1, b1), linear(l.linear2.weight.detach() * g[:, None], l.linear2.bias.detach() * g), nff.eps
        self.now, self.nob, self.eps_out = nn.Parameter(l.norm_out.weight.detach().clone()), nn.Parameter(l.norm_out.bias.detach().clone()), l.norm_out.eps

    def forward(self, x, kv=None):
        x = x + self.attn(x, kv)
        x = x + self.l2(F.gelu(self.l1(norm(x, (2,), self.eps_ff))))
        return norm(x, (1, 2), self.eps_out) * self.now + self.nob   # GroupNorm(1, C) over (tokens, C)


class CrossTransformer(nn.Module):
    def __init__(self, ct, C, Fr, T1, T2):
        super().__init__()
        self.layers, self.layers_t = nn.ModuleList([Layer(l) for l in ct.layers]), nn.ModuleList([Layer(l) for l in ct.layers_t])
        self.classic_parity, self.norm_in, self.norm_in_t = ct.classic_parity, ct.norm_in, ct.norm_in_t
        w = ct.weight_pos_embed
        self.register_buffer('pos', w * create_2d_sin_embedding(C, Fr, T1, 'cpu', ct.max_period).permute(0, 2, 3, 1).reshape(1, Fr * T1, C))
        self.register_buffer('pos_t', w * create_sin_embedding(T2, C, shift=0, device='cpu', max_period=ct.max_period)[:, 0, :][None])

    def forward(self, x, xt):  # x [B, Fr, T1, C], xt [B, 1, T2, C]
        B, Fr, T1, C = x.shape
        x = x.reshape(B, Fr * T1, C); xt = xt.reshape(B, -1, C)
        n, nt = self.norm_in, self.norm_in_t
        x = norm(x, (2,), n.eps) * n.weight + n.bias + self.pos
        xt = norm(xt, (2,), nt.eps) * nt.weight + nt.bias + self.pos_t
        for idx in range(len(self.layers)):
            if idx % 2 == self.classic_parity: x, xt = self.layers[idx](x), self.layers_t[idx](xt)
            else:
                old_x = x
                x = self.layers[idx](x, xt); xt = self.layers_t[idx](xt, old_x)
        return x.reshape(B, Fr, T1, C), xt.reshape(B, 1, -1, C)


class NHWCCore(nn.Module):
    def __init__(self, m, Fr=8, T1=336, T2=1344, convtr='native'):
        """convtr = 'native' (ConvTranspose2d) or 'conv' (ConvTrNHWC: 2-tap convolution + interleave, no transposed convolution)."""
        super().__init__()
        self.enc, self.dec = nn.ModuleList([FreqEnc(e) for e in m.encoder]), nn.ModuleList([FreqDec(d, convtr) for d in m.decoder])
        self.tenc, self.tdec = nn.ModuleList([TimeEnc(e) for e in m.tencoder]), nn.ModuleList([TimeDec(d, convtr) for d in m.tdecoder])
        assert not any(t.empty for t in m.tencoder)
        with torch.no_grad(): emb = m.freq_emb(torch.arange(m.freq_emb.embedding.num_embeddings))   # ScaledEmbedding (includes its scale)
        self.register_buffer('freq_emb', m.freq_emb_scale * emb.detach().clone()[None, :, None, :])
        up, upt, dn, dnt = m.channel_upsampler, m.channel_upsampler_t, m.channel_downsampler, m.channel_downsampler_t
        self.up, self.upt, self.down, self.downt = [linear(c.weight.detach()[:, :, 0], c.bias.detach()) for c in (up, upt, dn, dnt)]
        self.ct = CrossTransformer(m.crosstransformer, up.out_channels, Fr, T1, T2)

    def forward(self, mag, mix):
        mean, std = mag.mean(dim=(1, 2, 3), keepdim=True), mag.std(dim=(1, 2, 3), keepdim=True)
        meant, stdt = mix.mean(dim=(1, 2), keepdim=True), mix.std(dim=(1, 2), keepdim=True)
        x = ((mag - mean) / (1e-5 + std)).permute(0, 2, 3, 1)                 # [B, F, T, 4]
        xt = ((mix - meant) / (1e-5 + stdt)).permute(0, 2, 1)[:, None]        # [B, 1, T, 2]
        saved, saved_t, lengths_t = [], [], []
        for idx, (enc, tenc) in enumerate(zip(self.enc, self.tenc)):
            lengths_t.append(xt.shape[2])
            xt = tenc(xt); saved_t.append(xt)
            x = enc(x)
            if idx == 0: x = x + self.freq_emb
            saved.append(x)
        x, xt = self.ct(self.up(x), self.upt(xt))
        x, xt = self.down(x), self.downt(xt)
        for dec, tdec in zip(self.dec, self.tdec):
            x = dec(x, saved.pop(-1))
            xt = tdec(xt, saved_t.pop(-1), lengths_t.pop(-1))
        x = x.permute(0, 3, 1, 2) * std + mean                                # [B, 4 S, F, T]
        xt = xt[:, 0].permute(0, 2, 1) * stdt + meant                         # [B, 2 S, T]
        return x, xt
