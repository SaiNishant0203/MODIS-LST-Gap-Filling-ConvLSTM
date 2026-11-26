"""ConvLSTM gap-filling network, following Fig. 3 of the paper:
ConvLSTM(32, 3x3, full sequence) -> BatchNorm -> Dropout(0.15)
-> ConvLSTM(16, 3x3, last state) -> BatchNorm -> Dropout(0.10)
-> Conv2D(1x1, linear) -> + last input LST frame (residual) -> filled LST map
"""
import torch
import torch.nn as nn
import torch.nn.functional as Fn

class ConvLSTMCell(nn.Module):
    def __init__(self, cin, ch, k=3):
        super().__init__()
        self.ch = ch
        self.conv = nn.Conv2d(cin + ch, 4 * ch, k, padding=k // 2)

    def forward(self, x, h, c):
        i, f, o, g = torch.split(self.conv(torch.cat([x, h], 1)), self.ch, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c

class GapConvLSTM(nn.Module):
    def __init__(self, cin=6, k=3, f1=32, f2=16):
        super().__init__()
        self.l1 = ConvLSTMCell(cin, f1, k); self.bn1 = nn.BatchNorm2d(f1); self.d1 = nn.Dropout(0.15)
        self.l2 = ConvLSTMCell(f1, f2, k); self.bn2 = nn.BatchNorm2d(f2); self.d2 = nn.Dropout(0.10)
        self.head = nn.Conv2d(f2, 1, 1)
        self.f1, self.f2 = f1, f2

    def forward(self, x):                      # x: (B, T, C, H, W); channel 0 = LST
        B, T, C, H, W = x.shape
        h = x.new_zeros(B, self.f1, H, W); c = torch.zeros_like(h)
        seq = []
        for t in range(T):
            h, c = self.l1(x[:, t], h, c); seq.append(h)
        s = torch.stack(seq, 1).reshape(B * T, self.f1, H, W)
        s = self.d1(self.bn1(s)).reshape(B, T, self.f1, H, W)
        h = x.new_zeros(B, self.f2, H, W); c = torch.zeros_like(h)
        for t in range(T):
            h, c = self.l2(s[:, t], h, c)
        z = self.d2(self.bn2(h))
        return self.head(z)[:, 0] + x[:, -1, 0]   # residual: last input LST frame

def n_params(m):
    return sum(p.numel() for p in m.parameters())

def ssim_loss(pred, true, win=7, sigma=1.5):
    """1 - SSIM, computed with a Gaussian window on (B, H, W) tensors."""
    g = torch.exp(-(torch.arange(win, device=pred.device) - win // 2) ** 2 / (2 * sigma ** 2))
    g = (g / g.sum()); k = (g[:, None] * g[None, :])[None, None]
    p, t = pred[:, None], true[:, None]
    mu_p = Fn.conv2d(p, k); mu_t = Fn.conv2d(t, k)
    s_pp = Fn.conv2d(p * p, k) - mu_p ** 2
    s_tt = Fn.conv2d(t * t, k) - mu_t ** 2
    s_pt = Fn.conv2d(p * t, k) - mu_p * mu_t
    L = 6.0                                      # dynamic range of standardised LST
    c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    ssim = ((2 * mu_p * mu_t + c1) * (2 * s_pt + c2)) / ((mu_p ** 2 + mu_t ** 2 + c1) * (s_pp + s_tt + c2))
    return 1 - ssim.mean()
