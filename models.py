"""models.py - CNNIQ, DNNTF, HKDD, HKDD_noatt (paper) and TFHKDD, TFIQ (ours).
Copied unchanged from HKDD_Gap1_TFHKDD_Colab (Step 7 and Step B1)."""
import torch, torch.nn as nn, torch.nn.functional as F

class DSConv(nn.Module):
    # depthwise-separable conv (PAPER eq. 24-25): depthwise conv -> pointwise 1x1 conv -> BN -> ReLU (-> max-pool)
    def __init__(self, cin, cout, k, pool):
        super().__init__()
        self.dw = nn.Conv1d(cin, cin, k, padding=k // 2, groups=cin, bias=False)
        self.pw = nn.Conv1d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm1d(cout)
        self.pool = nn.MaxPool1d(2) if pool else nn.Identity()
    def forward(self, x):
        return self.pool(F.relu(self.bn(self.pw(self.dw(x)))))

class IQBranch(nn.Module):
    # PAPER Fig. 3: Conv 32x15 + pool, six DepthConv layers, global pooling, FC 64
    def __init__(self, cfg):
        super().__init__()
        st = cfg['cnn_stem']
        self.stem = nn.Sequential(nn.Conv1d(2, st['out'], st['kernel'], padding=st['kernel'] // 2, bias=False),
                                  nn.BatchNorm1d(st['out']), nn.ReLU(), nn.MaxPool1d(2))
        blocks, cin = [], st['out']
        for cout, pool in cfg['cnn_blocks']:
            blocks.append(DSConv(cin, cout, cfg['cnn_kernel'], pool)); cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Sequential(nn.Linear(cin, cfg['emb_dim']), nn.ReLU())   # ASSUMPTION: ReLU after FC 64
    def forward(self, x):                      # x: (B, 2, L)
        h = self.blocks(self.stem(x)).mean(-1) # global average pooling -> (B, 128)
        return self.fc(h)                      # F_IQ: (B, 64)

class FeatureBranch(nn.Module):
    # PAPER Sec. V-C: three dense layers (128, 96, 64) with ReLU
    def __init__(self, cfg, n_in):
        super().__init__()
        layers, d = [], n_in
        for h in cfg['dnn_hidden']:
            layers += [nn.Linear(d, h), nn.ReLU()]
            if cfg['dropout'] > 0:
                layers.append(nn.Dropout(cfg['dropout']))
            d = h
        layers += [nn.Linear(d, cfg['emb_dim']), nn.ReLU()]
        self.net = nn.Sequential(*layers)
    def forward(self, f):
        return self.net(f)                     # F_MF: (B, 64)

class CNNIQ(nn.Module):
    def __init__(self, cfg, n_feat):
        super().__init__()
        self.iq = IQBranch(cfg); self.head = nn.Linear(cfg['emb_dim'], cfg['num_classes'])
    def forward(self, x, f):
        return {'logits': self.head(self.iq(x))}

class DNNTF(nn.Module):
    def __init__(self, cfg, n_feat):
        super().__init__()
        self.ft = FeatureBranch(cfg, n_feat); self.head = nn.Linear(cfg['emb_dim'], cfg['num_classes'])
    def forward(self, x, f):
        return {'logits': self.head(self.ft(f))}

class HKDD(nn.Module):
    # PAPER Fig. 1 + eq. (28)-(31)
    def __init__(self, cfg, n_feat, use_attention=True):
        super().__init__()
        e, nc = cfg['emb_dim'], cfg['num_classes']
        d = 2 * e
        self.iq, self.ft = IQBranch(cfg), FeatureBranch(cfg, n_feat)
        self.use_attention = use_attention
        if use_attention:
            a1, a2, a3 = [int(r * d) for r in cfg['attention']]
            self.att = nn.Sequential(nn.Linear(d, a1), nn.Tanh(),     # Q1 = tanh(W1 Fc + b1)
                                     nn.Linear(a1, a2), nn.Tanh(),    # Q2 = tanh(W2 Q1 + b2)
                                     nn.Linear(a2, a3), nn.Sigmoid()) # Wc = sigmoid(W3 Q2 + b3)
        self.head = nn.Linear(d, nc)                                  # classifier on F_a   (loss L3)
        self.head_iq, self.head_ft = nn.Linear(e, nc), nn.Linear(e, nc)  # heads on F_IQ, F_MF (L1, L2)
    def forward(self, x, f):
        a, b = self.iq(x), self.ft(f)
        fc = torch.cat([a, b], dim=1)          # F_c = F_IQ (+) F_MF
        out = {'logits_iq': self.head_iq(a), 'logits_ft': self.head_ft(b)}
        if self.use_attention:
            w = self.att(fc)
            out.update(logits=self.head(fc * w), gate=w)   # F_a = F_c * W_c
        else:
            out['logits'] = self.head(fc)
        return out

MODELS = {'CNNIQ': CNNIQ, 'DNNTF': DNNTF, 'HKDD': HKDD,
          'HKDD_noatt': lambda cfg, n: HKDD(cfg, n, use_attention=False)}   # paper's 'HKDD without attention'
class TFIQBranch(nn.Module):
    # CNN stem + Transformer encoder (Ansari et al. [7]); outputs a 64-d F_IQ like HKDD's CNN
    def __init__(self, cfg):
        super().__init__()
        t = cfg['tf']; layers, cin = [], 2
        for i, (cout, k) in enumerate(t['stem']):
            layers += [nn.Conv1d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm1d(cout), nn.ReLU()]
            if i in t['pool_after']:
                layers.append(nn.MaxPool1d(2))
            cin = cout
        layers.append(nn.Dropout(t['dropout']))
        self.stem = nn.Sequential(*layers)
        n_tok = cfg['L'] // (2 ** len(t['pool_after']))
        self.embed = nn.Linear(cin, t['d_model'])
        self.pos = nn.Parameter(torch.zeros(1, n_tok, t['d_model'])); nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(t['d_model'], t['heads'], t['ff'], t['dropout'], batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, t['layers'], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(t['d_model'])
        self.fc = nn.Sequential(nn.Linear(t['d_model'], cfg['emb_dim']), nn.ReLU())
    def forward(self, x):                                   # x: (B, 2, L)
        h = self.stem(x).transpose(1, 2)                    # (B, tokens, channels)
        h = self.embed(h) + self.pos[:, :h.shape[1]]
        h = self.norm(self.encoder(h)).mean(dim=1)          # global average pooling over tokens
        return self.fc(h)                                   # F_IQ: (B, 64)

class TFHKDD(HKDD):
    # HKDD with the Transformer IQ branch; feature branch, attention fusion and losses unchanged
    def __init__(self, cfg, n_feat, use_attention=True):
        super().__init__(cfg, n_feat, use_attention)
        self.iq = TFIQBranch(cfg)

class TFIQ(CNNIQ):
    # IQ branch only (for comparison with CNNIQ)
    def __init__(self, cfg, n_feat):
        super().__init__(cfg, n_feat)
        self.iq = TFIQBranch(cfg)

MODELS.update(TFHKDD=lambda cfg, n: TFHKDD(cfg, n), TFIQ=lambda cfg, n: TFIQ(cfg, n))


# ===================== IEEE baselines (IQ only; the 228 features are ignored) =====================
# Re-implemented in PyTorch from the papers / official code, unchanged except the frame length (512 here, 128 there)
# and the output size (12 classes).

def keras_init(module):
    """Keras default initialisation, as in the authors' original (Keras) code: Glorot-uniform kernels, orthogonal
    recurrent kernels, zero biases, LSTM forget-gate bias 1. PyTorch's smaller defaults can leave these models stuck
    at chance on small-amplitude inputs such as raw RML2016.10a."""
    for m in module.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.LSTM, nn.GRU)):
            H = m.hidden_size
            for name, p in m.named_parameters():
                if name.startswith('weight_ih'):
                    nn.init.xavier_uniform_(p)
                elif name.startswith('weight_hh'):
                    nn.init.orthogonal_(p)
                elif name.startswith('bias'):
                    nn.init.zeros_(p)
                    if isinstance(m, nn.LSTM) and name.startswith('bias_ih'):
                        with torch.no_grad():
                            p[H:2 * H].fill_(1.0)          # unit_forget_bias=True (Keras default)


class MCLDNN(nn.Module):
    """J. Xu, C. Luo, G. Parr, Y. Luo, 'A Spatiotemporal Multi-Channel Learning Framework for Automatic
    Modulation Recognition', IEEE Wireless Communications Letters, 9(10):1629-1632, 2020.
    Layers follow the authors' MCLDNN.py: three streams (I/Q 2-D, I 1-D, Q 1-D), two conv fusions, 2 LSTMs, 2 FC."""
    def __init__(self, cfg, n_feat):
        super().__init__()
        C = cfg['num_classes']
        self.conv1 = nn.Conv2d(1, 50, (2, 8), padding='same')       # I/Q stream
        self.conv2 = nn.Conv1d(1, 50, 8)                             # I stream, causal (left pad 7)
        self.conv3 = nn.Conv1d(1, 50, 8)                             # Q stream, causal
        self.conv4 = nn.Conv2d(50, 50, (1, 8), padding='same')
        self.conv5 = nn.Conv2d(100, 100, (2, 5))                     # valid
        self.lstm = nn.LSTM(100, 128, num_layers=2, batch_first=True)
        self.head = nn.Sequential(nn.Linear(128, 128), nn.SELU(), nn.Dropout(0.5),
                                  nn.Linear(128, 128), nn.SELU(), nn.Dropout(0.5), nn.Linear(128, C))
        keras_init(self)

    def forward(self, iq, ft=None):
        a = F.relu(self.conv1(iq.unsqueeze(1)))                                   # (B,50,2,L)
        i = F.relu(self.conv2(F.pad(iq[:, 0:1], (7, 0))))                          # (B,50,L)
        q = F.relu(self.conv3(F.pad(iq[:, 1:2], (7, 0))))
        b = F.relu(self.conv4(torch.stack([i, q], dim=2)))                        # (B,50,2,L)
        x = F.relu(self.conv5(torch.cat([a, b], dim=1)))                          # (B,100,1,L-4)
        x = x.squeeze(2).transpose(1, 2)                                           # (B,L-4,100)
        out, _ = self.lstm(x)
        return {'logits': self.head(out[:, -1])}


class PETCGDNN(nn.Module):
    """F. Zhang, C. Luo, J. Xu, Y. Luo, 'An Efficient Deep Learning Model for Automatic Modulation Recognition
    Based on Parameter Estimation and Transformation', IEEE Communications Letters, 25(10):3287-3290, 2021.
    Part 1: Flatten + Dense(1, linear) estimates a phase; Part 2: rotate by -phase; Part 3: Conv(75, 2x8),
    Conv(25, 1x5), GRU(128), Dense(C)."""
    def __init__(self, cfg, n_feat):
        super().__init__()
        C, L = cfg['num_classes'], cfg['L']
        self.est = nn.Linear(2 * L, 1)
        self.conv1 = nn.Conv2d(1, 75, (2, 8))
        self.conv2 = nn.Conv2d(75, 25, (1, 5))
        self.gru = nn.GRU(25, 128, batch_first=True)
        self.out = nn.Linear(128, C)
        keras_init(self)

    def forward(self, iq, ft=None):
        phi = self.est(iq.flatten(1))                                              # (B,1)
        c, s = torch.cos(phi), torch.sin(phi)
        I, Q = iq[:, 0], iq[:, 1]
        x = torch.stack([I * c + Q * s, Q * c - I * s], dim=1)                     # inverse phase rotation
        x = F.relu(self.conv1(x.unsqueeze(1)))                                     # (B,75,1,L-7)
        x = F.relu(self.conv2(x))                                                  # (B,25,1,L-11)
        out, _ = self.gru(x.squeeze(2).transpose(1, 2))
        return {'logits': self.out(out[:, -1])}


class LSTM2(nn.Module):
    """S. Rajendran, W. Meert, D. Giustiniano, V. Lenders, S. Pollin, 'Deep Learning Models for Wireless Signal
    Classification With Distributed Low-Cost Spectrum Sensors', IEEE Trans. Cognitive Communications and
    Networking, 4(3):433-445, 2018. Input: L2-normalised amplitude and phase scaled to [-1, 1];
    2 stacked LSTMs of 128 cells; dense softmax output; forget-gate bias 1."""
    def __init__(self, cfg, n_feat):
        super().__init__()
        self.lstm = nn.LSTM(2, 128, num_layers=2, batch_first=True)
        self.out = nn.Linear(128, cfg['num_classes'])
        keras_init(self)                                   # includes forget-gate bias 1

    def forward(self, iq, ft=None):
        I, Q = iq[:, 0].float(), iq[:, 1].float()
        amp = torch.sqrt(I ** 2 + Q ** 2)
        amp = amp / (amp.norm(dim=1, keepdim=True) + 1e-8)
        ph = torch.atan2(Q, I) / torch.pi
        out, _ = self.lstm(torch.stack([amp, ph], dim=2).to(iq.dtype))
        return {'logits': self.out(out[:, -1])}


MODELS.update(MCLDNN=MCLDNN, PETCGDNN=PETCGDNN, LSTM2=LSTM2)


def build_model(name, cfg, n_feat=None):
    return MODELS[name](cfg, n_feat or cfg['n_features'])

def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
