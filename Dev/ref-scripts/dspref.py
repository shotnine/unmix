# Reference outputs from UVR6's own STFT class and a copy of its MDX demix loop (HostBlend path).
import sys, numpy as np, torch
sys.path.insert(0, sys.argv[1])          # UVR source checkout
from uvr6.archs.mdx_net.tfc_tdf_v3 import STFT
out = sys.argv[2]
rng = np.random.default_rng(2)

# 1. STFT / iSTFT
x = rng.standard_normal(1024 * 255).astype(np.float32) * 0.3
st = STFT(6144, 1024, 3072, torch.device('cpu'))
spec = st(torch.from_numpy(np.stack([x, x]))[None])         # (1, 4, 3072, t)
re, im = spec[0, 0].numpy(), spec[0, 1].numpy()
x.tofile(out + '/stft.in'); np.concatenate([re.ravel(), im.ravel()]).astype(np.float32).tofile(out + '/stft.out')
back = st.inverse(spec)[0, 0].numpy()
back.astype(np.float32).tofile(out + '/istft.out')

# 2. the demix loop with a stand-in network (x * 0.5), Inst HQ 3's settings
n_fft, hop, dim_f, dim_t, comp = 6144, 1024, 3072, 256, 1.022
trim = n_fft // 2
model_chunk = hop * (dim_t - 1)
stft = STFT(n_fft, hop, dim_f, torch.device('cpu'))

def run_model(mix, use_model):
    spek = stft(mix)
    spek[:, :, :3, :] *= 0
    pred = spek * 0.5 if use_model else spek
    return stft.inverse(pred)

def demix_core(mix, chunk_size, overlap, use_model):
    gen_size = chunk_size - 2 * trim
    pad = gen_size + trim - ((mix.shape[-1]) % gen_size)
    mixture = np.concatenate((np.zeros((2, trim), dtype="float32"), mix, np.zeros((2, pad), dtype="float32")), 1)
    mixture = torch.from_numpy(mixture)
    n = mixture.shape[-1]
    step = model_chunk - n_fft if overlap is None else int((1 - overlap) * chunk_size)
    result = np.zeros((1, 2, n), dtype=np.float32); divider = np.zeros((1, 2, n), dtype=np.float32)
    for i in range(0, n, step):
        start = i; end = min(i + chunk_size, n); L = end - start
        window = np.tile(np.hanning(L)[None, None, :], (1, 2, 1))
        part = mixture[:, start:end]
        if end != i + chunk_size:
            part = torch.cat((part, torch.zeros((2, (i + chunk_size) - end))), dim=-1)
        tw = run_model(part[None], use_model).numpy()
        tw[..., :L] *= window
        divider[..., start:end] += window
        result[..., start:end] += tw[..., :L]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = result / divider
    return t[0, :, trim:-trim][:, :mix.shape[-1]]

length = 44100 * 14 + 123
mix = (rng.standard_normal((2, length)) * 0.2).astype(np.float32)
src = demix_core(mix, model_chunk, None, True) * comp
raw = demix_core(mix, hop * 255, 0.02, False)
sec = raw - src
mix.tofile(out + '/mix.in')
np.concatenate([src[0], src[1], sec[0], sec[1]]).astype(np.float32).tofile(out + '/mix.out')
print("refs written", re.shape, back.shape, src.shape)
