# Prepara as gravações reais do Brama: corta, normaliza, faz fade e codifica em Opus.
# Uso: python3 prep.py  (lê /tmp/sons/ffl e /tmp/sons/raw, escreve /tmp/sons/out e gravados.json)
import json, base64, subprocess, os, sys
import numpy as np, soundfile as sf

FFL = '/tmp/sons/ffl'; RAW = '/tmp/sons/raw'; OUT = '/tmp/sons/out'
os.makedirs(OUT, exist_ok=True)
SR = 48000

def le(p):
    x, sr = sf.read(p, always_2d=True) if p.endswith('.wav') else le_ff(p)
    return x, sr

def le_ff(p):
    tmp = '/tmp/sons/_t.wav'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', p, '-ar', str(SR), tmp], check=True)
    x, sr = sf.read(tmp, always_2d=True)
    return x, sr

def reamostra(x, sr):
    if sr == SR: return x
    tmp_i, tmp_o = '/tmp/sons/_a.wav', '/tmp/sons/_b.wav'
    sf.write(tmp_i, x, sr, subtype='FLOAT')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', tmp_i, '-af', 'aresample=resampler=soxr', '-ar', str(SR), tmp_o], check=True)
    y, _ = sf.read(tmp_o, always_2d=True)
    return y

def env_db(m, sr, w=0.005):
    n = max(1, int(sr * w))
    e = np.sqrt(np.convolve(m * m, np.ones(n) / n, 'same') + 1e-12)
    return 20 * np.log10(e)

def eventos(x, sr, rel=-38, gap=.22, minlen=.02):
    """Divide uma gravação com várias tomadas em eventos separados."""
    m = x.mean(1); db = env_db(m, sr); top = db.max(); on = db > top + rel
    ev = []; i = 0; N = len(m); g = int(gap * sr)
    while i < N:
        if on[i]:
            j = i; last = i
            while j < N and j - last < g:
                if on[j]: last = j
                j += 1
            if (last - i) / sr >= minlen: ev.append((i, last))
            i = j
        else: i += 1
    return ev

def corta(x, sr, a, b, pre=.012, maxd=None, fade=.06):
    a = max(0, a - int(pre * sr)); b = min(len(x), b + int(.04 * sr))
    if maxd: b = min(b, a + int(maxd * sr))
    y = x[a:b].copy(); nf = min(len(y) // 2, int(fade * sr))
    if nf > 0: y[-nf:] *= np.linspace(1, 0, nf)[:, None] ** 2
    ni = min(len(y) // 4, int(.003 * sr))
    if ni > 0: y[:ni] *= np.linspace(0, 1, ni)[:, None]
    return y

def normaliza(y, alvo_rms=-20, pico=-1.0):
    """Mesma intensidade para sons da mesma família; nunca passa do pico."""
    m = y.mean(1); db = env_db(m, SR, .02); act = db > db.max() - 20
    rms = 10 * np.log10(np.mean((m[act] if act.any() else m) ** 2) + 1e-12)
    g = 10 ** ((alvo_rms - rms) / 20)
    pk = np.abs(y).max() * g; lim = 10 ** (pico / 20)
    if pk > lim: g *= lim / pk
    return y * g

def grava(nome, y, estereo=False, kbps=40):
    if not estereo: y = y.mean(1, keepdims=True)
    tmp = f'/tmp/sons/_{nome}.wav'; sf.write(tmp, y, SR, subtype='FLOAT')
    o = f'{OUT}/{nome}.ogg'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', tmp, '-c:a', 'libopus', '-b:a', f'{kbps}k',
                    '-ac', '2' if estereo else '1', '-application', 'audio', o], check=True)
    os.remove(tmp)
    return o

MAN = {}
def junta(nome, y, **k):
    o = grava(nome, y, **k); MAN[nome] = {'dur': round(len(y) / SR, 3), 'kb': round(os.path.getsize(o) / 1024, 1)}

# ---------- armas ----------
def mec(nome, f, idx=(0,), maxd=.75, alvo=-20, fade=.08):
    x, sr = sf.read(f'{FFL}/{f}.wav', always_2d=True); x = reamostra(x, sr)
    ev = eventos(x, SR)
    if not ev: print('sem eventos', f); return
    for k, i in enumerate(idx):
        if i >= len(ev): print('falta evento', f, i, len(ev)); continue
        a, b = ev[i]
        # começa mesmo antes do estalo principal, para bater certo com a animação
        m = np.abs(x[a:b].mean(1)); a = a + max(0, int(np.argmax(m > m.max() * .3)) - int(.012 * SR))
        y = corta(x, SR, a, b, pre=0, maxd=maxd, fade=fade)
        junta(nome + (f'{k+1}' if len(idx) > 1 else ''), normaliza(y, alvo))

def tiro(nome, f, maxd=3.4):
    x, sr = sf.read(f'{FFL}/{f}.wav', always_2d=True); x = reamostra(x, sr)
    m = np.abs(x.mean(1)); a = int(np.argmax(m > m.max() * .2))
    y = corta(x, SR, a, a + int(maxd * SR), pre=.004, maxd=maxd, fade=1.4)
    junta(nome, normaliza(y, -14, -.5), estereo=True, kbps=56)

if 'armas' in sys.argv or len(sys.argv) == 1:
    # Tikka T3 (ferrolho) — a carabina .308
    tiro('t_tiro1', 'W_26'); tiro('t_tiro2', 'W_28')
    mec('t_cima', 'W_6', (0,)); mec('t_tras', 'W_9', (0,)); mec('t_frente', 'W_12', (0,))
    mec('t_abre', 'W_8', (0,)); mec('t_bala', 'W_21', (0,)); mec('t_seco', 'W_13', (0,), alvo=-18)
    mec('t_seg', 'W_18', (0,), alvo=-24)
    # Marlin 336 (alavanca .30-30)
    tiro('m_tiro1', 'I_19'); tiro('m_tiro2', 'I_21')
    mec('m_baixo', 'I_2', (0,)); mec('m_cima', 'I_4', (0,)); mec('m_bala', 'I_14', (0,)); mec('m_seco', 'I_8', (0,), alvo=-18)
    # Charles Daly 12 — justaposta
    tiro('c_tiro1', 'H_18'); tiro('c_tiro2', 'H_20')
    mec('c_destr', 'H_13', (0, 1)); mec('c_bala', 'H_7', (0,), maxd=.6); mec('c_seco', 'H_8', (0,), alvo=-18)
    mec('c_fecha', 'H_5', (0,)); mec('c_seg', 'H_12', (0,), alvo=-24)
    # Benelli Nova 12 — sobreposta
    tiro('n_tiro1', 'O_18'); tiro('n_tiro2', 'O_20')
    mec('n_destr', 'O_13', (0,)); mec('n_bala', 'O_7', (0,), maxd=.6); mec('n_seco', 'O_8', (0,), alvo=-18)
    mec('n_fecha', 'O_5', (0,))
    # Winchester Model 12 — semiautomática
    tiro('k_tiro1', 'K_19'); tiro('k_tiro2', 'K_21')
    mec('k_bala', 'K_13', (0, 1), maxd=.6); mec('k_fecha', 'K_5', (0,)); mec('k_seco', 'K_7', (0,), alvo=-18)

# ---------- animais e ambiente ----------
def clip(nome, f, a=0, b=None, alvo=-20, est=False, kbps=32, fade=.08, ev=None, maxd=None, rel=-30, gap=.12):
    x, sr = le_ff(f'{RAW}/{f}')
    if ev is not None:
        e = eventos(x, sr, rel=rel, gap=gap); i0, i1 = e[ev]; y = corta(x, sr, i0, i1, maxd=maxd, fade=fade)
    else:
        i0 = int(a * sr); i1 = len(x) if b is None else int(b * sr); y = corta(x, sr, i0, i1, pre=0, fade=fade)
    junta(nome, normaliza(y, alvo), estereo=est, kbps=kbps)

def laco(nome, f, a, dur, alvo=-24, kbps=28, cross=1.5, est=False):
    """Laço sem costura: o fim desliza para dentro do princípio."""
    x, sr = le_ff(f'{RAW}/{f}'); i0 = int(a * sr); n = int(dur * sr); c = int(cross * sr)
    y = x[i0:i0 + n + c].copy(); w = np.linspace(0, 1, c)[:, None]
    y[:c] = y[:c] * np.sqrt(w) + y[n:n + c] * np.sqrt(1 - w); y = y[:n]
    junta(nome, normaliza(y, alvo, -3), estereo=est, kbps=kbps)

if 'bichos' in sys.argv or len(sys.argv) == 1:
    clip('veado1', 'ms_lion_bellow.ogg', alvo=-18)
    clip('veado2', '0ad_cattle_06.ogg', alvo=-18)
    for i in (1, 2): clip(f'ronco{i}', f'an_animalia_reindeer.{i}.ogg', alvo=-20)
    clip('cerva1', 'ms_lamb.ogg', alvo=-20); clip('cerva2', 'ms_goat_bleat_02.ogg', alvo=-20)
    for i in range(3): clip(f'corco{i+1}', 'ms_dog_bark.ogg', ev=(0,2,3)[i], alvo=-18, maxd=.35, rel=-16, gap=.04)
    clip('javali1', '0ad_pig_10.ogg', alvo=-18); clip('javali2', 'an_animalia_pig.2.ogg', alvo=-18); clip('javali3', '0ad_pig_12.ogg', alvo=-18)
    clip('guincho', 'ms_pig_squeal.ogg', alvo=-18)
    clip('pato', 'ms_duck_quack_02.ogg', alvo=-18)
    clip('pombo', 'ms_pigeon.ogg', alvo=-20)
    clip('codorniz', 'ms_quail.ogg', alvo=-20)
    clip('perdiz', 'an_animalia_chicken.ogg', alvo=-20)
    clip('ave1', 'ms_bird_01.ogg', a=.72, alvo=-22); clip('ave2', 'ms_bird_02.ogg', alvo=-22); clip('ave3', 'ms_bird_03.ogg', alvo=-22)
    clip('mocho', 'ms_owl_hoot.ogg', alvo=-22)
    clip('bufo', 'ms_horse_snort_02.ogg', alvo=-18)
    for i in range(3): clip(f'carne{i+1}', f'0ad_fleshimp_1{i}.ogg', alvo=-16)
    for i in (2, 3, 4): clip(f'agua{i-1}', f'cc0_40-cc0-water-splash-slime-sfx_splash_0{i}.ogg', alvo=-20)
    laco('vento', '0ad_wind_11.ogg', 20, 32, alvo=-26)
    laco('rio', '0ad_river_slow_21.ogg', 1, 20, alvo=-24)
    laco('chuva', 'ms_rain_medium.ogg', .5, 13, alvo=-22, kbps=40, est=True)
    laco('passaros', '0ad_day_temperate_11.ogg', 0, 22, alvo=-26, kbps=32, est=True)

old = {}
if os.path.exists('/tmp/sons/manifest.json'): old = json.load(open('/tmp/sons/manifest.json'))
old.update(MAN); json.dump(old, open('/tmp/sons/manifest.json', 'w'), indent=1)
G = {k: base64.b64encode(open(f'{OUT}/{k}.ogg', 'rb').read()).decode() for k in sorted(old)}
json.dump(G, open('/home/claude/sons/gravados.json', 'w'), separators=(',', ':'))
print(len(G), 'sons,', round(sum(len(v) for v in G.values()) / 1024), 'KB em base64')
for k, v in MAN.items(): print(f'{k:10s} {v["dur"]:6.2f}s {v["kb"]:6.1f}KB')
