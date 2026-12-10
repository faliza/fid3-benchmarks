# zero_latency.py -- fid3 latency on Raspberry Pi Zero 2 W (Python 3, Raspberry Pi OS)
# Same tasks as the Rpi5 scripts (Rpi5_filtering.py, Rpi5_FFT.py, Rpi5_FE.py)
# and the MLP from MLP.py, on window 1 of the PAMAP2 hand accelerometer:
#   Filtering  Biquad Butterworth (fc = 5 Hz, fs = 100 Hz), 512 x 3
#   FFT64      fft_iterative on 8 segments x 3 axes (complex), no magnitudes
#   FE         compute_features on the 512 FFT magnitudes per axis -> 42
#   MLP        42 -> 16 (ReLU) -> 6, trained weights
#   DWT        3-level Haar on 512 x 3
# Runs all tasks 10 times, times each one, prints the average (us).
# Needs data.bin (window + MLP weights) in the same folder.
# Run:  taskset -c 3 python3 zero_latency.py

import math, time, gc, array

REPS = 10
N = 512
SEG = 64
NI, NH, NO = 42, 16, 6

# ---------------- load data.bin ----------------
buf = array.array('f', bytes(4 * (3 * N + NH * NI + NH + NO * NH + NO)))
with open('data.bin', 'rb') as f:
    f.readinto(buf)
o = 0
ACC = [list(buf[o + a * N: o + (a + 1) * N]) for a in range(3)]; o += 3 * N
W1 = [list(buf[o + h * NI: o + (h + 1) * NI]) for h in range(NH)]; o += NH * NI
B1 = list(buf[o: o + NH]); o += NH
W2 = [list(buf[o + k * NH: o + (k + 1) * NH]) for k in range(NO)]; o += NO * NH
B2 = list(buf[o: o + NO])
del buf
gc.collect()

# ---------------- Filtering (Rpi5_filtering.py) ----------------
FB0 = 0.020083365564211
FB1 = 0.040166731128422
FB2 = 0.020083365564211
FA1 = -1.561018075800718
FA2 = 0.641351538057563

class Biquad:
    def __init__(self):
        self.x1 = self.x2 = 0.0
        self.y1 = self.y2 = 0.0

    def lowpass(self, x):
        y = FB0*x + FB1*self.x1 + FB2*self.x2 - FA1*self.y1 - FA2*self.y2
        self.x2, self.x1 = self.x1, x
        self.y2, self.y1 = self.y1, y
        return y

FILT = [[0.0] * N for _ in range(3)]

def task_filtering():
    fx, fy, fz = Biquad(), Biquad(), Biquad()
    X, Y, Z = ACC
    FX, FY, FZ = FILT
    for i in range(N):
        FX[i] = fx.lowpass(X[i])
        FY[i] = fy.lowpass(Y[i])
        FZ[i] = fz.lowpass(Z[i])

# ---------------- FFT64 (Rpi5_FFT.py) ----------------
def fft_iterative(x):
    n = len(x)
    j = 0
    for i in range(n):                          # bit reversal
        if j > i:
            x[i], x[j] = x[j], x[i]
        bit = n >> 1
        while bit > 0 and (j & bit):
            j -= bit
            bit >>= 1
        j += bit
    length = 2
    while length <= n:                          # butterfly passes
        angle = -2.0 * math.pi / length
        wlen = complex(math.cos(angle), math.sin(angle))
        half = length // 2
        for i in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                t = w * x[i + k + half]
                u = x[i + k]
                x[i + k] = u + t
                x[i + k + half] = u - t
                w *= wlen
        length <<= 1
    return x

FFTOUT = [None] * 3

def task_fft():
    for a in range(3):
        out = []
        for s in range(0, N, SEG):
            seg = [complex(v, 0.0) for v in FILT[a][s:s + SEG]]
            out.extend(fft_iterative(seg))
        FFTOUT[a] = out

MAG = [None] * 3

def to_magnitude():                             # FFTData.csv step, not timed
    for a in range(3):
        MAG[a] = [abs(c) for c in FFTOUT[a]]

# ---------------- Feature extraction (Rpi5_FE.py) ----------------
LOG2 = getattr(math, 'log2', None) or (lambda v: math.log(v) / 0.6931471805599453)
BANDS = 3
FEAT = [0.0] * NI

def compute_features(axis_data, off):
    energy = 0.0; centroid = 0.0; max_mag = 0.0; max_idx = 0; total_mag = 0.0
    band_energy = [0.0] * BANDS
    bins_per_band = N // BANDS
    log_sum = 0.0; sum_ = 0.0; sum2 = 0.0
    for i in range(N):
        mag = axis_data[i]
        energy += mag**2
        centroid += i * mag
        if mag > max_mag:
            max_mag = mag; max_idx = i
        band_energy[min(i // bins_per_band, BANDS - 1)] += mag**2
        total_mag += mag
        if mag > 1e-12:
            log_sum += math.log(mag)
        sum_ += mag
        sum2 += mag**2
    centroid /= (total_mag + 1e-6)
    entropy = 0.0
    for i in range(N):
        p = axis_data[i] / (total_mag + 1e-6)
        if p > 1e-6:
            entropy -= p * LOG2(p)
    flatness = math.exp(log_sum / N) / ((sum_ / N) + 1e-6)
    roll_sum = 0.0; roll_bin = 0; threshold = 0.85 * energy
    for i in range(N):
        roll_sum += axis_data[i]**2
        if roll_sum >= threshold:
            roll_bin = i
            break
    mean = sum_ / N
    stddev = math.sqrt(sum2 / N - mean**2)
    skew = 0.0; kurt = 0.0
    for i in range(N):
        d = (axis_data[i] - mean) / (stddev + 1e-6)
        skew += d**3
        kurt += d**4
    FEAT[off:off + 14] = [energy, max_idx, max_mag, centroid, entropy, flatness, roll_bin,
                          band_energy[0], band_energy[1], band_energy[2],
                          mean, stddev, skew / N, kurt / N]

def task_fe():
    for a in range(3):
        compute_features(MAG[a], a * 14)

# ---------------- MLP inference (MLP.py: fc1 -> ReLU -> fc2) ----------------
def task_mlp():
    hid = [0.0] * NH
    for h in range(NH):
        z = B1[h]
        w = W1[h]
        for i in range(NI):
            z += w[i] * FEAT[i]
        hid[h] = z if z > 0 else 0.0
    best = 0; bz = -1e30
    for k in range(NO):
        z = B2[k]
        w = W2[k]
        for h in range(NH):
            z += w[h] * hid[h]
        if z > bz:
            bz = z; best = k
    return best

# ---------------- DWT: 3-level Haar ----------------
def task_dwt():
    c = 0.7071
    for a in range(3):
        for s in range(0, N, SEG):
            x = ACC[a][s:s + SEG]
            length = SEG
            while length >= SEG // 4:
                h = length // 2
                tmp = [0.0] * length
                for i in range(h):
                    tmp[i] = (x[2*i] + x[2*i+1]) * c
                    tmp[h + i] = (x[2*i] - x[2*i+1]) * c
                x[:length] = tmp
                length //= 2

# ---------------- main ----------------
try:
    ticks_us, ticks_diff = time.ticks_us, time.ticks_diff
except AttributeError:                          # lets the file also run on a PC
    ticks_us = lambda: time.perf_counter_ns() // 1000
    ticks_diff = lambda a, b: a - b

time.sleep(2)
tF = tFFT = tFE = tMLP = tDWT = 0
cls = -1
for r in range(REPS):
    gc.collect(); t0 = ticks_us(); task_filtering();   tF   += ticks_diff(ticks_us(), t0)
    gc.collect(); t0 = ticks_us(); task_fft();         tFFT += ticks_diff(ticks_us(), t0)
    to_magnitude()
    gc.collect(); t0 = ticks_us(); task_fe();          tFE  += ticks_diff(ticks_us(), t0)
    gc.collect(); t0 = ticks_us(); cls = task_mlp();   tMLP += ticks_diff(ticks_us(), t0)
    gc.collect(); t0 = ticks_us(); task_dwt();         tDWT += ticks_diff(ticks_us(), t0)
    print('run', r + 1, 'done')

print('Average latency (us) over 10 runs:')
print('Fid3_latency_filtering\tFid3_latency_FFT\tFid3_latency_FE\tFid3_latency_MLP\tFid3_latency_DWT')
print('%d\t%d\t%d\t%d\t%d' % (tF // REPS, tFFT // REPS, tFE // REPS, tMLP // REPS, tDWT // REPS))
print('MLP predicted class for window 1:', cls, ' (label = 1)')
