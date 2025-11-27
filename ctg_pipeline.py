
import numpy as np
import scipy.signal as sg
import itertools
from scipy.signal import hilbert

#########################################
# Synthetic Data Generator
#########################################
def generate_synthetic_sEEG(n_channels=12, fs=2000, duration=10.0):
    t = np.arange(0, duration, 1/fs)
    base_freq = 40
    signals = np.zeros((n_channels, len(t)))
    for ch in range(n_channels):
        phase_noise = np.random.normal(0, 0.1, len(t))
        signals[ch] = np.sin(2*np.pi*base_freq*t + phase_noise) + 0.05*np.random.randn(len(t))
    return signals, fs

#########################################
# Preprocessing
#########################################
def notch_filter(x, fs, freq=50, Q=30):
    b, a = sg.iirnotch(freq, Q, fs)
    return sg.filtfilt(b, a, x)

def bandpass_filter(x, fs, low=30, high=80, order=4):
    b, a = sg.butter(order, [low/(fs/2), high/(fs/2)], btype='band')
    return sg.filtfilt(b, a, x)

def bipolar_reference(data):
    bipolar = data[:-1] - data[1:]
    return bipolar

#########################################
# PLV Computation + Thresholding
#########################################
def compute_plv_matrix(data, fs, win=0.1, step=0.02):
    n_channels = data.shape[0]
    t_len = data.shape[1]
    w = int(win * fs)
    s = int(step * fs)
    phases = np.angle(hilbert(data))
    intervals = {}
    for i, j in itertools.combinations(range(n_channels), 2):
        plv_series = []
        for start in range(0, t_len-w, s):
            phi = phases[i, start:start+w] - phases[j, start:start+w]
            plv_series.append(np.abs(np.mean(np.exp(1j*phi))))
        plv_series = np.array(plv_series)
        thr = np.percentile(plv_series, 99)
        active = np.where(plv_series > thr)[0]
        merged_intervals = []
        if len(active) > 0:
            grp = [active[0]]
            for k in active[1:]:
                if k == grp[-1] + 1:
                    grp.append(k)
                else:
                    merged_intervals.append((grp[0]*s, (grp[-1]+1)*s))
                    grp = [k]
            merged_intervals.append((grp[0]*s, (grp[-1]+1)*s))
        intervals[(i, j)] = merged_intervals
    return intervals

#########################################
# CTG Construction
#########################################
def build_CTG(intervals):
    CTG = {}
    for edge, ivals in intervals.items():
        CTG[edge] = [(s, e) for (s, e) in ivals]
    return CTG

#########################################
# Interval Algebra
#########################################
def interval_union(A):
    if not A:
        return []
    A = sorted(A, key=lambda x: x[0])
    merged = [A[0]]
    for curr in A[1:]:
        last = merged[-1]
        if curr[0] <= last[1]:
            merged[-1] = (last[0], max(last[1], curr[1]))
        else:
            merged.append(curr)
    return merged

def interval_compose(A, B):
    out = []
    for a in A:
        for b in B:
            if a[1] >= b[0]:
                out.append((a[0], b[1]))
    return interval_union(out)

def interval_subtract(A, B):
    out = []
    for (a1, a2) in A:
        temp = [(a1, a2)]
        for (b1, b2) in B:
            new_temp = []
            for (x1, x2) in temp:
                if b2 <= x1 or b1 >= x2:
                    new_temp.append((x1, x2))
                else:
                    if b1 > x1:
                        new_temp.append((x1, b1))
                    if b2 < x2:
                        new_temp.append((b2, x2))
            temp = new_temp
        out.extend(temp)
    return interval_union(out)

#########################################
# TBFS Reachability
#########################################
def TBFS(CTG, n_nodes, source):
    R = {i: [] for i in range(n_nodes)}
    R[source] = [(0, 0)]
    queue = [source]
    while queue:
        x = queue.pop(0)
        out_edges = [e for e in CTG if e[0] == x]
        for (u, v) in out_edges:
            C = interval_compose(R[u], CTG[(u, v)])
            new = interval_union(R[v] + C)
            if new != R[v]:
                R[v] = new
                queue.append(v)
    return R

#########################################
# Compute T_bridge
#########################################
def compute_T_bridge(CTG, n_nodes, source, target):
    R_full = TBFS(CTG, n_nodes, source)
    T_bridge = {}
    for edge in CTG:
        CTG_minus = {k: v for k, v in CTG.items() if k != edge}
        R_minus = TBFS(CTG_minus, n_nodes, source)
        diff = interval_subtract(R_full[target], R_minus[target])
        T_bridge[edge] = diff
    return T_bridge

#########################################
# Main Pipeline Execution
#########################################
if __name__ == "__main__":
    signals, fs = generate_synthetic_sEEG()
    signals = notch_filter(signals, fs)
    signals = bandpass_filter(signals, fs)
    signals = bipolar_reference(signals)
    intervals = compute_plv_matrix(signals, fs)
    CTG = build_CTG(intervals)
    n_nodes = signals.shape[0]
    source = 0
    target = n_nodes - 1
    T_bridge = compute_T_bridge(CTG, n_nodes, source, target)
    np.save("synthetic_signals.npy", signals)
    np.save("ctg_intervals.npy", intervals)
    np.save("T_bridge.npy", T_bridge)
