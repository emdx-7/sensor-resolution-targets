import numpy as np
from scipy.io import loadmat
import matplotlib.pyplot as plt

#import data
data = loadmat(r"C:\Users\LegoE\OneDrive\Documents\04-LHR_Code\tire_modeling\R9mat\B2356run4.mat")

keys = list(data.keys())

#keys for reference
"""
0   __header__
1   __version__
2   __globals__
3   AMBTMP  deg
4   ET      s
5   FX      N
6   FY      N
7   FZ      N
8   IA      deg
9   MX      Nm
10  MZ      Nm
11  N       rpm
12  NFX     (Normalized Longitudinal Force FX/FZ)
13  NFY     (Normalized Lateral Force FY/FZ)
14  P       kPa
15  RE      cm
16  RL      cm
17  RST     deg C
18  RUN     #
19  SA      deg
20  SL      (Slip Ratio based on RE)
21  SR      (Slip Ratio based on RL)
22  TSTC    deg C   (center)
23  TSTI    deg C   (inboard)
24  TSTO    deg C   (outboard)
25  V       kph
"""

#modifications
fyScale = 0.6
kpatopsi = 0.145038
kphtomps = 0.277778

#time
t = data[keys[4]]

#forces
fy = data[keys[6]] * fyScale * -1
fz = data[keys[7]] * -1

#tire state
sa = data[keys[19]]
sr = data[keys[20]]
ia = data[keys[8]]
v  = data[keys[25]] * kphtomps
p  = data[keys[14]] * kpatopsi


#debug
fig, axs = plt.subplots(5)

axs[0].plot(t, fy, 'tab:red', label='Fy (N)')
axs[0].set_title('Fy vs T')
axs[0].legend(ncol=1, loc='upper right')

axs[1].plot(t, sa, 'tab:blue', label='SA (deg)')
axs[1].set_title('SA (deg)')
axs[1].legend(ncol=1, loc='upper right')

axs[2].plot(t, ia, 'tab:blue', label='IA (deg)')
axs[2].set_title('IA (deg)')
axs[2].legend(ncol=1, loc='upper right')

axs[3].plot(t, fz, 'tab:brown', label='Fz (N)')
axs[3].set_title('Fz (N)')
axs[3].legend(ncol=1, loc='upper right')

axs[4].plot(t, p, 'tab:red', label='P (Psi)')
axs[4].plot(t, v, 'tab:brown', label='V (m/s)')
axs[4].set_title('P (psi) and V (m/s)')
axs[4].legend(ncol=2, loc='upper right')

plt.show()


# filter: SR~0, IA~0, ~10 psi
nfz = []
nfy = []

for i in range(len(t)):
    if abs(ia[i]) < 0.1 and abs(sr[i]) < 0.1 and (p[i] > 9 and p[i] < 11):
        nfz.append(fz[i])
        nfy.append(fy[i])

nfz = np.array(nfz)
nfy = np.array(nfy)

# Fy vs Fz
fig1 = plt.figure()
p1 = fig1.add_subplot()
p1.scatter(nfz, nfy, s=2, label="TTC Raw ~10psi - SR=0, IA=0")
p1.set_title("Hoosier 18.0x6.0-10 R20 7in rims")
p1.set_xlabel("Fz (N)")
p1.set_ylabel("Fy (N) @ 10psi w/ 0.6 scaling")
plt.legend()
plt.show()


# mu vs Fz
nmu = nfy / nfz

# identify nominal Fz levels from histogram peaks (ignore near-zero)
valid = nfz > 100
counts, edges = np.histogram(nfz[valid], bins=100)
centers = (edges[:-1] + edges[1:]) / 2

# find histogram peaks separated by at least 100 N
from scipy.signal import find_peaks
hist_peaks, _ = find_peaks(counts, distance=10, height=counts.max() * 0.1)
nominal_fz = centers[hist_peaks]

# for each nominal Fz, take max mu in ±50 N window
window = 50
peak_fz = []
peak_mu = []
for fz0 in nominal_fz:
    mask = (nfz >= fz0 - window) & (nfz <= fz0 + window)
    if mask.sum() > 10:
        peak_fz.append(fz0)
        peak_mu.append(nmu[mask].max())

peak_fz = np.array(peak_fz)
peak_mu = np.array(peak_mu)

# linearly extrapolate from last two data points to ~2000 N
slope = (peak_mu[-1] - peak_mu[-2]) / (peak_fz[-1] - peak_fz[-2])
extrap_fz = np.array([2000])
extrap_mu = peak_mu[-1] + slope * (extrap_fz - peak_fz[-1])

fit_fz = np.concatenate([peak_fz, extrap_fz])
fit_mu = np.concatenate([peak_mu, extrap_mu])

fit = np.poly1d(np.polyfit(fit_fz, fit_mu, 3))
fzRange = np.linspace(0, 3000)

fig2 = plt.figure()
p2 = fig2.add_subplot()
p2.scatter(nfz, nmu, s=2, label="TTC Raw ~10psi - SR=0, IA=0")
p2.scatter(peak_fz, peak_mu, s=40, color='orange', zorder=5, label="nominal Fz peaks")
p2.scatter(extrap_fz, extrap_mu, s=40, color='green', zorder=5, marker='^', label="extrapolated points")
p2.plot(fzRange, fit(fzRange), color='red', label="deg 3 fit")
p2.set_title("Hoosier 18.0x6.0-10 R20 7in rims - mu vs Fz")
p2.set_xlabel("Fz (N)")
p2.set_ylabel("Fy/Fz @ 10psi w/ 0.6 Fy scaling")
plt.legend()
plt.show()

# print fit arrays at 200 N Fz increments
fz_out = np.arange(0, 3001, 200)
mu_out = fit(fz_out)
print("fz_lat =", [int(v) for v in fz_out])
print("mu_lat =", [round(float(v), 4) for v in mu_out])
