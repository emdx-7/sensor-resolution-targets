import numpy as np
from scipy.io import loadmat
from scipy import integrate
import matplotlib.pyplot as plt
import math

from scipy.interpolate import make_smoothing_spline
from scipy.interpolate import CubicSpline

#import data
data = loadmat(r"C:\Users\LegoE\OneDrive\Documents\04-LHR_Code\tire_modeling\R9mat\B2356run72.mat") 

keys = list(data.keys())

#keys for reference
""" 
0   __header__ 
1   __version__
2   __globals__
3   AMBTMP  deg 
4   ET      s
[ ] FX      N
6   FY      N
7   FZ      N
8   IA      deg
9   MX      Nm  
10  MZ      Nm
11  N       rpm
12  NFX     (Normalized Longitudinal Force FX/FZ)
13  NFY     (Normalized Lateral Force FY/FZ)
14  P       kPa
15  RE      cm      (effective radius)
16  RL      cm      (loaded radius)
17  RST     deg C (Road surface temp.)
18  RUN     #
19  SA      deg
20  SL      (Slip Ratio based on RE (such that SL=0 gives FX=0). This is “traditional” or “textbook” slip ratio.)
21  SR      (Slip Ratio based on RL (used for Calspan machine control, SR=0 does not give FX=0). Hint: use SL instead of SR.)
22  TSTC    deg C   (center)
23  TSTI    deg C   (inboard)
24  TSTO    deg C   (outboard)
25  V       kph
26  channel
27  source
28  testid
29  tireid
"""

#modifications
fxScale = 0.6
fyScale = 0.6
mzScale = 0.6
kpatopsi = 0.145038
kphtomps = 0.277778

#time
t = data[keys[4]]

#forces 
fx = data[keys[5]]*fxScale
fy = data[keys[6]]*fyScale*-1
fz = data[keys[7]]*-1
mx = data[keys[9]]
mz = data[keys[10]]*mzScale

#tire state
sa = data[keys[19]]
sr = data[keys[20]]
ia = data[keys[8]]
v = data[keys[25]]*kphtomps
rpm = data[keys[11]]
p = data[keys[14]]*kpatopsi

#temp
rst = data[keys[17]]
ti = data[keys[22]]
tc = data[keys[23]]
to = data[keys[24]]
amb = data[keys[3]]




#debug
fig, axs = plt.subplots(5)

axs[0].plot(t, fx, 'tab:red', label='Fx (N)')
axs[0].set_title('Fx vs T')
axs[0].legend(ncol=1, loc='upper right')

axs[1].plot(t, sr, 'tab:blue', label='SR (%)')
axs[1].set_title('SR (%)')
axs[1].legend(ncol=1, loc='upper right')

axs[2].plot(t, ia, 'tab:blue', label='IA (deg)')
axs[2].set_title('IA (deg)')
axs[2].legend(ncol=1, loc='upper right')

axs[3].plot(t, fz, 'tab:brown', label='Fz (N)')
axs[3].set_title('Fz (N)')
axs[3].legend(ncol=1, loc='upper right')

axs[4].plot(t, p, 'tab:red', label='P (Psi)')
axs[4].plot(t, v, 'tab:brown', label='V (m/s)')
axs[4].set_title('ground, x1, and x2 (mm)')
axs[4].legend(ncol=2, loc='upper right')

plt.show()


nsr = []
nfz = []
nfx = []

for i in range(len(t)):
    if abs(fz[i]) > 1050 and abs(ia[i]) < 0.1 and abs(sa[i]) < 0.1 and (p[i] > 11 and p[i] < 13):
        nsr.append(sr[i])
        nfz.append(fz[i])
        nfx.append(fx[i])
        
        
fig = plt.figure()
#p = fig.add_subplot(projection='3d')
p1 = fig.add_subplot()

fxmu = np.zeros(len(nfx))

for i in range(len(nfx)):
    fxmu[i] = abs(nfx[i]/nfz[i])

p1.scatter(nsr,fxmu)
#p.scatter(nsa,nfz,nmz)
p1.set_xlabel("SR (%)")
p1.set_ylabel(" Fx/Fz @ 12psi w/ 0.6 Fx Scaling  ")

p1.set_title("Hoosier 18.0x6.0-10 R20 7in rims - Fz = 1100N sweep")

plt.show()


#
n2sr = []
n2fz = []
n2fx = []

for i in range(len(t)):
    if abs(ia[i]) < 0.1 and abs(sa[i]) < 0.1 and (p[i] > 11 and p[i] < 13):
        n2sr.append(sr[i])
        n2fz.append(fz[i])
        n2fx.append(fx[i])


fzs1 = [0, 200, 665, 900, 1120]
fzs2 = [0, 200, 640, 860, 1070]
fxsAccel = [0, 281, 950, 1260, 1560]
fxsBrake = [0, -288, -989, -1330,-1650]

fxAccelFitLinear = np.poly1d(np.polyfit(fzs1,fxsAccel,1))
fxBrakeFitLinear = np.poly1d(np.polyfit(fzs2,fxsBrake,1))
fxAccelFit = np.poly1d(np.polyfit(fzs1,fxsAccel,2))
fxBrakeFit = np.poly1d(np.polyfit(fzs2,fxsBrake,2))
fzRange = np.linspace(0,2500)

fig2 = plt.figure()
p2 = fig2.add_subplot()
p2.scatter(n2fz,n2fx,label="TTC Raw 12psi - SA=0, IA=0")
p2.scatter(fzs1,fxsAccel,label="accel data points")
p2.scatter(fzs2,fxsBrake,label="brake data points")
p2.plot(fzRange,fxAccelFit(fzRange),label="deg 2 Polynomial Accel Fit")
p2.plot(fzRange,fxBrakeFit(fzRange),label="deg 2 polynomial Brake Fit")
p2.plot(fzRange,fxAccelFitLinear(fzRange)*1.03,label="Linear Accel Fit")
p2.plot(fzRange,fxBrakeFitLinear(fzRange)*1.05,label="Linear Brake Fit")


p2.set_title("Hoosier 18.0x6.0-10 R20 7in rims")

p2.set_ylabel("Fx (Nm) @8psi w/ 0.6 scaling")
p2.set_xlabel("Fz (N)")
plt.legend()
plt.show()


n2mu = np.array(n2fx) / np.array(n2fz)

fig3 = plt.figure()
p3 = fig3.add_subplot()
p3.scatter(n2fz, n2mu, s=2, label="TTC Raw 12psi - SA=0, IA=0")
p3.set_title("Hoosier 18.0x6.0-10 R20 7in rims - mu vs Fz")
p3.set_xlabel("Fz (N)")
p3.set_ylabel("Fx/Fz @ 12psi w/ 0.6 Fx scaling")
plt.legend()
plt.show()
