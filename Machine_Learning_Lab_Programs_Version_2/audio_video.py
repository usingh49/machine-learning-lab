import numpy as np, matplotlib.pyplot as plt
x = np.sin(2*np.pi*440*np.arange(16000)/16000)  # 1 s, 440 Hz
S, f, t, _ = plt.specgram(x, NFFT=400, Fs=16000, noverlap=240)
print("Audio:", S.shape, " strongest:", f[S[:, 0].argmax()])
video = np.zeros((20, 8, 8))            # 20 images, 8 x 8
for i in range(20): video[i, 3, min(i, 10)//3] = 1
clip = video[::5]                       # every fifth image
motion = np.abs(np.diff(clip, axis=0)).sum(axis=(1, 2))
print("Video:", clip.shape, " motion:", motion.tolist())
