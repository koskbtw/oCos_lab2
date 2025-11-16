import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import stft, windows

f_s = 100
T = 3
N = int(f_s * T)
t = np.linspace(0, T, N, endpoint=False)

f1, f2, f3 = 1, 2, 3

n1 = int(f_s * 1)
n2 = int(f_s * 2)
n3 = N

y1 = np.zeros(N)
y1[:n1] = np.sin(2 * np.pi * f1 * t[:n1])
y1[n1:n2] = np.sin(2 * np.pi * f2 * t[n1:n2])
y1[n2:n3] = np.sin(2 * np.pi * f3 * t[n2:n3])

y2 = (1 / 3) * (np.sin(2 * np.pi * f1 * t) +
                np.sin(2 * np.pi * f2 * t) +
                np.sin(2 * np.pi * f3 * t))

y3 = np.sin(2 * np.pi * (t + 0.5) * t)

fig, axs = plt.subplots(3, 2, figsize=(15, 10))
fig.suptitle('Сравнение сигналов во временной и частотной областях (FFT)', fontsize=16)

signals = [y1, y2, y3]
titles = ['y1: Сегментированная частота (1, 2, 3 Гц)',
          'y2: Смесь гармоник (1, 2, 3 Гц)',
          'y3: Линейный чирп (0.5 Гц -> 6.5 Гц)']


def plot_fft_spectrum(y, ax_time, ax_freq, title):
    ax_time.plot(t, y)
    ax_time.set_title(title + ' (Временная область)')
    ax_time.set_xlabel('Время (с)')
    ax_time.grid(True)

    Y_k = np.fft.fft(y)
    f_axis = np.fft.fftfreq(N, 1 / f_s)

    half_N = N // 2
    Y_mag = 2 * np.abs(Y_k[:half_N]) / N
    f_half = f_axis[:half_N]

    ax_freq.plot(f_half, Y_mag)
    ax_freq.set_title(title + ' (Амплитудный спектр FFT)')
    ax_freq.set_xlabel('Частота (Гц)')
    ax_freq.set_ylabel('Амплитуда')
    ax_freq.set_xlim(0, 10)
    ax_freq.grid(True)


for i, (sig, title) in enumerate(zip(signals, titles)):
    plot_fft_spectrum(sig, axs[i, 0], axs[i, 1], title)

plt.tight_layout(rect=[0, 0.03, 1, 0.97])
plt.show()

window_lengths_percent = [1, 10, 30]
window_sizes = [int(N * p / 100) for p in window_lengths_percent]

max_freq_y3 = 7.0
max_freq_display = max(max_freq_y3, f3 + 1)

fig_stft, axs_stft = plt.subplots(3, 3, figsize=(18, 15))
fig_stft.suptitle('Спектрограммы сигналов (Hamming Window)', fontsize=18)


def plot_spectrogram(y, f_s, nperseg, ax, title):
    f, t_stft, Zxx = stft(y, fs=f_s, window=windows.hamming(nperseg), nperseg=nperseg, noverlap=nperseg // 2)
    Z_mag = np.abs(Zxx)

    Z_db = 20 * np.log10(Z_mag / Z_mag.max())

    im = ax.pcolormesh(t_stft, f, Z_db, shading='gouraud', vmin=-60, vmax=0)
    ax.set_title(title)
    ax.set_xlabel('Время (с)')
    ax.set_ylabel('Частота (Гц)')
    ax.set_ylim(0, max_freq_display)

    cbar = fig_stft.colorbar(im, ax=ax)
    cbar.set_label('Мощность (дБ)')


for i, sig in enumerate(signals):
    for j, size in enumerate(window_sizes):
        title = f'{titles[i]} | Окно: {window_lengths_percent[j]}% (N={size})'
        plot_spectrogram(sig, f_s, size, axs_stft[i, j], title)

plt.tight_layout(rect=[0, 0.03, 1, 0.97])
plt.show()