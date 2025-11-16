import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import windows

f_signal = 1
T_duration = 1
f_s = 10
N = int(T_duration * f_s)
N_fft_zp = 200

n = np.arange(N)
t_n = n / f_s
x_n = np.exp(1j * 2 * np.pi * f_signal * t_n)


def plot_complex_spectrum(signal, N_fft, title, ax_amp, ax_phase, f_s, f_signal, color='b'):
    X_k = np.fft.fft(signal, n=N_fft)

    amp_shifted = np.abs(np.fft.fftshift(X_k)) / len(signal)
    phase_shifted = np.angle(np.fft.fftshift(X_k))

    f_axis = np.fft.fftfreq(N_fft, d=1 / f_s)
    f_shifted = np.fft.fftshift(f_axis)

    phase_shifted[amp_shifted < 1e-3] = 0

    ax_amp.plot(f_shifted, amp_shifted, color=color, label=title)
    ax_amp.set_xlim(-f_s / 2, f_s / 2)
    ax_amp.set_title(f'Амплитудный спектр: {f_signal} Гц | {title}|')
    ax_amp.set_xlabel('Частота (Гц)')
    ax_amp.set_ylabel('Амплитуда')
    ax_amp.grid(True)

    ax_phase.plot(f_shifted, phase_shifted, color=color, label=title)
    ax_phase.set_xlim(-f_s / 2, f_s / 2)
    ax_phase.set_title(f'Фазовый спектр: {f_signal} Гц | arg({title})')
    ax_phase.set_xlabel('Частота (Гц)')
    ax_phase.set_ylabel('Фаза (рад)')
    ax_phase.grid(True)


fig, ax = plt.subplots(3, 2, figsize=(14, 15))

plot_complex_spectrum(
    x_n, N_fft_zp,
    f'ДН до N_fft={N_fft_zp}',
    ax[0, 0], ax[0, 1], f_s, f_signal, color='b'
)

X_k_base = np.fft.fft(x_n, n=N)
f_axis_base_shifted = np.fft.fftshift(np.fft.fftfreq(N, d=1 / f_s))
X_k_base_shifted = np.fft.fftshift(X_k_base)
ax[1, 0].stem(f_axis_base_shifted, np.abs(X_k_base_shifted) / N, basefmt=" ", linefmt='r-', markerfmt='ro',
              label='Исходный (N=10)')
ax[1, 0].set_xlim(-f_s / 2, f_s / 2)
ax[1, 0].set_title(f'Амплитудный спектр: {f_signal} Гц | N_fft={N} (Дискретно)')
ax[1, 0].set_xlabel('Частота (Гц)')
ax[1, 0].set_ylabel('Амплитуда')
ax[1, 0].grid(True)
ax[1, 0].legend()

ax[1, 1].stem(f_axis_base_shifted, np.angle(X_k_base_shifted), basefmt=" ", linefmt='r-', markerfmt='ro',
              label='Исходный (N=10)')
ax[1, 1].set_xlim(-f_s / 2, f_s / 2)
ax[1, 1].set_title(f'Фазовый спектр: {f_signal} Гц | N_fft={N} (Дискретно)')
ax[1, 1].set_xlabel('Частота (Гц)')
ax[1, 1].set_ylabel('Фаза (рад)')
ax[1, 1].grid(True)
ax[1, 1].legend()

hann_window = windows.hann(N)
x_n_windowed = x_n * hann_window

plot_complex_spectrum(
    x_n_windowed, N_fft_zp,
    'Оконный сигнал (Hann), ДН до N_fft=200',
    ax[2, 0], ax[2, 1], f_s, f_signal, color='g'
)

for i in range(3):
    for j in range(2):
        ax[i, j].axvline(f_signal, color='r', linestyle='--', linewidth=0.8, label='Идеальный пик (1 Гц)')
        ax[i, j].axvline(-f_s + f_signal, color='r', linestyle='--', linewidth=0.8)

plt.tight_layout(rect=[0, 0.03, 1, 0.98])
plt.show()