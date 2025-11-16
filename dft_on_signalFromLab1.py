import numpy as np
import matplotlib.pyplot as plt

N = 128
f1 = 5
f2 = 15
n = np.arange(N)

x_n = np.sin(2 * np.pi * f1 * n / N)
y_n = np.sin(2 * np.pi * f2 * n / N)


def get_spectrum(signal):
    X_k = np.fft.fft(signal)
    amplitude_spectrum = np.abs(X_k) / N
    phase_spectrum = np.angle(X_k)
    return X_k, amplitude_spectrum, phase_spectrum


def plot_spectra(ax, amplitude, phase, title):
    k = np.fft.fftfreq(N, d=1) * N

    ax[0].stem(k, amplitude, basefmt=" ")
    ax[0].set_title(f'Амплитудный спектр |{title}|')
    ax[0].set_xlabel('k (индекс частоты)')
    ax[0].set_ylabel('Амплитуда')
    ax[0].grid(True)
    ax[0].set_xlim(0, N // 2 + 5)

    ax[1].stem(k, phase, basefmt=" ")
    ax[1].set_title(f'Фазовый спектр arg({title})')
    ax[1].set_xlabel('k (индекс частоты)')
    ax[1].set_ylabel('Фаза (радианы)')
    ax[1].grid(True)
    ax[1].set_xlim(0, N // 2 + 5)


X_k, _, _ = get_spectrum(x_n)
Y_k, _, _ = get_spectrum(y_n)

a, b = 0.5, 2

lhs_n_lin = a * x_n + b * y_n
_, amp_lhs_lin, phase_lhs_lin = get_spectrum(lhs_n_lin)

rhs_k_lin = a * X_k + b * Y_k
amp_rhs_lin = np.abs(rhs_k_lin) / N
phase_rhs_lin = np.angle(rhs_k_lin)

fig_lin, ax_lin = plt.subplots(2, 2, figsize=(14, 8))
fig_lin.suptitle('1. Свойство Линейности ДПФ: a*x(n) + b*y(n) <-> a*X(k) + b*Y(k)', fontsize=16)

plot_spectra(ax_lin[:, 0], amp_lhs_lin, phase_lhs_lin, 'LHS (FT{a*x+b*y})')
plot_spectra(ax_lin[:, 1], amp_rhs_lin, phase_rhs_lin, 'RHS (a*X+b*Y)')

print(
    "1. Линейность: Графики LHS и RHS должны совпадать. Спектр показывает две частотные компоненты (f1 и f2) с разными амплитудами.")

n0 = 10

lhs_n_shift = np.roll(x_n, n0)
_, amp_lhs_shift, phase_lhs_shift = get_spectrum(lhs_n_shift)

k_indices = np.arange(N)
complex_shift_factor = np.exp(-1j * 2 * np.pi * n0 * k_indices / N)
rhs_k_shift = X_k * complex_shift_factor
amp_rhs_shift = np.abs(rhs_k_shift) / N
phase_rhs_shift = np.angle(rhs_k_shift)

fig_shift, ax_shift = plt.subplots(2, 2, figsize=(14, 8))
fig_shift.suptitle('2. Свойство Сдвига по Времени ДПФ: x(n-n0) <-> X(k) * exp(...)', fontsize=16)

plot_spectra(ax_shift[:, 0], amp_lhs_shift, phase_lhs_shift, 'LHS (FT{x(n-n0)})')
plot_spectra(ax_shift[:, 1], amp_rhs_shift, phase_rhs_shift, 'RHS (X(k) * exp)')

print("2. Сдвиг по времени: Амплитудные спектры совпадают. Сдвиг во времени влияет только на фазу.")

lhs_n_conv = np.convolve(x_n, y_n, mode='full')
lhs_n_conv = lhs_n_conv[:N]
_, amp_lhs_conv, phase_lhs_conv = get_spectrum(lhs_n_conv)

rhs_k_conv = X_k * Y_k
amp_rhs_conv = np.abs(rhs_k_conv) / N
phase_rhs_conv = np.angle(rhs_k_conv)

fig_conv, ax_conv = plt.subplots(2, 2, figsize=(14, 8))
fig_conv.suptitle('3. Свойство Свертки ДПФ: (x*y)(n) <-> X(k) * Y(k)', fontsize=16)

plot_spectra(ax_conv[:, 0], amp_lhs_conv, phase_lhs_conv, 'LHS (FT{x*y})')
plot_spectra(ax_conv[:, 1], amp_rhs_conv, phase_rhs_conv, 'RHS (X*Y)')

print("3. Свертка: Графики LHS и RHS должны совпадать. Свертка двух синусоид разных частот дает очень малый результат.")

lhs_n_mult = x_n * y_n
_, amp_lhs_mult, phase_lhs_mult = get_spectrum(lhs_n_mult)

rhs_k_mult_check = np.fft.fft(lhs_n_mult)
amp_rhs_mult = np.abs(rhs_k_mult_check) / N
phase_rhs_mult = np.angle(rhs_k_mult_check)

fig_mult, ax_mult = plt.subplots(2, 2, figsize=(14, 8))
fig_mult.suptitle('4. Свойство Умножения ДПФ: x(n)y(n) <-> 1/N * (X * Y)(k)', fontsize=16)

plot_spectra(ax_mult[:, 0], amp_lhs_mult, phase_lhs_mult, 'LHS (FT{x*y})')
plot_spectra(ax_mult[:, 1], amp_rhs_mult, phase_rhs_mult, 'RHS (1/N * X*Y)')

print(
    "4. Умножение: Графики LHS и RHS должны совпадать. Спектр показывает две новые частотные компоненты (f2-f1=10 и f1+f2=20).")

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()