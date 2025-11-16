import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve

plt.style.use('seaborn-v0_8-whitegrid')

def fourier_transform(signal, t):
    N = len(signal)
    dt = t[1] - t[0]
    FT_complex = np.fft.fft(signal) * dt
    omega = np.fft.fftfreq(N, d=dt) * 2 * np.pi
    FT_shifted = np.fft.fftshift(FT_complex)
    omega_shifted = np.fft.fftshift(omega)
    return omega_shifted, FT_shifted

def rect(t, width=1):
    return np.where(np.abs(t) <= width / 2, 1.0, 0.0)


def plot_property(t_domain_func, w_domain_func, title, t_label, w_label, w_axis_lim=50, axes_t=None, axes_w=None,
                  color='blue', linestyle='-'):
    if axes_t is None or axes_w is None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes_t, axes_w = axes[0], axes[1]
        fig.suptitle(title, fontsize=16)

    axes_t.plot(t, t_domain_func.real, label=t_label, color=color, linestyle=linestyle)
    axes_t.set_title('Временная область ($t$)')
    axes_t.set_xlabel('$t$ (секунды)')
    axes_t.set_ylabel('Амплитуда')

    axes_w.plot(w, np.abs(w_domain_func), label=w_label, color=color, linestyle=linestyle)
    axes_w.set_title(r'Частотная область (Амплитудный спектр, $\omega$)')
    axes_w.set_xlabel(r'$\omega$ (рад/с)')
    axes_w.set_ylabel(r'$|F(\omega)|$')
    axes_w.set_xlim(-w_axis_lim, w_axis_lim)

    if axes_t.get_legend() is None:
        axes_t.legend()
    if axes_w.get_legend() is None:
        axes_w.legend()

    return axes_t, axes_w

Fs = 100
T_max = 5
t = np.linspace(-T_max, T_max, T_max * Fs * 2, endpoint=False)
dt = t[1] - t[0]
f_t = rect(t, width=1)
w, F_w = fourier_transform(f_t, t)
g_t = rect(t, width=2)
w, G_w = fourier_transform(g_t, t)
a, b = 2.0, 0.5
LHS_t = a * f_t + b * g_t
RHS_w = a * F_w + b * G_w
plot_property(
    t_domain_func=LHS_t,
    w_domain_func=RHS_w,
    title='1. Линейность: Спектр суммы - это сумма спектров',
    t_label=f'$2f(t) + 0.5g(t)$',
    w_label=f'$2F(\omega) + 0.5G(\omega)$'
)

t0 = 1.5
LHS_t_shift = rect(t - t0, width=1)
RHS_w_shift = F_w * np.exp(-1j * w * t0)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(f'2. Свойство Сдвига по Времени: $f(t - {t0}) \\rightleftharpoons F(\\omega)e^{{-i\\omega t_0}}$',
             fontsize=16)
axes[0, 0].plot(t, f_t, label='Исходный $f(t)$', linestyle=':', color='gray')
axes[0, 0].plot(t, LHS_t_shift, label=f'Сдвинутый $f(t - {t0})$', color='blue')
axes[0, 0].set_title('A. Временная область ($t$)')
axes[0, 0].set_xlabel('$t$')
axes[0, 0].legend()
axes[0, 0].set_xlim(-2, 4)
axes[0, 1].plot(w, np.abs(F_w), label=r'Исходный $|F(\omega)|$', linestyle=':', color='gray')
axes[0, 1].plot(w, np.abs(RHS_w_shift), label=r'Сдвинутый $|F(\omega)|$ (Не изменился)', color='red')
axes[0, 1].set_title(r'B. Амплитудный спектр $|F(\omega)|$')
axes[0, 1].set_xlabel(r'$\omega$ (рад/с)')
axes[0, 1].set_ylabel(r'$|F(\omega)|$')
axes[0, 1].set_xlim(-50, 50)
axes[0, 1].legend()
axes[1, 0].plot(w, np.angle(RHS_w_shift), color='purple', label=r'Фаза $\angle F(\omega) - \omega t_0$')
axes[1, 0].plot(w, -w * t0, label=r'Теоретический наклон $-\omega t_0$', linestyle='--', color='orange')
axes[1, 0].set_title(r'C. Фазовый спектр $\angle F(\omega)$: Линейный наклон')
axes[1, 0].set_xlabel(r'$\omega$ (рад/с)')
axes[1, 0].set_ylabel('Фаза (радианы)')
axes[1, 0].set_xlim(-50, 50)
axes[1, 0].legend()
F_w_compensated = RHS_w_shift * np.exp(1j * w * t0)
axes[1, 1].plot(w, np.angle(F_w), label=r'Исходная фаза $\angle F(\omega)$', linestyle=':', color='gray')
axes[1, 1].plot(w, np.angle(F_w_compensated), label=r'Компенсированная фаза', color='green')
axes[1, 1].set_title('D. Фазовый спектр: Компенсация сдвига')
axes[1, 1].set_xlabel(r'$\omega$ (рад/с)')
axes[1, 1].set_ylabel('Фаза (радианы)')
axes[1, 1].set_xlim(-50, 50)
axes[1, 1].legend()
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()
k_compress = 2.0
LHS_t_compressed = rect(k_compress * t, width=1)
w_compressed, FT_compressed = fourier_transform(LHS_t_compressed, t)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(r'3a. Масштабирование: Сжатие во времени (k=2) $\to$ Растяжение по частоте', fontsize=16)
axes[0].plot(t, f_t, label='$f(t)$ (Исходный)', linestyle=':', color='gray')
axes[0].plot(t, LHS_t_compressed, label=r'$f({k\_compress}t)$ (Сжат)', color='green')
axes[0].set_title('Временная область ($t$)')
axes[0].set_xlabel('$t$ (секунды)')
axes[0].set_ylabel('Амплитуда')
axes[0].legend()
axes[0].set_xlim(-2, 2)
axes[1].plot(w, np.abs(F_w), label=r'$|F(\omega)|$ (Исходный)', linestyle=':', color='gray')
axes[1].plot(w_compressed, np.abs(FT_compressed), label=r'$1/|{k\_compress}| \cdot F(\omega/{k\_compress})$ (Растянут)',
             color='green')
axes[1].set_title(r'Частотная область (Амплитудный спектр, $\omega$)')
axes[1].set_xlabel(r'$\omega$ (рад/с)')
axes[1].set_ylabel(r'$|F(\omega)|$')
axes[1].set_xlim(-50, 50)
axes[1].legend()
plt.show()
k_stretch = 0.5
LHS_t_stretched = rect(k_stretch * t, width=1)
w_stretched, FT_stretched = fourier_transform(LHS_t_stretched, t)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(r'3b. Масштабирование: Растяжение во времени (k=0.5) $\to$ Сжатие по частоте', fontsize=16)
axes[0].plot(t, f_t, label='$f(t)$ (Исходный)', linestyle=':', color='gray')
axes[0].plot(t, LHS_t_stretched, label=r'$f({k\_stretch}t)$ (Растянут)', color='purple')
axes[0].set_title('Временная область ($t$)')
axes[0].set_xlabel('$t$ (секунды)')
axes[0].set_ylabel('Амплитуда')
axes[0].legend()
axes[0].set_xlim(-2.5, 2.5)
axes[1].plot(w, np.abs(F_w), label=r'$|F(\omega)|$ (Исходный)', linestyle=':', color='gray')
axes[1].plot(w_stretched, np.abs(FT_stretched), label=r'$1/|{k\_stretch}| \cdot F(\omega/{k\_stretch})$ (Сжат)',
             color='purple')
axes[1].set_title(r'Частотная область (Амплитудный спектр, $\omega$)')
axes[1].set_xlabel(r'$\omega$ (рад/с)')
axes[1].set_ylabel(r'$|F(\omega)|$')
axes[1].set_xlim(-50, 50)
axes[1].legend()
plt.show()
g_t_conv = rect(t, width=0.5)
LHS_t_conv = convolve(f_t, g_t_conv, mode='same') * dt
w_conv, FT_conv = fourier_transform(LHS_t_conv, t)
w_g_conv, G_w_conv = fourier_transform(g_t_conv, t)
RHS_w_theory = F_w * G_w_conv

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(r'4. Свертка во времени: $(f * g)(t) \to$ Умножение спектров $F(\omega)G(\omega)$', fontsize=16)
axes[0].plot(t, LHS_t_conv, label=r'$(f * g)(t)$ (Трапеция)', color='blue')
axes[0].set_title('Временная область (Свертка)')
axes[0].set_xlabel('$t$')
axes[0].legend()
axes[1].plot(w_conv, np.abs(FT_conv), label=r'$|\mathrm{FT}\{(f * g)(t)\}|$ (Числ.)', color='red')
axes[1].plot(w, np.abs(RHS_w_theory), label=r'$|F(\omega)G(\omega)|$ (Теор.)', linestyle='--', color='orange')
axes[1].set_title(r'Частотная область (Умножение спектров)')
axes[1].set_xlabel(r'$\omega$ (рад/с)')
axes[1].set_xlim(-50, 50)
axes[1].legend()
plt.show()

w0 = 10 * np.pi
LHS_t_mult = f_t * np.cos(w0 * t)
w_mult, FT_mult = fourier_transform(LHS_t_mult, t)
RHS_w_mult = 0.5 * (np.exp(1j * w * w0 / (2 * np.pi)) * F_w) + 0.5 * (np.exp(-1j * w * w0 / (2 * np.pi)) * F_w)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(r'5. Умножение во Времени: $f(t)g(t) \to$ Свертка спектров $(F * G)(\omega)$', fontsize=16)
axes[0].plot(t, LHS_t_mult, label=r'$f(t) \cdot \cos(\omega_0 t)$ (Модуляция)', color='brown')
axes[0].set_title('Временная область (Умножение/Модуляция)')
axes[0].set_xlabel('$t$')
axes[0].legend()
axes[1].plot(w_mult, np.abs(FT_mult), label=r'$|\mathrm{FT}\{f(t)g(t)\}|$ (Числ.)', color='red')
axes[1].set_title(r'Частотная область (Результат Свертки $\mathbf{F * G}$)')
axes[1].set_xlabel(r'$\omega$ (рад/с)')
axes[1].set_ylabel(r'$|F(\omega)|$')
axes[1].set_xlim(-80, 80)
axes[1].legend()
plt.show()
w0 = 10 * np.pi
LHS_t_comp_mod = f_t * np.exp(1j * w0 * t)
w_comp_mod, FT_comp_mod = fourier_transform(LHS_t_comp_mod, t)

plot_property(
    t_domain_func=LHS_t_comp_mod,
    w_domain_func=FT_comp_mod,
    title='6. Сдвиг по Частоте (Комплексная Модуляция): $f(t) e^{i\omega_0 t} \to F(\omega - \omega_0)$',
    t_label=r'$f(t) e^{i\omega_0 t}$',
    w_label=r'$F(\omega - \omega_0)$',
    w_axis_lim=80,
    color='orange'
)
LHS_t_diff = np.diff(f_t) / dt
t_diff = t[:-1]
w_diff, FT_diff = fourier_transform(LHS_t_diff, t_diff)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('7. Дифференцирование: Резкие изменения усиливают высокие частоты', fontsize=16)
axes[0].plot(t_diff, LHS_t_diff, label=r'$\frac{df(t)}{dt}$ (Два импульса)', color='blue')
axes[0].set_title('Временная область (Производная)')
axes[0].set_xlabel('$t$')
axes[0].legend()
axes[0].set_ylim(-2, 2)
FT_theory = 1j * w * F_w
axes[1].plot(w_diff, np.abs(FT_diff), label=r'$|\mathrm{FT}\{\frac{df}{dt}\}|$ (Числ.)', color='red')
axes[1].plot(w, np.abs(FT_theory), label=r'$|i\omega F(\omega)|$ (Теор.)', linestyle='--', color='orange')
axes[1].set_title(r'Частотная область (Усиление высоких $\omega$)')
axes[1].set_xlabel(r'$\omega$ (рад/с)')
axes[1].set_xlim(-50, 50)
axes[1].legend()
plt.show()
