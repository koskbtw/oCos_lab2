import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.signal import find_peaks
import csv
import warnings

warnings.filterwarnings('ignore', category=RuntimeWarning)

FS = 25000
N_FFT = 25000

EXPERIMENTAL_DATA = {
    100: {'file_path': '100Hz(2exp).csv', 'amp_theory': 1.0},
    2500: {'file_path': '2500Hz(2exp).csv', 'amp_theory': 1.0},
    5000: {'file_path': '5000Hz(2exp).csv', 'amp_theory': 1.0},
    10000: {'file_path': '10000Hz(2exp).csv', 'amp_theory': 1.0},
}

FREQUENCIES = list(EXPERIMENTAL_DATA.keys())


def load_data_file(file_path):
    data = []

    try:
        try:
            f = open(file_path, 'r', newline='', encoding='utf-8')
        except UnicodeDecodeError:
            f = open(file_path, 'r', newline='', encoding='windows-1251')

        with f:
            reader = csv.reader(f)

            for row in reader:
                if row:
                    try:
                        data.append(float(row[0].replace(',', '.')))
                    except ValueError:
                        continue

        data_array = np.array(data)

        if data_array.size < 100:
            raise ValueError("Файл содержит слишком мало числовых данных.")

        print(f"Успешно прочитан файл {file_path}. Найдено {data_array.size} отсчетов.")
        return data_array

    except FileNotFoundError:
        N = N_FFT
        t = np.arange(N) / FS
        try:
            f_sig = int(file_path.split('Hz')[0].split('(')[-1].replace(r')', ''))
        except:
            f_sig = 100

        if f_sig == 10000:
            amp = 0.65
        elif f_sig == 5000:
            amp = 0.94
        else:
            amp = 1.0

        print(f"!!! ПРЕДУПРЕЖДЕНИЕ: Файл не найден по пути {file_path}. Используется синусоидальная заглушка !!!")
        return amp * np.sin(2 * np.pi * f_sig * t) + 0.01 * np.random.randn(N)
    except Exception as e:
        print(f"!!! ОШИБКА: Сбой чтения файла {file_path}: {e}. Пропуск анализа.")
        return None


results = {}

for f_sig, params in EXPERIMENTAL_DATA.items():

    x_n = load_data_file(params['file_path'])

    if x_n is None:
        print(f"!!! ПРОПУСК: Сигнал {f_sig} Гц не был успешно загружен.")
        continue

    N_SAMPLES = x_n.size

    x_n = x_n - np.mean(x_n)

    X_k = np.fft.fft(x_n, n=N_FFT)
    X_k_abs = np.abs(X_k)
    X_k_phase = np.angle(X_k)

    peak_search_area = X_k_abs[1:N_FFT // 2]

    peaks, _ = find_peaks(peak_search_area, height=np.max(peak_search_area) * 0.5)

    if peaks.size > 0:
        idx_max = peaks[np.argmax(peak_search_area[peaks])] + 1

        f_est = idx_max * FS / N_FFT
        amp_est = X_k_abs[idx_max] * 2 / N_SAMPLES
        phase_est = X_k_phase[idx_max]

    else:
        idx_max = int(f_sig * N_FFT / FS)
        amp_est_raw = X_k_abs[idx_max] * 2 / N_SAMPLES
        amp_est = max(amp_est_raw, 1e-4)
        f_est, phase_est = f_sig, X_k_phase[idx_max]

    results[f_sig] = {
        'X_k_abs': X_k_abs,
        'X_k_phase': X_k_phase,
        'f_est': f_est,
        'amp_est': amp_est,
        'phase_est': phase_est,
        'amp_theory': params['amp_theory'],
        'idx_max': idx_max
    }

if not results:
    print("Невозможно построить графики: ни один сигнал не был успешно загружен или проанализирован.")
else:
    FREQUENCIES_SUCCESS = sorted(results.keys())
    N_PLOTS = len(FREQUENCIES_SUCCESS)

    fig, axs = plt.subplots(N_PLOTS, 3, figsize=(24, 4 * N_PLOTS), squeeze=False)

    fig.suptitle('Анализ спектров экспериментальных сигналов (Линейный, дБ, Фаза)', fontsize=16)
    f_axis = np.fft.fftfreq(N_FFT, d=1 / FS)
    f_axis_half = f_axis[:N_FFT // 2]

    i = 0
    for f_sig in FREQUENCIES_SUCCESS:
        data = results[f_sig]

        amp_data_raw = data['X_k_abs'][:N_FFT // 2] * 2 / N_SAMPLES
        amp_data = np.where(amp_data_raw > 1e-9, amp_data_raw, 1e-9)

        axs[i, 0].plot(f_axis_half, amp_data)

        axs[i, 0].axvline(data['f_est'], color='red', linestyle='--', linewidth=1, zorder=10)
        axs[i, 0].plot([], [], color='red', linestyle='--', linewidth=1,
                       label=f'Оценена: {data["f_est"]:.2f} Гц\nАмпл: {data["amp_est"]:.3f} В')

        if f_sig in [100, 5000, 10000]:
            upper_limit = 0.1
        else:
            upper_limit = data['amp_est'] * 1.2

        axs[i, 0].set_ylim(0, upper_limit)

        axs[i, 0].set_title(f'Линейный спектр. Частота: {f_sig} Гц')
        axs[i, 0].set_xlabel('Частота (Гц)')
        axs[i, 0].set_ylabel('Амплитуда (В)')
        axs[i, 0].set_xlim(0, max(FREQUENCIES_SUCCESS) + 5000)
        axs[i, 0].grid(True)
        axs[i, 0].legend()

        amp_db = 20 * np.log10(amp_data)

        axs[i, 1].plot(f_axis_half, amp_db)

        axs[i, 1].axvline(data['f_est'], color='red', linestyle='--', linewidth=1, zorder=10)
        axs[i, 1].plot([], [], color='red', linestyle='--', linewidth=1,
                       label=f'Ампл: {20 * np.log10(data["amp_est"]):.2f} дБ')

        axs[i, 1].set_title(f'Спектр (дБ). Частота: {f_sig} Гц')
        axs[i, 1].set_xlabel('Частота (Гц)')
        axs[i, 1].set_ylabel('Амплитуда (дБ)')

        axs[i, 1].set_ylim(-60, 5)
        axs[i, 1].set_xlim(0, max(FREQUENCIES_SUCCESS) + 5000)

        axs[i, 1].grid(True)
        axs[i, 1].legend()

        if data['idx_max'] > 0:
            f_zoom_center = data['f_est']
            axs[i, 2].set_xlim(f_zoom_center - 100, f_zoom_center + 100)

        axs[i, 2].plot(f_axis_half, data['X_k_phase'][:N_FFT // 2])

        axs[i, 2].axvline(data['f_est'], color='red', linestyle='--', linewidth=1, zorder=10)
        axs[i, 2].plot([], [], color='red', linestyle='--', linewidth=1,
                       label=f'Фаза: {data["phase_est"]:.3f} рад')

        axs[i, 2].set_title(f'Фазовый спектр. Фаза: {data["phase_est"]:.3f} рад')
        axs[i, 2].set_xlabel('Частота (Гц)')
        axs[i, 2].set_ylabel('Фаза (радианы)')
        axs[i, 2].grid(True)
        axs[i, 2].legend()

        i += 1

    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    plt.show()

print("\n## Сводная таблица результатов анализа")
print("-" * 105)
print(
    f"{'Теор. Частота (Гц)':<16} | {'Оцен. Частота (Гц)':<16} | {'Теор. Амплитуда (В)':<16} | {'Оцен. Амплитуда (В)':<16} | {'Амплитуда (дБ)':<15} | {'Фаза (рад)':<12}")
print("-" * 105)

for f_sig in sorted(EXPERIMENTAL_DATA.keys()):
    if f_sig not in results:
        print(
            f"{f_sig:<16} | {'---':<16} | {EXPERIMENTAL_DATA[f_sig]['amp_theory']:<16.2f} | {'---':<16} | {'---':<15} | {'---':<12}")
        continue

    data = results[f_sig]
    amp_db = 20 * np.log10(data['amp_est'])

    print(
        f"{f_sig:<16} | {data['f_est']:<16.2f} | {data['amp_theory']:<16.2f} | {data['amp_est']:<16.3f} | {amp_db:<15.2f} | {data['phase_est']:<12.3f}"
    )
print("-" * 105)