import io
from contextlib import redirect_stdout

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import simulate

# --- реальный трек (ID 301) ---
df_real = pd.read_csv('track_301.csv')
t_all = df_real['t'].values
z_all = df_real['alt'].values
v_all = df_real['speed'].values

# Горизонтальная дальность: интегрируем горизонтальную составляющую скорости.
dt_all = df_real['t'].diff().fillna(0.0)
vz_all = (df_real['alt'].diff() / dt_all.replace(0.0, np.nan)).fillna(0.0)
v_hor_all = np.sqrt((df_real['speed'] ** 2 - vz_all ** 2).clip(lower=0.0))
x_all = (v_hor_all * dt_all).cumsum().values

# Прореживаем, чтобы cost считался быстрее.
idx = np.arange(0, len(t_all), 5)
t_real, z_real, v_real, x_real = t_all[idx], z_all[idx], v_all[idx], x_all[idx]

H0, V0 = 10170.0, 449.0
TGT_RANGE, TGT_H, TGT_VX = 151000.0, 10668.0, -355.0

iteration = [0]


def simulate_model(params):
    S_lift, M_delta, KA, Cd_scale, Thrust, Loft = params

    # Параметры передаются в run_simulation и применяются ПОСЛЕ load(),
    # иначе config.json затирает их.
    f = io.StringIO()
    with redirect_stdout(f):
        simulate.run_simulation(
            H0=H0, V0=V0, tgt_range=TGT_RANGE, tgt_H=TGT_H, tgt_vx=TGT_VX,
            t_max=150.0, dt=0.02, out_csv='sim_calib.csv',
            s_lift=S_lift, m_delta=M_delta,
            ka_scale=KA, kd_scale=KA, cd_scale=Cd_scale,
            thrust_n=Thrust, loft_factor=Loft,
            stop_on_hit=False,
        )

    df_sim = pd.read_csv('sim_calib.csv')
    t_sim = df_sim['t'].values
    z_sim = df_sim['z'].values
    v_sim = df_sim['V'].values
    x_sim = df_sim['x'].values

    z_int = np.interp(t_real, t_sim, z_sim, left=z_sim[0], right=z_sim[-1])
    v_int = np.interp(t_real, t_sim, v_sim, left=v_sim[0], right=v_sim[-1])
    x_int = np.interp(t_real, t_sim, x_sim, left=0.0, right=x_sim[-1])
    return z_int, v_int, x_int


def cost_function(params):
    iteration[0] += 1
    S_lift, M_delta, KA, Cd_scale, Thrust, Loft = params
    if not (0.1 <= S_lift <= 5.0 and 0.5 <= M_delta <= 15.0
            and 0.01 <= KA <= 0.3 and 0.3 <= Cd_scale <= 1.5
            and 15000.0 <= Thrust <= 30000.0 and 1.0 <= Loft <= 6.0):
        return 1e6
    try:
        z_m, v_m, x_m = simulate_model(params)
        # Все ошибки приводим к сопоставимым единицам:
        #   высота и дальность — км², скорость — (100 м/с)².
        err_h = np.mean((z_m - z_real) ** 2) / 1e6
        err_v = np.mean((v_m - v_real) ** 2) / 1e4
        err_x = np.mean((x_m - x_real) ** 2) / 1e6
        cost = err_h + err_v + err_x
        if iteration[0] % 5 == 0:
            print(f"  [{iteration[0]}] S_lift={S_lift:.2f}, M_d={M_delta:.2f}, "
                  f"KA={KA:.3f}, Cd={Cd_scale:.3f}, T={Thrust/1000:.1f}кН, "
                  f"loft={Loft:.2f} -> cost={cost:.3f}")
        return cost
    except Exception as exc:  # noqa: BLE001 — оптимизатор не должен падать
        print(f"  [!] ошибка на {params}: {exc}")
        return 1e6


if __name__ == '__main__':
    print("Начинаем калибровку (6 параметров)...")
    x0 = [0.5, 1.592, 0.128, 0.5, 24489.0, 4.0]
    bounds = [
        (0.1, 5.0),        # S_lift
        (0.5, 15.0),       # M_delta
        (0.01, 0.3),       # KA_scale
        (0.3, 1.5),        # Cd_scale
        (15000.0, 30000.0),  # Thrust, Н
        (1.0, 6.0),        # loft_factor
    ]
    res = minimize(cost_function, x0, method='Nelder-Mead', bounds=bounds,
                   options={'maxiter': 80, 'xatol': 1e-3, 'fatol': 1e-3})

    print("\n=== РЕЗУЛЬТАТ ===")
    print(f"S_lift   = {res.x[0]:.3f}")
    print(f"M_delta  = {res.x[1]:.3f}")
    print(f"KA_scale = {res.x[2]:.3f}")
    print(f"Cd_scale = {res.x[3]:.3f}")
    print(f"Thrust   = {res.x[4]:.0f} Н")
    print(f"Loft     = {res.x[5]:.3f}")
    print(f"Cost     = {res.fun:.4f}")

    z_m, v_m, x_m = simulate_model(res.x)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
    ax1.plot(t_real, z_real, 'r-', label='реал')
    ax1.plot(t_real, z_m, 'b--', label='модель')
    ax1.set_title('Высота'); ax1.set_xlabel('t, с'); ax1.set_ylabel('H, м')
    ax1.grid(True); ax1.legend()
    ax2.plot(t_real, v_real, 'r-', label='реал')
    ax2.plot(t_real, v_m, 'b--', label='модель')
    ax2.set_title('Скорость'); ax2.set_xlabel('t, с'); ax2.set_ylabel('V, м/с')
    ax2.grid(True); ax2.legend()
    ax3.plot(x_real / 1000, z_real / 1000, 'r-', label='реал')
    ax3.plot(x_m / 1000, z_m / 1000, 'b--', label='модель')
    ax3.set_title('Профиль'); ax3.set_xlabel('x, км'); ax3.set_ylabel('H, км')
    ax3.grid(True); ax3.legend()
    fig.tight_layout()
    fig.savefig('calibration_result.png', dpi=120)
    print("график: calibration_result.png")
