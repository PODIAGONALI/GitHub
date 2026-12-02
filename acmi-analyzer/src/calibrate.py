import math, sys, io
from contextlib import redirect_stdout
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import dynamics, autopilot, integrator, simulate

df_real = pd.read_csv('track_301.csv')
t_real = df_real['t'].values
z_real = df_real['alt'].values
v_real = df_real['speed'].values

idx = np.arange(0, len(t_real), 5)
t_real, z_real, v_real = t_real[idx], z_real[idx], v_real[idx]

H0, V0 = 10170.0, 449.0
TGT_RANGE, TGT_H, TGT_VX = 151000.0, 10668.0, -355.0

iteration = [0]

def simulate_model(params):
    S_lift, M_delta, KA, Cd_scale, Thrust = params

    # Параметры передаются в run_simulation и применяются ПОСЛЕ load(),
    # иначе config.json затирает их (старый баг оптимизатора).
    f = io.StringIO()
    with redirect_stdout(f):
        simulate.run_simulation(H0=H0, V0=V0, tgt_range=TGT_RANGE, tgt_H=TGT_H, tgt_vx=TGT_VX,
                                t_max=150.0, dt=0.02, out_csv='sim_calib.csv',
                                s_lift=S_lift, m_delta=M_delta,
                                ka_scale=KA, kd_scale=KA, cd_scale=Cd_scale,
                                thrust_n=Thrust)

    df_sim = pd.read_csv('sim_calib.csv')
    t_sim, z_sim, v_sim = df_sim['t'].values, df_sim['z'].values, df_sim['V'].values
    z_int = np.interp(t_real, t_sim, z_sim, left=z_sim[0], right=z_sim[-1])
    v_int = np.interp(t_real, t_sim, v_sim, left=v_sim[0], right=v_sim[-1])
    return z_int, v_int

def cost_function(params):
    iteration[0] += 1
    S_lift, M_delta, KA, Cd_scale, Thrust = params
    if not (0.1 <= S_lift <= 10 and 0.1 <= M_delta <= 20 and 0.001 <= KA <= 0.5
            and 0.5 <= Cd_scale <= 2.0 and 10000 <= Thrust <= 40000):
        return 1e6
    try:
        z_m, v_m = simulate_model(params)
        # Увеличиваем вес высоты, так как она важнее для лофта
        err_h = np.mean((z_m - z_real)**2) / 1e6
        err_v = np.mean((v_m - v_real)**2) / 1e4
        cost = err_h * 2.0 + err_v  # Высота теперь важнее в 2 раза
        if iteration[0] % 5 == 0:
            print(f"  [{iteration[0]}] S_lift={S_lift:.2f}, KA={KA:.3f}, Cd={Cd_scale:.2f}, "
                  f"T={Thrust/1000:.1f}кН -> cost={cost:.3f}")
        return cost
    except:
        return 1e6

if __name__ == '__main__':
    print("Начинаем калибровку (5 параметров)...")
    x0 = [0.699, 1.621, 0.116, 1.186, 22450.0]
    bounds = [(0.5, 8.0), (0.5, 15.0), (0.01, 0.3), (0.5, 1.5), (10000.0, 40000.0)]
    res = minimize(cost_function, x0, method='Nelder-Mead', bounds=bounds, options={'maxiter': 80})

    print("\n=== РЕЗУЛЬТАТ ===")
    print(f"S_lift   = {res.x[0]:.3f}")
    print(f"M_delta  = {res.x[1]:.3f}")
    print(f"KA_scale = {res.x[2]:.3f}")
    print(f"Cd_scale = {res.x[3]:.3f}")
    print(f"Thrust   = {res.x[4]:.0f} Н")
    print(f"Cost = {res.fun:.4f}")

    z_m, v_m = simulate_model(res.x)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(t_real, z_real, 'r-', label='Реальная'); ax1.plot(t_real, z_m, 'b--', label='Модель')
    ax1.set_title('Высота'); ax1.legend(); ax1.grid(True)
    ax2.plot(t_real, v_real, 'r-', label='Реальная'); ax2.plot(t_real, v_m, 'b--', label='Модель')
    ax2.set_title('Скорость'); ax2.legend(); ax2.grid(True)
    plt.tight_layout(); plt.savefig('calibration_result.png', dpi=120); plt.show()