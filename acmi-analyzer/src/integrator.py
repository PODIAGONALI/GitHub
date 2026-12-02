"""RK4 интегратор для 6-DOF."""
import dynamics


def rk4_step(t, state, control, dt):
    """Один шаг RK4.

    state: список из 13 переменных
    control: (δp, δq, δr)
    dt: шаг, с
    """
    k1 = dynamics.derivative(t, state, control)
    s2 = [s + 0.5*dt*k for s, k in zip(state, k1)]
    k2 = dynamics.derivative(t + 0.5*dt, s2, control)
    s3 = [s + 0.5*dt*k for s, k in zip(state, k2)]
    k3 = dynamics.derivative(t + 0.5*dt, s3, control)
    s4 = [s + dt*k for s, k in zip(state, k3)]
    k4 = dynamics.derivative(t + dt, s4, control)

    new_state = [
        s + (dt/6.0) * (k1i + 2*k2i + 2*k3i + k4i)
        for s, k1i, k2i, k3i, k4i in zip(state, k1, k2, k3, k4)
    ]
    return new_state


if __name__ == '__main__':
    import math
    # Тест: разгон без управления, 1 с
    state0 = [0, 0, 10000, 400, 0, 0, 0, 0, 0, 0, 0, 0, 161.48]
    dt = 0.01
    t = 0.0
    s = list(state0)
    while t < 1.0:
        s = rk4_step(t, s, (0, 0, 0), dt)
        t += dt

    print("=== Тест integrator.py ===")
    print(f"После 1 с разгона:")
    print(f"  V = {dynamics.get_speed(s):.1f} м/с  (ожидается ~500+)")
    print(f"  H = {s[2]:.0f} м")
    print(f"  m = {s[12]:.2f} кг  (ожидается ~153.6)")