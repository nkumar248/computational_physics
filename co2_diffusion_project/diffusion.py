import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded


# --- Tridiagonal solver ---
def solve_tridiag(lower, main, upper, rhs):
    ab = np.zeros((3, len(main)))
    ab[0, 1:] = upper
    ab[1, :]  = main
    ab[2, :-1] = lower
    return solve_banded((1, 1), ab, rhs)

# --- Tridiagonal matrix-vector multiply ---
def tridiag_mv(lower, main, upper, x):
    y = main * x
    y[1:]  += lower * x[:-1]
    y[:-1] += upper * x[1:]
    return y

def build_variable_K_matrices(z, K_func, dz, dt, method="FTCS"):
    """
    Build matrices for variable K(z).
    K_func: function that takes z array and returns K values
    """
    N = len(z) - 1
    K_vals = K_func(z)
    
    # K'(z) via central differences
    dKdz = np.zeros(N + 1)
    dKdz[1:-1] = (K_vals[2:] - K_vals[:-2]) / (2 * dz)
    dKdz[0] = (K_vals[1] - K_vals[0]) / dz
    dKdz[-1] = (K_vals[-1] - K_vals[-2]) / dz
    
    # Coefficients at each point:
    # C_n^{i+1} = a_n * C_{n-1} + b_n * C_n + c_n * C_{n+1}
    a = dt * (K_vals / dz**2 - dKdz / (2 * dz))   # left neighbor
    b = 1 - 2 * dt * K_vals / dz**2                 # center
    c = dt * (K_vals / dz**2 + dKdz / (2 * dz))   # right neighbor
    
    if method == "FTCS":
        main  = b.copy()
        upper = c[:-1].copy()
        lower = a[1:].copy()
        
        # No-flux BCs: C_{-1} = C_1 and C_{N+1} = C_{N-1}
        main[0]   = b[0]
        upper[0]  = c[0] + a[0]
        main[-1]  = b[-1]
        lower[-1] = a[-1] + c[-1]
        
        return lower, main, upper
    
    elif method == "CN":
        a_cn = 0.5 * dt * (K_vals / dz**2 - dKdz / (2 * dz))
        b_cn = -dt * K_vals / dz**2 
        c_cn = 0.5 * dt * (K_vals / dz**2 + dKdz / (2 * dz))
        
        # Left matrix L: (1 - b_cn) on diagonal, -a_cn and -c_cn off-diagonal
        L_main  = 1 - b_cn
        L_upper = -c_cn[:-1]
        L_lower = -a_cn[1:]
        
        # No-flux BCs
        L_upper[0]  = -(c_cn[0] + a_cn[0])
        L_lower[-1] = -(a_cn[-1] + c_cn[-1])
        
        # Right matrix R: (1 + b_cn) on diagonal, +a_cn and +c_cn off-diagonal
        R_main  = 1 + b_cn
        R_upper = c_cn[:-1]
        R_lower = a_cn[1:]
        
        # No-flux BCs
        R_upper[0]  = c_cn[0] + a_cn[0]
        R_lower[-1] = a_cn[-1] + c_cn[-1]
        
        return (L_lower, L_main, L_upper), (R_lower, R_main, R_upper)

def build_matrices_robin(z, K_val, dz, dt, kw, method="CN"):
    """
    Build matrices with:
    - Robin BC at z=0 (mass transfer)
    - No-flux BC at z=L
    Constant K version. Returns matrices + Gamma for S vector.
    """
    N = len(z) - 1
    Gamma = dz * kw / K_val  # shorthand

    if method == "FTCS":
        alpha = K_val * dt / dz**2

        main  = np.full(N + 1, 1 - 2*alpha)
        upper = np.full(N, alpha)
        lower = np.full(N, alpha)

        # Robin BC at z=0
        main[0]  = 1 - 2*alpha - 2*alpha*Gamma
        upper[0] = 2*alpha

        # No-flux at z=L
        lower[-1] = 2*alpha

        return lower, main, upper, Gamma

    elif method == "CN":
        alpha = 0.5 * K_val * dt / dz**2

        # Left matrix
        L_main  = np.full(N + 1, 1 + 2*alpha)
        L_upper = np.full(N, -alpha)
        L_lower = np.full(N, -alpha)
        L_main[0]  = 1 + 2*alpha + 2*alpha*Gamma
        L_upper[0] = -2*alpha
        L_lower[-1] = -2*alpha

        # Right matrix
        R_main  = np.full(N + 1, 1 - 2*alpha)
        R_upper = np.full(N, alpha)
        R_lower = np.full(N, alpha)
        R_main[0]  = 1 - 2*alpha - 2*alpha*Gamma
        R_upper[0] = 2*alpha
        R_lower[-1] = 2*alpha

        return (L_lower, L_main, L_upper), (R_lower, R_main, R_upper), Gamma
    
def build_matrices_robin_variable_K(z, K_func, dz, dt, kw, method="CN"):
    N = len(z) - 1
    K_vals = K_func(z)
    
    dKdz = np.zeros(N + 1)
    dKdz[1:-1] = (K_vals[2:] - K_vals[:-2]) / (2 * dz)
    dKdz[0] = (K_vals[1] - K_vals[0]) / dz
    dKdz[-1] = (K_vals[-1] - K_vals[-2]) / dz
    
    Gamma = dz * kw / K_vals[0]
    
    if method == "FTCS":
        a = dt * (K_vals / dz**2 - dKdz / (2 * dz))
        b = 1 - 2 * dt * K_vals / dz**2
        c = dt * (K_vals / dz**2 + dKdz / (2 * dz))
        
        main  = b.copy()
        upper = c[:-1].copy()
        lower = a[1:].copy()
        
        # Robin BC at z=0: C_{-1} = C_1 - 2*Gamma*(C_0 - Ceq)
        main[0]  = b[0] - 2*a[0]*Gamma
        upper[0] = c[0] + a[0]
        
        # No-flux at z=L
        lower[-1] = a[-1] + c[-1]
        
        return lower, main, upper, Gamma, a[0]
    
    elif method == "CN":
        a = 0.5 * dt * (K_vals / dz**2 - dKdz / (2 * dz))
        d = -dt * K_vals / dz**2
        c = 0.5 * dt * (K_vals / dz**2 + dKdz / (2 * dz))
        
        # Left matrix
        L_main  = 1 - d
        L_upper = -c[:-1]
        L_lower = -a[1:]
        L_main[0]  = 1 - d[0] + 2*a[0]*Gamma
        L_upper[0] = -(c[0] + a[0])
        L_lower[-1] = -(a[-1] + c[-1])
        
        # Right matrix
        R_main  = 1 + d
        R_upper = c[:-1]
        R_lower = a[1:]
        R_main[0]  = 1 + d[0] - 2*a[0]*Gamma
        R_upper[0] = c[0] + a[0]
        R_lower[-1] = a[-1] + c[-1]
        
        return (L_lower, L_main, L_upper), (R_lower, R_main, R_upper), Gamma, a[0]

if __name__ == "__main__":
    # Parameters
    L = 1.0
    N = 50
    K = 1.0
    dz = L / N
    alpha = 0.4 # must be <= 0.5
    dt = alpha * dz**2 / K
    z = np.linspace(0, L, N + 1)

    

    # --- Build FTCS matrix (stored as 3 diagonals) ---
    main  = np.full(N + 1, 1 - 2*alpha)
    upper = np.full(N, alpha)
    lower = np.full(N, alpha)

    # No flux BCs
    upper[0] = 2 * alpha
    lower[-1] = 2 * alpha

    # --- Initial condition (Gaussian) ---
    C = np.exp(-((z - L/2)**2) / (2 * 0.05**2))

    # --- Time loop with animation ---
    T_final = 0.1
    n_steps = int(T_final / dt)
    C_init = C.copy()

    plt.ion()  # interactive mode on
    fig, ax = plt.subplots()
    line, = ax.plot(z, C, 'r-')
    ax.plot(z, C_init, 'b--', alpha=0.3, label='t=0')
    ax.set_xlim(0, L)
    ax.set_ylim(0, max(C_init) * 1.1)
    ax.set_xlabel('z')
    ax.set_ylabel('C')
    ax.legend()

    for i in range(n_steps):
        C = tridiag_mv(lower, main, upper, C)
        if i % 50 == 0:  # update plot every 50 steps
            line.set_ydata(C)
            ax.set_title(f't = {i*dt:.4f}')
            fig.canvas.draw()
            fig.canvas.flush_events()
            plt.pause(0.01)

    plt.ioff()
    plt.show()



    # --- CN Parameters ---
    alpha_cn = 0.5 * K * dt / dz**2 

    # --- Left matrix L (multiplies unknowns C^{i+1}) ---
    L_main  = np.full(N + 1, 1 + 2*alpha_cn)
    L_upper = np.full(N, -alpha_cn)
    L_lower = np.full(N, -alpha_cn)
    L_upper[0]  = -2 * alpha_cn     # no-flux BC
    L_lower[-1] = -2 * alpha_cn

    # --- Right matrix R (multiplies knowns C^i) ---
    R_main  = np.full(N + 1, 1 - 2*alpha_cn)
    R_upper = np.full(N, alpha_cn)
    R_lower = np.full(N, alpha_cn)
    R_upper[0]  = 2 * alpha_cn      # no-flux BC
    R_lower[-1] = 2 * alpha_cn

    # --- Initial condition ---
    C_cn = np.exp(-((z - L/2)**2) / (2 * 0.05**2))

    # --- Time loop ---
    plt.ion()
    fig, ax = plt.subplots()
    line, = ax.plot(z, C_cn, 'r-')
    ax.plot(z, C_cn.copy(), 'b--', alpha=0.3, label='t=0')
    ax.set_xlim(0, L)
    ax.set_ylim(0, max(C_cn) * 1.1)
    ax.set_xlabel('z')
    ax.set_ylabel('C')
    ax.set_title('Crank-Nicolson')
    ax.legend()

    for i in range(n_steps):
        rhs = tridiag_mv(R_lower, R_main, R_upper, C_cn)    # step 1: b = R @ C^i
        C_cn = solve_tridiag(L_lower, L_main, L_upper, rhs)  # step 2: solve L @ C^{i+1} = b
        if i % 50 == 0:
            line.set_ydata(C_cn)
            ax.set_title(f'Crank-Nicolson: t = {i*dt:.4f}')
            fig.canvas.draw()
            fig.canvas.flush_events()
            plt.pause(0.01)

    plt.ioff()
    plt.show()


    # --- Run both methods and compare ---
    C_ftcs = np.exp(-((z - L/2)**2) / (2 * 0.05**2))
    C_cn   = np.exp(-((z - L/2)**2) / (2 * 0.05**2))
    C_init = C_ftcs.copy()

    for i in range(n_steps):
        C_ftcs = tridiag_mv(lower, main, upper, C_ftcs)
        rhs = tridiag_mv(R_lower, R_main, R_upper, C_cn)
        C_cn = solve_tridiag(L_lower, L_main, L_upper, rhs)

    plt.plot(z, C_init, 'b--', alpha=0.3, label='t=0')
    plt.plot(z, C_ftcs, 'r-', label='FTCS')
    plt.plot(z, C_cn, 'g--', label='CN')
    plt.xlabel('z')
    plt.ylabel('C')
    plt.title('FTCS vs Crank-Nicolson comparison')
    plt.legend()
    plt.show()

    print(f"Max difference: {np.max(np.abs(C_ftcs - C_cn)):.2e}")

