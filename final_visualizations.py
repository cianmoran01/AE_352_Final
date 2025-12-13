import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

#not included angular velocities

params = { #updated to real
    "m":   3.2,        #mass (kg)
    "g":   9.81,       #gravity (m/s^2)
    "kf":  1.74e-4,    #thrust coeff
    "km":  4.17e-6,    #moment coeff
    "L":   0.325,      #arm length (m)
    "Ixx": 0.0361,     #inertia x (36.1 g m^2)
    "Iyy": 0.0361,     #inertia y (36.1 g m^2)
    "Izz": 0.0955      #inertia z (95.5 g m^2)
}

def mixer(FT, tau_x, tau_y, tau_z, params):
    kf, km, L = params["kf"], params["km"], params["L"]
    
    #inverse mix matrix
    M = np.array([
        [ kf, kf, kf, kf], #FT
        [-kf*L, -kf*L, kf*L,    kf*L], #tau_x roll
        [-kf*L, kf*L, kf*L, -kf*L], #tau_y pitch
        [ km, -km, km, -km]  #tau_z yaw
    ])
    
    rhs = np.array([FT, tau_x, tau_y, tau_z])
    w_sq = np.linalg.solve(M, rhs)
    w_sq = np.clip(w_sq, 0.0, None)
    return np.sqrt(w_sq)

#eqs of motion
def quad_eom(t, u, params, ctrl_func):
    #positions, velocities, euler angles, angular rates
    x, y, z, vx, vy, vz, phi, theta, psi, p, q, r = u
    
    #get control inputs (motor speeds)
    w = ctrl_func(t, u, params)
    w1, w2, w3, w4 = w
    
    #net forces + torques
    kf, km, L = params["kf"], params["km"], params["L"]
    FT = kf * np.sum(w**2)
    tau_x = kf * L * (w3**2 + w4**2 - w1**2 - w2**2)
    tau_y = kf * L * (w2**2 + w3**2 - w1**2 - w4**2)
    tau_z = km * (w1**2 + w3**2 - w2**2 - w4**2)
    
    #translational dynamics in inertial frame
    #uses R = Rz * Ry * Rx from doc
    m, g = params["m"], params["g"]
    
    ax = (FT / m) * (np.cos(psi)*np.sin(theta)*np.cos(phi) + np.sin(psi)*np.sin(phi))
    ay = (FT / m) * (np.sin(psi)*np.sin(theta)*np.cos(phi) - np.cos(psi)*np.sin(phi))
    az = (FT / m) * (np.cos(theta)*np.cos(phi)) - g

    #rotational dynamics (euler)
    Ixx, Iyy, Izz = params["Ixx"], params["Iyy"], params["Izz"]
    p_dot = (tau_x + (Iyy - Izz)*q*r) / Ixx
    q_dot = (tau_y + (Izz - Ixx)*p*r) / Iyy
    r_dot = (tau_z + (Ixx - Iyy)*p*q) / Izz

    #kinematics (body rates to euler rates)
    #stop singularity at +- 90 deg
    ct = np.cos(theta) if abs(np.cos(theta)) > 0.001 else 0.001
    tt = np.tan(theta)
    
    phi_dot   = p + (q*np.sin(phi) + r*np.cos(phi)) * tt
    theta_dot = q*np.cos(phi) - r*np.sin(phi)
    psi_dot   = (q*np.sin(phi) + r*np.cos(phi)) / ct

    return np.array([vx, vy, vz, ax, ay, az, phi_dot, theta_dot, psi_dot, p_dot, q_dot, r_dot])

#controller
def ctrl_tracking(t, u, params, ref_gen):
    x, y, z, vx, vy, vz, phi, theta, psi, p, q, r = u
    m, g = params["m"], params["g"]
    
    #references
    xref, yref, zref, psiref, vxref, vyref, vzref = ref_gen(t)
    
    #position control, outer loop to desired accelerations
    Kp_pos, Kd_pos = 2.0, 2.0
    Kp_z,   Kd_z   = 5.0, 4.0
    
    ax_des = Kp_pos*(xref - x) + Kd_pos*(vxref - vx)
    ay_des = Kp_pos*(yref - y) + Kd_pos*(vyref - vy)
    az_des = Kp_z  *(zref - z) + Kd_z  *(vzref - vz) + g
    
    #thrust calcs
    #req hover ~31.4N
    FT = m * az_des
    FT = np.clip(FT, 0, 102.0) #clamp thrust, 4*25.5N max thrust per motor
    
    #attitude control, inner loop to desired torques
    #invert linearized dynamics to get desired roll/pitch from ax/ay
    theta_des = (ax_des * np.cos(psi) + ay_des * np.sin(psi)) / g
    phi_des = (ax_des * np.sin(psi) - ay_des * np.cos(psi)) / g
    
    #clamp desired angles to keep dynamics valid
    theta_des = np.clip(theta_des, -0.5, 0.5)
    phi_des   = np.clip(phi_des,   -0.5, 0.5)
    
    Kp_att, Kd_att = 10.0, 5.0
    Kp_yaw, Kd_yaw = 5.0,  2.0
    
    tau_x = Kp_att * (phi_des - phi) - Kd_att * p
    tau_y = Kp_att * (theta_des - theta) - Kd_att * q
    tau_z = Kp_yaw * (psiref - psi) - Kd_yaw * r
    
    return mixer(FT, tau_x, tau_y, tau_z, params)

def ref_hover(t):
    #goal 1: hover at 1m
    return 0, 0, 1.0, 0, 0, 0, 0

def ref_circle(t):
    #goal 2: circle radius 2m, speed 0.5m/s
    w = 0.25
    r = 2.0
    return r*np.cos(w*t), r*np.sin(w*t), 1.0, 0, -r*w*np.sin(w*t), r*w*np.cos(w*t), 0

def ref_traj(t):
    #goal 3: launch, move 5m, stop, yaw 90, move 5m, stop, land
    t_ascend = 5; 
    t_move1 = 5; #5m 1m/s
    t_wait1 = 2; 
    t_yaw = 2; 
    t_move2 = 5; #5m 1m/s
    t_wait2 = 2; 
    #must land at max 1cm/s -> 100s
    t_land = 100 
    
    #timings
    T1 = t_ascend
    T2 = T1 + t_move1
    T3 = T2 + t_wait1
    T4 = T3 + t_yaw
    T5 = T4 + t_move2
    T6 = T5 + t_wait2
    T7 = T6 + t_land
    
    x, y, z, psi, vx, vy, vz = 0, 0, 0, 0, 0, 0, 0
    
    if t < T1: #ascend
        z = (t/T1)*1.0; vz = 1.0/T1
    elif t < T2: #move x
        dt = t - T1
        z = 1.0; x = (dt/t_move1)*5.0; vx = 5.0/t_move1 #vx = 1 m/s
    elif t < T3: #wait
        z, x = 1.0, 5.0
    elif t < T4: #yaw left
        z, x = 1.0, 5.0
        dt = t - T3
        psi = (dt/t_yaw)*(np.pi/2)
    elif t < T5: #move y (relative forward)
        z, x, psi = 1.0, 5.0, np.pi/2
        dt = t - T4
        y = (dt/t_move2)*5.0; vy = 5.0/t_move2 #vy = 1 m/s
    elif t < T6: #wait
        z, x, y, psi = 1.0, 5.0, 5.0, np.pi/2
    elif t < T7: #land
        x, y, psi = 5.0, 5.0, np.pi/2
        dt = t - T6
        z = 1.0 - (dt/t_land)*1.0; vz = -1.0/t_land #vz = -0.01 m/s
    else: #done
        x, y, z, psi = 5.0, 5.0, 0.0, np.pi/2
        
    return x, y, z, psi, vx, vy, vz

#sim driver
def run_sim(goal, T):
    ref = {'Hover': ref_hover, 'Circle': ref_circle, 'Traj': ref_traj}[goal]
    u0 = np.zeros(12)
    
    #for circle, start on the path
    if goal == 'Circle':
        x0, y0, z0, psi0, vx0, vy0, vz0 = ref(0)
        u0[0], u0[1], u0[2] = x0, y0, z0
        u0[3], u0[4] = vx0, vy0

    #solve ode
    sol = solve_ivp(
        #solve_ivp needs f(t, y) so wrap to take params + ctrl for eom
        #outer lambda takes time and state from solver
        #creates a controller that fits shape that eom function accepts
        lambda t, y: quad_eom(t, y, params, lambda t, u, p: ctrl_tracking(t, u, p, ref)),
        #time span
        (0, T), 
        #initial state vector
        u0, 
        #evaluation points output at 10 points/sec
        t_eval=np.linspace(0, T, int(T*10)),  method='RK45' #runge kutta
    )
    
    #fix rotor speeds for plotting
    #sol.t: time history, sol.y for plot
    w_hist = []
    for i in range(len(sol.t)):
        w = ctrl_tracking(sol.t[i], sol.y[:, i], params, ref)
        w_hist.append(w)
    w_hist = np.array(w_hist)
    
    return sol, w_hist

#run, set time
sol1, w1 = run_sim("Hover", 120) #2 min
sol2, w2 = run_sim("Circle", 60) #1 min
sol3, w3 = run_sim("Traj", 121)  # 121 sec total

#plotting setup and speed calculation
v_h_2 = np.sqrt(sol2.y[3]**2 + sol2.y[4]**2) #g2 speed horizontal
v_total_3 = np.sqrt(sol3.y[3]**2 + sol3.y[4]**2 + sol3.y[5]**2) #g3 speed


#1
fig1, axes1 = plt.subplots(4, 1, figsize=(6, 24))

axes1[0].plot(sol1.t, sol1.y[2], label='Height')
axes1[0].axhline(1.0, color='r', linestyle='--', label='Target')
axes1[0].set_title("Goal 1: Altitude")
axes1[0].set_ylabel("Height (m)")
axes1[0].set_xlabel("Time (s)") 
axes1[0].legend()
axes1[0].grid(True)

axes1[1].plot(sol1.t, np.degrees(sol1.y[6:9].T))
axes1[1].set_title("Goal 1: Angles")
axes1[1].set_ylabel("Deg")
axes1[1].set_xlabel("Time (s)") 
axes1[1].legend(['$\phi$', r'$\theta$', '$\psi$'])
axes1[1].grid(True)

axes1[2].plot(sol1.t, sol1.y[0], label='x')
axes1[2].plot(sol1.t, sol1.y[1], label='y')
axes1[2].set_title("Goal 1: Position Drift")
axes1[2].set_ylabel("Pos (m)")
axes1[2].set_xlabel("Time (s)") 
axes1[2].legend()
axes1[2].grid(True)

axes1[3].plot(sol1.t, w1)
axes1[3].set_title("Goal 1: Rotor Speeds")
axes1[3].set_ylabel("Speed (rad/s)")
axes1[3].set_xlabel("Time (s)") 
axes1[3].legend(['w1', 'w2', 'w3', 'w4'])
axes1[3].grid(True)


plt.tight_layout()
plt.subplots_adjust(top=0.95, bottom=0.05)
plt.savefig('C:/Users/cianm/OneDrive/Documents/AE 352/plots/goal1_hover.png')


#2
fig2, axes2 = plt.subplots(5, 1, figsize=(6, 24))

axes2[0].plot(sol2.y[0], sol2.y[1], label='Path')
theta = np.linspace(0, 2*np.pi, 100)
axes2[0].plot(2*np.cos(theta), 2*np.sin(theta), 'r--', label='Reference')
axes2[0].set_title("Goal 2: Circle")
axes2[0].set_ylabel("Y (m)")
axes2[0].set_xlabel("X (m)") 
axes2[0].axis('equal')
axes2[0].legend()
axes2[0].grid(True)

axes2[1].plot(sol2.t, sol2.y[2], label='Height')
axes2[1].axhline(1.0, color='r', linestyle='--', label='Target')
axes2[1].set_title("Goal 2: Altitude")
axes2[1].set_ylabel("Height (m)")
axes2[1].set_xlabel("Time (s)") 
axes2[1].legend()
axes2[1].grid(True)

axes2[2].plot(sol2.t, np.degrees(sol2.y[6:9].T))
axes2[2].set_title("Goal 2: Angles")
axes2[2].set_ylabel("Deg")
axes2[2].set_xlabel("Time (s)") 
axes2[2].legend(['$\phi$', r'$\theta$', '$\psi$']) 
axes2[2].grid(True)

axes2[3].plot(sol2.t, w2)
axes2[3].set_title("Goal 2: Rotor Speeds")
axes2[3].set_ylabel("Speed (rad/s)")
axes2[3].set_xlabel("Time (s)") 
axes2[3].legend(['w1', 'w2', 'w3', 'w4'])
axes2[3].grid(True)

axes2[4].plot(sol2.t, v_h_2, label='Horizontal Speed')
axes2[4].axhline(0.5, color='r', linestyle='--', label='Target (0.5 m/s)')
axes2[4].set_title("Goal 2: Horizontal Speed")
axes2[4].set_ylabel("Speed (m/s)")
axes2[4].set_xlabel("Time (s)") 
axes2[4].grid(True)

plt.tight_layout()
plt.subplots_adjust(top=0.95, bottom=0.05)
plt.savefig('C:/Users/cianm/OneDrive/Documents/AE 352/plots/goal2_circle.png')


#3
fig3, axes3 = plt.subplots(5, 1, figsize=(6, 24))


axes3[0].plot(sol3.y[0], sol3.y[1], label='Path')
axes3[0].set_title("Goal 3: Path (Top View)")
axes3[0].set_ylabel("Y (m)")
axes3[0].set_xlabel("X (m)") 
axes3[0].axis('equal')
axes3[0].legend()
axes3[0].grid(True)

axes3[1].plot(sol3.t, sol3.y[2], label='Height')
axes3[1].set_title("Goal 3: Altitude")
axes3[1].set_ylabel("Height (m)")
axes3[1].set_xlabel("Time (s)") 
axes3[1].legend()
axes3[1].grid(True)

axes3[2].plot(sol3.t, np.degrees(sol3.y[6:9].T))
axes3[2].set_title("Goal 3: Angles")
axes3[2].set_ylabel("Deg")
axes3[2].set_xlabel("Time (s)") 
axes3[2].legend(['$\phi$', r'$\theta$', '$\psi$'])
axes3[2].grid(True)

axes3[3].plot(sol3.t, w3)
axes3[3].set_title("Goal 3: Rotor Speeds")
axes3[3].set_ylabel("Speed (rad/s)")
axes3[3].set_xlabel("Time (s)") 
axes3[3].legend(['w1', 'w2', 'w3', 'w4'])
axes3[3].grid(True)

axes3[4].plot(sol3.t, v_total_3, label='Total Speed')
axes3[4].axhline(1.0, color='r', linestyle='--', label='Target Move Speed (1m/s)')
axes3[4].axhline(0.01, color='g', linestyle=':', label='Target Land Speed (0.01m/s)')
axes3[4].set_title("Goal 3: Total Speed")
axes3[4].set_ylabel("Speed (m/s)")
axes3[4].set_xlabel("Time (s)") 
axes3[4].grid(True)

plt.tight_layout()
plt.subplots_adjust(top=0.95, bottom=0.05)
plt.savefig('C:/Users/cianm/OneDrive/Documents/AE 352/plots/goal3_traj.png')
#plt.show()
