import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, cpu_max_num_threads=11)

# ---------------------------------------------------------------------
# Original terella constants
# ---------------------------------------------------------------------
dt = 1e-11
c = 3.0 * (10**8)
e = 1.6 * (10**(-19))
x0 = 0.08
y0 = 0.0
z0 = 0.0
speed = 2.65 * (10**6)
vx0 = 0.0
vy0 = speed * 0.1
vz0 = speed
v = np.sqrt((vx0**2) + (vy0**2) + (vz0**2))
R_t = 0.03      # terella radius (m)
T_t = 1e5       # terella dipole moment scale

# ---------------------------------------------------------------------
# MIT cathode-ring electric field configuration
# ---------------------------------------------------------------------
NUM_CATHODE_RINGS = 3
V0_CATHODE = -1000.0 
                
CATHODE_RADIUS = R_t
ANODE_RADIUS = R_t * 6.0
EFIELD_GRID_N = 60 
EFIELD_MAX_ITER = 3000
EFIELD_TOLERANCE = 1e-3 * abs(V0_CATHODE) 
EFIELD_MAX_MAGNITUDE = 5.0e5 


# ---------------------------------------------------------------------
# Cathode ring geometry
# ---------------------------------------------------------------------
def create_ring(n, radius, theta):
    n = n / np.linalg.norm(n)
    if not np.allclose(n, [0, 0, 1]):
        ref = np.array([0, 0, 1])
    else:
        ref = np.array([1, 0, 0])
    u = np.cross(n, ref)
    if np.linalg.norm(u) == 0:
        ref = np.array([1, 0, 0])
        u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    v_ = np.cross(n, u)
    x = radius * np.cos(theta) * u[0] + radius * np.sin(theta) * v_[0]
    y = radius * np.cos(theta) * u[1] + radius * np.sin(theta) * v_[1]
    z = radius * np.cos(theta) * u[2] + radius * np.sin(theta) * v_[2]
    return x, y, z


def generate_cathode_rings(cathode_radius, num_rings):
    rings = []
    theta = np.linspace(0, 2 * np.pi, 400)
    if num_rings in [1, 2, 3]:
        axes = ['x', 'y', 'z']
        for i in range(num_rings):
            axis = axes[i % 3]
            if axis == 'x':
                n = np.array([1, 0, 0])
            elif axis == 'y':
                n = np.array([0, 1, 0])
            else:
                n = np.array([0, 0, 1])
            x, y, z = create_ring(n, cathode_radius, theta)
            rings.append((x, y, z, n))
    elif num_rings == 13:
        n_horizontal = np.array([0, 0, 1])
        x, y, z = create_ring(n_horizontal, cathode_radius, theta)
        rings.append((x, y, z, n_horizontal))
        vertical_angles = [0, 90, 180, 270]
        for angle in vertical_angles:
            alpha = np.deg2rad(angle)
            n_vertical = np.array([np.cos(alpha), np.sin(alpha), 0])
            x_v, y_v, z_v = create_ring(n_vertical, cathode_radius, theta)
            rings.append((x_v, y_v, z_v, n_vertical))
        phi_rad = np.deg2rad(45)
        for angle in vertical_angles:
            alpha = np.deg2rad(angle)
            n_diag1 = np.array([
                np.cos(alpha) * np.sin(phi_rad),
                np.sin(alpha) * np.sin(phi_rad),
                np.cos(phi_rad)
            ])
            x_d1, y_d1, z_d1 = create_ring(n_diag1, cathode_radius, theta)
            rings.append((x_d1, y_d1, z_d1, n_diag1))
            n_diag2 = np.array([
                np.cos(alpha) * np.sin(phi_rad),
                np.sin(alpha) * np.sin(phi_rad),
                -np.cos(phi_rad)
            ])
            x_d2, y_d2, z_d2 = create_ring(n_diag2, cathode_radius, theta)
            rings.append((x_d2, y_d2, z_d2, n_diag2))
    else:
        raise ValueError("Unsupported number of rings. Choose 1, 2, 3, or 13.")
    return rings


# ---------------------------------------------------------------------
# Laplace solver
# ---------------------------------------------------------------------
def solve_efield(cathode_radius, anode_radius, num_rings, V0,
                  grid_n, max_iter, tol):
    """Solve Laplace's equation for the cathode-ring / grounded-anode
    boundary value problem and return Ex, Ey, Ez (V/m) plus the x, y, z
    axis arrays (m) defining the grid."""
    domain = anode_radius * 1.05
    x = np.linspace(-domain, domain, grid_n)
    y = np.linspace(-domain, domain, grid_n)
    z = np.linspace(-domain, domain, grid_n)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    dx, dy, dz = x[1] - x[0], y[1] - y[0], z[1] - z[0]
    max_grid_spacing = np.sqrt(dx**2 + dy**2 + dz**2)

    rings = generate_cathode_rings(cathode_radius, num_rings)

    def apply_bc(V):
        for (rx, ry, rz, n) in rings:
            d_plane = X * n[0] + Y * n[1] + Z * n[2]
            X_proj = X - d_plane * n[0]
            Y_proj = Y - d_plane * n[1]
            Z_proj = Z - d_plane * n[2]
            r_in_plane = np.sqrt(X_proj**2 + Y_proj**2 + Z_proj**2)
            tolerance = max_grid_spacing * 0.5
            mask = (np.abs(d_plane) < tolerance) & (np.abs(r_in_plane - cathode_radius) < tolerance)
            V[mask] = V0
        dist_sq = X**2 + Y**2 + Z**2
        V[dist_sq >= anode_radius**2] = 0.0
        return V

    V = np.zeros((grid_n, grid_n, grid_n))
    V = apply_bc(V)

    print(f"Solving electrostatic field for {num_rings}-ring cathode "
          f"({grid_n}^3 grid, up to {max_iter} iterations)...")
    for it in range(max_iter):
        V_old = V.copy()
        V[1:-1, 1:-1, 1:-1] = (1.0 / 6.0) * (
            V[:-2, 1:-1, 1:-1] + V[2:, 1:-1, 1:-1] +
            V[1:-1, :-2, 1:-1] + V[1:-1, 2:, 1:-1] +
            V[1:-1, 1:-1, :-2] + V[1:-1, 1:-1, 2:]
        )
        V = apply_bc(V)
        delta = np.max(np.abs(V - V_old))
        if it % 250 == 0:
            print(f"  iter {it}, delta={delta:.4g} V")
        if delta < tol:
            print(f"  converged after {it} iterations, delta={delta:.4g} V")
            break
    else:
        print("  reached max_iter without full convergence; field is "
              "approximate but usable")

    Ex, Ey, Ez = np.gradient(-V, x, y, z, edge_order=2)
    return (Ex.astype(np.float64), Ey.astype(np.float64), Ez.astype(np.float64),
            x, y, z, rings)


# ---------------------------------------------------------------------
# Precompute the field once, before the taichi kernels are compiled
# ---------------------------------------------------------------------
Ex_np, Ey_np, Ez_np, efield_x, efield_y, efield_z, cathode_rings = solve_efield(
    CATHODE_RADIUS, ANODE_RADIUS, NUM_CATHODE_RINGS, V0_CATHODE,
    EFIELD_GRID_N, EFIELD_MAX_ITER, EFIELD_TOLERANCE
)

EFIELD_N = EFIELD_GRID_N
EFIELD_X0 = float(efield_x[0])
EFIELD_DX = float(efield_x[1] - efield_x[0])

Ex_field = ti.field(dtype=ti.f64, shape=(EFIELD_N, EFIELD_N, EFIELD_N))
Ey_field = ti.field(dtype=ti.f64, shape=(EFIELD_N, EFIELD_N, EFIELD_N))
Ez_field = ti.field(dtype=ti.f64, shape=(EFIELD_N, EFIELD_N, EFIELD_N))
Ex_field.from_numpy(Ex_np)
Ey_field.from_numpy(Ey_np)
Ez_field.from_numpy(Ez_np)


# ---------------------------------------------------------------------
# Particle definition (unchanged)
# ---------------------------------------------------------------------
@ti.dataclass
class Particle:
    m: ti.f64
    q: ti.f64
    pos: ti.types.vector(3, ti.f64)
    u: ti.types.vector(3, ti.f64)
    active: ti.i32


N_particles = 10000
N_particles_f = float(N_particles)
particle = Particle.field(shape=(N_particles,))


# ---------------------------------------------------------------------
# Field functions
# ---------------------------------------------------------------------
@ti.func
def B(R_t, T_t, pos):
    m = T_t * (4.0 / 3.0) * 3.14 * (R_t**3)
    m_vec = ti.Vector([0, 0, m])
    r_mag = pos.norm()
    B_vec = (10**(-7) / (r_mag**3)) * (((3 * m_vec.dot(pos) * pos) / (r_mag**2)) - m_vec)
    return B_vec


@ti.func
def trilerp(field: ti.template(), i, j, k, tx, ty, tz):
    c00 = field[i, j, k] * (1 - tx) + field[i + 1, j, k] * tx
    c01 = field[i, j, k + 1] * (1 - tx) + field[i + 1, j, k + 1] * tx
    c10 = field[i, j + 1, k] * (1 - tx) + field[i + 1, j + 1, k] * tx
    c11 = field[i, j + 1, k + 1] * (1 - tx) + field[i + 1, j + 1, k + 1] * tx
    c0 = c00 * (1 - ty) + c10 * ty
    c1 = c01 * (1 - ty) + c11 * ty
    return c0 * (1 - tz) + c1 * tz


@ti.func
def E(pos):
    fx = (pos[0] - EFIELD_X0) / EFIELD_DX
    fy = (pos[1] - EFIELD_X0) / EFIELD_DX
    fz = (pos[2] - EFIELD_X0) / EFIELD_DX

    result = ti.Vector([0.0, 0.0, 0.0])
    if 0.0 <= fx < EFIELD_N - 1 and 0.0 <= fy < EFIELD_N - 1 and 0.0 <= fz < EFIELD_N - 1:
        i = int(ti.floor(fx))
        j = int(ti.floor(fy))
        k = int(ti.floor(fz))
        tx = fx - i
        ty = fy - j
        tz = fz - k
        ex = trilerp(Ex_field, i, j, k, tx, ty, tz)
        ey = trilerp(Ey_field, i, j, k, tx, ty, tz)
        ez = trilerp(Ez_field, i, j, k, tx, ty, tz)
        result = ti.Vector([ex, ey, ez])
    return result


@ti.func
def plasmaEjection(step):
    spread = 0.2
    particle[step].pos = ti.Vector([x0, y0, z0])
    particle[step].u = ti.Vector([
        vx0 + spread * vx0 * (ti.random(ti.f64) - 0.5),
        vy0 + 2.65e6 * 0.3 * (ti.random(ti.f64) - 0.5),
        vz0 + spread * vz0 * (ti.random(ti.f64) - 0.5),
    ])
    particle[step].q = -e
    particle[step].active = 1


@ti.func
def borisPush(u, q, m, dt, pos):
    E_field = E(pos)
    B_field = B(R_t, T_t, pos)
    u = u + (q * dt / (2 * m)) * E_field
    gam = ti.sqrt(1 + u.dot(u) / c**2)
    omega = (q * B_field) / (m * gam)
    u_prime = u + u.cross(omega * dt / 2)
    u = (u + 2 * u_prime.cross(omega * dt / 2) / (1 + (omega * dt / 2).dot(omega * dt / 2))) + (q * dt / (2 * m)) * E_field
    gam = ti.sqrt(1 + u.dot(u) / c**2)
    pos = pos + u * dt / gam
    return u, pos


def findIntU(v):
    return 1 / (np.sqrt(1 - ((v / c)**2)))


current_particle = ti.field(dtype=ti.i32, shape=())


@ti.kernel
def init():
    current_particle[None] = 0
    for i in particle:
        particle[i].m = 9.11e-31
        particle[i].q = -e


@ti.kernel
def borisStep(dt: ti.f64, t: ti.f64):
    for j in range(10):
        step = current_particle[None]
        if step < N_particles:
            plasmaEjection(step)
            current_particle[None] += 1

    for i in range(current_particle[None]):
        if particle[i].active == 1:
            if particle[i].pos.norm() < R_t:
                particle[i].active = 0
            else:
                u, pos = borisPush(
                    particle[i].u,
                    particle[i].q,
                    particle[i].m,
                    dt,
                    particle[i].pos,
                )
                particle[i].u = u
                particle[i].pos = pos


terella_display = ti.Vector.field(3, dtype=ti.f32, shape=1)


@ti.kernel
def update_terella():
    terella_display[0] = ti.Vector([0.0, 0.0, 0.0])


# ---------------------------------------------------------------------
# Cathode ring geometry for the 3D scene (drawn as line segments)
# ---------------------------------------------------------------------
_ring_points_per_ring = len(cathode_rings[0][0])
_n_rings = len(cathode_rings)
_segments_per_ring = _ring_points_per_ring
cathode_ring_vertices = ti.Vector.field(3, dtype=ti.f32, shape=_n_rings * _segments_per_ring * 2)

_verts = np.zeros((_n_rings * _segments_per_ring * 2, 3), dtype=np.float32)
for ridx, (rx, ry, rz, n) in enumerate(cathode_rings):
    base = ridx * _segments_per_ring * 2
    for p in range(_segments_per_ring):
        p_next = (p + 1) % _ring_points_per_ring
        _verts[base + 2 * p] = [rx[p], ry[p], rz[p]]
        _verts[base + 2 * p + 1] = [rx[p_next], ry[p_next], rz[p_next]]
cathode_ring_vertices.from_numpy(_verts)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
init()
window = ti.ui.Window("Terella", (800, 800))
canvas = window.get_canvas()
scene = window.get_scene()
camera = ti.ui.Camera()

pos_display = ti.Vector.field(3, dtype=ti.f32, shape=N_particles)


@ti.kernel
def update_display():
    for i in particle:
        if particle[i].active == 1:
            pos_display[i] = ti.cast(particle[i].pos, ti.f32)
        else:
            pos_display[i] = ti.Vector([1000.0, 1000.0, 1000.0])


t = 0.0
cam_theta = 0.785
cam_phi = 0.615
cam_radius = 0.3
last_mouse = None
camera.fov(40)

while window.running:
    curr_mouse = window.get_cursor_pos()
    if window.is_pressed(ti.ui.LMB):
        if last_mouse is not None:
            dx = curr_mouse[0] - last_mouse[0]
            dy = curr_mouse[1] - last_mouse[1]
            cam_theta -= dx * 3.0
            cam_phi = np.clip(cam_phi + dy * 3.0, -1.5, 1.5)
    last_mouse = curr_mouse

    cx = cam_radius * np.cos(cam_phi) * np.cos(cam_theta)
    cy = cam_radius * np.sin(cam_phi)
    cz = cam_radius * np.cos(cam_phi) * np.sin(cam_theta)
    camera.position(cx, cy, cz)
    camera.lookat(0, 0, 0)

    for _ in range(100):
        borisStep(dt, t)
        t += dt

    update_display()
    update_terella()

    scene.set_camera(camera)
    scene.ambient_light((1, 1, 1))
    scene.particles(pos_display, radius=0.0005, color=(0, 0.5, 1))
    scene.particles(terella_display, radius=0.02, color=(1, 0.5, 0))
    scene.lines(cathode_ring_vertices, width=1.5, color=(1.0, 1.0, 0.0))
    canvas.scene(scene)
    window.show()