import numpy as np
import taichi as ti
ti.init(arch=ti.cpu, cpu_max_num_threads=11)

#Initial values and constants
dt = 1e-11
c = 3.0 * (10**8)
e = 1.6*(10**(-19))
x0 = 0.08
y0 = 0.0
z0 = 0.0
speed = 2.65 * (10**6)
vx0 = 0.0
vy0 = speed * 0.1
vz0 = speed
v = np.sqrt((vx0**2) + (vy0**2) + (vz0**2))
R_t = 0.03 #Change to match rad of terella
T_t = 1e5     #Change to match mag of terella

#Define particle class
@ti.dataclass
class Particle:
    m:   ti.f64        # mass
    q:   ti.f64        # charge
    pos: ti.types.vector(3, ti.f64)
    u:   ti.types.vector(3, ti.f64)
    active: ti.i32

N_particles = 10000
N_particles_f = float(N_particles)
particle = Particle.field(shape=(N_particles,))

## FUNCTIONS

#Find B field
@ti.func
def B(R_t, T_t, pos):
    m = T_t * (4.0/3.0) * 3.14 * (R_t**3)
    m_vec = ti.Vector([0,0,m])
    r_mag = pos.norm()

    B_vec = (10**(-7)/(r_mag**3)) * (((3*m_vec.dot(pos)*pos)/(r_mag**2)) - m_vec)
    return B_vec

#Find E field
@ti.func
def E(pos):
    return ti.Vector([0.0, 0.0, 0.0])

#Electrons out the emitter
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

#Electrons pusher
@ti.func
def borisPush(u, q, m, dt, pos):
    E_field = E(pos)
    B_field = B(R_t, T_t, pos)
    u = u + (q * dt / (2 * m)) * E_field
    gam = ti.sqrt(1 + u.dot(u) / c**2)
    omega = (q * B_field) / (m * gam)
    u_prime = u + u.cross(omega * dt / 2)
    u = (u + 2 * u_prime.cross(omega * dt / 2) / (1 + (omega*dt/2).dot(omega * dt / 2))) + (q * dt / (2 * m)) * E_field
    gam = ti.sqrt(1 + u.dot(u) / c**2)
    pos = pos + u * dt / gam

    return u, pos

#Initial u
def findIntU(v):
    u = 1/(np.sqrt(1-((v/c)**2)))
    return u

#init and track Particles
current_particle = ti.field(dtype=ti.i32, shape=())

@ti.kernel
def init():
    current_particle[None] = 0
    for i in particle:
        particle[i].m = 9.11e-31
        particle[i].q = -e

#Loop borisPush
@ti.kernel
def borisStep(dt: ti.f64, t:ti.f64):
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
                    particle[i].m ,
                    dt,
                    particle[i].pos,
                )
                particle[i].u = u
                particle[i].pos = pos

terella_display = ti.Vector.field(3, dtype=ti.f32, shape=1)

@ti.kernel
def update_terella():
    terella_display[0] = ti.Vector([0.0, 0.0, 0.0])

#main
init()
window = ti.ui.Window("Terrella", (800, 800))
canvas = window.get_canvas()
scene = window.get_scene()
camera = ti.ui.Camera()

# render pos
pos_display = ti.Vector.field(3, dtype=ti.f32, shape=N_particles)

@ti.kernel
def update_display():
    for i in particle:
        if particle[i].active == 1:
            pos_display[i] = ti.cast(particle[i].pos, ti.f32)
        else:
            pos_display[i] = ti.Vector([1000.0, 1000.0, 1000.0])

t = 0.0

# Before the loop
cam_theta = 0.785
cam_phi = 0.615
cam_radius = 0.3
last_mouse = None
camera.fov(40)

while window.running:
    # Mouse orbit
    curr_mouse = window.get_cursor_pos()
    curr_mouse = window.get_cursor_pos()
    if window.is_pressed(ti.ui.LMB):
        if last_mouse is not None:
            dx = curr_mouse[0] - last_mouse[0]
            dy = curr_mouse[1] - last_mouse[1]
            cam_theta -= dx * 3.0
            cam_phi = np.clip(cam_phi + dy * 3.0, -1.5, 1.5)
    last_mouse = curr_mouse

    # Spherical to cartesian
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
    canvas.scene(scene)
    window.show()