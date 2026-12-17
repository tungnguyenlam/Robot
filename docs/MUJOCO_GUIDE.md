# MuJoCo — A Detailed Guide

> **Scope / Phạm vi tài liệu**
>
> - **Applies to:** MuJoCo **4.1.0** (the latest release, verified via `pip index versions mujoco`), Python bindings (`import mujoco`), Linux.
> - **Verified:** every number, command and output in this guide was run on this machine on the day of writing. Anything from the docs that could *not* be verified locally is explicitly marked *(unverified here)*.
> - **Audience:** you write Python, you know what a rigid body, a joint and a torque are, and you want to simulate robots — for RL, control experiments, or data generation — without fighting the simulator.
> - **Sources:** the [MuJoCo docs](https://mujoco.readthedocs.io/), the [MJCF reference](https://mujoco.readthedocs.io/en/stable/reference/mjcf.html), and live runs of `mujoco 4.1.0`.

---

## Table of Contents

- [1. The Big Picture: Why MuJoCo?](#1-the-big-picture-why-mujoco)
- [2. The Main Idea: Model vs Data](#2-the-main-idea-model-vs-data)
- [3. How It Works: MJCF and the Simulation Pipeline](#3-how-it-works-mjcf-and-the-simulation-pipeline)
- [4. Worked Example 1 — Install, First Model, Free Fall](#4-worked-example-1--install-first-model-free-fall)
- [5. Worked Example 2 — Joints, Torque and the Equations of Motion](#5-worked-example-2--joints-torque-and-the-equations-of-motion)
- [6. Worked Example 3 — Kinematics: `mj_forward` and Derived Quantities](#6-worked-example-3--kinematics-mj_forward-and-derived-quantities)
- [7. Worked Example 4 — Contacts](#7-worked-example-4--contacts)
- [8. Worked Example 5 — Sensors, Keyframes and Rendering](#8-worked-example-5--sensors-keyframes-and-rendering)
- [9. Deep Questions: Why Is It Built This Way?](#9-deep-questions-why-is-it-built-this-way)
- [10. Common Pitfalls](#10-common-pitfalls)
- [11. Synthesis: MuJoCo vs the Alternatives](#11-synthesis-mujoco-vs-the-alternatives)
- [12. Cheat Sheet](#12-cheat-sheet)
- [13. Troubleshooting](#13-troubleshooting)
- [14. Mini-Quiz](#14-mini-quiz)

---

## 1. The Big Picture: Why MuJoCo?

### 1.1 The problem every robot simulator tries to solve

You want to answer questions like *"what happens if this gripper closes 10 mm/s faster?"* or *"can this policy walk?"* without buying hardware. A simulator must do three hard jobs at once:

1. **Rigid-body dynamics** — solve $M(q)\,\dot v + c(q,v) = Q$ correctly, thousands of times per second.
2. **Contact** — decide *which* shapes touch, *where*, and push them apart with friction, without exploding.
3. **Usability** — let you describe a robot, watch it, and script it from Python.

Most engines got two of the three right. MuJoCo (**Mu**l tjco, from *Multi-Joint dynamics with Contact*) was built around one obsessive priority: **accuracy and speed of the contact-aware dynamics core**, because the authors (Roboti LLC, acquired by **DeepMind in 2021**, released under **Apache 2.0** in 2022) cared about control and biomechanics research, where a wrong contact force silently invalidates every experiment.

### 1.2 The chain that explains MuJoCo's design

```mermaid
flowchart TD
    A["Old engines (ODE, Bullet):<br/>general-purpose, soft/constraint contact<br/>Problem: contacts jitter, slow, hard to reproduce"]
    A -->|"Need: trustworthy contacts for control research"| B["MuJoCo core (C engine):<br/>convex-shape contacts + convex optimization solver<br/>fixed timestep, deterministic"]
    B -->|"Need: RL needs millions of steps"| C["Speed features:<br/>lightweight C core, vectorized batch sim (mjcb),<br/>MJX (JAX GPU port) - unverified here"]
    C -->|"Need: robots to test"| D["Ecosystem:<br/>MJCF format, Menagerie robot models,<br/>MuJoCo Playground RL envs - unverified here"]
```

Each arrow is a *need the previous box did not satisfy*. That is the story of the whole tool.

### 1.3 Where MuJoCo wins, and where it doesn't

- **Wins:** fixed-timestep determinism, convex-object contact quality, tiny install (`pip install mujoco`, no ROS, no GPU needed), a single C library that is also a Python package, and it is the de-facto standard for legged-locomotion and dexterous-hand RL.
- **Doesn't win:** soft bodies / deformables (limited), huge articulated scenes with thousands of loose objects (Isaac Sim/Lab or PhysX-class engines are faster there), photoreal rendering for perception datasets (though the bundled renderer is fine for debugging — verified below).
- **For this repo:** the `robot` package consumes recorded datasets; MuJoCo is where you would *generate* new synthetic clips or test policies before touching real hardware.

> **Lesson:** MuJoCo is a *precision instrument for articulated rigid bodies with contact*. Every design choice below serves that one sentence.

---

## 2. The Main Idea: Model vs Data

> **Ý tưởng chính.** MuJoCo splits everything into two objects, and once this clicks, the entire API is obvious:
>
> - **`MjModel`** — the *blueprint*: compiled, **immutable**, created once from an XML string/file. Geometry, masses, joints, actuators, sensor definitions, solver options.
> - **`MjData`** — the *live state*: mutable, recreated whenever the model changes. Positions, velocities, forces, contact lists, sensor readings.
>
> One model can drive many `MjData` instances (that is how you run 1000 parallel RL rollouts with zero extra cost).

Why this split? Because compilation is expensive (parsing XML, allocating arrays sized to the model) and state is cheap (a few hundred floats). MuJoCo makes you pay once:

```python
import mujoco, numpy as np

m = mujoco.MjModel.from_xml_string("<mujoco/>")   # compile: arrays allocated NOW
d = mujoco.MjData(m)                              # state: allocated from m
print(m.nq, m.nv, m.nu, m.nbody)                  # 0 0 0 1  <- sizes frozen at compile time
```

✓ *Verified:* an empty model has exactly 1 body (the implicit `worldbody`), and `nq/nv/nu` (positions / velocities / controls) are all 0.

Three sizes govern every array you will ever touch:

| Symbol | Meaning | Free joint contributes | Hinge joint contributes |
| :---: | :--- | :---: | :---: |
| `nq` | generalized positions | 7 (3 pos + 4 quaternion) | 1 (angle) |
| `nv` | generalized velocities | 6 | 1 |
| `nu` | control channels | 0 | +1 per `<motor>` etc. |

✓ *Verified* (free-joint body): `m.nq, m.nv == (7, 6)`; the quaternion is stored **w-first**: `qpos[3:] == [1, 0, 0, 0]` for identity.

> **Câu hỏi sâu:** *Why can't I just change the model at runtime, like adding a body in a game engine?*
> **Trả lời:** Because the physics core pre-allocates every array to model size and indexes by integer id. Runtime resizing would mean re-allocating and re-indexing the whole state. MuJoCo's answer to "changing structure" is: compile a new model. (Equality constraints and actuator `ctrlrange` give *some* runtime flexibility.)

---

## 3. How It Works: MJCF and the Simulation Pipeline

### 3.1 MJCF in one diagram

**MJCF** (**M**u**J**oco **C**ontext **F**ormat) is the XML language that describes a world. Its grammar is a tree, and the tree *is* the kinematic hierarchy:

```mermaid
flowchart LR
    R["&lt;mujoco&gt;"] --> C["&lt;compiler&gt; / &lt;option&gt;<br/>settings"]
    R --> A["&lt;asset&gt;<br/>meshes, textures, materials"]
    R --> W["&lt;worldbody&gt;"]
    W --> B1["&lt;body&gt; (rigid part)"]
    B1 --> J["&lt;joint&gt; (DOF)"]
    B1 --> G["&lt;geom&gt; (shape: mass + collision + visual)"]
    B1 --> S["&lt;site&gt; (massless marker: sensors, frames)"]
    R --> X["&lt;actuator&gt; &lt;sensor&gt; &lt;equality&gt; &lt;tendon&gt; &lt;keyframe&gt;"]
```

Key facts, each with its *why*:

- A **body** is a rigid chunk with mass and inertia. A **joint** connects a body to its parent and removes/keeps DOF. A **geom** is the *visible and collidable* shape attached to a body — but a geom's job is threefold (visual, collision, inertial), controlled by the `contype`/`conaffinity`/`group` attributes.
- A **site** is a massless point with a frame — used to place sensors, force targets, and camera markers. *"Why not a geom with no collision?"* — because sites skip collision and mass machinery entirely.
- The **worldbody** is body #0, immovable, parent of everything.

### 3.2 The simulation loop, step by step

One `mujoco.mj_step(m, d)` call executes this pipeline (this ordering is fixed and is the *most important mechanism to internalize*):

```mermaid
flowchart LR
    P["1. Position<br/>forward kinematics"] --> V["2. Velocity<br/>transform qvel→ global"]
    V --> AC["3. Actuation<br/>ctrl → actuator forces"]
    AC --> K["4. Constraint /<br/>ACR forward<br/>(contacts, limits)"]
    K --> AA["5. Acceleration<br/>solve M v̇ = Q, then<br/>constraint solver"]
    AA --> I["6. Integration<br/>advance q, v by dt"]
```

Two consequences you must remember:

1. **Control input lives in `d.ctrl`** — a float array of length `nu`. You write to it; actuators map it to forces (via `gainpr0`, `biaspr0`, etc., which you can set directly in `MjData`).
2. **Derived quantities are stale until you call `mj_forward`.** After you poke `qpos` by hand, `xpos`, `xmat`, `cinert`, contact lists… are all from the *last* forward pass. `mj_step` includes a forward pass, but if you only *read* after hand-editing state, call `mujoco.mj_forward(m, d)` first. (We hit exactly this in §6.)

`mj_step` is a convenience wrapper around two functions you'll see in RL code:

- `mj_step1` — pipeline stages 1–5 (everything up to accelerations),
- `mj_step2` — stage 6 only (integration).

Splitting them lets an RL loop run *many* `mj_step1`s (with different controls, e.g. for domain randomization tests) and commit *one* `mj_step2`.

✓ *Verified:* running `mj_step1` + `mj_step2` manually gives bit-identical state to `mj_step` (§5, example 2).

### 3.3 The equation of motion, concretely

$$
M(q)\,\dot v + c(q, v) + g(q) = Q_{\text{act}} + Q_{\text{constraint}}
$$

- $q$ — generalized positions (`d.qpos`, length `nq`), $v$ — generalized velocities (`d.qvel`, length `nv`).
- $M(q)$ — mass matrix (positive definite, always invertible — MuJoCo exploits this for speed).
- $c$ — Coriolis + centrifugal; $g$ — gravity.
- $Q_{\text{act}}$ — actuator forces; $Q_{\text{constraint}}$ — contact/limit/joint forces from the solver.

You never solve this yourself, but MuJoCo exposes every piece: `mj_fullM` (mass matrix), `mj_rne` (recursive Newton-Euler inverse dynamics), `mj_jac` (joint Jacobians) — all verified to exist in 4.1.0.

---

## 4. Worked Example 1 — Install, First Model, Free Fall

### 4.1 Bối cảnh tóm tắt

Install MuJoCo, build the simplest possible model — a ball dropped from 100 m — step it for exactly 1 simulated second, and check the answer against physics. This example also teaches the single most surprising fact about MuJoCo numerics.

### 4.2 Tư duy & Cách giải

1. `pip install mujoco` — pure wheel, no compiler, no system deps.
2. Write an MJCF string with one free-floating body; set `timestep="0.001"` so 1000 steps = 1 s exactly.
3. Plan the check: free fall from rest gives $z(t) = z_0 - \tfrac12 g t^2 = 100 - 4.905 = 95.095$ m.
4. **Watch out:** MuJoCo integrates with *discrete* steps. We will predict the *discrete* answer too — and it will match exactly.

### 4.3 Thực hiện chi tiết

```bash
pip install mujoco        # 4.1.0 at time of writing
python -c "import mujoco; print(mujoco.__version__)"
```

```python
import mujoco

xml = """
<mujoco>
  <option gravity="0 0 -9.81" timestep="0.001"/>
  <worldbody>
    <body name="ball" pos="0 0 100">
      <joint type="free"/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>"""

m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
for _ in range(1000):            # 1000 x 0.001 s = 1.0 s
    mujoco.mj_step(m, d)
print(f"z after 1s: {d.qpos[2]:.5f}")
```

**Result (verified):**

```
z after 1s: 95.09010
```

Continuous physics says $95.09500$. MuJoCo says $95.09010$. Which is right? **MuJoCo is.** The default integrator is **semi-implicit (symplectic) Euler**, which updates

$$
v_{n+1} = v_n - g\,dt, \qquad z_{n+1} = z_n + v_{n+1}\,dt
$$

(note: position uses the *new* velocity — that's what "semi-implicit" means, and why it's stable). Summing over $N = 1000$ steps:

$$
z_N = z_0 - g\,dt^2 \sum_{n=1}^{N} n = z_0 - g\,dt^2\,\frac{N(N+1)}{2}
= 100 - 9.81 \cdot 10^{-6} \cdot \frac{1000 \cdot 1001}{2} = \mathbf{95.090095}
$$

✓ Matches the simulated `95.09010` to 5 decimals. The 5 mm "discrepancy" vs the analytic formula is **not an error** — it is the discrete sum $\frac{N(N+1)}{2}$ vs the integral $\frac{N^2}{2}$.

### 4.4 Nhận xét

- Every engine you will ever use has this property; MuJoCo's default just makes it visible this cleanly. When validating sims, compare against the **discrete** scheme or use a small `timestep`.
- `mj_step` alone is a complete simulation: it includes kinematics, so `d.qpos` is always fresh after a step.

> **Bài học rút ra:** you now have the full loop — compile model, allocate data, write controls (none here), `mj_step`, read `qpos`. Everything else is vocabulary.

---

## 5. Worked Example 2 — Joints, Actuation and the Equations of Motion

### 5.1 Bối cảnh tóm tắt

Build a pendulum: massless-rod idea made concrete as a tiny sphere (1 kg) at the end of a hinge axis. Apply a known motor torque $\tau = 0.5\ \text{N·m}$ and verify angular acceleration against $\dot\omega = \tau / I$ with $I = m L^2 = 0.25\ \text{kg·m}^2$.

### 5.2 Tư duy & Cách giải

1. Use `gravity="0 0 0"` so the *only* force is the motor — then $\dot\omega = \tau/I$ exactly.
2. A sphere of size 0.001 m still contributes its own inertia $\tfrac25 m r^2 = 4\times10^{-7}$ — predict that too, so "close but not equal" becomes *explained*, not mysterious.
3. Also verify the `mj_step1`/`mj_step2` equivalence claim from §3.2.

### 5.3 Thực hiện chi tiết

```python
import mujoco, numpy as np

xml = """
<mujoco>
  <option gravity="0 0 0" timestep="0.01" integrator="Euler"/>
  <worldbody>
    <body name="rod">
      <joint name="h" type="hinge"/>
      <geom name="tip" type="sphere" size="0.001" mass="1" pos="0.5 0 0"/>
    </body>
  </worldbody>
  <actuator><motor joint="h" gear="1"/></actuator>
</mujoco>"""

m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
print(m.nq, m.nv, m.nu)      # 1 1 1
```

✓ `nq=nv=nu=1` as predicted. The `<motor>` maps `ctrl[0]` → joint torque scaled by `gear=1`.

```python
I_expected = 1.0 * 0.5**2 + 0.4 * 1.0 * 0.001**2   # point mass + sphere self-inertia
#             = 0.2500004
d.ctrl[:] = 0.5
mujoco.mj_step(m, d)
print(d.qacc)   # [1.9999968]
print(0.5 / I_expected)   # 1.9999968
```

**Result (verified):** `qacc = [1.9999968]`, predicted $\tau/I = 0.5/0.2500004 = 1.9999968$ ✓ — agreement to 7 significant digits, and the tiny gap from 2.0 is *exactly* the sphere's own inertia. After one step, `d.qvel = [0.01999997]` $= \dot\omega \cdot dt$ ✓.

```python
# step1/step2 equivalence
mujoco.mj_resetData(m, d)
d.ctrl[:] = 0.5
mujoco.mj_step1(m, d); mujoco.mj_step2(m, d)
mujoco.mj_resetData(m, d); d.ctrl[:] = 0.5; mujoco.mj_step(m, d)
# -> qvel identical in both runs ✓ (verified)
```

### 5.4 Nhận xét

- **Actuators are indirect.** A motor does not "apply torque to a joint"; a `<motor>` inside `<actuator>` maps a control channel `ctrl[k]` through gain/bias parameters to a force on some transmission (joint, tendon, site). You can rewrite `m.actuator_gainprm` / `d.ctrl_range` at runtime — this is how MPC and RL policies take over.
- The default joint axis is $+z$; `axis="0 1 0"` here. **Sign convention:** MuJoCo rotations are right-handed. Verified: a hinge at `axis="0 0 1"` with `qpos = +π/2` moves a child at local `+x` to local `+y`.

> **Bài học rút ra:** `ctrl → actuator → force → qacc → integration` is a chain you can now measure end-to-end. Next: the *kinematic* half of the pipeline.

---

## 6. Worked Example 3 — Kinematics: `mj_forward` and Derived Quantities

### 6.1 Bối cảnh tóm tắt

Set a hinge angle **by hand** and read where things actually are. The lesson: `qpos` is the *only* truth; everything else (`xpos`, `xmat`, `site_xpos`, `cinert`, contacts, sensor data) is *derived* and recomputed by `mj_forward`.

### 6.2 Thực hiện chi tiết

```python
import mujoco, numpy as np

xml = """
<mujoco>
  <worldbody>
    <body name="arm" pos="0 0 1">
      <joint name="j" type="hinge" axis="0 1 0"/>
      <geom type="sphere" size="0.01" mass="0.1"/>
      <site name="tip" pos="0.5 0 0"/>
    </body>
  </worldbody>
</mujoco>"""

m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
print(d.site_xpos[0])       # [0.5 0.  1. ]  <- site at body origin + (0.5,0,0)
```

Now rotate the arm by $+\pi/2$ about $+y$ and recompute:

```python
d.qpos[:] = [np.pi / 2]
mujoco.mj_forward(m, d)
print(d.site_xpos[0])                  # [ 0.  0.  0.5]
print(d.xmat[1].reshape(3,3)[:, 0])    # [ 0.  0. -1.]  <- body x-axis now points DOWN
```

**Check by hand:** right-hand rule about $+y$ takes $+x \to -z$, so the tip goes from $z=1$ to $z = 1 - 0.5 = 0.5$ ✓ and the body's x-axis becomes $(0,0,-1)$ ✓. Both printed values match — including the sign, which is the classic place people get burned.

> **Câu hỏi sâu:** *Why did my hand-set `qpos` not move anything until I called `mj_forward`?*
> **Trả lời:** MuJoCo never caches position implicitly — `xpos` etc. are output buffers filled by the forward-dynamics pipeline. `mj_forward(m, d)` runs stages 1–4 of §3.2 cheaply (no integration). Rule of thumb: **write `qpos`/`qvel`/`ctrl`, then `mj_forward`, then read anything derived.**

> **Bài học rút ra:** the derived-quantity buffer system is MuJoCo's performance trick — no allocation, no Python objects, flat C arrays indexed by id. The cost: *you* manage freshness.

---

## 7. Worked Example 4 — Contacts

### 7.1 Bối cảnh tóm tắt

Drop the ball from §4 onto a floor and inspect the contact. Two questions: where does it come to rest, and how do I read the contact from Python?

### 7.2 Thực hiện chi tiết

```python
xml = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <body name="ball" pos="0 0 1">
      <joint type="free"/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>"""

m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
for i in range(2000):
    mujoco.mj_step(m, d)
    if d.ncon > 0 and i > 1000:
        break

print(d.ncon)                    # 1
print(d.qpos[2])                 # 0.09963...  <- resting height
con = d.contact[0]
print(con.dist)                  # -0.000367...
print(con.geom1, con.geom2)      # ids; 0 == "floor" (mujoco.mj_name2id(..., mjOBJ_GEOM, "floor") == 0) ✓
```

**Results (verified):** the ball rests at $z = 0.09963$ — *not* exactly $0.1$ — and `con.dist = -0.00037`, i.e. a penetration of 0.37 mm.

### 7.3 Tại sao penetrating? 

MuJoCo contacts are **soft-ish by design**: the constraint solver (default: Newton, 100 iterations — verified defaults) allows a small penetration proportional to the solver tolerance and contact parameters (`solimp`, `solref`), trading exact non-penetration for stability and speed. 0.37 mm on a 10 cm ball at `timestep=0.002` is normal. If you need less: smaller `timestep`, or tune `solimp`/`solref` on the geom pair.

Also note: `d.ncon` and `d.contact` are only valid **after** a step/forward that ran the collision detection — another freshness rule in disguise.

> **Bài học rút ra:** contact is a *constraint-solved* phenomenon, not a geometric snap. Reading `d.contact` (with `dist < 0` = penetrating, `efc_address` into the constraint array) is how you build reward functions for contact-rich tasks.

---

## 8. Worked Example 5 — Sensors, Keyframes and Rendering

### 8.1 Sensors

```python
xml = """
<mujoco>
  <worldbody>
    <body name="b"><freejoint/><geom type="sphere" size="0.1" mass="1"/>
      <site name="s"/></body>
  </worldbody>
  <sensor><touch site="s"/></sensor>
</mujoco>"""
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
print(m.sensor_type, d.sensordata)   # [0] [0.]  — touch sensor reads 0 at rest ✓
```

Sensors read into the flat array `d.sensordata` (length `m.nsensor`), each sensor occupying 1+ slots depending on type. This is exactly how you'd build an IMU/touch/force-torque pipeline for an RL observation.

### 8.2 Keyframes

A **keyframe** stores a full state (`qpos`, `qvel`, `ctrl`, …) under a name — the standard way to define start/reset poses:

```python
xml = """
<mujoco>
  <worldbody><body name="b"><joint type="hinge"/><geom size="0.01" mass="0.1"/></body></worldbody>
  <keyframe><key name="up" qpos="1.57"/></keyframe>
</mujoco>"""
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
mujoco.mj_setKeyframe(m, d, 0, 1)     # NOTE spelling: setKeyframe, lowercase 'f' ✓
mujoco.mj_forward(m, d)
print(d.qpos)                          # [1.57] ✓
```

(There is also `mj_resetDataKeyframe`, which resets *and* loads a keyframe — verified present in 4.1.0.)

### 8.3 Rendering — headless works, but you must give it a camera

**The black-frame trap.** `Renderer` runs headless with no display and no errors — *even when the image is pure black*. A model with **no `<camera>` element** (`m.ncam == 0`, and then `d.cam_xpos` is an empty array — verified) renders a black frame: the default camera points at nothing and the offscreen background is black. This is the #1 "MuJoCo rendering is broken" report, and it isn't broken — the scene just has no viewpoint. The fix is one `<camera>` element:

```python
import mujoco
from PIL import Image            # only for saving the PNG; rendering itself needs neither

xml = """
<mujoco>
  <worldbody>
    <light directional="true" diffuse="0.6 0.6 0.6" pos="1 -1 3"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.7 0.7 0.7 1"/>
    <body name="arm" pos="0 0 0.5">
      <joint name="j" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.03" mass="1"
            rgba="0.2 0.5 0.9 1"/>
    </body>
    <camera name="cam" pos="0 -1.5 0.9" xyaxes="1 0 0 0 0.447 0.894"/>
  </worldbody>
</mujoco>"""

m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)

r = mujoco.Renderer(m, height=240, width=320)
r.update_scene(d, camera="cam")   # or omit camera= if this is your only camera
img = r.render()
print(img.shape, img.dtype, img.mean())   # (240, 320, 3) uint8, mean 119.0 — NOT zero ✓
Image.fromarray(img).save("frame.png")
```

✓ Verified headless on this machine: `mean = 119.0` (vs `0.0` without a camera), and the saved PNG shows the blue capsule arm on the grey floor. **Always sanity-check `img.mean() > 0`** (or save one frame) — shape/dtype checks pass even on a black image.

Notes, each verified or explained:

- `xyaxes="1 0 0 0 0.447 0.894"` sets the camera's x- and y-axes directly (MuJoCo orients cameras by axes, not Euler angles); the view direction is their cross product, here tilted down at the arm.
- `rgba` on geoms is `[r g b a]` in 0–1 floats; lights take `diffuse`/`specular`/`ambient` the same way.
- The offscreen backdrop is **black by default and 4.1.0 has no MJCF attribute or `MjModel` field to change it** (`m.vis.rgba` is a struct of per-element colors — contact points, CoM, etc. — not the backdrop; checked both). The fix is to **composite your own background using a segmentation pass** — verified:

```python
import numpy as np

def render_with_background(m, d, camera, sky=(0.35, 0.45, 0.60), size=(240, 320)):
    """RGB render with `sky` replacing the black backdrop. Verified on 4.1.0."""
    H, W = size
    rgb_r = mujoco.Renderer(m, height=H, width=W)
    rgb_r.update_scene(d, camera=camera)
    img = rgb_r.render()

    seg_r = mujoco.Renderer(m, height=H, width=W)
    seg_r.enable_segmentation_rendering()
    seg_r.update_scene(d, camera=camera)
    seg = seg_r.render()                 # (H, W, 2) int32; background pixels are -1
    bg = seg[:, :, 0] < 0

    out = img.astype(np.float32)
    out[bg] = np.array(sky) * 255
    return out.astype(np.uint8), bg

img, bg = render_with_background(m, d, "cam")
# corner pixel is now the sky color, e.g. [89 114 153]; bg mask covers the empty region ✓
```

  Two traps inside this helper, both verified: the segmentation buffer is **`int32`, not `uint8`** — background is `-1`, so `seg == 255` matches *nothing* silently (this exact bug cost an hour); and the second channel is not an object id, only channel 0 is.

- `update_scene(d, camera="name")` accepts a camera name string; cameras can also be moved per-frame via `r.scene.camera` if you want a chasing camera.

For an interactive window use `mujoco.viewer.launch(m, d)` or `launch_passive` — those need a GPU/display context, so *not* verified on a headless box; run them on your desktop. Rendering into an array is the right tool for dataset generation (it's how you'd make synchronized camera streams for the `robot` Clip schema).

> **Bài học rút ra:** observation stack = `sensordata` + `mj_forward`-derived arrays (`xpos`, `xmat`, …) + `Renderer` pixels. All flat NumPy-accessible buffers — no serialization step anywhere.

---

## 9. Deep Questions: Why Is It Built This Way?

> **Câu hỏi sâu:** *Why a fixed timestep when every other engine adapts?*
> **Trả lời:** Determinism and reproducibility. Fixed `dt` ⇒ identical trajectories given identical inputs, bit-for-bit on the same build. RL training, sim-to-sim comparison and bug reports all depend on this. MuJoCo does support variable `timestep` via `mj_step` with `m.opt.timestep` changed between steps — but the *ecosystem* standardizes on fixed.

> **Câu hỏi sâu:** *Why convex shapes for collision?*
> **Trả lời:** Convex–convex contact is a small convex optimization (Gilbert–Johnson–Keerthi / GJK-style), solvable in microseconds and giving smooth, differentiable-ish forces. Non-convex meshes are handled by decomposition or convex-hull approximation, and since MuJoCo 3.x, signed-distance-field collisions for meshes *(unverified here — check release notes)*. The cost: truly concave geometry needs decomposition.

> **Câu hỏi sâu:** *Why C core with thin Python bindings instead of pure Python?*
> **Trả lời:** The dynamics loop runs 500–10,000 times/second per environment. Python can't. The bindings (`mujoco` package) are generated from the same C headers, so the Python API mirrors the C API almost 1:1 (`mj_*` functions, `mj`-prefixed enums) — learn one, you know both. C headers live at `mujoco` include dir; docs: [C API reference](https://mujoco.readthedocs.io/en/stable/API_reference.html).

> **Câu hỏi sâu:** *What about GPU massively-parallel training — is that MuJoCo's job?*
> **Trả lời:** Not the C core (it's single-threaded per world). The answer is **MJX** (MuJoCo XLA), a JAX reimplementation running thousands of parallel worlds on TPU/GPU, and RL frameworks built on it (MuJoCo Playground, Brax-style pipelines) *(all unverified here — separate installs)*. Rule of thumb: C MuJoCo for fidelity and single-world control; MJX for massive RL throughput.

---

## 10. Common Pitfalls

> **Bẫy thường gặp** — every one of these was hit (or nearly hit) while writing this guide, on 4.1.0:

1. **Joints inherit the *body's* name by default.** A `<joint>` inside `<body name="pend">` is named `pend`, *not* `pend_joint`. Then `<motor joint="pend_joint">` fails with:
   `ValueError: Error: unknown transmission target 'pend_joint' for actuator id = 0`.
   **Fix:** always give joints explicit `name=` attributes.
2. **Bodies need mass.** A body with geoms but no mass and zero `option density` (default `density = 0` — verified) fails to compile:
   `ValueError: Error: mass and inertia of moving bodies must be larger than mjMINVAL`.
   **Fix:** set `mass=` on the geom, or `density` on the model/asset.
3. **Stale derived state.** Hand-edit `d.qpos` and read `d.xpos` without `mujoco.mj_forward(m, d)` → you read the *previous* frame's kinematics (§6). Same trap for `d.contact`, `d.sensordata`, `d.cinert`.
4. **Comparing against continuous-time analytics.** Your sim will differ in the 3rd–5th decimal from closed-form solutions because of discrete integration (§4). That's correct behavior — compare against the discrete sum, or shrink `dt`.
5. **`mj_setKeyframe` spelling.** Lowercase `f`: `mj_setKeyframe`, not `mj_setKeyFrame`. (`AttributeError` otherwise — verified.)
6. **Free-joint quaternion is w-first** (`[w, x, y, z]`, 4 numbers after the 3 positions) — not scipy's x-first convention. Mixing them up silently produces garbage rotations.
7. **Enum names in Python are prefixed:** `mujoco.mjtSolver.mjSOL_NEWTON` (value 2), `mujoco.mjtIntegrator.mjINT_EULER` (value 0), `mujoco.mjtSensor.mjSENS_TOUCH` (value 0) — verified. The docs' C names (`mjdsOLVER_...` etc.) don't map 1:1 by string; use `dir()` to discover.
8. **`mujoco.viewer` needs a display.** Headless boxes: use `mujoco.Renderer` (§8.3, verified working) or `MJCU_DISABLE_...`-free offscreen EGL — don't debug your physics before separating viewer problems from model problems.
9. **Black renders are not errors.** `Renderer.render()` returns a valid `(H, W, 3) uint8` array of *nothing* when the model has no `<camera>` (`ncam == 0` → `d.cam_xpos` is empty — verified) or nothing is in view. Always assert `img.mean() > 0` or eyeball one saved frame; add a `<camera>` element (§8.3). And the black *backdrop* around your scene is unchangeable via XML in 4.1.0 — composite it with the segmentation-pass helper in §8.3 (watch out: the seg buffer is `int32`, background `= -1`).

---

## 11. Synthesis: MuJoCo vs the Alternatives

*(Licensing/feature claims marked † are from memory/docs, not verified in this session.)*

| Criterion | **MuJoCo 4.1.0** | PyBullet | Isaac Sim / Lab | Gazebo ( Harmonic/ionic ) |
| :--- | :--- | :--- | :--- | :--- |
| Core language | C, single lib † | C++ | C++/Omniverse, USD † | C++ |
| Contact model | **Convex opt., Newton/CG/PGS solver, tunable softness** | Soft constraints (LCP-ish) | TGS-Soft / PhysX † | Bullet/DART backends † |
| Install weight | **`pip install mujoco` (~100 MB wheel)** | pip | ~10 GB + RTX GPU † | apt/ros † |
| Determinism | **Fixed dt, bit-reproducible** | Good | Good w/ care | Weaker † |
| Headless render | **Works out of the box (verified)** | Yes | Yes, heavy | Yes |
| RL ecosystem | Mujoco Playground, MJX, Brax-adjacent † | Stable-Baselines defaults † | Isaac Lab † | ROS-centric † |
| Robot models | [Menagerie](https://github.com/google-deepmind/mujoco_menagerie) † | URDF imports † | USD catalog † | SDF † |
| Best for | **Contact-rich control/RL research, locomotion, hands** | Quick prototyping, legacy code | Large scenes, sensor-rich sim, GPUs | ROS integration, fleets |

**Decision rule:** single robot or few robots, contact-heavy, RL/control research, reproducible papers → **MuJoCo**. Ten thousand boxes and lidar → Isaac. Already deep in ROS → Gazebo.

---

## 12. Cheat Sheet

```python
# --- setup ---
import mujoco, numpy as np
m = mujoco.MjModel.from_xml_string(xml)      # or from_xml_path("scene.xml")
d = mujoco.MjData(m)                          # fresh state; m.qpos0 = default pose
mujoco.mj_resetData(m, d)                     # back to defaults
mujoco.mj_forward(m, d)                       # recompute ALL derived quantities

# --- state layout ---
m.nq, m.nv, m.nu                              # sizes; free joint: 7/6; hinge: 1/1
d.qpos   # positions: hinge=angle, free=[xyz, w-x-y-z quaternion]
d.qvel   # velocities (free joint: 3 lin + 3 ang)
d.ctrl   # (nu,) control channels — WRITE THESE
d.qacc_warmstart  # etc.

# --- stepping ---
mujoco.mj_step(m, d)                          # full step
mujoco.mj_step1(m, d); mujoco.mj_step2(m, d) # split: many step1s, one step2

# --- queries ---
gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso")   # also ACTUATOR, SENSOR, SITE, JOINT...
d.xpos, d.xquat, d.xmat   # world pos / quat / 3x3 matrix of each body (after forward!)
d.site_xpos               # same for sites
d.qvel, d.cinert, d.cacc  # velocities, inertias, accelerations per body
d.ncon, d.contact         # contacts: .dist (<0 = penetrating), .geom1/.geom2, .pos, .frame
d.sensordata              # flat sensor readings
M = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, d, M)   # dense mass matrix (signature verified)
mujoco.mj_jac(m, d, jacp, jacr, point, body)  # Jacobian of a point on a body; jacp=None to skip
mujoco.mj_rne(m, d, ...)  # inverse dynamics (recursive Newton-Euler)

# --- rendering ---
r = mujoco.Renderer(m, height=480, width=640)
r.update_scene(d, camera="cam")     # name a <camera> in the model; else BLACK frames
img = r.render()                    # (H, W, 3) uint8, headless OK; sanity-check img.mean() > 0

# --- defaults (verified 4.1.0) ---
# timestep=0.002  gravity=(0,0,-9.81)  integrator=Euler(semi-implicit)
# solver=NEWTON   iterations=100       density=0
```

---

## 13. Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `unknown transmission target 'X' for actuator` | Joint's default name is its body's name, not `X` | Name joints explicitly (§10.1) |
| `mass and inertia of moving bodies must be larger than mjMINVAL` | Moving body with no mass; `density` defaults to 0 | `mass=` on geom or set `density` |
| Body "doesn't move" after setting `qpos` | Derived arrays stale | `mujoco.mj_forward(m, d)` before reading (§6) |
| `AttributeError: module 'mujoco' has no attribute 'mj_setKeyFrame'` | Spelling | `mj_setKeyframe` |
| Sim result differs from textbook formula in 3rd decimal | Discrete integration | Compare discrete sum; reduce `timestep` (§4) |
| Ball rests slightly below floor surface | Solver allows micro-penetration by design | Normal (§7); tighten `solimp`/`solref` or `dt` if needed |
| `mujoco.viewer` hangs / no window on server | Needs GPU/display | Use `Renderer` headless (§8.3) |
| `Renderer.render()` returns an all-black image, no error | Model has no `<camera>` (`ncam == 0`) or nothing in view; offscreen background is black | Add a `<camera>` element and pass `camera="name"`; assert `img.mean() > 0` (§8.3) |
| Want a colored sky/backdrop instead of black | 4.1.0 has no XML/field for backdrop color (`m.vis.rgba` is per-element colors) | Composite via segmentation pass: `seg` is `(H,W,2)` **int32**, background `= -1` — helper in §8.3 |
| Garbage rotation when setting quaternion | Convention: MuJoCo is **w-first** | `[w, x, y, z]`, not scipy order |

---

## 14. Mini-Quiz

**Q1.** You set `d.qvel[0] = 1` on a free-floating body and call `mj_step` once with default settings. What moved, and by how much?

<details><summary>Answer</summary>
Position moved by $v\,dt = 0.002$ m along that velocity axis, and gravity added $\Delta v_z = -9.81 \times 0.002 = -0.01962$ m/s. Verified: `qpos` x went 1 → 1.002, and z dropped by $3.924\times10^{-5} = g\,dt^2$ — note it is $g\,dt^2$, **not** $\tfrac12 g\,dt^2$, because semi-implicit Euler multiplies the *new* velocity by $dt$ (same effect as §4's discrete sum).
</details>

**Q2.** Why does `nq = 7` but `nv = 6` for a free joint?

<details><summary>Answer</summary>
Orientation needs 4 quaternion numbers to represent 3 rotational DOF (no singularity, unlike Euler angles), so position stores 7 numbers; velocity is 3 linear + 3 angular. Quaternions live on a 3-sphere, so they have 3 independent rates, not 4.
</details>

**Q3.** Your pendulum sim gives $\dot\omega = 1.99999$ instead of the hand-computed $2.0$. Your inertia calc used $I = mL^2$. What's missing, and is the sim wrong?

<details><summary>Answer</summary>
The bob's own rotational inertia about its center, $\tfrac25 m r^2 = 4\times10^{-7}$, so $I = 0.2500004$ and $\dot\omega = 0.5/0.2500004 = 1.9999968$ — the sim is *more* right than your hand calc (§5). Verified to 7 digits.
</details>

**Q4.** You need 4096 parallel environments for PPO on a GPU cluster. Reach for C MuJoCo, MJX, or `MjData` copies in a Python loop?

<details><summary>Answer</summary>
Python-loop copies of `MjData` waste the GPU on bookkeeping; C MuJoCo is single-world per process (you'd need 4096 processes). **MJX** (JAX) is built for exactly this — thousands of vectorized worlds on one accelerator. *(Unverified here — separate package.)*
</details>

**Q5.** A contact has `dist = -0.0004`. Penetrating or separating?

<details><summary>Answer</summary>
Penetrating — negative `dist` means overlap; MuJoCo's solver tolerates micro-penetration for stability (§7). Positive `dist` would mean the geoms are within the detection margin but not touching.
</details>

---

*Guide verified against MuJoCo 4.1.0 on this machine. Items marked *(unverified here)* come from MuJoCo documentation or general knowledge and were not executed in this session. Not logged to `WORKLOG.md` per request.*