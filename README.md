# Magnetic surface microroller: first-pass model

A model of a 5 um Janus (nickel-capped silica) sphere rolling along a wall under a
rotating magnetic field, against an opposing shear flow. It asks one question: how
fast must the field rotate, and how strong must it be, for the particle to travel
upstream along a blood-vessel wall?

Run: `python3 roller_sim.py` (needs numpy and matplotlib). Prints the tables in
`output.txt` and writes `results.png`.

## Results so far (blood-like fluid, 3.5 mPa s)
- Slip ratio 0.106: the sphere advances about 11% as fast as its surface spins.
- At 10 mT, step-out is near 104 Hz and the highest wall shear stress the roller
  can climb is about 4.5 dyn/cm^2. The published experiment (Alapan et al., 2020)
  reached 2.5 dyn/cm^2.
- Moving upstream at 2.5 dyn/cm^2 needs at least 54 Hz.
- The ceiling scales linearly with field: 20 mT gives 9.1 dyn/cm^2. Arterial
  shear (roughly 10 to 70 dyn/cm^2) would need fields above 100 mT or a stronger
  magnetic layer.
- The result is very sensitive to the gap between sphere and wall.

## What the code does
1. Hydrodynamics near a wall from the lubrication asymptotics of Goldman, Cox and
   Brenner (1967, parts I and II), magnetic torque mB sin(phi), shear force and torque.
2. Closed-loop steering along a Y-shaped path with Brownian motion, camera noise
   and dropouts, a Kalman filter, proportional-derivative steering, and a rule that
   halts actuation when position uncertainty passes a threshold.

## Assumptions to check or replace with measurements
- Remanent magnetisation 1e5 A/m (about 20% of nickel's saturation), 100 nm film.
- Gap between sphere and wall = 1% of the radius.
- Blood treated as a Newtonian fluid of 3.5 mPa s; no red cells.
- Lubrication formulas hold only for small gaps (delta well below 0.1).
- Part 2 uses an idealised flow field along the path, not a solved channel flow,
  and only a PD controller. It is scaffolding, not a navigation result.

## Next
Solved flow in a branching network, many rollers at once, model-predictive and
reinforcement-learning controllers, then a tabletop physical demonstration.

## References
- Alapan, Bozuyuk, Erkoc, Karacakol, Sitti. Multifunctional surface microrollers
  for targeted cargo delivery in physiological blood flow. Science Robotics 5 (2020).
- Goldman, Cox, Brenner. Slow viscous motion of a sphere parallel to a plane wall,
  I and II. Chemical Engineering Science 22 (1967).
