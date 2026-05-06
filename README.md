# mIG
Merge InSAR and GNSS velocities to model 3D surface velocities in GNSS reference frame

Implements an optimization to model the 3D surface motion of points on the Earth's surface using an approach very similar to VELMAP (Wang, H. and Wright, T.J., 2012. Satellite geodetic imaging reveals internal deformation of western Tibet. Geophysical Research Letters, 39(7)).

The key difference is in how the GNSS velocities are guiding the optimization.  We use an identity matrix in combination with a weighting function that depends on the distance of the surface point to the nearest GNSS station.

The code is designed to take ascii files.  Code uses standard libraries.

More details to follow.  The current version of the code, as presented in EGU 2026, is in the folder ./mIG_egu2026/

