#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Feb 22 15:13:09 2026

x


@author: Jonathan Bedford, Tectonic Geodesy, Ruhr University Bochum, DE
"""
##############################################################################
# ---------- USER SETTINGS --------------------------------------------------#


LAT_for_lat_factor = 43  ### Data locations are in decimal degrees.  
                        ### when we grid, we try to put in equal length (km)
                        ## grid squares.  This requires knowledge of average
                        #### latitude. Put average latitude here.


# GNSS_FILE        = "GNSS_lo_la_ENU_sigENU.txt"
# INSAR_FOLDER    = "./InSAR_files_lo_la_LOSvec_LOSval_LOSsigma_hgt/"

SQ_LENGTH_KM = 2.5#4          # grid cell size (degrees)
BUFFER      = 0.01          # extra margin around the data extent
MAX_ITERS   = 20_000#50_000        # TensorFlow gradient‑descent iterations
LR          = 1e-2          # learning rate
MIN_FRAC_IMPROVE = 1e-5
PATIENCE    = 50           # stop after this many non‑improving steps

DISTANCE_WEIGHT_MIN = 0.01  # assuming max at  locations directly at GNSS points and this value at point furthest away from any GNSS point.

MAX_OVER_HANG_GNSS = 0.2     #  Maximum that the gnss can hang over the InSAR bounds before discarded

WEIGHTS_INSAR_GNSS_LAPL = [1,0.1,0.25] # setting weights (to be applied on misfit vector) [1,0.1,1]

#############################################################################


import numpy as np
import matplotlib.pyplot as plt
import datetime as dt
from mIG_utils_EGU import *




#### Paths to data products
insar_path = ''
gnss_path =  ''

### Getting some things to use later    
tt = dt.datetime.now()


# ------------------------------------------------------------------
# Load data ascii inputs (they should always be formatted like example)
# ------------------------------------------------------------------

gnss = load_gnss(gnss_path,pctl_outlier=0)
insar = load_insar(insar_path)

number_insar_scenes = np.unique(insar[:,-1]).size


# ------------------------------------------------------------------
# Build the square grid covering the INSAR points
# ------------------------------------------------------------------

def factor_latitude(lat):
    r = 6371 ## radius of Earth in km
    fac = (2*np.pi*r*np.cos(np.pi*lat/180))/360
    return fac


one_deg_lon_in_km = factor_latitude(LAT_for_lat_factor)
one_deg_lat_in_km = factor_latitude(0)


sq_lon = SQ_LENGTH_KM / one_deg_lon_in_km 
sq_lat = SQ_LENGTH_KM / one_deg_lat_in_km 

SQ_SIZE_DEG = np.max([sq_lon,sq_lat])

sq_bounds, xy_cen = make_squares(insar[:,0],insar[:,1],sq_lon,sq_lat,BUFFER)



# ------------------------------------------------------------------
# Interpolate GNSS velocities onto the grid centres
# ------------------------------------------------------------------
gnss_interp = interpolate_gnss(gnss, xy_cen, method="linear",\
                               over_hang=MAX_OVER_HANG_GNSS)


# ------------------------------------------------------------------
# Establishing distances of each modelled ground location to the 
# nearest GNSS station.  Affects the weighting later, 
# -------------------------------------------------------

closest_gnss = get_distance_to_closest_gnss(gnss,xy_cen)  

# ------------------------------------------------------------------
# #### Removing squares and corresponding averaged measurements where nans exist
### (i.e. where no data exists because mostly this is offshore or in a lake)
# ------------------------------------------------------------------

xy_cen, sq_bounds,gnss_interp,closest_gnss = remove_empty_locations(\
    xy_cen, sq_bounds,gnss_interp,closest_gnss)


# ------------------------------------------------------------------
# Preparing design matrix, target vector, and weighting vector
# for the optimization
# ------------------------------------------------------------------

G, G_poly, y, w, loc_d_all = \
    getting_design_matrix_portions(sq_bounds,xy_cen,insar,gnss_interp,\
                closest_gnss,SQ_SIZE_DEG,DISTANCE_WEIGHT_MIN,\
                    WEIGHTS_INSAR_GNSS_LAPL,number_insar_scenes)

    
# ------------------------------------------------------------------
### From G_poly and G, getting the Asc/Desc mode 
#  and also the scene number indexed so that we can plot individual ramp and
# topography correction plots for each "scene" (sub-swath).
# ------------------------------------------------------------------

n_scenes,ii,AD_flag,n_surface_pts = get_n_scenes_and_indices_and_ADflag(G,G_poly)

#test_plot_scenes(G_poly,n_scenes,AD_flag,ii)


#---------------------------------------------------------------------------
### Doing the optimization for 3D surface velocity, reference frame and height correction

m_best = do_optimization(G,y,w,MAX_ITERS,\
                         LR,\
                    MIN_FRAC_IMPROVE,\
                        PATIENCE)
                                
#---------------------------------------------------------------------------
### Saving the optimization results along with the used parameters.

#



sname = 'model_'+str(i).zfill(2)+'_'+\
    str(tt.year)+str(tt.month).zfill(2)+str(tt.day).zfill(2)+\
    str(tt.hour).zfill(2)+str(tt.minute).zfill(2)+\
        str(tt.second).zfill(2)+'.npz'




np.savez(sname, **{k: v for k, v in globals().items()
                           if isinstance(v, (np.ndarray, np.generic))})
    
    
    
    
#---------------------------------------------------------------------------
### Quick inspection of the model predictions and model ENU values

do_inspection = False
if do_inspection == True:

    plot_gnss_vecs_interp_and_pred(m_best,y,G_poly,loc_d_all,\
                                   qmulH=6e2,qmulV=1e2)
    
    plt.figure();
    plt.plot(y,label='target vector of optimization')
    plt.plot(np.matmul(G,m_best),label='model prediction')
    plt.legend()
