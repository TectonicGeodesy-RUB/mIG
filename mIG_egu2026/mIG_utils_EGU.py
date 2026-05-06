#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Feb 22 15:14:35 2026

@author: Jonathan Bedford, Tectonic Geodesy, Ruhr University Bochum, DE

"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
from scipy.interpolate import griddata
import tensorflow as tf
from mpl_toolkits.axes_grid1 import make_axes_locatable

# --------------------------------------------------------------
# 1️⃣  Data loading
# --------------------------------------------------------------
def load_gnss(
    gnss_file: str,
    pctl_outlier: float = 1.0,
) -> dict:
    """
    Load the GNSS *.vel* file, clip to the coastline bounding box,
    and discard extreme outliers exactly as in the original script.

    Parameters
    ----------
    gnss_file : str
        Path to the ``*.vel`` file.
    coastlines : np.ndarray
        Array loaded from ``coastlines.txt`` – used to define the spatial
        clipping window.
    pctl_outlier : float, optional
        Percentile threshold for outlier removal (default = 1).  Points
        whose East, North **or** Up components lie outside the
        ``[pctl_outlier, 100‑pctl_outlier]`` percentile range are
        discarded.

    Returns
    -------
    dict
        Keys: ``lons``, ``lats``, ``E``, ``N``, ``U``,
        ``E_sig``, ``N_sig``, ``U_sig`` – all NumPy 1‑D arrays that have
        already been clipped and outlier‑filtered.
    """
    # --------------------------------------------------------------
    # 1️⃣  Read the raw file (skip the three header lines)
    # --------------------------------------------------------------
    data = np.loadtxt(gnss_file)
    lons = data[:,0]
    lats = data[:,1]
    E    = data[:,2]
    N    = data[:,3]
    U    = data[:,4]

    E_sig = data[:,5]
    N_sig = data[:,6]
    U_sig = data[:,7]

    
    # --------------------------------------------------------------
    # 3️⃣  Outlier removal – same logic as the long script
    # --------------------------------------------------------------
    # Percentile limits (e.g. 1 % and 99 %)
    low  = pctl_outlier
    high = 100.0 - pctl_outlier

    keep = (
        (E >= np.nanpercentile(E, low)) *
        (N >= np.nanpercentile(N, low)) *
        (U >= np.nanpercentile(U, low)) *
        (E <= np.nanpercentile(E, high)) *
        (N <= np.nanpercentile(N, high)) *
        (U <= np.nanpercentile(U, high))
    )

    # Apply the mask to *all* arrays (including the sigmas)
    lons = lons[keep]
    lats = lats[keep]
    E    = E[keep]
    N    = N[keep]
    U    = U[keep]
    E_sig = E_sig[keep]
    N_sig = N_sig[keep]
    U_sig = U_sig[keep]

    # --------------------------------------------------------------
    # 4️⃣  Return a tidy dictionary
    # --------------------------------------------------------------
    return {
        "lons": lons,
        "lats": lats,
        "E":    E,
        "N":    N,
        "U":    U,
        "E_sig": E_sig,
        "N_sig": N_sig,
        "U_sig": U_sig,
    }


def load_gnss_in_loop(
    gnss_file: str,
    i: int,
    pctl_outlier: float = 1.0,
    ) -> dict:
    """
    Load the GNSS *.vel* file, clip to the coastline bounding box,
    and discard extreme outliers exactly as in the original script.

    Parameters
    ----------
    gnss_file : str
        Path to the ``*.vel`` file.
    coastlines : np.ndarray
        Array loaded from ``coastlines.txt`` – used to define the spatial
        clipping window.
    pctl_outlier : float, optional
        Percentile threshold for outlier removal (default = 1).  Points
        whose East, North **or** Up components lie outside the
        ``[pctl_outlier, 100‑pctl_outlier]`` percentile range are
        discarded.

    Returns
    -------
    dict
        Keys: ``lons``, ``lats``, ``E``, ``N``, ``U``,
        ``E_sig``, ``N_sig``, ``U_sig`` – all NumPy 1‑D arrays that have
        already been clipped and outlier‑filtered.
    """
    # --------------------------------------------------------------
    # 1️⃣  Read the raw file (skip the three header lines)
    # --------------------------------------------------------------
    lons = np.load(gnss_file)['gnss_coords'][:,0]
    lats = np.load(gnss_file)['gnss_coords'][:,1]
    E = np.load(gnss_file)['E_gnss_windowed'][:,i]
    N = np.load(gnss_file)['N_gnss_windowed'][:,i]
    U = np.load(gnss_file)['U_gnss_windowed'][:,i]
    E_sig = np.load(gnss_file)['gnss_E_err']
    N_sig = np.load(gnss_file)['gnss_N_err']
    U_sig = np.load(gnss_file)['gnss_U_err']
    
    
    
    # --------------------------------------------------------------
    # 3️⃣  Outlier removal – same logic as the long script
    # --------------------------------------------------------------
    # Percentile limits (e.g. 1 % and 99 %)
    low  = pctl_outlier
    high = 100.0 - pctl_outlier

    keep = (
        (E >= np.nanpercentile(E, low)) *
        (N >= np.nanpercentile(N, low)) *
        (U >= np.nanpercentile(U, low)) *
        (E <= np.nanpercentile(E, high)) *
        (N <= np.nanpercentile(N, high)) *
        (U <= np.nanpercentile(U, high))
    )

    # Apply the mask to *all* arrays (including the sigmas)
    lons = lons[keep]
    lats = lats[keep]
    E    = E[keep]
    N    = N[keep]
    U    = U[keep]
    E_sig = E_sig[keep]
    N_sig = N_sig[keep]
    U_sig = U_sig[keep]

    # --------------------------------------------------------------
    # 4️⃣  Return a tidy dictionary
    # --------------------------------------------------------------
    return {
        "lons": lons,
        "lats": lats,
        "E":    E,
        "N":    N,
        "U":    U,
        "E_sig": E_sig,
        "N_sig": N_sig,
        "U_sig": U_sig,
    }



def load_insar(folder: str,
               sub_region: bool = False,
               lon_min: float = 20.0,\
               lon_max: float = 25.5,
               lat_min: float = 35.5,
               lat_max: float = 39.5) -> np.ndarray:
    """Stack all InSAR ascii files in *folder* into a (N,9) array.
    
    lon, lat, LOSe, LOSn, LOSu, LOSval,LOSuncertainty,height,FileIndex
    
    
    """
    all_data = np.empty((0, 9))
    for idx, fn in enumerate(sorted(os.listdir(folder))):
        path = os.path.join(folder, fn)
        a = np.loadtxt(path)

        if a.size == 0:
            continue
        if len(a.shape) < 2:               # single point → make 2‑D
            a = a[None, :]

        a = np.hstack([a, idx * np.ones((a.shape[0], 1))])

        # Original heuristic: swap lon/lat if median lat > median lon
        if np.nanmedian(a[:, 1]) < np.nanmedian(a[:, 0]):
            a[:, 0:2] = a[:, 0:2][:, ::-1]

        all_data = np.vstack([all_data, a])

    if sub_region:
        keep = (
            (all_data[:, 0] >= lon_min) * (all_data[:, 0] <= lon_max) *
            (all_data[:, 1] >= lat_min) * (all_data[:, 1] <= lat_max)
        )
        all_data = all_data[keep]

    return all_data



# ['X_asc',
#  'X_desc',
#  'X_asc_err',
#  'X_desc_err',
#  'xyz_los_sc_asc',
#  'xyz_los_sc_desc',
#  't_starts',
#  't_ends']


def load_insar_in_loop(insar_windowed_path: str,
               i: int) -> np.ndarray:
    """Stack all InSAR ascii files in *folder* into a (N,9) array.
    
    lon, lat, LOSe, LOSn, LOSu, LOSval,LOSuncertainty,height,FileIndex
    
    
    """
    X_asc = np.load(insar_windowed_path)['X_asc']
    X_desc = np.load(insar_windowed_path)['X_desc']
    X_asc_err = np.load(insar_windowed_path)['X_asc_err']
    X_desc_err = np.load(insar_windowed_path)['X_desc_err']
    xyz_los_sc_asc = np.load(insar_windowed_path)['xyz_los_sc_asc']
    xyz_los_sc_desc = np.load(insar_windowed_path)['xyz_los_sc_desc']
    
    los_val_asc = X_asc[:,i]
    los_val_desc = X_desc[:,i]
    
    all_data = np.zeros([X_asc.shape[0]+X_desc.shape[0],9])
    
    ## Asc
    all_data[0:X_asc.shape[0],0:2] = xyz_los_sc_asc[:,0:2]
    all_data[0:X_asc.shape[0],2:5] = xyz_los_sc_asc[:,3:6]
    all_data[0:X_asc.shape[0],5] = los_val_asc
    all_data[0:X_asc.shape[0],6] = X_asc_err
    all_data[0:X_asc.shape[0],7] = xyz_los_sc_asc[:,2]
    all_data[0:X_asc.shape[0],8] = xyz_los_sc_asc[:,-1]
    
    ## Desc
    all_data[X_asc.shape[0]:,0:2] = xyz_los_sc_desc[:,0:2]
    all_data[X_asc.shape[0]:,2:5] = xyz_los_sc_desc[:,3:6]
    all_data[X_asc.shape[0]:,5] = los_val_desc
    all_data[X_asc.shape[0]:,6] = X_desc_err
    all_data[X_asc.shape[0]:,7] = xyz_los_sc_desc[:,2]
    all_data[X_asc.shape[0]:,8] = xyz_los_sc_desc[:,-1]
    

    return all_data


# --------------------------------------------------------------
# 2️⃣  Geometry helpers
# --------------------------------------------------------------
def make_squares(x,y,sq_size_x,sq_size_y,buffer):
    x_min = np.nanmin(x)-buffer*(np.nanmax(x)-np.nanmin(x))
    x_max = np.nanmax(x)+buffer*(np.nanmax(x)-np.nanmin(x))

    y_min = np.nanmin(y)-buffer*(np.nanmax(y)-np.nanmin(y))
    y_max = np.nanmax(y)+buffer*(np.nanmax(y)-np.nanmin(y))


    xi = np.arange(x_min,x_max,sq_size_x)
    yi = np.arange(y_min,y_max,sq_size_y)

    sq_bounds = np.zeros([np.multiply(xi.size,yi.size),2,5])
    X,Y = np.meshgrid(xi,yi)
    X = X.ravel()
    Y = Y.ravel()
    xy_1 = np.hstack([X[:,None],Y[:,None]])
    xy_2 = xy_1.copy()
    xy_3 = xy_1.copy()
    xy_4 = xy_1.copy()

    xy_2[:,0] = xy_2[:,0]+sq_size_x
    xy_3[:,0] = xy_3[:,0]+sq_size_x
    xy_3[:,1] = xy_3[:,1]+sq_size_y
    xy_4[:,1] = xy_4[:,1]+sq_size_y


    sq_bounds[:,:,0] = xy_1
    sq_bounds[:,:,1] = xy_2
    sq_bounds[:,:,2] = xy_3
    sq_bounds[:,:,3] = xy_4
    sq_bounds[:,:,4] = xy_1
    
    xy_cen = xy_1.copy()#
    xy_cen[:,0] = xy_cen[:,0] + 0.5*sq_size_x
    xy_cen[:,1] = xy_cen[:,1] + 0.5*sq_size_y

    
    return sq_bounds, xy_cen
    


# --------------------------------------------------------------
# 3️⃣  GNSS interpolation onto square centres
# --------------------------------------------------------------
def interpolate_gnss(
    gnss: dict,
    xy_cen: np.ndarray,
    method: str = "linear",
    over_hang: float = 0.0,
) -> dict:
    """
    interpolating the GNSS velocities
   
    """

    # --------------------------------------------------------------
    # 1️⃣  Determine the allowed geographic envelope
    # --------------------------------------------------------------
    lon_min, lon_max = xy_cen[:, 0].min(), xy_cen[:, 0].max()
    lat_min, lat_max = xy_cen[:, 1].min(), xy_cen[:, 1].max()

    lon_range = lon_max - lon_min
    lat_range = lat_max - lat_min

    # Extend the envelope by the requested over‑hang fraction
    lon_lo = lon_min - over_hang * lon_range
    lon_hi = lon_max + over_hang * lon_range
    lat_lo = lat_min - over_hang * lat_range
    lat_hi = lat_max + over_hang * lat_range

    # --------------------------------------------------------------
    # 2️⃣  Filter GNSS stations that fall outside the extended envelope
    # --------------------------------------------------------------
    keep = (
        (gnss["lons"] >= lon_lo) * (gnss["lons"] <= lon_hi) *
        (gnss["lats"] >= lat_lo) * (gnss["lats"] <= lat_hi)
    )

    # If nothing survives the filter, fall back to using all stations
    # (otherwise ``griddata`` would raise an error).
    if not np.any(keep):
        # You could raise an informative exception instead; here we keep the
        # original behaviour by using the full set.
        filtered_pts   = np.column_stack((gnss["lons"], gnss["lats"]))
        filtered_data = {k: v for k, v in gnss.items()}
    else:
        filtered_pts   = np.column_stack((gnss["lons"][keep], gnss["lats"][keep]))
        filtered_data = {k: v[keep] for k, v in gnss.items()}

    # --------------------------------------------------------------
    # 3️⃣  Perform the actual interpolation
    # --------------------------------------------------------------
    out = {}
    for comp in ["E", "N", "U"]:
        out[comp] = griddata(filtered_pts, filtered_data[comp], xy_cen, method=method)

    for comp in ["E_sig", "N_sig", "U_sig"]:
        out[comp] = griddata(filtered_pts, filtered_data[comp], xy_cen, method=method)

    return out

def get_distance_to_closest_gnss(gnss: dict,xy_cen: np.ndarray):
    closest_gnss = np.zeros(xy_cen.shape[0])
    for i in range(closest_gnss.size):
        x_dist = xy_cen[i,0]-gnss['lons']
        y_dist = xy_cen[i,1]-gnss['lats']
        
        closest_gnss[i] = ((x_dist**2+y_dist**2)**0.5).min()
    return closest_gnss
    
def remove_empty_locations(\
    xy_cen, sq_bounds,gnss_interp,closest_gnss):
    
    nan_pts = np.isnan(gnss_interp['E']+\
                       gnss_interp['N']+\
                       gnss_interp['U'])
    sq_bounds = sq_bounds[nan_pts==False]
    xy_cen = xy_cen[nan_pts==False]
    gnss_interp['E'] = gnss_interp['E'][nan_pts==False]
    gnss_interp['N'] = gnss_interp['N'][nan_pts==False]
    gnss_interp['U'] = gnss_interp['U'][nan_pts==False]

    gnss_interp['E_sig'] = gnss_interp['E_sig'][nan_pts==False]
    gnss_interp['N_sig'] = gnss_interp['N_sig'][nan_pts==False]
    gnss_interp['U_sig'] = gnss_interp['U_sig'][nan_pts==False]

    closest_gnss = closest_gnss[nan_pts==False]
    
    
    return xy_cen, sq_bounds,gnss_interp,closest_gnss
    
    
    
def getting_design_matrix_portions(sq_bounds,xy_cen,insar,gnss_interp,\
                closest_gnss,SQ_SIZE_DEG,DISTANCE_WEIGHT_MIN,\
                    WEIGHTS_INSAR_GNSS_LAPL,number_insar_scenes):
    
    float_type = 'float32'
    
    G_los_all = []
    G_poly_all = []
    d_all = []## d of insar
    d_err_all = [] # d_err of insar
    scene_d_all = []
    loc_d_all = []
    sq_i_all = []

    for i in range(sq_bounds.shape[0]):
        print('square',str(i+1),' of ',str(sq_bounds.shape[0]))
        MY_POLY = Path(sq_bounds[i].T)
        inside = MY_POLY.contains_points(insar[:,0:2])
        pos2_and_constant = np.append(xy_cen[i,:],1)
        #print(inside.sum())
        if inside.sum()>0:
            hh = np.nanmedian(insar[inside,-2])
            pos_and_constant = np.append(pos2_and_constant,hh)
            subset = insar[inside,:]
            unq_scenes = np.unique(subset[:,-1])
            #print(unq_scenes)
            G_los_new = np.array([]).reshape(0,3)
            G_poly_new = np.array([]).reshape(0,4)## contains also DEM in final column
            d_new = np.array([])### d of the insar
            d_err_new = np.array([])### d_err of the insar
            scene_new = np.array([])
            for j in range(len(unq_scenes)):
                G_los_new = np.vstack([G_los_new,\
                        np.nanmean(subset[subset[:,-1]==unq_scenes[j],2:5],\
                                   axis=0)])
                G_poly_new = np.vstack([G_poly_new,pos_and_constant[None,:]])
                d_new = np.append(d_new,\
                        np.nanmedian(subset[subset[:,-1]==unq_scenes[j],5],\
                           axis=0))
                d_err_new = np.append(d_err_new,\
                        np.nanmedian(subset[subset[:,-1]==unq_scenes[j],6],\
                           axis=0))
                scene_new = np.append(scene_new,unq_scenes[j])
            
            if G_los_new.shape[0]>1:
                pos_e = np.sum(G_los_new[:,0]>0)
                neg_e = np.sum(G_los_new[:,0]<0)
                if (pos_e>0)*(neg_e>0)==True:
                    print('both sided coverage')
                    ### updating lists
                    G_los_all.append(G_los_new)
                    G_poly_all.append(G_poly_new)
                    d_all.append(d_new)
                    d_err_all.append(d_err_new)
                    scene_d_all.append(scene_new)
                    loc_d_all.append(pos_and_constant[0:2])
                    sq_i_all.append(i)



    ### G_vel and G_poly of the design matrix will have certain shapes depending                
    ### on how many locations we are evaluating velocity

    d = np.array([])### first making d for insar
    d_err = np.array([])### first making d for insar

    for i in range(len(d_all)):
        dd = np.array(d_all[i])
        d = np.append(d,dd)
        dd_err = np.array(d_err_all[i])
        d_err = np.append(d_err,dd_err)
        
        
    d3 = np.array([])### now making the d for the interpolated GNSS
    d3_sig = np.array([])
    d_dists = np.array([])
    for i in range(len(sq_i_all)):
        enu = np.array([gnss_interp['E'][sq_i_all[i]],\
                        gnss_interp['N'][sq_i_all[i]],\
                        gnss_interp['U'][sq_i_all[i]]])
        d3 = np.append(d3,enu)
        
        enu_sig = np.array([gnss_interp['E_sig'][sq_i_all[i]],\
                        gnss_interp['N_sig'][sq_i_all[i]],\
                        gnss_interp['U_sig'][sq_i_all[i]]])
        d3_sig = np.append(d3_sig,enu_sig)
        
        d_dists = np.append(d_dists,closest_gnss[sq_i_all[i]])
    d3_dists = np.zeros(3*d_dists.size)
    d3_dists[0::3] = d_dists.copy()
    d3_dists[1::3] = d_dists.copy()
    d3_dists[2::3] = d_dists.copy()
        
        
        
    scenes = np.array([])
    for i in range(len(scene_d_all)):
        ss = np.array(scene_d_all[i])
        scenes = np.append(scenes,ss)
    
        
    xy_data = np.array([])
    for i in range(len(d_all)):
        for j in range(d_all[i].size):
            xy_data = np.append(xy_data,loc_d_all[i])
    xy_data = np.hstack([xy_data[0::2][:,None],xy_data[1::2][:,None]])


    #### Making parts of the design matrix
    G_vel = np.zeros([len(d),3*len(loc_d_all)],dtype=float_type)### for the insar
    G_poly = np.zeros([len(d),4*number_insar_scenes],dtype=float_type)
    G_gnss = np.zeros([len(d3),3*len(loc_d_all)],dtype=float_type)

    target_for_poly_inv = np.zeros([len(d),1],dtype=float_type)## also the target for the initial inversion to find the initial model params for the poly and DEM terms

    #### Filling in G_vel
    pp = 0

    for i in range(len(d_all)):
        
        ### Filling G_vel
        G_list = G_los_all[i]
        G_vel[pp:pp+G_list.shape[0],(3*i):(3*i)+3] = G_list
        
        ### filling target here for the poly+dem initialization
        enu = np.array([gnss_interp['E'][sq_i_all[i]],\
                        gnss_interp['N'][sq_i_all[i]],\
                        gnss_interp['U'][sq_i_all[i]]])
        target_for_poly_inv[pp:pp+G_list.shape[0]] = \
                            np.matmul(G_list,-1*enu[:,None])
        
        ### updating pp
        pp+=G_list.shape[0]
        

    #### Filling in G_gnss
    pp = 0
    for i in range(len(d_all)):
        G_list = np.eye(3)
        G_gnss[pp:pp+G_list.shape[0],(3*i):(3*i)+3] = G_list
        pp+=G_list.shape[0]

    #### Filling in G_poly
    pp = 0
    for i in range(len(d_all)):
        G_list = G_poly_all[i]
        for j in range(G_list.shape[0]):
            qq = int(scene_d_all[i][j])
            G_poly[pp:(pp+1),(4*qq):(4*qq)+4] = G_list[j,:]
            pp+=1

    #### Removing the polynomial & DEM terms for scenes that are completely unused
    G_poly = G_poly[:,np.abs(G_poly).sum(axis=0)>0]


    #### Scaling G_poly [for better gradient descent]
    G_poly_scaled = G_poly.copy()
    scale_cols = [0,1,3]## not scaling the constant shift (ones column)
    scale_vals = []
    for j in range(len(scale_cols)):
        jj = scale_cols[j]
        scale_vals.append(np.nanmax(np.abs(G_poly_scaled[:,jj::4])))
        G_poly_scaled[:,jj::4] = G_poly_scaled[:,jj::4]/ \
                    np.nanmax(np.abs(G_poly_scaled[:,jj::4]))



    #### Making a Laplacian
    L = np.zeros([len(loc_d_all),len(loc_d_all)],dtype=float_type)
    x_loc = np.array(loc_d_all)[:,0]
    y_loc = np.array(loc_d_all)[:,1]

    for i in range(L.shape[0]):
        x_dist = x_loc[i]-x_loc
        y_dist = y_loc[i]-y_loc
        p_dist = (x_dist**2+y_dist**2)**0.5
        L[i,:] = p_dist

    L[L>np.sqrt(2*(SQ_SIZE_DEG**2))] = 0
    L[L>0] = 1

    L_minus_ones = -1*np.eye(L.shape[0],dtype=float_type)
    L_minus_ones = L_minus_ones[np.sum(L,axis=1)>0,:]
    
    debug = 'yes'
    if debug=='yes':
        to_disp = np.sum(np.sum(L,axis=1)<=0)
        to_disp = 'Number of surface points without laplacian = '+str(to_disp)
        print(to_disp)
    L = L[np.sum(L,axis=1)>0,:]
    L = np.divide(L,np.tile(np.sum(L,axis=1)[:,None],(1,L.shape[1])))
    L = L+L_minus_ones

    L3 = np.zeros([3*L.shape[0],3*L.shape[1]],dtype=float_type)
    for i in range(L.shape[0]):
        L3[3*i,0::3] = L[i,:]
        L3[3*i+1,1::3] = L[i,:]
        L3[3*i+2,2::3] = L[i,:]

    ###############################################################################
    #######  BUILDING G, y, AND SETTING WEIGHTING VECTOR (TO APPLY TO PREDICTION)
    ###############################################################################


    ## constructing y and y_err
    y = np.zeros(G_vel.shape[0]+G_gnss.shape[0]+L3.shape[0],dtype=float_type)
    y[0:G_vel.shape[0]] = d
    y[G_vel.shape[0]:G_vel.shape[0]+G_gnss.shape[0]] = d3

    w_err = np.ones(y.shape)
    w_err[0:G_vel.shape[0]] = 1/d_err
    w_err[G_vel.shape[0]:G_vel.shape[0]+G_gnss.shape[0]] = 1/d3_sig

    ## constructing distance weighting
    w_d3_dists = np.interp(-1*d3_dists,np.array([-1*d3_dists.max(),-1*d3_dists.min()]),\
              np.array([DISTANCE_WEIGHT_MIN,1]))
    w_gnss_dists = np.ones(y.shape)
    w_gnss_dists[G_vel.shape[0]:G_vel.shape[0]+G_gnss.shape[0]] = w_d3_dists

    ### Constructing G
    G = np.zeros([G_vel.shape[0]+G_gnss.shape[0]+L3.shape[0],\
                      G_vel.shape[1]+G_poly.shape[1]],dtype=float_type)
        
    G[0:G_vel.shape[0],0:G_vel.shape[1]] = G_vel
    G[0:G_vel.shape[0],G_vel.shape[1]:] = G_poly_scaled### using scaled version
    G[G_vel.shape[0]:G_vel.shape[0]+G_gnss.shape[0],0:G_vel.shape[1]] = G_gnss
    G[G_vel.shape[0]+G_gnss.shape[0]:,0:G_vel.shape[1]] = L3   
    
    ### making the weighting vector for balancing insar:GPS:smoothing
    w_balance = np.zeros(G_vel.shape[0]+G_gnss.shape[0]+L3.shape[0])
    w_balance[0:G_vel.shape[0]] = WEIGHTS_INSAR_GNSS_LAPL[0]
    w_balance[G_vel.shape[0]:G_vel.shape[0]+G_gnss.shape[0]] = WEIGHTS_INSAR_GNSS_LAPL[1]
    w_balance[G_vel.shape[0]+G_gnss.shape[0]:] = WEIGHTS_INSAR_GNSS_LAPL[2]

    ### Finalizing w as the multiplication of:
    #     w_err (weighting of insar and gps reported errors),
    #     w_gps_dists (lower weighting for points further away from gps stations),
    #     w_balance (weighting balance of insar:gps:lap_smoothing)
    w = w_err*w_gnss_dists*w_balance
    
    ## outputting
    ## G, y, w
    
    ## Converting loc_d_all into a numpy array (important later for saving npz)
    loc_d_all = np.array(loc_d_all)
    
    return G, G_poly, y, w, loc_d_all


def get_n_scenes_and_indices_and_ADflag(G,G_poly):
    
    ## getting number of scenes and the correspondning scene number of each downsaampled InSAR data point
    a = G_poly[:,2::4]
    ii = np.array([np.arange(a.shape[1])[a[j,:]==1][0] for j in range(a.shape[0])])
    n_scenes = a.shape[1]
    
    ## Getting the ascending and descending flag for each downsampled InSAR data point
    G_los_e = G[0:G_poly.shape[0],:(-G_poly.shape[1])][:,0::3]
    AD_flag = np.ones(G_los_e.shape[0])
    AD_flag[G_los_e.sum(axis=1)>0] = -1## -1 is descending
    
    ## getting number of surface points that are modelled
    n_surface_pts = G_los_e.shape[1]

    return n_scenes,ii,AD_flag,n_surface_pts

def test_plot_scenes(G_poly,n_scenes,AD_flag,ii):
    fig = plt.figure()
    ax0 = fig.add_subplot(1,2,1)
    ax1 = fig.add_subplot(1,2,2)

    ax0.set_title('ascending')
    ax1.set_title('descending')

    for i in range(n_scenes):
        
        if AD_flag[ii==i].sum() > 0:
            ax0.plot(G_poly[ii==i,(4*i):(4*i+2)][:,0],\
                      G_poly[ii==i,(4*i):(4*i+2)][:,1],'x')
        else:
            ax1.plot(G_poly[ii==i,(4*i):(4*i+2)][:,0],\
                  G_poly[ii==i,(4*i):(4*i+2)][:,1],'x')
                


def get_1st_order_ramp_by_subswath(G,G_poly,m_best,ii,i):
    
    G_ramp = G[0:G_poly.shape[0],-G_poly.shape[1]:]
    G_ramp = G_ramp[:,(np.arange(G_ramp.shape[1])%4)<3]
    
    G_llh = G_poly[:,(np.arange(G_poly.shape[1])%4)<3]
    
    m_ramp = m_best[-G_poly.shape[1]:].ravel()
    m_ramp = m_ramp[(np.arange(m_ramp.size)%4)<3]
    
    p_ramp = np.matmul(G_ramp,m_ramp)
    
    
    lo,la = G_llh[ii==i,(3*i):(3*i+2)][:,0],G_llh[ii==i,(3*i):(3*i+2)][:,1]
    
    ramp = p_ramp[ii==i]
    
    return lo,la,ramp

def get_hgt_correction_by_subswath(G,G_poly,m_best,ii,i):
    
    G_hgt = G[0:G_poly.shape[0],-G_poly.shape[1]:]
    G_hgt = G_hgt[:,(np.arange(G_hgt.shape[1])%4)==3]
    G_llh = G_poly[:,(np.arange(G_poly.shape[1])%4)<3]
    
    m_hgt = m_best[-G_poly.shape[1]:].ravel()
    m_hgt = m_hgt[(np.arange(m_hgt.size)%4)==3]
    
    p_hgt = np.matmul(G_hgt,m_hgt)
    
    
    lo,la = G_llh[ii==i,(3*i):(3*i+2)][:,0],G_llh[ii==i,(3*i):(3*i+2)][:,1]
    
    hgt = p_hgt[ii==i]
    
    return lo,la,hgt





def out_plot_ref_hgt(G,G_poly,n_scenes,AD_flag,ii,m_best,y):
    
    
    y_targ = y[0:G_poly.shape[0]]
    y_rfh = np.matmul(G[0:G_poly.shape[0],-G_poly.shape[1]:],\
                    m_best[-G_poly.shape[1]:]).ravel()
        
    
    plt.figure();
    plt.plot(y_targ)
    plt.plot(y_targ-y_rfh)
    
    plt.plot(y_rfh)
    
     

    # plotting
    smul = 5
    vmm = np.nanpercentile(np.abs(np.append(y_targ,(y_targ-y_rfh))),90)
    
        
    ### ASCENDING
    fig = plt.figure()
    ax1 = fig.add_subplot(1,3,1)
    ax2 = fig.add_subplot(1,3,2)
    ax3 = fig.add_subplot(1,3,3)
    ax1.set_title('ascending before R.F. & topo. crxns')
    ax2.set_title('ascending after R.F. & topo. crxns')
    ax3.set_title('R.F. & topo. crxns')
    for i in range(n_scenes):
        if AD_flag[ii==i].sum() > 0:
            lons = G_poly[ii==i,(4*i):(4*i+2)][:,0]
            lats = G_poly[ii==i,(4*i):(4*i+2)][:,1]
            # ha_d = ax1.scatter(lons,lats,\
            #                    smul*np.ones(lons.size),\
            #             y_targ[ii==i],vmin=-vmm,vmax=vmm,cmap='bwr')
            # ha_p = ax2.scatter(lons,lats,\
            #                    smul*np.ones(lons.size),\
            #             (y_targ-y_rfh)[ii==i],vmin=-vmm,vmax=vmm,cmap='bwr')
            # ha_c = ax3.scatter(lons,lats,\
            #                    smul*np.ones(lons.size),\
            #             y_rfh[ii==i],vmin=-vmm,vmax=vmm,cmap='bwr')
            ha_d = ax1.scatter(lons,lats,\
                                smul*np.ones(lons.size),\
                        y_targ[ii==i])
            ha_p = ax2.scatter(lons,lats,\
                               smul*np.ones(lons.size),\
                        (y_targ-y_rfh)[ii==i])
            ha_c = ax3.scatter(lons,lats,\
                               smul*np.ones(lons.size),\
                        y_rfh[ii==i])
    ax1.axis('equal');ax2.axis('equal');ax3.axis('equal')
        
    ## DESCENDING
    fig = plt.figure()
    ax1 = fig.add_subplot(1,3,1)
    ax2 = fig.add_subplot(1,3,2)
    ax3 = fig.add_subplot(1,3,3)
    ax1.set_title('descending before R.F. & topo. crxns')
    ax2.set_title('descending after R.F. & topo. crxns')
    ax3.set_title('R.F. & topo. crxns')
    for i in range(n_scenes):
        if AD_flag[ii==i].sum() < 0:
            lons = G_poly[ii==i,(4*i):(4*i+2)][:,0]
            lats = G_poly[ii==i,(4*i):(4*i+2)][:,1]
            ha_d = ax1.scatter(lons,lats,\
                               smul*np.ones(lons.size),\
                        y_targ[ii==i])
            ha_p = ax2.scatter(lons,lats,\
                               smul*np.ones(lons.size),\
                        (y_targ-y_rfh)[ii==i])
            ha_c = ax3.scatter(lons,lats,\
                               smul*np.ones(lons.size),\
                        y_rfh[ii==i])
    ax1.axis('equal');ax2.axis('equal');ax3.axis('equal')
                
    
    
def plot_gnss_vecs_interp_and_pred(m_best,y,G_poly,loc_d_all,qmulH,qmulV):
    
    d3 = y[G_poly.shape[0]:G_poly.shape[0]+(3*len(loc_d_all))]
    model_vels = m_best[0:d3.size,0]
    
    
    ### Horizontals first
    
    fig = plt.figure()
    ax1 = fig.add_subplot(1,2,1)
    ax2 = fig.add_subplot(1,2,2)
    

    ax1.quiver(np.array(loc_d_all)[:,0],np.array(loc_d_all)[:,1],\
                      d3[0::3],\
                      d3[1::3],\
                          scale=qmulH,\
                      color='k',label='Interpolated GNSS vels')
    ax1.axis('equal')
    ax1.legend()
    

    ax2.quiver(np.array(loc_d_all)[:,0],np.array(loc_d_all)[:,1],\
                      model_vels[0::3],\
                      model_vels[1::3],\
                      scale=qmulH,\
                          color='r',label='Inverted vels')
    ax2.axis('equal')
    ax2.legend()
    
    
    ### Verticals second
    
    fig = plt.figure()
    ax1 = fig.add_subplot(1,2,1)
    ax2 = fig.add_subplot(1,2,2)
    

    ax1.quiver(np.array(loc_d_all)[:,0],np.array(loc_d_all)[:,1],\
                      0*d3[0::3],\
                      d3[2::3],\
                          scale=qmulV,\
                      color='k',label='Interpolated GNSS vels')
    ax1.axis('equal')
    ax1.legend()
    

    ax2.quiver(np.array(loc_d_all)[:,0],np.array(loc_d_all)[:,1],\
                      0*model_vels[0::3],\
                      model_vels[2::3],\
                      scale=qmulV,\
                          color='r',label='Inverted vels')
    ax2.axis('equal')
    ax2.legend()
    
    
    ### Resids horizontal second
    
    fig = plt.figure()
    ax1 = fig.add_subplot(1,2,1)
    ax2 = fig.add_subplot(1,2,2)
    

    ax1.quiver(np.array(loc_d_all)[:,0],np.array(loc_d_all)[:,1],\
                      model_vels[0::3]-d3[0::3],\
                      model_vels[1::3]-d3[1::3],\
                          scale=qmulV,\
                      color='k',label='pred. - data horiz.')
    ax1.axis('equal')
    ax1.legend()
    

    ax2.quiver(np.array(loc_d_all)[:,0],np.array(loc_d_all)[:,1],\
                      0*model_vels[0::3],\
                      model_vels[2::3] - d3[2::3],\
                      scale=qmulV,\
                          color='r',label='pred. - data vert')
    ax2.axis('equal')
    ax2.legend()
    


################################################################################################################################################
################################################################################################################################################################################################
####################################################################################
################################################################################################################################################

    
def do_optimization(G,y,w,MAX_ITERS,\
                         LR,\
                    MIN_FRAC_IMPROVE,\
                        PATIENCE):
    
    float_type = 'float32'
    
    loss_type = 'mse'
    
    options = {}
    options['max_its'] = MAX_ITERS
    options['opt'] = tf.keras.optimizers.Adam()
    options['opt'].learning_rate = LR # setting the learning rate
    options['min_frac_improvement'] = MIN_FRAC_IMPROVE
    options['chances'] = PATIENCE
    
    
    
    
    # ### Setting up the optimization
    
    ## Initializing the model vector velocity values to equal the interpolated gnss
    m_init = np.random.randn(G.shape[1],1)
    
    
    m = tf.Variable(m_init.astype(float_type))
    G = tf.convert_to_tensor(G.astype(float_type))
    y = tf.convert_to_tensor(y.astype(float_type))
    
    ### Cost functions and output model generation
    
    if loss_type == 'mse':
        def cost_for_descent():
            pred = tf.matmul(G,m)
            misfit = y[:,None]-pred
            w_misfit = tf.multiply(misfit,w[:,None])
            
            return tf.reduce_mean(tf.square(w_misfit))
        
        def cost(m):
            pred = tf.matmul(G,m)
            misfit = y[:,None]-pred
            w_misfit = tf.multiply(misfit,w[:,None])
            
            return tf.reduce_mean(tf.square(w_misfit))
        
        def output_model(m):
            pred = tf.matmul(G,m).numpy()
            return pred
    
    if loss_type == 'mae':
        def cost_for_descent():
            pred = tf.matmul(G,m)
            misfit = tf.abs(y[:,None]-pred)
            w_misfit = tf.multiply(misfit,w[:,None])
            
            return tf.reduce_mean(w_misfit)
        
        def cost(m):
            pred = tf.matmul(G,m)
            misfit = tf.abs(y[:,None]-pred)
            w_misfit = tf.multiply(misfit,w[:,None])
            
            return tf.reduce_mean(w_misfit)
        
        def output_model(m):
            pred = tf.matmul(G,m).numpy()
            return pred
    
    cost(m)
    
    # ############################################################################
    # ### Iterating through 
        
    i = 0
    
    current_lowest_cost = cost(m).numpy()
    m_best = m.numpy()
    
    carry_on = 1
    no_improvement_count = 0
    while (i < options['max_its'])*(carry_on==1)==True:
        i+=1
        with tf.GradientTape() as tape:
            loss = cost_for_descent()
        gradients = tape.gradient(loss, [m])
        options['opt'].apply_gradients(zip(gradients, [m]))
        new_cost = cost(m).numpy()
        frac_improvement = 1-(new_cost/current_lowest_cost)
        
        
        
        if (frac_improvement < options['min_frac_improvement'])+\
            (new_cost>current_lowest_cost) > 0:
            no_improvement_count+=1
        if (new_cost < current_lowest_cost)*(frac_improvement > options['min_frac_improvement'])==True:
            current_lowest_cost = new_cost
            m_best = m.numpy()
            
            no_improvement_count = 0
        if no_improvement_count >= options['chances']:
            carry_on = 0
        
        print(i,new_cost,current_lowest_cost)
    
    return m_best


