'''
Copyright © 2020 Paul Serra, Peter Grenfell, Ondrej cierny

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
The Software is provided “as is”, without warranty of any kind, express or implied, including but not limited to the warranties of merchantability, fitness for a particular purpose and noninfringement. In no event shall the authors or copyright holders be liable for any claim, damages or other liability, whether in an action of contract, tort or otherwise, arising from, out of or in connection with the software or the use or other dealings in the Software.
'''

#----------------------------------------------------------
# Imports
from dataclasses import dataclass

import numpy as np
import mpmath as mp
import scipy.special as scsp
import scipy.optimize as scop
import scipy.integrate as scin
import scipy.interpolate as scit

mp.mp.dps = 300

#----------------------------------------------------------
# Constants
qe = 1.60217662e-19 # charge of an electron, C (A.s)
kb = 1.38064852e-23 # Boltzmann, J/K
hp = 6.62607004e-34 # Planck, J.s
c  = 299.792458e6   # Speed of light, m/s
T  = 298.15         # Temperature of electronics, K
Re = 6378e3         # Earth radius, m
mu = 3.986004418e14 # Standard gravitational parameter, m3/s2
we = 7.292115e-5    # Earth rotation, radians/seconds

earth_rotation = 7.292115e-5 # Earth angular speed, radians by seconds

min_log = 1e-30

#----------------------------------------------------------
# Helpers
def degrees(a): return a*180/np.pi
def radians(a): return a*np.pi/180

def fwhw_to_radius1e2(fwhm):
    return fwhm/np.sqrt(2*np.log(2))
def fwhw_to_diam1e2(fwhm):
    return 2*fwhm/np.sqrt(2*np.log(2))
def radius1e2_to_fwhw(radius1e2):
    return np.sqrt(2*np.log(2))*radius1e2
def diam1e2_to_fwhw(diam1e2):
    import warnings
    warnings.warn("Was incorrect", UserWarning)
    return np.sqrt(2*np.log(2))*diam1e2/2

def angular_wave_number(vlambda):return 2*np.pi/vlambda

def extend_integ_axis(arrays,integ_var):
    for ar in arrays:
        ar = ar[..., np.newaxis]
    arl = np.broadcast_arrays(integ_var,h)
    return arl[1:]
    
mpin    = np.frompyfunc(mp.mpf,1,1)
gamma   = np.frompyfunc(mp.gamma,1,1)
besselk = np.frompyfunc(mp.besselk,2,1)
hyp1F2  = np.frompyfunc(mp.hyp1f2,4,1)
mpexp   = np.frompyfunc(mp.exp,1,1)
mpsin   = np.frompyfunc(mp.sin,1,1)
mpout   = np.frompyfunc(float,1,1)

def beam_radius(W_0,G_Theta,G_Lambda):
    return W_0/np.sqrt(G_Theta**2 + G_Lambda**2)
    
def apply_min(x):
    return x #(x>min_log)*x + (x<=min_log)*min_log

def filter_maximum(wi, wc, n):
    # Smooth maximum based on the transfer function of order n butterworth filter 
    w = wi/wc
    ratio = 1 / np.sqrt(1 + w**(2*n))
    if n == 1: return wi*ratio
    else: return wi*ratio + wc*(1-ratio)
    
#----------------------------------------------------------
# Link Geometry

def slant_range(h_0,H,zenith,Re):
    '''Slant range for a spacecraft, per appendix A
    h_0: Station altitude above atmosphere 0 ref, in m
    H: spacecraft altitude above atmosphere 0 ref, in m
    Re: distance from geotcenter to atmosphere 0 ref, in m
    zenith: ground station zenith angle in radians'''
    h_0 = h_0 + Re
    H = H + Re
    return np.sqrt( (h_0*np.cos(zenith))**2 + H**2 - h_0**2 ) - h_0*np.cos(zenith)
    
def earth_centered_intertial_to_latitude_longitude(latitude,longitude,thetaE,x,y,z):
    '''Peter Grenfell'''

    ctE = np.cos(thetaE);    stE = np.sin(thetaE)
    cph = np.cos(latitude);  sph = np.sin(latitude)
    cla = np.cos(longitude); sla = np.sin(longitude)
    
    tx =  cla*cph*x + sla*cph*y + sph*z
    ty =     -sla*x +     cla*y
    tz = -cla*sph*x - sla*sph*y + cph*z
    
    x =  ctE*tx + stE*ty
    y = -stE*tx + ctE*ty
    z = tz
    
    return x,y,z
    

def pass_azimuth_elevation_and_time(latitude,longitude,altitude,inclination,min_zenith,max_zenith,npts,mu,Re,we):
    '''Peter Grenfell
    latitude,longitude
    orbit_altitude
    min_zenith
    Re: distance from geotcenter to atmosphere 0 ref, in m'''
    
    #Slant range at min zenith (max elevation)
    sr_min = slant_range(0,altitude,min_zenith,Re)
    
    #Slant range at max zenith (min elevation)
    sr_max = slant_range(0,altitude,max_zenith,Re)
    
    def law_of_cosines(a,b,c):
        #law of cosines, return angle, c is the far side
        return np.arccos( (a**2+b**2-c**2)/(2*a*b) )
    
    #Top of pass in earth centered referential, at OGS lat/long
    x = altitude*np.sin(min_zenith)*np.cos(inclination)
    y = altitude*np.sin(min_zenith)*np.sin(inclination)
    h = Re + altitude*np.cos(min_zenith)
    
    # Angle of OGS from orbit plan at geocenter.
    orbit_plan_angle_geocenter = law_of_cosines(Re,Re+altitude,sr_min)
    
    # Angle of the horizon at geocenter from vertical (zentith = 0), in corbit plane.
    horizon_angle_in_plane_geocenter = law_of_cosines(Re,Re+altitude,sr_max)
    
    # Angle of horizon our of orbit plane, using spherical pythagorean theorem. 
    horizon_angle_geocenter = np.arccos( np.cos(horizon_angle_in_plane_geocenter) / np.cos(orbit_plan_angle_geocenter) )
    
    # Orbit periode
    T_orbit = 2*np.pi*np.sqrt( (altitude+Re)**3/mu )
    
    # time to the horizon from vertical (zentith = 0)
    t_horizon = horizon_angle_geocenter*T_orbit/(2*np.pi)
    
    # Timescale
    t = np.linspace(-t_horizon,t_horizon,npts)
    
    # Orbit phase
    sat_phase = 2*np.pi*t/T_orbit
    
    #Top of pass in earth centered inertial
    #x,y,z = earth_centered_intertial_to_latitude_longitude(-latitude,-longitude,0,x=h,y=x,z=y)
    
    # Circular equatorial orbit
    x_orbit = (Re + altitude)*np.cos(sat_phase)
    y_orbit = (Re + altitude)*np.sin(sat_phase)
    z_orbit = 0
    
    # offset from OGS, rotation arround y axis
    coff = np.cos(orbit_plan_angle_geocenter)
    soff = np.sin(orbit_plan_angle_geocenter)
    x_off =  coff*x_orbit
    y_off =  y_orbit
    z_off =  soff*x_orbit
    
    # Adding inclnation, rotation arround x axis
    cinc = np.cos(inclination)
    sinc = np.sin(inclination)
    x_inc = x_off
    y_inc =  cinc*y_off + sinc*z_off
    z_inc = -sinc*y_off + cinc*z_off
   
    # Putting it on top off OGS at t0
    x, y, z  = earth_centered_intertial_to_latitude_longitude(latitude,longitude,0,x_inc,y_inc,z_inc)
    
    # OGS coordinates
    x0,y0,z0 = earth_centered_intertial_to_latitude_longitude(latitude,longitude,we*t,Re,0,0)
    x0,y0,z0 = np.broadcast_arrays(x0,y0,z0)
    ogs = np.array([x0,y0,z0]).transpose()
    
    if 0:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
    
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(x,y,z)
        ax.scatter(x0,y0,z0)
        ax.scatter(0,0,0)
    
    # Sat vector from OGS 
    xs = x-x0
    ys = y-y0
    zs = z-z0
    ns = np.sqrt(xs**2 + ys**2 + zs**2)
    
    # satelite unit vector
    sat = np.array([xs/ns,ys/ns,zs/ns]).transpose()
    
    # Zentih angle at OGS
    zenith = np.arccos((x0*xs + y0*ys + z0*zs)/ns/Re)
    
    # Sat unit vector in OGS horizontal plane
    sat_horizontal = np.cross(ogs,sat)/Re #90 deg away
    
    # East vector at OGS
    east = np.cross([0,0,1],ogs)/Re
    
    # North vector at OGS
    north = np.cross(ogs,east)/Re
    
    def dot_2D(a,b):
        return a[:,0]*b[:,0] + a[:,1]*b[:,1] + a[:,2]*b[:,2]
    
    cos_east  = dot_2D(sat_horizontal,east)
    cos_north = dot_2D(sat_horizontal,north)
    
    # Azimuth angle at OGS
    azimuth = np.arctan2(cos_north,-cos_east)
    
    #on top of lat/long = 0
    #+z
    #^
    #|
    #O->+y
    #+x
    
    
    return t,zenith,azimuth
    
#----------------------------------------------------------
# Link budget functions
#----------------------------------------------------------

def path_loss_gaussian(beam_radius, wavelength, distance, rx_diameter, pointing_error=0, M2=1.0):
    # From Matlab linkbudget, author O cierny / P serra
    '''Calculates path loss given a Gaussian beam, and an Rx aperture at a
    specific distance. Assumes normalized input power, returns dB loss.
    All units in meters / radians.
    beam_radius: 1/e^2 radius of the beam at Tx [m]
    pointing_error: misalignment between Tx and Rx [rad] (optional)
    M2: M square beam quality factor, unitless (optional)'''

    # Calculate beam waist at the given distance due to diffraction [m]
    beam_radius_rx = beam_radius * np.sqrt(1 + ((M2*wavelength*distance)/(np.pi*beam_radius**2))**2)

    # Calculate distance from center of Gaussian due to pointing error [m]
    radial_distance = np.tan(pointing_error) * distance

    # Calculate irradiance using Gaussian formula [W/m^2]
    irradiance = (2/(np.pi*beam_radius_rx**2))*np.exp((-2*radial_distance**2)/beam_radius_rx**2)

    # Calculate power at Rx aperture [W]
    rx_area = np.pi*(rx_diameter/2)**2 # [m^2]
    rx_power = irradiance * rx_area # [W]

    # Calculate dB loss
    path_loss_dB = 10*np.log10(rx_power) # [dB]
    return path_loss_dB

def gaussian_beam_encircled_ratio(tx_radius, wavelength, distance, rx_radius, M2=1.0):
    # Calculate beam waist at the given distance due to diffraction [m]
    rx_radius_prop = tx_radius * np.sqrt(1 + ((M2*wavelength*distance)/(np.pi*tx_radius**2))**2)
    
    # beam cut-off ratio
    c = rx_radius / rx_radius_prop

    # Avoid subtracting nearly equal numbers for small receivers.
    return -np.expm1(-2*c**2)
    
def fwhm_divergence_to_1e2_beam_radius(fwhm, wavelength):
    # From Matlab linkbudget, author O cierny
    '''Calculates the 1/e^2 Gaussian beam radius given the full width half
    maximum angle.
    fwhm: full width half maximum angle [rad]
    beam_radius: 1/e^2 beam radius at origin [m]'''
    beam_radius = (wavelength * np.sqrt(2*np.log(2))) / (np.pi * fwhm)
    return beam_radius

def fwhm_to_radius(fwhm, wavelength):
    import warnings
    warnings.warn("deprecated", DeprecationWarning)
    return fwhm_divergence_to_1e2_beam_radius(fwhm, wavelength)

    
def half_1e2_divergence_to_1e2_beam_radius(divergence_1e2:np.ndarray, wavelength) -> np.ndarray:
    '''Calculates the 1/e^2 Gaussian beam radius given the 1e2 half-angle'''
    beam_radius = wavelength  / (np.pi * divergence_1e2)
    return beam_radius

def divergence_to_radius(divergence_1e2:np.ndarray, wavelength) -> np.ndarray:
    import warnings
    warnings.warn("deprecated", DeprecationWarning)
    return half_1e2_divergence_to_1e2_beam_radius(divergence_1e2, wavelength)

# Dirk Giggenbach, Marcus T. Knopp, and Christian Fuchs (2023),
# Int. J. Satell. Commun. Network., 41, 460-476, doi:10.1002/sat.1478,
# Table 2 and Eq. (16).
# Keys are wavelengths in nm. Values are linear zenith transmittance.
# Favorable: 1 km station, midlatitude summer / continental clean.
# Adverse: sea-level station, tropical / urban.
GIGGENBACH_ZENITH_TRANSMITTANCE = {
    800: {"favorable": 0.950, "adverse": 0.705},
    1064: {"favorable": 0.977, "adverse": 0.814},
    1550: {"favorable": 0.986, "adverse": 0.891},
}


def atmospheric_attenuation_simplified(elevation, zenith_transmittance):
    """Return signed atmospheric attenuation in dB using Eq. (16).

    elevation is in radians, above the horizon and up to pi/2.
    zenith_transmittance is a linear power fraction between 0 and 1.
    Both inputs may be broadcastable arrays. Zero transmittance gives
    negative infinity. The flat-Earth model overestimates loss at very
    low elevations. See GIGGENBACH_ZENITH_TRANSMITTANCE for Table 2 values.
    """
    elevation = np.asarray(elevation, dtype=float)
    zenith_transmittance = np.asarray(zenith_transmittance, dtype=float)
    if not np.all((0 < elevation) & (elevation <= np.pi / 2)):
        raise ValueError("elevation must be in (0, pi/2] radians")
    if not np.all((0 <= zenith_transmittance) & (zenith_transmittance <= 1)):
        raise ValueError("zenith_transmittance must be in [0, 1]")

    # Evaluate log10(Tz**(1/sin(elevation))) without underflow at low angles.
    with np.errstate(divide="ignore"):
        return 10 * np.log10(zenith_transmittance) / np.sin(elevation)


#----------------------------------------------------------
# LOWTRAN functions
#----------------------------------------------------------

def LOWTRAN_transmittance(zenith,lambda_min,lambda_max,step=1e7/20,model=5,H=0,haze=0):
    '''Based on TransmittanceGround2Space.py example
    model: 0-6, see Card1 "model" reference in LOWTRAN user manual. 5=subarctic winter
    H: altitude of observer [m]
    zenith: observer zenith angle [rad]
    lambda_min: shortest wavelength [nm] ???
    lambda_max: longest wavelength cm^-1 ???
    step: wavelength step size
    '''
    
    import lowtran

    c1 = {'model': model,
          'ihaze': haze,
          'h1': H*1e3,
          'angle': degrees(zenith),
          'wlshort': lambda_min*1e9,
          'wllong': lambda_max*1e9,
          'wlstep': 1e7/step,
          }

    TR = lowtran.transmittance(c1)
    
    return TR
    
def transmittance(zenith,wavelength,model,H):
    
    wavelength = np.asarray(wavelength)
    
    wl_step_large=1e7/20
    #wl_step_min=1e7/5

    lambda_low  = 1/(1/wavelength.min() + wl_step_large*1e-2)
    lambda_high = 1/(1/wavelength.max() - wl_step_large*1e-2)
    
    #degrees(zenith)
    T = LOWTRAN_transmittance(zenith,lambda_low,lambda_high,wl_step_large,model,H)
    
    x = T.wavelength_nm[::-1]*1e-9
    y = T['transmission'][0,::-1,:]
    w = wavelength
    
    if w.shape: ws = w.shape[0]
    else: ws = 1
    
    r = np.zeros((ws,y.shape[1]))
    for n in range(y.shape[1]):
       r[:,n] = np.interp(w, x, y[:,n])
    
    return r
    
#def MODTRAN_transmittance(zenith

@dataclass
class Quadcell:
    '''Class for a 4-quadrant pin detector, provides methods for postion, noise and noise-equivalent angle
    gap: size of the gap between quadrants, in m or PSF size units
    responsivity: photodiode repsonsivity in A/W
    transimpedance: amplifier gain in V/A or ohm
    amplifier_noise: output refered noise of the amplifier, in v/rtHz
    bandwidth: bandwidth for the detection, in Hz
        '''

    gap:float=0.0
    responsivity:float=0.9
    transimpedance:float=1e6
    amplifier_noise:float=1e-5
    bandwidth:float=100.0

    def __post_init__(self):
        #Quadrants defined as A,B,C,D, in trigonometric order, in quadcell front view.
        # A: +x,+y, B:-x,+y, C:-x,-y, D:+x,-y
        
        #Cumulative sum of the PSF over each quadrant, as a scipy interpolation function
        self.PSF_sum_2D_A = None
        self.PSF_sum_2D_B = None
        self.PSF_sum_2D_C = None
        self.PSF_sum_2D_D = None
        
    def cumulated_gaussian_PSF_on_square_mask(W,x1,x2,y1,y2):
        #W: spot size for the PSF, such as PSF(r) = 2/(pi*W**2)*exp(-2*r**2/w**2)
        coef = np.sqrt(2)/W
        return 0.25*(scsp.erf(coef*x2)-scsp.erf(coef*x1))*(scsp.erf(coef*y2)-scsp.erf(coef*y1))
        
    def cumulated_gaussian_PSF_on_quadrant_mask(W,x1,y1,dx,dy):
        #W: spot size for the PSF, such as PSF(r) = 2/(pi*W**2)*exp(-2*r**2/w**2)
        coef = np.sqrt(2)/W
        if dx == 1: cx = 2*np.exp(-(coef*x1)**2)/np.sqrt(np.pi)
        else:       cx = 1-scsp.erf(coef*x1)
        if dy == 1: cy = 2*np.exp(-(coef*y1)**2)/np.sqrt(np.pi)
        else:       cy = 1-scsp.erf(coef*y1)
        return 0.25*cx*cy
        
    def set_PSF_gaussian(self,W):
        #W: spot size for the PSF, such as PSF(r) = 2/(pi*W**2)*exp(-2*r**2/w**2)
        
        def culative_sum_function(x,y,dx,dy,grid=False):    
            assert not grid       
            x_shifted = self.gap/2-x
            y_shifted = self.gap/2-y
            return Quadcell.cumulated_gaussian_PSF_on_quadrant_mask(W,x_shifted,y_shifted,dx,dy)
            
        self.set_all_quadrant_sum(culative_sum_function)
        
    def set_PSF_1D(self,r_samp,v_samp,n_int2d=1000,deg=3):
        ''' Compute and set the cumulative sum of the PSF for each quadrant, using radial PSF samples
            The PSF values are linearly interpolated
            The PSF is automaticaly normalised
        r_samp: sample postion, m or interpolation function input unit
        v_samp: sample relative intesisty
        n_int2d resolution of the cumulative sum on the quadrant
        def: interpolation degree for the cumulative sum on the quadrant
        '''
        r1 = r_samp[:-1]
        r2 = r_samp[1:]
        v1 = v_samp[:-1]
        v2 = v_samp[1:]
        normalize = np.pi*np.sum(r2**2*v2 + (r1**2+r1*r2+r2**2)*(v1-v2)/3 - r1**2*v1)
        v_samp = v_samp/normalize
        
        rf = r_samp[-1]
        x = np.linspace(-rf,rf,n_int2d)
        y = np.linspace(-rf,rf,n_int2d)
        xx, yy = np.meshgrid(x,y)
        r = np.sqrt(xx**2+yy**2)
        v = (r<=rf)*np.interp(r,r_samp,v_samp)
        
        v_integ = np.cumsum(np.cumsum(v,axis=0),axis=1)*(2*rf/n_int2d)**2

        v_integ_lookup = scit.RectBivariateSpline(x+self.gap/2,y+self.gap/2,v_integ,kx=deg,ky=deg)

        def lookup_function(x,y,dx,dy,sx,sy,grid=False):
            if dx==0 and dy==0: 
                return np.maximum( v_integ_lookup(x*sx, y*sy, 0,0, grid=False), 0)
            elif dx==1:
                return sx*v_integ_lookup(x*sx, y*sy, 1,0, grid=False)
            elif dy==1:
                return sy*v_integ_lookup(x*sx, y*sy, 0,1, grid=False)

        self.PSF_sum_2D_A = lambda x,y,dx=0,dy=0:lookup_function(x,y,dx,dy, 1, 1,grid=False)
        self.PSF_sum_2D_B = lambda x,y,dx=0,dy=0:lookup_function(x,y,dx,dy,-1, 1,grid=False)
        self.PSF_sum_2D_C = lambda x,y,dx=0,dy=0:lookup_function(x,y,dx,dy,-1,-1,grid=False)
        self.PSF_sum_2D_D = lambda x,y,dx=0,dy=0:lookup_function(x,y,dx,dy, 1,-1,grid=False)
        
    def set_all_quadrant_sum(self,sum_function):
        # Set all quadrant if the PSF is axi-sytmetrical.
        self.PSF_sum_2D_A = lambda x,y,dx=0,dy=0:sum_function( x, y,dx,dy,grid=False)
        self.PSF_sum_2D_B = lambda x,y,dx=0,dy=0:sum_function(-x, y,dx,dy,grid=False)
        self.PSF_sum_2D_C = lambda x,y,dx=0,dy=0:sum_function(-x,-y,dx,dy,grid=False)
        self.PSF_sum_2D_D = lambda x,y,dx=0,dy=0:sum_function( x,-y,dx,dy,grid=False)
    
    def set_PSF_2D(self,x_samp,y_samp,v_samp,n_int2d=1000,deg=3):
        ''' Compute and set the cumulative sum of the PSF for each quadrant, 2D grid PSF samples
            The PSF values are linearly interpolated
            The PSF is automaticaly normalised
        x_samp: sample postion, m or interpolation function input unit
        y_samp: sample postion, m or interpolation function input unit
        v_samp: sample relative intesisty
        n_int2d resolution of the cumulative sum on the quadrant
        deg: interpolation degree for the cumulative sum on the quadrant
        '''
        
        normalize = np.sum(v_samp)*(x_samp[1]-x_samp[0])*(y_samp[1]-y_samp[0])
        v_samp = v_samp/normalize
        
        # PSF linear interpolation
        x = np.linspace(x_samp[0],x_samp[-1],n_int2d)#[:, np.newaxis]
        y = np.linspace(y_samp[0],y_samp[-1],n_int2d)#[np.newaxis, :]
        xx, yy = np.meshgrid(x,y)
        v_samp_lookup = scit.RectBivariateSpline(x_samp,y_samp,v_samp,kx=1,ky=1)
        
        dx_dy_integ_coef = (1/n_int2d)**2
        dx_dy_integ_coef *= (x_samp[-1]-x_samp[0])*(y_samp[-1]-y_samp[0])
        
        #integration over each quadrant, and sum interpolation function, shifted by gap value
        v = v_samp_lookup( xx, yy, grid=False)
        v_integ = np.cumsum(np.cumsum(v,axis=0),axis=1)*dx_dy_integ_coef
        self.PSF_sum_2D_A = lambda vx,vy,dx=0,dy=0: (scit.RectBivariateSpline(x+self.gap/2,y+self.gap/2,v_integ,kx=deg,ky=deg))( vx, vy,dx,dy,grid=False)
        
        v = v_samp_lookup(-xx, yy, grid=False)
        v_integ = np.cumsum(np.cumsum(v,axis=0),axis=1)*dx_dy_integ_coef
        self.PSF_sum_2D_B = lambda vx,vy,dx=0,dy=0: (scit.RectBivariateSpline(x+self.gap/2,y+self.gap/2,v_integ,kx=deg,ky=deg))(-vx, vy,dx,dy,grid=False)
        
        v = v_samp_lookup(-xx,-yy, grid=False)
        v_integ = np.cumsum(np.cumsum(v,axis=0),axis=1)*dx_dy_integ_coef
        self.PSF_sum_2D_C = lambda vx,vy,dx=0,dy=0: (scit.RectBivariateSpline(x+self.gap/2,y+self.gap/2,v_integ,kx=deg,ky=deg))(-vx,-vy,dx,dy,grid=False)
        
        v = v_samp_lookup( xx,-yy, grid=False)
        v_integ = np.cumsum(np.cumsum(v,axis=0),axis=1)*dx_dy_integ_coef
        self.PSF_sum_2D_D = lambda vx,vy,dx=0,dy=0: (scit.RectBivariateSpline(x+self.gap/2,y+self.gap/2,v_integ,kx=deg,ky=deg))( vx,-vy,dx,dy,grid=False)
        
    def eval_quadrants(self,x_spot,y_spot,dx=0,dy=0):
        #Normalized quadrant amplitude for a give spot postition
        A = self.PSF_sum_2D_A(x_spot,y_spot,dx,dy)
        B = self.PSF_sum_2D_B(x_spot,y_spot,dx,dy)
        C = self.PSF_sum_2D_C(x_spot,y_spot,dx,dy)
        D = self.PSF_sum_2D_D(x_spot,y_spot,dx,dy)
        return A,B,C,D
        
    def response_from_quadrants(self,quadrants):
        #give the slope of the quadcell response for given quadrant values
        A,B,C,D = quadrants
        quad_sum = A+B+C+D
        x_resp = ((A+D)-(B+C))/quad_sum
        y_resp = ((A+B)-(C+D))/quad_sum
        return x_resp, y_resp
    
    def response(self,x_spot,y_spot):
        #give the quadcell response for a give spot position
        return self.response_from_quadrants(self.eval_quadrants(x_spot,y_spot))
        
    def slope_from_quadrant(self,quadrants,quadrants_da):
        #give the slope of the quadcell response for given quadrant values and derivative
        A,B,C,D = quadrants
        A_da,B_da,C_da,D_da = quadrants_da
        quad_sum = A+B+C+D
        x_resp_da = (2*(B+C)*(A_da+D_da) - 2*(A+D)*(B_da+C_da))/quad_sum**2
        y_resp_da = (2*(D+C)*(A_da+B_da) - 2*(A+B)*(D_da+C_da))/quad_sum**2
        
        return x_resp_da,y_resp_da
        
    def slope(self,x_spot,y_spot):
        #give the slope of the quadcell response for a given spot position
        quad    = self.eval_quadrants(x_spot,y_spot,dx=0,dy=0)
        quad_dx = self.eval_quadrants(x_spot,y_spot,dx=1,dy=0)
        quad_dy = self.eval_quadrants(x_spot,y_spot,dx=0,dy=1)
        
        x_resp_dx,y_resp_dx = self.slope_from_quadrant(quad,quad_dx)
        x_resp_dy,y_resp_dy = self.slope_from_quadrant(quad,quad_dy)
        
        return x_resp_dx,x_resp_dy,y_resp_dx,y_resp_dy
        
    def angular_slope(self,x_spot,y_spot,focal_lenght,magnification=1):
        x_resp_dx,x_resp_dy,y_resp_dx,y_resp_dy = self.slope(x_spot,y_spot)

        # we need x/arctan(x/y, witch has issue for x=0)\
        # Use series expension arround zero, we don't need a quadcell with large angles:
        def x_over_atanxy(x,y):
            return y + x**2/(3*y) - 4*x**4/(45*y**3)
        
        x_angle = x_over_atanxy(x_spot, focal_lenght)*magnification
        y_angle = x_over_atanxy(y_spot, focal_lenght)*magnification
        
        x_resp_dx = x_resp_dx*x_angle
        x_resp_dy = x_resp_dy*x_angle
        y_resp_dx = y_resp_dx*y_angle
        y_resp_dy = y_resp_dy*y_angle

        return x_resp_dx,x_resp_dy,y_resp_dx,y_resp_dy
        
    def SNR(self,x_spot,y_spot,optical_power,modulation_depth=1.0):
        ''' Return the quacel signal SNR
        x_spot, y_spot: postion of the spot on the quadcell in m or PSF postition units
        optical_power: total spot power, W
        
        '''
        
        A,B,C,D = self.eval_quadrants(x_spot,y_spot,dx=0,dy=0)
        all_quadrants = np.stack((A,B,C,D))
        
        all_power = all_quadrants*optical_power
        all_current = all_power*self.responsivity
        all_voltage = all_current*self.transimpedance
        all_shot_noise = self.transimpedance*np.sqrt(2*qe*all_current*self.bandwidth)
        all_amp_noise = self.amplifier_noise*np.sqrt(self.bandwidth)
        all_noise = np.sqrt(all_shot_noise**2+all_amp_noise**2)
        
        signal = sum([all_voltage[i,:,:]*modulation_depth for i in range(4)])
        noise = np.sqrt(sum([all_noise[i,:,:]**2 for i in range(4)]))
        SNR = signal / noise
        
        return SNR
        
    def NEA(self,x_spot,y_spot,optical_power,focal_lenght,magnification=1,modulation_depth=1.0):

        dx_dax, dx_day, dy_dax, dy_day = self.angular_slope(x_spot,y_spot,focal_lenght,magnification)

        SNR = self.SNR(x_spot,y_spot,optical_power,modulation_depth)
        
        NEA = np.sqrt(1/dx_dax**2 + 1/dy_day**2)/SNR
        return NEA
    
@dataclass
class Photodiode:
    """Linear APD with unity-gain responsivity and output-current noise.

    dark_current is the multiplied bulk dark current at the APD output.
    surface_dark_current is the separate, unmultiplied dark current.
    amp_noise_density is a one-sided current amplitude density in A/sqrt(Hz).
    bandwidth is the electrical equivalent noise bandwidth in Hz.
    """
   
    gain:float=1.0
    responsivity:float=0.9
    bandwidth:float=1e6
    excess_noise_factor:float=1.0
    dark_current:float=0
    amp_noise_density:float=0
    surface_dark_current:float=0

    def estimatedNEP(self):
        """Return the optical power at amplitude SNR 1 divided by sqrt(Hz)."""
        shot_coefficient = 2 * qe * self.gain * self.excess_noise_factor * self.bandwidth
        dark_variance = self._noise_density_squared(0) * self.bandwidth
        signal = (shot_coefficient + np.sqrt(shot_coefficient**2 + 4 * dark_variance)) / 2
        return signal / (self.gain * self.responsivity * np.sqrt(self.bandwidth))
    
    def signal(self,optical_power):
        return self.gain*self.responsivity*optical_power
    
    def _noise_density_squared(self, optical_power):
        # Giggenbach (2022), doi:10.3390/s22176628. Express M^2 F times
        # primary current as M F times the already multiplied output current.
        multiplied = self.signal(optical_power) + self.dark_current
        return (
            2 * qe * (self.gain * self.excess_noise_factor * multiplied + self.surface_dark_current)
            + self.amp_noise_density**2
        )

    def noise(self, optical_power):
        """Return RMS output current noise in amperes at this optical level."""
        return np.sqrt(self._noise_density_squared(optical_power) * self.bandwidth)

    def SNR(self, optical_power):
        """Return the linear amplitude ratio I_signal / sigma at this level."""
        return self.signal(optical_power) / self.noise(optical_power)

    def ook_q(self, on_power, off_power=0):
        """Return OOK Q = (I_on - I_off)/(sigma_on + sigma_off)."""
        swing = self.signal(on_power) - self.signal(off_power)
        noise_sum = self.noise(on_power) + self.noise(off_power)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(swing == 0, 0, swing / noise_sum)

    def supportedBandwidth(self, optical_power, required_SNR):
        """Invert the single-level amplitude SNR for bandwidth in Hz."""
        supported_noise = self.signal(optical_power) / required_SNR
        return supported_noise**2 / self._noise_density_squared(optical_power)
        
def BER_OOK(SNR):
    """Return Gaussian OOK BER for SNR = 2*Q on a linear amplitude scale.

    With equal RMS noise on both symbols, SNR is the current swing divided
    by that RMS noise. With unequal noise, use 2*Photodiode.ook_q(...) for
    the threshold that equalizes the two conditional error probabilities.
    """
    return 0.5*scsp.erfc(SNR/(2*np.sqrt(2)))

def SNR_from_BER_OOK(BER):
    """Invert BER_OOK to obtain the required linear amplitude ratio 2*Q."""
    return scsp.erfcinv(2*BER)*2*np.sqrt(2)
    
def BER_OOK_integrated(SNR,PDF):
    """Average BER over bin probability masses along axis 0.

    SNR uses the BER_OOK amplitude convention. Missing probability mass
    is assigned an error rate of one half.
    """
    BER = BER_OOK(SNR)
    BER_out_of_pdf = 0.5*( 1- np.sum(PDF, axis = 0) )
    return np.sum(PDF*BER, axis = 0) + BER_out_of_pdf

def suported_bandwidth_OOK(pd: Photodiode, optical_power, BER):
    """Return the electrical bandwidth for the target BER and zero off power.

    optical_power is the on-state power. For balanced high-extinction OOK,
    pass twice the time-averaged received power.
    """
    required_q = SNR_from_BER_OOK(BER) / 2
    return pd.bandwidth * (pd.ook_q(optical_power) / required_q)**2


# =====================================================================================================
# Check against other link budget
# =====================================================================================================



# =====================================================================================================
# deprecated
# =====================================================================================================

def gaussian_PSF_on_square_mask(W,x1,x2,y1,y2):
    #W: spot size for the PSF, such as PSF(r) = 2/(pi*W**2)*exp(-2*r**2/w**2)
    coef = np.sqrt(2)/W
    return 0.25*(scsp.erf(coef*x2)-scsp.erf(coef*x1))*(scsp.erf(coef*y2)-scsp.erf(coef*y1))
    
def sampled_linear_interpolation_PSF_corner(r_samp,v_samp,n_int2d=1000,deg=3):
    r1 = r_samp[:-1]
    r2 = r_samp[1:]
    v1 = v_samp[:-1]
    v2 = v_samp[1:]
    normalize = np.pi*np.sum(r2**2*v2 + (r1**2+r1*r2+r2**2)*(v1-v2)/3 - r1**2*v1)
    v_samp = v_samp/normalize
    
    rf = r_samp[-1]
    x = np.linspace(-rf,rf,n_int2d)
    y = np.linspace(-rf,rf,n_int2d)
    xx, yy = np.meshgrid(x,y)
    r = np.sqrt(xx**2+yy**2)
    v = (r<=rf)*np.interp(r,r_samp,v_samp)
    
    v_integ = np.cumsum(np.cumsum(v,axis=0),axis=1)*(2*rf/n_int2d)**2

    v_integ_lookup = scit.RectBivariateSpline(x,y,v_integ,kx=deg,ky=deg)

    return v_integ_lookup
    
def sampled_2D_interpolation_PSF_corner(x_samp,y_samp,v_samp,n_int2d=1000,deg=3):
    normalize = np.sum(v_samp)*(x_samp[1]-x_samp[0])*(y_samp[1]-y_samp[0])
    v_samp = v_samp/normalize
    center_x = np.sum(v_samp*x_samp)/np.sum(v_samp)
    center_y = np.sum(v_samp*y_samp)/np.sum(v_samp)
    #print(v_samp.shape)
    
    x = np.linspace(x_samp[0],x_samp[-1],n_int2d)
    y = np.linspace(y_samp[0],y_samp[-1],n_int2d)
    xx, yy = np.meshgrid(x,y)
    v_samp_lookup = scit.RectBivariateSpline(x_samp,y_samp,v_samp,kx=1,ky=1)
    v = v_samp_lookup(x,y)
    
    v_integ = np.cumsum(np.cumsum(v,axis=0),axis=1)*((x_samp[-1]-x_samp[0])/n_int2d)*((y_samp[-1]-y_samp[0])/n_int2d)

    v_integ_lookup = scit.RectBivariateSpline(x,y,v_integ,kx=deg,ky=deg)

    return v_integ_lookup