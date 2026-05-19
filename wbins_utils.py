from astropy.cosmology import FlatLambdaCDM, FLRW
from astropy.cosmology._utils import vectorize_redshift_method
import astropy.units as u
from scipy.integrate import quad
import numpy as np

class PixelatedWCDM(FLRW):
    def __init__(self, z_bins, w_bins, H0, Om0, Tcmb0=2.725, Neff=3.04, 
                 m_nu=0*u.eV, Ob0=None, name=None):
        
        super().__init__(H0=H0, Om0=Om0, Ode0=1-Om0, Tcmb0=Tcmb0, 
                         Neff=Neff, m_nu=m_nu, Ob0=Ob0, name=name)
        self.z_bins = np.array(z_bins)
        self.w_bins = np.array(w_bins)

        self.de_density_grid_z_vals = None
        self.de_density_grid_vals = None

        self.inv_efunc_grid_z_vals = None
        self.inv_efunc_grid_vals = None
        
    def w(self, z):
        """Piecewise constant w(z)"""
        z = np.atleast_1d(z)
        w_vals = np.zeros_like(z)
        for i in range(len(self.w_bins)):
            mask = (z >= self.z_bins[i]) & (z < self.z_bins[i+1])
            w_vals[mask] = self.w_bins[i]
        w_vals[z >= self.z_bins[-1]] = self.w_bins[-1]
        return w_vals
    
    def update_de_density_scale_grid(self,z_val,de_density_val):

        # store previous calculations of this quantity to avoid re-computations
        
        # first time storing
        if self.de_density_grid_z_vals is None:
            self.de_density_grid_z_vals = np.asarray([z_val])
            self.de_density_grid_vals = np.asarray([de_density_val])
        
        else:
            self.de_density_grid_z_vals = np.append(self.de_density_grid_z_vals,z_val)
            self.de_density_grid_vals = np.append(self.de_density_grid_vals,de_density_val)


    def retrieve_closest_de_density_grid(self,new_z_val):

        differences = new_z_val - self.de_density_grid_z_vals
        differences[differences <= 0] = np.inf  # Mask out values >= new_z_val

        idx = np.argmin(differences)

        # Check if valid
        if differences[idx] == np.inf:
            return None,None
        
        return self.de_density_grid_z_vals[idx],self.de_density_grid_vals[idx]

        
    def de_density_scale(self, z):
        """Dark energy density evolution"""
        def integrand(zp):
            return 3 * (1 + self.w(zp)) / (1 + zp)
        
        z = np.atleast_1d(z)
        result = np.zeros_like(z)
        for i, zi in enumerate(z):

            old_zval = None
            old_de_val = None

            # use pre-computed vals to speed things up!
            if self.de_density_grid_vals is not None:
                old_zval, old_de_val = self.retrieve_closest_de_density_grid(zi)

            if old_zval is None:
                integral, _ = quad(integrand, 0, zi)
            else:
                integral,_ = quad(integrand,old_zval,zi)
                integral += old_de_val

            # add to grid of already computed values
            self.update_de_density_scale_grid(zi,integral)

            # final result needs exponentiation
            result[i] = np.exp(-integral)
        return result
    
    # ALSO OVERWRITE THIS:

    def update_inv_efunc_grid(self,z_val,integral_val):

        # store previous calculations of this quantity to avoid re-computations
        
        # first time storing
        if self.inv_efunc_grid_z_vals is None:
            self.inv_efunc_grid_z_vals = np.asarray([z_val])
            self.inv_efunc_grid_vals = np.asarray([integral_val])
        
        else:
            self.inv_efunc_grid_z_vals = np.append(self.inv_efunc_grid_z_vals, z_val)
            self.inv_efunc_grid_vals = np.append(self.inv_efunc_grid_vals, integral_val)


    def retrieve_closest_inv_efunc_val(self,new_z_val):

        differences = new_z_val - self.inv_efunc_grid_z_vals
        differences[differences <= 0] = np.inf  # Mask out values >= new_z_val

        idx = np.argmin(differences)

        # Check if valid
        if differences[idx] == np.inf:
            return None,None
        
        return self.inv_efunc_grid_z_vals[idx],self.inv_efunc_grid_vals[idx]


    def comoving_integral_helper(self,z1,z2):


        old_zval2 = None
        old_inv_efunc_val2 = None

        # use pre-computed vals to speed things up!
        if self.inv_efunc_grid_z_vals is not None:
            old_zval2, old_inv_efunc_val2 = self.retrieve_closest_inv_efunc_val(z2)

        if old_zval2 is None:
            integral_to_z2, _ = quad(self._inv_efunc_scalar, 0., z2, args=self._inv_efunc_scalar_args)
        else:
            integral_to_z2,_ = quad(self._inv_efunc_scalar, old_zval2, z2, args=self._inv_efunc_scalar_args)
            integral_to_z2 += old_inv_efunc_val2

        if z1 != 0.:
            old_zval1 = None
            old_inv_efunc_val1 = None

            # use pre-computed vals to speed things up!
            if self.inv_efunc_grid_z_vals is not None:
                old_zval1, old_inv_efunc_val1 = self.retrieve_closest_inv_efunc_val(z1)

            if old_zval1 is None:
                integral_to_z1, _ = quad(self._inv_efunc_scalar, 0., z1, args=self._inv_efunc_scalar_args)
            else:
                integral_to_z1,_ = quad(self._inv_efunc_scalar, old_zval1, z1, args=self._inv_efunc_scalar_args)
                integral_to_z1 += old_inv_efunc_val1

            self.update_inv_efunc_grid(z2,integral_to_z2)
            self.update_inv_efunc_grid(z1,integral_to_z1)
            return (integral_to_z2 - integral_to_z1)
        
        else:
            self.update_inv_efunc_grid(z2,integral_to_z2)
            return integral_to_z2
        

    @vectorize_redshift_method(nin=2)
    def _integral_comoving_distance_z1z2_scalar(self, z1, z2, /):
        """Comoving line-of-sight distance in Mpc between objects at redshifts ``z1`` and ``z2``.

        The comoving distance along the line-of-sight between two objects
        remains constant with time for objects in the Hubble flow.

        Parameters
        ----------
        z1, z2 : Quantity-like ['redshift'], array-like, or `~numbers.Number`
            Input redshifts.

        Returns
        -------
        d : float or ndarray
            Comoving distance in Mpc between each input redshift.
            Returns `float` if input scalar, `~numpy.ndarray` otherwise.
        """
        return self.comoving_integral_helper(z1,z2)
        #return quad(self._inv_efunc_scalar, z1, z2, args=self._inv_efunc_scalar_args)[0]


# Claude + Sydney fixes.
class SmoothPixelatedWCDM(PixelatedWCDM):
    def __init__(self, z_bins, w_bins, H0, Om0, w0, smoothing_scale=0.02, 
                 Tcmb0=2.725, Neff=3.04, m_nu=0*u.eV, Ob0=None, name=None):
        """
        Parameters
        ----------
        z_bins : array-like
            Redshift bin edges [z_1, z_2, ..., z_N]
        w_bins : array-like
            w values at each bin [w_1, w_2, ..., w_N]
        H0 : float or Quantity
            Hubble constant at z=0
        Om0 : float
            Matter density parameter at z=0
        w0 : float
            Base value of w (constant term)
        smoothing_scale : float, optional
            Smoothing scale 's' for tanh transitions (default: 0.1)
            # In DESI Extended DE, this is set to s=0.02
        """

        # this is using the PixelatedWCDM init from above...
        super().__init__(z_bins, w_bins, H0, Om0, Tcmb0=Tcmb0, Neff=Neff, 
                 m_nu=m_nu, Ob0=Ob0, name=name)
        # overwriting z_bins and w_bins
        self.z_bins = np.array(z_bins)
        self.w_bins = np.array(w_bins)
        self.w0 = w0
        self.smoothing_scale = smoothing_scale

        self.de_density_grid_z_vals = None
        self.de_density_grid_vals = None

        self.inv_efunc_grid_z_vals = None
        self.inv_efunc_grid_vals = None
        
    def w(self, z):
        """
        Smooth piecewise w(z) with hyperbolic tangent transitions
        
        w(z) = w0 + sum_{i=1}^{N} (w_i - w_{i-1})/2 * (1 + tanh((z - z_i)/s))
        
        where s is the smoothing scale parameter.
        """
        z = np.atleast_1d(z)
        w_vals = np.full_like(z, self.w0, dtype=float)
        
        # Add contribution from each transition
        N = len(self.z_bins)
        for i in np.arange(0,N): # this is indexing w_1 to w_N
            if i == 0:
                w_prev = self.w0  # this is w_1 - w_0 
            else:
                w_prev = self.w_bins[i-1]
            
            w_curr = self.w_bins[i]
            z_i = self.z_bins[i] 
            
            # Add smooth transition term
            delta_w = (w_curr - w_prev) / 2.0
            transition = 1.0 + np.tanh((z - z_i) / self.smoothing_scale)
            w_vals += (delta_w * transition)
        
        return w_vals

def ddt_from_LCDM(H0,OmegaM,z_lens,z_src):

    lcdm_cosmo = FlatLambdaCDM(H0=H0,Om0=OmegaM)

    D_d = lcdm_cosmo.angular_diameter_distance(z_lens)
    D_s = lcdm_cosmo.angular_diameter_distance(z_src)
    D_ds = lcdm_cosmo.angular_diameter_distance_z1z2(z_lens, z_src)

    Ddt = (1+z_lens)*D_d*D_s/D_ds

    return Ddt


def ddt_from_hyperparameters(z_bins,w_bins,H0,OmegaM,z_lens,z_src):
    """

    Ddt = (1+z_lens) (D_d*D_s)/(D_ds)

    Args:
        my_cosmology (astropy.cosmology.Cosmology): astropy cosmology object
        z_lens (float): lens redshift
        z_src (float): source redshift

    Returns:
        ddt (Quantity): time delay distance in Mpc
    """

    # construct cosmology object from hyperparameters
    h0_input = H0
    omega_m_input = OmegaM

    pixelated_cosmo = PixelatedWCDM(
        z_bins=z_bins,
        w_bins=w_bins,
        H0=h0_input,
        Om0=omega_m_input, 
    )


    D_d = pixelated_cosmo.angular_diameter_distance(z_lens)
    D_s = pixelated_cosmo.angular_diameter_distance(z_src)
    D_ds = pixelated_cosmo.angular_diameter_distance_z1z2(z_lens, z_src)

    Ddt = (1+z_lens)*D_d*D_s/D_ds

    return Ddt
