#
# Copyright 2026 Wageningen University & Research (WUR)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Storing the output produced by the plume model."""

from plume_model.wur_plume import H0_PLUME,DZ_PLUME
import numpy as np
import pandas as pd

class Output:
    """
    The output class stores the data produced by the plume model.
    The collected output can be saved to a csv file using Output.save(path.csv).
    Multiple plume model runs can be stored in the same output file. Requirements are:
    - The runs share the same location and time.
    - The runs share the same environment data within each timestep.
    Area and intensity can be varied.

    Each timestep needs a separate instance of the Output class. To concatenate multiple outputs, use: Output.join_outputs(other_output)
    TODO: Add a check to make sure the plume contains the same environment as the output file.
    """
    def __init__(self, env, name, h0=H0_PLUME, dz=DZ_PLUME):
        """Stores environmental profiles and basic metadata. Initializes the pandas dataframe."""
        # Construct z arrays above ground and above sea level:
        self.ktot = int(np.floor((env.z_top - h0) / dz)) + 1
        self.z_agl = h0 + np.arange(self.ktot, dtype=float) * dz
        self.z_msl = self.z_agl + (env.z_msl[0] - env.z[0])

        # Initialize a pandas dataframe with the correct dimensions
        vars = {
            "UTC":str,
            "lat":float,
            "lon":float,
            "name":str,
            "model":str,
            "z_agl":float,
            "z_msl":float,
            "p":float,
            "rho_env":float,
            "T_env":float,
            "theta_env":float,
            "thetav_env":float,
            "Td_env":float,
            "qt_env":float,
            "u_env":float,
            "v_env":float,}

        shape   = np.empty((self.ktot,len(vars)))
        self.df = pd.DataFrame(shape,columns=vars).astype(vars)

        # Store the environmental profiles
        self.df.loc[:,"z_agl"]      = self.z_agl
        self.df.loc[:,"z_msl"]      = self.z_msl
        self.df.loc[:,"p"]          = np.interp(self.z_agl, env.z, env.p)
        self.df.loc[:,"rho_env"]    = np.interp(self.z_agl, env.z, env.rho)
        self.df.loc[:,"T_env"]      = np.interp(self.z_agl, env.z, env.T)
        self.df.loc[:,"theta_env"]  = np.interp(self.z_agl, env.z, env.theta)
        self.df.loc[:,"thetav_env"] = np.interp(self.z_agl, env.z, env.thetav)
        self.df.loc[:,"Td_env"]     = np.interp(self.z_agl, env.z, env.Td)
        self.df.loc[:,"qt_env"]     = np.interp(self.z_agl, env.z, env.qt)
        self.df.loc[:,"u_env"]      = np.interp(self.z_agl, env.z, env.u)
        self.df.loc[:,"v_env"]      = np.interp(self.z_agl, env.z, env.v)

        # Store metadata
        self.df.loc[:,"UTC"]   = env.timestep.replace(":","").replace("T","_").replace("-","")
        self.df.loc[:,"name"]  = name
        self.df.loc[:,"lat"]   = env.lat
        self.df.loc[:,"lon"]   = env.lon
        self.df.loc[:,"model"] = env.model


    def add_plumedata(self, plu):
        """Add a plume model run to the output dataframe. Make sure to ascend the plume first using Plume.ascend()."""
        # First check if the z arrays match:
        if not np.array_equal(plu.z,self.df.loc[:len(plu.z)-1,"z_agl"]):
            print("ERROR in add_plumedata: z arrays do not match. Please make sure that the plume and output file are initialised from the same environmental data")
            return 0

        # Add columns with plume data to the dataframe:
        vars_float = {"H":plu.H, "LE":plu.LE, "firearea":plu.fire_area, "frontdepth":plu.fire_depth}

        vars_array = {"T_plu":plu.T, "thetav_plu":plu.thetav, "thetal_plu":plu.thetal, "buoy_plu":plu.buoy,
                      "Td_plu":plu.Td, "qt_plu":plu.qt, "ql_plu":plu.ql, "qi_plu":plu.qi,
                      "A":plu.area,"E":plu.entrainment_flux,"D":plu.detrainment_flux,"M":plu.mass_flux,"w":plu.w,"t_ascend":plu.t_ascend,}
        
        i = len(self.df.columns)
        for var in vars_float:
            self.df.insert(i,var,vars_float[var],allow_duplicates=True)
            i += 1

        for var in vars_array:
            array = pad_nans(vars_array[var],self.ktot)
            self.df.insert(i,var,array,allow_duplicates=True)
            i += 1


    def crop_nans(self):
        """Remove the rows which do not contain any plume data"""
        if not "T_plu" in self.df.columns:
            print("Output.crop_nans: Please add plume data first using 'Output.add_plumedata(Plume)'")
            return 0
        
        if isinstance(self.df["T_plu"],pd.DataFrame):       
            i_nanmax = 0
            for i in range(len(self.df["T_plu"].columns)):
                i_nan = find_idx_firstnan(self.df["T_plu"].iloc[:,i])
                i_nanmax = max(i_nan,i_nanmax)

            self.df = self.df.iloc[:i_nanmax,:]

        if isinstance(self.df["T_plu"],pd.Series):
            i_nan = find_idx_firstnan(self.df["T_plu"])
            self.df = self.df.iloc[:i_nan,:]


    def join_outputs(self,other_output):
        """
        Join two output files sharing the same columns. Outputs should contain the same amount of runs.
        Used to join two outputs with different timesteps.
        """
        if not self.df.columns.equals(other_output.df.columns):
            print("Output.join_outputs: The two outputs do not share the same columns.")
            return 0

        self.df = pd.concat([self.df,other_output.df],ignore_index=True)
        return self.df


    def save(self,path,fillnans=True):
        """Save the output to a csv file."""
        if fillnans:
            self.df = self.df.fillna(0)
        self.df.to_csv(path,sep=";",index=False)
    
def pad_nans(array, ktot_req):
    """Adds np.nan values to array to extend its length to ktot_req"""
    ktot = len(array)
    dk   = ktot_req - ktot
    nanarray = np.empty(dk)
    nanarray[:] = np.nan
    return np.concatenate([array,nanarray])


def find_idx_firstnan(array):
    for i in range(len(array)):
        if np.isnan(array[i]):
            return i
    return i+1