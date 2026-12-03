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
"""
An example of how the WUR plume model can output the results of a sensitivity to plume area in a csv file.
"""
import config
import matplotlib.pyplot as plt
import time

from plume_model.environment import environment_from_nwp
from plume_model.wur_plume import Plume
from plume_model.output import Output

# Settings:
########################
locname = "Wageningen"
lat = 51.99
lon = 5.66
########################
timestep = time.strftime("%Y-%m-%dT%H:00",time.gmtime()) # Automatically loads the current UTC time (last full hour)
model = "ICON" # ["ECMWF","ICON","ICONEU","ICOND2","AROME"]
areas  = [0.2, 0.5, 1, 1.5, 2, 3, 5,6,7,8,9, 10, 20, 50, 75, 100] # Areas to model in Ha
H      = 100e3 # Surface heat flux in kW/m2 

fig,ax = plt.subplots()
ax.semilogx()

env = environment_from_nwp(lat,lon,timestep,model=model)
out = Output(env,locname)

tops = []
for A in areas:
    plu = Plume(env, H, 0.1*H, A*1e4, 10) 
    plu.ascend()

    tops.append(plu.z_top)
    out.add_plumedata(plu)

out.crop_nans()
out.save("example_wur_output.csv")

ax.plot(areas,tops,label=model)

ax.legend()
ax.set(ylabel="plume top height (m AGL)",
       xlabel="plume area (Ha)",
       title=f"{locname}, {timestep}, 100 kW/m2")
plt.show()