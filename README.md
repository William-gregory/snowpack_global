### Running Global SNOWPACK over sea ice

This repo is designed to run SNOWPACK over sea ice a global domain. My initial plan was to run SNOWPACK in sea ice mode, and provide the ocean-to-ice heat flux from a global NEMO-SI3 simulation. However, SNOWPACK cannot handle cases where sea ice completely melts away or is grown from zero. I therefore opted for a more simple approach in which SNOWPACK is run in non-sea-ice mode, but it is still run over sea ice grid points, with sea ice properties defined by a numerical sea ice model (e.g., NEMO-SI3). Specifically, the steps are as follows:

1. Run a JRA55-do forced NEMO-SI3 simulation over a reference period (1970-2023), saving daily-mean values of sea ice concentration, sea ice thickness, snow thickness, and the freezing point of seawater (`-0.054*SSS`).
2. Give SNOWPACK initial conditions of snow and ice thickness, and the temperature at the bottom of the sea ice, e.g., on Jan 1 1970.
3. Run SNOWPACK forward for one day over all sea ice covered grid points. SNOWPACK will update the snow every 15 minutes, but the sea ice is held fixed (like a slab), based on the initial conditions.
4. After 1 day, swap out the sea ice thickness and bottom temperature for those from NEMO-SI3 (e.g., those daily mean values on Jan 2 1970). Then run SNOWPACK forward again for another day, where the snow conditions are inherited from SNOWPACK from the previous day.

This allows SNOWPACK to run through an entire melt season without crashing. However, there are some obvious limitations of this approach. Specifically, by prescribing the sea ice and running SNOWPACK in non sea ice mode, we do not account for processes like snow-to-ice conversion or snow flooding. The sea ice is also uncoupled from SNOWPACK's snow, meaning that it does not grow/melt according to the fluxes through the dynamic snow cover.

To run, first we need to regrid the JRA55-do data to our model grid (the code is configured to work for both NEMO-SI3 and MOM6-SIS2):

    python regrid_jra55do.py --model eORCA1 --years 1970 --out-dir Data/Atm/eORCA1 \
            --jra-mask Data/misc/sftof_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-6-0_gr.nc

Then, we simply run our simulation:

    qsub run_snowpack_N.pbs
    qsub run_snowpack_S.pbs

SNOWPACK is a 1D model, so we can parallelise across Arctic and Antarctic.

To save the output into a manageable format and allow comparisons back to the original numerical model, we can run the following script which outputs a single netcdf file:

    python collect_snowpack_outputs.py runs/eORCA1_snow_1970_N runs/eORCA1_snow_1970_S --out runs/eORCA1_snow_1970/snow_eORCA1_1970.nc \
            --vars snow_thickness ice_thickness snow_conductivity snow_density

To run the next year, you would then do:

    python regrid_jra55do.py --model eORCA1 --years 1971 --out-dir Data/Atm/eORCA1 \
            --jra-mask Data/misc/sftof_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-6-0_gr.nc
    sed -i 's/YEAR=1970/YEAR=1971/g' run_snowpack*.pbs
    qsub run_snowpack_N.pbs
    qsub run_snowpack_S.pbs
    python collect_snowpack_outputs.py runs/eORCA1_snow_1971_N runs/eORCA1_snow_1971_S --out runs/eORCA1_snow_1971/snow_eORCA1_1971.nc \
            --vars snow_thickness ice_thickness snow_conductivity snow_density
    
