### Running Global SNOWPACK over sea ice

This repo is designed to run SNOWPACK over sea ice a global domain. My initial plan was to run SNOWPACK in sea ice mode, and provide the ocean-to-ice heat flux from a global NEMO-SI3 simulation. However, SNOWPACK cannot handle cases where sea ice completely melts away or is grown from zero. I therefore opted for a more simple approach in which SNOWPACK is run in non-sea-ice mode, but it is still run over sea ice grid points, with sea ice properties defined by a numerical sea ice model (e.g., NEMO-SI3). Specifically, the steps are as follows:

1. Run a JRA55-do forced NEMO-SI3 simulation over a reference period (1970-2023), saving daily-mean values of sea ice concentration, sea ice thickness, snow thickness, and the freezing point of seawater (`-0.054*SSS`).
2. Give SNOWPACK initial conditions of snow and ice thickness, and the temperature at the bottom of the sea ice, e.g., on Jan 1 1970.
3. Run SNOWPACK forward for one day over all sea ice covered grid points. SNOWPACK will update the snow every 15 minutes, but the sea ice is held fixed (like a slab), based on the initial conditions.
4. After 1 day, swap out the sea ice thickness and bottom temperature for those from NEMO-SI3 (e.g., those daily mean values on Jan 2 1970). Then run SNOWPACK forward again for another day, where the snow conditions are inherited from SNOWPACK from the previous day.

This allows SNOWPACK to run through an entire melt season without crashing. However, there are some obvious limitations of this approach. Specifically, by prescribing the sea ice and running SNOWPACK in non sea ice mode, we do not account for processes like snow-to-ice conversion or snow flooding. The sea ice is also uncoupled from SNOWPACK's snow, meaning that it does not grow/melt according to the fluxes through the dynamic snow cover. To account for this, I've added some modifications: For example, if the snow depth is such that it would push the ice below the water line (isostasy) then I remove snow from the bottom to reproduce the effect of snow-to-ice conversion. I also modify the snow albedo scheme to follow that used in SI3. Finally, to prevent continuous accumulation of snow, I add some additional SI3 features, like dump some siconc-dependent fraction of the snowfall into leads and also use SI3's monthly-mean snow transport to redistribute snow laterally.

To run a 5-year simulation:

    cd runs
    cylc vip ./snowpack_eORCA1_N --start-cycle-point=1974 --fcp=1978
    cylc vip ./snowpack_eORCA1_S --start-cycle-point=1974 --fcp=1978
