\# Molecular Dynamics Simulation of Sound Wave Propagation using LAMMPS



This project implements an automated molecular dynamics (MD) simulation and analysis pipeline to study sound wave propagation in a Lennard-Jones fluid near vapor–liquid phase transitions.



The simulations are executed using the C++-based LAMMPS engine, while Python is used for automation, data processing, and visualization.



---



\## Overview

\- Large-scale MD simulations using LAMMPS

\- Python-based analysis and visualization pipeline

\- Five simulation cases with varying temperature and forcing conditions

\- Focus on performance, scalability, and clean data analysis



---



\## Project Structure

\- `lammps\_scripts/`  

&nbsp; LAMMPS input scripts for all simulation cases



\- `analysis/`  

&nbsp; Python scripts for processing LAMMPS dump files and generating plots



\- `docs/`  

&nbsp; Project report and supporting documentation



\- `sample\_outputs/`  

&nbsp; Representative plots generated from simulations



---



\## Key Features

\- Simulations up to 60,000 timesteps with ~26,000 particles

\- Efficient data processing using NumPy, Pandas, SciPy, and Matplotlib

\- Spatial indexing using cKDTree to reduce complexity from O(N²) to O(N log N)

\- Automated generation of RDFs, density profiles, and coordination number plots

\- Robust handling of numerical issues such as particle overlap and periodic boundaries



---



\## Technologies Used

\- C++ (LAMMPS core)

\- Python

\- NumPy, Pandas, SciPy, Matplotlib

\- Git \& GitHub



---



\## Notes

Raw simulation dump files are not included due to size constraints.  

The repository contains scripts and representative outputs; full simulations can be reproduced using the provided input files.





