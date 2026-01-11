import argparse
import re
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import binned_statistic
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
from datetime import datetime

plt.rcParams.update({'figure.max_open_warning': 0})

# -------------------------
# Utils to parse LAMMPS dump
# -------------------------
def detect_columns_from_header(lines):
    # header example: "ITEM: ATOMS id type x y z vx vy ..."
    for ln in lines:
        if ln.startswith("ITEM: ATOMS"):
            cols = ln.strip().split()[2:]  # after "ITEM: ATOMS"
            return cols
    # fallback common columns
    return ['id','type','x','y','z']

def read_lammps_dump(dumpfile, max_frames=None):
    """
    Reads a LAMMPS dump (text) and returns a list of frames.
    Each frame is a dict: {'timestep':int, 'box': [xlo,xhi,ylo,yhi,zlo,zhi], 'atoms':pd.DataFrame}
    """
    frames = []
    with open(dumpfile,'r') as f:
        lines = f.readlines()

    i = 0
    nlines = len(lines)
    cols = None
    frame_count = 0
    while i < nlines:
        if lines[i].startswith("ITEM: TIMESTEP"):
            i += 1
            timestep = int(lines[i].strip()); i += 1
            # number of atoms
            if not lines[i].startswith("ITEM: NUMBER OF ATOMS"):
                raise ValueError("Unexpected dump format near line {}: {}".format(i, lines[i]))
            i += 1
            natoms = int(lines[i].strip()); i += 1
            # box bounds
            if not lines[i].startswith("ITEM: BOX BOUNDS"):
                raise ValueError("Unexpected dump format near line {}: {}".format(i, lines[i]))
            header = lines[i].strip(); i += 1
            # parse 3 lines of box
            xline = lines[i].split(); i+=1
            yline = lines[i].split(); i+=1
            zline = lines[i].split(); i+=1
            xlo, xhi = float(xline[0]), float(xline[1])
            ylo, yhi = float(yline[0]), float(yline[1])
            zlo, zhi = float(zline[0]), float(zline[1])
            # atoms header
            if not lines[i].startswith("ITEM: ATOMS"):
                raise ValueError("Expected ITEM: ATOMS at line {}".format(i))
            atoms_header = lines[i].strip(); i+=1
            # detect cols
            if cols is None:
                cols = atoms_header.split()[2:]
            # read natoms lines
            data = []
            for _ in range(natoms):
                parts = lines[i].split(); i+=1
                # convert strings to floats/ints where possible
                data.append(parts)
            # create df
            df = pd.DataFrame(data, columns=cols)
            # convert numeric columns
            for c in cols:
                try:
                    df[c] = pd.to_numeric(df[c])
                except:
                    pass
            frames.append({'timestep':timestep,
                           'box':(xlo,xhi,ylo,yhi,zlo,zhi),
                           'atoms':df})
            frame_count += 1
            if max_frames is not None and frame_count >= max_frames:
                break
        else:
            i += 1
    return frames

# -------------------------
# Analysis functions
# -------------------------
def center_of_mass(atoms_df, mass_map=None):
    # requires 'type' and 'x','y','z'
    if mass_map is None:
        m = np.ones(len(atoms_df))
    else:
        m = atoms_df['type'].map(mass_map).values
    coords = atoms_df[['x','y','z']].values.astype(float)
    com = (m[:,None] * coords).sum(axis=0) / m.sum()
    return com, m.sum()

def thickness_z(box):
    zlo, zhi = box[4], box[5]
    return zhi - zlo

def density_profile_z(atoms_df, box, mass_map=None, nbins=100):
    zlo, zhi = box[4], box[5]
    z = atoms_df['z'].astype(float).values
    if mass_map is None:
        masses = np.ones_like(z)
    else:
        masses = atoms_df['type'].map(mass_map).values
    bins = np.linspace(zlo, zhi, nbins+1)
    mass_per_bin, edges = np.histogram(z, bins=bins, weights=masses)
    bin_vol = (box[1]-box[0])*(box[3]-box[2])*(edges[1]-edges[0])
    density = mass_per_bin / bin_vol
    z_centers = 0.5*(edges[:-1]+edges[1:])
    return z_centers, density

def wrap_coordinates(coords, box):
    """Wrap coordinates into the periodic box"""
    xlo, xhi, ylo, yhi, zlo, zhi = box
    Lx = xhi - xlo
    Ly = yhi - ylo
    Lz = zhi - zlo
    
    wrapped = coords.copy()
    wrapped[:, 0] = xlo + np.mod(coords[:, 0] - xlo, Lx)
    wrapped[:, 1] = ylo + np.mod(coords[:, 1] - ylo, Ly)
    wrapped[:, 2] = zlo + np.mod(coords[:, 2] - zlo, Lz)
    
    return wrapped

def compute_rdf(atoms_df, box, rmax=None, dr=0.1, types=None):
    # Simple RDF for all atoms (or between types)
    coords = atoms_df[['x','y','z']].astype(float).values
    
    # Wrap coordinates into periodic box
    coords = wrap_coordinates(coords, box)
    
    Lx = box[1]-box[0]; Ly = box[3]-box[2]; Lz = box[5]-box[4]
    vol = Lx*Ly*Lz
    N = len(coords)
    if rmax is None:
        rmax = min(Lx,Ly,Lz)/2.0
    
    try:
        tree = cKDTree(coords, boxsize=(Lx, Ly, Lz))
    except ValueError as e:
        print(f"Warning: Could not create KDTree for RDF: {e}")
        # Return dummy RDF
        rs = np.arange(0.0, rmax+dr, dr)
        r_centers = 0.5*(rs[:-1]+rs[1:])
        return r_centers, np.zeros(len(r_centers))
    
    rs = np.arange(0.0, rmax+dr, dr)
    gr = np.zeros(len(rs)-1)
    
    # Sample subset for speed if N is large
    sample_size = min(N, 1000)
    sample_indices = np.random.choice(N, sample_size, replace=False)
    
    for i in sample_indices:
        dists, _ = tree.query(coords[i], k=min(N, 100), distance_upper_bound=rmax)
        # query returns padded infs for missing; filter
        dists = dists[np.isfinite(dists)]
        # remove self (0)
        dists = dists[dists>1e-9]
        hist, _ = np.histogram(dists, bins=rs)
        gr += hist
    
    # normalization
    shell_vol = 4/3*np.pi*(rs[1:]**3 - rs[:-1]**3)
    number_density = N/vol
    gr = gr / (sample_size * shell_vol * number_density)
    r_centers = 0.5*(rs[:-1]+rs[1:])
    return r_centers, gr

def coordination_numbers(atoms_df, box, cutoff=1.2):
    coords = atoms_df[['x','y','z']].astype(float).values
    
    # Wrap coordinates into periodic box
    coords = wrap_coordinates(coords, box)
    
    Lx = box[1]-box[0]; Ly = box[3]-box[2]; Lz = box[5]-box[4]
    
    try:
        tree = cKDTree(coords, boxsize=(Lx, Ly, Lz))
        counts = tree.query_ball_tree(tree, r=cutoff)
        # counts is list of neighbors incl self; subtract 1
        cn = np.array([len(lst)-1 for lst in counts])
    except ValueError as e:
        print(f"Warning: Could not compute coordination numbers: {e}")
        cn = np.zeros(len(coords))
    
    return cn

def voxel_porosity(atoms_df, box, voxel_res=1.0, atom_radius=0.5):
    """
    A simple voxel occupancy porosity: mark voxels that are within atom_radius of any atom center
    as 'solid', others 'void'. Returns porosity (void fraction) and 3D occupancy array.
    voxel_res: approximate voxel size (Å or simulation units)
    atom_radius: radius used to mark occupied voxels
    """
    xlo,xhi,ylo,yhi,zlo,zhi = box
    nx = max(4, int(np.ceil((xhi-xlo)/voxel_res)))
    ny = max(4, int(np.ceil((yhi-ylo)/voxel_res)))
    nz = max(4, int(np.ceil((zhi-zlo)/voxel_res)))
    xs = np.linspace(xlo, xhi, nx)
    ys = np.linspace(ylo, yhi, ny)
    zs = np.linspace(zlo, zhi, nz)
    gx,gy,gz = np.meshgrid(xs, ys, zs, indexing='ij')
    grid_pts = np.vstack([gx.ravel(), gy.ravel(), gz.ravel()]).T
    coords = atoms_df[['x','y','z']].astype(float).values
    
    # Wrap coordinates
    coords = wrap_coordinates(coords, box)
    
    try:
        tree = cKDTree(coords, boxsize=(xhi-xlo,yhi-ylo,zhi-zlo))
        # for each grid point, find distance to nearest atom
        dists, _ = tree.query(grid_pts, k=1)
        occupied = (dists <= atom_radius).reshape((nx,ny,nz))
        porosity = 1.0 - (occupied.sum() / occupied.size)
    except ValueError as e:
        print(f"Warning: Could not compute porosity: {e}")
        occupied = np.zeros((nx,ny,nz), dtype=bool)
        porosity = 1.0
    
    return porosity, occupied, (xs,ys,zs)

def parse_mass_map(mass_map_str):
    # "1:12.01,2:14.01"
    res = {}
    if mass_map_str is None: return None
    for pair in mass_map_str.split(','):
        if not pair.strip(): continue
        t,m = pair.split(':')
        res[int(t.strip())] = float(m.strip())
    return res

# -------------------------
# Log file parsing for stress/strain (very heuristic)
# -------------------------
def parse_lammps_log_for_stress(logfile):
    """
    Very simple heuristic extraction:
    looks for lines containing columns like 'Step' 'Strain' 'Pxx' or 'c_thermo' output.
    Returns a DataFrame if found, else None.
    """
    with open(logfile,'r') as f:
        txt = f.read()
    # attempt to find the last thermo table with headers e.g. "Step Temp Press Pxx ..."
    tables = re.findall(r'\n\s*Step[^\n]*\n(?:[ \t]*[-0-9.eE+]+\s+[^\n]*\n)+', txt)
    if not tables:
        return None
    # pick last table
    table = tables[-1].strip().splitlines()
    header = re.split(r'\s+', table[0].strip())
    rows = []
    for r in table[1:]:
        parts = re.split(r'\s+', r.strip())
        if len(parts) >= len(header):
            rows.append(parts[:len(header)])
    df = pd.DataFrame(rows, columns=header).apply(pd.to_numeric, errors='coerce')
    return df

# -------------------------
# Main orchestration
# -------------------------
def analyze_dump_frames(frames, mass_map=None, outdir='results', rdf_dr=0.1, rdf_rmax=None,
                        coord_cutoff=1.2, voxel_res=1.0, atom_radius=0.5):
    os.makedirs(outdir, exist_ok=True)
    summary_rows = []
    for idx, frame in enumerate(tqdm(frames, desc='Analyzing frames')):
        ts = frame['timestep']
        atoms = frame['atoms']
        box = frame['box']
        com, total_mass = center_of_mass(atoms, mass_map)
        natoms = len(atoms)
        thickness = thickness_z(box)
        # density
        vol = (box[1]-box[0])*(box[3]-box[2])*(box[5]-box[4])
        if mass_map is None:
            total_mass_est = natoms
        else:
            total_mass_est = atoms['type'].map(mass_map).sum()
        bulk_density = total_mass_est / vol
        areal_density = total_mass_est / ((box[1]-box[0])*(box[3]-box[2]))
        # density profile
        zc, dens_prof = density_profile_z(atoms, box, mass_map, nbins=200)
        # rdf
        rcent, gr = compute_rdf(atoms, box, rmax=rdf_rmax, dr=rdf_dr)
        # coordination
        cn = coordination_numbers(atoms, box, cutoff=coord_cutoff)
        # porosity
        porosity, occupied, grid_xyz = voxel_porosity(atoms, box, voxel_res=voxel_res, atom_radius=atom_radius)
        # save per-frame CSV
        out_csv = os.path.join(outdir, f'frame_{idx}_atoms.csv')
        atoms.to_csv(out_csv, index=False)
        # save density profile plot
        plt.figure(figsize=(6,3))
        plt.plot(zc, dens_prof)
        plt.xlabel('z')
        plt.ylabel('mass density')
        plt.title(f'Density profile (timestep {ts})')
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f'frame_{idx}_density_profile.png'))
        plt.close()
        # rdf plot
        plt.figure(figsize=(5,4))
        plt.plot(rcent, gr)
        plt.xlabel('r')
        plt.ylabel('g(r)')
        plt.title(f'RDF (t={ts})')
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f'frame_{idx}_rdf.png'))
        plt.close()
        # coordination histogram
        plt.figure(figsize=(5,3))
        plt.hist(cn, bins=range(0, int(cn.max())+2) if cn.max() > 0 else [0,1])
        plt.xlabel('coordination number')
        plt.ylabel('count')
        plt.title(f'CN histogram (t={ts})')
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f'frame_{idx}_cn_hist.png'))
        plt.close()
        # porosity slice (middle z)
        xs,ys,zs = grid_xyz
        nx,ny,nz = occupied.shape
        mid = nz//2
        slice_img = occupied[:,:,mid].T  # transpose for nice orientation
        plt.figure(figsize=(4,4))
        plt.imshow(slice_img, origin='lower', extent=[xs[0], xs[-1], ys[0], ys[-1]])
        plt.title(f'Occupied voxels slice (t={ts})')
        plt.xlabel('x'); plt.ylabel('y')
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f'frame_{idx}_porosity_slice.png'))
        plt.close()
        # summary
        summary_rows.append({
            'frame_idx': idx, 'timestep': ts, 'natoms': natoms, 'total_mass_est': total_mass_est,
            'thickness': thickness, 'bulk_density': bulk_density, 'areal_density': areal_density,
            'porosity': porosity
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(outdir, 'summary.csv'), index=False)
    return summary_df

def fit_youngs_modulus(strain, stress, strain_max=0.01):
    """Fit linear region (strain <= strain_max) to get slope ~ modulus."""
    mask = (strain >= 0) & (strain <= strain_max)
    if mask.sum() < 2:
        mask = np.argsort(strain)[:5]  # fallback: first few points
    slope, intercept = np.polyfit(strain[mask], stress[mask], 1)
    return slope, intercept

# -------------------------
# Create unique output directory
# -------------------------
def create_unique_outdir(base_dir='RESULTS', case_name=None):
    """
    Creates a unique timestamped directory to avoid overwriting previous results.
    Format: RESULTS_CASE_YYYYMMDD_HHMMSS
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if case_name:
        dirname = f"{base_dir}_{case_name}_{timestamp}"
    else:
        dirname = f"{base_dir}_{timestamp}"
    os.makedirs(dirname, exist_ok=True)
    return dirname

# -------------------------
# CLI
# -------------------------
def main():
    p = argparse.ArgumentParser(description="Analyze LAMMPS dump for paper/sheet characteristics")
    p.add_argument('--dump', required=True, help='LAMMPS dump file (text)')
    p.add_argument('--log', help='Optional LAMMPS log file for stress/strain')
    p.add_argument('--mass_map', help='Comma separated type:mass pairs, e.g. "1:12.01,2:14.01"')
    p.add_argument('--outdir', default='RESULTS', help='Base output directory name (will be timestamped)')
    p.add_argument('--case_name', help='Optional case name to include in output folder (e.g., case1, case2)')
    p.add_argument('--rdf_dr', type=float, default=0.1, help='RDF bin width')
    p.add_argument('--rdf_rmax', type=float, default=None, help='RDF max r')
    p.add_argument('--coord_cutoff', type=float, default=1.2, help='Cutoff for coordination number')
    p.add_argument('--voxel_res', type=float, default=1.0, help='Voxel resolution for porosity')
    p.add_argument('--atom_radius', type=float, default=0.5, help='Atom radius for porosity occupancy')
    p.add_argument('--max_frames', type=int, default=10, help='How many frames from dump to analyze (default 10)')
    args = p.parse_args()

    mass_map = parse_mass_map(args.mass_map)
    
    # Create unique timestamped output directory
    outdir = create_unique_outdir(base_dir=args.outdir, case_name=args.case_name)
    print(f"\n{'='*60}")
    print(f"Results will be saved to: {outdir}")
    print(f"{'='*60}\n")

    print("Reading dump file...")
    frames = read_lammps_dump(args.dump, max_frames=args.max_frames)
    print(f"Found {len(frames)} frames.\n")

    summary_df = analyze_dump_frames(frames, mass_map=mass_map, outdir=outdir,
                                     rdf_dr=args.rdf_dr, rdf_rmax=args.rdf_rmax,
                                     coord_cutoff=args.coord_cutoff, voxel_res=args.voxel_res,
                                     atom_radius=args.atom_radius)
    
    print(f"\n{'='*60}")
    print(f"✓ Analysis complete!")
    print(f"✓ Summary saved to: {os.path.join(outdir, 'summary.csv')}")
    print(f"✓ Total frames analyzed: {len(frames)}")
    print(f"{'='*60}\n")

    if args.log:
        print("Attempting to parse log file...")
        df_log = parse_lammps_log_for_stress(args.log)
        if df_log is None:
            print("No thermo table found in log file.")
        else:
            print(f"Extracted {len(df_log)} rows from log file")

    print("Done! 🎉\n")

if __name__ == '__main__':
    main()
