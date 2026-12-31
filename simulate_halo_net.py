import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ==========================================
# 1. PHYSICAL & GALACTIC ISM PARAMETERS
# ==========================================
KPC_TO_CM = 3.08567758e21
R_MW = 15.0          # kpc (Milky Way disk radius)
R_HALO = 75.0        # kpc (5.0 - 5.5 R_MW quiet zone)

# 3D Exponential Disk + Central Bulge Gas/Dust Density Model (cm^-3)
N0_DISK = 1.0        # Midplane hydrogen density at center
R_D = 3.5            # Disk scale length (kpc)
H_Z = 0.3            # Disk scale height (kpc)
N0_BULGE = 10.0      # Central bulge density
R_B = 1.5            # Bulge scale radius (kpc)
N_HALO = 1e-5        # Dilute halo background density (cm^-3)

def ism_density(x, y, z):
    """3D baryonic hydrogen number density n_H(x, y, z) in cm^-3."""
    r_cyl = np.sqrt(x**2 + y**2)
    r_sph = np.sqrt(x**2 + y**2 + z**2)
    rho_disk = N0_DISK * np.exp(-r_cyl / R_D - np.abs(z) / H_Z)
    rho_bulge = N0_BULGE * np.exp(-r_sph / R_B)
    return rho_disk + rho_bulge + N_HALO

def ray_trace_column_density(p1, p2, steps=300):
    """Computes 3D line integral of n_H along segment p1 -> p2 in cm^-2."""
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    dist_kpc = np.linalg.norm(p2 - p1)
    if dist_kpc == 0:
        return 0.0, 0.0
    t = np.linspace(0.0, 1.0, steps)
    pts = p1[None, :] + t[:, None] * (p2 - p1)[None, :]
    dens = ism_density(pts[:, 0], pts[:, 1], pts[:, 2])
    nh_cm2 = np.trapezoid(dens, t) * dist_kpc * KPC_TO_CM
    return dist_kpc, nh_cm2

def extinction_cross_section(wavelength_m):
    """Approximate ISM dust extinction cross-section sigma_ext(lambda) in cm^2."""
    lam_um = wavelength_m * 1e6
    # Normalized to ~5e-22 cm^2 at V-band (0.55 um) with power-law decay
    return 5.0e-22 * (lam_um / 0.55)**(-1.3)

def compute_snr(p1, p2, wavelength_m=1.0e-6, aperture_d=100.0):
    """Computes normalized SNR along 3D path p1 -> p2."""
    dist_kpc, nh = ray_trace_column_density(p1, p2)
    if dist_kpc == 0:
        return np.inf
    sigma_ext = extinction_cross_section(wavelength_m)
    tau = nh * sigma_ext
    
    # Background noise penalty: rises sharply if line of sight passes near bulge
    t = np.linspace(0.0, 1.0, 100)
    pts = np.asarray(p1)[None, :] + t[:, None] * (np.asarray(p2) - np.asarray(p1))[None, :]
    min_r_core = np.min(np.linalg.norm(pts, axis=1))
    bg_noise = 1.0 + 1e4 * np.exp(-min_r_core / 5.0)
    
    # Diffraction + Extinction + Background Noise (normalized to D=1 kpc, lam=1 um)
    diff_factor = (1.0 / dist_kpc)**2 * (1.0e-6 / wavelength_m)**2
    attenuation = np.exp(-min(tau, 700.0))
    return (diff_factor * attenuation) / bg_noise

# ==========================================
# 2. FIGURE 2: 3D RAY-TRACED SNR & 2D HEATMAP
# ==========================================
print("Running 3D Ray-Tracing SNR Sweep...")
angles = np.linspace(0.05, np.pi, 100)
p_start = np.array([R_HALO, 0.0, 0.0])

chord_dists, chord_snrs, perim_snrs = [], [], []
for theta in angles:
    p_end = np.array([R_HALO * np.cos(theta), R_HALO * np.sin(theta), 0.0])
    d_chord = np.linalg.norm(p_end - p_start)
    d_arc = R_HALO * theta
    chord_dists.append(d_chord)
    chord_snrs.append(compute_snr(p_start, p_end, wavelength_m=1.0e-6))
    # Halo vacuum perimeter SNR (pure inverse-square)
    perim_snrs.append((1.0 / d_arc)**2)

# 2D Parameter Sweep: Wavelength vs Impact Parameter (Z-offset of chord)
wavelengths_um = np.logspace(-0.3, 2.0, 50) # 0.5 um to 100 um
z_offsets = np.linspace(0.0, 15.0, 50)      # kpc above galactic plane
snr_grid = np.zeros((len(z_offsets), len(wavelengths_um)))

for i, z_off in enumerate(z_offsets):
    p_a = np.array([R_HALO, 0.0, z_off])
    p_b = np.array([-R_HALO, 0.0, z_off])
    for j, lam_um in enumerate(wavelengths_um):
        snr_val = compute_snr(p_a, p_b, wavelength_m=lam_um * 1e-6)
        snr_grid[i, j] = np.log10(max(snr_val, 1e-30))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
ax1.semilogy(chord_dists, perim_snrs, 'b-', lw=2.2, label='Halo Perimeter Path (Vacuum)')
ax1.semilogy(chord_dists, chord_snrs, 'r--', lw=2.2, label='Direct Chord Path (3D Ray-Traced ISM)')
ax1.axvline(2 * R_HALO, color='gray', ls=':', label=f'Antipodal Chord ({2*R_HALO:.0f} kpc)')
ax1.set_ylim(1e-20, 1e0)
ax1.set_xlabel('Traversal Distance (kpc)', fontsize=11)
ax1.set_ylabel('Normalized SNR (1 $\\mu$m)', fontsize=11)
ax1.set_title('(a) Ray-Traced Chord vs. Halo Perimeter SNR', fontsize=11)
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=9)

im = ax2.imshow(snr_grid, aspect='auto', origin='lower',
                extent=[np.log10(wavelengths_um[0]), np.log10(wavelengths_um[-1]),
                        z_offsets[0], z_offsets[-1]],
                cmap='inferno', vmin=-20, vmax=-4)
cbar = plt.colorbar(im, ax=ax2)
cbar.set_label('$\\log_{10}(\\mathrm{Normalized\\ SNR})$', fontsize=10)
ax2.set_xlabel('$\\log_{10}(\\lambda / \\mu\\mathrm{m})$', fontsize=11)
ax2.set_ylabel('Midplane Clearance $Z$ (kpc)', fontsize=11)
ax2.set_title('(b) 2D Trans-Galactic Extinction Map', fontsize=11)

plt.tight_layout()
plt.savefig('fig2_raytracing_snr.png', dpi=300)
plt.close()

# ==========================================
# 3. GRAPH CONSTRUCTION & LATENCY ANALYSIS
# ==========================================
def build_halo_network(n_eq, mode='ring', z_hub=R_HALO, jitter_kpc=0.0, rng=None):
    """Builds a weighted NetworkX graph for given topology with 3D ray-traced pruning."""
    G = nx.Graph()
    angles = np.linspace(0, 2 * np.pi, n_eq, endpoint=False)
    for i, ang in enumerate(angles):
        pos = np.array([R_HALO * np.cos(ang), R_HALO * np.sin(ang), 0.0])
        if jitter_kpc > 0 and rng is not None:
            pos += rng.normal(0, jitter_kpc, size=3)
        G.add_node(i, pos=pos, role='eq')
        
    # Equatorial ring edges
    for i in range(n_eq):
        j = (i + 1) % n_eq
        p1, p2 = G.nodes[i]['pos'], G.nodes[j]['pos']
        dist = np.linalg.norm(p2 - p1)
        G.add_edge(i, j, dist=dist)
        
    if mode in ['single_polar', 'dual_polar']:
        hub_n = n_eq
        pos_n = np.array([0.0, 0.0, z_hub])
        if jitter_kpc > 0 and rng is not None:
            pos_n += rng.normal(0, jitter_kpc, size=3)
        G.add_node(hub_n, pos=pos_n, role='hub')
        for i in range(n_eq):
            dist = np.linalg.norm(G.nodes[i]['pos'] - pos_n)
            G.add_edge(i, hub_n, dist=dist)
            
    if mode == 'dual_polar':
        hub_s = n_eq + 1
        pos_s = np.array([0.0, 0.0, -z_hub])
        if jitter_kpc > 0 and rng is not None:
            pos_s += rng.normal(0, jitter_kpc, size=3)
        G.add_node(hub_s, pos=pos_s, role='hub')
        for i in range(n_eq):
            dist = np.linalg.norm(G.nodes[i]['pos'] - pos_s)
            G.add_edge(i, hub_s, dist=dist)
            
    return G

def compute_network_metrics(G, hop_delay_tau=0.0):
    """Returns max diameter (in units of tau = R_h/c) and total edge length (in R_h)."""
    if not nx.is_connected(G):
        return np.inf, np.inf
    # Weight = physical distance / R_HALO + hop_delay_tau
    for u, v, d in G.edges(data=True):
        d['latency'] = (d['dist'] / R_HALO) + hop_delay_tau
    
    lengths = dict(nx.all_pairs_dijkstra_path_length(G, weight='latency'))
    # Evaluate diameter among equatorial nodes
    eq_nodes = [n for n, attr in G.nodes(data=True) if attr['role'] == 'eq']
    max_lat = max(lengths[u][v] for u in eq_nodes for v in eq_nodes)
    total_len = sum(d['dist'] for _, _, d in G.edges(data=True)) / R_HALO
    return max_lat, total_len

print("Running Latency & Pareto Frontier Analysis...")
node_counts = np.arange(4, 52, 2)
lat_ring_pure, lat_polar_pure = [], []
lat_ring_hop, lat_polar_hop = [], []
HOP_PENALTY = 0.25 # Relay processing/re-acquisition overhead in units of tau

for n in node_counts:
    g_r = build_halo_network(n, mode='ring')
    g_p = build_halo_network(n, mode='single_polar')
    
    lr0, _ = compute_network_metrics(g_r, hop_delay_tau=0.0)
    lp0, _ = compute_network_metrics(g_p, hop_delay_tau=0.0)
    lr1, _ = compute_network_metrics(g_r, hop_delay_tau=HOP_PENALTY)
    lp1, _ = compute_network_metrics(g_p, hop_delay_tau=HOP_PENALTY)
    
    lat_ring_pure.append(lr0)
    lat_polar_pure.append(lp0)
    lat_ring_hop.append(lr1)
    lat_polar_hop.append(lp1)

# Pareto Sweep over Polar Elevation Z / R_h for N = 20
z_ratios = np.linspace(0.2, 2.0, 40)
pareto_lat, pareto_energy = [], []
for zr in z_ratios:
    g_z = build_halo_network(20, mode='single_polar', z_hub=zr * R_HALO)
    ml, tl = compute_network_metrics(g_z, hop_delay_tau=HOP_PENALTY)
    pareto_lat.append(ml)
    pareto_energy.append(tl)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
ax1.plot(node_counts, lat_ring_pure, 'b--', lw=1.8, label='Equatorial Ring (Pure Propagation)')
ax1.plot(node_counts, lat_ring_hop, 'b-o', ms=4, lw=2.0, label=f'Equatorial Ring ($\\Delta t_{{hop}}={HOP_PENALTY}\\tau$)')
ax1.plot(node_counts, lat_polar_pure, 'r--', lw=1.8, label='Polar Hub Mesh (Pure Propagation)')
ax1.plot(node_counts, lat_polar_hop, 'r-s', ms=4, lw=2.0, label=f'Polar Hub Mesh ($\\Delta t_{{hop}}={HOP_PENALTY}\\tau$)')
ax1.set_xlabel('Number of Equatorial Nodes ($N$)', fontsize=11)
ax1.set_ylabel('Maximum Global Latency ($\\tau = R_h/c$)', fontsize=11)
ax1.set_title('(a) Latency Scaling: Propagation vs. Relay Overhead', fontsize=11)
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=8.5)

sc = ax2.scatter(pareto_energy, pareto_lat, c=z_ratios, cmap='viridis', s=45)
cbar = plt.colorbar(sc, ax=ax2)
cbar.set_label('Polar Hub Elevation ($Z / R_h$)', fontsize=10)
ax2.set_xlabel('Total Network Edge Length ($R_h$ units, Energy Proxy)', fontsize=11)
ax2.set_ylabel('Maximum Global Latency ($\\tau$)', fontsize=11)
ax2.set_title('(b) Energy-Latency Pareto Frontier ($N=20$)', fontsize=11)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig4_latency_pareto.png', dpi=300)
plt.close()

# ==========================================
# 4. MONTE CARLO RESILIENCE SIMULATION
# ==========================================
print("Running Monte Carlo Resilience Simulation (200 trials)...")
rng = np.random.default_rng(42)
N_TRIALS = 200
N_EQ = 20
fail_probs = np.linspace(0.0, 0.35, 8)

res_ring, res_single, res_dual = [], [], []
for p_fail in fail_probs:
    lats_r, lats_s, lats_d = [], [], []
    for _ in range(N_TRIALS):
        for mode, store in [('ring', lats_r), ('single_polar', lats_s), ('dual_polar', lats_d)]:
            G = build_halo_network(N_EQ, mode=mode, jitter_kpc=2.5, rng=rng)
            edges = list(G.edges())
            for u, v in edges:
                if rng.random() < p_fail:
                    G.remove_edge(u, v)
            ml, _ = compute_network_metrics(G, hop_delay_tau=HOP_PENALTY)
            store.append(ml)
    # Connectivity survival rate (fraction of trials where network remains connected)
    res_ring.append(np.mean(np.isfinite(lats_r)) * 100.0)
    res_single.append(np.mean(np.isfinite(lats_s)) * 100.0)
    res_dual.append(np.mean(np.isfinite(lats_d)) * 100.0)

plt.figure(figsize=(7.5, 5))
plt.plot(fail_probs * 100, res_ring, 'b-^', lw=2, label='Equatorial Ring')
plt.plot(fail_probs * 100, res_single, 'r-s', lw=2, label='Single Polar Hub ($N_p=1$)')
plt.plot(fail_probs * 100, res_dual, 'g-o', lw=2, label='Dual Polar Hubs ($N_p=2$, North+South)')
plt.xlabel('Random Link Failure Probability (%)', fontsize=11)
plt.ylabel('Global Network Connectivity Survival (%)', fontsize=11)
plt.title('Monte Carlo Resilience under Spatial Jitter ($\\sigma=2.5$ kpc) & Link Failures', fontsize=11)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig('fig5_mc_resilience.png', dpi=300)
plt.close()

# ==========================================
# 5. PRINT SUMMARY TABLE
# ==========================================
print("\n================ MANUSCRIPT NUMERICAL SUMMARY ================")
print(f"Antipodal Chord SNR (1 um): {chord_snrs[-1]:.3e}")
print(f"Antipodal Halo Perimeter SNR (1 um): {perim_snrs[-1]:.3e}")
print(f"N=20 Ring Latency (Pure): {lat_ring_pure[8]:.3f} tau | (With Hop): {lat_ring_hop[8]:.3f} tau")
print(f"N=20 Polar Latency (Pure): {lat_polar_pure[8]:.3f} tau | (With Hop): {lat_polar_hop[8]:.3f} tau")
print(f"N=50 Ring Latency (With Hop): {lat_ring_hop[-1]:.3f} tau | Polar: {lat_polar_hop[-1]:.3f} tau")
print(f"Survival at 15% Link Failure -> Ring: {res_ring[3]:.1f}%, Single Polar: {res_single[3]:.1f}%, Dual Polar: {res_dual[3]:.1f}%")
print(f"Survival at 25% Link Failure -> Ring: {res_ring[5]:.1f}%, Single Polar: {res_single[5]:.1f}%, Dual Polar: {res_dual[5]:.1f}%")
print("==============================================================")
