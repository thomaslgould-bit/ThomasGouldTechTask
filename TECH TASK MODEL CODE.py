import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve

# ==============================================================================
# 🌌 SECTION 1: Astrophysical Constants and Utility Functions 
# ==============================================================================

# Constants for the realistic calculation (Question 4)
G = 6.67430e-11   # m³/kg/s²
c = 3e8           # m/s
M_sun = 1.989e30  # kg
KPC_TO_M = 3.086e19 

def create_source_light(x, y, center_x=0.0, center_y=0.0, intensity=1.0, size=0.3):
    """Creates a 2D Gaussian light profile for the source."""
    dx = x - center_x
    dy = y - center_y
    r2 = dx**2 + dy**2
    return intensity * np.exp(-r2 / (2 * size**2))

def calculate_einstein_radius(mass, distance_lens, distance_source):
    """
    Calculates the Einstein radius for a point mass lens.
    Inputs: mass (Solar Masses), distances (kpc). Output: arcseconds.
    """
    D_l = distance_lens * KPC_TO_M
    D_s = distance_source * KPC_TO_M
    D_ls = abs(D_s - D_l)
    mass_kg = mass * M_sun
    
    einstein_radius_rad = np.sqrt((4 * G * mass_kg / (c**2)) * (D_ls / (D_l * D_s)))
    einstein_radius_arcsec = einstein_radius_rad * (180/np.pi) * 3600 
    
    return einstein_radius_arcsec

# ==============================================================================
# 📐 SECTION 2: The Point Mass Lens Model and NUMERICAL SOLVER 
# ==============================================================================

class PointMassLens:
    def __init__(self, einstein_radius=1.0, center_x=0.0, center_y=0.0):
        self.einstein_radius = einstein_radius
        self.center_x = center_x
        self.center_y = center_y
        
    def deflection_angle(self, x, y):
        dx = x - self.center_x
        dy = y - self.center_y
        r = np.sqrt(dx**2 + dy**2)
        r_sq = np.maximum(r**2, 1e-10) 
        alpha_x = (self.einstein_radius**2) * dx / r_sq
        alpha_y = (self.einstein_radius**2) * dy / r_sq
        return alpha_x, alpha_y
    
    def lens_equation_roots(self, pos, x_source, y_source):
        """$\vec{f}(\vec{\theta}) = \vec{\theta} - \vec{\alpha}(\vec{\theta}) - \vec{\beta} = 0$"""
        x_image, y_image = pos[0], pos[1]
        alpha_x, alpha_y = self.deflection_angle(x_image, y_image)
        f_x = x_image - alpha_x - x_source
        f_y = y_image - alpha_y - y_source
        return [f_x, f_y]

def solve_lens_equation(lens, x_source, y_source, initial_guesses=None):
    """**NUMERICAL METHOD (fsolve):** Finds image positions."""
    if initial_guesses is None:
        initial_guesses = [[x_source + 1.0, y_source + 1.0], 
                           [x_source - 1.0, y_source - 1.0], 
                           [-x_source * 0.5, -y_source * 0.5]]
    
    image_positions = []
    
    for guess in initial_guesses:
        try:
            # --- Numerical Root Finding ---
            solution = fsolve(lambda pos: lens.lens_equation_roots(pos, x_source, y_source), guess, xtol=1e-6)
            
            if np.all(np.isreal(solution)):
                is_duplicate = False
                for existing in image_positions:
                    if np.sqrt((solution[0]-existing[0])**2 + (solution[1]-existing[1])**2) < 0.1:
                        is_duplicate = True
                        break
                if not is_duplicate:
                    image_positions.append(solution)
        except:
            continue
            
    return np.array(image_positions)

def simulate_lensed_image(lens, source_x, source_y, grid_size=200, field_of_view=4.0):
    """Simulates the lensed image on a grid using ray-tracing."""
    x = np.linspace(-field_of_view/2, field_of_view/2, grid_size)
    y = np.linspace(-field_of_view/2, field_of_view/2, grid_size)
    X, Y = np.meshgrid(x, y)
    alpha_x, alpha_y = lens.deflection_angle(X, Y)
    source_X = X - alpha_x
    source_Y = Y - alpha_y
    lensed_image = create_source_light(source_X, source_Y, source_x, source_y)
    return X, Y, lensed_image

def plot_results(X, Y, lensed_image, image_positions, lens, source_x, source_y, title):
    """Plots the geometry and the lensed image side-by-side."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Plot Geometry (left)
    ax = axes[0]
    einstein_circle = plt.Circle((lens.center_x, lens.center_y), lens.einstein_radius, 
                                 fill=False, color='red', linestyle='--', linewidth=2, alpha=0.7)
    ax.add_patch(einstein_circle)
    ax.plot(lens.center_x, lens.center_y, 'ro', markersize=10, label='Lens')
    ax.plot(source_x, source_y, 'b^', markersize=8, label='Source')
    if len(image_positions) > 0:
        ax.plot(image_positions[:, 0], image_positions[:, 1], 'g*', 
                 markersize=12, label='Images')
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect('equal')
    ax.set_title('Lensing Geometry'); ax.legend()
    ax.set_xlabel('Image Plane $\\theta_x$'); ax.set_ylabel('Image Plane $\\theta_y$')
    
    # Plot Image (right)
    ax = axes[1]
    fov = X.max() - X.min()
    im = ax.imshow(lensed_image, extent=[-fov/2, fov/2, -fov/2, fov/2], 
                   origin='lower', cmap='hot', vmax=1.0)
    plt.colorbar(im, ax=ax, label='Relative Intensity')
    ax.set_title(title)
    ax.set_xlabel('Image Plane $\\theta_x$'); ax.set_ylabel('Image Plane $\\theta_y$')

    plt.tight_layout()
    plt.show()

# ==============================================================================
# 💻 SECTION 3: MODEL SOLUTIONS
# ==============================================================================

print("\n" + "="*70)
print("PHY3025 Gravitational Lensing - MODEL SOLUTIONS")
print("Using numerical root-finding (fsolve) to solve the lens equation.")
print("="*70)

# --- Q1 & Q2: Image Position and Multiplicity ---

print("\n--- Running Q1 & Q2 Simulations ---")

# Define the lens with the required Einstein Radius (theta_E)
lens_q1 = PointMassLens(einstein_radius=1.0)

# Source position for Q1 (Source at (1.2, 0.5) arcsec)
source_x_q1 = 1.2
source_y_q1 = 0.5

# Find the image positions using the numerical solver
images_q1 = solve_lens_equation(lens_q1, source_x_q1, source_y_q1)

print(f"\nQ1: Found {len(images_q1)} images at:")
for i, pos in enumerate(images_q1):
    print(f"   Image {i+1}: x={pos[0]:.3f}, y={pos[1]:.3f} (Numerical Solution)")
    
# Plot results for Q1
X_q1, Y_q1, lensed_image_q1 = simulate_lensed_image(lens_q1, source_x_q1, source_y_q1)
plot_results(X_q1, Y_q1, lensed_image_q1, images_q1, lens_q1, source_x_q1, source_y_q1, "Q1: Source at (1.2, 0.5)")


# --- Q3: Einstein Ring Simulation ---

print("\n--- Running Q3 Einstein Ring Simulation ---")

# Source position for Q3 (Source at (0.0, 0.0) for perfect alignment)
source_x_q3 = 0.0
source_y_q3 = 0.0

X_q3, Y_q3, lensed_image_q3 = simulate_lensed_image(lens_q1, source_x_q3, source_y_q3)
images_q3 = solve_lens_equation(lens_q1, source_x_q3, source_y_q3) 
# Note: fsolve may not find discrete images for perfect alignment, which is expected.

plot_results(X_q3, Y_q3, lensed_image_q3, images_q3, lens_q1, source_x_q3, source_y_q3, "Q3: Einstein Ring")

# --- Q4: Real-World Scales ---

print("\n--- Running Q4 Real-World Calculation ---")

# Define parameters for the Galaxy Cluster Lens (M=10^14 M_sun, DL=1000 Mpc, DS=2000 Mpc)
mass_cluster = 1e14
dist_lens_cluster = 1000e3 
dist_source_cluster = 2000e3 

er_cluster = calculate_einstein_radius(mass=mass_cluster, 
                                        distance_lens=dist_lens_cluster, 
                                        distance_source=dist_source_cluster)

print(f"\nQ4: Calculated Einstein Radius for Cluster (10^14 M_sun): {er_cluster:.4f} arcsec")