import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd


def plot_trajectories(x_norms: np.array, px_norms: np.array):
	with sns.axes_style("whitegrid"):
		sns.scatterplot(
			x = x_norms.ravel(),
			y = px_norms.ravel(),
			color = "red", 
			alpha = 0.6, 
			s = 5,
		)

		plt.xlabel("X")
		plt.ylabel("PX")

		plt.show()

def plot_separatrix(x_stable, px_stable, x_unstable, px_unstable, septum_aperture, x0, px0, x1, px1):
	with sns.axes_style("whitegrid"):
		sns.scatterplot(
			x = x_unstable, y = px_unstable,
			s = 10, color = "tab:red",
			label = "Unstable track",
		)

		sns.scatterplot(
			x = x_stable, y = px_stable,
			s = 10, color = "black",
			label = "Stable track",
		)

		plt.axvline(
			x = septum_aperture, color = "tab:blue", 
			label = "Septum", lw = 2.0, 
			ls = 'dashed'
		)

		plt.plot(
			[x0, x1], [px0, px1], '-', 
			color = "tab:orange", label = "Septum crossing")

		plt.xlabel("x [m]")
		plt.ylabel("px [rad]")
		plt.legend()
		
		plt.show()

def plot_ransac_search(p, L, inliers):
	data = pd.DataFrame({
		'x': p[:, 0],
		'px': p[:, 1],
		'group': np.where(inliers, "Inliers", "Outliers")
	})

	with sns.axes_style("whitegrid"):
		sns.scatterplot(
			data = data,
			x = 'x',
			y = 'px',
			hue = 'group',
			palette = {
				'Inliers': 'tab:red',
				'Outliers': 'tab:blue'
			},
			s = 10,
			alpha = 1.0
		)
		
		plt.plot(L[:, 0], L[:, 1], '-', linewidth = 1.0, color = "tab:red")
		
		plt.xlabel('x')
		plt.ylabel('p_x')
		plt.show()

def plot_separatrix_triangle(separatrix, lines_properties):
	with sns.axes_style("whitegrid"):
		x_range = np.linspace(min(separatrix['x']), max(separatrix['x']))
		
		for i in range(3):
			line = lines_properties[i]['a'] * x_range + lines_properties[i]['b']
			line_y_range = (line > min(separatrix['px'])) & (line < max(separatrix['px']))
			
			plt.plot(x_range[line_y_range], line[line_y_range], '-', color = "tab:orange")

		plt.show()