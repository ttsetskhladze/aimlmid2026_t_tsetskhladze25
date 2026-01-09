import numpy as np

# Data extracted from blue dots
x = np.array([-8.80, -6.30, -3.60, -1.10, 1.30, 3.70, 6.30, 8.70, 9.90])
y = np.array([-6.70, -4.40, -2.00, 0.40, 2.10, 4.30, 6.40, 8.10, 9.10])

# Calculate Pearson correlation coefficient
r = np.corrcoef(x, y)[0, 1]

print("Pearson correlation coefficient r =", r)
