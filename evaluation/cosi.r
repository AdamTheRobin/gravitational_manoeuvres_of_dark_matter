# 1. Load the matrix from the TXT file
matrix_data <- as.matrix(read.table("C:/Users/adamc/DaMaGE/evaluation/lololol.txt"))

# Print to verify
print(matrix_data)

# ---------------------------------------
# OPTION 1: 3D Surface Plot (Plotly)
# ---------------------------------------
# Install plotly if not installed
if (!requireNamespace("plotly", quietly = TRUE)) install.packages("plotly")

library(plotly)

# Create an interactive 3D surface plot
fig <- plot_ly(
  z = matrix_data,
  type = 'surface'
)

# Show the plot
fig


# ---------------------------------------
# OPTION 2: 3D Bar Plot (rgl)
# ---------------------------------------
# Install rgl if not installed
if (!requireNamespace("rgl", quietly = TRUE)) install.packages("rgl")

library(rgl)

# Get matrix dimensions
nr <- nrow(matrix_data)
nc <- ncol(matrix_data)

# Generate x, y, and z coordinates
x <- rep(1:nc, each=nr)
y <- rep(1:nr, nc)
z <- as.vector(matrix_data)

# Open a 3D plot
open3d()
plot3d(x, y, z, type="h", col="blue", lwd=5, xlab="X", ylab="Y", zlab="Value")
