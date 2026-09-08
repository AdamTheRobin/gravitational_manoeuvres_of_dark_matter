import sys
import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QListWidget, QLabel, QSplitter
)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

"""
# --- příklad dat ---
data = {
    "Red Dwarf": {
        "velocity": {
            "type": "heatmap",
            "data": np.random.rand(50, 50),
            "xlabel": "Velocity X (km/s)",
            "ylabel": "Velocity Y (km/s)",
            "extent": [-250, 250, -250, 250],
        },
        "positions": {
            "type": "scatter",
            "data": pd.DataFrame({"x": np.random.rand(200), "y": np.random.rand(200)}),
            "xlabel": "Radius (kpc)",
            "ylabel": "Luminosity (L☉)",
        },
    },
    "Giant": {
        "velocity": {
            "type": "heatmap",
            "data": np.random.rand(50, 50) * 2,
            "xlabel": "Velocity X (km/s)",
            "ylabel": "Velocity Y (km/s)",
            "extent": [-300, 300, -300, 300],
        },
        "positions": {
            "type": "scatter",
            "data": pd.DataFrame({"x": np.random.rand(200), "y": np.random.rand(200)}),
            "xlabel": "Radius (kpc)",
            "ylabel": "Luminosity (L☉)",
        },
    },
}
"""


class StarViewer(QWidget):
    def __init__(self, data):
        super().__init__()
        self.data = data
        self.last_dataset_name = None

        # layout
        main_layout = QHBoxLayout(self)
        splitter = QSplitter()
        main_layout.addWidget(splitter)

        # levý panel
        self.star_list = QListWidget()
        for star_type in data.keys():
            self.star_list.addItem(star_type)

        self.dataset_list = QListWidget()

        left_layout = QVBoxLayout()
        left_widget = QWidget()
        left_layout.addWidget(QLabel("Star type"))
        left_layout.addWidget(self.star_list)
        left_layout.addWidget(QLabel("Dataset"))
        left_layout.addWidget(self.dataset_list)
        left_widget.setLayout(left_layout)

        # pravý panel
        self.figure = Figure()
        self.canvas = FigureCanvas(self.figure)

        splitter.addWidget(left_widget)
        splitter.addWidget(self.canvas)
        splitter.setSizes([200, 600])

        # signály
        self.star_list.currentTextChanged.connect(self.populate_datasets)
        self.dataset_list.currentTextChanged.connect(self.show_plot)

    def populate_datasets(self, star_type):
        """Po kliknutí na hvězdu naplní seznam datasetů a pokusí se zachovat výběr"""
        if not star_type or star_type not in self.data:
            self.clear_plot()
            return

        previous_dataset = self.last_dataset_name
        self.dataset_list.blockSignals(True)
        self.dataset_list.clear()
        for key in self.data[star_type].keys():
            self.dataset_list.addItem(key)
        self.dataset_list.blockSignals(False)

        # zachování výběru
        if previous_dataset and previous_dataset in self.data[star_type]:
            matching_items = self.dataset_list.findItems(previous_dataset, Qt.MatchFlag.MatchExactly)
            if matching_items:
                self.dataset_list.setCurrentItem(matching_items[0])
                self.show_plot(previous_dataset)
                return

        self.clear_plot()

    def show_plot(self, dataset_name):
        """Po kliknutí na dataset zobrazí příslušný graf"""
        if not dataset_name:
            return

        star_item = self.star_list.currentItem()
        if not star_item:
            return
        star_type = star_item.text()

        if star_type not in self.data or dataset_name not in self.data[star_type]:
            return

        self.last_dataset_name = dataset_name
        dataset_info = self.data[star_type][dataset_name]

        plot_type = dataset_info.get("type", "heatmap")
        item = dataset_info["data"]
        xlabel = dataset_info.get("xlabel", "")
        ylabel = dataset_info.get("ylabel", "")
        extent = dataset_info.get("extent", None)
        cbounds = dataset_info.get("cbounds", None)   # ← přidáno
        linthresh = dataset_info.get("linthresh", None)
        self.figure.clear()
        ax = self.figure.add_subplot(111)

        # --- vykreslení podle typu ---
        if plot_type == "scatter":
            if isinstance(item, pd.DataFrame) and {"x", "y"} <= set(item.columns):
                ax.scatter(item["x"], item["y"], s=20, alpha=0.7)
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)
                ax.set_title(f"{star_type} - {dataset_name}")
            else:
                ax.text(0.5, 0.5, "Invalid scatter data",
                        ha="center", va="center", fontsize=12, color="red")

        elif plot_type == "histogram":
            if isinstance(item, pd.DataFrame) and {"x", "y"} <= set(item.columns):
                ax.bar(item["x"], item["y"], width=item["bin_width"], color="cornflowerblue", edgecolor="royalblue")
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)
                ax.set_title(f"{star_type} - {dataset_name}")
            else:
                ax.text(0.5, 0.5, "Invalid scatter data",
                        ha="center", va="center", fontsize=12, color="red")

        elif plot_type == "symlog_hist" :
            if isinstance(item, pd.DataFrame) and {"x", "y"} <= set(item.columns):
                ax.bar(item["x"], item["y"], width=item["bin_width"], color="cornflowerblue", edgecolor="royalblue")
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)
                ax.set_yscale("symlog", linthresh=linthresh)
                ax.set_title(f"{star_type} - {dataset_name}")
            else:
                ax.text(0.5, 0.5, "Invalid scatter data",
                        ha="center", va="center", fontsize=12, color="red")

        elif plot_type == "heatmap":
            if isinstance(item, np.ndarray):
                # --- použije cbounds, pokud existují ---
                vmin, vmax = (cbounds if cbounds is not None else (None, None))
                im = ax.imshow(
                    item,
                    origin="lower",
                    cmap="viridis",
                    aspect="auto",
                    extent=extent,
                    vmin=vmin,
                    vmax=vmax
                )
                self.figure.colorbar(im, ax=ax, label=dataset_name)
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)
                ax.set_title(f"{star_type} - {dataset_name}")
            else:
                ax.text(0.5, 0.5, "Invalid heatmap data",
                        ha="center", va="center", fontsize=12, color="red")

        else:
            ax.text(0.5, 0.5, f"Unknown plot type: {plot_type}",
                    ha="center", va="center", fontsize=12, color="red")

        self.figure.tight_layout()
        self.canvas.draw()

    def clear_plot(self):
        """Vymaže aktuální graf"""
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.text(0.5, 0.5, "Select a dataset", ha="center", va="center", fontsize=12, color="gray")
        self.figure.tight_layout()
        self.canvas.draw()

def show_data(data):
    app = QApplication(sys.argv)
    viewer = StarViewer(data)
    viewer.resize(1000, 600)
    viewer.setWindowTitle("Star Data Viewer (with 'type')")
    viewer.show()
    sys.exit(app.exec())

def prepare_scatter(x,y, xlabel, ylabel):
    df = pd.DataFrame({"x": x, "y": y})
    return {
        "type": "scatter",
        "data": df,
        "xlabel": xlabel,
        "ylabel": ylabel,
    }

def prepare_histogram(x, y, bin_width, xlabel, ylabel):
    df = pd.DataFrame({"x": x, "y": y, "bin_width": bin_width})
    return {
        "type": "histogram",
        "data": df,
        "xlabel": xlabel,
        "ylabel": ylabel,
    }

def prepare_symlog_histogram(x, y, bin_width, xlabel, ylabel, linthresh):
    df = pd.DataFrame({"x": x, "y": y, "bin_width": bin_width, "linthresh": linthresh})
    return {
        "type": "symlog_hist",
        "data": df,
        "xlabel": xlabel,
        "ylabel": ylabel,
        "linthresh": linthresh,
    }


def prepare_heatmap(matrix, xlabel, ylabel, extent=None, cbounds=None):
    return {
        "type": "heatmap",
        "data": matrix,
        "xlabel": xlabel,
        "ylabel": ylabel,
        "extent": extent,
        "cbounds": cbounds
    }



if __name__ == "__main__":
    x = np.random.randn(100)
    y = np.sin(x)

    data = {
        "Red Dwarf": {
            "velocity": prepare_scatter(x, y, "Velocity X (km/s)", "Velocity Y (km/s)") },
    "Giant": {"cosi" : prepare_scatter(x,np.cos(y), "Radius (kpc)", "Luminosity (L☉)"),
              "heatmap_velocity": prepare_heatmap(np.random.rand(50,50)*2, "Velocity X (km/s)", "Velocity Y (km/s)", extent=[-300,300,-300,300])}
    }

    show_data(data)
