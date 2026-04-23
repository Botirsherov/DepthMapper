# 📡 DepthMapper — Day 18
### Real-time Monocular Depth Estimation & Point Cloud Export

**DepthMapper** is a "Software LiDAR" application that uses the **MiDaS** neural network to estimate depth from a single 2D webcam feed. It simulates the data structure of hardware depth sensors like Time-of-Flight (ToF) or structured light cameras.

---

## 🚀 Key Features
* **AI Depth Mapping:** Runs MiDaS-small via PyTorch Hub for real-time inference.
* **Range Finder UI:** Calculates the average depth of the center region to determine if objects are `NEAR`, `MID`, or `FAR`.
* **Depth Histogram:** Visualizes the distribution of depth values across the scene.
* **Point Cloud Export:** Generates a `.csv` file with $x, y, depth$ coordinates for spatial analysis.

---

## 🛠️ Installation

1.  **Activate your virtual environment:**
    ```powershell
    .venv\Scripts\activate
    ```

2.  **Install dependencies:**
    ```bash
    pip install torch torchvision timm opencv-python numpy matplotlib
    ```

3.  **Run the script:**
    ```bash
    python main.py
    ```

---

## 🎮 Controls
| Key | Action |
| :--- | :--- |
| **`s`** | **Save CSV:** Exports a subsampled point cloud to `point_cloud.csv`. |
| **`h`** | **Histogram:** Displays a graph of current depth distribution. |
| **`q`** | **Quit:** Closes the application. |

---

## 🧠 Hardware Concept: Software LiDAR
In professional robotics, sensors like **LiDAR** or **Stereo Cameras** provide 3D data. This project emulates that workflow:
1.  **Sensing:** The MiDaS model acts as the "sensor" to perceive distance.
2.  **Processing:** Normalizing data to a 0.0–1.0 range.
3.  **Structure:** Exporting data as a "Point Cloud" (a set of data points in space).

---

## 📋 Troubleshooting
* **`ModuleNotFoundError: No module named 'timm'`**: Run `pip install timm` specifically inside your virtual environment.
* **`Trust this repository (y/N)?`**: Type `y` and press Enter. This allows PyTorch to download the necessary backbone weights.
* **Slow FPS:** This is normal on CPUs. The script processes every 3rd frame to optimize performance.