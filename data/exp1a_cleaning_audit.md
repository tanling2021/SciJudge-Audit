# Exp 1A Surface-Cleaning Audit (50 items)
- Changed: **47/50** | Mean skeleton similarity: **0.9795** | Min: **0.5035** | Fallbacks: **3**

Recomputed from the final text in `exp1a_pairs_50.jsonl`. `src/fix_exp1a_fallbacks.py` updated three rows and their fallback flags, leaving the original similarity and length-ratio fields stale. The examples below describe the initial pass.

## `075d1ce4cbe5-00` (sim=1.0)
- Fixes: ['Replaced hyphen in citation range [2]-[5] with en dash [2]–[5].']
- **Raw PDF**: The current state of the art for the task of localization is matching live lidar scans to preconstructed lidar maps [1]. Lidar sensors are capable of capturing high-definition maps, which can then be used to achieve accurate localization. However, lidar measurements can be affected or completely blocked by precipitatio
- **Cleaned**: The current state of the art for the task of localization is matching live lidar scans to preconstructed lidar maps [1]. Lidar sensors are capable of capturing high-definition maps, which can then be used to achieve accurate localization. However, lidar measurements can be affected or completely blocked by precipitatio

## `075d1ce4cbe5-01` (sim=1.0)
- Fixes: ["split glued word 'pointcloud' into 'point cloud'"]
- **Raw PDF**: Our overall pipeline architecture is presented in Figure 2. The input to the pipeline is a single radar intensity scan. A Cartesian representation of the scan, normalized to have a maximum pixel value of one, is used as input to the network, whereas an unnormalized polar representation is fed to the point-extraction mo
- **Cleaned**: Our overall pipeline architecture is presented in Figure 2. The input to the pipeline is a single radar intensity scan. A Cartesian representation of the scan, normalized to have a maximum pixel value of one, is used as input to the network, whereas an unnormalized polar representation is fed to the point-extraction mo

## `075d1ce4cbe5-02` (sim=1.0)
- Fixes: ["de-glued 'pointclouds' -> 'point clouds'"]
- **Raw PDF**: Owing to the unique advantages and disadvantages of lidar and radar, there has been interest in multi-modal radar-lidar localization. By localizing using radar scans against already available high-quality lidar maps, the goal is to achieve near state-of-the-art localization performance, while being resilient to all wea
- **Cleaned**: Owing to the unique advantages and disadvantages of lidar and radar, there has been interest in multi-modal radar-lidar localization. By localizing using radar scans against already available high-quality lidar maps, the goal is to achieve near state-of-the-art localization performance, while being resilient to all wea

## `075d1ce4cbe5-03` (sim=0.9964)
- Fixes: ['5 . 0 -> 5.0', '1 . 0 -> 1.0', '1 e - 4 -> $1e-4$', '50 , 000 -> 50,000', 'lossweighting -> loss-weighting', '$\\alpha = \\beta = \\gamma = 1$.', '0 ◦ to 360 ◦ -> $0^\\circ$ to $360^\\circ$', '0 . 01 -> 0.01', '0 . 4 -> 0.4']
- **Raw PDF**: To mirror [2], we used point-to-point ICP with a trim distance of 5 . 0 m and a Cauchy robust loss with a parameter of 1 . 0 . We trained using the Adam [41] optimizer with a learning rate of 1 e - 4 and a batch size of 5. Approximately 50 , 000 samples from 12 trajectories were used for training. The lossweighting par
- **Cleaned**: To mirror [2], we used point-to-point ICP with a trim distance of 5.0 m and a Cauchy robust loss with a parameter of 1.0. We trained using the Adam [41] optimizer with a learning rate of $1e-4$ and a batch size of 5. Approximately 50,000 samples from 12 trajectories were used for training. The loss-weighting parameters

## `075d1ce4cbe5-04` (sim=1.0)
- Fixes: ["Split glued word 'pointclouds' into 'point clouds'."]
- **Raw PDF**: In our previous work, we have found that CFAR-based point detectors work well for generating radar pointclouds. These can subsequently be matched to prebuilt lidar maps using ICP to yield state-of-the-art radar-lidar performance. This approach makes use of the full-resolution radar scan without needing to downsample, a
- **Cleaned**: In our previous work, we have found that CFAR-based point detectors work well for generating radar point clouds. These can subsequently be matched to prebuilt lidar maps using ICP to yield state-of-the-art radar-lidar performance. This approach makes use of the full-resolution radar scan without needing to downsample, 

## `11ba4afe2439-02` (sim=1.0)
- Fixes: ["removed stray spaces in '0 . 5' -> '0.5'", "formatted parameter 'a = 0.5' as inline math"]
- **Raw PDF**: We demonstrate the benefits of the lateral edge metric by testing BIT* on several representative obstacle-avoidance problems, both with and without the extensions proposed in Section III. For fair comparison, we implemented our own C++ version of BIT* in accordance with [28], using parameters of 150 samples per batch a
- **Cleaned**: We demonstrate the benefits of the lateral edge metric by testing BIT* on several representative obstacle-avoidance problems, both with and without the extensions proposed in Section III. For fair comparison, we implemented our own C++ version of BIT* in accordance with [28], using parameters of 150 samples per batch a

## `11ba4afe2439-03` (sim=1.0)
- Fixes: ["Fixed glued word 'lowdimensional' -> 'low-dimensional'."]
- **Raw PDF**: To avoid obstacles, Dong et al. [20] adds additional state constraints to MPC. Normally obstacle constraints make the problem non-convex due to the spawning of additional path homotopy classes resulting in local minima. They are able to avoid this problem by approximating obstacles as lowdimensional linear convex hulls
- **Cleaned**: To avoid obstacles, Dong et al. [20] adds additional state constraints to MPC. Normally obstacle constraints make the problem non-convex due to the spawning of additional path homotopy classes resulting in local minima. They are able to avoid this problem by approximating obstacles as low-dimensional linear convex hull

## `11ba4afe2439-04` (sim=0.995)
- Fixes: ['Converted pose set and pose tuple to inline LaTeX with proper subscripts.', 'Removed stray spaces in $(p,q)$, $p$-axis/$q$-axis, and interval/subscript math.', 'Rendered $p_{\\text{len}}$, $q_{\\min}$, and $q_{\\max}$ as proper subscripts.']
- **Raw PDF**: Our first extension adds natural path-following by using an orthogonal curvilinear planning domain [29]. A reference path is composed of a set of discrete 3 Degree of Freedom (DOF) poses P = { x start , x 1 , x 2 , . . . , x goal } with x =( x , y , y ) describing the Euclidean position and yaw. We define a curvilinear
- **Cleaned**: Our first extension adds natural path-following by using an orthogonal curvilinear planning domain [29]. A reference path is composed of a set of discrete 3 Degree of Freedom (DOF) poses $P = \{x_{\text{start}}, x_1, x_2, \ldots, x_{\text{goal}}\}$ with $x=(x,y,y)$ describing the Euclidean position and yaw. We define a

## `1e2e301b4c39-00` (sim=1.0)
- Fixes: []
- **Raw PDF**: Semantic information has been integrated into occupancy costmaps for path planning, particularly for collision avoidance in indoor navigation [15]. For instance, [16] predicts a Dynamic Risk Density from the occupancy density and velocity field of the environment based on object tracking and constant-velocity assumptio
- **Cleaned**: Semantic information has been integrated into occupancy costmaps for path planning, particularly for collision avoidance in indoor navigation [15]. For instance, [16] predicts a Dynamic Risk Density from the occupancy density and velocity field of the environment based on object tracking and constant-velocity assumptio

## `1e2e301b4c39-01` (sim=1.0)
- Fixes: []
- **Raw PDF**: To train our 3D detection network for LiDAR inputs, we utilized a diverse dataset comprising both ScanNet [21] and our custom annotated data (as outlined in Section III-D) to ensure the diversity of semantic categories and point cloud densities. Our training set includes 1201 point-cloud samples from ScanNet and 816 fr
- **Cleaned**: To train our 3D detection network for LiDAR inputs, we utilized a diverse dataset comprising both ScanNet [21] and our custom annotated data (as outlined in Section III-D) to ensure the diversity of semantic categories and point cloud densities. Our training set includes 1201 point-cloud samples from ScanNet and 816 fr

