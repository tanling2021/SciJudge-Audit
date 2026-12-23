# SciJudge-Audit — Data Card & arXiv Provenance

- **Source Papers**: 21 public arXiv robotics & control papers (3 CC BY 4.0, 18 arXiv non-exclusive distribution license 1.0).
- **Excerpt Scope**: `data/dev_pool_105.jsonl` holds 5 passages per paper across 21 papers (105 dev-pool targets), totaling 87,435 raw excerpt characters and 104,052 surrounding-context characters after email redaction and before deduplication, paired with structured evidence cards. No full PDFs are redistributed.
- **Privacy Remediation**: Student IDs were removed from protocol documents, all standard and grouped source-paper correspondence emails were replaced with `[REDACTED_EMAIL]` across `data/*.jsonl` (zero `@` characters remain in `data/`), compiled `.pyc` files are excluded, and raw per-rater human pilot exports remain strictly private (anonymous cohort-level sufficient statistics appear in `results/human_eval_aggregate.json` and `results/human_table3_public.json`).

| arXiv ID | Latest | License | Title |
|:---|:---|:---|:---|
| `2309.08731` | v4 | arXiv Non-Exclusive 1.0 | Pointing the Way: Refining Radar-Lidar Localization Using Learned ICP Weights |
| `2211.02047` | v1 | arXiv Non-Exclusive 1.0 | Along Similar Lines: Local Obstacle Avoidance for Long-term Autonomous Path Following |
| `2408.17034` | v1 | arXiv Non-Exclusive 1.0 | MakeWay: Object-Aware Costmaps for Proactive Indoor Navigation Using LiDAR |
| `2206.05082` | v1 | arXiv Non-Exclusive 1.0 | A Fine Line: Total Least-Squares Line Fitting as QCQP Optimization |
| `2105.04797` | v1 | arXiv Non-Exclusive 1.0 | Equivariant Systems Theory and Observer Design for Second Order Kinematic Systems on Matrix Lie Groups |
| `2409.12302` | v1 | CC BY 4.0 | Space-Time Continuum: Continuous Shape and Time State Estimation for Flexible Robots |
| `2410.10646` | v2 | CC BY 4.0 | DR-MPC: Deep Residual Model Predictive Control for Real-world Social Navigation |
| `2309.10924` | v2 | arXiv Non-Exclusive 1.0 | Change of Scenery: Unsupervised LiDAR Change Detection for Mobile Robots |
| `2309.01159` | v2 | arXiv Non-Exclusive 1.0 | An Asynchronous Linear Filter Architecture for Hybrid Event-Frame Cameras |
| `2503.02107` | v3 | arXiv Non-Exclusive 1.0 | Balancing Act: Trading Off Odometry and Map Registration for Efficient Lidar Localization |
| `2404.10665` | v5 | arXiv Non-Exclusive 1.0 | Iterated Invariant Extended Kalman Filter (IterIEKF) |
| `2201.04426` | v4 | arXiv Non-Exclusive 1.0 | The Geometry of Navigation Problems |
| `2208.12602` | v1 | arXiv Non-Exclusive 1.0 | The Foreseeable Future: Self-Supervised Learning to Predict Dynamic Scenes for Indoor Navigation |
| `1809.06972` | v1 | arXiv Non-Exclusive 1.0 | Mapless Online Detection of Dynamic Objects in 3D Lidar |
| `2410.05433` | v3 | arXiv Non-Exclusive 1.0 | 2Fast-2Lamaa: Large-Scale Lidar-Inertial Localization and Mapping with Continuous Distance Fields |
| `2103.07309` | v4 | arXiv Non-Exclusive 1.0 | Vectorial Parameterizations of Pose |
| `2506.00371` | v1 | CC BY 4.0 | Tunable Virtual IMU Frame by Weighted Averaging of Multiple Non-Collocated IMUs |
| `2206.12961` | v3 | arXiv Non-Exclusive 1.0 | An Efficient Global Optimality Certificate for Landmark-Based SLAM |
| `2407.13176` | v2 | arXiv Non-Exclusive 1.0 | Geometric Data Fusion for Collaborative Attitude Estimation |
| `2101.08895` | v1 | arXiv Non-Exclusive 1.0 | Iterative Optimisation with an Innovation CNN for Pose Refinement |
| `2003.09736` | v2 | arXiv Non-Exclusive 1.0 | Variational Inference with Parameter Learning Applied to Vehicle Trajectory Estimation |
