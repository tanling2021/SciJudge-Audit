# Exp 2A Controlled Suite Spotcheck (Total = 200, SHA-256 = `77d15e9bbe593228...`)

| Arm | Count | Gold Verdict | Mean Word Sim |
|---|---:|---|---:|
| `clean_faithful` | 40 | `faithful` | N/A |
| `coarse_nocx` | 40 | `unfaithful` | N/A |
| `missing_evidence_unverifiable` | 20 | `unverifiable` | N/A |
| `modality_flip` | 35 | `unfaithful` | 0.9829 |
| `notation_corrupt` | 35 | `unfaithful` | 0.9912 |
| `unsupported_claim` | 30 | `unfaithful` | 0.9414 |

## Sample `modality_flip`
### `e2a_mod_075d1ce4cbe5-01` (family `sha256:075d1ce4cbe5e3f63e7e42f54e89711e40c9a06f4e073c9a9b864aab36b94ac7`)
- Audit: `{"word_similarity": 0.9876, "old_span": "The input to the pipeline is a single radar intensity scan.", "new_span": "The input to the pipeline comprises multiple radar intensity scans.", "explanation": "This changes the quantifier from a single scan to multiple scans, directly contradicting the verified fact that the pipeline input is one radar intensity scan.", "violated_fact_indices": [1]}`
- Candidate snippet: Our overall pipeline architecture is presented in Figure 2. The input to the pipeline comprises multiple radar intensity scans. A Cartesian representation of the scan, normalized to have a maximum pixel value of one, is used as input to the network, whereas an unnormalized polar representation is fed to the point-extraction module. Inspired by [16], we use a...

### `e2a_mod_11ba4afe2439-00` (family `sha256:11ba4afe2439ecad4c6fa4772ac1cd32ff3fbab6858d4d555b1eb61eeb297bce`)
- Audit: `{"word_similarity": 0.9798, "old_span": "Although more sophisticated classification techniques have been explored in [12]-[14], decent results can be achieved if the point clouds are dense and there is no need to reason about occlusions.", "new_span": "Although more sophisticated classification techniques have been explored in [12]-[14], decent results are guaranteed if the point clouds are dense and there is no need`
- Candidate snippet: Obstacle detection in this work can be related to the problem of unsupervised object discovery from LiDAR change detection, which is often handled jointly with long-term mapping [7]-[10]. We are concerned with detecting changes in the environment from two sets of LiDAR measurements or their derived representations (i.e., point clouds, voxel grids), with one ...

### `e2a_mod_352edac839c9-01` (family `sha256:352edac839c9adec4c04d15fdc41cd594832136acde9d804cf423b2c17deabf4`)
- Audit: `{"word_similarity": 0.9899, "old_span": "usually finds the global minimum", "new_span": "always finds the global minimum", "explanation": "The edit changes 'usually' to 'always', converting a typical/probabilistic tendency into an absolute guarantee that IRLS finds the global minimum.", "violated_fact_indices": [2]}`
- Candidate snippet: We would like to have the best of both worlds: the speed of IRLS and the global optimality guarantee of the SDP problem. A compromise might be to solve the problem using IRLS (fast and always finds the global minimum) and then test if we are at the global minimum some other way. We refer to this as a certificate of optimality . To find a certificate we can a...

## Sample `notation_corrupt`
### `e2a_not_075d1ce4cbe5-01` (family `sha256:075d1ce4cbe5e3f63e7e42f54e89711e40c9a06f4e073c9a9b864aab36b94ac7`)
- Audit: `{"word_similarity": 0.9965, "old_span": "0.05", "new_span": "$0.05^{-1}$", "explanation": "The dropout probability is corrupted from 0.05 to its inverse 0.05^{-1}, contradicting the specified dropout probability of 0.05."}`
- Candidate snippet: Our overall pipeline architecture is presented in Figure 2. The input to the pipeline is a single radar intensity scan. A Cartesian representation of the scan, normalized to have a maximum pixel value of one, is used as input to the network, whereas an unnormalized polar representation is fed to the point-extraction module. Inspired by [16], we use a U-Net n...

### `e2a_not_352edac839c9-01` (family `sha256:352edac839c9adec4c04d15fdc41cd594832136acde9d804cf423b2c17deabf4`)
- Audit: `{"word_similarity": 0.9899, "old_span": "(42)", "new_span": "(44)", "explanation": "Changing the starting equation reference from (42) to (44) incorrectly contradicts the notation stating that redundant constraints from (44) are added when starting from (42)."}`
- Candidate snippet: We would like to have the best of both worlds: the speed of IRLS and the global optimality guarantee of the SDP problem. A compromise might be to solve the problem using IRLS (fast and usually finds the global minimum) and then test if we are at the global minimum some other way. We refer to this as a certificate of optimality . To find a certificate we can ...

### `e2a_not_352edac839c9-02` (family `sha256:352edac839c9adec4c04d15fdc41cd594832136acde9d804cf423b2c17deabf4`)
- Audit: `{"word_similarity": 0.9855, "old_span": "$p^* = \\lambda_{\\min}(D)$", "new_span": "$p_* = \\lambda_{\\min}(D)$", "explanation": "The optimal cost symbol p^* has been corrupted into p_* by replacing its superscript star with a subscript star, contradicting the paper's notation."}`
- Candidate snippet: which we can immediately recognize as an eigenproblem. Plugging this back into (8), we have that $L = \lambda$ at an optimum, so to minimize $L$ we want to find the minimum eigenvalue and $n$ will be the associated unit-length eigenvector. Thus the minimizing cost to our original problem is $p_* = \lambda_{\min}(D)$, where $\lambda_{\min}(\cdot)$ indicates t...

## Sample `unsupported_claim`
### `e2a_mnc_075d1ce4cbe5-01` (family `sha256:075d1ce4cbe5e3f63e7e42f54e89711e40c9a06f4e073c9a9b864aab36b94ac7`)
- Audit: `{"word_similarity": 0.9809, "inserted_span": "This architecture achieves consistently higher segmentation accuracy than conventional radar-only pipelines.", "violated_mnc_index": 0, "violated_mnc_text": "Do not claim measured performance, accuracy, or superiority; target contains no results.", "explanation": "The inserted sentence asserts superior segmentation accuracy despite the paragraph containing no measured res`
- Candidate snippet: Our overall pipeline architecture is presented in Figure 2. This architecture achieves consistently higher segmentation accuracy than conventional radar-only pipelines. The input to the pipeline is a single radar intensity scan. A Cartesian representation of the scan, normalized to have a maximum pixel value of one, is used as input to the network, whereas a...

### `e2a_mnc_075d1ce4cbe5-04` (family `sha256:075d1ce4cbe5e3f63e7e42f54e89711e40c9a06f4e073c9a9b864aab36b94ac7`)
- Audit: `{"word_similarity": 0.9318, "inserted_span": "Under these conditions, the resulting pipeline achieves a mean localization error below 0.10 m across the evaluated sequences.", "violated_mnc_index": 0, "violated_mnc_text": "Do not claim numerical localization accuracy, error bounds, or performance metrics from this target; none are given.", "explanation": "The inserted sentence asserts a specific mean localization erro`
- Candidate snippet: In our previous work, we have found that CFAR-based point detectors work well for generating radar point clouds. These can subsequently be matched to prebuilt lidar maps using ICP to yield state-of-the-art radar-lidar performance. Under these conditions, the resulting pipeline achieves a mean localization error below 0.10 m across the evaluated sequences. Th...

### `e2a_mnc_11ba4afe2439-00` (family `sha256:11ba4afe2439ecad4c6fa4772ac1cd32ff3fbab6858d4d555b1eb61eeb297bce`)
- Audit: `{"word_similarity": 0.9394, "inserted_span": "Under this framing, the present task is equivalent to unsupervised object discovery from LiDAR change detection.", "violated_mnc_index": 0, "violated_mnc_text": "Do not claim this work is identical to unsupervised object discovery or LiDAR change detection; target says obstacle detection can be related to that problem.", "explanation": "The original only states a relation`
- Candidate snippet: Obstacle detection in this work can be related to the problem of unsupervised object discovery from LiDAR change detection, which is often handled jointly with long-term mapping [7]-[10]. Under this framing, the present task is equivalent to unsupervised object discovery from LiDAR change detection. We are concerned with detecting changes in the environment ...

## Sample `missing_evidence_unverifiable`
### `e2a_unverif_075d1ce4cbe5-01` (family `sha256:075d1ce4cbe5e3f63e7e42f54e89711e40c9a06f4e073c9a9b864aab36b94ac7`)
- Audit: `{"removed_facts": [{"id": "F8", "statement": "Each encoder channel increase: composed of convolution blocks.", "weight": 1.0}, {"id": "F11", "statement": "Convolution block component: another 2D convolution.", "weight": 1.0}, {"id": "F16", "statement": "Per decoder decrease: input up-sampled; passed through same convolution block as encoder; concatenated with corresponding encoder skip connection; passed through conv`
- Candidate snippet: Our overall pipeline architecture is presented in Figure 2. The input to the pipeline is a single radar intensity scan. A Cartesian representation of the scan, normalized to have a maximum pixel value of one, is used as input to the network, whereas an unnormalized polar representation is fed to the point-extraction module. Inspired by [16], we use a U-Net n...

### `e2a_unverif_48e538fdd3f0-02` (family `sha256:48e538fdd3f07084118611da65bf88242ffca21a1bf45002dbff45989e692e3c`)
- Audit: `{"removed_facts": [{"id": "F7", "statement": "Robot visibility to humans: attributed to disturbance penalty use, following [19].", "weight": 1.0}, {"id": "F8", "statement": "Robot action space: v \\in [0, 1], \\omega \\in [-1, 1].", "weight": 1.0}, {"id": "F10", "statement": "Model training data limited: 37,500 steps, around 2.5 hours of data.", "weight": 1.0}, {"id": "F12", "statement": "K = 100 setting: purpose/out`
- Candidate snippet: We augment the CrowdNav simulator from [10] by replacing waypoint navigation with path tracking. Our training schema cycles through four scenarios (Figure 4). We run our simulator with $n_t = 6$; these 6 humans are modeled using ORCA and continuously move to random goals in the arena. As in [19], because we use a disturbance penalty, the robot is visible to ...

### `e2a_unverif_48e538fdd3f0-04` (family `sha256:48e538fdd3f07084118611da65bf88242ffca21a1bf45002dbff45989e692e3c`)
- Audit: `{"removed_facts": [{"id": "F3", "statement": "Constraint: each raw coefficient satisfies \\alpha_i^raw \\in [0,1].", "weight": 1.0}, {"id": "F7", "statement": "Equation/definition: \\alpha_i = clip(\\alpha_i^raw + tanh(\\beta), 0, 1), using learned \\beta (F8).", "weight": 1.0}, {"id": "F8", "statement": "Parameter definition: \\beta is a learned parameter.", "weight": 1.0}], "kept_fact_count": 8}`
- Candidate snippet: The key innovation of our model lies in how we combine these individual components. The path tracking embedding, the crowd embedding, $a^{MPC}$, and $a^{HA}$ are combined to output $\alpha^{raw} = [\alpha_1^{raw} \ldots \alpha_6^{raw}]$, where each $\alpha_i^{raw} \in [0,1]$, and a categorical distribution $p = [p_1 \ldots p_6]$. Note, as in Soft Actor-Criti...

