figures/ - figures used by Condensed_Dissertation.tex

Contents are laid out exactly as the .tex refers to them (GRAPHS/... and Figures/...).
To compile the dissertation, copy GRAPHS/ and Figures/ next to the .tex file.

GRAPHS/   26 PDF graphs (main-text results, appendix ablations, RSA, weight-delta, centroid decomposition).
          Taken unchanged from the original dissertation graph set. The PPO graphs and the
          centroid decomposition were re-checked by regenerating them from the analysis data in this
          repository (identical output). The Rainbow graphs could not be regenerated here.
Figures/  crafter_tech_tree.png and partition.png (Appendix A.3).

Not included yet: figures/opposition-coherence.pdf (the combined opposition/coherence figure,
label fig:coh). It is a new composite and has not been generated yet; it also needs step-zero values.

The scripts that produced the graphs are not part of this repository.

Folder map
----------
figures/
├── Figures/
│   ├── crafter_tech_tree.png
│   └── partition.png
├── GRAPHS/
│   ├── Ablation graphs/
│   │   ├── PPO/
│   │   │   ├── abl_no_gae_coherence.pdf
│   │   │   ├── abl_no_gae_opposition.pdf
│   │   │   ├── abl_ppo_cross_seed_coherence.pdf
│   │   │   └── abl_ppo_cross_seed_opposition.pdf
│   │   └── Rainbow/
│   │       ├── abl_fixed_threshold_mora_bar.pdf
│   │       ├── abl_fixed_threshold_mora_opp.pdf
│   │       ├── abl_growing_rsa_rainbow.pdf
│   │       └── abl_scalar_dqn_mora_ratio.pdf
│   └── Dissertation graphs/
│       ├── 7.3/
│       │   ├── cos_is_reward_rainbow.pdf
│       │   ├── cos_uniform_is_failure_rainbow.pdf
│       │   └── cos_uniform_is_success_rainbow.pdf
│       ├── 7.4.1/
│       │   └── mor_ratio_rainbow.pdf
│       ├── 7.4.2/
│       │   └── mora_opp_joint_panel.pdf
│       ├── 7.5.1/
│       │   ├── ppo_cosine_distance.pdf
│       │   ├── ppo_euclidean_separation.pdf
│       │   ├── rainbow_cosine_distance.pdf
│       │   └── rainbow_euclidean_separation.pdf
│       ├── 7.5.2/
│       │   ├── rsa_alignment_ppo.pdf
│       │   ├── rsa_crafting_housing_rainbow.pdf
│       │   └── rsa_fighting_resource_rainbow.pdf
│       ├── 7.5.3/
│       │   ├── achievement_rsa_group_opposition_ppo.pdf
│       │   └── achievement_rsa_group_opposition_rainbow.pdf
│       ├── 7.5.4/
│       │   ├── make_stone_sword_case_study_ppo.pdf
│       │   └── make_stone_sword_case_study_rainbow.pdf
│       ├── A.1/
│       │   └── weight_delta_rainbow.pdf
│       └── A.2/
│           └── centroid_decomposition.pdf
└── README.txt
