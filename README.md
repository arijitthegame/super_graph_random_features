# Computationally-efficient Graph Modeling with Refined Graph Random Features

## Novel walk stitching mechanism to improve the computational complexity of Graph Random Features (GRF)

In this work we introduce GRF++, a new class of GRFs for accurate and unbiased estimation of certain graph kernels. GRF++ reduce the dependence on sampling longer walks via a novel walk stiching method by concatenating several shorter walks. GRFs++ inherit the approximation quality provided by longer walks but with greater efficiency, trading sequential inefficient sampling of a long walk for parallel computation of short walks and matrix-matrix multiplications. We also extend the walk halting strategy from Bernoulli distribution to arbitrary distributions. 

The repo accompanies the paper ["Computationally-efficient Graph Modeling with Refined Graph Random Features"](https://openreview.net/forum?id=NvJPE1oiKd)

Krzysztof Choromanski*, Avinava Dubey*, Arijit Sehanobish*, Isaac Reid

Google DeepMind, Columbia University, Google Research, Independent Researcher, University of Cambridge 

 43rd International Conference on Machine Learning (ICML 2026)


<p align="center">
<img src="https://github.com/arijitthegame/super_random_features_graphs/blob/main/walk-stitching-2-1.png"  width="800px"/>
</p>



Source code for GRF++ of degree 2 and application to vertex normal predictions. 
